import time
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "America/Sao_Paulo"

HOURLY_VARS = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "sunshine_duration",
    "et0_fao_evapotranspiration",
    "temperature_2m",
    "is_day",
]
CACHE_COLUMNS = [v.replace("temperature_2m", "temperature") for v in HOURLY_VARS]

# Open-Meteo conta como várias chamadas um pedido com mais de 2 semanas (≈ dias/14 × variáveis/10);
# limites do plano gratuito: 600/min, 5.000/h, 10.000/dia. O download é feito em blocos anuais,
# do mais recente para o mais antigo, para que o período usado pelo estudo chegue primeiro.
RATE_LIMIT_WAIT_SECONDS = 60
RATE_LIMIT_RETRIES = 70          # 70 esperas de 60 s cobrem a janela do limite por hora


class DailyLimitExceeded(RuntimeError):
    pass


class WeatherDataPipeline:
    """Dados meteorológicos horários do Open-Meteo para vários pontos, com cache por ponto em
    `data/weather/points/<lat>_<lon>.parquet`. A agregação dos pontos (média ponderada pela
    capacidade de cada região) é feita no pipeline, porque os pesos mudam com o tempo."""

    def __init__(self, points, base_dir=Path("data"), timezone=TIMEZONE):
        self.points = [(round(float(lat), 2), round(float(lon), 2)) for lat, lon in points]
        self.timezone = timezone
        self.base_dir = Path(base_dir)
        self.points_dir = self.base_dir / "weather" / "points"
        self.points_dir.mkdir(parents=True, exist_ok=True)

    def _request(self, url, params):
        for attempt in range(RATE_LIMIT_RETRIES):
            try:
                response = requests.get(url, params=params, timeout=180)
            except (requests.ConnectionError, requests.Timeout) as exc:
                print(f"[REDE] {type(exc).__name__} — nova tentativa em {RATE_LIMIT_WAIT_SECONDS}s "
                      f"({attempt + 1}/{RATE_LIMIT_RETRIES})")
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            if response.status_code == 429:
                reason = response.json().get("reason", "") if response.content else ""
                if "Daily" in reason:
                    raise DailyLimitExceeded(reason)
                print(f"[429] {reason or 'limite do Open-Meteo'} — aguardando {RATE_LIMIT_WAIT_SECONDS}s "
                      f"({attempt + 1}/{RATE_LIMIT_RETRIES})")
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            if response.status_code >= 500:
                print(f"[{response.status_code}] erro do servidor — nova tentativa em {RATE_LIMIT_WAIT_SECONDS}s "
                      f"({attempt + 1}/{RATE_LIMIT_RETRIES})")
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
                continue
            response.raise_for_status()
            try:
                return response.json()
            except ValueError:
                # resposta 200 vazia ou cortada (falha transitória do servidor)
                print(f"[JSON] resposta inválida ({len(response.content)} bytes) — nova tentativa em "
                      f"{RATE_LIMIT_WAIT_SECONDS}s ({attempt + 1}/{RATE_LIMIT_RETRIES})")
                time.sleep(RATE_LIMIT_WAIT_SECONDS)
        raise RuntimeError("Open-Meteo: limite de requisições excedido")

    def _to_frame(self, payload):
        df = pd.DataFrame(payload["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        df = df.rename(columns={"time": "timestamp", "temperature_2m": "temperature"}).set_index("timestamp")
        return df.apply(pd.to_numeric, errors="coerce").sort_index()

    def _params(self, point):
        return {"latitude": point[0], "longitude": point[1], "hourly": ",".join(HOURLY_VARS),
                "timezone": self.timezone}

    def path(self, point):
        return self.points_dir / f"{point[0]}_{point[1]}.parquet"

    def fetch_historical(self, point, start_date, end_date):
        """Reanálise ERA5 de um ponto. Os dias mais recentes (atraso da reanálise) vêm vazios e
        são completados por `fetch_forecast`."""
        return self._to_frame(self._request(ARCHIVE_URL, {
            **self._params(point), "start_date": start_date, "end_date": end_date}))

    def fetch_forecast(self, point, past_days=92):
        return self._to_frame(self._request(FORECAST_URL, {
            **self._params(point), "forecast_days": 1, "past_days": past_days}))

    def missing_ranges(self, cached, start, end):
        """Blocos anuais [a, b] ainda sem dados válidos no cache, do mais recente ao mais antigo."""
        blocks = []
        for year in range(end.year, start.year - 1, -1):
            a, b = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
            if cached is not None:
                part = cached.loc[a:b + pd.Timedelta(hours=23), "shortwave_radiation"]
                if len(part) == 24 * ((b - a).days + 1) and part.notna().all():
                    continue
            blocks.append((a, b))
        return blocks

    def update_point(self, point, start_date, end_date):
        path = self.path(point)
        cached = pd.read_parquet(path) if path.exists() else None
        if cached is not None and not set(CACHE_COLUMNS).issubset(cached.columns):
            cached = None
        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        blocks = self.missing_ranges(cached, start, end)
        try:
            for a, b in blocks:
                new = self.fetch_historical(point, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"))
                cached = new if cached is None else new.combine_first(cached)
                cached[CACHE_COLUMNS].sort_index().to_parquet(path)
        finally:
            if blocks and cached is not None:
                cached[CACHE_COLUMNS].sort_index().to_parquet(path)
        if cached is None:
            return len(blocks)
        # cauda recente que a reanálise ainda não publicou: só horas passadas da previsão
        now = pd.Timestamp.now(tz=self.timezone).tz_localize(None).floor("h")
        if cached["shortwave_radiation"].last_valid_index() < min(end + pd.Timedelta(hours=23), now):
            fcst = self.fetch_forecast(point)
            cached = cached.combine_first(fcst[fcst.index <= now])
            cached[CACHE_COLUMNS].sort_index().to_parquet(path)
        return len(blocks)

    def run(self, start_date, end_date=None, priority_start=None):
        """Baixa (incrementalmente) todos os pontos. Com `priority_start`, primeiro todos os pontos
        a partir dessa data (período que o estudo usa), depois o restante. Se o limite diário do
        Open-Meteo acabar, o cache fica salvo e a próxima execução continua de onde parou."""
        end_date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        starts = [start_date]
        if priority_start is not None and pd.Timestamp(priority_start) > pd.Timestamp(start_date):
            starts = [priority_start, start_date]
        for start in starts:
            for number, point in enumerate(self.points, start=1):
                print(f"[METEO {number}/{len(self.points)} desde {start}] lat={point[0]} lon={point[1]}")
                try:
                    n = self.update_point(point, start, end_date)
                except DailyLimitExceeded as exc:
                    print(f"[PARADO] {exc} — rode de novo amanhã para completar o período")
                    return False
                print(f"    {n} bloco(s) anual(is) baixado(s)")
        return True

    def load(self):
        """Dict ponto -> DataFrame horário (cache local)."""
        return {p: pd.read_parquet(self.path(p)) for p in self.points if self.path(p).exists()}
