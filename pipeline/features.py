"""Etapa 2 — engenharia de features.

Série alvo: geração fotovoltaica nacional horária (soma das usinas do ONS), normalizada pela
capacidade estimada, calculada USINA A USINA para refletir desativações e falhas:

    para cada usina i, com dados até o dia r = d - CAPACITY_LAG_DAYS:
      inativa   (sem geração nos últimos CAPACITY_INACTIVE_DAYS dias)        -> cap_i = 0
      degradada (máx. 30 d < CAPACITY_DEGRADED_RATIO × máx. 365 d)            -> cap_i = 0.95 × máx. 30 d
      normal                                                                  -> cap_i = 0.95 × máx. 365 d
    cap(d) = Σ_i cap_i
    y_norm(t) = y(t) / cap(dia de t)

A janela de 365 dias impede que a capacidade caia no inverno; as regras de inatividade e
degradação fazem ela cair quando uma usina é desligada ou passa a operar bem abaixo do
histórico. Como as usinas não atingem o pico ao mesmo tempo, Σ cap_i fica acima do pico
nacional (y_norm diurno típico ≈ 0,7–0,8). A defasagem de CAPACITY_LAG_DAYS (= horizonte + 1 dia)
garante que a capacidade de qualquer hora dos 7 dias previstos já é conhecida na origem.

Em 01/05/2026 o ONS renomeou quase todas as usinas; `plant_keys` reconecta os nomes antigos e
novos pelo `id_ons` ou, na falta dele, pelo nome normalizado.

Dados meteorológicos: WEATHER_N_POINTS pontos (ingestion/weather_points.py). Cada variável é a média dos pontos
ponderada, dia a dia, pela participação do estado do ponto na capacidade estimada (mesma
defasagem da capacidade, logo conhecida na origem) × peso do ponto dentro do estado.

Amostras em janela móvel: uma linha por par (origem o, antecedência h = 1..168 h), alvo t = o + h.
Features de cada linha:
  * da hora-alvo t: dados meteorológicos observados (Open-Meteo/reanálise ERA5) adiantado WEATHER_LEAD_HOURS horas,
    igual em treino, holdout e teste (no experimento sem_meteo só `is_day`), e calendário
    (harmônicos de hora do dia, dia do ano e dia da semana);
  * lags da mesma hora do dia (LAG_TARGET_COLS): o valor mais recente conhecido na origem
    (t - 24·⌈h/24⌉ h), o do dia anterior a ele, o da semana anterior (t - 168 h) e média/desvio dos
    7 últimos dias conhecidos naquela hora;
  * estado da série na origem (ORIGIN_COLS): último valor, anomalia em relação à mesma hora dos 7
    dias anteriores (1 h e média de 3 h), índice da origem (valor / média das 3 últimas horas nos 7
    dias anteriores, = 1 à noite), total/pico das últimas 24 h, média diária da última semana e a
    razão entre os dois; hora da origem (harmônicos);
  * `pers_index` = lag_mean7 × índice da origem: a persistência intradiária ("o dia segue como está
    agora") já na escala da hora-alvo — pronta para modelos lineares;
  * a antecedência `horizon_h` (1..168).
Todo lag usa só y até a origem; `leakage_checks` (experiment.py) confere isso recalculando as
features com a série truncada na origem.
"""
import re
import sys
import unicodedata
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config
from .utils import logger

sys.path.insert(0, str(config.ROOT / "ingestion"))
from features import CALENDAR_FEATURE_COLS, FeatureBuilder  # noqa: E402
from weather import WeatherDataPipeline  # noqa: E402
from weather_points import load_points  # noqa: E402

LAG_TARGET_COLS = ["lag_sameh", "lag_sameh2", "lag_week", "lag_mean7", "lag_std7", "pers_index"]
ORIGIN_COLS = ["orig_y", "orig_anom", "orig_anom3", "orig_index", "last24_total", "last24_peak",
               "week_daily_mean", "last24_ratio", "orig_hour_sin", "orig_hour_cos"]
LAG_COLS = LAG_TARGET_COLS + ORIGIN_COLS
FEATURE_COLS = config.MODEL_WEATHER_COLS + CALENDAR_FEATURE_COLS + LAG_COLS + ["horizon_h"]
# colunas da hora-alvo que acompanham as amostras (avaliação e análises)
TARGET_INFO_COLS = ["y", "cap", "y_norm", "weight", "shortwave_radiation"]

# margem antes do início do treino para aquecer a janela de capacidade e os lags
WARMUP_DAYS = config.CAPACITY_WINDOW_DAYS + config.CAPACITY_LAG_DAYS + 30


def load_production():
    df = pd.read_parquet(config.SOLAR_PATH, columns=["din_instante", "val_geracao"])
    y = df.groupby("din_instante")["val_geracao"].sum(min_count=1).rename("y").sort_index()
    y.index.name = "timestamp"
    y = y.asfreq("h")
    n_missing = int(y.isna().sum())
    if n_missing:
        logger.warning(f"{n_missing} horas sem registro de geração — interpoladas no tempo")
        y = y.interpolate(limit_direction="both")
    return y.clip(lower=0)


def point_weights(cap_plant, plant_state):
    """Peso diário (dias × pontos) de cada ponto meteorológico: participação do estado na capacidade
    estimada × peso do ponto no estado. Dias sem capacidade usam a participação do treino."""
    points = load_points(config.WEATHER_POINTS_PATH)
    by_state = cap_plant.T.groupby(plant_state.reindex(cap_plant.columns).values).sum(min_count=1).T
    by_state = by_state.reindex(columns=points["uf"].unique())
    share = by_state.div(by_state.sum(axis=1), axis=0)
    static = points.drop_duplicates("uf").set_index("uf")["state_share_train"]
    no_cap = ~share.sum(axis=1).gt(0)
    share.loc[no_cap] = static.reindex(share.columns).values
    share = share.fillna(0.0)
    w = share[points["uf"]].values * points["weight_in_state"].values
    w = pd.DataFrame(w, index=share.index, columns=list(zip(points["lat"], points["lon"])))
    pd.DataFrame(share).to_csv(config.OUTPUT_DIR / "weather_state_weights_daily.csv", float_format="%.4f")
    return w


def load_weather(cap_plant, plant_state):
    """Dados meteorológicos horários (reanálise): média dos pontos ponderada por `point_weights` (renormalizada
    nos pontos com dado na hora)."""
    points = load_points(config.WEATHER_POINTS_PATH)
    frames = WeatherDataPipeline(points[["lat", "lon"]].values, base_dir=config.DATA_DIR).load()
    return aggregate_points(frames, point_weights(cap_plant, plant_state), config.WEATHER_COLS)


def aggregate_points(frames, weights, columns):
    index = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    day_w = weights.reindex(index.normalize()).ffill().bfill().values  # horas × pontos
    keys = list(weights.columns)
    out = {}
    for col in columns:
        x = np.column_stack([frames[k][col].reindex(index).values for k in keys])
        w = np.where(np.isnan(x), 0.0, day_w)
        total = w.sum(axis=1)
        out[col] = np.where(total > 0, np.nansum(x * w, axis=1) / np.where(total > 0, total, 1), np.nan)
    hist = pd.DataFrame(out, index=index)
    hist.index = hist.index + pd.Timedelta(hours=config.WEATHER_LEAD_HOURS)
    return hist


# palavras que mudam entre a nomenclatura antiga e a nova do ONS sem mudar a usina
NAME_NOISE = {"CONJ", "CONJUNTO", "FOTOVOLTAICO", "FOTOVOLTAICA", "FOTOV", "FOTV", "UFV", "SOLAR",
              "DIST", "DISTRIBUICAO", "CARGA", "GLOBAL"}


def normalize_name(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().upper()
    text = re.sub(r"\d+\s*KV", " ", text)
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    return " ".join(w for w in text.split() if w not in NAME_NOISE)


def plant_keys(df):
    """Chave estável por usina: id_ons; sem id_ons, o id de outro nome com a mesma forma
    normalizada; sem nenhum dos dois, o nome normalizado."""
    names = df.drop_duplicates("nom_usina")[["nom_usina", "id_ons"]].copy()
    names["norm"] = names["nom_usina"].map(normalize_name)
    id_by_norm = names.dropna(subset=["id_ons"]).drop_duplicates("norm").set_index("norm")["id_ons"]
    names["key"] = names["id_ons"].fillna(names["norm"].map(id_by_norm)).fillna("NOME:" + names["norm"])
    logger.info(f"Usinas: {names['nom_usina'].nunique()} nomes -> {names['key'].nunique()} chaves estáveis")
    return df["nom_usina"].map(names.set_index("nom_usina")["key"])


@lru_cache(maxsize=4)
def plant_capacity(start):
    """Capacidade diária por usina (já defasada CAPACITY_LAG_DAYS) e o estado de cada usina."""
    start = start - pd.Timedelta(days=config.CAPACITY_WINDOW_DAYS + config.CAPACITY_LAG_DAYS)
    df = pd.read_parquet(config.SOLAR_PATH, columns=["din_instante", "nom_usina", "id_ons", "id_estado", "val_geracao"])
    df = df[df["din_instante"] >= start]
    cap_plant, plant_state, status = capacity_by_plant(df)
    status.to_csv(config.OUTPUT_DIR / "capacity_daily.csv", float_format="%.2f")
    return cap_plant, plant_state


def capacity_by_plant(df, end_day=None):
    """Regras da capacidade por usina sobre os registros `df` do ONS (sem ler nem salvar arquivos).

    `end_day` estende a grade diária até esse dia, para obter a capacidade defasada de dias
    posteriores ao último registro (usado na auditoria com a geração apagada depois da origem).
    """
    df = df.assign(key=plant_keys(df))
    plant_state = df.groupby("key")["id_estado"].last()
    daily = (df.assign(day=df["din_instante"].dt.floor("D"))
               .groupby(["day", "key"])["val_geracao"].max().unstack().asfreq("D"))
    if end_day is not None:
        daily = daily.reindex(pd.date_range(daily.index[0], pd.Timestamp(end_day).normalize(), freq="D"))
    filled = daily.fillna(0.0).clip(lower=0)

    max_long = filled.rolling(config.CAPACITY_WINDOW_DAYS, min_periods=1).max()
    max_recent = filled.rolling(config.CAPACITY_RECENT_DAYS, min_periods=1).max()
    max_last = filled.rolling(config.CAPACITY_INACTIVE_DAYS, min_periods=1).max()
    inactive = max_last <= 0
    degraded = ~inactive & (max_recent < config.CAPACITY_DEGRADED_RATIO * max_long)
    cap_plant = config.CAPACITY_FACTOR * max_long.where(~degraded, max_recent).where(~inactive, 0.0)
    cap_plant = cap_plant.shift(config.CAPACITY_LAG_DAYS)

    # só conta como inativa a usina que já gerou alguma vez na janela longa
    status = pd.DataFrame({"inativas": (inactive & (max_long > 0)).shift(config.CAPACITY_LAG_DAYS).sum(axis=1),
                           "degradadas": degraded.shift(config.CAPACITY_LAG_DAYS).sum(axis=1),
                           "capacidade_MW": cap_plant.sum(axis=1)})
    return cap_plant, plant_state, status


def estimate_capacity(index):
    """Capacidade estimada (MW) por hora de `index`, somando as capacidades por usina."""
    cap_plant, _ = plant_capacity(index.min().normalize())
    cap_daily = cap_plant.sum(axis=1, min_count=1)
    return cap_daily.reindex(index.normalize()).set_axis(index).rename("cap")


def build_base(y):
    """Dados meteorológicos + calendário + capacidade + alvo normalizado, a partir da série `y`."""
    df = y.to_frame()
    df = df.join(load_weather(*plant_capacity(df.index.min().normalize())), how="left")
    df[config.WEATHER_COLS] = df[config.WEATHER_COLS].ffill(limit=6)
    df = FeatureBuilder.add_calendar_features(df)
    df["cap"] = estimate_capacity(df.index)
    df["y_norm"] = df["y"] / df["cap"]
    return df


# ------------------------------------------------------------------------------- janela móvel
def _stack_shifts(x, step, n):
    """Matriz (len(x), n) com x[i - k·step], k = 0..n-1 (NaN antes do início)."""
    out = np.full((len(x), n), np.nan)
    for k in range(n):
        out[k * step:, k] = x[:len(x) - k * step] if k else x
    return out


class SampleBuilder:
    """Monta as amostras (origem, antecedência) a partir da linha do tempo horária.

    `timeline`: DataFrame horário contínuo com os dados meteorológicos, o calendário e TARGET_INFO_COLS.
    `y_hist`: y_norm usado nos lags (treino com outliers substituídos pelo dia anterior; holdout/teste brutos).
    As estatísticas móveis são calculadas uma vez sobre a linha do tempo inteira e só olham para
    trás; cada amostra lê a posição da origem (ou t - 24·⌈h/24⌉), nunca depois dela.
    """

    def __init__(self, timeline, y_hist):
        idx = pd.DatetimeIndex(timeline.index)
        if not (idx[1:] - idx[:-1] == pd.Timedelta(hours=1)).all():
            raise ValueError("linha do tempo horária com buracos")
        self.t0, self.n = idx[0], len(idx)
        self.timeline = timeline
        yh = y_hist.reindex(idx).to_numpy(dtype=float)
        self.yh = yh
        same = _stack_shifts(yh, 24, 7)                     # mesma hora, dias 0..6 para trás
        self.m7 = same.mean(axis=1)
        self.s7 = same.std(axis=1, ddof=1)
        day = _stack_shifts(yh, 1, 24)
        self.last24_total = day.sum(axis=1)
        self.last24_peak = day.max(axis=1)
        self.week_daily_mean = _stack_shifts(yh, 1, 168).sum(axis=1) / 7
        prev_m7 = np.r_[np.full(24, np.nan), self.m7[:-24]]  # média da mesma hora nos 7 dias anteriores
        self.anom = yh - prev_m7
        self.anom3 = _stack_shifts(self.anom, 1, 3).mean(axis=1)
        # índice da origem: últimas 3 h / mesmas 3 h nos 7 dias anteriores (só com sol relevante)
        num = _stack_shifts(yh, 1, 3).sum(axis=1)
        den = _stack_shifts(prev_m7, 1, 3).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.index = np.where(den > 0.15, np.clip(num / den, 0.0, 2.0), 1.0)
        self.index[np.isnan(num) | np.isnan(den)] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            self.ratio = np.where(self.week_daily_mean > 1e-6, self.last24_total / self.week_daily_mean - 1, 0.0)
        hours = idx.hour.to_numpy()
        self.hour_sin, self.hour_cos = np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24)

        self.target_cols = list(dict.fromkeys(config.MODEL_WEATHER_COLS + CALENDAR_FEATURE_COLS + TARGET_INFO_COLS))
        self.target_values = {c: timeline[c].to_numpy(dtype=float) for c in self.target_cols}

    def positions(self, stamps):
        pos = ((pd.DatetimeIndex(stamps) - self.t0) / pd.Timedelta(hours=1)).to_numpy()
        return pos.astype(np.int64)

    def build(self, origins, set_name=""):
        """DataFrame com uma linha por (origem, h), ordenado por origem e h (168 linhas por origem)."""
        H = config.HORIZON_HOURS
        h = np.arange(1, H + 1)
        d = -(-h // 24)                                       # ⌈h/24⌉: dias até a mesma hora conhecida
        po = self.positions(origins)
        if po.min() < 24 * 15 or po.max() + H >= self.n:
            raise ValueError("origens fora da linha do tempo (aquecimento ou fim dos dados)")
        pt = po[:, None] + h[None, :]
        known = pt - 24 * d[None, :]                          # <= origem
        f32 = np.float32
        cols = {
            "origin": np.repeat(pd.DatetimeIndex(origins).values, H),
            "target": (self.t0 + pd.to_timedelta(pt.ravel(), unit="h")).values,
            "horizon_h": np.tile(h, len(po)).astype(np.int16),
            "lead_day": np.tile(d, len(po)).astype(np.int8),
        }
        for c in self.target_cols:
            cols[c] = self.target_values[c][pt].ravel().astype(f32)
        cols["lag_sameh"] = self.yh[known].ravel().astype(f32)
        cols["lag_sameh2"] = self.yh[known - 24].ravel().astype(f32)
        cols["lag_week"] = self.yh[pt - H].ravel().astype(f32)
        cols["lag_mean7"] = self.m7[known].ravel().astype(f32)
        cols["lag_std7"] = self.s7[known].ravel().astype(f32)
        cols["pers_index"] = (self.m7[known] * self.index[po][:, None]).ravel().astype(f32)
        for name, arr in (("orig_y", self.yh), ("orig_anom", self.anom), ("orig_anom3", self.anom3),
                          ("orig_index", self.index),
                          ("last24_total", self.last24_total), ("last24_peak", self.last24_peak),
                          ("week_daily_mean", self.week_daily_mean), ("last24_ratio", self.ratio),
                          ("orig_hour_sin", self.hour_sin), ("orig_hour_cos", self.hour_cos)):
            cols[name] = np.repeat(arr[po], H).astype(f32)
        out = pd.DataFrame(cols)
        out["naive_week"] = out["lag_week"]
        if set_name:
            out["set"] = set_name
        return out


def load_raw_series():
    """Série horária desde (início do treino - aquecimento)."""
    y = load_production()
    start = config.TRAIN_START - pd.Timedelta(days=WARMUP_DAYS)
    y = y[y.index >= start]
    logger.info(f"Série de geração: {len(y):,} horas ({y.index.min()} -> {y.index.max()})")
    return y
