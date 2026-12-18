from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# capacidade instalada proxy: quantil 0.995 móvel de 90 dias (causal) — mesma lógica de
# testes/prediction_week.ipynb (quantil expandido subestima quando a capacidade cresce rápido)
Q_WINDOW_H, Q_QUANTILE = 24 * 90, 0.995

# corr geração x radiação sobe de ~0.82 pra ~0.93 adiantando a radiação em 2h (ver
# testes/pipeline.py, COVARIATE_LEAD_H) — mesma correção aplicada aqui
WEATHER_LEAD_HOURS = 2

OUTLIER_CONTAMINATION = 0.01

WEATHER_COLS = ["shortwave_radiation", "direct_radiation", "diffuse_radiation",
                "direct_normal_irradiance", "sunshine_duration",
                "et0_fao_evapotranspiration", "temperature", "is_day"]

CALENDAR_FEATURE_COLS = (
    [f"year_sin{k}" for k in (1, 2, 3)] + [f"year_cos{k}" for k in (1, 2, 3)]
    + [f"hour_sin{k}" for k in (1, 2, 3)] + [f"hour_cos{k}" for k in (1, 2, 3)]
    + ["dow_sin", "dow_cos", "is_sat", "is_sun"]
)

LAG_COLS = ["lag1", "lag2", "lag7", "lag_week_mean", "lag_week_std",
            "day_total_prev", "day_peak_prev", "week_total_mean"]

# NOTA METODOLÓGICA: o treino usa os dados meteorológicos REALMENTE observados (Open-Meteo histórico) em vez de
# arquivar a previsão emitida h dias antes de cada hora (como fazia testes/prediction_week.ipynb
# com weather_forecast_horizons_full.csv) — essa API não está disponível aqui. É a mesma
# simplificação já usada em testes/pipeline.py pro conjunto por-planta. Só `forecast.py` (semana
# seguinte, de fato futura) usa previsão real, buscada ao vivo na API de forecast do Open-Meteo.


class FeatureBuilder:
    def __init__(self, solar_path="data/solar/ons_solar.parquet", weather_dir="data/weather"):
        self.solar_path = Path(solar_path)
        self.weather_dir = Path(weather_dir)

    def load_production(self):
        if not self.solar_path.exists():
            from data import ONSDataPipeline  # import tardio: evita import circular no topo
            ONSDataPipeline(base_dir=self.solar_path.parent.parent).run()
        df = pd.read_parquet(self.solar_path, columns=["din_instante", "val_geracao"])
        y = df.groupby("din_instante")["val_geracao"].sum().rename("y").sort_index()
        y.index.name = "timestamp"
        return y.asfreq("h").fillna(0.0)

    def load_weather(self, extra_path=None):
        hist_path = self.weather_dir / "historical.parquet"
        if not hist_path.exists():
            from weather import WeatherDataPipeline  # import tardio: evita import circular no topo
            start = self.load_production().index.min().strftime("%Y-%m-%d")
            WeatherDataPipeline(base_dir=self.weather_dir.parent).run(start_date=start)
        hist = pd.read_parquet(hist_path)
        if extra_path is not None and Path(extra_path).exists():
            extra = pd.read_parquet(extra_path)
            hist = pd.concat([hist, extra]).sort_index()
            hist = hist[~hist.index.duplicated(keep="last")]
        out = hist[WEATHER_COLS].copy()
        # Open-Meteo rotula em h a média de h-1->h; a geração reage ~2h depois da radiação medida
        out.index = out.index + pd.Timedelta(hours=WEATHER_LEAD_HOURS)
        return out

    @staticmethod
    def add_calendar_features(df):
        idx = df.index
        year_start = idx.to_period("Y").start_time
        year_hour = (idx - year_start).total_seconds() / 3600
        hours_in_year = np.where(idx.is_leap_year, 366, 365) * 24
        out = df.copy()
        for k in (1, 2, 3):
            out[f"year_sin{k}"] = np.sin(k * 2 * np.pi * year_hour / hours_in_year)
            out[f"year_cos{k}"] = np.cos(k * 2 * np.pi * year_hour / hours_in_year)
            out[f"hour_sin{k}"] = np.sin(k * 2 * np.pi * idx.hour / 24)
            out[f"hour_cos{k}"] = np.cos(k * 2 * np.pi * idx.hour / 24)
        out["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
        out["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
        out["is_sat"] = (idx.dayofweek == 5).astype(int)
        out["is_sun"] = (idx.dayofweek == 6).astype(int)
        return out

    @staticmethod
    def add_capacity_proxy(df):
        out = df.copy()
        out["q"] = out["y"].rolling(Q_WINDOW_H, min_periods=24 * 7).quantile(Q_QUANTILE)
        out = out.dropna(subset=["q"])
        out["y_hat"] = out["y"] / out["q"]
        return out

    def build(self, forecast_weather_path=None):
        """Série nacional horária: produção + dados meteorológicos + calendário + proxy de capacidade. Sem
        limpeza de outlier nem split — depende do corte treino/holdout (`clean_outliers` abaixo,
        splits em `training.py`/`forecast.py`)."""
        y = self.load_production()
        weather = self.load_weather(extra_path=forecast_weather_path)
        df = y.to_frame().join(weather, how="left")
        df[WEATHER_COLS] = df[WEATHER_COLS].ffill(limit=6)
        df = self.add_calendar_features(df)
        df = self.add_capacity_proxy(df)
        return df.dropna(subset=["y_hat"] + WEATHER_COLS)

    @staticmethod
    def clean_outliers(df, train_mask):
        """IsolationForest ajustado SÓ no treino (nunca no holdout) sobre y_hat + harmônicos de
        ordem 1 — mesmo protocolo de testes/prediction_week.ipynb. Outlier vira ffill (não é
        removido: mantém a grade horária contínua pros lags)."""
        feature_cols = ["y_hat", "year_sin1", "year_cos1", "hour_sin1", "hour_cos1"]
        out = df.copy()
        iso = IsolationForest(n_estimators=200, contamination=OUTLIER_CONTAMINATION,
                               random_state=42, n_jobs=-1)
        iso.fit(out.loc[train_mask, feature_cols])
        is_outlier = pd.Series(False, index=out.index)
        is_outlier.loc[train_mask] = iso.predict(out.loc[train_mask, feature_cols]) == -1
        print(f"outliers marcados (só treino): {int(is_outlier.sum())} de {int(train_mask.sum())}")
        out.loc[is_outlier, "y"] = np.nan
        out["y"] = out["y"].ffill()
        out["y_hat"] = out["y"] / out["q"]
        return out


# --------------------------------------------------------------------- features de antecedência
def recency_weights(index, half_life_years=2.0):
    age = (index.max() - index).days / 365
    return (0.5 ** (age / half_life_years)).values


def lag_features_at_horizon(history, h, end=None):
    """Todas as LAG_COLS sobre `history` (y_hat) como conhecidas `h` dias antes de cada hora.
    `end` estende a grade além do fim de `history` (horas-alvo depois do corte ficam com lags do
    passado, nunca do futuro)."""
    grid = pd.date_range(history.index.min(), max(history.index.max(), end or history.index.max()), freq="h")
    s = history.reindex(grid)
    out = pd.DataFrame(index=grid)
    extra = 24 * (h - 1)
    out["lag1"] = s.shift(24 + extra)
    out["lag2"] = s.shift(48 + extra)
    out["lag7"] = s.shift(24 * 7 + extra)
    g = s.groupby(grid.hour)
    out["lag_week_mean"] = g.transform(lambda x: x.shift(h).rolling(7, min_periods=3).mean())
    out["lag_week_std"] = g.transform(lambda x: x.shift(h).rolling(7, min_periods=3).std())
    daily = s.to_frame("y_hat").resample("D").agg(day_total_prev=("y_hat", "sum"), day_peak_prev=("y_hat", "max"))
    daily["week_total_mean"] = daily["day_total_prev"].rolling(7, min_periods=3).mean()
    return out.join(daily.shift(h).reindex(grid, method="ffill"))


def add_horizon_lags(df, history):
    """Preenche LAG_COLS em `df` usando, em cada linha, a antecedência da coluna `horizon`."""
    out = df.copy()
    for c in LAG_COLS:
        out[c] = np.nan
    for h in sorted(out["horizon"].unique()):
        m = (out["horizon"] == h).values
        out.loc[m, LAG_COLS] = (lag_features_at_horizon(history, int(h), end=out.index.max())
                                 .reindex(out.index[m])[LAG_COLS].values)
    return out


def horizon_by_day(index, holdout_start, horizon_days=7):
    """Antecedência (dias) de cada hora: holdout -> dia 1..horizon_days; treino -> blocos de
    `horizon_days` dias contados pra trás a partir de `holdout_start` (mesmo protocolo week-ahead
    usado no treino, pra não desalinhar a distribuição de features treino x holdout)."""
    days_to = (index.normalize() - holdout_start).days
    return np.where(days_to >= 0, np.clip(days_to + 1, 1, horizon_days), (days_to % horizon_days) + 1)
