"""Etapa 4: tratamento de outliers (somente no treino).

Dois critérios combinados, ambos ajustados/aplicados apenas às horas de treino:
  1. regras físicas: geração acima de OUTLIER_MAX_Y_NORM × capacidade, ou geração relevante
     em horário noturno (NIGHT_HOURS, noite o ano todo no Brasil; a radiação adiantada 2 h não
     serve para isso porque zera às 6 a 7 h, quando já há geração);
  2. IsolationForest sobre (y_norm, radiação, hora do dia, dia do ano), pega horas em que a
     geração é incoerente com os dados meteorológicos e a sazonalidade (ex.: cortes de
     geração/curtailment,
     falhas de medição).

As horas marcadas são removidas das amostras de treino. Para manter a grade horária contínua
usada pelos lags, o valor delas na série-histórico é substituído pela mesma hora do dia
anterior. Holdout e teste não
são tocados.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from . import config
from .utils import logger

NIGHT_HOURS = [20, 21, 22, 23, 0, 1, 2, 3]
ISO_FEATURES = ["y_norm", "shortwave_radiation", "direct_radiation", "diffuse_radiation",
                "hour_sin1", "hour_cos1", "year_sin1", "year_cos1"]


def detect_outliers(train_df):
    """Retorna DataFrame (índice do treino) com colunas is_outlier, reason, iso_score."""
    df = train_df[ISO_FEATURES].dropna()

    rule_high = df["y_norm"] > config.OUTLIER_MAX_Y_NORM
    rule_night = (df["y_norm"] > config.OUTLIER_NIGHT_Y_NORM) & df.index.hour.isin(NIGHT_HOURS)

    X = StandardScaler().fit_transform(df[ISO_FEATURES])
    iso = IsolationForest(n_estimators=300, contamination=config.OUTLIER_CONTAMINATION,
                          random_state=config.SEED, n_jobs=-1)
    iso_flag = iso.fit_predict(X) == -1
    score = -iso.score_samples(X)

    reason = np.select([rule_high, rule_night, iso_flag],
                       ["acima_da_capacidade", "geracao_noturna", "isolation_forest"], default="")
    out = pd.DataFrame({"is_outlier": reason != "", "reason": reason, "iso_score": score}, index=df.index)
    out = out.reindex(train_df.index)
    out["is_outlier"] = out["is_outlier"].fillna(False).astype(bool)
    out["reason"] = out["reason"].fillna("")

    n = int(out["is_outlier"].sum())
    logger.info(f"Outliers no treino: {n:,} de {len(out):,} horas ({100 * n / len(out):.2f}%)")
    for r, c in out.loc[out["is_outlier"], "reason"].value_counts().items():
        logger.info(f"    {r}: {c:,}")
    return out


def clean_series(y, outlier_index):
    """Substitui as horas outlier pela mesma hora do dia anterior (só para a série-histórico).

    A substituição só usa valores anteriores à hora substituída, para que nenhuma origem leia, no
    histórico, um valor construído com geração posterior a ela (a interpolação linear usaria a
    hora seguinte). Horas outlier consecutivas em dias seguidos herdam o valor já substituído; sem
    dia anterior disponível, repete o último valor válido.
    """
    clean = y.copy()
    day = pd.Timedelta(days=1)
    for t in pd.DatetimeIndex(outlier_index).sort_values():
        prev = clean.get(t - day, np.nan)
        clean.loc[t] = prev if pd.notna(prev) else clean.loc[:t - pd.Timedelta(hours=1)].dropna().iloc[-1]
    return clean
