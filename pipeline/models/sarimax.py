"""SARIMAX horário com sazonalidade diária (s = 24) e radiação/temperatura como exógenas.

No experimento sem_meteo, SARIMAX_EXOG é vazio e o modelo vira um SARIMA puro (só a própria série).

Ajuste: parâmetros estimados nos últimos SARIMAX_FIT_DAYS dias de horas-alvo do conjunto de ajuste
(horas outlier viram NaN — o filtro de Kalman trata como faltantes, ou seja, são removidas).

Previsão em janela móvel: com os parâmetros fixos, o filtro de Kalman roda UMA vez sobre a linha do
tempo (de SARIMAX_FILTER_DAYS dias antes da primeira origem até a última hora-alvo). O estado
filtrado a_{o|o} em cada origem usa só a geração até o; a previsão de h passos é
    a_{o+h|o} = c + T a_{o+h-1|o},   ŷ_{o+h} = d_{o+h} + Z a_{o+h|o},
com d_{o+h} = exógenas(o+h)·β (dados meteorológicos observados da hora-alvo). É exatamente o `forecast` do
statsmodels a partir de cada origem, vetorizado para milhares de origens.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config
from ..utils import logger
from .base import BaseModel


class SARIMAXModel(BaseModel):
    name = "SARIMAX"
    tunable = False

    def fit(self, train, val=None, history=None):
        end = train["target"].max()
        window = history.loc[end - pd.Timedelta(days=config.SARIMAX_FIT_DAYS) + pd.Timedelta(hours=1):end]
        endog = window["y_hist"].where(window["weight"] > 0)
        exog = window[config.SARIMAX_EXOG]
        self.exog_mean, self.exog_std = exog.mean(), exog.std() + 1e-6
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = SARIMAX(endog.asfreq("h"), exog=self._exog(exog),
                               order=config.SARIMAX_ORDER, seasonal_order=config.SARIMAX_SEASONAL_ORDER,
                               trend="c", enforce_stationarity=False, enforce_invertibility=False
                               ).fit(disp=False, maxiter=200)
        logger.info(f"    SARIMAX AIC={self.res.aic:.1f} BIC={self.res.bic:.1f} (n={len(window)}, até {end})")
        return self

    def _exog(self, exog):
        """Exógenas padronizadas em grade horária, ou None quando não há dados meteorológicos (SARIMA)."""
        if not config.SARIMAX_EXOG:
            return None
        return ((exog - self.exog_mean) / self.exog_std).asfreq("h")

    def predict(self, df, history):
        H = config.HORIZON_HOURS
        origins = pd.DatetimeIndex(df["origin"].drop_duplicates())
        span = history.loc[origins.min() - pd.Timedelta(days=config.SARIMAX_FILTER_DAYS):
                           origins.max() + pd.Timedelta(hours=H)]
        # geração depois da última origem não entra: o filtro só é lido até as origens
        endog = span["y_hist"].where(span.index <= origins.max())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fr = self.res.apply(endog.asfreq("h"), exog=self._exog(span[config.SARIMAX_EXOG])).filter_results
        T, Z = fr.transition[:, :, 0], fr.design[0, :, 0]
        c, d = fr.state_intercept, fr.obs_intercept[0]
        if len(d) == 1:                                                 # sem exógenas: intercepto fixo
            d = np.full(len(span), d[0])
        pos = span.index.get_indexer(origins)
        a = fr.filtered_state[:, pos]                                   # (estados, origens)
        out = np.empty((len(origins), H))
        for h in range(1, H + 1):
            ci = c[:, pos + h] if c.shape[1] > 1 else c[:, [0]]
            a = ci + T @ a
            out[:, h - 1] = d[pos + h] + Z @ a
        pred = pd.DataFrame(out, index=origins, columns=range(1, H + 1)).stack()
        return pred.reindex(pd.MultiIndex.from_arrays([df["origin"], df["horizon_h"].astype(int)])).to_numpy()

    def extra_outputs(self):
        return {"summary": str(self.res.summary()), "aic": self.res.aic, "bic": self.res.bic,
                "params": self.res.params.to_dict()}
