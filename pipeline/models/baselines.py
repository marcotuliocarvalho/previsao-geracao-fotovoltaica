"""Referências sem parâmetros (Seasonal Naive, Persistência), Regressão Linear e Ridge."""
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_COLS
from .base import BaseModel


class SeasonalNaive(BaseModel):
    """ŷ(t) = y_norm(t - 168 h): repete a mesma hora da semana anterior (conhecida na origem para
    qualquer h <= 168). Multiplicado pela capacidade atual, absorve o crescimento do parque."""
    name = "Seasonal Naive"
    tunable = False

    def fit(self, train, val=None, history=None):
        return self

    def predict(self, df, history):
        return df["naive_week"].to_numpy(dtype=float)


class Persistence(SeasonalNaive):
    """ŷ(t) = y_norm(t - 24·⌈h/24⌉ h): a mesma hora do dia mais recente conhecida na origem.
    Para h <= 24 é o "amanhã igual a hoje"; para h = 168 coincide com o Seasonal Naive."""
    name = "Persistência"

    def predict(self, df, history):
        return df["lag_sameh"].to_numpy(dtype=float)


class LinearModel(BaseModel):
    name = "Regressão Linear"
    tunable = False

    def fit(self, train, val=None, history=None):
        X, y = self.xy(train)
        self.model = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
        return self

    def predict(self, df, history):
        return self.model.predict(df[FEATURE_COLS].values)

    def extra_outputs(self):
        coef = self.model[-1].coef_
        return {"coefficients": {c: round(float(v), 6) for c, v in zip(FEATURE_COLS, coef)}}


class RidgeModel(LinearModel):
    name = "Ridge"
    tunable = True

    def fit(self, train, val=None, history=None):
        X, y = self.xy(train)
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.params["alpha"])).fit(X, y)
        return self
