"""Registro dos modelos avaliados e das grades de hiperparâmetros."""
from .. import config
from .baselines import LinearModel, Persistence, RidgeModel, SeasonalNaive
from .gru import GRUModel
from .sarimax import SARIMAXModel
from .svr import SVRModel
from .xgb import XGBModel

# (classe, grade de hiperparâmetros) — grade com um só item = sem busca
MODELS = {
    "seasonal_naive": (SeasonalNaive, [{}]),
    "persistence": (Persistence, [{}]),
    "linear": (LinearModel, [{}]),
    "ridge": (RidgeModel, [{"alpha": a} for a in config.RIDGE_ALPHAS]),
    "svr": (SVRModel, config.SVR_GRID),
    "xgboost": (XGBModel, config.XGB_GRID),
    "sarimax": (SARIMAXModel, [{}]),
    "gru": (GRUModel, [{}]),
}
