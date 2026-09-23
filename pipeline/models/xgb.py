"""XGBoost (GPU via device="cuda" quando disponível)."""
import xgboost as xgb

from .. import config
from ..features import FEATURE_COLS
from ..utils import gpu_available
from .base import BaseModel


class XGBModel(BaseModel):
    name = "XGBoost"
    uses_gpu = True

    def fit(self, train, val=None, history=None):
        X, y = self.xy(train)
        params = dict(self.params)
        n_estimators = params.pop("n_estimators", config.XGB_MAX_ROUNDS)
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            objective="reg:squarederror",
            tree_method="hist",
            device="cuda" if gpu_available() else "cpu",
            random_state=config.SEED,
            early_stopping_rounds=config.XGB_EARLY_STOPPING if val is not None else None,
            **params,
        )
        eval_set = [(X, y)]
        if val is not None:
            eval_set.append(self.xy(val, drop_outliers=False))
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        self.best_iteration = getattr(self.model, "best_iteration", None) if val is not None else n_estimators - 1
        return self

    def predict(self, df, history):
        return self.model.predict(df[FEATURE_COLS].values)

    def refit_params(self):
        return {**self.params, "n_estimators": int(self.best_iteration) + 1}

    def extra_outputs(self):
        booster = self.model.get_booster()
        gain = booster.get_score(importance_type="gain")
        names = {f"f{i}": c for i, c in enumerate(FEATURE_COLS)}
        return {
            "importance_gain": {names.get(k, k): v for k, v in gain.items()},
            "best_iteration": self.best_iteration,
            "evals_result": self.model.evals_result(),
        }
