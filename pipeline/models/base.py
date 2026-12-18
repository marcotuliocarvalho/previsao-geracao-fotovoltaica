"""Interface comum dos modelos.

Todos os modelos trabalham na escala normalizada (y_norm). Contrato:

    model = Model(**params)
    model.fit(train, val=None, history=None)  # train/val: amostras (origem, h) com FEATURE_COLS, y_norm, weight
    model.predict(df, history)                # -> np.ndarray de y_norm previsto para as linhas de df

As amostras vêm ordenadas por origem e antecedência (168 linhas por origem). `weight` = 0 marca
horas-alvo de treino removidas como outlier. `history` é a linha do tempo horária inteira com
`y_hist` (y_norm: treino limpo + holdout/teste brutos), `weight` e os dados meteorológicos — usada só pelo SARIMAX,
que filtra a própria série até cada origem.

`val` serve para early stopping (XGBoost, GRU). Depois do ajuste, `refit_params()` devolve os
parâmetros para re-treinar em treino+holdout sem validação (ex.: nº de árvores/épocas ótimo).
"""
from ..features import FEATURE_COLS


class BaseModel:
    name = "base"
    uses_gpu = False
    tunable = True

    def __init__(self, **params):
        self.params = params

    @staticmethod
    def xy(df, drop_outliers=True):
        if drop_outliers and "weight" in df:
            df = df[df["weight"] > 0]
        return df[FEATURE_COLS].values, df["y_norm"].values

    def fit(self, train, val=None, history=None):
        raise NotImplementedError

    def predict(self, df, history):
        raise NotImplementedError

    def refit_params(self):
        return dict(self.params)

    def extra_outputs(self):
        """Artefatos opcionais para análise (importâncias, curvas de treino, ...)."""
        return {}
