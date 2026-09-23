"""SVR com kernel RBF (scikit-learn, CPU — não há SVR em GPU nas dependências do projeto).

O custo do SVR cresce com o quadrado do nº de amostras, e as amostras em janela móvel são centenas
de milhares: o ajuste usa uma amostra aleatória de SVR_MAX_TRAIN linhas (origem, h) sem outliers.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .. import config
from ..features import FEATURE_COLS
from .base import BaseModel

PREDICT_CHUNK = 200_000


class SVRModel(BaseModel):
    name = "SVR"

    def fit(self, train, val=None, history=None):
        X, y = self.xy(train)
        if len(X) > config.SVR_MAX_TRAIN:
            idx = np.random.default_rng(config.SEED).choice(len(X), config.SVR_MAX_TRAIN, replace=False)
            X, y = X[idx], y[idx]
        self.n_train = len(X)
        svr = SVR(kernel="rbf", C=self.params["C"], epsilon=self.params["epsilon"],
                  gamma=self.params["gamma"], cache_size=4000)
        self.model = make_pipeline(StandardScaler(), svr).fit(X, y)
        return self

    def predict(self, df, history):
        X = df[FEATURE_COLS].to_numpy()
        return np.concatenate([self.model.predict(X[i:i + PREDICT_CHUNK]) for i in range(0, len(X), PREDICT_CHUNK)])

    def extra_outputs(self):
        return {"n_support_vectors": int(self.model[-1].support_.shape[0]), "n_train": self.n_train}
