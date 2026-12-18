"""GRU (PyTorch, GPU quando disponível).

Cada amostra é uma origem: sequência das 168 horas-alvo × features (dados meteorológicos observados da hora-alvo,
calendário, antecedência, lags e estado da série conhecidos na origem). A GRU bidirecional percorre
a semana prevista e emite y_norm em cada hora — aprende o formato dos perfis diários e a perda de
informação com a antecedência de forma conjunta. A bidirecionalidade é legítima porque as entradas
são todas conhecidas na origem (nenhum valor-alvo entra na sequência).

Horas outlier do treino ficam com peso 0 na perda (equivale a removê-las das amostras sem
quebrar a sequência de 168 h).

Limitação conhecida: o erro sobe nas pontas da sequência (h = 1 e h = 168), onde uma das direções
da GRU ainda não acumulou contexto. Padding replicado e atalho linear por passo foram testados e
pioraram o erro médio no holdout, por isso ficaram de fora.
"""
import numpy as np
import torch
from torch import nn

from .. import config
from ..features import FEATURE_COLS
from ..utils import logger
from .base import BaseModel


def to_seqs(df):
    """Amostras (origem, h) ordenadas -> tensores (origens, 168, features)."""
    H = config.HORIZON_HOURS
    if len(df) % H or not (df["horizon_h"].to_numpy().reshape(-1, H) == np.arange(1, H + 1)).all():
        raise ValueError("amostras fora da ordem (origem, h = 1..168)")
    n = len(df) // H
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32).reshape(n, H, -1)
    y = df["y_norm"].to_numpy(dtype=np.float32).reshape(n, H)
    w = (df["weight"].to_numpy(dtype=np.float32) if "weight" in df else np.ones(len(df), np.float32)).reshape(n, H)
    return X, y, w


class GRUNet(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout, bidirectional):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Linear(out_dim, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(h).squeeze(-1)


class GRUModel(BaseModel):
    name = "GRU"
    uses_gpu = True

    def __init__(self, **params):
        super().__init__(**{**config.GRU_PARAMS, **params})
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _scale(self, X):
        return (X - self.mean) / self.std

    def fit(self, train, val=None, history=None):
        p = self.params
        torch.manual_seed(config.SEED)
        X, y, w = to_seqs(train)
        valid = w.reshape(-1, ) > 0
        flat = X.reshape(-1, X.shape[-1])[valid]
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-6

        Xt = torch.tensor(self._scale(X), device=self.device)
        yt, wt = torch.tensor(y, device=self.device), torch.tensor(w, device=self.device)
        if val is not None:
            Xv, yv, wv = to_seqs(val)
            Xv = torch.tensor(self._scale(Xv), device=self.device)
            yv, wv = torch.tensor(yv, device=self.device), torch.tensor(wv, device=self.device)

        self.net = GRUNet(X.shape[-1], p["hidden_size"], p["num_layers"], p["dropout"], p["bidirectional"]).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(p["patience"] // 3, 2))
        gen = torch.Generator(device="cpu").manual_seed(config.SEED)

        epochs = p.get("epochs", p["max_epochs"])
        self.history = {"train_loss": [], "val_loss": []}
        best, best_state, self.best_epoch, wait = np.inf, None, epochs, 0
        for epoch in range(1, epochs + 1):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=gen).to(self.device)
            total = 0.0
            for i in range(0, len(Xt), p["batch_size"]):
                idx = perm[i:i + p["batch_size"]]
                loss = self._loss(self.net(Xt[idx]), yt[idx], wt[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(idx)
            self.history["train_loss"].append(total / len(Xt))

            if val is None:
                continue
            self.net.eval()
            with torch.no_grad():
                vloss = self._loss(self._forward_batched(Xv), yv, wv).item()
            self.history["val_loss"].append(vloss)
            sched.step(vloss)
            if vloss < best - 1e-6:
                best, wait, self.best_epoch = vloss, 0, epoch
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
            if epoch % 10 == 0 or epoch == 1:
                logger.info(f"    GRU época {epoch:3d}: treino={self.history['train_loss'][-1]:.5f} val={vloss:.5f}")
            if wait >= p["patience"]:
                logger.info(f"    GRU early stopping na época {epoch} (melhor: {self.best_epoch}, val={best:.5f})")
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @staticmethod
    def _loss(pred, y, w):
        return (w * (pred - y) ** 2).sum() / w.sum().clamp(min=1.0)

    def _forward_batched(self, X, batch=512):
        return torch.cat([self.net(X[i:i + batch]) for i in range(0, len(X), batch)])

    def predict(self, df, history):
        X, _, _ = to_seqs(df)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                xb = torch.tensor(self._scale(X[i:i + 512]), device=self.device)
                out.append(self.net(xb).cpu().numpy())
        return np.concatenate(out).reshape(-1)

    def refit_params(self):
        return {**self.params, "epochs": int(self.best_epoch)}

    def extra_outputs(self):
        return {"history": self.history, "best_epoch": self.best_epoch,
                "n_parameters": sum(p.numel() for p in self.net.parameters())}
