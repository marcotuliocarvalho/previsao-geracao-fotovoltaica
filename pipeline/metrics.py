"""Métricas de erro e teste de Diebold-Mariano.

Métricas em MW (escala original) e normalizadas pela capacidade estimada média do período.
MAPE só faz sentido com geração relevante: calculado nas horas com y > 5% da capacidade.
"""
import numpy as np
import pandas as pd
from scipy import stats

DAYLIGHT_THRESHOLD = 0.05


def compute_metrics(y_true, y_pred, cap):
    y_true, y_pred, cap = map(np.asarray, (y_true, y_pred, cap))
    err = y_pred - y_true
    day = y_true > DAYLIGHT_THRESHOLD * cap
    mean_cap = cap.mean()
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE_MW": np.mean(np.abs(err)),
        "RMSE_MW": np.sqrt(np.mean(err ** 2)),
        "MBE_MW": np.mean(err),
        "nMAE_%": 100 * np.mean(np.abs(err)) / mean_cap,
        "nRMSE_%": 100 * np.sqrt(np.mean(err ** 2)) / mean_cap,
        "MAPE_dia_%": 100 * np.mean(np.abs(err[day]) / y_true[day]),
        "RMSE_dia_MW": np.sqrt(np.mean(err[day] ** 2)),
        "R2": 1 - ss_res / ss_tot,
        "erro_energia_diaria_%": 100 * (y_pred.sum() - y_true.sum()) / y_true.sum(),
        "n_horas": len(y_true),
    }


def daily_loss(err, origin, power=2):
    """Perda média por dia de origem (24 origens × 168 h por dia)."""
    return pd.Series(np.abs(np.asarray(err, dtype=float)) ** power,
                     index=pd.DatetimeIndex(origin)).groupby(level=0).mean().resample("D").mean().dropna()


def diebold_mariano(e1, e2, origin, power=2, lag=None):
    """Teste DM (com correção de Harvey-Leybourne-Newbold) sobre perdas por DIA DE ORIGEM.

    As perdas de todas as previsões emitidas no mesmo dia são agregadas; como previsões emitidas
    até 7 dias antes compartilham horas-alvo, a variância usa Newey-West com defasagem DM_LAG_DAYS.
    H0: mesma acurácia. Estatística negativa => modelo 1 melhor.
    """
    from . import config
    lag = config.DM_LAG_DAYS if lag is None else lag
    d = daily_loss(e1, origin, power) - daily_loss(e2, origin, power)
    n = len(d)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:].values * dc[:n - k].values) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = d.mean() / np.sqrt(var / n)
    h = 1
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return stat, p


def block_bootstrap_nrmse(err, cap, origin, n_boot=None, block_days=None, seed=42):
    """IC de 95% do nRMSE por bootstrap em blocos de dias de origem consecutivos.

    Cada dia de origem contribui com sua soma de erros² e sua soma de capacidade; reamostrar blocos
    de `block_days` dias preserva a dependência entre previsões vizinhas.
    """
    from . import config
    n_boot = config.BOOTSTRAP_SAMPLES if n_boot is None else n_boot
    block_days = config.BOOTSTRAP_BLOCK_DAYS if block_days is None else block_days
    day = pd.DatetimeIndex(origin).normalize()
    g = pd.DataFrame({"sq": np.asarray(err, float) ** 2, "cap": np.asarray(cap, float), "n": 1.0}).groupby(day).sum()
    sq, capsum, cnt = (g[c].to_numpy() for c in ("sq", "cap", "n"))
    n = len(g)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_days))
    starts = rng.integers(0, n - block_days + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_days)).reshape(n_boot, -1)[:, :n]
    rmse = np.sqrt(sq[idx].sum(1) / cnt[idx].sum(1))
    nrmse = 100 * rmse / (capsum[idx].sum(1) / cnt[idx].sum(1))
    return np.percentile(nrmse, [2.5, 97.5])
