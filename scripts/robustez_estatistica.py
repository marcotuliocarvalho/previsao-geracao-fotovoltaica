"""Robustez estatística das comparações (lê os resultados salvos; não re-treina).

    python scripts/robustez_estatistica.py

Para o experimento com dados meteorológicos, no holdout e no teste:
  * diferença de nRMSE entre pares de modelos com IC 95% por bootstrap em blocos de 7 dias de origem
    (mesmos blocos para os dois modelos, então o IC é da diferença pareada);
  * p-valores de Diebold-Mariano corrigidos por Holm para as comparações múltiplas;
  * estabilidade da ordem: em quantos meses do teste cada modelo teve o menor nRMSE e a posição média;
  * comparação treino x holdout x teste (sobreajuste).

Gera results/robustez/estatistica_*.csv e imprime um resumo.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import os

os.environ.setdefault("EXPERIMENTO", "com_meteo")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import config  # noqa: E402
from pipeline.analysis import model_names  # noqa: E402

OUT = config.RESULTS_DIR / "robustez"
SETS = ("holdout", "test")


def holm(pvals):
    """Correção de Holm-Bonferroni (dicionário par -> p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def daily_sums(p, models):
    day = p["origin"].dt.normalize()
    cols = {"n": np.ones(len(p)), "cap": p["cap"].to_numpy(float)}
    y = p["y"].to_numpy(float)
    for m in models:
        cols[m] = (p[m].to_numpy(float) - y) ** 2
    return pd.DataFrame(cols).groupby(day.values).sum()


def paired_bootstrap(g, a, b, n_boot=1000, block=7, seed=0):
    rng = np.random.default_rng(seed)
    n = len(g)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    cnt, cap = g["n"].to_numpy()[idx].sum(1), g["cap"].to_numpy()[idx].sum(1)

    def nrmse(m, ix=None):
        sq = g[m].to_numpy()
        if ix is None:
            return 100 * np.sqrt(sq.sum() / g["n"].sum()) / (g["cap"].sum() / g["n"].sum())
        return 100 * np.sqrt(sq[ix].sum(1) / cnt) / (cap / cnt)

    diff = nrmse(a, idx) - nrmse(b, idx)
    return nrmse(a) - nrmse(b), *np.percentile(diff, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "com_meteo" / "outputs"
    pred = pd.read_parquet(out / "predictions.parquet")
    metrics = pd.read_csv(out / "metrics.csv")

    rows = []
    for s in SETS:
        p = pred[pred["set"] == s]
        models = model_names(p)
        g = daily_sums(p, models)
        pv = pd.read_csv(out / f"diebold_mariano_pvalue_{s}.csv", index_col=0)
        st = pd.read_csv(out / f"diebold_mariano_stat_{s}.csv", index_col=0)
        pairs = {(a, b): pv.loc[a, b] for i, a in enumerate(models) for b in models[i + 1:]}
        adj = holm(pairs)
        for (a, b), p_raw in pairs.items():
            d, lo, hi = paired_bootstrap(g, a, b)
            rows.append({"set": s, "modelo_a": a, "modelo_b": b, "dif_nRMSE_pp": d, "IC95_inf": lo, "IC95_sup": hi,
                         "DM_stat": st.loc[a, b], "p_DM": p_raw, "p_Holm": adj[(a, b)]})
    pairs_df = pd.DataFrame(rows)
    pairs_df.to_csv(OUT / "estatistica_pares.csv", index=False, float_format="%.4f")

    # estabilidade da ordem por mês do teste
    p = pred[pred["set"] == "test"]
    models = model_names(p)
    month = p["target"].dt.to_period("M").astype(str)
    y = p["y"].to_numpy(float)
    rmse = pd.DataFrame({m: (p[m].to_numpy(float) - y) ** 2 for m in models}).groupby(month.values).mean() ** 0.5
    ranks = rmse.rank(axis=1)
    stab = pd.DataFrame({"meses_em_1o": (ranks == 1).sum(), "posicao_media": ranks.mean(),
                         "pior_posicao": ranks.max()}).sort_values("posicao_media")
    stab.to_csv(OUT / "estatistica_ordem_mensal_teste.csv", float_format="%.2f")

    over = metrics.pivot(index="model", columns="set", values="nRMSE_%")[["train", "holdout", "test"]]
    over.to_csv(OUT / "estatistica_treino_holdout_teste.csv", float_format="%.3f")

    pd.set_option("display.width", 200)
    print(pairs_df.round(4).to_string(index=False))
    print(stab.to_string())
    print(over.round(3).to_string())


if __name__ == "__main__":
    main()
