"""Etapa 7 — análises da previsão em janela móvel (origem a cada hora, alvo a 1..168 h).

Tabelas geradas em results/<experimento>/outputs/ (holdout e teste):
  error_by_<chave>_<set>.csv        MAE/RMSE/nMAE/nRMSE por antecedência em horas (horizon_h), dia de
                                    antecedência (lead_day), hora do alvo (hour), hora da origem
                                    (origin_hour) e mês do alvo (month)
  error_origin_hour_x_lead_day_<set>.csv   nRMSE por hora da origem × dia de antecedência
  skill_vs_naive.csv                skill de RMSE/MAE vs Seasonal Naive (geral)
  skill_by_horizon_<set>.csv        skill de RMSE vs Seasonal Naive por antecedência (h)
  metrics_ci.csv                    nRMSE com IC 95% (bootstrap em blocos de dias de origem)
  diebold_mariano_*_<set>.csv       teste DM entre pares de modelos (perda por dia de origem)
  revision_<set>.csv                revisão média da previsão de uma mesma hora entre origens
                                    consecutivas (estabilidade)
  daily_energy_error_by_lead_<set>.csv     erro da energia diária por dia de antecedência
                                    (origens às 23 h = boletim diário)
  daily_energy_test_GWh.csv         energia diária do teste prevista na véspera (origem 23 h)
"""
import numpy as np
import pandas as pd

from . import config
from .metrics import block_bootstrap_nrmse, diebold_mariano
from .utils import logger

NAIVE = "Seasonal Naive"
INFO_COLS = {"origin", "target", "horizon_h", "lead_day", "y", "cap", "y_norm", "shortwave_radiation", "set"}
EVAL_SETS = ("holdout", "test")


def model_names(predictions):
    return [c for c in predictions.columns if c not in INFO_COLS]


def subset(predictions, set_name):
    return predictions[predictions["set"] == set_name]


def group_keys(p, by):
    if by == "horizon_h":
        return p["horizon_h"].to_numpy()
    if by == "lead_day":
        return p["lead_day"].to_numpy()
    if by == "hour":
        return p["target"].dt.hour.to_numpy()
    if by == "origin_hour":
        return p["origin"].dt.hour.to_numpy()
    if by == "month":
        return p["target"].dt.to_period("M").astype(str).to_numpy()
    raise ValueError(by)


def grouped_error(p, by):
    """Erro por grupo; `by` é uma chave ou lista de chaves de group_keys."""
    by = [by] if isinstance(by, str) else list(by)
    keys = {b: group_keys(p, b) for b in by}
    y, cap = p["y"].to_numpy(float), p["cap"].to_numpy(float)
    rows = []
    for m in model_names(p):
        err = p[m].to_numpy(float) - y
        g = pd.DataFrame({**keys, "abs": np.abs(err), "sq": err ** 2, "cap": cap}).groupby(by)
        agg = g.agg(MAE_MW=("abs", "mean"), MSE=("sq", "mean"), cap=("cap", "mean"), n=("abs", "size"))
        agg["RMSE_MW"] = np.sqrt(agg.pop("MSE"))
        cap_mean = agg.pop("cap")
        agg["nMAE_%"] = 100 * agg["MAE_MW"] / cap_mean
        agg["nRMSE_%"] = 100 * agg["RMSE_MW"] / cap_mean
        agg["model"] = m
        rows.append(agg.reset_index())
    return pd.concat(rows, ignore_index=True)


def skill_scores(metrics):
    out = []
    for s, g in metrics.groupby("set"):
        if NAIVE not in g["model"].values:
            continue
        ref = g.loc[g["model"] == NAIVE].iloc[0]
        for _, r in g.iterrows():
            out.append({"set": s, "model": r["model"],
                        "skill_RMSE_%": 100 * (1 - r["RMSE_MW"] / ref["RMSE_MW"]),
                        "skill_MAE_%": 100 * (1 - r["MAE_MW"] / ref["MAE_MW"])})
    return pd.DataFrame(out)


def skill_by(table, by):
    """Skill de RMSE vs Seasonal Naive dentro de cada grupo de `table` (saída de grouped_error)."""
    ref = table[table["model"] == NAIVE].set_index(by)["RMSE_MW"]
    t = table.copy()
    t["skill_RMSE_%"] = 100 * (1 - t["RMSE_MW"] / t[by].map(ref))
    return t[[by, "model", "skill_RMSE_%"]]


def dm_matrix(p):
    names = model_names(p)
    stat = pd.DataFrame(np.nan, index=names, columns=names)
    pval = stat.copy()
    y, origin = p["y"].to_numpy(float), p["origin"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            s, pv = diebold_mariano(p[a].to_numpy(float) - y, p[b].to_numpy(float) - y, origin)
            stat.loc[a, b], pval.loc[a, b] = s, pv
            stat.loc[b, a], pval.loc[b, a] = -s, pv
    return stat, pval


def metrics_ci(predictions, metrics):
    rows = []
    for s in EVAL_SETS:
        p = subset(predictions, s)
        for m in model_names(p):
            lo, hi = block_bootstrap_nrmse(p[m].to_numpy(float) - p["y"].to_numpy(float), p["cap"], p["origin"])
            r = metrics[(metrics["set"] == s) & (metrics["model"] == m)].iloc[0]
            rows.append({"set": s, "model": m, "nRMSE_%": r["nRMSE_%"], "IC95_inf_%": lo, "IC95_sup_%": hi})
    return pd.DataFrame(rows)


def revision(p):
    """Revisão média |ŷ(t | o) − ŷ(t | o − 1 h)| da previsão de uma mesma hora-alvo, em % da
    capacidade, por antecedência. Mede a estabilidade: quanto a previsão muda a cada nova origem."""
    q = p.sort_values(["target", "horizon_h"])
    same = (q["target"].to_numpy()[1:] == q["target"].to_numpy()[:-1]) & (np.diff(q["horizon_h"].to_numpy()) == 1)
    cap = q["cap"].to_numpy(float)[1:][same]
    h = q["horizon_h"].to_numpy()[:-1][same]
    rows = []
    if not same.any():  # origens com passo > 1 h: não há origens consecutivas
        return pd.DataFrame({"model": model_names(q)})
    for m in model_names(q):
        v = q[m].to_numpy(float)
        d = np.abs(np.diff(v))[same]
        rows.append({"model": m, "revisao_media_%": 100 * d.mean() / cap.mean(),
                     "revisao_p95_%": 100 * np.percentile(d, 95) / cap.mean(),
                     "revisao_h1_24_%": 100 * d[h < 24].mean() / cap[h < 24].mean()})
    return pd.DataFrame(rows)


def daily_energy_by_lead(p):
    """Energia diária (GWh) prevista nas origens das 23 h (dia fechado) para cada dia de antecedência."""
    q = p[p["origin"].dt.hour == 23]
    cols = ["y"] + model_names(q)
    e = q.groupby([q["lead_day"], q["target"].dt.normalize()])[cols].sum() / 1000
    full = q.groupby([q["lead_day"], q["target"].dt.normalize()]).size() == 24
    return e[full.values]


def daily_energy_error(energy):
    rows = []
    for lead, g in energy.groupby(level=0):
        for m in [c for c in g.columns if c != "y"]:
            err = g[m] - g["y"]
            rows.append({"lead_day": lead, "model": m, "MAE_GWh": err.abs().mean(),
                         "MAPE_%": 100 * (err.abs() / g["y"]).mean(), "vies_GWh": err.mean()})
    return pd.DataFrame(rows)


def run_analysis(metrics, predictions):
    out = config.OUTPUT_DIR
    tables = {}
    for s in EVAL_SETS:
        p = subset(predictions, s)
        for by in ("horizon_h", "lead_day", "hour", "origin_hour", "month"):
            t = grouped_error(p, by)
            t.to_csv(out / f"error_by_{by}_{s}.csv", index=False, float_format="%.4f")
            tables[f"{by}_{s}"] = t
        t = grouped_error(p, ["origin_hour", "lead_day"])
        t.to_csv(out / f"error_origin_hour_x_lead_day_{s}.csv", index=False, float_format="%.4f")
        tables[f"origin_lead_{s}"] = t
        if NAIVE in p:
            t = skill_by(tables[f"horizon_h_{s}"], "horizon_h")
            t.to_csv(out / f"skill_by_horizon_{s}.csv", index=False, float_format="%.3f")
            tables[f"skill_h_{s}"] = t

        stat, pval = dm_matrix(p)
        stat.to_csv(out / f"diebold_mariano_stat_{s}.csv", float_format="%.3f")
        pval.to_csv(out / f"diebold_mariano_pvalue_{s}.csv", float_format="%.4g")
        tables[f"dm_stat_{s}"], tables[f"dm_pval_{s}"] = stat, pval

        rev = revision(p)
        rev.to_csv(out / f"revision_{s}.csv", index=False, float_format="%.4f")
        tables[f"revision_{s}"] = rev

        energy = daily_energy_by_lead(p)
        err = daily_energy_error(energy)
        err.to_csv(out / f"daily_energy_error_by_lead_{s}.csv", index=False, float_format="%.4f")
        tables[f"energy_err_{s}"] = err
        if s == "test":
            day_ahead = energy.loc[1]
            day_ahead.to_csv(out / "daily_energy_test_GWh.csv", float_format="%.3f")
            tables["energy"] = day_ahead

    skill = skill_scores(metrics)
    skill.to_csv(out / "skill_vs_naive.csv", index=False, float_format="%.3f")
    tables["skill"] = skill

    ci = metrics_ci(predictions, metrics)
    ci.to_csv(out / "metrics_ci.csv", index=False, float_format="%.4f")
    tables["ci"] = ci

    for s in EVAL_SETS:
        g = metrics[metrics["set"] == s].sort_values("RMSE_MW").merge(ci[ci["set"] == s][["model", "IC95_inf_%", "IC95_sup_%"]])
        logger.info(f"Ranking {s} (RMSE, {subset(predictions, s)['origin'].nunique():,} origens horárias):")
        for i, (_, r) in enumerate(g.iterrows(), 1):
            logger.info(f"  {i}. {r['model']:18s} RMSE={r['RMSE_MW']:8.1f} MW  MAE={r['MAE_MW']:8.1f} MW  "
                        f"nRMSE={r['nRMSE_%']:.2f}% [{r['IC95_inf_%']:.2f}; {r['IC95_sup_%']:.2f}]  R²={r['R2']:.4f}")
    return tables
