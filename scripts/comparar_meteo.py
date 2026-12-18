"""Etapa 8 — os dados meteorológicos interferem na previsão? Compara os experimentos com_meteo e sem_meteo.

    python scripts/comparar_meteo.py

Os dois experimentos usam as mesmas origens (janela móvel hora a hora, previsão das 168 h
seguintes), a mesma divisão, os mesmos outliers e as mesmas grades de hiperparâmetros. A única diferença são as variáveis meteorológicas medidas (reanálise ERA5) nas
features. Então a diferença de erro entre eles mede o efeito dos dados meteorológicos em cada modelo.

Lê  results/com_meteo/outputs/ e results/sem_meteo/outputs/
Gera results/comparacao_meteo/:
  metricas_com_vs_sem.csv      nRMSE/nMAE/R² dos dois experimentos, ganho dos dados meteorológicos e teste DM
  erro_por_nebulosidade.csv    nMAE por tercil de nebulosidade do dia (teste)
  erro_por_mes.csv             nMAE por mês (teste)
  ganho_por_antecedencia.csv   nRMSE com/sem dados meteorológicos e ganho por antecedência (h e dia), holdout e teste
  figC1..figC5 (PNG + PDF)     figuras da comparação
  relatorio_meteo.md           resumo em texto
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import sys

import numpy as np
import pandas as pd

from pipeline import config
from pipeline.analysis import group_keys, model_names
from pipeline.metrics import compute_metrics, diebold_mariano
from pipeline.plots import OBS_COLOR, color, plt
from pipeline.utils import logger, setup_logging

EXPS = ("com_meteo", "sem_meteo")
LABEL = {"com_meteo": "com dados meteorológicos", "sem_meteo": "sem dados meteorológicos"}
SET_LABEL = {"holdout": "holdout", "test": "teste"}
MAIN = "test"  # análises detalhadas no teste (1 ano, nunca usado em escolhas)
SKY_LABELS = ["nublado", "parcial", "claro"]
OUT = config.COMPARISON_DIR


def load(exp):
    out = config.RESULTS_DIR / exp / "outputs"
    path = out / "predictions.parquet"
    if not path.exists():
        sys.exit(f"Falta {path} — rode `python scripts/run_study.py --experimento {exp}` antes")
    return pd.read_parquet(path)


def save(fig, name):
    for fmt in config.FIG_FORMATS:
        fig.savefig(OUT / f"{name}.{fmt}")
    plt.close(fig)
    logger.info(f"  figura: {name}")


def sky_index(dataset):
    """Índice diário de céu claro (0–1): radiação global do dia / maior radiação diária numa janela
    de 31 dias centrada no dia. Perto de 1 = dia limpo; baixo = dia nublado. Vem dos dados meteorológicos observados,
    só para classificar os dias na análise (não entra em nenhum modelo)."""
    daily = dataset["shortwave_radiation"].resample("D").sum()
    clear = daily.rolling(31, center=True, min_periods=10).max()
    return (daily / clear).rename("indice_ceu_claro")


def metrics_table(preds):
    rows = []
    for s in ("holdout", "test"):
        a, b = (preds[e][preds[e]["set"] == s] for e in EXPS)
        for m in model_names(a):
            if m not in b or a[m].isna().all():
                continue
            ma = compute_metrics(a["y"], a[m], a["cap"])
            mb = compute_metrics(b["y"], b[m], b["cap"])
            with np.errstate(invalid="ignore", divide="ignore"):  # erros idênticos (Seasonal Naive) -> NaN
                stat, p = diebold_mariano(a[m] - a["y"], b[m] - b["y"], a["origin"])
            rows.append({
                "set": s, "model": m,
                "nRMSE_com_%": ma["nRMSE_%"], "nRMSE_sem_%": mb["nRMSE_%"],
                "nMAE_com_%": ma["nMAE_%"], "nMAE_sem_%": mb["nMAE_%"],
                "R2_com": ma["R2"], "R2_sem": mb["R2"],
                "ganho_RMSE_%": 100 * (1 - ma["RMSE_MW"] / mb["RMSE_MW"]),
                "DM_stat": stat, "DM_p": p,
            })
    t = pd.DataFrame(rows)
    t["conclusao_DM_5%"] = np.where(t["DM_p"].isna(), "idênticos",
                           np.where(t["DM_p"] >= 0.05, "sem diferença significativa",
                           np.where(t["DM_stat"] < 0, "dados meteorológicos melhoram", "dados meteorológicos pioram")))
    return t


def grouped(preds, keys_fn, name, set_name="holdout"):
    rows = []
    for e in EXPS:
        p = preds[e][preds[e]["set"] == set_name]
        keys = keys_fn(p)
        for m in model_names(p):
            err = (p[m] - p["y"]).abs()
            g = pd.DataFrame({"abs": err, "sq": err ** 2, "cap": p["cap"], name: keys}).dropna().groupby(name, observed=True)
            nmae = 100 * g["abs"].mean() / g["cap"].mean()
            nrmse = 100 * np.sqrt(g["sq"].mean()) / g["cap"].mean()
            rows += [{"experimento": e, "model": m, name: k, "nMAE_%": v, "nRMSE_%": nrmse[k]} for k, v in nmae.items()]
    return pd.DataFrame(rows)


def gain_by_horizon(preds):
    """nRMSE com/sem dados meteorológicos e ganho de RMSE por antecedência (h) e por dia de antecedência."""
    out = []
    for s in ("holdout", "test"):
        for by in ("horizon_h", "lead_day"):
            t = grouped(preds, lambda p: group_keys(p, by), by, s)
            w = t.pivot_table(index=["model", by], columns="experimento", values="nRMSE_%").reset_index()
            w["ganho_RMSE_%"] = 100 * (1 - w["com_meteo"] / w["sem_meteo"])
            w = w.rename(columns={"com_meteo": "nRMSE_com_%", "sem_meteo": "nRMSE_sem_%", by: "valor"})
            w.insert(0, "chave", by)
            w.insert(0, "set", s)
            out.append(w)
    return pd.concat(out, ignore_index=True)


def fig_gain_by_horizon(g):
    h = g[(g["set"] == MAIN) & (g["chave"] == "horizon_h")]
    models = [m for m in h["model"].unique() if m not in ("Seasonal Naive", "Persistência")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axes[0]
    for m in models:
        q = h[h["model"] == m].sort_values("valor")
        ax.plot(q["valor"], q["nRMSE_com_%"], color=color(m), lw=1.3, label=m)
        ax.plot(q["valor"], q["nRMSE_sem_%"], color=color(m), lw=1.0, ls="--", alpha=0.7)
    ax.set_ylabel("nRMSE (%)")
    ax.set_title("(a) nRMSE — cheia: com dados meteorológicos; tracejada: sem")
    ax = axes[1]
    for m in models:
        q = h[h["model"] == m].sort_values("valor")
        ax.plot(q["valor"], q["ganho_RMSE_%"], color=color(m), lw=1.3)
    ax.axhline(0, color=OBS_COLOR, lw=0.8)
    ax.set_ylabel("Redução do RMSE com dados\nmeteorológicos (%)")
    ax.set_title("(b) Ganho com dados meteorológicos")
    for ax in axes:
        ax.set_xticks(range(0, config.HORIZON_HOURS + 1, 24))
        ax.set_xlim(0, config.HORIZON_HOURS + 1)
        ax.set_xlabel("Antecedência (h)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False)
    fig.suptitle(f"Efeito dos dados meteorológicos por antecedência ({SET_LABEL[MAIN]}, todas as origens)")
    fig.tight_layout()
    save(fig, "figC5_ganho_meteo_por_antecedencia")


def fig_metric_bars(t):
    models = t[t["set"] == "holdout"].sort_values("nRMSE_com_%")["model"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    y = np.arange(len(models))
    for ax, s in zip(axes, ("holdout", "test")):
        g = t[t["set"] == s].set_index("model").reindex(models)
        ax.barh(y - 0.2, g["nRMSE_com_%"], 0.38, color=[color(m) for m in models])
        ax.barh(y + 0.2, g["nRMSE_sem_%"], 0.38, color="#c3c2b7")
        for i, (c, w) in enumerate(zip(g["nRMSE_com_%"], g["nRMSE_sem_%"])):
            ax.text(max(c, w) + 0.1, i, f"{100 * (1 - c / w):+.0f}%", va="center", fontsize=7)
        ax.set_title(SET_LABEL[s])
        ax.set_xlabel("nRMSE (%)")
        ax.invert_yaxis()
    axes[0].set_yticks(y, models)
    from matplotlib.patches import Patch
    handles = [Patch(color="#555555", label="com dados meteorológicos (cor do modelo)"),
               Patch(color="#c3c2b7", label="sem dados meteorológicos")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.suptitle("Erro com e sem dados meteorológicos (rótulo = redução do RMSE)", y=1.02)
    save(fig, "figC1_nrmse_com_vs_sem_meteo")


def fig_by_group(t, col, order, xlabel, name, title):
    from matplotlib.lines import Line2D
    refs = {"Seasonal Naive", "Persistência"}
    models = t["model"].unique()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(order))
    for m in models:
        g = t[t["model"] == m].pivot(index=col, columns="experimento", values="nMAE_%").reindex(order)
        if m in refs:  # referências não usam dados meteorológicos: uma curva só, pontilhada
            ax.plot(x, g["com_meteo"], ":", marker="s", ms=3, lw=1.4, color=color(m), label=f"{m} (referência)")
            continue
        ax.plot(x, g["com_meteo"], "-o", ms=3, color=color(m), label=m)
        ax.plot(x, g["sem_meteo"], "--", marker="x", ms=4, lw=1, color=color(m), alpha=0.8)
    ax.set_xticks(x, [str(o) for o in order], rotation=0 if len(order) < 6 else 45)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("nMAE (%)")
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="k", ls="-", marker="o", ms=3), Line2D([], [], color="k", ls="--", marker="x", ms=4)]
    l += ["com dados meteorológicos", "sem dados meteorológicos"]
    ax.legend(h, l, ncol=4, frameon=False, fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.22 if len(order) >= 6 else -0.15))
    ax.set_title(title)
    save(fig, name)


def fig_cloudy_week(preds, sky, best):
    """Semana do teste com mais dias nublados: previsão semanal emitida na véspera (23 h),
    observado × melhor modelo com e sem dados meteorológicos."""
    p = {e: preds[e][preds[e]["set"] == MAIN] for e in EXPS}
    origins = p["com_meteo"].loc[p["com_meteo"]["origin"].dt.hour == 23, "origin"].drop_duplicates()
    days = sky.reindex(p["com_meteo"]["target"].dt.normalize().unique())
    week_mean = days.rolling(7).mean().shift(-6)  # média dos 7 dias que começam no dia
    starts = (origins + pd.Timedelta(hours=1)).dt.normalize()
    start = week_mean.reindex(starts).idxmin()
    week = start + pd.Timedelta(days=6)
    origin = start - pd.Timedelta(hours=1)
    a, b = (p[e][p[e]["origin"] == origin] for e in EXPS)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(a["target"], a["y"] / 1000, color=OBS_COLOR, lw=1.6, label="observado")
    ax.plot(a["target"], a[best] / 1000, color=color(best), label=f"{best} com dados meteorológicos")
    ax.plot(b["target"], b[best] / 1000, color=color(best), ls="--", alpha=0.8, label=f"{best} sem dados meteorológicos")
    ax.set_ylabel("Geração (GW)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(f"Semana mais nublada do {SET_LABEL[MAIN]} ({start:%d/%m/%Y} a {week:%d/%m/%Y}), origem {origin:%d/%m %H}h")
    save(fig, "figC4_semana_nublada")


def md_table(df, fmt=".2f"):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:{fmt}}" if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r.values) + " |")
    return "\n".join(lines)


def write_report(t, sky_t, month_t, best, gain):
    hold = t[t["set"] == "holdout"].sort_values("nRMSE_com_%")
    test = t[t["set"] == "test"].sort_values("nRMSE_com_%")
    cols = ["model", "nRMSE_com_%", "nRMSE_sem_%", "ganho_RMSE_%", "DM_stat", "DM_p", "conclusao_DM_5%"]
    sky_p = sky_t.pivot_table(index="model", columns=["ceu", "experimento"], values="nMAE_%")
    sky_rows = []
    for m in sky_p.index:
        row = {"model": m}
        for c in SKY_LABELS:
            row[f"{c} com"] = sky_p.loc[m, (c, "com_meteo")]
            row[f"{c} sem"] = sky_p.loc[m, (c, "sem_meteo")]
        sky_rows.append(row)
    learned = hold[hold["conclusao_DM_5%"] != "idênticos"]
    better = learned[learned["conclusao_DM_5%"] == "dados meteorológicos melhoram"]["model"].tolist()
    lt = test[test["conclusao_DM_5%"] != "idênticos"]
    better_t = lt[lt["conclusao_DM_5%"] == "dados meteorológicos melhoram"]["model"].tolist()
    b = test.set_index("model").loc[best]
    lead = gain[(gain["set"] == MAIN) & (gain["chave"] == "lead_day")]
    lead_t = lead.pivot(index="model", columns="valor", values="ganho_RMSE_%")
    lead_t.columns = [f"D+{c}" for c in lead_t.columns]
    lead_t = lead_t.reindex(test["model"]).reset_index()
    text = f"""# Os dados meteorológicos interferem na previsão? (dados observados)

Os dois experimentos são iguais em tudo (dados, divisão, outliers, grades, sementes), menos nas
features: `com_meteo` usa as variáveis meteorológicas medidas (reanálise ERA5); `sem_meteo` usa só
calendário, lags da geração e `is_day`. O SARIMAX sem dados meteorológicos vira SARIMA. O Seasonal Naive não usa
features e serve de controle: o erro dele tem de ser idêntico nos dois experimentos.

Como os dados meteorológicos são os observados (não uma previsão do tempo), o ganho abaixo é o **máximo** que os dados meteorológicos podem
trazer. Em operação, com previsão meteorológica, o ganho real é menor.

## Resumo
- Melhor modelo com dados meteorológicos (escolhido no holdout): **{best}** — no teste, nRMSE {b['nRMSE_com_%']:.2f}% com dados meteorológicos contra
  {b['nRMSE_sem_%']:.2f}% sem dados meteorológicos (RMSE {b['ganho_RMSE_%']:.1f}% menor).
- Os dados meteorológicos melhoram significativamente (Diebold-Mariano, 5%) no teste em: {', '.join(better_t) if better_t else 'nenhum modelo'};
  no holdout em: {', '.join(better) if better else 'nenhum modelo'}.

Previsão em janela móvel: uma origem a cada hora, prevendo as 168 h seguintes. O teste de
Diebold-Mariano usa a perda média por dia de origem (Newey-West com {config.DM_LAG_DAYS} dias).

## Teste (1 ano; avaliação final, nunca usada para escolhas)
{md_table(test[cols])}

## Holdout (1 ano; usado para escolher hiperparâmetros)
{md_table(hold[cols])}

`ganho_RMSE_%` = 1 − RMSE com dados meteorológicos / RMSE sem dados meteorológicos. DM < 0 = com dados meteorológicos tem erro menor.

## nMAE (%) por tipo de dia — teste
Dias divididos em tercis do índice de céu claro (radiação do dia / maior radiação diária em ±15 dias).
{md_table(pd.DataFrame(sky_rows))}

## Ganho dos dados meteorológicos (%) por dia de antecedência — teste
Redução do RMSE com dados meteorológicos em cada dia de antecedência (⌈h/24⌉). Sem dados meteorológicos, o erro cresce com a
antecedência porque os lags envelhecem; com os dados meteorológicos observados, a hora-alvo é "conhecida" e o erro
quase não cresce — por isso o ganho aumenta com a antecedência. Curva por hora: `figC5`.
{md_table(lead_t)}

Erro por mês: `erro_por_mes.csv` e `figC3_erro_por_mes.png`. Ganho por antecedência: `ganho_por_antecedencia.csv`.
"""
    (OUT / "relatorio_meteo.md").write_text(text, encoding="utf-8")
    logger.info(f"Relatório: {OUT / 'relatorio_meteo.md'}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_logging(OUT / "comparar_meteo.log")
    preds = {e: load(e) for e in EXPS}
    a, b = preds["com_meteo"], preds["sem_meteo"]
    same = (len(a) == len(b) and (a["origin"].values == b["origin"].values).all()
            and (a["horizon_h"].values == b["horizon_h"].values).all() and np.allclose(a["y"], b["y"]))
    if not same:
        sys.exit("Os experimentos não têm as mesmas origens/observações — rode os dois com os mesmos dados e passos")

    t = metrics_table(preds)
    t.to_csv(OUT / "metricas_com_vs_sem.csv", index=False, float_format="%.4f")
    naive = t[t["model"] == "Seasonal Naive"]
    if len(naive) and not np.allclose(naive["nRMSE_com_%"], naive["nRMSE_sem_%"]):
        logger.warning("Seasonal Naive difere entre os experimentos — confira os dados")

    dataset = pd.read_parquet(config.RESULTS_DIR / "com_meteo" / "outputs" / "dataset_features.parquet",
                              columns=["shortwave_radiation"])
    sky = sky_index(dataset)
    main_days = a.loc[a["set"] == MAIN, "target"].dt.normalize()
    bins = pd.qcut(sky.reindex(main_days.unique()), 3, labels=SKY_LABELS)
    sky_t = grouped(preds, lambda p: pd.Categorical(bins.reindex(p["target"].dt.normalize()).values,
                                                    categories=SKY_LABELS), "ceu", MAIN)
    sky_t.to_csv(OUT / "erro_por_nebulosidade.csv", index=False, float_format="%.4f")
    month_t = grouped(preds, lambda p: group_keys(p, "month"), "mes", MAIN)
    month_t.to_csv(OUT / "erro_por_mes.csv", index=False, float_format="%.4f")

    best = t[t["set"] == "holdout"].sort_values("nRMSE_com_%")["model"].iloc[0]
    fig_metric_bars(t)
    fig_by_group(sky_t, "ceu", SKY_LABELS, "Tipo de dia (tercil do índice de céu claro)",
                 "figC2_erro_por_nebulosidade", f"nMAE por tipo de dia ({SET_LABEL[MAIN]})")
    fig_by_group(month_t, "mes", sorted(month_t["mes"].unique()), "Mês",
                 "figC3_erro_por_mes", f"nMAE por mês ({SET_LABEL[MAIN]})")
    fig_cloudy_week(preds, sky, best)
    gain = gain_by_horizon(preds)
    gain.to_csv(OUT / "ganho_por_antecedencia.csv", index=False, float_format="%.4f")
    fig_gain_by_horizon(gain)
    write_report(t, sky_t, month_t, best, gain)

    for _, r in t[t["set"] == MAIN].sort_values("nRMSE_com_%").iterrows():
        logger.info(f"  {r['model']:18s} com={r['nRMSE_com_%']:.2f}%  sem={r['nRMSE_sem_%']:.2f}%  "
                    f"ganho={r['ganho_RMSE_%']:+.1f}%  DM p={r['DM_p']:.3g}")


if __name__ == "__main__":
    main()
