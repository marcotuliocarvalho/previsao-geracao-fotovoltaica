"""Figuras para o artigo (PNG 300 dpi + PDF vetorial em results/<experimento>/figures/).

Convenções: cada modelo tem uma cor fixa (independe de ranking); valor observado sempre em
preto; uma única escala no eixo y por painel; rótulos em português.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf  # noqa: E402

from . import config  # noqa: E402
from .analysis import model_names  # noqa: E402
from .utils import logger  # noqa: E402

OBS_COLOR = "#0b0b0b"
MUTED = "#8a8985"
MODEL_COLORS = {
    "GRU": "#2a78d6",
    "XGBoost": "#eb6834",
    "SARIMAX": "#1baf7a",
    "SVR": "#eda100",
    "Ridge": "#e87ba4",
    "Regressão Linear": "#008300",
    "Seasonal Naive": "#6250d6",
    "Persistência": "#8a8985",
}
SET_COLORS = {"treino": "#dbe8f7", "holdout": "#fbe3d6", "teste": "#d6f1e6"}
SET_LABEL = {"train": "treino", "holdout": "holdout", "test": "teste"}
# conjunto das análises detalhadas: o teste (1 ano, nunca usado em escolhas)
MAIN = "test"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e5e1",
    "grid.linewidth": 0.6,
    "axes.edgecolor": "#52514e",
    "lines.linewidth": 1.4,
    "savefig.bbox": "tight",
    "savefig.dpi": config.FIG_DPI,
})


def color(model):
    return MODEL_COLORS.get(model, MUTED)


def save(fig, name):
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in config.FIG_FORMATS:
        fig.savefig(config.FIGURE_DIR / f"{name}.{fmt}")
    plt.close(fig)
    logger.info(f"  figura: {name}")


def ordered_models(metrics, set_name="holdout"):
    g = metrics[metrics["set"] == set_name].sort_values("RMSE_MW")
    return g["model"].tolist()


def shade_splits(ax, split):
    spans = [("treino", split.train_start, split.holdout_start),
             ("holdout", split.holdout_start, split.test_start),
             ("teste", split.test_start, split.test_end)]
    for label, a, b in spans:
        ax.axvspan(a, b, color=SET_COLORS[label], alpha=0.8, lw=0, zorder=0, label=label)


# ------------------------------------------------------------------------------- dados
def fig_series_overview(df, split):
    daily = df[["y", "cap", "y_norm"]].resample("D").agg({"y": "max", "cap": "mean", "y_norm": "max"})
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
    ax = axes[0]
    shade_splits(ax, split)
    ax.plot(daily.index, daily["y"] / 1000, color=OBS_COLOR, lw=0.8)
    ax.plot(daily.index, daily["cap"] / 1000, color=color("GRU"), lw=1.6)
    ax.set_ylabel("Geração (GW)")
    ax.set_title("(a) Geração fotovoltaica nacional (ONS) e capacidade estimada")
    ax = axes[1]
    shade_splits(ax, split)
    ax.plot(daily.index, daily["y_norm"], color=OBS_COLOR, lw=0.8)
    ax.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax.set_ylabel("Pico diário normalizado")
    ax.set_title("(b) Geração normalizada pela capacidade estimada")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    # legenda única abaixo dos painéis, fora da área dos dados
    handles = [plt.Line2D([], [], color=OBS_COLOR, lw=1.2),
               plt.Line2D([], [], color=color("GRU"), lw=1.6),
               plt.Line2D([], [], color=MUTED, lw=0.8, ls="--")]
    handles += [plt.Rectangle((0, 0), 1, 1, color=SET_COLORS[k]) for k in SET_COLORS]
    labels = ["pico diário observado", f"capacidade estimada (Σ usinas, {config.CAPACITY_FACTOR:.0%} do máx. {config.CAPACITY_WINDOW_DAYS} d)", "capacidade (y = 1)"]
    labels += [f"período de {k}" for k in SET_COLORS]
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig01_serie_capacidade_divisao")


def fig_profile_heatmap(train):
    pivot = train.groupby([train.index.month, train.index.hour])["y_norm"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", origin="upper")
    ax.set_yticks(range(12), ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}h" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora do dia")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="y normalizado médio")
    ax.set_title("Perfil médio da geração normalizada por mês e hora (treino)")
    save(fig, "fig02_perfil_mes_hora")


def fig_feature_correlation(corr_path):
    """Correlação calculada nas amostras (origem, h) do treino (feature_corr_train.csv)."""
    corr = pd.read_csv(corr_path, index_col=0).iloc[:, 0].dropna()
    corr = corr.reindex(corr.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(5.0, 6.2))
    ax.barh(corr.index, corr.values, color=[color("GRU") if v >= 0 else color("XGBoost") for v in corr.values],
            height=0.7)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("Correlação de Pearson com y normalizado")
    ax.set_title("Correlação das features com o alvo (amostras de treino)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig03_correlacao_features")


REASON_LABELS = {"isolation_forest": "Isolation Forest", "acima_da_capacidade": "acima da capacidade",
                 "geracao_noturna": "geração noturna"}


def fig_outliers(train, outliers):
    d = train.join(outliers[["is_outlier", "reason"]])
    d["is_outlier"] = d["is_outlier"].fillna(False).astype(bool)
    inl, out = d[~d["is_outlier"]], d[d["is_outlier"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    ax.scatter(inl["shortwave_radiation"], inl["y_norm"], s=2, color="#c3c2b7", alpha=0.4, lw=0, label="normal", rasterized=True)
    reason_colors = {"isolation_forest": color("XGBoost"), "acima_da_capacidade": color("Regressão Linear"),
                     "geracao_noturna": color("Seasonal Naive")}
    for r, g in out.groupby("reason"):
        ax.scatter(g["shortwave_radiation"], g["y_norm"], s=8, color=reason_colors.get(r, MUTED), lw=0,
                   label=REASON_LABELS.get(r, r), rasterized=True)
    ax.set_xlabel("Radiação global (W/m², adiantada 2 h)")
    ax.set_ylabel("y normalizado")
    ax.set_title("(a) Geração × radiação")
    ax.legend(frameon=False, markerscale=2.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax = axes[1]
    daily = d["y_norm"].resample("D").max()
    n_out = d["is_outlier"].resample("D").sum()
    ax.plot(daily.index, daily.values, color=OBS_COLOR, lw=0.7, label="pico diário normalizado")
    flagged = n_out[n_out > 0]
    ax.scatter(flagged.index, daily.reindex(flagged.index), s=np.clip(flagged.values * 4, 6, 40),
               color=color("XGBoost"), lw=0, zorder=3, label="dia com outliers (área ∝ nº de horas)")
    ax.set_ylabel("Pico diário normalizado")
    ax.set_title("(b) Outliers ao longo do treino")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.legend(frameon=False, ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    save(fig, "fig04_outliers_treino")


# ------------------------------------------------------------------------------- desempenho
def fig_metric_bars(metrics):
    order = ordered_models(metrics, "test")
    panels = [("holdout", "RMSE_MW", "RMSE (MW)"), ("holdout", "nMAE_%", "nMAE (%)"),
              ("test", "RMSE_MW", "RMSE (MW)"), ("test", "nMAE_%", "nMAE (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
    for ax, (s, col, label) in zip(axes.flat, panels):
        g = metrics[metrics["set"] == s].set_index("model").reindex(order)
        ax.barh(g.index, g[col], color=[color(m) for m in g.index], height=0.65, edgecolor="white", lw=2)
        for y, v in enumerate(g[col]):
            ax.text(v, y, f" {v:.0f}" if "MW" in col else f" {v:.2f}", va="center", fontsize=7, color="#52514e")
        ax.set_title(f"{'Holdout' if s == 'holdout' else 'Teste'} — {label}")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, g[col].max() * 1.22)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Comparação de erro entre modelos")
    fig.tight_layout()
    save(fig, "fig05_metricas_modelos")


def last_test_week(predictions):
    """Última previsão semanal do teste emitida às 23 h (168 h, alvo = dias seguintes inteiros)."""
    p = predictions[predictions["set"] == "test"]
    o = p.loc[p["origin"].dt.hour == 23, "origin"].max()
    return p[p["origin"] == o].set_index("target")


def fig_test_week_overlay(predictions, metrics, top=3):
    p = last_test_week(predictions)
    best = ordered_models(metrics, "test")[:top]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(p.index, p["y"] / 1000, color=OBS_COLOR, lw=2.0, label="observado")
    for m in best:
        ax.plot(p.index, p[m] / 1000, color=color(m), lw=1.4, label=m)
    ax.set_ylabel("Geração (GW)")
    ax.set_title(f"Última previsão semanal do teste (origem {p['origin'].iloc[0]:%d/%m/%Y %H}h): observado × {top} melhores")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend(frameon=False, ncol=top + 1, loc="upper left")
    save(fig, "fig06_semana_teste_melhores")


def fig_test_week_small_multiples(predictions, metrics):
    """Última previsão semanal do teste; nRMSE e R² no título são do teste inteiro (todas as origens)."""
    p = last_test_week(predictions)
    order = ordered_models(metrics, "test")
    mt = metrics[metrics["set"] == "test"].set_index("model")
    n = len(order)
    rows = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(7.2, 1.8 * rows), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axes.flat, order):
        ax.plot(p.index, p["y"] / 1000, color=OBS_COLOR, lw=1.6)
        ax.plot(p.index, p[m] / 1000, color=color(m), lw=1.3)
        ax.set_title(f"{m} — nRMSE {mt.loc[m, 'nRMSE_%']:.2f}%, R² {mt.loc[m, 'R2']:.3f}", fontsize=8.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("GW")
    fig.legend([plt.Line2D([], [], color=OBS_COLOR, lw=1.6), plt.Line2D([], [], color=MUTED, lw=1.3)],
               ["observado", "previsto (cor do modelo)"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    save(fig, "fig07_semana_teste_por_modelo")


def fig_scatter(predictions, metrics, set_name="holdout"):
    """Todos os pares (origem, h) do conjunto: densidade hexbin em escala log."""
    p = predictions[predictions["set"] == set_name]
    order = ordered_models(metrics, set_name)
    dense = len(p) > 1000
    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.2 * rows), sharex=True, sharey=True, squeeze=False)
    lim = p["y"].max() / 1000 * 1.05
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues_dark", plt.get_cmap("Blues")(np.linspace(0.4, 1.0, 256)))
    for ax, m in zip(axes.flat, order):
        if dense:
            ax.hexbin(p["y"] / 1000, p[m] / 1000, gridsize=40, cmap=cmap, mincnt=1, bins="log",
                      extent=(0, lim, 0, lim), rasterized=True)
        else:
            ax.scatter(p["y"] / 1000, p[m] / 1000, s=12, color=color(m), alpha=0.85,
                       edgecolor="white", lw=0.4, zorder=3)
        ax.plot([0, lim], [0, lim], color=OBS_COLOR, lw=0.8, ls="--", zorder=2)
        ax.set_title(m, fontsize=8.5)
        ax.set_aspect("equal")
        ax.set_xlim(-1, lim)
        ax.set_ylim(-1, lim)
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("Observado (GW)")
    # último painel da 1ª linha fica sem rótulo de x quando a 2ª linha está incompleta
    for ax in axes[0, len(order) - cols:] if len(order) % cols else []:
        ax.set_xlabel("Observado (GW)")
        ax.tick_params(labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Previsto (GW)")
    subtitle = "densidade em escala log" if dense else "cada ponto = 1 hora; linha tracejada = previsão perfeita"
    fig.suptitle(f"Previsto × observado — {SET_LABEL[set_name]} ({subtitle})")
    fig.tight_layout()
    save(fig, f"fig08_dispersao_{set_name}")


def fig_residual_distribution(predictions, metrics, set_name="holdout"):
    p = predictions[predictions["set"] == set_name]
    day = p["y"] > 0.05 * p["cap"]
    order = ordered_models(metrics, set_name)
    resid = {m: (p.loc[day, m] - p.loc[day, "y"]) / 1000 for m in order}
    lo, hi = np.percentile(np.concatenate(list(resid.values())), [0.5, 99.5])
    bins = np.linspace(lo, hi, 70)
    cols = 4
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 1.8 * rows), sharex=True, squeeze=False)
    for ax, m in zip(axes.flat, order):
        r = resid[m]
        ax.hist(r, bins=bins, color=color(m), alpha=0.9)
        ax.axvline(0, color=OBS_COLOR, lw=0.8)
        ax.set_title(f"{m}\nviés {r.mean():+.2f} GW, dp {r.std():.2f} GW", fontsize=8)
        ax.set_yticks([])
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    for ax in axes[-1, :]:
        ax.set_xlabel("Resíduo (GW)")
    fig.suptitle(f"Distribuição dos resíduos (previsto − observado), horas diurnas — {SET_LABEL[set_name]}", y=1.02)
    fig.tight_layout()
    save(fig, f"fig09_residuos_distribuicao_{set_name}")


def fig_error_lines(table, by, set_name, metrics, xlabel, fname, title, value="nMAE_%"):
    order = ordered_models(metrics, set_name)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    many = table[by].nunique() > 30
    for m in order:
        g = table[table["model"] == m].sort_values(by)
        ax.plot(g[by], g[value], color=color(m), lw=1.3 if many else 1.6, marker=None if many else "o", ms=4, label=m)
    if by == "horizon_h":
        ax.set_xticks(range(0, config.HORIZON_HOURS + 1, 24))
        ax.set_xlim(0, config.HORIZON_HOURS + 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(value.replace("_%", " (%)"))
    ax.set_title(title)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, fname)


def fig_month_heatmap(table, metrics, set_name=MAIN):
    order = ordered_models(metrics, set_name)
    pivot = table.pivot(index="model", columns="month", values="nMAE_%").reindex(order)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Oranges")
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks(range(pivot.shape[1]), [c[5:] + "/" + c[2:4] for c in pivot.columns], rotation=45)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > np.nanpercentile(pivot.values, 70) else OBS_COLOR)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="nMAE (%)")
    ax.set_title(f"nMAE mensal por modelo ({SET_LABEL[set_name]})")
    save(fig, f"fig12_erro_por_mes_{set_name}")


def fig_residual_by_hour(predictions, model, set_name="holdout"):
    p = predictions[predictions["set"] == set_name]
    r = ((p[model] - p["y"]) / 1000).to_numpy()
    hour = p["target"].dt.hour.to_numpy()
    data = [r[hour == h] for h in range(24)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bp = ax.boxplot(data, positions=range(24), widths=0.6, showfliers=False, patch_artist=True,
                    medianprops={"color": OBS_COLOR})
    for b in bp["boxes"]:
        b.set_facecolor(color(model))
        b.set_alpha(0.7)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}h" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Resíduo (GW)")
    ax.set_title(f"Resíduos por hora do dia — {model} ({SET_LABEL[set_name]}, sem outliers do boxplot)")
    save(fig, f"fig13_residuos_por_hora_{model.replace(' ', '_')}")


def fig_residual_acf(predictions, model, set_name="holdout", horizon=24):
    """ACF dos resíduos da série de previsões com antecedência fixa (`horizon` h), em ordem de alvo."""
    p = predictions[(predictions["set"] == set_name) & (predictions["horizon_h"] == horizon)].sort_values("target")
    r = (p[model] - p["y"]).to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    plot_acf(r, lags=24 * 8, ax=ax, alpha=0.05, markersize=2, color=color(model),
             vlines_kwargs={"colors": color(model), "lw": 0.8})
    ax.set_xlabel("Defasagem (h)")
    ax.set_title(f"Autocorrelação dos resíduos com antecedência {horizon} h — {model} ({SET_LABEL[set_name]})")
    save(fig, f"fig14_acf_residuos_{model.replace(' ', '_')}")


def fig_xgb_importance(details_path, top=20):
    if not details_path.exists():
        return
    d = json.loads(details_path.read_text())
    imp = pd.Series(d.get("final_fit", d["selection_fit"])["importance_gain"]).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    ax.barh(imp.index, imp.values / imp.sum() * 100, color=color("XGBoost"), height=0.7)
    ax.set_xlabel("Ganho relativo (%)")
    ax.set_title(f"XGBoost — importância das {top} principais features")
    ax.grid(axis="y", visible=False)
    save(fig, "fig15_importancia_xgboost")


def fig_linear_coefficients(details_path, name, top=20):
    if not details_path.exists():
        return
    d = json.loads(details_path.read_text())
    coef = pd.Series(d.get("final_fit", d["selection_fit"])["coefficients"])
    coef = coef.reindex(coef.abs().sort_values().index).tail(top)
    fig, ax = plt.subplots(figsize=(5.0, 4.8))
    ax.barh(coef.index, coef.values, color=[color("GRU") if v >= 0 else color("XGBoost") for v in coef.values], height=0.7)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("Coeficiente (features padronizadas)")
    ax.set_title(f"{name} — maiores coeficientes")
    ax.grid(axis="y", visible=False)
    save(fig, f"fig16_coeficientes_{name.replace(' ', '_').lower()}")


def fig_learning_curves(gru_path):
    if not gru_path.exists():
        return
    h = json.loads(gru_path.read_text())["selection_fit"]["history"]
    panels = [("GRU", h["train_loss"], h["val_loss"], "Época", "MSE (y normalizado)")]
    fig, axes = plt.subplots(1, 1, figsize=(5.0, 3.0), squeeze=False)
    for ax, (m, tr, va, xl, yl) in zip(axes.flat, panels):
        ax.plot(range(1, len(tr) + 1), tr, color=color(m), lw=1.6, label="treino")
        ax.plot(range(1, len(va) + 1), va, color=OBS_COLOR, lw=1.6, ls="--", label="holdout")
        best = int(np.argmin(va)) + 1
        ax.axvline(best, color=MUTED, lw=0.8, ls=":")
        ax.text(best, max(va), f" melhor época = {best}", fontsize=7, va="top", color="#52514e")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"Curva de aprendizado — {m}")
        ax.legend(frameon=False)
    save(fig, "fig17_curva_aprendizado_gru")


def fig_dm_heatmap(stat, pval, metrics, set_name=MAIN):
    order = ordered_models(metrics, set_name)
    s, pv = stat.reindex(index=order, columns=order), pval.reindex(index=order, columns=order)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    lim = np.nanmax(np.abs(s.values))
    im = ax.imshow(s.values, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(len(order)):
        for j in range(len(order)):
            if i == j:
                continue
            star = "***" if pv.values[i, j] < 0.01 else "**" if pv.values[i, j] < 0.05 else "*" if pv.values[i, j] < 0.1 else ""
            ax.text(j, i, f"{s.values[i, j]:.1f}{star}", ha="center", va="center", fontsize=6.5)
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Estatística DM (negativa = linha melhor)")
    ax.set_title(f"Teste de Diebold-Mariano (perda quadrática por dia de origem, {SET_LABEL[set_name]})\n* p<0,1  ** p<0,05  *** p<0,01", fontsize=9)
    save(fig, "fig18_diebold_mariano")


def fig_daily_energy(energy, metrics):
    order = ordered_models(metrics, "test")
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.plot(energy.index, energy["y"], color=OBS_COLOR, lw=2.0, label="observado", zorder=5)
    for m in order:
        ax.plot(energy.index, energy[m], color=color(m), lw=1.0, label=m)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%y"))
    ax.set_ylabel("Energia diária (GWh)")
    ax.set_title("Energia diária no teste prevista na véspera (origem às 23 h)")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "fig19_energia_diaria_teste")


def fig_training_time(results_meta):
    t = pd.Series({m: v["fit_time_s"] + v["refit_time_s"] for m, v in results_meta.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.barh(t.index, t.values, color=[color(m) for m in t.index], height=0.65)
    for y, v in enumerate(t.values):
        ax.text(v, y, f" {v:,.1f} s", va="center", fontsize=7, color="#52514e")
    ax.set_xscale("log")
    ax.set_xlabel("Tempo de ajuste (s, escala log) — melhor config. + re-treino")
    ax.set_title("Custo computacional")
    ax.grid(axis="y", visible=False)
    save(fig, "fig20_tempo_treino")


def fig_best_worst_weeks(predictions, model, set_name=MAIN):
    """Melhor e pior previsão semanal do conjunto (origens às 23 h) pelo MAE das 168 h."""
    p = predictions[(predictions["set"] == set_name) & (predictions["origin"].dt.hour == 23)]
    err = (p[model] - p["y"]).abs().groupby(p["origin"]).mean()
    picks = [("melhor semana", err.idxmin()), ("pior semana", err.idxmax())]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharey=True)
    for ax, (label, origin) in zip(axes, picks):
        w = p[p["origin"] == origin]
        ax.plot(w["target"], w["y"] / 1000, color=OBS_COLOR, lw=1.8, label="observado")
        ax.plot(w["target"], w[model] / 1000, color=color(model), lw=1.4, label=model)
        if "Seasonal Naive" in p and model != "Seasonal Naive":
            ax.plot(w["target"], w["Seasonal Naive"] / 1000, color=color("Seasonal Naive"), lw=1.0, ls="--", label="Seasonal Naive")
        ax.set_title(f"{label.capitalize()} do {SET_LABEL[set_name]} para {model} (MAE {err[origin]:,.0f} MW) — origem {origin:%d/%m/%Y %H}h")
        ax.set_ylabel("GW")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    save(fig, f"fig21_melhor_pior_semana_{model.replace(' ', '_')}")


def fig_origin_lead_heatmap(table, model, set_name="holdout"):
    """nRMSE por hora da origem × dia de antecedência: quando vale a pena emitir a previsão."""
    pivot = table[table["model"] == model].pivot(index="origin_hour", columns="lead_day", values="nRMSE_%")
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(pivot.values, aspect="auto", cmap="Oranges", origin="upper")
    ax.set_xticks(range(pivot.shape[1]), [f"D+{c}" for c in pivot.columns])
    ax.set_yticks(range(0, 24, 2), [f"{h:02d}h" for h in pivot.index[::2]])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5,
                    color="white" if v > np.nanpercentile(pivot.values, 75) else OBS_COLOR)
    ax.set_xlabel("Dia de antecedência (⌈h/24⌉)")
    ax.set_ylabel("Hora da origem")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="nRMSE (%)")
    ax.set_title(f"nRMSE por hora da origem × antecedência — {model} ({SET_LABEL[set_name]})")
    save(fig, f"fig22_origem_x_antecedencia_{model.replace(' ', '_')}")


def fig_skill_by_horizon(table, metrics, set_name="holdout"):
    order = [m for m in ordered_models(metrics, set_name) if m != "Seasonal Naive"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for m in order:
        g = table[table["model"] == m].sort_values("horizon_h")
        ax.plot(g["horizon_h"], g["skill_RMSE_%"], color=color(m), lw=1.3, label=m)
    ax.axhline(0, color=OBS_COLOR, lw=0.8)
    ax.set_xticks(range(0, config.HORIZON_HOURS + 1, 24))
    ax.set_xlim(0, config.HORIZON_HOURS + 1)
    ax.set_xlabel("Antecedência (h)")
    ax.set_ylabel("Skill de RMSE vs Seasonal Naive (%)")
    ax.set_title(f"Ganho sobre o Seasonal Naive por antecedência ({SET_LABEL[set_name]})")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig23_skill_por_antecedencia")


def fig_forecast_evolution(predictions, model, set_name="test"):
    """Como a previsão de um mesmo dia muda conforme a origem se aproxima (dia de maior erro em D+1)."""
    p = predictions[predictions["set"] == set_name]
    # dia mais difícil: maior MAE da previsão emitida na véspera às 23 h (D+1)
    full_days = p.groupby(p["target"].dt.normalize())["lead_day"].nunique() == config.HORIZON_DAYS
    d1 = p[(p["origin"].dt.hour == 23) & (p["lead_day"] == 1)]
    mae = (d1[model] - d1["y"]).abs().groupby(d1["target"].dt.normalize()).mean()
    day = mae.reindex(full_days[full_days].index).idxmax()
    q = p[p["target"].dt.normalize() == day]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    obs = q.drop_duplicates("target").sort_values("target")
    ax.plot(obs["target"].dt.hour, obs["y"] / 1000, color=OBS_COLOR, lw=2.2, label="observado", zorder=5)
    cmap = plt.get_cmap("Blues")
    # (dias antes, hora da origem): véspera às 23 h = D+1; (0, 5) = no próprio dia, às 5 h
    leads = [(7, 23), (5, 23), (3, 23), (1, 23), (0, 5)]
    for k, (lead, hour) in enumerate(leads):
        wanted = day - pd.Timedelta(days=lead) + pd.Timedelta(hours=hour)
        avail = q.loc[q["origin"] <= wanted, "origin"]           # origens com passo > 1 h: a mais próxima antes
        if avail.empty:
            continue
        origin = avail.max()
        w = q[q["origin"] == origin].sort_values("target")
        if w.empty:
            continue
        label = f"origem {origin:%d/%m %H}h (h = {int(w['horizon_h'].min())}–{int(w['horizon_h'].max())})"
        ax.plot(w["target"].dt.hour, w[model] / 1000, color=cmap(0.35 + 0.65 * k / (len(leads) - 1)), lw=1.4, label=label)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}h" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora do dia")
    ax.set_ylabel("Geração (GW)")
    ax.set_title(f"Evolução da previsão de {day:%d/%m/%Y} (dia de maior erro D+1 no {SET_LABEL[set_name]}) — {model}")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "fig24_evolucao_previsao_dia")


def fig_metrics_ci(ci, metrics):
    order = ordered_models(metrics, "holdout")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, s in zip(axes, ("holdout", "test")):
        g = ci[ci["set"] == s].set_index("model").reindex(order)
        y = np.arange(len(order))
        ax.errorbar(g["nRMSE_%"], y, xerr=[g["nRMSE_%"] - g["IC95_inf_%"], g["IC95_sup_%"] - g["nRMSE_%"]],
                    fmt="none", ecolor="#52514e", elinewidth=1.0, capsize=2.5)
        ax.scatter(g["nRMSE_%"], y, color=[color(m) for m in order], s=30, zorder=3)
        ax.set_title(SET_LABEL[s])
        ax.set_xlabel("nRMSE (%) e IC 95%")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order)
    axes[0].invert_yaxis()
    fig.suptitle(f"Incerteza do erro — bootstrap em blocos de {config.BOOTSTRAP_BLOCK_DAYS} dias de origem")
    fig.tight_layout()
    save(fig, "fig25_nrmse_intervalo_confianca")


def fig_energy_error_by_lead(table, metrics, set_name="holdout"):
    order = ordered_models(metrics, set_name)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for m in order:
        g = table[table["model"] == m].sort_values("lead_day")
        ax.plot(g["lead_day"], g["MAPE_%"], color=color(m), marker="o", ms=4, lw=1.5, label=m)
    ax.set_xticks(range(1, config.HORIZON_DAYS + 1), [f"D+{d}" for d in range(1, config.HORIZON_DAYS + 1)])
    ax.set_xlabel("Dia previsto (origem às 23 h)")
    ax.set_ylabel("Erro absoluto da energia diária (%)")
    ax.set_title(f"Erro da energia diária por antecedência ({SET_LABEL[set_name]})")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig26_erro_energia_diaria_por_antecedencia")


# ------------------------------------------------------------------------------- tudo
def make_all(df, split, outliers, metrics, predictions, tables, results_meta):
    """`df`: linha do tempo horária (geração, capacidade, dados meteorológicos) — as amostras ficam em `predictions`."""
    out = config.OUTPUT_DIR
    train = df[split.target_masks(df.index)[0]]
    best = ordered_models(metrics, "holdout")[0]
    steps = [
        lambda: fig_series_overview(df, split),
        lambda: fig_profile_heatmap(train),
        lambda: fig_feature_correlation(out / "feature_corr_train.csv"),
        lambda: fig_outliers(train, outliers),
        lambda: fig_metric_bars(metrics),
        lambda: fig_test_week_overlay(predictions, metrics),
        lambda: fig_test_week_small_multiples(predictions, metrics),
        lambda: fig_scatter(predictions, metrics, "holdout"),
        lambda: fig_scatter(predictions, metrics, "test"),
        lambda: fig_residual_distribution(predictions, metrics, "holdout"),
        lambda: fig_residual_distribution(predictions, metrics, "test"),
        lambda: fig_error_lines(tables[f"horizon_h_{MAIN}"], "horizon_h", MAIN, metrics, "Antecedência (h)",
                                "fig10_erro_por_antecedencia", f"nRMSE por antecedência da previsão ({SET_LABEL[MAIN]}, todas as origens)",
                                value="nRMSE_%"),
        lambda: fig_error_lines(tables[f"hour_{MAIN}"], "hour", MAIN, metrics, "Hora do dia (alvo)",
                                "fig11_erro_por_hora", f"nMAE por hora do dia da hora-alvo ({SET_LABEL[MAIN]})"),
        lambda: fig_month_heatmap(tables[f"month_{MAIN}"], metrics),
        lambda: fig_month_heatmap(tables["month_holdout"], metrics, "holdout"),
        lambda: fig_residual_by_hour(predictions, best, MAIN),
        lambda: fig_residual_acf(predictions, best, MAIN),
        lambda: fig_xgb_importance(out / "model_details_xgboost.json"),
        lambda: fig_linear_coefficients(out / "model_details_ridge.json", "Ridge"),
        lambda: fig_linear_coefficients(out / "model_details_linear.json", "Regressão Linear"),
        lambda: fig_learning_curves(out / "model_details_gru.json"),
        lambda: fig_dm_heatmap(tables[f"dm_stat_{MAIN}"], tables[f"dm_pval_{MAIN}"], metrics),
        lambda: fig_daily_energy(tables["energy"], metrics),
        lambda: fig_training_time(results_meta),
        lambda: fig_best_worst_weeks(predictions, best),
        lambda: fig_origin_lead_heatmap(tables[f"origin_lead_{MAIN}"], best, MAIN),
        lambda: fig_skill_by_horizon(tables[f"skill_h_{MAIN}"], metrics, MAIN),
        lambda: fig_forecast_evolution(predictions, best),
        lambda: fig_metrics_ci(tables["ci"], metrics),
        lambda: fig_energy_error_by_lead(tables[f"energy_err_{MAIN}"], metrics, MAIN),
    ]
    failures = []
    for step in steps:
        try:
            step()
        except Exception as error:  # uma figura com problema não derruba as demais
            logger.exception(f"Falha ao gerar figura: {error}")
            failures.append(str(error))
    return failures


def check_figures():
    """Confere se todas as figuras esperadas existem (PNG e PDF) e não estão vazias."""
    missing = []
    for name in EXPECTED_FIGURES:
        for fmt in config.FIG_FORMATS:
            matches = [f for f in config.FIGURE_DIR.glob(f"{name}*.{fmt}") if f.stat().st_size > 0]
            if not matches:
                missing.append(f"{name}.{fmt}")
    n = len(list(config.FIGURE_DIR.glob("*.png")))
    logger.info(f"Figuras geradas: {n} PNG em {config.FIGURE_DIR}")
    return missing


EXPECTED_FIGURES = [
    "fig01_serie_capacidade_divisao", "fig02_perfil_mes_hora", "fig03_correlacao_features",
    "fig04_outliers_treino", "fig05_metricas_modelos", "fig06_semana_teste_melhores",
    "fig07_semana_teste_por_modelo", "fig08_dispersao_holdout", "fig08_dispersao_test",
    "fig09_residuos_distribuicao_holdout", "fig09_residuos_distribuicao_test",
    "fig10_erro_por_antecedencia", "fig11_erro_por_hora", "fig12_erro_por_mes_test", "fig12_erro_por_mes_holdout",
    "fig13_residuos_por_hora_", "fig14_acf_residuos_", "fig15_importancia_xgboost",
    "fig16_coeficientes_ridge", "fig16_coeficientes_regressão_linear", "fig17_curva_aprendizado_gru",
    "fig18_diebold_mariano", "fig19_energia_diaria_teste", "fig20_tempo_treino",
    "fig21_melhor_pior_semana_", "fig22_origem_x_antecedencia_", "fig23_skill_por_antecedencia",
    "fig24_evolucao_previsao_dia", "fig25_nrmse_intervalo_confianca", "fig26_erro_energia_diaria_por_antecedencia",
]
