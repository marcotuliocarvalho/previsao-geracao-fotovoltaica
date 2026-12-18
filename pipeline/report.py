"""Relatório final em Markdown (results/<experimento>/outputs/relatorio.md) com tabelas e comparação.

Os pontos fortes/limitações combinam características conhecidas de cada família de modelo com
números medidos nesta execução (viés, erro por antecedência, custo de treino).
"""
import numpy as np
import pandas as pd

from . import config
from .utils import logger

TRAITS = {
    "GRU": ("aprende de forma conjunta a semana prevista (sequência de 168 h) e relações "
            "não lineares entre variáveis meteorológicas, antecedência e geração",
            "maior custo de treino, sensível a hiperparâmetros e à semente; erro maior nas pontas da "
            "sequência (h = 1 e h = 168, efeito de borda da GRU bidirecional); pouco interpretável"),
    "XGBoost": ("captura não linearidades e interações (radiação × hora × estação) com pouco "
                "pré-processamento; rápido em GPU; importâncias interpretáveis",
                "não extrapola além da faixa vista no treino; previsões em degraus; depende de "
                "boas features de lag/meteorológicas"),
    "SARIMAX": ("modelo estatístico clássico, interpretável (coeficientes, intervalos); o filtro de "
                "Kalman atualiza o estado a cada hora, o que favorece as primeiras horas de antecedência",
                "linear nas exógenas; sazonalidade horária s=24 cara de estimar — ajustado só em "
                "janela curta; erro cresce rápido com a antecedência"),
    "SVR": ("kernel RBF modela não linearidade suave; robusto a ruído via margem ε",
            "custo O(n²–n³) no treino (CPU): ajustado só numa amostra das amostras de treino; "
            "previsão lenta em centenas de milhares de pares (origem, h); pouco interpretável"),
    "Ridge": ("rápido, estável e interpretável; regularização reduz a variância com features "
              "colineares (harmônicos, radiações)",
              "linear: não captura a interação multiplicativa radiação × hora do dia"),
    "Regressão Linear": ("referência mais simples e totalmente interpretável",
                         "linear e sem regularização; sensível à colinearidade das features"),
    "Seasonal Naive": ("referência sem parâmetros; capta o perfil diário e o tamanho do parque",
                       "ignora os dados meteorológicos e a informação mais recente: o erro não cai quando a origem se aproxima"),
    "Persistência": ("referência sem parâmetros que usa o dia mais recente conhecido: forte nas primeiras 24 h",
                     "ignora os dados meteorológicos; o erro sobe a cada dia de antecedência até igualar o Seasonal Naive em 168 h"),
}

HORIZONS_SHOWN = (1, 3, 6, 12, 24, 48, 72, 120, 168)


def md_table(df, floatfmt=".2f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [f"{v:,{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v) for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pivot(table, index, columns, values, fmt=None):
    t = table.pivot(index=index, columns=columns, values=values)
    if fmt:
        t.columns = [fmt.format(c) for c in t.columns]
    return t


def write_report(metrics, tables, results, split, outliers, env, dataset_info):
    cols = ["model", "MAE_MW", "RMSE_MW", "MBE_MW", "nMAE_%", "nRMSE_%", "MAPE_dia_%", "R2", "erro_energia_diaria_%"]
    ci = tables["ci"]

    def ranked(s):
        g = metrics[metrics["set"] == s].sort_values("RMSE_MW")[cols]
        c = ci[ci["set"] == s].set_index("model")
        g.insert(6, "IC95_nRMSE", [f"[{c.loc[m, 'IC95_inf_%']:.2f}; {c.loc[m, 'IC95_sup_%']:.2f}]" for m in g["model"]])
        return g

    hold, test = ranked("holdout"), ranked("test")
    skill = tables["skill"].pivot(index="model", columns="set", values="skill_RMSE_%").reset_index()
    order = hold["model"].tolist()
    best = order[0]

    def by_lead(s):
        return pivot(tables[f"lead_day_{s}"], "model", "lead_day", "nRMSE_%", "D+{}").reindex(order).reset_index()

    M = "test"  # análises detalhadas no teste (1 ano, nunca usado em escolhas)
    hz = tables[f"horizon_h_{M}"]
    hz = pivot(hz[hz["horizon_h"].isin(HORIZONS_SHOWN)], "model", "horizon_h", "nRMSE_%", "h={}").reindex(order).reset_index()
    ol = tables[f"origin_lead_{M}"]
    ol_best = ol[(ol["model"] == best) & (ol["lead_day"] == 1)].sort_values("nRMSE_%")
    origin_line = (f"Para {best}, o nRMSE do 1º dia de antecedência (h = 1–24) vai de {ol_best['nRMSE_%'].iloc[0]:.2f}% "
                   f"(origem às {int(ol_best['origin_hour'].iloc[0]):02d}h) a {ol_best['nRMSE_%'].iloc[-1]:.2f}% "
                   f"(origem às {int(ol_best['origin_hour'].iloc[-1]):02d}h).")
    rev = tables[f"revision_{M}"].set_index("model").reindex(order).reset_index()
    energy = pivot(tables[f"energy_err_{M}"], "model", "lead_day", "MAPE_%", "D+{}").reindex(order).reset_index()

    def dm_block(s, ref):
        pval, stat = tables[f"dm_pval_{s}"], tables[f"dm_stat_{s}"]
        lines = []
        for other in pval.columns:
            if other == ref:
                continue
            p, st = pval.loc[ref, other], stat.loc[ref, other]
            verdict = "significativamente melhor" if (p < 0.05 and st < 0) else "sem diferença significativa" if p >= 0.05 else "significativamente pior"
            lines.append(f"- {ref} vs {other}: DM = {st:.2f}, p = {p:.3g} → {verdict} (5%)")
        return "\n".join(lines)

    best_test = test["model"].iloc[0]

    lead_h = tables[f"lead_day_{M}"].set_index(["model", "lead_day"])["nRMSE_%"]
    model_lines = []
    tm, hm = test.set_index("model"), hold.set_index("model")
    for r in results.values():
        n = r["name"]
        strong, weak = TRAITS.get(n, ("", ""))
        degr = f"nRMSE sobe de {lead_h.loc[(n, 1)]:.2f}% (D+1) para {lead_h.loc[(n, config.HORIZON_DAYS)]:.2f}% (D+{config.HORIZON_DAYS})"
        model_lines.append(
            f"### {n}\n"
            f"- Hiperparâmetros escolhidos: `{r['best_params']}`; re-treino: `{r['refit_params']}`\n"
            f"- Holdout: RMSE {hm.loc[n, 'RMSE_MW']:,.0f} MW, nRMSE {hm.loc[n, 'nRMSE_%']:.2f}% {hm.loc[n, 'IC95_nRMSE']}, viés {hm.loc[n, 'MBE_MW']:+,.0f} MW; "
            f"teste: RMSE {tm.loc[n, 'RMSE_MW']:,.0f} MW, nRMSE {tm.loc[n, 'nRMSE_%']:.2f}% {tm.loc[n, 'IC95_nRMSE']}\n"
            f"- Antecedência (teste): {degr}\n"
            f"- Tempo de ajuste: {r['fit_time_s']:.1f} s (+ {r['refit_time_s']:.1f} s re-treino), GPU: {'sim' if r['uses_gpu'] else 'não'}\n"
            f"- Pontos fortes: {strong}\n"
            f"- Limitações: {weak}\n")

    n_out = int(outliers["is_outlier"].sum())
    reasons = outliers.loc[outliers["is_outlier"], "reason"].value_counts().to_dict()
    sd = split.as_dict()
    n_o = {s: len(split.origins(s)) for s in ("train", "holdout", "test")}
    text = f"""# Previsão de geração fotovoltaica — relatório do estudo (V1, experimento `{config.EXPERIMENT}`)

## Configuração
- Experimento: **{config.EXPERIMENT}** — {config.EXPERIMENTS[config.EXPERIMENT]}. Compare com o outro experimento em `results/comparacao_meteo/`.
- Dados: geração horária de usinas fotovoltaicas do ONS (soma nacional), dados meteorológicos do Open-Meteo (ERA5) em {dataset_info['n_points']} pontos de {dataset_info['n_states']} estados, média ponderada pela capacidade estimada de cada estado.
- Normalização: capacidade estimada = soma por usina de {config.CAPACITY_FACTOR:.0%} do máximo dos últimos {config.CAPACITY_WINDOW_DAYS} dias; usina sem geração há {config.CAPACITY_INACTIVE_DAYS} dias sai da soma e usina com máximo de {config.CAPACITY_RECENT_DAYS} dias abaixo de {config.CAPACITY_DEGRADED_RATIO:.0%} do histórico entra com o máximo recente (janelas encerradas {config.CAPACITY_LAG_DAYS} dias antes do dia alvo).
- **Tarefa: janela móvel hora a hora.** A cada hora (origem) prevê-se a semana seguinte, hora a hora
  (antecedência h = 1..{config.HORIZON_HOURS} h). Cada conjunto contém as origens cuja janela-alvo inteira está no período dele.
- Treino: alvos {sd['train'][0]} → {sd['train'][1]} ({n_o['train']:,} origens; ajuste com passo de {config.TRAIN_ORIGIN_STRIDE_H} h)
- Holdout: alvos {sd['holdout'][0]} → {sd['holdout'][1]} ({n_o['holdout']:,} origens; busca de grade com passo de {config.TUNE_ORIGIN_STRIDE_H} h, avaliação com passo de {config.EVAL_ORIGIN_STRIDE_H} h)
- Teste: alvos {sd['test'][0]} → {sd['test'][1]} ({n_o['test']:,} origens, passo de {config.EVAL_ORIGIN_STRIDE_H} h)
- Outliers removidos (só treino): {n_out} horas ({100 * n_out / len(outliers):.2f}%) — {reasons}
- Features: {dataset_info['n_features']} ({', '.join(dataset_info['features'])})
- Ambiente: {env}

As métricas agregam todos os pares (origem, h); cada hora-alvo entra uma vez por antecedência.
IC 95% do nRMSE: bootstrap em blocos de {config.BOOTSTRAP_BLOCK_DAYS} dias de origem ({config.BOOTSTRAP_SAMPLES} reamostragens).

## Resultados — teste (nunca usado para escolhas)
{md_table(test)}

## Resultados — holdout (usado para escolher hiperparâmetros → levemente otimista)
{md_table(hold)}

## Skill score de RMSE vs Seasonal Naive (%)
{md_table(skill)}

## nRMSE (%) por dia de antecedência — holdout
{md_table(by_lead("holdout"))}

## nRMSE (%) por dia de antecedência — teste
{md_table(by_lead("test"))}

## nRMSE (%) em antecedências selecionadas (horas) — teste
{md_table(hz)}

Curva completa (1..{config.HORIZON_HOURS} h): `error_by_horizon_h_test.csv`, `fig10` e `fig23` (skill vs Seasonal Naive).

## Hora da origem
{origin_line} Mapa completo hora da origem × dia de antecedência (teste): `fig22` e `error_origin_hour_x_lead_day_test.csv`.

## Estabilidade — revisão da previsão entre origens consecutivas (teste, % da capacidade)
Quanto a previsão de uma mesma hora-alvo muda quando a origem avança 1 h. Valores altos = previsão "nervosa".
{md_table(rev, ".3f")}

## Energia diária — erro absoluto médio (%) por dia previsto (teste, origens às 23 h)
{md_table(energy)}

## Teste de Diebold-Mariano (perda quadrática por dia de origem, Newey-West {config.DM_LAG_DAYS} dias)
Teste — melhor modelo no teste: {best_test}
{dm_block("test", best_test)}

Holdout — melhor modelo no holdout: {best}
{dm_block("holdout", best)}

## Análise por modelo
{chr(10).join(model_lines)}

## Notas metodológicas e limitações do estudo
- **Dados meteorológicos observados:** treino, holdout e teste usam os dados meteorológicos observados (reanálise ERA5), não a previsão meteorológica.
  É um cenário de "previsão do tempo perfeita": os erros são um limite inferior do que se teria em operação, e a
  comparação entre modelos e entre com_meteo/sem_meteo não é contaminada pelo erro da previsão do tempo. Por isso o
  erro dos modelos com dados meteorológicos quase não cresce com a antecedência; o dos modelos sem dados meteorológicos, sim.
- **Janela móvel:** origens horárias vizinhas compartilham quase todas as horas-alvo, então as previsões não são
  independentes. Os ICs (bootstrap em blocos) e o teste de Diebold-Mariano (perda por dia de origem, Newey-West)
  levam isso em conta. O treino usa origens com passo de {config.TRAIN_ORIGIN_STRIDE_H} h (primo com 24: todas as horas de origem aparecem).
- **Latência de dados:** a origem é a última hora com geração observada; em operação, o dado do ONS chega com atraso.
- **Dados meteorológicos agregados:** {dataset_info['n_points']} pontos posicionados sobre as usinas do SIGA/ANEEL (k-means ponderado pela
  potência dentro de cada estado) e combinados numa média nacional ponderada pela capacidade estimada (defasada) de cada
  estado. A geração distribuída (MMGD) é localizada só pelo estado.
- **Capacidade estimada:** soma das capacidades por usina, com janela encerrada {config.CAPACITY_LAG_DAYS} dias antes do dia alvo
  (conhecida na origem para os {config.HORIZON_DAYS} dias previstos). Usina nova só entra na soma depois desse atraso.
- **Sem vazamento:** janelas-alvo disjuntas entre conjuntos; outliers detectados e removidos só no treino; scalers,
  IsolationForest e modelos ajustados só com dados anteriores ao conjunto avaliado; lags conferidos recalculando as
  features com a série truncada na origem; teste nunca usado para seleção.
- **SVR:** ajustado numa amostra de {config.SVR_MAX_TRAIN:,} pares (origem, h) do treino por causa do custo quadrático.
"""
    path = config.OUTPUT_DIR / "relatorio.md"
    path.write_text(text, encoding="utf-8")
    logger.info(f"Relatório: {path}")
    return path
