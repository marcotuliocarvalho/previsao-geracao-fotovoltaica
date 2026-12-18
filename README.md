# Previsão horária da geração fotovoltaica agregada do Brasil

Código, resultados e texto do Trabalho de Conclusão de Curso em Ciência da Computação (UFSJ).
O estudo compara oito métodos de previsão da geração fotovoltaica nacional (ONS), hora a hora, com até
sete dias de antecedência. Em todo o período (treino, holdout e teste) os dados meteorológicos são os
**observados** (reanálise ERA5, via Open-Meteo). Nenhum conjunto usa previsão meteorológica.

O texto final (LaTeX, modelo UFSJ/abnTeX2) está em [`artigo/`](artigo/).

O estudo responde a duas perguntas:

1. **Qual modelo prevê melhor?** GRU, XGBoost, SARIMAX, SVR, Ridge, Regressão Linear e duas referências
   (Seasonal Naive e Persistência) prevêem a geração fotovoltaica nacional (ONS), hora a hora, com até
   7 dias de antecedência, em **janela móvel**: a cada hora sai uma nova previsão das 168 h seguintes.
2. **Os dados meteorológicos interferem na previsão?** Os mesmos modelos rodam duas vezes: com as
   variáveis meteorológicas e sem elas. A diferença de erro, testada por Diebold-Mariano, indica se
   elas interferem.

Como os dados meteorológicos são os observados, os erros representam uma "previsão meteorológica perfeita". Eles são um limite
inferior do erro em operação. Em troca, a comparação entre modelos não sofre com o erro da previsão
do tempo.

Os nomes de pastas, arquivos e experimentos (`com_clima`, `sem_clima`, `comparar_clima.py`,
`comparacao_clima/`) são identificadores do código e foram mantidos.

## Começo rápido

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # torch com CUDA (GPU)

.venv/bin/python scripts/run_study.py --skip-download   # com_clima + sem_clima + comparação (~1–1,5 h; o SVR é o mais lento)
```

Os dados já estão em `data/`, então `--skip-download` dispensa internet.

Outras formas de rodar:

```bash
.venv/bin/python scripts/run_study.py                                  # atualiza os dados antes (ONS + Open-Meteo)
.venv/bin/python scripts/run_study.py --skip-download --experimento com_clima   # só um experimento
.venv/bin/python scripts/run_study.py --skip-download --quick          # teste rápido do pipeline (~4 min por experimento)
.venv/bin/python scripts/run_study.py --skip-download --eval-stride 6  # avalia holdout/teste com origens a cada 6 h
.venv/bin/python scripts/run_study.py --skip-download --models xgboost gru
.venv/bin/python scripts/comparar_clima.py                             # refaz só a comparação
.venv/bin/python scripts/make_figures.py --experimento sem_clima       # refaz figuras sem re-treinar
.venv/bin/python scripts/robustez_sementes.py                          # GRU, XGBoost e SVR com várias sementes
.venv/bin/python scripts/robustez_estatistica.py                       # pares de modelos, Holm e ordem mensal
.venv/bin/python scripts/auditoria_vazamento.py                         # auditoria de vazamento (--experimento sem_clima)
```

## Estrutura

```
.
├── README.md              este guia
├── requirements.txt       versões das bibliotecas
├── artigo/                texto final do TCC (LaTeX, modelo UFSJ/abnTeX2); compile com `make`
│   └── figuras/           figuras usadas no texto
├── ingestion/             coleta de dados (ONS, Open-Meteo, pontos meteorológicos)
├── pipeline/              etapas do estudo (ver tabela abaixo)
│   └── models/            um arquivo por modelo, todos com a mesma interface
├── scripts/               pontos de entrada
│   ├── run_study.py           roda as etapas 1–8
│   ├── comparar_clima.py      etapa 8: com × sem dados meteorológicos
│   ├── make_figures.py        refaz as figuras a partir dos resultados salvos
│   ├── robustez_sementes.py   retreino com várias sementes
│   ├── robustez_estatistica.py testes entre pares de modelos
│   └── auditoria_vazamento.py auditoria de vazamento de dados
├── data/                  dados baixados (não versionados; recriados por run_study.py)
└── results/               gerado pelo run_study.py
    ├── com_clima/         outputs/ (métricas, relatorio.md) e figures/
    ├── sem_clima/         idem, sem as variáveis meteorológicas
    ├── comparacao_clima/  relatório, tabelas e figuras figC1–figC5
    └── robustez/          sementes, testes e auditoria
```

## As etapas, na ordem em que rodam

| Etapa | Arquivo | O que faz |
|---|---|---|
| 0 | `pipeline/config.py` | Reúne todas as decisões: datas, capacidade, variáveis meteorológicas, grades, sementes e o experimento |
| 1 | `pipeline/collect.py` | Baixa ou reaproveita a geração do ONS e os dados meteorológicos observados nos 50 pontos |
| 2 | `pipeline/features.py` | Soma a geração das usinas, estima a capacidade, normaliza (`y_norm = y / cap`) e monta as amostras (origem, antecedência) com variáveis meteorológicas, calendário, lags e estado da série na origem (`SampleBuilder`) |
| 3 | `pipeline/split.py` | Divide em treino, holdout e teste com datas fixas (ver abaixo) e gera as origens horárias de cada conjunto |
| 4 | `pipeline/outliers.py` | Detecta outliers só no treino (regras físicas + IsolationForest) |
| 5 | `pipeline/experiment.py` + `pipeline/models/` | Escolhe hiperparâmetros numa amostra do holdout, avalia em todas as origens do holdout, re-treina em treino+holdout e prevê todas as origens do teste |
| 6 | `pipeline/metrics.py` | Calcula MAE, RMSE, nRMSE, R², IC 95% por bootstrap em blocos e o teste de Diebold-Mariano |
| 7 | `pipeline/analysis.py`, `plots.py`, `report.py` | Erro por antecedência (h e dia), hora do alvo, hora da origem, mês; skill; estabilidade; energia diária; figuras e relatório |
| 8 | `scripts/comparar_clima.py` | Compara os experimentos com e sem dados meteorológicos |

## Janela móvel e divisão dos dados

A cada hora `o` (origem = última hora de geração observada) o modelo prevê as 168 horas seguintes
(`o+1 … o+168`, antecedência `h = 1…168 h`). Cada linha de dados é um par (origem, h).

| Conjunto | Horas-alvo | Origens | Uso |
|---|---|---|---|
| Treino | 30/06/2023 – 30/06/2024 | ~8,6 mil (ajuste usa passo de 5 h) | ajuste dos modelos (outliers removidos) |
| Holdout | 01/07/2024 – 30/06/2025 | ~8,6 mil (todas) | grade avaliada em origens a cada 23 h; o escolhido é avaliado em todas; depois re-treino em treino+holdout |
| Teste | 01/07/2025 – 30/06/2026 | ~8,6 mil (todas) | avaliação final, nunca usado em escolhas; base das análises detalhadas |

Cada conjunto só tem origens cuja janela-alvo inteira (168 h) cai no período dele, então nenhuma
hora-alvo aparece em dois conjuntos. Os passos 5 h e 23 h são primos com 24: todas as horas do dia
aparecem como origem. Datas e passos ficam em `pipeline/config.py` (`TRAIN_START`, `HOLDOUT_START`,
`TEST_START`, `TEST_END`, `TRAIN_ORIGIN_STRIDE_H`, `TUNE_ORIGIN_STRIDE_H`, `EVAL_ORIGIN_STRIDE_H`).
Os dados posteriores a 30/06/2026 (`TEST_END`) não são usados. Os 50 pontos meteorológicos são escolhidos
só com dados anteriores ao holdout; se `HOLDOUT_START` mudar, a escolha é refeita (`points_meta.json`
guarda o corte, e `--skip-download` recusa pontos escolhidos com outro corte).

Features de cada par (origem, h), alvo `t = o + h`:
- da hora-alvo: variáveis meteorológicas observadas e calendário;
- lags da mesma hora do dia conhecidos na origem: `t − 24·⌈h/24⌉`, o dia anterior a esse, `t − 168 h`,
  média e desvio dos 7 últimos dias conhecidos, e `pers_index` (média × índice da origem);
- estado da série na origem: último valor, anomalia (1 h e 3 h), índice da origem, total e pico das
  últimas 24 h, média diária da semana, hora da origem;
- a antecedência `horizon_h`.

Modelos em janela móvel: o GRU lê a sequência das 168 h-alvo de cada origem; o SARIMAX filtra a
série uma vez com o filtro de Kalman e propaga o estado de cada origem (equivale ao `forecast` do
statsmodels origem a origem); o SVR é ajustado numa amostra de 20 mil pares por causa do custo.

### Análises (`results/<experimento>/outputs/` e `figures/`)

| Arquivo | O que mostra |
|---|---|
| `metrics.csv`, `metrics_ci.csv` | métricas gerais e IC 95% do nRMSE (bootstrap em blocos de 7 dias de origem) |
| `error_by_horizon_h_*.csv`, `fig10`, `fig23` | erro e skill vs Seasonal Naive para cada antecedência de 1 a 168 h |
| `error_by_lead_day_*.csv` | erro por dia de antecedência (D+1 … D+7) |
| `error_origin_hour_x_lead_day_*.csv`, `fig22` | erro por hora da origem × dia de antecedência |
| `error_by_hour_*`, `error_by_month_*`, `fig11`–`fig13` | erro por hora do dia e por mês do alvo |
| `revision_*.csv` | estabilidade: quanto a previsão de uma mesma hora muda de uma origem para a seguinte |
| `daily_energy_error_by_lead_*.csv`, `fig19`, `fig26` | erro da energia diária prevista às 23 h para D+1 … D+7 |
| `diebold_mariano_*`, `fig18` | DM entre pares de modelos (perda por dia de origem, Newey-West 7 dias) |
| `fig24` | como a previsão de um dia nublado muda conforme a origem se aproxima |
| `fig25` | nRMSE com IC 95% |

## Os dois experimentos

| | `com_clima` | `sem_clima` |
|---|---|---|
| Variáveis meteorológicas observadas (radiação global, direta, difusa, DNI, horas de sol, ET0, temperatura) | sim | não |
| `is_day` (sol acima do horizonte) | sim | sim — é geometria solar, não variável meteorológica |
| Calendário (hora, dia do ano, dia da semana) | sim | sim |
| Lags da geração (conhecidos na origem da previsão) | sim | sim |
| SARIMAX | com radiação e temperatura exógenas | SARIMA puro |
| Seasonal Naive | igual | igual (controle: o erro tem de ser idêntico) |

Todo o resto é igual nos dois: mesmas horas, mesma divisão, mesmos outliers, mesmas grades e mesma
semente. A variável de ambiente `EXPERIMENTO` escolhe o experimento, e `run_study.py` a define.

### Como ler a comparação (`results/comparacao_clima/`)

- `relatorio_clima.md`: resumo em texto e tabelas.
- `metricas_com_vs_sem.csv`: nRMSE/nMAE/R² de cada modelo nos dois experimentos.
  - `ganho_RMSE_%` = 1 − RMSE com / RMSE sem dados meteorológicos. Valor positivo = os dados meteorológicos reduzem o erro.
  - `DM_stat`, `DM_p`: teste de Diebold-Mariano entre a versão com e a versão sem dados meteorológicos do mesmo modelo.
    DM negativo com p < 0,05 = a versão com dados meteorológicos é significativamente melhor.
  - Teste e holdout têm 1 ano cada; o teste é a avaliação principal (nunca usado em escolhas).
- `ganho_por_antecedencia.csv`, `figC5`: nRMSE com e sem dados meteorológicos e o ganho para cada antecedência.
  Sem dados meteorológicos o erro cresce com h (os lags envelhecem); com eles quase não cresce.
- `figC1`: nRMSE com × sem dados meteorológicos por modelo.
- `figC2`: erro por tipo de dia (nublado, parcial, claro). Os dados meteorológicos devem ajudar mais nos dias nublados,
  que os lags não conseguem antecipar.
- `figC2`, `figC3`, `figC5` e `figC4` usam o teste.
- `figC4`: a semana mais nublada do teste (previsão emitida na véspera às 23 h), observado × melhor modelo com e sem dados meteorológicos.

## Como o estudo evita vazamento de dados

- A divisão é cronológica e as janelas-alvo dos conjuntos não se sobrepõem. `experiment.leakage_checks` confere isso.
- Os lags só usam geração observada até a origem. `leakage_checks` recalcula as features de 40 origens
  com a série truncada na origem e exige o mesmo resultado.
- A janela da capacidade termina 8 dias antes do dia alvo, então a capacidade dos 7 dias previstos é conhecida na origem.
- Os pontos meteorológicos são escolhidos só com dados anteriores ao holdout.
- Scalers, IsolationForest e modelos são ajustados só com dados anteriores ao conjunto avaliado.
- O teste nunca entra em nenhuma escolha.
- Exceção consciente: os dados meteorológicos são os observados, e não os previstos. Na hora alvo eles não
  seriam conhecidos na origem. Assim se isola o efeito dessas variáveis sem o erro da previsão meteorológica.

## Limitações conhecidas

- **Dados meteorológicos observados usados como previsão:** os erros são otimistas em relação à operação real.
- **Dados meteorológicos agregados:** 50 pontos sobre as usinas do SIGA/ANEEL, média ponderada pela capacidade de cada
  estado. A geração distribuída (MMGD) só tem o estado como localização.
- **Início do treino:** em mai/2023 o ONS passou a incluir muitas usinas de uma vez. A capacidade
  defasada atrasa cerca de 2 semanas e `y_norm` chega a 2,5. A regra `acima_da_capacidade` tira essas
  horas do treino.
- **Previsões dependentes:** origens vizinhas compartilham horas-alvo. ICs e teste DM usam blocos/dias de origem para não superestimar a significância.
- **Latência:** a origem supõe a geração conhecida até a hora anterior; em operação, o dado do ONS chega com atraso.
- **Custo:** cada modelo prevê ~1,4 milhão de pares no holdout. O SVR é o gargalo (CPU); `--eval-stride` reduz as origens avaliadas.
