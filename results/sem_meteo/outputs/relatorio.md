# Previsão de geração fotovoltaica — relatório do estudo (V1, experimento `sem_meteo`)

## Configuração
- Experimento: **sem_meteo** — só calendário + lags (+ is_day, geometria solar). Compare com o outro experimento em `results/comparacao_meteo/`.
- Dados: geração horária de usinas fotovoltaicas do ONS (soma nacional), dados meteorológicos do Open-Meteo (ERA5) em 50 pontos de 26 estados, média ponderada pela capacidade estimada de cada estado.
- Normalização: capacidade estimada = soma por usina de 95% do máximo dos últimos 365 dias; usina sem geração há 3 dias sai da soma e usina com máximo de 30 dias abaixo de 50% do histórico entra com o máximo recente (janelas encerradas 8 dias antes do dia alvo).
- **Tarefa: janela móvel hora a hora.** A cada hora (origem) prevê-se a semana seguinte, hora a hora
  (antecedência h = 1..168 h). Cada conjunto contém as origens cuja janela-alvo inteira está no período dele.
- Treino: alvos 2023-06-30 00:00:00 → 2024-06-30 23:00:00 (8,641 origens; ajuste com passo de 5 h)
- Holdout: alvos 2024-07-01 00:00:00 → 2025-06-30 23:00:00 (8,593 origens; busca de grade com passo de 23 h, avaliação com passo de 1 h)
- Teste: alvos 2025-07-01 00:00:00 → 2026-06-30 23:00:00 (8,593 origens, passo de 1 h)
- Outliers removidos (só treino): 89 horas (1.01%) — {'isolation_forest': 89}
- Features: 34 (is_day, year_sin1, year_sin2, year_sin3, year_cos1, year_cos2, year_cos3, hour_sin1, hour_sin2, hour_sin3, hour_cos1, hour_cos2, hour_cos3, dow_sin, dow_cos, is_sat, is_sun, lag_sameh, lag_sameh2, lag_week, lag_mean7, lag_std7, pers_index, orig_y, orig_anom, orig_anom3, orig_index, last24_total, last24_peak, week_daily_mean, last24_ratio, orig_hour_sin, orig_hour_cos, horizon_h)
- Ambiente: {'python': '3.12.16', 'numpy': '2.5.4', 'pandas': '3.1.0', 'scikit-learn': '1.9.1', 'statsmodels': '0.15.0', 'xgboost': '3.4.1', 'torch': '2.15.0+cu132', 'cuda': True, 'gpu': 'NVIDIA GeForce RTX 3050 6GB Laptop GPU'}

As métricas agregam todos os pares (origem, h); cada hora-alvo entra uma vez por antecedência.
IC 95% do nRMSE: bootstrap em blocos de 7 dias de origem (500 reamostragens).

## Resultados — teste (nunca usado para escolhas)
| model | MAE_MW | RMSE_MW | MBE_MW | nMAE_% | nRMSE_% | IC95_nRMSE | MAPE_dia_% | R2 | erro_energia_diaria_% |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 1,031.83 | 1,587.20 | 215.68 | 2.14 | 3.29 | [3.13; 3.48] | 8.89 | 0.99 | 1.96 |
| SVR | 943.84 | 1,629.48 | 302.01 | 1.96 | 3.38 | [3.20; 3.57] | 9.37 | 0.98 | 2.74 |
| GRU | 924.78 | 1,635.53 | 361.66 | 1.92 | 3.39 | [3.21; 3.63] | 9.48 | 0.98 | 3.28 |
| Regressão Linear | 1,075.91 | 1,681.98 | 375.24 | 2.23 | 3.49 | [3.34; 3.66] | 10.33 | 0.98 | 3.40 |
| Ridge | 1,075.54 | 1,682.49 | 375.67 | 2.23 | 3.49 | [3.34; 3.66] | 10.34 | 0.98 | 3.41 |
| SARIMAX | 988.69 | 1,773.81 | -194.26 | 2.05 | 3.68 | [3.51; 3.85] | 10.02 | 0.98 | -1.76 |
| Seasonal Naive | 1,046.56 | 1,955.54 | -5.08 | 2.17 | 4.05 | [3.78; 4.33] | 10.86 | 0.98 | -0.05 |
| Persistência | 1,199.90 | 2,254.88 | 0.15 | 2.49 | 4.67 | [4.51; 4.86] | 11.81 | 0.97 | 0.00 |

## Resultados — holdout (usado para escolher hiperparâmetros → levemente otimista)
| model | MAE_MW | RMSE_MW | MBE_MW | nMAE_% | nRMSE_% | IC95_nRMSE | MAPE_dia_% | R2 | erro_energia_diaria_% |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 981.51 | 1,635.07 | 206.62 | 2.44 | 4.06 | [3.60; 4.63] | 9.87 | 0.98 | 2.15 |
| SARIMAX | 878.20 | 1,699.04 | -25.94 | 2.18 | 4.22 | [3.77; 4.74] | 10.49 | 0.98 | -0.27 |
| SVR | 988.15 | 1,734.25 | 473.51 | 2.45 | 4.31 | [3.77; 4.93] | 10.68 | 0.98 | 4.93 |
| Regressão Linear | 1,092.93 | 1,743.98 | 522.64 | 2.71 | 4.33 | [3.80; 4.95] | 11.47 | 0.98 | 5.44 |
| Ridge | 1,092.73 | 1,744.30 | 522.73 | 2.71 | 4.33 | [3.81; 4.95] | 11.49 | 0.98 | 5.44 |
| GRU | 1,081.37 | 1,914.48 | 560.41 | 2.69 | 4.76 | [4.22; 5.49] | 12.46 | 0.97 | 5.83 |
| Seasonal Naive | 970.80 | 1,925.59 | 26.87 | 2.41 | 4.78 | [4.22; 5.36] | 11.50 | 0.97 | 0.28 |
| Persistência | 1,063.66 | 2,130.23 | 8.84 | 2.64 | 5.29 | [4.67; 5.96] | 12.17 | 0.97 | 0.09 |

## Skill score de RMSE vs Seasonal Naive (%)
| model | holdout | test | train |
|---|---|---|---|
| GRU | 0.58 | 16.36 | 35.74 |
| Persistência | -10.63 | -15.31 | 3.78 |
| Regressão Linear | 9.43 | 13.99 | 23.89 |
| Ridge | 9.41 | 13.96 | 23.86 |
| SARIMAX | 11.76 | 9.29 | 20.15 |
| SVR | 9.94 | 16.67 | 25.52 |
| Seasonal Naive | 0.00 | 0.00 | 0.00 |
| XGBoost | 15.09 | 18.84 | 27.77 |

## nRMSE (%) por dia de antecedência — holdout
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 3.65 | 3.96 | 4.09 | 4.15 | 4.19 | 4.17 | 4.19 |
| SARIMAX | 3.81 | 4.20 | 4.26 | 4.29 | 4.30 | 4.30 | 4.35 |
| SVR | 3.86 | 4.26 | 4.39 | 4.45 | 4.44 | 4.37 | 4.37 |
| Regressão Linear | 3.95 | 4.24 | 4.37 | 4.44 | 4.47 | 4.43 | 4.40 |
| Ridge | 3.95 | 4.24 | 4.37 | 4.44 | 4.47 | 4.43 | 4.41 |
| GRU | 4.32 | 4.58 | 4.77 | 4.85 | 4.85 | 4.85 | 5.04 |
| Seasonal Naive | 4.78 | 4.78 | 4.78 | 4.79 | 4.79 | 4.79 | 4.78 |
| Persistência | 4.41 | 5.34 | 5.56 | 5.69 | 5.74 | 5.37 | 4.78 |

## nRMSE (%) por dia de antecedência — teste
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 2.97 | 3.20 | 3.30 | 3.36 | 3.40 | 3.40 | 3.36 |
| SARIMAX | 3.36 | 3.67 | 3.73 | 3.74 | 3.73 | 3.73 | 3.75 |
| SVR | 3.00 | 3.27 | 3.42 | 3.50 | 3.53 | 3.47 | 3.41 |
| Regressão Linear | 3.16 | 3.40 | 3.52 | 3.57 | 3.61 | 3.60 | 3.52 |
| Ridge | 3.16 | 3.40 | 3.52 | 3.57 | 3.61 | 3.60 | 3.53 |
| GRU | 2.98 | 3.26 | 3.42 | 3.49 | 3.52 | 3.50 | 3.54 |
| Seasonal Naive | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | 4.06 | 4.06 |
| Persistência | 3.84 | 4.65 | 5.01 | 5.08 | 5.04 | 4.87 | 4.06 |

## nRMSE (%) em antecedências selecionadas (horas) — teste
| model | h=1 | h=3 | h=6 | h=12 | h=24 | h=48 | h=72 | h=120 | h=168 |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 2.82 | 2.90 | 2.97 | 3.03 | 2.97 | 3.21 | 3.33 | 3.44 | 3.38 |
| SARIMAX | 1.33 | 2.72 | 3.41 | 3.54 | 3.55 | 3.69 | 3.74 | 3.73 | 3.75 |
| SVR | 2.78 | 2.88 | 2.99 | 3.05 | 3.04 | 3.28 | 3.46 | 3.56 | 3.40 |
| Regressão Linear | 2.94 | 3.03 | 3.17 | 3.25 | 3.14 | 3.42 | 3.57 | 3.69 | 3.56 |
| Ridge | 2.93 | 3.03 | 3.16 | 3.25 | 3.14 | 3.42 | 3.57 | 3.69 | 3.57 |
| GRU | 2.74 | 2.95 | 2.87 | 3.00 | 3.10 | 3.36 | 3.49 | 3.55 | 4.01 |
| Seasonal Naive | 4.06 | 4.06 | 4.06 | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | 4.06 |
| Persistência | 3.84 | 3.84 | 3.84 | 3.84 | 3.84 | 4.65 | 5.01 | 5.05 | 4.06 |

Curva completa (1..168 h): `error_by_horizon_h_test.csv`, `fig10` e `fig23` (skill vs Seasonal Naive).

## Hora da origem
Para XGBoost, o nRMSE do 1º dia de antecedência (h = 1–24) vai de 2.86% (origem às 08h) a 3.03% (origem às 00h). Mapa completo hora da origem × dia de antecedência (teste): `fig22` e `error_origin_hour_x_lead_day_test.csv`.

## Estabilidade — revisão da previsão entre origens consecutivas (teste, % da capacidade)
Quanto a previsão de uma mesma hora-alvo muda quando a origem avança 1 h. Valores altos = previsão "nervosa".
| model | revisao_media_% | revisao_p95_% | revisao_h1_24_% |
|---|---|---|---|
| XGBoost | 0.044 | 0.282 | 0.034 |
| SARIMAX | 0.043 | 0.190 | 0.185 |
| SVR | 0.099 | 0.442 | 0.092 |
| Regressão Linear | 0.095 | 0.395 | 0.086 |
| Ridge | 0.096 | 0.398 | 0.087 |
| GRU | 0.177 | 0.672 | 0.300 |
| Seasonal Naive | 0.000 | 0.000 | 0.000 |
| Persistência | 0.071 | 0.000 | 0.000 |

## Energia diária — erro absoluto médio (%) por dia previsto (teste, origens às 23 h)
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 6.18 | 6.61 | 6.83 | 6.97 | 7.08 | 6.98 | 6.88 |
| SARIMAX | 7.57 | 7.91 | 8.03 | 8.01 | 7.97 | 7.90 | 7.90 |
| SVR | 6.34 | 6.78 | 7.02 | 7.22 | 7.27 | 7.04 | 6.95 |
| Regressão Linear | 6.86 | 7.11 | 7.29 | 7.41 | 7.50 | 7.43 | 7.22 |
| Ridge | 6.86 | 7.11 | 7.29 | 7.40 | 7.50 | 7.42 | 7.22 |
| GRU | 6.05 | 6.82 | 7.31 | 7.46 | 7.58 | 7.49 | 7.53 |
| Seasonal Naive | 7.93 | 7.91 | 7.91 | 7.91 | 7.94 | 7.97 | 7.96 |
| Persistência | 7.54 | 9.54 | 10.59 | 10.85 | 10.86 | 10.27 | 7.96 |

## Teste de Diebold-Mariano (perda quadrática por dia de origem, Newey-West 7 dias)
Teste — melhor modelo no teste: XGBoost
- XGBoost vs Seasonal Naive: DM = -6.94, p = 1.87e-11 → significativamente melhor (5%)
- XGBoost vs Persistência: DM = -14.74, p = 8.97e-39 → significativamente melhor (5%)
- XGBoost vs Regressão Linear: DM = -5.37, p = 1.43e-07 → significativamente melhor (5%)
- XGBoost vs Ridge: DM = -5.34, p = 1.64e-07 → significativamente melhor (5%)
- XGBoost vs SVR: DM = -1.86, p = 0.0638 → sem diferença significativa (5%)
- XGBoost vs SARIMAX: DM = -4.99, p = 9.24e-07 → significativamente melhor (5%)
- XGBoost vs GRU: DM = -1.15, p = 0.253 → sem diferença significativa (5%)

Holdout — melhor modelo no holdout: XGBoost
- XGBoost vs Seasonal Naive: DM = -4.59, p = 6.05e-06 → significativamente melhor (5%)
- XGBoost vs Persistência: DM = -5.66, p = 3.08e-08 → significativamente melhor (5%)
- XGBoost vs Regressão Linear: DM = -3.47, p = 0.000575 → significativamente melhor (5%)
- XGBoost vs Ridge: DM = -3.47, p = 0.000578 → significativamente melhor (5%)
- XGBoost vs SVR: DM = -2.71, p = 0.00698 → significativamente melhor (5%)
- XGBoost vs SARIMAX: DM = -2.12, p = 0.0345 → significativamente melhor (5%)
- XGBoost vs GRU: DM = -4.24, p = 2.82e-05 → significativamente melhor (5%)

## Análise por modelo
### Seasonal Naive
- Hiperparâmetros escolhidos: `{}`; re-treino: `{}`
- Holdout: RMSE 1,926 MW, nRMSE 4.78% [4.22; 5.36], viés +27 MW; teste: RMSE 1,956 MW, nRMSE 4.05% [3.78; 4.33]
- Antecedência (teste): nRMSE sobe de 4.05% (D+1) para 4.06% (D+7)
- Tempo de ajuste: 0.0 s (+ 0.0 s re-treino), GPU: não
- Pontos fortes: referência sem parâmetros; capta o perfil diário e o tamanho do parque
- Limitações: ignora os dados meteorológicos e a informação mais recente: o erro não cai quando a origem se aproxima

### Persistência
- Hiperparâmetros escolhidos: `{}`; re-treino: `{}`
- Holdout: RMSE 2,130 MW, nRMSE 5.29% [4.67; 5.96], viés +9 MW; teste: RMSE 2,255 MW, nRMSE 4.67% [4.51; 4.86]
- Antecedência (teste): nRMSE sobe de 3.84% (D+1) para 4.06% (D+7)
- Tempo de ajuste: 0.0 s (+ 0.0 s re-treino), GPU: não
- Pontos fortes: referência sem parâmetros que usa o dia mais recente conhecido: forte nas primeiras 24 h
- Limitações: ignora os dados meteorológicos; o erro sobe a cada dia de antecedência até igualar o Seasonal Naive em 168 h

### Regressão Linear
- Hiperparâmetros escolhidos: `{}`; re-treino: `{}`
- Holdout: RMSE 1,744 MW, nRMSE 4.33% [3.80; 4.95], viés +523 MW; teste: RMSE 1,682 MW, nRMSE 3.49% [3.34; 3.66]
- Antecedência (teste): nRMSE sobe de 3.16% (D+1) para 3.52% (D+7)
- Tempo de ajuste: 0.2 s (+ 0.4 s re-treino), GPU: não
- Pontos fortes: referência mais simples e totalmente interpretável
- Limitações: linear e sem regularização; sensível à colinearidade das features

### Ridge
- Hiperparâmetros escolhidos: `{'alpha': 100.0}`; re-treino: `{'alpha': 100.0}`
- Holdout: RMSE 1,744 MW, nRMSE 4.33% [3.81; 4.95], viés +523 MW; teste: RMSE 1,682 MW, nRMSE 3.49% [3.34; 3.66]
- Antecedência (teste): nRMSE sobe de 3.16% (D+1) para 3.53% (D+7)
- Tempo de ajuste: 0.1 s (+ 0.2 s re-treino), GPU: não
- Pontos fortes: rápido, estável e interpretável; regularização reduz a variância com features colineares (harmônicos, radiações)
- Limitações: linear: não captura a interação multiplicativa radiação × hora do dia

### SVR
- Hiperparâmetros escolhidos: `{'C': 0.03, 'epsilon': 0.01, 'gamma': 0.003}`; re-treino: `{'C': 0.03, 'epsilon': 0.01, 'gamma': 0.003}`
- Holdout: RMSE 1,734 MW, nRMSE 4.31% [3.77; 4.93], viés +474 MW; teste: RMSE 1,629 MW, nRMSE 3.38% [3.20; 3.57]
- Antecedência (teste): nRMSE sobe de 3.00% (D+1) para 3.41% (D+7)
- Tempo de ajuste: 3.7 s (+ 3.8 s re-treino), GPU: não
- Pontos fortes: kernel RBF modela não linearidade suave; robusto a ruído via margem ε
- Limitações: custo O(n²–n³) no treino (CPU): ajustado só numa amostra das amostras de treino; previsão lenta em centenas de milhares de pares (origem, h); pouco interpretável

### XGBoost
- Hiperparâmetros escolhidos: `{'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 5}`; re-treino: `{'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 5, 'n_estimators': 114}`
- Holdout: RMSE 1,635 MW, nRMSE 4.06% [3.60; 4.63], viés +207 MW; teste: RMSE 1,587 MW, nRMSE 3.29% [3.13; 3.48]
- Antecedência (teste): nRMSE sobe de 2.97% (D+1) para 3.36% (D+7)
- Tempo de ajuste: 1.1 s (+ 0.8 s re-treino), GPU: sim
- Pontos fortes: captura não linearidades e interações (radiação × hora × estação) com pouco pré-processamento; rápido em GPU; importâncias interpretáveis
- Limitações: não extrapola além da faixa vista no treino; previsões em degraus; depende de boas features de lag/meteorológicas

### SARIMAX
- Hiperparâmetros escolhidos: `{}`; re-treino: `{}`
- Holdout: RMSE 1,699 MW, nRMSE 4.22% [3.77; 4.74], viés -26 MW; teste: RMSE 1,774 MW, nRMSE 3.68% [3.51; 3.85]
- Antecedência (teste): nRMSE sobe de 3.36% (D+1) para 3.75% (D+7)
- Tempo de ajuste: 7.8 s (+ 6.2 s re-treino), GPU: não
- Pontos fortes: modelo estatístico clássico, interpretável (coeficientes, intervalos); o filtro de Kalman atualiza o estado a cada hora, o que favorece as primeiras horas de antecedência
- Limitações: linear nas exógenas; sazonalidade horária s=24 cara de estimar — ajustado só em janela curta; erro cresce rápido com a antecedência

### GRU
- Hiperparâmetros escolhidos: `{}`; re-treino: `{'hidden_size': 64, 'num_layers': 2, 'dropout': 0.2, 'bidirectional': True, 'lr': 0.001, 'weight_decay': 1e-05, 'batch_size': 64, 'max_epochs': 150, 'patience': 15, 'epochs': 14}`
- Holdout: RMSE 1,914 MW, nRMSE 4.76% [4.22; 5.49], viés +560 MW; teste: RMSE 1,636 MW, nRMSE 3.39% [3.21; 3.63]
- Antecedência (teste): nRMSE sobe de 2.98% (D+1) para 3.54% (D+7)
- Tempo de ajuste: 6.5 s (+ 5.0 s re-treino), GPU: sim
- Pontos fortes: aprende de forma conjunta a semana prevista (sequência de 168 h) e relações não lineares entre variáveis meteorológicas, antecedência e geração
- Limitações: maior custo de treino, sensível a hiperparâmetros e à semente; erro maior nas pontas da sequência (h = 1 e h = 168, efeito de borda da GRU bidirecional); pouco interpretável


## Notas metodológicas e limitações do estudo
- **Dados meteorológicos observados:** treino, holdout e teste usam os dados meteorológicos observados (reanálise ERA5), não a previsão meteorológica.
  É um cenário de "previsão do tempo perfeita": os erros são um limite inferior do que se teria em operação, e a
  comparação entre modelos e entre com_meteo/sem_meteo não é contaminada pelo erro da previsão do tempo. Por isso o
  erro dos modelos com dados meteorológicos quase não cresce com a antecedência; o dos modelos sem dados meteorológicos, sim.
- **Janela móvel:** origens horárias vizinhas compartilham quase todas as horas-alvo, então as previsões não são
  independentes. Os ICs (bootstrap em blocos) e o teste de Diebold-Mariano (perda por dia de origem, Newey-West)
  levam isso em conta. O treino usa origens com passo de 5 h (primo com 24: todas as horas de origem aparecem).
- **Latência de dados:** a origem é a última hora com geração observada; em operação, o dado do ONS chega com atraso.
- **Dados meteorológicos agregados:** 50 pontos posicionados sobre as usinas do SIGA/ANEEL (k-means ponderado pela
  potência dentro de cada estado) e combinados numa média nacional ponderada pela capacidade estimada (defasada) de cada
  estado. A geração distribuída (MMGD) é localizada só pelo estado.
- **Capacidade estimada:** soma das capacidades por usina, com janela encerrada 8 dias antes do dia alvo
  (conhecida na origem para os 7 dias previstos). Usina nova só entra na soma depois desse atraso.
- **Sem vazamento:** janelas-alvo disjuntas entre conjuntos; outliers detectados e removidos só no treino; scalers,
  IsolationForest e modelos ajustados só com dados anteriores ao conjunto avaliado; lags conferidos recalculando as
  features com a série truncada na origem; teste nunca usado para seleção.
- **SVR:** ajustado numa amostra de 20,000 pares (origem, h) do treino por causa do custo quadrático.
