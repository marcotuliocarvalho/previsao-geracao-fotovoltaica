# Previsão de geração fotovoltaica — relatório do estudo (V1, experimento `com_meteo`)

## Configuração
- Experimento: **com_meteo** — dados meteorológicos observados (reanálise ERA5) + calendário + lags. Compare com o outro experimento em `results/comparacao_meteo/`.
- Dados: geração horária de usinas fotovoltaicas do ONS (soma nacional), dados meteorológicos do Open-Meteo (ERA5) em 50 pontos de 26 estados, média ponderada pela capacidade estimada de cada estado.
- Normalização: capacidade estimada = soma por usina de 95% do máximo dos últimos 365 dias; usina sem geração há 3 dias sai da soma e usina com máximo de 30 dias abaixo de 50% do histórico entra com o máximo recente (janelas encerradas 8 dias antes do dia alvo).
- **Tarefa: janela móvel hora a hora.** A cada hora (origem) prevê-se a semana seguinte, hora a hora
  (antecedência h = 1..168 h). Cada conjunto contém as origens cuja janela-alvo inteira está no período dele.
- Treino: alvos 2023-06-30 00:00:00 → 2024-06-30 23:00:00 (8,641 origens; ajuste com passo de 5 h)
- Holdout: alvos 2024-07-01 00:00:00 → 2025-06-30 23:00:00 (8,593 origens; busca de grade com passo de 23 h, avaliação com passo de 1 h)
- Teste: alvos 2025-07-01 00:00:00 → 2026-06-30 23:00:00 (8,593 origens, passo de 1 h)
- Outliers removidos (só treino): 89 horas (1.01%) — {'isolation_forest': 89}
- Features: 41 (shortwave_radiation, direct_radiation, diffuse_radiation, direct_normal_irradiance, sunshine_duration, et0_fao_evapotranspiration, temperature, is_day, year_sin1, year_sin2, year_sin3, year_cos1, year_cos2, year_cos3, hour_sin1, hour_sin2, hour_sin3, hour_cos1, hour_cos2, hour_cos3, dow_sin, dow_cos, is_sat, is_sun, lag_sameh, lag_sameh2, lag_week, lag_mean7, lag_std7, pers_index, orig_y, orig_anom, orig_anom3, orig_index, last24_total, last24_peak, week_daily_mean, last24_ratio, orig_hour_sin, orig_hour_cos, horizon_h)
- Ambiente: {'python': '3.12.16', 'numpy': '2.5.4', 'pandas': '3.1.0', 'scikit-learn': '1.9.1', 'statsmodels': '0.15.0', 'xgboost': '3.4.1', 'torch': '2.15.0+cu132', 'cuda': True, 'gpu': 'NVIDIA GeForce RTX 3050 6GB Laptop GPU'}

As métricas agregam todos os pares (origem, h); cada hora-alvo entra uma vez por antecedência.
IC 95% do nRMSE: bootstrap em blocos de 7 dias de origem (500 reamostragens).

## Resultados — teste (nunca usado para escolhas)
| model | MAE_MW | RMSE_MW | MBE_MW | nMAE_% | nRMSE_% | IC95_nRMSE | MAPE_dia_% | R2 | erro_energia_diaria_% |
|---|---|---|---|---|---|---|---|---|---|
| GRU | 768.18 | 1,391.63 | 365.68 | 1.59 | 2.88 | [2.62; 3.13] | 7.72 | 0.99 | 3.32 |
| XGBoost | 1,022.67 | 1,408.10 | 380.69 | 2.12 | 2.92 | [2.75; 3.07] | 7.33 | 0.99 | 3.45 |
| SVR | 780.14 | 1,433.06 | 283.36 | 1.62 | 2.97 | [2.78; 3.16] | 7.37 | 0.99 | 2.57 |
| Regressão Linear | 839.53 | 1,493.46 | 276.71 | 1.74 | 3.10 | [2.88; 3.30] | 8.13 | 0.99 | 2.51 |
| Ridge | 885.52 | 1,566.12 | 374.71 | 1.84 | 3.25 | [3.06; 3.43] | 9.84 | 0.99 | 3.40 |
| SARIMAX | 954.46 | 1,707.91 | -174.08 | 1.98 | 3.54 | [3.38; 3.71] | 9.71 | 0.98 | -1.58 |
| Seasonal Naive | 1,046.56 | 1,955.54 | -5.08 | 2.17 | 4.05 | [3.78; 4.33] | 10.86 | 0.98 | -0.05 |
| Persistência | 1,199.90 | 2,254.88 | 0.15 | 2.49 | 4.67 | [4.51; 4.86] | 11.81 | 0.97 | 0.00 |

## Resultados — holdout (usado para escolher hiperparâmetros → levemente otimista)
| model | MAE_MW | RMSE_MW | MBE_MW | nMAE_% | nRMSE_% | IC95_nRMSE | MAPE_dia_% | R2 | erro_energia_diaria_% |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 983.99 | 1,470.92 | 473.17 | 2.44 | 3.65 | [3.27; 4.10] | 8.69 | 0.98 | 4.92 |
| SARIMAX | 879.84 | 1,557.92 | 185.43 | 2.19 | 3.87 | [3.45; 4.39] | 9.52 | 0.98 | 1.93 |
| Ridge | 905.64 | 1,573.91 | 470.90 | 2.25 | 3.91 | [3.48; 4.40] | 11.93 | 0.98 | 4.90 |
| Regressão Linear | 893.41 | 1,612.33 | 515.39 | 2.22 | 4.01 | [3.61; 4.43] | 9.61 | 0.98 | 5.36 |
| SVR | 917.92 | 1,692.45 | 578.04 | 2.28 | 4.20 | [3.77; 4.73] | 10.04 | 0.98 | 6.01 |
| GRU | 940.49 | 1,757.34 | 605.75 | 2.34 | 4.37 | [3.91; 4.88] | 10.92 | 0.98 | 6.30 |
| Seasonal Naive | 970.80 | 1,925.59 | 26.87 | 2.41 | 4.78 | [4.22; 5.36] | 11.50 | 0.97 | 0.28 |
| Persistência | 1,063.66 | 2,130.23 | 8.84 | 2.64 | 5.29 | [4.67; 5.96] | 12.17 | 0.97 | 0.09 |

## Skill score de RMSE vs Seasonal Naive (%)
| model | holdout | test | train |
|---|---|---|---|
| GRU | 8.74 | 28.84 | 53.97 |
| Persistência | -10.63 | -15.31 | 3.78 |
| Regressão Linear | 16.27 | 23.63 | 44.86 |
| Ridge | 18.26 | 19.91 | 36.35 |
| SARIMAX | 19.09 | 12.66 | 33.33 |
| SVR | 12.11 | 26.72 | 48.45 |
| Seasonal Naive | 0.00 | 0.00 | 0.00 |
| XGBoost | 23.61 | 27.99 | 40.81 |

## nRMSE (%) por dia de antecedência — holdout
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 3.57 | 3.63 | 3.65 | 3.67 | 3.69 | 3.68 | 3.68 |
| SARIMAX | 3.59 | 3.87 | 3.91 | 3.92 | 3.92 | 3.92 | 3.95 |
| Ridge | 3.73 | 3.87 | 3.95 | 3.99 | 3.98 | 3.92 | 3.92 |
| Regressão Linear | 3.89 | 3.97 | 4.02 | 4.04 | 4.06 | 4.04 | 4.02 |
| SVR | 4.05 | 4.24 | 4.28 | 4.30 | 4.27 | 4.17 | 4.11 |
| GRU | 4.15 | 4.25 | 4.34 | 4.40 | 4.44 | 4.43 | 4.53 |
| Seasonal Naive | 4.78 | 4.78 | 4.78 | 4.79 | 4.79 | 4.79 | 4.78 |
| Persistência | 4.41 | 5.34 | 5.56 | 5.69 | 5.74 | 5.37 | 4.78 |

## nRMSE (%) por dia de antecedência — teste
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 2.84 | 2.90 | 2.92 | 2.93 | 2.95 | 2.95 | 2.94 |
| SARIMAX | 3.27 | 3.54 | 3.59 | 3.59 | 3.59 | 3.58 | 3.61 |
| Ridge | 3.13 | 3.25 | 3.30 | 3.31 | 3.31 | 3.22 | 3.20 |
| Regressão Linear | 2.98 | 3.08 | 3.12 | 3.13 | 3.14 | 3.12 | 3.09 |
| SVR | 2.83 | 2.95 | 3.01 | 3.04 | 3.04 | 2.97 | 2.94 |
| GRU | 2.72 | 2.81 | 2.86 | 2.91 | 2.95 | 2.93 | 3.01 |
| Seasonal Naive | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | 4.06 | 4.06 |
| Persistência | 3.84 | 4.65 | 5.01 | 5.08 | 5.04 | 4.87 | 4.06 |

## nRMSE (%) em antecedências selecionadas (horas) — teste
| model | h=1 | h=3 | h=6 | h=12 | h=24 | h=48 | h=72 | h=120 | h=168 |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost | 2.79 | 2.81 | 2.84 | 2.85 | 2.84 | 2.90 | 2.93 | 2.96 | 2.95 |
| SARIMAX | 1.33 | 2.70 | 3.33 | 3.44 | 3.43 | 3.55 | 3.59 | 3.59 | 3.61 |
| Ridge | 3.01 | 3.06 | 3.13 | 3.15 | 3.13 | 3.28 | 3.33 | 3.35 | 3.19 |
| Regressão Linear | 2.88 | 2.93 | 2.98 | 3.00 | 2.99 | 3.09 | 3.14 | 3.19 | 3.11 |
| SVR | 2.74 | 2.79 | 2.81 | 2.80 | 2.90 | 2.98 | 3.05 | 3.05 | 2.95 |
| GRU | 3.02 | 2.78 | 2.71 | 2.71 | 2.65 | 2.76 | 2.81 | 2.87 | 3.23 |
| Seasonal Naive | 4.06 | 4.06 | 4.06 | 4.05 | 4.05 | 4.05 | 4.05 | 4.05 | 4.06 |
| Persistência | 3.84 | 3.84 | 3.84 | 3.84 | 3.84 | 4.65 | 5.01 | 5.05 | 4.06 |

Curva completa (1..168 h): `error_by_horizon_h_test.csv`, `fig10` e `fig23` (skill vs Seasonal Naive).

## Hora da origem
Para XGBoost, o nRMSE do 1º dia de antecedência (h = 1–24) vai de 2.80% (origem às 09h) a 2.85% (origem às 20h). Mapa completo hora da origem × dia de antecedência (teste): `fig22` e `error_origin_hour_x_lead_day_test.csv`.

## Estabilidade — revisão da previsão entre origens consecutivas (teste, % da capacidade)
Quanto a previsão de uma mesma hora-alvo muda quando a origem avança 1 h. Valores altos = previsão "nervosa".
| model | revisao_media_% | revisao_p95_% | revisao_h1_24_% |
|---|---|---|---|
| XGBoost | 0.018 | 0.107 | 0.015 |
| SARIMAX | 0.046 | 0.191 | 0.212 |
| Ridge | 0.048 | 0.222 | 0.040 |
| Regressão Linear | 0.068 | 0.323 | 0.062 |
| SVR | 0.074 | 0.330 | 0.071 |
| GRU | 0.147 | 0.547 | 0.243 |
| Seasonal Naive | 0.000 | 0.000 | 0.000 |
| Persistência | 0.071 | 0.000 | 0.000 |

## Energia diária — erro absoluto médio (%) por dia previsto (teste, origens às 23 h)
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| XGBoost | 5.62 | 5.72 | 5.77 | 5.80 | 5.86 | 5.84 | 5.80 |
| SARIMAX | 7.25 | 7.53 | 7.64 | 7.62 | 7.59 | 7.52 | 7.52 |
| Ridge | 5.93 | 6.10 | 6.13 | 6.25 | 6.32 | 6.14 | 5.98 |
| Regressão Linear | 5.27 | 5.41 | 5.47 | 5.53 | 5.56 | 5.49 | 5.30 |
| SVR | 5.02 | 5.23 | 5.34 | 5.51 | 5.54 | 5.34 | 5.25 |
| GRU | 5.57 | 5.84 | 5.88 | 5.97 | 6.07 | 6.04 | 6.17 |
| Seasonal Naive | 7.93 | 7.91 | 7.91 | 7.91 | 7.94 | 7.97 | 7.96 |
| Persistência | 7.54 | 9.54 | 10.59 | 10.85 | 10.86 | 10.27 | 7.96 |

## Teste de Diebold-Mariano (perda quadrática por dia de origem, Newey-West 7 dias)
Teste — melhor modelo no teste: GRU
- GRU vs Seasonal Naive: DM = -6.06, p = 3.49e-09 → significativamente melhor (5%)
- GRU vs Persistência: DM = -14.38, p = 2.61e-37 → significativamente melhor (5%)
- GRU vs Regressão Linear: DM = -3.75, p = 0.000204 → significativamente melhor (5%)
- GRU vs Ridge: DM = -6.00, p = 4.74e-09 → significativamente melhor (5%)
- GRU vs SVR: DM = -1.29, p = 0.199 → sem diferença significativa (5%)
- GRU vs XGBoost: DM = -0.50, p = 0.616 → sem diferença significativa (5%)
- GRU vs SARIMAX: DM = -5.13, p = 4.84e-07 → significativamente melhor (5%)

Holdout — melhor modelo no holdout: XGBoost
- XGBoost vs Seasonal Naive: DM = -5.24, p = 2.71e-07 → significativamente melhor (5%)
- XGBoost vs Persistência: DM = -6.00, p = 4.72e-09 → significativamente melhor (5%)
- XGBoost vs Regressão Linear: DM = -5.19, p = 3.53e-07 → significativamente melhor (5%)
- XGBoost vs Ridge: DM = -3.53, p = 0.000475 → significativamente melhor (5%)
- XGBoost vs SVR: DM = -4.57, p = 6.75e-06 → significativamente melhor (5%)
- XGBoost vs SARIMAX: DM = -2.62, p = 0.00924 → significativamente melhor (5%)
- XGBoost vs GRU: DM = -4.60, p = 5.92e-06 → significativamente melhor (5%)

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
- Holdout: RMSE 1,612 MW, nRMSE 4.01% [3.61; 4.43], viés +515 MW; teste: RMSE 1,493 MW, nRMSE 3.10% [2.88; 3.30]
- Antecedência (teste): nRMSE sobe de 2.98% (D+1) para 3.09% (D+7)
- Tempo de ajuste: 0.3 s (+ 1.7 s re-treino), GPU: não
- Pontos fortes: referência mais simples e totalmente interpretável
- Limitações: linear e sem regularização; sensível à colinearidade das features

### Ridge
- Hiperparâmetros escolhidos: `{'alpha': 100000.0}`; re-treino: `{'alpha': 100000.0}`
- Holdout: RMSE 1,574 MW, nRMSE 3.91% [3.48; 4.40], viés +471 MW; teste: RMSE 1,566 MW, nRMSE 3.25% [3.06; 3.43]
- Antecedência (teste): nRMSE sobe de 3.13% (D+1) para 3.20% (D+7)
- Tempo de ajuste: 0.2 s (+ 1.9 s re-treino), GPU: não
- Pontos fortes: rápido, estável e interpretável; regularização reduz a variância com features colineares (harmônicos, radiações)
- Limitações: linear: não captura a interação multiplicativa radiação × hora do dia

### SVR
- Hiperparâmetros escolhidos: `{'C': 0.03, 'epsilon': 0.01, 'gamma': 0.003}`; re-treino: `{'C': 0.03, 'epsilon': 0.01, 'gamma': 0.003}`
- Holdout: RMSE 1,692 MW, nRMSE 4.20% [3.77; 4.73], viés +578 MW; teste: RMSE 1,433 MW, nRMSE 2.97% [2.78; 3.16]
- Antecedência (teste): nRMSE sobe de 2.83% (D+1) para 2.94% (D+7)
- Tempo de ajuste: 7.3 s (+ 4.1 s re-treino), GPU: não
- Pontos fortes: kernel RBF modela não linearidade suave; robusto a ruído via margem ε
- Limitações: custo O(n²–n³) no treino (CPU): ajustado só numa amostra das amostras de treino; previsão lenta em centenas de milhares de pares (origem, h); pouco interpretável

### XGBoost
- Hiperparâmetros escolhidos: `{'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 5}`; re-treino: `{'max_depth': 4, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 5, 'n_estimators': 96}`
- Holdout: RMSE 1,471 MW, nRMSE 3.65% [3.27; 4.10], viés +473 MW; teste: RMSE 1,408 MW, nRMSE 2.92% [2.75; 3.07]
- Antecedência (teste): nRMSE sobe de 2.84% (D+1) para 2.94% (D+7)
- Tempo de ajuste: 1.2 s (+ 1.2 s re-treino), GPU: sim
- Pontos fortes: captura não linearidades e interações (radiação × hora × estação) com pouco pré-processamento; rápido em GPU; importâncias interpretáveis
- Limitações: não extrapola além da faixa vista no treino; previsões em degraus; depende de boas features de lag/meteorológicas

### SARIMAX
- Hiperparâmetros escolhidos: `{}`; re-treino: `{}`
- Holdout: RMSE 1,558 MW, nRMSE 3.87% [3.45; 4.39], viés +185 MW; teste: RMSE 1,708 MW, nRMSE 3.54% [3.38; 3.71]
- Antecedência (teste): nRMSE sobe de 3.27% (D+1) para 3.61% (D+7)
- Tempo de ajuste: 14.2 s (+ 22.7 s re-treino), GPU: não
- Pontos fortes: modelo estatístico clássico, interpretável (coeficientes, intervalos); o filtro de Kalman atualiza o estado a cada hora, o que favorece as primeiras horas de antecedência
- Limitações: linear nas exógenas; sazonalidade horária s=24 cara de estimar — ajustado só em janela curta; erro cresce rápido com a antecedência

### GRU
- Hiperparâmetros escolhidos: `{}`; re-treino: `{'hidden_size': 64, 'num_layers': 2, 'dropout': 0.2, 'bidirectional': True, 'lr': 0.001, 'weight_decay': 1e-05, 'batch_size': 64, 'max_epochs': 150, 'patience': 15, 'epochs': 12}`
- Holdout: RMSE 1,757 MW, nRMSE 4.37% [3.91; 4.88], viés +606 MW; teste: RMSE 1,392 MW, nRMSE 2.88% [2.62; 3.13]
- Antecedência (teste): nRMSE sobe de 2.72% (D+1) para 3.01% (D+7)
- Tempo de ajuste: 6.3 s (+ 4.6 s re-treino), GPU: sim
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
