# Os dados meteorológicos interferem na previsão? (dados observados)

Os dois experimentos são iguais em tudo (dados, divisão, outliers, grades, sementes), menos nas
features: `com_meteo` usa as variáveis meteorológicas medidas (reanálise ERA5); `sem_meteo` usa só
calendário, lags da geração e `is_day`. O SARIMAX sem dados meteorológicos vira SARIMA. O Seasonal Naive não usa
features e serve de controle: o erro dele tem de ser idêntico nos dois experimentos.

Como os dados meteorológicos são os observados (não uma previsão do tempo), o ganho abaixo é o **máximo** que os dados meteorológicos podem
trazer. Em operação, com previsão meteorológica, o ganho real é menor.

## Resumo
- Melhor modelo com dados meteorológicos (escolhido no holdout): **XGBoost** — no teste, nRMSE 2.92% com dados meteorológicos contra
  3.29% sem dados meteorológicos (RMSE 11.3% menor).
- Os dados meteorológicos melhoram significativamente (Diebold-Mariano, 5%) no teste em: GRU, XGBoost, SVR, Regressão Linear, Ridge, SARIMAX;
  no holdout em: XGBoost, SARIMAX, Ridge.

Previsão em janela móvel: uma origem a cada hora, prevendo as 168 h seguintes. O teste de
Diebold-Mariano usa a perda média por dia de origem (Newey-West com 7 dias).

## Teste (1 ano; avaliação final, nunca usada para escolhas)
| model | nRMSE_com_% | nRMSE_sem_% | ganho_RMSE_% | DM_stat | DM_p | conclusao_DM_5% |
|---|---|---|---|---|---|---|
| GRU | 2.88 | 3.39 | 14.91 | -3.77 | 0.00 | dados meteorológicos melhoram |
| XGBoost | 2.92 | 3.29 | 11.28 | -3.71 | 0.00 | dados meteorológicos melhoram |
| SVR | 2.97 | 3.38 | 12.05 | -3.68 | 0.00 | dados meteorológicos melhoram |
| Regressão Linear | 3.10 | 3.49 | 11.21 | -3.40 | 0.00 | dados meteorológicos melhoram |
| Ridge | 3.25 | 3.49 | 6.92 | -2.20 | 0.03 | dados meteorológicos melhoram |
| SARIMAX | 3.54 | 3.68 | 3.72 | -7.68 | 0.00 | dados meteorológicos melhoram |
| Seasonal Naive | 4.05 | 4.05 | 0.00 | nan | nan | idênticos |
| Persistência | 4.67 | 4.67 | 0.00 | nan | nan | idênticos |

## Holdout (1 ano; usado para escolher hiperparâmetros)
| model | nRMSE_com_% | nRMSE_sem_% | ganho_RMSE_% | DM_stat | DM_p | conclusao_DM_5% |
|---|---|---|---|---|---|---|
| XGBoost | 3.65 | 4.06 | 10.04 | -3.55 | 0.00 | dados meteorológicos melhoram |
| SARIMAX | 3.87 | 4.22 | 8.31 | -5.96 | 0.00 | dados meteorológicos melhoram |
| Ridge | 3.91 | 4.33 | 9.77 | -3.75 | 0.00 | dados meteorológicos melhoram |
| Regressão Linear | 4.01 | 4.33 | 7.55 | -1.95 | 0.05 | sem diferença significativa |
| SVR | 4.20 | 4.31 | 2.41 | -0.55 | 0.58 | sem diferença significativa |
| GRU | 4.37 | 4.76 | 8.21 | -1.62 | 0.11 | sem diferença significativa |
| Seasonal Naive | 4.78 | 4.78 | 0.00 | nan | nan | idênticos |
| Persistência | 5.29 | 5.29 | 0.00 | nan | nan | idênticos |

`ganho_RMSE_%` = 1 − RMSE com dados meteorológicos / RMSE sem dados meteorológicos. DM < 0 = com dados meteorológicos tem erro menor.

## nMAE (%) por tipo de dia — teste
Dias divididos em tercis do índice de céu claro (radiação do dia / maior radiação diária em ±15 dias).
| model | nublado com | nublado sem | parcial com | parcial sem | claro com | claro sem |
|---|---|---|---|---|---|---|
| GRU | 1.52 | 2.30 | 1.55 | 1.63 | 1.71 | 1.80 |
| Persistência | 2.53 | 2.53 | 2.43 | 2.43 | 2.49 | 2.49 |
| Regressão Linear | 1.59 | 2.49 | 1.77 | 2.01 | 1.87 | 2.18 |
| Ridge | 1.71 | 2.49 | 1.86 | 2.01 | 1.94 | 2.18 |
| SARIMAX | 1.82 | 1.91 | 1.96 | 1.99 | 2.16 | 2.24 |
| SVR | 1.50 | 2.27 | 1.61 | 1.67 | 1.75 | 1.91 |
| Seasonal Naive | 2.47 | 2.47 | 1.88 | 1.88 | 2.15 | 2.15 |
| XGBoost | 2.03 | 2.32 | 2.14 | 1.91 | 2.19 | 2.18 |

## Ganho dos dados meteorológicos (%) por dia de antecedência — teste
Redução do RMSE com dados meteorológicos em cada dia de antecedência (⌈h/24⌉). Sem dados meteorológicos, o erro cresce com a
antecedência porque os lags envelhecem; com os dados meteorológicos observados, a hora-alvo é "conhecida" e o erro
quase não cresce — por isso o ganho aumenta com a antecedência. Curva por hora: `figC5`.
| model | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|
| GRU | 8.73 | 13.99 | 16.39 | 16.56 | 16.19 | 16.08 | 14.90 |
| XGBoost | 4.53 | 9.43 | 11.60 | 12.75 | 13.38 | 13.29 | 12.53 |
| SVR | 5.77 | 9.73 | 11.99 | 13.13 | 13.93 | 14.46 | 13.75 |
| Regressão Linear | 5.68 | 9.42 | 11.44 | 12.32 | 12.88 | 13.10 | 12.40 |
| Ridge | 1.03 | 4.34 | 6.37 | 7.34 | 8.43 | 10.40 | 9.20 |
| SARIMAX | 2.82 | 3.64 | 3.87 | 3.90 | 3.88 | 3.89 | 3.85 |
| Seasonal Naive | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Persistência | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Erro por mês: `erro_por_mes.csv` e `figC3_erro_por_mes.png`. Ganho por antecedência: `ganho_por_antecedencia.csv`.
