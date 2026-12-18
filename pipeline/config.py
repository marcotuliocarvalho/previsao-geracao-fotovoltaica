"""Configuração central do estudo: caminhos, datas de corte, sementes e hiperparâmetros.

Todas as decisões metodológicas ficam aqui para que o experimento seja reproduzível e
auditável sem precisar ler o código de cada etapa.

Versão V1: os dados meteorológicos vem SEMPRE da reanálise ERA5 (dados meteorológicos observados) em treino, holdout e
teste. A comparação entre modelos usa só valores reais, sem previsão meteorológica.

Dois experimentos respondem à pergunta "os dados meteorológicos interferem na previsão?":
  * com_meteo — modelos recebem dados meteorológicos observados + calendário + lags;
  * sem_meteo — mesmos modelos, mesmas horas e mesmos outliers, sem as variáveis meteorológicas
                (fica só `is_day`, que é geometria solar, não variável meteorológica).
O experimento é escolhido pela variável de ambiente EXPERIMENTO (run_study.py a define).
"""
import os
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------------------- caminhos
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOLAR_PATH = DATA_DIR / "solar" / "ons_solar.parquet"
WEATHER_DIR = DATA_DIR / "weather"
WEATHER_POINTS_PATH = WEATHER_DIR / "points.json"
SIGA_PATH = DATA_DIR / "aneel" / "siga.csv"

# ------------------------------------------------------------------------------- experimento
EXPERIMENTS = {
    "com_meteo": "dados meteorológicos observados (reanálise ERA5) + calendário + lags",
    "sem_meteo": "só calendário + lags (+ is_day, geometria solar)",
}
EXPERIMENT = os.environ.get("EXPERIMENTO", "com_meteo")
if EXPERIMENT not in EXPERIMENTS:
    raise ValueError(f"EXPERIMENTO inválido: {EXPERIMENT!r} (use {list(EXPERIMENTS)})")
USE_WEATHER = EXPERIMENT == "com_meteo"

RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / EXPERIMENT / "outputs"
FIGURE_DIR = RESULTS_DIR / EXPERIMENT / "figures"
COMPARISON_DIR = RESULTS_DIR / "comparacao_meteo"

SEED = 42

# ------------------------------------------------------------------------------- divisão
# Janela móvel hora a hora: a cada hora o (origem) emite-se uma previsão das HORIZON_HOURS horas
# seguintes (o+1 .. o+168, antecedência h = 1..168 h). A origem `o` é a última hora de geração
# observada. Cada conjunto contém as origens cuja janela-alvo INTEIRA cai dentro do período dele:
#   treino : alvos em 30/06/2023 .. 30/06/2024 23:00  (1 ano)
#   holdout: alvos em 01/07/2024 .. 30/06/2025 23:00  (1 ano; escolha de hiperparâmetros)
#   teste  : alvos em 01/07/2025 .. 30/06/2026 23:00  (1 ano; nunca usado em escolhas)
# Assim nenhuma hora-alvo aparece em dois conjuntos. TEST_END fixa o último dia (inclusive);
# None = último dia com geração e dados meteorológicos completos. Os dados posteriores a TEST_END não são usados.
TRAIN_START = pd.Timestamp("2023-06-30")
HOLDOUT_START = pd.Timestamp("2024-07-01")
TEST_START = pd.Timestamp("2025-07-01")
TEST_END = pd.Timestamp("2026-06-30")

HORIZON_DAYS = 7
HORIZON_HOURS = 24 * HORIZON_DAYS

# Passo entre origens (horas). Holdout e teste são avaliados em TODAS as origens (passo 1). No
# treino, origens vizinhas repetem quase a mesma informação (168 previsões de cada hora-alvo); um
# passo primo com 24 mantém todas as horas de origem representadas e reduz memória e tempo.
TRAIN_ORIGIN_STRIDE_H = 5
EVAL_ORIGIN_STRIDE_H = 1
# A busca de hiperparâmetros usa uma amostra do holdout (passo 23 h, também primo com 24: ~375
# origens espalhadas pelo ano todo). O modelo escolhido é depois avaliado em todas as origens.
TUNE_ORIGIN_STRIDE_H = 23

# ------------------------------------------------------------------------------- features
# Capacidade estimada = soma, por usina, de 95% do maior valor dos últimos 365 dias. Para não usar
# informação posterior à origem da previsão, a janela termina HORIZON_DAYS + 1 dias antes do dia
# alvo: com origem no meio do dia d, o alvo mais distante cai no dia d + 7, cuja capacidade usa
# dados até o dia d - 1, já encerrado na origem.
CAPACITY_WINDOW_DAYS = 365
CAPACITY_FACTOR = 0.95
CAPACITY_LAG_DAYS = HORIZON_DAYS + 1
# capacidade por usina (ver pipeline/features.py): usina sem geração nos últimos
# CAPACITY_INACTIVE_DAYS dias sai da soma (desativada/fora do ar); usina cujo máximo dos últimos
# CAPACITY_RECENT_DAYS dias ficou abaixo de CAPACITY_DEGRADED_RATIO do máximo de 365 dias entra
# com 95% do máximo recente (falha parcial). 50% fica bem abaixo da queda sazonal do inverno.
CAPACITY_RECENT_DAYS = 30
CAPACITY_DEGRADED_RATIO = 0.5
CAPACITY_INACTIVE_DAYS = 3

# Dados meteorológicos de WEATHER_N_POINTS pontos (Open-Meteo/ERA5) distribuídos pelos estados conforme a
# capacidade fotovoltaica e posicionados sobre as usinas do SIGA/ANEEL (ingestion/weather_points.py).
# Cada variável é a média dos pontos ponderada pela capacidade estimada (defasada) de cada estado.
WEATHER_N_POINTS = 50

# O Open-Meteo rotula em h a média de h-1 -> h; o ONS rotula em t a hora t -> t+1. Para alinhar
# os dois intervalos, a hora t recebe os dados meteorológicos rotulados t+1 (deslocamento de -1 h). Escolhido no
# treino: correlação diurna y_norm × radiação = 0,98 com -1 h, 0,88 com 0 h e 0,30 com os +2 h
# herdados de ingestion/features.py (que desalinhavam os dados meteorológicos em 3 h).
WEATHER_LEAD_HOURS = -1
WEATHER_COLS = ["shortwave_radiation", "direct_radiation", "diffuse_radiation",
                "direct_normal_irradiance", "sunshine_duration",
                "et0_fao_evapotranspiration", "temperature", "is_day"]

# Colunas meteorológicas que entram nos modelos. `is_day` (sol acima do horizonte) é geometria solar, não
# variável meteorológica, por isso fica também no experimento sem_meteo. As demais colunas de WEATHER_COLS continuam
# no dataset (detecção de outliers e figuras), mas não entram nos modelos sem dados meteorológicos.
METEO_COLS = [c for c in WEATHER_COLS if c != "is_day"]
MODEL_WEATHER_COLS = WEATHER_COLS if USE_WEATHER else ["is_day"]

# ------------------------------------------------------------------------------- outliers
# IsolationForest ajustado só no treino sobre (geração normalizada, radiação, hora, dia do ano)
# + regras físicas. Linhas marcadas saem do conjunto de treino.
OUTLIER_CONTAMINATION = 0.01
OUTLIER_MAX_Y_NORM = 1.25          # geração > 125% da capacidade estimada
OUTLIER_NIGHT_Y_NORM = 0.05        # geração > 5% da capacidade entre 20 h e 3 h

# ------------------------------------------------------------------------------- modelos
# grade em escala log; a 1ª rodada escolheu 1000 (borda), por isso vai até 1e6
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]

# SVR (kernel RBF) custa O(n²) no treino e O(n_sv) por previsão: ajustado numa amostra aleatória
# de SVR_MAX_TRAIN linhas (origem, antecedência) do treino. Nas origens semanais, epsilon = 0,01 e
# gamma pequeno sempre ganharam; a grade fica em C e gamma.
SVR_MAX_TRAIN = 20000
SVR_GRID = [
    {"C": C, "epsilon": 0.01, "gamma": g}
    for C in (0.03, 0.1, 0.3, 1.0)
    for g in (0.01, 0.003)
]

XGB_GRID = [
    {"max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
    {"max_depth": 6, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
    {"max_depth": 8, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 10},
]
XGB_MAX_ROUNDS = 5000
XGB_EARLY_STOPPING = 200

GRU_PARAMS = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "bidirectional": True,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 64,
    "max_epochs": 150,
    "patience": 15,
}

# SARIMAX horário com sazonalidade diária. O ajuste usa só os últimos SARIMAX_FIT_DAYS dias do
# treino (custo da estimação com s=24 cresce rápido). Na previsão, o filtro de Kalman roda uma vez
# com os parâmetros fixos sobre a linha do tempo inteira, começando SARIMAX_FILTER_DAYS dias antes
# da primeira origem; o estado filtrado em cada origem (só usa dados até ela) é propagado 168 passos.
SARIMAX_ORDER = (2, 0, 1)
SARIMAX_SEASONAL_ORDER = (1, 0, 1, 24)
# shortwave = direct + diffuse (identidade do Open-Meteo): usar as três deixa os coeficientes não
# identificáveis e o otimizador pode divergir (coeficientes ~1e12 no re-treino), por isso só duas
SARIMAX_EXOG = ["direct_radiation", "diffuse_radiation", "temperature"] if USE_WEATHER else []  # sem dados meteorológicos = SARIMA
SARIMAX_FIT_DAYS = 60
SARIMAX_FILTER_DAYS = 28

# Depois de escolher hiperparâmetros no holdout, re-treinar em treino+holdout antes de prever
# o teste (o holdout não tem outliers removidos, conforme o protocolo).
REFIT_ON_HOLDOUT = True

# ------------------------------------------------------------------------------- análises
# Intervalos de confiança: bootstrap em blocos de BOOTSTRAP_BLOCK_DAYS dias de origem (preserva a
# dependência entre previsões vizinhas, que compartilham horas-alvo).
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_BLOCK_DAYS = 7
# Diebold-Mariano: perdas médias por dia de origem; variância Newey-West com essa defasagem (dias),
# porque previsões emitidas até 7 dias antes compartilham horas-alvo.
DM_LAG_DAYS = HORIZON_DAYS

# ------------------------------------------------------------------------------- figuras
FIG_DPI = 300
FIG_FORMATS = ("png", "pdf")
