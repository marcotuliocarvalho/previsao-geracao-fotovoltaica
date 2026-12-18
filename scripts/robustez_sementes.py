"""Robustez: variação dos modelos estocásticos com a semente aleatória.

    python scripts/robustez_sementes.py                 # com_meteo e sem_meteo
    python scripts/robustez_sementes.py --experimento com_meteo --modelos gru xgboost

GRU (inicialização e ordem dos lotes), XGBoost (subamostragem de linhas e colunas) e SVR (amostra
de 20.000 pares do treino) dependem da semente. Para cada semente, o modelo é ajustado com os
hiperparâmetros escolhidos no estudo principal (hyperparameters.json), avaliado em todas as
origens do holdout, re-treinado em treino+holdout e avaliado no teste, exatamente como em
run_study.py. Os modelos determinísticos não entram.

Gera results/robustez/sementes_<experimento>.csv e, depois dos dois experimentos,
results/robustez/sementes_resumo.csv (média, desvio e amplitude por modelo e conjunto, e o ganho
dos dados meteorológicos por semente).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = {"gru": [42, 1, 2, 3, 4], "xgboost": [42, 1, 2, 3, 4], "svr": [42, 1, 2]}


def run_one(exp, models):
    os.environ["EXPERIMENTO"] = exp
    import numpy as np
    import pandas as pd

    from pipeline import config
    from pipeline.experiment import build_dataset, make_sets, refit_holdout_origins, score
    from pipeline.models import MODELS
    from pipeline.utils import logger, set_seed, setup_logging

    out_dir = config.RESULTS_DIR / "robustez"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / f"sementes_{exp}.log")
    hp = json.loads((config.OUTPUT_DIR / "hyperparameters.json").read_text())
    _, builder, split, _ = build_dataset()
    sets = make_sets(builder, split)
    history = builder.timeline
    train, tune, holdout, test = sets["train"], sets["holdout_tune"], sets["holdout"], sets["test"]
    refit_rows = pd.concat([train, holdout[holdout["origin"].isin(refit_holdout_origins(train, holdout))]],
                           ignore_index=True)

    rows = []
    for key in models:
        cls, _ = MODELS[key]
        params = hp[cls.name]["selected"]
        for seed in SEEDS[key]:
            config.SEED = seed
            set_seed(seed)
            model = cls(**params).fit(train, val=tune, history=history)
            m_h = score(model.predict(holdout, history), holdout)
            final = cls(**model.refit_params()).fit(refit_rows, val=None, history=history)
            m_t = score(final.predict(test, history), test)
            logger.info(f"{exp} {cls.name} semente {seed}: holdout nRMSE={m_h['nRMSE_%']:.3f}% "
                        f"teste nRMSE={m_t['nRMSE_%']:.3f}%")
            for s, m in (("holdout", m_h), ("test", m_t)):
                rows.append({"experimento": exp, "model": cls.name, "seed": seed, "set": s,
                             "RMSE_MW": m["RMSE_MW"], "nRMSE_%": m["nRMSE_%"], "MAE_MW": m["MAE_MW"]})
            pd.DataFrame(rows).to_csv(out_dir / f"sementes_{exp}.csv", index=False, float_format="%.5f")
    return rows


def summarize():
    import pandas as pd
    out = HERE.parent / "results" / "robustez"
    df = pd.concat([pd.read_csv(f) for f in sorted(out.glob("sementes_*_meteo.csv"))])
    g = df.groupby(["experimento", "model", "set"])["nRMSE_%"]
    summ = g.agg(media="mean", desvio="std", minimo="min", maximo="max", n="size").reset_index()
    if df["experimento"].nunique() == 2:
        w = df.pivot_table(index=["model", "seed", "set"], columns="experimento", values="RMSE_MW").dropna()
        w["ganho_meteo_%"] = 100 * (1 - w["com_meteo"] / w["sem_meteo"])
        gain = w.groupby(["model", "set"])["ganho_meteo_%"].agg(["mean", "std", "min", "max"]).reset_index()
        gain.to_csv(out / "ganho_meteo_por_semente.csv", index=False, float_format="%.3f")
        print(gain.to_string(index=False))
    summ.to_csv(out / "sementes_resumo.csv", index=False, float_format="%.4f")
    print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experimento", choices=["com_meteo", "sem_meteo", "ambos"], default="ambos")
    ap.add_argument("--modelos", nargs="+", default=list(SEEDS), choices=list(SEEDS))
    args = ap.parse_args()
    if args.experimento == "ambos":
        for exp in ("com_meteo", "sem_meteo"):
            subprocess.run([sys.executable, __file__, "--experimento", exp, "--modelos", *args.modelos], check=True)
        summarize()
    else:
        run_one(args.experimento, args.modelos)


if __name__ == "__main__":
    main()
