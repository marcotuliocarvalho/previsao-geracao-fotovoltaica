"""Regenera as figuras de um experimento a partir dos resultados salvos, sem re-treinar os modelos.

    python scripts/make_figures.py                         # com_meteo
    python scripts/make_figures.py --experimento sem_meteo

Lê results/<experimento>/outputs/ (dataset, previsões, métricas, tempos, divisão, outliers) gerado
por run_study.py e reescreve results/<experimento>/figures/.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import argparse
import json
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experimento", choices=["com_meteo", "sem_meteo"], default="com_meteo")
    os.environ["EXPERIMENTO"] = ap.parse_args().experimento
    # imports só aqui: pipeline.config lê EXPERIMENTO na importação
    from pipeline import config
    from pipeline.analysis import run_analysis
    from pipeline.plots import check_figures, make_all
    from pipeline.split import Split
    from pipeline.utils import logger, setup_logging

    setup_logging(config.OUTPUT_DIR / "make_figures.log")
    out = config.OUTPUT_DIR
    df = pd.read_parquet(out / "dataset_features.parquet")
    predictions = pd.read_parquet(out / "predictions.parquet")
    metrics = pd.read_csv(out / "metrics.csv")
    outliers = pd.read_csv(out / "outliers_train.csv", index_col=0, parse_dates=True)
    sd = json.loads((out / "split.json").read_text())
    split = Split(*(pd.Timestamp(x) for x in (sd["train"][0], sd["holdout"][0], sd["test"][0], sd["test"][1])))
    meta = json.loads((out / "hyperparameters.json").read_text())

    tables = run_analysis(metrics, predictions)
    failures = make_all(df, split, outliers, metrics, predictions, tables, meta)
    missing = check_figures()
    if failures or missing:
        logger.error(f"Figuras com problema: falhas={failures} ausentes={missing}")
        sys.exit(1)
    logger.info("Figuras regeneradas com sucesso")


if __name__ == "__main__":
    main()
