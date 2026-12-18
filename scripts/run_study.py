"""Executa o estudo V1 de previsão de geração fotovoltaica (dados meteorológicos observados em todos os conjuntos).

    python scripts/run_study.py --skip-download                          # com_meteo + sem_meteo + comparação
    python scripts/run_study.py --skip-download --experimento com_meteo  # só um experimento
    python scripts/run_study.py                                          # coleta (incremental) antes
    python scripts/run_study.py --quick --skip-download                  # teste rápido (grades mínimas)
    python scripts/run_study.py --models xgboost gru --skip-download     # só alguns modelos

Saídas:
    results/com_meteo/{outputs,figures}/   modelos com dados meteorológicos observados
    results/sem_meteo/{outputs,figures}/   mesmos modelos sem variáveis meteorológicas
    results/comparacao_meteo/              quanto os dados meteorológicos mudam o erro (comparar_meteo.py)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = ["com_meteo", "sem_meteo"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experimento", choices=EXPERIMENTS + ["ambos"], default="ambos",
                    help="ambos (padrão) roda com_meteo, sem_meteo e a comparação")
    ap.add_argument("--skip-download", action="store_true", help="não baixa dados; usa data/ local")
    ap.add_argument("--refresh-latest", action="store_true", help="rebaixa o mês mais recente do ONS")
    ap.add_argument("--models", nargs="+", default=None, help="subconjunto dos modelos (padrão: todos)")
    ap.add_argument("--quick", action="store_true", help="1 config. por grade e GRU curta (teste do pipeline)")
    ap.add_argument("--no-refit", action="store_true", help="prevê o teste com o modelo treinado só no treino")
    ap.add_argument("--eval-stride", type=int, default=None,
                    help="passo (h) entre origens avaliadas no holdout/teste (padrão: config, 1 = toda hora)")
    return ap.parse_args()


def run_both(args):
    """Cada experimento roda num processo próprio: `pipeline.config` lê EXPERIMENTO na importação,
    e os caches de um experimento não passam para o outro. Só o primeiro baixa dados."""
    common = (["--quick"] if args.quick else []) + (["--no-refit"] if args.no_refit else []) \
        + (["--eval-stride", str(args.eval_stride)] if args.eval_stride else []) \
        + (["--models", *args.models] if args.models else [])
    for n, exp in enumerate(EXPERIMENTS):
        download = []
        if n > 0 or args.skip_download:
            download = ["--skip-download"]
        elif args.refresh_latest:
            download = ["--refresh-latest"]
        cmd = [sys.executable, str(HERE / "run_study.py"), "--experimento", exp, *download, *common]
        print(f"\n>>> {' '.join(cmd)}\n", flush=True)
        subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, str(HERE / "comparar_meteo.py")], check=True)


def run_one(args):
    os.environ["EXPERIMENTO"] = args.experimento
    # imports só aqui: pipeline.config lê EXPERIMENTO na importação
    from pipeline import config
    from pipeline.analysis import run_analysis
    from pipeline.collect import collect
    from pipeline.experiment import build_dataset, collect_outputs, run_all
    from pipeline.features import FEATURE_COLS
    from pipeline.models import MODELS
    from pipeline.plots import check_figures, make_all
    from pipeline.report import write_report
    from pipeline.utils import describe_environment, logger, save_json, set_seed, setup_logging, timer

    sys.path.insert(0, str(config.ROOT / "ingestion"))
    from weather_points import load_points

    models = args.models or list(MODELS)
    unknown = set(models) - set(MODELS)
    if unknown:
        raise SystemExit(f"Modelos desconhecidos: {sorted(unknown)} (opções: {list(MODELS)})")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging(config.OUTPUT_DIR / "run.log")
    set_seed()
    if args.no_refit:
        config.REFIT_ON_HOLDOUT = False
    if args.quick:  # teste do pipeline: menos origens
        config.TRAIN_ORIGIN_STRIDE_H, config.EVAL_ORIGIN_STRIDE_H = 23, 5
    if args.eval_stride:
        config.EVAL_ORIGIN_STRIDE_H = args.eval_stride
    start = time.perf_counter()

    env = describe_environment()
    logger.info(f"Experimento: {config.EXPERIMENT} — {config.EXPERIMENTS[config.EXPERIMENT]}")
    logger.info(f"Features dos modelos ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    logger.info(f"Ambiente: {env}")
    logger.info(f"Argumentos: {vars(args)}")
    save_json({"environment": env, "args": vars(args), "experiment": config.EXPERIMENT,
               "features": FEATURE_COLS}, config.OUTPUT_DIR / "run_info.json")

    with timer("etapa 1 — coleta de dados"):
        data_summary = collect(refresh_latest=args.refresh_latest, skip_download=args.skip_download)
    save_json(data_summary, config.OUTPUT_DIR / "data_summary.json")

    logger.info("Etapas 2–4 — features, divisão e outliers")
    df, builder, split, outliers = build_dataset()
    df.to_parquet(config.OUTPUT_DIR / "dataset_features.parquet")   # linha do tempo horária

    with timer("etapa 5 — modelos (janela móvel hora a hora)"):
        results, sets = run_all(builder, split, models, quick=args.quick)

    with timer("etapa 6–7 — resultados, análises e figuras"):
        metrics, predictions = collect_outputs(results, sets, split, outliers)
        tables = run_analysis(metrics, predictions)
        meta = {r["name"]: r for r in results.values()}
        figure_failures = make_all(df, split, outliers, metrics, predictions, tables, meta)
        points = load_points(config.WEATHER_POINTS_PATH)
        write_report(metrics, tables, results, split, outliers[outliers.index >= split.train_start], env,
                     {"n_points": len(points), "n_states": points["uf"].nunique(),
                      "n_features": len(FEATURE_COLS), "features": FEATURE_COLS})

    missing = check_figures()
    if figure_failures or missing:
        logger.error(f"Figuras com problema: falhas={figure_failures} ausentes={missing}")
        sys.exit(1)
    logger.info(f"Estudo concluído em {(time.perf_counter() - start) / 60:.1f} min")
    logger.info(f"Resultados: {config.OUTPUT_DIR}")
    logger.info(f"Figuras:    {config.FIGURE_DIR}")


def main():
    args = parse_args()
    if args.experimento == "ambos":
        run_both(args)
    else:
        run_one(args)


if __name__ == "__main__":
    main()
