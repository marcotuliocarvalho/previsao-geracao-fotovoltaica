"""Etapa 1: coleta de dados.

Reaproveita os pipelines de `ingestion/`:
  * `ingestion/data.py`    -> ONS "Geração por usina" (Parquet), filtrado para fotovoltaica,
                              salvo em data/raw/ e data/solar/ons_solar.parquet;
  * `ingestion/weather_points.py` -> escolhe os pontos meteorológicos (data/weather/points.json);
  * `ingestion/weather.py` -> Open-Meteo (reanálise ERA5 + cauda recente) de cada ponto, salvo em
                              data/weather/points/. São os dados meteorológicos observados,
                              usados em todos os conjuntos.
"""
import json
import sys

import pandas as pd

from . import config
from .utils import logger

sys.path.insert(0, str(config.ROOT / "ingestion"))
from data import ONSDataPipeline  # noqa: E402
from weather import WeatherDataPipeline  # noqa: E402
from weather_points import load_points, save_points, select_points  # noqa: E402


def collect(refresh_latest=False, skip_download=False):
    """Baixa (ou reaproveita) geração solar e dados meteorológicos.

    refresh_latest: rebaixa o arquivo mensal mais recente do ONS (que costuma estar parcial
                    quando foi baixado no meio do mês).
    skip_download:  só valida que os arquivos existem.
    """
    if skip_download:
        missing = [p for p in (config.SOLAR_PATH, config.WEATHER_POINTS_PATH) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Arquivos ausentes, rode sem --skip-download: {missing}")
        if not points_cutoff_ok():
            raise RuntimeError("points.json não foi escolhido com o início do holdout atual "
                               f"({config.HOLDOUT_START.date()}) — rode sem --skip-download")
        logger.info("Coleta pulada (--skip-download); usando arquivos locais")
        return summarize()

    if refresh_latest:
        raw = sorted((config.DATA_DIR / "raw").glob("Geracao_Usina_2-20??-??.parquet"))
        if raw:
            logger.info(f"Rebaixando arquivo mais recente do ONS: {raw[-1].name}")
            raw[-1].unlink()

    ONSDataPipeline(base_dir=config.DATA_DIR).run()

    solar = pd.read_parquet(config.SOLAR_PATH, columns=["din_instante"])
    start = solar["din_instante"].min().strftime("%Y-%m-%d")
    points = weather_points(solar["din_instante"])
    complete = WeatherDataPipeline(points[["lat", "lon"]].values, base_dir=config.DATA_DIR).run(
        start_date=start, priority_start=study_start())
    if not complete:
        logger.warning("Dados meteorológicos incompletos (limite diário do Open-Meteo) — o estudo segue com o que há em cache")
    return summarize()


def study_start():
    """Primeiro dia de dados meteorológicos que o estudo usa (início do treino menos o aquecimento)."""
    from .features import WARMUP_DAYS
    return (config.TRAIN_START - pd.Timedelta(days=WARMUP_DAYS + 1)).strftime("%Y-%m-%d")


def points_cutoff_ok():
    """points.json foi escolhido com o corte atual (início do holdout)? O corte fica em
    points_meta.json; um points.json sem metadado é tratado como desatualizado."""
    meta = config.WEATHER_POINTS_PATH.with_name("points_meta.json")
    if not (config.WEATHER_POINTS_PATH.exists() and meta.exists()):
        return False
    return json.loads(meta.read_text()).get("cutoff") == str(config.HOLDOUT_START.date())


def weather_points(timestamps):
    """Pontos meteorológicos. A escolha usa só dados anteriores ao início do holdout; se o corte mudou,
    os pontos são escolhidos de novo (o points.json antigo vira points_corte_<data>.json)."""
    if points_cutoff_ok():
        return load_points(config.WEATHER_POINTS_PATH)
    meta = config.WEATHER_POINTS_PATH.with_name("points_meta.json")
    if config.WEATHER_POINTS_PATH.exists():
        old = json.loads(meta.read_text()).get("cutoff", "desconhecido") if meta.exists() else "desconhecido"
        config.WEATHER_POINTS_PATH.rename(config.WEATHER_POINTS_PATH.with_name(f"points_corte_{old}.json"))
    cutoff = config.HOLDOUT_START
    points = select_points(config.SOLAR_PATH, config.SIGA_PATH, config.TRAIN_START, cutoff,
                           config.WEATHER_N_POINTS, seed=config.SEED)
    save_points(points, config.WEATHER_POINTS_PATH)
    meta.write_text(json.dumps({"cutoff": str(cutoff.date())}))
    logger.info(f"{len(points)} pontos meteorológicos em {points['uf'].nunique()} estados -> {config.WEATHER_POINTS_PATH}")
    return points


def summarize():
    solar = pd.read_parquet(config.SOLAR_PATH, columns=["din_instante", "nom_usina", "val_geracao"])
    points = load_points(config.WEATHER_POINTS_PATH)
    weather = WeatherDataPipeline(points[["lat", "lon"]].values, base_dir=config.DATA_DIR).load()
    start = max(w["shortwave_radiation"].first_valid_index() for w in weather.values())
    end = min(w["shortwave_radiation"].last_valid_index() for w in weather.values())
    summary = {
        "solar_records": len(solar),
        "solar_plants": int(solar["nom_usina"].nunique()),
        "solar_start": solar["din_instante"].min(),
        "solar_end": solar["din_instante"].max(),
        "solar_null_values": int(solar["val_geracao"].isna().sum()),
        "weather_points": len(weather),
        "weather_states": int(points["uf"].nunique()),
        "weather_start_all_points": start,
        "weather_end_all_points": end,
    }
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
    return summary
