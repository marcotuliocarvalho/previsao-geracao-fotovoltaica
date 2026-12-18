"""Etapas 2–6 — monta as amostras em janela móvel sem vazamento, ajusta/avalia os modelos e salva.

Cada amostra é um par (origem o, antecedência h): previsão emitida na hora o para a hora o + h,
h = 1..168. Uma origem a cada hora; ver split.py para os conjuntos.

Protocolo por modelo:
  1. para cada combinação da grade: ajusta no TREINO (origens com passo TRAIN_ORIGIN_STRIDE_H, sem
     outliers) e avalia numa amostra do HOLDOUT (origens com passo TUNE_ORIGIN_STRIDE_H);
  2. escolhe a combinação com menor RMSE e avalia o modelo escolhido em TODAS as origens do holdout;
  3. (REFIT_ON_HOLDOUT) re-treina com os hiperparâmetros escolhidos em TREINO+HOLDOUT (holdout bruto,
     sem remoção de outliers) e prevê TODAS as origens do TESTE — que nunca é usado para escolha.

Métricas de holdout dos modelos tunados são levemente otimistas (o holdout escolhe os
hiperparâmetros); o teste é a avaliação limpa.

V1: treino, holdout e teste usam os mesmos dados meteorológicos observados (reanálise ERA5). Não há previsão
meteorológica em nenhum conjunto.
"""
import time

import numpy as np
import pandas as pd

from . import config
from .features import FEATURE_COLS, LAG_COLS, SampleBuilder, build_base, load_raw_series
from .metrics import compute_metrics
from .models import MODELS
from .outliers import clean_series, detect_outliers
from .split import make_split
from .utils import logger, save_json, timer

Y_NORM_CLIP = (0.0, 1.3)
SAMPLE_INFO = ["origin", "target", "horizon_h", "lead_day", "y", "cap", "y_norm", "shortwave_radiation", "set"]


# ------------------------------------------------------------------------------- dataset
def build_dataset():
    """Devolve a linha do tempo horária (`timeline`), o construtor de amostras, a divisão e os outliers."""
    with timer("engenharia de features"):
        y = load_raw_series()
        base = build_base(y)
        # o teste termina no último dia com geração e dados meteorológicos observados completos
        split = make_split(base.dropna(subset=["y"] + config.WEATHER_COLS).index)

        train_mask, _, _ = split.target_masks(base.index)
        logger.info("Detecção de outliers (somente treino)")
        outliers = detect_outliers(base[train_mask])
        outlier_index = outliers.index[outliers["is_outlier"]]

        # lags recalculados a partir da série com outliers do treino substituídos pelo dia anterior;
        # holdout e teste continuam com os valores brutos
        y_clean = clean_series(y, outlier_index)
        timeline = build_base(y_clean)
        timeline["y_hist"] = timeline["y_norm"]
        timeline["y_raw"] = y.reindex(timeline.index)
        timeline["weight"] = 1.0
        timeline.loc[outlier_index, "weight"] = 0.0
        # alvo das horas outlier = valor bruto (só para registro; peso 0 tira do ajuste)
        timeline.loc[outlier_index, "y"] = timeline.loc[outlier_index, "y_raw"]
        timeline["y_norm"] = timeline["y"] / timeline["cap"]

        end = split.test_end
        timeline = timeline[timeline.index <= end]
        missing = timeline.loc[timeline.index >= split.train_start - pd.Timedelta(days=8),
                               ["y_norm", "cap"] + config.WEATHER_COLS].isna().sum()
        if missing.any():
            logger.warning(f"Valores ausentes na linha do tempo: {missing[missing > 0].to_dict()}")
        builder = SampleBuilder(timeline, timeline["y_hist"])
        logger.info(f"Linha do tempo: {len(timeline):,} horas; {len(FEATURE_COLS)} features por amostra")

    leakage_checks(builder, split)
    logger.info(f"Experimento {config.EXPERIMENT}: {config.EXPERIMENTS[config.EXPERIMENT]} — "
                "dados meteorológicos observados (reanálise ERA5) em todos os conjuntos")
    return timeline, builder, split, outliers


def make_sets(builder, split):
    """Amostras de cada conjunto. `holdout_tune` é a amostra do holdout usada na busca de grade."""
    sets = {
        "train": builder.build(split.origins("train", config.TRAIN_ORIGIN_STRIDE_H), "train"),
        "holdout_tune": builder.build(split.origins("holdout", config.TUNE_ORIGIN_STRIDE_H), "holdout"),
        "holdout": builder.build(split.origins("holdout", config.EVAL_ORIGIN_STRIDE_H), "holdout"),
        "test": builder.build(split.origins("test", config.EVAL_ORIGIN_STRIDE_H), "test"),
    }
    for name, s in sets.items():
        bad = s[FEATURE_COLS + ["y_norm", "cap"]].isna().any(axis=1)
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} amostras com features ausentes")
        logger.info(f"  amostras {name:12s}: {s['origin'].nunique():6,} origens × {config.HORIZON_HOURS} h = {len(s):,} linhas "
                    f"({s.memory_usage(deep=False).sum() / 2**20:.0f} MB)")
    return sets


def leakage_checks(builder, split, n_check=40):
    """Asserções explícitas de que não há vazamento."""
    periods = split.periods()
    # 1) janelas-alvo dos conjuntos disjuntas e em ordem
    assert periods["train"][1] < periods["holdout"][0] and periods["holdout"][1] < periods["test"][0]
    for name, (a, b) in periods.items():
        o = split.origins(name)
        assert o[0] + pd.Timedelta(hours=1) >= a and o[-1] + pd.Timedelta(hours=config.HORIZON_HOURS) <= b, name
    # 2) outliers só no treino
    w = builder.timeline["weight"]
    assert (w[w.index >= split.holdout_start] == 1).all(), "outlier fora do treino"
    # 3) capacidade da hora-alvo mais distante conhecida na origem
    assert config.CAPACITY_LAG_DAYS >= config.HORIZON_DAYS + 1
    # 4) lags: recalcular as features com a série truncada na origem dá o mesmo resultado
    rng = np.random.default_rng(config.SEED)
    origins = np.concatenate([rng.choice(split.origins(s), n_check // 2, replace=False) for s in ("holdout", "test")])
    full = builder.build(pd.DatetimeIndex(origins))
    for o in pd.DatetimeIndex(origins):
        y_cut = builder.timeline["y_hist"].copy()
        y_cut[y_cut.index > o] = np.nan
        cut = SampleBuilder(builder.timeline, y_cut).build(pd.DatetimeIndex([o]))
        ref = full.loc[full["origin"] == o, LAG_COLS].to_numpy()
        assert np.allclose(cut[LAG_COLS].to_numpy(), ref, equal_nan=False), f"lag usa dado depois da origem {o}"
    logger.info("Checagens de vazamento: OK (janelas-alvo disjuntas e em ordem, outliers só no treino, "
                f"capacidade conhecida na origem, lags idênticos com a série truncada em {len(origins)} origens)")


# ------------------------------------------------------------------------------- modelos
def to_mw(pred_norm, frame):
    return np.clip(pred_norm, *Y_NORM_CLIP) * frame["cap"].to_numpy()


def score(pred_norm, frame):
    return compute_metrics(frame["y"].to_numpy(), to_mw(pred_norm, frame), frame["cap"].to_numpy())


def run_model(key, sets, history, quick=False):
    cls, grid = MODELS[key]
    grid = grid[:1] if quick else grid
    train, tune, holdout, test = sets["train"], sets["holdout_tune"], sets["holdout"], sets["test"]
    logger.info(f"=== {cls.name} ({len(grid)} configuração(ões) na grade) ===")

    tuning, best = [], None
    for params in grid:
        params = {**params, **({"max_epochs": 10} if quick and key == "gru" else {})}
        t0 = time.perf_counter()
        model = cls(**params).fit(train, val=tune, history=history)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred_tune = model.predict(tune, history)
        pred_time = time.perf_counter() - t0
        m = score(pred_tune, tune)
        tuning.append({"model": cls.name, **{k: str(v) for k, v in params.items()},
                       "tune_RMSE_MW": m["RMSE_MW"], "tune_nRMSE_%": m["nRMSE_%"],
                       "fit_s": fit_time, "predict_s": pred_time})
        logger.info(f"  params={params} -> holdout (amostra) nRMSE={m['nRMSE_%']:.3f}% MAE={m['MAE_MW']:.1f} MW "
                    f"(fit {fit_time:.1f}s, predict {pred_time:.1f}s)")
        if best is None or m["RMSE_MW"] < best[1]["RMSE_MW"]:
            best = (model, m, params, fit_time)

    model, _, best_params, fit_time = best
    t0 = time.perf_counter()
    pred_holdout = model.predict(holdout, history)
    m_h = score(pred_holdout, holdout)
    logger.info(f"  HOLDOUT (todas as {holdout['origin'].nunique():,} origens): nRMSE={m_h['nRMSE_%']:.3f}% "
                f"MAE={m_h['MAE_MW']:.1f} MW ({time.perf_counter() - t0:.1f}s)")
    pred_train = model.predict(train, history)
    extras = {"selection_fit": model.extra_outputs()}

    if config.REFIT_ON_HOLDOUT:
        refit_params = model.refit_params()
        logger.info(f"  re-treino em treino+holdout com {refit_params}")
        refit_rows = pd.concat([train, holdout[holdout["origin"].isin(refit_holdout_origins(train, holdout))]],
                               ignore_index=True)
        t0 = time.perf_counter()
        final = cls(**refit_params).fit(refit_rows, val=None, history=history)
        refit_time = time.perf_counter() - t0
        extras["final_fit"] = final.extra_outputs()
        del refit_rows
    else:
        final, refit_params, refit_time = model, best_params, 0.0
    t0 = time.perf_counter()
    pred_test = final.predict(test, history)
    m_test = score(pred_test, test)
    logger.info(f"  TESTE: nRMSE={m_test['nRMSE_%']:.3f}%  MAE={m_test['MAE_MW']:.1f} MW  "
                f"RMSE={m_test['RMSE_MW']:.1f} MW  R²={m_test['R2']:.4f} ({time.perf_counter() - t0:.1f}s)")

    return {
        "key": key, "name": cls.name, "uses_gpu": cls.uses_gpu,
        "best_params": best_params, "refit_params": refit_params,
        "fit_time_s": fit_time, "refit_time_s": refit_time,
        "pred": {"train": pred_train.astype(np.float32), "holdout": pred_holdout.astype(np.float32),
                 "test": pred_test.astype(np.float32)},
        "tuning": tuning, "extras": extras,
    }


def refit_holdout_origins(train, holdout):
    """Origens do holdout que entram no re-treino: mesmo passo das do treino, continuando a grade."""
    hold = holdout["origin"].drop_duplicates()
    steps = ((hold - train["origin"].max()) / pd.Timedelta(hours=1)).round().astype(int)
    return hold[steps % config.TRAIN_ORIGIN_STRIDE_H == 0]


def run_all(builder, split, model_keys, quick=False):
    with timer("amostras em janela móvel"):
        sets = make_sets(builder, split)
        tr = sets["train"]
        tr.loc[tr["weight"] > 0, FEATURE_COLS + ["y_norm"]].corr()["y_norm"].drop("y_norm").to_frame("corr_y_norm") \
            .to_csv(config.OUTPUT_DIR / "feature_corr_train.csv", float_format="%.5f")
        tr[FEATURE_COLS + ["y_norm"]].describe().T.to_csv(config.OUTPUT_DIR / "feature_stats_train.csv", float_format="%.5f")
    history = builder.timeline
    results = {}
    for key in model_keys:
        with timer(f"modelo {MODELS[key][0].name}"):
            results[key] = run_model(key, sets, history, quick=quick)
    sets.pop("holdout_tune")
    return results, sets


# ------------------------------------------------------------------------------- saída
def collect_outputs(results, sets, split, outliers):
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    rows, preds = [], []
    for set_name, frame in sets.items():
        p = frame[SAMPLE_INFO].copy()
        for r in results.values():
            pn = r["pred"][set_name]
            p[r["name"]] = to_mw(pn, frame).astype(np.float32)
            if not np.isnan(pn).all():
                rows.append({"set": set_name, "model": r["name"], **score(pn, frame)})
        preds.append(p)
    metrics = pd.DataFrame(rows)
    predictions = pd.concat(preds, ignore_index=True)
    predictions["set"] = predictions["set"].astype("category")

    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.6f")
    predictions.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame([t for r in results.values() for t in r["tuning"]]).to_csv(out / "tuning.csv", index=False)
    outliers[outliers["is_outlier"]].to_csv(out / "outliers_train.csv")

    save_json({r["name"]: {"selected": r["best_params"], "refit": r["refit_params"],
                           "fit_time_s": r["fit_time_s"], "refit_time_s": r["refit_time_s"],
                           "uses_gpu": r["uses_gpu"]} for r in results.values()},
              out / "hyperparameters.json")
    for r in results.values():
        extras = {k: {kk: vv for kk, vv in v.items() if kk not in ("summary", "evals_result")}
                  for k, v in r["extras"].items()}
        save_json(extras, out / f"model_details_{r['key']}.json")
        for stage, v in r["extras"].items():
            if "summary" in v:
                (out / f"sarimax_summary_{stage}.txt").write_text(v["summary"], encoding="utf-8")
    save_json({**split.as_dict(),
               "origens": {s: [str(split.origins(s)[0]), str(split.origins(s)[-1]), len(split.origins(s))]
                           for s in ("train", "holdout", "test")},
               "passo_origens_h": {"train": config.TRAIN_ORIGIN_STRIDE_H, "tune": config.TUNE_ORIGIN_STRIDE_H,
                                   "eval": config.EVAL_ORIGIN_STRIDE_H}},
              out / "split.json")
    return metrics, predictions
