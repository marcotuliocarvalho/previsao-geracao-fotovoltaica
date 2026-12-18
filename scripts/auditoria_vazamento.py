"""Auditoria de vazamento de dados, além das checagens automáticas de pipeline/experiment.py.

    python scripts/auditoria_vazamento.py                       # experimento com_meteo
    python scripts/auditoria_vazamento.py --experimento sem_meteo --origens-lag 30 --origens-capacidade 10

Lê os dados locais e os resultados salvos; não re-treina modelos. Verificações:

  1. pontos meteorológicos: a escolha refeita com o corte do holdout reproduz data/weather/points.json;
  2. capacidade: recalculada com a geração apagada depois de origens sorteadas do holdout e do
     teste, é idêntica à usada nas 168 horas previstas (total e participação de cada estado, que
     pondera os dados meteorológicos);
  3. preenchimento: nenhuma hora sem registro de geração no período usado, e o valor de cada hora
     anômala do treino no histórico, refeito com a série apagada depois dela, é o mesmo (só usa
     dados anteriores);
  4. lags: atributos recalculados com a série apagada depois da origem em origens sorteadas do
     treino, do holdout e do teste;
  5. separação dos conjuntos: amostra da busca, re-treino e anomalias nunca tocam o teste;
  6. reprodutibilidade: a semente 42 de robustez_sementes.py (processo separado) reproduz as
     métricas do estudo principal.

Gera results/robustez/auditoria_vazamento_<experimento>.json e .log. Sai com código 1 se alguma
verificação falhar.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # raiz do projeto
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experimento", choices=["com_meteo", "sem_meteo"], default="com_meteo")
    ap.add_argument("--origens-capacidade", type=int, default=7,
                    help="origens sorteadas (holdout + teste) para recalcular a capacidade")
    ap.add_argument("--origens-lag", type=int, default=20, help="origens sorteadas por conjunto para os lags")
    args = ap.parse_args()
    os.environ["EXPERIMENTO"] = args.experimento

    import numpy as np
    import pandas as pd

    from pipeline import config
    from pipeline.experiment import build_dataset, make_sets, refit_holdout_origins
    from pipeline.features import LAG_COLS, SampleBuilder, capacity_by_plant, load_raw_series
    from pipeline.outliers import clean_series
    from pipeline.utils import logger, save_json, setup_logging

    sys.path.insert(0, str(config.ROOT / "ingestion"))
    from weather_points import load_points, select_points

    out_dir = config.RESULTS_DIR / "robustez"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / f"auditoria_vazamento_{args.experimento}.log")
    rng = np.random.default_rng(config.SEED)
    report = {"experimento": args.experimento, "semente": config.SEED, "verificacoes": {}}

    def record(name, ok, **details):
        report["verificacoes"][name] = {"ok": bool(ok), **details}
        logger.info(f"[{'OK' if ok else 'FALHA'}] {name}: {details}")

    timeline, builder, split, outliers = build_dataset()
    HOUR = pd.Timedelta(hours=1)

    # 1) pontos meteorológicos ------------------------------------------------------------------------
    meta_path = config.WEATHER_POINTS_PATH.with_name("points_meta.json")
    meta_cutoff = json.loads(meta_path.read_text()).get("cutoff") if meta_path.exists() else None
    used = load_points(config.WEATHER_POINTS_PATH)
    redo = select_points(config.SOLAR_PATH, config.SIGA_PATH, config.TRAIN_START, config.HOLDOUT_START,
                         config.WEATHER_N_POINTS, seed=config.SEED)
    cols = ["uf", "lat", "lon"]
    a = used.sort_values(cols).reset_index(drop=True)
    b = redo.sort_values(cols).reset_index(drop=True)
    same_points = len(a) == len(b) and (a[cols] == b[cols]).all().all()
    max_w = (float(np.abs(a[["weight_in_state", "state_share_train"]].to_numpy()
                          - b[["weight_in_state", "state_share_train"]].to_numpy()).max())
             if same_points else None)
    record("pontos_meteorologicos",
           same_points and max_w < 1e-9 and meta_cutoff == str(config.HOLDOUT_START.date()),
           corte_registrado=meta_cutoff, corte_esperado=str(config.HOLDOUT_START.date()),
           pontos_usados=len(a), pontos_refeitos=len(b), mesmas_coordenadas=bool(same_points),
           max_dif_pesos=max_w,
           obs="o cadastro SIGA é o arquivo local (data/aneel/siga.csv), filtrado por entrada em operação "
               "antes do corte")

    # 2) capacidade com a geração apagada depois da origem ----------------------------------------
    t_start = timeline.index.min().normalize()
    raw = pd.read_parquet(config.SOLAR_PATH, columns=["din_instante", "nom_usina", "id_ons", "id_estado", "val_geracao"])
    raw = raw[raw["din_instante"] >= t_start - pd.Timedelta(days=config.CAPACITY_WINDOW_DAYS + config.CAPACITY_LAG_DAYS)]
    full_plant, full_state, _ = capacity_by_plant(raw)

    def by_state(cap_plant, plant_state):
        s = cap_plant.T.groupby(plant_state.reindex(cap_plant.columns).values).sum(min_count=1).T
        return s.div(s.sum(axis=1), axis=0)

    full_total = full_plant.sum(axis=1, min_count=1)
    full_share = by_state(full_plant, full_state)
    n_h = args.origens_capacidade // 2
    cap_origins = np.concatenate([rng.choice(split.origins("holdout"), n_h, replace=False),
                                  rng.choice(split.origins("test"), args.origens_capacidade - n_h, replace=False)])
    cap_rows = []
    for o in pd.DatetimeIndex(np.sort(cap_origins)):
        targets = pd.date_range(o + HOUR, o + pd.Timedelta(hours=config.HORIZON_HOURS), freq="h")
        days = targets.normalize().unique()
        cut_plant, cut_state, _ = capacity_by_plant(raw[raw["din_instante"] <= o], end_day=days[-1])
        cut_total = cut_plant.sum(axis=1, min_count=1).reindex(days)
        used_cap = timeline["cap"].reindex(targets).groupby(targets.normalize()).first().reindex(days)
        share_cut = by_state(cut_plant, cut_state).reindex(days)
        share_full = full_share.reindex(index=days, columns=share_cut.columns)
        cap_rows.append({
            "origem": str(o),
            "max_dif_capacidade_MW": float(np.nanmax(np.abs(cut_total.to_numpy() - used_cap.to_numpy()))),
            "max_dif_vs_completa_MW": float(np.nanmax(np.abs(cut_total.to_numpy() - full_total.reindex(days).to_numpy()))),
            "max_dif_participacao_estado": float(np.nanmax(np.abs(share_cut.to_numpy() - share_full.to_numpy()))),
            "dias_sem_capacidade": int(cut_total.isna().sum()),
        })
    cap_df = pd.DataFrame(cap_rows)
    record("capacidade_truncada",
           (cap_df["max_dif_capacidade_MW"] < 1e-6).all() and (cap_df["max_dif_participacao_estado"] < 1e-9).all()
           and (cap_df["dias_sem_capacidade"] == 0).all(),
           origens=cap_rows)

    # 3) interpolação ---------------------------------------------------------------------------
    prod = raw.groupby("din_instante")["val_geracao"].sum(min_count=1).sort_index()
    used_range = pd.date_range(timeline.index.min(), split.test_end, freq="h")
    missing = used_range.difference(prod.dropna().index)
    out_idx = outliers.index[outliers["is_outlier"]].sort_values()
    # cada hora anômala do treino é refeita com a série apagada depois dela; o valor no histórico
    # (y_hist) tem de ser o mesmo, ou seja, construído só com dados até aquela hora
    y_raw = load_raw_series()
    bad_fill = []
    for t in out_idx:
        y_cut = y_raw[y_raw.index <= t]
        v = clean_series(y_cut, out_idx[out_idx <= t]).loc[t] / timeline.loc[t, "cap"]
        if not np.isclose(v, timeline.loc[t, "y_hist"], rtol=0, atol=1e-9):
            bad_fill.append(str(t))
    record("interpolacao",
           len(missing) == 0 and not bad_fill and (len(out_idx) == 0 or out_idx.max() < split.holdout_start),
           horas_sem_registro_no_periodo=len(missing),
           periodo=[str(used_range[0]), str(used_range[-1])],
           horas_anomalas=len(out_idx),
           ultima_anomala=str(out_idx.max()) if len(out_idx) else None,
           anomalas_preenchidas_com_dado_posterior=bad_fill,
           obs="as horas anômalas do treino são substituídas no histórico só com valores anteriores a elas")

    # 4) lags com a série truncada --------------------------------------------------------------
    lag_res = {}
    for s in ("train", "holdout", "test"):
        origins = pd.DatetimeIndex(np.sort(rng.choice(split.origins(s), args.origens_lag, replace=False)))
        full = builder.build(origins)
        bad = []
        for o in origins:
            y_cut = builder.timeline["y_hist"].copy()
            y_cut[y_cut.index > o] = np.nan
            cut = SampleBuilder(builder.timeline, y_cut).build(pd.DatetimeIndex([o]))
            ref = full.loc[full["origin"] == o, LAG_COLS].to_numpy()
            if not np.allclose(cut[LAG_COLS].to_numpy(), ref, equal_nan=False):
                bad.append(str(o))
        lag_res[s] = {"origens": len(origins), "falhas": bad}
    record("lags_serie_truncada", all(not v["falhas"] for v in lag_res.values()), **lag_res)

    # 5) separação dos conjuntos ----------------------------------------------------------------
    sets = make_sets(builder, split)
    tune, holdout, train = sets["holdout_tune"], sets["holdout"], sets["train"]
    refit_o = refit_holdout_origins(train, holdout)
    refit_max_target = holdout.loc[holdout["origin"].isin(refit_o), "target"].max()
    tuning = pd.read_csv(config.OUTPUT_DIR / "tuning.csv")
    test_set_files = [f.name for f in config.OUTPUT_DIR.glob("*.csv")
                      if f.name.startswith(("tuning", "hyperparameters")) and "test" in f.read_text()]
    hp_text = (config.OUTPUT_DIR / "hyperparameters.json").read_text()
    checks = {
        "busca_ultimo_alvo": str(tune["target"].max()),
        "busca_origens": int(tune["origin"].nunique()),
        "busca_dentro_do_holdout": bool(tune["target"].min() >= split.holdout_start
                                        and tune["target"].max() < split.test_start),
        "retreino_ultimo_alvo": str(refit_max_target),
        "retreino_antes_do_teste": bool(refit_max_target < split.test_start),
        "anomalias_so_no_treino": bool(len(out_idx) == 0 or out_idx.max() < split.holdout_start),
        "treino_ultimo_alvo": str(train["target"].max()),
        "treino_antes_do_holdout": bool(train["target"].max() < split.holdout_start),
        "tuning_csv_linhas": len(tuning),
        "arquivos_de_escolha_citando_teste": test_set_files + (["hyperparameters.json"] if "test" in hp_text.lower() else []),
    }
    record("separacao_dos_conjuntos",
           checks["busca_dentro_do_holdout"] and checks["retreino_antes_do_teste"]
           and checks["anomalias_so_no_treino"] and checks["treino_antes_do_holdout"]
           and not checks["arquivos_de_escolha_citando_teste"], **checks)

    # 6) reprodutibilidade ----------------------------------------------------------------------
    seeds_path = out_dir / f"sementes_{args.experimento}.csv"
    if seeds_path.exists():
        seeds = pd.read_csv(seeds_path)
        seeds = seeds[seeds["seed"] == config.SEED]
        metrics = pd.read_csv(config.OUTPUT_DIR / "metrics.csv")
        m = seeds.merge(metrics[["set", "model", "RMSE_MW"]], on=["set", "model"], suffixes=("_semente", "_estudo"))
        m["dif_MW"] = (m["RMSE_MW_semente"] - m["RMSE_MW_estudo"]).abs()
        record("reprodutibilidade_semente_42", len(m) > 0 and (m["dif_MW"] < 0.01).all(),
               comparacoes=m[["model", "set", "RMSE_MW_semente", "RMSE_MW_estudo", "dif_MW"]].round(5)
               .to_dict("records"))
    else:
        report["verificacoes"]["reprodutibilidade_semente_42"] = {"ok": None, "obs": f"{seeds_path.name} ausente"}
        logger.info(f"[PULADA] reprodutibilidade: {seeds_path.name} ausente (rode robustez_sementes.py)")

    ok = all(v["ok"] is not False for v in report["verificacoes"].values())
    report["resultado"] = "OK" if ok else "FALHA"
    save_json(report, out_dir / f"auditoria_vazamento_{args.experimento}.json")
    logger.info(f"Auditoria de vazamento ({args.experimento}): {report['resultado']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
