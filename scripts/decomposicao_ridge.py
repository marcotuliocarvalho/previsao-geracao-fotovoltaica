"""Decompõe a diferença entre as previsões do Ridge e da regressão linear no teste por atributo.

    python scripts/decomposicao_ridge.py
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from pipeline import config
from pipeline.experiment import build_dataset, make_sets, refit_holdout_origins
from pipeline.features import FEATURE_COLS, LAG_TARGET_COLS, ORIGIN_COLS
from pipeline.models.baselines import LinearModel, RidgeModel
_, builder, split, _ = build_dataset(); sets = make_sets(builder, split)
tr, ho, te = sets["train"], sets["holdout"], sets["test"]
rows = pd.concat([tr, ho[ho["origin"].isin(refit_holdout_origins(tr, ho))]], ignore_index=True)
lin = LinearModel().fit(rows); rid = RidgeModel(alpha=1e5).fit(rows)
saved = pd.read_parquet(config.OUTPUT_DIR / "predictions.parquet", columns=["set", "Ridge", "Regressão Linear"])
saved = saved[saved["set"] == "test"]
pr = np.clip(rid.predict(te, None), 0, 1.3) * te["cap"].values
print("confere com salvo (max dif MW):", float(np.abs(pr - saved["Ridge"].values).max()))
sc = rid.model[0]; Z = (te[FEATURE_COLS].values - sc.mean_) / sc.scale_
db = rid.model[-1].coef_ - lin.model[-1].coef_
print("intercepto ridge-linear:", rid.model[-1].intercept_ - lin.model[-1].intercept_)
grp = {c: "meteorológicos" for c in config.MODEL_WEATHER_COLS}
grp.update({c: "histórico (mesma hora)" for c in LAG_TARGET_COLS}); grp.update({c: "estado na origem" for c in ORIGIN_COLS})
grp["horizon_h"] = "antecedência"
for c in FEATURE_COLS: grp.setdefault(c, "calendário")
day = te["target"].dt.hour.between(9, 14).values
for nome, m in [("todas as horas", slice(None)), ("9 h a 14 h", day)]:
    contrib = pd.Series((db * Z[m]).mean(0) * te["cap"].values[m].mean(), index=FEATURE_COLS)
    print(f"\n== {nome}: diferença média Ridge - linear (MW), por grupo")
    print(contrib.groupby(pd.Series(grp)).sum().round(0).sort_values())
    print("total:", round(contrib.sum(), 0))
    print("maiores atributos:"); print(contrib.reindex(contrib.abs().sort_values(ascending=False).index[:6]).round(0))
zt = pd.DataFrame(Z, columns=FEATURE_COLS)[day].mean()
print("\nmédia padronizada no teste (9-14h), atributos de histórico:"); print(zt[LAG_TARGET_COLS + ["orig_y", "week_daily_mean", "last24_total"]].round(2))
print("\ncoeficientes (linear | ridge):")
print(pd.DataFrame({"linear": lin.model[-1].coef_, "ridge": rid.model[-1].coef_}, index=FEATURE_COLS).loc[LAG_TARGET_COLS + ["shortwave_radiation", "direct_radiation"]].round(4))
