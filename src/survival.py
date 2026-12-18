"""Survival models for seriously ill hospitalised adults (SUPPORT study,
Knaus et al. 1995), compared with the study's own prognostic model and with
the physicians' estimates recorded at day 3.

Outcome: time to death (d.time days, censored at last follow-up).
Predictors: day-3 baseline variables only. Excluded because they are outcomes,
measured after day 3, or prognoses: hospdead, sfdm2, slos, charges, totcst,
totmcst, avtisst (average TISS over days 3-25), dnr, dnrday, adlsc (imputed),
surv2m/surv6m (SUPPORT model output), prg2m/prg6m (physician estimates). The
last four are kept aside as comparators.

Missing physiology is filled with the "normal" values recommended for SUPPORT
(Harrell, Regression Modeling Strategies), plus a missing-value indicator.

Usage: python src/survival.py
"""
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc,
                            integrated_brier_score, brier_score)
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.util import Surv
import joblib

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42

NORMAL = {"alb": 3.5, "pafi": 333.3, "bili": 1.01, "crea": 1.01, "bun": 6.51, "wblc": 9.0, "urine": 2502.0}
NUM = ["age", "num.co", "edu", "scoma", "sps", "aps", "hday", "diabetes", "dementia", "meanbp", "wblc",
       "hrt", "resp", "temp", "pafi", "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "adlp", "adls"]
CAT = ["sex", "dzgroup", "dzclass", "income", "race", "ca"]
COMPARATORS = ["surv2m", "surv6m", "prg2m", "prg6m"]


def load():
    d = pd.read_csv(ROOT / "data/support2.csv")
    d = d[d["d.time"] > 0].reset_index(drop=True)
    X = d[NUM + CAT].copy()
    for c, v in NORMAL.items():
        X[c + "_missing"] = X[c].isna().astype(int)
        X[c] = X[c].fillna(v)
    for c in ["edu", "ph", "glucose", "adlp", "adls", "scoma", "meanbp", "hrt", "resp", "temp", "sod"]:
        X[c + "_missing"] = X[c].isna().astype(int)
    X = pd.get_dummies(X, columns=CAT, dummy_na=True, drop_first=False, dtype=float)
    y = Surv.from_arrays(event=d.death.astype(bool).values, time=d["d.time"].values.astype(float))
    return d, X, y


d, X, y = load()
idx_tr, idx_te = train_test_split(np.arange(len(d)), test_size=0.2, random_state=SEED, stratify=d.death)
Xtr_raw, Xte_raw = X.iloc[idx_tr], X.iloc[idx_te]
med = Xtr_raw.median()
Xtr_raw, Xte_raw = Xtr_raw.fillna(med), Xte_raw.fillna(med)
sc = StandardScaler().fit(Xtr_raw)
Xtr, Xte = sc.transform(Xtr_raw), sc.transform(Xte_raw)
ytr, yte = y[idx_tr], y[idx_te]

# Evaluation times: 30 days, 180 days (6 months), 365 days (the max test time bounds the IPCW metrics)
TIMES = np.array([30.0, 180.0, 365.0])
grid = np.arange(7, 731, 7, dtype=float)


def surv_at(model, X, times):
    fns = model.predict_survival_function(X)
    return np.vstack([fn(times) for fn in fns])


models = {
    "cox_ph": CoxPHSurvivalAnalysis(alpha=1.0, ties="efron"),
    "random_survival_forest": RandomSurvivalForest(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                                   n_jobs=1, random_state=SEED),
    "gradient_boosting": GradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                          subsample=0.8, random_state=SEED),
}

res = {"n_total": int(len(d)), "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)),
       "events_test": int(yte["event"].sum()),
       "models": {}}
risk_test = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    risk = m.predict(Xte)
    risk_test[name] = risk
    S = surv_at(m, Xte, grid)
    cidx = concordance_index_censored(yte["event"], yte["time"], risk)[0]
    uno = concordance_index_ipcw(ytr, yte, risk, tau=730)[0]
    auc, mean_auc = cumulative_dynamic_auc(ytr, yte, risk, TIMES)
    ibs = integrated_brier_score(ytr, yte, S, grid)
    _, bs = brier_score(ytr, yte, surv_at(m, Xte, TIMES), TIMES)
    res["models"][name] = {"harrell_c": float(cidx), "uno_c_2y": float(uno),
                           "td_auc": {str(int(t)): float(a) for t, a in zip(TIMES, auc)},
                           "integrated_brier_2y": float(ibs),
                           "brier": {str(int(t)): float(b) for t, b in zip(TIMES, bs)}}
    print(name, round(cidx, 4), round(uno, 4), np.round(auc, 3), round(ibs, 4), flush=True)

# Comparators available at day 3 (higher survival estimate = lower risk).
# Primary comparison at 180 days, the horizon of surv6m and prg6m: Uno's C with
# tau = 180 days and the time-dependent AUC at 180 days, on the same patients.
te = d.iloc[idx_te]


def c180(e, t, r, ytrain):
    yy = Surv.from_arrays(event=e, time=t)
    return concordance_index_ipcw(ytrain, yy, r, tau=180)[0]


def auc180(e, t, r, ytrain):
    yy = Surv.from_arrays(event=e, time=t)
    return cumulative_dynamic_auc(ytrain, yy, r, np.array([180.0]))[0][0]


comp = {}
rng = np.random.RandomState(0)
for c, label in [("surv6m", "support_model_6m"), ("prg6m", "physician_6m")]:
    ok = te[c].notna().values
    e, t = yte["event"][ok], yte["time"][ok]
    entry = {"n": int(ok.sum()), "estimate": {
        "harrell_c": float(concordance_index_censored(e, t, -te[c].values[ok])[0]),
        "uno_c_180d": float(c180(e, t, -te[c].values[ok], ytr)),
        "auc_180d": float(auc180(e, t, -te[c].values[ok], ytr))}}
    for name in models:
        r = risk_test[name][ok]
        entry[name] = {"harrell_c": float(concordance_index_censored(e, t, r)[0]),
                       "uno_c_180d": float(c180(e, t, r, ytr)), "auc_180d": float(auc180(e, t, r, ytr))}
    # paired bootstrap over test patients of Uno's C (180 d): model minus estimate.
    # Observed difference reported; the interval ignores model-fitting variability.
    for name in models:
        obs = entry[name]["uno_c_180d"] - entry["estimate"]["uno_c_180d"]
        diffs = []
        for _ in range(500):
            i = rng.randint(0, ok.sum(), ok.sum())
            try:
                diffs.append(c180(e[i], t[i], risk_test[name][ok][i], ytr) - c180(e[i], t[i], -te[c].values[ok][i], ytr))
            except ValueError:
                continue
        entry[name]["uno_c_180d_minus_estimate"] = {"observed": float(obs), "ci95": [
            float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "n_boot": len(diffs)}
    comp[label] = entry
    print(label, json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in entry.items()}), flush=True)
res["comparators_same_patients"] = comp
res["physician_estimates_distinct_values"] = int(te["prg6m"].dropna().nunique())

# Calibration at 180 days: predicted vs Kaplan-Meier observed survival by decile of predicted risk
cal = {}
for name, m in models.items():
    p180 = surv_at(m, Xte, np.array([180.0]))[:, 0]
    bins = pd.qcut(p180, 10, labels=False, duplicates="drop")
    rows = []
    for b in sorted(np.unique(bins)):
        mk = bins == b
        tt, ss = kaplan_meier_estimator(yte["event"][mk], yte["time"][mk])
        obs = float(ss[tt <= 180][-1]) if (tt <= 180).any() else 1.0
        rows.append({"decile": int(b), "n": int(mk.sum()), "predicted": float(p180[mk].mean()), "observed_km": obs})
    cal[name] = rows
    res["models"][name]["mean_abs_calibration_error_180d_deciles"] = float(
        np.average([abs(r_["predicted"] - r_["observed_km"]) for r_ in rows], weights=[r_["n"] for r_ in rows]))
res["calibration_180d"] = cal

# Per disease group C-index (Cox and GBM)
grp = {}
for g_name, sub in te.groupby("dzgroup"):
    k = np.where(np.isin(idx_te, sub.index))[0]
    if yte["event"][k].sum() >= 10:
        grp[g_name] = {"n": int(len(k)), "events": int(yte["event"][k].sum())}
        for name in models:
            grp[g_name][name] = float(concordance_index_censored(yte["event"][k], yte["time"][k],
                                                                risk_test[name][k])[0])
res["by_disease_group"] = grp

# Median follow-up by reverse Kaplan-Meier (censoring treated as the event)
tt, ss = kaplan_meier_estimator(~d.death.astype(bool).values, d["d.time"].values.astype(float))
res["median_followup_days_reverse_km"] = float(tt[np.argmax(ss <= 0.5)])

# Proportional hazards check (lifelines, unpenalised Cox on 8 main continuous predictors, train split)
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
ph_vars = ["age", "sps", "aps", "scoma", "num.co", "meanbp", "crea", "alb"]
dd = Xtr_raw[ph_vars].copy()
dd["T"], dd["E"] = ytr["time"], ytr["event"].astype(int)
cph = CoxPHFitter().fit(dd, "T", "E")
pht = proportional_hazard_test(cph, dd, time_transform="rank")
res["proportional_hazards_test_p"] = {v: float(pv) for v, pv in zip(ph_vars, np.atleast_1d(pht.p_value))}

# Cox hazard ratios (ridge-penalised model, per 1 SD of the standardised column), top 12 by |log HR|
coef = pd.Series(models["cox_ph"].coef_, index=X.columns)
res["cox_top_hazard_ratios_per_sd"] = np.exp(coef.reindex(coef.abs().sort_values(ascending=False).index[:12])) \
    .round(3).to_dict()

with open(OUT / "survival_results.json", "w") as f:
    json.dump(res, f, indent=2)
# For the demo: aps from sps (linear fit on training patients) and reference categories
tr = d.iloc[idx_tr]
okk = tr[["sps", "aps"]].dropna()
b_, a_ = np.polyfit(okk.sps, okk.aps, 1)
ref = [f"income_{tr.income.mode()[0]}", f"race_{tr.race.mode()[0]}"]
joblib.dump({"scaler": sc, "median": med, "columns": list(X.columns), "cox": models["cox_ph"],
             "gbm": models["gradient_boosting"], "aps_from_sps": (float(a_), float(b_)),
             "reference_categories": [c for c in ref if c in X.columns]}, OUT / "models.joblib", compress=3)
print(json.dumps({k: v for k, v in res.items() if k not in ("calibration_180d",)}, indent=1))
