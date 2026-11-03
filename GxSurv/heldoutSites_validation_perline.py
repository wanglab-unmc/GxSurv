"""
Random Survival Forest — Site-Stratified External Validation, LINE-SPECIFIC
==========================================================================

For each treatment line L in LINES:
    cohorts (same rules as the main notebooks):
        G0Surv : all line-L records                                  time from treatment initiation
        G3Surv : time > 3  AND typemo3 == 'included'                 time re-anchored to month 3
        G6Surv : time > 6  AND typemo6 == 'included'                 time re-anchored to month 6
    sites:
        4 external sites (TEST_SITES) are held out entirely
        the 14 development sites are split at the patient level into 60 % train / 20 % validation / 20 % internal test
        (one assignment per line, shared by G0/G3/G6)
    models:
        tuned on train -> validation (Harrell C), refit on train + validation, locked
    evaluation (bootstrap 95 % CI, 1000 resamples, test set truncated at tau = max training follow-up):
        internal test, external test (all 4 sites), each external site

Outputs (OUT_ROOT/line<L>/):
    site_summary.csv, patient_split.csv, best_hyperparameters.csv, tuning_results_<model>.csv,
    results_internal_vs_external.csv, per_site_external.csv, generalization_gap.csv, <model>.pkl
"""

import os
import pickle
import itertools
import warnings
import numpy as np
import pandas as pd
from os import path as osp
from sklearn.model_selection import train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                            integrated_brier_score, cumulative_dynamic_auc)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sksurv.metrics")

# ===========================================================================
# Configuration
# ===========================================================================
state = 0
CSV_FILE = "/work/wanglab/eugwueke/datasets/survival_prediction/Prostate_Cancer/npjRevision/RSF/data/mCRPC_Cohort.csv"
OUT_ROOT = "./site_generalization/per_line"
LINES = [1, 2, 3, 4]
N_BOOT = 1000

TEST_SITES = [
    "VISN 1: VA New England Healthcare System",
    "VISN 9: VA MidSouth Healthcare Network",
    "VISN 19: Rocky Mountain Network",
    "VISN 22: Desert Pacific Healthcare Network",
]
TRAIN_FRAC, VAL_FRAC, INT_TEST_FRAC = 0.60, 0.20, 0.20

ID_COLS = ["rec_id", "name", "linebyCSRPC", "race", "rurality", "ethnicity", "VISNlabel"]
OUTCOME = ["time", "status"]
features_baseline = ["age", "cciwocancer", "nlpfirstgleason", "firstPSAatdiagnosis",
                     "firstPSA", "firstHGB", "firstWBC", "firstANC", "firstPLT"]
features_to_use_withoutg = features_baseline
features_to_use_3mo = features_baseline + ["fixedloggmo3"]
features_to_use_6mo = features_baseline + ["fixedloggmo6"]

TUNE_GRID = {"n_estimators": [100, 300], "min_samples_split": [5, 10, 15], "min_samples_leaf": [5, 10, 15],
             "max_features": ["sqrt", "log2"], "max_depth": [None, 5, 10]}
GRID = list(itertools.product(*TUNE_GRID.values()))
print(f"Grid size: {len(GRID)} configurations")


# ===========================================================================
# Helpers
# ===========================================================================
def truncate_at(y, tau):
    """Administratively censor a structured survival array at tau."""
    t = np.minimum(y["time"], tau)
    e = y["status"].astype(bool) & (y["time"] <= tau)
    return Surv.from_arrays(e, t, name_event="status", name_time="time")


def auc_grid(y_train, y_test, lower_pct=5, upper_pct=81, n_points=15):
    """5th-81st percentile of test follow-up, 15 points, inside training support."""
    tau = y_train["time"].max() - 1e-3
    lo = np.percentile(y_test["time"], lower_pct)
    hi = min(np.percentile(y_test["time"], upper_pct), tau)
    g = np.linspace(lo, hi, n_points)
    return g[g < tau]


def ibs_grid(model, y_train, y_test, n_times=50):
    """50 points over the test follow-up range, inside training support."""
    tau = y_train["time"].max() - 1e-3
    ut = model.unique_times_
    lo, hi = y_test["time"].min(), min(y_test["time"].max(), tau)
    ut = ut[(ut >= lo) & (ut <= hi)]
    if len(ut) < 2:
        return None
    return np.linspace(ut.min(), ut.max(), n_times) if n_times < len(ut) else ut


def surv_matrix_site(model, X, times):
    S = model.predict_survival_function(X, return_array=True)
    idx = np.searchsorted(model.unique_times_, times, side="right") - 1
    out = np.ones((S.shape[0], len(times)))
    out[:, idx >= 0] = S[:, idx[idx >= 0]]
    return out


def point_metrics(model, X_test, y_train, y_test):
    """Point estimates on a (possibly small) test set; NaN where undefined."""
    tau = y_train["time"].max() - 1e-3
    y_test = truncate_at(y_test, tau)
    risk = model.predict(X_test)
    out = {"harrell_c": concordance_index_censored(y_test["status"], y_test["time"], risk)[0]}
    try:
        out["uno_c"] = concordance_index_ipcw(y_train, y_test, risk, tau=tau)[0]
    except Exception:
        out["uno_c"] = np.nan
    try:
        g = ibs_grid(model, y_train, y_test)
        out["ibs"] = integrated_brier_score(y_train, y_test, surv_matrix_site(model, X_test, g), g) if g is not None else np.nan
    except Exception:
        out["ibs"] = np.nan
    try:
        g = auc_grid(y_train, y_test)
        _, out["tauc"] = cumulative_dynamic_auc(y_train, y_test, risk, g)
    except Exception:
        out["tauc"] = np.nan
    return out


def bootstrap_eval(model, X_test, y_train, y_test, n_bootstrap=N_BOOT, seed=state):
    """Point estimate + percentile bootstrap CI for the four metrics (fixed number of draws)."""
    rng = np.random.default_rng(seed)
    tau = y_train["time"].max() - 1e-3
    y_test = truncate_at(y_test, tau)
    risk = model.predict(X_test)
    g_auc = auc_grid(y_train, y_test)
    g_ibs = ibs_grid(model, y_train, y_test)
    S = surv_matrix_site(model, X_test, g_ibs) if g_ibs is not None else None

    point = {"harrell": concordance_index_censored(y_test["status"], y_test["time"], risk)[0],
             "uno": concordance_index_ipcw(y_train, y_test, risk, tau=tau)[0],
             "ibs": integrated_brier_score(y_train, y_test, S, g_ibs) if S is not None else np.nan,
             "tauc": cumulative_dynamic_auc(y_train, y_test, risk, g_auc)[1]}

    boot = {k: [] for k in point}
    n = len(y_test)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yb, rb = y_test[idx], risk[idx]
        try:
            boot["harrell"].append(concordance_index_censored(yb["status"], yb["time"], rb)[0])
        except Exception:
            boot["harrell"].append(np.nan)
        try:
            boot["uno"].append(concordance_index_ipcw(y_train, yb, rb, tau=tau)[0])
        except Exception:
            boot["uno"].append(np.nan)
        try:
            v = (g_ibs >= yb["time"].min()) & (g_ibs < yb["time"].max())
            boot["ibs"].append(integrated_brier_score(y_train, yb, S[idx][:, v], g_ibs[v]) if v.sum() >= 2 else np.nan)
        except Exception:
            boot["ibs"].append(np.nan)
        try:
            v = (g_auc > yb["time"].min()) & (g_auc < yb["time"].max())
            boot["tauc"].append(cumulative_dynamic_auc(y_train, yb, rb, g_auc[v])[1] if v.sum() >= 2 else np.nan)
        except Exception:
            boot["tauc"].append(np.nan)

    res = {}
    for k in point:
        a = np.asarray(boot[k], dtype=float); a = a[~np.isnan(a)]
        res[k] = {"point": point[k], "lower": np.percentile(a, 2.5) if len(a) else np.nan,
                  "upper": np.percentile(a, 97.5) if len(a) else np.nan, "n_valid": len(a)}
    res["tau"] = tau; res["auc_window"] = (g_auc[0], g_auc[-1]); res["ibs_window"] = (g_ibs[0], g_ibs[-1]) if g_ibs is not None else (np.nan, np.nan)
    return res


def tune_rsf(X_train, y_train, X_val, y_val, model_name, out_dir):
    rows = []
    for i, (n_est, mss, msl, mf, md) in enumerate(GRID, 1):
        rsf = RandomSurvivalForest(n_estimators=n_est, min_samples_split=mss, min_samples_leaf=msl,
                                   max_features=mf, max_depth=md, n_jobs=-1, random_state=state).fit(X_train, y_train)
        c = concordance_index_censored(y_val["status"], y_val["time"], rsf.predict(X_val))[0]
        rows.append({"n_estimators": n_est, "min_samples_split": mss, "min_samples_leaf": msl,
                     "max_features": mf, "max_depth": md, "val_harrell_c": c})
        if i % 20 == 0 or i == len(GRID):
            print(f"  [{i:>3}/{len(GRID)}] best val C so far: {max(r['val_harrell_c'] for r in rows):.4f}")
    results = pd.DataFrame(rows)
    results.to_csv(osp.join(out_dir, f"tuning_results_{model_name}.csv"), index=False)
    best = results.loc[results["val_harrell_c"].idxmax()]
    return {"n_estimators": int(best["n_estimators"]), "min_samples_split": int(best["min_samples_split"]),
            "min_samples_leaf": int(best["min_samples_leaf"]), "max_features": best["max_features"],
            "max_depth": None if pd.isna(best["max_depth"]) else int(best["max_depth"])}, float(best["val_harrell_c"])


def fmt(r):
    return f"{r['point']:.3f} ({r['lower']:.3f}-{r['upper']:.3f})"


def row_from(res, model_name, split, line, n, cens_pct):
    return {"line": line, "model": model_name, "split": split, "n": n, "censoring_pct": round(100 * cens_pct, 2),
            "harrell_c": fmt(res["harrell"]), "uno_c": fmt(res["uno"]), "ibs": fmt(res["ibs"]), "tauc": fmt(res["tauc"]),
            "harrell_point": res["harrell"]["point"], "uno_point": res["uno"]["point"],
            "ibs_point": res["ibs"]["point"], "tauc_point": res["tauc"]["point"],
            "tau": round(res["tau"], 1), "tauc_window": f"{res['auc_window'][0]:.1f}-{res['auc_window'][1]:.1f}"}


# ===========================================================================
# Conditioned paired-comparison machinery (identical to the main notebook)
# ===========================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ID_COL = "name"; SEED = state; N_GRID = 15; N_IBS_TIMES = 50; CALIB_HORIZONS = [6, 12, 18]; RISK_MODE = "global"
MODELS, STYLE, LINE_TITLE, RUN_TAG, outPath = {}, {}, "", "", OUT_ROOT

# --------------------------------------------------------------------
# 2. Helpers
# --------------------------------------------------------------------
def surv_matrix(model, X, feats, t_query):
    """Predicted survival S(t) at times t_query (on the model's own axis). Shape (n, len(t))."""
    S = model.predict_survival_function(X[feats], return_array=True)
    ut = model.unique_times_
    idx = np.searchsorted(ut, t_query, side="right") - 1          # step function: last time <= t
    out = np.ones((S.shape[0], len(t_query)))
    valid = idx >= 0
    out[:, valid] = S[:, idx[valid]]
    return out


def conditioned_surv(model, X, feats, offset, u_grid, floor=1e-6, label=""):
    """S(offset + u) / S(offset): survival conditional on being alive at `offset` (model axis)."""
    t_max = model.unique_times_[-1]
    assert offset + u_grid[-1] <= t_max, (
        f"{label}: offset {offset} + grid max {u_grid[-1]:.1f} exceeds model time support ({t_max:.1f}); "
        f"shorten the grid")
    if offset == 0:
        return surv_matrix(model, X, feats, u_grid)
    S_num = surv_matrix(model, X, feats, offset + u_grid)
    S_den = surv_matrix(model, X, feats, np.array([offset]))[:, 0]
    n_floor = int((S_den < floor).sum())
    if n_floor:
        print(f"  {label}: S(landmark) < {floor} for {n_floor} patient(s); floored")
    S_den = np.maximum(S_den, floor)
    return np.clip(S_num / S_den[:, None], 0, 1)


def truncate_at(y, tau):
    """Administratively censor a structured survival array at tau."""
    t = np.minimum(y["time"], tau)
    e = y["status"].astype(bool) & (y["time"] <= tau)
    return Surv.from_arrays(e, t, name_event="status", name_time="time")


def metrics(y_train, y_test, risk, S_cond, auc_grid, ibs_grid):
    """Same definitions as the notebook's bootstrap_* functions:
       tAUC from the 1-D risk score on the 5-81 pct grid; IBS on the 50-point full-range grid
       using the (conditioned) survival curves."""
    hc = concordance_index_censored(y_test["status"], y_test["time"], risk)[0]
    uc = concordance_index_ipcw(y_train, y_test, risk, tau=y_train["time"].max() - 1e-3)[0]
    # IBS: restrict grid to the resample's range (as bootstrap_ibs does)
    m = (ibs_grid >= y_test["time"].min()) & (ibs_grid < y_test["time"].max())
    if m.sum() < 2:
        raise ValueError("too few IBS time points")
    ibs = integrated_brier_score(y_train, y_test, S_cond[:, m], ibs_grid[m])
    auc_t, mean_auc = cumulative_dynamic_auc(y_train, y_test, risk, auc_grid)
    if not np.isfinite(mean_auc):                 # notebook skips such resamples; do the same
        if np.all(np.isnan(auc_t)):
            raise ValueError("tAUC undefined on this resample")
        mean_auc = np.nanmean(auc_t)
    return dict(Harrell_C=hc, Uno_C=uc, IBS=ibs, tAUC=mean_auc)


from sksurv.nonparametric import kaplan_meier_estimator

def calibration_table(y, S_at_h, horizons, n_bins=10):
    """Decile-of-predicted-survival vs Kaplan-Meier observed survival at EXACT horizons.
       S_at_h: (n, len(horizons)) conditioned survival evaluated exactly at `horizons`."""
    rows = []
    for j, h in enumerate(horizons):
        pred = S_at_h[:, j]
        bins = pd.qcut(pred, q=n_bins, labels=False, duplicates="drop")
        for b in np.unique(bins):
            m = bins == b
            if m.sum() < 5:
                continue
            t_km, s_km = kaplan_meier_estimator(y["status"][m].astype(bool), y["time"][m])
            obs = s_km[np.searchsorted(t_km, h, side="right") - 1] if h >= t_km[0] else 1.0
            rows.append({"Horizon": h, "Bin": int(b), "N": int(m.sum()),
                         "Mean_predicted": round(float(pred[m].mean()), 3),
                         "KM_observed": round(float(obs), 3)})
    return pd.DataFrame(rows)


def two_sided_p(d):
    return float(min(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 1.0))


# --------------------------------------------------------------------
# 3. One landmark comparison
# --------------------------------------------------------------------
def conditioned_comparison(L, names, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    at_L = [n for n in names if MODELS[n]["origin"] == L]        # models whose axis starts at L
    assert at_L, f"landmark {L}: no model with origin == {L} in {names}"
    primary = {3: "G3Surv", 6: "G6Surv"}.get(L)
    ref = primary if primary in at_L else at_L[0]                 # supplies y_test / y_train (same cohort for all at_L)

    # ---- common test patients (all named test sets); ref test set => alive at L
    ids = {n: MODELS[n]["X_test"][ID_COL].to_numpy() for n in names}
    for n in names:
        assert len(np.unique(ids[n])) == len(ids[n]), f"duplicate IDs in {n} test set"
    common = ids[names[0]]
    for n in names[1:]:
        common = np.intersect1d(common, ids[n])
    pos = {n: pd.Series(np.arange(len(ids[n])), index=ids[n]).loc[common].to_numpy() for n in names}

    y_common = MODELS[ref]["y_test"][pos[ref]]                   # time from landmark L
    y_train_ref = MODELS[ref]["y_train"]                          # same axis, for IPCW
    for n in names:                                              # status AND shifted time must agree
        yn = MODELS[n]["y_test"][pos[n]]
        assert np.array_equal(yn["status"], y_common["status"]), f"{n}: status mismatch"
        shift = L - MODELS[n]["origin"]
        assert np.allclose(yn["time"] - shift, y_common["time"], atol=1e-6), \
            f"{n}: survival times do not align after shifting by {shift} months"

    # ---- upper bound every curve must respect (train horizon and earlier models' support)
    train_max = y_train_ref["time"].max()
    tau = train_max - 1e-3
    y_common = truncate_at(y_common, tau)                        # no common-cohort time beyond IPCW support
    hi_ok = train_max
    for n in names:
        hi_ok = min(hi_ok, MODELS[n]["model"].unique_times_[-1] - (L - MODELS[n]["origin"]))
    hi_ok -= 1e-3
    print(f"IPCW censoring distribution: {ref} training set (n={len(y_train_ref)}, "
          f"time from {L}-month landmark, max follow-up {train_max:.1f} mo); tau = {tau:.1f} mo; grid capped at {hi_ok:.1f} mo")

    # ---- tAUC grid: 5th-81st percentile, 15 points   (= bootstrap_auc_ci)
    auc_grid = np.linspace(np.percentile(y_common["time"], 5),
                           min(np.percentile(y_common["time"], 81), hi_ok), N_GRID)
    auc_grid = auc_grid[auc_grid < hi_ok]

    # ---- IBS grid: 50 points over the full test range, clipped  (= bootstrap_ibs)
    ibs_grid = np.linspace(y_common["time"].min(), min(y_common["time"].max(), hi_ok), N_IBS_TIMES)
    ibs_grid = ibs_grid[ibs_grid < hi_ok]
    grid = ibs_grid                                              # curves are evaluated on the IBS grid
    lo, hi = grid[0], grid[-1]

    # ---- risk scores and conditioned survival curves on the common cohort
    risk, Scond, S_at_h = {}, {}, {}
    calib_h = np.asarray([h for h in CALIB_HORIZONS if h < hi_ok], dtype=float)
    if len(calib_h) < len(CALIB_HORIZONS):
        print(f"  calibration horizons trimmed to {calib_h.tolist()} (inside support)")
    for n in names:
        m = MODELS[n]
        X = m["X_test"].iloc[pos[n]]
        offset = L - m["origin"]                                 # landmark on this model's axis
        Scond[n] = conditioned_surv(m["model"], X, m["feats"], offset, grid, label=n)
        S_at_h[n] = conditioned_surv(m["model"], X, m["feats"], offset, calib_h, label=n)
        if RISK_MODE == "global":
            risk[n] = m["model"].predict(X[m["feats"]])
        else:                                                    # conditional failure prob over tAUC grid
            risk[n] = (1 - conditioned_surv(m["model"], X, m["feats"], offset, auc_grid, label=n)).mean(axis=1)

    print(f"\n=== Landmark {L} months | risk={RISK_MODE} | models: {', '.join(names)} | common patients: {len(common)} "
          f"| IBS grid {lo:.1f}-{hi:.1f} mo ({len(ibs_grid)} pts) | tAUC grid {auc_grid[0]:.1f}-{auc_grid[-1]:.1f} mo ===")

    # ---- point estimates
    point = {n: metrics(y_train_ref, y_common, risk[n], Scond[n], auc_grid, ibs_grid) for n in names}

    # ---- paired bootstrap (same patients resampled for every model)
    keys = ["Harrell_C", "Uno_C", "IBS", "tAUC"]
    boot = {n: {k: [] for k in keys} for n in names}
    nC = len(y_common)
    failures = {}
    for _ in range(n_boot):
        idx = rng.integers(0, nC, nC)
        try:
            vals = {n: metrics(y_train_ref, y_common[idx], risk[n][idx], Scond[n][idx], auc_grid, ibs_grid)
                    for n in names}
        except Exception as e:                                   # record why a resample was dropped
            key = f"{type(e).__name__}: {str(e)[:60]}"
            failures[key] = failures.get(key, 0) + 1
            continue
        for n in names:
            for k in keys:
                boot[n][k].append(vals[n][k])
    boot = {n: {k: np.asarray(v) for k, v in d.items()} for n, d in boot.items()}
    n_valid = len(next(iter(boot.values()))["Harrell_C"])
    print(f"Bootstrap: {n_valid}/{n_boot} resamples valid" +
          ("" if not failures else "; dropped -> " + "; ".join(f"{k} x{v}" for k, v in failures.items())))

    # ---- table 1: per-model metrics with CI
    rows = []
    for n in names:
        row = {"Landmark": L, "Model": n,
               "Evaluation": "original" if MODELS[n]["origin"] == L else "conditioned",
               "N_common": len(common)}
        for k in keys:
            lo_, hi_ = np.percentile(boot[n][k], [2.5, 97.5])
            row[k] = round(point[n][k], 3)
            row[f"{k}_95CI"] = f"({lo_:.3f}, {hi_:.3f})"
        rows.append(row)
    per_model = pd.DataFrame(rows)

    # ---- table 2: pairwise paired differences  (later model − earlier model)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for k in keys:
                d = boot[b][k] - boot[a][k]
                lo_, hi_ = np.percentile(d, [2.5, 97.5])
                rows.append({"Landmark": L, "Comparison": f"{a} vs {b}", "Metric": k,
                             "Value_A": round(point[a][k], 3), "Value_B": round(point[b][k], 3),
                             "Delta (B-A)": round(point[b][k] - point[a][k], 3),
                             "CI_low": round(lo_, 3), "CI_high": round(hi_, 3),
                             "p_boot": round(two_sided_p(d), 4), "N_boot_valid": n_valid})
    pairwise = pd.DataFrame(rows)

    # ---- table 2b: WIDE multi-model view (one row per metric; all models + all pairwise deltas)
    wide = []
    for k in keys:
        row = {"Landmark": L, "Metric": k, "N": len(common)}
        for n in names:
            lo_, hi_ = np.percentile(boot[n][k], [2.5, 97.5])
            tag = "" if MODELS[n]["origin"] == L else " (cond.)"
            row[f"{n}{tag}"] = f"{point[n][k]:.3f} ({lo_:.3f}, {hi_:.3f})"
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                d = boot[b][k] - boot[a][k]
                lo_, hi_ = np.percentile(d, [2.5, 97.5])
                pv = two_sided_p(d)
                ptxt = "<0.001" if pv < 0.001 else f"{pv:.3f}"
                row[f"Δ {b} − {a}"] = f"{point[b][k]-point[a][k]:+.3f} ({lo_:+.3f}, {hi_:+.3f}); p={ptxt}"
        wide.append(row)
    wide = pd.DataFrame(wide)

    # ---- table 3: calibration with conditioned curves
    calib = pd.concat([calibration_table(y_common, S_at_h[n], calib_h.tolist()).assign(Landmark=L, Model=n)
                       for n in names], ignore_index=True)

    # ---- matched tAUC plot: same patients, same time origin, G0/G3 conditioned where needed
    fig, ax = plt.subplots(figsize=(4.21, 3.16))
    for n in names:
        auc_t, _ = cumulative_dynamic_auc(y_train_ref, y_common, risk[n], auc_grid)
        color, marker = STYLE.get(n, ("C0", "o"))
        tag = "" if MODELS[n]["origin"] == L else " (conditioned)"
        ax.plot(auc_grid, auc_t, marker=marker, color=color,
                label=f"{n}{tag} (tAUC={point[n]['tAUC']:.3f})")
    ax.set_title(f"{LINE_TITLE}: {L}-month landmark, n = {len(common)}", fontsize=10, pad=8)
    ax.set_xlabel(f"Months since {L}-month landmark", fontsize=10)
    ax.set_ylabel("Time-dependent AUC", fontsize=10)
    ax.set_ylim(0.5, 0.9)
    ax.grid(False)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    plt.tight_layout()
    plt.savefig(osp.join(outPath, f"matched_tauc_{L}mo_common_cohort_{RUN_TAG}.jpg"),
                dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.show(); plt.close(fig)

    print(per_model.to_string(index=False))
    print(pairwise.to_string(index=False))
    print(f"\n--- {len(names)}-model comparison on patients alive at {L} months (n={len(common)}) ---")
    print(wide.to_string(index=False))
    return per_model, pairwise, calib, wide



# ===========================================================================
# Load cohort
# ===========================================================================
df_all = pd.read_csv(CSV_FILE, low_memory=False)
df_all["status"] = df_all["status"].astype(bool)        # boolean event indicator (sksurv rejects int columns with a single value)
print(f"Cohort: {df_all.shape} | patients {df_all['name'].nunique()}")
assert "VISNlabel" in df_all.columns, "VISNlabel missing from the cohort file"

all_rows, all_site_rows, all_gap_rows, all_params, all_cmp_rows = [], [], [], [], []

# ===========================================================================
# Per-line loop
# ===========================================================================
for LINE in LINES:
    out_dir = osp.join(OUT_ROOT, f"line{LINE}"); os.makedirs(out_dir, exist_ok=True)
    print(f"\n{'#' * 80}\n# TREATMENT LINE {LINE}\n{'#' * 80}")

    line_df = df_all[df_all["linebyCSRPC"] == LINE].copy()
    assert line_df["name"].is_unique, f"line {LINE}: a patient has more than one record"

    # ---- cohorts (strict >, typemo == 'included')
    df_g0 = line_df[ID_COLS + features_to_use_withoutg + OUTCOME].copy()
    df_g3 = line_df[(line_df["time"] > 3) & (line_df["typemo3"] == "included")].copy(); df_g3["time"] -= 3
    df_g3 = df_g3[ID_COLS + features_to_use_3mo + OUTCOME]
    df_g6 = line_df[(line_df["time"] > 6) & (line_df["typemo6"] == "included")].copy(); df_g6["time"] -= 6
    df_g6 = df_g6[ID_COLS + features_to_use_6mo + OUTCOME]
    for nm, d, feats in [("G0", df_g0, features_to_use_withoutg), ("G3", df_g3, features_to_use_3mo), ("G6", df_g6, features_to_use_6mo)]:
        assert d[feats + OUTCOME].notna().all().all(), f"line {LINE} {nm}: NaN in model columns"
        print(f"{nm}: {len(d):6d} records | deaths {100 * d['status'].mean():.1f}%")

    # ---- sites (patient level, within the line)
    patient_site = df_g0[["name", "status", "VISNlabel"]]
    site_summary = (patient_site.groupby("VISNlabel").agg(n_patients=("name", "count"), event_rate=("status", "mean"))
                    .reset_index().sort_values("n_patients", ascending=False))
    site_summary["role"] = np.where(site_summary["VISNlabel"].isin(TEST_SITES), "external", "development")
    site_summary.to_csv(osp.join(out_dir, "site_summary.csv"), index=False)
    missing_sites = [s for s in TEST_SITES if s not in set(patient_site["VISNlabel"])]
    assert not missing_sites, f"line {LINE}: external sites not found: {missing_sites}"

    external_names = set(patient_site.loc[patient_site["VISNlabel"].isin(TEST_SITES), "name"])
    dev = patient_site[~patient_site["VISNlabel"].isin(TEST_SITES)]
    temp, int_test = train_test_split(dev, test_size=INT_TEST_FRAC, random_state=state, stratify=dev["status"])
    train, val = train_test_split(temp, test_size=VAL_FRAC / (TRAIN_FRAC + VAL_FRAC), random_state=state, stratify=temp["status"])
    train_names, val_names, int_test_names = set(train["name"]), set(val["name"]), set(int_test["name"])
    for a, b in itertools.combinations([train_names, val_names, int_test_names, external_names], 2):
        assert not a & b, "patient overlap between splits"
    print(f"\nDevelopment sites: {dev['VISNlabel'].nunique()} | external sites: {len(TEST_SITES)}")
    print(f"Patients — train {len(train_names)} | val {len(val_names)} | internal test {len(int_test_names)} | external {len(external_names)}")
    pd.concat([pd.DataFrame({"name": sorted(s), "split": lab}) for s, lab in
               [(train_names, "train"), (val_names, "val"), (int_test_names, "internal_test"), (external_names, "external")]]
              ).to_csv(osp.join(out_dir, "patient_split.csv"), index=False)

    # ---- models
    MODEL_CONFIGS = [("G0Surv", features_to_use_withoutg, df_g0, 0),
                     ("G3Surv", features_to_use_3mo, df_g3, 3),
                     ("G6Surv", features_to_use_6mo, df_g6, 6)]
    gap_rows = []
    fitted = {}                                   # model_name -> dict for the paired comparison below
    for model_name, feats, mdf, landmark in MODEL_CONFIGS:
        print(f"\n{'=' * 70}\n{model_name} | line {LINE} | landmark {landmark} mo\n{'=' * 70}")
        print(f"  features ({len(feats)}): {feats}")
        print(f"  step 1/5  building train / val / internal-test / external-test from the fixed patient split")
        parts = {k: mdf[mdf["name"].isin(s)].reset_index(drop=True) for k, s in
                 [("train", train_names), ("val", val_names), ("trainval", train_names | val_names),
                  ("int_test", int_test_names), ("ext_test", external_names)]}
        y = {k: Surv.from_dataframe("status", "time", v) for k, v in parts.items()}
        X = {k: v[feats] for k, v in parts.items()}
        for k in parts:
            print(f"  {k:9s}: {len(parts[k]):5d} records | deaths {100 * parts[k]['status'].mean():.1f}%")

        print(f"  step 2/5  tuning on train -> validation ({len(GRID)} configurations)")
        best_params, best_val_c = tune_rsf(X["train"], y["train"], X["val"], y["val"], model_name, out_dir)
        print(f"  best params: {best_params} | val C = {best_val_c:.4f}")
        all_params.append({"line": LINE, "model": model_name, "landmark": landmark, "val_harrell_c": best_val_c, **best_params})

        print(f"  step 3/5  refitting best configuration on train + validation ({len(y['trainval'])} records) and locking the model")
        final = RandomSurvivalForest(**best_params, n_jobs=-1, random_state=state).fit(X["trainval"], y["trainval"])
        with open(osp.join(out_dir, f"{model_name}.pkl"), "wb") as f:
            pickle.dump({"model": final, "features": feats, "best_params": best_params, "line": LINE, "landmark": landmark,
                         "y_trainval": y["trainval"], "X_int_test": parts["int_test"], "X_ext_test": parts["ext_test"]}, f)

        # ---- internal test (development sites, held-out patients)
        print(f"  step 4/5  evaluating: internal test (n={len(y['int_test'])}), external test (n={len(y['ext_test'])}), each external site")
        res_int = bootstrap_eval(final, X["int_test"], y["trainval"], y["int_test"])
        r_int = row_from(res_int, model_name, "internal_test", LINE, len(y["int_test"]), 1 - y["int_test"]["status"].mean())
        print(f"  internal test: C {r_int['harrell_c']} | Uno {r_int['uno_c']} | IBS {r_int['ibs']} | tAUC {r_int['tauc']}")

        # ---- external test (4 held-out sites)
        res_ext = bootstrap_eval(final, X["ext_test"], y["trainval"], y["ext_test"])
        r_ext = row_from(res_ext, model_name, "external_test", LINE, len(y["ext_test"]), 1 - y["ext_test"]["status"].mean())
        print(f"  external test: C {r_ext['harrell_c']} | Uno {r_ext['uno_c']} | IBS {r_ext['ibs']} | tAUC {r_ext['tauc']}")
        all_rows += [r_int, r_ext]

        gap_rows.append({"line": LINE, "model": model_name,
                         "Δ Harrell C": res_ext["harrell"]["point"] - res_int["harrell"]["point"],
                         "Δ Uno C": res_ext["uno"]["point"] - res_int["uno"]["point"],
                         "Δ IBS": res_ext["ibs"]["point"] - res_int["ibs"]["point"],
                         "Δ tAUC": res_ext["tauc"]["point"] - res_int["tauc"]["point"]})

        # ---- each external site (point estimates; CIs only where n is reasonable)
        for site in TEST_SITES:
            sub = parts["ext_test"][parts["ext_test"]["VISNlabel"] == site]
            if len(sub) < 10 or sub["status"].sum() < 5:
                print(f"  {site[:40]:40s} n={len(sub):3d} skipped"); continue
            y_s = Surv.from_dataframe("status", "time", sub)
            if len(sub) >= 30:
                r = bootstrap_eval(final, sub[feats], y["trainval"], y_s)
                m = {"harrell_c": fmt(r["harrell"]), "uno_c": fmt(r["uno"]), "ibs": fmt(r["ibs"]), "tauc": fmt(r["tauc"])}
            else:
                p = point_metrics(final, sub[feats], y["trainval"], y_s)
                m = {k: f"{v:.3f}" for k, v in p.items()}
            all_site_rows.append({"line": LINE, "model": model_name, "site": site, "n": len(sub),
                                  "events": int(sub["status"].sum()), **m})
            print(f"  {site[:40]:40s} n={len(sub):3d} | C {m['harrell_c']} | tAUC {m['tauc']}")

        fitted[model_name] = dict(model=final, feats=feats, landmark=landmark, y_train=y["trainval"],
                                  X_ext=parts["ext_test"], y_ext=y["ext_test"], X_int=parts["int_test"], y_int=y["int_test"])

    pd.DataFrame(gap_rows).to_csv(osp.join(out_dir, "generalization_gap.csv"), index=False)
    all_gap_rows += gap_rows

    # ---- step 5/5: paired comparisons (G0 conditioned vs G3; G0/G3 conditioned vs G6) on EXTERNAL and INTERNAL test sets
    print(f"\n  step 5/5  paired comparisons on the external and internal test sets (same patients, same time origin)")
    for split_name, Xk, yk in [("external", "X_ext", "y_ext"), ("internal", "X_int", "y_int")]:
        MODELS = {n: dict(model=d["model"], X_test=d[Xk], y_test=d[yk], y_train=d["y_train"], feats=d["feats"], origin=d["landmark"])
                  for n, d in fitted.items()}
        COMPARISONS = {3: ["G0Surv", "G3Surv"], 6: ["G0Surv", "G3Surv", "G6Surv"]}
        STYLE = {"G0Surv": ("#d62728", "d"), "G3Surv": ("C2", "^"), "G6Surv": ("C1", "s")}
        LINE_TITLE, RUN_TAG = f"Line {LINE} — {split_name} test", f"{split_name}_L{LINE}"
        outPath = out_dir
        for Lm, names in COMPARISONS.items():
            try:
                pm, pw, cb, wd = conditioned_comparison(Lm, names)
                pw["line"], pw["split"] = LINE, split_name
                all_cmp_rows.append(pw)
            except Exception as e:
                print(f"  comparison {split_name} landmark {Lm} skipped: {e}")

# ===========================================================================
# Save combined results
# ===========================================================================
os.makedirs(OUT_ROOT, exist_ok=True)
pd.DataFrame(all_rows).to_csv(osp.join(OUT_ROOT, "results_internal_vs_external_all_lines.csv"), index=False)
pd.DataFrame(all_site_rows).to_csv(osp.join(OUT_ROOT, "per_site_external_all_lines.csv"), index=False)
pd.DataFrame(all_gap_rows).to_csv(osp.join(OUT_ROOT, "generalization_gap_all_lines.csv"), index=False)
pd.DataFrame(all_params).to_csv(osp.join(OUT_ROOT, "best_hyperparameters_all_lines.csv"), index=False)
if all_cmp_rows:
    cmp_df = pd.concat(all_cmp_rows, ignore_index=True)
    cmp_df.to_csv(osp.join(OUT_ROOT, "paired_comparisons_all_lines.csv"), index=False)
    print(f"\n{'=' * 100}\nPAIRED COMPARISONS (Δ = later − earlier; IBS negative = better)\n{'=' * 100}")
    print(cmp_df[["line", "split", "Landmark", "Comparison", "Metric", "Value_A", "Value_B", "Delta (B-A)", "CI_low", "CI_high", "p_boot"]].to_string(index=False))

print(f"\n{'=' * 100}\nINTERNAL vs EXTERNAL — ALL LINES\n{'=' * 100}")
print(pd.DataFrame(all_rows)[["line", "model", "split", "n", "censoring_pct", "harrell_c", "uno_c", "ibs", "tauc"]].to_string(index=False))
print(f"\n{'=' * 80}\nGENERALIZATION GAP (external − internal)\n{'=' * 80}")
print(pd.DataFrame(all_gap_rows).round(3).to_string(index=False))
print("\nDONE")
