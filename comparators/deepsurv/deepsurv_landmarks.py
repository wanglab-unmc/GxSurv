#!/usr/bin/env python
"""
deepsurv_landmarks.py  --  ONE script for the whole DeepSurv landmark analysis.

Trains every model, runs every analysis, and draws every figure in a single run.
No separate combiner, no artifact files to shuffle around.

What it does, per run:
  Trains the three RSF models (same names) plus per-landmark ablations:
    * G0Surv        : baseline split, 9 clinical features (no g-rate)
    * G3Surv        : 3-month landmark split, clinical + fixedloggmo3
    * G6Surv        : 6-month landmark split, clinical + fixedloggmo6
    * G3-clinOnly   : 3-month split, the 9 clinical features refit on that cohort
    * G6-clinOnly   : 6-month split, the 9 clinical features refit on that cohort
    * G3-grateOnly  : 3-month split, fixedloggmo3 only
    * G6-grateOnly  : 6-month split, fixedloggmo6 only
  Within a landmark, the full / clinOnly / grateOnly models share the SAME train
  and test rows, so their differences isolate the contribution of the g-rate
  (full vs clinOnly) and of the clinical variables (full vs grateOnly).
  Each model is hyperparameter-tuned (sub-train/val split), refit on full train,
  and evaluated on test with the RSF protocol (Harrell, Uno-with-tau, IBS, mean
  tAUC; full-sample point estimate + percentile 95% bootstrap CI). For the three
  full models the single-model RSF analysis suite then runs (SHAP, calibration,
  subgroup metrics, individual survival curves, patient accuracy by horizon,
  decision curves, KM overall + by risk tier); the ablation models are tuned and
  evaluated only. All models are kept in memory and the cross-model outputs are
  produced at the end: Table 1, per-landmark ablation tables + matched tAUC
  figures, deployment tAUC overlay (own-landmark and shifted-to-calendar time),
  rank agreement on common patients, and risk-tier migration (versions A and B).

Feature importance is SHAP only -- permutation importance is deliberately unused.

POINT the script at the folder holding train_<split>.csv / test_<split>.csv
(split = baseline, landmark3, landmark6):

    python deepsurv_landmarks.py --line 4 --data-dir /path/to/split_line4

Outputs go under --outdir (default "results"): one subfolder per model plus a
"combined" subfolder for the cross-model tables and figures.

Evaluation protocol (ported EXACTLY from the RSF notebook cells 15/19/23, adapted
for pycox):
  - tau         : y_train["time"].max() - 1e-3 for every metric.
  - Harrell's C : on the raw test set; bootstrap over the test rows.
  - Uno's C     : concordance_index_ipcw(y_train, y_test, risk, tau=tau).
  - IBS         : test set administratively censored at tau (truncate_at); grid =
                  the model's own survival time points restricted to the
                  truncated test range, subsampled to 50 points; each resample
                  keeps grid points inside [min, max) of its own times.
  - tAUC        : test set truncated at tau; grid = 5th..81st percentiles of the
                  truncated test times, 15 points, kept strictly below tau.
  - Bootstrap   : a fixed n_bootstrap loop (default 1000); degenerate resamples
                  are skipped and the valid count is reported.
  - Reporting   : FULL-SAMPLE POINT ESTIMATE with percentile 95% CI (RSF cell 23
                  printout). Bootstrap mean/SD are also stored in metrics.csv.
  - Diagnostics : the RSF AUC-window table (cell 15) is printed before evaluation.
  - Evaluation is on the TEST set only, as in the RSF notebook. Pass --eval-train
                  to additionally print the apparent (train-set) metrics.
"""

import argparse
import itertools
import json
import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
# cumulative_dynamic_auc divides by an empty risk set in some bootstrap resamples,
# producing NaN AUCs that the bootstrap loops then filter out. Silence that.
warnings.filterwarnings("ignore", message="invalid value encountered in divide")

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from scipy.stats import spearmanr, kendalltau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.nonparametric import CensoringDistributionEstimator, kaplan_meier_estimator
from sksurv.util import Surv

try:
    from sksurv.compare import compare_survival
except Exception:  # pragma: no cover
    compare_survival = None

from pycox.models import CoxPH

mpl.rcParams["pdf.fonttype"] = 42   # embeds TrueType fonts
mpl.rcParams["ps.fonttype"] = 42

# ===========================================================================
# CONFIG
# ===========================================================================
FEATURES = [
    "cciwocancer", "age", "nlpfirstgleason", "firstPSAatdiagnosis",
    "firstPSA", "firstHGB", "firstWBC", "firstANC", "firstPLT",
]
DURATION_COL = "time"
EVENT_COL = "status"

# The baseline (no g-rate) feature set. Each model's effective feature list is
# set in train_and_analyze() (see MODELS at the bottom); FEATURES is the module
# global the helpers read.
BASE_FEATURES = list(FEATURES)
GRATE_COL = None
RUN_LABEL = "DeepSurv"
LANDMARK = ""

SEED = 42
VAL_FRAC = 0.20

GRID = {
    "layers":       [[32], [32, 32], [64, 64], [128, 64]],
    "dropout":      [0.1, 0.2, 0.4],
    "lr":           [0.01, 0.001, 0.0001],
    "weight_decay": [0.0, 1e-4, 0.01],
}

EPOCHS = 512
PATIENCE = 10
BATCH_SIZE = 32

N_BOOT = 1000
# tAUC grid: percentiles of the (tau-truncated) test follow-up (RSF: 5..81, 15 pts).
GRID_LO, GRID_HI, N_GRID = 5, 81, 15
# IBS grid: number of time points subsampled from the model's own survival grid.
N_TIMES_IBS = 50

# Treatment line. Only affects the figure title and the default CSV names below;
# override with --line N.
LINE = 4
_ORDINAL = {1: "First", 2: "Second", 3: "Third", 4: "Fourth", 5: "Fifth", 6: "Sixth"}
PLOT_TITLE = f"{_ORDINAL.get(LINE, str(LINE) + 'th')} treatment line"

# Horizons (months) for patient-accuracy / decision-curve analyses (RSF used these).
HORIZONS = [12, 24, 36]

SHAP_BACKGROUND = 100
OVERFIT_WARN = 0.05

# Display names / colours for feature plots (unchanged from the RSF notebook).
feature_name_mapping = {
    "cciwocancer": "CCI without cancer",
    "age": "Age at start of Rx",
    "nlpfirstgleason": "Gleason Score",
    "firstPSAatdiagnosis": "PSA at Diagnosis",
    "firstPSA": "PSA at start of Rx",
    "firstHGB": "HGB at start of Rx",
    "firstWBC": "WBC at start of Rx",
    "firstANC": "ANC at start of Rx",
    "firstPLT": "Plts at start of Rx",
}
# ===========================================================================

METRIC_KEYS = ["harrell", "uno", "ibs", "auc"]
METRIC_LABELS = {"harrell": "Harrell's C", "uno": "Uno's C",
                 "ibs": "Integrated Brier", "auc": "Mean tAUC"}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_xy(df, scaler, fit):
    x = scaler.fit_transform(df[FEATURES]) if fit else scaler.transform(df[FEATURES])
    x = x.astype("float32")
    return x, df[DURATION_COL].to_numpy("float32"), df[EVENT_COL].to_numpy("float32")


def validate_columns(df, name):
    missing = [c for c in FEATURES + [DURATION_COL, EVENT_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    ev = df[EVENT_COL].dropna().unique()
    if not set(np.unique(ev)).issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"{name}: EVENT_COL='{EVENT_COL}' has values {sorted(ev)[:8]}...; "
            f"expected 0/1. If '{EVENT_COL}' is the follow-up time, swap "
            f"DURATION_COL and EVENT_COL at the top of this script.")
    if (df[DURATION_COL] <= 0).any():
        n = int((df[DURATION_COL] <= 0).sum())
        raise ValueError(f"{name}: DURATION_COL='{DURATION_COL}' has {n} values <= 0.")
    vals = df[FEATURES].to_numpy(dtype=float)
    nan_cols = {c: int(n) for c, n in zip(FEATURES, np.isnan(vals).sum(0)) if n}
    inf_cols = {c: int(n) for c, n in zip(FEATURES, np.isinf(vals).sum(0)) if n}
    if nan_cols or inf_cols:
        msg = f"{name}: non-finite feature values."
        if nan_cols:
            msg += f" NaN counts: {nan_cols}."
        if inf_cols:
            msg += (f" +/-inf counts: {inf_cols} (log of a zero or negative g-rate "
                    f"gives -inf; filter those rows in the notebook).")
        raise ValueError(msg)
    for c in [DURATION_COL, EVENT_COL]:
        if not np.isfinite(df[c].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: non-finite values in '{c}'.")


def make_net(in_features, layers, dropout):
    return tt.practical.MLPVanilla(
        in_features, layers, out_features=1, batch_norm=True,
        dropout=dropout, output_bias=False)


def harrell_c(events, durations, risk):
    return concordance_index_censored(events.astype(bool), durations, risk)[0]


def fit_config(cfg, x_tr, y_tr, x_va, y_va):
    net = make_net(x_tr.shape[1], cfg["layers"], cfg["dropout"])
    model = CoxPH(net, tt.optim.Adam(lr=cfg["lr"], weight_decay=cfg["weight_decay"]))
    log = model.fit(
        x_tr, y_tr, batch_size=BATCH_SIZE, epochs=EPOCHS,
        callbacks=[tt.callbacks.EarlyStopping(patience=PATIENCE)], verbose=False,
        val_data=(x_va, y_va), val_batch_size=BATCH_SIZE)
    log_df = log.to_pandas()
    best_epoch = int(np.argmin(log_df["val_loss"].to_numpy())) + 1
    train_c = harrell_c(y_tr[1], y_tr[0], model.predict(x_tr).ravel())
    val_c = harrell_c(y_va[1], y_va[0], model.predict(x_va).ravel())
    return model, train_c, val_c, best_epoch, log_df


# ===========================================================================
# survival-prediction helpers (pycox equivalents of sksurv's survival functions)
# ===========================================================================
def to_surv(dur, ev):
    """Structured array with RSF-style field names 'status' and 'time'."""
    return Surv.from_arrays(event=np.asarray(ev).astype(bool),
                            time=np.asarray(dur, dtype=float),
                            name_event="status", name_time="time")


def surv_matrix(model, x, times):
    """S(t) per subject at `times`; shape (n_subjects, n_times). Step-function carry.

    This is the pycox analogue of evaluating each sksurv StepFunction at `times`.
    """
    surv_df = model.predict_surv_df(x)
    grid = surv_df.index.to_numpy(dtype=float)
    vals = surv_df.to_numpy(dtype=float)
    times = np.atleast_1d(np.asarray(times, dtype=float))
    out = np.empty((vals.shape[1], len(times)), dtype=float)
    for j, t in enumerate(times):
        k = np.searchsorted(grid, t, side="right") - 1
        out[:, j] = 1.0 if k < 0 else vals[k, :]
    return out


def model_time_grid(model, x):
    """The model's own survival-function time points (pycox analogue of sf.x)."""
    return model.predict_surv_df(x).index.to_numpy(dtype=float)


def surv_prob_at(model, x, horizon):
    """Per-subject predicted survival probability at a single `horizon`."""
    return surv_matrix(model, x, [float(horizon)]).ravel()


# ===========================================================================
# EVALUATION -- ported EXACTLY from the RSF notebook (cells 15, 19, 23),
# adapted for pycox. Point estimates are the FULL-SAMPLE values; the bootstrap
# supplies the percentile 95% CI (plus mean/SD for reference).
# ===========================================================================
def truncate_at(y, tau):
    """Administratively censor a structured survival array at tau."""
    t = np.minimum(y["time"], tau)
    e = y["status"].astype(bool) & (y["time"] <= tau)
    return Surv.from_arrays(e, t, name_event="status", name_time="time")


def auc_window_diagnostics(y_train, y_test, label,
                           pcts=(5, 10, 50, 70, 75, 80, 81, 85, 90, 95)):
    """RSF cell 15: how much of the test follow-up lies inside the training
    horizon, and how large the IPCW weights get at each percentile."""
    train_max = y_train["time"].max()
    cens = CensoringDistributionEstimator().fit(y_train)
    rows = []
    for p in pcts:
        t = np.percentile(y_test["time"], p)
        at_risk = int((y_test["time"] > t).sum())
        events_by_t = int(((y_test["time"] <= t) & y_test["status"]).sum())
        G = cens.predict_proba(np.array([min(t, train_max - 1e-3)]))[0]
        rows.append({"pct": p, "t (mo)": round(t, 1), "inside train?": t < train_max,
                     "events by t": events_by_t, "at risk after t": at_risk,
                     "G(t)": round(G, 3), "max IPCW weight": round(1 / max(G, 1e-9), 1)})
    print(f"\n{label}: n_test={len(y_test)}, train max follow-up={train_max:.1f} mo")
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


# ------------------------------------------------------------
# 1. C-INDEX  (Harrell + Uno; Uno truncated at tau)
# ------------------------------------------------------------
def bootstrap_c_index_ci(y_test, risk_scores, y_train, n_bootstrap=N_BOOT,
                         confidence=0.95, random_state=SEED):
    n_samples = len(y_test)
    rng = np.random.RandomState(random_state)
    tau = y_train["time"].max() - 1e-3

    harrell_point = concordance_index_censored(y_test["status"], y_test["time"], risk_scores)[0]
    uno_point = concordance_index_ipcw(y_train, y_test, risk_scores, tau=tau)[0]

    bootstrap_harrell, bootstrap_uno, skipped = [], [], 0
    for _ in range(n_bootstrap):
        idx = resample(range(n_samples), n_samples=n_samples, random_state=rng)
        y_b, r_b = y_test[idx], risk_scores[idx]
        try:
            c_h = concordance_index_censored(y_b["status"], y_b["time"], r_b)[0]
            c_u = concordance_index_ipcw(y_train, y_b, r_b, tau=tau)[0]
        except (ValueError, ZeroDivisionError, NoComparablePairException):
            skipped += 1
            continue
        if not (np.isfinite(c_h) and np.isfinite(c_u)):
            skipped += 1
            continue
        bootstrap_harrell.append(float(c_h)); bootstrap_uno.append(float(c_u))

    alpha = 1 - confidence
    lo_p, hi_p = (alpha / 2) * 100, (1 - alpha / 2) * 100
    bh, bu = np.array(bootstrap_harrell), np.array(bootstrap_uno)
    n_valid = len(bh)
    if n_valid == 0:
        raise RuntimeError("No valid C-index bootstrap resamples.")

    results = {
        "harrell": {"point": float(harrell_point), "mean": float(bh.mean()), "std": float(bh.std()),
                    "lower": float(np.percentile(bh, lo_p)), "upper": float(np.percentile(bh, hi_p)),
                    "all_values": bh, "n_valid": n_valid},
        "uno": {"point": float(uno_point), "mean": float(bu.mean()), "std": float(bu.std()),
                "lower": float(np.percentile(bu, lo_p)), "upper": float(np.percentile(bu, hi_p)),
                "all_values": bu, "n_valid": n_valid, "tau": round(float(tau), 1)},
        "n_valid": n_valid, "skipped_samples": int(skipped),
    }
    print(f"Harrell C-index: {harrell_point:.3f} (95% CI {results['harrell']['lower']:.3f}-{results['harrell']['upper']:.3f})")
    print(f"Uno C-index:     {uno_point:.3f} (95% CI {results['uno']['lower']:.3f}-{results['uno']['upper']:.3f}) | tau = {tau:.1f} mo")
    print(f"Valid resamples: {n_valid}/{n_bootstrap}")
    return results


# ------------------------------------------------------------
# 2. INTEGRATED BRIER SCORE  (test set truncated at tau; 50-point grid)
# ------------------------------------------------------------
def bootstrap_ibs(model, x_test, y_test, y_train, n_bootstrap=N_BOOT,
                  n_times=N_TIMES_IBS, random_state=SEED):
    rng = np.random.default_rng(random_state)
    tau = y_train["time"].max() - 1e-3
    y_test = truncate_at(y_test, tau)                                   # <-- fixes the time error

    # Model's own time grid (pycox analogue of surv_funcs[0].x), restricted to the
    # truncated test follow-up range.
    times_orig = model_time_grid(model, x_test)
    min_time, max_time = y_test["time"].min(), y_test["time"].max()
    times_orig = times_orig[(times_orig >= min_time) & (times_orig <= max_time)]
    if len(times_orig) < 2:
        raise RuntimeError("IBS grid has < 2 points; check data ranges.")
    times_sub = (np.linspace(times_orig.min(), times_orig.max(), n_times)
                 if n_times < len(times_orig) else times_orig)
    preds = surv_matrix(model, x_test, times_sub)

    valid_full = (times_sub >= min_time) & (times_sub < max_time)
    ibs_point = integrated_brier_score(y_train, y_test, preds[:, valid_full], times_sub[valid_full])

    n_test = len(y_test)
    ibs_samples, skipped = [], 0
    for _ in range(n_bootstrap):
        idx = rng.choice(n_test, size=n_test, replace=True)
        p_b, y_b = preds[idx, :], y_test[idx]
        v = (times_sub >= y_b["time"].min()) & (times_sub < y_b["time"].max())
        if v.sum() < 2:
            skipped += 1
            continue
        try:
            ibs_i = integrated_brier_score(y_train, y_b, p_b[:, v], times_sub[v])
        except (ValueError, ZeroDivisionError, NoComparablePairException):
            skipped += 1
            continue
        if not np.isfinite(ibs_i):
            skipped += 1
            continue
        ibs_samples.append(float(ibs_i))

    ibs_samples = np.array(ibs_samples)
    n_valid = len(ibs_samples)
    if n_valid == 0:
        raise RuntimeError("No valid IBS bootstrap resamples.")
    lo, hi = np.percentile(ibs_samples, [2.5, 97.5])
    g_lo, g_hi = float(times_sub[valid_full][0]), float(times_sub[valid_full][-1])
    print(f"IBS: {ibs_point:.3f} (95% CI {lo:.3f}-{hi:.3f}) | grid {g_lo:.1f}-{g_hi:.1f} mo | tau = {tau:.1f} | valid resamples {n_valid}/{n_bootstrap}")
    return {"point": float(ibs_point), "mean": float(ibs_samples.mean()),
            "std": float(ibs_samples.std()), "lower": float(lo), "upper": float(hi),
            "n_valid": n_valid, "skipped_samples": int(skipped),
            "tau": round(float(tau), 1), "grid_lo": g_lo, "grid_hi": g_hi,
            "all_values": ibs_samples}


# ------------------------------------------------------------
# 3. TIME-DEPENDENT AUC  (test set truncated at tau; 5th-81st pct window, 15 points)
# ------------------------------------------------------------
def auc_time_points(y_train, y_test, lower_pct=GRID_LO, upper_pct=GRID_HI, n_points=N_GRID):
    """The RSF tAUC grid, built on the tau-truncated test set."""
    tau = y_train["time"].max() - 1e-3
    y_test = truncate_at(y_test, tau)
    upper_time = min(np.percentile(y_test["time"], upper_pct), tau)
    lower_time = np.percentile(y_test["time"], lower_pct)
    time_points = np.linspace(lower_time, upper_time, n_points)
    return time_points[time_points < tau], tau


def bootstrap_auc_ci(y_train, y_test, risk_scores, n_bootstrap=N_BOOT,
                     confidence=0.95, random_state=SEED,
                     lower_pct=GRID_LO, upper_pct=GRID_HI, n_points=N_GRID):
    n_samples = len(y_test)
    rng = np.random.RandomState(random_state)
    tau = y_train["time"].max() - 1e-3
    y_test = truncate_at(y_test, tau)                                   # <-- fixes the time error

    upper_time = min(np.percentile(y_test["time"], upper_pct), tau)
    lower_time = np.percentile(y_test["time"], lower_pct)
    time_points = np.linspace(lower_time, upper_time, n_points)
    time_points = time_points[time_points < tau]

    _, auc_point = cumulative_dynamic_auc(y_train, y_test, risk_scores, time_points)

    auc_boot, skipped = [], 0
    for _ in range(n_bootstrap):
        idx = resample(range(n_samples), n_samples=n_samples, random_state=rng)
        try:
            _, m = cumulative_dynamic_auc(y_train, y_test[idx], risk_scores[idx], time_points)
        except (ValueError, ZeroDivisionError, NoComparablePairException):
            skipped += 1
            continue
        if not np.isfinite(m):
            skipped += 1
            continue
        auc_boot.append(float(m))

    auc_boot = np.array(auc_boot)
    n_valid = len(auc_boot)
    if n_valid == 0:
        raise RuntimeError("No valid tAUC bootstrap resamples.")
    alpha = 1 - confidence
    lo, hi = np.percentile(auc_boot, [(alpha / 2) * 100, (1 - alpha / 2) * 100])
    print(f"Mean tAUC: {auc_point:.3f} (95% CI {lo:.3f}-{hi:.3f}) | window {time_points[0]:.1f}-{time_points[-1]:.1f} mo | tau = {tau:.1f} | valid resamples {n_valid}/{n_bootstrap}")
    return {"point": float(auc_point), "mean": float(auc_boot.mean()),
            "std": float(auc_boot.std()), "lower": float(lo), "upper": float(hi),
            "n_valid": n_valid, "skipped_samples": int(skipped),
            "tau": round(float(tau), 1), "window_lo": float(time_points[0]),
            "window_hi": float(time_points[-1]), "all_values": auc_boot}


def auc_curve_on_grid(model, x, y_test, y_train):
    """Full-sample tAUC(t) curve on the model's own grid, as in the RSF deployment
    cell: test subjects at/after train_max are dropped (IPCW undefined there)."""
    train_max = y_train["time"].max()
    in_support = y_test["time"] < train_max
    lo_m = np.percentile(y_test["time"], GRID_LO)
    hi_m = min(np.percentile(y_test["time"], GRID_HI), train_max)
    times_m = np.linspace(lo_m, hi_m, N_GRID)
    times_m = times_m[times_m < train_max]
    risk = model.predict(x).ravel()
    try:
        curve, _ = cumulative_dynamic_auc(y_train, y_test[in_support],
                                          risk[in_support], times_m)
    except Exception:
        curve = np.full(len(times_m), np.nan)
    return times_m, np.asarray(curve), int((~in_support).sum())


def evaluate_deepsurv(model, x, dur, ev, y_train_s, label, n_boot=N_BOOT,
                      n_times=N_TIMES_IBS, seed=SEED):
    """RSF cell-23 evaluation of a fitted model on one split. Prints + returns dict."""
    y_test_s = to_surv(dur, ev)
    risk = model.predict(x).ravel()

    cens_perct = 1.0 - y_test_s["status"].sum() / y_test_s.shape[0]
    print(f"{label} Censorship Percent: {cens_perct * 100:.2f}%")
    print("Calculating bootstrap confidence intervals..")

    ci = bootstrap_c_index_ci(y_test_s, risk, y_train_s, n_bootstrap=n_boot,
                              random_state=seed)
    ibs = bootstrap_ibs(model, x, y_test_s, y_train_s, n_bootstrap=n_boot,
                        n_times=n_times, random_state=seed)
    auc = bootstrap_auc_ci(y_train_s, y_test_s, risk, n_bootstrap=n_boot,
                           random_state=seed)

    print("\n")
    print(f"{label} Concordance Index: {ci['harrell']['point']:.3f} "
          f"(95% CI: {ci['harrell']['lower']:.3f}-{ci['harrell']['upper']:.3f})")
    print(f"{label} Uno's C: {ci['uno']['point']:.3f} "
          f"(95% CI: {ci['uno']['lower']:.3f}-{ci['uno']['upper']:.3f})")
    print(f"{label} IBS: {ibs['point']:.3f} "
          f"(95% CI: {ibs['lower']:.3f} - {ibs['upper']:.3f})")
    print(f"{label} Mean tAUC: {auc['point']:.3f} "
          f"(95% CI: {auc['lower']:.3f} - {auc['upper']:.3f})")

    return {
        "cens_perct": float(cens_perct),
        "harrell": ci["harrell"],
        "uno": ci["uno"],
        "ibs": ibs,
        "auc": auc,
    }


def metrics_table(split_results, splits, note, outpath):
    """Point estimate [95% CI] per metric per split, RSF-style; CSV also keeps
    the bootstrap mean/SD and the tau/grid used."""
    print(f"{'metric':<18}" + "".join(f"{s:<32}" for s in splits))
    rows = []
    for k in METRIC_KEYS:
        line = f"{METRIC_LABELS[k]:<18}"
        for s in splits:
            r = split_results[s][k]
            line += f"{r['point']:.4f} [{r['lower']:.4f}, {r['upper']:.4f}]".ljust(32)
            rows.append({"split": s, "metric": METRIC_LABELS[k],
                         "point": r["point"],
                         "ci_low": r["lower"], "ci_high": r["upper"],
                         "boot_mean": r["mean"], "boot_std": r["std"],
                         "n_valid": r.get("n_valid", np.nan),
                         "tau": r.get("tau", np.nan),
                         "grid_lo": r.get("grid_lo", r.get("window_lo", np.nan)),
                         "grid_hi": r.get("grid_hi", r.get("window_hi", np.nan))})
        print(line)
    print(note)
    pd.DataFrame(rows).to_csv(outpath, index=False)


# ===========================================================================
# plots + shap
# ===========================================================================
def plot_loss_curve(log_df, title, path):
    plt.figure(figsize=(6, 4))
    plt.plot(log_df.index + 1, log_df["train_loss"], label="train loss")
    if "val_loss" in log_df.columns and log_df["val_loss"].notna().any():
        plt.plot(log_df.index + 1, log_df["val_loss"], label="val loss")
        j = int(np.argmin(log_df["val_loss"].to_numpy()))
        plt.axvline(j + 1, ls="--", color="grey", lw=1, label=f"best val epoch ({j+1})")
    plt.xlabel("epoch"); plt.ylabel("Cox partial-likelihood loss")
    plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=300); plt.close()


def plot_overfit_gap(res_df, path):
    d = res_df.sort_values("val_c", ascending=False).reset_index(drop=True)
    x = np.arange(len(d))
    plt.figure(figsize=(max(6, len(d) * 0.35), 4))
    plt.plot(x, d["train_c"], "o-", label="train C", ms=4)
    plt.plot(x, d["val_c"], "s-", label="val C", ms=4)
    plt.xlabel("config rank (by val C)"); plt.ylabel("Harrell C-index")
    plt.title("Train vs validation C-index across configs")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=300); plt.close()


def run_shap(model, x_train, x_test, test_df, outdir):
    import shap
    net = model.net; net.eval()
    set_seed(SEED)
    bg_idx = np.random.choice(len(x_train), min(SHAP_BACKGROUND, len(x_train)),
                              replace=False)
    explainer = shap.DeepExplainer(net, torch.tensor(x_train[bg_idx]))
    sv = np.asarray(explainer.shap_values(torch.tensor(x_test), check_additivity=False))
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    orig = test_df[FEATURES].to_numpy()
    plt.figure()
    shap.summary_plot(sv, features=orig, feature_names=FEATURES, show=False)
    plt.title("SHAP (impact on DeepSurv risk score)")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "shap_beeswarm.png"), dpi=300)
    plt.close()
    plt.figure()
    shap.summary_plot(sv, features=orig, feature_names=FEATURES, plot_type="bar",
                      show=False)
    plt.title("Mean |SHAP| (feature importance)")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "shap_bar.png"), dpi=300)
    plt.close()
    pd.DataFrame(sv, columns=FEATURES).to_csv(
        os.path.join(outdir, "shap_values.csv"), index=False)
    imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(os.path.join(outdir, "shap_importance.csv"), header=["mean_abs_shap"])
    print("\nSHAP importance (mean |SHAP|, higher = more influence on risk):")
    for f, v in imp.items():
        print(f"  {f:<22} {v:.4f}")


# ===========================================================================
# RSF ANALYSIS SUITE (single-model analyses, adapted for pycox)
# Each function takes the fitted model, the scaled test design matrix `x`, the
# raw durations/events, and the raw test dataframe `df` (row-aligned to `x`).
# ===========================================================================
def median_event_time(dur, ev):
    ev = np.asarray(ev).astype(bool)
    return float(np.median(np.asarray(dur, dtype=float)[ev]))


def calculate_calibration_data(model, x, dur, ev, time_point):
    """Decile-binned predicted vs KM-observed survival at `time_point`."""
    y = to_surv(dur, ev)
    pred_surv = surv_prob_at(model, x, time_point)
    bins = np.quantile(pred_surv, np.linspace(0, 1, 11))
    bin_idx = np.digitize(pred_surv, bins[:-1])
    observed, mean_pred = [], []
    for b in np.unique(bin_idx):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        t_obs, s_obs = kaplan_meier_estimator(y["status"][mask], y["time"][mask])
        if time_point > t_obs.max():
            continue
        observed.append(np.interp(time_point, t_obs, s_obs))
        mean_pred.append(pred_surv[mask].mean())
    return mean_pred, observed, pred_surv


def run_calibration(model, x, dur, ev, outdir, label="DeepSurv"):
    tp = median_event_time(dur, ev)
    print(f"\nCalibration at own median event time t={tp:.1f} months")
    mean_pred, observed, pred_surv = calculate_calibration_data(model, x, dur, ev, tp)

    fig, ax1 = plt.subplots(figsize=(4.21, 3.16))
    ax1.plot(mean_pred, observed, "o-", color="C0", markersize=6, linewidth=2,
             label=f"{label} calibration")
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    ax1.set_xlabel("Predicted survival probability", fontsize=10)
    ax1.set_ylabel("Observed survival probability", fontsize=10)
    ax1.set_title(f"{label} - t = {tp:.0f} months", fontsize=10)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1])
    ax2 = ax1.twinx()
    counts, _, _ = ax2.hist(pred_surv, bins=np.linspace(0, 1, 11),
                            color="C0", alpha=0.3)
    ax2.set_ylabel("Count of predicted probabilities", fontsize=10)
    ax2.set_ylim(0, max(counts) * 1.1 if len(counts) else 1)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "surv_calibration_deepsurv.jpg"), dpi=300,
                bbox_inches="tight")
    plt.close()

    if len(mean_pred) > 1:
        slope = np.polyfit(mean_pred, observed, 1)[0]
        mae = np.mean(np.abs(np.array(mean_pred) - np.array(observed)))
        print(f"Calibration: empirical slope={slope:.3f}, MAE={mae:.3f}")
    pd.DataFrame({"mean_pred": mean_pred, "observed": observed}).to_csv(
        os.path.join(outdir, "calibration_points.csv"), index=False)


def calibration_by_group(model, x, dur, ev, group_series, groups, tp,
                         title, out_jpg, outdir):
    """Calibration curves computed separately per subgroup (same model, same tp)."""
    fig, ax = plt.subplots(figsize=(4.21, 3.16))
    palette = ["C0", "C1", "C2", "C3"]
    markers = ["o", "s", "^", "d"]
    grp_vals = np.asarray(group_series)
    for i, grp in enumerate(groups):
        mask = grp_vals == grp
        n = int(mask.sum())
        if n < 30:
            print(f"  [{title}] {grp}: only {n} rows - skipped")
            continue
        mp, ob, _ = calculate_calibration_data(model, x[mask], dur[mask], ev[mask], tp)
        mae = np.mean(np.abs(np.array(mp) - np.array(ob))) if len(mp) > 1 else np.nan
        ax.plot(mp, ob, marker=markers[i % len(markers)], linestyle="-",
                color=palette[i % len(palette)], markersize=5, linewidth=2,
                label=f"{grp} (n={n}, MAE={mae:.3f})", alpha=0.85)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
    ax.set_xlabel("Predicted survival probability", fontsize=10)
    ax.set_ylabel("Observed survival probability", fontsize=10)
    ax.set_title(f"{title} - t={tp:.0f}mo", fontsize=10)
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, out_jpg), dpi=300, bbox_inches="tight")
    plt.close()


def subgroup_metrics(model, x, dur, ev, df, y_train_s, col, groups, group_label,
                     outdir, min_events=20):
    """Per-subgroup Harrell/Uno/IBS/tAUC with administrative censoring at a
    per-model horizon (10th..81st test percentile, inside train support). Uno uses
    tau=horizon here (RSF subgroup protocol). Writes a CSV. Returns the frame.
    """
    train_min = y_train_s["time"].min()
    train_max = y_train_s["time"].max()
    y_all = to_surv(dur, ev)

    grid_lo = max(np.percentile(y_all["time"], 10), train_min) + 1e-3
    horizon = min(np.percentile(y_all["time"], 81), train_max) - 1e-3
    shared_times = np.unique(np.linspace(grid_lo, horizon, 10))
    tau = horizon

    col_vals = np.asarray(df[col]) if col in df.columns else None
    rows = []
    for grp in groups:
        mask = (col_vals == grp) if col_vals is not None else np.zeros(len(df), bool)
        row = {"Model": group_label, "Group": grp, "GroupType": col,
               "Harrel": np.nan, "Uno": np.nan, "IBS": np.nan, "Mean_AUC": np.nan,
               "Censored": np.nan, "Median_survival": np.nan,
               "Records": int(mask.sum()), "Events": 0, "Recensored_at_horizon": 0}
        if mask.sum() == 0:
            rows.append(row); continue

        y_raw = y_all[mask]
        x_grp = x[mask]

        t_arr = y_raw["time"].astype(float).copy()
        e_arr = y_raw["status"].astype(bool).copy()
        beyond = t_arr >= horizon
        t_arr[beyond] = horizon
        e_arr[beyond] = False
        y_grp = to_surv(t_arr, e_arr)
        row["Recensored_at_horizon"] = int(beyond.sum())

        n_events = int(y_raw["status"].sum())
        row["Events"] = n_events
        evt = y_raw[y_raw["status"] == 1]["time"]
        if len(evt) > 0:
            row["Median_survival"] = float(np.median(evt))
        row["Censored"] = 100 * (1.0 - n_events / y_raw.shape[0])

        g_lo = max(shared_times.min(), t_arr.min())
        g_hi = min(shared_times.max(), horizon)
        eval_times = np.unique(shared_times[(shared_times >= g_lo) & (shared_times < g_hi)])

        if n_events < min_events or len(eval_times) < 2:
            rows.append(row)
            print(f"[{group_label} / {grp}] metrics skipped: events={n_events}, "
                  f"eval_times={len(eval_times)}")
            continue

        risk = model.predict(x_grp).ravel()
        row["Harrel"] = concordance_index_censored(y_grp["status"], y_grp["time"], risk)[0]
        try:
            row["Uno"] = concordance_index_ipcw(y_train_s, y_grp, risk, tau=tau)[0]
        except Exception:
            row["Uno"] = np.nan
        try:
            preds = surv_matrix(model, x_grp, eval_times)
            row["IBS"] = integrated_brier_score(y_train_s, y_grp, preds, eval_times)
        except Exception:
            row["IBS"] = np.nan
        try:
            _, row["Mean_AUC"] = cumulative_dynamic_auc(y_train_s, y_grp, risk, eval_times)
        except Exception:
            row["Mean_AUC"] = np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(outdir, f"{col}_subgroup_metrics.csv"), index=False)
    return out


def subgroup_metrics_by_age(model, x, dur, ev, df, y_train_s, outdir,
                            age_bins=(0, 70, 80, float("inf")),
                            age_labels=("<=70", "71-80", "81+"), min_events=20):
    if "age" not in df.columns:
        print("age column absent; skipping age subgroup metrics.")
        return None
    age_grp = pd.cut(df["age"], bins=list(age_bins), labels=list(age_labels),
                     include_lowest=True).astype(object).to_numpy()
    df2 = df.copy()
    df2["age_group"] = age_grp
    return subgroup_metrics(model, x, dur, ev, df2, y_train_s, "age_group",
                            list(age_labels), "DeepSurv-age", outdir,
                            min_events=min_events)


def plot_individual_survival_curves(model, x, dur, ev, df, outdir,
                                    label="DeepSurv", num_curves=3, target_curves=12,
                                    x_max_months=120, tick_start=12, tick_step=12,
                                    plot_title=PLOT_TITLE):
    """Curated individual survival curves (selected from PSA/age extremes)."""
    df = df.reset_index(drop=True)
    grate_col = GRATE_COL if (GRATE_COL and GRATE_COL in df.columns) else None
    idx_pool = []
    if "firstPSA" in df.columns:
        idx_pool += df["firstPSA"].nsmallest(num_curves).index.tolist()
        idx_pool += df["firstPSA"].nlargest(num_curves).index.tolist()
        idx_pool += df["firstPSA"].sample(num_curves, random_state=SEED).index.tolist()
    if grate_col is not None:
        idx_pool += df[grate_col].nsmallest(num_curves).index.tolist()
        idx_pool += df[grate_col].nlargest(num_curves).index.tolist()
        idx_pool += df[grate_col].sample(num_curves, random_state=SEED).index.tolist()
    if "age" in df.columns:
        idx_pool += df["age"].nsmallest(num_curves).index.tolist()
        idx_pool += df["age"].nlargest(num_curves).index.tolist()
        idx_pool += df["age"].sample(num_curves, random_state=SEED).index.tolist()

    seen, ordered = set(), []
    for i in idx_pool:
        if i not in seen:
            seen.add(i); ordered.append(i)
    if len(ordered) < target_curves:
        pool = [i for i in df.index if i not in seen]
        if pool:
            rng = np.random.RandomState(SEED)
            extra = rng.choice(pool, size=min(target_curves - len(ordered), len(pool)),
                               replace=False)
            ordered.extend(extra.tolist())
    selected = ordered[:target_curves]

    grid = model_time_grid(model, x)
    plt.figure(figsize=(8, 6))
    for count, index in enumerate(selected, 1):
        pos = int(df.index.get_loc(index))
        sdf = model.predict_surv_df(x[[pos]])
        surv = sdf.iloc[:, 0].to_numpy(float)
        ext_t = np.concatenate([[0], grid])
        ext_s = np.concatenate([[1.0], surv])

        parts = [f"Case {count}"]
        if "age" in df.columns:
            parts.append(f"age={float(df.loc[index, 'age']):.0f}")
        if "firstPSA" in df.columns:
            parts.append(f"PSA={float(df.loc[index, 'firstPSA']):.1f}")
        if grate_col is not None:
            parts.append(f"g={float(df.loc[index, grate_col]):.4f}")
        plt.step(ext_t, ext_s, where="post", alpha=0.8, linewidth=2,
                 label="; ".join(parts))

        T_obs = float(dur[pos]); delta = int(ev[pos])
        k = np.searchsorted(grid, T_obs, side="right") - 1
        S_obs = 1.0 if k < 0 else surv[k]
        color = plt.gca().lines[-1].get_color()
        if delta == 1:
            plt.scatter(T_obs, S_obs, marker="o", s=120, facecolors=color,
                        edgecolor="black", linewidth=2, zorder=5, alpha=0.9)
        else:
            plt.scatter(T_obs, S_obs, marker="+", s=120, color="black",
                        linewidth=2, zorder=5)

    plt.scatter([], [], marker="o", s=100, facecolors="white", edgecolor="black",
                linewidth=2, label="Event")
    plt.scatter([], [], marker="+", s=120, color="black", linewidth=2, label="Censored")
    plt.xlim(0, x_max_months); plt.ylim(0, 1.05)
    ax = plt.gca()
    ax.set_xticks(sorted(set([0] + list(range(tick_start, x_max_months + 1, tick_step)))))
    ax.grid(False); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.title(plot_title, fontsize=12, pad=20)
    plt.xlabel("Time (Months)", fontsize=12); plt.ylabel("Survival Probability", fontsize=12)
    plt.legend(loc="upper right", frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"survival_{label.lower()}_individual_curves.jpg"),
                pad_inches=0.02, bbox_inches="tight")
    plt.close()
    df.loc[selected].to_csv(
        os.path.join(outdir, f"survival_{label.lower()}_patients.csv"), index=True)


def patient_accuracy(model, x, dur, ev, outdir, label="DeepSurv",
                     horizons=HORIZONS, n_bins=5):
    """Per-horizon Brier + calibration (predicted vs KM-observed) tables."""
    y = to_surv(dur, ev)
    t = y["time"]; d = y["status"].astype(bool)
    rows, calib_rows = [], []
    for h in horizons:
        pred_surv = surv_prob_at(model, x, h)
        known_dead = d & (t <= h)
        known_alive = t > h
        evaluable = known_dead | known_alive
        actual_surv = known_alive[evaluable].astype(float)
        pred_eval = pred_surv[evaluable]
        brier_h = np.mean((pred_eval - actual_surv) ** 2) if evaluable.sum() else np.nan
        rows.append({"Model": label, "Horizon_mo": h,
                     "N_evaluable": int(evaluable.sum()),
                     "N_censored_before_h": int((~evaluable).sum()),
                     "Brier": brier_h,
                     "Mean_pred_surv": pred_eval.mean() if evaluable.sum() else np.nan,
                     "Observed_surv_rate": actual_surv.mean() if evaluable.sum() else np.nan})
        try:
            bins = pd.qcut(pred_surv, q=n_bins, duplicates="drop")
        except ValueError:
            continue
        for b in bins.categories:
            m = np.asarray(bins == b)
            if m.sum() < 10:
                continue
            t_obs, s_obs = kaplan_meier_estimator(d[m], t[m])
            obs = np.interp(h, t_obs, s_obs) if h <= t_obs.max() else np.nan
            calib_rows.append({"Model": label, "Horizon_mo": h,
                               "Pred_bin_mid": pred_surv[m].mean(),
                               "Observed_KM": obs, "N": int(m.sum())})
    acc_df = pd.DataFrame(rows)
    calib_df = pd.DataFrame(calib_rows)
    acc_df.to_csv(os.path.join(outdir, "patient_accuracy_by_horizon.csv"), index=False)
    calib_df.to_csv(os.path.join(outdir, "calibration_by_horizon.csv"), index=False)
    print("\nPatient accuracy by horizon:")
    print(acc_df.to_string(index=False))
    return acc_df, calib_df


def decision_curve(model, x, dur, ev, horizon, thresholds=np.arange(0.01, 0.80, 0.01)):
    y = to_surv(dur, ev)
    t = y["time"]; d = y["status"].astype(bool)
    risk = 1.0 - surv_prob_at(model, x, horizon)
    t_obs, s_obs = kaplan_meier_estimator(d, t)
    obs_event_rate = 1.0 - (np.interp(horizon, t_obs, s_obs)
                            if horizon <= t_obs.max() else s_obs[-1])
    nb_model, nb_all = [], []
    for pt in thresholds:
        flagged = risk >= pt
        frac = flagged.mean()
        if flagged.sum() >= 10:
            to_, so_ = kaplan_meier_estimator(d[flagged], t[flagged])
            ev_flag = 1.0 - (np.interp(horizon, to_, so_) if horizon <= to_.max() else so_[-1])
        else:
            ev_flag = np.nan
        tp_rate = frac * ev_flag
        fp_rate = frac * (1 - ev_flag)
        w = pt / (1 - pt)
        nb_model.append(tp_rate - fp_rate * w)
        nb_all.append(obs_event_rate - (1 - obs_event_rate) * w)
    return pd.DataFrame({"threshold": thresholds, "net_benefit_model": nb_model,
                         "net_benefit_treat_all": nb_all, "net_benefit_treat_none": 0.0})


def run_decision_curves(model, x, dur, ev, outdir, horizons=HORIZONS, label="DeepSurv"):
    for h in horizons:
        dca = decision_curve(model, x, dur, ev, h)
        fig, ax = plt.subplots(figsize=(4.21, 3.16))
        ax.plot(dca["threshold"], dca["net_benefit_model"], label=label, lw=2, color="C0")
        ax.plot(dca["threshold"], dca["net_benefit_treat_all"], "k--", lw=1, label="Treat all")
        ax.axhline(0, color="gray", lw=1, label="Treat none")
        ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
        ax.set_title(f"Decision curve - {h} months")
        ax.set_ylim(-0.05, None)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"decision_curve_{h}mo.jpg"), dpi=300,
                    bbox_inches="tight")
        plt.close()
        dca.to_csv(os.path.join(outdir, f"decision_curve_{h}mo.csv"), index=False)


def plot_km_overall(model, x, dur, ev, outdir, label="DeepSurv", color="C0", x_max=None):
    y = to_surv(dur, ev)
    d = y["status"].astype(bool); t = y["time"]
    if x_max is None:
        x_max = int(np.ceil(t.max() / 24.0) * 24)
    risk_times = np.arange(0, x_max + 1, 24)
    fig, ax = plt.subplots(figsize=(9, 5))
    time_all, surv_all, conf_all = kaplan_meier_estimator(d, t, conf_type="log-log")
    ax.step(time_all, surv_all, where="post", color=color, lw=2, label=label)
    ax.fill_between(time_all, conf_all[0], conf_all[1], step="post", alpha=0.2, color=color)
    for ct in t[~d]:
        s_at = surv_all[np.searchsorted(time_all, ct, side="right") - 1] if ct >= time_all[0] else 1.0
        ax.plot([ct, ct], [s_at - 0.02, s_at + 0.02], color=color, lw=1.2)
    med = None
    if surv_all.min() <= 0.5:
        med = time_all[np.searchsorted(-surv_all, -0.5)]
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.plot([med, med], [0, 0.5], color="gray", ls=":", lw=0.8)
        ax.text(med + 2, 0.52, f"median ~ {med:.0f} mo", fontsize=8)
    ax.set_xlim(0, x_max); ax.set_ylim(0, 1.02); ax.set_xticks(risk_times)
    ax.set_xlabel("Time (months since landmark)", labelpad=8)
    ax.set_ylabel("Survival probability")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(False)
    tbl_y = -0.28
    ax.text(0, tbl_y + 0.07, "Number at risk (number censored)",
            transform=ax.get_xaxis_transform(), fontsize=9)
    ax.text(-0.06 * x_max, tbl_y, "-", transform=ax.get_xaxis_transform(),
            fontsize=10, ha="right", va="center", color=color)
    for rt in risk_times:
        n_at_risk = int((t >= rt).sum())
        n_cens = int(((t <= rt) & (~d)).sum())
        ax.text(rt, tbl_y, f"{n_at_risk} ({n_cens})", transform=ax.get_xaxis_transform(),
                fontsize=7, ha="center", va="center", color="black")
    plt.subplots_adjust(bottom=0.34)
    plt.savefig(os.path.join(outdir, f"km_overall_{label.lower()}.jpg"), dpi=300,
                bbox_inches="tight")
    plt.close()
    print(f"{label}: n={len(t)}, events={int(d.sum())} ({100*d.mean():.1f}%); "
          f"follow-up {t.min():.0f}-{t.max():.0f} mo"
          + (f"; median ~ {med:.0f} mo" if med is not None else ""))


def plot_km_by_risk_tier(model, x, dur, ev, outdir, label="DeepSurv",
                         n_tiers=3, x_max=None):
    y = to_surv(dur, ev)
    d = y["status"].astype(bool); t = y["time"]
    if x_max is None:
        x_max = int(np.ceil(t.max() / 24.0) * 24)
    risk = model.predict(x).ravel()
    tiers = pd.qcut(risk, q=n_tiers, labels=["Low risk", "Medium risk", "High risk"],
                    duplicates="drop")
    tier_order = ["Low risk", "Medium risk", "High risk"]
    colors = {"Low risk": "#2ca02c", "Medium risk": "#ff7f0e", "High risk": "#d62728"}
    risk_times = np.arange(0, x_max + 1, 24)
    fig, ax = plt.subplots(figsize=(9, 5))
    at_risk_rows, medians = {}, {}
    for tier in tier_order:
        m = np.asarray(tiers == tier)
        if m.sum() < 10:
            continue
        tt_, ss_, cc_ = kaplan_meier_estimator(d[m], t[m], conf_type="log-log")
        ax.step(tt_, ss_, where="post", lw=2, color=colors[tier], label=tier)
        ax.fill_between(tt_, cc_[0], cc_[1], step="post", alpha=0.15, color=colors[tier])
        for ct in t[m][~d[m]]:
            s_at = ss_[np.searchsorted(tt_, ct, side="right") - 1] if ct >= tt_[0] else 1.0
            ax.plot([ct, ct], [s_at - 0.02, s_at + 0.02], color=colors[tier], lw=1.2)
        if ss_.min() <= 0.5:
            medians[tier] = tt_[np.searchsorted(-ss_, -0.5)]
        row = []
        for rt in risk_times:
            n_at_risk = int((t[m] >= rt).sum())
            n_cens = int(((t[m] <= rt) & (~d[m])).sum())
            row.append(f"{n_at_risk} ({n_cens})")
        at_risk_rows[tier] = row
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlim(0, x_max); ax.set_ylim(0, 1.02); ax.set_xticks(risk_times)
    ax.set_xlabel("Time (months since landmark)"); ax.set_ylabel("Survival probability")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    if compare_survival is not None:
        valid = pd.notna(tiers)
        tiers_arr = np.asarray(tiers)
        try:
            chisq, pval = compare_survival(y[np.asarray(valid)], tiers_arr[np.asarray(valid)])
            p_txt = "p < 0.0001" if pval < 1e-4 else f"p = {pval:.4f}"
            ax.text(0.62 * x_max, 0.30, f"Log-rank\n{p_txt}", fontsize=11)
        except Exception:
            p_txt = "n/a"
    else:
        p_txt = "n/a"
    tbl_y, row_step = -0.29, -0.075
    tiers_present = [tr for tr in tier_order if tr in at_risk_rows]
    ax.text(0, tbl_y + 0.07, "Number at risk (number censored)",
            transform=ax.get_xaxis_transform(), fontsize=9)
    for i, tier in enumerate(tiers_present):
        yline = tbl_y + i * row_step
        ax.text(-0.04 * x_max, yline, "-", transform=ax.get_xaxis_transform(),
                fontsize=10, ha="right", va="center", color=colors[tier])
        for j, rt in enumerate(risk_times):
            ax.text(rt, yline, at_risk_rows[tier][j], transform=ax.get_xaxis_transform(),
                    fontsize=7, ha="center", va="center", color="black")
    plt.subplots_adjust(bottom=0.4)
    plt.savefig(os.path.join(outdir, f"km_risktier_{label.lower()}.jpg"), dpi=300,
                bbox_inches="tight")
    plt.close()
    print(f"{label}: log-rank {p_txt}; medians (mo): "
          + ", ".join(f"{k}={v:.0f}" for k, v in medians.items()))


def run_rsf_analysis_suite(model, x_test, d_test, e_test, test_df, y_train_s, outdir):
    """All single-model analyses from the RSF notebook, run on the test set."""
    print("\n" + "=" * 64)
    print("RSF analysis suite (single-model analyses)")
    print("=" * 64)
    test_df = test_df.reset_index(drop=True)
    tp = median_event_time(d_test, e_test)

    # 1. Calibration (own median event time) + histogram
    run_calibration(model, x_test, d_test, e_test, outdir)

    # 1b. Calibration by race, if available
    if "race" in test_df.columns:
        race_groups = [g for g in ["Black", "White"] if (test_df["race"] == g).sum() >= 30]
        if race_groups:
            calibration_by_group(model, x_test, d_test, e_test, test_df["race"],
                                 race_groups, tp, "DeepSurv by race",
                                 "calib_race_deepsurv.jpg", outdir)

    # 2. Subgroup metrics: race, rurality, age
    if "race" in test_df.columns:
        subgroup_metrics(model, x_test, d_test, e_test, test_df, y_train_s,
                         "race", ["Black", "White"], "DeepSurv-race", outdir)
    if "rurality" in test_df.columns:
        subgroup_metrics(model, x_test, d_test, e_test, test_df, y_train_s,
                         "rurality", ["Rural", "Urban"], "DeepSurv-rurality", outdir)
    subgroup_metrics_by_age(model, x_test, d_test, e_test, test_df, y_train_s, outdir)

    # 3. Individual survival curves
    plot_individual_survival_curves(model, x_test, d_test, e_test, test_df, outdir)

    # 4. Patient accuracy by horizon + calibration by horizon
    patient_accuracy(model, x_test, d_test, e_test, outdir)

    # 5. Decision curve analysis
    run_decision_curves(model, x_test, d_test, e_test, outdir)

    # 6. Kaplan-Meier: overall + by risk tier (log-rank)
    plot_km_overall(model, x_test, d_test, e_test, outdir)
    plot_km_by_risk_tier(model, x_test, d_test, e_test, outdir)
    print("=" * 64)


# ===========================================================================
# in-memory model record + tuning + per-model driver
# ===========================================================================
class ModelRec:
    """A trained model plus everything the cross-model figures need, in memory."""

    def __init__(self, label, dataset, kind, landmark_months, grate_col, features,
                 model, scaler, x_test, d_test, e_test, test_df,
                 d_train, e_train, test_metrics=None):
        self.label = label
        self.dataset = dataset                  # "baseline" / "landmark3" / "landmark6"
        self.kind = kind                        # "full" or "ablation"
        self.landmark_months = landmark_months  # 0 / 3 / 6 (for the shifted overlay)
        self.grate_col = grate_col
        self.features = list(features)
        self.model = model
        self.scaler = scaler
        self.x_test = x_test
        self.d_test = d_test
        self.e_test = e_test
        self.test_df = test_df.reset_index(drop=True)
        self.d_train = np.asarray(d_train, dtype=float)
        self.e_train = np.asarray(e_train, dtype=float)
        self.y_train_s = to_surv(self.d_train, self.e_train)
        self.y_test_s = to_surv(d_test, e_test)
        self.risk_test = model.predict(x_test).ravel()
        self.train_min = float(self.d_train.min())
        self.train_max = float(self.d_train.max())
        self.test_metrics = test_metrics or {}
        # Point tAUC from the RSF-style evaluation (used in the overlay legend).
        self.auc_point = float(self.test_metrics.get("auc", {}).get("point", np.nan))

    def scale(self, df):
        return self.scaler.transform(df[self.features]).astype("float32")

    def predict_risk(self, df):
        return self.model.predict(self.scale(df)).ravel()

    def surv_at(self, df, t):
        return surv_matrix(self.model, self.scale(df), [float(t)]).ravel()


def tune_config(train_df, features, label, outdir):
    """Sub-train/val hyperparameter search; returns (best_cfg, best_epochs, gap).

    Mirrors the RSF tune_rsf: stratified 80/20 sub-train/val split, fit every
    GRID config on the sub-train (early-stop on sub-val loss), rank by sub-val
    Harrell C. Writes the search table + loss curve + overfit gap plot.
    """
    global FEATURES
    FEATURES = list(features)   # analysis/eval helpers read the module global

    keys = list(GRID)
    configs = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    print(f"\n{'='*60}\n>>> Tuning: {label}\n{'='*60}")

    set_seed(SEED)
    sub_tr, sub_va = train_test_split(
        train_df, test_size=VAL_FRAC, random_state=SEED, stratify=train_df[EVENT_COL])
    print(f"Sub-train: {len(sub_tr)}  |  Validation: {len(sub_va)}")
    print(f"Testing {len(configs)} configurations...\n")
    scaler = StandardScaler()
    x_tr, d_tr, e_tr = load_xy(sub_tr, scaler, fit=True)
    x_va, d_va, e_va = load_xy(sub_va, scaler, fit=False)
    y_tr, y_va = (d_tr, e_tr), (d_va, e_va)

    rows, logs = [], {}
    for i, cfg in enumerate(configs, 1):
        set_seed(SEED)
        _, train_c, val_c, best_epoch, log_df = fit_config(cfg, x_tr, y_tr, x_va, y_va)
        logs[i - 1] = log_df
        rows.append({**cfg, "best_epoch": best_epoch, "train_c": train_c,
                     "val_c": val_c, "gap": train_c - val_c})
        if i % max(1, len(configs) // 3) == 0:
            print(f"{i}/{len(configs)} done")

    res = pd.DataFrame(rows).sort_values("val_c", ascending=False).reset_index(drop=True)
    res.to_csv(os.path.join(outdir, "hparam_search.csv"), index=False)
    print(f"\nTop configurations ({label}):")
    print(res.head(10).to_string(index=False))
    best = res.iloc[0].to_dict()
    best_cfg = {k: best[k] for k in keys}
    best_i = configs.index(best_cfg)
    with open(os.path.join(outdir, "best_config.json"), "w") as f:
        json.dump({"config": best_cfg, "epochs": int(best["best_epoch"]),
                   "val_c": best["val_c"], "train_c": best["train_c"]}, f, indent=2)
    plot_loss_curve(logs[best_i], f"{label} best-config loss {best_cfg['layers']}",
                    os.path.join(outdir, "loss_curve_best.png"))
    plot_overfit_gap(res, os.path.join(outdir, "overfit_gap.png"))

    gap = best["train_c"] - best["val_c"]
    verdict = ("minimal gap." if gap < 0.02 else "mild gap." if gap < OVERFIT_WARN else
               "MODERATE gap -- consider more regularization." if gap < 0.10 else
               "SUBSTANTIAL gap -- likely overfitting.")
    print(f"\nBest parameters ({label}): {best_cfg}")
    print(f"Best validation C-index: {best['val_c']:.4f}")
    print(f"Corresponding training C-index: {best['train_c']:.4f}")
    print(f"Train-validation gap: {gap:+.4f} -> {verdict}")
    return best_cfg, int(best["best_epoch"]), gap, res


def train_and_analyze(train_df, test_df, features, grate_col, label, dataset,
                      landmark_months, outdir, n_boot, kind="full",
                      run_shap_flag=True, eval_train=False):
    """Tune -> refit on full train -> evaluate on test (RSF protocol) -> (for the
    full models) the single-model analysis suite. Returns a ModelRec.

    kind="ablation" (clinOnly / grateOnly): tune + evaluate only, no SHAP and no
    analysis suite.
    """
    global FEATURES, GRATE_COL, RUN_LABEL, LANDMARK
    FEATURES = list(features)
    GRATE_COL = grate_col
    RUN_LABEL = label
    LANDMARK = dataset
    os.makedirs(outdir, exist_ok=True)

    print("\n" + "#" * 72)
    print(f"# {label}  (data={dataset}, features={features})")
    print("#" * 72)

    best_cfg, best_epochs, gap, ranked = tune_config(train_df, features, label, outdir)
    FEATURES = list(features)   # tune_config mutated it; ensure it's the eff. set

    # Refit on full train. Tuning used early stopping; the refit runs a fixed
    # number of epochs, so a high-lr config can occasionally diverge here. If it
    # does, fall back to the next-best config from the tuning table.
    scaler = StandardScaler()
    x_full, d_full, e_full = load_xy(train_df, scaler, fit=True)
    x_test, d_test, e_test = load_xy(test_df, scaler, fit=False)
    for split_name, xx in [("train", x_full), ("test", x_test)]:
        bad_in = ~np.isfinite(xx).all(axis=1)
        if bad_in.any():
            cols = [c for c, b in zip(FEATURES, ~np.isfinite(xx[bad_in]).all(axis=0)) if b]
            raise RuntimeError(
                f"[{label}] {int(bad_in.sum())} {split_name} rows have non-finite scaled "
                f"features in {cols}; first offending row index: {int(np.where(bad_in)[0][0])}")

    keys = list(GRID)
    model = log_df = used_cfg = used_epochs = None
    for rank in range(len(ranked)):
        row = ranked.iloc[rank]
        cfg = {k: row[k] for k in keys}
        epochs = int(row["best_epoch"])
        set_seed(SEED)
        net = make_net(x_full.shape[1], cfg["layers"], cfg["dropout"])
        cand = CoxPH(net, tt.optim.Adam(lr=cfg["lr"], weight_decay=cfg["weight_decay"]))
        log = cand.fit(x_full, (d_full, e_full), batch_size=BATCH_SIZE,
                       epochs=epochs, verbose=False)
        ldf = log.to_pandas()
        finite = (np.isfinite(ldf["train_loss"].to_numpy()).all()
                  and np.isfinite(cand.predict(x_full)).all()
                  and np.isfinite(cand.predict(x_test)).all())
        if finite:
            model, log_df, used_cfg, used_epochs = cand, ldf, cfg, epochs
            if rank > 0:
                print(f"[{label}] best config {best_cfg} diverged on the full-train refit "
                      f"(NaN loss/predictions); using rank-{rank + 1} config {cfg} "
                      f"(val_C={row['val_c']:.4f}) instead.")
            break
        print(f"[{label}] refit with rank-{rank + 1} config {cfg} ({epochs} epochs) "
              f"diverged; trying next.")
        if rank >= 4:
            break
    if model is None:
        raise RuntimeError(f"[{label}] the top-5 tuned configs all diverged on the "
                           f"full-train refit. Drop 0.01 from GRID['lr'] and rerun.")
    with open(os.path.join(outdir, "config_used_for_refit.json"), "w") as f:
        json.dump({"config": used_cfg, "epochs": used_epochs,
                   "fell_back_from_best": used_cfg != best_cfg}, f, indent=2)
    best_cfg, best_epochs = used_cfg, used_epochs

    model.compute_baseline_hazards()
    print(f"\nBest {label} model retrained on full training set.")
    plot_loss_curve(log_df, f"{label} final (full train)",
                    os.path.join(outdir, "loss_curve_final.png"))

    y_train_s = to_surv(d_full, e_full)
    y_test_s = to_surv(d_test, e_test)

    # RSF cell 15: AUC-window diagnostics before evaluating.
    auc_window_diagnostics(y_train_s, y_test_s, label).to_csv(
        os.path.join(outdir, "auc_window_diagnostics.csv"), index=False)

    # RSF cell 23: evaluation on the TEST set.
    print()
    split_results, splits = {}, []
    if eval_train:
        split_results["train (apparent)"] = evaluate_deepsurv(
            model, x_full, d_full, e_full, y_train_s, f"{label} train", n_boot)
        splits.append("train (apparent)")
        print()
    split_results["test"] = evaluate_deepsurv(
        model, x_test, d_test, e_test, y_train_s, label, n_boot)
    splits.append("test")
    print()
    metrics_table(split_results, splits,
                  "  (full-sample point [percentile 95% bootstrap CI]; Uno/IBS/tAUC "
                  "with tau = train max - 1e-3, as in the RSF notebook)",
                  os.path.join(outdir, "metrics.csv"))
    pd.DataFrame({
        "harrell": split_results["test"]["harrell"]["all_values"],
        "uno": split_results["test"]["uno"]["all_values"],
    }).to_csv(os.path.join(outdir, "bootstrap_cindex_test.csv"), index=False)
    pd.DataFrame({"ibs": split_results["test"]["ibs"]["all_values"]}).to_csv(
        os.path.join(outdir, "bootstrap_ibs_test.csv"), index=False)
    pd.DataFrame({"auc": split_results["test"]["auc"]["all_values"]}).to_csv(
        os.path.join(outdir, "bootstrap_auc_test.csv"), index=False)

    grid, curve, n_dropped = auc_curve_on_grid(model, x_test, y_test_s, y_train_s)
    pd.DataFrame({"time": grid, "auc": curve}).to_csv(
        os.path.join(outdir, "auc_curve.csv"), index=False)
    if n_dropped:
        print(f"[{label}] tAUC curve: dropped {n_dropped} test patients beyond the "
              f"train horizon ({y_train_s['time'].max():.1f} mo)")

    if kind == "full":
        if run_shap_flag:
            print(f"[{label}] SHAP on the test set...")
            try:
                run_shap(model, x_full, x_test, test_df, outdir)
            except Exception as e:  # noqa: BLE001
                print(f"[{label}] SHAP skipped: {e}")
        run_rsf_analysis_suite(model, x_test, d_test, e_test, test_df, y_train_s, outdir)

    return ModelRec(label, dataset, kind, landmark_months, grate_col, features, model,
                    scaler, x_test, d_test, e_test, test_df, d_full, e_full,
                    test_metrics=split_results["test"])


# ===========================================================================
# CROSS-MODEL tables + figures (RSF cells 43/44/49/61 + ablations), all in memory
# ===========================================================================
def _rec(recs, label):
    return next((r for r in recs if r.label == label), None)


def cross_metrics_summary(recs, outdir):
    """RSF-style metric tables: one row per model, point (lo-hi)."""
    def fmt(m):
        return f"{m['point']:.3f} ({m['lower']:.3f}-{m['upper']:.3f})"

    rows_num, rows_txt = [], []
    for r in recs:
        m = r.test_metrics
        if not m:
            continue
        rows_txt.append({"Model": r.label,
                         "Harrell C": fmt(m["harrell"]), "Uno C": fmt(m["uno"]),
                         "IBS": fmt(m["ibs"]), "tAUC": fmt(m["auc"])})
        row = {"model": r.label, "data": r.dataset, "kind": r.kind,
               "n_test": len(r.y_test_s), "cens_pct": 100 * m["cens_perct"],
               "tau": m["uno"].get("tau", np.nan)}
        for k in METRIC_KEYS:
            row[f"{METRIC_LABELS[k]} point"] = m[k]["point"]
            row[f"{METRIC_LABELS[k]} lo"] = m[k]["lower"]
            row[f"{METRIC_LABELS[k]} hi"] = m[k]["upper"]
        rows_num.append(row)
    txt = pd.DataFrame(rows_txt).set_index("Model")
    pd.DataFrame(rows_num).to_csv(os.path.join(outdir, "metrics_all_models.csv"), index=False)
    kinds = {r.label: r.kind for r in recs}
    full = txt[[kinds[m] == "full" for m in txt.index]]
    full.to_csv(os.path.join(outdir, "table1_metrics.csv"))
    print("\nTable 1 (test set, point (95% CI)):")
    print(full.to_string())
    for ds, labels in ABLATION_SETS.items():
        have = [l for l in labels if l in txt.index]
        if len(have) < 2:
            continue
        sub = txt.loc[have]
        sub.to_csv(os.path.join(outdir, f"ablation_{ds}.csv"))
        print(f"\nAblation on the {ds} cohort (same train/test rows):")
        print(sub.to_string())


def _own_grid_auc(r):
    """RSF cells 43/44: model's own 5-81 pct grid, test patients at/after train
    max dropped (IPCW undefined there)."""
    train_max = r.train_max
    in_support = r.y_test_s["time"] < train_max
    lo_m = np.percentile(r.y_test_s["time"], GRID_LO)
    hi_m = min(np.percentile(r.y_test_s["time"], GRID_HI), train_max)
    times_m = np.linspace(lo_m, hi_m, N_GRID)
    times_m = times_m[times_m < train_max]
    auc, _ = cumulative_dynamic_auc(r.y_train_s, r.y_test_s[in_support],
                                    r.risk_test[in_support], times_m)
    return times_m, auc, int((~in_support).sum())


OVERLAY_STYLE = {"G0Surv": ("C3", "d"), "G3Surv": ("C2", "^"), "G6Surv": ("C1", "s")}


def cross_deployment_overlay(recs, outdir):
    """RSF cell 43 (months since each model's landmark) and cell 44 (shifted to
    calendar months since treatment initiation)."""
    included = [r for r in (_rec(recs, l) for l in ["G0Surv", "G3Surv", "G6Surv"]) if r]
    if len(included) < 2:
        print("deployment overlay: <2 models; skipping."); return

    for shifted, fname, xlabel, legend_loc in [
            (False, "combined_tdependent_auc_deployment.jpg",
             "Months since model landmark", "upper right"),
            (True, "tdependent_auc_from_prediction_timepoint.jpg",
             "Months since treatment initiation", "lower left")]:
        fig, ax = plt.subplots(figsize=(4.21, 3.16))
        for r in included:
            try:
                times_m, auc, n_dropped = _own_grid_auc(r)
            except Exception:  # noqa: BLE001
                print(f"  {r.label}: tAUC curve failed; skipped"); continue
            color, marker = OVERLAY_STYLE.get(r.label, ("C0", "o"))
            legend_label = (f"{r.label} (tAUC={r.auc_point:.3f})" if r.label != "G0Surv"
                            else f"G0Surv - baseline (tAUC={r.auc_point:.3f})")
            off = r.landmark_months if shifted else 0
            ax.plot(times_m + off, auc, marker=marker, color=color, label=legend_label)
            if shifted:
                ax.axvline(r.landmark_months, color=color, lw=0.8, ls=":", alpha=0.6)
                print(f"{r.label}: own grid {times_m[0]:.1f}-{times_m[-1]:.1f} mo "
                      f"-> calendar {times_m[0]+off:.1f}-{times_m[-1]+off:.1f} mo"
                      + (f" | dropped {n_dropped} test patients beyond train horizon "
                         f"({r.train_max:.1f} mo)" if n_dropped else ""))
            else:
                print(f"{r.label}: grid {times_m[0]:.1f}-{times_m[-1]:.1f} mo"
                      + (f" | dropped {n_dropped} test patients beyond train horizon "
                         f"({r.train_max:.1f} mo)" if n_dropped else ""))
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Time-dependent AUC", fontsize=10)
        ax.set_ylim(0.5, 0.9)
        ax.set_title(PLOT_TITLE, fontsize=10, pad=10)
        ax.grid(False); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, loc=legend_loc, frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, fname), dpi=300, bbox_inches="tight",
                    pad_inches=0.02)
        plt.close()
        print(f"saved {fname}")


ABLATION_STYLE = {"Surv": ("C0", "o"), "clinOnly": ("C3", "d"), "grateOnly": ("C2", "^")}


def cross_matched_ablation(recs, outdir):
    """Per landmark: full vs clinOnly vs grateOnly tAUC(t) on the SAME test set and
    the same time grid (the full model's own 5-81 pct grid), so the curves are
    directly comparable. Also writes the curves to CSV."""
    for ds, labels in ABLATION_SETS.items():
        models = [r for r in (_rec(recs, l) for l in labels) if r]
        if len(models) < 2:
            continue
        ref = models[0]
        train_max = ref.train_max
        in_support = ref.y_test_s["time"] < train_max
        lo_m = np.percentile(ref.y_test_s["time"], GRID_LO)
        hi_m = min(np.percentile(ref.y_test_s["time"], GRID_HI), train_max)
        times = np.linspace(lo_m, hi_m, N_GRID)
        times = times[times < train_max]
        L = ref.landmark_months
        fig, ax = plt.subplots(figsize=(4.21, 3.16))
        curves = {"time": times}
        for r in models:
            same = (len(r.y_test_s) == len(ref.y_test_s)
                    and np.allclose(r.y_test_s["time"], ref.y_test_s["time"]))
            if not same:
                print(f"  matched ablation [{ds}]: {r.label} test set differs from "
                      f"{ref.label}; skipped"); continue
            try:
                auc, mauc = cumulative_dynamic_auc(r.y_train_s, r.y_test_s[in_support],
                                                   r.risk_test[in_support], times)
            except Exception:  # noqa: BLE001
                print(f"  matched ablation [{ds}]: {r.label} tAUC failed; skipped"); continue
            suffix = r.label.split("-")[-1] if "-" in r.label else "Surv"
            color, marker = ABLATION_STYLE.get(suffix, ("C1", "s"))
            ax.plot(times, auc, marker=marker, color=color,
                    label=f"{r.label} (tAUC={r.auc_point:.3f})")
            curves[r.label] = auc
        ax.set_xlabel(f"Months since {L}-month landmark", fontsize=10)
        ax.set_ylabel("Time-dependent AUC", fontsize=10)
        ax.set_ylim(0.5, 0.9)
        ax.set_title(f"{PLOT_TITLE} - {L}-month cohort", fontsize=10, pad=10)
        ax.grid(False); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, loc="upper right", frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"matched_tauc_{L}mo_ablation.jpg"), dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
        plt.close()
        pd.DataFrame(curves).to_csv(os.path.join(outdir, f"matched_tauc_{L}mo_ablation.csv"),
                                    index=False)
        print(f"saved matched_tauc_{L}mo_ablation.{{jpg,csv}}")


def cross_rank_agreement(recs, outdir, id_col="name"):
    """RSF cell 61: Spearman/Kendall agreement of G0Surv, G3Surv, G6Surv risk
    ranks on the patients common to all three test sets; each model scores its
    OWN test frame (so each sees its own g-rate column)."""
    models = [r for r in (_rec(recs, l) for l in ["G0Surv", "G3Surv", "G6Surv"]) if r]
    if len(models) < 2:
        print("rank agreement: <2 models; skipping."); return
    if any(id_col not in r.test_df.columns for r in models):
        print(f"rank agreement: '{id_col}' column missing; skipping."); return

    frames = {}
    for r in models:
        df = r.test_df.copy()
        df = df[~df[id_col].duplicated(keep="first")]
        df = df.dropna(subset=r.features)
        frames[r.label] = df
    common_ids = set.intersection(*[set(df[id_col]) for df in frames.values()])
    print(f"Common patients across {len(models)} models: {len(common_ids)}")
    if len(common_ids) < 10:
        print("rank agreement: too few common patients; skipping."); return

    scored = {}
    for r in models:
        df = (frames[r.label][frames[r.label][id_col].isin(common_ids)]
              .sort_values(id_col).reset_index(drop=True))
        scored[r.label] = pd.Series(r.predict_risk(df), index=df[id_col].values, name=r.label)
    aligned = pd.concat(scored.values(), axis=1).dropna()
    print(f"Patients scored by all models: {len(aligned)}")

    def ci(x, y, n_boot=1000, seed=SEED):
        rng = np.random.default_rng(seed)
        xv, yv = np.asarray(x), np.asarray(y); n = len(xv)
        sp0 = spearmanr(xv, yv).statistic; kt0 = kendalltau(xv, yv).statistic
        spb, ktb = [], []
        for _ in range(n_boot):
            b = rng.integers(0, n, n)
            spb.append(spearmanr(xv[b], yv[b]).statistic)
            ktb.append(kendalltau(xv[b], yv[b]).statistic)
        return (sp0, np.percentile(spb, 2.5), np.percentile(spb, 97.5),
                kt0, np.percentile(ktb, 2.5), np.percentile(ktb, 97.5))

    cols = list(aligned.columns)
    pairs = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
    rows = []
    for a, b in pairs:
        sp, spl, spu, kt, ktl, ktu = ci(aligned[a].values, aligned[b].values)
        rows.append({"pair": f"{a}-{b}", "n": len(aligned),
                     "spearman": sp, "spearman_lo": spl, "spearman_hi": spu,
                     "kendall": kt, "kendall_lo": ktl, "kendall_hi": ktu})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(outdir, "rank_agreement_common_landmark_patients.csv"), index=False)
    print("rank agreement:\n" + res.to_string(index=False))
    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, pairs):
        ax.scatter(aligned[a].rank(), aligned[b].rank(), s=8, alpha=0.35, color="C0")
        ax.plot([0, len(aligned)], [0, len(aligned)], "k--", lw=1)
        sp = res.loc[res["pair"] == f"{a}-{b}", "spearman"].iloc[0]
        ax.set_title(f"{a} vs {b} (rho={sp:.3f})", fontsize=10)
        ax.set_xlabel(f"{a} rank", fontsize=9); ax.set_ylabel(f"{b} rank", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "rank_agreement_common_landmark_patients.jpg"),
                dpi=300, bbox_inches="tight")
    plt.close()
    print("saved rank_agreement_common_landmark_patients.{csv,jpg}")


def cross_tier_migration(recs, outdir, id_col="name"):
    """RSF cell 49 (risk_tier_table): Version A on the 3-month frame (3mo vs 6mo),
    Version B on the baseline frame (3mo, 6mo, baseline; anchor baseline -> 3mo).
    As in RSF, the anchor frame must carry every g-rate column the tiered models
    use (the landmark frames do, since each patient's 3mo/6mo g is fixed)."""
    by = {"baseline": _rec(recs, "G0Surv"), "3mo": _rec(recs, "G3Surv"),
          "6mo": _rec(recs, "G6Surv")}

    def version(anchor_key, tier_keys, anchor_pair, out_csv, title):
        if any(by.get(k) is None for k in [anchor_key] + tier_keys):
            print(f"tier migration [{title}]: missing models; skipping."); return
        anchor = by[anchor_key]
        if id_col not in anchor.test_df.columns:
            print(f"tier migration [{title}]: '{id_col}' missing; skipping."); return
        need = sorted({c for k in tier_keys for c in by[k].features})
        missing = [c for c in need if c not in anchor.test_df.columns]
        if missing:
            print(f"tier migration [{title}]: anchor frame lacks {missing}; skipping."); return
        common = anchor.test_df.copy()
        common = common[~common[id_col].duplicated(keep="first")]
        common = common.dropna(subset=need).reset_index(drop=True)
        if len(common) == 0:
            print(f"tier migration [{title}]: empty common frame; skipping."); return

        df = pd.DataFrame({"PatientID": common[id_col].values,
                           "Age": common["age"].values if "age" in common else np.nan,
                           "firstPSA": common["firstPSA"].values if "firstPSA" in common else np.nan,
                           "ObservedTime": common[DURATION_COL].values,
                           "EventStatus": np.where(common[EVENT_COL].astype(bool), "Event", "Censored")})
        for k in tier_keys:
            risk = by[k].predict_risk(common)
            df[f"RiskScore_{k}"] = risk
            df[f"RiskGroup_{k}"] = pd.qcut(risk, q=3, labels=["Low", "Medium", "High"],
                                           duplicates="drop")
        early, late = anchor_pair
        df["TierChange"] = np.where(
            df[f"RiskGroup_{early}"].astype(str) == df[f"RiskGroup_{late}"].astype(str),
            "Stable", "Migrated")
        df.to_csv(os.path.join(outdir, out_csv), index=False)
        print("=" * 60 + f"\n{title}\n" + "=" * 60 + f"\nPatients: {len(df)}")
        print(f"\n{early} -> {late} tier stability:")
        print(df["TierChange"].value_counts().to_string())
        print(f"\nCross-tab ({early} tier vs {late} tier):")
        print(pd.crosstab(df[f"RiskGroup_{early}"], df[f"RiskGroup_{late}"]).to_string())
        print(f"\n{100 * (df['TierChange'] == 'Stable').mean():.1f}% of patients kept the same tier.\n")

    version("3mo", ["3mo", "6mo"], ("3mo", "6mo"),
            "risk_stratification_early_3mo_6mo.csv",
            "VERSION A - Early prediction: 3mo vs 6mo tier stability")
    version("baseline", ["3mo", "6mo", "baseline"], ("baseline", "3mo"),
            "risk_stratification_trajectory_3way.csv",
            "VERSION B - Baseline trajectory: 3mo vs baseline tier stability")


def run_cross_model(recs, outdir):
    os.makedirs(outdir, exist_ok=True)
    print("\n" + "=" * 72 + "\nCROSS-MODEL TABLES + FIGURES\n" + "=" * 72)
    cross_metrics_summary(recs, outdir)
    cross_matched_ablation(recs, outdir)
    cross_deployment_overlay(recs, outdir)
    cross_rank_agreement(recs, outdir)
    cross_tier_migration(recs, outdir)
    print("cross-model outputs ->", outdir)


# ===========================================================================
# CONFIG  --  edit these paths, then `python deepsurv_landmarks.py`
# ===========================================================================
# The three train/test splits from the RSF notebook (train_df_baseline /
# train_df_landmark3 / train_df_landmark6 and their test counterparts).
# Folder pattern: one folder per line, holding train_<split>.csv / test_<split>.csv
# for split in baseline / landmark3 / landmark6. Override with --data-dir.
DATA_ROOT = "./data"


def default_data_dir(line=LINE, root=DATA_ROOT):
    return os.path.join(root, f"split_line{line}")


def data_paths(line=LINE, data_dir=None):
    """{split: {"train": path, "test": path}} for the given treatment line."""
    data_dir = data_dir or default_data_dir(line)
    return {ds: {"train": os.path.join(data_dir, f"train_{ds}.csv"),
                 "test": os.path.join(data_dir, f"test_{ds}.csv")}
            for ds in ["baseline", "landmark3", "landmark6"]}


DATA = data_paths()

# The three RSF models plus the per-landmark ablations.
#   kind="full"     -> tune, evaluate, SHAP, full analysis suite
#   kind="ablation" -> tune + evaluate only
MODELS = [
    {"label": "G0Surv",       "data": "baseline",  "landmark_months": 0, "grate_col": None,
     "features": list(BASE_FEATURES),                   "kind": "full"},
    {"label": "G3Surv",       "data": "landmark3", "landmark_months": 3, "grate_col": "fixedloggmo3",
     "features": list(BASE_FEATURES) + ["fixedloggmo3"], "kind": "full"},
    {"label": "G6Surv",       "data": "landmark6", "landmark_months": 6, "grate_col": "fixedloggmo6",
     "features": list(BASE_FEATURES) + ["fixedloggmo6"], "kind": "full"},
    # clinical-only: the 9 baseline features refit on the landmark cohort
    {"label": "G3-clinOnly",  "data": "landmark3", "landmark_months": 3, "grate_col": None,
     "features": list(BASE_FEATURES),                   "kind": "ablation"},
    {"label": "G6-clinOnly",  "data": "landmark6", "landmark_months": 6, "grate_col": None,
     "features": list(BASE_FEATURES),                   "kind": "ablation"},
    # g-rate-only: the landmark's own g-rate as the single feature
    {"label": "G3-grateOnly", "data": "landmark3", "landmark_months": 3, "grate_col": "fixedloggmo3",
     "features": ["fixedloggmo3"],                       "kind": "ablation"},
    {"label": "G6-grateOnly", "data": "landmark6", "landmark_months": 6, "grate_col": "fixedloggmo6",
     "features": ["fixedloggmo6"],                       "kind": "ablation"},
]

# Per landmark: (full model, clinical-only, g-rate-only) for the matched comparisons.
ABLATION_SETS = {
    "landmark3": ["G3Surv", "G3-clinOnly", "G3-grateOnly"],
    "landmark6": ["G6Surv", "G6-clinOnly", "G6-grateOnly"],
}


def main():
    global LINE, PLOT_TITLE, DATA, FEATURES
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--line", type=int, default=LINE,
                    help="Treatment line: sets the figure title and the default CSV "
                         "names train<line>_<split>.csv / test<line>_<split>.csv.")
    ap.add_argument("--data-dir", default=None,
                    help="Folder holding train_<split>.csv / test_<split>.csv "
                         "(default ./data/split_line<line>).")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--models", nargs="+", default=[m["label"] for m in MODELS],
                    help="Subset of model labels to run (default: all seven).")
    ap.add_argument("--no-shap", action="store_true", help="Skip SHAP (faster).")
    ap.add_argument("--eval-train", action="store_true",
                    help="Also report apparent (train-set) metrics. The RSF notebook "
                         "evaluates on test only, so this is off by default.")
    args = ap.parse_args()

    LINE = args.line
    PLOT_TITLE = f"{_ORDINAL.get(LINE, str(LINE) + 'th')} treatment line"
    DATA = data_paths(LINE, args.data_dir)
    print(f"Treatment line {LINE}: title '{PLOT_TITLE}'; "
          f"data from {args.data_dir or default_data_dir(LINE)}")
    for ds, paths in DATA.items():
        for k, pth in paths.items():
            if not os.path.exists(pth):
                raise FileNotFoundError(f"{ds} {k} file not found: {pth}")

    os.makedirs(args.outdir, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))

    frames = {}  # dataset -> (train_df, test_df), loaded once
    recs = []
    for spec in MODELS:
        if spec["label"] not in args.models:
            continue
        ds = spec["data"]
        if ds not in frames:
            frames[ds] = (pd.read_csv(DATA[ds]["train"]), pd.read_csv(DATA[ds]["test"]))
        train_df, test_df = frames[ds]

        # validate against this model's feature set
        FEATURES = list(spec["features"])
        validate_columns(train_df, f"{spec['label']} train")
        validate_columns(test_df, f"{spec['label']} test")

        rec = train_and_analyze(
            train_df, test_df, spec["features"], spec["grate_col"], spec["label"],
            ds, spec["landmark_months"], os.path.join(args.outdir, spec["label"]),
            args.n_boot, kind=spec["kind"], run_shap_flag=not args.no_shap,
            eval_train=args.eval_train)
        recs.append(rec)

    run_cross_model(recs, os.path.join(args.outdir, "combined"))
    print("\nAll done. Per-model outputs + combined/ under", args.outdir)


if __name__ == "__main__":
    main()