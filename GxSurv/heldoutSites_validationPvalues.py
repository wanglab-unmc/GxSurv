# ============================================================
# GENERALIZABILITY TEST
# External test vs Internal test
#
# Δ = External - Internal
#
# Uses SAVED RSF models -- NO RETRAINING
#
# Produces:
#   Internal estimate + 95% bootstrap CI
#   External estimate + 95% bootstrap CI
#   Δ External - Internal
#   95% bootstrap CI for Δ
#   bootstrap p-value
#
# IMPORTANT:
# Internal and external cohorts contain different patients,
# so they are resampled INDEPENDENTLY.
#
# IBS and tAUC:
# Internal and external cohorts are evaluated using the
# SAME common evaluation grids for each line/model comparison.
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd

from sksurv.util import Surv
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
    cumulative_dynamic_auc,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

OUT_ROOT = "./site_generalization/per_line"

LINES = [1, 2, 3, 4]

MODELS = [
    "G0Surv",
    "G3Surv",
    "G6Surv",
]

N_BOOT = 1000
SEED = 0

METRICS = [
    "Harrell_C",
    "Uno_C",
    "IBS",
    "tAUC",
]


# ============================================================
# Helpers
# ============================================================

def truncate_at(y, tau):
    """
    Administratively censor survival outcome at tau.
    """

    t = np.minimum(
        y["time"],
        tau,
    )

    e = (
        y["status"].astype(bool)
        & (y["time"] <= tau)
    )

    return Surv.from_arrays(
        e,
        t,
        name_event="status",
        name_time="time",
    )


# ============================================================
# Survival probability matrix
# ============================================================

def surv_matrix(
    model,
    X,
    times,
):
    """
    Predicted survival probabilities at specified times.
    """

    S = model.predict_survival_function(
        X,
        return_array=True,
    )

    idx = np.searchsorted(
        model.unique_times_,
        times,
        side="right",
    ) - 1

    out = np.ones(
        (
            len(X),
            len(times),
        )
    )

    valid = idx >= 0

    out[:, valid] = S[
        :,
        idx[valid],
    ]

    return out


# ============================================================
# Create SAME grids for internal and external
# ============================================================

def make_common_grids(
    y_train,
    y_int,
    y_ext,
    model,
):
    """
    Create COMMON evaluation grids for internal and external
    cohorts so that Δ compares the same time range.

    tAUC:
        5th-81st percentile of the pooled internal/external
        follow-up distribution.

    IBS:
        50 points over the common supported follow-up range.
    """

    # --------------------------------------------------------
    # Training support
    # --------------------------------------------------------

    tau = (
        y_train["time"].max()
        - 1e-3
    )

    # --------------------------------------------------------
    # Model support
    # --------------------------------------------------------

    model_max = (
        model.unique_times_[-1]
        - 1e-3
    )

    upper_support = min(
        tau,
        model_max,
    )

    # --------------------------------------------------------
    # Pooled internal/external follow-up distribution
    # --------------------------------------------------------

    pooled_times = np.concatenate(
        [
            y_int["time"],
            y_ext["time"],
        ]
    )

    # ========================================================
    # tAUC shared grid
    # ========================================================

    auc_lo = np.percentile(
        pooled_times,
        5,
    )

    auc_hi = min(
        np.percentile(
            pooled_times,
            81,
        ),
        upper_support,
    )

    if auc_hi <= auc_lo:
        raise ValueError(
            f"Invalid common tAUC window: "
            f"{auc_lo:.3f}-{auc_hi:.3f}"
        )

    auc_grid = np.linspace(
        auc_lo,
        auc_hi,
        15,
    )

    auc_grid = auc_grid[
        auc_grid < upper_support
    ]

    # ========================================================
    # IBS shared grid
    # ========================================================

    # Use overlap in internal/external follow-up support

    ibs_lo = max(
        y_int["time"].min(),
        y_ext["time"].min(),
    )

    ibs_hi = min(
        y_int["time"].max(),
        y_ext["time"].max(),
        upper_support,
    )

    if ibs_hi <= ibs_lo:
        raise ValueError(
            f"Invalid common IBS window: "
            f"{ibs_lo:.3f}-{ibs_hi:.3f}"
        )

    ibs_grid = np.linspace(
        ibs_lo,
        ibs_hi,
        50,
    )

    ibs_grid = ibs_grid[
        ibs_grid < upper_support
    ]

    return (
        auc_grid,
        ibs_grid,
        tau,
    )


# ============================================================
# Calculate survival metrics
# ============================================================

def calculate_metrics(
    y_train,
    y_test,
    risk,
    survival_matrix,
    auc_grid,
    ibs_grid,
):
    """
    Calculate all four survival metrics.

    The supplied auc_grid and ibs_grid originate from the
    common internal/external evaluation grids.

    During bootstrap resampling, the grid is restricted only
    when needed to remain inside that resampled cohort's
    observed follow-up support.
    """

    # ========================================================
    # Harrell C
    # ========================================================

    harrell = concordance_index_censored(
        y_test["status"],
        y_test["time"],
        risk,
    )[0]

    # ========================================================
    # Uno C
    # ========================================================

    tau = (
        y_train["time"].max()
        - 1e-3
    )

    uno = concordance_index_ipcw(
        y_train,
        y_test,
        risk,
        tau=tau,
    )[0]

    # ========================================================
    # Restrict common grids to this sample's observed support
    #
    # This is particularly important in bootstrap resamples,
    # where an extreme follow-up time may not be selected.
    # ========================================================

    min_time = y_test["time"].min()
    max_time = y_test["time"].max()

    auc_mask = (
        (auc_grid > min_time)
        &
        (auc_grid < max_time)
    )

    ibs_mask = (
        (ibs_grid >= min_time)
        &
        (ibs_grid < max_time)
    )

    if auc_mask.sum() < 2:
        raise ValueError(
            "Too few valid tAUC grid points"
        )

    if ibs_mask.sum() < 2:
        raise ValueError(
            "Too few valid IBS grid points"
        )

    # ========================================================
    # IBS
    # ========================================================

    ibs = integrated_brier_score(
        y_train,
        y_test,
        survival_matrix[:, ibs_mask],
        ibs_grid[ibs_mask],
    )

    # ========================================================
    # Mean time-dependent AUC
    # ========================================================

    _, mean_auc = cumulative_dynamic_auc(
        y_train,
        y_test,
        risk,
        auc_grid[auc_mask],
    )

    if not np.isfinite(mean_auc):
        raise ValueError(
            "tAUC undefined"
        )

    return {
        "Harrell_C": harrell,
        "Uno_C": uno,
        "IBS": ibs,
        "tAUC": mean_auc,
    }


# ============================================================
# Bootstrap generalization
# ============================================================

def bootstrap_generalization(
    model,
    features,
    y_train,
    int_df,
    ext_df,
    n_boot=1000,
    seed=0,
):
    """
    Independent bootstrap comparison.

    Δ = External - Internal

    Internal and external patients are resampled independently.

    Returns for every metric:
        Internal point estimate
        Internal 95% CI

        External point estimate
        External 95% CI

        Delta = External - Internal
        Delta 95% CI
        Bootstrap p-value
    """

    rng = np.random.default_rng(
        seed
    )

    # ========================================================
    # Survival outcomes
    # ========================================================

    y_int = Surv.from_dataframe(
        "status",
        "time",
        int_df,
    )

    y_ext = Surv.from_dataframe(
        "status",
        "time",
        ext_df,
    )

    # --------------------------------------------------------
    # Administrative censoring at training support
    # --------------------------------------------------------

    tau = (
        y_train["time"].max()
        - 1e-3
    )

    y_int = truncate_at(
        y_int,
        tau,
    )

    y_ext = truncate_at(
        y_ext,
        tau,
    )

    # --------------------------------------------------------
    # Predictor matrices
    # --------------------------------------------------------

    X_int = int_df[
        features
    ]

    X_ext = ext_df[
        features
    ]

    # ========================================================
    # SAME time grids for internal and external
    # ========================================================

    (
        auc_grid,
        ibs_grid,
        _
    ) = make_common_grids(
        y_train,
        y_int,
        y_ext,
        model,
    )

    print(
        f"\n"
        f"  Shared tAUC grid: "
        f"{auc_grid[0]:.1f}-"
        f"{auc_grid[-1]:.1f} months "
        f"({len(auc_grid)} points)"
    )

    print(
        f"  Shared IBS grid:  "
        f"{ibs_grid[0]:.1f}-"
        f"{ibs_grid[-1]:.1f} months "
        f"({len(ibs_grid)} points)"
    )

    # ========================================================
    # Predictions calculated ONCE
    # NO MODEL RETRAINING
    # ========================================================

    risk_int = model.predict(
        X_int
    )

    risk_ext = model.predict(
        X_ext
    )

    S_int = surv_matrix(
        model,
        X_int,
        ibs_grid,
    )

    S_ext = surv_matrix(
        model,
        X_ext,
        ibs_grid,
    )

    # ========================================================
    # Point estimates
    # ========================================================

    point_int = calculate_metrics(
        y_train,
        y_int,
        risk_int,
        S_int,
        auc_grid,
        ibs_grid,
    )

    point_ext = calculate_metrics(
        y_train,
        y_ext,
        risk_ext,
        S_ext,
        auc_grid,
        ibs_grid,
    )

    point_delta = {
        metric:
            point_ext[metric]
            - point_int[metric]
        for metric in METRICS
    }

    # ========================================================
    # Bootstrap storage
    # ========================================================

    # NEW:
    # Store bootstrap estimates for internal cohort itself
    boot_internal = {
        metric: []
        for metric in METRICS
    }

    # NEW:
    # Store bootstrap estimates for external cohort itself
    boot_external = {
        metric: []
        for metric in METRICS
    }

    # Existing:
    # Store external - internal differences
    boot_delta = {
        metric: []
        for metric in METRICS
    }

    n_int = len(
        y_int
    )

    n_ext = len(
        y_ext
    )

    n_valid = 0

    # ========================================================
    # Bootstrap
    # ========================================================

    for b in range(
        n_boot
    ):

        # ----------------------------------------------------
        # Independent resampling because internal/external
        # contain different patients
        # ----------------------------------------------------

        idx_int = rng.integers(
            0,
            n_int,
            n_int,
        )

        idx_ext = rng.integers(
            0,
            n_ext,
            n_ext,
        )

        try:

            # ------------------------------------------------
            # Internal bootstrap sample
            # ------------------------------------------------

            m_int = calculate_metrics(
                y_train,
                y_int[idx_int],
                risk_int[idx_int],
                S_int[idx_int],
                auc_grid,
                ibs_grid,
            )

            # ------------------------------------------------
            # External bootstrap sample
            # ------------------------------------------------

            m_ext = calculate_metrics(
                y_train,
                y_ext[idx_ext],
                risk_ext[idx_ext],
                S_ext[idx_ext],
                auc_grid,
                ibs_grid,
            )

            # ------------------------------------------------
            # Save all three distributions
            # ------------------------------------------------

            for metric in METRICS:

                boot_internal[
                    metric
                ].append(
                    m_int[metric]
                )

                boot_external[
                    metric
                ].append(
                    m_ext[metric]
                )

                boot_delta[
                    metric
                ].append(
                    m_ext[metric]
                    - m_int[metric]
                )

            n_valid += 1

        except Exception:
            continue

    print(
        f"  Bootstrap valid: "
        f"{n_valid}/{n_boot}"
    )

    # ========================================================
    # Calculate:
    # Internal CI
    # External CI
    # Delta CI
    # Delta p-value
    # ========================================================

    results = {}

    for metric in METRICS:

        # ----------------------------------------------------
        # Bootstrap internal distribution
        # ----------------------------------------------------

        b_int = np.asarray(
            boot_internal[metric],
            dtype=float,
        )

        b_int = b_int[
            np.isfinite(b_int)
        ]

        # ----------------------------------------------------
        # Bootstrap external distribution
        # ----------------------------------------------------

        b_ext = np.asarray(
            boot_external[metric],
            dtype=float,
        )

        b_ext = b_ext[
            np.isfinite(b_ext)
        ]

        # ----------------------------------------------------
        # Bootstrap difference distribution
        # ----------------------------------------------------

        d = np.asarray(
            boot_delta[metric],
            dtype=float,
        )

        d = d[
            np.isfinite(d)
        ]

        # ----------------------------------------------------
        # No valid bootstrap estimates
        # ----------------------------------------------------

        if (
            len(b_int) == 0
            or len(b_ext) == 0
            or len(d) == 0
        ):

            results[metric] = {

                "internal":
                    point_int[metric],

                "internal_ci_low":
                    np.nan,

                "internal_ci_high":
                    np.nan,

                "external":
                    point_ext[metric],

                "external_ci_low":
                    np.nan,

                "external_ci_high":
                    np.nan,

                "delta":
                    point_delta[metric],

                "ci_low":
                    np.nan,

                "ci_high":
                    np.nan,

                "p":
                    np.nan,

                "n_valid":
                    0,
            }

            continue

        # ====================================================
        # Internal 95% bootstrap CI
        # ====================================================

        (
            int_ci_low,
            int_ci_high,
        ) = np.percentile(
            b_int,
            [
                2.5,
                97.5,
            ],
        )

        # ====================================================
        # External 95% bootstrap CI
        # ====================================================

        (
            ext_ci_low,
            ext_ci_high,
        ) = np.percentile(
            b_ext,
            [
                2.5,
                97.5,
            ],
        )

        # ====================================================
        # Delta 95% bootstrap CI
        # ====================================================

        (
            ci_low,
            ci_high,
        ) = np.percentile(
            d,
            [
                2.5,
                97.5,
            ],
        )

        # ====================================================
        # Two-sided bootstrap p-value
        # Same definition as your previous code
        # ====================================================

        p = min(
            2
            * min(
                np.mean(
                    d <= 0
                ),
                np.mean(
                    d >= 0
                ),
            ),
            1.0,
        )

        # ====================================================
        # Store results
        # ====================================================

        results[metric] = {

            # Internal
            "internal":
                point_int[metric],

            "internal_ci_low":
                int_ci_low,

            "internal_ci_high":
                int_ci_high,

            # External
            "external":
                point_ext[metric],

            "external_ci_low":
                ext_ci_low,

            "external_ci_high":
                ext_ci_high,

            # External - Internal
            "delta":
                point_delta[metric],

            "ci_low":
                ci_low,

            "ci_high":
                ci_high,

            "p":
                p,

            "n_valid":
                len(d),
        }

    return results


# ============================================================
# p-value formatting
# ============================================================

def p_text(p):

    if pd.isna(p):
        return "NA"

    if p < 0.001:
        return "<0.001"

    return f"{p:.3f}"


# ============================================================
# Run all SAVED models
# ============================================================

rows = []

for line in LINES:

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"TREATMENT LINE {line}"
    )

    print(
        "=" * 80
    )

    for model_name in MODELS:

        # ----------------------------------------------------
        # Saved model location
        # ----------------------------------------------------

        model_file = os.path.join(
            OUT_ROOT,
            f"line{line}",
            f"{model_name}.pkl",
        )

        print(
            f"\n{model_name} | "
            f"loading {model_file}"
        )

        if not os.path.exists(
            model_file
        ):

            print(
                "  MODEL FILE NOT FOUND -- SKIPPED"
            )

            continue

        # ====================================================
        # Load SAVED model object
        # NO RETRAINING
        # ====================================================

        with open(
            model_file,
            "rb",
        ) as f:

            saved = pickle.load(
                f
            )

        model = saved[
            "model"
        ]

        features = saved[
            "features"
        ]

        y_train = saved[
            "y_trainval"
        ]

        # These were saved as full dataframes
        # despite the X_ names

        int_df = saved[
            "X_int_test"
        ].copy()

        ext_df = saved[
            "X_ext_test"
        ].copy()

        # ====================================================
        # Generalization evaluation
        # ====================================================

        result = bootstrap_generalization(

            model=model,

            features=features,

            y_train=y_train,

            int_df=int_df,

            ext_df=ext_df,

            n_boot=N_BOOT,

            seed=SEED,
        )

        # ====================================================
        # Save results
        # ====================================================

        for metric in METRICS:

            r = result[
                metric
            ]

            rows.append({

                "line":
                    line,

                "model":
                    model_name,

                "metric":
                    metric,

                # --------------------------------------------
                # Internal
                # --------------------------------------------

                "internal":
                    r["internal"],

                "internal_CI_low":
                    r["internal_ci_low"],

                "internal_CI_high":
                    r["internal_ci_high"],

                # --------------------------------------------
                # External
                # --------------------------------------------

                "external":
                    r["external"],

                "external_CI_low":
                    r["external_ci_low"],

                "external_CI_high":
                    r["external_ci_high"],

                # --------------------------------------------
                # Delta
                # --------------------------------------------

                "delta_external_minus_internal":
                    r["delta"],

                "CI_low":
                    r["ci_low"],

                "CI_high":
                    r["ci_high"],

                "p_boot":
                    r["p"],

                "N_boot_valid":
                    r["n_valid"],
            })

            # =================================================
            # Console output WITH all CIs
            # =================================================

            ptxt = p_text(
                r["p"]
            )

            print(
                f"  {metric:10s} | "
                f"Internal "
                f"{r['internal']:.3f} "
                f"({r['internal_ci_low']:.3f}, "
                f"{r['internal_ci_high']:.3f}) | "
                f"External "
                f"{r['external']:.3f} "
                f"({r['external_ci_low']:.3f}, "
                f"{r['external_ci_high']:.3f}) | "
                f"Δ "
                f"{r['delta']:+.3f} "
                f"({r['ci_low']:+.3f}, "
                f"{r['ci_high']:+.3f}); "
                f"p={ptxt}"
            )


# ============================================================
# Save LONG-FORM results
# ============================================================

results = pd.DataFrame(
    rows
)

long_file = os.path.join(
    OUT_ROOT,
    "generalization_shared_grid_bootstrap_all_lines.csv",
)

results.to_csv(
    long_file,
    index=False,
)

print(
    f"\nSaved long-format results:\n"
    f"{long_file}"
)


# ============================================================
# Create manuscript-ready WIDE table
#
# Internal (95% CI)
# External (95% CI)
# Δ External - Internal (95% CI); p
# ============================================================

wide_rows = []

for (
    line,
    model_name,
), g in results.groupby(
    [
        "line",
        "model",
    ],
    sort=True,
):

    row = {

        "Treatment line":
            line,

        "Model":
            model_name,
    }

    for metric in METRICS:

        r = g[
            g["metric"]
            == metric
        ].iloc[0]

        # ====================================================
        # Internal estimate + CI
        # ====================================================

        row[
            f"{metric} Internal (95% CI)"
        ] = (
            f"{r['internal']:.3f} "
            f"("
            f"{r['internal_CI_low']:.3f}-"
            f"{r['internal_CI_high']:.3f}"
            f")"
        )

        # ====================================================
        # External estimate + CI
        # ====================================================

        row[
            f"{metric} External (95% CI)"
        ] = (
            f"{r['external']:.3f} "
            f"("
            f"{r['external_CI_low']:.3f}-"
            f"{r['external_CI_high']:.3f}"
            f")"
        )

        # ====================================================
        # Delta + CI + p
        # ====================================================

        ptxt = p_text(
            r["p_boot"]
        )

        row[
            f"{metric} Δ (95% CI); p"
        ] = (
            f"{r['delta_external_minus_internal']:+.3f} "
            f"("
            f"{r['CI_low']:+.3f}, "
            f"{r['CI_high']:+.3f}"
            f"); "
            f"p={ptxt}"
        )

    wide_rows.append(
        row
    )


# ============================================================
# Final manuscript table
# ============================================================

wide = pd.DataFrame(
    wide_rows
)

# ------------------------------------------------------------
# Explicit column order
# ------------------------------------------------------------

wide_columns = [

    "Treatment line",
    "Model",

    "Harrell_C Internal (95% CI)",
    "Harrell_C External (95% CI)",
    "Harrell_C Δ (95% CI); p",

    "Uno_C Internal (95% CI)",
    "Uno_C External (95% CI)",
    "Uno_C Δ (95% CI); p",

    "IBS Internal (95% CI)",
    "IBS External (95% CI)",
    "IBS Δ (95% CI); p",

    "tAUC Internal (95% CI)",
    "tAUC External (95% CI)",
    "tAUC Δ (95% CI); p",
]

wide = wide[
    wide_columns
]


# ============================================================
# Save manuscript table
# ============================================================

wide_file = os.path.join(
    OUT_ROOT,
    "generalization_table_shared_grid_with_CI.csv",
)

wide.to_csv(
    wide_file,
    index=False,
)


# ============================================================
# Print manuscript table
# ============================================================

print(
    "\n"
    + "=" * 160
)

print(
    "GENERALIZABILITY TABLE"
)

print(
    "INTERNAL vs EXTERNAL"
)

print(
    "Δ = EXTERNAL - INTERNAL"
)

print(
    "=" * 160
)

print(
    wide.to_string(
        index=False
    )
)

print(
    f"\nSaved manuscript table:\n"
    f"{wide_file}"
)