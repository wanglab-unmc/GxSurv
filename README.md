# GxSurv

*"Early treatment outcome prediction in metastatic castration-resistant prostate cancer with a machine learning model based on 3-month tumor growth rate"* 

GxSurv is a Random Survival Forest framework that predicts line-specific overall survival in mCRPC from baseline clinical variables and the PSA-derived tumor growth rate (g-rate) measured early in treatment, evaluated as a landmark analysis.

## Models

| Model | Features | Cohort |
|---|---|---|
| **G0Surv** | 9 baseline variables | all patients, from treatment initiation |
| **G3Surv** | baseline + 3-month g-rate | alive at 3 months, from the 3-month landmark |
| **G6Surv** | baseline + 6-month g-rate | alive at 6 months, from the 6-month landmark |
| Ablations | clinical-only and g-rate-only refits; PSA-summary models (mean, nadir, max, ± g-rate) | per landmark |
| Unified | as above, trained across all treatment lines | pooled |
| Comparators | CoxPH, DeepSurv, OSTransformer on the same patients and features | — |

Models are trained separately for treatment lines 1–4 and externally validated on four held-out VA networks.

## Layout

- `GxSurv/` — RSF notebooks and scripts (data selection, per-line models, PSA models, unified model, external validation)
- `comparators/` — CoxPH, DeepSurv, OSTransformer
- `docs/` — methods overview (PDF)

Notebook outputs showing patient-level records have been cleared; aggregate results are retained. 

The US Veterans Health Administration prohibits sharing data unless there is a signed data access agreement with the VA research team requesting it and it is approved by the IRB.
