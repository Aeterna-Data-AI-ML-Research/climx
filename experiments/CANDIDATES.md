# Submission candidates (CLIxx registry)

Every submission candidate gets the next free ID `CLIxx`. IDs are never reused or renumbered.
Next free ID: **CLI07**

**How the LB estimate is made**
- **Native 3-fold mean:** the mean native nNSE over the held-out SSP1-2.6, SSP3-7.0 and SSP5-8.5 folds. It is what tracks the leaderboard.
- **Conversion:** LB ≈ 0.69 × native 3-fold mean (calibrated on CLI01: LB 0.0924 ↔ native mean ≈ 0.134 at M=200).
- **M=200 bonus:** the final notebook runs M=200, which adds ≈ +0.0015 native over the M=100 validation runs.
- **No native result yet:** native ≈ 0.72 × lite (from SSP3-7.0), giving LB gain ≈ 0.5 × lite gain over CLI01.
- **Uncertainty:** about ±0.003 LB.

| ID | Description | Lite 3-fold | Native 3-fold (M=100) | Est. LB | Status |
|---|---|---|---|---|---|
| CLI01 | Base: bw 0.5, M 200, no shrink / same-year / correction | 0.1868 | 126 0.0267¹, 370 0.1723 (0.1742¹), 585 ≈0.20 → ≈0.134¹ | **0.0924 (actual)** | Submitted 2026-12-11 (public LB) |
| CLI02 | bw 0.8 + temperature-delta shrink 0.9 + same-year share 0.5 (2015–2022, τ 3 y) | 0.1916 | 126 0.0305, 370 0.1739, 585 0.2109 → **0.1384** | ≈ 0.096–0.097 | Native done |
| CLI03 | CLI02 + forced-GMST residual correction (training-SSP mean, 21-y running window) | 0.1928 | running (`climx-native-3fold-cand2`) | ≈ 0.097 | Native running |
| CLI04 | CLI03 + remove 50% of each template's monthly temperature anomaly | pending | – | – | Lite screen running |
| CLI05 | CLI03 + remove 100% of each template's monthly temperature anomaly | pending | – | – | Lite screen running |
| CLI06 | CLI05 + same for log monthly precipitation | pending | – | – | Lite screen running |

¹ M=200 run from `climx-fullres-loso-validation-v2`.

## Rejected ideas (lite 3-fold, not given IDs)
- bw 0.3 / 1.2, shrink 0.8 / 1.1: worse or equal.
- Aerosol pattern term and aerosol kernel width (bw_a): worse.
- Template label = actual GMST, drop volcanic years, drop historical years before 1960 / 1980: within ±0.0005.

## Kaggle kernels
- CLI01: `climx-native-3fold-base` (M=100, running) and `climx-fullres-loso-validation-v2`.
- CLI02: `climx-native-3fold-cand`.
- CLI03: `climx-native-3fold-cand2`.
