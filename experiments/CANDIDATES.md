# Submission candidates (CLIxx registry)

Every submission candidate gets the next free ID `CLIxx`. IDs are never reused or renumbered.
Next free ID: **CLI08**

**How the LB estimate is made**
- **Native 3-fold mean:** the mean native nNSE over the held-out SSP1-2.6, SSP3-7.0 and SSP5-8.5 folds. It is what tracks the leaderboard.
- **Conversion:** LB ≈ 0.673 × native 3-fold mean (calibrated on CLI01: native 3-fold mean 0.1353 at M=100, ≈ 0.1372 at M=200 ↔ LB 0.0924).
- **M bonus:** M=200 adds ≈ +0.0019 native over M=100 (measured on SSP3-7.0); M=800 adds ≈ +0.0006 more (lite saturation curve).
- **No native result yet:** native ≈ 0.72 × lite (from SSP3-7.0), giving LB gain ≈ 0.5 × lite gain over CLI01.
- **Uncertainty:** about ±0.003 LB.

| ID | Description | Lite 3-fold | Native 3-fold (M=100) | Est. LB | Status |
|---|---|---|---|---|---|
| CLI01 | Base: bw 0.5, M 200, no shrink / same-year / correction | 0.1868 | 126 0.0255, 370 0.1723, 585 0.2081 → **0.1353** | **0.0924 (actual)** | Submitted 2026-12-11 (public LB) |
| CLI02 | bw 0.8 + temperature-delta shrink 0.9 + same-year share 0.5 (2015–2022, τ 3 y) | 0.1916 | 126 0.0305, 370 0.1739, 585 0.2109 → **0.1384** | ≈ 0.0944 (M200) | Native done: beats CLI01 on all 3 folds (+0.0031) |
| CLI03 | CLI02 + forced-GMST residual correction (training-SSP mean, 21-y running window) | 0.1928 | running (`climx-native-3fold-cand2`) | ≈ 0.095 (M200) | Native running |
| CLI04 | CLI03 + remove 50% of each template's monthly temperature anomaly | 0.1887 | – | – | Rejected (lite) |
| CLI05 | CLI03 + remove 100% of each template's monthly temperature anomaly | 0.1822 | – | – | Rejected (lite) |
| CLI06 | CLI05 + same for log monthly precipitation | 0.1277 | – | – | Rejected (lite) |
| CLI07 | CLI03 with M = 800 members (sampling error saturates by ~400) | M100 0.1928 → M200 0.1945 → M400 0.1950 → M1600 0.1951 | (M-only change; no separate native run needed) | ≈ 0.0955 | Best candidate; ~1.5× CLI01 runtime |

M=200 SSP1-2.6 / SSP3-7.0 for CLI01 (from `climx-fullres-loso-validation-v2`): 0.0267 / 0.1742.

## Rejected ideas (lite 3-fold, not given IDs)
- bw 0.3 / 1.2, shrink 0.8 / 1.1: worse or equal.
- Aerosol pattern term and aerosol kernel width (bw_a): worse.
- Template label = actual GMST, drop volcanic years, drop historical years before 1960 / 1980: within ±0.0005.
- Per-variable delta shrink (tasmax / tasmin ×0.9 / ×1.1), pr delta ×0.5 / ×0: within ±0.0007 or worse.
- Same-year share beyond 2022 (τ 6 y to 2040, τ 10 y to 2100, constant 0.2 / 0.5): equal or much worse.
- Kernel on forced warming rate (bw_r 0.1 / 0.2 / 0.4 K/decade): 0.1907 / 0.1926 / 0.1931, mixed per fold (noise).
- Separate precipitation generator (own draws, no same-year share; pr kernel 0.8 / 1.5 / 3.0 K): 0.1945 / 0.1925 / 0.1905 vs 0.1945 at M200 — wider pr kernels lose real pr signal.
- Shared early-years anomaly injection (training-SSP mean same-year monthly anomaly added to all members, ×0.5 / ×1, with or instead of same-year templates, ±pr): 0.1809–0.1930 vs 0.1945 — worse in every variant.
- Public notebooks reviewed 2026-12-12: the top-listed ones blend index maps / other submissions (forbidden by the rules); nothing usable.

## Kaggle kernels
- CLI01: `climx-native-3fold-base` (M=100, running) and `climx-fullres-loso-validation-v2`.
- CLI02: `climx-native-3fold-cand`.
- CLI03: `climx-native-3fold-cand2`.
