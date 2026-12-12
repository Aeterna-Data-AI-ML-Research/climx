# Submission candidates (CLIxx registry)

Every submission candidate gets the next free ID `CLIxx`. IDs are never reused or renumbered.
Next free ID: **CLI09**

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
| CLI03 | CLI02 + forced-GMST residual correction (training-SSP mean, 21-y running window) | 0.1928 | 126 0.0318, 370 0.1749, 585 0.2122 → **0.1396** | ≈ 0.095 (M200) | Native done: beats CLI02 on all 3 folds |
| CLI04 | CLI03 + remove 50% of each template's monthly temperature anomaly | 0.1887 | – | – | Rejected (lite) |
| CLI05 | CLI03 + remove 100% of each template's monthly temperature anomaly | 0.1822 | – | – | Rejected (lite) |
| CLI06 | CLI05 + same for log monthly precipitation | 0.1277 | – | – | Rejected (lite) |
| CLI07 | CLI03 with M = 800 members (sampling error saturates by ~400) | M100 0.1928 → M200 0.1945 → M400 0.1950 → M1600 0.1951 | (M-only change; no separate native run needed) | ≈ 0.0955 | Submission file ready 2026-12-12 (private kernel `climx-cli07-native-analog-emulator`, 2.4 h; file checked: 4755456×16, finite, row_id ok) |
| CLI08 | CLI07 + mean-matching tilt of the kernel weights (λ ≤ 1 /K) + kernel width 1.2 K | M200: 0.1957 (seed 0), 0.1955 (seed 1) vs CLI07-settings 0.1945 / 0.1944 → +0.0011; SSP370 +0.0037 | 126 0.0319, 370 0.1768, 585 0.2123 → **0.1403** (M100; CLI03 0.1396, +0.0007, gain on SSP370 as on lite) | ≈ 0.096 | Native confirmed. Best candidate. Submission file ready 2026-12-12 (`climx-cli08-native-analog-emulator`, 3.0 h; checked 4755456×16, finite, row_id ok) |

M=200 SSP1-2.6 / SSP3-7.0 for CLI01 (from `climx-fullres-loso-validation-v2`): 0.0267 / 0.1742.

**Why CLI08 works:** the template pool is denser at cooler temperatures (historical years, SSP1-2.6 plateau), so the
Gaussian kernel picks templates colder than the target: −0.45 K by 2100 for SSP2-4.5 at bw 0.8 (−0.4…−0.58 K in the
SSP3-7.0 fold). Deltas fix the mean temperature but not the template's extremes structure. Tilting
w ← w·exp(λ(gP − gT)) with λ solved per year so E_w[gP] = gT removes it; with the bias gone the kernel can widen
(1.0: 0.1952, 1.2: 0.1957, 1.6: 0.1952, 2.0: 0.1948).

## Rejected ideas (lite 3-fold, not given IDs)
- 2026-12-12 round 3: uncapped tilt at bw 0.8 0.1877 (edge folds collapse: few extreme templates); tilt on GMST + warming rate (uncapped) 0.1395;
  per-cell low-frequency residual correction (training-SSP mean monthly anomaly vs pattern-scaled forced state, 21/41-y running mean, ×1 / ×0.5, ±pr): 0.1809–0.1933 vs 0.1945;
  tilt + shrink 1.0: 0.1941 (bw 0.8) / 0.1948 (bw 1.2).
- On the CLI08 base (lite, M200, vs 0.1957): hist templates ≥ 1970 0.1952; same-year share 0.7 0.1943; capped tilt on GMST + rate 0.1897;
  separate pr generator with tilt, pr kernel 2.0 / 3.0 K: 0.1951 / 0.1947.
- 2026-12-12 round 4, on the CLI08 base (lite, M200, vs 0.1957): quadratic pattern scaling in GMST 0.1904 (curvature fit too noisy);
  daily-interpolated deltas (no month-edge jumps) 0.1957; Epanechnikov kernel 0.1954; Laplace kernel 0.1947; historical templates
  weighted ×0.5 0.1952; variance scaling of daily temperature anomalies (log within-month SD regressed on GMST) ×0.5 / ×1:
  0.1959 / 0.1958 (+0.0002, noise level; lite cells are block averages, so a native test would be needed before adopting it).
- Oracle forced GMST (diagnostic, cubic fit of the held-out actual GMST): +0.0049 overall but −0.0002 on SSP3-7.0 → the GMST model is at its ceiling for interpolation targets like SSP2-4.5.
- Leaderboard context (2026-12-12): top 0.1246; ~20 teams at 0.1073–0.1079 are forks of the public "Anything" notebook, which least-squares-blends other submissions' index maps (forbidden).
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
- CLI08: `climx-native-3fold-cli08` (M=100, same settings otherwise).
