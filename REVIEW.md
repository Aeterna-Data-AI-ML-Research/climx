# ClimX main track — competition review (2026-12-11)

## Basics
- Community competition, deadline **2026-12-15 10:59 UTC** (~3.7 days left). 426 teams. Prizes €1,800 / €1,000 / €500 (ESA Φ-lab).
- **Daily submission limit is 1** (cut from more on 15 Nov to stop LB probing).
- No hidden split: the public LB *is* the final ranking (full SSP2-4.5 test set). Top 6 must send a reproducibility package (GitHub repo, MIT/Apache) by 22 Dec.
- Tuning to LB is forbidden: choices must be justifiable by leave-one-scenario-out validation on training scenarios.

## Task
- Emulate NorESM2-MM **daily** tas/tasmax/tasmin/pr (+huss/psl/sfcWind) for SSP2-4.5 2015-2100, compute 15 ETCCDI indices with the official code
  (TXx TNn SU TR FD ID WSDI CSDI GSL Rx5day CDD CWD R95p R10mm SDII), submit annual index maps on the **native 192x288 grid**.
- Train: historical 1850-2014, SSP126/370/585 (2015-2100). Test: SSP245 forcings only.
- Inputs: GHG LBCs (CO2, CH4, N2O, CFC11eq, CF2CL2, annual) + aerosol emissions (SO2, SO4_PR, BC_AX, BC_N, OM_NI, monthly maps).
- Calendar noleap; projections 31,389 days (last year 364 days).
- Kaggle data = lite 12x18 (16x coarsened). Full-res (~170-200 GB) on HF `isp-uv-es/ClimX` and mirrored as Kaggle dataset
  `dtdoww/climx-full-resolution-data` (each scenario ~33 GB, hist split in two ~32 GB files; can be attached to a Kaggle notebook).
- Lite upsampled to native scores ~-0.45 even when lite CV is +0.2 → **native resolution is mandatory**.

## Rules that matter (from organiser answers in discussions)
- Indices must be computed from daily fields. The only allowed op on index maps is an **unweighted mean over realizations of the same emulator**
  (repeats allowed; seeds of same pipeline count as same emulator). No per-index model choice, no index blending, no index bias-correction/smoothing.
- Allowed: using training data at inference; resampling weather years from training runs; a fixed (validated) share of same-calendar-year
  templates from training SSPs in early years (2015-2018+) because all SSPs branch from the same 2015 state; smoothing *fitted parameters*;
  physical EBM forcing formulas; static geo data (elevation); ImageNet-type backbones. Not allowed: CMIP6/ERA5 data, climate-pretrained models.
- Inference ≤24 h on 1 GPU (≤80 GB) / ≤256 GB RAM.

## Metric
Region-wise nNSE (`ref/rnNSE.py`): per land cell R² = 1 − MSE/Var_t(truth) over the 86 years, nNSE = R²/(2−R²);
cos-lat weighted mean within each of 46 AR6 land regions; mean over regions; mean over 15 indices. 0 = per-cell temporal-mean predictor.
Cells with Var_t < 1e-6 are excluded. Since truth is one noisy realization, the attainable ceiling is low (top LB 0.125).

## Submission format
`sample_submission.parquet`: 4,755,456 rows × 16 cols (`row_id` + 15 indices), order year(2015..2100) → lat ↑ → lon ↑. Sample = climatology.
Units as produced by official code: temps in K, Rx5day in mm, R95p appears in flux units (~1e-7), SDII mm/day.

## Leaderboard (2026-12-11 16:34 UTC)
1 KAIST CILAB 0.12458 · 2 SajayR 0.11726 · 3 Julien Lafrance 0.11072 · 4 mkai1981 0.11053 · 5 adversarial looper 0.10891 ·
6 SMBU 0.10834 · 7 Emre Cirak 0.10809 · 8 mar 0.10797 · 9 Elias Shieh 0.10780 · 10 P. Niarchos 0.10776 · … #20 Salty Taro 0.10699.
Very dense pack 0.107–0.111 below the top 2. Full CSV in `lbdl/`.

## Public notebooks (18) — sorted by public score
| Notebook | Author | Votes | Public | Method | Compliant? |
|---|---|---|---|---|---|
| Anything | obstacledeveloper | 10 | **0.05106** | blends other notebooks' submission parquets + analog-weighted mean of *truth index maps* of training SSPs (via truth-extractor) | No (index blending / direct index prediction) |
| ClimX Rank 1 SOTA Emulator | obstacledeveloper | 5 | 0.04289 | per-index weighted blend of two other notebooks' submissions; C engine is decorative | No |
| ClimateWeaver: Quantile Ridge + Weather Mapping | giswlh | 10 (bronze) | 0.03697 | per-cell/month quantile ridge on CO2 + quantile mapping of a real weather year; output from attached dataset | Yes |
| ClimX Baseline LB 0.03368 | honghanhhh | 26 (bronze) | 0.03368 | GMST ridge + lite pattern scaling, bilinear deltas added to one **native** historical year (HF download, 8.7 GB cache), 1 member | Yes |
| ClimX Baseline (copy) | masakane | 1 | 0.03368 | copy of above | Yes |
| Extreme Aware ... Kickstart | rishabhbafnaiiitd | 4 | 0.03368 | claims 2-box EBM + quantile ridge + 48 members; score equals baseline | ? |
| climx_sota_main_track | maverickss26 | 1 | 0.02852 | 2-box EBM + 25-quantile ridge + PIT weather resampling, full-res in two lat halves | Yes |
| ClimX ... emulation 2 / 1 | chaitanyajamble | 2 / 4 | 0.02101 / −0.565 | lite | |
| PINN-Clim | avikdas567 | 18 (bronze) | −0.587 | deep net on lite, GPU | |
| notebookfcca98bc61 | farhanagilalmunzid | 0 | −0.652 | lite | |
| truth-extractor | vikramtiwari | 0 | – | extracts native annual indices for hist/SSPs from the full-res Kaggle dataset (OpenMP C++) | utility |
| Native GMST Analog Emulator | arsen123 | 3 | – | documents a native analog model with **0.10015 public** (160 realizations, 5/200-yr GHG+SO2 response, monthly T/variance fits, seasonal pr quantile-delta mapping); notebook itself runs only a lite demo | Yes |
| Native Daily Delta: Scenario Validation | arsen123 | 0 | – | native daily delta + 53 realizations, native LOSO(ssp370) ≈ 0.145 on 368 sampled cells | Yes |
| others (D01 audit, reproducibility audit, high-res SOTA, notebooka715) | – | 0–1 | – | audits / unscored | |

**Best public score: "Anything" (obstacledeveloper) 0.05106** — but it is not rule-compliant. Best compliant scored notebook: ClimateWeaver 0.03697.

## What wins (from discussions + Arsen's write-up)
Forced global response (2-timescale EBM / ridge on GHG + SO2, fit on ClimX only) → per-cell monthly mean/variance/quantile-delta mapping →
applied to **real native daily weather years** (analogs from hist + training SSPs, chosen by GMST proximity) → many realizations (50–250) →
official indices per realization → unweighted mean. Same-calendar-year templates from training SSPs for the first years help.
Native LOSO ≈ 0.14 corresponds to ≈ 0.10 public.

## Notebook-medal angle
Notebook medals come from **upvotes**, not score (bronze already on 10/18/26-vote notebooks here). Public score helps attract votes.
A compliant notebook scoring ≥0.06 would be the top public notebook; ≥0.09–0.10 would be far ahead of all others.
Main engineering constraint: the notebook must run on Kaggle (12 h CPU, ~30 GB RAM, 20 GB disk) reading the attached full-res dataset.

## Build log (2026-12-11)
- `src/climx_core.py`: numba ETCCDI engine; all 15 indices verified equal to official `indices_xclim.py` (xclim 0.59.1) on lite SSP370 2015-2034
  (`src/verify_indices.py`; differences only float rounding ≤1e-5). Also metric (rnNSE clone) and forcing→GMST helpers.
- `src/emulator.py`: analog-template + pattern-scaled delta emulator; GMST from 2-timescale responses of GHG ERF (incl. CFCs) and global SO2
  (τ=8/300 y, chosen by LOSO GMST error in `src/gmst_lab.py`).
- `src/fullres.py`, `src/run_pipeline.py`: land-only compact caches (int16 temps, float16 pr), template-major emulation (each template year loaded once).
- Lite-grid LOSO proxy (M=100, bw=0.5 K): SSP370 fold 0.241, SSP126 fold 0.040 (126 is extrapolation, harder). Variance scaling: no gain.
  Same-year share for 2015-2022: +0.002. Wider kernel + more members helped (bw 0.15→0.5: +0.014).
- Full-res data: downloading from HF one file at a time (`src/download_full.sh`, log `full/download.log`), cache in `full/cache`.
