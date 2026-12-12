# ClimX — how to resume

## State (2026-12-11)
- Kaggle user: moranzavdi. Kaggle CLI: `export PATH=$HOME/Library/Python/3.14/bin:$PATH`.
- Python env: `~/.venvs/climx` (xclim 0.59.1, xarray 2024.07.0, numpy 2.1.1, pandas 2.2.3, numba, h5py).
- Private Kaggle CPU kernels (no submissions):
  - `moranzavdi/climx-cache-{hist,ssp126,ssp370,ssp585}` — source `kaggle_cache/<tag>/`. Each writes land-cell caches
    `<tag>_{tasmax,tasmin,tas,pr}.npy` (1.75 GB each) + `<tag>_mm.npz` from `dtdoww/climx-full-resolution-data`.
  - `moranzavdi/climx-fullres-loso-validation-v2` — source `kaggle_val2/`. Attaches the 4 cache kernels, runs
    `src/run_pipeline.py --mode validate` (SSP370/SSP126 held out), writes `results.jsonl`.
- Re-run a kernel: `kaggle kernels push -p kaggle_cache/hist` (or `kaggle_val2`). Status/logs:
  `kaggle kernels status moranzavdi/<slug>`, `kaggle kernels logs moranzavdi/<slug>`, outputs via `kaggle kernels output`.

## Code
- `src/climx_core.py` numba ETCCDI engine (matches official xclim indices, `src/verify_indices.py`).
- `src/emulator.py` forced-GMST model + analog template sampling + pattern-scaled deltas.
- `src/fullres.py` caches, thresholds, template-major emulation. `src/run_pipeline.py` CLI (validate/final).
- `notebook/build_notebook.py` -> `notebook/climx-native-analog-emulator.ipynb` (reads `notebook/validation.json`).
- `REVIEW.md` competition review + build log.

## Lite-grid LOSO results (proxy scale)
- M=100 bw=0.5: 0.1406; M=200 bw=0.7: 0.1433. SSP370 fold full pipeline lite: 0.24138.

## Final notebook (prepared 2026-12-12, smoke-tested locally)
- `notebook/kernel-metadata.json`: `moranzavdi/climx-native-analog-emulator-lb-0-09240` (renamed with the LB score), **public** since 2026-12-12, CPU, no internet,
  attaches the competition + the 4 cache kernels (falls back to building caches if `dtdoww/...` is attached instead).
- Steps once validation v2 is done:
  1. `kaggle kernels output moranzavdi/climx-fullres-loso-validation-v2 -p kaggle_val2/out`
  2. `~/.venvs/climx/bin/python notebook/make_validation.py kaggle_val2/out/results.jsonl --runtime_note "..."`
     (picks best SSP370 config; override with `--M --bw`) -> `notebook/validation.json`
  3. `~/.venvs/climx/bin/python notebook/build_notebook.py`
  4. `kaggle kernels push -p notebook` (private run; produces submission.parquet + run_info.json)
- Local smoke test: `CLIMX_SMOKE=40` (every 40th land cell) with fake caches from lite data, all cells pass in ~1 min.

## Candidates
All submission candidates are named CLIxx and tracked in `experiments/CANDIDATES.md` (next free ID listed there).

## Submissions
- 2026-12-11 23:57 UTC (counts for 11 Dec): notebook v1 (M=200, bw=0.5, same_share=0), public **0.09240**, about rank 208/430.
  Native LOSO SSP370 was 0.1742, so the leaderboard/LOSO ratio is 0.53 (Arsen's was about 0.69). Remaining slots: 12, 13, 14 Dec + 15 Dec before 10:59 UTC.
- The sample_submission is NOT in official units (R95p ~1e-7); the official code gives R95p in mm (verify_indices.py). Ignore the sample's values.

## What tracks the leaderboard (2026-12-12 analysis)
- Arsen's 0.144 native = MEAN of 3 LOSO folds (126/370/585) -> 0.100 LB. Compare our 3-fold mean, not SSP370 alone.
- Template sampling noise is negligible (<=0.4% of truth var) -> more M / per-band draws won't help.
- 2100 (364 days) carries ~1/4 of the SSP370 score (GSL 0.595 -> 0.077 without it); already modelled.
- Precip indices are noise-limited (out-of-sample ceiling < 0); pr delta irrelevant (kaggle_diag/analyze.py).
- GMST model: SSP245 forecast robust across tau/BC variants; SSP126 fold biased +0.12 K (extrapolation).
- Lite 3-fold screen (M=100): bw 0.5 0.1868, 0.8 0.1878, 0.3 0.1828, 1.2 0.1864; same_share 0.5 -> 0.1888.

## Next
1. Validation v2 with all 4 caches -> pick M, bw, same-year share from LOSO only.
2. Steps above. Never submit / publish / make public without the owner's explicit OK (1 submission per day).
