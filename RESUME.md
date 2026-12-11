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

## Next
1. Validation v2 with all 4 caches -> pick M, bw, same-year share from LOSO only.
2. Fill `notebook/validation.json`, build the final notebook (SSP2-4.5 -> submission.parquet).
3. Never submit / publish without the owner's explicit OK (1 submission per day).
