"""Assemble the Kaggle notebook from the tested source modules (src/*.py).

    python notebook/build_notebook.py            # -> notebook/climx-native-analog-emulator.ipynb

Settings and the validation table come from notebook/validation.json (written by notebook/make_validation.py
from the native leave-one-scenario-out results). Kaggle metadata (private) lives in notebook/kernel-metadata.json.
"""
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/ref')
import rnNSE  # organisers' metric (MIT): only the AR6 mask RLE is embedded

SRC = f'{ROOT}/src'
OUT = os.environ.get('CLIMX_NB_OUT', f'{ROOT}/notebook/climx-native-analog-emulator.ipynb')
VAL_PATH = os.environ.get('CLIMX_VAL', f'{ROOT}/notebook/validation.json')
VAL = json.load(open(VAL_PATH)) if os.path.exists(VAL_PATH) else {}
if not VAL:
    print('WARNING: notebook/validation.json missing -> default settings and a placeholder validation table')

M_DEF = VAL.get('M', 200)
BW_DEF = VAL.get('bw', 0.5)
SAME_DEF = VAL.get('same_share', 0.0)
SHRINK_DEF = VAL.get('t_shrink', 1.0)
RESID_DEF = VAL.get('resid_win', 0)
TILT_DEF = VAL.get('tilt', 0)
TILT_LAM_DEF = VAL.get('tilt_lam', 20.0)
VAL_TABLE = VAL.get('table_md', '_Validation table is filled from `notebook/validation.json` at build time._')
VAL_PER = VAL.get('per_index_md', '')
VAL_NOTE = VAL.get('selection_note', '')
TITLE = json.load(open(f'{ROOT}/notebook/kernel-metadata.json'))['title']   # Kaggle title, e.g. '... | LB 0.09240'
RUNTIME = VAL.get('runtime_note', 'about 2 to 6 h on a 4-core Kaggle CPU session, depending on the number of members')


def strip_imports(code, drop):
    return '\n'.join(l for l in code.splitlines() if not any(re.match(p, l) for p in drop)).strip() + '\n'


cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip()))
def code(s, hide_input=False, hide_output=False):
    meta = {}
    if hide_input: meta['_kg_hide-input'] = True     # Kaggle viewer: collapsed behind "Show hidden code"
    if hide_output: meta['_kg_hide-output'] = True
    cells.append(dict(cell_type='code', metadata=meta, execution_count=None, outputs=[], source=s.strip()))


# =============================================================================================== intro
md(f"""
# {TITLE}

### Native-grid analog emulator: forced warming + real daily weather

**Main track, deterministic. A daily-field emulator on the native 192×288 grid that follows the rules: indices are
computed from emulated daily fields, the only operation on index maps is an unweighted mean over realizations,
and no external data is used.**

| | |
|---|---|
| **Inputs** | competition data `climx-main-track` (forcings, lite files for global means, sample submission) + native land-cell caches of the organisers' full-resolution data |
| **Output** | `/kaggle/working/submission.parquet` (4,755,456 × 16) and `run_info.json` (settings, versions, timings) |
| **Settings** | M = {M_DEF} members, kernel width = {BW_DEF} K, same-year share = {SAME_DEF}, delta shrink = {SHRINK_DEF}, residual window = {RESID_DEF} y, mean-matching tilt = {TILT_DEF} (cap {TILT_LAM_DEF} /K), seed 0, chosen by native leave-one-scenario-out validation only |
| **Runtime** | {RUNTIME} · no GPU · no internet |
| **License** | Apache 2.0 (code); the AR6 mask is from the organisers' MIT-licensed repository |

## Contents
1. [Approach](#approach)
2. [Rule compliance](#rules)
3. [Validation](#validation)
4. [How to run](#howto)
5. [Setup and settings](#setup)
6. [AR6 land mask](#mask)
7. [Index engine](#indices)
8. [Emulator functions](#emulator)
9. [Native caches](#caches-code)
10. [Forced global temperature](#gmst)
11. [Load caches and percentile thresholds](#load)
12. [Template pool, patterns and draws](#pool)
13. [Emulation](#emulate)
14. [Submission and checks](#submission)
15. [Sanity plots](#plots)
16. [Run record](#runinfo)
17. [Limitations, credits and references](#credits)
""")

md(r"""
<a id="approach"></a>
## 1. Approach

The score depends on 15 ETCCDI extreme indices computed from **daily** temperature and precipitation. Daily weather
in a single model run is mostly internal variability that no emulator can predict year by year. The best achievable
deterministic prediction is therefore the **expected** index value given the forcing. We estimate it by averaging
indices over many realizations of plausible daily weather at the right warming level.

1. **Forced global temperature.** Greenhouse-gas effective radiative forcing (CO₂, CH₄, N₂O, CFC-11eq, CFC-12) and
   normalised global SO₂ emissions each pass through a fast and a slow exponential response
   ($\tau_f = 8$ y, $\tau_s = 300$ y; aerosol fast response 1 y). A ridge regression maps these four features to annual global-mean `tas`.
   The timescales were chosen by leave-one-scenario-out error of global temperature. This forced curve runs about
   0.05–0.1 K cold in the early 21st century in all three training SSPs. Optionally, their mean residual
   (actual minus forced), smoothed with a running window, is added to every SSP forced curve. That is a smoothed
   fitted parameter, estimated from training scenarios only.
2. **Weather templates.** Every complete year of real NorESM2-MM daily output (historical 1932–2013 and the training
   SSPs) is a candidate *template*, tagged with its forced global temperature $g_P$. For target year $y$ with forced
   temperature $g_T(y)$, $M$ templates are drawn by stratified sampling with Gaussian weights
   $w \propto \exp\!\big(-\tfrac12 ((g_P - g_T)/b)^2\big)$, where $b$ is the kernel width.
   The template pool is denser at cooler temperatures (historical years, the SSP1-2.6 plateau), so these weights
   alone would pick templates that are colder than the target on average (about 0.45 K by 2100 for SSP2-4.5 at
   $b = 0.8$ K). With the optional *mean-matching tilt*, the weights are multiplied by $\exp(\lambda (g_P - g_T))$, with
   $\lambda$ solved each year so that $\sum w\, g_P = g_T$ and capped at $|\lambda| \le \lambda_{\max}$. This removes the
   bias and allows a wider kernel.
3. **Pattern-scaled delta.** For each land cell and calendar month, the slopes of monthly-mean `tasmax`, `tasmin`, `tas`
   and of `log pr` against forced global temperature are fitted on the template pool. Each template day $d$ in month $m$ is
   shifted to the target warming (temperature deltas optionally scaled by a validated shrink factor $s$):

$$
T'_d = T_d + s\,\beta^{T}_{m}\,(g_T - g_P), \qquad P'_d = P_d \, \exp\!\big(\beta^{P}_{m}\,(g_T - g_P)\big)
$$

4. **Indices and aggregation.** The 15 indices are computed for every realization from its daily fields, with
   percentile thresholds from the 1961–1990 base period, exactly as in the organisers' `src/indices_xclim.py`.
   The submission is the **unweighted mean over the $M$ realizations**.

Only AR6 land cells are emulated, since those are the only cells the metric scores. Ocean rows keep the
sample-submission climatology.
""")

md(r"""
<a id="rules"></a>
## 2. Rule compliance

| Rule (competition page and organiser answers) | This notebook |
|---|---|
| Predict daily fields first; compute indices from them with the official definitions | yes: numba port of `indices_xclim.py`, verified on all 15 indices against xclim 0.59.1 (differences ≤ 1e-5, float rounding) |
| Only an unweighted mean over realizations of the same emulator may touch index maps | yes: plain mean over $M$ members, no blending, bias correction or smoothing of indices |
| Only organiser-provided NorESM2-MM data; no CMIP6/ERA5 or climate-pretrained models | yes: training scenarios and historical run only; SSP2-4.5 *forcings* only |
| Parameters justifiable from training data, not tuned to the leaderboard | yes: $M$, $b$ and the same-year share are chosen by native leave-one-scenario-out validation (section 3) |
| Native 192×288 grid, 86 annual maps, time–lat–lon row order | yes: rows follow `sample_submission.parquet`, and their count and order are checked |
""")

md(f"""
<a id="validation"></a>
## 3. Validation

Leave-one-scenario-out on the **native grid**. The held-out scenario is excluded from the global-temperature fit, the
pattern fit and the template pool. Predictions are scored against its true indices with a clone of the official
region-wise nNSE (`rnNSE.py`). SSP3-7.0 is the main fold because, like SSP2-4.5, it lies inside the training forcing
range. SSP1-2.6 is an extrapolation towards weaker forcing and is reported as a stress test.

{VAL_TABLE}

{VAL_PER}

{VAL_NOTE}

Because the truth is a single noisy realization, the attainable score is low. Public notebooks report that a native
leave-one-scenario-out score of about 0.14 corresponded to about 0.10 on the leaderboard.
""")

md("""
<a id="howto"></a>
## 4. How to run

1. **Attach the inputs** (*Add Input*):
   * the competition `climx-main-track`;
   * the four cache notebooks' outputs (`climx-cache-hist`, `climx-cache-ssp126`, `climx-cache-ssp370`, `climx-cache-ssp585`).
     Each holds `<tag>_{tasmax,tasmin,tas,pr}.npy` (int16/float16 land cells) and `<tag>_mm.npz` (monthly means),
     built from [`dtdoww/climx-full-resolution-data`](https://www.kaggle.com/datasets/dtdoww/climx-full-resolution-data),
     a mirror of the organisers' [Hugging Face release](https://huggingface.co/datasets/isp-uv-es/ClimX).
   * *Fallback:* without the caches, attach `dtdoww/climx-full-resolution-data`, and the notebook builds them itself.
     This needs about 28 GB of scratch disk and several extra hours, so attaching the caches is recommended.
2. **Accelerator:** none (CPU). **Internet:** off.
3. *Save & Run All*. The submission is written to `/kaggle/working/submission.parquet`.

The settings live in one cell (section 5). Leave them at the validated values to reproduce the submission.
""")

# =============================================================================================== setup
md("""
<a id="setup"></a>
## 5. Setup and settings
""")
code(f"""
import os, glob, time, json, shutil, platform, sys
import numpy as np, pandas as pd, h5py
import numba as nb
import matplotlib.pyplot as plt

T0 = time.time()
TIMINGS = {{}}
def log(*a): print(f'[{{time.time()-T0:7.0f}}s]', *a, flush=True)

# ---------------------------------------------------------------- settings
# Chosen by native leave-one-scenario-out validation (section 3), never by the leaderboard.
M = {M_DEF}              # realizations (members) per target year
BW = {BW_DEF}            # Gaussian kernel width on forced global temperature [K]
SAME_SHARE = {SAME_DEF}  # share of same-calendar-year SSP templates in 2015 (decays with tau=3 y, used up to 2022)
SAME_TAU, SAME_MAX = 3.0, 2022
T_SHRINK = {SHRINK_DEF}   # scale of the temperature deltas
TILT = {TILT_DEF}          # 1: exponentially tilt kernel weights so the mean template GMST equals the target
TILT_LAM = {TILT_LAM_DEF}   # cap on the tilt multiplier [1/K]
RESID_WIN = {RESID_DEF}   # >0: running window [y] of the training-SSP forced-model residual added to SSP forced curves
SEED = 0

# ---------------------------------------------------------------- paths
INPUT = os.environ.get('CLIMX_INPUT', '/kaggle/input')
WORK = os.environ.get('CLIMX_WORK', '/kaggle/working')
CACHE = os.environ.get('CLIMX_CACHE', '/tmp/climx_cache')   # caches are symlinked (attached) or built here
SMOKE = int(os.environ.get('CLIMX_SMOKE', '0'))              # developer smoke test only: every SMOKE-th land cell
os.makedirs(CACHE, exist_ok=True); os.makedirs(WORK, exist_ok=True)

def find(pattern, required=True):
    hits = sorted(glob.glob(f'{{INPUT}}/**/{{pattern}}', recursive=True))
    assert hits or not required, f'input not found: {{pattern}} (see "How to run")'
    return hits[0] if hits else None

LITE = os.path.dirname(find('NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_forcings_all.nc'))
SAMPLE = find('sample_submission.parquet')
full_nc = find('NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc', required=False)
FULL = os.path.dirname(full_nc) if full_nc else None
print('lite  :', LITE); print('sample:', SAMPLE); print('full  :', FULL)
print('python', platform.python_version(), '| numpy', np.__version__, '| numba', nb.__version__, '| cpus', os.cpu_count())
print('free disk %s: %.0f GB' % (CACHE, shutil.disk_usage(CACHE).free / 1e9))
""")

md("""
<a id="mask"></a>
## 6. AR6 land mask

The run-length-encoded AR6 land-region raster on the 192×288 grid is copied from the organisers' metric `rnNSE.py`
(MIT). Cells with a region id ≥ 0 are scored. The code cell is hidden because it is one long literal.
""")
code("_MASK_RLE = " + repr(rnNSE._MASK_RLE) + "\nLAT = np.array(" + repr([float(x) for x in rnNSE._LATS]) + """)   # grid latitudes
mask2d = np.repeat(np.array([v for v, _ in _MASK_RLE], np.int16), np.array([c for _, c in _MASK_RLE])).reshape(192, 288)
LAND = np.where(mask2d.ravel() >= 0)[0]
if SMOKE:
    LAND = LAND[::SMOKE]
print('land cells', len(LAND), '| AR6 regions', len(np.unique(mask2d[mask2d >= 0])))
""", hide_input=True)

md("""
<a id="indices"></a>
## 7. Index engine

A numba implementation of the 15 indices (TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL, Rx5day, CDD, CWD, R95p, R10mm,
SDII) and of the day-of-year percentile thresholds (5-day window). It follows `src/indices_xclim.py` line by line:
spell lengths, the GSL hemisphere rule, R95p in flux units and the 4-day Rx5day carry-over between years.
The test (`src/verify_indices.py` in the repository) compares all 15 indices with the official xclim code on
SSP3-7.0 2015–2034 and finds differences only at float rounding level.
""")
core = open(f'{SRC}/climx_core.py').read()
core = core.split('# ----------------------------------------------------------------------------- metric')[0] + \
    '# ----------------------------------------------------------------------------- forcing\n' + \
    core.split('# ----------------------------------------------------------------------------- forcing -> GMST')[1]
core = re.sub(r',\s*cache=True', '', core)   # one-shot run: on-disk numba caching gains nothing
code(strip_imports(core.split('"""', 2)[2], [r'^from __future__', r'^import numpy', r'^import numba']))

md("""
<a id="emulator"></a>
## 8. Emulator functions

* `forcing_features` / `fit_gmst`: two-timescale forcing responses → ridge regression to global-mean temperature.
* `fit_patterns`: per-cell, per-month regression slopes of monthly means on forced global temperature.
* `template_draws`: stratified kernel sampling of template years for each target year.
""")
emu = open(f'{SRC}/emulator.py').read().split('"""', 2)[2].split('def emulate_indices')[0].replace('cc.', '')
code(strip_imports(emu, [r'^from __future__', r'^import numpy', r'^import climx_core']))

md("""
<a id="caches-code"></a>
## 9. Native caches

Compact land-only caches keep the data small: temperatures are stored as int16 with 0.005 K steps, and precipitation
as float16 in mm/day. `emulate_template_major` loads each template year **once** and applies it to every
(target year, member) pair that drew it. That keeps disk reads at about one pass over the pool, whatever $M$ is.
""")
fr = open(f'{SRC}/fullres.py').read().split('"""', 2)[2].replace('cc.', '')
code(strip_imports(fr, [r'^from __future__', r'^import ', r'^from emulator']))

md("""
<a id="gmst"></a>
## 10. Forced global temperature

Annual global forcings come from the lite files: greenhouse-gas concentrations are global, and aerosol emissions are
area-weighted global means. Global-mean `tas` is taken from the lite daily fields, which is accurate for a global mean.
The model is fitted on the historical run and all three training SSPs, then driven with the SSP2-4.5 forcings.
""")
lite = open(f'{SRC}/lite_data.py').read()
code(lite[lite.find('def load_forcings'):] + '''

def lite_gmst():
    """Annual cos-lat weighted global-mean tas from the lite files (hist 1850-2014 and each training SSP)."""
    P = LITE + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
    def g(name):
        h = h5py.File(P + name + '.nc', 'r'); lat = h['lat'][:]
        w = np.repeat(np.cos(np.deg2rad(lat)), h['tas'].shape[3]); w /= w.sum()
        a = h['tas'][0].reshape(h['tas'].shape[1], -1) @ w
        n = int(np.ceil(len(a) / 365))
        return np.array([a[365 * k:365 * (k + 1)].mean() for k in range(n)])
    out = {'hist': np.concatenate([g('hist_train_1850_1931'), g('hist_train_1932_2014')])}
    for s in ['ssp126', 'ssp370', 'ssp585']:
        out[s] = g('train_' + s)
    return out

t = time.time()
F = load_forcings(LITE + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_')
G = lite_gmst()
SSPS = ['ssp126', 'ssp370', 'ssp585']
feats = {s: forcing_features(F['hist'], F[s]) for s in SSPS + ['ssp245']}
model = fit_gmst([feats['ssp126'][:165]] + [feats[s][165:] for s in SSPS], [G['hist']] + [G[s] for s in SSPS])
g_hist = model(feats['ssp126'][:165]); g_tr = {s: model(feats[s][165:]) for s in SSPS}
gT = model(feats['ssp245'][165:])
if RESID_WIN > 0:   # common residual of the forced model in the training SSPs (same code as src/run_pipeline.py)
    r = np.mean([G[s] - g_tr[s] for s in SSPS], axis=0)
    k = np.ones(RESID_WIN) / RESID_WIN
    rs = np.convolve(np.pad(r, RESID_WIN // 2, mode='edge'), k, mode='same')[RESID_WIN // 2: RESID_WIN // 2 + len(r)]
    gT = gT + rs; g_tr = {s: g_tr[s] + rs for s in SSPS}
    print('residual correction: 2015-34 %+.3f K, 2081-2100 %+.3f K' % (rs[:20].mean(), rs[-20:].mean()))
TIMINGS['gmst_s'] = round(time.time() - t)
print('forced GMST SSP2-4.5: 2015 %.2f K | 2050 %.2f K | 2100 %.2f K' % (gT[0], gT[35], gT[-1]))
for s in SSPS:
    print(f'  in-sample rmse {s}: {np.sqrt(np.mean((g_tr[s] - G[s]) ** 2)):.3f} K')
''')
code("""
fig, ax = plt.subplots(figsize=(10, 4))
yh, yf = np.arange(1850, 2015), np.arange(2015, 2101)
ax.plot(yh, G['hist'], color='0.6', lw=0.8, label='historical (actual)')
ax.plot(yh, g_hist, color='k', lw=1.5, label='historical (forced)')
for s, c in zip(SSPS, ['tab:blue', 'tab:orange', 'tab:red']):
    ax.plot(yf, G[s], color=c, lw=0.8, alpha=0.5)
    ax.plot(yf, g_tr[s], color=c, lw=1.5, label=f'{s} (forced; thin = actual)')
ax.plot(yf, gT, color='tab:green', lw=2.5, label='ssp245 (forced, target)')
ax.set_ylabel('global-mean tas [K]'); ax.set_title('Forced global temperature: training scenarios and SSP2-4.5 target')
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3); plt.show()
""")

md("""
<a id="load"></a>
## 11. Load caches and percentile thresholds

Attached cache files are symlinked, not copied, so no working disk is used. Missing caches are built from the
full-resolution NetCDF files (fallback). The TX90p, TN10p and R95p thresholds use the 1961–1990 base period of the
historical run, as the official code does.
""")
code("""
TAGS = {'hist': 'hist_train_1932_2014', 'ssp126': 'train_ssp126', 'ssp370': 'train_ssp370', 'ssp585': 'train_ssp585'}
VARS4 = ['tasmax', 'tasmin', 'tas', 'pr']
t = time.time()
for tag, fname in TAGS.items():
    files = [f'{tag}_{v}.npy' for v in VARS4] + [f'{tag}_mm.npz']
    hits = {f: find(f, required=False) for f in files}
    if all(hits.values()):
        for f, p in hits.items():
            dst = f'{CACHE}/{f}'
            if not os.path.exists(dst):
                os.symlink(p, dst)
        log('attached cache', tag)
    elif not os.path.exists(f'{CACHE}/{tag}_mm.npz'):
        assert FULL, f'no cache for {tag} and no full-resolution data attached (see "How to run")'
        log('building cache', tag, '(fallback)')
        build_cache(f'{FULL}/NorESM2-MM_r1i1p1f1_with_forcing_{fname}.nc', CACHE, tag, LAND, log=lambda *a: None)
caches = {t_: Cache(CACHE, t_) for t_ in TAGS}
for t_, c in caches.items():
    assert c.a['tas'].shape[1] == len(LAND), f'{t_}: cache has {c.a["tas"].shape[1]} cells, expected {len(LAND)}'
    print(f'{t_:7s} days {c.T:6d}  years {len(c.ylen):3d}  cells {c.a["tas"].shape[1]}')
TIMINGS['caches_s'] = round(time.time() - t)

t = time.time()
HIST0 = 1932                       # first year of the historical cache
thr = thresholds(caches['hist'], HIST0)
TIMINGS['thresholds_s'] = round(time.time() - t)
log('thresholds (1961-1990 base)', {k: v.shape for k, v in thr.items()})
""")

md("""
<a id="pool"></a>
## 12. Template pool, patterns and draws

The pool holds every complete 365-day year of the historical cache (1932–2013) and of the three training SSPs.
The truncated last year of a scenario is excluded.
""")
code("""
pool, pg, pyear, pssp = [], [], [], []
pmm = {v: [] for v in VARS}
hc = caches['hist']
for yi in range(len(hc.ylen)):
    if hc.ylen[yi] == 365:
        gp = g_hist[HIST0 - 1850 + yi]
        pool.append((hc, yi, gp)); pg.append(gp); pyear.append(HIST0 + yi); pssp.append(False)
        for v in VARS: pmm[v].append(hc.mm[v][yi])
for s in SSPS:
    c = caches[s]
    for yi in range(len(c.ylen)):
        if c.ylen[yi] == 365:
            pool.append((c, yi, g_tr[s][yi])); pg.append(g_tr[s][yi]); pyear.append(2015 + yi); pssp.append(True)
            for v in VARS: pmm[v].append(c.mm[v][yi])
pg = np.array(pg)
slopes = {k: np.ascontiguousarray(v, np.float32) for k, v in fit_patterns({v: np.stack(pmm[v]) for v in VARS}, pg).items()}

class PoolView:            # the attributes template_draws needs
    g, year, is_ssp = pg, np.array(pyear), np.array(pssp)

YEARS = np.arange(2015, 2101)
share = (lambda y: SAME_SHARE * np.exp(-(y - 2015) / SAME_TAU)) if SAME_SHARE > 0 else None
draws = template_draws(PoolView, gT, YEARS, M, BW, np.random.default_rng(SEED), share, SAME_MAX, tilt=TILT, tilt_lam=TILT_LAM)
print(f'pool {len(pool)} templates (forced GMST {pg.min():.2f}..{pg.max():.2f} K) | {len(np.unique(draws))} distinct templates drawn | M={M}')
assert gT.max() <= pg.max() + 2 * BW and gT.min() >= pg.min() - 2 * BW, 'target outside template range'
""")
code("""
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.scatter(np.repeat(YEARS, M), pg[draws.ravel()], s=1, alpha=0.05, color='tab:blue', label='drawn template GMST')
ax.plot(YEARS, gT, color='tab:green', lw=2, label='target forced GMST')
ax.set_ylabel('forced GMST [K]'); ax.set_title('Template draws per target year'); ax.legend(); ax.grid(alpha=0.3); plt.show()
""")

md("""
<a id="emulate"></a>
## 13. Emulation

For each template year: decode its daily fields once, apply the pattern-scaled delta for every target year that drew
it, compute the 15 indices and add them to a running sum. Dividing by $M$ gives the unweighted mean over members.
This is the longest step.
""")
code("""
t = time.time()
TARGET_YLEN = [365] * 85 + [364]          # noleap calendar; the 2100 file ends on day 364
pred = emulate_template_major(pool, draws, gT, TARGET_YLEN, slopes, thr, log=log, t_shrink=T_SHRINK)   # logs every 20 templates
TIMINGS['emulation_s'] = round(time.time() - t)
log('emulated indices', pred.shape, f'in {TIMINGS["emulation_s"]} s')
assert np.isfinite(pred).all(), 'non-finite index values'
""")

md("""
<a id="submission"></a>
## 14. Submission and checks

Land cells come from the emulator. Ocean rows, which are not scored, keep the sample climatology. The row order and
columns are taken from `sample_submission.parquet` and checked.
""")
code("""
IDX = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
sample = pd.read_parquet(SAMPLE)
assert len(sample) == 86 * 192 * 288 and list(sample.columns) == ['row_id'] + IDX
assert (sample['row_id'].values == np.arange(len(sample))).all()
out = {'row_id': sample['row_id'].values}
for i, k in enumerate(IDX):
    base = sample[k].values.astype(np.float32).reshape(86, -1).copy()
    base[:, LAND] = pred[:, i]
    out[k] = base.ravel()
sub = pd.DataFrame(out)[list(sample.columns)]
assert sub.shape == sample.shape and np.isfinite(sub[IDX].values).all()
sub.to_parquet(f'{WORK}/submission.parquet', index=False)
log('wrote', f'{WORK}/submission.parquet', sub.shape)

# side-by-side with the sample climatology on land cells (2015-2100 mean)
land_mean = lambda col: float(col.reshape(86, -1)[:, LAND].mean())
pd.DataFrame({k: {'emulator (land mean)': land_mean(sub[k].values), 'sample climatology (land mean)': land_mean(sample[k].values)}
              for k in IDX}).T.round(4)
""")

md("""
<a id="plots"></a>
## 15. Sanity plots

These are qualitative checks: the land-mean index trajectories should follow the forced warming, and the change maps
should show the expected large-scale patterns. Examples are stronger warm extremes over high latitudes and
continents, and fewer frost days where winters warm.
""")
code("""
def grid(a):                                 # land-cell vector -> 192x288 map with NaN ocean
    g = np.full(192 * 288, np.nan, np.float32); g[LAND] = a
    return g.reshape(192, 288)
w = np.cos(np.deg2rad(LAT)).repeat(288)[LAND]; w /= w.sum()
fig, axs = plt.subplots(3, 5, figsize=(16, 7), sharex=True)
for i, (k, ax) in enumerate(zip(IDX, axs.ravel())):
    ax.plot(YEARS, pred[:, i] @ w, color='tab:green'); ax.set_title(k, fontsize=9); ax.grid(alpha=0.3)
fig.suptitle('Land-mean (cos-lat weighted) emulated indices, SSP2-4.5'); plt.tight_layout(); plt.show()

fig, axs = plt.subplots(1, 3, figsize=(16, 3.6))
for ax, k in zip(axs, ['TXx', 'FD', 'Rx5day']):
    i = IDX.index(k)
    d = grid(pred[-20:, i].mean(0) - pred[:20, i].mean(0))
    v = np.nanpercentile(np.abs(d), 98)
    im = ax.imshow(d, origin='lower', cmap='RdBu_r', vmin=-v, vmax=v, extent=[0, 360, -90, 90])
    ax.set_title(f'{k}: 2081-2100 minus 2015-2034'); plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.show()
""")

md("""
<a id="runinfo"></a>
## 16. Run record

`run_info.json` stores the settings, input paths, library versions and step timings next to the submission, so the
run can be audited and reproduced.
""")
code("""
TIMINGS['total_s'] = round(time.time() - T0)
info = dict(settings=dict(M=M, bw=BW, same_share=SAME_SHARE, same_tau=SAME_TAU, same_max=SAME_MAX, t_shrink=T_SHRINK, resid_win=RESID_WIN, tilt=TILT, tilt_lam=TILT_LAM,
                          seed=SEED, smoke=SMOKE),
            pool_templates=len(pool), distinct_drawn=int(len(np.unique(draws))), land_cells=int(len(LAND)),
            gmst_ssp245=dict(y2015=float(gT[0]), y2050=float(gT[35]), y2100=float(gT[-1])),
            inputs=dict(lite=LITE, sample=SAMPLE, full=FULL, cache=CACHE),
            versions=dict(python=platform.python_version(), numpy=np.__version__, numba=nb.__version__,
                          pandas=pd.__version__, h5py=h5py.__version__),
            timings_s=TIMINGS)
json.dump(info, open(f'{WORK}/run_info.json', 'w'), indent=1)
print(json.dumps(info, indent=1))
""")

md("""
<a id="credits"></a>
## 17. Limitations, credits and references

**Limitations**
* The deltas are linear in forced global temperature per cell and month. Changes in variability or in the shape of the
  daily distribution come only from the choice of templates, not from an explicit model.
* SSP2-4.5 sits between the training scenarios, so templates at every warming level exist. Scenarios outside the
  training range (SSP1-2.6-like) are harder, as the validation shows.
* Weather templates are reused across target years. Members within a year are distinct draws, but the same historical
  year can appear in several target years.

**Credits**
* Organisers' [ClimX repository](https://github.com/IPL-UV/ClimX) (MIT): metric definition and AR6 mask; index definitions in `src/indices_xclim.py`.
* [`dtdoww/climx-full-resolution-data`](https://www.kaggle.com/datasets/dtdoww/climx-full-resolution-data): Kaggle mirror of the full-resolution data.
* Native historical weather plus large-scale deltas was shown publicly in [Hanh Tran's baseline](https://www.kaggle.com/code/honghanhhh/climx-baseline-lb-0-03368).
  Native analog sampling by forced global temperature was discussed in Arsen's write-ups.

**References**
* Seland et al. (2020), *Overview of the Norwegian Earth System Model (NorESM2)*, GMD 13, 6165–6200.
* Zhang et al. (2011), *Indices for monitoring changes in extremes based on daily temperature and precipitation data*, WIREs Clim. Change 2, 851–870 (ETCCDI).
* Myhre et al. (1998), *New estimates of radiative forcing due to well mixed greenhouse gases*, GRL 25, 2715–2718.
* Tebaldi & Arblaster (2014), *Pattern scaling: its strengths and limitations*, Climatic Change 122, 459–471.

**License:** the code in this notebook is released under the Apache License 2.0.
""")

nb_ = dict(cells=cells,
           metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                         language_info=dict(name='python', version='3.11')),
           nbformat=4, nbformat_minor=5)
json.dump(nb_, open(OUT, 'w'), indent=1)
print('wrote', OUT, len(cells), 'cells', '| M', M_DEF, 'bw', BW_DEF, 'same_share', SAME_DEF, 't_shrink', SHRINK_DEF, 'resid_win', RESID_DEF, 'tilt', TILT_DEF, 'tilt_lam', TILT_LAM_DEF)
