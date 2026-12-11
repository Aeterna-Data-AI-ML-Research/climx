"""Assemble the Kaggle notebook from the tested source modules (src/*.py)."""
import json, re, sys, os
sys.path.insert(0, '/Volumes/pics/kaggle/climx/ref')
import rnNSE

SRC = '/Volumes/pics/kaggle/climx/src'
OUT = '/Volumes/pics/kaggle/climx/notebook/climx-native-analog-emulator.ipynb'
VAL = json.load(open('/Volumes/pics/kaggle/climx/notebook/validation.json')) if os.path.exists(
    '/Volumes/pics/kaggle/climx/notebook/validation.json') else {}


def strip_imports(code, drop):
    lines = []
    for l in code.splitlines():
        if any(re.match(p, l) for p in drop):
            continue
        lines.append(l)
    return '\n'.join(lines).strip() + '\n'


cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip()))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip()))

val_rows = VAL.get('table_md', '_(filled after native validation)_')

md(f"""
# ClimX | Native-grid analog emulator: forced global warming + real daily weather

**Rule-compliant daily-field emulator on the native 192×288 grid.** No index-map blending, no direct index prediction, no external data.

**How it works**
1. **Forced global temperature.** Two-timescale (fast/slow) responses of greenhouse-gas forcing (CO₂, CH₄, N₂O, CFCs) and of global SO₂ emissions → ridge regression to annual global-mean `tas`. Timescales chosen by leave-one-scenario-out error.
2. **Weather templates.** Real NorESM2-MM daily years (historical 1932–2013 + training SSPs) are the source of daily weather. For each target year, members are drawn with Gaussian weights on the distance between the template's forced global temperature and the target's.
3. **Pattern-scaled delta.** Per land cell and calendar month, the slope of monthly mean `tasmax / tasmin / tas` (additive) and log `pr` (multiplicative) against forced global temperature moves each template to the target warming level.
4. **Indices.** The 15 ETCCDI indices are computed **from each member's daily fields** with a numba re-implementation of the organisers' `src/indices_xclim.py`. It matches the official xclim code on all 15 indices (float32 rounding only). The submission is the **plain unweighted mean over members**, which is the only aggregation the rules allow.

**Validation.** Leave-one-scenario-out on the native grid (target scenario excluded from every fit and from the template pool), scored with the official region-wise nNSE:

{val_rows}

**Data.** Attach the competition (`climx-main-track`, for forcings, the lite files used for global means, and the sample submission) and the full-resolution mirror of the organisers' data: [`dtdoww/climx-full-resolution-data`](https://www.kaggle.com/datasets/dtdoww/climx-full-resolution-data). Only land cells (scored by the metric) are emulated; ocean rows keep the sample-submission climatology.

Credits: the AR6 mask and metric definition come from the organisers' MIT-licensed [ClimX repository](https://github.com/IPL-UV/ClimX). The idea of native historical weather plus large-scale deltas was popularised publicly by [Hanh Tran's baseline](https://www.kaggle.com/code/honghanhhh/climx-baseline-lb-0-03368).
""")

code(f"""
import os, glob, time, json, shutil
import numpy as np, pandas as pd, h5py
import numba as nb

T0 = time.time()
def log(*a): print(f'[{{time.time()-T0:7.0f}}s]', *a, flush=True)

INPUT = os.environ.get('CLIMX_INPUT', '/kaggle/input')
WORK = os.environ.get('CLIMX_WORK', '/kaggle/working')
def find(pattern):
    hits = sorted(glob.glob(f'{{INPUT}}/**/{{pattern}}', recursive=True))
    assert hits, pattern
    return hits[0]

FULL = os.path.dirname(find('NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc'))
LITE = os.path.dirname(find('NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_forcings_all.nc'))
SAMPLE = find('sample_submission.parquet')
CACHE = os.environ.get('CLIMX_CACHE', '/tmp/climx_cache')          # ~28 GB of int16/float16 land-cell caches
os.makedirs(CACHE, exist_ok=True)
print(FULL, LITE, SAMPLE, sep='\\n')
print('free disk /tmp: %.0f GB' % (shutil.disk_usage('/tmp').free / 1e9))

# ---- settings (chosen by native leave-one-scenario-out validation, never by the leaderboard)
M = {VAL.get('M', 200)}          # members (realizations)
BW = {VAL.get('bw', 0.5)}        # kernel width on forced global temperature [K]
SEED = 0
""")

md("## 1. AR6 land-region mask (from the official metric, MIT)")
rle = rnNSE._MASK_RLE
code("_MASK_RLE = " + repr(rle) + """
mask2d = np.repeat(np.array([v for v, _ in _MASK_RLE], np.int16), np.array([c for _, c in _MASK_RLE])).reshape(192, 288)
LAND = np.where(mask2d.ravel() >= 0)[0]
print('land cells', len(LAND), 'regions', len(np.unique(mask2d[mask2d >= 0])))
""")

md("## 2. Index engine (numba), verified against the official `indices_xclim.py`")
core = open(f'{SRC}/climx_core.py').read()
core = core.split('# ----------------------------------------------------------------------------- metric')[0] + \
    '# ----------------------------------------------------------------------------- forcing\n' + \
    core.split('# ----------------------------------------------------------------------------- forcing -> GMST')[1]
code(strip_imports(core.split('"""', 2)[2], [r'^from __future__', r'^import numpy', r'^import numba']))

md("## 3. Emulator: forced global temperature, patterns, template draws")
emu = open(f'{SRC}/emulator.py').read().split('"""', 2)[2]
emu = emu.split('def emulate_indices')[0]
emu = emu.replace('cc.', '')
code(strip_imports(emu, [r'^from __future__', r'^import numpy', r'^import climx_core']))

md("## 4. Native data: land-cell caches and template-major emulation")
fr = open(f'{SRC}/fullres.py').read().split('"""', 2)[2].replace('cc.', '')
code(strip_imports(fr, [r'^from __future__', r'^import ', r'^from emulator']))

md("## 5. Forcings and global-mean temperature (lite files)")
lite = open(f'{SRC}/lite_data.py').read()
lf = lite[lite.find('def load_forcings'):]
code(lf + '''

def lite_gmst():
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

F = load_forcings(LITE + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_')
G = lite_gmst()
SSPS = ['ssp126', 'ssp370', 'ssp585']
feats = {s: forcing_features(F['hist'], F[s]) for s in SSPS + ['ssp245']}
model = fit_gmst([feats['ssp126'][:165]] + [feats[s][165:] for s in SSPS], [G['hist']] + [G[s] for s in SSPS])
g_hist = model(feats['ssp126'][:165]); g_tr = {s: model(feats[s][165:]) for s in SSPS}
gT = model(feats['ssp245'][165:])
print('forced GMST SSP2-4.5: 2015 %.2f K, 2050 %.2f K, 2100 %.2f K' % (gT[0], gT[35], gT[-1]))
''')

md("## 6. Build caches (streams each NetCDF once; land cells only)")
code("""
SRC = {'hist': 'hist_train_1932_2014', 'ssp126': 'train_ssp126', 'ssp370': 'train_ssp370', 'ssp585': 'train_ssp585'}
for tag, f in SRC.items():
    if not os.path.exists(f'{CACHE}/{tag}_mm.npz'):
        build_cache(f'{FULL}/NorESM2-MM_r1i1p1f1_with_forcing_{f}.nc', CACHE, tag, LAND, log=lambda *a: None)
        log('cached', tag)
caches = {t: Cache(CACHE, t) for t in SRC}
thr = thresholds(caches['hist'], 1932)
log('thresholds (1961-1990 base)')
""")

md("## 7. Template pool, patterns, draws and emulation")
code("""
HIST0 = 1932
pool, pg, pmm, pyear, pssp = [], [], {v: [] for v in VARS}, [], []
hc = caches['hist']
for yi in range(len(hc.ylen)):
    if hc.ylen[yi] == 365:
        gp = g_hist[HIST0 - 1850 + yi]; pool.append((hc, yi, gp)); pg.append(gp); pyear.append(HIST0 + yi); pssp.append(False)
        for v in VARS: pmm[v].append(hc.mm[v][yi])
for s in SSPS:
    c = caches[s]
    for yi in range(len(c.ylen)):
        if c.ylen[yi] == 365:
            pool.append((c, yi, g_tr[s][yi])); pg.append(g_tr[s][yi]); pyear.append(2015 + yi); pssp.append(True)
            for v in VARS: pmm[v].append(c.mm[v][yi])
pg = np.array(pg)
slopes = {k: np.ascontiguousarray(v, np.float32) for k, v in fit_patterns({v: np.stack(pmm[v]) for v in VARS}, pg).items()}

class P: pass
P.g, P.year, P.is_ssp = pg, np.array(pyear), np.array(pssp)
draws = template_draws(P, gT, np.arange(2015, 2101), M, BW, np.random.default_rng(SEED))
log(f'pool {len(pool)} templates, M={M}')
pred = emulate_template_major(pool, draws, gT, [365] * 85 + [364], slopes, thr, log=lambda *a: None)
log('emulated', pred.shape)
""")

md("## 8. Submission (land cells from the emulator, ocean rows = sample climatology)")
code("""
IDX = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
sample = pd.read_parquet(SAMPLE)
out = {'row_id': sample['row_id'].values}
for i, k in enumerate(IDX):
    base = sample[k].values.astype(np.float32).reshape(86, -1).copy()
    base[:, LAND] = pred[:, i]
    out[k] = base.ravel()
sub = pd.DataFrame(out)[list(sample.columns)]
assert sub.shape == sample.shape and np.isfinite(sub[IDX].values).all()
sub.to_parquet(f'{WORK}/submission.parquet', index=False)
log('submission', sub.shape)
sub.describe().T[['mean', 'min', 'max']]
""")

nb_ = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                      language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
json.dump(nb_, open(OUT, 'w'), indent=1)
print('wrote', OUT, len(cells), 'cells')
