import sys, itertools
sys.path.insert(0, '/Volumes/pics/kaggle/climx/src')
import numpy as np, h5py
from scipy.signal import savgol_filter
import climx_core as cc
from lite_data import load_forcings, LITE, FILES

F = load_forcings()
# gmst from lite tas only
def gm(name):
    h = h5py.File(LITE + FILES[name] + '.nc', 'r'); lat = h['lat'][:]
    w = np.cos(np.deg2rad(lat)); w = np.repeat(w, 18) / (w.sum() * 18)
    a = h['tas'][0].reshape(h['tas'].shape[1], -1) @ w
    return a
hist = np.concatenate([gm('hist1'), gm('hist2')])
def ann(a, n):
    out = []; s = 0
    for k in range(n):
        L = 364 if k == n - 1 else 365
        out.append(a[s:s + L].mean()); s += L
    return np.array(out)
G = {'hist': ann(hist, 165)}
for s in ['ssp126', 'ssp370', 'ssp585']:
    G[s] = ann(gm(s), 86)
SSP = ['ssp126', 'ssp370', 'ssp585']
smooth = {s: savgol_filter(np.concatenate([G['hist'], G[s]]), 31, 2)[165:] for s in SSP}
print('internal var std (ssp detrended):', {s: round(float(np.std(G[s] - smooth[s])), 3) for s in SSP})

def feats(s, tf, ts, ta, use_cfc, aer):
    cat = {k: np.concatenate([F['hist'][k], F[s][k]]) for k in ['co2', 'ch4', 'n2o', 'so2', 'cfc11', 'cfc12', 'bc']}
    Fg = cc.erf_ghg(cat['co2'], cat['ch4'], cat['n2o'])
    if use_cfc:
        Fg = Fg + 0.25 * (cat['cfc11'] * 1e9) + 0.32 * (cat['cfc12'] * 1e9)
    cols = [cc.two_box(Fg, tf, ts)]
    if aer:
        so2 = cat['so2'] / F['hist']['so2'].max()
        cols.append(cc.two_box(so2, ta, ts)[:, :1] if aer == 1 else cc.two_box(so2, ta, ts))
    return np.column_stack(cols)

def evaluate(tf, ts, ta, use_cfc, aer, lam):
    errs = {}
    for tgt in SSP:
        tr = [s for s in SSP if s != tgt]
        X = [feats(tr[0], tf, ts, ta, use_cfc, aer)[:165]] + [feats(s, tf, ts, ta, use_cfc, aer)[165:] for s in tr]
        y = [G['hist']] + [G[s] for s in tr]
        m = __import__('emulator').fit_gmst(X, y, lam)
        p = m(feats(tgt, tf, ts, ta, use_cfc, aer)[165:])
        errs[tgt] = np.sqrt(np.mean((p - smooth[tgt]) ** 2))
    return errs

res = []
for tf, ts, ta, cfc, aer, lam in itertools.product([2, 4, 8], [30, 100, 300], [1, 4], [0, 1], [0, 1, 2], [1e-3]):
    e = evaluate(tf, ts, ta, cfc, aer, lam)
    res.append((e['ssp126'] + e['ssp370'], tf, ts, ta, cfc, aer, e))
res.sort(key=lambda r: r[0])
for r in res[:10]:
    print(r[1:6], {k: round(float(v), 3) for k, v in r[6].items()})
print('worst', res[-1][1:6], {k: round(float(v), 3) for k, v in res[-1][6].items()})
