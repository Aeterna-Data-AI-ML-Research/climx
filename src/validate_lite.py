"""Leave-one-scenario-out validation of the analog emulator on the lite grid (proxy metric)."""
import sys, json, time, itertools
sys.path.insert(0, '/Volumes/pics/kaggle/climx/src')
sys.path.insert(0, '/Volumes/pics/kaggle/climx/ref')
import numpy as np
import climx_core as cc
import emulator as em
from lite_data import load_scenarios, load_forcings
import rnNSE

t0 = time.time()
D = load_scenarios(); F = load_forcings()
C = D['hist']['tas'].shape[1]
lat = D['hist']['lat']
# lite region mask: majority region of each 16x16 block (land if >=50% land)
fm, flat = rnNSE._decode_mask()
lm = np.full((12, 18), -1, np.int16)
for i in range(12):
    for j in range(18):
        b = fm[16 * i:16 * i + 16, 16 * j:16 * j + 16].ravel()
        land = b[b >= 0]
        if len(land) >= 128:
            lm[i, j] = np.bincount(land).argmax()

# thresholds from hist 1961-1990
h = D['hist']; i0 = (1961 - 1850) * 365; i1 = (1991 - 1850) * 365
doy = np.tile(np.arange(365), 30)
thr = dict(tx90=cc.percentile_doy(h['tasmax'][i0:i1], doy, 90), tn10=cc.percentile_doy(h['tasmin'][i0:i1], doy, 10),
           pr95=cc.percentile_doy(h['pr'][i0:i1], doy, 95))

# truth indices + annual gmst
w = np.repeat(np.cos(np.deg2rad(lat)), 18); w /= w.sum()
truth, gmst = {}, {}
for s, d in D.items():
    truth[s] = cc.series_indices(d['tasmax'], d['tasmin'], d['tas'], d['pr'], d['ylen'], thr)
    a = d['tas'] @ w
    o = np.cumsum([0] + d['ylen'])
    gmst[s] = np.array([a[o[k]:o[k + 1]].mean() for k in range(len(d['ylen']))])
mm = {s: {v: em.monthly_means(D[s][v], D[s]['ylen']) for v in ['tasmax', 'tasmin', 'tas', 'pr']} for s in D}
for s in D:
    for v in ['tasmax', 'tasmin', 'tas']:
        mm[s][v + '_sd'] = em.monthly_std(D[s][v], D[s]['ylen'])
print(f'prep {time.time() - t0:.1f}s', flush=True)

SSPS = ['ssp126', 'ssp370', 'ssp585']


def run_fold(target, cfg, seed=0):
    train = [s for s in SSPS if s != target]
    feats = {s: em.forcing_features(F['hist'], F[s]) for s in SSPS + ['ssp245']}
    Xl = [feats[s][:165] for s in train[:1]] + [feats[s][165:] for s in train]
    yl = [gmst['hist']] + [gmst[s] for s in train]
    model = fit_gmst = em.fit_gmst(Xl, yl, cfg.get('lam', 1e-3))
    g_hist = model(feats[train[0]][:165]); g_tr = {s: model(feats[s][165:]) for s in train}
    gT = model(feats[target][165:])
    if cfg.get('oracle'):
        from scipy.signal import savgol_filter
        gT = savgol_filter(gmst[target], 31, 2)
    pool = em.Pool()
    hy0 = cfg.get('hist_from', 1850) - 1850
    pool.add('hist', {v: D['hist'][v][hy0 * 365:] for v in ['tasmax', 'tasmin', 'tas', 'pr']},
             D['hist']['years'][hy0:], D['hist']['ylen'][hy0:], g_hist[hy0:])
    for s in train:
        pool.add(s, D[s], D[s]['years'], D[s]['ylen'], g_tr[s])
    # patterns from pool monthly means
    pmm = {v: np.concatenate([mm['hist'][v][hy0:]] + [mm[s][v] for s in train]) for v in mm['hist']}
    pg = np.concatenate([g_hist[hy0:]] + [g_tr[s] for s in train])
    slopes = em.fit_patterns(pmm, pg)
    # monthly means of every pool item (for variance scaling), aligned with pool.items order
    tmm = {v: np.concatenate([mm['hist'][v][hy0:][np.array(D['hist']['ylen'][hy0:]) == 365]] +
                             [mm[s][v][np.array(D[s]['ylen']) == 365] for s in train]) for v in ['tasmax', 'tasmin', 'tas']}
    rng = np.random.default_rng(seed)
    sy = cfg.get('same_share', 0.0)
    share = (lambda y: sy * np.exp(-(y - 2015) / cfg.get('same_tau', 2.0))) if sy > 0 else None
    draws = em.template_draws(pool, gT, np.arange(2015, 2101), cfg['M'], cfg['bw'], rng, share, cfg.get('same_max', 2020))
    if cfg.get('aer'):
        a_all = {s: feats[s][:, 2] for s in SSPS}
        aH = feats[train[0]][:165, 2]
        aP = np.concatenate([aH[hy0:][np.array(D['hist']['ylen'][hy0:]) == 365]] + [a_all[s][165:][np.array(D[s]['ylen']) == 365] for s in train])
        aPfull = np.concatenate([aH[hy0:]] + [a_all[s][165:] for s in train])
        aT = a_all[target][165:]
        X = np.column_stack([pg - pg.mean(), aPfull - aPfull.mean()])
        sl2 = {}
        for v, mmv in pmm.items():
            x = np.log(mmv + 0.01) if v == 'pr' else mmv
            x = (x - x.mean(0)).reshape(len(pg), -1)
            B = np.linalg.lstsq(X, x, rcond=None)[0]
            sl2[v] = (B[0].reshape(12, -1), B[1].reshape(12, -1))
        Y = 86; acc = np.zeros((Y, 15, C))
        o = np.empty((15, C), np.float32)
        for t in range(Y):
            for r in range(cfg['M']):
                k = draws[t, r]; data, st, gP_, _, _ = pool.items[k]
                L = D[target]['ylen'][t]; mon = em.MONTH_OF_DOY[:L]
                dg = gT[t] - gP_; da = (aT[t] - aP[k]) * cfg['aer']
                f = {}
                for v in ['tasmax', 'tasmin', 'tas']:
                    f[v] = np.ascontiguousarray(data[v][st:st + L] + sl2[v][0][mon] * dg + sl2[v][1][mon] * da, np.float32)
                prr = np.ascontiguousarray(data['pr'][st:st + L] * np.exp(sl2['pr'][0][mon] * dg + sl2['pr'][1][mon] * da), np.float32)
                cc.indices_year(f['tasmax'], f['tasmin'], f['tas'], prr, np.zeros((4, C), np.float32), 0, 0, thr['tx90'], thr['tn10'], thr['pr95'], o)
                acc[t] += o
        pred = (acc / cfg['M']).astype(np.float32)
    else:
      pred = em.emulate_indices(pool, draws, gT, D[target]['ylen'], slopes, thr, delta_scale=cfg.get('dscale', 1.0), var_scale=cfg.get('vs', 0.0), tmpl_mm=tmm)
    gt = truth[target].reshape(86, 15, 12, 18); pr_ = pred.reshape(86, 15, 12, 18)
    s, per = cc.score_all(gt, pr_, lm, lat)
    gerr = np.sqrt(np.mean((gT - gmst[target]) ** 2))
    return s, per, gerr


if __name__ == '__main__':
    base = dict(tau_f=4.0, tau_s=150.0, M=40, bw=0.15, hist_from=1850)
    grid = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [base]
    for cfg in grid:
        cfg = {**base, **cfg}
        res = {}
        for tgt in ['ssp126', 'ssp370']:
            s, per, ge = run_fold(tgt, cfg)
            res[tgt] = (s, ge, per)
        mean = np.mean([res[t][0] for t in res])
        print(json.dumps(cfg), f"| mean {mean:.4f} | 126 {res['ssp126'][0]:.4f} (g {res['ssp126'][1]:.3f}) | 370 {res['ssp370'][0]:.4f} (g {res['ssp370'][1]:.3f})",
              '|', ' '.join(f'{k}:{v:.2f}' for k, v in zip(cc.IDX, res['ssp370'][2])), f'| {time.time() - t0:.0f}s', flush=True)
