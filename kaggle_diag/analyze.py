"""Decompose native LOSO error per index (diagnostic only: nothing here is applied to a submission).

    python kaggle_diag/analyze.py kaggle_diag/out/diag_ssp370_M200_bw0.5_pr1.0.npz [other.npz ...]

Per index (official region-wise nNSE, see climx_core.rnnse):
  score      the emulator as validated
  -bias      same, with each cell's 86-year mean offset removed  -> how much is lost to mean-level error
  fit(pred)  truth ~ a + b*pred per cell (in-sample)             -> right shape, wrong amplitude/offset?
  fit(gT)    truth ~ a + b*gT per cell (in-sample, optimistic)   -> rough ceiling of a linear forced signal
  corr       cos-lat weighted mean correlation of pred and truth anomalies
  amp        weighted median of std(pred trend) / std(truth fitted on gT)  (>1: deltas too strong)
  bias/sd    weighted mean |bias| / std(truth)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import climx_core as cc


def per_cell_fit(y, x):
    """OLS of y (T, C) on x (T,) or (T, C), per cell, in-sample prediction."""
    if x.ndim == 1:
        x = np.broadcast_to(x[:, None], y.shape)
    xm, ym = x.mean(0), y.mean(0)
    sxx = ((x - xm) ** 2).sum(0); sxy = ((x - xm) * (y - ym)).sum(0)
    b = np.where(sxx > 0, sxy / np.where(sxx > 0, sxx, 1), 0.0)
    return ym + b * (x - xm)


def analyze(path):
    z = np.load(path)
    pred, truth, gT = z['pred'].astype(np.float64), z['truth'].astype(np.float64), z['gT']
    land, mask2d, lats = z['land_idx'], z['mask2d'], z['lats']
    cfg = json.loads(str(z['config']))
    w = np.cos(np.deg2rad(lats)).repeat(mask2d.shape[1])[land]

    def score(p, t):
        def g(a):
            o = np.full((a.shape[0], mask2d.size), np.nan); o[:, land] = a
            return o.reshape(a.shape[0], *mask2d.shape)
        return cc.rnnse(g(t), g(p), mask2d, lats)

    rows = []
    for i, k in enumerate(cc.IDX):
        p, t = pred[:, i], truth[:, i]
        ok = (t.var(0) > 1e-6) & np.isfinite(p).all(0) & np.isfinite(t).all(0)
        bias = p.mean(0) - t.mean(0)
        pa, ta = p - p.mean(0), t - t.mean(0)
        corr = (pa * ta).sum(0) / np.sqrt((pa ** 2).sum(0) * (ta ** 2).sum(0) + 1e-30)
        tfit = per_cell_fit(t, gT)
        amp = pa.std(0) / np.maximum(tfit.std(0), 1e-12)
        ww = w[ok]
        med_amp = float(np.interp(0.5, np.cumsum(ww[np.argsort(amp[ok])]) / ww.sum(), np.sort(amp[ok])))
        rows.append(dict(index=k, score=score(p, t), nobias=score(p - bias, t), fit_pred=score(per_cell_fit(t, p), t),
                         fit_gT=score(tfit, t), corr=float(np.average(corr[ok], weights=ww)), amp=med_amp,
                         bias_sd=float(np.average(np.abs(bias[ok]) / np.sqrt(t.var(0)[ok]), weights=ww))))
    return cfg, rows


for path in sys.argv[1:]:
    cfg, rows = analyze(path)
    print(f"\n{os.path.basename(path)}  target={cfg['target']} M={cfg['M']} bw={cfg['bw']} pr_scale={cfg.get('pr_scale', 1.0)}  "
          f"score={cfg['score']:.4f}")
    print(f"{'index':7s} {'score':>7s} {'-bias':>7s} {'fit(pred)':>9s} {'fit(gT)':>8s} {'corr':>6s} {'amp':>6s} {'bias/sd':>7s}")
    for r in rows:
        print(f"{r['index']:7s} {r['score']:7.3f} {r['nobias']:7.3f} {r['fit_pred']:9.3f} {r['fit_gT']:8.3f} "
              f"{r['corr']:6.3f} {r['amp']:6.2f} {r['bias_sd']:7.3f}")
    m = lambda key, sel: np.mean([r[key] for r in rows if r['index'] in sel])
    PR = ['Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
    print(f"precip mean: score {m('score', PR):.3f} | -bias {m('nobias', PR):.3f} | fit(pred) {m('fit_pred', PR):.3f} | "
          f"fit(gT) {m('fit_gT', PR):.3f}")
