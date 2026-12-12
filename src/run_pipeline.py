"""End-to-end ClimX emulator on native (or lite) grid.

python run_pipeline.py --data DIR --prefix NorESM2-MM_r1i1p1f1_with_forcing_ --lite DIR_LITE --cache DIR
    --mode validate --target ssp370     # LOSO validation, prints rnNSE
    --mode final                         # SSP2-4.5 submission.parquet
"""
from __future__ import annotations

import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import climx_core as cc
import emulator as em
import fullres as fr
from lite_data import load_forcings

SSPS = ['ssp126', 'ssp370', 'ssp585']
SRC = {'hist': 'hist_train_1932_2014', 'ssp126': 'train_ssp126', 'ssp370': 'train_ssp370', 'ssp585': 'train_ssp585'}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def lite_gmst(lite_dir):
    """Annual global-mean tas from the lite files: hist 1850-2014 and each SSP."""
    import h5py
    P = lite_dir + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
    def g(name):
        h = h5py.File(P + name + '.nc', 'r'); lat = h['lat'][:]
        w = np.repeat(np.cos(np.deg2rad(lat)), h['tas'].shape[3]); w /= w.sum()
        a = h['tas'][0].reshape(h['tas'].shape[1], -1) @ w
        n = int(np.ceil(len(a) / 365))
        return np.array([a[365 * k:365 * (k + 1)].mean() for k in range(n)])
    out = {'hist': np.concatenate([g('hist_train_1850_1931'), g('hist_train_1932_2014')])}
    for s in SSPS:
        out[s] = g('train_' + s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--prefix', default='NorESM2-MM_r1i1p1f1_with_forcing_')
    ap.add_argument('--lite', required=True)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--mode', default='validate')
    ap.add_argument('--target', default='ssp370')
    ap.add_argument('--grid', default='full')  # full | lite
    ap.add_argument('--M', type=int, default=100)
    ap.add_argument('--bw', type=float, default=0.5)
    ap.add_argument('--same_share', type=float, default=0.0)
    ap.add_argument('--same_tau', type=float, default=3.0)
    ap.add_argument('--same_max', type=int, default=2022)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='submission.parquet')
    ap.add_argument('--sample', default=None)
    ap.add_argument('--delete_raw', action='store_true')
    ap.add_argument('--pr_scale', type=float, default=1.0)   # diagnostic: scale of the precipitation delta
    ap.add_argument('--save', default=None)                  # validate: save pred/truth indices (npz)
    ap.add_argument('--oracle_gmst', action='store_true')    # diagnostic only: target forced GMST = cubic fit of its actual GMST
    ap.add_argument('--patterns', default='g')               # g: slopes on forced GMST; ga: GMST + aerosol (SO2 response)
    ap.add_argument('--bw_a', type=float, default=0.0)       # >0: template kernel also on aerosol state
    ap.add_argument('--t_shrink', type=float, default=1.0)   # scale of the temperature deltas
    ap.add_argument('--gp_actual', type=float, default=0.0)  # template label = (1-a)*forced + a*actual annual GMST
    ap.add_argument('--hist_min', type=int, default=1932)    # first historical year allowed in the template pool
    ap.add_argument('--drop_volc', action='store_true')      # drop post-eruption years (Agung, El Chichon, Pinatubo)
    ap.add_argument('--shrink_tx', type=float, default=1.0)  # extra factor on tasmax deltas (on top of t_shrink)
    ap.add_argument('--shrink_tn', type=float, default=1.0)  # extra factor on tasmin deltas
    ap.add_argument('--inject', type=float, default=0.0)     # add this x training-SSP mean same-year monthly anomaly (temps)
    ap.add_argument('--inject_tau', type=float, default=3.0) #   decaying with this e-folding time [y]
    ap.add_argument('--inject_max', type=int, default=2022)  #   up to this year
    ap.add_argument('--inject_pr', type=float, default=0.0)  # same for log monthly precipitation
    ap.add_argument('--pr_gen', action='store_true')         # separate precipitation generator (own draws) for pr indices
    ap.add_argument('--pr_bw', type=float, default=0.0)      # its kernel width [K] (0: same as --bw)
    ap.add_argument('--pr_same', type=float, default=0.0)    # its same-year share (default none)
    ap.add_argument('--cresid_win', type=int, default=0)     # >0: per-cell low-frequency residual correction (training-SSP mean,
    ap.add_argument('--cresid', type=float, default=1.0)     #   monthly per cell, running mean over this many years) x this
    ap.add_argument('--cresid_pr', type=float, default=0.0)  #   same for log precipitation
    ap.add_argument('--stats_only', action='store_true')     # diagnostic: print kernel bias per year and exit
    ap.add_argument('--tilt_lam', type=float, default=20.0)  # cap on |tilt multiplier| [1/K]
    ap.add_argument('--kernel', default='gauss')             # gauss | epan | laplace (same variance)
    ap.add_argument('--hist_w', type=float, default=1.0)     # kernel weight multiplier for historical templates
    ap.add_argument('--quad', action='store_true')           # quadratic pattern scaling in forced GMST
    ap.add_argument('--daily', action='store_true')          # deltas interpolated from monthly to daily
    ap.add_argument('--vscale', type=float, default=0.0)     # >0: scale daily temperature anomalies by exp(vscale*beta_sd*dg)
    ap.add_argument('--tilt', type=int, default=0)           # 1: tilt kernel weights so mean template GMST == target; 2: also rate
    ap.add_argument('--bw_r', type=float, default=0.0)       # >0: kernel width on forced warming rate [K/decade]
    ap.add_argument('--center', type=float, default=0.0)     # remove this fraction of each template's monthly temperature anomaly
    ap.add_argument('--pr_center', type=float, default=0.0)  # same for log monthly precipitation
    ap.add_argument('--resid_win', type=int, default=0)      # >0: add the training SSPs' mean (actual - forced) GMST,
                                                             #     smoothed with this running window [y], to all SSP forced curves
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ref'))
    import rnNSE
    fmask, flats = rnNSE._decode_mask()
    if args.grid == 'full':
        mask2d, lats = fmask, flats
    else:  # lite proxy: majority land region of 16x16 blocks
        mask2d = np.full((12, 18), -1, np.int16)
        for i in range(12):
            for j in range(18):
                b = fmask[16 * i:16 * i + 16, 16 * j:16 * j + 16].ravel(); land = b[b >= 0]
                if len(land) >= 128:
                    mask2d[i, j] = np.bincount(land).argmax()
        lats = np.linspace(-82.93193717, 82.93193717, 12)
    land_idx = np.where(mask2d.ravel() >= 0)[0]
    C = len(land_idx)
    log(f'grid {mask2d.shape}, land cells {C}')

    # 1. caches
    need = ['hist'] + SSPS
    for tag in need:
        if not os.path.exists(f'{args.cache}/{tag}_mm.npz'):
            path = f'{args.data}/{args.prefix}{SRC[tag]}.nc'
            log('caching', path)
            fr.build_cache(path, args.cache, tag, land_idx, log=log)
    caches = {t: fr.Cache(args.cache, t) for t in need}
    HIST0 = 1932

    # 2. thresholds
    thr_path = f'{args.cache}/thr.npz'
    if os.path.exists(thr_path):
        thr = dict(np.load(thr_path))
    else:
        log('thresholds'); thr = fr.thresholds(caches['hist'], HIST0); np.savez(thr_path, **thr)

    # 3. GMST model (lite global means) - fit on non-target scenarios
    F = load_forcings(args.lite + '/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_')
    G = lite_gmst(args.lite)
    target = args.target if args.mode == 'validate' else 'ssp245'
    train = [s for s in SSPS if s != target]
    feats = {s: em.forcing_features(F['hist'], F[s]) for s in SSPS + ['ssp245']}
    model = em.fit_gmst([feats[train[0]][:165]] + [feats[s][165:] for s in train], [G['hist']] + [G[s] for s in train])
    g_hist = model(feats[train[0]][:165])  # 1850-2014
    gT = model(feats[target][165:])
    g_tr = {s: model(feats[s][165:]) for s in train}
    if args.resid_win > 0:      # common early-century residual of the forced model, from training SSPs only
        r = np.mean([G[s] - g_tr[s] for s in train], axis=0)
        k = np.ones(args.resid_win) / args.resid_win
        rs = np.convolve(np.pad(r, args.resid_win // 2, mode='edge'), k, mode='same')[args.resid_win // 2: args.resid_win // 2 + len(r)]
        gT = gT + rs
        g_tr = {s: g_tr[s] + rs for s in train}
        log(f'forced-model residual correction: 2015-34 mean {rs[:20].mean():+.3f} K, 2081-2100 {rs[-20:].mean():+.3f} K')
    rate = lambda h, x: 10 * np.gradient(np.concatenate([h, x]))[len(h):]       # forced warming rate [K/decade]
    r_hist = 10 * np.gradient(g_hist); rT = rate(g_hist, gT); r_tr = {s: rate(g_hist, g_tr[s]) for s in train}
    AER = 2                                        # forcing_features column: fast SO2 response (normalised)
    a_hist = feats[train[0]][:165, AER]; aT = feats[target][165:, AER]; a_tr = {s: feats[s][165:, AER] for s in train}
    if target in G:
        log(f'GMST rmse vs actual {np.sqrt(np.mean((gT - G[target]) ** 2)):.3f}')
    if args.oracle_gmst and target in G:
        tt = np.arange(len(G[target])); gT = np.polyval(np.polyfit(tt, G[target], 3), tt); log('ORACLE GMST (diagnostic)')

    # 4. pool + patterns
    pool, pg, pmm = [], [], {v: [] for v in fr.VARS}
    hc = caches['hist']
    VOLC = {1963, 1964, 1965, 1982, 1983, 1984, 1991, 1992, 1993}
    for yi in range(len(hc.ylen)):
        yr = HIST0 + yi
        if yr < args.hist_min or (args.drop_volc and yr in VOLC):
            continue
        if hc.ylen[yi] == 365:
            gp = (1 - args.gp_actual) * g_hist[HIST0 - 1850 + yi] + args.gp_actual * G['hist'][HIST0 - 1850 + yi]
            pool.append((hc, yi, gp, 'hist', HIST0 + yi, a_hist[HIST0 - 1850 + yi])); pg.append(gp)
            for v in fr.VARS: pmm[v].append(hc.mm[v][yi])
    for s in train:
        c = caches[s]
        for yi in range(len(c.ylen)):
            if c.ylen[yi] == 365:
                gp = (1 - args.gp_actual) * g_tr[s][yi] + args.gp_actual * G[s][yi]
                pool.append((c, yi, gp, s, 2015 + yi, a_tr[s][yi])); pg.append(gp)
                for v in fr.VARS: pmm[v].append(c.mm[v][yi])
    pg = np.array(pg)
    pa = np.array([p[5] for p in pool])
    prate = np.array([r_hist[p[4] - 1850] if p[3] == 'hist' else r_tr[p[3]][p[4] - 2015] for p in pool])
    log(f'forced warming rate [K/dec]: target 2015 {rT[0]:.2f} 2050 {rT[35]:.2f} 2090 {rT[75]:.2f}; pool range {prate.min():.2f}..{prate.max():.2f}')
    slopes_a = None
    if args.patterns == 'ga':
        sl = em.fit_patterns_multi({v: np.stack(pmm[v]) for v in fr.VARS}, np.column_stack([pg, pa]))
        slopes = {v: np.ascontiguousarray(sl[v][0]) for v in sl}; slopes_a = {v: np.ascontiguousarray(sl[v][1]) for v in sl}
    else:
        slopes = em.fit_patterns({v: np.stack(pmm[v]) for v in fr.VARS}, pg)
        slopes = {v: np.ascontiguousarray(slopes[v], np.float32) for v in slopes}
    slopes_q = None
    slopes_sd = None
    if args.vscale > 0:
        SD = {t_: fr.monthly_sd(caches[t_], f'{args.cache}/{t_}_sd.npz') for t_ in ['hist'] + train}
        psd = {v + '_sd': np.stack([SD[p[3]][v][p[1]] for p in pool]) for v in ('tasmax', 'tasmin', 'tas')}
        ssd = em.fit_patterns(psd, pg)
        slopes_sd = {v: np.ascontiguousarray(ssd[v + '_sd'], np.float32) for v in ('tasmax', 'tasmin', 'tas')}
        log(f"vscale: mean |beta_sd| tasmax {np.abs(slopes_sd['tasmax']).mean():.3f} tasmin {np.abs(slopes_sd['tasmin']).mean():.3f} /K")
    if args.quad:
        gc = pg - pg.mean()
        sl = em.fit_patterns_multi({v: np.stack(pmm[v]) for v in fr.VARS}, np.column_stack([gc, gc ** 2]))
        slopes = {v: np.ascontiguousarray(sl[v][0]) for v in sl}; slopes_q = {v: np.ascontiguousarray(sl[v][1]) for v in sl}
    anom = None
    if args.center > 0 or args.pr_center > 0:       # template monthly-mean anomaly vs pooled forced expectation
        PM = {v: np.stack(pmm[v]).astype(np.float32) for v in fr.VARS}
        PM['pr'] = np.log(PM['pr'] + 0.01)
        mu = {v: PM[v].mean(0) for v in fr.VARS}; gbar = pg.mean()
        anom = lambda k: {v: PM[v][k] - mu[v] - slopes[v] * np.float32(pg[k] - gbar) for v in fr.VARS}

    tadd = None
    if args.inject > 0 or args.inject_pr > 0:   # predictable part of early-years internal variability (shared 2015 branch state)
        gbar = pg.mean(); tadd = {}
        mu = {v: np.stack(pmm[v]).astype(np.float64) for v in fr.VARS}
        mu['pr'] = np.log(mu['pr'] + 0.01); mu = {v: mu[v].mean(0) for v in fr.VARS}
        for t in range(args.inject_max - 2015 + 1):
            w = np.exp(-t / args.inject_tau)
            an = {}
            for v in fr.VARS:
                a = []
                for s_ in train:
                    x = caches[s_].mm[v][t].astype(np.float64)
                    if v == 'pr': x = np.log(x + 0.01)
                    a.append(x - mu[v] - slopes[v] * (g_tr[s_][t] - gbar))
                an[v] = np.mean(a, 0)
            tadd[t] = {v: (args.inject * w * an[v]).astype(np.float32) for v in ('tasmax', 'tasmin', 'tas')}
            if args.inject_pr > 0: tadd[t]['pr'] = (args.inject_pr * w * an['pr']).astype(np.float32)
        log(f"inject: 2015 mean |tas anomaly| {np.abs(tadd[0]['tas']).mean():.3f} K")
    if args.cresid_win > 0:
        assert tadd is None
        gbar = pg.mean(); tadd = {}; W = args.cresid_win
        mu = {v: np.stack(pmm[v]).astype(np.float64) for v in fr.VARS}
        mu['pr'] = np.log(mu['pr'] + 0.01); mu = {v: mu[v].mean(0) for v in fr.VARS}
        R = {}
        for v in fr.VARS:
            a = []
            for s_ in train:
                x = caches[s_].mm[v][:86].astype(np.float64)
                if v == 'pr': x = np.log(x + 0.01)
                a.append(x - mu[v][None] - slopes[v][None] * (g_tr[s_][:86] - gbar)[:, None, None])
            a = np.mean(a, 0)                                   # (86, 12, C)
            ap_ = np.concatenate([np.repeat(a[:1], W // 2, 0), a, np.repeat(a[-1:], W // 2, 0)])
            cs = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), ap_]), 0)
            R[v] = (cs[W:] - cs[:-W])[:86] / W
        for t in range(86):
            tadd[t] = {v: (args.cresid * R[v][t]).astype(np.float32) for v in ('tasmax', 'tasmin', 'tas')}
            if args.cresid_pr > 0: tadd[t]['pr'] = (args.cresid_pr * R['pr'][t]).astype(np.float32)
        log(f"cresid: mean |tas| {np.abs(R['tas']).mean():.3f} K (2015 {np.abs(R['tas'][0]).mean():.3f}, 2090 {np.abs(R['tas'][75]).mean():.3f})")

    # 5. draws
    class P: pass
    P.g = pg; P.a = pa; P.r = prate; P.year = np.array([p[4] for p in pool]); P.is_ssp = np.array([p[3] != 'hist' for p in pool])
    rng = np.random.default_rng(args.seed)
    share = (lambda y: args.same_share * np.exp(-(y - 2015) / args.same_tau)) if args.same_share > 0 else None
    years = np.arange(2015, 2101)
    STATS = []
    draws = em.template_draws(P, gT, years, args.M, args.bw, rng, share, args.same_max, aT=aT, bw_a=args.bw_a, rT=rT, bw_r=args.bw_r, tilt=args.tilt, stats=STATS, tilt_lam=args.tilt_lam, kernel=args.kernel, hist_w=args.hist_w)
    tylen = [365] * 85 + [364]
    st = np.array([x[2:] for x in STATS])
    if args.stats_only:
        for y_, g_, b_, e_ in STATS[::5]: print(f'{y_} gT {g_:.2f} bias {b_:+.3f} ESS {e_:.0f}')
        print('distinct templates', len(np.unique(draws)), 'distinct (year, template) pairs', sum(len(np.unique(r)) for r in draws))
        raise SystemExit
    log(f'kernel: mean |E_w[gP]-gT| {np.abs(st[:, 0]).mean():.3f} K, max {np.abs(st[:, 0]).max():.3f}, mean ESS {st[:, 1].mean():.0f}')
    log(f'pool {len(pool)} templates, {len(np.unique(draws))} used, M={args.M}')
    pred = fr.emulate_template_major([(p[0], p[1], p[2], p[5]) for p in pool], draws, gT, tylen, slopes, thr, log=log,
                                     pr_scale=args.pr_scale, aT=aT, slopes_a=slopes_a, t_shrink=args.t_shrink,
                                     center=args.center, pr_center=args.pr_center, anom=anom,
                                     shrink_v={'tasmax': args.shrink_tx, 'tasmin': args.shrink_tn}, tadd=tadd,
                                     slopes_q=slopes_q, gbar=float(pg.mean()), daily=args.daily,
                                     slopes_sd=slopes_sd, vscale=args.vscale)
    if args.pr_gen:     # independent precipitation generator: its own template draws feed the 6 precipitation indices
        PRI = [cc.IDX.index(k) for k in ('Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII')]
        share_p = (lambda y: args.pr_same * np.exp(-(y - 2015) / args.same_tau)) if args.pr_same > 0 else None
        draws_p = em.template_draws(P, gT, years, args.M, args.pr_bw or args.bw, np.random.default_rng(args.seed + 1),
                                    share_p, args.same_max, tilt=args.tilt, tilt_lam=args.tilt_lam)
        log(f'pr generator: bw {args.pr_bw or args.bw}, same-year share {args.pr_same}, {len(np.unique(draws_p))} templates')
        pred_p = fr.emulate_template_major([(p[0], p[1], p[2], p[5]) for p in pool], draws_p, gT, tylen, slopes, thr,
                                           log=log, pr_scale=args.pr_scale, t_shrink=args.t_shrink)
        pred[:, PRI] = pred_p[:, PRI]

    def to_grid(a):  # (Y,15,C) -> (Y,15,ny,nx) with NaN ocean
        out = np.full((a.shape[0], a.shape[1], mask2d.size), np.nan, np.float32)
        out[:, :, land_idx] = a
        return out.reshape(a.shape[0], a.shape[1], *mask2d.shape)

    if args.mode == 'validate':
        tr_ind = fr.truth_indices(caches[target], thr)
        s, per = cc.score_all(to_grid(tr_ind), to_grid(pred), mask2d, lats)
        res = dict(target=target, score=s, per={k: round(v, 4) for k, v in zip(cc.IDX, per)}, **{k: v for k, v in vars(args).items() if k in ('M', 'bw', 'same_share', 'same_tau', 'same_max', 'grid', 'pr_scale', 'oracle_gmst', 'patterns', 'bw_a', 't_shrink', 'gp_actual', 'hist_min', 'drop_volc', 'resid_win', 'center', 'pr_center', 'shrink_tx', 'shrink_tn', 'bw_r', 'tilt', 'tilt_lam', 'seed', 'kernel', 'hist_w', 'quad', 'daily', 'vscale', 'cresid_win', 'cresid', 'cresid_pr', 'pr_gen', 'pr_bw', 'pr_same', 'inject', 'inject_tau', 'inject_max', 'inject_pr')})
        log('RESULT', json.dumps(res))
        with open(f'{args.cache}/results.jsonl', 'a') as f:
            f.write(json.dumps(res) + '\n')
        if args.save:
            np.savez(args.save, pred=pred, truth=tr_ind, gT=gT, land_idx=land_idx, mask2d=mask2d, lats=lats,
                     slopes_pr=slopes['pr'], config=json.dumps(res))
            log('saved', args.save)
    else:
        import pandas as pd
        sample = pd.read_parquet(args.sample)
        out = {'row_id': sample['row_id'].values}
        for i, k in enumerate(cc.IDX):
            base = sample[k].values.astype(np.float32).reshape(86, -1).copy()  # ocean: keep sample climatology
            base[:, land_idx] = pred[:, i]
            out[k] = base.ravel()
        df = pd.DataFrame(out)[list(sample.columns)]
        assert df.shape == sample.shape and np.isfinite(df.values).all()
        df.to_parquet(args.out, index=False)
        log('wrote', args.out, df.shape)


if __name__ == '__main__':
    main()
