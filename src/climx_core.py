"""ClimX core: fast ETCCDI indices (numba), thresholds, metric, forcing->GMST model.

Arrays are (days, cells) float32: tasmax/tasmin/tas in K, pr in mm/day.
Index definitions mirror the official src/indices_xclim.py (xclim 0.59.1).
"""
from __future__ import annotations

import numpy as np
import numba as nb

IDX = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL',
       'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
NIDX = len(IDX)
K0 = np.float32(273.15)
T298 = np.float32(298.15)
T293 = np.float32(293.15)
T278 = np.float32(278.15)


# ----------------------------------------------------------------------------- thresholds
@nb.njit(parallel=True, cache=True)
def _pct_doy(x, doy, per, window, out):
    # x (T, C), doy (T,) 0..364 ; xclim percentile_doy (alpha=beta=1/3, rolling window centred, nan-padded ends)
    T, C = x.shape
    half = window // 2
    p = per / 100.0
    for d in nb.prange(365):
        # collect time indices
        idx = []
        for t in range(T):
            if doy[t] == d:
                for w in range(-half, half + 1):
                    k = t + w
                    if 0 <= k < T:
                        idx.append(k)
        n = len(idx)
        buf = np.empty(n, np.float64)
        for c in range(C):
            for i in range(n):
                buf[i] = x[idx[i], c]
            buf.sort()
            h = p * (n + 1.0 / 3.0) - 2.0 / 3.0  # Hyndman-Fan type 8 on 0-based index
            if h < 0:
                h = 0.0
            if h > n - 1:
                h = n - 1.0
            j = int(np.floor(h))
            g = h - j
            j1 = min(j + 1, n - 1)
            out[d, c] = (1 - g) * buf[j] + g * buf[j1]


def percentile_doy(x, doy, per, window=5):
    out = np.empty((365, x.shape[1]), np.float64)
    _pct_doy(np.ascontiguousarray(x), doy.astype(np.int64), float(per), window, out)
    return out


# ----------------------------------------------------------------------------- indices
@nb.njit(parallel=True, cache=True)
def indices_year(tx, tn, tg, pr, prev_pr, nprev, doy0, tx90, tn10, pr95, out):
    """One year of daily data -> 15 indices.

    tx,tn,tg,pr: (D, C) for this year; prev_pr: (4, C) last days of previous year (nprev valid, right-aligned);
    doy0: day-of-year index of first day (0); thresholds (365, C). out: (15, C).
    """
    D, C = tx.shape
    for c in nb.prange(C):
        txx = -1e30
        tnn = 1e30
        su = 0; tr = 0; fd = 0; idd = 0
        # warm/cold spells (windowed run count, window 6)
        wrun = 0; wsdi = 0; crun = 0; csdi = 0
        # dry/wet runs
        drun = 0; cdd = 0; wtrun = 0; cwd = 0
        r95 = 0.0; r10 = 0; wsum = 0.0; nwet = 0
        rx5 = -1e30
        for t in range(D):
            x = tx[t, c]; n_ = tn[t, c]; p = pr[t, c]
            d = doy0 + t
            if x > txx: txx = x
            if n_ < tnn: tnn = n_
            if x > T298: su += 1
            if x < K0: idd += 1
            if n_ > T293: tr += 1
            if n_ < K0: fd += 1
            if x > tx90[d, c]:
                wrun += 1
            else:
                if wrun >= 6: wsdi += wrun
                wrun = 0
            if n_ < tn10[d, c]:
                crun += 1
            else:
                if crun >= 6: csdi += crun
                crun = 0
            if p < 1.0:
                drun += 1
                if drun > cdd: cdd = drun
            else:
                drun = 0
            if p >= 1.0:
                wtrun += 1
                if wtrun > cwd: cwd = wtrun
                wsum += p; nwet += 1
            else:
                wtrun = 0
            if p > pr95[d, c]: r95 += p
            if p >= 10.0: r10 += 1
            # rolling 5-day sum ending at t (needs 4 previous days)
            avail = t + nprev
            if avail >= 4:
                s = p
                for k in range(1, 5):
                    tt = t - k
                    if tt >= 0:
                        s += pr[tt, c]
                    else:
                        s += prev_pr[4 + tt, c]
                if s > rx5: rx5 = s
        if wrun >= 6: wsdi += wrun
        if crun >= 6: csdi += crun
        # GSL (xclim season, op >=, window 6, mid 07-01 -> doy index 181)
        start = -1; run = 0
        for t in range(min(D, 186)):
            if tg[t, c] >= T278:
                run += 1
                if run >= 6:
                    start = t - 5
                    break
            else:
                run = 0
        gsl = 0.0
        if start >= 0:
            end = -1; run = 0
            lo = max(181, start)
            for t in range(lo, D):
                if tg[t, c] < T278:
                    run += 1
                    if run >= 6:
                        end = t - 5
                        break
                else:
                    run = 0
            if end >= 0:
                gsl = end - start
            else:
                gsl = D - start
        out[0, c] = txx; out[1, c] = tnn; out[2, c] = su; out[3, c] = tr
        out[4, c] = fd; out[5, c] = idd; out[6, c] = wsdi; out[7, c] = csdi
        out[8, c] = gsl; out[9, c] = rx5 if rx5 > -1e29 else np.nan
        out[10, c] = cdd; out[11, c] = cwd; out[12, c] = r95; out[13, c] = r10
        out[14, c] = wsum / nwet if nwet > 0 else 0.0


def series_indices(tx, tn, tg, pr, year_lengths, thr, prev_pr=None):
    """Indices for a continuous multi-year series. year_lengths: list of day counts per year.
    thr: dict tx90, tn10, pr95 (365, C). Returns (Y, 15, C) float32."""
    C = tx.shape[1]
    Y = len(year_lengths)
    out = np.empty((Y, NIDX, C), np.float32)
    o = np.empty((NIDX, C), np.float32)
    s = 0
    pp = np.zeros((4, C), np.float32) if prev_pr is None else prev_pr.astype(np.float32)
    npv = 0 if prev_pr is None else 4
    for y, L in enumerate(year_lengths):
        e = s + L
        indices_year(tx[s:e], tn[s:e], tg[s:e], pr[s:e], pp, npv, 0, thr['tx90'], thr['tn10'], thr['pr95'], o)
        out[y] = o
        pp = np.ascontiguousarray(pr[e - 4:e]).astype(np.float32); npv = 4
        s = e
    return out


# ----------------------------------------------------------------------------- metric
def rnnse(gt, pr, mask, lats):
    """gt, pr: (T, ny, nx); mask (ny,nx) region ids (-1 ocean); lats (ny,). Mirrors rnNSE.py."""
    gt = gt.astype(np.float64); pr = pr.astype(np.float64)
    var = gt.var(axis=0)
    valid = (var > 1e-6) & (mask >= 0)
    mse = ((pr - gt) ** 2).mean(axis=0)
    r2 = np.where(valid, 1 - mse / np.where(valid, var, 1), np.nan)
    e = r2 / (2 - r2)
    w = np.broadcast_to(np.cos(np.deg2rad(lats))[:, None], mask.shape)
    regs = []
    for r in np.unique(mask[mask >= 0]):
        m = (mask == r) & valid
        if m.any():
            regs.append(np.sum(e[m] * w[m]) / np.sum(w[m]))
    return float(np.mean(regs)) if regs else np.nan


def score_all(gt, pr, mask, lats):
    """gt, pr: (T, 15, ny, nx) -> (mean, per-index list)"""
    s = [rnnse(gt[:, i], pr[:, i], mask, lats) for i in range(NIDX)]
    return float(np.nanmean(s)), s


# ----------------------------------------------------------------------------- forcing -> GMST
def erf_ghg(co2, ch4, n2o):
    """Simplified effective radiative forcing (Myhre 1998 style), inputs as mole fractions."""
    c0, m0, n0 = 278e-6, 722e-9, 270e-9
    f = 5.35 * np.log(co2 / c0)
    f += 0.036 * (np.sqrt(ch4 * 1e9) - np.sqrt(m0 * 1e9))
    f += 0.12 * (np.sqrt(n2o * 1e9) - np.sqrt(n0 * 1e9))
    return f


def two_box(F, tau_f, tau_s):
    """exponential-kernel responses of annual forcing F (years,) assuming pre-start equilibrium at F[0]."""
    out = []
    for tau in (tau_f, tau_s):
        a = np.exp(-1.0 / tau)
        r = np.empty_like(F)
        acc = F[0]
        for i, f in enumerate(F):
            acc = a * acc + (1 - a) * f
            r[i] = acc
        out.append(r)
    return np.stack(out, 1)
