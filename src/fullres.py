"""Native-resolution pipeline: compact land-cell caches + template-major emulation.

Works on any ClimX NetCDF (lite or full). Only AR6 land cells are processed (ocean is not scored).
Cache layout per source tag:  {tag}_{var}.npy  (T, Cland)  temps int16 (K-250)*200, pr float16 mm/day
                               {tag}_mm.npz      monthly means per year (Y,12,C) for tasmax,tasmin,tas,pr
"""
from __future__ import annotations

import os, time
import numpy as np
import h5py
import climx_core as cc
from emulator import MONTH_OF_DOY

TEMPS = ('tasmax', 'tasmin', 'tas')
VARS = TEMPS + ('pr',)


def enc_t(x):
    return np.clip(np.rint((x - 250.0) * 200.0), -32767, 32767).astype(np.int16)


def dec_t(q):
    return q.astype(np.float32) * np.float32(1 / 200.0) + np.float32(250.0)


def build_cache(nc_path, out_dir, tag, land_idx, block=365 * 4, log=print):
    """Stream a ClimX NetCDF file into land-only memmaps + monthly means. Returns ylen list."""
    os.makedirs(out_dir, exist_ok=True)
    h = h5py.File(nc_path, 'r') if isinstance(nc_path, str) else nc_path
    T = h['tas'].shape[1]
    ny, nx = h['tas'].shape[2], h['tas'].shape[3]
    C = len(land_idx)
    nyears = int(np.ceil(T / 365))
    ylen = [365] * nyears
    ylen[-1] = T - 365 * (nyears - 1)
    mm = {v: np.zeros((nyears, 12, C), np.float32) for v in VARS}
    cnt = np.zeros((nyears, 12), np.int32)
    outs = {}
    for v in VARS:
        dt = np.float16 if v == 'pr' else np.int16
        outs[v] = np.lib.format.open_memmap(f'{out_dir}/{tag}_{v}.npy', mode='w+', dtype=dt, shape=(T, C))
    t0 = time.time()
    for s in range(0, T, block):
        e = min(T, s + block)
        days = np.arange(s, e)
        yr = days // 365; mo = MONTH_OF_DOY[days % 365]
        for v in VARS:
            a = h[v][0, s:e].reshape(e - s, ny * nx)[:, land_idx].astype(np.float32)
            if v == 'pr':
                a *= 86400.0
                outs[v][s:e] = a.astype(np.float16)
            else:
                outs[v][s:e] = enc_t(a)
            key = yr * 12 + mo
            brk = np.flatnonzero(np.diff(key)) + 1
            for g0, g1 in zip(np.r_[0, brk], np.r_[brk, len(key)]):
                mm[v][yr[g0], mo[g0]] += a[g0:g1].sum(0)
        for kk in np.unique(yr * 12 + mo):
            cnt[kk // 12, kk % 12] += int(((yr * 12 + mo) == kk).sum())
        log(f'  {tag}: {e}/{T} days  {time.time() - t0:.0f}s')
    for v in VARS:
        mm[v] /= np.maximum(cnt, 1)[:, :, None]
        outs[v].flush()
    np.savez(f'{out_dir}/{tag}_mm.npz', ylen=np.array(ylen), **mm)
    return ylen


class Cache:
    def __init__(self, out_dir, tag):
        self.tag = tag
        self.a = {v: np.load(f'{out_dir}/{tag}_{v}.npy', mmap_mode='r') for v in VARS}
        z = np.load(f'{out_dir}/{tag}_mm.npz')
        self.ylen = list(z['ylen'])
        self.mm = {v: z[v] for v in VARS}
        self.T = self.a['tas'].shape[0]

    def days(self, s, e):
        """decoded float32 arrays for days [s, e)"""
        out = {}
        for v in VARS:
            x = np.asarray(self.a[v][s:e])
            out[v] = x.astype(np.float32) if v == 'pr' else dec_t(x)
        return out

    def all(self, v, s=0, e=None):
        x = np.asarray(self.a[v][s:e])
        return x.astype(np.float32) if v == 'pr' else dec_t(x)


_MSTART = np.concatenate([[0], np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])])


def month_mean(x):
    """(365, C) daily -> (12, C) monthly means"""
    return np.add.reduceat(x, _MSTART, axis=0) / np.diff(np.append(_MSTART, 365))[:, None]


def monthly_sd(cache, path=None):
    """Within-month SD of daily tasmax/tasmin/tas per year, month and cell: dict var -> (Y, 12, C) float32 (NaN for short years)."""
    if path and os.path.exists(path):
        return dict(np.load(path))
    Y = len(cache.ylen); C = cache.a['tas'].shape[1]
    out = {v: np.full((Y, 12, C), np.nan, np.float32) for v in ('tasmax', 'tasmin', 'tas')}
    for yi in range(Y):
        if cache.ylen[yi] != 365: continue
        d = cache.days(yi * 365, yi * 365 + 365)
        for v in out:
            x = d[v]; m = month_mean(x)
            out[v][yi] = np.sqrt(np.maximum(month_mean((x - m[MONTH_OF_DOY]) ** 2), 1e-6))
    if path: np.savez(path, **out)
    return out


def thresholds(hist_cache, first_year, base=(1961, 1990)):
    s = (base[0] - first_year) * 365; e = (base[1] - first_year + 1) * 365
    doy = np.tile(np.arange(365), base[1] - base[0] + 1)
    return dict(tx90=cc.percentile_doy(hist_cache.all('tasmax', s, e), doy, 90),
                tn10=cc.percentile_doy(hist_cache.all('tasmin', s, e), doy, 10),
                pr95=cc.percentile_doy(hist_cache.all('pr', s, e), doy, 95))


def truth_indices(cache, thr, prev=None, chunk_years=10):
    """Indices of a cached run, decoded chunk by chunk (memory ~ chunk_years, not the whole run)."""
    out, s = [], 0
    for y0 in range(0, len(cache.ylen), chunk_years):
        yl = cache.ylen[y0:y0 + chunk_years]; e = s + sum(yl)
        d = cache.days(s, e)
        out.append(cc.series_indices(d['tasmax'], d['tasmin'], d['tas'], d['pr'], yl, thr, prev))
        prev = np.ascontiguousarray(d['pr'][-4:], np.float32); s = e
    return np.concatenate(out)


_MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])


def to_daily(m):
    """(12, C) monthly values at mid-month -> (365, C) by periodic linear interpolation."""
    d = np.arange(365) + 0.5
    x = np.concatenate([[_MID[-1] - 365], _MID, [_MID[0] + 365]])
    y = np.concatenate([m[-1:], m, m[:1]])
    i = np.clip(np.searchsorted(x, d) - 1, 0, 12)
    f = ((d - x[i]) / (x[i + 1] - x[i])).astype(np.float32)[:, None]
    return (y[i] * (1 - f) + y[i + 1] * f).astype(np.float32)


def emulate_template_major(pool, draws, gT, target_ylen, slopes, thr, log=print, first_year_noprev=True, pr_scale=1.0,
                           aT=None, slopes_a=None, t_shrink=1.0, center=0.0, pr_center=0.0, anom=None, shrink_v=None, tadd=None, slopes_q=None, gbar=0.0, daily=False,
                           slopes_sd=None, vscale=0.0):
    """pool: list of (cache, year_index, gforced[, aerosol]). draws (Y, M) pool indices.
    Optional second predictor: slopes_a (dict var -> (12, C)) times (aT[t] - aP); t_shrink scales temperature deltas.
    centering: anom(k) -> dict var -> (12, C) monthly-mean anomaly of template k vs its forced expectation (pr in log);
    a fraction `center` (temperatures) / `pr_center` (pr) of it is removed from the template's daily values.
    Each template year is loaded once and applied to every (target year, member) that drew it.
    Returns mean indices (Y, 15, C) float32."""
    Y, M = draws.shape
    C = thr['tx90'].shape[1]
    acc = np.zeros((Y, cc.NIDX, C), np.float64)
    o = np.empty((cc.NIDX, C), np.float32)
    used = np.unique(draws)
    t0 = time.time()
    for n, k in enumerate(used):
        cache, yi, gP = pool[k][:3]
        aP = pool[k][3] if len(pool[k]) > 3 else 0.0
        s = yi * 365
        has_prev = s >= 4
        d = cache.days(s - 4 if has_prev else s, s + 365)
        off = 4 if has_prev else 0
        if vscale > 0:      # template monthly means of the year itself (variance scaling acts on anomalies about them)
            tmm = {v: month_mean(d[v][off:off + 365]) for v in ('tasmax', 'tasmin', 'tas')}
        cen = None
        if anom is not None and (center > 0 or pr_center > 0):
            an = anom(k)
            cen = {v: (-center * an[v]).astype(np.float32) for v in ('tasmax', 'tasmin', 'tas')}
            cen['pr'] = (-pr_center * an['pr']).astype(np.float32)
        tt, rr = np.where(draws == k)
        for t in np.unique(tt):
            mult = int((tt == t).sum())
            L = target_ylen[t]
            dg = np.float32(gT[t] - gP)
            mon = MONTH_OF_DOY[:L]
            dT = {v: slopes[v] * dg for v in ('tasmax', 'tasmin', 'tas', 'pr')}       # (12, C)
            if slopes_q is not None:                # quadratic pattern: f(gT) - f(gP) = (b + c (gT' + gP')) dg
                q = np.float32(gT[t] + gP - 2 * gbar) * dg
                dT = {v: dT[v] + slopes_q[v] * q for v in dT}
            if daily:                               # monthly deltas linearly interpolated to days (no month-edge jumps)
                dT = {v: to_daily(dT[v]) for v in dT}
                mon = np.arange(L)
            if slopes_a is not None:
                da = np.float32(aT[t] - aP)
                for v in dT: dT[v] = dT[v] + slopes_a[v] * da
            ts = np.float32(t_shrink)
            if cen is not None:
                dT = {v: (ts * dT[v] + cen[v]) / ts if v != 'pr' else dT[v] + cen[v] for v in dT}
            sv = shrink_v or {}
            tx = d['tasmax'][off:off + L] + (ts * np.float32(sv.get('tasmax', 1.0)) * dT['tasmax'])[mon]
            tn = d['tasmin'][off:off + L] + (ts * np.float32(sv.get('tasmin', 1.0)) * dT['tasmin'])[mon]
            tg = d['tas'][off:off + L] + (ts * np.float32(sv.get('tas', 1.0)) * dT['tas'])[mon]
            if vscale > 0:      # scale daily anomalies about the template's monthly mean by exp(beta_sd * dg)
                m12 = MONTH_OF_DOY[:L]
                fx, fn, fg = (np.exp(np.float32(vscale) * slopes_sd[v] * dg).astype(np.float32)[m12] - 1 for v in ('tasmax', 'tasmin', 'tas'))
                tx = tx + (d['tasmax'][off:off + L] - tmm['tasmax'][m12]) * fx
                tn = tn + (d['tasmin'][off:off + L] - tmm['tasmin'][m12]) * fn
                tg = tg + (d['tas'][off:off + L] - tmm['tas'][m12]) * fg
                tx = np.maximum(tx, tg); tn = np.minimum(tn, tg)
            if tadd is not None and t in tadd:      # shared early-years anomaly (monthly, per cell) added to all members
                ad = tadd[t]
                tx = tx + ad['tasmax'][mon]; tn = tn + ad['tasmin'][mon]; tg = tg + ad['tas'][mon]
            pfac = np.exp(dT['pr'] * np.float32(pr_scale)).astype(np.float32)
            if tadd is not None and t in tadd and 'pr' in tadd[t]:
                pfac = pfac * np.exp(tadd[t]['pr']).astype(np.float32)
            pr = d['pr'][off:off + L] * pfac[mon]
            if has_prev and not (first_year_noprev and t == 0):
                pp = d['pr'][0:4] * pfac[-1]; npv = 4
            else:
                pp = np.zeros((4, C), np.float32); npv = 0
            cc.indices_year(tx, tn, tg, pr, np.ascontiguousarray(pp, np.float32), npv, 0,
                            thr['tx90'], thr['tn10'], thr['pr95'], o)
            acc[t] += mult * o
        if n % 20 == 0:
            log(f'  template {n + 1}/{len(used)}  {time.time() - t0:.0f}s')
    return (acc / M).astype(np.float32)
