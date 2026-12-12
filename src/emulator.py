"""Analog-template + forced-delta daily emulator (grid-agnostic).

For each target year y with forced global temperature gT(y):
  * draw M template years (s', y') from the training pool with kernel weights on |gP(s',y') - gT(y)|
    (optionally a fixed share of same-calendar-year templates from training SSPs in early years),
  * daily fields = template daily fields + per-cell/month pattern-scaled delta  b * (gT - gP)
    (temperatures additive, precipitation multiplicative),
  * 15 indices computed on every realization; unweighted mean over realizations.
"""
from __future__ import annotations

import numpy as np
import climx_core as cc

MONTH_OF_DOY = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


# ----------------------------------------------------------------------------- GMST model
def forcing_features(f_hist, f_scen, tau_f=8.0, tau_s=300.0, tau_a=1.0, so2_norm=None):
    """Continuous hist(1850-2014)+scenario(2015-2100) annual features (251, 4):
    two-timescale responses of GHG ERF (incl. CFCs) and of normalised global SO2 emissions.
    Timescales chosen by leave-one-scenario-out GMST error (src/gmst_lab.py)."""
    cat = {k: np.concatenate([f_hist[k], f_scen[k]]) for k in ['co2', 'ch4', 'n2o', 'so2', 'cfc11', 'cfc12']}
    F = cc.erf_ghg(cat['co2'], cat['ch4'], cat['n2o']) + 0.25 * cat['cfc11'] * 1e9 + 0.32 * cat['cfc12'] * 1e9
    R = cc.two_box(F, tau_f, tau_s)
    so2 = cat['so2'] / (so2_norm if so2_norm is not None else f_hist['so2'].max())
    A = cc.two_box(so2, tau_a, tau_s)
    return np.column_stack([R, A])


def fit_gmst(X_list, y_list, lam=1e-3):
    X = np.vstack(X_list); y = np.concatenate(y_list)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
    return lambda Xn: np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ beta


# ----------------------------------------------------------------------------- patterns
def monthly_means(a, ylen):
    """a (T, C) -> (Y, 12, C) monthly means (noleap; short last year handled)."""
    Y = len(ylen); C = a.shape[1]
    out = np.empty((Y, 12, C), np.float32)
    s = 0
    for y, L in enumerate(ylen):
        m = MONTH_OF_DOY[:L]
        blk = a[s:s + L]
        for k in range(12):
            out[y, k] = blk[m == k].mean(0)
        s += L
    return out


def monthly_std(a, ylen):
    Y = len(ylen); C = a.shape[1]
    out = np.empty((Y, 12, C), np.float32)
    s = 0
    for y, L in enumerate(ylen):
        m = MONTH_OF_DOY[:L]
        blk = a[s:s + L]
        for k in range(12):
            out[y, k] = blk[m == k].std(0)
        s += L
    return out


def fit_patterns(pool_mm, pool_g, ridge=0.0):
    """pool_mm: dict var -> (N, 12, C) monthly means over pool years; pool_g (N,) forced gmst.
    Returns dict var -> slope (12, C). pr fitted on log."""
    g = pool_g - pool_g.mean()
    den = (g ** 2).sum() + ridge
    out = {}
    for v, mm in pool_mm.items():
        x = np.log(mm + 0.01) if (v == 'pr' or v.endswith('_sd')) else mm
        x = x - x.mean(0)
        out[v] = np.tensordot(g, x, axes=(0, 0)) / den
    return out


def fit_patterns_multi(pool_mm, pool_X, ridge=1e-6):
    """Per cell and month OLS of monthly means on several forced predictors pooled over templates.
    pool_X (N, P). Returns dict var -> slopes (P, 12, C). pr fitted on log."""
    X = pool_X - pool_X.mean(0)
    G = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T)          # (P, N)
    out = {}
    for v, mm in pool_mm.items():
        x = np.log(mm + 0.01) if (v == 'pr' or v.endswith('_sd')) else mm
        x = x - x.mean(0)
        out[v] = np.tensordot(G, x, axes=(1, 0)).astype(np.float32)        # (P, 12, C)
    return out


# ----------------------------------------------------------------------------- generation
class Pool:
    """Template pool: list of (daily arrays dict, year index offsets, forced gmst, scenario tag, calendar year)."""

    def __init__(self):
        self.items = []  # (scen_data, start_day, gforced, scen, year)

    def add(self, scen, data, years, ylen, gforced, exclude_short=True):
        s = 0
        for i, (y, L) in enumerate(zip(years, ylen)):
            if not (exclude_short and L < 365):
                self.items.append((data, s, float(gforced[i]), scen, int(y)))
            s += L

    @property
    def g(self):
        return np.array([it[2] for it in self.items])

    @property
    def year(self):
        return np.array([it[4] for it in self.items])

    @property
    def is_ssp(self):
        return np.array([it[3] != 'hist' for it in self.items])


def template_draws(pool, gT, years, M, bw, rng, same_year_share=None, same_year_max=0, aT=None, bw_a=0.0,
                   rT=None, bw_r=0.0, tilt=0, stats=None, tilt_lam=20.0, kernel='gauss', hist_w=1.0):
    """Returns (Y, M) indices into pool.items. Stratified sampling from kernel weights.
    same_year_share: function(year)->share of M drawn from same calendar year SSP templates."""
    gP = pool.g; pyr = pool.year; pss = pool.is_ssp
    out = np.empty((len(years), M), np.int64)
    for t, (y, g) in enumerate(zip(years, gT)):
        z = (gP - g) / bw
        if kernel == 'epan': w = np.maximum(1.0 - z ** 2 / 5.0, 0.0)          # same variance as the Gaussian
        elif kernel == 'laplace': w = np.exp(-np.sqrt(2.0) * np.abs(z))     # same variance as the Gaussian
        else: w = np.exp(-0.5 * z ** 2)
        if hist_w != 1.0: w = w * np.where(pss, 1.0, hist_w)
        if bw_a > 0 and aT is not None:                  # also match the aerosol state of the template
            w = w * np.exp(-0.5 * ((pool.a - aT[t]) / bw_a) ** 2)
        if bw_r > 0 and rT is not None:                  # also match the forced warming rate [K/decade]
            w = w * np.exp(-0.5 * ((pool.r - rT[t]) / bw_r) ** 2)
        w /= w.sum()
        if tilt:                                         # exponential tilting: weighted mean label == target
            D = [gP - g] + ([pool.r - rT[t]] if tilt == 2 and rT is not None else [])
            D = np.stack(D, 1); lam = np.zeros(D.shape[1]); w0 = w
            for _ in range(30):
                e = D @ lam; w = w0 * np.exp(e - e.max()); w /= w.sum()
                m = w @ D
                if np.abs(m).max() < 1e-5: break
                C = (D * w[:, None]).T @ D - np.outer(m, m) + 1e-6 * np.eye(len(m))
                lam = np.clip(lam - np.linalg.solve(C, m), -tilt_lam, tilt_lam)
        if stats is not None:
            stats.append((y, g, float(w @ (gP - g)), float(1.0 / (w ** 2).sum())))
        k_same = 0
        if same_year_share is not None and y <= same_year_max:
            cand = np.where(pss & (pyr == y))[0]
            if len(cand):
                k_same = int(round(same_year_share(y) * M))
                out[t, :k_same] = cand[np.arange(k_same) % len(cand)]
        m = M - k_same
        if m > 0:
            cdf = np.cumsum(w); cdf[-1] = 1.0
            u = (np.arange(m) + rng.random(m)) / m
            out[t, k_same:] = np.searchsorted(cdf, u)
    return out


def emulate_indices(pool, draws, gT, ylen_target, slopes, thr, cells=slice(None), delta_scale=1.0,
                    pr_mode='mult', var_scale=0.0, tmpl_mm=None):
    """Mean indices over realizations. draws (Y, M). Returns (Y, 15, C)."""
    Y, M = draws.shape
    acc = None
    for r in range(M):
        prev = None
        res = []
        for t in range(Y):
            data, s, gP, _, _ = pool.items[draws[t, r]]
            L = ylen_target[t]
            dg = (gT[t] - gP) * delta_scale
            mon = MONTH_OF_DOY[:L]
            if var_scale:
                k = draws[t, r]
                fld = []
                for v in ('tasmax', 'tasmin', 'tas'):
                    x = data[v][s:s + L, cells]
                    mu = tmpl_mm[v][k][mon][:, cells]
                    fac = np.exp(var_scale * slopes[v + '_sd'][mon][:, cells] * dg)
                    fld.append(mu + (x - mu) * fac + slopes[v][mon][:, cells] * dg)
                tx, tn, tg = fld
                tx = np.maximum(tx, tg); tn = np.minimum(tn, tg)
            else:
                tx = data['tasmax'][s:s + L, cells] + slopes['tasmax'][mon][:, cells] * dg
                tn = data['tasmin'][s:s + L, cells] + slopes['tasmin'][mon][:, cells] * dg
                tg = data['tas'][s:s + L, cells] + slopes['tas'][mon][:, cells] * dg
            pr = data['pr'][s:s + L, cells] * np.exp(slopes['pr'][mon][:, cells] * dg)
            o = np.empty((cc.NIDX, tx.shape[1]), np.float32)
            pp = np.zeros((4, tx.shape[1]), np.float32) if prev is None else prev
            cc.indices_year(np.ascontiguousarray(tx, np.float32), np.ascontiguousarray(tn, np.float32),
                            np.ascontiguousarray(tg, np.float32), np.ascontiguousarray(pr, np.float32),
                            pp, 0 if prev is None else 4, 0, thr['tx90'], thr['tn10'], thr['pr95'], o)
            res.append(o)
            prev = np.ascontiguousarray(pr[-4:], np.float32)
        res = np.stack(res)
        acc = res.astype(np.float64) if acc is None else acc + res
    return (acc / M).astype(np.float32)
