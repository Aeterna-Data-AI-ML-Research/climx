"""Load the Kaggle lite (12x18) ClimX data into numpy."""
from __future__ import annotations

import numpy as np
import h5py

LITE = '/Volumes/pics/kaggle/climx/data/archive/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_'
FILES = {
    'hist1': 'hist_train_1850_1931', 'hist2': 'hist_train_1932_2014',
    'ssp126': 'train_ssp126', 'ssp370': 'train_ssp370', 'ssp585': 'train_ssp585',
}
VARS = ['tasmax', 'tasmin', 'tas', 'pr']


def year_lengths(y0, y1, last_short=True):
    L = [365] * (y1 - y0 + 1)
    if last_short:
        L[-1] = 364
    return L


def load_daily(name, base=LITE):
    h = h5py.File(base + FILES[name] + '.nc', 'r')
    out = {}
    for v in VARS:
        a = h[v][0]  # (T, ny, nx)
        a = a.reshape(a.shape[0], -1).astype(np.float32)
        if v == 'pr':
            a = a * 86400.0
        out[v] = a
    out['lat'] = h['lat'][:]
    out['lon'] = h['lon'][:]
    return out


def load_scenarios(base=LITE):
    """Returns dict scen -> dict(vars, years, ylen). hist = 1850..2014 joined."""
    d = {}
    h1 = load_daily('hist1', base); h2 = load_daily('hist2', base)
    hist = {v: np.concatenate([h1[v], h2[v]]) for v in VARS}
    hist['years'] = np.arange(1850, 2015)
    hist['ylen'] = [365] * 164 + [364]
    hist['lat'] = h1['lat']; hist['lon'] = h1['lon']
    d['hist'] = hist
    for s in ['ssp126', 'ssp370', 'ssp585']:
        x = load_daily(s, base)
        x['years'] = np.arange(2015, 2101)
        x['ylen'] = [365] * 85 + [364]
        d[s] = x
    return d


def load_forcings(base=LITE):
    """Annual global forcings per scenario: dict scen -> dict(co2,ch4,n2o,cfc11,cfc12, so2 (global sum annual), years)."""
    out = {}
    h = h5py.File(base + 'hist_train_1850_1931.nc', 'r')
    def glob_aer(a, months):
        # a (months, ny, nx) emission flux; area-weight by cos(lat) and sum to annual mean
        lat = h['lat'][:]
        w = np.cos(np.deg2rad(lat))[:, None]
        g = (a * w).sum(axis=(1, 2)) / (w.sum() * a.shape[2])
        return g.reshape(-1, 12).mean(1)
    out['hist'] = dict(co2=h['CO2_LBC'][0], ch4=h['CH4_LBC'][0], n2o=h['N2O_LBC'][0],
                       cfc11=h['CFC11eq_LBC'][0], cfc12=h['CF2CL2_LBC'][0],
                       so2=glob_aer(h['SO2'][0], None), bc=glob_aer(h['BC_AX'][0] + h['BC_N'][0], None),
                       years=np.arange(1850, 2015))
    f = h5py.File(base + 'forcings_all.nc', 'r')
    names = [s.decode() for s in f['forcing_scenario'][:]]
    for i, s in enumerate(names):
        out[s] = dict(co2=f['CO2_LBC'][i], ch4=f['CH4_LBC'][i], n2o=f['N2O_LBC'][i],
                      cfc11=f['CFC11eq_LBC'][i], cfc12=f['CF2CL2_LBC'][i],
                      so2=glob_aer(f['SO2'][i], None), bc=glob_aer(f['BC_AX'][i] + f['BC_N'][i], None),
                      years=np.arange(2015, 2101))
    return out
