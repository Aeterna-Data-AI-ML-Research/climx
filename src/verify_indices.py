"""Check numba indices against official indices_xclim on lite data."""
import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/Volumes/pics/kaggle/climx/ref/climx_repo')
sys.path.insert(0, '/Volumes/pics/kaggle/climx/src')
import numpy as np, xarray as xr
from src import indices_xclim as ix
import climx_core as cc
from lite_data import LITE

hist = xr.open_dataset(LITE + 'hist_train_1932_2014.nc', use_cftime=True).isel(forcing_scenario=0)
ds = xr.open_dataset(LITE + 'train_ssp370.nc', use_cftime=True).isel(forcing_scenario=0)
ds = ds[['tas', 'tasmax', 'tasmin', 'pr']].sel(time=slice('2015', '2034')).load()
hb = hist[['tas', 'tasmax', 'tasmin', 'pr']].load()

off = {}
off['TXx'] = ix.txx(ds).resample(time='YS').max()
off['TNn'] = ix.tnn(ds).resample(time='YS').min()
off['Rx5day'] = ix.rx5day(ds).resample(time='YS').max()
for k, f in [('SU', ix.su), ('TR', ix.tr), ('FD', ix.fd), ('ID', ix.id_days), ('GSL', ix.gsl), ('CDD', ix.cdd),
             ('CWD', ix.cwd), ('R10mm', ix.r10mm), ('SDII', ix.sdii)]:
    off[k] = f(ds)
for k, f in [('WSDI', ix.wsdi), ('CSDI', ix.csdi), ('R95p', ix.r95p)]:
    off[k] = f(ds, historical_data_path=hb)

# mine
def arr(v, src):
    a = src[v].values.reshape(src.sizes['time'], -1).astype(np.float32)
    return a * 86400 if v == 'pr' else a
base = hb.sel(time=slice('1961-01-01', '1990-12-31'))
doy = np.tile(np.arange(365), 30)
thr = dict(tx90=cc.percentile_doy(arr('tasmax', base), doy, 90), tn10=cc.percentile_doy(arr('tasmin', base), doy, 10),
           pr95=cc.percentile_doy(base['pr'].values.reshape(base.sizes['time'], -1), doy, 95) * 86400)
mine = cc.series_indices(arr('tasmax', ds), arr('tasmin', ds), arr('tas', ds), arr('pr', ds), [365] * 20, thr)
for i, k in enumerate(cc.IDX):
    o = np.asarray(off[k].values).reshape(20, -1).astype(np.float64)
    m = mine[:, i].astype(np.float64)
    ok = np.isfinite(o)
    d = np.abs(o - m)[ok]
    print(f'{k:7s} maxabs={d.max():.4g} meanabs={d.mean():.4g} nbad={(d > 1e-3 * (1 + np.abs(o[ok]))).sum()} nan_off={(~ok).sum()} offmean={np.nanmean(o):.4g}')
