"""Record byte offsets of every chunk of one variable in a remote ClimX NetCDF (HDF5)."""
import sys, time, fsspec, h5py, numpy as np
url, var, out = sys.argv[1:4]
t = time.time()
f = fsspec.filesystem('http').open(url, 'rb', block_size=2 ** 20, cache_type='blockcache')
h = h5py.File(f, 'r'); d = h[var]
assert d.chunks[1] == 1 and d.chunks[2:] == d.shape[2:], d.chunks
rows = []
d.id.chunk_iter(lambda si: rows.append((si.chunk_offset[1], si.byte_offset, si.size, si.filter_mask)))
a = np.array(rows, np.int64); a = a[np.argsort(a[:, 0])]
np.savez(out, idx=a, shape=np.array(d.shape), shuffle=d.shuffle, comp=str(d.compression), dtype=str(d.dtype))
print(var, len(a), f'{time.time() - t:.0f}s', flush=True)
