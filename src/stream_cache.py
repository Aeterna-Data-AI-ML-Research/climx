"""Stream one ClimX NetCDF's 4 variables straight from Hugging Face into the land-cell cache (no raw file).

python stream_cache.py FILE TAG IDXDIR CACHEDIR
Uses chunk offsets from chunk_index.py; fetches merged byte ranges in parallel, inflates + unshuffles each daily chunk.
"""
import sys, os, time, zlib, threading, urllib.request, queue
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ref'))
import numpy as np
import rnNSE
from fullres import enc_t, VARS
from emulator import MONTH_OF_DOY

fname, tag, idxdir, cdir = sys.argv[1:5]
URL = 'https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_' + fname + '.nc'
m, _ = rnNSE._decode_mask()
LAND = np.where(m.ravel() >= 0)[0]
C = len(LAND); NPIX = 192 * 288
NCONN = 6
os.makedirs(cdir, exist_ok=True)


def log(*a):
    print(time.strftime('%H:%M:%S'), tag, *a, flush=True)


def fetch(a, b):
    for k in range(40):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b - 1}'}), timeout=120)
            data = r.read()
            if len(data) == b - a:
                return data
        except Exception:
            pass
        time.sleep(min(30, 2 + 2 * k))
    raise IOError(f'failed {a}-{b}')


def decode(raw, shuffle):
    x = zlib.decompress(raw)
    if shuffle:
        x = np.frombuffer(x, np.uint8).reshape(4, NPIX).T.copy().view('<f4').ravel()
    else:
        x = np.frombuffer(x, '<f4')
    return x[LAND]


mm_all = {}
for v in VARS:
    z = np.load(f'{idxdir}/{fname}_{v}.npz')
    idx = z['idx']; shuffle = bool(z['shuffle']); T = int(z['shape'][1])
    assert (idx[:, 0] == np.arange(T)).all() and (idx[:, 3] == 0).all()
    t0 = time.time()
    arr = np.empty((T, C), np.float32)
    # merge chunks (sorted by offset) into ranges <= 48 MB with gaps < 256 KB
    order = np.argsort(idx[:, 1])
    ranges, cur = [], [order[0]]
    for j in order[1:]:
        s0 = idx[cur[0], 1]; e_prev = idx[cur[-1], 1] + idx[cur[-1], 2]
        if idx[j, 1] - e_prev < 262144 and idx[j, 1] + idx[j, 2] - s0 < 48 * 2 ** 20:
            cur.append(j)
        else:
            ranges.append(cur); cur = [j]
    ranges.append(cur)
    q = queue.Queue()
    for r in ranges:
        q.put(r)
    done = [0]; lock = threading.Lock()

    def work():
        while True:
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            a = int(idx[r[0], 1]); b = int(idx[r[-1], 1] + idx[r[-1], 2])
            data = fetch(a, b)
            for j in r:
                o = int(idx[j, 1]) - a
                arr[idx[j, 0]] = decode(data[o:o + int(idx[j, 2])], shuffle)
            with lock:
                done[0] += b - a
    ths = [threading.Thread(target=work) for _ in range(NCONN)]
    for t in ths: t.start()
    while any(t.is_alive() for t in ths):
        time.sleep(30)
        log(v, f'{done[0] / 1e9:.2f} GB, {done[0] / (time.time() - t0) / 1e6:.1f} MB/s')
    for t in ths: t.join()
    if v == 'pr':
        arr *= 86400.0
    # monthly means per year
    nyears = int(np.ceil(T / 365))
    mm = np.zeros((nyears, 12, C), np.float32)
    for y in range(nyears):
        L = min(365, T - 365 * y)
        blk = arr[365 * y:365 * y + L]; mo = MONTH_OF_DOY[:L]
        for k in range(12):
            if (mo == k).any():
                mm[y, k] = blk[mo == k].mean(0)
    mm_all[v] = mm
    enc = arr.astype(np.float16) if v == 'pr' else enc_t(arr)
    del arr
    np.save(f'{cdir}/{tag}_{v}.npy', enc)  # sequential write
    del enc
    log(v, f'written in {time.time() - t0:.0f}s')
ylen = [365] * (nyears - 1) + [T - 365 * (nyears - 1)]
np.savez(f'{cdir}/{tag}_mm.npz', ylen=np.array(ylen), **mm_all)
log('DONE')
