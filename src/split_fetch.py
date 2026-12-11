"""Download one ClimX file split across two disks, cache its 4 variables, delete the parts.

python split_fetch.py FILE TAG
part A: bytes [0, SPLIT) -> /tmp (APFS, parallel 256 MB pieces); part B: [SPLIT, end) -> /Volumes/pics (one sequential stream).
"""
import os, sys, time, threading, urllib.request, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ref'))
import numpy as np

fname, tag = sys.argv[1:3]
URL = 'https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_' + fname + '.nc'
A = f'/tmp/climx_{tag}.partA'
B = f'/Volumes/pics/kaggle/climx/full/raw/{tag}.partB'
CACHE = '/Volumes/pics/kaggle/climx/full/cache'
PIECE = 256 * 2 ** 20
SPLIT_GB = float(os.environ.get('SPLIT_GB', '26'))


def log(*a):
    print(time.strftime('%H:%M:%S'), tag, *a, flush=True)


def get(a, b, sink):
    """stream bytes [a, b) into sink(offset, data) with retries/resume."""
    pos = a
    for k in range(60):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={pos}-{b - 1}'}), timeout=120)
            while pos < b:
                d = r.read(min(8 * 2 ** 20, b - pos))
                if not d:
                    break
                sink(pos, d); pos += len(d)
            if pos >= b:
                return
        except Exception as e:
            log('retry', a, pos, type(e).__name__, str(e)[:80])
            time.sleep(min(60, 5 + 5 * k))
    raise IOError('giving up')


size = int(urllib.request.urlopen(urllib.request.Request(URL, method='HEAD'), timeout=60).headers['Content-Length'])
split = min(size, int(SPLIT_GB * 1e9) // PIECE * PIECE)
log(f'size {size / 1e9:.2f} GB, partA {split / 1e9:.1f} GB -> /tmp, partB {(size - split) / 1e9:.1f} GB -> pics')
t0 = time.time()
fa = os.open(A, os.O_RDWR | os.O_CREAT); os.ftruncate(fa, split)
fb = open(B, 'wb')
got = [0]; lock = threading.Lock()
pieces = list(range(0, split, PIECE))


def wa():
    while True:
        with lock:
            if not pieces: return
            p = pieces.pop(0)
        def sink(o, d):
            os.pwrite(fa, d, o)
            with lock: got[0] += len(d)
        get(p, min(split, p + PIECE), sink)


def wb():
    def sink(o, d):
        fb.write(d)
        with lock: got[0] += len(d)
    get(split, size, sink)


ths = [threading.Thread(target=wa) for _ in range(4)] + [threading.Thread(target=wb)]
for t in ths: t.start()
while any(t.is_alive() for t in ths):
    time.sleep(30)
    log(f'{got[0] / 1e9:.1f}/{size / 1e9:.1f} GB  {got[0] / (time.time() - t0) / 1e6:.1f} MB/s')
os.close(fa); fb.close()
assert os.path.getsize(A) + os.path.getsize(B) == size
log(f'downloaded in {time.time() - t0:.0f}s')


class Split(io.RawIOBase):
    def __init__(self):
        self.f = [open(A, 'rb'), open(B, 'rb')]; self.pos = 0
    def readable(self): return True
    def seekable(self): return True
    def seek(self, o, wh=0):
        self.pos = o if wh == 0 else (self.pos + o if wh == 1 else size + o); return self.pos
    def tell(self): return self.pos
    def readinto(self, b):
        n = len(b); out = 0; mv = memoryview(b)
        while out < n and self.pos < size:
            if self.pos < split:
                f, off, lim = self.f[0], self.pos, split - self.pos
            else:
                f, off, lim = self.f[1], self.pos - split, size - self.pos
            f.seek(off); k = min(n - out, lim)
            d = f.read(k); mv[out:out + len(d)] = d; out += len(d); self.pos += len(d)
            if not d: break
        return out


import h5py, rnNSE
import fullres as fr
m, _ = rnNSE._decode_mask()
land = np.where(m.ravel() >= 0)[0]
h5 = h5py.File(Split(), 'r')
fr.build_cache(h5, CACHE, tag, land, log=lambda *a: None)
log(f'cached in {time.time() - t0:.0f}s')
os.remove(A); os.remove(B)
log('DONE, parts deleted')
