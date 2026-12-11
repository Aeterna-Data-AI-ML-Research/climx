"""Parallel ranged HTTP download with resume: python pdownload.py URL OUT [nconn]
Keeps a .parts file listing completed 64 MB pieces; existing prefix bytes (from a curl partial) are trusted."""
import os, sys, time, threading, urllib.request

url, out = sys.argv[1], sys.argv[2]
nconn = int(sys.argv[3]) if len(sys.argv) > 3 else 4
PIECE = 64 * 2 ** 20

req = urllib.request.Request(url, method='HEAD')
size = int(urllib.request.urlopen(req, timeout=60).headers['Content-Length'])
done_path = out + '.parts'
done = set()
if os.path.exists(done_path):
    done = {int(x) for x in open(done_path).read().split()}
pre = os.path.getsize(out) if os.path.exists(out) else 0
if not os.path.exists(done_path):
    done = {i for i in range(size // PIECE + 1) if (i + 1) * PIECE <= pre}
fd = os.open(out, os.O_RDWR | os.O_CREAT)
os.ftruncate(fd, size)
n = (size + PIECE - 1) // PIECE
todo = [i for i in range(n) if i not in done]
lock = threading.Lock()
t0 = time.time(); got = [0]
print(f'size {size/1e9:.2f} GB, pieces {n}, todo {len(todo)}', flush=True)


def worker():
    while True:
        with lock:
            if not todo:
                return
            i = todo.pop(0)
        a = i * PIECE; b = min(size, a + PIECE) - 1
        for attempt in range(30):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'}), timeout=120)
                data = r.read()
                if len(data) != b - a + 1:
                    raise IOError('short read')
                os.pwrite(fd, data, a)
                with lock:
                    done.add(i); got[0] += len(data)
                    with open(done_path, 'a') as f:
                        f.write(f'{i}\n')
                break
            except Exception as e:
                time.sleep(min(30, 2 + attempt * 2))
        else:
            print('FAILED piece', i, flush=True); os._exit(1)


ths = [threading.Thread(target=worker) for _ in range(nconn)]
for t in ths: t.start()
while any(t.is_alive() for t in ths):
    time.sleep(30)
    print(f'{time.strftime("%H:%M:%S")} {len(done)}/{n} pieces, {got[0]/(time.time()-t0)/1e6:.1f} MB/s', flush=True)
os.close(fd)
assert len(done) == n
os.remove(done_path)
print('COMPLETE', out, flush=True)
