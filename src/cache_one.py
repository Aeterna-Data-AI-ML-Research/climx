import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ref'))
import numpy as np, fullres as fr, rnNSE, time
nc, out, tag = sys.argv[1:4]
m, _ = rnNSE._decode_mask()
land = np.where(m.ravel() >= 0)[0]
fr.build_cache(nc, out, tag, land, log=lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True))
print('DONE', tag, flush=True)
