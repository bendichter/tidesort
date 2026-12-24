"""Cut channels with y in [y0, y1) out of a prepared recording: crop.py <dir> <out> <y0> <y1> <sorting for unit depths: model of true units comes from averages>"""
import os, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
d, out, y0, y1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); z = np.load(d + "/gt.npz"); g = z["geom"]; nf = 385 if len(g) == 384 else len(g); k = np.flatnonzero((g[:, 1] >= y0) & (g[:, 1] < y1)); assert (np.diff(k) == 1).all(); a, b = k[0], k[-1] + 1
os.makedirs(out, exist_ok=True); x = np.memmap(d + "/data.bin", "i2", "r").reshape(-1, nf); y = np.memmap(out + "/data.bin", "i2", "w+", shape=(len(x), b - a))
def f(i): y[i:i + 600000] = x[i:i + 600000, a:b]
with ThreadPoolExecutor(6) as ex: list(ex.map(f, range(0, len(x), 600000)))
y.flush(); st, cl = z["st"], z["cl"]; rng = np.random.default_rng(0); K = cl.max() + 1; dep = np.full(K, np.nan)
for u in range(K):  # depth of each true unit from a raw average
    s = st[cl == u]; s = s[(s > 100) & (s < len(x) - 100)]; s = np.sort(rng.choice(s, min(300, len(s)), False)); w = np.mean([x[t - 15:t + 25, :len(g)].astype("f4") for t in s], 0); w -= w.mean(0); w -= np.median(w, 1)[:, None]; dep[u] = g[np.ptp(w, 0).argmax(), 1]
ok = (dep >= y0 + 60) & (dep < y1 - 60); m = ok[cl]; ids = np.flatnonzero(ok); new = np.full(K, -1); new[ids] = np.arange(len(ids)); np.savez(out + "/gt.npz", st=st[m], cl=new[cl[m]], geom=g[a:b], ids=ids, depth=dep[ids]); print("channels", b - a, "units", dict(enumerate(ids.tolist())))
