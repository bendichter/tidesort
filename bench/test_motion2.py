import sys, time, numpy as np
from types import SimpleNamespace as NS
sys.path.insert(0, "."); from tidesort import motion as Mo; from tidesort.preprocess import pick_device
d = sys.argv[1]; z = np.load(d + "/gt.npz"); q = np.load(d + "/det.npz"); st, loc, sc = q["st"], q["loc"], q["sc"]; g = z["geom"]; n = int(st.max()) + 1
rec = NS(n=n, fs=30000, geom=g, dev=pick_device(), nc=len(g)); T = int(np.ceil(n / 60000))
dr = z["drift"] - 20; f = max(1, round(len(dr) / T)); dr = dr[:T * f].reshape(-1, f, 9).mean(1); gr = g[np.linspace(0, rec.nc - 1, 11)[1:-1].astype(int), 1]
for kw in [dict(), dict(win=400), dict(win=150)]:
    t0 = time.time(); k = sc > 7; m = Mo.estimate(st[k], loc[k, 1], loc[k, 2], rec, **kw); t = np.arange(T) * 60000
    E = np.stack([m.at(t, x) for x in gr], 1); E = E - np.median(E, 0); G = dr - np.median(dr, 0)
    print(d.split("/")[-1], kw, "rms err", np.sqrt(((E - G) ** 2).mean()).round(2), "true rms", np.sqrt((G ** 2).mean()).round(2), "corr", np.corrcoef(E.ravel(), G.ravel())[0, 1].round(3), "slope", np.polyfit(G.ravel(), E.ravel(), 1)[0].round(2), round(time.time() - t0, 1), "s")
