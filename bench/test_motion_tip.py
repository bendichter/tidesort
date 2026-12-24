"""Initial motion error with and without coupling between depth windows, on intact detections and with a nearly silent top third plus spurious spikes: test_motion_tip.py <dir>..."""
import sys, time, numpy as np
from types import SimpleNamespace as NS
sys.path.insert(0, "."); from tidesort import motion as Mo; from tidesort.preprocess import pick_device
for d in sys.argv[1:]:
    z = np.load(d + "/gt.npz"); q = np.load(d + "/cache.npz"); st, y, a = q["st"], q["pos"][:, 1], q["amp"]; k = a > 7; st, y, a = st[k], y[k], a[k]; g = z["geom"]; n = 36000000
    rec = NS(n=n, fs=30000, geom=g, dev=pick_device(), nc=len(g)); T = 600; dr = z["drift"] - 20; f = max(1, round(len(dr) / T)); dr = dr[:T * f].reshape(-1, f, 9).mean(1); gr = g[np.linspace(0, rec.nc - 1, 11)[1:-1].astype(int), 1]; G = dr - np.median(dr, 0)
    rng = np.random.default_rng(0); top = y > np.quantile(g[:, 1], 0.67); kp = ~top | (rng.random(len(y)) < 0.01); m = 3000
    junk = (np.r_[st[kp], rng.integers(0, n, m)], np.r_[y[kp], rng.uniform(np.quantile(g[:, 1], 0.67), g[:, 1].max(), m)], np.r_[a[kp], rng.exponential(2, m) + 7]); o = np.argsort(junk[0]); junk = tuple(x[o] for x in junk)
    for name, x in (("intact", (st, y, a)), ("silent top", junk)):
        for sw in (0, 8):
            t0 = time.time(); mo = Mo.estimate(*x, rec, sweeps=sw); E = np.stack([mo.at(np.arange(T) * 60000 + 30000, c) for c in gr], 1); E = E - np.median(E, 0)
            print(d.split("/")[-1], name, "sweeps", sw, "rms", np.sqrt(((E - G) ** 2).mean(0)).round(1), "range", np.ptp(mo.disp, 0).round(0), "noise", mo.noise.round(1), round(time.time() - t0, 1), "s", flush=True)
