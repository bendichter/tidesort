"""Ceiling: learn templates from true labels/displacements, then match with them and score."""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "bench")
from tidesort.preprocess import Recording
from tidesort import templates as T
from tidesort.match import Matcher
from score import score, summary
d = sys.argv[1]; tw = sys.argv[2] != "0" if len(sys.argv) > 2 else True; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
z = np.load(d + "/gt.npz"); t0 = time.time(); geom = z["geom"]; rec = Recording(d + "/data.bin", geom, temporal_whiten=tw); print("prep", time.time() - t0)
nch = len(geom); dr = z["drift"] - 20; fb = 60000 if len(dr) <= rec.n_chunks else 6000; gr = np.linspace(0, nch - 1, 11)[1:-1]
yc = geom[:, 1]; q = np.clip(np.arange(nch), gr[0], gr[-1]); Dch = np.stack([np.interp(q, gr, r) for r in dr])
ng = int(z["cl"].max()) + 1; st = np.r_[z["st"], z["st_mua"]]; cl = np.r_[z["cl"], z["cl_mua"]]; o = np.argsort(st); st, cl = st[o], cl[o]; K = cl.max() + 1; cb = z["cb"]
nb = T.neighbors(geom); chans = nb[cb]; NTW, PRE, P = 61, 25, 8
k = (st > 200) & (st < min(mx * 60000, rec.n) - 200); st, cl = st[k], cl[k]
# temporal basis from random spikes' peak channels
rng = np.random.default_rng(0); W = None; snip = []
nch_use = min(mx, rec.n_chunks)
for i in range(0, nch_use, max(1, nch_use // 10)):
    X = rec.chunk(i).cpu().numpy(); j = np.flatnonzero((st // 60000 == i) & (cl < ng)); s = st[j] - i * 60000 + rec.PAD
    for c in range(3): snip.append(X[s[:, None] - PRE + np.arange(NTW), nb[cb[cl[j]], c][:, None]])
sn = np.concatenate(snip); print("noise-std", X.std(0).mean()); u, s, W = np.linalg.svd(sn.T @ sn); W = W[:P].astype("f4"); print("basis energy", (s[:P].sum() / s.sum()).round(3))
wt = torch.tensor(W[:, None], device=rec.dev); F = np.zeros((len(st), chans.shape[1], P), "f2")
for i in range(nch_use):
    j = np.flatnonzero(st // 60000 == i)
    if len(j) == 0: continue
    Y = torch.nn.functional.conv1d(rec.chunk(i).T[:, None], wt); s = torch.tensor(st[j] - i * 60000 + rec.PAD - PRE, device=rec.dev)
    F[j] = Y[torch.tensor(chans[cl[j]], device=rec.dev).long(), :, s[:, None]].cpu().numpy()
print("features", time.time() - t0)
bins = np.arange(-24, 25, 2.0); grid = np.arange(-24, 24.5, 1.0)
db = np.clip(np.round((Dch[st // fb, cb[cl]] + 24) / 2), 0, len(bins) - 1).astype(int)
S, N = T.bin_stats(F, cl, db, K, len(bins)); TT = T.fit(S, N, chans, geom, bins, grid); print("templates", time.time() - t0)
nrm = np.sqrt((TT ** 2).sum((2, 3)).mean(1)); print("norm good", np.percentile(nrm[:ng], [0, 10, 50, 90]).round(1), "mua", np.percentile(nrm[ng:], [0, 10, 50, 90]).round(1))
class Disp:
    def __call__(s, i, depth, f): return Dch[int(np.clip((i + f) * 60000 / fb, 0, len(Dch) - 1)), cb]
m = Matcher(rec, W, TT, chans, grid, Disp(), yc[cb], thr=float(sys.argv[4]) if len(sys.argv) > 4 else 36.0)
for it in range(2):
    r = m.run(range(nch_use), features=True); print("match", time.time() - t0, len(r["st"]))
    r["st"] = r["st"] - int(np.argmax(np.abs(W[0]))) + PRE
    k = z["st"] < nch_use * 60000; sc = score(z["st"][k], z["cl"][k], r["st"], r["cl"], n0=ng); print(it, json.dumps(summary(sc)), "resid/dof", np.median(r["R"]) / (chans.shape[1] * P))
    db = np.clip(np.round((Dch[np.minimum(r["st"] // fb, len(Dch) - 1), cb[r["cl"]]] + 24) / 2), 0, len(bins) - 1).astype(int)
    S, N = T.bin_stats(r["F"], r["cl"], db, K, len(bins)); m.TT = T.fit(S, N, chans, geom, bins, grid)
bad = np.flatnonzero(sc["score"] < .8); print("missed units: score fn fp n norm"); print(np.c_[bad, sc["score"][bad].round(2), sc["fn"][bad].round(2), sc["fp"][bad].round(2), sc["n"][bad], nrm[bad].round(1)][:20])
