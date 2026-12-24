"""Follow true units through discovery: from a finished sorting, redo match on a chunk subset, detect in the residual, cluster, and report where each missed true unit is lost."""
import sys, os, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from tidesort.preprocess import Recording; from tidesort import sort as S, motion as Mo, detect as Dt; from score import score, load_sorting
d, o = sys.argv[1:3]; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"]); m = np.load(o + "/model.npz"); s = S.Sorter(rec); s.W, s.U = Dt.learn_basis(rec); s.TT, s.pk, s.depth = m["TT"], m["pk"], m["depth"]; T = len(m["disp"]); s.motion = Mo.Motion(m["disp"], m["z"], int(round(rec.n / T / 100)) * 100)
ch = range(1, rec.n_chunks, 3); r = s.match(chunks=ch); s.refit(r); sc = score(z["st"], z["cl"], *load_sorting(o))["score"]; miss = np.flatnonzero(sc < .8); inch = lambda t: (t // rec.STEP) % 3 == 1
true = {u: np.sort(z["st"][z["cl"] == u]) for u in miss}; true = {u: t[inch(t)] for u, t in true.items()}
def frac(t, u, w=8): t = np.sort(t); a = true[u]; i = np.searchsorted(t, a).clip(1, len(t) - 1); return np.mean(np.minimum(abs(a - t[i - 1]), abs(a - t[i])) <= w)
def near(st, y, u, h=60): return st[np.abs(y - z["depth"][u]) < h]
print("resid", np.median(r["R"]) / s.TT[0, 0].size)
for u in miss: print("unit", z["ids"][u], "depth", z["depth"][u], "n", len(true[u]), "matched by any nearby unit", frac(near(r["st"], s.depth[r["cl"]], u), u).round(2), "chance", frac(near(r["st"], s.depth[r["cl"]], u) + 5000, u).round(2))
old = s.initial_clusters; keep = {}
def ic(*a, **k):
    x = old(*a, **k); keep["S"] = x; keep["st"], keep["pos"], keep["amp"] = s.st, s.pos, s.amp; return x
s.initial_clusters = ic; K0 = len(s.TT); n = s.discover(r, chunks=ch); print("discovered", n, "residual detections", len(keep["st"]))
for u in miss:
    t = near(keep["st"], keep["pos"][:, 1], u); print("unit", z["ids"][u], "in residual detections", frac(t, u).round(2), "chance", frac(t + 5000, u).round(2), "| clusters:", [(len(c), round(float(np.mean(np.isin((keep["st"][c][:, None] + np.arange(-8, 9)), true[u]).any(1))), 2)) for c in keep["S"] if np.isin(keep["st"][c][:, None] + np.arange(-8, 9), true[u]).any(1).mean() > .15])
nr = np.sqrt((s.TT[:, 40] ** 2).sum((1, 2))); mx = np.sqrt((s.TT ** 2).sum((2, 3)).max(1)); own = [max(((np.isin(keep["st"][c][:, None] + np.arange(-8, 9), true[u]).any(1).mean(), int(z["ids"][u])) for u in miss)) for c in keep["S"] if len(c) >= 20]
print("new units before matching:"); TT0 = s.TT.copy()
for k in range(K0, len(s.TT)):
    c = [q for q in keep["S"] if len(q) >= 20][k - K0]; d_ = s.motion.at(keep["st"][c], np.full(len(c), s.depth[k])); print(k, "n", len(c), "median residual amp", np.median(keep["amp"][c]).round(1), "template norm at 0:", nr[k].round(1), "max over grid", mx[k].round(1), "displacement range", d_.min().round(1), d_.max().round(1), "pk", s.pk[k], "depth", s.depth[k].round(0), "owner", own[k - K0][1] if own[k - K0][0] > .5 else "-")
r = s.match(chunks=ch); n = np.bincount(r["cl"], minlength=len(s.TT)); print("matched counts", n[K0:].tolist())
