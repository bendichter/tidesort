import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from score import score; from tidesort import templates as T, cluster as Cl
d = sys.argv[1]; z = np.load(d + "/gt.npz"); q = np.load(d + "/tide_last.npz"); st, cl = np.load(d + "/tide/spike_times.npy"), np.load(d + "/tide/spike_clusters.npy")
st0, cl0 = z["st"], z["cl"]; r = score(st0, cl0, st, cl); W = np.load(d + "/cache.npz")["W"]; TT, pk, dep = q["TT"], q["pk"], q["depth"]; ch = T.neighbors(z["geom"]); g0 = TT.shape[1] // 2
dr = z["drift"] - 20; nc = len(z["geom"]); gr = np.linspace(0, nc - 1, 11)[1:-1]
def wave(k): x = np.zeros((nc, 61)); x[ch[pk[k]]] = TT[k, g0] @ W; return x
for u in np.flatnonzero(r["score"] < .8)[:26]:
    f = r["M"][u] / r["n"][u]; j = np.argsort(-f)[:3]; j = [i for i in j if f[i] > .08]; ids = r["ids"][j]; w = [wave(k) for k in ids]; s = f"unit {u} amp {z['amp'][u]:.0f} depth {z['depth'][u]:.0f} parts " + " ".join(f"{k}:{a:.2f}(z{dep[k]:.0f},n{np.linalg.norm(x):.1f})" for k, a, x in zip(ids, f[j], w))
    if len(ids) > 1:
        sh = range(-6, 7); D = [np.linalg.norm(w[0] - np.roll(w[1], t, 1)) for t in sh]; tr = [np.median(st[cl == k]) / 1e6 for k in ids]
        a, b = st[cl == ids[0]], st[cl == ids[1]]; rf = Cl.refractory(a, b); s += f" | D0 {D[6]:.1f} best {min(D):.1f}@{sh[int(np.argmin(D))]} ccg {rf[0]:.2f} exp {rf[1]:.0f} medtime {tr[0]:.1f} {tr[1]:.1f}"
        i = np.searchsorted(a, b); same = (np.abs(b - a[np.clip(i, 0, len(a) - 1)]) < 20).mean(); s += f" coinc {same:.2f}"
    print(s)
