import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from score import score; from tidesort import templates as T, cluster as Cl
d = sys.argv[1]; z = np.load(d + "/gt.npz"); q = np.load(d + "/tide_last.npz"); st, cl = np.load(d + "/tide/spike_times.npy"), np.load(d + "/tide/spike_clusters.npy"); W = np.load(d + "/cache.npz")["W"]; TT, pk, dep = q["TT"], q["pk"], q["depth"]
stA, clA = np.r_[z["st"], z["st_mua"]], np.r_[z["cl"], z["cl_mua"]]; r = score(stA, clA, st, cl); own = np.full(len(TT), -1); pur = np.zeros(len(TT)); M = r["M"]; N1 = np.bincount(cl, minlength=len(TT)); own[r["ids"]] = M.argmax(0); pur[r["ids"]] = M.max(0) / N1[r["ids"]]
g = z["geom"]; ch = T.neighbors(g); nc = len(g); n = st.max() + 1; e = np.linspace(0, n, 25); H = np.stack([np.histogram(st[cl == k], e)[0] for k in range(len(TT))]).astype(float); H /= np.sort(H, 1)[:, -4:].mean(1, keepdims=True) + 1e-9
gs = np.arange(TT.shape[1] // 2 - 16, TT.shape[1] // 2 + 17, 4); full = np.zeros((len(TT), len(gs), nc, 61), "f4")
for k in range(len(TT)): full[k][:, ch[pk[k]]] = TT[k][gs] @ W
rows = []
for a in range(len(TT)):
    for b in range(a + 1, len(TT)):
        if abs(dep[a] - dep[b]) > 60: continue
        ov = np.minimum(H[a], H[b]).sum() / max(1e-9, min(H[a].sum(), H[b].sum()))
        if ov > .3: continue
        best = (-1, 0, 0)
        for s in range(-5, 6):
            y = np.roll(full[b], s, 2); num = (full[a] * y).sum((1, 2)); na, nb = (full[a] ** 2).sum((1, 2)) ** .5, (y ** 2).sum((1, 2)) ** .5; c = num / (na * nb + 1e-9); i = c.argmax()
            if c[i] > best[0]: best = (c[i], nb[i] / (na[i] + 1e-9), s)
        rows.append((own[a] == own[b] and min(pur[a], pur[b]) > .5, best[0], best[1], ov, a, b, abs(dep[a] - dep[b])))
rows = np.array(rows, float); t = rows[:, 0] == 1; print("true pairs", t.sum(), "false", (~t).sum()); print("true: cos ratio overlap a b dz"); print(rows[t][np.argsort(-rows[t][:, 1])][:, 1:].round(2)); print("false top"); print(rows[~t][np.argsort(-rows[~t][:, 1])][:12, 1:].round(2))
