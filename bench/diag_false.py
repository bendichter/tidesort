"""What are the false-positive units? For each unit without a true match, the fraction of its spikes within 1 ms of a true spike of its most coincident unit, and that unit's size: diag_false.py <gt> <sorting dir>"""
import sys, numpy as np
sys.path.insert(0, "bench"); from score import load_sorting, score
z = np.load(sys.argv[1]); st, cl = load_sorting(sys.argv[2]); x = score(z["st"], z["cl"], st, cl); m = np.load(sys.argv[2] + "/model.npz"); nr = np.sqrt((m["TT"][:, m["TT"].shape[1] // 2] ** 2).sum((1, 2)))
G = {u: np.sort(z["st"][z["cl"] == u]) for u in np.unique(z["cl"])}; n = np.bincount(cl); T = max(z["st"].max(), 1)
def coin(a, b, w):
    i = np.searchsorted(b, a).clip(1, len(b) - 1); return np.mean(np.minimum(abs(a - b[i - 1]), abs(a - b[i])) <= w)
best = {}
for u in np.unique(cl):
    a = np.sort(st[cl == u]); c = {g: (coin(a, b, 8), coin(a, b, 45), len(b) * 90 / T) for g, b in G.items()}; g = max(c, key=lambda q: c[q][1] - c[q][2]); best[u] = (g,) + c[g]
own = {}
for u, (g, s, w, ch) in best.items():
    if s > .5: own.setdefault(g, []).append(u)
print("unit  n  norm | true unit  near(0.27ms)  near(1.5ms) chance | sorted units that share this true unit")
for u in sorted(best, key=lambda q: (best[q][0], -n[q])):
    g, s, w, ch = best[u]; print(u, n[u], nr[u].round(0), "|", g, len(G[g]), s.round(2), w.round(2), round(ch, 2), "|", [(int(v), int(n[v]), int(nr[v])) for v in own.get(g, []) if v != u][:5])
print("missed", [(int(i), round(float(s), 2)) for i, s in enumerate(x["score"]) if s < .8])
