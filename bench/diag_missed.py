"""Why were true units missed? diag_missed.py <gt.npz> <sorting dir>: for each unit scoring < 0.8, the sorted units holding its spikes, with counts, purity and size."""
import sys, numpy as np
sys.path.insert(0, "bench"); from score import load_sorting, score
z = np.load(sys.argv[1]); st, cl = load_sorting(sys.argv[2]); x = score(z["st"], z["cl"], st, cl); o = np.argsort(st, kind="stable"); st, cl = st[o], cl[o]; n = np.bincount(cl)
try: m = np.load(sys.argv[2] + "/model.npz"); nr = np.sqrt((m["TT"][:, m["TT"].shape[1] // 2] ** 2).sum((1, 2))); dep = m["depth"]
except FileNotFoundError: nr = dep = np.zeros(len(n))
T = st.max() / 30000
for u in np.flatnonzero(x["score"] < .8):
    a = np.sort(z["st"][z["cl"] == u]); C = {}; hit = np.zeros(len(a), bool)
    lo, hi = np.searchsorted(st, a - 9), np.searchsorted(st, a + 10); q = np.repeat(np.arange(len(a)), hi - lo); j = np.arange(len(q)) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + np.repeat(lo, hi - lo); c = np.bincount(np.unique(q.astype("i8") * len(n) + cl[j]) % len(n), minlength=len(n))
    ex = n / st.max() * 19 * len(a); s = np.argsort(-(c - ex))[:5]; s = [k for k in s if c[k] - ex[k] > .03 * len(a)]
    print(f"true {u} n {len(a)} ({len(a) / T:.1f} Hz) score {x['score'][u]:.2f} fn {x['fn'][u]:.2f} fp {x['fp'][u]:.2f} |", " ".join(f"[{k} n={n[k]} holds {c[k] / len(a):.2f} purity {c[k] / n[k]:.2f} size {nr[k]:.0f} z {dep[k]:.0f}]" for k in s))
