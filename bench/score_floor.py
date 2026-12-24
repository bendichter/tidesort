"""score_floor.py <sorting> <dir>...: effect of leaving out units whose median spike score is below a floor (tuning recordings only)"""
import sys, numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, "bench")
def one(d, name):
    from score import load_sorting, score, summary
    z = np.load(d + "/gt.npz"); st, cl = load_sorting(d + "/" + name); sc = np.load(d + f"/{name}/scores.npy"); med = np.array([np.median(sc[cl == u]) if (cl == u).any() else 0 for u in range(cl.max() + 1)]); r = []
    for f in (0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.3):
        m = med[cl] >= f; s = summary(score(z["st"], z["cl"], st[m], cl[m]), st[m], cl[m]); r.append(f"{f}: {s['found']}/{s['found90']} false {s['good_false']}")
    x = score(z["st"], z["cl"], st, cl); return d.split("/")[-1], name, "lowest medians of found units", np.sort(med[x["best"][x["score"] >= .8]])[:5].round(2), " | ".join(r)
if __name__ == "__main__":
    for r in Parallel(6)(delayed(one)(d, sys.argv[1]) for d in sys.argv[2:]): print(*r)
