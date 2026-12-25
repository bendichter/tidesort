"""ks4sim_table.py <ks4sim folder>: tidesort v1 against Kilosort4 on the published recordings, rescored from the saved spikes (markdown)"""
import json, os, sys
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, "bench")
NAMES = [("none", "No drift"), ("med", "Medium drift"), ("high", "High drift"), ("fast", "Fast drift"), ("step", "Step drift"), ("stepNP2", "Step drift, NP2"), ("hyb_NYU37", "Hybrid NYU-37"), ("hyb_ZFM01936", "Hybrid ZFM-01936")]
def one(d, out):
    from score import load_sorting, score, summary
    if not os.path.exists(f"{d}/{out}/spike_times.npy"): return None
    z = np.load(d + "/gt.npz"); st, cl = load_sorting(f"{d}/{out}"); x = score(z["st"], z["cl"], st, cl); s = summary(x, st, cl); f = [f"{d}/{out}/{n}.json" for n in ("result", "time")]; f = [p for p in f if os.path.exists(p)]
    return dict(s, S=x["score"], seconds=json.load(open(f[0]))["seconds"] if f else np.nan)
if __name__ == "__main__":
    R = Parallel(6)(delayed(one)(f"{sys.argv[1]}/{k}", o) for k, _ in NAMES for o in ("v1", "ks4_nb5")); print("| Recording | Units | tidesort found (≥0.9) | Kilosort4 found (≥0.9) | Only tidesort | Only Kilosort4 | False good, tidesort | False good, Kilosort4 | Hours, tidesort / Kilosort4 |\n|---|---|---|---|---|---|---|---|---|"); T = np.zeros(5, int)
    for i, (k, n) in enumerate(NAMES):
        a, b = R[2 * i:2 * i + 2]
        if a is None or b is None: print(f"| {n} | | not finished |"); continue
        A, B = a["S"] >= .8, b["S"] >= .8; hy = k.startswith("hyb"); T += [len(A), A.sum(), B.sum(), (A & ~B).sum(), (B & ~A).sum()]; f = lambda s: "n/a" if hy else s["good_false"]
        print(f"| {n} | {len(A)} | {a['found']} ({a['found90']}) | {b['found']} ({b['found90']}) | {(A & ~B).sum()} | {(B & ~A).sum()} | {f(a)} | {f(b)} | {a['seconds'] / 3600:.1f} / {b['seconds'] / 3600:.1f} |")
    print(f"| **Total** | {T[0]} | **{T[1]}** | **{T[2]}** | {T[3]} | {T[4]} | | | |")
