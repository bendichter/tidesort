"""Scoring used by the Kilosort4 paper: score = 1 - FP - FN, spikes matched within 0.2 ms (6 samples),
unit found when score >= 0.8. All sorted units are candidates (a superset of the paper's 40 nearest)."""
import argparse, json, os
import numpy as np
from numba import njit


@njit(cache=True)
def _coinc(st0, cl0, st1, cl1, n0, n1, dt):
    """For each (gt, sorted) pair count sorted spikes with a gt spike of that unit within dt (each sorted spike once per gt unit)."""
    M = np.zeros((n0, n1), np.int64); lo = 0; last = np.full(n0, -1)
    for i in range(len(st1)):
        while lo < len(st0) and st0[lo] < st1[i] - dt: lo += 1
        j = lo
        while j < len(st0) and st0[j] <= st1[i] + dt:
            if last[cl0[j]] != i: last[cl0[j]] = i; M[cl0[j], cl1[i]] += 1
            j += 1
    return M


def score(st0, cl0, st1, cl1, n0=None, dt=6):
    o = np.argsort(st0, kind="stable"); st0, cl0 = np.asarray(st0, "i8")[o], np.asarray(cl0, "i8")[o]
    o = np.argsort(st1, kind="stable"); st1, cl1 = np.asarray(st1, "i8")[o], np.asarray(cl1, "i8")[o]
    ids, c1 = np.unique(cl1, return_inverse=True); n0 = n0 or cl0.max() + 1
    M = _coinc(st0, cl0, st1, c1, n0, len(ids), dt)
    N0, N1 = np.bincount(cl0, minlength=n0), np.bincount(c1)
    fn = np.maximum(0, 1 - M / np.maximum(N0, 1)[:, None]); fp = np.maximum(0, 1 - M / N1[None])
    s = 1 - fn - fp; b = s.argmax(1); r = np.arange(n0)
    acc = M / (N0[:, None] + N1[None] - M)
    return dict(score=s[r, b], fn=fn[r, b], fp=fp[r, b], best=ids[b], n=N0, M=M, ids=ids, acc=acc.max(1), S=s)


def good_units(st, cl, fs=30000, thr=0.2):
    """Refractory contamination < thr, estimated as violations within 2 ms relative to the 25-100 ms shoulder."""
    out = {}
    for u in np.unique(cl):
        t = np.sort(st[cl == u]); v = s = 0
        for k in range(1, 400):
            if len(t) <= k: break
            d = t[k:] - t[:-k]; v += ((d <= 60) & (d > 0)).sum(); s += ((d > 750) & (d <= 3000)).sum()
            if d.min() > 3000: break
        out[u] = len(t) > 50 and v / 60 < thr * max(s, 1) / 2250
    return out


def summary(r, st1=None, cl1=None):
    out = dict(found=int((r["score"] >= .8).sum()), total=len(r["score"]), mean=round(float(np.clip(r["score"], 0, 1).mean()), 4),
               found90=int((r["score"] >= .9).sum()), n_sorted=len(r["ids"]))
    if st1 is not None:
        g = good_units(st1, cl1); m = set(r["ids"][(r["S"] >= .8).any(0)])
        out["good"] = int(sum(g.values())); out["good_false"] = int(sum(v and u not in m for u, v in g.items()))
    return out


def load_sorting(d):
    if os.path.exists(os.path.join(d, "spike_times.npy")):
        return np.load(os.path.join(d, "spike_times.npy")).ravel().astype("i8"), np.load(os.path.join(d, "spike_clusters.npy")).ravel().astype("i8")
    z = np.load(os.path.join(d, "dartsort_sorting.npz")); k = z["labels"] >= 0
    return z["times_samples"][k].astype("i8"), z["labels"][k].astype("i8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("gt"); p.add_argument("sorting", nargs="+"); a = p.parse_args()
    z = np.load(a.gt); st0, cl0 = z["st"].astype("i8"), z["cl"].astype("i8")
    if "wfs" in z.files or cl0.max() >= 600: k = cl0 < 600; st0, cl0 = st0[k], cl0[k]
    for s in a.sorting:
        st, cl = load_sorting(s); print(s, json.dumps(summary(score(st0, cl0, st, cl), st, cl)))
