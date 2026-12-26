"""spikeforest_score.py <folder with recordings> [out.json]: scores by the rules in SPIKEFOREST.md, for the recordings on which every run has finished or failed."""
import glob, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
RUNS = ("tidesort_default", "kilosort4_0", "kilosort4_1", "lupin_0", "lupin_1")
FIXED = ("tidesort_a3", "tidesort_a2", "tidesort_default")  # column "tidesort_fixed": the newest released version that was run on the recording. 0.2.0a2 and 0.2.0a3 were run where they could change the result


def one(d):
    import spikeinterface.core as sc, spikeinterface.comparison as cmp
    z = np.load(d + "/gt.npz"); fs = float(z["fs"]); mk = lambda st, cl: sc.NumpySorting.from_samples_and_labels([st], [cl], fs); gt = mk(z["st"], z["cl"]); n = len(z["snr"]); r = dict(name=os.path.basename(d), channels=len(z["geom"]), snr=[float(x) for x in z["snr"]], runs={})
    for k in (*RUNS, "tidesort_fixed"):
        o = f"{d}/{k}" if k in RUNS else next(f"{d}/{v}" for v in FIXED if os.path.exists(f"{d}/{v}/run.json") or os.path.exists(f"{d}/{v}/failed.json"))
        if os.path.exists(o + "/failed.json"): r["runs"][k] = dict(failed=True, accuracy=[0.0] * n); continue
        st, cl = np.load(o + "/spike_times.npy").ravel().astype("i8"), np.load(o + "/spike_clusters.npy").ravel().astype("i8"); q = np.argsort(st, kind="stable"); st, cl = st[q], cl[q]; a = np.zeros(n)
        if len(st): p = cmp.compare_sorter_to_ground_truth(gt, mk(st, cl), exhaustive_gt=False, delta_time=0.4).agreement_scores; a[np.asarray(p.index).astype(int)] = p.to_numpy().astype(float).max(1)  # accuracy of the best match. get_performance() would report every accuracy below 0.5 as 0
        r["runs"][k] = dict(failed=False, accuracy=[round(float(x), 4) for x in a], n_sorted=len(np.unique(cl)), seconds=json.load(open(o + "/run.json"))["seconds"])
    return r


if __name__ == "__main__":
    D = [d for d in sorted(glob.glob(sys.argv[1] + "/*")) if os.path.exists(d + "/info.json") and all(os.path.exists(f"{d}/{k}/{f}.json") for k in RUNS for f in ("run", "failed") if not os.path.exists(f"{d}/{k}/{'failed' if f == 'run' else 'run'}.json"))]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, D))
    if len(sys.argv) > 2: open(sys.argv[2], "w").write("[\n" + ",\n".join(json.dumps(r) for r in R) + "\n]\n")
    grp = lambda r: ("4 channels, " if r["channels"] < 10 else "") + ("paired " + r["name"].split("-")[1] if r["name"].startswith("paired") else f"{r['channels']} ch " + re.sub(r"-(siprobe|tetrode)-rec-\d+c-\d+s-\d+$", "", r["name"]))
    print(len(R), "recordings"); G = {}
    for r in R: G.setdefault(grp(r), []).append(r)
    P = [r for r in R if r["name"].startswith("paired") and r["channels"] >= 10]; G["ALL PAIRED >= 16 ch"] = P; G["  of these, SNR >= 8"] = [r for r in P if r["snr"][0] >= 8]
    for g, x in sorted(G.items()):
        if not x: continue
        pr = "paired" in g.lower() or "of these" in g; print(f"\n{g}: {len(x)} recordings, {sum(len(r['snr']) if pr else sum(s >= 8 for s in r['snr']) for r in x)} units")
        for k in (*RUNS, "tidesort_fixed"):
            a = np.array([v for r in x for v, s in zip(r["runs"][k]["accuracy"], r["snr"]) if pr or s >= 8]); f = sum(r["runs"][k]["failed"] for r in x); print(f"   {k:17s} accuracy>=0.8: {int((a >= .8).sum()):3d} of {len(a):3d}   mean {a.mean():.3f}   failed runs {f}")
    print("\npaired neuron accuracy:", *RUNS, "tidesort_fixed")
    for r in sorted(P, key=lambda r: -r["snr"][0]): print(f"  {r['name']:42s} snr {r['snr'][0]:5.1f} ", *["fail " if r["runs"][k]["failed"] else f"{r['runs'][k]['accuracy'][0]:.2f} " for k in (*RUNS, "tidesort_fixed")])
