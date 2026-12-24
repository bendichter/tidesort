"""check_same.py <dir> <saved output of an older version> <scratch>: the current code, with features forced to disk, must give the same sorting"""
import sys, numpy as np
sys.path.insert(0, ".")
if __name__ == "__main__":
    from tidesort import match as Ma
    from tidesort.preprocess import Recording
    from tidesort.sort import Sorter
    d, old, o = sys.argv[1:4]; run = Ma.Matcher.run; kinds = []
    def forced(self, *a, **k): k["limit"] = 1e6; r = run(self, *a, **k); kinds.append(type(r.get("F")).__name__); return r
    Ma.Matcher.run = forced; g = np.load(d + "/gt.npz")["geom"]; Sorter(Recording(d + "/data.bin", g, n_file_channels=len(g)), log=lambda *a: None).run(o); ok = {}
    for f in ("spike_times", "spike_clusters", "amplitudes", "scores"): a, b = np.load(f"{d}/{old}/{f}.npy"), np.load(f"{o}/{f}.npy"); ok[f] = np.array_equal(a, b)
    print(d.split("/")[-1], "features kept as", kinds, len(a), len(b), "identical:", ok); sys.exit(not all(ok.values()))
