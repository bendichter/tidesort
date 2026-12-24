"""check_resume.py <dir> <scratch> <whole|cut>: a run stopped during round 4 and continued must equal an uninterrupted one (run both, then `compare`)"""
import os, sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench")
if __name__ == "__main__":
    d, o, m = sys.argv[1:4]
    if m == "compare":
        a, b = ([np.load(f"{o}/{k}/{f}.npy") for f in ("spike_times", "spike_clusters")] for k in ("whole", "cut")); same = all(np.array_equal(x, y) for x, y in zip(a, b)); print("identical" if same else "DIFFERENT", len(a[0]), len(b[0]), "units", len(np.unique(a[1])), len(np.unique(b[1]))); sys.exit(not same)
    from tidesort.preprocess import Recording
    from tidesort.sort import Sorter
    g = np.load(d + "/gt.npz")["geom"]; new = lambda: Sorter(Recording(d + "/data.bin", g, n_file_channels=len(g))); n = []; c = o + "/cut.ckpt"
    if m == "cut":
        def stop(*a):
            n.append(1)
            if len(n) == 4: raise KeyboardInterrupt
        try: new().run(o + "/cut", checkpoint=c, evaluate=stop)
        except KeyboardInterrupt: print("stopped in round", len(n) - 1, flush=True)
        assert os.path.exists(c)
        new().run(o + "/cut", checkpoint=c)
    else: new().run(o + "/whole")
