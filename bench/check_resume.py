"""check_resume.py <dir> <saved output of a whole run> <scratch> [saves]...: a run with features forced to disk, killed right after the given numbers of saves
and continued each time, must equal the uninterrupted run"""
import os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, ".")
if __name__ == "__main__":
    d, old, o = sys.argv[1:4]; os.makedirs(o, exist_ok=True); c = o + "/cut.ckpt"
    if os.environ.get("STOP_AFTER"):
        from tidesort import match as Ma
        from tidesort.preprocess import Recording
        from tidesort.sort import Sorter
        k = int(os.environ["STOP_AFTER"]); run = Ma.Matcher.run; save = Sorter.save_state; n = []; Ma.Matcher.run = lambda self, *a, **q: run(self, *a, **{**q, "limit": 1e6})
        def counted(self, *a, **q):
            save(self, *a, **q); n.append(1)
            if len(n) == k: print("killed after save", k, "round", a[1], "stage", (a[2] if len(a) > 2 and a[2] else {}).get("stage", "round finished"), flush=True); os._exit(9)
        Sorter.save_state = counted; g = np.load(d + "/gt.npz")["geom"]; Sorter(Recording(d + "/data.bin", g, n_file_channels=len(g))).run(o + "/cut", checkpoint=c); sys.exit()
    if os.path.exists(c): os.remove(c)
    for k in sys.argv[4:] + ["1000000"]:
        log = f"{o}/part_{k}.log"  # a file: worker processes of the killed run would keep a pipe open
        with open(log, "w") as f: r = subprocess.run([sys.executable, *sys.argv[:4]], env=dict(os.environ, STOP_AFTER=k), stdout=f, stderr=f)
        t = open(log).read(); print("\n".join(l for l in t.splitlines() if "killed" in l or "continuing" in l) if r.returncode in (0, 9) else t[-1500:], flush=True)
    ok = {f: np.array_equal(np.load(f"{d}/{old}/{f}.npy"), np.load(f"{o}/cut/{f}.npy")) for f in ("spike_times", "spike_clusters", "amplitudes", "scores")}; print(d.split("/")[-1], "identical:", ok); sys.exit(not all(ok.values()))
