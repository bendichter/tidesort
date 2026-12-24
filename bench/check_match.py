"""check_match.py <old match.py> <recording> <checkpoint> [chunks]: the current matcher must give exactly the output of an older one"""
import importlib.util, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
import tidesort.match as New
from tidesort.preprocess import Recording
from tidesort.sort import Sorter, GRID
if __name__ == "__main__":
    f, d, ck = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 4; sp = importlib.util.spec_from_file_location("tidesort.match_old", f); Old = importlib.util.module_from_spec(sp); sys.modules["tidesort.match_old"] = Old; sp.loader.exec_module(Old)
    g = np.load(d + "/gt.npz")["geom"]; rec = Recording(d + "/data.bin", g, n_file_channels=385 if len(g) == 384 else len(g)); s = Sorter(rec); s.load_state(ck); R = []; ch = list(range(3, rec.n_chunks, max(1, rec.n_chunks // n)))[:n]
    for M in (Old, New):
        m = M.Matcher(rec, s.W, s.TT, s.chans[s.pk], GRID, lambda i, z, f: s.motion.at(np.full(len(z), (i + f) * rec.STEP), z), s.depth, thr=s.thr); m.run(ch[:1], features=True); t = time.time(); R.append(m.run(ch, features=True)); print(M.__name__, round(time.time() - t, 1), "s for", len(ch), "chunks", flush=True)
    a, b = R; ok = {k: a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in a}; print("spikes", len(a["st"]), len(b["st"]), "identical:", ok); sys.exit(not all(ok.values()))
