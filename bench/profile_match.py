"""profile_match.py <recording dir> <checkpoint> [chunks]: where a matching round spends its time (reads no ground truth except the probe geometry)"""
import pickle, sys, time
import numpy as np, torch
sys.path.insert(0, ".")
from tidesort import match as Ma
from tidesort.preprocess import Recording
from tidesort.sort import Sorter, GRID
if __name__ == "__main__":
    d, ck = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6; g = np.load(d + "/gt.npz")["geom"]; t = time.time(); rec = Recording(d + "/data.bin", g, n_file_channels=385 if len(g) == 384 else len(g)); print("setup", round(time.time() - t))
    s = Sorter(rec); s.load_state(ck); T = {"gram": 0.0, "ngram": 0}; ch = list(range(200, rec.n_chunks, max(1, rec.n_chunks // n)))[:n]
    m = Ma.Matcher(rec, s.W, s.TT, s.chans[s.pk], GRID, lambda i, z, f: s.motion.at(np.full(len(z), (i + f) * rec.STEP), z), s.depth, thr=s.thr); print("units", len(s.TT), "L", s.chans.shape[1], "pairs", len(m.idx), "nt", m.nt, "states per chunk", [len(m.states(i)[0]) for i in ch])
    old = m._gram
    def gram(*a): torch.mps.synchronize(); t = time.time(); r = old(*a); T["gram"] += time.time() - t; T["ngram"] += 1; return r
    m._gram = gram; C = {"pursue": [], "clean": []}
    def timed(f, k):
        def h(*a): t = time.time(); c = time.thread_time(); r = f(*a); C[k].append((round(time.time() - t, 2), round(time.thread_time() - c, 2))); return r
        return h
    Ma._pursue, Ma._clean = timed(Ma._pursue, "pursue"), timed(Ma._clean, "clean"); m.run(ch[:1], features=True); C["pursue"].clear(); C["clean"].clear(); T.update(gram=0.0, ngram=0); t = time.time(); r = m.run(ch, features=True); w = time.time() - t; print(f"{len(ch)} chunks {w:.1f} s, overlaps {T['gram']:.1f} s in {T['ngram']} calls, spikes {len(r['st'])}"); print("(wall, cpu) s per chunk", C)
