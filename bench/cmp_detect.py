import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from tidesort.preprocess import Recording; from tidesort import detect as D, templates as T
d = sys.argv[1]; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"]); q = np.load(d + "/cache.npz"); det = D.Detector(rec, q["W"], q["U"], T.neighbors(rec.geom))
import time; from bench_util import detect_recall
S, Z, t0 = [], [], time.time(); R = range(0, 60)
for i in R:
    st, ch, sc, F = det.detect(i); S.append(st); Z.append(D.locate(F, T.neighbors(rec.geom), ch, rec.geom, rec.dev)[0][:, 1])
t1 = time.time() - t0; k = z["st"] < 60 * 60000; kq = q["st"] < 60 * 60000; gz = z["depth"][z["cl"][k]]; st = np.concatenate(S)
print("recall new", detect_recall(z["st"][k], gz, st, np.concatenate(Z)), "n", len(st), "| old", detect_recall(z["st"][k], gz, q["st"][kq], q["pos"][kq, 1]), "n", kq.sum(), "| ms/chunk", round(1000 * t1 / 60, 1))
