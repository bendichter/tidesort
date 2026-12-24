import sys, time, numpy as np
sys.path.insert(0, "."); from tidesort.preprocess import Recording; from tidesort import detect as Dt, templates as T, motion as Mo
d = sys.argv[1]; t0 = time.time(); z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"]); ch = T.neighbors(rec.geom)
W, U = Dt.learn_basis(rec); print("basis", round(time.time() - t0, 1)); det = Dt.Detector(rec, W, U, ch); st, c, sc, loc = [], [], [], []
for i in range(rec.n_chunks):
    a = det.detect(i); st.append(a[0]); c.append(a[1]); sc.append(a[2]); loc.append(np.c_[Dt.locate(a[3], ch, a[1], rec.geom, rec.dev)])
st, sc, loc = map(np.concatenate, (st, sc, loc)); print("detected", len(st), "true", len(z["st"]) + len(z["st_mua"]), round(time.time() - t0, 1))
from bench_util import detect_recall
print("recall good", detect_recall(z["st"], z["depth"][z["cl"]], st, loc[:, 1]))
np.savez(d + "/det.npz", st=st, loc=loc, sc=sc)
