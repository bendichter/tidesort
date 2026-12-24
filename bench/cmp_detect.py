import sys, numpy as np
sys.path.insert(0, "."); from tidesort.preprocess import Recording; from tidesort import detect as D, templates as T
d = sys.argv[1]; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"]); q = np.load(d + "/cache.npz"); det = D.Detector(rec, q["W"], q["U"], T.neighbors(rec.geom))
for i in (7, 300):
    st, ch, sc, F = det.detect(i); k = (q["st"] >= i * 60000) & (q["st"] < (i + 1) * 60000); a, b = set(zip(st.tolist(), ch.tolist())), set(zip(q["st"][k].tolist(), q["ch"][k].tolist()))
    print("chunk", i, "new", len(a), "old", len(b), "shared", len(a & b), "only-new scores", np.sort([s for t, c, s in zip(st, ch, sc) if (t, c) not in b])[:8].round(3), "repeat identical", set(zip(*[x.tolist() for x in det.detect(i)[:2]])) == a)
