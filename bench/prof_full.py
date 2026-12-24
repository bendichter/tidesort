import sys, time, numpy as np, torch
sys.path.insert(0, "."); from tidesort.preprocess import Recording; from tidesort import detect as D, templates as T
d = sys.argv[1]; g = np.load(d + "/gt.npz")["geom"]; sync = torch.mps.synchronize; t0 = time.time(); rec = Recording(d + "/data.bin", g, n_file_channels=385); print("init", round(time.time() - t0, 1), flush=True); ch = T.neighbors(g)
t0 = time.time(); W, U = D.learn_basis(rec); print("basis", round(time.time() - t0, 1), flush=True); det = D.Detector(rec, W, U, ch)
for i in (100, 101, 102):
    a = time.time(); x = rec.read(i); b = time.time(); X = rec.chunk(i); sync(); c = time.time(); Y = torch.nn.functional.conv1d(X.T[:, None], det.wt); sync(); e = time.time(); r = det.detect(i, Y); sync(); f = time.time(); D.locate(r[3], ch, r[1], g, rec.dev); h = time.time()
    print("read %.0f chunk(incl read) %.0f conv %.0f detect %.0f locate %.0f ms, spikes %d" % (*[1000 * v for v in (b - a, c - b, e - c, f - e, h - f)], len(r[0])), flush=True)
