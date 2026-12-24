import sys, time, numpy as np, torch
sys.path.insert(0, "."); from tidesort.preprocess import Recording; from tidesort import detect as D, templates as T
d = sys.argv[1]; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"]); q = np.load(d + "/cache.npz"); ch = T.neighbors(rec.geom); det = D.Detector(rec, q["W"], q["U"], ch)
sync = (lambda: torch.mps.synchronize()) if rec.dev.type == "mps" else (lambda: None)
def t(f, n=5):
    f(); sync(); a = time.time(); [f() for _ in range(n)]; sync(); return round((time.time() - a) / n * 1000, 1)
x = rec.chunk(5); Y = torch.nn.functional.conv1d(x.T[:, None], det.wt); zz = torch.einsum("p,cpt->ct", det.Ut[0], Y); s = det.S[0]
print("read", t(lambda: rec.read(7)), "chunk", t(lambda: rec.chunk(7)), "median", t(lambda: x.median(1).values), "fft", t(lambda: torch.fft.irfft(torch.fft.rfft(x, dim=0) * rec.H, n=rec.NFFT, dim=0)))
print("conv", t(lambda: torch.nn.functional.conv1d(x.T[:, None], det.wt)), "einsum", t(lambda: torch.einsum("p,cpt->ct", det.Ut[0], Y)), "spatial", t(lambda: s @ zz), "localmax", t(lambda: D._localmax(zz, 12, det.nb)), "detect", t(lambda: det.detect(7, Y)))
a = det.detect(7, Y); q0 = np.load(d + "/cache.npz"); k = q0["st"] // 60000 == 7; print("same detections as before:", np.array_equal(np.sort(q0["st"][k]), np.sort(a[0]))); print("locate", t(lambda: D.locate(a[3], ch, a[1], rec.geom, rec.dev)), len(a[0]))
