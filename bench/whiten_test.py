"""How separable are true units under different whitening? For each unit: matched filter from half the chunks applied to the other half.
Reports the rate (Hz) of false threshold crossings at the level that keeps 85% of true spikes. whiten_test.py <dir> <recording kwargs as python dict>..."""
import sys, numpy as np, torch
sys.path.insert(0, "."); from tidesort.preprocess import Recording
d = sys.argv[1]; z = np.load(d + "/gt.npz"); st, cl = z["st"], z["cl"]; o = np.argsort(st, kind="stable"); st, cl = st[o], cl[o]; K = cl.max() + 1; out = {}
for a in sys.argv[2:]:
    rec = Recording(d + "/data.bin", z["geom"], n_file_channels=385 if len(z["geom"]) == 384 else None, **eval(a)); dev = rec.dev; w = torch.arange(-25, 36, device=dev); I = np.linspace(3, rec.n_chunks - 4, 160).astype(int); A = torch.zeros((K, 61, rec.nc), device=dev); N = np.zeros(K)
    def ev(i): lo, hi = np.searchsorted(st, [i * rec.STEP, (i + 1) * rec.STEP]); return st[lo:hi] - i * rec.STEP + rec.PAD, cl[lo:hi]
    for i in I[::2]:
        x = rec.chunk(int(i)); t, c = ev(i); A.index_add_(0, torch.tensor(c, device=dev), x[torch.tensor(t, device=dev)[:, None] + w]) if len(t) else None; np.add.at(N, c, 1)
    M = A / torch.tensor(np.maximum(N, 1), dtype=torch.float32, device=dev)[:, None, None]; e = M.pow(2).sum(1); M = M * (e > .06 * e.amax(1, keepdim=True) + 3 * 61 / torch.tensor(np.maximum(N, 1), dtype=torch.float32, device=dev)[:, None])[:, None]; nr = M.pow(2).sum((1, 2)).sqrt(); M = M / nr[:, None, None]
    hit = [[] for _ in range(K)]; bg = [[] for _ in range(K)]
    for i in I[1::2]:
        x = rec.chunk(int(i)); B = torch.nn.functional.conv1d(x.T[None], M.transpose(1, 2))[0]; t, c = ev(i); B = torch.nn.functional.max_pool1d(B[None], 9, 1, 4)[0].cpu().numpy(); raw = B  # best within 4 samples
        for u in range(K):
            q = t[c == u] - 25; hit[u].append(raw[u, q]); y = raw[u].copy()
            for s in q: y[max(0, s - 30):s + 31] = -9
            y = y[rec.PAD:rec.PAD + rec.STEP]; b = y[:len(y) // 20 * 20].reshape(-1, 20).max(1); bg[u].append(b)
    r = np.zeros((K, 3))
    for u in range(K): h, b = np.concatenate(hit[u]), np.concatenate(bg[u]); th = np.quantile(h, .15); r[u] = nr[u].item(), (b > th).sum() / (len(I[1::2]) * 2), np.median(h)
    out[a] = r; print("done", a, flush=True)
print("false-crossing rate (Hz) at 85% recall [template size]"); print("unit".ljust(9), "  ".join(a[:34].ljust(34) for a in out))
ids = z["ids"] if "ids" in z.files else np.arange(K)
for u in np.argsort(list(out.values())[0][:, 0]): print(f"{ids[u]:<9d}", "  ".join(f"{r[u, 1]:8.2f} [{r[u, 0]:.1f}]".ljust(34) for r in out.values()))
