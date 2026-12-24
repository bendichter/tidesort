"""Size (whitened template norm, in noise sd) of every true unit, from averages at true times in 90 chunks: true_snr.py <dir> <sorting> ; development recordings only."""
import sys, numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "bench"); from tidesort.preprocess import Recording; from tidesort.detect import prefetch; from score import load_sorting, score
d = sys.argv[1]; z = np.load(d + "/gt.npz"); rec = Recording(d + "/data.bin", z["geom"], n_file_channels=385 if len(z["geom"]) == 384 else None); st, cl = z["st"], z["cl"]; o = np.argsort(st, kind="stable"); st, cl = st[o], cl[o]; K = cl.max() + 1
A = torch.zeros((2, K, 61, rec.nc), device=rec.dev); N = np.zeros((2, K)); w = torch.arange(-25, 36, device=rec.dev)
for i, raw in prefetch(rec.read, np.linspace(2, rec.n_chunks - 3, 90).astype(int)):
    x = rec.chunk(i, raw); a, b = np.searchsorted(st, [i * rec.STEP + 100, (i + 1) * rec.STEP - 100]); t = torch.tensor(st[a:b] - i * rec.STEP + rec.PAD, device=rec.dev); c = cl[a:b]; h = np.arange(b - a) % 2
    for s in range(0, b - a, 500):
        y = x[t[s:s + 500, None] + w]; A.view(2 * K, 61, -1).index_add_(0, torch.tensor(h[s:s + 500] * K + c[s:s + 500], device=rec.dev), y)
    np.add.at(N, (h, c), 1)
A = A.cpu().numpy() / np.maximum(N, 1)[..., None, None]; nr = np.sqrt(np.maximum((A[0] * A[1]).sum((1, 2)), 0)); M = A.mean(0); pk = np.ptp(M, 1).max(1); dep = rec.geom[np.ptp(M, 1).argmax(1), 1]  # split halves: unbiased by averaging noise
x = score(z["st"], z["cl"], *load_sorting(sys.argv[2])); s = x["score"]
print("found units: size quantiles 0/10/50/100", np.quantile(nr[s >= .8], [0, .1, .5, 1]).round(1))
for u in np.argsort(nr)[:30]: print(f"unit {u} size {nr[u]:.1f} peak-to-peak {pk[u]:.1f} sd depth {dep[u]:.0f} score {s[u]:.2f}")
print("missed", [(int(u), round(float(nr[u]), 1), int(dep[u]), round(float(s[u]), 2)) for u in np.flatnonzero(s < .8)])
