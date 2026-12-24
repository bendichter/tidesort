"""false_kinds.py <dir> <sorting>...: what the "good" (clean refractory period) units that match no true unit are made of"""
import sys, numpy as np
sys.path.insert(0, "bench")
from score import load_sorting
if __name__ == "__main__":
    d = sys.argv[1]; z = np.load(d + "/gt.npz"); gt, gc = z["st"], z["cl"]; o = np.argsort(gt, kind="stable"); gt, gc = gt[o], gc[o]
    for name in sys.argv[2:]:
        st, cl = load_sorting(d + "/" + name); sc = np.load(d + f"/{name}/scores.npy"); i = np.clip(np.searchsorted(gt, st), 1, len(gt) - 1); rows = []
        # nearest true spike of any unit is ambiguous in dense data, so ask for each sorted unit which true unit covers most of it
        for u in np.unique(cl):
            t = st[cl == u]; n = len(t); r = np.diff(np.sort(t)); viol = (r < 45).mean() if n > 1 else 0; best = (0, 0, -1)
            for g in np.unique(gc[np.unique(np.clip(np.searchsorted(gt, t[:: max(1, n // 60)]) + np.arange(-3, 4)[:, None], 0, len(gt) - 1))]):
                a = gt[gc == g]; j = np.clip(np.searchsorted(a, t), 1, len(a) - 1); m = np.minimum(np.abs(a[j] - t), np.abs(a[j - 1] - t)) <= 9
                if m.mean() > best[0]: best = (m.mean(), m.sum() / len(a), g)
            rows.append((n, np.median(sc[cl == u]), viol, *best))
        x = np.array(rows); main = np.zeros(len(x), bool)
        for g in np.unique(x[:, 5]): k = np.flatnonzero(x[:, 5] == g); main[k[np.argmax(x[k, 3] * x[k, 4])]] = True
        q = x[:, 2] < 0.01; piece = q & ~main & (x[:, 3] > .7); noise = q & ~main & (x[:, 3] <= .7); T = main & (x[:, 4] > .7) & (x[:, 3] > .8)
        for nm, m in (("true", T), ("pieces of a true unit", piece), ("other", noise)): print(name, nm, int(m.sum()), "spikes", np.percentile(x[m, 0], [10, 50, 90]).astype(int), "score", np.percentile(x[m, 1], [5, 25, 50, 75, 95]).round(1), "purity", np.median(x[m, 3]).round(2))
