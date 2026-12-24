"""ks4_motion.py <dir> <ks4 output>: Kilosort4's drift estimate against the movement measured from the true spikes' waveforms"""
import sys, numpy as np
if __name__ == "__main__":
    d, o = sys.argv[1:3]; z = np.load(d + "/gt.npz"); g = z["geom"]; x = np.memmap(d + "/data.bin", "i2", "r").reshape(-1, len(g)); st, cl = z["st"], z["cl"]
    ops = np.load(f"{d}/{o}/ops.npy", allow_pickle=True).item(); ds = np.asarray(ops["dshift"]); nt = ops["batch_size"]; T = 5 * 30000; nb = len(x) // T
    amp = []
    for u in range(cl.max() + 1):
        t = st[cl == u]; t = t[(t > 50) & (t < len(x) - 50)][:100]; w = np.mean([x[q - 20:q + 40] for q in t], 0); p = np.ptp(w, 0); y = g[p.argmax(), 1]; amp.append(p.max() if g[:, 1].min() + 60 < y < g[:, 1].max() - 60 else 0)
    tr = []
    for u in np.argsort(amp)[::-1][:12]:
        t = st[cl == u]; t = t[(t > 50) & (t < len(x) - 50)]; b = t // T; r = np.full(nb, np.nan)
        for i in range(nb):
            q = t[b == i][:80]
            if len(q) > 8: p = np.ptp(np.mean([x[k - 20:k + 40] for k in q], 0), 0) ** 2; p[p < .05 * p.max()] = 0; r[i] = (p * g[:, 1]).sum() / p.sum()
        tr.append(r - np.nanmedian(r))
    true = np.nanmedian(tr, 0); e = np.array([ds[int(i * T / nt):int((i + 1) * T / nt)].mean() for i in range(nb)]); e -= np.median(e); m = np.isfinite(true); c = np.corrcoef(e[m], true[m])[0, 1]; k = np.polyfit(true[m], e[m], 1)[0]
    print(d.split("/")[-1], o, "true range um", np.ptp(true[m]).round(1), "Kilosort4 range", np.ptp(ds).round(1), "correlation", c.round(3), "slope", k.round(2), "residual sd um", np.std(e[m] - np.sign(k) * true[m]).round(1))
