"""Probe motion: decentralized registration of depth-amplitude rasters."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d


class Motion:
    """disp[t_bin, node] in um, bins of `bin` samples, nodes at depth `z`."""

    def __init__(self, disp, z, bin, sub=1): self.disp, self.z, self.bin = np.asarray(disp, "f4"), np.asarray(z, "f4"), bin

    def at(self, st, depth):
        b = np.clip(np.asarray(st) // self.bin, 0, len(self.disp) - 1).astype(int); depth = np.broadcast_to(np.asarray(depth, "f4"), b.shape)
        if len(self.z) == 1: return self.disp[b, 0]
        x = np.clip(np.interp(depth, self.z, np.arange(len(self.z))), 0, len(self.z) - 1); j = np.minimum(x.astype(int), len(self.z) - 2); f = x - j
        return self.disp[b, j] * (1 - f) + self.disp[b, j + 1] * f


def estimate(st, depth, amp, rec, bin_s=2.0, dy=1.0, max_disp=50.0, win=250.0, smooth=1.0, sweeps=8, sd_nb=3.0, neff=5.0):
    """Cross-correlate every pair of time bins in overlapping depth windows, then solve for smooth motion."""
    bs = int(bin_s * rec.fs); T = int(np.ceil(rec.n / bs)); z0, z1 = rec.geom[:, 1].min() - 40, rec.geom[:, 1].max() + 40
    if len(st) < max(T, 50) or T < 3: mo = Motion(np.zeros((T, 1)), [(z0 + z1) / 2], bs); mo.noise = np.zeros(1); return mo  # fewer than one spike per bin: motion cannot be measured
    nz = int(np.ceil((z1 - z0) / dy)); na = 6; la = np.log(amp); q = np.quantile(la, np.linspace(0, 1, na + 1)[1:-1]); ab = np.searchsorted(q, la)
    R = np.zeros((T * na * nz), "f4"); idx = ((st // bs) * na + ab) * nz + np.clip((depth - z0) / dy, 0, nz - 1).astype(int)
    R = np.bincount(idx.astype("i8"), minlength=len(R)).astype("f4").reshape(T, na, nz); R = gaussian_filter1d(np.sqrt(R), 2.5 / dy, axis=2)
    span = z1 - z0; nw = max(1, int(round(span / (win * .8)))); cen = z0 + span * (np.arange(nw) + .5) / nw; zz = z0 + (np.arange(nz) + .5) * dy; M = int(max_disp / dy)
    D, Cw = np.zeros((nw, T, T), "f4"), np.zeros((nw, T, T), "f4")
    for w in range(nw):
        x = R * np.exp(-(zz - cen[w]) ** 2 / (2 * (win / 2) ** 2)); x = x - x.mean(2, keepdims=True); x = torch.tensor(x.astype("f4"), device=rec.dev)
        nf = nz + 2 * M; X = torch.fft.rfft(x, n=nf, dim=2); nr = x.pow(2).sum((1, 2)).sqrt() + 1e-6
        for a in range(0, T, 32):
            cc = torch.stack([torch.fft.irfft((X[t].conj()[None] * X).sum(1), n=nf, dim=1) for t in range(a, min(T, a + 32))])
            cc = torch.cat([cc[..., -M:], cc[..., :M + 1]], -1) / (nr[a:a + 32, None, None] * nr[None, :, None]); v, k = cc.max(-1)
            k0 = k.clamp(1, 2 * M - 1); g = lambda o: torch.gather(cc, 2, (k0 + o)[..., None])[..., 0]
            off = (0.5 * (g(-1) - g(1)) / (g(-1) - 2 * g(0) + g(1)).clamp(max=-1e-6)).clamp(-0.5, 0.5) * (k == k0)  # a parabola fits only around a maximum inside the search range. One at its end stays there: kept, because it is nearly right for jumps slightly beyond the range
            D[w, a:a + 32] = ((k + off - M) * dy).cpu().numpy(); Cw[w, a:a + 32] = v.cpu().numpy()  # raster(t2) shifted by D relative to t1
    # Windows are solved in turn. Each is weighted by how well its own pairwise shifts agree, and pulled toward its neighbors,
    # so windows with few spikes (probe tip, outside the brain) follow the rest of the probe and cannot wander off alone.
    p = np.zeros((T, nw)); ii, jj = np.triu_indices(T, 1); lap = np.diag(np.r_[1., 2 * np.ones(T - 2), 1.]) - np.eye(T, k=1) - np.eye(T, k=-1); W0 = []
    for w in range(nw): c = Cw[w][ii, jj]; W0.append(np.where(c > np.quantile(c, 0.3), np.maximum(c, 0) ** 3, 0))
    s2 = np.ones(nw); solved = np.zeros(nw, bool)
    for it in range(4 + sweeps):
        for w in range(nw):
            if not W0[w].any(): continue  # no two bins of this window can be compared: it stays at zero
            y = D[w][ii, jj]; wt = W0[w]
            if solved[w]: wt = wt / (1 + ((y - (p[jj, w] - p[ii, w])) / 3) ** 2)
            L = np.zeros((T, T)); L[ii, jj] = -wt; L += L.T; L[np.diag_indices(T)] = -L.sum(1); m = wt.sum() / T; rhs = np.bincount(jj, wt * y, T) - np.bincount(ii, wt * y, T)
            A = L + smooth * m * .05 * lap + 1e-4 * m * np.eye(T)
            if it >= 4 and nw > 1:  # m / s2 * neff is the precision per bin of this window's own evidence
                nb = [v for v in (w - 1, w + 1) if 0 <= v < nw]; k = m * s2[w] / neff / sd_nb ** 2
                A[np.diag_indices(T)] += k * len(nb); rhs = rhs + k * p[:, nb].sum(1)
            p[:, w] = np.linalg.solve(A, rhs); p[:, w] -= np.median(p[:, w]); solved[w] = True
            r = np.abs(y - (p[jj, w] - p[ii, w])); s2[w] = (np.median(r[W0[w] > 0]) / 0.6745) ** 2 + 0.05
    # raster depth moves with the tissue; templates are sampled at y_c + disp, so displacement is minus the spike-depth shift
    mo = Motion(-p, cen, bs); mo.noise = np.sqrt(s2); return mo
