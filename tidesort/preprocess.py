"""Streaming preprocessing: high-pass, common reference, temporal + local spatial whitening estimated from quiet samples."""
import numpy as np
import torch
from scipy.signal import butter, sosfreqz


def pick_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Recording:
    """int16 binary, (samples, channels). Yields whitened chunks with unit noise variance."""
    NFFT = 65536
    STEP = 60000
    PAD = (NFFT - STEP) // 2

    def __init__(self, path, geom, fs=30000, n_file_channels=None, device=None, cmr=True, temporal_whiten=True, hp=300.0, dtype="int16", seed=0, cov="all"):
        self.geom = np.asarray(geom, "f4"); self.nc = len(geom); self.fs = fs; self.cmr = cmr
        self.nfile = n_file_channels or self.nc
        self.raw = np.memmap(path, dtype, "r").reshape(-1, self.nfile)
        self.n = len(self.raw); self.n_chunks = int(np.ceil(self.n / self.STEP)); self.dev = device or pick_device()
        f = np.fft.rfftfreq(self.NFFT, 1 / fs)
        self.hp = np.abs(sosfreqz(butter(3, hp, "high", fs=fs, output="sos"), 2 * np.pi * f / fs)[1])
        self.H = torch.tensor(self.hp, dtype=torch.float32, device=self.dev)[:, None]
        self.Wh = None
        self.cov = cov; self._fit(temporal_whiten, np.random.default_rng(seed))

    def read(self, i):
        a = i * self.STEP - self.PAD; b = a + self.NFFT
        x = np.asarray(self.raw[max(0, a):min(self.n, b), :self.nc], "f4")
        if len(x) < self.NFFT: x = np.pad(x, ((max(0, -a), max(0, b - self.n)), (0, 0)), "edge")
        return x

    def chunk(self, i, x=None):
        """(NFFT, C) whitened tensor; sample s corresponds to recording time i*STEP - PAD + s."""
        x = torch.from_numpy(self.read(i) if x is None else x).to(self.dev)
        x = x - x.mean(0, keepdim=True)
        if self.cmr: x = x - x.median(1, keepdim=True).values
        x = torch.fft.irfft(torch.fft.rfft(x, dim=0) * self.H, n=self.NFFT, dim=0)
        return x if self.Wh is None else x @ self.Wh

    def _quiet(self, x, nb, thr=4.5):
        """Mask (T,C) of samples with no threshold crossing nearby in time or space."""
        mad = np.median(np.abs(x[::7]), 0) / 0.6745
        ev = torch.from_numpy((np.abs(x) > thr * mad).astype("f4")) @ torch.from_numpy(nb.astype("f4"))
        if self.cov == "all": return np.ones(x.shape, bool)
        ev = torch.nn.functional.max_pool1d((ev.T[None] > 0).float(), 61, 1, 30)[0].T
        return ev.numpy() == 0

    def _fit(self, tw, rng, n_seg=16):
        d = np.linalg.norm(self.geom[:, None] - self.geom[None], axis=-1)
        near = d < 60
        ids = np.unique(np.linspace(1, max(1, self.n_chunks - 2), n_seg).astype(int)).clip(0, self.n_chunks - 1)
        segs = [self.chunk(i).cpu().numpy()[self.PAD:self.PAD + 30000] for i in ids]
        L = 40
        if tw:
            ac = np.zeros(L + 1); 
            for x in segs:
                q = self._quiet(x, near); y = np.where(q, x, 0) / x.std(0)
                for k in range(L + 1):
                    m = q[k:] & q[:len(q) - k]
                    ac[k] += (y[k:] * y[:len(y) - k]).sum() / max(1, m.sum())
            r = ac / ac[0] * np.hanning(2 * L + 3)[L + 1:-1]
            full = np.zeros(self.NFFT); full[:L + 1] = r; full[-L:] = r[1:][::-1]
            S = np.fft.rfft(full).real; S = np.maximum(S, 0.03 * S.max())
            h = np.fft.irfft(1 / np.sqrt(S), self.NFFT)
            w = np.zeros(self.NFFT); hw = np.hanning(2 * L + 3)[L + 1:-1]; w[:L + 1] = hw; w[-L:] = hw[1:][::-1]
            g = np.fft.rfft(h * w).real
            self.H = torch.tensor(self.hp * g / np.sqrt((g ** 2).mean()), dtype=torch.float32, device=self.dev)[:, None]
            segs = [self.chunk(i).cpu().numpy()[self.PAD:self.PAD + 30000] for i in ids]
        C = np.zeros((self.nc, self.nc)); N = np.zeros_like(C)
        for x in segs:
            q = self._quiet(x, near).astype("f4"); y = x * q
            C += y.T @ y; N += q.T @ q
        C /= np.maximum(N, 1); W = np.zeros_like(C)
        for c in range(self.nc):  # local ZCA
            j = np.argsort(d[c], kind="stable")[:32]
            e, v = np.linalg.eigh(C[np.ix_(j, j)]); e = np.maximum(e, 1e-3 * e.max())
            W[j, c] = v @ (v[0] / np.sqrt(e))
        s = np.zeros(self.nc); k = 0
        for x in segs[::4]: s += np.median(np.abs(x @ W), 0) / 0.6745; k += 1
        self.Wh = torch.tensor(W / (s / k), dtype=torch.float32, device=self.dev)
