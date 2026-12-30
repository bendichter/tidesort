"""Streaming preprocessing: high-pass, common reference, temporal + local spatial whitening estimated from quiet samples."""
import hashlib
import numpy as np
import torch
from scipy.ndimage import label
from scipy.signal import butter, sosfreqz


def pick_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def artifacts(x, near, fs, high=15.0, low=3.0, ms=5.0):
    """Mask (T, C) of artifacts in x (T, C; noise s.d. 1), or None. An artifact starts where the mean absolute signal of a channel over
    `ms` exceeds `high`, and lasts as long as it stays above `low`. It is masked on all channels in `near` (C, C).
    Spikes are too short for this: a unit of 50 s.d. that fires every 3 ms reaches about 10."""
    w = int(ms / 1000 * fs) // 2 * 2 + 1; a = torch.nn.functional.avg_pool1d(x.abs().T[None], w, 1, w // 2)[0]; on = a > high  # (C, T)
    if not on.any(): return None
    a, on = (a > low).cpu().numpy(), on.cpu().numpy(); m = np.zeros(a.shape, bool)
    for c in np.flatnonzero(on.any(1)):
        lab, _ = label(a[c]); m[c] = np.isin(lab, np.unique(lab[on[c]]))
    m = (np.asarray(near, "f4") @ m.astype("f4")) > 0
    return torch.nn.functional.max_pool1d(torch.from_numpy(m.astype("f4"))[None], w, 1, w // 2)[0].T > 0


class Recording:
    """int16 binary, (samples, channels). Yields whitened chunks with unit noise variance."""
    NFFT = 65536
    STEP = 60000
    PAD = (NFFT - STEP) // 2

    def __init__(self, path, geom, fs=30000, n_file_channels=None, device=None, cmr=True, temporal_whiten=True, hp=300.0, dtype="int16", seed=0, cov="all", blank=True):
        self.geom = np.asarray(geom, "f4"); self.nc = len(geom); self.fs = fs; self.cmr = cmr
        self.nfile = n_file_channels or self.nc
        self.raw = np.memmap(path, dtype, "r").reshape(-1, self.nfile)
        self.n = len(self.raw); self.n_chunks = int(np.ceil(self.n / self.STEP)); self.dev = device or pick_device()
        f = np.fft.rfftfreq(self.NFFT, 1 / fs)
        self.hp = np.abs(sosfreqz(butter(3, hp, "high", fs=fs, output="sos"), 2 * np.pi * f / fs)[1])
        self.H = torch.tensor(self.hp, dtype=torch.float32, device=self.dev)[:, None]
        self.Wh = None
        self.near = np.linalg.norm(self.geom[:, None] - self.geom[None], axis=-1) < 100; self.blank = blank; self.level, self.hop = None, 1500  # local noise level per channel and window (set by the sorter)
        self.masked = {}  # chunk: fraction left out as artifacts
        self.settings = dict(cmr=cmr, temporal_whiten=temporal_whiten, hp=hp, cov=cov, blank=blank, preprocessing_seed=seed)
        self.cov = cov; self._fit(temporal_whiten, np.random.default_rng(seed))

    def identity(self, pieces=128, rows=1000):
        """What tells this recording from others: its size, format and geometry, and a hash of evenly spaced pieces of its data.
        Reading all of a long recording would take too long, so a change between the pieces is not noticed."""
        h = hashlib.sha256()
        for a in np.unique(np.linspace(0, max(0, self.n - rows), pieces).astype(int)): h.update(np.ascontiguousarray(self.raw[a:a + rows]).tobytes())
        return dict(samples=self.n, file_channels=self.nfile, dtype=str(self.raw.dtype), sampling_rate=float(self.fs), geometry=hashlib.sha256(self.geom.tobytes()).hexdigest(), data=h.hexdigest())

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
        if self.Wh is None: return x
        x = x @ self.Wh; m = artifacts(x, self.near, self.fs) if self.blank else None
        if m is None: return x
        self.masked[i] = float(m[self.PAD:self.PAD + self.STEP].float().mean()); return x * ~m.to(self.dev)

    def noise(self, i, n, channels=slice(None)):
        """Local noise level (channels, n samples) of chunk i, 1 where it is normal."""
        if self.level is None: return np.ones((self.nc, n), "f4")[channels]
        return self.level[channels][:, np.clip((i * self.STEP - self.PAD + np.arange(n)) // self.hop, 0, self.level.shape[1] - 1)]

    def _quiet(self, x, nb, thr=4.5):
        """Mask (T,C) of samples with no threshold crossing nearby in time or space."""
        mad = np.median(np.abs(x[::7]), 0) / 0.6745
        ev = torch.from_numpy((np.abs(x) > thr * mad).astype("f4")) @ torch.from_numpy(nb.astype("f4"))
        if self.cov == "all": return np.ones(x.shape, bool) if not self.blank or (m := artifacts(torch.from_numpy(x / np.maximum(mad, 1e-6)), self.near, self.fs)) is None else ~m.numpy()
        ev = torch.nn.functional.max_pool1d((ev.T[None] > 0).float(), 61, 1, 30)[0].T
        return ev.numpy() == 0

    def _fit(self, tw, rng, n_seg=16):
        d = np.linalg.norm(self.geom[:, None] - self.geom[None], axis=-1)
        near = d < 60
        ids = np.unique(np.linspace(1, self.n_chunks - 2, n_seg).astype(int)) if self.n_chunks > 2 else np.arange(self.n_chunks)
        size = lambda i: min(30000, self.n - i * self.STEP)  # recorded samples: what follows the end of the recording is padding
        ids = [i for i in ids if size(i) == 30000] or [0]; segs = [self.chunk(i).cpu().numpy()[self.PAD:self.PAD + size(i)] for i in ids]
        L = 40
        if tw:
            ac = np.zeros(L + 1); 
            for x in segs:
                q = self._quiet(x, near); y = np.where(q, x, 0); y = y / np.maximum(x.std(0) if q.all() else y.std(0), 1e-6)
                for k in range(L + 1):
                    m = q[k:] & q[:len(q) - k]
                    ac[k] += (y[k:] * y[:len(y) - k]).sum() / max(1, m.sum())
            if not ac[0] > 0: raise ValueError("The recording has no signal: every channel is constant in the parts that were examined.")
            r = ac / ac[0] * np.hanning(2 * L + 3)[L + 1:-1]
            full = np.zeros(self.NFFT); full[:L + 1] = r; full[-L:] = r[1:][::-1]
            S = np.fft.rfft(full).real; S = np.maximum(S, 0.03 * S.max())
            h = np.fft.irfft(1 / np.sqrt(S), self.NFFT)
            w = np.zeros(self.NFFT); hw = np.hanning(2 * L + 3)[L + 1:-1]; w[:L + 1] = hw; w[-L:] = hw[1:][::-1]
            g = np.fft.rfft(h * w).real
            self.H = torch.tensor(self.hp * g / np.sqrt((g ** 2).mean()), dtype=torch.float32, device=self.dev)[:, None]
            segs = [self.chunk(i).cpu().numpy()[self.PAD:self.PAD + size(i)] for i in ids]
        C = np.zeros((self.nc, self.nc)); N = np.zeros_like(C)
        for x in segs:
            q = self._quiet(x, near).astype("f4"); y = x * q
            C += y.T @ y; N += q.T @ q
        C /= np.maximum(N, 1); W = np.zeros_like(C)
        for c in range(self.nc):  # local ZCA
            j = np.argsort(d[c], kind="stable")[:32]
            e, v = np.linalg.eigh(C[np.ix_(j, j)]); e = np.maximum(e, 1e-3 * e.max())
            W[j, c] = v @ (v[0] / np.sqrt(np.maximum(e, 1e-12)))
        s = np.zeros(self.nc); k = 0
        for x in segs[::4]: s += np.median(np.abs(x @ W), 0) / 0.6745; k += 1
        s /= k; dead = ~(s > 1e-3 * np.median(s))  # channels without a signal get no gain, not an infinite one
        if dead.all() or not np.isfinite(W[:, ~dead]).all(): raise ValueError("The noise level of the recording could not be measured.")
        self.Wh = torch.tensor(np.where(dead, 0, W / np.where(dead, 1, s)), dtype=torch.float32, device=self.dev)
