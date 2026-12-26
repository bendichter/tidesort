"""Universal-template detection and temporal basis estimation on whitened chunks."""
import numpy as np
import torch
import torch.nn.functional as Fn

NT, PRE = 61, 25


def half(x):
    """Half precision, with values beyond its range (65504) limited to it: they would become infinite."""
    return np.clip(x, -65504, 65504).astype("f2")


def _localmax(x, dt, nbmask):
    """x (C,T): True where x is the max within +-dt samples and neighboring channels."""
    m = Fn.max_pool1d(x[None], 2 * dt + 1, 1, dt)[0]; ok = torch.ones_like(x, dtype=torch.bool)
    for a in range(0, len(x), 96): ok[a:a + 96] = x[a:a + 96] >= m[nbmask[a:a + 96]].amax(1)
    return ok


def _nbidx(d, r, device):
    """(C, max neighbours) index table, padded with the channel itself."""
    nb = [np.flatnonzero(x < r) for x in d]; m = max(map(len, nb)); return torch.tensor(np.stack([np.r_[x, np.full(m - len(x), i)] for i, x in enumerate(nb)]), device=device)


def standard_shapes(rec):
    """Typical spike waveforms (n, NT) as they look after the temporal filter of this recording, aligned like detected spikes."""
    t = (np.arange(rec.NFFT) - rec.NFFT // 2) / rec.fs * 1000; x = []  # ms
    for width in (0.08, 0.13, 0.2, 0.3):
        for late, delay, spread in ((0.0, 0.5, 0.3), (0.25, 0.35, 0.2), (0.25, 0.6, 0.35), (0.6, 0.35, 0.2), (0.6, 0.6, 0.35)): x.append(-np.exp(-(t / width) ** 2) + late * np.exp(-((t - delay) / spread) ** 2))
    y = np.fft.irfft(np.fft.rfft(np.array(x), axis=1) * rec.H.cpu().numpy()[:, 0], rec.NFFT, axis=1); c = np.abs(y).argmax(1)
    y = np.stack([v[k - PRE:k - PRE + NT] for v, k in zip(y, c)]); y = y * -np.sign(y[:, PRE:PRE + 1]); return (y / np.linalg.norm(y, axis=1, keepdims=True)).astype("f4")


def noise_levels(rec, hop=1500, start=1.2, full=1.4):
    """Local noise level (C, windows of `hop` samples), 1 where it is normal: how much larger than usual the output of spike-shaped
    filters is. Half of the samples lie below the median, so separate spikes hardly change it. Rises below `start` are ignored, because
    busy moments with many real spikes also look like small rises; rises above `full` count completely."""
    d = np.linalg.norm(rec.geom[:, None] - rec.geom[None], axis=-1); S = np.exp(-d ** 2 / (2 * 16.0 ** 2)); S[S < 0.02] = 0; S /= np.linalg.norm(S, axis=1, keepdims=True); S = torch.tensor(S, dtype=torch.float32, device=rec.dev)
    G = torch.tensor(standard_shapes(rec)[[1, 6, 13], None], device=rec.dev); step, w = 5, hop // 5; near = torch.tensor(d < 60, dtype=torch.float32, device=rec.dev); near /= near.sum(1, keepdim=True); out = []; m = rec.STEP // hop
    for i, raw in prefetch(rec.read, range(rec.n_chunks)):
        z = Fn.conv1d(rec.chunk(i, raw)[rec.PAD - hop // 2 - PRE:rec.PAD + rec.STEP + hop // 2 + NT].T[:, None], G, stride=step); z = torch.einsum("cd,djt->cjt", S, z).abs()  # (C, shapes, T)
        out.append((near @ z.unfold(2, 2 * w, w)[:, :, :m].median(3).values.mean(1)).cpu().numpy())
    q = np.concatenate(out, 1)[:, :int(np.ceil(rec.n / hop))]; q = q / np.maximum(np.median(q, 1, keepdims=True), 1e-6)
    return (1 + (q - 1) * np.clip((q - start) / (full - start), 0, 1)).astype("f4")


def learn_basis(rec, P=8, J=8, Jp=4, n_chunks=12, thr=5.5, seed=0):
    """Temporal PCs (P,NT), and unit-norm prototype shapes expressed in that basis: J negative-going and up to Jp positive-going ones."""
    d = np.linalg.norm(rec.geom[:, None] - rec.geom[None], axis=-1); nb = _nbidx(d, 60, rec.dev)
    sn, sp = [], []; first = np.unique(np.linspace(0, rec.n_chunks - 1, n_chunks).astype(int))
    for q, i in enumerate(np.r_[first, np.random.default_rng(seed).permutation(np.setdiff1d(np.arange(rec.n_chunks), first))]):
        if q >= len(first) and sum(map(len, sn)) >= 50 * J: break  # quiet recordings need more than the first chunks
        x = rec.chunk(i).T.contiguous(); a = x.abs() / torch.from_numpy(rec.noise(i, x.shape[1])).to(rec.dev)  # the largest deflection of either sign nearby defines the event
        pk = _localmax(a, 20, nb) & (a > thr); pk[:, :200] = False; pk[:, -200:] = False
        c, t = torch.nonzero(pk, as_tuple=True); s = x[c[:, None], t[:, None] - PRE + torch.arange(NT, device=rec.dev)]
        up = x[c, t] > 0; sn.append(s[~up].cpu().numpy()); sp.append(s[up].cpu().numpy())
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    def sub(q): q = np.concatenate(q); q = q[rng.permutation(len(q))[:60000]]; nr = np.linalg.norm(q, axis=1); return q[nr < np.percentile(nr, 99)] if len(q) else q
    sn, sp = sub(sn), sub(sp); few = rec.quiet = len(sn) < 50 * J
    if few: G = standard_shapes(rec); G = np.concatenate([G, np.roll(G, 1, 1), np.roll(G, -1, 1)]); nr = np.median(np.linalg.norm(sn, axis=1)) if len(sn) else 10.0  # shapes to add when the recording has too few spikes to learn from
    C = sn.T @ sn + sp.T @ sp + (nr ** 2 * G.T @ G if few else 0); w, v = np.linalg.eigh(C); W = v[:, ::-1][:, :P].T.astype("f4").copy(); U = []
    for q, j in ((sn, J), (sp, Jp)):
        j = min(j, len(q) // 50)  # fewer shapes when there are few spikes to learn them from
        if j < (1 if few else Jp): continue
        f = q @ W.T; f /= np.linalg.norm(f, axis=1, keepdims=True); u = KMeans(j, n_init=2, random_state=seed).fit(f).cluster_centers_; U.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    if not U: f = G @ W.T; f /= np.linalg.norm(f, axis=1, keepdims=True); u = KMeans(3, n_init=2, random_state=seed).fit(f).cluster_centers_; U.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    return W, np.concatenate(U).astype("f4")


class Detector:
    def __init__(self, rec, W, U, chans, thr=6.0, sizes=(8, 16, 28, 45), radius=75, dt=12):
        self.rec, self.W, self.U, self.thr, self.dt, self.chans = rec, W, U, thr, dt, chans
        g = rec.geom; d = np.linalg.norm(g[:, None] - g[None], axis=-1); dev = rec.dev
        S = np.stack([np.exp(-d ** 2 / (2 * s ** 2)) for s in sizes]); S[S < 0.02] = 0; S /= np.linalg.norm(S, axis=2, keepdims=True)
        self.S = torch.tensor(S, dtype=torch.float32, device=dev)
        self.nb = _nbidx(d, radius, dev)
        self.wt = torch.tensor(W[:, None], device=dev); self.Ut = torch.tensor(U, device=dev); self.ct = torch.tensor(chans, device=dev).long()

    def detect(self, i, Y=None):
        """Returns times (recording samples, at trough), channel, score, features (n, L, P) for chunk i."""
        rec = self.rec
        if Y is None: Y = Fn.conv1d(rec.chunk(i).T[:, None], self.wt)
        Z = (self.Ut @ Y).transpose(0, 1).contiguous(); H = Z[..., ::2].contiguous(); best = torch.zeros((rec.nc, H.shape[-1]), device=rec.dev)  # (J,C,T); search every other sample
        for s in self.S:
            for z in H: best = torch.maximum(best, s @ z)
        pk = _localmax(best, self.dt // 2, self.nb) & (best > self.thr * 0.95); c, t = torch.nonzero(pk, as_tuple=True); t = t * 2
        k = (t > 1) & (t < Z.shape[-1] - 2); c, t = c[k], t[k]; sc = torch.zeros((len(c), 3), device=rec.dev)  # refine candidates at full rate
        for q in range(0, len(c), 4096):
            z = Z[:, :, (t[q:q + 4096, None] + torch.arange(-1, 2, device=rec.dev)).ravel()].reshape(len(Z), rec.nc, -1, 3)
            for s in self.S: sc[q:q + 4096] = torch.maximum(sc[q:q + 4096], torch.einsum("nc,jcno->jno", s[c[q:q + 4096]], z).amax(0))
        v, o = sc.max(1); t = t + o - 1; k = (v > self.thr * torch.from_numpy(rec.noise(i, Z.shape[-1])).to(rec.dev)[c, t]) & (t >= rec.PAD - PRE) & (t < rec.PAD - PRE + rec.STEP); c, t, v = c[k], t[k], v[k]
        F = Y[self.ct[c], :, t[:, None]]
        o = torch.argsort(t); st = t[o].cpu().numpy() + i * rec.STEP - rec.PAD + PRE; k = (st >= 0) & (st < rec.n)
        return st[k], c[o].cpu().numpy()[k], v[o].cpu().numpy()[k], F[o].cpu().numpy()[k]


def prefetch(f, items, ahead=3, workers=3):
    """Yield (item, f(item)) in order, computing a few items ahead in threads."""
    from concurrent.futures import ThreadPoolExecutor
    it = iter(items); q = []
    with ThreadPoolExecutor(workers) as ex:
        for i in it:
            q.append((i, ex.submit(f, i)))
            if len(q) > ahead: j, r = q.pop(0); yield j, r.result()
        for j, r in q: yield j, r.result()


def locate(F, chans, ch, geom, device, sig=(12., 18., 26., 38.), step=2.0, reach=36.0, radius=90.0, batch=65536):
    """Position and size by matching the spatial amplitude profile with Gaussian profiles centred on a fine grid.
    Unlike a centre of mass this is not pulled toward the recording sites. Returns (n,2) positions, amplitude."""
    dy = np.arange(-reach, reach + .1, step); xs = np.linspace(geom[:, 0].min() - 8, geom[:, 0].max() + 8, 7); n = len(F)
    pos = np.zeros((n, 2), "f4"); amp = np.zeros(n, "f4"); tt = lambda a: torch.tensor(np.asarray(a, "f4"), device=device)
    g = tt(geom)[torch.tensor(chans, device=device).long()]; Dy, Xs, Sg = tt(dy), tt(xs), tt(sig)
    for a in range(0, n, batch):
        f = tt(F[a:a + batch]); c = torch.tensor(ch[a:a + batch], device=device).long(); p = g[c]; y0 = p[:, 0, 1]
        near = (p - p[:, :1]).norm(dim=2) < radius
        u = f[torch.arange(len(f), device=device), f.pow(2).sum(2).argmax(1)]; u = u / u.norm(dim=1, keepdim=True)
        for _ in range(3): v = torch.einsum("nlp,np->nl", f * near[..., None], u); u = torch.einsum("nlp,nl->np", f * near[..., None], v); u = u / u.norm(dim=1, keepdim=True)
        v = torch.einsum("nlp,np->nl", f, u) * near
        ry = (p[..., 1] - y0[:, None])[:, :, None] - Dy; rx = p[..., 0][:, :, None] - Xs; best = None
        for s in Sg:
            ey, ex = torch.exp(-ry ** 2 / (2 * s * s)), torch.exp(-rx ** 2 / (2 * s * s)) * near[..., None]
            num = torch.einsum("nl,nly,nlx->nxy", v, ey, ex); den = torch.einsum("nly,nlx->nxy", ey ** 2, ex ** 2).clamp(min=1e-6); q = num.clamp(min=0) ** 2 / den
            m, k = q.flatten(1).max(1); ky = (k % len(dy)).clamp(1, len(dy) - 2); kx = k // len(dy); r = torch.arange(len(f), device=device)
            l, h = q[r, kx, ky - 1], q[r, kx, ky + 1]; off = (0.5 * (l - h) / (l - 2 * q[r, kx, ky] + h).clamp(max=-1e-6)).clamp(-1, 1)
            o = torch.stack([Xs[kx], y0 + Dy[ky] + off * step, m], 1); best = o if best is None else torch.where(o[:, 2:] > best[:, 2:], o, best)
        b = best.cpu().numpy(); pos[a:a + batch] = b[:, :2]; amp[a:a + batch] = np.sqrt(b[:, 2])
    return pos, amp
