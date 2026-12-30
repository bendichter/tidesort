"""Exact greedy matching pursuit in a shared temporal basis, with per-chunk displaced templates."""
import heapq, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from numba import njit
from .detect import PRE, half, prefetch

BL = 32  # time-block length used to index maxima


@njit(cache=True, nogil=True, fastmath={"nnan", "nsz", "reassoc"})
def _peak(x):
    """Largest value of x. Only comparisons, so the relaxed math flags (which let it vectorize) cannot change the result."""
    m = x[0]
    for i in range(1, len(x)): m = max(m, x[i])
    return m


@njit(cache=True, nogil=True)
def _axpy(x, g, a):
    for i in range(len(x)): x[i] -= a * g[i]


@njit(cache=True, nogil=True)
def _cross(TT, u, j, v, k, chans, inv, WW):
    """Correlation of template j in displacement state u with template k in state v, at every lag."""
    S, K, L, P = TT.shape; H = np.zeros((P, P), np.float32); g = np.zeros(WW.shape[2], np.float32)
    for l in range(L):
        m = inv[k, chans[j, l]]
        if m >= 0:
            for p in range(P):
                for q in range(P): H[p, q] += TT[u, j, l, p] * TT[v, k, m, q]
    for p in range(P):
        for q in range(P): _axpy(g, WW[p, q], -H[p, q])
    return g


@njit(cache=True, nogil=True)
def _remove(B, t, k, a, ptr, idx, GG, bs, t0, nt, TT, chans, inv, WW):
    """Subtract a spike of unit k at time t from the correlations of all units it overlaps with. Near a change of the displacement
    state, each side has correlations with the templates of its own state."""
    T = B.shape[1]; nb = len(bs); lo = max(0, t - nt + 1); hi = min(T, t + nt); us = bs[(t - t0) // BL]
    b0 = max(0, (lo - t0) // BL); b1 = min(nb - 1, (hi - 1 - t0) // BL)
    for q in range(ptr[k], ptr[k + 1]):
        j = np.int64(idx[q]); b = b0; x = lo
        while x < hi:  # stretches of one state
            u = bs[b]; e = b
            while e < b1 and bs[e + 1] == u: e += 1
            y = hi if e == b1 else t0 + (e + 1) * BL; g = GG[us, q] if u == us else _cross(TT, u, j, us, k, chans, inv, WW)
            _axpy(B[j, x:y], g[x - t + nt - 1:y - t + nt - 1], a); x = y; b = e + 1


@njit(cache=True, nogil=True)
def _pursue(B, NN, lam, thr, ptr, idx, GG, bs, TT, chans, inv, WW, nt, t0, t1, refr, maxsp, npass=1, rad=6):
    """Greedy pursuit on correlations B (K,T), with thresholds thr (K, blocks) on the gain and displacement states bs (blocks). Returns times, units, amplitudes, gains (descending gain order)."""
    K, T = B.shape; nb = (t1 - t0) // BL
    den = 1.0 / (NN + lam)  # (states, K)
    M = np.zeros((K, nb), np.float32); A = np.zeros((K, nb), np.int32)
    lock = np.zeros((K, nb * BL), np.int16)
    heap = [(np.float32(0), 0, 0)]
    root = np.zeros((K, nb), np.float32)
    for k in range(K):
        for b in range(nb): root[k, b] = np.sqrt((thr[k, b] + lam) * (NN[bs[b], k] + lam)) - lam
    for k in range(K):
        for b in range(nb):
            m = root[k, b]; a = -1
            for t in range(t0 + b * BL, t0 + (b + 1) * BL):
                if B[k, t] > m: m = B[k, t]; a = t
            if a >= 0:
                M[k, b] = (m + lam) ** 2 * den[bs[b], k] - lam; A[k, b] = a
                heap.append((np.float32(-M[k, b]), k, b))
    heapq.heapify(heap)
    st = np.zeros(maxsp, np.int64); cl = np.zeros(maxsp, np.int32); am = np.zeros(maxsp, np.float32); gn = np.zeros(maxsp, np.float32); n = 0
    while len(heap) and n < maxsp:
        v, k, b = heapq.heappop(heap)
        if v >= 0: break
        if -v != M[k, b]: continue
        t = A[k, b]; a = (B[k, t] + lam) * den[bs[b], k]; _remove(B, t, k, a, ptr, idx, GG, bs, t0, nt, TT, chans, inv, WW)
        st[n] = t; cl[n] = k; am[n] = a; gn[n] = -v; n += 1
        for u in range(max(0, t - t0 - refr), min(nb * BL, t - t0 + refr + 1)): lock[k, u] += 1
        lo = max(0, t - nt + 1); hi = min(T, t + nt)
        b0 = max(0, (lo - t0) // BL); b1 = min(nb - 1, (hi - 1 - t0) // BL)
        for q in range(ptr[k], ptr[k + 1]):
            j = np.int64(idx[q])
            for bb in range(b0, b1 + 1):
                m = root[j, bb]; ai = -1
                if _peak(B[j, t0 + bb * BL:t0 + (bb + 1) * BL]) <= m: M[j, bb] = 0; continue  # nothing above threshold: the usual case
                for s in range(bb * BL, (bb + 1) * BL):
                    x = B[j, t0 + s]
                    if x > m and not lock[j, s]: m = x; ai = t0 + s
                old = M[j, bb]
                if ai < 0: M[j, bb] = 0
                else:
                    M[j, bb] = (m + lam) ** 2 * den[bs[bb], j] - lam; A[j, bb] = ai
                    if M[j, bb] != old: heapq.heappush(heap, (np.float32(-M[j, bb]), j, bb))
    # polish: lift each spike that overlaps another one and re-place it at the best nearby time and unit
    order = np.argsort(st[:n]); prev = 0
    for z in range(n * npass):
        o = order[z % n]; t = st[o]; k = np.int64(cl[o]); hit = False
        for y in range(1, 400):  # any other spike on a neighbouring unit within one waveform?
            for q2 in ((z % n) - y, (z % n) + y):
                if 0 <= q2 < n and abs(st[order[q2]] - t) < nt:
                    for q in range(ptr[k], ptr[k + 1]):
                        if idx[q] == cl[order[q2]]: hit = True; break
                if hit: break
            if hit or not ((z % n) - y >= 0 and t - st[order[(z % n) - y]] < nt or (z % n) + y < n and st[order[(z % n) + y]] - t < nt): break
        if not hit: continue
        for u in range(max(0, t - t0 - refr), min(nb * BL, t - t0 + refr + 1)): lock[k, u] -= 1
        _remove(B, t, k, -am[o], ptr, idx, GG, bs, t0, nt, TT, chans, inv, WW)
        bv = np.float32(-1e9); bk = k; bt = t
        for q in range(ptr[k], ptr[k + 1]):
            j = np.int64(idx[q])
            for s in range(max(t0, t - rad), min(t0 + nb * BL, t + rad + 1)):
                if lock[j, s - t0] == 0 and B[j, s] + lam > 0:
                    v = (B[j, s] + lam) ** 2 * den[bs[(s - t0) // BL], j] - lam
                    if v > bv: bv = v; bk = j; bt = s
        if bv < thr[bk, (bt - t0) // BL]: bk = k; bt = t
        us = bs[(bt - t0) // BL]; a = (B[bk, bt] + lam) * den[us, bk]; st[o] = bt; cl[o] = bk; am[o] = a; gn[o] = (B[bk, bt] + lam) ** 2 * den[us, bk] - lam
        for u in range(max(0, bt - t0 - refr), min(nb * BL, bt - t0 + refr + 1)): lock[bk, u] += 1
        _remove(B, bt, bk, a, ptr, idx, GG, bs, t0, nt, TT, chans, inv, WW)
    return st[:n], cl[:n], am[:n], gn[:n]


@njit(cache=True, nogil=True)
def _clean(Y, st, cl, am, TT, ss, chans, inv, WW, nt):
    """Per-spike features with all other spikes subtracted: residual + own contribution. st sorted. Y (P,C,T)."""
    n = len(st); S, K, L, P = TT.shape; F = np.zeros((n, L, P), np.float32); R = np.zeros(n, np.float32); lo = 0
    for i in range(n):
        k = cl[i]; t = st[i]
        for l in range(L):
            for p in range(P): F[i, l, p] = Y[p, chans[k, l], t]
        y2 = 0.0
        for l in range(L):
            for p in range(P): y2 += F[i, l, p] ** 2
        while st[lo] <= t - nt: lo += 1
        j = lo
        while j < n and st[j] < t + nt:
            if j != i:
                kj = cl[j]; d = t - st[j] + nt - 1; a = am[j]
                for l in range(L):
                    m = inv[kj, chans[k, l]]
                    if m >= 0:
                        for p in range(P):
                            x = 0.0
                            for q in range(P): x += WW[p, q, d] * TT[ss[j], kj, m, q]
                            F[i, l, p] -= a * x
            j += 1
        f2 = 0.0
        for l in range(L):
            for p in range(P): f2 += F[i, l, p] ** 2
        top = 4 * np.sqrt(y2) + 100
        if f2 > top ** 2:  # far beyond what was recorded: oversized templates nearby, which this spike would make even larger
            s = top / np.sqrt(f2)
            for l in range(L):
                for p in range(P): F[i, l, p] *= s
        r = 0.0
        for l in range(L):
            for p in range(P): r += (F[i, l, p] - am[i] * TT[ss[i], k, l, p]) ** 2
        R[i] = r
    return F, R


@njit(cache=True, nogil=True)
def subtract(X, st, cl, am, V, chans, nt):
    """Remove spikes from X (T,C). V (K,nt,L) waveforms, st = window starts."""
    T = X.shape[0]
    for i in range(len(st)):
        k = cl[i]
        for u in range(max(0, -st[i]), min(nt, T - st[i])):
            for l in range(chans.shape[1]): X[st[i] + u, chans[k, l]] -= am[i] * V[k, u, l]


class Spilled:
    """Spike features kept in a file: indexing with integers reads rows, indexing with a mask gives a smaller view of the same file.
    Changed rows are appended and never overwritten, so views (and saved states) made earlier stay valid."""

    def __init__(self, path, shape, dtype): self._open(path, np.dtype(dtype), tuple(shape[1:]), np.arange(shape[0]))

    def _open(self, path, dtype, row, rows): self.path, self.dtype, self.row, self.rows = path, dtype, row, rows; self.shape = (len(rows),) + row; self.x = np.memmap(path, dtype, "r", shape=(os.path.getsize(path) // self._bytes(),) + row)

    def _bytes(self): return int(np.prod(self.row)) * self.dtype.itemsize

    def __getstate__(self): return dict(path=self.path, dtype=self.dtype, row=self.row, rows=self.rows)

    def __setstate__(self, d): self._open(**d)

    def __len__(self): return len(self.rows)

    def __getitem__(self, j):
        j = np.asarray(j); return self.view(j) if j.dtype == bool else np.asarray(self.x[self.rows[j]])

    def __setitem__(self, j, v):
        n = len(self.rows[j]); a = os.path.getsize(self.path) // self._bytes()
        with open(self.path, "r+b") as f: f.truncate(a * self._bytes()); f.seek(0, 2); np.broadcast_to(np.asarray(v, self.dtype), (n,) + self.row).tofile(f)  # a stopped run can leave part of a row at the end
        rows = self.rows.copy(); rows[j] = np.arange(a, a + n); self._open(self.path, self.dtype, self.row, rows)

    def view(self, j):
        """The rows j (mask or integers), in that order, without reading them."""
        y = Spilled.__new__(Spilled); y._open(self.path, self.dtype, self.row, self.rows[j]); return y


class Matcher:
    """units: TT (K, D, L, P) template coefficients on displacement grid `grid`, chans (K, L)."""

    def __init__(self, rec, W, TT, chans, grid, disp, depth, thr=25.0, amp_sd=0.1, refr=20, workers=10, segs=10, tol=1.5):
        self.rec, self.W, self.TT, self.chans, self.grid = rec, W, TT.astype("f4"), chans, grid
        self.segs, self.tol = segs, tol; self.disp, self.depth, self.thr, self.lam, self.refr, self.workers = disp, depth, thr, 1 / amp_sd ** 2, refr, workers
        P, nt = W.shape; self.P, self.nt = P, nt; K = len(TT); C = rec.nc
        self.WW = np.stack([[np.correlate(W[q], W[p], "full") for q in range(P)] for p in range(P)]).astype("f4")  # sum_s W_p(s) W_q(s+tau)
        self.inv = np.full((K, C), -1, "i4"); self.inv[np.arange(K)[:, None], chans] = np.arange(chans.shape[1])
        nrg = (self.TT ** 2).sum(3).max(1); self.TT = self.TT * (nrg > 0.05)[:, None, :, None]  # drop negligible channels, so the pair list below is exact
        use = np.zeros((K, C), "f4"); use[np.arange(K)[:, None], chans] = nrg > 0.05
        ov = (use @ use.T) > 0; ov |= np.eye(K, dtype=bool)  # every interacting pair: leaving any out lets the pursuit diverge
        self.ptr = np.r_[0, np.cumsum(ov.sum(1))].astype("i8"); self.idx = np.nonzero(ov)[1].astype("i4"); self.src = np.nonzero(ov)[0].astype("i4")
        dev = rec.dev; self.wt = torch.tensor(W[:, None], dtype=torch.float32, device=dev)
        self.tj, self.tk = torch.tensor(self.idx, device=dev).long(), torch.tensor(self.src, device=dev).long()
        self.wwt = torch.tensor(self.WW.reshape(P * P, -1), device=dev)
        self.cht = torch.tensor(chans, device=dev).long()
        self._cache = {}

    def states(self, i):
        """Displacement states within chunk i: grid indices (U,K), the state of each time segment and the segment length.
        The whole chunk shares one state unless the probe moves more than `tol` um inside it."""
        rec = self.rec; q = lambda d: np.clip(np.round((d - self.grid[0]) / (self.grid[1] - self.grid[0])), 0, len(self.grid) - 1).astype(int)
        if self.segs == 1: return q(self.disp(i, self.depth, 0.5))[None], np.zeros(1, int), rec.NFFT + 1
        sl = rec.STEP // self.segs; ns = int(np.ceil(rec.NFFT / sl)); D = np.stack([self.disp(i, self.depth, (s * sl + sl / 2 - rec.PAD) / rec.STEP) for s in range(ns)]); base = np.median(D, 0)
        mv = np.abs(D - base).max(1) > self.tol; keys = {}; seg = np.zeros(ns, int); G = [q(base)]
        for s in np.flatnonzero(mv):
            g = q(2 * np.round(D[s] / 2)); k = g.tobytes()
            if k not in keys: keys[k] = len(G); G.append(g)
            seg[s] = keys[k]
        return np.stack(G), seg, sl

    def _gram(self, key, D):
        if key in self._cache: return self._cache[key]
        out = []
        for a in range(0, len(self.tj), 40000):
            j, k = self.tj[a:a + 40000], self.tk[a:a + 40000]
            H = D[j].transpose(1, 2) @ D[k]  # (pairs, P, P)
            out.append(H.reshape(len(j), -1) @ self.wwt)
        G = torch.cat(out).cpu().numpy()
        if len(self._cache) > 4: self._cache.pop(next(iter(self._cache)))
        self._cache[key] = G
        return G

    def run(self, chunks=None, features=False, resid=None, spill=None, limit=6e9):
        """Match all chunks. Returns dict with st, cl, am, gn, (F, R). Features beyond `limit` bytes go to the file `spill`, if given."""
        rec, nt = self.rec, self.nt; K = len(self.TT); C = rec.nc; off = PRE
        chunks = range(rec.n_chunks) if chunks is None else chunks
        m0, m1 = rec.PAD - 256, rec.PAD + rec.STEP + 256
        def work(i, B, Y, TA, G, bs):
            N = (TA ** 2).sum((2, 3)); loud = rec.noise(i, rec.NFFT, self.chans[:, 0])[:, m0 + PRE + BL // 2:m1 + PRE:BL][:, :(m1 - m0) // BL]  # noise level at each unit and block
            st, cl, am, gn = _pursue(B, N, self.lam, np.float32(self.thr) * loud ** 2, self.ptr, self.idx, G, bs, TA, self.chans, self.inv, self.WW, nt, m0, m1, self.refr, 200000)
            gn /= loud[cl, np.minimum((st - m0) // BL, loud.shape[1] - 1)] ** 2  # in units of the local noise
            o = np.argsort(st, kind="stable"); st, cl, am, gn = st[o], cl[o], am[o], gn[o]; r = {}
            if features: r["F"], r["R"] = _clean(Y, st, cl, am, TA, bs[(st - m0) // BL], self.chans, self.inv, self.WW, nt)
            k = (st >= rec.PAD) & (st < rec.PAD + rec.STEP); t = st + i * rec.STEP - rec.PAD + off; k &= (t >= 0) & (t < rec.n)
            if features: r["F"] = half(r["F"][k]); r["R"] = r["R"][k]
            return dict(st=t[k], cl=cl[k], am=am[k], gn=gn[k], **r)
        res, q = [], []; per = rec.NFFT * 4 * (K + (C * self.P if features else 0)) + len(self.idx) * (2 * nt - 1) * 4; inflight = max(3, min(self.workers + 2, int(14e9 / per))); fh, held = None, 0  # bound memory held by queued chunks
        def take(r):
            nonlocal fh, held
            if features:
                held += r["F"].nbytes
                if spill and held > limit:
                    if fh is None:
                        fh = open(spill, "wb")
                        for y in res: y["F"].tofile(fh); y["F"] = y["F"][:0].copy()
                    r["F"].tofile(fh); r["F"] = r["F"][:0].copy()
            res.append(r)
        with ThreadPoolExecutor(self.workers) as ex:
            for i, raw in prefetch(rec.read, chunks):
                X = rec.chunk(i, raw); g, seg, sl = self.states(i); edge = np.r_[0, m0 - (m0 - np.arange(1, len(seg)) * sl) // BL * BL, rec.NFFT].clip(0, rec.NFFT); bs = seg[np.searchsorted(edge, m0 + np.arange((m1 - m0) // BL) * BL, "right") - 1].astype("i8"); TA = self.TT[np.arange(K)[None], g]; Y = torch.nn.functional.conv1d(X.T[:, None], self.wt); T = Y.shape[-1]; Yf = Y.reshape(-1, T); Gs = []; B = None  # Y (C,P,T)
                for u in range(len(g)):
                    D = torch.zeros((K, C, self.P), device=rec.dev); D[torch.arange(K, device=rec.dev)[:, None], self.cht] = torch.tensor(TA[u], device=rec.dev); Gs.append(self._gram(g[u].tobytes(), D)); D = D.reshape(K, -1)
                    if u == 0: B = D @ Yf
                    else:
                        for s in np.flatnonzero(seg == u):
                            if edge[s] < T: B[:, edge[s]:edge[s + 1]] = D @ Yf[:, edge[s]:edge[s + 1]]  # states change where a block starts
                Bn = B.cpu().numpy(); Yn = Y.transpose(0, 1).contiguous().cpu().numpy() if features else None
                while len(q) >= inflight: take(q.pop(0).result())
                q.append(ex.submit(work, i, Bn, Yn, TA, np.stack(Gs), bs))
            while q: take(q.pop(0).result())
        out = {}
        if fh is not None: fh.close(); shape = (sum(len(r["st"]) for r in res),) + res[0]["F"].shape[1:]; dt = res[0]["F"].dtype; [r.pop("F") for r in res]; out["F"] = Spilled(spill, shape, dt)
        for k in list(res[0]):  # concatenate one field at a time, releasing the pieces as they are copied
            n = sum(len(r[k]) for r in res); x = np.empty((n,) + res[0][k].shape[1:], res[0][k].dtype); a = 0
            for r in res: y = r.pop(k); x[a:a + len(y)] = y; a += len(y)
            out[k] = x
        return out
