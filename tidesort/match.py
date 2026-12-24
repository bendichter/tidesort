"""Exact greedy matching pursuit in a shared temporal basis, with per-chunk displaced templates."""
import heapq
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from numba import njit

BL = 32  # time-block length used to index maxima


@njit(cache=True, nogil=True)
def _pursue(B, N, lam, thr, ptr, idx, G, nt, t0, t1, refr, maxsp):
    """Greedy pursuit on correlations B (K,T). Returns times, units, amplitudes, gains (descending gain order)."""
    K, T = B.shape; nb = (t1 - t0) // BL
    den = 1.0 / (N + lam)
    M = np.zeros((K, nb), np.float32); A = np.zeros((K, nb), np.int32)
    lock = np.zeros((K, nb * BL), np.bool_)
    heap = [(np.float32(0), 0, 0)]
    root = np.zeros(K, np.float32)
    for k in range(K): root[k] = np.sqrt((thr[k] + lam) * (N[k] + lam)) - lam
    def_ = 0
    for k in range(K):
        for b in range(nb):
            m = root[k]; a = -1
            for t in range(t0 + b * BL, t0 + (b + 1) * BL):
                if B[k, t] > m: m = B[k, t]; a = t
            if a >= 0:
                M[k, b] = (m + lam) ** 2 * den[k] - lam; A[k, b] = a
                heap.append((np.float32(-M[k, b]), k, b))
    heapq.heapify(heap)
    st = np.zeros(maxsp, np.int64); cl = np.zeros(maxsp, np.int32); am = np.zeros(maxsp, np.float32); gn = np.zeros(maxsp, np.float32); n = 0
    while len(heap) and n < maxsp:
        v, k, b = heapq.heappop(heap)
        if v >= 0: break
        if -v != M[k, b]: continue
        t = A[k, b]; a = (B[k, t] + lam) * den[k]
        st[n] = t; cl[n] = k; am[n] = a; gn[n] = -v; n += 1
        for u in range(max(0, t - t0 - refr), min(nb * BL, t - t0 + refr + 1)): lock[k, u] = True
        lo = max(0, t - nt + 1); hi = min(T, t + nt)
        b0 = max(0, (lo - t0) // BL); b1 = min(nb - 1, (hi - 1 - t0) // BL)
        for q in range(ptr[k], ptr[k + 1]):
            j = np.int64(idx[q])
            for s in range(lo, hi): B[j, s] -= a * G[q, s - t + nt - 1]
            for bb in range(b0, b1 + 1):
                m = root[j]; ai = -1
                for s in range(bb * BL, (bb + 1) * BL):
                    x = B[j, t0 + s]
                    if x > m and not lock[j, s]: m = x; ai = t0 + s
                old = M[j, bb]
                if ai < 0: M[j, bb] = 0
                else:
                    M[j, bb] = (m + lam) ** 2 * den[j] - lam; A[j, bb] = ai
                    if M[j, bb] != old: heapq.heappush(heap, (np.float32(-M[j, bb]), j, bb))
    return st[:n], cl[:n], am[:n], gn[:n]


@njit(cache=True, nogil=True)
def _clean(Y, st, cl, am, TA, chans, inv, WW, nt):
    """Per-spike features with all other spikes subtracted: residual + own contribution. st sorted. Y (P,C,T)."""
    n = len(st); K, L, P = TA.shape; F = np.zeros((n, L, P), np.float32); R = np.zeros(n, np.float32); lo = 0
    for i in range(n):
        k = cl[i]; t = st[i]
        for l in range(L):
            for p in range(P): F[i, l, p] = Y[p, chans[k, l], t]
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
                            for q in range(P): x += WW[p, q, d] * TA[kj, m, q]
                            F[i, l, p] -= a * x
            j += 1
        r = 0.0
        for l in range(L):
            for p in range(P): r += (F[i, l, p] - am[i] * TA[k, l, p]) ** 2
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


class Matcher:
    """units: TT (K, D, L, P) template coefficients on displacement grid `grid`, chans (K, L)."""

    def __init__(self, rec, W, TT, chans, grid, disp, depth, thr=36.0, amp_sd=0.1, refr=20, workers=10):
        self.rec, self.W, self.TT, self.chans, self.grid = rec, W, TT.astype("f4"), chans, grid
        self.disp, self.depth, self.thr, self.lam, self.refr, self.workers = disp, depth, thr, 1 / amp_sd ** 2, refr, workers
        P, nt = W.shape; self.P, self.nt = P, nt; K = len(TT); C = rec.nc
        self.WW = np.stack([[np.correlate(W[q], W[p], "full") for q in range(P)] for p in range(P)]).astype("f4")  # sum_s W_p(s) W_q(s+tau)
        self.inv = np.full((K, C), -1, "i4"); self.inv[np.arange(K)[:, None], chans] = np.arange(chans.shape[1])
        nrg = (self.TT ** 2).sum(3).max(1)
        use = np.zeros((K, C), "f4"); use[np.arange(K)[:, None], chans] = nrg > 0.05
        pk = chans[np.arange(K), nrg.argmax(1)]; z = rec.geom[pk, 1]
        ov = ((use @ use.T) > 0) & (np.abs(z[:, None] - z[None]) < 250); ov |= np.eye(K, dtype=bool)
        self.ptr = np.r_[0, np.cumsum(ov.sum(1))].astype("i8"); self.idx = np.nonzero(ov)[1].astype("i4"); self.src = np.nonzero(ov)[0].astype("i4")
        dev = rec.dev; self.wt = torch.tensor(W[:, None], dtype=torch.float32, device=dev)
        self.tj, self.tk = torch.tensor(self.idx, device=dev).long(), torch.tensor(self.src, device=dev).long()
        self.wwt = torch.tensor(self.WW.reshape(P * P, -1), device=dev)
        self.order = np.argsort(z)
        self._cache = (None, None)

    def templates_at(self, i):
        d = self.disp(i, self.depth); g = np.clip(np.round((d - self.grid[0]) / (self.grid[1] - self.grid[0])), 0, len(self.grid) - 1).astype(int)
        return self.TT[np.arange(len(g)), g], g

    def _gram(self, key, D):
        if self._cache[0] == key: return self._cache[1]
        out = []
        for a in range(0, len(self.tj), 40000):
            j, k = self.tj[a:a + 40000], self.tk[a:a + 40000]
            H = D[j].transpose(1, 2) @ D[k]  # (pairs, P, P)
            out.append(H.reshape(len(j), -1) @ self.wwt)
        G = torch.cat(out).cpu().numpy(); self._cache = (key, G)
        return G

    def run(self, chunks=None, features=False, resid=None):
        """Match all chunks. Returns dict with st, cl, am, gn, (F, R)."""
        rec, nt = self.rec, self.nt; K = len(self.TT); C = rec.nc; off = int(np.argmax(np.abs(self.W[0])))
        chunks = range(rec.n_chunks) if chunks is None else chunks
        m0, m1 = rec.PAD - 256, rec.PAD + rec.STEP + 256
        def work(i, B, Y, TA, G):
            N = (TA ** 2).sum((1, 2))
            st, cl, am, gn = _pursue(B, N, self.lam, np.full(K, self.thr, "f4"), self.ptr, self.idx, G, nt, m0, m1, self.refr, 200000)
            o = np.argsort(st, kind="stable"); st, cl, am, gn = st[o], cl[o], am[o], gn[o]; r = {}
            if features: r["F"], r["R"] = _clean(Y, st, cl, am, TA, self.chans, self.inv, self.WW, nt)
            k = (st >= rec.PAD) & (st < rec.PAD + rec.STEP); t = st + i * rec.STEP - rec.PAD + off; k &= (t >= 0) & (t < rec.n)
            if features: r["F"] = r["F"][k].astype("f2"); r["R"] = r["R"][k]
            return dict(st=t[k], cl=cl[k], am=am[k], gn=gn[k], **r)
        res, q = [], []
        with ThreadPoolExecutor(self.workers) as ex:
            for i in chunks:
                X = rec.chunk(i); TA, g = self.templates_at(i)
                D = torch.zeros((K, C, self.P), device=rec.dev)
                D[torch.arange(K, device=rec.dev)[:, None], torch.tensor(self.chans, device=rec.dev).long()] = torch.tensor(TA, device=rec.dev)
                Y = torch.nn.functional.conv1d(X.T[:, None], self.wt)  # (C,P,T')
                G = self._gram(g.tobytes(), D)
                B = D.reshape(K, -1) @ Y.reshape(-1, Y.shape[-1])
                Bn = B.cpu().numpy(); Yn = Y.transpose(0, 1).contiguous().cpu().numpy() if features else None
                while len(q) >= self.workers + 2: res.append(q.pop(0).result())
                q.append(ex.submit(work, i, Bn, Yn, TA, G))
            res += [f.result() for f in q]
        return {k: np.concatenate([r[k] for r in res]) for k in res[0]}
