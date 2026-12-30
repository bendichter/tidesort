"""Clustering primitives: calibrated bimodality tests, refractory cross-correlogram tests, over-cluster + merge."""
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d


def valley(x, bw=0.35, step=0.15):
    """Depth of the deepest valley in the density of x (units of noise sd): 0 unimodal, 1 fully separated.
    Valleys shallower than counting noise do not count."""
    if len(x) < 10: return 0.0, 0.0
    lo, hi = np.percentile(x, [0.1, 99.9]); bw = max(bw, 0.9 * min(x.std(), 3) * len(x) ** -0.2 * 0.8)
    e = np.arange(lo - 4 * bw, hi + 4 * bw + step, step); h = gaussian_filter1d(np.histogram(x, e)[0].astype("f8"), bw / step); c = (e[1:] + e[:-1]) / 2
    if len(h) < 5: return 0.0, 0.0
    L, R = np.maximum.accumulate(h), np.maximum.accumulate(h[::-1])[::-1]; m = np.minimum(L, R)
    neff = 2 * np.sqrt(np.pi) * bw / step  # counts pooled by the kernel
    v = (m - h - 2.0 * np.sqrt(np.maximum(m, h) / neff + 1e-9)) / np.maximum(m, 1e-9); i = int(np.argmax(v))
    return max(0.0, float(v[i])), float(c[i])


@njit(cache=True, nogil=True)
def _ccg(a, b, near, w0, w1):
    n0 = n1 = 0; lo = 0
    for i in range(len(a)):
        while lo < len(b) and b[lo] < a[i] - w1: lo += 1
        j = lo
        while j < len(b) and b[j] <= a[i] + w1:
            d = abs(b[j] - a[i])
            if d <= near: n0 += 1
            elif d >= w0: n1 += 1
            j += 1
    return n0, n1


def refractory(a, b, fs=30000, near=1.5, dead=0, w0=20.0, w1=100.0):
    """(ratio of central to shoulder rate, expected central count) for two sorted spike trains. Windows in ms."""
    near, dead, w0, w1 = (round(t * fs / 1000) for t in (near, dead, w0, w1))
    n0, n1 = _ccg(a, b, near, w0, w1); exp = n1 / (2 * (w1 - w0)) * (2 * near + 1 - 2 * dead)
    return n0 / max(exp, 1e-9), exp


def lda(x, y, ridge=0.5):
    """Direction separating two groups, scaled so pooled within-group sd is ~1. Returns projections."""
    m = x.mean(0) - y.mean(0); C = (np.cov(x.T) * len(x) + np.cov(y.T) * len(y)) / (len(x) + len(y)) if len(x) > 3 and len(y) > 3 else np.eye(x.shape[1])
    C = np.atleast_2d(C); w = np.linalg.solve(C + ridge * np.eye(len(C)) * np.trace(C) / len(C), m); s = np.sqrt(w @ C @ w) + 1e-9
    return x @ w / s, y @ w / s


def pair_valley(A, B, cap=3000, local=4, rng=None, ridge=0.5):
    """Valley between two clusters. When one is much larger, only its points nearest to the small one are compared:
    a small dense group at the flank of a huge cloud is invisible in the full histogram."""
    rng = rng or np.random.default_rng(0)
    if len(A) > len(B): A, B = B, A
    if len(A) > cap: B = B[rng.choice(len(B), max(30, int(len(B) * cap / len(A))), False)]; A = A[rng.choice(len(A), cap, False)]
    if len(B) > local * len(A):
        m = A.mean(0); B = B[np.argpartition(((B - m) ** 2).sum(1), local * len(A) - 1)[:local * len(A)]]
    p, q = lda(A, B, ridge); return valley(np.r_[p, q])[0]


def merge_unimodal(X, lab, st=None, thr=0.25, cap=3000, rng=None, n_try=6, local=10**9, ridge=0.5):
    """Agglomerate clusters whose union is unimodal along their discriminating direction."""
    rng = rng or np.random.default_rng(0); lab = np.unique(lab, return_inverse=True)[1]
    while lab.max() > 0:
        K = lab.max() + 1; n = np.bincount(lab); mu = np.stack([np.bincount(lab, X[:, d], K) for d in range(X.shape[1])], 1) / n[:, None]
        idx = [np.flatnonzero(lab == k) for k in range(K)]; cache = {} if "cache" not in locals() else cache
        D = np.stack([np.linalg.norm(m - mu, axis=1) for m in mu]); np.fill_diagonal(D, np.inf); best = (thr, None)
        cand = {tuple(sorted((k, j))) for k in range(K) for j in np.argsort(D[k])[:n_try] if j != k}
        ids = uid if "uid" in locals() else list(range(K)); uid = ids
        for a, b in sorted(cand, key=lambda q: D[q]):
            key = (uid[a], uid[b])
            if key not in cache:
                cache[key] = pair_valley(X[idx[a]], X[idx[b]], cap, local, rng, ridge)
            if cache[key] < best[0]:
                best = (cache[key], (a, b))
                if cache[key] == 0: break
        if best[1] is None: break
        a, b = best[1]; lab[lab == b] = a; new = max(uid) + 1; uid = [new if i == a else u for i, u in enumerate(uid) if i != b]; lab = np.unique(lab, return_inverse=True)[1]
    return lab


def kmeans(X, k, rng, it=15):
    c = X[rng.integers(len(X))][None]; d = ((X - c[0]) ** 2).sum(1)
    for _ in range(k - 1):
        j = rng.choice(len(X), p=d / d.sum()); c = np.vstack([c, X[j]]); d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    for _ in range(it):
        l = (((c ** 2).sum(1)[None] - 2 * X @ c.T)).argmin(1); n = np.bincount(l, minlength=k)
        for j in np.flatnonzero(n): c[j] = X[l == j].mean(0)
    return l


def split_unit(E, st, rng, max_n=12000, min_n=40, k=8, thr=0.3):
    """E: residual features (n,d) whose noise covariance is identity. Returns labels or None if no structure above noise."""
    n, d = E.shape
    if n < 2 * min_n: return None
    sub = np.arange(n) if n <= max_n else np.sort(rng.choice(n, max_n, False)); X = E[sub].astype("f4"); mu = X.mean(0); X = X - mu
    r = np.linalg.norm(X, axis=1); ok = r < np.median(r) * 2.0
    w, V = np.linalg.eigh(X[ok].T @ X[ok] / ok.sum()); w, V = w[::-1], V[:, ::-1]; base = np.median(w); edge = base * (1 + np.sqrt(d / ok.sum())) ** 2 * 1.08
    q = min(8, int((w > edge).sum()))
    if q == 0: return None
    Z = X @ V[:, :q]; lab = merge_unimodal(Z, kmeans(Z, min(k, max(2, len(Z) // min_n)), rng), thr=thr, rng=rng)
    c = np.bincount(lab)
    if (c >= min_n * len(sub) / n * 0.5).sum() < 2: return None
    if len(sub) < n:  # assign everything by class means
        m = np.stack([Z[lab == i].mean(0) for i in range(len(c))]); A = (E.astype("f4") - mu) @ V[:, :q]; lab = ((m ** 2).sum(1) - 2 * A @ m.T).argmin(1)
    return lab


def neighbors(X, k=15, device=None):
    """Indices (n, k) of the k nearest rows of X for each row, by exact search."""
    import torch
    x = torch.tensor(X, device=device); x2 = (x ** 2).sum(1); ix = []
    for a in range(0, len(x), 4096): ix.append((x2[a:a + 4096, None] + x2[None] - 2 * x[a:a + 4096] @ x.T).topk(k + 1, largest=False).indices[:, 1:].cpu())
    return torch.cat(ix).numpy()


def leiden_labels(nn, res=2.0, seed=0):
    """Leiden clustering (modularity) of the symmetric nearest-neighbor graph; mutual neighbors count twice."""
    from graspologic_native import leiden
    n, k = nn.shape; s = np.repeat(np.arange(n), k); t = nn.ravel(); a, b = np.minimum(s, t), np.maximum(s, t); key, c = np.unique(a.astype("i8") * n + b, return_counts=True)
    _, lab = leiden([(str(i), str(j), float(w)) for i, j, w in zip((key // n).tolist(), (key % n).tolist(), c.tolist())], resolution=res, iterations=2, seed=seed)
    return np.array([lab[str(i)] for i in range(n)])
