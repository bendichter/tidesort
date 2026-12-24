"""Development simulations following the recipe of the Kilosort4 paper (drifting IBL waveforms,
shuffled real ISIs, 1/f noise + multi-unit background, un-whitening), with independent code and seeds.

The published recordings are kept as the test set; only these are used for tuning.
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import irfft, rfftfreq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import safe_npz

FS, NT, NC, UPS = 30000, 121, 40, 10
XC = np.array([43.0, 11.0, 59.0, 27.0])


def np1_geometry(n):
    i = np.arange(n)
    return np.stack([XC[i % 4], (i // 2) * 20.0], 1)


def build_library(src, dst):
    d = safe_npz.load(src)
    wfs, wx, con, nst = (np.concatenate(list(d[k]), 0) for k in ("wfs_all", "wfs_x_all", "contaminations_all", "nst_all"))
    ok = (nst > 50).all(1)
    wfs, wx, con = wfs[ok].astype("f4"), wx[ok].astype(int), con[ok].astype("f4")
    N, D = wfs.shape[:2]
    norm = lambda w: w / np.sqrt((w ** 2).sum((2, 3), keepdims=True)).mean(1, keepdims=True)
    u, s, v = np.linalg.svd(norm(wfs).reshape(N * D, NT, NC), full_matrices=False)
    wfs = norm(np.einsum("nik,nk,nkj->nij", u[:, :, :3], s[:, :3], v[:, :3]).reshape(N, D, NT, NC))
    e = ((wfs[:, 0, :, 4:] - wfs[:, -1, :, :-4]) ** 2).sum((1, 2)) / (wfs[:, 0, :, 4:] ** 2).sum((1, 2))
    ok = e < 0.5
    wfs, wx, con = wfs[ok], wx[ok], con[ok]
    g = np1_geometry(NC + 4)
    up = np.zeros((len(wfs), D * UPS, NT, NC), "f4")
    k = lambda a, b: np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * 20.0 ** 2))
    for ic in range(4):
        p = g[ic:ic + NC]
        sh = lambda z: (p[None] + np.stack([0 * z, z], 1)[:, None]).reshape(-1, 2)
        a, b = sh(np.arange(D * UPS) * 2.0 / UPS), sh(np.arange(D) * 2.0)
        M = np.linalg.solve(k(b, b) + 1e-2 * np.eye(D * NC), k(a, b).T).T.astype("f4")
        j = np.flatnonzero(wx == ic)
        w = wfs[j].transpose(0, 2, 1, 3).reshape(len(j) * NT, D * NC) @ M.T
        up[j] = w.reshape(len(j), NT, D * UPS, NC).transpose(0, 2, 1, 3)
    up = norm(up)
    trains = []
    for st, cl in zip(d["sts_all"], d["cls_all"]):
        st, cl = st.astype("i8"), cl.astype("i8")
        o = np.argsort(cl, kind="stable"); st, cl = st[o], cl[o]
        for t in np.split(st, np.flatnonzero(np.diff(cl)) + 1):
            if len(t) > 100 and len(t) / (st.max() / FS) >= 0.5: trains.append(np.diff(np.sort(t)).astype("i4"))
    np.savez(dst, wfs=up.astype("f2"), wx=wx, con=con, isi=np.concatenate(trains), isi_n=[len(t) for t in trains])
    print("library", up.shape, "trains", len(trains), "good", (con < 0.1).sum())


def drift_trace(kind, n, rng):
    """(n,9) positions in um; n bins of 2 s (fast: 200 ms)."""
    if kind == "none": return np.full((n, 9), 20.0)
    rg = {"med": 14.0, "high": 37.0, "fast": 14.0, "step": 8.0}[kind]
    m = n // 10 + 1 if kind == "fast" else n
    z = lambda x: (x - x.min(0)) / np.ptp(x, axis=0)
    a = z(gaussian_filter1d(rng.standard_normal(m), 50)) * rg
    b = z(gaussian_filter1d(rng.standard_normal((m, 9)), 50, axis=0)) * 2 * (5 - (20 - rg / 2) / 6)
    d = z((gaussian_filter1d(b * 4, 2, axis=1) + a[:, None]).ravel()).reshape(m, 9) * rg + 20 - rg / 2
    if kind == "fast":
        d = np.repeat(d, 10, 0)[:n]
        ev = np.zeros(n); ev[rng.permutation(n)[:max(1, int(300 * n / 13500))]] = 1
        t = np.arange(20); kern = np.exp(-t / 2.5) - np.exp(-t); kern /= kern.max()
        d = d - 5 + 10 * np.convolve(ev, kern)[:n, None]
    if kind == "step":
        d = d - 15; d[n // 2:] += 30
    return d


_G = {}


def _chunk(a):
    c, T, seed = a
    g = _G; nch = g["nch"]; pad = NT
    X = np.zeros((T + 2 * pad, nch), "f4"); lo = c * T - pad
    i0, i1 = np.searchsorted(g["st"], [lo + 60, lo + T + 2 * pad - 70])
    for s, u, d in zip(g["st"][i0:i1] - lo - 50, g["cl"][i0:i1], g["di"][i0:i1]):
        c0 = g["cb"][u] - NC // 2; a0, a1 = max(0, c0), min(nch, c0 + NC)
        if s >= 0 and s + NT <= len(X): X[s:s + NT, a0:a1] += g["W"][u, d, :, a0 - c0:a1 - c0]
    X = X[pad:-pad]
    rng = np.random.default_rng([seed, c])
    f = rfftfreq(T, 1 / FS); amp = np.where(f < 300, 0, 1 / np.sqrt(1 + f * T / FS))
    n = irfft(amp[:, None] * np.exp(2j * np.pi * rng.random((len(f), nch), dtype="f4")), T, axis=0).astype("f4")
    X += n / n.std() * 0.76
    np.memmap(g["bin"], "i2", "r+", shape=(g["n"], nch))[c * T:(c + 1) * T] = np.clip(20 * (X @ g["A"]), -32767, 32767)


def simulate(lib, out, kind, nch=96, minutes=20, seed=1, workers=10):
    os.makedirs(out, exist_ok=True)
    L = np.load(lib); rng = np.random.default_rng(seed); T = 2 * FS; nb = int(minutes * 30); n = nb * T
    wfs, wx, con = L["wfs"], L["wx"], L["con"]
    isis = np.split(L["isi"], np.cumsum(L["isi_n"])[:-1]); rates = np.array([FS / x.mean() for x in isis])
    ng = nm = round(600 * nch / 384); good, bad = np.flatnonzero(con < 0.1), np.flatnonzero(con >= 0.1)
    W = np.zeros((ng + nm, *wfs.shape[1:]), "f4"); cb = np.zeros(ng + nm, int); amp = np.zeros(ng + nm); wid = cb.copy(); ST, CL = [], []
    for u in range(ng + nm):
        frac = rng.beta(1, 3) * 0.8 + 0.2
        w = rng.choice(good if u < ng else bad); row = rng.integers(1, nch // 4 - 1) if u < ng else rng.integers(nch // 4)
        amp[u] = rng.exponential() * 7 + 10 if u < ng else rng.random() * 6 + 4
        W[u] = wfs[w].astype("f4") * amp[u]; cb[u] = row * 4 + wx[w]; wid[u] = w
        if u < ng: x = rng.permutation(isis[rng.integers(len(isis))])
        else:
            r = rng.choice(rates); x = rng.exponential(FS / r, int(n / FS * r * 1.3) + 50)
        t = np.cumsum(x).astype("i8"); t = t[(t > 200) & (t < n - 200)]
        if len(t) / (n / FS) > 5: t = t[rng.random(len(t)) < frac]
        ST.append(t); CL.append(np.full(len(t), u))
    st, cl = np.concatenate(ST), np.concatenate(CL); o = np.argsort(st, kind="stable"); st, cl = st[o], cl[o]
    fb = T // 10 if kind == "fast" else T
    dr = drift_trace(kind, n // fb, np.random.default_rng(seed + 1000))
    grid = np.linspace(0, nch - 1, 11)[1:-1]
    q = np.clip(np.arange(nch), grid[0], grid[-1]); D = np.stack([np.interp(q, grid, r) for r in dr])
    di = np.clip(np.floor(D[st // fb, cb[cl]] / 2 * UPS), 0, wfs.shape[1] - 1).astype(int)
    geom = np1_geometry(nch)
    C = 0.55 * np.exp(-np.linalg.norm(geom[:, None] - geom[None], axis=-1) / 80) + 0.25 + 0.2 * np.eye(nch)
    e, v = np.linalg.eigh(C); A = (v * np.sqrt(e) @ v.T).astype("f4") * 2
    b = os.path.join(out, "data.bin"); np.memmap(b, "i2", "w+", shape=(n, nch)).flush()
    _G.update(st=st, cl=cl, di=di, W=W, cb=cb, A=A, nch=nch, n=n, bin=b)
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex: list(ex.map(_chunk, [(c, T, seed) for c in range(nb)]))
    k = cl < ng
    np.savez(os.path.join(out, "gt.npz"), st=st[k], cl=cl[k], st_mua=st[~k], cl_mua=cl[~k], cb=cb, amp=amp, wid=wid, drift=dr, geom=geom, depth=geom[cb, 1])
    json.dump(dict(fs=FS, n_channels=nch, kind=kind, seed=seed, minutes=minutes, n_good=ng), open(os.path.join(out, "info.json"), "w"))
    print(kind, "spikes", k.sum(), "mua", (~k).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("lib"); p.add_argument("out"); p.add_argument("--kind", default="med"); p.add_argument("--nch", type=int, default=96)
    p.add_argument("--minutes", type=float, default=20); p.add_argument("--seed", type=int, default=1); p.add_argument("--build-from")
    a = p.parse_args()
    if a.build_from: build_library(a.build_from, a.lib)
    simulate(a.lib, a.out, a.kind, a.nch, a.minutes, a.seed)
