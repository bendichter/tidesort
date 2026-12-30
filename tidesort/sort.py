"""The full sorter: detect -> motion -> initial clusters -> iterate (match, split, merge, discover)."""
import json, os, pickle, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.stats import poisson
from joblib import Parallel, delayed
from . import __version__, cluster as Cl, detect as Dt, motion as Mo, templates as Tp
from .match import Matcher, Spilled, subtract
from .preprocess import Recording

STATE = 1  # raise this when the meaning of saved detections or checkpoints changes
BINS = np.arange(-40, 41, 2.0); GRID = np.arange(-40, 40.5, 1.0)


def _kern(a, b, ls=20.0): return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * ls ** 2))


def _window_job(X, z, core, nn, seed, res):
    lab = Cl.leiden_labels(nn, res=res, seed=seed); return Cl.merge_unimodal(X, lab, rng=np.random.default_rng(seed), local=2)


def _pair_job(ks, TG, ch, z, nrg, occ, n, SH, max_d, nc):
    """Candidate merges (distance, k, j, shift, shape similarity, close, size) of each unit k in ks with later units. TG: templates (K, displacements, L, P)."""
    K = len(TG); c0 = TG.shape[1] // 2; res = []
    for k in ks:
        out = []; inv = np.full(nc, -1); inv[ch[k]] = np.arange(ch.shape[1])
        for j in k + 1 + np.flatnonzero((np.abs(z[k] - z[k + 1:]) <= 220) & (n[k + 1:] > 0)) if n[k] else ():
            j = int(j); m = inv[ch[j]]; b = np.flatnonzero(m >= 0); a = m[b]
            if len(a) < min(8, ch.shape[1]): continue
            Tk, Tj = TG[k][:, a], TG[j][:, b]; ek, ej = (Tk ** 2).sum((1, 2)), (Tj ** 2).sum((1, 2))
            if min(ek[c0] / nrg[k][c0] ** 2, ej[c0] / nrg[j][c0] ** 2) < 0.5: continue  # what they share is only a small part of one of them
            ek, ej = ek + 1e-6, ej + 1e-6; Hg = np.einsum("glp,glq->gpq", Tj, Tk); w = np.sqrt(occ[k] * occ[j]); w = w / w.sum(); H = np.einsum("g,gpq->pq", w, Hg); nk, nj = (w * ek).sum(), (w * ej).sum(); nm = np.sqrt(min(nk, nj)); mx = max(max_d, 0.42 * nm)  # compare where both were observed
            D = {q: nk + nj - 2 * (SH[q] * H).sum() for q in SH}; q = min(D, key=D.get); close = D[q] < mx ** 2
            co = {u: ((Hg * SH[u]).sum((1, 2)) / np.sqrt(ek * ej)).max() for u in SH}; qc = max(co, key=co.get)  # shape similarity where the pair agrees best (insensitive to shrinkage of extrapolated templates)
            if close or co[qc] > 0.8: q = q if close else qc; out.append((np.sqrt(max(D[q], 0)), k, j, q, co[qc], close, nm))
        res.append((k, out))
    return res


class Sorter:
    def __init__(self, rec, log=print, min_spikes=40, seed=0, thr=20.0, floor=5.4):
        self.floor = floor  # units whose median spike score (in noise s.d.) is below this are mostly threshold crossings of noise: not in the output
        self.rec, self.min_spikes, self.seed, self.thr = rec, min_spikes, seed, thr; self.t0 = time.time(); self._log = log
        self.iters = 8; self.left_out = 0.0; self.quiet = False  # too few spikes to learn their shapes in the usual way (set by detect)
        self.mid = None; self.spill = None  # file for the features of very long recordings (set by run)
        self.chans = Tp.neighbors(rec.geom); self.rng = np.random.default_rng(seed)

    def log(self, *a): self._log(f"[{time.time() - self.t0:6.1f}s]", *a, flush=True) if self._log is print else self._log(*a)

    def manifest(self, **settings):
        """What saved results depend on: the recording, the settings and the version. The device is not included."""
        return json.loads(json.dumps(dict(version=__version__, state=STATE, **self.rec.identity(), **self.rec.settings, seed=self.seed, **settings), default=float))

    # ---- initial stage
    def load_detections(self, cache, manifest):
        """Restore everything that detection sets. False when the file is missing or belongs to another recording, version or settings."""
        if not os.path.exists(cache + ".npz"): return False
        with np.load(cache + ".npz") as z:
            old = json.loads(str(z["manifest"])) if "manifest" in z.files else {}; d = [k for k in manifest if old.get(k) != manifest[k]]
            if d: self.log(f"saved detections are not used, and will be replaced. Different: {', '.join(d)}"); return False
            self.W, self.U, self.st, self.ch, self.pos, self.amp = (z[k] for k in ("W", "U", "st", "ch", "pos", "amp")); self.rec.level = z["level"]; self.quiet = self.rec.quiet = bool(z["quiet"]); self.left_out = float(z["left_out"])
        self.F = np.load(cache + "_F.npy", mmap_mode="r"); self.log("saved detections", len(self.st)); return True

    def save_detections(self, cache, manifest):
        """The .npz file is written last, so it never describes features that are incomplete or from another run."""
        if os.path.exists(cache + ".npz"): os.remove(cache + ".npz")
        np.save(cache + "_F.npy", self.F); np.savez(cache + ".tmp.npz", W=self.W, U=self.U, st=self.st, ch=self.ch, pos=self.pos, amp=self.amp, level=self.rec.level, quiet=self.quiet, left_out=self.left_out, manifest=json.dumps(manifest)); os.replace(cache + ".tmp.npz", cache + ".npz")

    def detect(self, thr=6.0, cache=None):
        manifest = self.manifest(detection_threshold=thr) if cache else None
        if cache and self.load_detections(cache, manifest): return
        self.rec.level = Dt.noise_levels(self.rec); q = float((self.rec.level > 1).mean()); self.log(f"noise raised in {100 * q:.1f}% of the recording") if q else None
        self.W, self.U = Dt.learn_basis(self.rec, seed=self.seed); self.quiet = self.rec.quiet; det = Dt.Detector(self.rec, self.W, self.U, self.chans, thr); r = []
        for i, x in Dt.prefetch(self.rec.read, range(self.rec.n_chunks)):
            st, ch, sc, F = det.detect(i, torch.nn.functional.conv1d(self.rec.chunk(i, x).T[:, None], det.wt)); pos, amp = Dt.locate(F, self.chans, ch, self.rec.geom, self.rec.dev); r.append((st, ch, pos, amp, Dt.half(F)))
        self.st, self.ch, self.pos, self.amp, self.F = (np.concatenate(x) for x in zip(*r)); self.log("detected", len(self.st)); self.left_out = sum(self.rec.masked.values()) / self.rec.n_chunks
        if self.left_out: self.log(f"artifacts: {100 * self.left_out:.2f}% of the signal left out")
        if cache: self.save_detections(cache, manifest)

    def register(self, idx, delta, center):
        """Features of spikes idx interpolated to zero displacement on the channels around `center`."""
        g = self.rec.geom; tgt = np.argsort(np.linalg.norm(g - center, axis=1), kind="stable")[:self.chans.shape[1]]; out = np.zeros((len(idx), len(tgt), len(self.W)), "f4")
        db = np.round(delta / 2).astype(int); key = self.ch[idx].astype("i8") * 1000 + db + 500
        for k in np.unique(key):
            j = np.flatnonzero(key == k); src = g[self.chans[k // 1000]] + [0, 2 * (k % 1000 - 500)]
            M = np.linalg.solve(_kern(src, src) + 0.1 * np.eye(len(src)), _kern(src, g[tgt])).T
            out[j] = np.einsum("tl,nlp->ntp", M.astype("f4"), self.F[idx[j]].astype("f4"))
        return out, tgt

    def initial_clusters(self, spacing=40.0, half=45.0, max_n=30000, dims=80, res=2.0):
        d = self.motion.at(self.st, self.pos[:, 1]); zr = self.pos[:, 1] + d; g = self.rec.geom; cs = np.arange(g[:, 1].min(), g[:, 1].max() + spacing, spacing); jobs = []; least = self.min_spikes if self.quiet else 100
        for w, c in enumerate(cs):
            idx = np.flatnonzero(np.abs(zr - c) < half)
            if len(idx) < least: continue
            if len(idx) > max_n: idx = np.sort(self.rng.choice(idx, max_n, False))
            X, _ = self.register(idx, d[idx], np.array([g[:, 0].mean(), c])); X = X[:, :24].reshape(len(idx), -1); X -= X.mean(0); u, V = np.linalg.eigh(X.T @ X); X = X @ V[:, ::-1][:, :dims]
            jobs.append((idx, zr[idx], (c - spacing / 2, c + spacing / 2), X, Cl.neighbors(X, device=self.rec.dev)))
        self.log("windows", len(jobs)); labs = Parallel(12)(delayed(_window_job)(j[3], j[1], j[2], j[4], self.seed, res) for j in jobs); S = []
        for (idx, z, (a, b), X, _), lab in zip(jobs, labs):
            for k in range(lab.max() + 1):
                m = lab == k
                if m.sum() >= 15 and a <= np.median(z[m]) < b: S.append(idx[m])
        self.log("initial clusters", len(S)); return S

    def templates_from_groups(self, S):
        """Templates for groups of detected spikes (features live on each spike's own channel set)."""
        g = self.rec.geom; K, L, P = len(S), self.chans.shape[1], len(self.W); pk = np.zeros(K, int); depth = np.zeros(K, "f4"); SS = np.zeros((K, len(BINS), L, P), "f4"); N = np.zeros((K, len(BINS)), "f4")
        for k, s in enumerate(S):
            depth[k] = np.median(self.pos[s, 1] + self.motion.at(self.st[s], self.pos[s, 1])); pk[k] = np.argmin(np.hypot(g[:, 0] - np.median(self.pos[s, 0]), g[:, 1] - depth[k])); tgt = self.chans[pk[k]]
            db = np.clip(np.round((self.motion.at(self.st[s], depth[k]) - BINS[0]) / 2), 0, len(BINS) - 1).astype(int)
            pos_in = np.full(self.rec.nc, -1)
            for c in np.unique(self.ch[s]):
                j = np.flatnonzero(self.ch[s] == c); pos_in[:] = -1; pos_in[self.chans[c]] = np.arange(L); m = pos_in[tgt]; ok = m >= 0; F = np.zeros((len(j), L, P), "f4"); F[:, ok] = self.F[s[j]][:, m[ok]]
                if ok.mean() < .7: continue
                np.add.at(SS[k], db[j], F); np.add.at(N[k], db[j], 1)
        TT = Tp.fit(SS, N, self.chans[pk], g, BINS, GRID); return TT, pk, depth

    # ---- refinement
    def match(self, features=True, chunks=None, thr=None):
        m = Matcher(self.rec, self.W, self.TT, self.chans[self.pk], GRID, lambda i, z, f: self.motion.at(np.full(len(z), (i + f) * self.rec.STEP), z), self.depth, thr=thr or self.thr)
        return m.run(chunks, features=features, spill=self.spill)

    def refit(self, r, relocate=True):
        """Re-estimate templates from cleaned features; recentre channel sets when the peak moved."""
        K = len(self.TT); d = self.motion.at(r["st"], self.depth[r["cl"]]); r["d"] = d; db = np.clip(np.round((d - BINS[0]) / 2), 0, len(BINS) - 1).astype(int)
        S, N = Tp.bin_stats(r["F"], r["cl"], db, K, len(BINS)); self.TT = Tp.fit(S, N, self.chans[self.pk], self.rec.geom, BINS, GRID); self.n = N.sum(1).astype(int)

    def keep(self, r, k):
        """Keep units in mask k, renumbering spikes in r."""
        m = np.full(len(k), -1); m[k] = np.arange(k.sum()); s = m[r["cl"]] >= 0
        for q in list(r) if not s.all() else (): r[q] = r[q][s]
        r["cl"] = m[r["cl"]].astype("i4"); self.TT, self.pk, self.depth, self.n = self.TT[k], self.pk[k], self.depth[k], self.n[k]

    def split(self, r, thr=0.3):
        o = np.argsort(r["cl"], kind="stable"); e = np.searchsorted(r["cl"][o], np.arange(len(self.TT) + 1)); g0 = len(GRID) // 2
        def one(k):
            j = o[e[k]:e[k + 1]]
            if len(j) < 2 * self.min_spikes: return None
            gi = np.clip(np.round(r["d"][j] - GRID[0]), 0, len(GRID) - 1).astype(int); T = self.TT[k]; nrg = (T[g0] ** 2).sum(1); c = np.sort(np.argsort(-nrg)[:16])
            E = (r["F"][j][:, c].astype("f4") - T[gi][:, c]).reshape(len(j), -1); lab = Cl.split_unit(E, r["st"][j], np.random.default_rng(k), min_n=self.min_spikes, thr=thr)
            if lab is None: return None
            n = np.bincount(lab); big = np.argsort(-n); main = big[0]; out = []
            for b in big[1:]:  # a part that shares refractoriness with the rest is the same neuron
                if n[b] < self.min_spikes: continue
                q, x = Cl.refractory(r["st"][j[lab == b]], r["st"][j[lab == main]], self.rec.fs)
                if x > 8 and q < 0.15: continue
                out.append(j[lab == b])
            return out
        with ThreadPoolExecutor(12) as ex: res = list(ex.map(one, range(len(self.TT))))
        new = [(k, s) for k, x in enumerate(res) if x for s in x]
        if new:
            K = len(self.TT); src = np.array([k for k, _ in new])
            for i, (k, s) in enumerate(new): r["cl"][s] = K + i
            self.pk = np.r_[self.pk, self.pk[src]]; self.depth = np.r_[self.depth, self.depth[src]]; self.TT = np.concatenate([self.TT, self.TT[src]]); self.refit(r)
        return len(new)

    def _common(self, k, j):
        inv = np.full(self.rec.nc, -1); inv[self.chans[self.pk[k]]] = np.arange(self.chans.shape[1]); m = inv[self.chans[self.pk[j]]]; ok = np.flatnonzero(m >= 0); return m[ok], ok

    def _time_overlap(self, a, b, nb=24):
        """Overlap of the activity of two units over the recording (0: never active together, 1: same profile)."""
        e = np.linspace(0, self.rec.n, nb + 1); p, q = np.histogram(a, e)[0] + 0.0, np.histogram(b, e)[0] + 0.0; p /= np.sort(p)[-4:].mean() + 1e-9; q /= np.sort(q)[-4:].mean() + 1e-9
        return float(np.minimum(p, q).sum() / max(1e-9, min(p.sum(), q.sum())))

    def merge(self, r, max_d=8.0, thr=0.25, max_shift=5):
        """Merge pairs that are unimodal along their template difference, at the best relative time shift."""
        K = len(self.TT); g = GRID; o = np.argsort(r["cl"], kind="stable"); e = np.searchsorted(r["cl"][o], np.arange(K + 1)); gs = np.arange(len(g) // 2 - 16, len(g) // 2 + 17, 4)
        W = self.W; nt = W.shape[1]; SH = {}  # SH[s] maps coefficients of a waveform to those of the waveform delayed by s samples
        for q in range(-max_shift, max_shift + 1):
            w = np.zeros_like(W); w[:, max(0, q):nt + min(0, q)] = W[:, max(0, -q):nt - max(0, q)]; SH[q] = (w @ W.T).astype("f4")
        z = self.rec.geom[self.pk]; nrg = np.sqrt((self.TT[:, gs] ** 2).sum((2, 3))) + 1e-6
        occ = np.bincount(r["cl"].astype("i8") * len(gs) + np.abs(r["d"][:, None] - g[gs][None]).argmin(1), minlength=K * len(gs)).reshape(K, -1) if len(r["cl"]) < 2e6 else np.stack([np.bincount(np.abs(r["d"][o[e[k]:e[k + 1]]][:20000, None] - g[gs][None]).argmin(1), minlength=len(gs)) for k in range(K)]); occ = occ / np.maximum(occ.sum(1, keepdims=True), 1) + 1e-3
        pk = self.chans[self.pk]; TG = self.TT[:, gs]; args = (TG, pk, z[:, 1], nrg, occ, self.n, SH, max_d, self.rec.nc)
        if K < 200: C = _pair_job(range(K), *args)
        else:  # processes: thousands of small array operations per unit would keep threads waiting for each other
            C = [c for x in Parallel(12)(delayed(_pair_job)(range(a, K, 96), *args) for a in range(96)) for c in x]
        C = [p for _, x in sorted(C, key=lambda c: c[0]) for p in x]
        def test(p):
            D, k, j, q, co, close, nm = p; a, b = self._common(k, j); pr = []; sk, sj = o[e[k]:e[k + 1]], o[e[j]:e[j + 1]]; f = min(1, 8000 / max(len(sk), len(sj))); rg = np.random.default_rng(k * 7919 + j)
            for s, c, M in ((sk, a, None), (sj, b, SH[q])):
                s = s if f == 1 else rg.choice(s, max(min(30, len(s)), int(f * len(s))), False); gi = np.clip(np.round(r["d"][s] - g[0]), 0, len(g) - 1).astype(int)
                Tk, Tj = self.TT[k][gi][:, a], self.TT[j][gi][:, b] @ SH[q]; w = Tk - Tj; F = r["F"][s][:, c].astype("f4"); F = F if M is None else F @ M
                pr.append(((F - (Tk + Tj) / 2) * w).sum((1, 2)) / np.sqrt((w ** 2).sum((1, 2)) + 1e-9))
            v = Cl.valley(np.concatenate(pr))[0]; rf, x = Cl.refractory(r["st"][sk], np.sort(r["st"][sj] - q), self.rec.fs); return D, k, j, q, v, rf, x, co, nm, close, self._time_overlap(r['st'][sk], r['st'][sj])
        with ThreadPoolExecutor(12) as ex: T = list(ex.map(test, C))
        self.pairs = T; used = np.zeros(K, bool); nm = 0
        part = {}  # best partner among pairs that are active at different times
        for t in T:
            if t[10] < 0.35:
                for u in t[1:3]: part[u] = min(part.get(u, (np.inf,)), (-t[7], t[1], t[2]))
        for D, k, j, q, v, rf, x, co, nm_, close, tov in sorted(T, key=lambda t: (not t[9], t[4] > 0, t[0])):
            if used[k] or used[j]: continue
            ref = x > 8 and rf < 0.25; flat = x > 15 and rf > 0.5
            same = x > 20 and rf < 0.2 and co > 0.8  # shared refractoriness beyond doubt
            stitch = tov < 0.35 and co > 0.85 and not flat and part[k][1:] == (k, j) and part[j][1:] == (k, j)  # one unit seen before and after a displacement
            if (close and v < thr and not flat) or (ref and close and (v < 0.75 and D < 6 or D < 0.25 * nm_)) or (D < 0.28 * nm_ and v < 0.6 and not flat) or same or stitch or D < 1.5:
                if self.n[k] < self.n[j]: k, j, q = j, k, -q
                a, b = self._common(k, j); s = o[e[j]:e[j + 1]]; F = Dt.half(self.TT[k][np.clip(np.round(r["d"][s] - g[0]), 0, len(g) - 1).astype(int)])
                F[:, a] = r["F"][s][:, b].astype("f4") @ SH[q]; r["F"][s] = F; r["st"][s] -= q; r["cl"][s] = k; used[k] = used[j] = True; nm += 1
        if nm:
            i = np.argsort(r["st"], kind="stable")
            for q in list(r): r[q] = r[q].view(i) if isinstance(r[q], Spilled) else r[q][i]
            self.refit(r); self.keep(r, self.n > 0)
        return nm

    def satellites(self, r, lo=6, hi=100, width=4, frac=0.5, ratio=0.6):
        """Units that are echoes of larger ones: most of their spikes sit at a fixed nonzero lag from a larger neighbor.
        These are parts of big spikes that a template does not cover (slow tails past the window), not neurons."""
        K = len(self.TT); nr = np.sqrt((self.TT[:, len(GRID) // 2] ** 2).sum((1, 2))); o = np.lexsort((r["st"], r["cl"])); e = np.searchsorted(r["cl"][o], np.arange(K + 1)); z = self.rec.geom[self.pk][:, 1]; bad = np.zeros(K, bool)
        def one(k):
            a = r["st"][o[e[k]:e[k + 1]]]
            if len(a) < 10: return False
            a = a if len(a) < 5000 else a[:: len(a) // 5000]; tot = 0.0
            for j in np.flatnonzero((nr * ratio > nr[k]) & (np.abs(z - z[k]) < 200)):
                b = r["st"][o[e[j]:e[j + 1]]]
                i0, i1 = np.searchsorted(b, a - hi), np.searchsorted(b, a + hi + 1); m = i1 - i0
                if m.sum() < 0.03 * len(a): continue
                q = np.repeat(np.arange(len(a)), m); d = a[q] - b[np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + np.repeat(i0, m)]; h = np.convolve(np.bincount(d + hi, minlength=2 * hi + 1), np.ones(2 * width + 1), "same"); lag = np.abs(np.arange(-hi, hi + 1))
                x = h[lag >= lo].max() - np.median(h); tot += x if x > 0.03 * len(a) and x > 5 * np.sqrt(np.median(h) + 1) else 0  # echoes of several large units can share one template
                if tot > frac * len(a): return True
            return False
        with ThreadPoolExecutor(12) as ex: return np.array(list(ex.map(one, range(K))), bool)

    def rejoin(self, r, near=1.0, lo=2.0, hi=15.0, frac=0.25, cos=0.8, max_shift=5):
        """Join the parts of neurons whose waveform varies. Returns the number of joins.
        1. Parts with nearly the same waveform at the same place that never fire together, although chance predicts it. They share a refractory period.
        2. Different spikes of the same bursts. In a burst, the later spikes can be so much smaller and wider that they form a unit of their own.
        Signs of the second case: many spikes of one unit (a quarter) come 2-15 ms after a spike of the other, or half of the other's spikes are followed by one, few are in the opposite order, and the two almost never fire within 1 ms.
        A neuron that drives a neighbor looks similar, but the driven neuron also fires on its own, and then the two do fire together at the rate expected by chance."""
        near, lo, hi, f0, f1 = (round(t * self.rec.fs / 1000) for t in (near, lo, hi, 20, 100))  # ms to samples
        T = self.TT[:, len(GRID) // 2]; W = self.W; nt = W.shape[1]; z = self.rec.geom[self.pk]; SH = []; m = 0
        for q in range(-max_shift, max_shift + 1): w = np.zeros_like(W); w[:, max(0, q):nt + min(0, q)] = W[:, max(0, -q):nt - max(0, q)]; SH.append(w @ W.T)
        def like(k, j):
            a, b = self._common(k, j); x, y = T[k][a], T[j][b]  # (channels, components)
            if len(a) < min(8, self.chans.shape[1]): return 0
            c = max((x * (y @ h)).sum() for h in SH) / np.sqrt((x ** 2).sum() * (y ** 2).sum()); f, g = np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
            same = f @ g > 0.95 * np.linalg.norm(f) * np.linalg.norm(g)
            return 3 if c > 0.9 and same else 2 if c > cos else int(c > cos / 2 and same)  # 3: nearly the same waveform and place. 2: similar waveforms. 1: only the same place
        o = np.argsort(r["cl"], kind="stable"); st = np.split(r["st"][o], np.cumsum(np.bincount(r["cl"], minlength=len(T)))[:-1]); st = [np.sort(x) for x in st]; n = np.array([len(x) for x in st])
        count = lambda a, b, i, j: np.searchsorted(a, b + j, "right") - np.searchsorted(a, b + i, "left")  # spikes of a from i to j samples after each spike of b
        def test(k, j):
            """j follows k: the share of j's spikes with a spike of k shortly before, minus the share with one shortly after. Or half of the same difference for k's spikes and what follows them, when k is small."""
            a, b = st[k], st[j]
            if L[k, j] == 3:
                q, x = Cl.refractory(a, b, self.rec.fs)
                if q < 0.1 and poisson.cdf(round(q * x), x) < 0.001: return 1.0
            pre, post = count(a, b, -hi, -lo), count(a, b, lo, hi); exp = (pre.sum() + post.sum()) * (2 * near + 1) / (2 * (hi - lo + 1))
            c = count(a, b, -near, near).sum(); far = (count(a, b, -f1, -f0).sum() + count(a, b, f0, f1).sum()) * (2 * near + 1) / (2 * (f1 - f0 + 1))  # far: expected by chance, from 20-100 ms
            lead = (count(b, a, lo, hi) > 0).mean() - (count(b, a, -hi, -lo) > 0).mean()
            return max((pre > 0).mean() - (post > 0).mean(), lead / 2) if exp > 10 and c < 0.2 * exp and (c < 0.4 * far if far >= 6 else L[k, j] >= 2) else 0.0
        L = {(k, j): like(k, j) for k in range(len(T)) for j in np.flatnonzero((np.hypot(*(z - z[k]).T) < 60) & (n >= self.min_spikes)) if j != k and n[k] >= self.min_spikes}; P = {p: None for p, x in L.items() if x}
        while P:
            for p in P: P[p] = test(*p) if P[p] is None else P[p]
            (k, j), x = max(P.items(), key=lambda c: c[1])
            if x < frac: break
            self.log(f"  joined unit {j} ({n[j]} spikes) to {k} ({n[k]}): " + ("shared refractory period" if x == 1 else f"spikes of the same bursts ({x:.2f})"))
            r["cl"][r["cl"] == j] = k; st[k] = np.sort(np.r_[st[k], st[j]]); n[k] += n[j]; n[j] = 0; m += 1; P = {p: None if k in p else v for p, v in P.items() if j not in p}
        if m: self.n = n; self.keep(r, n > 0)
        return m

    def weak(self, r):
        """Units whose median spike score is below the floor."""
        o = np.argsort(r["cl"], kind="stable"); s = np.sqrt(np.maximum(r["gn"][o], 0)); e = np.r_[0, np.cumsum(np.bincount(r["cl"], minlength=len(self.TT)))]
        return np.array([b > a and np.median(s[a:b]) < self.floor for a, b in zip(e[:-1], e[1:])], bool)

    def align(self, r):
        """Shift spike times so that each unit's largest deflection, on its peak channel, defines its spike time."""
        T = self.TT[:, len(GRID) // 2]; pc = (T ** 2).sum(2).argmax(1); w = T[np.arange(len(T)), pc] @ self.W; sh = np.abs(w).argmax(1) - Dt.PRE; r["st"] = np.clip(r["st"] + sh[r["cl"]], 0, self.rec.n - 1); return sh

    def trim(self, r, step=0.25, top=7.5):
        """Drop near-threshold spikes that are more likely noise than signal. The scores of one unit are symmetric about their
        mode, so the high side predicts how many true spikes the low side holds; a cut is made where the excess outnumbers them."""
        q = np.sqrt(np.maximum(r["gn"], 0)); o = np.argsort(r["cl"], kind="stable"); e = np.searchsorted(r["cl"][o], np.arange(len(self.TT) + 1)); keep = np.ones(len(q), bool); t0 = np.sqrt(self.thr)
        for k in range(len(self.TT)):
            j = o[e[k]:e[k + 1]]; x = q[j]
            if len(x) < 200: continue
            b = np.arange(t0, x.max() + 2 * step, step); h = np.convolve(np.histogram(x, b)[0], np.ones(3) / 3, "same"); c = (b[1:] + b[:-1]) / 2; m = c[h.argmax()]
            if m < t0 + 1.0: continue  # mode at the threshold: the two sides cannot be compared
            w = (np.abs(c - m) <= 1.0) * h; m = (w * c).sum() / w.sum(); cut = t0
            for a in np.arange(t0, min(top, m - 1.0) - step, step):
                if ((x >= a) & (x < a + 2 * step)).sum() > 2 * ((x > 2 * m - a - 2 * step) & (x <= 2 * m - a)).sum() + 3: cut = a + step
                else: break
            keep[j] = x >= cut
        for z in list(r): r[z] = r[z][keep]
        return int((~keep).sum())

    def prune(self, r, min_norm=4.5):
        nr = np.sqrt((self.TT[:, len(GRID) // 2] ** 2).sum((1, 2))); k = (self.n >= self.min_spikes) & (nr > min_norm); d = int((~k).sum()); self.keep(r, k); return d

    def discover(self, r, thr=5.0, chunks=None):
        """Detect and cluster what the current templates leave unexplained; append the resulting units."""
        if self.quiet: thr = 6.0  # frequent spikes shrink the noise along spike shapes during whitening; without them, 5 lets in too many noise events
        rec = self.rec; det = Dt.Detector(rec, self.W, self.U, self.chans, thr); ch = self.chans[self.pk]; nt = self.W.shape[1]; st0 = r["st"] - Dt.PRE + rec.PAD
        def prep(i):
            x = rec.chunk(i).cpu().numpy().copy(); lo, hi = np.searchsorted(r["st"], [i * rec.STEP - rec.PAD - 100, (i + 1) * rec.STEP + rec.PAD + 100]); sg = rec.STEP // 10; t = r["st"][lo:hi]; b = t // sg; u, inv = np.unique(b, return_inverse=True)
            D = np.round(np.stack([self.motion.at(np.full(len(self.depth), (v + .5) * sg), self.depth) for v in u]) / 2) if len(u) else np.zeros((0, 1)); g = {}; w = np.array([g.setdefault(v.tobytes(), len(g)) for v in D], int); K = len(self.depth)
            for q in range(len(g)):  # subtract with templates at the displacement of each time segment
                T = self.TT[np.arange(K), np.clip(np.round(2 * D[np.argmax(w == q)] - GRID[0]), 0, len(GRID) - 1).astype(int)]; k = w[inv] == q
                subtract(x, st0[lo:hi][k] - i * rec.STEP, r["cl"][lo:hi][k], r["am"][lo:hi][k], np.einsum("klp,pt->ktl", T, self.W).astype("f4"), ch, nt)
            return x
        out = []
        with ThreadPoolExecutor(6) as ex:
            q = []; todo = iter(range(rec.n_chunks) if chunks is None else chunks); i = 0
            for _ in range(8):
                n = next(todo, None)
                if n is not None: q.append((n, ex.submit(prep, n)))
            while q:
                i, f = q.pop(0); n = next(todo, None)
                if n is not None: q.append((n, ex.submit(prep, n)))
                Y = torch.nn.functional.conv1d(torch.from_numpy(f.result()).to(rec.dev).T[:, None], det.wt); st, c, sc, F = det.detect(i, Y)
                if len(st): pos, amp = Dt.locate(F, self.chans, c, rec.geom, rec.dev); out.append((st, c, pos, amp, Dt.half(F)))
        if not out: return 0
        self.st, self.ch, self.pos, self.amp, self.F = (np.concatenate(x) for x in zip(*out)); S = [x for x in self.initial_clusters() if len(x) >= 20]
        if not S: return 0
        TT, pk, dep = self.templates_from_groups(S); self.F = None; self.TT = np.concatenate([self.TT, TT]); self.pk = np.r_[self.pk, pk]; self.depth = np.r_[self.depth, dep]; self.n = np.r_[self.n, [len(x) for x in S]]
        return len(S)

    def refine_motion(self, r, bin_s=None, sd=1.0, max_n=1500000):
        """Maximum-likelihood displacement given the templates: each spike contributes a quadratic in displacement."""
        m = self.motion; rec = self.rec; bs = int((bin_s or m.bin / rec.fs) * rec.fs); T = int(np.ceil(rec.n / bs)); nw = len(m.z); n = len(r["st"]); s = np.arange(n) if n <= max_n else np.sort(self.rng.choice(n, max_n, False))
        off = np.arange(-12, 13, 2); d = self.motion.at(r["st"][s], self.depth[r["cl"][s]]); L = np.zeros((len(s), len(off)), "f4"); TTt = torch.tensor(self.TT, device=rec.dev)
        for a in range(0, len(s), 20000):
            j = s[a:a + 20000]; F = torch.tensor(r["F"][j].astype("f4"), device=rec.dev); c = torch.tensor(r["cl"][j], device=rec.dev).long()
            for q, o in enumerate(off):
                gi = torch.tensor(np.clip(np.round(d[a:a + 20000] + o - GRID[0]), 0, len(GRID) - 1).astype("i8"), device=rec.dev); t = TTt[c, gi]; L[a:a + 20000, q] = ((F * t).sum((1, 2)) - 0.5 * (t ** 2).sum((1, 2))).cpu().numpy()
        L -= L.max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True); mu = p @ off; v = p @ off ** 2 - mu ** 2 + 1.0; pv = np.var(off) + 1.0  # moments under a flat prior on the offset grid
        h = np.maximum(1 / v - 1 / pv, 0); g = mu / v; ok = h > 0; g = g / np.maximum(h, 1e-6) * ok; g = np.clip(g, -14, 14); h = np.minimum(h, 0.5) * ok * 0.5; tgt = d + g
        b = r["st"][s] // bs; x = np.clip(np.interp(self.depth[r["cl"][s]], m.z, np.arange(nw)), 0, nw - 1); j0 = np.minimum(x.astype(int), max(nw - 2, 0)); f = x - j0; N = T * nw
        from scipy.sparse import coo_matrix, diags, kron, eye
        from scipy.sparse.linalg import spsolve
        i0 = b * nw + j0; i1 = np.minimum(i0 + 1, N - 1); w0, w1 = 1 - f, f
        A = coo_matrix((np.r_[h * w0 * w0, h * w1 * w1, h * w0 * w1, h * w0 * w1], (np.r_[i0, i1, i0, i1], np.r_[i0, i1, i1, i0])), (N, N)).tocsc(); rhs = np.bincount(i0, h * w0 * tgt, N) + np.bincount(i1, h * w1 * tgt, N)
        lap = lambda k: diags([np.r_[1, 2 * np.ones(k - 2), 1], -np.ones(k - 1), -np.ones(k - 1)], [0, 1, -1]) if k > 1 else eye(1) * 0
        A = A + kron(lap(T), eye(nw)) / sd ** 2 + kron(eye(T), lap(nw)) / 3.0 ** 2 + eye(N) * 1e-6
        new = spsolve(A.tocsc(), rhs).reshape(T, nw); new -= np.median(new - np.repeat(m.disp, max(1, round(m.bin / bs)), 0)[:T]) if T != len(m.disp) else np.median(new - m.disp)
        ch = np.sqrt(np.mean((new - (m.disp if T == len(m.disp) else np.repeat(m.disp, round(m.bin / bs), 0)[:T])) ** 2)); self.motion = Mo.Motion(new, m.z, bs); return round(float(ch), 2)

    motion_kw = dict(bin_s=0.2, sd=0.5)

    SKIP = ("rec", "_log", "spill", "mid", "pairs", "t0", "st", "ch", "pos", "amp", "F", "r")  # not needed between rounds

    def run_manifest(self): return self.manifest(min_spikes=self.min_spikes, match_threshold=self.thr, floor=self.floor, iterations=self.iters, motion=self.motion_kw)

    def save_state(self, path, it, mid=None):
        """Everything the next round needs, so that a stopped run can continue (the file is only ever read back by this program)."""
        with open(path + ".tmp", "wb") as f: pickle.dump(dict(manifest=self.run_manifest(), it=it, mid=mid, elapsed=time.time() - self.t0, state={k: v for k, v in self.__dict__.items() if k not in self.SKIP}), f, protocol=5)
        os.replace(path + ".tmp", path)

    def load_state(self, path):
        with open(path, "rb") as f: d = pickle.load(f)
        new, old = self.run_manifest(), d.get("manifest", {}); x = [f"{k} ({old.get(k, 'not saved')}, now {v})" for k, v in new.items() if old.get(k) != v]
        if x: raise ValueError(f"The checkpoint {path} does not belong to this run. Different: {'; '.join(x)}. Use another path, or delete the file to start again.")
        self.__dict__.update(d["state"]); self.rec.level = Dt.noise_levels(self.rec); self.t0 = time.time() - d["elapsed"]; self.F = None; self.mid = d.get("mid"); self.log("continuing", f"in round {d['it']}, stage {self.mid['stage']}" if self.mid else f"after round {d['it']}"); return d["it"] if self.mid else d["it"] + 1

    def start(self, cache=None):
        self.detect(cache=cache); k = self.amp > 7; self.motion = Mo.estimate(self.st[k], self.pos[k, 1], self.amp[k], self.rec); self.log("motion range", np.ptp(self.motion.disp, 0).round(1))
        S = self.initial_clusters(); shape = (0, len(GRID), self.chans.shape[1], len(self.W))
        self.TT, self.pk, self.depth = self.templates_from_groups(S) if S else (np.zeros(shape, "f4"), np.zeros(0, int), np.zeros(0, "f4")); self.F = None; self.log("templates")

    def nothing(self):
        """An empty result, for recordings in which no unit was found."""
        self.log("no units found"); return dict(st=np.zeros(0, "i8"), cl=np.zeros(0, "i4"), am=np.zeros(0, "f4"), gn=np.zeros(0, "f4"))

    def run(self, out=None, iters=8, cache=None, evaluate=None, checkpoint=None):
        """The first iters - 2 rounds find units, on every `skip`-th chunk of long recordings; the last two use all the data."""
        skip = max(1, self.rec.n_chunks // 450); some = None if skip == 1 else range(skip // 2, self.rec.n_chunks, skip)
        if out: self.spill = out + ".features.tmp"
        first = 0; self.iters = iters
        if checkpoint and os.path.exists(checkpoint): first = self.load_state(checkpoint)
        else: self.start(cache)
        for it in range(first, iters):
            sub = some if it < iters - 2 else None; last = it == iters - 1; mid, self.mid = self.mid, None
            if not len(self.TT): r = self.nothing(); break
            if mid is None:
                r = self.match(features=not last, chunks=sub); self.log(f"it {it} matched", len(r["st"]), "units", len(self.TT), "" if last else "resid %.3f" % (float(np.median(r["R"])) / self.TT[0, 0].size)); mid = dict(stage="matched", r=r)
                if last: self.n = np.bincount(r["cl"], minlength=len(self.TT))
                else: self.refit(r)
                if evaluate: evaluate(r["st"], r["cl"])
                if last: d = self.prune(r); x = self.satellites(r); self.keep(r, ~x); n = self.trim(r); w = self.weak(r); self.keep(r, ~w); sh = self.align(r); j = self.rejoin(r); self.log("  final prune", d, "joined parts", j, "echoes", int(x.sum()), "weak", int(w.sum()), "trimmed spikes", n, "realigned units", int((np.abs(sh) > 2).sum())); break  # echo templates stay in the model until here: they absorb the tails
            r = mid["r"]; save = (lambda: self.save_state(checkpoint, it, mid)) if checkpoint and isinstance(r["F"], Spilled) else lambda: None  # long rounds are saved step by step
            if mid["stage"] == "matched" and self.quiet:  # join the pieces of each unit before small units are dropped
                for q in range(6):
                    if not self.merge(r): break
                self.log("  merged first ->", len(self.TT))
            if mid["stage"] == "matched": save(); mid["d"] = self.prune(r); mid["s"] = self.split(r); mid["m"] = []; mid["stage"] = "split"; self.log("  split"); save()
            if not len(self.TT): continue
            m = mid["m"]
            while len(m) < 6 and (not m or m[-1]): m.append(self.merge(r)); self.log("  merge pass", len(m)); save()
            d, s = mid["d"], mid["s"]; d += self.prune(r); mv = self.refine_motion(r, **self.motion_kw) if it >= 1 else 0; nd = self.discover(r, chunks=sub) if it < iters - 2 else 0; self.log(f"  pruned {d} split {s} merged {m} moved {mv} discovered {nd} -> {len(self.TT)}")
            if checkpoint: self.save_state(checkpoint, it)
        self.r = r
        if self.spill and os.path.exists(self.spill): os.remove(self.spill)
        if out:
            os.makedirs(out, exist_ok=True); o = np.argsort(r["st"], kind="stable"); np.save(out + "/spike_times.npy", r["st"][o]); np.save(out + "/spike_clusters.npy", r["cl"][o]); np.save(out + "/amplitudes.npy", r["am"][o]); np.save(out + "/scores.npy", np.sqrt(np.maximum(r["gn"][o], 0)).astype("f4"))
            json.dump(dict(seconds=time.time() - self.t0, artifact_fraction=self.left_out), open(out + "/time.json", "w"))
        return r
