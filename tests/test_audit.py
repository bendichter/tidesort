"""Failures found by an outside review of version 0.2.0a6."""
import json, os, subprocess, sys, types
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.dirname(__file__))
import test_quiet, test_rejoin
from tidesort import motion
from tidesort.match import BL, _pursue
from tidesort.preprocess import Recording
from tidesort.sort import Sorter

OUTPUT = ("st", "cl", "am", "gn")


# ---- motion
@pytest.mark.parametrize("depths", [(10, 64, 130), (130, 64, 10), (10, 130, 10)])
def test_shifts_beyond_the_search_range_stay_bounded(depths):
    rec = types.SimpleNamespace(n=180000, fs=30000, dev="cpu", geom=np.array([[0, 0], [0, 200]], "f4"))
    t = np.arange(180) * 1000
    m = motion.estimate(t, np.repeat(depths, 60), np.full(180, 10.0), rec)
    assert np.isfinite(m.disp).all() and np.ptp(m.disp) <= 2 * 50


@pytest.mark.parametrize("shift", [-55, -20.4, 20.4, 55])
def test_a_step_is_measured(shift):
    """Inside the search range of 50 um to a fraction of a um, and slightly beyond it still closely."""
    rng = np.random.default_rng(0); T = 30
    n = rng.poisson(12, (T, 90)); b, u = np.repeat(np.indices(n.shape).reshape(2, -1), n.ravel(), 1)
    depth = rng.uniform(-100, 1100, 90)[u] + shift * (b >= T // 2) + rng.normal(0, 4, len(u)); amp = rng.lognormal(2.7, 0.5, 90)[u]
    k = (depth > -20) & (depth < 1020)
    rec = types.SimpleNamespace(n=T * 60000, fs=30000, dev="cpu", geom=np.array([[0, 0], [0, 1000]], "f4"))
    d = motion.estimate((b * 60000 + rng.integers(0, 60000, len(b)))[k], depth[k], amp[k], rec).disp
    step = np.median(d[T // 2:], 0) - np.median(d[:T // 2], 0)
    assert np.abs(np.median(step) + shift) < (1 if abs(shift) < 50 else 10)


# ---- whitening
def noise_file(path, n, scale=20.0):
    x = np.random.default_rng(0).normal(0, scale, (n, 8)); np.broadcast_to(x, (n, 8)).astype("i2").tofile(path)
    return np.stack([np.zeros(8), 20 * np.arange(8)], 1)


@pytest.mark.parametrize("n", [5000, 29999, 59999, 60000, 60001, 89999, 90000, 120001, 180001])
def test_noise_level_does_not_depend_on_the_length(tmp_path, n):
    g = noise_file(tmp_path / "x.bin", n); rec = Recording(tmp_path / "x.bin", g, device="cpu")
    x = rec.chunk(0)[rec.PAD + 500:rec.PAD + min(n, rec.STEP) - 500].numpy()
    assert np.allclose(np.median(np.abs(x), 0) / 0.6745, 1, atol=0.1) and not rec.masked


def test_a_channel_without_signal_stays_silent(tmp_path):
    g = noise_file(tmp_path / "x.bin", 90000, np.r_[np.full(7, 20.0), 0]); rec = Recording(tmp_path / "x.bin", g, device="cpu", cmr=False)
    x = rec.chunk(0)[rec.PAD:-rec.PAD].numpy(); assert np.isfinite(x).all() and np.abs(x[:, 7]).max() == 0 and np.allclose(x[:, :6].std(0), 1, atol=0.1)


def test_a_recording_without_signal_is_refused(tmp_path):
    np.zeros((90000, 8), "i2").tofile(tmp_path / "x.bin")
    with pytest.raises(ValueError, match="no signal"): Recording(tmp_path / "x.bin", np.stack([np.zeros(8), 20 * np.arange(8)], 1), device="cpu")


# ---- saved state
@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    d = tmp_path_factory.mktemp("saved"); geom, _, _ = test_quiet.simulate(d / "x.bin", 10, [(7, 160)])
    x = np.fromfile(d / "x.bin", "i2").reshape(-1, 32); x[200000:215000, :8] = (3000 * np.sin(np.arange(15000) / 9))[:, None]; x.tofile(d / "x.bin")  # an artifact
    y = x.copy(); y[100000:200000] = y[100000:200000][::-1]; y.tofile(d / "other.bin")

    def new(name="x.bin", **kw): return Sorter(Recording(d / name, geom, device="cpu"), log=lambda *a: None, **kw)
    s = new(); r = s.run(cache=str(d / "cache"), checkpoint=str(d / "ckpt")); assert s.quiet and len(r["st"]) >= 40 and s.left_out > 0
    return d, new, s, r


def same(a, b): return all(np.array_equal(a[k], b[k]) for k in OUTPUT)


def test_saved_detections_give_the_same_result(saved):
    d, new, s, r = saved; q = new(); found = q.load_detections(str(d / "cache"), q.manifest(detection_threshold=6.0)); assert found
    q = new(); assert same(q.run(cache=str(d / "cache")), r) and q.quiet and q.left_out == s.left_out and np.array_equal(q.rec.level, s.rec.level)


def test_saved_detections_of_something_else_are_not_used(saved):
    d, new, *_ = saved; c = str(d / "cache"); q = new("other.bin"); assert not q.load_detections(c, q.manifest(detection_threshold=6.0))
    q = new(); assert not q.load_detections(c, q.manifest(detection_threshold=7.0))
    with np.load(c + ".npz") as z: np.savez(d / "old.npz", **{k: z[k] for k in ("W", "U", "st", "ch", "pos", "amp")})  # as written by 0.2.0a6
    assert not q.load_detections(str(d / "old"), q.manifest(detection_threshold=6.0))


def test_a_checkpoint_continues_the_same_run(saved):
    d, new, s, r = saved; q = new(); assert same(q.run(checkpoint=str(d / "ckpt")), r) and q.left_out == s.left_out


@pytest.mark.parametrize("name, settings, iters, what", [("x.bin", dict(floor=1e6), 8, "floor"), ("x.bin", dict(min_spikes=30), 8, "min_spikes"), ("x.bin", {}, 6, "iterations"), ("other.bin", {}, 8, "data")])
def test_a_checkpoint_of_another_run_is_refused(saved, name, settings, iters, what):
    d, new, *_ = saved
    with pytest.raises(ValueError, match=f"checkpoint .* Different: {what}"): new(name, **settings).run(checkpoint=str(d / "ckpt"), iters=iters)


# ---- matching where the displacement state changes
@pytest.mark.parametrize("seed", range(5))
def test_matching_across_a_state_change_equals_direct_subtraction(seed):
    """After the pursuit, the correlations must be those of the signal minus the found spikes, on both sides of the change."""
    rng = np.random.default_rng(seed); nt, P, C, K, T, t0, nb = 21, 3, 4, 3, 1024, 64, 28; lam = 100.0
    W = np.linalg.qr(rng.normal(size=(nt, P)) * np.hanning(nt)[:, None])[0].T.astype("f4"); chans = np.tile(np.arange(C), (K, 1)); inv = chans.astype("i4")
    TT = (rng.normal(size=(2, K, C, P)) * 5).astype("f4"); V = np.einsum("uklp,pt->uktl", TT, W); bs = (np.arange(nb) >= nb // 2).astype("i8"); state = lambda t: bs[(t - t0) // BL]
    x = rng.normal(0, 0.3, (T, C)); edge = t0 + nb // 2 * BL
    for t, k in ((edge - 40, 0), (edge - 12, 1), (edge - 3, 2), (edge + 9, 0), (edge + 30, 1)): x[t:t + nt] += V[state(t), k]
    n = T - nt + 1; sb = bs[np.clip((np.arange(n) - t0) // BL, 0, nb - 1)]
    corr = lambda y: np.array([[(y[t:t + nt] * V[sb[t], k]).sum() for t in range(n)] for k in range(K)], "f4")
    WW = np.stack([[np.correlate(W[q], W[p], "full") for q in range(P)] for p in range(P)]).astype("f4")
    G = np.stack([[np.einsum("lp,lq,pqd->d", TT[u, j], TT[u, k], WW) for k in range(K) for j in range(K)] for u in range(2)]).astype("f4")
    B = corr(x); st, cl, am, gn = _pursue(B, (TT ** 2).sum((2, 3)), lam, np.full((K, nb), 20.0, "f4"), np.arange(K + 1) * K, np.tile(np.arange(K), K).astype("i4"), G, bs, TT, chans, inv, WW, nt, t0, t0 + nb * BL, 5, 200)
    assert len(st) >= 5
    for t, k, a in zip(st, cl, am): x[t:t + nt] -= a * V[state(t), k]
    k = slice(t0, t0 + nb * BL); assert np.abs(B - corr(x))[:, k].max() < 0.02


# ---- sampling rate
@pytest.mark.parametrize("fs", [20000, 24000, 30000, 32000])
@pytest.mark.parametrize("lag, joined", [(0.0015, 0), (0.0025, 1), (0.014, 1), (0.017, 0)])
def test_joining_depends_on_time_not_samples(fs, lag, joined):
    s = test_rejoin.sorter(); s.rec.fs = fs; a = np.arange(1, 201) * (fs // 5)
    assert s.rejoin(test_rejoin.result(a, a + round(lag * fs))) == joined


# ---- benchmark
def test_the_benchmark_reports_an_empty_sort(tmp_path):
    geom, _, _ = test_quiet.simulate(tmp_path / "data.bin", 2, []); np.savez(tmp_path / "gt.npz", geom=geom, st=np.array([1000, 2000]), cl=np.array([0, 1]))
    root = os.path.join(os.path.dirname(__file__), ".."); p = subprocess.run([sys.executable, "bench/full.py", str(tmp_path)], cwd=root, capture_output=True, text=True); assert p.returncode == 0, p.stderr
    r = json.load(open(tmp_path / "tide" / "result.json")); assert r["found"] == 0 and r["total"] == 2 and r["n_sorted"] == 0
