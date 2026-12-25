"""Recordings with large artifacts: they must not become units, distort real units or use up the memory."""
import json, os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from tidesort import cluster, detect, templates
from tidesort.preprocess import Recording, artifacts
from tidesort.sort import Sorter
from score import score
from test_quiet import CHANNELS, FS, simulate


def test_complete_sort_with_movement(tmp_path):
    units = [(9, 160), (7, 180), (11, 140), (8, 200)]
    geom, st, cl = simulate(tmp_path / "x.bin", 60, units)
    x = np.memmap(tmp_path / "x.bin", "int16", "r+").reshape(-1, CHANNELS)
    rng = np.random.default_rng(1)
    bad = np.zeros(len(x), bool)
    for s in rng.integers(1000, len(x) - 9000, 15):  # bursts of large activity on all channels
        m = rng.integers(1500, 8000)
        y = rng.standard_normal((m, 3)) @ rng.normal(0, 1, (3, CHANNELS)) * np.hanning(m)[:, None] * rng.uniform(300, 6000)
        x[s:s + m] = np.clip(x[s:s + m] + y, -32768, 32767)
        bad[max(0, s - 60):s + m + 60] = True
    x.flush()
    rec = Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu"))
    sorter = Sorter(rec)
    sorter.run(str(tmp_path / "out"))
    st1, cl1 = (np.load(tmp_path / "out" / f"{k}.npy") for k in ("spike_times", "spike_clusters"))
    k, k1 = ~bad[st], ~bad[st1]
    assert (score(st[k], cl[k], st1[k1], cl1[k1])["score"] >= 0.8).all()
    assert len(np.unique(cl1)) == len(units)
    share = json.load(open(tmp_path / "out" / "time.json"))["artifact_fraction"]
    assert 0.5 * bad.mean() < share < 1.5 * bad.mean()
    assert np.sqrt((sorter.TT ** 2).sum((2, 3))).max() < 200


def test_spikes_are_not_artifacts():
    """A unit of 50 noise s.d. that fires every 3 ms, and an artifact some time later."""
    x = np.random.default_rng(0).standard_normal((30000, 8)).astype("f4")
    t = np.arange(-20, 41) / 30.0
    w = 50 * (-np.exp(-(t / 0.2) ** 2) + 0.5 * np.exp(-((t - 0.5) / 0.3) ** 2))
    for s in range(1000, 12000, 90):
        x[s - 20:s + 41, 3] += w
    near = np.ones((8, 8), bool)
    assert artifacts(torch.from_numpy(x), near, FS) is None
    x[15000:15600] += 300
    m = artifacts(torch.from_numpy(x), near, FS).numpy()
    assert m[15000:15600].all() and m.mean() < 0.05


def test_values_stay_finite():
    assert np.isfinite(detect.half(np.array([1e9, -1e9, 3.0], "f4"))).all()


@pytest.mark.parametrize("rare", [1, 3])
def test_rare_contaminated_spikes_do_not_distort_a_template(rare):
    i = np.arange(16)
    geom = np.stack([(i % 2) * 32.0, (i // 2) * 20.0], 1).astype("f4")
    bins, grid = np.arange(-40, 41, 2.0), np.arange(-40, 40.5, 1.0)
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (16, 8)) * 30 / np.sqrt(128)
    S, N = np.zeros((1, len(bins), 16, 8), "f4"), np.zeros((1, len(bins)), "f4")
    N[0, 20], S[0, 20] = 400, 400 * w
    N[0, 30], S[0, 30] = rare, rare * rng.normal(0, 100, (16, 8))
    T = templates.fit(S, N, np.arange(16)[None], geom, bins, grid)
    assert np.sqrt((T ** 2).sum((2, 3))).max() < 4.5 * np.linalg.norm(w)


def test_merging_many_clusters_needs_little_memory():
    import tracemalloc
    n = 1500
    X = np.random.default_rng(0).normal(0, 100, (n, 80)).astype("f4")
    tracemalloc.start()
    cluster.merge_unimodal(X, np.arange(n), n_try=1, thr=-1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.3 * n * n * 80 * 8
