"""Recordings with few or no spikes: the sort must finish, find the real units and not invent any."""
import os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from tidesort.preprocess import Recording
from tidesort.sort import Sorter
from score import score

FS, CHANNELS = 30000, 32


def simulate(path, seconds, units, seed=0):
    """Noise with one unit per (spikes per second, amplitude). Returns the channel positions and the true spike times and units."""
    rng = np.random.default_rng(seed)
    i = np.arange(CHANNELS)
    geom = np.stack([np.array([43.0, 11.0, 59.0, 27.0])[i % 4], (i // 2) * 20.0], 1)
    n = FS * seconds
    x = rng.standard_normal((n, CHANNELS)).astype("f4") * 8
    t = np.arange(-20, 41) / 30.0  # ms
    times, labels = [np.zeros(0, int)], [np.zeros(0, int)]
    for u, (rate, amp) in enumerate(units):
        st = (np.cumsum(0.003 + rng.exponential(1 / rate, int(seconds * rate * 3) + 20)) * FS).astype(int)
        st = st[(st > 100) & (st < n - 100)]
        z = (u + 0.7) * np.ptp(geom[:, 1]) / (len(units) + 0.4)
        gain = amp * np.exp(-np.hypot(geom[:, 0] - 35, geom[:, 1] - z) / 28)
        wave = -np.exp(-(t / (0.12 + 0.05 * u)) ** 2) + 0.4 * np.exp(-((t - 0.45) / 0.3) ** 2)
        for s in st:
            x[s - 20:s + 41] += wave[:, None] * gain
        times.append(st)
        labels.append(np.full(len(st), u))
    np.round(x).astype("int16").tofile(path)
    st, cl = np.concatenate(times), np.concatenate(labels)
    order = np.argsort(st, kind="stable")
    return geom, st[order], cl[order]


def run(tmp_path, geom):
    rec = Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu"))
    sorter = Sorter(rec)
    sorter.run(str(tmp_path / "out"))
    assert sorter.quiet
    x = [np.load(tmp_path / "out" / f"{k}.npy") for k in ("spike_times", "spike_clusters", "amplitudes", "scores")]
    assert len({len(v) for v in x}) == 1
    assert np.issubdtype(x[0].dtype, np.integer) and np.issubdtype(x[1].dtype, np.integer)
    return x[0], x[1]


@pytest.mark.parametrize("seconds,units", [(60, [(1.5, 160)]), (90, [(1.5, 160), (1.0, 200)])])
def test_few_spikes(tmp_path, seconds, units):
    geom, st, cl = simulate(tmp_path / "x.bin", seconds, units)
    st1, cl1 = run(tmp_path, geom)
    assert (score(st, cl, st1, cl1)["score"] >= 0.8).all()
    assert len(np.unique(cl1)) == len(units)


@pytest.mark.parametrize("seconds", [2, 60])
def test_no_spikes(tmp_path, seconds):
    geom, _, _ = simulate(tmp_path / "x.bin", seconds, [])
    st1, cl1 = run(tmp_path, geom)
    assert len(st1) == len(cl1) == 0
