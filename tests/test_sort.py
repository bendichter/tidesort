"""A complete sort of a small simulated recording with known units and a moving probe."""
import json, os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from tidesort.preprocess import Recording
from tidesort.sort import Sorter
from score import score

FS, SECONDS, CHANNELS, UNITS = 30000, 60, 32, 10


def simulate(path, seed=0, drift=10.0):
    """Writes an int16 file. Returns the channel positions and the true spike times and units."""
    rng = np.random.default_rng(seed)
    i = np.arange(CHANNELS)
    geom = np.stack([np.array([43.0, 11.0, 59.0, 27.0])[i % 4], (i // 2) * 20.0], 1)
    n = FS * SECONDS
    x = rng.standard_normal((n, CHANNELS)).astype("f4") * 8  # noise in units of the file
    t = np.arange(-20, 41) / 30.0  # ms
    times, labels = [], []
    for u in range(UNITS):
        gaps = 0.003 + rng.exponential(1 / rng.uniform(6, 14), SECONDS * 20)
        st = (np.cumsum(gaps) * FS).astype(int)
        st = st[(st > 100) & (st < n - 100)]
        x0, z0 = rng.uniform(5, 60), 20 + u * (geom[:, 1].max() - 40) / (UNITS - 1)
        width, late = rng.uniform(0.1, 0.25), rng.uniform(0.2, 0.6)
        wave = -np.exp(-(t / width) ** 2) + late * np.exp(-((t - 0.45) / 0.3) ** 2)
        amp, reach = rng.uniform(110, 200), rng.uniform(18, 30)
        z = z0 + drift * np.sin(2 * np.pi * st / n)  # the whole probe moves slowly
        d2 = (geom[None, :, 0] - x0) ** 2 + (geom[None, :, 1] - z[:, None]) ** 2
        gain = amp * np.exp(-np.sqrt(d2 + 100) / reach) * np.exp(10 / reach)
        for k, s in enumerate(st):
            x[s - 20:s + 41] += wave[:, None] * gain[k]
        times.append(st)
        labels.append(np.full(len(st), u))
    np.clip(np.round(x), -32000, 32000).astype("int16").tofile(path)
    st, cl = np.concatenate(times), np.concatenate(labels)
    order = np.argsort(st, kind="stable")
    return geom, st[order], cl[order]


def test_complete_sort(tmp_path):
    geom, st, cl = simulate(tmp_path / "x.bin")
    rec = Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu"))
    out = tmp_path / "out"
    Sorter(rec).run(str(out))
    st1, cl1, amp, sc = (np.load(out / f"{k}.npy") for k in ("spike_times", "spike_clusters", "amplitudes", "scores"))
    assert len(st1) == len(cl1) == len(amp) == len(sc)
    assert (np.diff(st1) >= 0).all() and st1.min() >= 0 and st1.max() < rec.n
    s = score(st, cl, st1, cl1)["score"]
    print("scores", np.round(np.sort(s), 3), "units", len(np.unique(cl1)))
    assert (s >= 0.8).sum() >= UNITS - 1
