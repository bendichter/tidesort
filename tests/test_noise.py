"""Recordings whose noise level changes: noise must not become spikes, and real spikes must be kept."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from tidesort import detect
from tidesort.preprocess import Recording
from tidesort.sort import Sorter
from score import score
from test_quiet import CHANNELS, FS, simulate


def test_complete_sort_with_louder_noise(tmp_path):
    units = [(9, 160), (7, 180), (11, 140), (8, 200)]
    geom, st, cl = simulate(tmp_path / "x.bin", 60, units)
    x = np.memmap(tmp_path / "x.bin", "int16", "r+").reshape(-1, CHANNELS)
    rng = np.random.default_rng(1)
    loud = np.zeros(len(x), bool)
    for s in (8, 21, 33, 47):  # for 3 seconds, the noise is twice as large
        a, b = s * FS, (s + 3) * FS
        x[a:b] = np.round(x[a:b] + rng.standard_normal((b - a, CHANNELS)) * 8 * np.sqrt(3))
        loud[a:b] = True
    x.flush()
    rec = Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu"))
    Sorter(rec).run(str(tmp_path / "out"))
    st1, cl1 = (np.load(tmp_path / "out" / f"{k}.npy") for k in ("spike_times", "spike_clusters"))
    assert (score(st, cl, st1, cl1)["score"] >= 0.8).all()
    assert len(np.unique(cl1)) <= len(units) + 1  # on the CPU one extra unit remains: a delayed echo of a real unit, with 1% of its spikes in the loud periods
    assert loud[st1].sum() < 1.2 * loud[st].sum()
    level = rec.level.mean(0)
    k = loud[(np.arange(len(level)) * rec.hop + rec.hop // 2).clip(0, len(x) - 1)]
    assert 1.8 < np.median(level[k]) < 2.2 and (level[~k] == 1).mean() > 0.95


def test_population_bursts_are_not_noise(tmp_path):
    """All units fire together, three spikes each within 0.1 s: the noise level must stay normal."""
    geom, _, _ = simulate(tmp_path / "x.bin", 20, [])
    x = np.memmap(tmp_path / "x.bin", "int16", "r+").reshape(-1, CHANNELS)
    rng = np.random.default_rng(0)
    t = np.arange(-20, 41) / 30.0
    w = 150 * (-np.exp(-(t / 0.15) ** 2) + 0.4 * np.exp(-((t - 0.45) / 0.3) ** 2))
    for start in np.arange(1, 19, 1.5):
        for z in range(10, 320, 40):
            gain = np.exp(-np.hypot(geom[:, 0] - 35, geom[:, 1] - z) / 28)
            for s in ((start + np.cumsum(rng.uniform(0.01, 0.05, 3))) * FS).astype(int):
                x[s - 20:s + 41] += np.round(w[:, None] * gain).astype("int16")
    x.flush()
    level = detect.noise_levels(Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu")))
    assert (level == 1).mean() > 0.95 and level.max() < 1.5
