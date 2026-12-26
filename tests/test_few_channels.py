"""Probes with fewer than 8 channels: the parts of a neuron must still be compared and merged."""
import numpy as np
import pytest
from tidesort.sort import _pair_job


@pytest.mark.parametrize("channels", [4, 6, 8, 16])
def test_equal_units_are_candidates_for_merging(channels):
    P, G = 4, 5
    rng = np.random.default_rng(0)
    T = np.repeat(rng.normal(0, 3, (1, 1, channels, P)), G, 1).astype("f4")
    TG = np.concatenate([T, T * 0.98])
    nrg = np.sqrt((TG ** 2).sum((2, 3)))
    res = _pair_job(range(2), TG, np.tile(np.arange(channels), (2, 1)), np.zeros(2), nrg, np.full((2, G), 1 / G), np.array([100, 100]), {0: np.eye(P, dtype="f4")}, 8.0, channels)
    pairs = [(k, j, bool(close)) for _, x in res for _, k, j, _, _, close, _ in x]
    assert pairs == [(0, 1, True)]
