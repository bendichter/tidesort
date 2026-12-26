"""Units that hold different spikes of the same bursts are joined at the end. Separate neurons are not."""
import os, sys, types
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(__file__))
from tidesort.sort import GRID, Sorter

FS = 30000


def sorter(second_place=0.0):
    """Two units with similar templates, without a recording. second_place moves the second one along the probe."""
    geom = np.stack([np.array([43.0, 11.0, 59.0, 27.0])[np.arange(16) % 4], (np.arange(16) // 2) * 20.0], 1)
    t = np.arange(61) - 25.0
    W = np.linalg.qr(np.stack([np.exp(-(t / w) ** 2) for w in (3, 5, 9, 15)], 1))[0].T.astype("f4")
    s = Sorter.__new__(Sorter)
    s.rec, s.W, s.min_spikes, s._log = types.SimpleNamespace(geom=geom, nc=16), W, 40, lambda *a: None
    s.t0, s.chans = 0.0, np.tile(np.arange(16), (16, 1))
    T = [np.exp(-np.hypot(geom[:, 0] - 30, geom[:, 1] - z) / 25)[:, None] * a * (np.exp(-(t / w) ** 2) @ W.T) for a, w, z in ((40, 5, 70), (28, 7, 70 + second_place))]
    s.TT = np.repeat(np.stack(T)[:, None], len(GRID), 1).astype("f4")
    s.pk = np.array([np.linalg.norm(x, axis=1).argmax() for x in T])
    s.depth, s.n = geom[s.pk, 1].astype("f4"), None
    return s


def result(a, b):
    st, cl = np.r_[a, b].astype("i8"), np.repeat([0, 1], [len(a), len(b)]).astype("i4")
    o = np.argsort(st, kind="stable")
    return dict(st=st[o], cl=cl[o])


def trains(seconds=300, driven=0.0, own=0.0):
    rng = np.random.default_rng(0)
    a = np.cumsum(0.02 + rng.exponential(0.2, 3000)); a = (a[a < seconds] * FS).astype(int) + 100
    b = a[rng.random(len(a)) < driven]; b = b + rng.integers(75, 200, len(b))
    c = np.cumsum(0.003 + rng.exponential(1 / own, int(2 * seconds * own))) if own else np.zeros(0)
    return a, np.unique(np.r_[b, (c[c < seconds] * FS).astype(int)])


def test_parts_of_bursts_are_joined():
    s, (a, b) = sorter(), trains(driven=0.6)
    r = result(a, b)
    assert s.bursts(r) == 1 and len(s.TT) == 1 and (r["cl"] == 0).all() and s.n[0] == len(a) + len(b)


@pytest.mark.parametrize("driven, own", [(0.0, 5.0), (0.3, 5.0), (0.6, 5.0)])
def test_a_driven_neighbor_stays_separate(driven, own):
    s, (a, b) = sorter(), trains(driven=driven, own=own)
    r = result(a, b)
    assert s.bursts(r) == 0 and len(s.TT) == 2 and np.bincount(r["cl"]).tolist() == [len(a), len(b)]


def test_a_follower_at_another_place_stays_separate():
    s, (a, b) = sorter(second_place=50.0), trains(driven=0.6)
    assert s.bursts(result(a, b)) == 0
