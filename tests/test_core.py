import os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
from tidesort import cluster as Cl, motion as Mo, templates as Tp
from tidesort.preprocess import Recording
from score import score, summary
from simulate import np1_geometry


@pytest.fixture(scope="module")
def noise_rec(tmp_path_factory):
    """8 s of spatially and temporally correlated noise."""
    rng = np.random.default_rng(0); g = np1_geometry(32); n = 240000; x = rng.standard_normal((n, 32)).astype("f4"); f = np.fft.rfft(x, axis=0); k = np.arange(len(f)); f *= (1 / np.sqrt(1 + k / 500))[:, None]
    x = np.fft.irfft(f, n, axis=0); C = np.exp(-np.linalg.norm(g[:, None] - g[None], axis=-1) / 60); x = x / x.std() @ np.linalg.cholesky(C).T * 100
    p = tmp_path_factory.mktemp("r") / "x.bin"; x.astype("i2").tofile(p); return Recording(str(p), g, device=torch.device("cpu"), cmr=False)


def test_whitening_gives_unit_uncorrelated_noise(noise_rec):
    x = noise_rec.chunk(1)[3000:-3000].numpy(); C = np.cov(x.T); assert abs(np.diag(C).mean() - 1) < 0.1
    off = C - np.diag(np.diag(C)); assert np.abs(off).max() < 0.15
    ac = [np.mean(x[k:] * x[:-k]) for k in (1, 2, 5, 10)]; assert np.abs(ac).max() < 0.25


def _brute(st0, cl0, st1, cl1, dt=6):
    best = []
    for u in np.unique(cl0):
        a = st0[cl0 == u]; s = -9
        for v in np.unique(cl1):
            b = st1[cl1 == v]; n = (np.abs(a[:, None] - b[None]).min(1) <= dt).sum(); s = max(s, 1 - max(0, 1 - n / len(a)) - max(0, 1 - n / len(b)))
        best.append(s)
    return np.array(best)


def test_score_matches_brute_force():
    rng = np.random.default_rng(1); st0 = np.sort(rng.integers(0, 200000, 2000)); cl0 = rng.integers(0, 8, 2000); k = rng.random(2000) < .8
    st1 = st0[k] + rng.integers(-8, 9, k.sum()); cl1 = np.where(rng.random(k.sum()) < .9, cl0[k], 9); assert np.allclose(score(st0, cl0, st1, cl1)["score"], _brute(st0, cl0, st1, cl1))


def test_score_matches_kilosort_compare_recordings():
    """The complete call of Kilosort's benchmark code, with duplicate, missed and adjacent spikes."""
    p = os.path.expanduser("~/dev/Kilosort/kilosort/bench.py")
    if not os.path.exists(p): pytest.skip("Kilosort checkout not available")
    src = open(p).read(); ns = {"trange": range}; exec("import numpy as np\nfrom numba import njit\n" + src[src.index("@njit\ndef nmatch"):src.index("def load_GT")], ns)
    rng = np.random.default_rng(2); st0 = np.sort(rng.integers(0, 10**5, 3000)); cl0 = rng.integers(0, 5, 3000); k = rng.random(3000) < .8
    st1 = np.r_[st0[k] + rng.integers(-7, 8, k.sum()), st0[:900] + 2]; cl1 = np.r_[cl0[k], cl0[:900]]; o = np.argsort(st1, kind="stable"); st1, cl1 = st1[o], cl1[o]
    f, miss, fpos, best, *_ = ns["compare_recordings"](st0, cl0, np.arange(5), st1, cl1, np.arange(5)); x = score(st0, cl0, st1, cl1)
    assert np.allclose(x["score"], f) and np.allclose(x["fn"], miss) and np.allclose(x["fp"], fpos) and (x["best"] == best).all()


def test_a_duplicate_spike_does_not_replace_a_missed_one():
    z = np.zeros(2, int); r = score(np.array([100, 200]), z, np.array([100, 101]), z); assert r["score"] == [0.] and r["strict"] == [0.]
    r = score(np.array([100, 200]), z, np.array([100, 101, 102]), np.zeros(3, int)); assert r["acc"][0] == 1 / 4  # one match, one miss, two false


def test_strict_score_uses_each_spike_once():
    z = np.zeros(2, int); r = score(np.array([100, 103]), z, np.array([101, 900]), z); assert r["score"] == [1.] and r["strict"] == [0.]
    r = score(np.array([100, 108]), z, np.array([95, 103]), z); assert r["strict"] == [1.]


def test_an_empty_sorting_is_scored():
    z = np.empty(0, int); r = score(np.array([100, 200, 300]), np.array([0, 0, 1]), z, z)
    assert r["score"].tolist() == [0, 0] and r["fn"].tolist() == [1, 1] and r["best"].tolist() == [-1, -1] and r["S"].shape == r["M"].shape == (2, 0)
    assert summary(r, z, z) == dict(found=0, total=2, mean=0.0, found90=0, n_sorted=0, good=0, good_false=0)


def test_perfect_and_disjoint():
    t = np.arange(100, 100000, 500); c = np.arange(len(t)) % 3; assert np.allclose(score(t, c, t, c)["score"], 1); assert (score(t, c, t + 200, c)["score"] <= 0).all()


def test_valley_separates_two_units_but_not_one():
    rng = np.random.default_rng(0)
    for n in (100, 1000, 10000):
        assert Cl.valley(rng.standard_normal(n))[0] < 0.1; assert Cl.valley(np.r_[rng.standard_normal(n), rng.standard_normal(n) + 6])[0] > 0.6


def test_leiden_recovers_separate_groups_and_is_repeatable():
    rng = np.random.default_rng(4); y = np.repeat(np.arange(4), 300); X = (rng.standard_normal((1200, 6)) + 12 * np.eye(6)[y]).astype("f4"); nn = Cl.neighbors(X, device="cpu")
    assert nn.shape == (1200, 15) and (y[nn] == y[:, None]).all() and (nn != np.arange(1200)[:, None]).all()
    lab = Cl.leiden_labels(nn, seed=3); assert np.array_equal(lab, Cl.leiden_labels(nn, seed=3))
    assert len(lab) == 1200 and all(len(np.unique(y[lab == k])) == 1 for k in np.unique(lab))  # groups may be divided at this resolution, never mixed


def test_refractory_ratio():
    rng = np.random.default_rng(0); t = np.cumsum(90 + rng.exponential(1500, 40000)).astype("i8"); a, b = t[::2], t[1::2]; assert Cl.refractory(a, b)[0] < 0.1
    c = np.sort(rng.integers(0, t[-1], 20000)); q, x = Cl.refractory(a, c); assert 0.8 < q < 1.2 and x > 50


def test_split_unit_only_when_structure_exceeds_noise():
    rng = np.random.default_rng(0); E = rng.standard_normal((4000, 64)); assert Cl.split_unit(E, None, np.random.default_rng(0)) is None
    E[:1000, 3] += 7; lab = Cl.split_unit(E, None, np.random.default_rng(0)); assert lab is not None and (np.bincount(lab) >= 900).sum() == 2


def test_template_fit_recovers_translating_field():
    g = np1_geometry(48); ch = Tp.neighbors(g, 24)[[20]]; bins = np.arange(-20, 21, 2.0); grid = np.arange(-20, 21, 1.0); f = lambda d: 8 * np.exp(-((g[ch[0], 0] - 35) ** 2 + (g[ch[0], 1] + d - g[20, 1]) ** 2) / (2 * 25 ** 2))
    rng = np.random.default_rng(0); d = rng.uniform(-12, 12, 3000); F = np.stack([f(x) for x in d])[:, :, None] + rng.standard_normal((3000, 24, 1)); db = np.round((d + 20) / 2).astype(int)
    S, N = Tp.bin_stats(F.astype("f4"), np.zeros(3000, int), db, 1, len(bins)); T = Tp.fit(S, N, ch, g, bins, grid)[0]; k = np.abs(grid) <= 12
    assert np.sqrt(np.mean((T[k, :, 0] - np.stack([f(x) for x in grid[k]])) ** 2)) < 0.25


def test_motion_interpolates_in_depth():
    m = Mo.Motion(np.array([[0, 10], [5, 15]]), [100, 200], 1000); assert np.allclose(m.at([0, 1500], [150, 200]), [5, 15]); assert np.allclose(m.at([10**6], [0]), [5])


def _pursue_pair(gap):
    from tidesort.match import _pursue
    nt, T = 21, 2048; w = np.hanning(nt); s = np.stack([3 * w, 9 * w * np.linspace(-1, 1, nt)]).astype("f4"); N = (s ** 2).sum(1)[None]; assert N.min() > 20  # both well above threshold
    true = [(500, 0), (500 + gap, 1), (1200, 0)]; x = np.zeros(T, "f4")
    for t, k in true: x[t:t + nt] += s[k]
    B = np.stack([np.correlate(x, u, "valid") for u in s]).astype("f4")
    G = np.stack([np.correlate(s[k], s[j], "full") for k in range(2) for j in range(2)]).astype("f4")  # correlation of j with a spike of k, by lag
    st, cl, am, _ = _pursue(B, N, 100.0, np.full((2, 58), 6.0, "f4"), np.array([0, 2, 4]), np.array([0, 1, 0, 1], "i4"), G[None], np.zeros(58, int), np.zeros((1, 2, 1, 1), "f4"), np.zeros((2, 1), int), np.zeros((2, 1), "i4"), np.zeros((1, 1, 2 * nt - 1), "f4"), nt, 64, 64 + 32 * 58, 5, 100)
    return sorted(zip(st.tolist(), cl.tolist())), true, am


def test_pursuit_resolves_overlaps():
    for gap in (10, 14, 18):
        got, true, am = _pursue_pair(gap); assert got == true and np.allclose(am, 1, atol=.1)


def test_pursuit_near_coincident_overlap():
    got, true, am = _pursue_pair(7); assert got == true and np.allclose(am, 1, atol=.1)


def test_matching_is_stable_when_units_span_the_probe(tmp_path):
    """Units wider than the probe interact with every other unit; residual energy must fall and amplitudes stay near 1."""
    from tidesort.match import Matcher
    rng = np.random.default_rng(0); g = np1_geometry(64) * [1, 2]; n = 65536 * 2; x = rng.normal(0, 20, (n, 64)); (x.astype("i2")).tofile(tmp_path / "x.bin"); rec = Recording(tmp_path / "x.bin", g, device=torch.device("cpu"))
    P = 4; q, _ = np.linalg.qr(rng.normal(size=(61, P)) * np.hanning(61)[:, None]); W = q.T.astype("f4"); K = 30; ch = Tp.neighbors(g); pk = rng.choice(64, K); c = g[pk, 1]
    TT = np.zeros((K, 1, 32, P), "f4")
    for k in range(K): TT[k, 0] = 25 * np.exp(-np.abs(g[ch[pk[k]], 1] - c[k]) / 150)[:, None] * rng.normal(size=P)
    grid = np.array([0., 1.]); m = Matcher(rec, W, np.repeat(TT, 2, 1), ch[pk], grid, lambda i, z, f: np.zeros(len(z)), c); X = rec.chunk
    t = np.sort(rng.choice(np.arange(3000, 60000, 25), 1500, False)); u = rng.integers(0, K, len(t)); V = np.einsum("klp,pt->ktl", TT[:, 0], W)

    def chunk(i, raw=None):
        y = X(i, raw).numpy().copy()
        for a, k in zip(t, u): y[a:a + 61, ch[pk[k]]] += V[k]
        return torch.from_numpy(y)
    rec.chunk = chunk; r = m.run([0]); assert np.isfinite(r["am"]).all() and r["am"].max() < 2 and len(r["st"]) < 1.2 * len(t)


def test_spilled_features(tmp_path):
    from tidesort.match import Spilled
    x = np.random.default_rng(0).normal(size=(50, 4, 3)).astype("f2"); x.tofile(tmp_path / "f"); s = Spilled(str(tmp_path / "f"), x.shape, "f2"); j = np.array([7, 3, 40]); k = np.arange(50) % 3 != 0
    assert np.array_equal(s[j], x[j]) and s.shape == x.shape
    i = np.array([9, 0, 30]); assert np.array_equal(s.view(i)[np.arange(3)], x[i])
    v = s[k]; y = x[k]; assert len(v) == k.sum() and np.array_equal(v[np.array([5, 1])], y[[5, 1]])
    import pickle; old = pickle.dumps(s); open(tmp_path / "f", "ab").write(b"abc")  # a saved state, then an interrupted append
    v[np.array([2, 9])] = 1.0; assert np.array_equal(pickle.loads(old)[np.arange(50)], x); y[[2, 9]] = 1.0; assert np.array_equal(v[np.arange(len(v))], y)


@pytest.mark.parametrize("shift", [0, 1, 4])
def test_spike_times_do_not_depend_on_the_peak_of_the_first_component(tmp_path, shift):
    """Matching reports the time of sample PRE of the spike window, also when the first component peaks elsewhere."""
    from tidesort.detect import NT, PRE
    from tidesort.preprocess import Recording
    from tidesort.sort import GRID, Sorter
    fs, n = 30000, 120000
    geom = np.stack([np.zeros(8), np.arange(8) * 20.0], 1)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, 8)) * 30
    t = np.arange(NT) - PRE - shift
    w = -np.exp(-(t / 5.0) ** 2)
    times = np.arange(3000, n - 3000, 2500)
    for s in times:
        x[s - PRE:s - PRE + NT, 4] += 900 * w
    np.round(x).astype("int16").tofile(tmp_path / "x.bin")
    rec = Recording(str(tmp_path / "x.bin"), geom, device=torch.device("cpu"), temporal_whiten=False)
    y = np.concatenate([rec.chunk(i).numpy()[rec.PAD:-rec.PAD] for i in range(rec.n_chunks)])
    m = np.mean([y[s - PRE:s - PRE + NT] for s in times], 0)  # whitened mean waveform (NT, C)
    u, s_, v = np.linalg.svd(m.T, full_matrices=False)
    W = v[:3].astype("f4")
    assert abs(np.argmax(np.abs(W[0])) - PRE - shift) <= 1
    sorter = Sorter(rec, log=lambda *a: None)
    sorter.W, sorter.pk, sorter.depth = W, np.array([4]), np.array([80.0], "f4")
    sorter.motion = type("Still", (), {"at": staticmethod(lambda t, z: np.zeros(len(z)))})()
    sorter.TT = np.repeat((m[:, sorter.chans[4]].T @ W.T)[None, None], len(GRID), 1).astype("f4")
    got = np.sort(sorter.match(features=False)["st"])
    assert len(got) == len(times) and np.abs(got - times).max() <= 1 and abs(np.median(got - times)) < 1
