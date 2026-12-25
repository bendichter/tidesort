"""compare_leiden.py <cache prefix> [windows]: Leiden packages on graphs of real spikes (tuning recording): modularity, clusters, time and agreement with leidenalg"""
import sys, time
import numpy as np, torch
from sklearn.metrics import adjusted_rand_score as ari
from tidesort import cluster as Cl
def edges(nn):
    n, k = nn.shape; s = np.repeat(np.arange(n), k); t = nn.ravel(); a, b = np.minimum(s, t), np.maximum(s, t); key, c = np.unique(a.astype("i8") * n + b, return_counts=True); return key // n, key % n, c.astype(float)
def quality(a, b, w, lab, res): m = w.sum(); d = np.bincount(lab, np.bincount(np.r_[a, b], np.r_[w, w], len(lab))); return w[lab[a] == lab[b]].sum() / m - res * ((d / (2 * m)) ** 2).sum()
def la(nn, res=2.0, seed=0):  # GPL package, used up to version 1 of tidesort
    import igraph as ig, leidenalg as l; a, b, w = edges(nn); g = ig.Graph(n=len(nn), edges=np.c_[a, b]); return np.array(l.find_partition(g, l.RBConfigurationVertexPartition, weights=w.tolist(), resolution_parameter=res, seed=seed, n_iterations=2).membership)
def sk(nn, res=2.0, seed=0):
    from sknetwork.clustering import Leiden; from scipy.sparse import coo_matrix; a, b, w = edges(nn); n = len(nn); A = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr(); return Leiden(resolution=res, modularity="newman", shuffle_nodes=True, random_state=seed).fit_predict(A)
if __name__ == "__main__":
    z = np.load(sys.argv[1] + ".npz"); F = np.load(sys.argv[1] + "_F.npy", mmap_mode="r"); y = z["pos"][:, 1]; rng = np.random.default_rng(0); W = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    M = {"leidenalg": lambda g, s: la(g, seed=s), "graspologic": lambda g, s: Cl.leiden_labels(g, seed=s), "scikit-network": lambda g, s: sk(g, seed=s)}; R = {k: [] for k in M}
    for c in np.linspace(np.percentile(y, 5), np.percentile(y, 95), W):
        ch = np.bincount(z["ch"][np.abs(y - c) < 20]).argmax(); i = np.flatnonzero(z["ch"] == ch); i = np.sort(rng.choice(i, min(len(i), 15000), False)); X = F[i][:, :24].reshape(len(i), -1).astype("f4"); X -= X.mean(0); V = np.linalg.eigh(X.T @ X)[1]; X = X @ V[:, ::-1][:, :80]
        nn = Cl.neighbors(X, device="cpu"); a, b, w = edges(nn); ref = [la(nn, seed=s) for s in (0, 1)]; mref = [Cl.merge_unimodal(X, r, rng=np.random.default_rng(0), local=2) for r in ref]
        for k, f in M.items():
            s = 2 if k == "leidenalg" else 0; t = time.time(); l = f(nn, s); t = time.time() - t; l = np.unique(l, return_inverse=True)[1]; m = Cl.merge_unimodal(X, l, rng=np.random.default_rng(0), local=2)
            R[k].append((quality(a, b, w, l, 2.0), l.max() + 1, t, np.mean([ari(l, r) for r in ref]), m.max() + 1, np.mean([ari(m, r) for r in mref])))
    print("package          modularity  clusters  seconds  ARI   after merge: clusters  ARI")
    for k, r in R.items(): print(k.ljust(16), "%.4f     %6.1f   %6.2f  %.3f               %5.1f  %.3f" % tuple(np.mean(r, 0)))
    print("modularity per window"); [print(k.ljust(16), *["%.4f" % x[0] for x in r]) for k, r in R.items()]
