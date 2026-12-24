"""Kilosort4 baseline: run_ks4.py <data.bin> <geom npz with geom> <out> <device> [nblocks]"""
import sys, time, json, os, numpy as np, torch
from kilosort import run_kilosort
import kilosort.clustering_qr as cq
class Flat:  # exact kNN in torch (faiss clashes with torch's OpenMP on macOS)
    def __init__(self, dim): pass
    def add(self, X): self.X = torch.from_numpy(X)
    def search(self, Q, k):
        Q = torch.from_numpy(Q); x2 = (self.X ** 2).sum(1); out = []
        for i in range(0, len(Q), 4096): out.append((x2[None] - 2 * Q[i:i + 4096] @ self.X.T).topk(k, largest=False).indices)
        return None, torch.cat(out).numpy()
class F: IndexFlatL2 = Flat
cq.faiss = F
binf, gt, out, dev = sys.argv[1:5]
if dev == "mps":  # the installed Kilosort only queries CUDA for memory; answer for the Apple GPU instead
    from types import SimpleNamespace
    torch.cuda.get_device_properties = lambda d=None: SimpleNamespace(name='Apple GPU', total_memory=int(torch.mps.recommended_max_memory()))
    torch.cuda.memory_reserved = lambda d=None: torch.mps.driver_allocated_memory()
    torch.cuda.memory_allocated = lambda d=None: torch.mps.current_allocated_memory()
    torch.cuda.empty_cache = torch.mps.empty_cache
    _dbl = torch.Tensor.double  # no float64 on this GPU; spike times are promoted on the CPU
    torch.Tensor.double = lambda x: _dbl(x.cpu())
    _to = torch.Tensor.to
    def to(x, *a, **k):
        t = str(a[0] if a else k.get("device", ""))
        return _to(_to(x, torch.float32) if t.startswith("mps") and x.dtype == torch.float64 else x, *a, **k)
    torch.Tensor.to = to
    for _n in ("from_numpy", "zeros", "ones", "arange", "linspace", "tensor", "as_tensor"):
        def _mk(f):
            def g(*a, **k):
                if str(k.get("device", "")).startswith("mps"):
                    if k.get("dtype") == torch.float64: k["dtype"] = torch.float32
                    a = tuple(x.astype("float32") if isinstance(x, np.ndarray) and x.dtype == np.float64 else x for x in a)
                return f(*a, **k)
            return g
        if _n != "from_numpy": setattr(torch, _n, _mk(getattr(torch, _n))); nb = int(sys.argv[5]) if len(sys.argv) > 5 else 5
g = np.load(gt)["geom"]; n = len(g); nchan = 385 if n == 384 else n
probe = dict(chanMap=np.arange(n), xc=g[:, 0].astype("f4"), yc=g[:, 1].astype("f4"), kcoords=np.zeros(n), n_chan=nchan)
t = time.time()
run_kilosort(dict(n_chan_bin=nchan, fs=30000, nblocks=nb), probe=probe, filename=binf, results_dir=out, device=torch.device(dev), save_extra_vars=False)
json.dump(dict(seconds=time.time() - t, device=dev), open(os.path.join(out, "time.json"), "w")); print("time", time.time() - t)
