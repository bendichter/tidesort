"""Unpack one published simulation: parallel mtscomp decompression, probe geometry from the .meta, ground truth without pickle.
prepare_ks4sim.py <dir with sim.imec0.*> [n_good]"""
import json, os, sys, zlib, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
d = sys.argv[1]; ng = int(sys.argv[2]) if len(sys.argv) > 2 else 600; h = json.load(open(d + "/sim.imec0.ap.ch")); b = d + "/data.bin"
nc = h["n_channels"]; bounds, off = h["chunk_bounds"], h["chunk_offsets"]; n = bounds[-1]; size = n * nc * 2
if not (os.path.exists(b) and os.path.getsize(b) == size and os.path.exists(d + "/unpacked.ok")):
    out = np.memmap(b, "i2", "w+", shape=(n, nc)); f = os.open(d + "/sim.imec0.ap.cbin", os.O_RDONLY); order = h.get("chunk_order", "F"); td, sd = h.get("do_time_diff", True), h.get("do_spatial_diff", False)
    def one(i):
        a = np.frombuffer(zlib.decompress(os.pread(f, off[i + 1] - off[i], off[i])), "i2").reshape((-1, nc), order=order)
        if sd: a = np.cumsum(a, axis=1, dtype="i2")
        if td: a = np.cumsum(a, axis=0, dtype="i2")
        assert len(a) == bounds[i + 1] - bounds[i]; out[bounds[i]:bounds[i + 1]] = a
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, range(len(bounds) - 1)))
    out.flush(); open(d + "/unpacked.ok", "w").close()
if not os.path.exists(d + "/sha1.ok"):  # the archive records the hash of the original binary
    import hashlib; a = hashlib.sha1(); f = open(b, "rb"); [a.update(x) for x in iter(lambda: f.read(1 << 25), b"")]; assert a.hexdigest() == h["sha1_uncompressed"], "decompressed data does not match its recorded sha1"
    open(d + "/sha1.ok", "w").close(); print("sha1 verified")
i = np.arange(384)  # Neuropixels 1 staggered layout (mirror image of the .meta convention, so equivalent); aligned columns for the NP2-like file
geom = np.c_[np.where(i % 2 == 0, 43.0, 11.0) if "NP2" in os.path.abspath(d) else np.array([43.0, 11.0, 59.0, 27.0])[i % 4], (i // 2) * 20.0]
z = np.load(d + "/sim.imec0.ap_params.npz"); st, cl = z["st"].astype("i8"), z["cl"].astype("i8"); k = cl < ng
np.savez(d + "/gt.npz", st=st[k], cl=cl[k], geom=geom[:384]); print(d, "samples", n, "minutes", round(n / 1.8e6, 2), "spikes", k.sum(), "units", len(np.unique(cl[k])), "of", len(np.unique(cl)), "geom", geom[:5].tolist(), geom.shape)
