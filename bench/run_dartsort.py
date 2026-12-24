"""DARTsort baseline: run_dartsort.py <data.bin> <gt npz with geom> <out> [device] [preprocessing]"""
import json, os, sys, time
import numpy as np
if __name__ == "__main__":
    import dartsort, probeinterface as pi, spikeinterface.core as sc
    binf, gt, out = sys.argv[1:4]; dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"; pre = sys.argv[5] if len(sys.argv) > 5 else "ibllikecmr"
    g = np.load(gt)["geom"]; n = len(g); nchan = 385 if n == 384 else n
    rec = sc.BinaryRecordingExtractor([binf], sampling_frequency=30000, num_channels=nchan, dtype="int16")  # no gains: otherwise its bad-channel detector removes good channels of simulated recordings
    if dev == "mps":  # the Apple GPU has no float64: compute those tensors in float32 (accumulators only)
        import torch
        from torch.overrides import TorchFunctionMode, resolve_name
        _dbl = torch.Tensor.double; F64, C128 = torch.float64, torch.complex128
        def on(x): return isinstance(x, torch.Tensor) and x.device.type == "mps"
        class NoDouble(TorchFunctionMode):
            def __torch_function__(self, f, types, a=(), k=None):
                k = dict(k or {}); nm = getattr(f, "__name__", "")
                if any(on(x) for x in a) and (nm.startswith(("linalg_", "cholesky", "svd", "pca_lowrank")) or nm in ("lstsq", "pinverse", "qr", "logdet", "slogdet", "inverse")):  # decompositions: on the CPU in double precision
                    if not all(torch.isfinite(x).all() for x in a if on(x) and x.is_floating_point()): print("non-finite input to", nm, [tuple(x.shape) for x in a if on(x)], flush=True)
                    up = lambda x: x.cpu().to(F64) if on(x) and x.is_floating_point() else x.cpu() if on(x) else x
                    down = lambda x: x.to(torch.float32 if x.is_floating_point() else x.dtype).to("mps") if isinstance(x, torch.Tensor) else x
                    r = f(*[up(x) for x in a], **{q: up(x) for q, x in k.items() if q != "driver"}); return (type(r)([down(x) for x in r]) if type(r) is not tuple else tuple(down(x) for x in r)) if isinstance(r, tuple) else down(r)
                m = any(on(x) for x in a) or any(on(x) for x in k.values()) or any("mps" in str(x) for x in list(a) + list(k.values()) if isinstance(x, (str, torch.device)))
                if m:
                    if k.get("non_blocking"): k["non_blocking"] = False  # asynchronous copies to this GPU can read freed memory
                    if f is torch.Tensor.double: return a[0].float()
                    a = tuple(x.astype(np.float32) if isinstance(x, np.ndarray) and x.dtype == np.float64 else x.float() if isinstance(x, torch.Tensor) and x.dtype == F64 else torch.float32 if x is F64 else torch.complex64 if x is C128 else x for x in a)
                    k = {q: (torch.float32 if x is F64 else torch.complex64 if x is C128 else x.float() if isinstance(x, torch.Tensor) and x.dtype == F64 and q != "out" else x) for q, x in k.items()}
                return f(*a, **k)
        NoDouble().__enter__()
        import threading; _run = threading.Thread.run  # function modes are per thread
        def run(self):
            with NoDouble(): _run(self)
        threading.Thread.run = run
    if nchan != n: rec = rec.select_channels(rec.channel_ids[:n])
    p = pi.Probe(ndim=2); p.set_contacts(positions=g, shapes="square", shape_params={"width": 12}); p.set_device_channel_indices(np.arange(n)); r2 = rec.set_probe(p); rec = rec if r2 is None else r2
    if os.environ.get("DARTSORT_DENOISER_ONLY"):  # stop once the denoiser is trained and saved
        from dartsort.peel.peel_base import BasePeeler
        def stop(self, *a, **k): print("denoiser trained", time.time() - t, flush=True); os._exit(3)
        BasePeeler.fit_featurization_pipeline = stop
    cfg = dartsort.DARTsortUserConfig(preprocessing=pre, device=dev); t = time.time(); r = dartsort.dartsort(rec, out, cfg=cfg); s = r["sorting"]
    k = s.labels >= 0; np.save(out + "/spike_times.npy", np.asarray(s.times_samples)[k]); np.save(out + "/spike_clusters.npy", np.asarray(s.labels)[k]); json.dump(dict(seconds=time.time() - t, device=dev), open(out + "/time.json", "w")); print("time", time.time() - t)
