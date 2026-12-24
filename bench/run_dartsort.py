"""DARTsort baseline: run_dartsort.py <data.bin> <gt npz with geom> <out> [device] [preprocessing]"""
import json, os, sys, time
import numpy as np
if __name__ == "__main__":
    import dartsort, probeinterface as pi, spikeinterface.core as sc
    binf, gt, out = sys.argv[1:4]; dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"; pre = sys.argv[5] if len(sys.argv) > 5 else "ibllikecmr"
    g = np.load(gt)["geom"]; n = len(g); nchan = 385 if n == 384 else n
    rec = sc.BinaryRecordingExtractor([binf], sampling_frequency=30000, num_channels=nchan, dtype="int16", gain_to_uV=1.0, offset_to_uV=0.0)
    if nchan != n: rec = rec.select_channels(rec.channel_ids[:n])
    p = pi.Probe(ndim=2); p.set_contacts(positions=g, shapes="square", shape_params={"width": 12}); p.set_device_channel_indices(np.arange(n)); r2 = rec.set_probe(p); rec = rec if r2 is None else r2
    cfg = dartsort.DARTsortUserConfig(preprocessing=pre, device=dev); t = time.time(); r = dartsort.dartsort(rec, out, cfg=cfg); s = r["sorting"]
    k = s.labels >= 0; np.save(out + "/spike_times.npy", np.asarray(s.times_samples)[k]); np.save(out + "/spike_clusters.npy", np.asarray(s.labels)[k]); json.dump(dict(seconds=time.time() - t, device=dev), open(out + "/time.json", "w")); print("time", time.time() - t)
