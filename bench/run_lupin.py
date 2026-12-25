"""Lupin baseline (SpikeInterface): run_lupin.py <data.bin> <gt npz with geom> <out> [motion 0/1] [jobs]
Default settings; motion=1 turns on Lupin's own motion correction, which is off by default. Runs on the CPU."""
import json, os, shutil, sys, time
import numpy as np
if __name__ == "__main__":
    import probeinterface as pi, spikeinterface as si, spikeinterface.core as sc, spikeinterface.sorters as ss
    binf, gt, out = sys.argv[1:4]; motion = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False; jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    g = np.load(gt)["geom"]; n = len(g); nchan = 385 if n == 384 else n
    rec = sc.BinaryRecordingExtractor([binf], sampling_frequency=30000, num_channels=nchan, dtype="int16", gain_to_uV=1.0, offset_to_uV=0.0)
    if nchan != n: rec = rec.select_channels(rec.channel_ids[:n])
    p = pi.Probe(ndim=2); p.set_contacts(positions=g, shapes="square", shape_params={"width": 12}); p.set_device_channel_indices(np.arange(n)); r2 = rec.set_probe(p); rec = rec if r2 is None else r2
    os.makedirs(out, exist_ok=True); work = os.path.join(out, "work"); t = time.time()
    if os.path.exists(work): shutil.rmtree(work)
    s = ss.run_sorter("lupin", rec, folder=work, verbose=True, apply_motion_correction=motion, seed=0, job_kwargs=dict(n_jobs=jobs, chunk_duration="1s"))
    sec = time.time() - t; v = s.to_spike_vector(); np.save(os.path.join(out, "spike_times.npy"), v["sample_index"]); np.save(os.path.join(out, "spike_clusters.npy"), v["unit_index"])
    json.dump(dict(seconds=sec, motion=motion, jobs=jobs, spikeinterface=si.__version__, source=os.environ.get("LUPIN_SOURCE", "")), open(os.path.join(out, "time.json"), "w"))
    shutil.rmtree(work); print("time", sec, "units", len(s.unit_ids), "spikes", len(v))
