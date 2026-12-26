"""spikeforest_run.py <tidesort|kilosort4|lupin> <setting> <recording folder> [jobs]: sorts one recording. No score is calculated here."""
import json, os, shutil, sys, time
import numpy as np
if __name__ == "__main__":
    sorter, setting, d = sys.argv[1:4]; jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 6; z = np.load(d + "/gt.npz"); g, fs = z["geom"], float(z["fs"]); n = len(g); del z  # the ground truth in this file is not used
    out = f"{d}/{sorter}_{setting}"; tmp = out + "_tmp"; shutil.rmtree(tmp, ignore_errors=True); t = time.time(); ver = {}
    if sorter == "tidesort":
        import tidesort
        from tidesort.preprocess import Recording
        from tidesort.sort import Sorter
        Sorter(Recording(d + "/data.bin", g, fs=fs)).run(tmp); ver = dict(version=tidesort.__version__)
    elif sorter == "kilosort4":
        import torch
        from kilosort import run_kilosort
        s = dict(n_chan_bin=n, fs=fs, nblocks=int(setting)); s.update(nearest_chans=n) if n < 10 else None
        run_kilosort(s, probe=dict(chanMap=np.arange(n), xc=g[:, 0].astype("f4"), yc=g[:, 1].astype("f4"), kcoords=np.zeros(n), n_chan=n), filename=d + "/data.bin", results_dir=tmp, device=torch.device("mps"))
        ver = dict(torch=torch.__version__)
    else:
        import probeinterface as pi, spikeinterface as si, spikeinterface.core as sc, spikeinterface.sorters as ss
        rec = sc.BinaryRecordingExtractor([d + "/data.bin"], sampling_frequency=fs, num_channels=n, dtype="int16", gain_to_uV=1.0, offset_to_uV=0.0); p = pi.Probe(ndim=2); p.set_contacts(positions=g, shapes="square", shape_params={"width": 12}); p.set_device_channel_indices(np.arange(n)); r2 = rec.set_probe(p); rec = rec if r2 is None else r2
        s = ss.run_sorter("lupin", rec, folder=tmp + "/work", apply_motion_correction=bool(int(setting)), seed=0, job_kwargs=dict(n_jobs=jobs, chunk_duration="1s")); v = s.to_spike_vector(); np.save(tmp + "/spike_times.npy", v["sample_index"]); np.save(tmp + "/spike_clusters.npy", v["unit_index"]); shutil.rmtree(tmp + "/work"); ver = dict(spikeinterface=si.__version__)
    keep = ("spike_times.npy", "spike_clusters.npy"); os.makedirs(out, exist_ok=True)
    for k in keep: shutil.copy(f"{tmp}/{k}", f"{out}/{k}")
    shutil.rmtree(tmp); json.dump(dict(sorter=sorter, setting=setting, seconds=round(time.time() - t, 1), **ver), open(out + "/run.json", "w")); print("DONE", sorter, setting, os.path.basename(d), round(time.time() - t), "s", flush=True)
