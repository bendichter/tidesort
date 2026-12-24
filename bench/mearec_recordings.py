"""DARTsort-paper style benchmark: 64-channel Neuropixels, 64 units, 600 s; static / zigzag / bumps drift at three noise levels.
The paper gives the lowest noise level (5 uV); 10 and 20 uV are our choice. mearec_recordings.py <templates.h5> <out> <drift> <noise> [seconds] [seed]"""
import os, sys
import numpy as np
if __name__ == "__main__":
    import MEArec as mr
    tpl, out, kind, noise = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); dur = float(sys.argv[5]) if len(sys.argv) > 5 else 600.0; sd = int(sys.argv[6]) if len(sys.argv) > 6 else 0; p = mr.get_default_recordings_params(); os.makedirs(out, exist_ok=True)
    p["spiketrains"].update(n_exc=48, n_inh=16, duration=dur, seed=1 + sd)
    p["templates"].update(min_dist=10, min_amp=30, max_amp=400, seed=2 + sd, n_overlap_pairs=None)
    p["recordings"].update(fs=30000, noise_level=noise, noise_mode="distance-correlated", filter=False, drifting=kind != "static", seed=sd + (3 if noise == 5 else int(3 + noise)), chunk_duration=10.0, dtype="float32", adc_bit_depth=None)
    if kind == "zigzag": p["recordings"].update(drift_mode_speed="slow", drift_mode_probe="rigid", slow_drift_velocity=20, slow_drift_amplitude=30, slow_drift_waveform="triangluar", t_start_drift=min(120, dur / 5))
    if kind == "bumps": p["recordings"].update(drift_mode_speed="fast", drift_mode_probe="rigid", fast_drift_period=min(60, dur / 5), fast_drift_max_jump=20, fast_drift_min_jump=5, t_start_drift=min(60, dur / 5))
    r = mr.gen_recordings(params=p, templates=tpl, n_jobs=3, verbose=False); x = np.asarray(r.recordings); x = x if x.shape[0] > x.shape[1] else x.T; g = np.asarray(r.channel_positions)[:, 1:3]
    st = [np.round(np.asarray(s.rescale("s").magnitude) * 30000).astype("i8") for s in r.spiketrains]; b = np.memmap(out + "/data.bin", "i2", "w+", shape=x.shape)
    for a in range(0, len(x), 300000): b[a:a + 300000] = np.clip(np.round(x[a:a + 300000] * 20), -32767, 32767)
    b.flush(); o = np.lexsort((g[:, 0], g[:, 1])); cl = np.concatenate([np.full(len(s), i) for i, s in enumerate(st)]); t = np.concatenate(st); k = np.argsort(t, kind="stable")
    np.savez(out + "/gt.npz", st=t[k], cl=cl[k], geom=g); print("DONE", kind, noise, x.shape, len(st), "units", len(t), "spikes")
