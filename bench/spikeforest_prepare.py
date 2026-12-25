"""spikeforest_prepare.py <folder with nwb files> <out>: SpikeForest recordings from DANDI:000618 as data.bin + gt.npz, one folder each, and survey.json. Finished recordings are skipped."""
import glob, json, os, re, sys
import h5py
import numpy as np


def snr(x, st, cl, units, fs):
    """Peak of each unit's mean waveform over the robust noise level of that channel, after a high-pass filter."""
    from scipy.signal import butter, sosfiltfilt
    n = min(len(x), int(120 * fs)); y = sosfiltfilt(butter(3, 300, "high", fs=fs, output="sos"), x[:n].astype("f4"), axis=0); y -= np.median(y, 1, keepdims=True) if y.shape[1] >= 16 else 0
    sd = np.median(np.abs(y), 0) / 0.6745 + 1e-9; w = int(fs / 1000); out = []
    for u in units:
        s = st[cl == u]; s = s[(s > w) & (s < n - w)][:500]; out.append(float(np.abs(np.mean([y[i - w:i + w] for i in s], 0) / sd).max()) if len(s) >= 5 else float("nan"))
    return out


def one(p, out):
    k = re.sub(r".*ses-|_ecephys\.nwb$", "", p); o = f"{out}/{k}"
    if os.path.exists(o + "/info.json"): return json.load(open(o + "/info.json"))
    os.makedirs(o, exist_ok=True)
    with h5py.File(p, "r") as f:
        e = f["acquisition/ElectricalSeries"]; d = e["data"]; fs = float(e["starting_time"].attrs["rate"]) if "starting_time" in e else float(1 / np.median(np.diff(e["timestamps"][:1000]))); el = e["electrodes"][:]; g = f["general/extracellular_ephys/electrodes"]
        cols = [c for c in ("rel_x", "rel_y", "x", "y", "z") if c in g]; xyz = {c: g[c][:].astype(float)[el] for c in cols}; ix = f["units/spike_times_index"][:].astype(int); t = f["units/spike_times"][:]
        st = np.round(t * fs).astype("i8"); cl = np.repeat(np.arange(len(ix)), np.diff(np.r_[0, ix])); q = np.argsort(st, kind="stable"); st, cl = st[q], cl[q]
        x = d[:]; info = dict(name=k, channels=int(d.shape[1]), fs=fs, seconds=round(d.shape[0] / fs, 1), dtype=str(d.dtype), units=len(ix), spikes=int(len(st)), columns={c: [float(v.min()), float(v.max()), len(np.unique(v))] for c, v in xyz.items()})
    if x.dtype != np.int16:
        if not np.isfinite(x).all(): raise ValueError(k + " has values that are not finite")
        info["scale"] = s = 1.0 if np.abs(x).max() > 2000 and np.allclose(x[:100000], np.round(x[:100000])) else float(20000 / np.abs(x).max()); x = np.round(x * s).astype("i2")
    c = [n for n in ("rel_x", "rel_y", "x", "y", "z") if n in xyz and np.ptp(xyz[n]) > 0]; c = sorted(c[:2], key=lambda n: np.ptp(xyz[n])); geom = np.stack([xyz[n] for n in c], 1) if len(c) == 2 else np.stack([np.zeros(x.shape[1]), xyz[c[0]]], 1)  # the long axis of the probe is y
    info.update(axes=c, geometry_unique=len(np.unique(geom, axis=0)) == len(geom), std=[round(float(v), 1) for v in np.percentile(x[:300000].std(0), [0, 50, 100])], snr=snr(x, st, cl, range(info["units"]), fs))
    x.tofile(o + "/data.bin"); np.savez(o + "/gt.npz", st=st, cl=cl, geom=geom, fs=fs, snr=info["snr"]); json.dump(info, open(o + "/info.json", "w")); return info


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    src, out = sys.argv[1:3]; P = [p for p in sorted(glob.glob(src + "/*.nwb"), key=os.path.getsize) if "desc-ms5" not in p]  # that file holds another sorter's output, not a recording
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, P, [out] * len(P)))
    json.dump(R, open(out + "/survey.json", "w"), indent=1)
    for r in R: s = np.array(r["snr"]); print(f"{r['name'][:44]:44s} ch {r['channels']:3d} fs {r['fs']:7.0f} {r['seconds']:7.0f}s {r['dtype']:8s} units {r['units']:3d} spikes {r['spikes']:7d} snr>=8 {np.sum(s >= 8):3d} max {np.nanmax(s) if np.isfinite(s).any() else -1:6.1f} axes {r['axes']} {r['geometry_unique']} {r['std']}")
