"""Run tidesort on a prepared benchmark folder (data.bin + gt.npz): full.py <dir> [iterations] [output name]"""
import json, os, resource, sys, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "bench")
from tidesort.preprocess import Recording
from tidesort.sort import Sorter
from score import score, summary
if __name__ == "__main__":
    d = sys.argv[1]; it = int(sys.argv[2]) if len(sys.argv) > 2 else 8; out = d + "/" + (sys.argv[3] if len(sys.argv) > 3 else "tide"); z = np.load(d + "/gt.npz"); g = z["geom"]; t = time.time()
    rec = Recording(d + "/data.bin", g, n_file_channels=385 if len(g) == 384 else len(g))
    ev = (lambda a, b: print("     dev", json.dumps(summary(score(z["st"], z["cl"], a, b), a, b)), flush=True)) if os.environ.get("TIDE_DEV") else None  # development recordings only
    s = Sorter(rec, **eval(os.environ.get("TIDE_KW", "{}"))); s.t0 = t; r = s.run(out, iters=it, cache=os.environ.get("TIDE_CACHE"), evaluate=ev, checkpoint=out + ".ckpt" if os.environ.get("TIDE_RESUME") else None)  # ground truth is used only below, after sorting has finished
    sec = time.time() - s.t0; x = score(z["st"], z["cl"], r["st"], r["cl"]); res = dict(summary(x, r["st"], r["cl"]), seconds=round(sec), peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 1))
    json.dump(res, open(out + "/result.json", "w")); print("RESULT", json.dumps(res)); np.savez(out + "/model.npz", TT=s.TT, pk=s.pk, depth=s.depth, disp=s.motion.disp, z=s.motion.z, score=x["score"], fn=x["fn"], fp=x["fp"])
