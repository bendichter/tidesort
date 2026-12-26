"""export_results.py <ks4sim folder> <mearec folder> <out>: the scores behind the README tables, as small text files"""
import csv, json, os, re, sys
import numpy as np
sys.path.insert(0, "bench")
from score import load_sorting, score, summary
if __name__ == "__main__":
    K, M, o = sys.argv[1:4]; S = []; U = []
    for k in ("none", "med", "high", "fast", "step", "stepNP2", "hyb_NYU37", "hyb_ZFM01936", "hyb_KS042"):
        z = np.load(f"{K}/{k}/gt.npz")
        for name, d in (("tidesort", "v1"), ("kilosort4", "ks4_nb5")):
            st, cl = load_sorting(f"{K}/{k}/{d}"); x = score(z["st"], z["cl"], st, cl); S.append(dict(recording=k, role="tuning" if k == "hyb_KS042" else "test", sorter=name, **summary(x, st, cl)))
            U += [(k, name, u, int(x["n"][u]), round(float(x["score"][u]), 4), round(float(x["fn"][u]), 4), round(float(x["fp"][u]), 4)) for u in range(len(x["score"]))]
    json.dump(S, open(o + "/published_recordings.json", "w"), indent=1)
    with open(o + "/published_recordings_units.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["recording", "sorter", "unit", "true_spikes", "score", "false_negative", "false_positive"]); w.writerows(U)
    R = []
    for f, t in (("tide_v1.out", "tidesort"), ("ks4.out", "kilosort4"), ("dart.out", "dartsort")):
        for l in open(f"{M}/{f}"):
            if "{" in l: R.append(dict(recording=re.search(r"/(\w+_\d+)/", l).group(1), sorter=t, **({"nblocks": int(l.split()[2])} if t == "kilosort4" else {}), **json.loads(l[l.index("{"):l.rindex("}") + 1])))
    for l in open(f"{M}/lupin_main.out"):  # Lupin ran later, with and without motion correction
        if "{" in l: assert os.path.realpath(l.split()[3]).startswith(os.path.realpath(M) + os.sep), "Lupin was run on recordings from another folder: " + l.split()[3]; R.append(dict(recording=l.split()[0], sorter="lupin", motion_correction=l.split()[2] == "1", **json.loads(l[l.index("{"):l.rindex("}") + 1])))
    json.dump(R, open(o + "/mearec.json", "w"), indent=1); print(len(S), "summaries", len(U), "unit rows", len(R), "MEArec rows")
