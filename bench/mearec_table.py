"""mearec_table.py <folder>: one line per recording and sorter, from the saved SpikeInterface scores"""
import json, os, re, sys
if __name__ == "__main__":
    R = {}
    for f, tag in (("tide_v1.out", "tidesort"), ("ks4.out", "ks4"), ("dart.out", "dartsort")):
        for l in open(os.path.join(sys.argv[1], f)) if os.path.exists(os.path.join(sys.argv[1], f)) else ():
            if "{" in l: R[re.search(r"/(\w+_\d+)/", l).group(1), tag + (l.split()[2] if tag == "ks4" else "")] = json.loads(l[l.index("{"):l.rindex("}") + 1])
    tags = sorted({t for _, t in R}); print("well detected / accuracy / false positive / redundant / overmerged"); print(" " * 11, *[t.ljust(24) for t in tags])
    tot = {t: [0, 0, 0] for t in tags}
    for k in [f"{d}_{n}" for n in (5, 10, 20) for d in ("static", "zigzag", "bumps")]:
        c = []
        for t in tags:
            d = R.get((k, t)); c.append("-" if d is None else f"{d['well_detected']} {d['accuracy']:.3f} {d['false_positive']} {d['redundant']} {d['overmerged']}")
            if d: tot[t][0] += d["well_detected"]; tot[t][1] += d["accuracy"]; tot[t][2] += 1
        print(k.ljust(11), *[x.ljust(24) for x in c])
    print("total".ljust(11), *[f"{a} of {64 * n}, {b / max(n, 1):.3f}".ljust(24) for a, b, n in tot.values()])
