"""rescore.py <ks4sim folder> <out.json>: the stored sorts of the published recordings under three rules for matching spikes
- published: sorted spikes with a true spike nearby (the rule behind results/published_recordings.*, which differs from Kilosort's code)
- kilosort: true spikes with a sorted spike nearby, as in Kilosort's compare_recordings
- one_to_one: pairs of spikes, each spike used once"""
import json, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "bench")
from score import _coinc, load_sorting, score
TEST = ("none", "med", "high", "fast", "step", "stepNP2", "hyb_NYU37", "hyb_ZFM01936"); SORTERS = dict(tidesort="v1", kilosort4="ks4_nb5")


def one(p):
    d, k, name = p; z = np.load(f"{d}/{k}/gt.npz"); st, cl = load_sorting(f"{d}/{k}/{SORTERS[name]}"); r = score(z["st"], z["cl"], st, cl)
    o = np.argsort(st, kind="stable"); q = np.argsort(z["st"], kind="stable"); ids, c = np.unique(cl[o], return_inverse=True); n = len(r["n"])
    M = _coinc(st[o].astype("i8"), c, z["st"][q].astype("i8"), z["cl"][q].astype("i8"), len(ids), n, 6)[0].T  # the two roles exchanged
    old = 1 - np.maximum(0, 1 - M / np.maximum(r["n"], 1)[:, None]) - np.maximum(0, 1 - M / np.bincount(c)[None])
    return k, name, dict(published=old.max(1), kilosort=r["score"], one_to_one=r["strict"])


if __name__ == "__main__":
    with Pool(6) as p: R = {(k, s): x for k, s, x in p.map(one, [(sys.argv[1], k, s) for k in TEST for s in SORTERS], chunksize=1)}
    out = {}
    for rule in ("published", "kilosort", "one_to_one"):
        a, b = ([R[k, s][rule] for k in TEST] for s in SORTERS); T = dict(recordings={k: {s: dict(found=int((R[k, s][rule] >= .8).sum()), found90=int((R[k, s][rule] >= .9).sum())) for s in SORTERS} for k in TEST})
        a, b = np.concatenate(a), np.concatenate(b); T["total"] = dict(units=len(a), tidesort=int((a >= .8).sum()), kilosort4=int((b >= .8).sum()), only_tidesort=int(((a >= .8) & (b < .8)).sum()), only_kilosort4=int(((b >= .8) & (a < .8)).sum())); out[rule] = T; print(rule, T["total"])
    x = {s: np.concatenate([np.abs(R[k, s]["published"] - R[k, s]["kilosort"]) for k in TEST]) for s in SORTERS}; out["change_of_unit_scores"] = {s: dict(largest=round(float(v.max()), 4), above_0_01=int((v > .01).sum())) for s, v in x.items()}; print(out["change_of_unit_scores"])
    json.dump(out, open(sys.argv[2], "w"), indent=1)
