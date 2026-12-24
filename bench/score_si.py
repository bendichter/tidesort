"""SpikeInterface ground-truth comparison with the unit categories used in the DARTsort paper: score_si.py <gt.npz> <sorting dir>..."""
import json, sys
import numpy as np
sys.path.insert(0, "bench")
from score import load_sorting
if __name__ == "__main__":
    import spikeinterface.core as sc, spikeinterface.comparison as cmp
    z = np.load(sys.argv[1]); mk = lambda st, cl: sc.NumpySorting.from_samples_and_labels([st], [cl], 30000.0); gt = mk(z["st"], z["cl"])
    for d in sys.argv[2:]:
        st, cl = load_sorting(d); c = cmp.compare_sorter_to_ground_truth(gt, mk(st, cl), exhaustive_gt=True, delta_time=0.4); p = c.get_performance(method="by_unit")
        print(d, json.dumps({**{k: round(float(p[k].astype(float).mean()), 4) for k in ("accuracy", "recall", "precision")}, "n_gt": len(p), "n_sorted": len(np.unique(cl)), "well_detected": int(c.count_well_detected_units(well_detected_score=0.8)),
            "false_positive": int(c.count_false_positive_units()), "redundant": int(c.count_redundant_units()), "overmerged": int(c.count_overmerged_units())}))
