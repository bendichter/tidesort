import numpy as np
def detect_recall(gt, gz, st, z, dt=8, dz=60):
    o = np.argsort(st); st, z = st[o], z[o]; a = np.searchsorted(st, gt - dt); hit = np.zeros(len(gt), bool)
    for k in range(60):
        j = np.minimum(a + k, len(st) - 1); hit |= (np.abs(st[j] - gt) <= dt) & (np.abs(z[j] - gz) < dz)
    return round(hit.mean(), 4)
