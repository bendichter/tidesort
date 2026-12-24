"""Unit-by-unit comparison: compare_units.py <gt.npz> <sorting A> <sorting B>"""
import sys, numpy as np
sys.path.insert(0, "bench"); from score import load_sorting, score
z = np.load(sys.argv[1]); a, b = (score(z["st"], z["cl"], *load_sorting(p))["score"] for p in sys.argv[2:4]); A, B = a >= .8, b >= .8
print("A", A.sum(), "B", B.sum(), "both", (A & B).sum(), "| only A", {int(u): round(float(b[u]), 2) for u in np.flatnonzero(A & ~B)}, "| only B", {int(u): round(float(a[u]), 2) for u in np.flatnonzero(B & ~A)}, "| mean where both found", a[A & B].mean().round(3), b[A & B].mean().round(3))
