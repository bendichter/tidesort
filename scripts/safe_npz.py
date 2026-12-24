"""Load object-array npz files with an unpickler that only allows numpy reconstruction."""
import io, pickle, zipfile
import numpy as np
from numpy.lib import format as fmt

_OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
       ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
       ("numpy._core.multiarray", "scalar")}

class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) in _OK: return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")

def load(path, keys=None):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            k = name[:-4]
            if keys is not None and k not in keys: continue
            with z.open(name) as f:
                v = fmt.read_magic(f)
                shape, fortran, dt = (fmt.read_array_header_1_0 if v == (1, 0) else fmt.read_array_header_2_0)(f)
                if dt.hasobject:
                    a = _U(f).load(); out[k] = np.asarray(a, dtype=object).reshape(shape) if not isinstance(a, np.ndarray) else a
                else:
                    a = np.frombuffer(f.read(), dtype=dt); out[k] = a.reshape(shape, order="F" if fortran else "C")
    return out
