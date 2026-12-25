"""tidesort: drift-aware, noise-calibrated spike sorting for high-density probes."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tidesort")
except PackageNotFoundError:  # running from a source folder that is not installed
    __version__ = "unknown"
