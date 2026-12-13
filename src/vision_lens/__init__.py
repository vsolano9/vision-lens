"""Vision Lens: exact local eyes for coding agents."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vision-lens")
except PackageNotFoundError:  # a source checkout run without installing
    __version__ = "0+unknown"
