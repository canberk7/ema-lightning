"""EMA Lightning: tiny, fast and accurate Turkish text to speech."""
from importlib.metadata import PackageNotFoundError, version

from .api import EMA, Speech, Word

__all__ = ["EMA", "Speech", "Word"]

try:
    __version__ = version("ema-lightning")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"
