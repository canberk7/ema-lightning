import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

import ema_lightning


def test_version_comes_from_package_metadata():
    try:
        installed = version("ema-lightning")
    except PackageNotFoundError:
        pytest.skip("ema-lightning is not installed")
    assert ema_lightning.__version__ == installed


def test_version_matches_pyproject():
    if ema_lightning.__version__ == "0+unknown":
        pytest.skip("ema-lightning is not installed")
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert ema_lightning.__version__ == declared
