import re
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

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


def test_minimum_dependency_pins_match_pyproject():
    root = Path(__file__).resolve().parent.parent
    workflow = root / ".github" / "workflows" / "ci.yml"
    if not workflow.exists():
        pytest.skip("CI workflow is not part of the source distribution")

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    floors = {}
    for dependency in project["dependencies"]:
        requirement = Requirement(dependency)
        lower = [s.version for s in requirement.specifier if s.operator == ">="]
        assert len(lower) == 1, f"Expected one minimum version for {dependency}"
        floors[canonicalize_name(requirement.name)] = Version(lower[0])

    # Other jobs deliberately install different versions of the same packages.
    _, header, job = workflow.read_text(encoding="utf-8").partition("  minimum-dependencies:\n")
    assert header, "Missing minimum-dependencies job"
    job = re.split(r"^  [\w-]+:", job, maxsplit=1, flags=re.M)[0]
    pins = re.findall(r"([\w.-]+)==([\w.+-]+)", job)
    assert {canonicalize_name(name): Version(pin) for name, pin in pins} == floors
