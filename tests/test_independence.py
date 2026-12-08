"""
Independence and seeding.

scoutfield is self-contained: every component it runs is its own. These tests fail if
any module imports one of the flat top-level module names a separately installed
package could supply, and if randomness enters the field, environment or planners
from anywhere but an explicit seed.
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Top-level module names no scoutfield file may import.
FOREIGN = {"env", "field", "agents", "perception", "experiment", "run_jobs",
           "scipy_free", "scoutplan"}


def _python_files(*folders: str):
    for folder in folders:
        yield from sorted((ROOT / folder).rglob("*.py"))


def _imported_top_level_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_no_module_imports_a_foreign_top_level_name():
    """T-I1: a static scan of every import statement."""
    offenders = {}
    for path in _python_files("scoutfield", "experiments", "tests"):
        bad = _imported_top_level_names(path) & FOREIGN
        if bad:
            offenders[str(path.relative_to(ROOT))] = sorted(bad)
    assert not offenders, offenders


def test_importing_scoutfield_loads_no_foreign_module():
    """T-I2: import every module of the package and check what was loaded.

    Modules whose optional dependencies are not installed are skipped; the static
    scan above covers them.
    """
    import scoutfield

    for info in pkgutil.walk_packages(scoutfield.__path__, prefix="scoutfield."):
        if info.name.endswith("streamlit_app"):
            continue  # a script: importing it runs the app
        try:
            importlib.import_module(info.name)
        except ImportError:
            continue
    loaded = FOREIGN & set(sys.modules)
    assert not loaded, f"foreign modules loaded: {sorted(loaded)}"


SEEDED_MODULES = [
    "scoutfield/envs/disease_field.py",
    "scoutfield/envs/belief.py",
    "scoutfield/envs/energy.py",
    "scoutfield/envs/field_env.py",
    "scoutfield/planners/base.py",
    "scoutfield/planners/baselines.py",
    "scoutfield/planners/oracle.py",
]


@pytest.mark.parametrize("rel", SEEDED_MODULES)
def test_no_unseeded_randomness(rel):
    """T-SEED: no generator without a seed, no global seed, no clock, no process id.

    A run must be reproducible from ``(agent, seed, T, tau, sigma)``; any of these
    would make it depend on when or where it ran.
    """
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8-sig"))
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""])
            for m in mods:
                if m.split(".")[0] in {"random", "time", "datetime"}:
                    problems.append(f"imports {m}")
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.endswith("default_rng") and not node.args and not node.keywords:
                problems.append(f"line {node.lineno}: {name}() without a seed")
            if name in {"np.random.seed", "numpy.random.seed", "os.getpid", "hash"}:
                problems.append(f"line {node.lineno}: {name}()")
            if name.startswith(("np.random.", "numpy.random.")) and name.split(".")[-1] in {
                    "rand", "randn", "randint", "random", "choice", "normal", "uniform",
                    "poisson", "shuffle", "permutation"}:
                problems.append(f"line {node.lineno}: global-state {name}()")
    assert not problems, problems
