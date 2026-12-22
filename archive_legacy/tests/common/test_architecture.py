"""Keep the two experiment directions independent at import time."""

import ast
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[2] / "src/ssw/experiments"


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            found.add(module)
            found.update(f"{module}.{alias.name}" for alias in node.names)
    return found


def test_experiment_packages_have_no_cross_direction_imports():
    assert {path.name for path in EXPERIMENTS.glob("*.py")} == {"__init__.py"}
    forbidden = {
        "common": ("capability_evaluation", "reconstruction_algorithm",
                   "ssw.evaluation"),
        "capability_evaluation": ("reconstruction_algorithm",),
        "reconstruction_algorithm": ("capability_evaluation", "ssw.evaluation"),
    }
    for package, names in forbidden.items():
        for path in (EXPERIMENTS / package).rglob("*.py"):
            imports = _imports(path)
            assert not any(name in imported for imported in imports for name in names), (
                path, imports)


def test_core_does_not_import_experiments():
    for path in EXPERIMENTS.parent.glob("*.py"):
        assert not any("ssw.experiments" in name for name in _imports(path)), path
