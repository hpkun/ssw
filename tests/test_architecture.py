import ast
from pathlib import Path


def test_no_active_air_modules_or_old_algorithm_entry():
    root=Path(__file__).resolve().parents[1]
    assert not list((root/"src"/"ssw").glob("air_*.py"))
    assert not (root/"scripts"/"run_reconstruction_algorithm_pilot.ps1").exists()
    assert not list((root/"src"/"ssw"/"experiments"/"capability_evaluation").glob("*.py"))


def test_core_and_strategies_do_not_depend_on_experiment_or_evaluation_layers():
    root=Path(__file__).resolve().parents[1]/"src"/"ssw"
    core=["models.py","environment.py","topology.py","paths.py",
          "constraints.py","effectiveness.py","disturbances.py","simulation.py"]
    for filename in [*(root/name for name in core),root/"reconstruction"/"strategies.py"]:
        tree=ast.parse(filename.read_text(encoding="utf-8"))
        imports=[node.module or "" for node in ast.walk(tree)
                 if isinstance(node,ast.ImportFrom)]
        assert all("experiments" not in name and "evaluation" not in name
                   for name in imports),filename
    verification=(root/"verification.py").read_text(encoding="utf-8")
    assert "from .evaluation" not in verification
