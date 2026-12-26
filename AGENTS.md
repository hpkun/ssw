# Python environment

Run all Python code, package installation, examples, and tests for this workspace
inside the Conda environment named `ssw`.

For PowerShell commands, use `conda run --no-capture-output -n ssw ...` so the
environment selection does not depend on shell activation persisting between calls.
Do not use the base environment or a system Python for this workspace.

# Research conventions

- Implement only the static, single-period 10S/4D/12A/20T construction model in `docs/model_definition.md`. Every future algorithm uses the shared `Instance`, `Solution`, `evaluate_objectives` and `validate_solution` interfaces.
- `data/benchmark_v1/` is frozen shared input. Never silently overwrite it or use feasibility witnesses as an algorithm-only initialization advantage.
- Keep first-stage code focused on instance generation and validation. Do not reintroduce dynamic events, old SDIT reconstruction, weighted single-objective evaluation, or unapproved MOSA operators.
- Long formal experiments are run locally by the user; use only small smoke checks during development.
