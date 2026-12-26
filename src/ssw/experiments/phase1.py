"""Freeze a common benchmark and validate it into an isolated result directory."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ssw.core.constraints import validate_solution
from ssw.core.feasibility import count_task_candidates, find_feasible_witness
from ssw.core.instance_generator import generate_instance_with_witness
from ssw.core.models import MODEL_VERSION, N_TARGET
from ssw.core.objectives import evaluate_objectives
from ssw.io.config_io import canonical_config_bytes, validate_config, ROOT
from ssw.io.instance_io import load_instance, save_instance
from ssw.io.result_io import create_run_dir, sha256, write_csv, write_json
from .plotting import plot_phase1_results
from .summary import build_instance_summary, capacity_rows, relation_rows, target_rows


def _benchmark_config(config: dict) -> dict:
    return {key: config[key] for key in ("project", "environment", "generation", "parameters")}


def ensure_benchmark(config: dict, directory: Path = ROOT / "data/benchmark_v1") -> dict:
    """Create once; thereafter verify every hash rather than silently replace inputs."""
    validate_config(config)
    config_hash = hashlib.sha256(canonical_config_bytes(_benchmark_config(config))).hexdigest()
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_hash") != config_hash:
            raise ValueError("benchmark_v1 already exists with a different generation configuration")
        expected_seeds = config["generation"]["seeds"]
        if len(manifest.get("instances", [])) != len(expected_seeds):
            raise ValueError("benchmark_v1 manifest has an incorrect instance count")
        for index, (entry, seed) in enumerate(zip(manifest["instances"], expected_seeds), 1):
            path = directory / f"instance_{index:03d}.json"
            if (entry.get("seed") != seed or entry.get("instance_id") != f"instance_{index:03d}"
                    or not path.exists() or sha256(path) != entry.get("sha256")):
                raise ValueError(f"benchmark_v1 mismatch: instance_{index:03d}")
            load_instance(path)
        return manifest
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("benchmark_v1 directory is nonempty but has no manifest")
    generated = [generate_instance_with_witness(seed, config, f"instance_{index:03d}")
                 for index, seed in enumerate(config["generation"]["seeds"], 1)]
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for record in generated:
        path = directory / f"{record.instance.instance_id}.json"
        digest = save_instance(record.instance, path)
        entries.append({"instance_id": record.instance.instance_id, "seed": record.instance.seed,
                        "retry_count": record.retry_count, "sha256": digest,
                        "R_density": sum(map(sum, record.instance.R)) / 40,
                        "C_density": sum(map(sum, record.instance.C)) / 48,
                        "capacityS_total": sum(record.instance.capacityS),
                        "capacityD_total": sum(record.instance.capacityD),
                        "capacityA_total": sum(record.instance.capacityA),
                        "local_candidate_min": min(record.candidate_counts),
                        "local_candidate_total": sum(record.candidate_counts),
                        "witness_validated": True})
    (directory / "config_snapshot.yaml").write_text(
        yaml.safe_dump(_benchmark_config(config), allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest = {"benchmark_version": "benchmark_v1", "model_version": MODEL_VERSION,
                "config_hash": config_hash, "instances": entries}
    write_json(manifest_path, manifest)
    return manifest


def _git_sha() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _git_dirty() -> bool | None:
    result = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _code_hash() -> str:
    files = sorted([*ROOT.glob("src/ssw/**/*.py"), ROOT / "run.ps1", ROOT / "pyproject.toml"])
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


def run_phase1(config: dict, result_root: str | Path | None = None) -> Path:
    validate_config(config)
    output = Path(result_root or config["output"]["root"])
    if not output.is_absolute():
        output = ROOT / output
    run_dir = create_run_dir(output)
    for name in ("instances", "validation/feasibility_witnesses", "tables", "figures", "logs"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    config_text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    (run_dir / "config_snapshot.yaml").write_text(config_text, encoding="utf-8")
    manifest = {"run_id": run_dir.name, "run_time_utc": datetime.now(timezone.utc).isoformat(),
                "program_version": "1.0.0", "model_version": MODEL_VERSION,
                "benchmark_version": "benchmark_v1", "status": "FAILED", "failure_reason": None,
                "config_sha256": sha256(run_dir / "config_snapshot.yaml"),
                "code_sha256": _code_hash(), "git_commit": _git_sha(), "git_dirty": _git_dirty(),
                "python_version": sys.version.split()[0], "platform": platform.platform(),
                "instances": [], "output_files": []}
    try:
        benchmark = ensure_benchmark(config)
        summaries, target_table, capacity_table, relation_table, validations = [], [], [], [], []
        for entry in benchmark["instances"]:
            name = entry["instance_id"]
            source = ROOT / "data/benchmark_v1" / f"{name}.json"
            destination = run_dir / "instances" / source.name
            shutil.copyfile(source, destination)
            instance = load_instance(destination)
            witness = find_feasible_witness(instance, instance.seed + entry["retry_count"] * 1000003)
            if witness is None:
                raise RuntimeError(f"{name}: no global feasibility witness")
            report = validate_solution(instance, witness)
            counts = count_task_candidates(instance)
            if (not report.passed or len(report.task_probabilities) != N_TARGET or
                    min(counts) < 1 or sum(instance.capacityA) < sum(report.loads["attacker"])):
                raise RuntimeError(f"{name}: global or local validation failed")
            objective = evaluate_objectives(instance, witness)
            write_json(run_dir / "validation/feasibility_witnesses" / f"{name}.json",
                       {"purpose": "instance feasibility validation only; not algorithm initialization",
                        "solution": asdict(witness), "objectives": asdict(objective),
                        "validation": asdict(report)})
            summaries.append(build_instance_summary(instance, report, entry["retry_count"]))
            target_table.extend(target_rows(instance, report, counts))
            capacity_table.extend(capacity_rows(instance, report))
            relation_table.extend(relation_rows(instance))
            validations.append({"instance_id": name, "seed": instance.seed, "passed": report.passed,
                                "violation_count": report.violation_count,
                                "minimum_probability_margin": min(p - t for p, t in zip(
                                    report.task_probabilities, instance.threshold)),
                                "capacityS_total": sum(instance.capacityS),
                                "capacityD_total": sum(instance.capacityD),
                                "capacityA_total": sum(instance.capacityA),
                                "attacker_assignments": sum(report.loads["attacker"]),
                                "local_candidate_min": min(counts), "sha256": sha256(destination)})
            manifest["instances"].append({"instance_id": name, "seed": instance.seed,
                                          "retry_count": entry["retry_count"],
                                          "sha256": sha256(destination), "validated": True})
        for filename, rows in (("instance_summary.csv", summaries),
                               ("target_candidate_counts.csv", target_table),
                               ("node_capacity_summary.csv", capacity_table),
                               ("relation_matrix_summary.csv", relation_table)):
            write_csv(run_dir / "tables" / filename, rows)
        write_json(run_dir / "validation/validation_report.json",
                   {"benchmark_version": "benchmark_v1", "instance_count": len(validations),
                    "passed_count": sum(row["passed"] for row in validations),
                    "failed_count": sum(not row["passed"] for row in validations),
                    "instances": validations})
        if config["output"].get("save_figures", True):
            plot_phase1_results(run_dir, config["output"]["figure_dpi"])
        (run_dir / "README_result.md").write_text(
            "# 第一阶段实例验证结果\n\n这些实例快照来自版本化的 benchmark_v1。"
            "见证解仅证明全局可行性，不供后续算法默认初始化。"
            "`tables/` 和 `figures/` 展示实例与见证统计，不是算法性能结果。\n", encoding="utf-8")
        (run_dir / "logs/run.log").write_text(
            f"benchmark_v1: {len(validations)} instances, {sum(row['passed'] for row in validations)} passed, 0 failed\n",
            encoding="utf-8")
        manifest["status"] = "COMPLETED"
    except Exception as error:
        manifest["failure_reason"] = f"{type(error).__name__}: {error}"
        (run_dir / "logs/run.log").write_text(manifest["failure_reason"] + "\n", encoding="utf-8")
        raise
    finally:
        manifest["output_files"] = [str(path.relative_to(run_dir)).replace("\\", "/")
                                    for path in sorted(run_dir.rglob("*")) if path.is_file()
                                    and path.name != "manifest.json"]
        write_json(run_dir / "manifest.json", manifest)
    return run_dir
