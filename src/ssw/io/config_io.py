"""Load and validate the one user-facing phase-one configuration."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ssw.core.models import N_SENSOR, N_COMMAND, N_ATTACKER, N_TARGET, MODEL_VERSION

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    try:
        if config["project"]["model_version"] != MODEL_VERSION:
            raise ValueError("project.model_version must be model_v1")
        if config["project"]["benchmark_version"] != "benchmark_v1":
            raise ValueError("project.benchmark_version must be benchmark_v1")
        counts = config["environment"]
        expected = {"sensor_count": N_SENSOR, "command_count": N_COMMAND,
                    "attacker_count": N_ATTACKER, "target_count": N_TARGET}
        for key, value in expected.items():
            if counts[key] != value:
                raise ValueError(f"environment.{key} must equal {value}")
        generation = config["generation"]
        seeds = generation["seeds"]
        if (not isinstance(seeds, list) or len(seeds) != 10 or
                any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds)):
            raise ValueError("generation.seeds must contain 10 distinct integers")
        if type(generation["max_attempts_per_instance"]) is not int or generation["max_attempts_per_instance"] < 1:
            raise ValueError("generation.max_attempts_per_instance must be positive")
        if generation["relation_profile"] != "balanced_sparse":
            raise ValueError("generation.relation_profile must be balanced_sparse")
        for key, bounds, limit in (("R_sensor_degree", generation["R_sensor_degree"], N_COMMAND),
                                   ("C_command_degree", generation["C_command_degree"], N_ATTACKER)):
            if (not isinstance(bounds, list) or len(bounds) != 2 or
                    any(type(v) is not int for v in bounds) or not 1 <= bounds[0] <= bounds[1] <= limit):
                raise ValueError(f"generation.{key} must be two valid degrees")
        if generation["C_command_degree"][0] < 3:
            raise ValueError("generation.C_command_degree minimum must cover initially assigned attackers")
        p = config["parameters"]
        ranges = {"probability_range": (.8, .9), "target_value_range": (600, 800),
                  "threshold_range": (.4, .6), "node_cost_range": (100, 800),
                  "capacity_range": (2, 10), "exposure_risk_range": (0, 1)}
        for key, expected_range in ranges.items():
            if list(p[key]) != list(expected_range):
                raise ValueError(f"parameters.{key} must match the model range {expected_range}")
        if p["concentration_weight_mu"] != 1:
            raise ValueError("parameters.concentration_weight_mu must equal 1")
        output = config["output"]
        if not output["root"] or type(output["figure_dpi"]) is not int or output["figure_dpi"] < 72:
            raise ValueError("invalid output.root or output.figure_dpi")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"missing or invalid configuration field: {exc}") from exc


def canonical_config_bytes(config: dict) -> bytes:
    return json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
