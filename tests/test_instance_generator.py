from copy import deepcopy
import json
from pathlib import Path

import pytest

from ssw.core.instance_generator import generate_instance, generate_instance_with_witness
from ssw.core.models import validate_instance
from ssw.io.config_io import load_config
from ssw.io.instance_io import instance_hash


def test_fixed_seed_reproducible_and_different_seed_changes_data():
    config = load_config()
    one = generate_instance_with_witness(1001, config)
    again = generate_instance_with_witness(1001, config)
    other = generate_instance_with_witness(1002, config)
    assert instance_hash(one.instance) == instance_hash(again.instance)
    assert instance_hash(one.instance) != instance_hash(other.instance)
    validate_instance(one.instance)
    assert all(sum(row) in (2, 3) for row in one.instance.R)
    assert all(4 <= sum(row) <= 6 for row in one.instance.C)
    assert all(sum(row[col] for row in one.instance.R) >= 1 for col in range(4))
    assert all(sum(row[col] for row in one.instance.C) >= 1 for col in range(12))


def test_generation_retry_limit_is_explicit(monkeypatch):
    config = deepcopy(load_config())
    config["generation"]["max_attempts_per_instance"] = 2
    monkeypatch.setattr("ssw.core.instance_generator.find_feasible_witness", lambda *args: None)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        generate_instance_with_witness(1001, config)


def test_all_frozen_instances_match_seeded_generator():
    config = load_config()
    directory = Path(__file__).resolve().parents[1] / "data/benchmark_v1"
    entries = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["instances"]
    assert len(entries) == 10
    for entry in entries:
        generated = generate_instance(entry["seed"], config, entry["instance_id"])
        assert instance_hash(generated) == entry["sha256"]
