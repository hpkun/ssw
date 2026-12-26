"""Canonical, schema-checked benchmark instance JSON."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path

from ssw.core.models import Instance, validate_instance


def instance_bytes(instance: Instance) -> bytes:
    validate_instance(instance)
    return (json.dumps(asdict(instance), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def instance_hash(instance: Instance) -> str:
    return hashlib.sha256(instance_bytes(instance)).hexdigest()


def save_instance(instance: Instance, path: str | Path) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = instance_bytes(instance)
    destination.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def load_instance(path: str | Path) -> Instance:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {field.name for field in fields(Instance)}
    if set(raw) != expected:
        raise ValueError(f"instance fields differ: missing={sorted(expected - set(raw))}, extra={sorted(set(raw) - expected)}")
    for key in ("R", "C", "pS", "pD", "pA"):
        raw[key] = tuple(tuple(row) for row in raw[key])
    for key in ("target_value", "threshold", "costS", "costD", "costA", "capacityS", "capacityD",
                "capacityA", "riskS", "riskD", "riskA"):
        raw[key] = tuple(raw[key])
    instance = Instance(**raw)
    validate_instance(instance)
    return instance
