"""Small, deterministic writers for phase-one diagnostics."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path


def create_run_dir(root: str | Path) -> Path:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    destination = base / f"phase1_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    destination.mkdir()
    return destination


def write_json(path: str | Path, value: object) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
