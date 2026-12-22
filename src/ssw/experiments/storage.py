"""结构化导出与源代码/环境快照清单。"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...] | None = None) -> None:
    if not rows and fields is None:
        raise ValueError(f"empty exported table: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or tuple(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): sha256(path)
            for path in sorted((root / "src" / "ssw").rglob("*.py"))}


def platform_record() -> dict[str, str]:
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                implementation=platform.python_implementation(),
                processor=platform.processor())
