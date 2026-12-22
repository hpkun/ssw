"""按网络种子原子保存压缩检查点，并严格校验断点续跑。"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path


CHUNK_BYTES = 4 * 1024 * 1024
MAX_PART_BYTES = 10 * 1024 * 1024
MAX_DATASET_BYTES = 50 * 1024 * 1024


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    return {str(path.relative_to(root)).replace("\\", "/"):
            _digest(path.read_bytes())
            for path in sorted((root / "src" / "ssw").rglob("*.py"))}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def open_manifest(directory: Path, protocol: dict, source_hashes: dict,
                  *, resume: bool) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if resume:
        if not path.exists():
            raise ValueError("resume requires a checkpoint manifest")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest["protocol"] != protocol
                or manifest["source_sha256"] != source_hashes):
            raise ValueError("checkpoint protocol or source hash mismatch")
        return manifest
    if any(directory.iterdir()):
        raise ValueError("output directory is not empty; use --resume for this protocol")
    manifest = dict(protocol=protocol, source_sha256=source_hashes,
                    completed={}, failed={})
    _atomic(path, json.dumps(manifest, ensure_ascii=False).encode("utf-8"))
    return manifest


def write_seed(directory: Path, manifest: dict, seed: int, payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    parts = []
    compressed = [gzip.compress(raw[offset:offset + CHUNK_BYTES], compresslevel=6)
                  for offset in range(0, len(raw), CHUNK_BYTES)]
    prior = sum(part["size"] for group in manifest["completed"].values()
                for part in group)
    if prior + sum(map(len, compressed)) > MAX_DATASET_BYTES:
        raise RuntimeError("compressed checkpoints exceed 50 MB; "
                           f"completed files: {manifest['completed']}")
    for index, piece in enumerate(compressed):
        if len(piece) > MAX_PART_BYTES:
            raise RuntimeError("compressed checkpoint part exceeds 10 MB")
        name = (f"seed_{seed}.json.gz" if len(raw) <= CHUNK_BYTES else
                f"seed_{seed}.part{index:03d}.json.gz")
        _atomic(directory / name, piece)
        parts.append(dict(file=name, size=len(piece), sha256=_digest(piece)))
    manifest["completed"][str(seed)] = parts
    _atomic(directory / "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))


def write_failure(directory: Path, manifest: dict, seed: int, reason: str) -> None:
    manifest["failed"][str(seed)] = reason
    _atomic(directory / "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))


def read_seed(directory: Path, parts: list[dict]) -> dict:
    chunks = []
    for entry in parts:
        data = (directory / entry["file"]).read_bytes()
        if len(data) != entry["size"] or _digest(data) != entry["sha256"]:
            raise ValueError(f"damaged checkpoint: {entry['file']}")
        chunks.append(gzip.decompress(data))
    return json.loads(b"".join(chunks))


def write_snapshot_archive(directory: Path, snapshots: dict) -> None:
    """小快照保留兼容 JSON，大快照按字节块压缩分片。"""
    raw = json.dumps(snapshots, ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    if len(raw) <= CHUNK_BYTES:
        _atomic(directory / "network_snapshots.json", raw)
        return
    entries = []
    for index, offset in enumerate(range(0, len(raw), CHUNK_BYTES)):
        piece = gzip.compress(raw[offset:offset + CHUNK_BYTES], compresslevel=6)
        if len(piece) > MAX_PART_BYTES:
            raise RuntimeError("network snapshot part exceeds 10 MB")
        name = f"network_snapshots.part{index:03d}.json.gz"
        _atomic(directory / name, piece)
        entries.append(dict(file=name, size=len(piece), sha256=_digest(piece)))
    _atomic(directory / "network_snapshots.parts.json",
            json.dumps(entries, ensure_ascii=False).encode("utf-8"))


def read_snapshot_archive(directory: Path) -> dict | None:
    raw_path = directory / "network_snapshots.json"
    if raw_path.exists():
        return json.loads(raw_path.read_bytes())
    legacy_gzip = directory / "network_snapshots.json.gz"
    if legacy_gzip.exists():
        return json.loads(gzip.decompress(legacy_gzip.read_bytes()))
    manifest_path = directory / "network_snapshots.parts.json"
    if not manifest_path.exists():
        return None
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunks = []
    for entry in entries:
        piece = (directory / entry["file"]).read_bytes()
        if len(piece) != entry["size"] or _digest(piece) != entry["sha256"]:
            raise ValueError(f"damaged network snapshot part: {entry['file']}")
        chunks.append(gzip.decompress(piece))
    return json.loads(b"".join(chunks))
