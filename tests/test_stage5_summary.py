"""A-4 全套内存计算、规范导出及可选绘图降级。"""

import csv
import json
import re
from pathlib import Path

import pytest

import ssw.summary_export as summary_export
from ssw.summary_export import (CSV_NAMES, FIGURE_NAMES,
                                export_evaluation_summary_bundle)


@pytest.fixture(scope="module")
def quick_bundle(tmp_path_factory):
    return export_evaluation_summary_bundle(
        tmp_path_factory.mktemp("summary_bundle"), quick=True)


def test_quick_bundle_files_content_and_relative_links(quick_bundle):
    result = quick_bundle
    assert result.report.is_file() and result.report.stat().st_size > 1000
    assert tuple(path.name for path in result.csv_files) == CSV_NAMES
    assert all(path.is_file() and path.stat().st_size > 100 for path in result.csv_files)
    assert all(path.read_bytes().startswith(b"\xef\xbb\xbf") for path in result.csv_files)
    assert result.json_file.is_file() and result.json_file.stat().st_size > 1000
    assert len(result.figure_files) == len(FIGURE_NAMES) * 2
    assert {path.name for path in result.figure_files} == {
        f"{name}.{fmt}" for name in FIGURE_NAMES for fmt in ("png", "svg")}
    assert all(path.is_file() and path.stat().st_size > 1000
               for path in result.figure_files)
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
               and b"pHYs" in path.read_bytes() for path in result.figure_files
               if path.suffix == ".png")
    assert all(b"<svg" in path.read_bytes()[:1000]
               for path in result.figure_files if path.suffix == ".svg")
    report = result.report.read_text(encoding="utf-8")
    assert report.startswith("# 分布式杀伤网动态重构能力评价模型")
    for chapter in range(1, 9):
        assert f"## {chapter}." in report
    images = re.findall(r"!\[[^]]*\]\((assets/figures/[^)]+)\)", report)
    links = re.findall(r"\[[^]]+\]\((assets/csv/[^)]+)\)", report)
    assert {Path(path).name for path in images} == {
        f"{name}.png" for name in FIGURE_NAMES}
    assert {Path(path).name for path in links} == set(CSV_NAMES)
    assert all((result.report.parent / path).is_file() for path in images + links)
    payload = json.loads(result.json_file.read_text(encoding="utf-8"))
    assert set(payload["tables"]) == set(CSV_NAMES)
    assert payload["design"]["fingerprint_overlap"] == 0
    assert payload["correlation"]["structural_signature_count"] == 12
    with result.csv_files[0].open(encoding="utf-8-sig", newline="") as stream:
        indicator_rows = list(csv.DictReader(stream))
    assert len(indicator_rows) == 22
    assert {row["编码"] for row in indicator_rows[:20]} == {
        f"{letter}{number}" for letter in "ABCD" for number in range(1, 6)}
    with result.csv_files[3].open(encoding="utf-8-sig", newline="") as stream:
        matrix = list(csv.DictReader(stream))
    assert len(matrix) == 20 and len(matrix[0]) == 21
    with result.csv_files[4].open(encoding="utf-8-sig", newline="") as stream:
        sensitivity = list(csv.DictReader(stream))
    assert len(sensitivity) == 120


def test_no_plot_still_exports_all_data_without_figure_links(tmp_path, monkeypatch):
    def forbidden_import():
        raise AssertionError("plot=False must not import matplotlib")
    monkeypatch.setattr(summary_export, "_load_plotting", forbidden_import)
    result = export_evaluation_summary_bundle(tmp_path / "no_plot",
                                              quick=True, plot=False)
    assert len(result.csv_files) == 8 and not result.figure_files
    assert not (result.report.parent / "assets" / "figures").exists()
    report = result.report.read_text(encoding="utf-8")
    assert "assets/figures/" not in report
    assert all((result.report.parent / "assets" / "csv" / name).is_file()
               for name in CSV_NAMES)


def test_missing_matplotlib_gracefully_falls_back(tmp_path, monkeypatch):
    def missing():
        raise ImportError("simulated missing matplotlib")
    monkeypatch.setattr(summary_export, "_load_plotting", missing)
    result = export_evaluation_summary_bundle(tmp_path / "missing_plot", quick=True)
    assert len(result.csv_files) == 8 and not result.figure_files
    assert result.warnings and "matplotlib" in result.warnings[0]
    assert result.report.is_file() and result.json_file.is_file()
    assert "assets/figures/" not in result.report.read_text(encoding="utf-8")
    assert json.loads(result.json_file.read_text(encoding="utf-8"))["warnings"]


def test_publication_report_uses_compact_tables_and_complete_links(quick_bundle):
    report = quick_bundle.report.read_text(encoding="utf-8")
    table_lines = [line for line in report.splitlines() if line.startswith("|")]
    assert table_lines
    assert max(line.count("|") - 1 for line in table_lines) <= 13
    assert all(f"assets/csv/{name}" in report for name in CSV_NAMES)
    assert all(f"![图 S{i}" in report for i in range(1, 8))
    assert all(f"assets/figures/{name}.png" in report
               for name in FIGURE_NAMES)


@pytest.mark.parametrize("kwargs", (
    {"seed_diag": 2042, "seed_val": 2042},
    {"formats": ("pdf",)},
    {"formats": ()},
    {"quick": "yes"},
    {"plot": 1},
))
def test_invalid_options_leave_no_output(tmp_path, kwargs):
    target = tmp_path / "invalid"
    with pytest.raises(ValueError):
        export_evaluation_summary_bundle(target, **kwargs)
    assert not target.exists()
