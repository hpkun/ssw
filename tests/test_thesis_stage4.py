"""第四阶段补充实验的配对设计、证据边界与导出验收。"""

from dataclasses import replace

import pytest

from ssw.air_combat import generate_air_combat_mission_network
from ssw.thesis_stage4 import (_reserve_downgrade, run_stage4_expansion)
from ssw.thesis_stage4_report import export_stage4
from ssw.validation import validate_configuration


@pytest.fixture(scope="module")
def quick_data():
    return run_stage4_expansion(quick=True, seed=42, feasibility_budget=100)


def test_fixed_topology_audit_detects_pseudoreplication(quick_data):
    audit = {row["k"]: row for row in quick_data.audit_rows}
    assert audit[10]["nominal_replicates"] == 20
    assert audit[10]["unique_attack_sets"] == 1
    assert audit[4]["unique_attack_sets"] > 1
    assert len({r["topology_seed"] for r in quick_data.ensemble_rows}) == 2


def test_reserve_stress_preserves_initial_configuration_and_budget():
    bundle = generate_air_combat_mission_network(100, seed=5042, edges_per_node=5)
    original = bundle.network
    bindings = bundle.initial_assignments
    used = {rid for a in bindings for rid in a.resource_ids}
    low = _reserve_downgrade(original, bindings, .5, 123)
    high = _reserve_downgrade(original, bindings, 1.0, 123)
    before = {r.resource_id: r for r in original.resources}
    after_low = {r.resource_id: r for r in low.resources}
    after_high = {r.resource_id: r for r in high.resources}
    changed_low = {rid for rid in before if before[rid].capacity != after_low[rid].capacity}
    changed_high = {rid for rid in before if before[rid].capacity != after_high[rid].capacity}
    assert changed_low <= changed_high
    assert all(rid not in used and before[rid].capacity > 1 for rid in changed_high)
    assert all(after_high[rid].capacity == 1 for rid in changed_high)
    assert validate_configuration(low, bindings).valid
    assert validate_configuration(high, bindings).valid


def test_paired_design_and_evidence_are_consistent(quick_data):
    assert (len(quick_data.ensemble_rows), len(quick_data.scale_rows),
            len(quick_data.stress_rows), len(quick_data.evidence_rows)) == (80, 16, 216, 8)
    attack_groups = {}
    for row in quick_data.stress_rows:
        key = row["topology_seed"], row["intensity"]
        attack_groups.setdefault(key, set()).add(row["attack_fingerprint"])
    assert all(len(fingerprints) == 1 for fingerprints in attack_groups.values())
    assert all(row["search_status"] in ("FEASIBLE", "INFEASIBLE", "UNKNOWN")
               and row["fused_status"] in ("FEASIBLE", "INFEASIBLE", "UNKNOWN")
               for row in quick_data.evidence_rows)
    assert all(not row["verified_witness"] or row["fused_status"] == "FEASIBLE"
               for row in quick_data.evidence_rows)
    assert all(row["samples"] == 2 for row in quick_data.paired_rows
               if row["network_n"] == 100)


def test_repeated_quick_experiment_is_deterministic(quick_data):
    repeated = run_stage4_expansion(quick=True, seed=42, feasibility_budget=100)
    assert replace(quick_data, wall_seconds=0.0) == replace(repeated, wall_seconds=0.0)


def test_stage4_export_contains_reproducible_tables_and_figure_pairs(quick_data,
                                                                       tmp_path):
    exported = export_stage4(quick_data, tmp_path / "stage4")
    assert len(exported.csv_paths) == 8
    assert len(exported.image_paths) == 26
    assert all(path.exists() and path.stat().st_size > 0
               for path in (*exported.csv_paths, *exported.image_paths,
                            exported.json_path, exported.report_path))
    assert all(path.read_bytes().startswith(b"\xef\xbb\xbf")
               for path in exported.csv_paths)
    report = exported.report_path.read_text(encoding="utf-8")
    assert "固定拓扑伪重复审计" in report
    assert "27 格汇总" in report
    assert "fig20_independent_topology_four_dimensions.png" in report
    assert "fig21_paired_airspace_network_and_jamming.png" in report
