"""只读重放既有正式输入，量化配置解除绑定对 X41/WP 的影响。"""

import argparse
import csv
import sys
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.comprehensive_eval import aggregate_indices
import ssw.thesis_experiments as thesis
import ssw.thesis_stage4 as stage4
from ssw.simulation import EventKind


def _changed_counts(samples):
    previous = {a.task_id: a for a in samples[0].assignments}
    counts = []
    for sample in samples:
        if sample.kind != EventKind.ACTIVATION:
            continue
        current = {a.task_id: a for a in sample.assignments}
        changed = 0
        for task_id in previous.keys() | current.keys():
            left, right = previous.get(task_id), current.get(task_id)
            if left is None or right is None:
                changed += 3
            else:
                changed += sum(a != b for a, b in zip(left.resource_ids,
                                                        right.resource_ids))
        counts.append(changed)
        previous = current
    return counts


def _legacy_counts(samples):
    """仅为与未覆盖的正式输出对齐，重算修复前的漏计口径。"""
    previous = {a.task_id: a for a in samples[0].assignments}
    counts = []
    for sample in samples:
        if sample.kind != EventKind.ACTIVATION:
            continue
        current = {a.task_id: a for a in sample.assignments
                   if sample.task_satisfaction[a.task_id]}
        changed = sum(sum(a != b for a,b in zip(previous[tid].resource_ids,
                                                binding.resource_ids))
                      for tid,binding in current.items() if tid in previous)
        counts.append(changed)
        previous = current
    return counts


def _capture(run):
    counts = _changed_counts(run.result.samples)
    legacy = _legacy_counts(run.result.samples)
    if counts:
        corrected = 1 - fmean(counts) / (3 * len(run.result.network.tasks))
        corrected_raw = fmean(counts)
        old = 1 - fmean(legacy) / (3 * len(run.result.network.tasks))
        old_raw = fmean(legacy)
    else:
        corrected = run.indicators["X41"]
        corrected_raw = None
        old = corrected
        old_raw = None
    if abs(corrected-run.indicators["X41"]) > 1e-12:
        raise AssertionError("current X41 differs from independent slot count")
    old_values = dict(run.indicators)
    old_values["X41"] = old
    _, old_wp, old_ws = aggregate_indices(old_values)
    values = dict(run.indicators)
    values["X41"] = corrected
    _, wp, ws = aggregate_indices(values)
    return dict(scenario=run.scenario_name, policy=run.policy_name,
                old_x41=old, new_x41=corrected,
                old_raw_slots=old_raw,
                new_raw_slots=corrected_raw, old_wp=old_wp, new_wp=wp,
                old_ws=old_ws, new_ws=ws, activations=run.activation_count)


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="仅检查快速流程")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/technical_audit")
    args = parser.parse_args()
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    full = not args.quick
    captured_thesis = []
    captured_stage4 = []
    thesis_original = thesis.evaluate_batch_comprehensive
    stage4_original = stage4.evaluate_batch_comprehensive

    def thesis_record(*call_args, **kwargs):
        batch = thesis_original(*call_args, **kwargs)
        captured_thesis.extend(_capture(run) for run in batch.runs
                               if not run.scenario_name.startswith("E4B_"))
        return batch

    def stage4_record(*call_args, **kwargs):
        batch = stage4_original(*call_args, **kwargs)
        captured_stage4.extend(_capture(run) for run in batch.runs)
        return batch

    thesis.evaluate_batch_comprehensive = thesis_record
    stage4.evaluate_batch_comprehensive = stage4_record
    thesis.run_thesis_experiments(quick=args.quick, seed=args.seed)
    stage4.run_stage4_expansion(quick=args.quick, seed=args.seed,
                                feasibility_budget=500)
    if full:
        original_thesis = _read(Path("outputs/thesis_drc_evaluation") /
                                "03_per_replicate_indicators.csv")
        root = Path("outputs/thesis_stage4_expansion")
        original_stage4 = sum((_read(root / name) for name in (
            "02_independent_topology_runs_100n.csv",
            "03_independent_topology_runs_500n.csv",
            "04_difficulty_grid_runs.csv")), [])
        if len(captured_thesis) != len(original_thesis) or len(captured_stage4) != len(original_stage4):
            raise AssertionError("replay row count differs from saved formal data")
        for captured, saved in zip(captured_thesis, original_thesis):
            if (captured["scenario"] != saved["scenario"] or
                    captured["policy"] != saved["policy"] or
                    abs(captured["old_wp"] - float(saved["wp"])) > 1e-12):
                raise AssertionError("stage-three formal input replay differs")
        for captured, saved in zip(captured_stage4, original_stage4):
            if (captured["policy"] != saved["policy"] or
                    abs(captured["old_wp"] - float(saved["wp"])) > 1e-12):
                raise AssertionError("stage-four formal input replay differs")
        for captured, saved in zip(captured_thesis, original_thesis):
            captured.update(stage="3", experiment=saved["experiment"],
                            condition=saved["condition"], variant=saved["variant"],
                            nodes=saved["nodes"])
        for captured, saved in zip(captured_stage4, original_stage4):
            captured.update(stage="4", experiment=saved["cohort"],
                            condition=saved["condition"], variant=saved["variant"],
                            nodes=saved["network_n"])
    rows = [r for r in (*captured_thesis, *captured_stage4)
            if abs(r["new_x41"] - r["old_x41"]) > 1e-12]
    path = destination / ("x41_scope_quick.csv" if args.quick else "x41_scope_formal.csv")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else
                                ["scenario", "policy", "old_x41", "new_x41"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"replayed stage3={len(captured_thesis)}, stage4={len(captured_stage4)}")
    print(f"X41 changed: stage3={sum(r['stage']=='3' for r in rows) if full else 'quick'}, "
          f"stage4={sum(r['stage']=='4' for r in rows) if full else 'quick'}")
    print(f"scope data: {path.resolve()}")


if __name__ == "__main__":
    main()
