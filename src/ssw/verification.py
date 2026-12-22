"""从环境快照和导出事件独立复核状态、16 项指标与 Q*。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace
from math import isclose, isfinite, log, prod
from pathlib import Path
from statistics import mean

from .environment import load_environment, load_evaluation_config
from .models import State, TaskPath
from .topology import path_edges


CHECKS = ("sample_completeness", "fault_legality", "event_order",
          "operation_cost", "final_assignment", "capacity_and_deadline",
          "effectiveness_replay", "indicator_recalculation", "weight_and_score",
          "export_consistency")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _same(actual, recorded: str, context: str) -> None:
    if actual is None:
        assert recorded == "", context
    elif isinstance(actual, bool):
        assert recorded.lower() == str(actual).lower(), context
    elif isinstance(actual, (int, float)):
        assert recorded and isclose(actual, float(recorded), rel_tol=1e-9,
                                    abs_tol=1e-10), context
    else:
        assert actual == recorded, context


def _path(text: str) -> TaskPath | None:
    value = json.loads(text)["path"]
    return TaskPath(**value) if value else None


def _value(env, state: State, tid: str) -> float:
    path = state.assignment_map()[tid]
    if path is None or any(rid not in state.available_nodes or
                           rid not in state.prepared_resources
                           for rid in path.resources):
        return 0.0
    if any(edge not in state.available_edges or edge not in state.active_edges
           for edge in path_edges(path, env.task_map()[tid])):
        return 0.0
    nodes = env.node_map()
    return prod(nodes[rid].capability for rid in path.resources)


def _network(env, state: State) -> float:
    return sum(task.weight * _value(env, state, task.task_id)
               for task in env.tasks) / sum(task.weight for task in env.tasks)


def _gini(values: list[float]) -> float:
    if not values or sum(values) == 0:
        return 0.0
    ordered = sorted(values)
    return sum((2*i-len(values)-1)*value for i, value in enumerate(ordered, 1)) / (
        len(values) * sum(values))


def _required(task, path: TaskPath) -> tuple[str, ...]:
    return (f"TS:{task.target_id}:{path.sensor}",
            f"SD:{path.sensor}:{path.decision}",
            f"DI:{path.decision}:{path.interceptor}",
            f"IT:{path.interceptor}:{task.target_id}")


def _candidates(env, task, state: State) -> tuple[TaskPath, ...]:
    nodes, edges = env.node_map(), env.edge_map()
    found = []
    for sensor in (n for n in env.nodes if n.kind == "S"):
        for decision in (n for n in env.nodes if n.kind == "D"):
            for interceptor in (n for n in env.nodes if n.kind == "I"):
                path = TaskPath(task.task_id, sensor.node_id, decision.node_id,
                                interceptor.node_id)
                if any(rid not in state.available_nodes or
                       nodes[rid].capability < minimum for rid, minimum in
                       zip(path.resources, task.min_capability)):
                    continue
                required = _required(task, path)
                if any(eid not in state.available_edges or eid not in edges
                       for eid in required):
                    continue
                delay = sum(nodes[rid].processing_time_s for rid in path.resources)
                delay += sum(edges[eid].delay_s for eid in required)
                if delay <= task.deadline_s + 1e-12:
                    found.append(path)
    return tuple(found)


def _validate_plan_independently(env, damaged: State,
                                 plan: dict[str, TaskPath | None]) -> bool:
    if set(plan) != set(env.task_map()) or len(plan) != len(env.tasks):
        return False
    usage = Counter()
    for task in env.tasks:
        path = plan[task.task_id]
        if path is None:
            continue
        if path.task_id != task.task_id or path not in _candidates(env, task, damaged):
            return False
        usage.update(path.resources)
    nodes = env.node_map()
    return all(usage[rid] <= nodes[rid].capacity for rid in usage)


def _validate_final_independently(env, state: State) -> bool:
    if not _validate_plan_independently(env, state, state.assignment_map()):
        return False
    return all(path is None or
               (all(rid in state.prepared_resources for rid in path.resources) and
                all(eid in state.active_edges for eid in _required(
                    env.task_map()[tid], path)))
               for tid, path in state.assignments)


def _potential(env, damaged: State) -> dict[str, float]:
    old = env.initial_state.assignment_map()
    nodes = env.node_map()
    counts, plan_counts = [], []
    for task in env.tasks:
        tid = task.task_id
        other_load = Counter(rid for other, path in damaged.assignments
                             if other != tid and path is not None and
                             _value(env, damaged, other) > 0
                             for rid in path.resources)
        for index, role in enumerate("SDI"):
            counts.append(sum(node.kind == role and node.node_id != old[tid].resources[index]
                              and node.node_id in damaged.available_nodes
                              and node.capability >= task.min_capability[index]
                              and other_load[node.node_id] < node.capacity
                              for node in env.nodes))
        plan_counts.append(sum(path != old[tid] and all(
            other_load[rid] < nodes[rid].capacity for rid in path.resources)
                               for path in _candidates(env, task, damaged)))
    return dict(RSC=sum(value > 0 for value in counts)/len(counts), NAR=mean(counts),
                LCR=sum(value > 0 for value in plan_counts)/len(plan_counts),
                ALN=mean(plan_counts))


def _expected_sequence(env, damaged: State,
                       plan: dict[str, TaskPath | None] | None
                       ) -> list[tuple[str, str, tuple[str, ...], float]]:
    """由全局差分独立导出必要事件清单，防止漏报仍能得到合法终态。"""
    if plan is None:
        return []
    old = damaged.assignment_map()
    changed = tuple(sorted(tid for tid in plan if old[tid] != plan[tid]))
    if not changed:
        return []
    activation_s, bind_s, link_s = env.operation_durations_s
    sequence = []
    resources = {rid for tid in changed if plan[tid] is not None
                 for rid in plan[tid].resources}
    for rid in sorted(resources - damaged.prepared_resources):
        related = tuple(tid for tid in changed if plan[tid] is not None
                        and rid in plan[tid].resources)
        sequence.append(("RESOURCE_ACTIVATE", rid, related, activation_s))
    final_sd = {path_edges(path, env.task_map()[tid])[1]
                for tid, path in plan.items() if path is not None}
    for edge in sorted(final_sd - damaged.active_edges):
        related = tuple(tid for tid, path in plan.items() if path is not None and
                        path_edges(path, env.task_map()[tid])[1] == edge)
        sequence.append(("SD_LINK_ENABLE", edge, related, link_s))
    for tid in changed:
        previous, target = old[tid], plan[tid]
        if previous is not None:
            for slot, rid in enumerate(previous.resources):
                if target is None or target.resources[slot] != rid:
                    sequence.append(("TASK_UNBIND", rid, (tid,), bind_s))
    for tid in changed:
        previous, target = old[tid], plan[tid]
        if target is not None:
            for slot, rid in enumerate(target.resources):
                if previous is None or previous.resources[slot] != rid:
                    sequence.append(("TASK_BIND", rid, (tid,), bind_s))
    for tid in changed:
        sequence.append(("TASK_SWITCH", tid, (tid,), 0.0))
    for edge in sorted((damaged.active_edges-final_sd) & damaged.available_edges):
        if edge.startswith("SD:"):
            related = tuple(tid for tid in changed if old[tid] is not None and
                            path_edges(old[tid], env.task_map()[tid])[1] == edge)
            sequence.append(("SD_LINK_DISABLE", edge, related, link_s))
    return sequence


def _ahp(matrix) -> tuple[float, ...]:
    n = len(matrix)
    weights = [1/n]*n
    for _ in range(10000):
        values = [sum(row[j]*weights[j] for j in range(n)) for row in matrix]
        updated = [value/sum(values) for value in values]
        if max(abs(a-b) for a,b in zip(weights,updated)) < 1e-13:
            return tuple(updated)
        weights = updated
    return tuple(weights)


def _verify(directory: Path, progress: dict) -> dict[str, int]:
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    settings = json.loads((directory/"experiment_config.json").read_text(encoding="utf-8"))
    for key in ("seeds", "scenarios", "strategies", "budget", "horizon_s", "alpha"):
        assert manifest[key] == settings[key], f"experiment config {key}"
    root = Path(__file__).resolve().parents[2]
    for relative, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == expected, relative
    assert hashlib.sha256((directory/"environment_snapshot.json").read_bytes()).hexdigest() == manifest["environment_sha256"]
    assert hashlib.sha256((directory/"evaluation_config_snapshot.json").read_bytes()).hexdigest() == manifest["evaluation_config_sha256"]
    env = load_environment(directory/"environment_snapshot.json")
    config = load_evaluation_config(directory/"evaluation_config_snapshot.json")
    assert env.environment_id == manifest["environment_id"]
    assert config["evaluation_schema_version"] == manifest["evaluation_schema_version"]
    names = ("sample_info", "node_state", "edge_state", "task_state",
             "alternative_resource", "alternative_plan", "event_log", "time_log",
             "cost_log", "resource_load", "indicator_raw", "indicator_normalized",
             "dimension_scores", "evaluation_result", "recovery_timeline")
    tables = {name: _read(directory/"tables"/f"{name}.csv") for name in names}
    samples = tables["sample_info"]
    expected = {f"{seed}:{scene}:{strategy}" for seed in manifest["seeds"]
                for scene in manifest["scenarios"] for strategy in manifest["strategies"]}
    ids = [row["sample_id"] for row in samples]
    assert len(ids) == len(expected) == len(set(ids)) and set(ids) == expected, "sample set"
    progress.update(sample_count=len(samples), event_count=len(tables["event_log"]),
                    task_state_count=len(tables["task_state"]))
    grouped = {}
    for name, rows in tables.items():
        bucket = defaultdict(list)
        for row in rows:
            bucket[row["sample_id"]].append(row)
        assert set(bucket) <= expected, f"{name}: unexpected sample"
        if name not in {"event_log"}:
            assert set(bucket) == expected, f"{name}: missing sample"
        grouped[name] = bucket
    progress["checks"]["sample_completeness"] = True
    normalized_rows = []
    score_rows = []
    for sample in samples:
        sid = sample["sample_id"]
        progress["sample_id"] = sid
        progress["check"] = "fault_legality"
        assert sample["evaluation_schema_version"] == config["evaluation_schema_version"]
        objects = sample["fault_objects"].split("|")
        assert 1 <= len(objects) <= 2 and len(set(objects)) == len(objects), sid
        nodes, edges = env.node_map(), env.edge_map()
        failed_nodes = {obj for obj in objects if obj in nodes}
        failed_edges = {obj for obj in objects if obj in edges}
        assert len(failed_nodes)+len(failed_edges) == len(objects), sid
        assert all(nodes[obj].kind in "SDI" and obj in env.initial_state.available_nodes
                   for obj in failed_nodes), sid
        assert all(edges[obj].relation == "SD" and obj in env.initial_state.active_edges
                   and obj in env.initial_state.available_edges and
                   edges[obj].source in env.initial_state.available_nodes and
                   edges[obj].target in env.initial_state.available_nodes
                   for obj in failed_edges), sid
        if len(objects) == 2:
            assert len(failed_nodes) == len(failed_edges) == 1, sid
            obj, edge_id = next(iter(failed_nodes)), next(iter(failed_edges))
            assert nodes[obj].kind == "D" and obj not in (
                edges[edge_id].source, edges[edge_id].target), sid
        t0 = 1.0
        failed_edges.update(edge.edge_id for edge in env.edges if edge.relation == "SD"
                            and (edge.source in failed_nodes or edge.target in failed_nodes))
        damaged = replace(env.initial_state, time_s=t0,
                          available_nodes=env.initial_state.available_nodes-failed_nodes,
                          available_edges=env.initial_state.available_edges-failed_edges,
                          active_edges=env.initial_state.active_edges-failed_edges)
        affected = tuple(task.task_id for task in env.tasks if
                         _value(env, env.initial_state, task.task_id) >
                         _value(env, damaged, task.task_id)+1e-12)
        _same("|".join(affected), sample["affected"], f"{sid}: affected")
        baseline = sample["strategy"] == "M0"
        evaluations = int(sample["search_evaluations"])
        checks = json.loads(sample["greedy_task_checks_json"])
        assert 0 <= evaluations <= manifest["budget"], f"{sid}: search budget"
        if sample["strategy"] == "Greedy":
            assert set(checks) == set(env.task_map()) and sum(checks.values()) == evaluations, sid
        else:
            assert checks == {} and (evaluations == 0 if baseline else True), sid
        plan = None if baseline else {tid: TaskPath(**value) if value else None
                                     for tid, value in json.loads(sample["plan_json"]).items()}
        if baseline:
            assert sample["plan_json"] == "", sid
        else:
            assert set(plan) == set(env.task_map()), f"{sid}: incomplete GlobalPlan"
            progress["check"] = "capacity_and_deadline"
            assert _validate_plan_independently(env, damaged, plan), f"{sid}: illegal GlobalPlan"
        expected_events = _expected_sequence(env, damaged, plan)
        progress["check"] = "event_order"
        time_rows = grouped["time_log"][sid]
        assert len(time_rows) == 1, sid
        time_row = time_rows[0]
        planning = float(time_row["Tplan"]) if time_row["Tplan"] else None
        t_pe = t0 + planning if planning is not None else None
        _same(t0, time_row["t0"], f"{sid}: t0")
        _same(t_pe, time_row["t_pe"], f"{sid}: t_pe")
        _same(None if baseline else t0, time_row["t_ps"], f"{sid}: t_ps")
        assert (planning is None) == baseline, f"{sid}: planning presence"
        h = t0 + float(manifest["horizon_s"])
        _same(h, time_row["t_h"], f"{sid}: horizon")
        state = damaged
        timeline = [(t0, _network(env, damaged), "FAULT")]
        if t_pe is not None and t_pe <= h:
            timeline.append((t_pe, timeline[0][1], "PLAN_READY"))
        clock = t_pe if t_pe is not None else t0
        phase_order = {"RESOURCE_ACTIVATE":0, "SD_LINK_ENABLE":1,
                       "TASK_UNBIND":2, "TASK_BIND":3,
                       "TASK_SWITCH":4, "SD_LINK_DISABLE":5}
        phase = 0
        switched: set[str] = set()
        seen: set[tuple[str,str,tuple[str,...]]] = set()
        observed_cost = Counter()
        commit_pending = False
        for index, row in enumerate(grouped["event_log"].get(sid, []), 1):
            kind, obj = row["operation_type"], row["object_id"]
            if commit_pending and kind != "TASK_SWITCH":
                timeline.append((clock, _network(env, state), "GLOBAL_COMMIT"))
                commit_pending = False
            related = tuple(row["related_tasks"].split("|")) if row["related_tasks"] else ()
            path = _path(row["path_json"])
            assert index <= len(expected_events), f"{sid}: extra event"
            assert (kind, obj, related) == expected_events[index-1][:3], f"{sid}: missing or reordered event"
            start, end, duration = (float(row[key]) for key in
                                    ("start_time_s", "end_time_s", "duration_s"))
            assert row["event_id"] == f"E{index:04d}" and row["status"] == "APPLIED", sid
            assert kind in phase_order and phase_order[kind] >= phase, f"{sid}: phase"
            phase = phase_order[kind]
            assert (duration >= 0 and isclose(start, clock, abs_tol=1e-10) and
                    isclose(end, start+duration, abs_tol=1e-10) and
                    end <= h+1e-12), f"{sid}: event clock"
            assert (kind,obj,related) not in seen, f"{sid}: duplicate operation"
            seen.add((kind,obj,related))
            assert all(tid in env.task_map() for tid in related), f"{sid}: task reference"
            progress["check"] = "operation_cost"
            activation_s, bind_s, link_s = env.operation_durations_s
            bind_cost, unbind_cost, link_cost = env.operation_costs
            if kind == "RESOURCE_ACTIVATE":
                assert obj in nodes and obj not in state.prepared_resources and obj in state.available_nodes
                assert plan is not None and all(obj in plan[tid].resources for tid in related)
                expected_duration, expected_cost = activation_s, nodes[obj].activation_cost
                state = replace(state, prepared_resources=state.prepared_resources | {obj})
                observed_cost["C_act"] += expected_cost
            elif kind == "SD_LINK_ENABLE":
                assert obj in edges and edges[obj].relation == "SD" and obj in state.available_edges
                assert obj not in state.active_edges and plan is not None
                assert all(plan[tid] is not None and
                           path_edges(plan[tid], env.task_map()[tid])[1] == obj
                           for tid in related)
                expected_duration, expected_cost = link_s, link_cost
                state = replace(state, active_edges=state.active_edges | {obj})
                observed_cost["C_link"] += expected_cost
            elif kind in {"TASK_UNBIND", "TASK_BIND"}:
                assert len(related) == 1 and plan is not None, sid
                tid = related[0]
                assert tid not in switched, sid
                previous = state.assignment_map()[tid]
                target = plan[tid]
                if kind == "TASK_UNBIND":
                    assert previous is not None and obj in previous.resources
                    slot = previous.resources.index(obj)
                    assert target is None or target.resources[slot] != obj
                    expected_cost = unbind_cost if obj in damaged.available_nodes else 0.0
                else:
                    assert target is not None and obj in target.resources and obj in state.prepared_resources
                    slot = target.resources.index(obj)
                    assert previous is None or previous.resources[slot] != obj
                    expected_cost = bind_cost
                expected_duration = bind_s
                observed_cost["C_bind"] += expected_cost
            elif kind == "TASK_SWITCH":
                assert len(related) == 1 and related[0] == obj and obj not in switched
                assert plan is not None and path == plan[obj]
                assignments = state.assignment_map()
                assignments[obj] = path
                state = replace(state, assignments=tuple(sorted(assignments.items())))
                switched.add(obj)
                expected_duration, expected_cost = 0.0, 0.0
                commit_pending = True
            else:
                assert obj in state.active_edges and obj in state.available_edges
                assert obj in edges and edges[obj].relation == "SD"
                assert not any(path is not None and
                               path_edges(path, env.task_map()[tid])[1] == obj
                               for tid, path in state.assignments), sid
                expected_duration, expected_cost = link_s, link_cost
                state = replace(state, active_edges=state.active_edges - {obj})
                observed_cost["C_link"] += expected_cost
            _same(expected_duration, row["duration_s"], f"{sid}: duration")
            _same(expected_cost, row["cost"], f"{sid}: event cost")
            clock = end
            state = replace(state, time_s=clock)
            if kind != "TASK_SWITCH":
                timeline.append((clock, _network(env, state), "OPERATION"))
            progress["check"] = "event_order"
        if commit_pending:
            timeline.append((clock, _network(env, state), "GLOBAL_COMMIT"))
        completed = time_row["completed"].lower() == "true"
        if completed:
            assert len(grouped["event_log"].get(sid, [])) == len(expected_events), f"{sid}: missing event"
            assert time_row["incomplete_reason"] == "", f"{sid}: unexpected censor reason"
        elif t_pe is not None and t_pe > h + 1e-12:
            assert not grouped["event_log"].get(sid) and time_row["incomplete_reason"] == "PLANNING_EXCEEDS_WINDOW", sid
        else:
            assert len(grouped["event_log"].get(sid, [])) < len(expected_events), sid
            assert clock + expected_events[len(grouped["event_log"].get(sid, []))][3] > h + 1e-12, sid
            assert time_row["incomplete_reason"] == "EXECUTION_EXCEEDS_WINDOW", sid
        t_es = t_pe if not baseline and expected_events and t_pe is not None and t_pe <= h else None
        _same(t_es, time_row["t_es"], f"{sid}: t_es")
        t_f = clock if completed and grouped["event_log"].get(sid) else None
        _same(t_f, time_row["t_f"], f"{sid}: t_f")
        _same(t_f-t_es if t_f is not None and t_es is not None else None,
              time_row["Texec"], f"{sid}: Texec")
        _same(planning+(t_f-t_es) if planning is not None and t_f is not None and
              t_es is not None else None, time_row["Ttotal"], f"{sid}: Ttotal")
        progress["check"] = "final_assignment"
        if completed and plan is not None:
            assert state.assignment_map() == plan, f"{sid}: final GlobalPlan"
        timeline.append((h, _network(env, state), "HORIZON"))
        task_rows = grouped["task_state"][sid]
        assert len(task_rows) == len(env.tasks), f"{sid}: task state count"
        task_by_id = {row["task_id"]:row for row in task_rows}
        assert set(task_by_id) == set(env.task_map()), sid
        for tid, row in task_by_id.items():
            final_path = json.loads(row["final_path_json"])[tid]
            assert (TaskPath(**final_path) if final_path else None) == state.assignment_map()[tid], sid
            for field, current in (("E0",env.initial_state),( "Ed",damaged),( "Er",state)):
                _same(_value(env,current,tid), row[field], f"{sid}:{tid}:{field}")
            _same(tid in affected,row["affected"],f"{sid}:{tid}: affected")
            _same(tid in affected and
                  _value(env,state,tid)>_value(env,damaged,tid)+1e-12,
                  row["recovered"],f"{sid}:{tid}: recovered")
        progress["check"] = "capacity_and_deadline"
        final_valid = completed and _validate_final_independently(env, state)
        if completed and not baseline:
            assert final_valid, f"{sid}: final constraints"
        progress["check"] = "effectiveness_replay"
        raw_rows = grouped["indicator_raw"][sid]
        assert len(raw_rows) == 1, sid
        raw = raw_rows[0]
        p0,pd,pr = (_network(env,current) for current in (env.initial_state,damaged,state))
        for name,value in (("P0",p0),("Pd",pd),("Pr",pr)):
            _same(value,raw[name],f"{sid}:{name}")
        minimum = min(point[1] for point in timeline)
        t_min = next(t for t,p,_ in timeline if abs(p-minimum)<=1e-12)
        t_r = None
        if completed and pr>minimum+1e-12:
            for index,(t,p,_) in enumerate(timeline):
                if abs(p-pr)<=1e-12 and all(abs(later[1]-pr)<=1e-12
                                           for later in timeline[index:]):
                    t_r=t
                    break
        vrec=(pr-minimum)/(t_r-t_min) if t_r is not None and t_r>t_min+1e-12 else 0.0
        for name,value in (("Pmin",minimum),("t_min",t_min),("t_r",t_r),("Vrec",vrec)):
            target=raw if name=="Pmin" else time_row
            _same(value,target[name],f"{sid}:{name}")
        progress["check"] = "operation_cost"
        cost_rows=grouped["cost_log"][sid]
        assert len(cost_rows)==3 and {row["cost_type"] for row in cost_rows}=={
            "C_act","C_bind","C_link"},sid
        for row in cost_rows:
            _same(observed_cost[row["cost_type"]],row["amount"],f"{sid}:cost")
        progress["check"]="indicator_recalculation"
        expected_raw=_potential(env,damaged)
        recovered=tuple(tid for tid in affected if _value(env,state,tid)>
                        _value(env,damaged,tid)+1e-12)
        complete=tuple(tid for tid in affected if _value(env,state,tid)+1e-12>=
                       _value(env,env.initial_state,tid))
        raw_depths=[(_value(env,state,tid)-_value(env,damaged,tid))/(
            _value(env,env.initial_state,tid)-_value(env,damaged,tid)) for tid in affected]
        depths=[min(1,max(0,depth)) for depth in raw_depths]
        load=Counter(rid for tid,path in state.assignments if path is not None
                     and _value(env,state,tid)>0 for rid in path.resources)
        expected_raw.update(Tplan=planning,
                            Texec=t_f-t_es if t_f is not None and t_es is not None else None,
                            Vrec=vrec,Svalid=None if baseline else 1.0,
                            TCR=len(recovered)/len(affected) if affected else None,
                            ATR=mean(depths) if depths else None,
                            NER=min(1,max(0,(pr-pd)/(p0-pd))) if p0>pd+1e-12 else None,
                            FTR=len(complete)/len(affected) if affected else None,
                            CAI=observed_cost["C_act"]/len(env.tasks),
                            CBI=observed_cost["C_bind"]/len(env.tasks),
                            CLI=observed_cost["C_link"]/len(env.tasks),
                            RLB=mean(1-_gini([load[node.node_id]/node.capacity
                                              for node in env.nodes if node.kind==kind
                                              and node.node_id in state.available_nodes])
                                     for kind in "SDI"))
        assert len(expected_raw)==16,sid
        _same(mean(raw_depths) if raw_depths else None,raw["ATR_unclipped"],
              f"{sid}:ATR_unclipped")
        _same((pr-pd)/(p0-pd) if p0>pd+1e-12 else None,raw["NER_unclipped"],
              f"{sid}:NER_unclipped")
        for name,value in expected_raw.items():
            _same(value,raw[name],f"{sid}:{name}")
        status=("NO_EFFECT" if not affected else "WINDOW_LIMITED" if not completed
                else "NO_RECOVERY" if pr<=pd+1e-12 else "VALID")
        _same(status,raw["status"],f"{sid}:status")
        _same(status,sample["status"],f"{sid}:sample status")
        progress["check"]="export_consistency"
        exported_timeline=grouped["recovery_timeline"][sid]
        assert len(exported_timeline)==len(timeline),sid
        for (t,p,cause),row in zip(timeline,exported_timeline):
            _same(t,row["time_s"],f"{sid}:timeline time")
            _same(p,row["P"],f"{sid}:timeline P")
            _same(cause,row["cause"],f"{sid}:timeline cause")
        node_rows=grouped["node_state"][sid]
        assert len(node_rows)==len(env.nodes) and {row["node_id"] for row in node_rows}==set(nodes),sid
        for row in node_rows:
            _same(row["node_id"] in state.available_nodes,row["available"],f"{sid}:node")
        edge_rows=grouped["edge_state"][sid]
        assert len(edge_rows)==len(env.edges) and {row["edge_id"] for row in edge_rows}==set(edges),sid
        for row in edge_rows:
            _same(row["edge_id"] in state.available_edges,row["available"],f"{sid}:edge")
            _same(row["edge_id"] in state.active_edges,row["active"],f"{sid}:active")
        resource_rows=grouped["resource_load"][sid]
        assert len(resource_rows)==20,sid
        for row in resource_rows:
            node=nodes[row["resource_id"]]
            _same(load[node.node_id],row["load"],f"{sid}:load")
            _same(load[node.node_id]/node.capacity,row["utilization"],f"{sid}:util")
        progress["check"]="weight_and_score"
        normalized=grouped["indicator_normalized"][sid]
        assert len(normalized)==1,sid
        normalized=normalized[0]
        calculated={}
        for name in (n for group in config["dimensions"].values() for n in group):
            value=expected_raw[name]
            if value is None:
                score=None if baseline else 0.0
            elif name in config["lower_is_better"]:
                score=1/(1+value/config["references"][name])
            elif name in {"NAR","ALN","Vrec"}:
                score=value/(value+config["references"][name])
            else:
                score=min(1,max(0,value))
            calculated[name]=score
            _same(score,normalized[name],f"{sid}:{name}:normalized")
        normalized_rows.append(dict(sample_id=sid,strategy=sample["strategy"],**calculated))
        score_rows.append((sid,baseline,final_valid,pr,pd,calculated))
    progress["checks"]={name:name!="weight_and_score" for name in CHECKS}
    weights_record=json.loads((directory/"weight_record.json").read_text(encoding="utf-8"))
    n=sum(row["strategy"]!="M0" for row in normalized_rows)
    assert weights_record["sample_count"]==n
    combined={}
    for dimension,names in config["dimensions"].items():
        prior=_ahp(config["ahp_matrices"][dimension])
        differences=[]
        for name in names:
            values=[row[name] for row in normalized_rows if row["strategy"]!="M0"]
            assert len(values)==n and all(isinstance(x,(int,float)) and isfinite(x)
                                          for x in values)
            total=sum(values)
            if n<2 or total==0 or len(set(values))==1:
                differences.append(0.0)
            else:
                probabilities=[value/total for value in values]
                differences.append(max(0,1+sum(p*log(p) for p in probabilities
                                             if p>0)/log(n)))
        objective=prior if sum(differences)<=1e-15 else tuple(
            value/sum(differences) for value in differences)
        _same(n, str(weights_record["entropy"][dimension]["sample_count"]), dimension)
        for value,recorded in zip(objective,weights_record["entropy"][dimension]["weights"]):
            assert isclose(value,recorded,abs_tol=1e-10),dimension
        alpha=float(manifest["alpha"])
        products=[a**alpha*e**(1-alpha) for a,e in zip(prior,objective)]
        combined[dimension]=tuple(value/sum(products) for value in products)
        for value,recorded in zip(combined[dimension],weights_record["combined"][dimension]):
            assert isclose(value,recorded,abs_tol=1e-10),dimension
    for sid,baseline,final_valid,pr,pd,normalized in score_rows:
        dim_rows=grouped["dimension_scores"][sid]
        score=grouped["evaluation_result"][sid]
        assert len(dim_rows)==len(score)==1,sid
        dimensions={name:sum(weight*normalized[indicator]
                             for weight,indicator in zip(combined[name],names))
                    for name,names in config["dimensions"].items()} if not baseline else {
                        name:None for name in config["dimensions"]}
        for name,value in dimensions.items():
            _same(value,dim_rows[0][name],f"{sid}:dimension {name}")
        q=sum(config["top_weights"][name]*value for name,value in
              dimensions.items()) if not baseline else None
        gate=not baseline and final_valid and pr>pd+1e-12
        for name,value in (("Q",q),("Q_star",q if gate else 0.0),("gate",gate)):
            _same(value,score[0][name],f"{sid}:{name}")
    progress["checks"]["weight_and_score"]=True
    return dict(samples=len(samples),events=len(tables["event_log"]),
                replayed=len(samples),target_rows=len(tables["task_state"]))


def verify_batch(directory: Path) -> dict[str,int]:
    progress=dict(sample_count=0,event_count=0,task_state_count=0,sample_id=None,
                  check="sample_completeness",checks={name:False for name in CHECKS})
    try:
        counts=_verify(directory,progress)
    except Exception as exc:
        report=dict(passed=False,sample_count=progress["sample_count"],
                    event_count=progress["event_count"],
                    task_state_count=progress["task_state_count"],
                    checks=progress["checks"],errors=[dict(
                        sample_id=progress["sample_id"],check=progress["check"],
                        reason=str(exc))])
        (directory/"verification_report.json").write_text(json.dumps(
            report,ensure_ascii=False,indent=2),encoding="utf-8")
        raise AssertionError(f"{progress['sample_id']}: {progress['check']}: {exc}") from exc
    report=dict(passed=True,sample_count=counts["samples"],
                event_count=counts["events"],task_state_count=counts["target_rows"],
                checks={name:True for name in CHECKS},errors=[])
    (directory/"verification_report.json").write_text(json.dumps(
        report,ensure_ascii=False,indent=2),encoding="utf-8")
    return counts
