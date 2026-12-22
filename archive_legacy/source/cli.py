"""第二章 68 节点建模、故障与预设配置事件演示。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .disturbances import FaultEvent, apply_fault
from .generator import generate_network
from .loops import iter_loops, search_loops
from .models import INFO_RELATIONS, LOOP_TEMPLATES, CombatLoop, GeneratedNetwork
from .operations import OperationRequest, summarize_costs
from .parameters import ModelParameters
from .persistence import load_record, save_record
from .simulation import simulate
from .topology import relation_counts
from .validation import validate_configuration


def preset_repair(bundle: GeneratedNetwork, fault: FaultEvent
                  ) -> tuple[OperationRequest, ...]:
    """第二章演示用固定顺序配置操作，不作为第三章优化策略。"""
    network = bundle.network
    damaged = apply_fault(network, bundle.initial_state, fault)
    target_id = bundle.initial_state.assignments[0][0]
    old_loop = damaged.assigned_loop(target_id)
    edges = {edge.edge_id: edge for edge in network.allowed_edges}
    for loop in iter_loops(network, target_id, ("CL1",)):
        if any(rid not in damaged.available_nodes for rid in loop.resources):
            continue
        assignments = damaged.assignment_map()
        assignments[target_id] = loop
        trial = replace(damaged, assignments=tuple(assignments.items()),
                        prepared_resources=damaged.prepared_resources | set(loop.resources),
                        configured_info_edges=damaged.configured_info_edges | {
                            edge_id for edge_id in loop.edge_ids
                            if edges[edge_id].relation in INFO_RELATIONS})
        check = validate_configuration(network, trial)
        if not check.is_legal or not check.target_operational[target_id]:
            continue
        requests = [OperationRequest("RESOURCE_ACTIVATE", rid)
                    for rid in loop.resources if rid not in damaged.prepared_resources]
        requests.extend(OperationRequest("LINK_ENABLE", edge_id)
                        for edge_id in loop.edge_ids
                        if edges[edge_id].relation in INFO_RELATIONS
                        and edge_id not in damaged.configured_info_edges)
        old_resources = set(old_loop.resources) if old_loop is not None else set()
        new_resources = set(loop.resources)
        requests.extend(OperationRequest("TASK_UNBIND", target_id, resource_id=rid)
                        for rid in sorted(old_resources - new_resources))
        requests.extend(OperationRequest("TASK_BIND", target_id, loop, resource_id=rid)
                        for rid in sorted(new_resources - old_resources))
        if old_resources == new_resources:
            requests.append(OperationRequest("TASK_BIND", target_id, loop))
        return tuple(requests)
    return ()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/chapter2_demo/seed42.json"))
    args = parser.parse_args()
    params = ModelParameters()
    bundle = generate_network(args.seed, params)
    network, initial = bundle.network, bundle.initial_state
    print(f"seed={args.seed}, generation_attempt={bundle.attempt}")
    print("节点:", {kind: sum(n.node_type == kind for n in network.nodes)
                    for kind in ("S", "D", "I", "T")})
    print("候选边:", relation_counts(network.allowed_edges))
    print("初始边:", relation_counts(network.initial_edge_ids))
    print("循环统计（单目标 T001；超过 200 的类型显式标记截断）:")
    for kind in LOOP_TEMPLATES:
        result = search_loops(network, "T001", (kind,), source="initial",
                              max_results=200)
        print(f"  {kind}: {len(result.loops)}{'+' if result.truncated else ''}")
    print("初始任务配置:")
    for target_id, loop in initial.assignments:
        print(f"  {target_id}: {loop.loop_id if loop else 'None'}")
    print("初始合法且全部运行:",
          validate_configuration(network, initial, require_complete=True).all_targets_operational)
    first = initial.assignments[0][1]
    assert first is not None
    fault = FaultEvent("F001", "NODE_FAILURE", first.resources[0], 1.0)
    requests = preset_repair(bundle, fault)
    trace = simulate(network, initial, (fault,), requests, params)
    damaged = trace.state_at(1.0)
    print("故障节点:", fault.object_id)
    print("故障后原循环保留:", damaged.assigned_loop(first.target_id) == first)
    print("故障后目标运行:",
          validate_configuration(network, damaged).target_operational[first.target_id])
    print("配置操作:")
    for event in trace.operations:
        object_label = event.object_id + (f":{event.resource_id}" if event.resource_id else "")
        print(f"  {event.event_id} {event.operation_type} {object_label} "
              f"{event.start_time:g}->{event.effective_time:g}, cost={event.cost:.3f}")
    costs = summarize_costs(trace.operations)
    print(f"分类成本: activation={costs.resource_activation:.3f}, "
          f"assignment={costs.task_assignment:.3f}, "
          f"link={costs.communication_links:.3f}, total={costs.total:.3f}")
    print("状态快照:", len(trace.snapshots), "期末目标运行:",
          validate_configuration(network, trace.final_state).target_operational[first.target_id])
    output = save_record(args.output, bundle, trace, params)
    loaded_bundle, loaded_trace, loaded_params = load_record(output)
    print("保存:", output.resolve())
    print("读取回放一致:", (loaded_bundle, loaded_trace, loaded_params)
          == (bundle, trace, params))


if __name__ == "__main__":
    main()
