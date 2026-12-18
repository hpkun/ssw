"""唯一的工作链闭合与联合资源容量合法性检查。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from .models import ChainAssignment, KillWebNetwork
from .topology import SDITTopology, build_topology


@dataclass(frozen=True)
class ValidationResult:
    is_legal: bool
    target_satisfied: Mapping[str, int]
    resource_usage: Mapping[str, int]
    all_targets_satisfied: bool
    violations: tuple[str, ...]


def validate_assignments(
    network: KillWebNetwork,
    assignments: Iterable[ChainAssignment],
    topology: SDITTopology | None = None,
) -> ValidationResult:
    """部分目标未分配允许；已分配链和全局并发容量必须全部合法。"""
    topo = topology if topology is not None else build_topology(network)
    if topo.network is not network and topo.network != network:
        raise ValueError("topology belongs to a different network snapshot")
    resources = {r.resource_id: r for r in network.resources}
    targets = {t.target_id: t for t in network.targets}
    selected = tuple(assignments)
    counts = Counter(a.target_id for a in selected)
    usage: Counter[str] = Counter()
    users: dict[str, set[str]] = defaultdict(set)
    satisfied = {tid: 0 for tid in targets}
    violations: list[str] = []
    for assignment in selected:
        tid = assignment.target_id
        target = targets.get(tid)
        if target is None:
            violations.append(f"unknown target: {tid}")
            continue
        if counts[tid] != 1:
            violations.append(f"duplicate target assignment: {tid}")
            continue
        okay = True
        for slot, rid in zip(("S", "D", "I"), assignment.resources):
            resource = resources.get(rid)
            if resource is None or resource.resource_type != slot:
                violations.append(f"{tid}: invalid {slot} resource {rid}")
                okay = False
            else:
                usage[rid] += target.demand
                users[rid].add(tid)
        if okay and not topo.closed(tid, *assignment.resources):
            violations.append(f"{tid}: T→S→D→I→T chain is not closed")
            okay = False
        satisfied[tid] = int(okay)
    for rid, amount in usage.items():
        if amount > resources[rid].capacity:
            violations.append(f"capacity exceeded at {rid}: {amount}>{resources[rid].capacity}")
            for tid in users[rid]:
                satisfied[tid] = 0
    legal = not violations
    return ValidationResult(
        legal,
        MappingProxyType(satisfied),
        MappingProxyType(dict(usage)),
        legal and all(satisfied.values()),
        tuple(violations),
    )
