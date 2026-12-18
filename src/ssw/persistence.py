"""版本化 JSON：静态图、状态、故障、操作和快照无损往返。"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from json import dump, load
from pathlib import Path

from .disturbances import FaultEvent
from .generator import generate_network
from .models import (CombatLoop, DirectedEdge, GeneratedNetwork,
                     NetworkDefinition, NetworkState, ResourceNode, TargetNode)
from .operations import OperationEvent, OperationRequest
from .parameters import ModelParameters, RelationParameters
from .simulation import SimulationTrace, StateSnapshot, simulate
from .topology import candidate_edges
from .validation import validate_configuration

SCHEMA_VERSION = 2


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(item) for item in value)
    return value


def _loop(data: dict | None) -> CombatLoop | None:
    if data is None:
        return None
    return CombatLoop(data["loop_id"], data["target_id"], data["loop_type"],
                      tuple(data["node_ids"]), tuple(data["edge_ids"]))


def _state(data: dict) -> NetworkState:
    return NetworkState(
        data["time"], frozenset(data["available_nodes"]),
        frozenset(data["prepared_resources"]),
        frozenset(data["configured_info_edges"]),
        frozenset(data["available_edges"]),
        tuple((target_id, _loop(loop)) for target_id, loop in data["assignments"]),
        frozenset(tuple(pair) for pair in data["staged_bindings"]),
        frozenset(tuple(pair) for pair in data["released_bindings"]),
        tuple((target_id, _loop(loop)) for target_id, loop in data["pending_loops"]),
    )


def _parameters(data: dict) -> ModelParameters:
    data = dict(data)
    data.pop("initial_candidate_limit", None)  # 兼容旧版未触发截断的记录
    for key in ("counts", "plane_size", "capability_levels", "resource_capacity",
                "activation_costs", "bind_costs"):
        data[key] = tuple(data[key])
    data["relations"] = tuple(RelationParameters(**item) for item in data["relations"])
    return ModelParameters(**data)


def save_record(path: str | Path, bundle: GeneratedNetwork,
                trace: SimulationTrace, params: ModelParameters) -> Path:
    destination = Path(path)
    if (trace.network != bundle.network or trace.initial_state != bundle.initial_state
            or params != bundle.parameters or trace.parameters != params):
        raise ValueError("trace must belong to the supplied generated network")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "seed": bundle.seed,
        "generation_attempt": bundle.attempt,
        "parameters": _plain(params),
        "network": {
            "nodes": _plain(bundle.network.nodes),
            "allowed_edges": _plain(bundle.network.allowed_edges),
            "initial_edge_ids": sorted(bundle.network.initial_edge_ids),
        },
        "initial_state": _plain(bundle.initial_state),
        "current_state": _plain(trace.final_state),
        "faults": _plain(trace.faults),
        "operations": _plain(trace.operations),
        "snapshots": _plain(trace.snapshots),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        dump(payload, stream, ensure_ascii=False, indent=2)
    return destination


def load_record(path: str | Path
                ) -> tuple[GeneratedNetwork, SimulationTrace, ModelParameters]:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = load(stream)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported JSON schema version")
    params = _parameters(data["parameters"])
    node_rows = data["network"]["nodes"]
    nodes = tuple(TargetNode(row["node_id"], tuple(row["position"]),
                             row["task_weight"], row["node_type"])
                  if row["node_type"] == "T" else
                  ResourceNode(row["node_id"], row["node_type"], tuple(row["position"]),
                               row["capability"], row["effective_range"], row["capacity"],
                               row["activation_cost"], row["bind_cost"],
                               row["unbind_cost"], row["control_range"])
                  for row in node_rows)
    edges = tuple(DirectedEdge(**row) for row in data["network"]["allowed_edges"])
    network = NetworkDefinition(nodes, edges,
                                frozenset(data["network"]["initial_edge_ids"]))
    if network.allowed_edges != candidate_edges(network.nodes, params):
        raise ValueError("stored candidate edges disagree with parameters and coordinates")
    initial_state = _state(data["initial_state"])
    bundle = GeneratedNetwork(network, initial_state, data["seed"],
                              data["generation_attempt"], params)
    if generate_network(bundle.seed, params) != bundle:
        raise ValueError("stored network/initial state does not match seed and parameters")
    faults = tuple(FaultEvent(**row) for row in data["faults"])
    operations = tuple(OperationEvent(
        row["event_id"], row["operation_type"], row["object_id"],
        row["start_time"], row["duration"], row["effective_time"],
        row["cost"], row["status"], _loop(row["loop"]), row["resource_id"])
        for row in data["operations"])
    snapshots = tuple(StateSnapshot(row["time"], _state(row["state"]),
                                    row["cause"], row["event_id"])
                      for row in data["snapshots"])
    trace = SimulationTrace(network, params, initial_state, snapshots, faults, operations)
    if (trace.final_state != _state(data["current_state"])
            or not validate_configuration(network, trace.initial_state).is_legal
            or any(not validate_configuration(network, snapshot.state).is_legal
                   for snapshot in snapshots)):
        raise ValueError("JSON contains inconsistent states or references")
    replayed = simulate(network, initial_state, faults,
                        (OperationRequest(event.operation_type, event.object_id,
                                          event.loop, event.resource_id, event.start_time)
                         for event in operations), params)
    if replayed != trace:
        raise ValueError("JSON events and state snapshots fail deterministic replay")
    return bundle, trace, params
