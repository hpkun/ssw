import json

import pytest

from ssw.disturbances import FaultEvent
from ssw.generator import generate_network
from ssw.parameters import ModelParameters
from ssw.persistence import load_record, save_record
from ssw.simulation import simulate
from ssw.operations import OperationRequest
from ssw.validation import validate_configuration


def test_versioned_json_roundtrip_preserves_network_seed_events_and_snapshots(tmp_path):
    params = ModelParameters()
    bundle = generate_network(42, params)
    first_loop = bundle.initial_state.assignments[0][1]
    trace = simulate(bundle.network, bundle.initial_state,
                     (FaultEvent("F", "NODE_FAILURE", first_loop.resources[0], 1),),
                     params=params)
    path = save_record(tmp_path / "run.json", bundle, trace, params)
    restored = load_record(path)
    assert restored == (bundle, trace, params)
    assert restored[1].state_at(1).assigned_loop(first_loop.target_id) == first_loop
    assert not validate_configuration(restored[0].network,
                                      restored[1].final_state).target_operational[first_loop.target_id]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["seed"] == 42
    assert payload["current_state"] == payload["snapshots"][-1]["state"]


def test_json_rejects_version_or_reference_corruption(tmp_path):
    bundle = generate_network(42)
    trace = simulate(bundle.network, bundle.initial_state, params=bundle.parameters)
    path = save_record(tmp_path / "run.json", bundle, trace, ModelParameters())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 9
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_record(path)
    payload["schema_version"] = 2
    payload["network"]["initial_edge_ids"].append("not-a-candidate")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate"):
        load_record(path)


def test_json_rejects_cost_or_snapshot_tampering(tmp_path):
    bundle = generate_network(42)
    target_id, loop = bundle.initial_state.assignments[0]
    trace = simulate(bundle.network, bundle.initial_state, (),
                     (OperationRequest("TASK_UNBIND", target_id,
                                       resource_id=loop.resources[0]),), bundle.parameters)
    path = save_record(tmp_path / "run.json", bundle, trace, ModelParameters())
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["operations"][0]["cost"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="replay"):
        load_record(path)


def test_json_rejects_seed_mismatch(tmp_path):
    bundle = generate_network(42)
    trace = simulate(bundle.network, bundle.initial_state, params=bundle.parameters)
    path = save_record(tmp_path / "run.json", bundle, trace, bundle.parameters)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["seed"] = 43
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="seed"):
        load_record(path)


def test_old_record_with_unused_candidate_limit_remains_readable(tmp_path):
    bundle = generate_network(42)
    trace = simulate(bundle.network, bundle.initial_state, params=bundle.parameters)
    path = save_record(tmp_path / "run.json", bundle, trace, bundle.parameters)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["parameters"]["initial_candidate_limit"] = 400
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_record(path) == (bundle, trace, bundle.parameters)
