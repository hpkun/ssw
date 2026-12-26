import json

import pytest

from ssw.io.instance_io import instance_bytes, instance_hash, load_instance, save_instance


def test_round_trip_and_hash_are_stable(small_case, tmp_path):
    instance, _ = small_case
    path = tmp_path / "instance.json"
    digest = save_instance(instance, path)
    assert digest == instance_hash(instance)
    assert path.read_bytes() == instance_bytes(load_instance(path))
    assert load_instance(path) == instance


def test_extra_legacy_field_is_rejected(small_case, tmp_path):
    instance, _ = small_case
    path = tmp_path / "instance.json"
    save_instance(instance, path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["position"] = [0, 0]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="instance fields differ"):
        load_instance(path)
