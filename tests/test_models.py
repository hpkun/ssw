from dataclasses import fields, replace

import pytest

from ssw.core.models import validate_instance


def test_fixed_instance_schema_and_dimensions(small_case):
    instance, _ = small_case
    validate_instance(instance)
    assert len(instance.R) == 10 and len(instance.R[0]) == 4
    assert len(instance.C) == 4 and len(instance.C[0]) == 12
    assert len(instance.pA) == 12 and len(instance.pA[0]) == 20
    assert not {"position", "range", "deadline", "event", "ammo"} & {f.name for f in fields(instance)}


def test_nonbinary_relation_and_wrong_capacity_are_rejected(small_case):
    instance, _ = small_case
    with pytest.raises(ValueError, match="R"):
        validate_instance(replace(instance, R=((2,) + instance.R[0][1:],) + instance.R[1:]))
    with pytest.raises(ValueError, match="capacityS"):
        validate_instance(replace(instance, capacityS=(1,) + instance.capacityS[1:]))
