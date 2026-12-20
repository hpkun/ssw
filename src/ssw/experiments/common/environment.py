"""Versioned facts shared by the air-combat case studies."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ssw.parameters import ModelParameters


DEFAULT_PATH_DELAY_FIXED = 5.0
DEFAULT_PATH_DELAY_DISTANCE = .02


def loop_path_delay(loop, edges, *, fixed: float = DEFAULT_PATH_DELAY_FIXED,
                    distance: float = DEFAULT_PATH_DELAY_DISTANCE) -> float:
    """Relative path delay, separate from operation completion time."""
    return sum(fixed + distance * edges[eid].distance for eid in loop.edge_ids)


ACTIVATION_V2 = {
    "ground_radar": 6.0, "airborne_early_warning": 9.0,
    "fighter_sensor": 8.0, "recon_uav": 6.0,
    "passive_sensor": 5.0, "joint_command": 10.0,
    "regional_command": 10.0, "formation_command": 10.0,
    "airborne_command": 9.0, "interceptor": 8.0,
    "multirole_fighter": 8.0, "combat_uav": 6.0,
}
TARGET_FACTS = {
    "high_value_target": (1.0, 500.0),
    "manned_air_target": (.8, 800.0),
    "unmanned_air_target": (.4, 1200.0),
}


@dataclass(frozen=True)
class EquipmentGroupProfile:
    group_name: str
    node_type: str
    capability_range: tuple[float, float]
    capacity: int
    effective_range_bounds: tuple[float, float]
    activation_cost: float
    base_count: int
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]

    def __post_init__(self) -> None:
        low, high = self.capability_range
        if (self.node_type not in ("S", "D", "I") or not 0 <= low <= high <= 1
                or type(self.capacity) is not int or self.capacity < 1
                or not isfinite(self.activation_cost) or self.activation_cost < 0
                or not 0 <= self.effective_range_bounds[0] <= self.effective_range_bounds[1]
                or type(self.base_count) is not int or self.base_count < 1
                or not 0 <= self.x_bounds[0] <= self.x_bounds[1]
                or not 0 <= self.y_bounds[0] <= self.y_bounds[1]):
            raise ValueError(f"invalid equipment profile {self.group_name}")


@dataclass(frozen=True)
class TargetGroupProfile:
    group_name: str
    threat_level: float
    recovery_priority: float
    max_task_delay: float | None
    task_weight: float = 1.0
    base_count: int = 1
    x_bounds: tuple[float, float] = (0, 1)
    y_bounds: tuple[float, float] = (0, 1)

    def __post_init__(self) -> None:
        if (not 0 <= self.threat_level <= 1
                or not isfinite(self.recovery_priority) or self.recovery_priority <= 0
                or not isfinite(self.task_weight) or self.task_weight <= 0
                or type(self.base_count) is not int or self.base_count < 1
                or not 0 <= self.x_bounds[0] <= self.x_bounds[1]
                or not 0 <= self.y_bounds[0] <= self.y_bounds[1]
                or (self.max_task_delay is not None
                    and (not isfinite(self.max_task_delay) or self.max_task_delay <= 0))):
            raise ValueError(f"invalid target profile {self.group_name}")


@dataclass(frozen=True)
class CaseEnvironmentProfile:
    profile_id: str
    profile_version: str
    scale: int
    equipment_groups: tuple[EquipmentGroupProfile, ...]
    target_groups: tuple[TargetGroupProfile, ...]
    model_parameters: ModelParameters
    coordinate_unit: str = "relative"
    operation_time_unit: str = "simulation_step"
    path_delay_unit: str = "relative_delay"
    scenario_version: str = "v1"

    def __post_init__(self) -> None:
        equipment_names = [item.group_name for item in self.equipment_groups]
        target_names = [item.group_name for item in self.target_groups]
        if (self.scale not in (68, 136, 204) or len(equipment_names) != 12
                or len(set(equipment_names)) != 12 or len(target_names) != 3
                or len(set(target_names)) != 3
                or set(equipment_names) & set(target_names)
                or sum(int(item.base_count * self.scale / 136)
                       for item in (*self.equipment_groups, *self.target_groups)) != self.scale
                or tuple(sum(int(item.base_count * self.scale / 136)
                             for item in self.equipment_groups if item.node_type == kind)
                         for kind in ("S", "D", "I")) != self.model_parameters.counts[:3]
                or sum(int(item.base_count * self.scale / 136)
                       for item in self.target_groups) != self.model_parameters.counts[3]
                or not self.profile_id or not self.profile_version):
            raise ValueError("incomplete case environment profile")

    def equipment(self, name: str) -> EquipmentGroupProfile:
        return next(item for item in self.equipment_groups if item.group_name == name)

    def target(self, name: str) -> TargetGroupProfile:
        return next(item for item in self.target_groups if item.group_name == name)


def case_environment(groups, params: ModelParameters, scale: int,
                     *, cost_profile: str = "v2") -> CaseEnvironmentProfile:
    """Create one complete profile; v1 preserves the former type-level costs."""
    if cost_profile not in ("v1", "v2"):
        raise ValueError("cost_profile must be v1 or v2")
    equipment = tuple(EquipmentGroupProfile(
        group.name, group.kind, group.capability, group.capacity,
        group.range_bounds,
        (params.resource_costs(group.kind)[0] if cost_profile == "v1"
         else ACTIVATION_V2[group.name]), group.base_count,
        group.x_bounds, group.y_bounds)
        for group in groups if group.kind != "T")
    targets = tuple(TargetGroupProfile(
        group.name, TARGET_FACTS[group.name][0], 1.0,
        TARGET_FACTS[group.name][1], 1.0, group.base_count,
        group.x_bounds, group.y_bounds)
        for group in groups if group.kind == "T")
    return CaseEnvironmentProfile(f"air_combat_{cost_profile}", cost_profile,
                                  scale, equipment, targets, params)
