"""Apply the third-chapter reconstruction evaluation to a shared plan execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ssw.evaluation import (RecoveryEnvelopeError, ReconstructionEvaluation,
                            evaluate_reconstruction)
from ssw.models import CombatLoop, GeneratedNetwork
from ssw.simulation import SimulationTrace

from ..common.plan_executor import execute_plan
from .scenarios import CaseScenario


@dataclass(frozen=True)
class RecoveryRun:
    trace: SimulationTrace
    evaluation: ReconstructionEvaluation | None
    plan_completed: bool
    recovery_completed: bool
    any_recovery: bool
    deadline_reached: bool
    full_effectiveness_recovery: bool
    status: str
    nonmonotone_event_ids: tuple[str, ...]
    exclusion_reason: str | None = None


def execute_recovery(bundle: GeneratedNetwork, scenario: CaseScenario,
                     plan: Mapping[str, CombatLoop | None], *, horizon: float = 30.0
                     ) -> RecoveryRun:
    execution = execute_plan(bundle, scenario.faults, scenario.damaged_state,
                             scenario.affected, plan, horizon=horizon)
    if scenario.p0 <= scenario.pd + 1e-12:
        status, evaluation, reason = "NO_EFFECT", None, "P0 <= Pd"
    else:
        try:
            evaluation = evaluate_reconstruction(
                bundle.network, execution.trace, bundle.parameters,
                observation_window=horizon,
                plan_completed=execution.plan_completed)
            status = execution.status
            reason = None
        except RecoveryEnvelopeError as exc:
            evaluation, status, reason = None, "OUT_OF_ENVELOPE", str(exc)
    return RecoveryRun(execution.trace, evaluation, execution.plan_completed,
                       execution.recovery_completed, execution.any_recovery,
                       execution.deadline_reached,
                       execution.full_effectiveness_recovery, status,
                       execution.nonmonotone_event_ids, reason)
