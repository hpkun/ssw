"""固定五类扰动与同种子配对抽样。"""

from __future__ import annotations

from random import Random

from ..models import Environment, Fault
from ..topology import path_edges


SCENARIOS = ("S_FAILURE", "D_FAILURE", "I_FAILURE", "SD_LINK_FAILURE", "COMPOUND")


def sample_faults(env: Environment, scenario: str, seed: int) -> tuple[Fault, ...]:
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    rng = Random(f"{seed}:{scenario}")
    state = env.initial_state
    used = {rid for _, path in state.assignments if path is not None
            for rid in path.resources}
    used_sd = sorted({path_edges(path, env.task_map()[tid])[1]
                      for tid, path in state.assignments if path is not None} &
                     state.available_edges & state.active_edges)
    if scenario in {"S_FAILURE", "D_FAILURE", "I_FAILURE"}:
        choices = sorted(rid for rid in used if env.node_map()[rid].kind == scenario[0])
        return (Fault(rng.choice(choices), 1.0),)
    if scenario == "SD_LINK_FAILURE":
        return (Fault(rng.choice(used_sd), 1.0),)
    edges = env.edge_map()
    eligible = [(rid, tuple(eid for eid in used_sd if rid not in
                            (edges[eid].source, edges[eid].target)))
                for rid in sorted(rid for rid in used if env.node_map()[rid].kind == "D")]
    eligible = [(rid, options) for rid, options in eligible if options]
    if not eligible:
        raise ValueError("COMPOUND unavailable: no independent active SD edge")
    rid, options = rng.choice(eligible)
    return (Fault(rid, 1.0), Fault(rng.choice(options), 1.0))
