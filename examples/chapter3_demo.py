"""固定种子下对照无重构与第二章预设操作的第三章评价结果。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ssw.cli import preset_repair
from ssw.disturbances import FaultEvent
from ssw.evaluation import evaluate_reconstruction
from ssw.generator import generate_network
from ssw.simulation import simulate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=float, default=10.0)
    args = parser.parse_args()
    bundle = generate_network(args.seed)
    first = bundle.initial_state.assignments[0][1]
    assert first is not None
    fault = FaultEvent("CH3:F001", "NODE_FAILURE", first.resources[1], 1.0)
    actions = preset_repair(bundle, fault)
    frozen = simulate(bundle.network, bundle.initial_state, (fault,),
                      params=bundle.parameters)
    repaired = simulate(bundle.network, bundle.initial_state, (fault,), actions,
                        params=bundle.parameters)
    no = evaluate_reconstruction(bundle.network, frozen, bundle.parameters,
                                 observation_window=args.window)
    yes = evaluate_reconstruction(bundle.network, repaired, bundle.parameters,
                                  observation_window=args.window)
    print(f"seed={args.seed}, H={args.window:g}, fault={fault.object_id}, "
          f"preset_operations={len(actions)}")
    print("方案 | P0 | Pd | Pr | Er | Tr | Teq | Et | Cr | Rb | Cref | Uc | Q")
    for label, result in (("冻结", no), ("预设重构", yes)):
        m = result.metrics
        teq = "NA" if m.Teq is None else f"{m.Teq:.3f}"
        print(f"{label} | {m.P0:.3f} | {m.Pd:.3f} | {m.Pr:.3f} | "
              f"{m.Er:.3f} | {m.Tr:.3f} | {teq} | {m.Et:.3f} | "
              f"{m.Cr:.3f} | {m.Rb:.3f} | {m.Cref:.3f} | {m.Uc:.3f} | {m.Q:.3f}")
    print("预设重构恢复曲线（事件后分段恒定）：")
    for point in yes.timeline:
        print(f"  t={point.time:g}, P={point.network_effectiveness:.6f}")


if __name__ == "__main__":
    main()
