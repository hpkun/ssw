"""仅预检固定主种子的初始网络生成，不运行重构算法。"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ssw.experiments.common.case_study import case_parameters, generate_case
from ssw.experiments.capability_evaluation.storage import source_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1031)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for seed in args.seeds:
        started = perf_counter()
        try:
            case = generate_case(seed)
            rows.append(dict(seed=seed, status="SUCCESS",
                             attempt=case.bundle.attempt,
                             attempts=[asdict(item) for item in case.generation_attempts],
                             examined=sum(item.examined for item in case.generation_attempts),
                             seconds=perf_counter() - started))
        except RuntimeError as exc:
            rows.append(dict(seed=seed, status="GENERATION_FAILED", reason=str(exc),
                             seconds=perf_counter() - started))
        print(f"seed={seed}: {rows[-1]['status']}", flush=True)
    params = case_parameters()
    result = dict(status="PASS" if len(args.seeds) == 30
                  and tuple(args.seeds) == tuple(range(1001, 1031))
                  and all(row["status"] == "SUCCESS" for row in rows) else "FAIL",
                  seeds=args.seeds, initial_search_budget=params.initial_search_budget,
                  max_attempts=params.max_attempts,
                  attempt_rule="_attempt_rng(seed, attempt), attempt=0..max_attempts-1",
                  source_sha256=source_hashes(), results=rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"preflight={result['status']}")


if __name__ == "__main__":
    main()
