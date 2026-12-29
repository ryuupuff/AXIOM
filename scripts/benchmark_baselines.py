"""Run the fixed baseline suite, optionally saving and comparing reports."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import process_time_ns

from axiom.baselines import FAMILIES, solve
from axiom.evaluation import evaluate_split
from axiom.evaluation.comparison import compare
from axiom.evaluation.reporting import (
    configuration, make_report, score_row, summarize, write_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Save JSON and Markdown in runs/")
    parser.add_argument("--compare", type=Path, help="Compare with a JSON file and save a report")
    args = parser.parse_args()
    reference = None
    if args.compare:
        try:
            reference = json.loads(args.compare.read_text(encoding="utf-8"))
            if not isinstance(reference, dict):
                raise ValueError("Expected a JSON report object")
        except (OSError, ValueError) as error:
            parser.error(str(error))

    config = configuration(
        solver={"name": "deterministic", "priority": list(FAMILIES[:-1]), "random": False},
        execution={
            "device": "cpu", "workers": 1, "repetitions": 1, "warmup": 0,
            "cache": False, "latency_scope": "solver_call",
        },
        budgets={"timeout_s": None},
    ) if args.report or reference is not None else None
    rows = []
    root = Path("datasets/ARC-AGI")
    for split in ("development", "validation"):
        print(f"### {split.title()}\n")
        print("| Family | k | Grids | Tasks | Pass@k | Abstained | Failures | Mean | Median | P95 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for family in FAMILIES:
            solver = partial(solve, family=family)
            for k in (1, 2, 3):
                start = process_time_ns()
                result = evaluate_split(root, split, solver, k=k)
                cpu_ns = process_time_ns() - start
                row = summarize(split, family, result, resources={
                    "evaluation_cpu_ns": cpu_ns, "peak_ram_bytes": None, "cost_usd": None,
                })
                rows.append(row)
                print(score_row(row, compact=True))
        print()
    if config is not None:
        report = make_report(config, rows)
        if reference is not None:
            try:
                report["comparison"] = compare(report, reference)
            except (KeyError, ValueError, TypeError, AttributeError) as error:
                parser.error(f"Cannot compare reports: {error}")
            for warning in report["comparison"]["warnings"]:
                print(warning)
        print(f"Saved report in {write_report(report)}")


if __name__ == "__main__":
    main()
