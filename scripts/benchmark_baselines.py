"""Print the Milestone 1.6 benchmark as Markdown from the AXIOM root."""

from functools import partial
from pathlib import Path

from axiom.baselines import FAMILIES, solve
from axiom.evaluation import EvaluationReport, evaluate_split


def _rate(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.2%})"


def _row(family: str, report: EvaluationReport) -> str:
    results = report.results
    total = len(results)
    ranks = [rank for result in results for rank in result.first_matches]
    solved = sum(result.solved for result in results)
    passed = sum(result.passed for result in results)
    abstained = sum(result.issue == "abstained" for result in results)
    failures = sum(result.issue not in (None, "abstained") for result in results)
    return (
        f"| {family} | {report.k} | {_rate(ranks.count(1), len(ranks))} "
        f"| {_rate(solved, total)} | {_rate(passed, total)} | {_rate(abstained, total)} "
        f"| {failures} | {report.mean_latency_ms * 1000:.2f} "
        f"| {report.median_latency_ms * 1000:.2f} | {report.p95_latency_ms * 1000:.2f} |"
    )


def main() -> None:
    root = Path("datasets/ARC-AGI")
    for split in ("development", "validation"):
        print(f"### {split.title()}\n")
        print("| Family | k | Grids | Tasks | Pass@k | Abstained | Failures | Mean | Median | P95 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for family in FAMILIES:
            solver = partial(solve, family=family)
            for k in (1, 2, 3):
                print(_row(family, evaluate_split(root, split, solver, k=k)))
        print()


if __name__ == "__main__":
    main()
