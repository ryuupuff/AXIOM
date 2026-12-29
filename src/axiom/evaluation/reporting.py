"""Versioned, answer-free benchmark artifacts for local experiments."""

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from axiom.data.splits import Split, split_metadata

from .models import EvaluationReport

SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]
METRICS = ("grid_accuracy", "task_accuracy", "pass_at_k", "coverage", "abstention", "failure")
LATENCIES = ("mean", "median", "p95")
Record = dict[str, Any]


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args], cwd=ROOT, text=True, encoding="utf-8"
    ).strip()


def _cpu() -> str | None:
    if platform.system() == "Windows":
        import winreg

        try:
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
                return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip() or None
        except OSError:
            return None
    return platform.processor() or None


def configuration(solver: Record, execution: Record, budgets: Record) -> Record:
    """Capture provenance once, before running the suite."""
    source = hashlib.sha256()
    for folder in ("src/axiom", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            source.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
            source.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return {
        "data": split_metadata(),
        "git": {
            "revision": _git("rev-parse", "HEAD"),
            "working_tree": "dirty" if _git("status", "--porcelain", "-uall") else "clean",
            "source_sha256": source.hexdigest(),
        },
        "hardware": {"cpu": _cpu(), "architecture": platform.machine() or None},
        "execution": {
            **execution,
            "os": platform.system(), "os_version": platform.version(),
            "python": platform.python_version(), "numpy": np.__version__,
        },
        "solver": solver,
        "budgets": budgets,
    }


def summarize(
    split: Split, solver: str, report: EvaluationReport, *,
    resources: dict[str, int | float | None],
) -> Record:
    """Keep counts alongside fractions. Resource names include their units."""
    if split not in ("development", "validation"):
        raise ValueError("Only development and validation can be reported")
    for name, value in resources.items():
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"Expected a finite resource measurement or null for {name}")
    results = report.results
    ranks = [rank for r in results for rank in r.first_matches]
    counts = {
        "grid_accuracy": ranks.count(1),
        "task_accuracy": sum(r.solved for r in results),
        "pass_at_k": sum(r.passed for r in results),
        "coverage": sum(r.covered for r in results),
        "abstention": sum(r.abstained for r in results),
        "failure": sum(r.issue not in (None, "abstained") for r in results),
    }
    return {
        "split": split, "solver": solver, "k": report.k,
        "grids": len(ranks), "tasks": len(results), "counts": counts,
        "rates": {
            name: count / (len(ranks) if name == "grid_accuracy" else len(results))
            for name, count in counts.items()
        },
        "latency_us": {
            "mean": report.mean_latency_ms * 1000,
            "median": report.median_latency_ms * 1000,
            "p95": report.p95_latency_ms * 1000,
        },
        "resources": {
            **resources,
            "valid_candidates": sum(sum(r.valid_candidates) for r in results),
        },
        "results": [asdict(r) for r in results],
    }


def make_report(config: Record, rows: list[Record]) -> Record:
    cases = [(r["split"], r["solver"], r["k"]) for r in rows]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Expected unique, nonempty benchmark configurations")
    identity = json.dumps([SCHEMA_VERSION, config, cases], sort_keys=True, allow_nan=False)
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": hashlib.sha256(identity.encode()).hexdigest()[:20],
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12],
        "config": config, "rows": rows,
    }


def _cells(values: list[str]) -> str:
    return "| " + " | ".join(values) + " |"


def _examples(row: Record) -> str:
    if row["results"] is None:
        return "unrecorded"
    examples = {}
    for result in row["results"]:
        issue = result["issue"]
        if issue or None in result["first_matches"]:
            examples.setdefault(issue or "miss", result["task_id"])
    return ", ".join(f"{key} {value}" for key, value in examples.items()) or "-"


def score_row(row: Record, *, compact: bool = False) -> str:
    """The compact form preserves the Milestone 1.6 table and its precision."""
    fields = [row["solver"], str(row["k"])]
    for name in METRICS:
        if compact and name == "coverage":
            continue
        if compact and name == "failure":
            fields.append(str(row["counts"][name]))
            continue
        total = row["grids" if name == "grid_accuracy" else "tasks"]
        fields.append(f"{row['counts'][name]}/{total} ({row['rates'][name]:.2%})")
    fields.extend(f"{row['latency_us'][name]:.2f}" for name in LATENCIES)
    if not compact:
        fields = [row["split"], *fields, _examples(row)]
    return _cells(fields)


def markdown(report: Record) -> str:
    lines = [
        "# AXIOM benchmark", "",
        f"Schema {report['schema_version']} · experiment {report['experiment_id']} "
        f"· run {report['run_id']}", "",
    ]
    for name, items in report["config"].items():
        values = []
        for key, value in items.items():
            if value is None:
                value = "disabled" if key == "timeout_s" else "unknown"
            elif isinstance(value, list):
                value = ", ".join(map(str, value))
            values.append(f"{key.replace('_', ' ')} = {value}")
        lines.append(f"- **{name.title()}** " + " · ".join(values))
    lines.extend([
        "", "## Scores", "",
        "First guesses for grids and tasks. Latencies are solver microseconds per task. "
        "Examples show the first task per issue or miss.", "",
        "| Split | Solver | k | Grids | Tasks | Pass@k | Coverage | Abstention | Failure "
        "| Mean | Median | P95 | Examples |",
        _cells(["---"] * 13),
    ])
    lines.extend(score_row(row) for row in report["rows"])

    resources = sorted({key for row in report["rows"] for key in row["resources"]})
    lines.extend([
        "", "## Resources", "",
        "Totals per configuration. Evaluation process CPU time includes loading and scoring. "
        "A dash means unmeasured.", "",
        _cells(["Split", "Solver", "k", *resources]), _cells(["---"] * (3 + len(resources))),
    ])
    for row in report["rows"]:
        values = [row["resources"].get(key) for key in resources]
        lines.append(_cells([row["split"], row["solver"], str(row["k"]),
                             *("-" if v is None else str(v) for v in values)]))

    if comparison := report.get("comparison"):
        lines.extend([
            "", f"## Comparison with {comparison['reference']}", "",
            "Current minus reference in percentage points and microseconds.", "",
        ])
        for warning in comparison["warnings"]:
            lines.extend([f"**Warning** {warning}", ""])
        lines.extend([
            "| Split | Solver | Reference | k | Grids | Tasks | Pass@k | Coverage | "
            "Abstention | Failure | Mean | Median | P95 |", _cells(["---"] * 13),
        ])
        for delta in comparison["deltas"]:
            fields = [delta["split"], delta["solver"], delta["reference_solver"], str(delta["k"])]
            fields.extend(f"{delta['pp'][name]:+.2f}" for name in METRICS)
            fields.extend(f"{delta['latency_us'][name]:+.2f}" for name in LATENCIES)
            lines.append(_cells(fields))
    return "\n".join(lines) + "\n"


def write_report(report: Record, root: Path = ROOT / "runs") -> Path:
    """Serialize before creating the directory. Never replace a previous run."""
    directory = root / report["experiment_id"] / report["run_id"]
    payload = json.dumps(report, indent=2, allow_nan=False)
    summary = markdown(report)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "results.json").write_text(payload + "\n", encoding="utf-8")
    (directory / "summary.md").write_text(summary, encoding="utf-8")
    return directory
