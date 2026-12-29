"""Compare compatible benchmark rows without consulting tasks or answers."""

import math

from .reporting import LATENCIES, METRICS, SCHEMA_VERSION, Record


def _index(report: Record) -> dict[tuple[str, str, int], Record]:
    if type(report.get("schema_version")) is not int or report["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported report schema version")
    indexed = {}
    for row in report["rows"]:
        key = row["split"], row["solver"], row["k"]
        if key in indexed or type(row["k"]) is not int or row["k"] < 1:
            raise ValueError(f"Invalid or duplicate benchmark configuration {key}")
        for name in METRICS:
            total = row["grids" if name == "grid_accuracy" else "tasks"]
            count = row["counts"][name]
            rate = row["rates"][name]
            if (
                type(total) is not int or type(count) is not int or total <= 0
                or not 0 <= count <= total or type(rate) not in (int, float)
                or rate != count / total
            ):
                raise ValueError(f"Inconsistent {name} for {key}")
        for name in LATENCIES:
            value = row["latency_us"][name]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid latency for {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError("Empty benchmark report")
    return indexed


def compare(current: Record, reference: Record, *, reference_solver: str | None = None) -> Record:
    """Match each new case to the same solver or an explicitly selected comparator."""
    new, old = _index(current), _index(reference)
    config, previous = current["config"], reference["config"]
    for key in ("data", "budgets"):
        if not config[key] or config[key] != previous[key]:
            raise ValueError(f"Incompatible {key} for comparison")

    warnings = []
    timing_fields = {
        "hardware": {"cpu", "architecture"},
        "execution": {"os", "os_version", "python", "numpy", "device", "workers",
                      "repetitions", "warmup", "cache", "latency_scope"},
    }
    for key, required in timing_fields.items():
        left, right = config.get(key), previous.get(key)
        if not left or left != right or not required.issubset(left) or None in left.values():
            warnings.append(
                f"Latency comparison is descriptive only. {key.title()} metadata "
                "differs or is incomplete."
            )

    deltas = []
    for (split, solver, k), row in new.items():
        target = reference_solver or solver
        other = old.get((split, target, k))
        if other is None:
            raise ValueError(f"No matching reference for {split}, {target}, k={k}")
        if any(row[key] != other[key] for key in ("grids", "tasks")):
            raise ValueError("Incompatible grid or task totals")
        deltas.append({
            "split": split, "solver": solver, "reference_solver": target, "k": k,
            "pp": {key: (row["rates"][key] - other["rates"][key]) * 100 for key in METRICS},
            "latency_us": {
                key: row["latency_us"][key] - other["latency_us"][key] for key in LATENCIES
            },
        })
    return {
        "reference": reference["run_id"] or reference["source"]["name"],
        "reference_experiment_id": reference["experiment_id"],
        "warnings": warnings, "deltas": deltas,
    }
