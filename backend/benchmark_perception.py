"""Measure Inspector API responses on the dense Phase 2 development case."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from uuid import uuid4

from httpx import ASGITransport, AsyncClient

from axiom.data.splits import split_metadata
from backend.axiom_api.main import DEFAULT_DATASET_ROOT, create_app

ROOT = Path(__file__).resolve().parents[1]
TASK = "/api/v1/tasks/484b58aa"
INPUT = f"{TASK}/scenes/demo-input/0"
OUTPUT = f"{TASK}/scenes/demo-output/0"
REQUESTS = {
    "scene_pair": (f"{INPUT}?background=none", f"{OUTPUT}?background=none"),
    "object": (f"{OUTPUT}/objects/0?background=none",),
    "relationships": (f"{OUTPUT}/objects/0/relationships?background=none",),
    "correspondence": (
        f"{TASK}/demonstrations/0/correspondence?side=input&object_id=0&input_background=none&output_background=none",
    ),
    "scene_export": (f"{OUTPUT}/export?background=none",),
}


async def measure(dataset: Path, repeats: int) -> dict:
    samples: dict[str, dict[str, list[dict[str, float | int]]]] = {
        name: {"first": [], "repeat": []} for name in REQUESTS
    }
    for _ in range(repeats):
        transport = ASGITransport(app=create_app(dataset))
        async with AsyncClient(transport=transport, base_url="http://localhost") as client:
            (await client.get("/api/v1/tasks?page_size=1")).raise_for_status()
            for name, routes in REQUESTS.items():
                for pass_name in ("first", "repeat"):
                    start = perf_counter_ns()
                    size = 0
                    for route in routes:
                        response = await client.get(route)
                        response.raise_for_status()
                        size += len(response.content)
                    samples[name][pass_name].append({"ms": (perf_counter_ns() - start) / 1e6, "bytes": size})

    results = {}
    for name, passes in samples.items():
        results[name] = {}
        for pass_name, rows in passes.items():
            durations = [row["ms"] for row in rows]
            results[name][pass_name] = {
                "median_ms": median(durations),
                "p95_ms": quantiles(durations, n=100, method="inclusive")[94],
                "response_bytes": max(row["bytes"] for row in rows),
                "samples": rows,
            }
    return {
        "schema_version": 1, "data": split_metadata(), "task_id": "484b58aa", "demonstration_index": 0,
        "repeats": repeats, "routes": REQUESTS, "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    summary = asyncio.run(measure(args.dataset_root, args.repeats))
    output = ROOT / "runs" / "observatory-f3"
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{uuid4().hex[:8]}"
    path = output / f"performance-{run_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path)


if __name__ == "__main__":
    main()
