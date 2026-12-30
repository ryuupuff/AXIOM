"""Benchmark and optionally verify correspondence on pinned development demonstrations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from axiom.data import Demonstration, Grid, load_split
from axiom.evaluation.reporting import configuration
from axiom.perception import (
    Connectivity, Correspondence, Grouping, Scene, VerifiedTransform, correspond_objects,
    detect_background, extract_scene, replay_transform, shape_signature,
)

REPETITIONS = 3


def _background(grid: Grid) -> int | None:
    border = detect_background(grid).border
    return border[0] if len(border) == 1 else None


def _summarize(samples_ns: list[int]) -> dict[str, float]:
    samples_us = np.asarray(samples_ns) / 1_000
    return {"median_us": float(np.median(samples_us)), "p95_us": float(np.percentile(samples_us, 95))}


def _counts(result: Correspondence) -> dict[str, int]:
    conflicts = sum(len(group.inputs) * len(group.outputs) for group in result.colour_conflicts)
    verified = result.verified_pairs
    shape_changes = len(result.possible_shape_changes)
    multiple_counterparts = bool(result.ambiguous_inputs or result.ambiguous_outputs)
    orientation_ambiguity = result.ambiguous_orientation_pairs
    return {
        "candidate_pairs": verified + conflicts + shape_changes,
        "verified_pairs": verified,
        "verified_transform_variants": sum(
            len(group.inputs) * len(group.outputs) * len(group.orientations)
            for group in result.verified
        ),
        "colour_conflict_pairs": conflicts,
        "possible_shape_change_pairs": shape_changes,
        "possible_additions": len(result.possible_additions),
        "possible_removals": len(result.possible_removals),
        "possible_duplication_sources": len(result.possible_duplication_sources),
        "ambiguous_inputs": len(result.ambiguous_inputs),
        "ambiguous_outputs": len(result.ambiguous_outputs),
        "orientation_ambiguous_pairs": orientation_ambiguity,
        "demos_with_multiple_counterparts": int(multiple_counterparts),
        "demos_with_orientation_ambiguity": int(bool(orientation_ambiguity)),
        "ambiguous_demos": int(multiple_counterparts or bool(orientation_ambiguity)),
        "unique_anchors": len(result.anchor_context.anchors),
    }


def _verify(before: Scene, after: Scene, result: Correspondence) -> int:
    assert result == correspond_objects(before, after)
    np.testing.assert_array_equal(before.reconstruct(), before.raw_grid)
    np.testing.assert_array_equal(after.reconstruct(), after.raw_grid)
    sources = [shape_signature(obj, colour_aware=True) for obj in before.objects]
    targets = [shape_signature(obj, colour_aware=True) for obj in after.objects]
    assert result.input_origins == tuple(obj.bbox[:2] for obj in before.objects)
    assert result.output_origins == tuple(obj.bbox[:2] for obj in after.objects)
    replays = 0
    for group in result.verified:
        # Identical local rasters share one replay check per orientation. Origins
        # supply offsets independently when any member pair is expanded.
        i, j = group.inputs[0], group.outputs[0]
        assert all(sources[index] == sources[i] for index in group.inputs)
        assert all(targets[index] == targets[j] for index in group.outputs)
        source, target = before.objects[i], after.objects[j]
        row = target.bbox[0] - source.bbox[0]
        column = target.bbox[1] - source.bbox[1]
        for orientation in group.orientations:
            origin, mask, pixels = replay_transform(source, VerifiedTransform(orientation, (row, column)))
            assert origin == target.bbox[:2]
            np.testing.assert_array_equal(mask, target.mask)
            np.testing.assert_array_equal(pixels, target.pixels)
            replays += 1
    return replays


def measure(
    cases: list[tuple[Demonstration, int | None, int | None]], connectivity: Connectivity,
    grouping: Grouping, *, verify: bool,
) -> dict:
    extraction_ns = []
    correspondence_ns = []
    counts: Counter[str] = Counter()
    for pass_index in range(REPETITIONS + 1):
        for demo, input_bg, output_bg in cases:
            start = perf_counter_ns()
            before = extract_scene(demo.input, background=input_bg, connectivity=connectivity, grouping=grouping)
            after = extract_scene(demo.output, background=output_bg, connectivity=connectivity, grouping=grouping)
            extracted = perf_counter_ns()
            result = correspond_objects(before, after)
            elapsed = perf_counter_ns() - extracted
            if pass_index:
                extraction_ns.append(extracted - start)
                correspondence_ns.append(elapsed)
            if pass_index == 1:
                counts.update(_counts(result))

    summary = {
        "connectivity": connectivity, "grouping": grouping, "samples": len(correspondence_ns),
        "extraction": _summarize(extraction_ns), "correspondence": _summarize(correspondence_ns),
        "counts": dict(counts),
    }
    if verify:
        replay_checks = 0
        for demo, input_bg, output_bg in cases:
            before = extract_scene(demo.input, background=input_bg, connectivity=connectivity, grouping=grouping)
            after = extract_scene(demo.output, background=output_bg, connectivity=connectivity, grouping=grouping)
            replay_checks += _verify(before, after, correspond_objects(before, after))
        summary["verified_demo_pairs"] = len(cases)
        summary["group_orientation_replays"] = replay_checks
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Also check replay and determinism")
    args = parser.parse_args()
    tasks = load_split(Path("datasets/ARC-AGI"), "development")
    cases = [
        (demo, _background(demo.input), _background(demo.output))
        for task in tasks.values() for demo in task.demonstrations
    ]
    cv2.setNumThreads(1)
    config = configuration(
        solver={},
        execution={
            "split": "development", "background_policy": "unique border mode per grid, else None",
            "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
            "warmup_passes": 1, "measured_passes": REPETITIONS, "clock": "perf_counter_ns",
        },
        budgets={},
    )
    report = {key: config[key] for key in ("data", "git", "hardware", "execution")}
    report["tasks"] = len(tasks)
    report["demonstrations"] = len(cases)
    report["different_canvas_sizes"] = sum(demo.input.shape != demo.output.shape for demo, _, _ in cases)
    report["results"] = [
        measure(cases, connectivity, grouping, verify=args.verify)
        for connectivity in (4, 8)
        for grouping in ("same_colour", "foreground")
    ]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
