"""Deterministic beam search over grid programs and single-edit extensions."""

from collections.abc import Callable, Hashable, Iterator
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
import hashlib
import json
import math
from time import perf_counter_ns
from typing import Literal, TypeAlias

import numpy as np

from axiom.data.models import Demonstration, Grid, SolverTask

from .candidates import CandidateLimits, generate_candidates
from .execution import DispatchStats, execute
from .memo import CacheReport, TaskCache
from .program import MAX_PROGRAM_STEPS, OperationCall, Program
from .search_tuning import (
    GuidanceStats,
    PerceptionGuide,
    SearchOptions,
    invalid_grid_extension,
    sound_key,
    state_bucket,
    state_context,
)
from .values import ExecutionFailure, is_arc_grid
from .verification import verify_program

Termination: TypeAlias = Literal[
    "frontier_exhausted", "depth_limit", "evaluation_limit", "timeout",
    "no_demonstrations", "invalid_demonstrations",
]


@dataclass(frozen=True, slots=True)
class SearchLimits:
    beam_width: int = 6
    max_depth: int = 3
    max_evaluations: int = 128
    timeout_s: float | None = 1.0
    candidate_limits: CandidateLimits = CandidateLimits(max_candidates=24, max_evidence_checks=1024)

    def __post_init__(self) -> None:
        if type(self.beam_width) is not int or self.beam_width < 1:
            raise ValueError("beam_width must be a positive integer")
        if type(self.max_depth) is not int or not 0 <= self.max_depth <= MAX_PROGRAM_STEPS:
            raise ValueError(f"max_depth must be an integer from 0 to {MAX_PROGRAM_STEPS}")
        if type(self.max_evaluations) is not int or self.max_evaluations < 0:
            raise ValueError("max_evaluations must be a nonnegative integer")
        timeout = self.timeout_s
        if timeout is not None and (
            type(timeout) not in (int, float) or timeout <= 0
            or (isinstance(timeout, float) and not math.isfinite(timeout))
        ):
            raise ValueError("timeout_s must be positive and finite, or None")
        if type(self.candidate_limits) is not CandidateLimits:
            raise TypeError("candidate_limits must be a CandidateLimits value")


@dataclass(frozen=True, slots=True)
class SearchStats:
    termination: Termination
    evaluated: int
    generated: int
    duplicates: int
    pruned: int
    failed: int
    expanded: int
    max_depth_reached: int
    evidence_checks: int
    elapsed_ns: int
    executed_programs: int = 0
    executed_operations: int = 0
    sound_pruned: int = 0
    heuristic_pruned: int = 0
    cache: CacheReport | None = None
    guidance: GuidanceStats | None = None


@dataclass(frozen=True, slots=True)
class VerifiedProgram:
    program: Program
    depth: int


@dataclass(frozen=True, slots=True)
class SearchEvent:
    action: str
    depth: int
    key: bytes | None
    parent: bytes | None = None
    origin: str | None = None
    score: Fraction | None = None
    reason: str | None = None
    demonstration_status: tuple[str, ...] = ()
    generation_truncation: tuple[str, ...] = ()
    ranking_features: tuple[tuple[str, Fraction], ...] = ()
    rank_change: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "action": self.action, "depth": self.depth,
            "id": hashlib.sha256(self.key).hexdigest() if self.key is not None else None,
            "parent_id": hashlib.sha256(self.parent).hexdigest() if self.parent is not None else None,
            "program": json.loads(self.key) if self.key is not None else None,
            "origin": self.origin, "score": str(self.score) if self.score is not None else None,
            "reason": self.reason, "demonstration_status": self.demonstration_status,
            "generation_truncation": self.generation_truncation,
        }
        if self.ranking_features:
            record["ranking_features"] = {name: str(value) for name, value in self.ranking_features}
        if self.rank_change is not None:
            record["rank_change"] = self.rank_change
        return record


@dataclass(frozen=True, slots=True)
class SearchTrace:
    limits: SearchLimits
    stats: SearchStats
    events: tuple[SearchEvent, ...]
    omitted_events: int
    options: SearchOptions = SearchOptions()

    def to_json(self, *, include_timing: bool = True) -> bytes:
        stats = asdict(self.stats)
        if not include_timing:
            del stats["elapsed_ns"]
        record = {
            "schema_version": 1, "limits": asdict(self.limits), "stats": stats,
            "options": asdict(self.options), "events": [event.to_dict() for event in self.events],
            "omitted_events": self.omitted_events,
        }
        return json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class SearchResult:
    verified: tuple[VerifiedProgram, ...]
    stats: SearchStats
    trace: SearchTrace | None


def grid_similarity(actual: Grid, target: Grid) -> Fraction:
    """Score equal cells over the union of both grids' top-left-aligned footprints."""
    height = min(actual.shape[0], target.shape[0])
    width = min(actual.shape[1], target.shape[1])
    equal = int(np.count_nonzero(actual[:height, :width] == target[:height, :width]))
    return Fraction(equal, actual.size + target.size - height * width)


_GEOMETRY = (
    Program((OperationCall("transpose"),)),
    *(Program((OperationCall("rotate", quarter_turns=turns),)) for turns in (1, 2, 3)),
    *(Program((OperationCall("reflect", axis=axis),)) for axis in ("left_right", "top_bottom")),
)


class _Stopped(Exception):
    def __init__(self, reason: Termination) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True, eq=False)
class _Node:
    program: Program
    key: bytes
    outputs: tuple[Grid, ...]
    score: Fraction
    parent: bytes | None
    cheap: Fraction = Fraction(0)
    refinements: tuple[tuple[str, Fraction], ...] = ()
    bucket: Hashable | None = None

    def rank(self) -> tuple[Fraction, int, bytes]:
        score = self.score + self.cheap + sum((value for _, value in self.refinements), Fraction(0))
        return -score, len(self.program.steps), self.key


@dataclass(slots=True)
class _Search:
    demos: tuple[Demonstration, ...]
    limits: SearchLimits
    trace_events: int | None
    clock: Callable[[], int]
    started: int
    options: SearchOptions
    cache: TaskCache | None
    guide: PerceptionGuide | None = None
    dispatch: DispatchStats = field(default_factory=DispatchStats)
    seen: set[bytes] = field(default_factory=set)
    solutions: list[tuple[int, int, bytes, Program]] = field(default_factory=list)
    events: list[SearchEvent] = field(default_factory=list)
    omitted_events: int = 0
    evaluated: int = 0
    generated: int = 0
    duplicates: int = 0
    pruned: int = 0
    failed: int = 0
    expanded: int = 0
    max_depth_reached: int = 0
    evidence_checks: int = 0
    sound_pruned: int = 0
    heuristic_pruned: int = 0

    def checkpoint(self) -> None:
        timeout = self.limits.timeout_s
        if timeout is not None and (self.clock() - self.started) / 1_000_000_000 >= timeout:
            raise _Stopped("timeout")

    def check_capacity(self) -> None:
        self.checkpoint()
        if self.evaluated >= self.limits.max_evaluations:
            raise _Stopped("evaluation_limit")

    def evidence_checkpoint(self) -> None:
        self.checkpoint()
        self.evidence_checks += 1

    def record(self, event: SearchEvent) -> None:
        if self.trace_events is not None:
            if len(self.events) < self.trace_events:
                self.events.append(event)
            else:
                self.omitted_events += 1

    def evaluate(
        self, program: Program, key: bytes, depth: int, parent: bytes | None, origin: str,
    ) -> _Node | None:
        self.check_capacity()
        self.evaluated += 1
        self.max_depth_reached = max(self.max_depth_reached, depth)
        self.seen.add(key)
        try:
            verification = verify_program(
                program, self.demos, retain_outputs=True, checkpoint=self.checkpoint,
                cache=self.cache, dispatch=self.dispatch,
            )
            outputs = tuple(demo.output for demo in verification.demonstrations if demo.output is not None)
            score = None
            if len(outputs) == len(self.demos):
                score = sum(
                    (grid_similarity(grid, demo.output) for grid, demo in zip(outputs, self.demos, strict=True)),
                    Fraction(0),
                ) / len(self.demos)
            self.checkpoint()
        except _Stopped as stop:
            self.record(SearchEvent("interrupted", depth, key, parent, origin, reason=stop.reason))
            raise

        statuses = tuple(demo.status for demo in verification.demonstrations)
        if verification.accepted:
            self.solutions.append((depth, len(program.steps), key, program))
            action = "verified"
        elif score is None:
            self.failed += 1
            action = "rejected"
        else:
            action = "scored"
        self.record(SearchEvent(
            action, depth, key, parent, origin, score, verification.rejection_reason, statuses,
        ))
        if not verification.accepted and score is not None:
            cheap = self.guide.cheap(outputs) if self.guide is not None else Fraction(0)
            bucket = (
                state_bucket(program, depth, self.limits.max_depth, outputs)
                if self.options.heuristic_pruning else None
            )
            return _Node(program, key, outputs, score, parent, cheap=cheap, bucket=bucket)
        return None

    def extensions(self, node: _Node, depth: int) -> Iterator[tuple[Program, str]]:
        self.check_capacity()
        self.expanded += 1
        residual = tuple(
            Demonstration(grid, demonstration.output)
            for grid, demonstration in zip(node.outputs, self.demos, strict=True)
        )
        try:
            batch = generate_candidates(
                residual, limits=self.limits.candidate_limits, checkpoint=self.evidence_checkpoint,
                cache=self.cache,
            )
        except _Stopped as stop:
            self.record(SearchEvent("expansion_interrupted", depth, node.key, node.parent, reason=stop.reason))
            raise
        self.record(SearchEvent("expanded", depth, node.key, node.parent, generation_truncation=batch.truncation))
        yield from ((candidate.program, "inferred") for candidate in batch.candidates)
        yield from ((program, "geometry") for program in _GEOMETRY)

    def _keep(self, beam: list[_Node], child: _Node, depth: int, cutoff: int) -> None:
        if child.bucket is not None:
            peers = [node for node in beam if node.bucket == child.bucket]
            if len(peers) >= self.options.state_quota:
                removed = max((*peers, child), key=_Node.rank)
                self.heuristic_pruned += 1
                self.record(SearchEvent(
                    "heuristic_pruned", depth, removed.key, removed.parent,
                    score=removed.score, reason="state_quota",
                ))
                if removed is child:
                    return
                beam.remove(removed)
        beam.append(child)
        beam.sort(key=_Node.rank)
        if len(beam) > cutoff:
            self._record_beam_cut(beam.pop(), depth)

    def _record_beam_cut(self, removed: _Node, depth: int) -> None:
        self.pruned += 1
        self.record(SearchEvent(
            "beam_pruned", depth, removed.key, removed.parent, score=removed.score, reason="beam_width",
        ))

    def _rerank(self, beam: list[_Node], depth: int) -> list[_Node]:
        width = self.limits.beam_width
        if self.guide is None or len(beam) <= width:
            return beam
        ranked = []
        previous = {node.key: index for index, node in enumerate(beam)}
        for index, node in enumerate(beam):
            features = (
                self.guide.refine(node.program, node.outputs, self.checkpoint)
                if index < self.options.shortlist else ()
            )
            ranked.append(replace(node, refinements=features))
        ranked.sort(key=_Node.rank)
        for index, node in enumerate(ranked):
            if node.refinements:
                self.record(SearchEvent(
                    "guidance_ranked", depth, node.key, node.parent, score=node.score,
                    ranking_features=(("colour_and_grid_area", node.cheap), *node.refinements),
                    rank_change=(previous[node.key], index),
                ))
        for removed in ranked[width:]:
            self._record_beam_cut(removed, depth)
        return ranked[:width]

    def build_beam(self, frontier: list[_Node], depth: int) -> list[_Node]:
        next_beam: list[_Node] = []
        cutoff = self.limits.beam_width
        if self.guide is not None:
            cutoff = max(cutoff, self.options.shortlist)
        proofs: dict[Hashable, bytes] = {}
        verified_keys: set[bytes] = set()
        for parent in frontier:
            for extension, origin in self.extensions(parent, depth - 1):
                self.checkpoint()
                self.generated += 1
                steps = (*parent.program.steps, *extension.steps)
                if len(steps) > MAX_PROGRAM_STEPS:
                    self.record(SearchEvent("rejected", depth, None, parent.key, origin, reason="dsl_step_limit"))
                    continue
                program = Program(steps)
                key = program.to_json()
                if key in self.seen:
                    self.duplicates += 1
                    self.record(SearchEvent("duplicate", depth, key, parent.key, origin, reason="canonical_duplicate"))
                    continue
                proof = None
                if self.options.sound_pruning:
                    if invalid_grid_extension(extension, parent.outputs):
                        self.sound_pruned += 1
                        self.record(SearchEvent(
                            "sound_pruned", depth, key, parent.key, origin, reason="invalid_grid_precondition",
                        ))
                        continue
                    proof = sound_key(program), state_context(program, depth, self.limits.max_depth)
                    leader = proofs.get(proof)
                    if leader is not None and leader < key and (
                        leader in verified_keys or any(node.key == leader for node in next_beam)
                    ):
                        self.sound_pruned += 1
                        self.record(SearchEvent(
                            "sound_pruned", depth, key, parent.key, origin, reason="equivalent_total_grid_rewrite",
                        ))
                        continue
                prior_solutions = len(self.solutions)
                child = self.evaluate(program, key, depth, parent.key, origin)
                if child is not None:
                    self._keep(next_beam, child, depth, cutoff)
                if proof is not None:
                    verified = len(self.solutions) > prior_solutions
                    if verified:
                        verified_keys.add(key)
                    if verified or (child is not None and child in next_beam):
                        if leader is None or key < leader or (
                            leader not in verified_keys and all(node.key != leader for node in next_beam)
                        ):
                            proofs[proof] = key
        return self._rerank(next_beam, depth)

    def explore(self) -> Termination:
        if not self.demos:
            return "no_demonstrations"
        if any(type(demo) is not Demonstration or not is_arc_grid(demo.input) or not is_arc_grid(demo.output)
               for demo in self.demos):
            return "invalid_demonstrations"
        if self.options.guidance:
            self.guide = PerceptionGuide(self.demos, self.options, self.cache)
        root = Program()
        node = self.evaluate(root, root.to_json(), 0, None, "root")
        if node is None:
            return "frontier_exhausted"
        frontier = [node]
        for depth in range(1, self.limits.max_depth + 1):
            frontier = self.build_beam(frontier, depth)
            if not frontier:
                return "frontier_exhausted"
        return "depth_limit"


def search_programs(
    demonstrations: tuple[Demonstration, ...], *, limits: SearchLimits = SearchLimits(),
    options: SearchOptions = SearchOptions(),
    trace_events: int | None = None, clock: Callable[[], int] = perf_counter_ns,
) -> SearchResult:
    """Search solver-visible demonstrations under fixed depth, width, and work limits."""
    if type(demonstrations) is not tuple:
        raise TypeError("beam search requires a tuple of Demonstration values")
    if trace_events is not None and (type(trace_events) is not int or trace_events < 0):
        raise ValueError("trace_events must be a nonnegative integer or None")
    cache = TaskCache(options.cache_entries, options.cache_bytes) if options.caching else None
    work = _Search(demonstrations, limits, trace_events, clock, clock(), options, cache)
    try:
        termination = work.explore()
    except _Stopped as stop:
        termination = stop.reason
    ranked = sorted(work.solutions, key=lambda solution: solution[:3])
    verified = tuple(VerifiedProgram(program, depth) for depth, _, _, program in ranked)
    stats = SearchStats(
        termination, work.evaluated, work.generated, work.duplicates, work.pruned, work.failed,
        work.expanded, work.max_depth_reached, work.evidence_checks, clock() - work.started,
        work.dispatch.programs, work.dispatch.operations, work.sound_pruned, work.heuristic_pruned,
        cache.report() if cache is not None else None, work.guide.stats if work.guide is not None else None,
    )
    trace = (
        SearchTrace(limits, stats, tuple(work.events), work.omitted_events, options) if trace_events is not None else None
    )
    return SearchResult(verified, stats, trace)


@dataclass(frozen=True, slots=True, eq=False)
class SearchPrediction:
    search: SearchResult
    predictions: tuple[tuple[Grid, ...], ...] | None
    submitted: tuple[VerifiedProgram, ...]
    rejected: tuple[tuple[VerifiedProgram, ExecutionFailure], ...]


@dataclass(frozen=True, slots=True)
class BeamSearchSolver:
    limits: SearchLimits = SearchLimits()
    options: SearchOptions = SearchOptions()

    def predict(self, task: SolverTask, *, k: int = 1, trace_events: int | None = None) -> SearchPrediction:
        if type(task) is not SolverTask:
            raise TypeError("beam prediction requires a SolverTask")
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        search = search_programs(task.demonstrations, limits=self.limits, options=self.options, trace_events=trace_events)
        submissions: list[tuple[Grid, ...]] = []
        submitted = []
        rejected = []
        seen = set()
        for solution in search.verified if task.test_inputs else ():
            grids = []
            for grid in task.test_inputs:
                outcome = execute(solution.program, grid)
                if isinstance(outcome, ExecutionFailure):
                    rejected.append((solution, outcome))
                    break
                grids.append(outcome)
            else:
                key = tuple((grid.shape, grid.tobytes()) for grid in grids)
                if key not in seen:
                    seen.add(key)
                    submissions.append(tuple(grids))
                    submitted.append(solution)
                    if len(submissions) == k:
                        break
        predictions = tuple(zip(*submissions, strict=True)) if submissions else None
        return SearchPrediction(search, predictions, tuple(submitted), tuple(rejected))

    def __call__(self, task: SolverTask, *, k: int) -> tuple[tuple[Grid, ...], ...] | None:
        return self.predict(task, k=k).predictions
