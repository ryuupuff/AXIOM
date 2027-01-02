# AXIOM development roadmap

Use [progress](docs/PROGRESS.md) for current status, [architecture](docs/ARCHITECTURE.md)
for the research protocol and [engineering instructions](AGENTS.md) for the approval workflow.
The sequence below is provisional. A milestone can pass with a negative result if
its tests and evidence meet the agreed criteria. No accuracy gain is assumed.

The local [Reasoning Observatory prototype](docs/OBSERVATORY_ROADMAP.md)
has its own F.1–F.7 milestones.

## Milestone 0 — Project governance and research foundations

**Deliverables** — `AGENTS.md`, `ROADMAP.md`, `docs/ARCHITECTURE.md` and `docs/PROGRESS.md`.

**Acceptance** — Verify repository and dataset provenance, document the evaluation
boundary, align milestones and experimental deliverables, check links and inspect
the Git diff. Obtain owner review before closing. Implementation requires a separate plan.

## Phase 1 — Engineering foundations

| Milestone | Acceptance criteria |
| --- | --- |
| 1.1 · Project structure and reproducibility | A documented Windows setup reproduces the environment from tracked dependency metadata. The package imports and pytest discovers and passes a smoke test. |
| 1.2 · ARC representation and loader | Validate all 400 training tasks. Test malformed grids, multiple test inputs and the absence of expected answers from the solver interface. Use synthetic fixtures for failure cases. |
| 1.3 · Grid visualization | Render rectangular grids with consistent color mapping, dimensions and demonstration pairs. Check orientation and solver-visible test inputs on known fixtures. |
| 1.4 · Dataset partitioning | Reproduce a task-level development and validation split from a recorded seed and dataset revision. Verify disjointness, full training coverage and exclusion of official evaluation tasks. |
| 1.5 · Evaluation framework | Test exact task scoring across all test inputs, attempt limits, invalid predictions, timeouts and abstentions. Record timings and failure reasons independently of the solver. |
| 1.6 · Deterministic baselines | Test simple rules such as copying the input or applying a fixed rotation. Repeated runs yield identical predictions under the same configuration. |
| 1.7 · Benchmark reporting | Reproduce a validation report with configuration, task counts, accuracy, latency, resource measurements, missing metrics and representative failures. Keep official evaluation sealed. |

**Future learning record** — Plan `docs/LEARNING.md` for a separately approved
Phase 1 documentation change. Each entry should explain a concept in the learner's
own words, link a hands-on implementation and tests, discuss complexity and failure
cases, and include a technical interview question with a worked answer.

## Phase 2 — Object-centric perception

**Status** — Complete through Milestone 2.7 on 2026-12-31. The
[Phase 2 benchmark](docs/PHASE2_BENCHMARK.md) records correctness and performance.

Perception retains raw grids alongside alternative segmentations, object
descriptors, spatial relationships and demonstration correspondences. The
desktop Inspector and scene JSON exports support debugging. Structured
reasoning trace integration remains planned separately.

## Phase 3 — DSL and symbolic program synthesis

**Status** — Complete on 2027-01-01 with Milestone 3.7, Symbolic Solver
Benchmarking and Failure Analysis. The
[Phase 3 technical report](docs/PHASE3_SYMBOLIC_BENCHMARK.md) records the frozen
configuration, benchmarks and representative failures.

Define typed transformations, a bounded interpreter and deterministic candidate
search. Test composition, invalid operations, duplicate handling and budget
exhaustion. Reproduce a fixed-budget symbolic baseline and trace candidate
programs, rejected hypotheses and demonstration verification results.

## Phase 4 — Neural-guided search

Build reproducible synthetic examples and train a lightweight PyTorch ranker.
Keep validation tasks out of training and synthetic derivations. Record training
configuration, seeds, memory use and checkpoint identity. Compare guided and
unguided search using the same DSL, verifier and candidate limits. Report ranking
overhead and end-to-end results, including regressions.

## Phase 5 — Hybrid reasoning and LLM integration

Constrain generated hypotheses to allowed operations. Test invalid responses,
timeouts and retry limits. Establish a separate fixed-budget LLM-only baseline.
Record model and prompt versions, calls, input and output tokens, pricing basis
and verification outcomes. Demonstrate that prompts contain no expected answers.

## Phase 6 — Adaptive inference

Implement budget-aware routing and stopping. Verify hard limits, fallback behavior,
abstention and structured reasoning traces with routing decisions, latency and
resource consumption. Replay a run from its recorded events. Investigate confidence
calibration on development data and evaluate coverage versus error on validation
before relying on any confidence threshold.

## Phase 7 — Scientific evaluation

- Freeze the systems, task lists, scoring rules and numeric budget schedule before
  public held-out evaluation. Keep genuinely unseen external evaluation separate
  and report it only if independently available.
- Publish accuracy-versus-compute and accuracy-versus-cost curves comparing adaptive
  inference with fixed-budget symbolic, neural-guided and LLM-only baselines.
  Apply the [budget and measurement protocol](docs/ARCHITECTURE.md#experimental-protocol).
- Report uncertainty, component ablations, calibration and abstention findings,
  failure categories and reproducibility checks. Identify missing measurements and
  limits on comparisons. Preserve negative results.

## Phase 8 — Interactive reasoning observatory and deployment

Expose the tested engine through an API and a web interface. Verify end-to-end
trace replay, including rejected candidates, routing decisions and resource use.
Test answer isolation and redaction. Reproduce a container build and CI checks.
Obtain explicit deployment approval and verify the hosted application after release.

## Phase 9 — Research documentation and public release

Produce a technical report, portfolio walkthrough, setup guide and reproducible
benchmark instructions. Verify a clean setup, audit publication artifacts for data
and secrets, and link claims to evidence. Confirm licensing and obtain explicit
approval for public release.
