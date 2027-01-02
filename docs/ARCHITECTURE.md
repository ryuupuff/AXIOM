# AXIOM provisional architecture

**Status** — Working architecture and research design. See [progress](PROGRESS.md)
for implemented components and measurements and the [roadmap](../ROADMAP.md)
for the order of work.

## Research objective

Can an adaptive neuro-symbolic reasoning system solve unfamiliar ARC-AGI tasks
as accurately as or more accurately than a conventional LLM-only system while
using fewer resources? Compare it with fixed symbolic and neural-guided search
as well, so that the contribution of routing can be measured separately.

Test accuracy at matched budgets and resources consumed at matched accuracy.
Define the tolerance for comparable accuracy before examining final results.
A faster run, fewer candidates or a higher demonstration fit alone would not
establish better generalization. Record neutral and negative results.

## Constraints and scope

- Target Windows, VS Code and Python 3.11.9. The reported laptop has 16 GB RAM
  and an NVIDIA GeForce RTX 4050 with 6 GB VRAM. Measure usable memory before
  selecting model size or batch size.
- Plan work in milestones divisible into sessions of two to three hours.
  Start with a local Python package and CPU-capable baselines. Introduce
  dependencies when a milestone requires them.
- Start with ARC-AGI-1. Defer ARC-AGI-2, persistent skill learning, hosted
  infrastructure and large training runs until justified by evidence.

## Data and evaluation boundaries

The inspected [ARC-AGI-1 revision](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34)
is `399030444e0ab0cc8b4e199870fb20b863846f34`. Record the full revision and
partition manifest for every experiment. Keep the dataset outside AXIOM's Git history.

| Population | Intended use |
| --- | --- |
| Development | 320 of 400 training tasks for exploration, learning and internal resampling. |
| Internal validation | Remaining 80 training tasks for model selection and comparison. Prior access via the explorer and repeated use limit the strength of generalization claims. |
| Public held-out evaluation | The 400 public evaluation tasks, reserved for a frozen protocol. Public availability means prior exposure, including model pretraining, cannot be ruled out. |
| Genuinely unseen external evaluation | A separate, independently controlled assessment with documented provenance and exposure controls. No such set is currently established. Report separately and disclose uncertainty about prior exposure. |

The [fixed manifest](../configs/splits/arc_agi_1.json) is the source of truth for
experiments. Milestone 1.4 shuffled sorted training IDs once with Python 3.11.9
and `random.Random(42).shuffle`. The first 320 IDs went to development and the
remaining 80 to validation. Each list was then sorted for iteration. The seed is
for auditing. Load membership from the manifest before deriving training examples.
Record the manifest checksum and dataset revision with each run.

Keep all examples and derivatives
of a task in its partition. Exclude public evaluation tasks from development,
prompt design, skill extraction, calibration and tuning. If exposure cannot be
established, describe the evaluation as exposure-unknown.

### Within a task

A grid is a rectangular array with height and width from 1 to 30 and integer
colors from 0 to 9. A task contains demonstration input/output pairs and one
or more test inputs. These within-task roles are separate from dataset partitions.

The evaluator owns the labeled task files. Its ingestion layer validates records
and constructs a solver view containing only demonstrations and test inputs.
Expected test grids stay in the evaluator. The solver receives no raw labeled
records, answer paths, scoring callbacks or test feedback. Use synthetic fixtures
to test this boundary across serialization, prompts, traces and caches.

A candidate can match every demonstration and still fail on a test input.
Verification checks demonstrations. Scoring compares finalized predictions with
the expected grids after the solver has stopped. Keep scoring records separate
from solver events.

## Proposed reasoning pipeline

```mermaid
flowchart TD
    A[Evaluator-owned ingestion] --> B[Demonstrations and test inputs]
    A --> C[Isolated expected outputs]
    B --> D[Raw grids and perception]
    D --> E[Budget controller]
    E --> F[Deterministic rules]
    E --> G[Symbolic search]
    H[Optional neural ranking] --> G
    E --> I[Constrained LLM proposals]
    F --> J[Execute and verify on demonstrations]
    G --> J
    I --> J
    J -->|Fit, errors and usage| E
    E -->|Stop| K[Final predictions or abstention]
    K --> L[Independent scorer]
    C --> L
    L --> M[Offline reports]
```

This is the target hybrid design. Each baseline uses only its declared components.
Early phases can call a single strategy directly.

### Perception and representation

Retain the raw NumPy grid alongside alternative object interpretations. Use
OpenCV connected components where helpful. A diagonal contact may represent one
object with eight-neighbor connectivity or two with four-neighbor connectivity.
Record connectivity, background choice, masks, colors, areas, bounding boxes
and spatial relationships so segmentation mistakes can be investigated.

Milestone 2.1 implements grid-level perception in `axiom.perception`.
`detect_background(grid)` reports all colours tied for the highest frequency
on the border and across the whole grid. These are separate hypotheses. Each
border cell counts once. Pass a chosen colour to `extract_scene`, or pass
`None` to include every cell. Each scene also records the available hypotheses.

```python
from axiom.perception import detect_background, extract_scene

hypotheses = detect_background(grid)
scenes = [
    extract_scene(grid, background=colour, connectivity=4, grouping="same_colour")
    for colour in sorted(set(hypotheses.border) | set(hypotheses.whole_grid))
]
scenes.append(extract_scene(grid, background=None, connectivity=8, grouping="foreground"))
rebuilt = scenes[-1].reconstruct()
```

The `same_colour` setting extracts components separately for each colour.
The `foreground` setting lets adjacent cells of different colours share an
object. Both settings support 4- and 8-connectivity. Objects are ordered by
their first occupied cell in row-major order. Bounding boxes use
`(top, left, bottom, right)` with exclusive bottom and right edges.
Each object holds a read-only mask and the original colours at its true
cells in row-major order. Reconstruction fills a canvas of the recorded
dimensions with the chosen background and paints object pixels through their
masks. With `background=None`, the objects cover the entire canvas.

#### Object descriptors

Grid coordinates are zero-based `(row, column)`. Rows increase downward and
columns increase to the right, with integer coordinates at cell centres.
Bounding boxes include top and left and exclude bottom and right.

| Property | Definition |
| --- | --- |
| `height`, `width` | Bounding box row and column spans in cells. |
| `area` | Number of occupied cells in the mask. |
| `centroid` | Mean of the occupied cell coordinates, in original grid coordinates. It can be fractional or lie inside a hole. |
| `aspect_ratio` | Width divided by height. |
| `fill_ratio` | Area divided by bounding box area. |
| `colour_counts` | Ten counts, indexed by ARC colour 0–9. Only original object pixels contribute. |
| `colours`, `dominant_colours` | Present colours and the colours tied for the highest count, respectively. Both are ordered by ascending colour. |

The extractor uses OpenCV's existing area, bounding box and centroid. One NumPy
histogram per object also supplies its colour list and dominant colours. Height,
width and ratios are derived from the stored geometry. A scene with all cells
excluded by its selected background has an empty object list.

#### Shape analysis

`classify_shape(component)` uses exact occupancy. It checks for a single
cell, a filled horizontal or vertical line, a filled square or rectangle,
a complete 45-degree diagonal line, then a rectangular frame with a one-cell
border and empty interior. The remaining masks are `irregular`.

`shape_symmetry(component)` compares cells across the horizontal axis
(top and bottom) and vertical axis (left and right). It checks the two
diagonals on square masks and returns the matching nonidentity rotations
from 90, 180 and 270 degrees counterclockwise. Set `colour_aware=True` to
require symmetry of the original colour layout as well as occupancy.

`shape_signature` uses the tight object box as its origin, so translated
copies have the same key. Each key contains the matching policy, dimensions
and row-major cell bytes. Mask keys encode absence and presence as 0 and 1.
Colour-aware keys store the original ARC colour and use 10 for empty cells.
The `exact` policy keeps the orientation. The `rotations` policy uses all
four right-angle orientations. The `rotations_and_reflections` policy also
includes their reflected forms. Canonicalization takes the lexicographically
smallest `(height, width, cell bytes)` among the allowed transforms.
`shapes_match` compares two keys under the same policy.

Shape helpers run on demand and take individual components. Matching
requires exact size, occupancy and, when requested, colour placement.

#### Spatial relationships

`iter_relationships(scene)` yields immutable records in lexicographic
`(first, second)` index order with `first < second`. Indices refer to
`scene.objects`. A scene with fewer than two objects yields no records.

| Relationship | Definition |
| --- | --- |
| Edge and diagonal contact | Independent flags. An occupied cell pair shares an edge when the offsets are one cell on one axis and zero on the other. Diagonal contact requires a one-cell offset on both axes. |
| Relative position and alignment | Subtract the first centroid from the second along each axis. Positive offsets mean below and right. Horizontal alignment compares rows and vertical alignment compares columns, with a tolerance of 10⁻⁹ cells. |
| Distances | Euclidean distance between centroids and minimum Manhattan distance between occupied cell centres, in grid cells. |
| Bounding-box containment | Test each direction separately. The inner box can share edges with the outer box. |
| Enclosure | Every occupied cell of the inner object lies in the same bounded 4-connected region of the outer mask's complement. |

Enclosure treats the outer object as the only barrier. A padded exterior
identifies regions with a four-neighbour escape path, independent of the
scene's segmentation connectivity. An escape requires an edge-connected
route to the exterior. The iterator reuses occupied cell coordinates and computes
distance and diagonal-contact maps once per source. It labels holes on demand.

#### Demonstration object correspondence

Pass the scenes extracted from a solver-visible demonstration to
`correspond_objects(input_scene, output_scene)`. The result groups compatible
objects by their exact local pixel layouts. Canonical mask signatures restrict
the rigid candidates. Each verified group represents every pairing between its
input and output indices, sharing the compatible orientations and colour maps.
`iter_candidates()` expands the groups lazily. Groups are ordered by their
first input and output indices, with ascending indices within each group.

Apply a verified descriptor in this order:

1. Read the source's tight masked raster using zero-based `(row, column)`.
   Occupied pixels keep their ARC colours and empty positions use a sentinel
   outside the palette.
2. Reflect left–right if requested, then rotate counterclockwise by 0, 90, 180
   or 270 degrees. The oriented tight raster has its own local origin at
   `(0, 0)`. Descriptors enumerate the non-reflected rotations first, followed
   by the reflected rotations, in ascending angle order.
3. Substitute each occupied pixel using the stored colour map. The same
   source colour must map to the same target colour throughout the object.
   Several source colours may share a target colour.
4. Place the oriented raster at the source bounding-box origin plus the
   descriptor's `(row, column)` offset. A positive offset moves down or right.
   The source and target canvases can differ in size. `replay_transform`
   returns the target origin, mask and occupied pixel colours.

The identity orientation with zero offset and identity colour map represents
an unchanged object. Symmetric orientations and multiple candidate partners
are retained. Mutually unique verified partners provide anchors. The result
carries existing spatial relationships to those anchors on both sides.

Heuristic hypotheses have separate records. A colour conflict has matching
rigid geometry and conflicting pixel-to-pixel colour assignments under every
matching orientation. A possible shape change requires two objects without
verified partners, a shared colour and mask intersection-over-union of at
least one half in the original grid coordinates. Rigid colour conflicts
remain a separate case. An object with zero verified or heuristic candidates
is a possible addition or removal. More than one verified target for an
input is possible duplication, including cases with competing sources.

#### Scene serialization and inspection

`scene_to_dict` in `axiom.perception.serialization` produces a deterministic
JSON-ready mapping independent of Matplotlib. Schema version 1 stores the
raw grid, dimensions, segmentation choices and background hypotheses.
Zero-based object IDs follow scene order. Masks use local bounding-box
coordinates and pixels follow occupied cells in row-major order. The selected
background and object data suffice to reconstruct the canvas.

Callers can include shape descriptors, relationship records and grouped
demonstration correspondence. Relations reference the scene's object IDs.
Correspondence references indices in each demonstration scene and keeps
verified groups separate from colour conflicts and possible shape changes.

The Matplotlib Inspector shares the solver-only task interface and grid
renderer with the overview. It keeps the focused scenes and computes
relationships for the selected object and correspondence for the current
demonstration on demand. Grid or segmentation changes invalidate the relevant
cache. The renderer maps cell centres to `(column + 0.5, row + 0.5)`.
Test entries contain only the input scene. Structured reasoning traces are
planned separately.

### DSL, search and verification

Milestone 3.1 implements a typed grid-to-grid pipeline in `axiom.dsl`.
`Program` stores an ordered tuple of immutable `OperationCall` values. Each
call is validated against the fixed registry before it can enter a program.
An empty pipeline copies the input. A program can contain up to 64 steps.

| Operation | Parameters and behavior |
| --- | --- |
| `identity` | Copies the current grid. |
| `rotate` | `quarter_turns` is an integer from 0 to 3, counterclockwise. |
| `reflect` | `axis` is `left_right` or `top_bottom`. |
| `transpose` | Swaps rows and columns. |
| `recolour` | `mapping` contains 1–10 distinct source colours and their targets, both from 0 to 9. Substitution is simultaneous and fails if the grid contains an unmapped colour. |
| `crop` | `top` and `left` are 0–29 and `bottom` and `right` are 1–30. Bounds are zero-based, half-open, nonempty, and must fit the current grid. |

Schema 1 JSON stores `schema_version` and `steps`, with `op` and `params` in
each step. A colour map is an array of `[source, target]` pairs. The decoder
accepts at most 16 KiB of UTF-8 JSON. It rejects duplicate keys, unknown
fields and operation IDs, and invalid parameters with a `ProgramError`.
`to_json()` returns compact bytes with canonical key and colour-map order.

```python
from axiom.dsl import OperationCall, Program, execute

program = Program((OperationCall("rotate", quarter_turns=1), OperationCall("transpose")))
result = execute(Program.from_json(program.to_json()), grid)
```

The interpreter dispatches through the registry and validates the input and
intermediate grids before conversion to `uint8`. The result is a read-only ARC
grid or an `ExecutionFailure` identifying the first failure and, when relevant,
the zero-based step index and operation. A grid-only program accepts a single
grid and performs zero perception calls.

#### Object selectors and transformations

Milestone 3.2 adds `Grid → Scene → Selection → Grid` stages to schema 1.
Existing grid programs retain their canonical bytes. A program must still
produce a grid. To edit the result of an object operation, extract a new scene
from that grid and select again.

| Stage | Contract |
| --- | --- |
| `extract_objects` | Requires a background colour from 0 to 9, `connectivity` of 4 or 8, and `grouping` of `same_colour` or `foreground`. Reuses the Phase 2 extractor. |
| `select_objects` | Optional conjunctive filters are `colour`, inclusive `min_area` and `max_area`, `shape` from Phase 2, and `within` as a half-open box containing the object's bounds. Omitted filters serialize as `null`. |
| Selection rank | `rank` defaults to `all` and also accepts `largest`, `smallest`, `topmost`, `bottommost`, `leftmost`, and `rightmost`. Position ranks compare the corresponding bounding-box edge. |
| Selection policies | `ties` defaults to `all` and also accepts `first` in row-major scene order or `error`. `on_empty` defaults to `error`. `keep` makes the edit a no-op when the selection is empty. |
| `translate_objects`, `duplicate_objects` | Apply `rows` and `columns` offsets from −29 to 29, with positive offsets moving down and right. Duplication leaves source objects in place. |
| `rotate_objects`, `reflect_objects` | Use the grid operation's `quarter_turns` or `axis`. Orient the tight raster and re-anchor its resulting box at the original top-left. Mask holes stay transparent. |
| `recolour_objects`, `remove_objects` | Recolour occupied pixels with the grid operation's `mapping` or replace them with the explicit scene background. |

The interpreter checks scene geometry, masks, colour membership and agreement
with the source grid. A selection must refer to the current scene and contain
unique, ordered indices. Colour, area and position filters run before optional
shape classification. The DSL requests no spatial relationships, signatures,
symmetry analysis, or correspondences.

Edits clear selected sources together before placing destinations. A placement
outside the canvas or overlapping occupied cells rejects the entire operation.
Unselected objects and duplicate sources count as occupied. Destinations also
count as occupied for the duration of an edit, including pixels recoloured to
the background colour. Later extraction interprets the resulting grid afresh.

#### Supplied program execution and verification

Milestone 3.3 uses the same typed interpreter for grid-only and mixed programs,
with or without trace capture. `Program.complexity()` reports step count,
canonical JSON size, scene-extraction steps, and selectors that request shape
analysis. The counts describe the program structure. A selector can skip shape
classification when its cheaper filters produce zero candidates.

`ExecutionLimits.max_steps` can tighten the existing 64-step cap. A program
that exceeds it fails before dispatch. An attempted operation counts once,
including when it fails. `verify_program` runs one supplied program over the
demonstrations in order. It compares grid dimensions and values exactly,
records each demonstration outcome, and accepts only if every demonstration
matches. A candidate with no demonstrations is rejected. An optional total
step budget reserves enough headroom for the whole next demonstration before
running it and charges only steps attempted. The first nonmatch determines the
rejection code, and later demonstrations are checked while they fit the budget.

`FixedProgramSolver` takes `SolverTask` input. It runs ordered test inputs
after the program passes all demonstrations and abstains if a test execution
fails. The existing evaluator scores the finalized submission and can enforce
a hard task timeout. Demonstration verification cannot access the evaluator's
expected test grids.

`run_program(..., trace_events=N)` retains the first `N` step events, including
validated output grid snapshots, operation parameters, scene object counts or
selection indices, structured failures, and elapsed nanoseconds. Trace schema 1
also keeps the validated input, canonical program, step limit, dispatch count,
and terminal grid or failure, including when the event prefix is truncated.
Invalid input grids and invalid intermediate values are excluded from
snapshots. A demonstration report can attach these traces alongside mismatch
categories and counts.

For a trace with a validated program and input, `replay_trace` reruns the saved
program and limits. Compare JSON from `to_json(include_timing=False)` to check
replayed events and outcomes independently of wall-clock variation. Trace
capture leaves the execution budget and candidate decision unchanged.

#### Candidate generation and parameter inference

Milestone 3.4 accepts only a tuple of demonstrations. Each candidate is one
whole-grid operation or an object extraction and selector followed by one
edit. Whole-grid orientations must match every demonstration. Recolouring
merges compatible aligned-cell bindings. Cropping finds candidate origins
using an observed target colour and checks the same absolute bounds across
demonstrations. Several matching windows or orientations can survive.

Object inference ranks background colours by border and whole-grid votes and
tries bounded connectivity and grouping variants. It reuses Phase 2's grouped
raster comparisons before any spatial relationships or overlap heuristics.
Exact layouts and observed origins suggest translations, rotations,
reflections, recolouring, and copies. Pixels cleared to the explicit
background provide removal evidence. Object rotations and reflections must fit
the DSL's supported orientations and top-left anchor. Colour, area, shape,
bounding-box and rank predicates are checked using the DSL selector. Recolour
bindings must agree over all objects selected across the demonstrations.
Other object proposals may have partial support and go to the exact verifier.

Default limits are 64 returned programs, four scene settings, and 4,096
charged evidence checks per task. Charged work includes grid checks, target
windows, raster comparisons, expanded object pairs, and selector work. A
deterministic share for each setting and demonstration limits dense evidence
and leaves room for selector binding. Separate counters report candidate,
scene, and evidence truncation. Candidates are deduplicated by canonical
program bytes, then ordered by the number of supporting demonstrations,
program length, and canonical bytes. The versioned candidate report records
which demonstrations, scene settings, object links, bounds, and observed
grid colour maps support each program.

Development scoring verifies retained candidates and submits the first
demonstration-verified program through the evaluator at `k=1`. A failure on a
test input causes abstention. Generation and ordering use no test input or
expected test grid. The symbolic search that composes edits is a later stage.

#### Bounded beam search

Milestone 3.5 starts at the empty identity program. Each live prefix provides
its current demonstration grids as inputs to single-edit parameter inference.
A fixed catalog of rotations, reflections, and transpose also supplies
extensions when a useful edit only becomes apparent after an orientation
change. Depth counts edit blocks. One extraction, selection, and object edit
counts as one block, and the existing 64-call DSL limit still applies.

The verifier evaluates each canonical program on the original demonstrations
once and exposes its validated outputs to search. The heuristic averages the
per-demonstration fraction of equal cells over the union of the two grids'
top-left-aligned footprints. Cells outside the common rectangle contribute to
the denominator. The beam orders prefixes by descending exact rational score,
then by fewer DSL calls and canonical program bytes. A child may score below
its parent and still enter the beam. Distinct canonical programs can remain
even when their demonstration outputs agree.

The default beam holds six prefixes and allows three edit blocks, 128 unique
program evaluations, and a one-second cooperative search deadline. The
identity root and failed or interrupted evaluations count toward the cap.
Each expansion requests up to 24 inferred edits under four scene settings
and 1,024 charged evidence checks, with the six geometry extensions available
separately. A monotonic deadline is checked during inference and between
demonstrations. An in-flight operation can finish after the deadline, and an
evaluation that crosses it is excluded from the verified results. The
evaluator can separately enforce a hard solver timeout.

Exact verification on every demonstration makes a program eligible for
submission. The solver tries verified programs in depth, DSL-call-count, and
canonical order, and emits up to `k` distinct prediction tuples. A program
that fails on any test input is skipped, and the solver abstains when no
verified program yields a complete tuple. Test prediction runs happen after
the timed demonstration search, and expected test grids remain evaluator-owned.

Optional search traces use versioned JSON with canonical program and parent
identifiers, rational scores, exploration and rejection events, generation
truncation, and the terminal reason. The event prefix is bounded separately
from search. Excluding timing yields a stable representation for runs that
reach the same limits with the same candidate decisions.

#### Perception guidance, caching, and pruning

Milestone 3.6 adds four independent `SearchOptions` switches. They default to
off, preserving the Milestone 3.5 evaluation order and acceptance rule.

| Switch | Behavior |
| --- | --- |
| `guidance` | Adds cheap palette and canvas-area agreement to beam ranking. At a beam cut, a bounded shortlist can receive additional bonuses for component areas, exact mask signatures, relative positions, and grouped correspondence. Verified-program ordering and exact acceptance stay the same. |
| `caching` | Shares a task-local LRU across inference and verification for scenes, local shape descriptors, deterministic grid operations, and validated grid-returning prefixes. Lookup keys include exact array bytes, dimensions, type, and relevant settings or operations. |
| `sound_pruning` | Rejects a known-invalid crop or colour map on a demonstration prefix. It also collapses total grid rewrites such as two equal reflections if the equivalent representative is still active or verified, has the same expansion context, and wins the canonical tie-break. |
| `heuristic_pruning` | Limits states in a bucket defined by exact ordered demonstration outputs, remaining depth and call budget, and the extraction and selector history. Distinct prefixes in a bucket can behave differently on a test input. The quota can therefore discard a useful program. |

Guidance uses at most 12 shortlisted prefixes per beam cut. Defaults per
task are 24 scene comparisons, 128 shape signatures, 32 spatial comparisons,
and 64 grouped raster comparisons. Each scene contributes at most six
largest objects to shape, spatial, and correspondence evidence. Spatial
comparisons use relative bounding-box positions for adjacent selected anchors.
They bypass the full relationship iterator. A correspondence comparison cut
short by the raster budget contributes no correspondence bonus. Trace events
record the feature scores and any rank changes.

The shared cache retains at most 512 entries and 8 MiB of accounted key and
value bytes by default, evicting the oldest access first. Successful grid
values are stored as immutable snapshots. Scene and prefix lookups remain
subject to DSL validation and step-limit preflight. Failure and timeout
decisions are not cached. Logical candidate evaluations count as before.
Telemetry separates those from verifier runs that dispatch an operation and
physical dispatches within verification. Inference reports its evidence work
separately. The report also counts pruning by reason, cache hits, misses,
evictions, and peak accounted bytes. Cached values are local to one search
and derive only from solver-visible data.

The ablation runner compares the all-off reference, single switches, the
combined profile, and the combined profile with a context quota under
identical limits. Python-tracked peak allocations are measured in a separate
development sample with the same work caps and the deadline disabled, so
profiling overhead does not shorten search. Cache accounting and Python-tracked
peaks have different scopes, and neither measures the full process working set.

### Neural guidance and LLM assistance

A small PyTorch model could rank operations or partial programs using features
from the task and current search state. Train first on reproducible synthetic
examples. Compare its ranking with unguided ordering while holding the DSL and
verifier fixed. Include model execution time and memory in inference accounting.

An LLM could propose a constrained DSL program. Parse and validate it before
execution. Never execute generated Python. Count malformed proposals and retries
against the budget. The LLM-only comparator instead returns predicted grids
directly, with formatting checks and no symbolic search or neural ranker.

### Routing, stopping and reusable skills

Begin with explicit rules that choose a strategy, allocate a bounded increment,
inspect demonstration fit and remaining resources, then stop or switch strategies.
Reserve resources before a call and stop when the next action cannot fit.
A learned router would require evidence that its added overhead is justified.

A future skill library could store reusable programs with provenance, preconditions
and test cases. Derive skills only from development data, freeze the library for
evaluation and disable cross-task updates during scoring. Compare with the same
system without retrieval.

### Structured reasoning traces

Record observable solver events in a versioned, ordered format. Each event should
carry run and task identifiers, sequence number, stage, parent or candidate ID,
elapsed time and configuration identity. Store bounded references for large
artifacts. Track both per-event usage and cumulative totals without double counting.

| Event | Evidence to capture |
| --- | --- |
| Perception | Segmentation settings, objects, masks or references, relations and intermediate grids |
| Proposal | Strategy, candidate program or predicted grid, parent, rank and optional score |
| Verification | Demonstration matches, shape or cell mismatches, execution errors and elapsed time |
| Rejection | Rejected hypothesis ID and reason, such as invalid operation, mismatch, duplicate or pruning |
| Routing | Available actions, selected action, decision rule, remaining budget and stop reason |
| Resource use | Stage latency, CPU and GPU time where measurable, peak memory, candidates, calls, tokens and cost basis |
| Completion | Final prediction references or abstention, total usage, limits reached and failures |

Use traces for debugging, scientific evaluation and playback in the interactive
reasoning observatory. Replay should reconstruct recorded decisions without
calling a provider again. Distinguish recorded events from post-run analysis.
Exclude expected test answers, credentials, private model deliberations and
unredacted provider payloads. Keep raw traces local and review exports before release.

### Confidence calibration and abstention

Treat confidence as a research question. Demonstration fit, model scores and
agreement between candidates can all be misleading. Define the target as the
probability that the complete first prediction is correct. Fit any calibrator
using development folds and evaluate on disjoint tasks. Compare reliability
plots and Brier scores with an uncalibrated baseline, reporting sample counts
and uncertainty. Freeze thresholds before held-out evaluation.

For abstention, plot error among answered tasks against coverage, the fraction
answered. Report coverage and full-set accuracy together. An abstention counts
as unsolved in the primary score. Do not use confidence for routing until its
reliability and effects on the accuracy–resource trade-off have been tested.

## Experimental protocol

### Strategies and budgets

Use the same task IDs, solver-visible information, output attempt limit, hardware
where applicable and scoring rules for all strategies. Fixed-budget strategies
have a prespecified allocation and stopping rule for every task. They may stop
early under that rule. Adaptive inference can reallocate resources within the
same applicable per-task ceilings. Charge routing and failed attempts.

| Strategy | Fixed controls at each budget level |
| --- | --- |
| Symbolic | Candidate execution cap, program depth, search order and width. No neural or API calls. |
| Neural-guided | Same candidate and DSL limits as symbolic, frozen ranker and bounded ranking passes. No API calls. |
| LLM-only | Frozen model, prompt and decoding settings, maximum requests, retries, input and output tokens. No search. |
| Adaptive | Frozen routing policy with the same applicable component limits, a shared deadline and spending cap. No resource transfer between tasks. |

Before benchmarking, publish a machine-readable budget schedule. Each level must
specify numeric caps per task for wall seconds, CPU core-seconds, GPU device-seconds
where enforceable, candidate executions, ranking passes, requests, input and
output tokens, currency spend and submitted attempts. Set unused actions to zero.
Declare unavailable measurements and unenforceable limits explicitly. Log
overruns and classify them using a predefined rule. Pick feasible numeric levels
from development pilots, then freeze them before evaluating. The
[Phase 3 symbolic benchmark](PHASE3_SYMBOLIC_BENCHMARK.md) records the fixed-work
symbolic schedule and the budget frozen for internal validation.

### Scoring and reporting

- **Primary accuracy** — Fraction of all tasks solved on the first submission.
  Every test grid must match exactly in dimensions and values. Invalid outputs,
  timeouts, errors and abstentions remain in the denominator.
- **Bounded attempts** — In separate runs, report pass@k under a declared cap of
  k predictions per test input. Each input needs at least one exact match.
  Submit all attempts without answer feedback. Record k and total resource use.
- **Latency and compute** — Report median and P95 end-to-end latency, CPU
  core-seconds, GPU device-seconds, peak RAM and VRAM, candidate counts, calls
  and token counts. Separate training expense from per-task inference.
- **Cost** — Record billed API charges or estimate them from dated model rates
  and measured usage. State currency and any local hardware rate assumptions.
  Separate measured charges from modeled local costs. Report cost per attempted
  task and per solved task, marking the latter undefined when none are solved.

### Required curves and comparisons

Plot all four strategies across the frozen budget sweep. For each point record
the allowed budget, actual mean usage across all tasks, exact task accuracy,
sample size and uncertainty. Use paired task-level comparisons and record seeds,
repetitions, warm-up, caching, concurrency, software versions and hardware.

1. **Accuracy-versus-compute curves** — Use separate panels for CPU core-seconds
   and GPU device-seconds per task. Show remote token usage separately as a proxy.
   Provider compute may be unknown. Label local-only plots and omit unsupported
   total-compute comparisons. Never equate tokens, wall time and device compute.
2. **Accuracy-versus-cost curves** — Plot accuracy against mean inference cost
   per task under a common stated pricing model. Show API-only spending separately.
   If comparable costs are unavailable, mark missing points and explain the gap.

Compare strategies at shared caps and over overlapping ranges of actual usage.
Report trade-offs without extrapolating beyond measured points. Use ablations
to isolate perception, ranking, LLM assistance and routing. Analyze development
and validation failures by stage. Reserve public held-out results for reporting
under the frozen protocol, never for tuning.

## Application and deployment

The [local Observatory prototype](OBSERVATORY_ROADMAP.md) starts with a
Next.js shell and a loopback FastAPI service in separate directories.
FastAPI imports the installed symbolic engine. Next.js forwards the
versioned health, OpenAPI, and task paths to FastAPI. The Dataset Explorer
uses the official ARC-AGI-1 palette and consumes paginated metadata and
individual tasks.

The task API lazily verifies the pinned manifest and checkout with the
existing loader and retains only development `SolverTask` views. It
resolves task IDs from that snapshot and serializes explicit demonstration
and test-input fields. Raw dataset files and evaluator records stay outside
the API surface.

The Inspector uses the same catalog for each scene, descriptor, relationship,
correspondence, and export request. Layout overlays use Python-generated
mask cells and geometry. Scene and analysis query keys carry the task, entry,
side, and relevant segmentation settings. Changing the scene clears object
selection and cancels superseded requests. The backend bounds its per-app
LRUs to 32 scenes, 12 incident relationship sets, and 8 grouped correspondence
results. Scene loading performs segmentation only. The web correspondence
path defers anchor relationships and caps raster comparisons. Existing
desktop callers retain the default anchor analysis. The
[Inspector measurements](OBSERVATORY_LOCAL_DEV.md#dense-scene-measurements)
record the dense development case.

Future Observatory milestones can replay sanitized events, render grid
changes and show resource use alongside candidate decisions. Introduce
React Flow, charting, containers and CI when required by tested features.
Deployment needs approval.

## Provisional decision log

All entries are proposals. Record acceptance, evidence and superseding decisions
as milestones progress.

| ID | Proposed choice | Alternative and reason to revisit |
| --- | --- | --- |
| ADR-001 | Modular Python package for local testing | Split services if isolation or scaling needs justify operational overhead. |
| ADR-002 | NumPy grids for direct array operations | Add tensor views when batching benefits are measured. |
| ADR-003 | Independent evaluator to isolate labels | In-process separation is simpler but requires explicit boundary tests. Consider process isolation for untrusted components. |
| ADR-004 | Deterministic baselines for attribution | Starting with a hybrid would obscure individual contributions. |
| ADR-005 | Bounded search for predictable limits | Compare beam pruning with enumeration when growth becomes measurable. |
| ADR-006 | Neural ranking to preserve program verification | Consider direct prediction as a distinct experiment if resources allow. |
| ADR-007 | Defer web infrastructure until traces stabilize | Prototype a viewer earlier only if a concrete debugging need arises. |
| ADR-008 | Versioned experiment configurations for replay | Add a tracking service if local records become hard to query. |

## Open questions

- Which segmentation assumptions cause correct programs to disappear from search?
- When does a ranker save more execution time than it consumes?
- Can a router identify tasks that benefit from an LLM call before paying for it?
- How well do calibration and stopping policies transfer to new task families?

## Research reading list

- [On the Measure of Intelligence](https://arxiv.org/abs/1911.01547) for problem framing.
- [ARC Prize 2024 Technical Report](https://arxiv.org/abs/2412.04604) for experimental context.
- [The Surprising Effectiveness of Test-Time Training](https://arxiv.org/abs/2411.07279) for an alternative adaptation strategy.
- [ARC DSL](https://github.com/michaelhodel/arc-dsl) for language design comparisons.
- [ARC-AGI-1](https://github.com/fchollet/ARC-AGI) and [ARC-AGI-2](https://github.com/arcprize/ARC-AGI-2) for dataset provenance and future study.
