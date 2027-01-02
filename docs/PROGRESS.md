# AXIOM development progress

**Last inspection** - 2027-01-03, local time in India

**Last verified research milestone** - [3.7, Symbolic Solver Benchmarking and Failure Analysis](#milestone-37--symbolic-solver-benchmarking-and-failure-analysis--2027-01-01)

**Status** — Phases 1–3 are complete. Their benchmark results are preserved.
Milestone 3.7 closed Phase 3 on 2027-01-01.
The separate Observatory prototype completed F.3 on 2027-01-03.

## Verified starting point

| Item | Evidence |
| --- | --- |
| AXIOM repository | [ryuupuff/AXIOM](https://github.com/ryuupuff/AXIOM), branch `main`, initial commit `6330b875df6b31011a126a85bbafc8bfdab56587` |
| Git state before documentation | Clean. Local `origin/main` matched HEAD. Live GitHub state was not checked. Only `README.md` and `.gitignore` were tracked. |
| Environment | Windows, local `.venv`, Python 3.11.9. Imports succeeded for NumPy 2.4.6, OpenCV 5.1.0, Matplotlib 3.11.2, SciPy 1.17.1, pytest 9.2.0 and Pydantic 2.14.4. |
| Exclusions | Git ignores the virtual environment and dataset. Rules also cover common secrets, checkpoints and experiment artifacts. |
| Dataset | Independent [ARC-AGI-1 clone](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34) in `datasets/ARC-AGI`, clean at `399030444e0ab0cc8b4e199870fb20b863846f34`. |
| Inventory | 400 training and 400 public held-out evaluation JSON files counted. Task schemas remain unvalidated. Evaluation task contents were not inspected. |

The README's Phase 1 status includes initial environment setup. This log tracks
implementation milestones separately. The reported RTX 4050 laptop GPU with
6 GB VRAM and 16 GB system RAM has not been benchmarked.

## Milestone 0 record

**Objective** — Preserve engineering expectations and define a testable research
plan before introducing code.

- [x] Inspect the workspace, dependency imports and dataset provenance.
- [x] Obtain approval for the four-document scope.
- [x] Write [engineering instructions](../AGENTS.md), the [roadmap](../ROADMAP.md),
      the [provisional architecture](ARCHITECTURE.md) and this progress log.
- [x] Verify cross-document consistency, local links, Git diff and working tree.
- [x] Obtain owner review and milestone closure.

**Verification** — All 14 local links and their heading targets resolved. The
recorded dataset revision matched the clone. The working tree contained only
the four new untracked files with no staged changes. To repeat the inspection
before staging, use `git status --short --untracked-files=all` and run
`git diff --no-index -- /dev/null AGENTS.md` for each new path in turn.
Exit code 1 is expected when this comparison shows additions.

**Scope** — No changes to the README, ignore rules, dependencies or dataset.
The future `docs/LEARNING.md` is planned only. Committing and pushing each require
explicit approval.

**Learning focus** — Explain why matching demonstrations cannot establish test
correctness, why public held-out tasks differ from genuinely unseen external
evaluation, and why a budget cap differs from measured consumption.

## Milestone 1.1 record — 2026-12-29

**Objective** — Make AXIOM importable outside the repository and reproduce the
development dependencies in a fresh Python 3.11.9 virtual environment on Windows.

- Added [package metadata](../pyproject.toml) and a minimal
  [package initializer](../src/axiom/__init__.py). The `src` layout keeps the
  project root off the package discovery path. Setuptools installs the
  `axiom-arc` distribution, which exposes the `axiom` import.
- Added a [smoke test](../tests/test_smoke.py) and a
  [development snapshot](../requirements-dev.txt). Only pytest is a direct
  development requirement. There are no runtime dependencies yet.
- Updated the [Windows setup guide](../README.md#windows-development-setup)
  and this log. Kept the existing scientific packages at their original versions.

**Verification** — Resolved `.[dev]` in a fresh virtual environment and captured
`pip freeze --exclude-editable`. Installed the snapshot and editable project in
both the existing environment and a second fresh virtual environment.

| Check | Existing `.venv` | Fresh verification environment |
| --- | --- | --- |
| Python / pip | 3.11.9 / 26.3.1 | 3.11.9 / 24.0 |
| Pinned development dependencies | All six already satisfied | All six matched the snapshot exactly |
| `python -m pip check` | No broken requirements | No broken requirements |
| `python -m pytest --collect-only -q` | 1 collected | 1 collected |
| `python -m pytest -q` | 1 passed | 1 passed |
| Isolated import from the Windows temporary directory | Source initializer, version 0.1.0 | Source initializer, version 0.1.0 |

To repeat the checks, follow the [verification commands](../README.md#verify-the-installation).
In a clean environment, compare `python -m pip freeze --exclude-editable` with
`requirements-dev.txt`. Both environments used the same checkout on one Windows
machine. Other operating systems, Python versions, isolated build dependencies
and artifact hashes are outside this reproducibility check.

**Learning focus** — Editable installation makes source changes visible to new
Python processes. Importing from outside the repository tests whether the
installation works independently of the shell's working directory. Resolving
dependencies separately keeps unrelated local packages out of the snapshot.

## Milestone 1.2 record — 2026-12-29

- Added [training ingestion](../src/axiom/data/) and declared NumPy as a runtime
  dependency. Grids are validated before conversion to read-only `uint8` arrays
  so booleans, invalid colors, empty rows and ragged grids cannot slip through.
- The first load revealed optional `name` metadata in two training files.
  The loader accepts a string name and discards it. Only demonstration pairs and
  ordered test inputs reach `SolverTask`. Changing synthetic answers and metadata
  left the serialized solver view unchanged.
- Ran `python -m pytest -q` and `python -m pip check` in the existing and fresh
  Python 3.11.9 environments. Both passed all 45 tests with no broken requirements.
  The clean environment reproduced all seven pins, including NumPy 2.4.6.
- Verified [training data](../README.md#verify-arc-agi-1-training-data) at revision
  `399030444e0ab0cc8b4e199870fb20b863846f34`. All 400 files loaded, with
  1,302 demonstrations and 416 test inputs across the tasks. Fourteen tasks had
  multiple test inputs. Repeated loads produced identical ID order and solver
  grids. The official evaluation dataset was not accessed during this milestone.

Answer isolation covers the solver data interface. Filesystem access controls
for untrusted code are outside this milestone.

## Milestone 1.3 record — 2026-12-29

- Added [grid and task plots](../src/axiom/visualization.py) with the ten
  ARC-AGI-1 colors, square cells, row × column labels and a shared scale per
  demonstration. The task plot accepts only a solver view. Each test input
  has a question mark in the output column with no answer dimensions.
- Added [rendering tests](../tests/test_visualization.py), declared Matplotlib
  and updated the [Windows example](../README.md#visualize-a-training-task).
  All 53 tests passed with `python -m pytest -q -W error` in the existing and
  fresh Python 3.11.9 environments. Both passed `python -m pip check`.
  The clean install reproduced all 16 pins, including Matplotlib 3.11.2.
- Rendered all 400 training tasks at the Milestone 1.2 revision with the Agg
  backend. Checked all 3,020 visible grids against their arrays for content,
  orientation and square cells. Verified a placeholder for each of 416 test
  inputs. Inspected `007bbfb7`, `bbc9ae5d` and `27a28665` visually. No official
  evaluation tasks were accessed.

To repeat the batch render, loop over `load_training_tasks(...).items()` in the
README example, call `plot_task(task, task_id=task_id)`, draw each figure with
`fig.canvas.draw()` and close it with `plt.close(fig)`. The checks cover rendered
figures on Windows. Interactive window behavior was not tested.

## Milestone 1.3 extension — ARC Dataset Explorer — 2026-12-30

- Added [the explorer](../src/axiom/explorer.py) with Previous, Next and
  task-ID lookup. The static and interactive views share the solver-only
  task pairs, grid renderer and dimension labels. No new dependencies.
- Ran `python -m pytest -q -W error` with 57 passing tests, including
  [four explorer tests](../tests/test_explorer.py). `python -m pip check` passed.
- Exercised Next across all 400 training tasks in one headless window.
  Verified ID order, counts, all 3,020 visible grids, 416 answer placeholders
  and wraparound. The official evaluation set was not accessed.
- Checked module startup, button events and selection of `27a28665` on a
  hidden Windows TkAgg canvas. The [launch command](../README.md#browse-the-training-set)
  opens the interactive window for manual use.

## Milestone 1.4 — Dataset partitioning — 2026-12-30

- Created the [fixed manifest](../configs/splits/arc_agi_1.json) from the 400
  training IDs at ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34`.
  Used Python 3.11.9, seed 42 and the [80/20 procedure](ARCHITECTURE.md#data-and-evaluation-boundaries).
  Manifest SHA-256 after newline normalization is
  `b24753c74033f921861b66a85e689d8a716b5cb4c9b760ccd2462c72bf3b0f3d`.
- Added [split loading](../src/axiom/data/splits.py) and reused the training
  parser. Repeated loads matched the saved IDs and order. Only the selected
  partition was parsed. The original dataset and manifest were unchanged.
- [Automated checks](../tests/test_splits.py) cover reproduction, isolation,
  missing and modified manifests, checkout drift and incomplete inventories.
  All 66 tests passed with `python -m pytest -q -W error`. `python -m pip check`
  passed. Repeat the [real dataset check](../README.md#load-an-experiment-split)
  to verify 400 unique training tasks, zero overlap and zero omissions.

| Partition | Tasks | Demonstrations | Test inputs |
| --- | ---: | ---: | ---: |
| Development | 320 | 1,034 | 331 |
| Internal validation | 80 | 268 | 85 |

Both partitions were previously browsable. Validation is for internal comparisons.
No official evaluation files were accessed.

## Milestone 1.5 — Evaluation framework — 2026-12-30

- Added the [solver interface and evaluator](../src/axiom/evaluation/).
  The evaluator reuses the verified split paths and keeps expected grids
  separate from solver inputs. It accepts one ranked submission per task
  without returning correctness feedback to the solver.
- [Metric tests](../tests/test_metrics.py) and [evaluator tests](../tests/test_evaluator.py)
  cover exact shape and cell matches, multiple inputs, pass@1 through pass@3,
  attempt limits, answer isolation, invalid grids, abstentions and exceptions.
  A slow worker exceeded a 0.5-second deadline and the following task succeeded.
- The full suite passed all 104 tests with `python -m pytest -q -W error`.
  The Windows timeout test required permission to use multiprocessing pipes.
  `python -m pip check` found no broken requirements. No dependencies were added.
- Ran an abstention check with k=1 on both
  Milestone 1.4 partitions. The evaluator retained all 320 development tasks
  (331 inputs) and 80 validation tasks (85 inputs). This verified accounting
  only. No official evaluation files were accessed.

Latency measures the solver call in milliseconds. Optional timeouts require a
spawn-compatible solver. Worker startup, dataset loading and scoring are excluded.
The interface assumes trusted local code and provides no filesystem sandbox.

## Milestone 1.6 — Deterministic baselines — 2026-12-30

The [fixed protocol and full results](BASELINES.md) cover 36 configurations.
The [solver](../src/axiom/baselines.py) accepts a rule only if it fits all
demonstrations. It skips colour mapping for an input with any unmapped colour
and limits distinct predictions independently for each input.

| Combined solver | First-try grids | Tasks solved at each of k = 1, 2, 3 | Abstained | Median at k = 1 |
| --- | --- | --- | --- | --- |
| Development | 8/331 (2.42%) | 8/320 (2.50%) | 312/320 (97.50%) | 35.40 µs |
| Internal validation | 3/85 (3.53%) | 3/80 (3.75%) | 77/80 (96.25%) | 35.60 µs |

- All 129 tests passed with `python -m pytest -q -W error`, including 25
  [baseline tests](../tests/test_baselines.py). Dependency checks passed.
- Repeated prediction checks for 400 tasks × 6 solvers × 3 budgets matched
  exactly. Every shorter candidate list matched the corresponding prefix at
  k = 3. No real input received a second distinct candidate.
- The [benchmark command](../README.md#run-the-deterministic-baselines) used
  the unchanged Milestone 1.4 manifest. There were no execution failures,
  validation-driven rule changes or accesses to official evaluation tasks.

## Milestone 1.7 — Benchmark reporting — 2026-12-30

- Added [schema 1 JSON and Markdown reports](../src/axiom/evaluation/reporting.py)
  and [comparisons](../src/axiom/evaluation/comparison.py). The evaluator counts
  valid candidates separately from correct matches. Reports reuse the verified
  split metadata and include Git status, configuration and resource totals.
- Verified the [reference](../benchmarks/references/milestone_1_6.json) against
  all 36 [original rows](BASELINES.md), including every printed latency.
  Unrecorded run metadata remains unknown. The reference has less detailed CPU
  and OS information, so latency differences are descriptive only.
- Ran the [report commands](../README.md#save-and-compare-benchmark-reports)
  and compared a third run against the second. All three shared one experiment
  ID and had distinct run IDs. Both comparisons showed zero percentage point
  changes across all 36 configurations. No official evaluation files were used.
- All 154 tests passed with `python -m pytest -q -W error`. Dependency checks
  passed. The [reporting](../tests/test_reporting.py) and
  [comparison](../tests/test_comparison.py) tests cover missing measurements,
  incompatible budgets, timing warnings, answer isolation and overwrite protection.

Combined solver at k = 1 from the comparison with Milestone 1.6, run
`20261229T190753Z-ea8613f5414c` on a dirty checkout during implementation.
CPU time covers the evaluation process, including loading and scoring.

| Split | Solved and covered | Abstained | Failures | Valid candidates | Median solver call | Evaluation CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 8/320 (2.50%) | 312/320 (97.50%) | 0 | 8 | 34.85 µs | 109.375 ms |
| Internal validation | 3/80 (3.75%) | 77/80 (96.25%) | 0 | 3 | 35.35 µs | 46.875 ms |

## Milestone 2.1 — Background detection and connected component extraction — 2026-12-30

- Added [grid-only perception](../src/axiom/perception/) with separate border
  and whole-grid background hypotheses, both connectivity options and
  same-colour or mixed-colour components. Reconstruction uses the selected
  background, object masks and original object pixels. See the
  [API example](ARCHITECTURE.md#perception-and-representation).
- Verified 2,399 solver-visible grids from the 320 pinned development tasks.
  For each grid, checked both connectivity options and grouping modes with
  every proposed background and with all cells included. Across 21,116
  interpretations, checked exact reconstruction, disjoint masks, pixel values
  and identical repeated extraction. This checks representation fidelity.
  Official evaluation files stayed untouched.
- All 180 tests passed with `python -m pytest -q -W error`, including 26
  [perception tests](../tests/test_perception.py). Editable installation and
  `python -m pip check` passed with Python 3.11.9, NumPy 2.4.6 and
  `opencv-python==5.1.0.95`. The Phase 1 benchmark artifacts were unchanged.

Repeat the development check with `load_split(Path("datasets/ARC-AGI"), "development")`.
For each demonstration input and output and each test input, pass the union of
border and whole-grid candidates plus `None` as backgrounds. For each
background, run both grouping modes at 4- and 8-connectivity and compare
`scene.reconstruct()` cell for cell with the source. Check repeated scenes
for the same object order, masks and pixel values.

## Milestone 2.2 — Object property extraction — 2026-12-30

- Added [descriptor definitions and coordinate conventions](ARCHITECTURE.md#object-descriptors).
  Centroids reuse OpenCV output. Dimensions and ratios reuse bounding boxes
  and areas. Colour lists and dominant colours come from one histogram per object.
- All 184 tests passed with `python -m pytest -q -W error`. The perception tests
  cover single cells, thin objects, holes, empty scenes, colour ties,
  reconstruction and answer isolation. `python -m pip check` passed.
- Verified 169,295 components across 21,116 interpretations of all 2,399
  solver-visible grids on the pinned development split. Used both connectivity
  and grouping modes with every background alternative, including `None`.
  Checked masks, independent colour counts, geometry, exact reconstruction and
  deterministic repeats. The largest centroid difference against cell-coordinate
  averages was 3.55 × 10⁻¹⁵ cells. Official evaluation files stayed untouched.

### Extraction latency reference

Run from the repository root to emit a JSON report with the split revision,
manifest digest, code identity, hardware, software and samples per configuration.

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_perception.py
```

Each configuration used 5,279 grid and background cases, counting each
solver-visible grid occurrence separately, with one warm-up pass and three
timed passes. The benchmark measures `extract_scene` wall time, including
input validation, background hypotheses and stored descriptors. Case preparation,
loading, post-extraction verification and access to derived properties are
outside the timed interval.

| Connectivity | Grouping | Samples | Median (µs) | P95 (µs) |
| --- | --- | ---: | ---: | ---: |
| 4 | `same_colour` | 15,837 | 94.00 | 688.80 |
| 4 | `foreground` | 15,837 | 34.10 | 130.42 |
| 8 | `same_colour` | 15,837 | 81.10 | 372.90 |
| 8 | `foreground` | 15,837 | 33.70 | 98.42 |

Measured on AMD Ryzen 7 7840HS, Windows AMD64 (10.0.26300), Python 3.11.9,
NumPy 2.4.6 and OpenCV 5.1.0 with one OpenCV thread.
The working tree was dirty at `3d1180f5b94572eaf0861722092a35920bb26494`.
The source digest was
`a9d2dfc05218d51a6058b4f07237c4e520d5c93cb03f0c8a397cb33e4c44c2b1`.
Use the same workload, timing scope and environment for future comparisons.

## Milestone 2.3 — Shape recognition, symmetry and shape matching — 2026-12-30

- Added [exact shape helpers](../src/axiom/perception/shapes.py) over component
  masks and pixels. They cover simple shape classes, grid symmetries and
  reusable mask-only or colour-aware keys for exact, rotated or reflected
  matching. See the [definitions](ARCHITECTURE.md#shape-analysis).
- All 218 tests passed with `python -m pytest -q -W error`, including 34 new
  [shape tests](../tests/test_shapes.py). These cover translation, chirality,
  holes, black pixels, colour arrangement and answer isolation.
- All 21,116 interpretations of the 2,399 pinned development grids reconstructed
  exactly and repeated deterministically, yielding 169,295 component
  occurrences. Checked the 11,655 distinct normalized colour patterns in both
  colour modes against direct NumPy rotations, flips and equality checks.
  Official evaluation files stayed untouched.

### Shape analysis latency

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_perception.py --shapes
```

The run used the Milestone 2.2 protocol with one warm-up pass, three timed
passes and 15,837 samples per configuration for each stage. Shape analysis
operates on an extracted scene and measures classification, symmetry and full
rotation/reflection signatures for each component. Symmetry and signatures
run in both colour modes. All timing values below are wall-clock microseconds
per scene.

| Connectivity | Grouping | Extraction median | Extraction P95 | Shape median | Shape P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | `same_colour` | 64.00 | 440.74 | 192.20 | 2085.64 |
| 4 | `foreground` | 24.60 | 90.50 | 44.80 | 400.66 |
| 8 | `same_colour` | 57.70 | 251.90 | 157.50 | 1152.10 |
| 8 | `foreground` | 24.10 | 65.00 | 43.90 | 237.04 |

Measured on AMD Ryzen 7 7840HS, Windows AMD64 (10.0.26300), Python 3.11.9,
NumPy 2.4.6 and OpenCV 5.1.0 with one OpenCV thread. The working tree was
dirty at `fba5f9f2a06904e35986dd4d7ee9ae02a71b7f8a`. The source digest was
`597ef8d1d750250e10f95930e34e462b416ca7f7f846e77e81c45903217217de`.

## Milestone 2.4 — Spatial relationships — 2026-12-31

- Added [pairwise relationships](../src/axiom/perception/relationships.py)
  for contact, distance, position, alignment, bounding-box containment and
  mask enclosure. Pairs stream in scene index order. See the
  [relationship definitions](ARCHITECTURE.md#spatial-relationships).
- All 242 tests passed with `python -m pytest -q -W error`, including 24 new
  [relationship tests](../tests/test_relationships.py). `python -m pip check`
  passed with the existing dependencies.
- Verified all 21,116 interpretations of the 2,399 pinned development grids
  across both connectivities, both grouping modes and every background
  alternative. Each scene reconstructed exactly. All 8,209,779 pairs had the
  expected indices and repeated deterministically. Direct cell and flood-fill
  checks agreed for 118,926 pairs, including the first, middle and last pair
  of each applicable scene and every reported box containment. The official
  evaluation dataset stayed untouched.

### Relationship analysis latency

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_perception.py --relationships
```

The run used the same 5,279 grid and background cases per configuration as
Milestone 2.2. One warm-up pass and three timed passes yielded 15,837 scene
samples per configuration for each stage. Relationship timing consumes every
pair from a pre-extracted scene and includes empty and single-object scenes.
Pairs per pass describe each configuration's workload. Times are wall-clock
microseconds per scene.

| Connectivity | Grouping | Pairs per pass | Extraction median | Extraction P95 | Relationships median | Relationships P95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | `same_colour` | 6,101,059 | 77.60 | 518.00 | 214.90 | 5975.98 |
| 4 | `foreground` | 334,036 | 33.20 | 124.50 | 1.00 | 483.88 |
| 8 | `same_colour` | 1,726,939 | 71.70 | 359.16 | 175.90 | 2365.82 |
| 8 | `foreground` | 47,745 | 25.60 | 75.42 | 0.90 | 270.12 |

Measured on AMD Ryzen 7 7840HS, Windows AMD64 (10.0.26300), Python 3.11.9,
NumPy 2.4.6 and OpenCV 5.1.0 with one OpenCV thread. The working tree was
dirty at `785be355ec1de4ffb3fc2551e66d07179158d66a`. The source digest was
`f76d3b716f7e4bf3c3add664dc48e14c085d33169784ca968582c5613cb91bbf`.

## Milestone 2.5 — Object correspondence and change detection — 2026-12-31

- Added [demonstration correspondence](../src/axiom/perception/correspondence.py)
  with pooled verified matches, separate change hypotheses and spatial context
  from mutually unique anchors. See the [coordinate and replay conventions](ARCHITECTURE.md#demonstration-object-correspondence).
- All 261 tests passed with `python -m pytest -q -W error`. New tests cover
  unequal canvas sizes, transformation composition, repeated objects, colour
  conflicts, change hypotheses and answer isolation. `python -m pip check` passed.
- Verified all 1,034 demonstrations in the pinned development split, including
  405 with different input and output dimensions, under four segmentation
  configurations. Results repeated exactly. All 92,864
  shared orientation replays reproduced the target masks and colours. A
  direct orientation and colour-map check agreed for 1,225 potential object
  pairs across 130 representative scene pairs. The official evaluation
  dataset stayed untouched.

### Correspondence latency and ambiguity

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_correspondence.py --verify
```

Each grid uses its unique most frequent border colour as background. A tie
includes all cells. One warm-up pass and three timed passes yielded 3,102
samples per configuration. Extraction times both scenes, and correspondence
times the candidate graph and anchor context. Background selection, counts
and replay verification run outside the timed intervals.

Counts are per pass. Candidate pairs include verified pairs, rigid colour
conflicts and possible shape changes. Counterpart ambiguity counts demos
with an object having multiple candidate partners. Orientation ambiguity
counts demos with a verified pair having multiple transforms. Either
condition contributes to the final ambiguity count. Latencies are median
and P95 wall-clock microseconds per demonstration.

| Connectivity | Grouping | Candidate pairs | Verified pairs | Multiple counterparts | Multiple orientations | Either | Extraction median / P95 (µs) | Correspondence median / P95 (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `same_colour` | 1,141,996 | 1,141,866 | 616 | 749 | 753 | 154.20 / 735.31 | 377.40 / 3161.31 |
| 4 | `foreground` | 190,921 | 190,536 | 323 | 391 | 406 | 88.20 / 297.29 | 111.80 / 1187.84 |
| 8 | `same_colour` | 217,245 | 217,070 | 489 | 654 | 658 | 140.65 / 490.75 | 317.45 / 2242.89 |
| 8 | `foreground` | 5,619 | 5,230 | 187 | 256 | 269 | 73.50 / 199.56 | 75.35 / 791.16 |

Measured on AMD Ryzen 7 7840HS, Windows AMD64 (10.0.26300), Python 3.11.9,
NumPy 2.4.6 and OpenCV 5.1.0 with one OpenCV thread. The working tree was
dirty at `4e8b088f8642ed4f52c95879924b41edb68f63a0`. The source digest was
`60e9b7d24296bd77a13cbbfc5d7c1576ef9620afa21224dca2c0ee4cee89b923`.

## Milestone 2.6 — Scene representation and perception visualization — 2026-12-31

- Added a [GUI-independent scene serializer](../src/axiom/perception/serialization.py)
  and a [Perception Inspector](../README.md#inspect-perception) mode for the
  existing Matplotlib explorer. Object selection drives relationship and
  correspondence overlays. Exports include the active grid and any enabled
  applicable analyses. Verified and heuristic links have distinct labels
  and line styles.
- All 269 tests passed with `python -m pytest -q -W error`. Tests cover
  reconstructing exported scenes, selection coordinates, cache invalidation,
  matching, reset and JSON export. Test inputs remain isolated from expected
  outputs. The official evaluation dataset stayed untouched.
- Exercised a live TkAgg window with native Tk events and visually reviewed
  the renders at full and reduced sizes. Checked task and entry navigation,
  selection across unequal grid dimensions, overlays, ambiguous match
  browsing, reset and JSON export from the second test input.

### Inspector performance

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_inspector.py
```

Measured the first demonstration of the first 24 sorted development tasks
at the default segmentation and 1320 × 800 pixels. The first display
rebuilds the focused view in an existing window. Display and redraw include
synchronous Agg rendering. The two analysis timings exclude rendering.

| Operation | Samples | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| First focused display | 24 | 77.35 | 98.89 |
| Cached redraw | 24 | 62.09 | 73.03 |
| Selected-object relationships | 24 | 0.23 | 0.42 |
| Demonstration correspondence | 24 | 0.49 | 2.18 |

Measured on AMD Ryzen 7 7840HS, Windows AMD64 (10.0.26300), Python 3.11.9,
NumPy 2.4.6 and Matplotlib 3.11.2. The working tree was dirty at
`ce33f1015b86d6782a9b92628ff6e0ce5cc19c40`. The source digest was
`cdc09956c37567842ff57c19697b58a1625601cf7fed77842563c35c604784ee`.

## Milestone 2.7 — Perception testing and benchmarking — 2026-12-31

- Added the [Phase 2 benchmark runner](../scripts/benchmark_phase2.py) with
  eight pinned development configurations, a warm-up pass, three timing
  passes, separate correctness checks and synthetic scaling and memory runs.
  The existing perception components and milestone benchmarks are unchanged.
- All 270 tests passed. The benchmark checked 19,192 scene interpretations,
  7,202,837 relationship records and 194,512 shared transform replays with
  zero failures. Only development tasks and synthetic workloads were used.
- Published the [Phase 2 report](PHASE2_BENCHMARK.md) with end-to-end and
  stage latency, candidate and ambiguity counts, worst cases and Phase 3
  recommendations. Run `python scripts/benchmark_phase2.py` from the project
  root to reproduce the report and versioned JSON. The measured run ID was
  `20261230T211141Z-f8ea8c6673a3`.

## Phase 2 closeout

Completed Milestones 2.1–2.7. The [Phase 2 benchmark](PHASE2_BENCHMARK.md)
records the development correctness gates, observed costs, and the limits
of the measurements. The Inspector and scene export are available for
debugging perception.

## Milestone 3.1 — DSL Foundations — 2027-01-01

- Added [immutable grid programs and an interpreter](../src/axiom/dsl/) using
  the [schema 1 contract](ARCHITECTURE.md#dsl-search-and-verification). Six
  registered operations compose in a fixed order. Limits are 64 steps and
  16 KiB of UTF-8 JSON. Grid validation precedes conversion, including for
  intermediate results. Execution takes a single grid and makes no
  perception calls.
- All 329 tests passed on Windows with Python 3.11.9, including 59
  [DSL checks](../tests/test_dsl.py) for exact outputs and composition,
  repeatable serialization and failures, limits, input immutability and
  answer isolation. `python -m pip check` passed. The evaluator timeout
  test used Windows named-pipe access.
- Verification used synthetic fixtures. The evaluator, split manifest and
  tracked Phase 1 and Phase 2 benchmarks match `fa022db`. Both original
  Phase 2 run files match the SHA-256 digests in the benchmark report.
  This milestone measured correctness. Symbolic solve rates and resource
  usage will be measured after search is implemented.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m pip check
```

## Milestone 3.2 — Object Selectors and Object-Level Transformations — 2027-01-01

- Extended schema 1 with typed scene and selection stages, explicit Phase 2
  segmentation, four selector criteria, and six masked edits. Existing grid
  program bytes are preserved. The interpreter validates scenes and selections,
  applies edits on a private canvas, and reports empty selections, ties,
  collisions, and canvas overflow according to the [DSL contract](ARCHITECTURE.md#object-selectors-and-transformations).
- All 388 tests passed on Windows with Python 3.11.9, including 59 new
  [synthetic tests](../tests/test_dsl_objects.py). The tests cover canonical
  serialization, answer isolation, input immutability and invalid intermediate
  states. They verify zero shape classifications without a shape predicate,
  and zero relationship and correspondence calls with or without one.
  `python -m pip check` passed. The evaluator timeout test used Windows
  named-pipe access.
- The evaluator, split manifest, and tracked Phase 1 and Phase 2 benchmarks
  match `d6c57f1`. Both original Phase 2 artifacts match their recorded
  SHA-256 digests. The new timing run uses synthetic grids independently of
  the ARC data splits.

### Object execution latency

The [runner](../scripts/benchmark_dsl_objects.py) timed `execute` on two 30 × 30
grids with 6 and 225 objects. Each pipeline used 20 warm-up calls and 100
timed calls per grid. The timings include intermediate validation and any
requested perception. Fixture setup, parsing, and output checks are outside
the timed interval. Both selector pipelines end in removal so they return a
grid. The shape-selector case classifies the single cells that pass its colour
filter. The translation pipeline moves every object one column right.

| Pipeline | 6 objects, median / P95 (µs) | 225 objects, median / P95 (µs) |
| --- | ---: | ---: |
| Grid-only rotation | 12.50 / 21.41 | 21.40 / 32.74 |
| Colour selector and removal | 265.65 / 513.77 | 4,850.35 / 7,038.31 |
| Colour and shape selector and removal | 254.00 / 411.05 | 5,620.85 / 8,438.60 |
| Object translation | 304.40 / 501.13 | 5,802.50 / 8,470.53 |

Run `20270101T095836Z-d50f97bd7599` used an AMD Ryzen 7 7840HS, Windows AMD64
10.0.26300, Python 3.11.9, NumPy 2.4.6, and one OpenCV 5.1.0 thread. It ran
from a dirty checkout of `d6c57f1`. The source digest was
`70af2f04304ef4581a4a795503f306fcdc687df725fdb580f7683351073a12e9`.
The versioned JSON is under `runs/dsl_objects/`. These measurements describe
synthetic execution latency. Solver accuracy and search costs remain to be
measured in later milestones.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B scripts\benchmark_dsl_objects.py
```

## Milestone 3.3 — Program Composition, Execution and Verification — 2027-01-01

- Extended the existing [interpreter](../src/axiom/dsl/execution.py) with
  configurable step limits, dispatch counts, and bounded trace capture. Static
  program complexity records steps, canonical JSON bytes, scene extractions,
  and shape selectors. Program schema 1 remains byte-compatible.
- Added [demonstration verification and an evaluator adapter](../src/axiom/dsl/verification.py).
  Verification compares dimensions and every cell, records a result per
  demonstration, and rejects a program unless all match. The adapter receives
  only the solver view. The existing evaluator owns and scores expected test
  grids. Versioned execution traces can be [replayed from JSON](ARCHITECTURE.md#supplied-program-execution-and-verification).
- All 413 tests passed on Windows with Python 3.11.9, including 25 new
  [synthetic checks](../tests/test_dsl_verification.py). They cover mixed
  composition, budget boundaries, mismatch and execution failures,
  replay excluding timings, and answer isolation. `pip check` passed.
  The evaluator timeout test used Windows named-pipe access.
- The evaluator, split manifest, and tracked Phase 1, Phase 2, and 3.2
  benchmarks match `91c7328`. Both original Phase 2 artifacts match their
  recorded SHA-256 digests.

### Supplied program latency

The [runner](../scripts/benchmark_dsl_verification.py) used synthetic fixed
fixtures. Execution runs the first 12 × 10 input. Verification runs all three
demonstrations, adding 20 × 18 and 30 × 28 inputs. Each case used 20 warm-up
runs and 100 timed runs. The grid pipeline has two steps and the mixed
pipeline has five. Timings include validation and trace capture where enabled.
Fixture creation, JSON export, and benchmark output checks are outside the
timed interval.

| Workload | Trace off, median / P95 (µs) | Trace on, median / P95 (µs) |
| --- | ---: | ---: |
| Grid execution | 16.20 / 17.35 | 29.70 / 53.23 |
| Grid verification | 85.30 / 149.78 | 169.55 / 277.51 |
| Mixed execution | 263.55 / 477.30 | 323.15 / 560.23 |
| Mixed verification | 2,165.50 / 3,244.81 | 2,102.30 / 3,310.07 |

Run `20270101T103039Z-7e44bafd7fbf` used an AMD Ryzen 7 7840HS, Windows AMD64
10.0.26300, Python 3.11.9, NumPy 2.4.6, and one OpenCV 5.1.0 thread. It ran
from a dirty checkout of `91c7328`. The source digest was
`29c7bc35db740e36db642aabf5a3865a6e4f30c25ed77773e502c32f035687eb`.
The versioned JSON is under `runs/dsl_verification/`. This single run
measures latency on synthetic fixtures. Solver accuracy, search costs, and
trace JSON export overhead remain unmeasured.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B scripts\benchmark_dsl_verification.py
```

## Milestone 3.4 — Candidate Generation and Parameter Inference — 2027-01-01

- Added [demonstration-only inference](../src/axiom/dsl/candidates.py) for
  single grid operations and single object edits. Hypotheses share the DSL's
  parameter contracts and canonical program format. Evidence can identify
  the demonstration, segmentation, input and output objects, bounds, or
  aligned colour bindings. Distinct programs retain their provenance even
  when they match the same demonstrations.
- Reused [Phase 2 grouped comparisons](../src/axiom/perception/correspondence.py)
  without generating spatial context during inference. Default limits are 64
  candidates, four scene settings, and 4,096 charged checks per task. Some
  settings and demonstrations can exhaust their work share before the task
  reaches its overall limit. The original Phase 2 correspondence entry point
  retains its existing behavior.
- All 443 tests passed on Windows with Python 3.11.9, including 30 new
  [synthetic checks](../tests/test_dsl_candidates.py). They cover supported
  edit and selector families, ambiguous alternatives, conflicting evidence,
  stable provenance, and bounded dense input. `pip check` passed. The
  evaluator timeout test used Windows named-pipe access. The evaluator, split
  manifest, and previous benchmark files match `280d45f`. Both Phase 2 run
  artifacts still match their recorded SHA-256 digests.

### Candidate coverage and latency

The [runner](../scripts/benchmark_dsl_candidates.py) verified all retained
candidates on every demonstration and scored only the first verified program
at `k=1` on each of the 320 development tasks. Both synthetic fixtures with
known programs generated those programs. The dense synthetic fixture stopped
at 4,096 charged checks. The 80-task validation split and the public
evaluation set stayed unopened.

| Measure | Development result |
| --- | ---: |
| Tasks with candidates | 115 / 320 |
| Tasks with at least one exact demonstration match | 15 / 320 |
| Generated / verified programs | 5,582 / 61 |
| Exact task accuracy, `k=1` | 13 / 320 (4.06%) |
| Abstentions / evaluator failures | 307 / 0 |
| Generation median / P95 across all tasks | 5.26 / 37.86 ms |
| Verification median / P95 on the 115 nonempty batches | 31.51 / 95.31 ms |

Candidate, scene-setting, and evidence limits truncated 68, 46, and 55 tasks,
respectively. The counts can overlap. Ordered candidate fingerprints and
verification counts matched across both independent runs. The latest run,
`20270101T105412Z-269774657139`, used a dirty checkout of `280d45f`, source digest
`a5de202544e3c89b13e3a3582c44d16e18e0f6489f095bc6bed009ec294d30fd`, the pinned
ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34`, and the reviewed
manifest with seed 42. It ran on an AMD Ryzen 7 7840HS with Windows AMD64
10.0.26300, NumPy 2.4.6, and one OpenCV 5.1.0 thread. The JSON with the manifest
digest, per-task results, and configuration is under `runs/dsl_candidates/`.
These are development results for the supported single-edit families.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B scripts\benchmark_dsl_candidates.py
```

## Milestone 3.5 — Bounded Program Search and Beam Search — 2027-01-01

- Added [deterministic beam search](../src/axiom/dsl/search.py). It infers edits
  on intermediate demonstration grids and scores candidates by top-left
  grid-union similarity. It permits a lower-scoring intermediate to stay in
  the beam. The existing verifier runs each canonical candidate once and
  supplies the exact verdict and validated intermediate grids. The solver
  submits ranked, distinct prediction tuples from verified programs or
  abstains. Search trace schema 1 records candidate scores, decisions, and
  termination reasons.
- All 466 tests passed on Windows with Python 3.11.9, including 23 new
  [synthetic checks](../tests/test_dsl_search.py). They cover synthesis after
  a score decrease, mixed grid and object composition, exact verification,
  beam and work limits, fake-clock deadlines, deterministic traces, and answer
  isolation. `pip check` passed. The evaluator timeout test used Windows
  named-pipe access. Previous benchmark files and the split manifest match
  `c8fc6dc`, and both original Phase 2 artifacts match their recorded digests.

### Paired development comparison

The [runner](../scripts/benchmark_dsl_search.py) evaluated beam search and the
Phase 1 combined baseline at `k=1` on all 320 pinned development tasks. Search
used width 6, up to three edit blocks, 128 unique program evaluations, and a
one-second cooperative demonstration-search deadline. Each expansion used
up to 24 inferred edits, four scene settings, and 1,024 charged evidence
checks, plus the six geometric extensions. Validation and public evaluation
files stayed unopened.

| Measure | Beam search | Phase 1 combined |
| --- | ---: | ---: |
| Exact task accuracy | 14 / 320 (4.38%) | 8 / 320 (2.50%) |
| Abstentions / evaluator failures | 303 / 0 | 312 / 0 |
| Full solver latency, median / P95 | 90.99 / 394.67 ms | 41.25 / 91.83 µs |

Both solved eight tasks. Beam search solved six additional tasks, and neither
solved the remaining 306. Search latency alone was 90.94 ms median and 394.63 ms
P95. It explored 33,646 programs, with 116 median and 128 P95 per task. The
maximum observed depth was three. Eighteen tasks had a demonstration-verified
program, and three tasks received a multi-edit prediction. Search stopped at
the depth limit for 166 tasks, the evaluation limit for 150, and the deadline
for four. Both runs produced the same accuracy and paired outcomes. Per-task
records excluding timing differed only on the four tasks that reached the
wall-clock deadline.

Run `20270101T111857Z-05cb4a66dca6` used a dirty checkout of `c8fc6dc`, source
digest `55f1f76612802cbbe2f683390a98780788b77d31786188a415022874c9b3f7a4`,
and ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34` with the
reviewed seed-42 manifest. It ran on an AMD Ryzen 7 7840HS with Windows AMD64
10.0.26300, NumPy 2.4.6, and one OpenCV 5.1.0 thread. The versioned JSON under
`runs/dsl_search/` records the exact limits, timings, and per-task outcomes.
These figures describe the current search budget on the development split.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B scripts\benchmark_dsl_search.py
```

## Milestone 3.6 — Perception-Guided Search, Caching and Pruning — 2027-01-01

- Added four independent [search switches](ARCHITECTURE.md#perception-guidance-caching-and-pruning)
  for guidance, caching, sound pruning, and a heuristic state quota. Guidance
  uses colour and area estimates before bounded shape, spatial, and grouped
  correspondence checks. A task-local LRU caches validated operations and
  grid prefixes plus perception results. Exact verification still governs
  acceptance. The switches default to off.
- All 478 tests passed on Windows with Python 3.11.9, including 12 new
  [checks](../tests/test_dsl_search_tuning.py) for cache caps and isolation,
  prefix reuse, bounded guidance, sound rewrites, distinct hypotheses, and
  evaluator isolation. `pip check` passed. The evaluator timeout test used
  Windows named-pipe access. Fixed-work comparisons with the committed 3.5
  search matched decision events, work counters, and verified programs on
  one synthetic fixture and 12 pinned development tasks.
- The evaluator, split manifest, and earlier benchmark files match
  `9e88f30`. Both original Phase 2 artifacts match their recorded digests.

### Paired search ablations

The [runner](../scripts/benchmark_dsl_search_ablation.py) compared all seven
profiles on the same 320 development tasks at `k=1`. Each profile used width
6, depth 3, 128 evaluations, a one-second search deadline, and the same
expansion limits. The combined profile enables guidance, caching, and sound
pruning. Combined plus quota also enables heuristic pruning. All profiles
solved the same 14 tasks (4.38%). Validation and public evaluation files
stayed unopened.

| Profile | Search median / P95 | Evaluations | Physical verifier dispatches | Python-tracked peak median / P95 |
| --- | ---: | ---: | ---: | ---: |
| All off | 82.07 / 333.79 ms | 33,663 | 357,035 | 115 / 498 KiB |
| Guidance | 88.68 / 358.74 ms | 33,654 | 356,692 | 180 / 539 KiB |
| Cache | 73.03 / 286.03 ms | 33,639 | 107,250 | 559 / 4,260 KiB |
| Sound pruning | 78.67 / 318.32 ms | 32,684 | 359,045 | 115 / 526 KiB |
| State quota | 87.57 / 341.22 ms | 33,517 | 364,986 | 165 / 533 KiB |
| Combined | 93.47 / 340.41 ms | 32,385 | 110,457 | 695 / 4,251 KiB |
| Combined plus quota | 91.65 / 300.47 ms | 32,297 | 112,189 | 750 / 4,400 KiB |

Cache hit rates were 62.04%, 64.74%, and 63.17% for cache, combined, and
combined plus quota, respectively. Peak accounted cache use approached 8 MiB
and reached 512 entries. Every task stayed within both limits. Cache alone
recorded 10,777 evictions, 65,529 verifier runs that dispatched operations,
and a median accounted cache peak of 1.10 MiB. All off recorded 105,659
such verifier runs. Sound pruning alone removed 1,579 proposals, and the
quota alone removed 7,242 states. The JSON contains those counters by task.

Python-tracked peaks come from a separate 12-task development sample with
aligned work caps and the deadline disabled. The timing pass used the
deadline and left tracing and allocation profiling off. Cache alone had
the lowest median and P95 in this pass. Guidance alone increased both
latencies, and combined plus quota increased the median while reducing
P95. These are preliminary results from one sequential pass per profile.

Run `20270101T115238Z-aff67102a966` used a dirty checkout of `9e88f30`, source
digest `181f20acfe1eb8d1ee55e528bb6fe2ab4baeddf09ea9d5af764c600c745cfc02`,
ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34`, and the reviewed
seed-42 manifest. It ran on an AMD Ryzen 7 7840HS with Windows AMD64
10.0.26300, NumPy 2.4.6, and one OpenCV 5.1.0 thread. The versioned JSON is
under `runs/dsl_search_ablation/`.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -B scripts\benchmark_dsl_search_ablation.py
```

## Milestone 3.7 — Symbolic Solver Benchmarking and Failure Analysis — 2027-01-01

- The [Phase 3 benchmark](PHASE3_SYMBOLIC_BENCHMARK.md) records the schedule,
  compute curves, paired timing, failure evidence, and reproduction commands.
  The 320-task development sweep selected width 2, depth 3 and 128 evaluations
  per task before internal validation opened.
- Both symbolic modes solved 16/320 development tasks and 4/80 internal
  validation tasks at `k=1` and `k=3`. The Phase 1 combined rules scored
  8/320 and 3/80. Fixed-work cache parity held at every setting. At the
  one-second reference budget, the cached median improved in all four
  pairs by 6.2–11.8%. Caching increased both wall percentiles under a
  depth-1 limit and under a 32-evaluation cap.
- All 490 tests passed on Windows with Python 3.11.9 and named-pipe access.
  `pip check` passed. The artifact audit matched split IDs, counters,
  candidate caps and the freeze record, and replayed 25 recorded
  executions. The Phase 2 artifact digests and earlier benchmark files match
  their prior results. Public evaluation remains reserved.

## Observatory F.1 - Application Foundation - 2027-01-02

- Added the [prototype roadmap](OBSERVATORY_ROADMAP.md) and
  [Windows development guide](OBSERVATORY_LOCAL_DEV.md). The Next.js shell
  shows the installed AXIOM version through the loopback FastAPI v1 health
  endpoint. FastAPI imports the symbolic engine and starts without opening
  ARC task records.
- Verified lockfile installation, the Next.js production build, TypeScript
  checking, and keyboard navigation at 1,440 and 375 pixels wide. A live
  browser request displayed engine `0.1.0`; the same page disconnected
  when FastAPI stopped and recovered after restart and refresh.
- The 492 engine and API tests passed with Windows named-pipe access.
  Phase 2 and Phase 3 benchmark artifact digests matched their recorded
  values.

## Observatory F.2 - Interactive ARC Dataset Explorer - 2027-01-02

- Added versioned task list and detail endpoints and a bookmarkable
  Explorer with ID search, filters, pagination, keyboard navigation,
  and fit and zoom controls. The [local guide](OBSERVATORY_LOCAL_DEV.md)
  records the contracts and controls.
- Automated API tests collected exactly the 320 pinned development IDs
  in manifest order. The tests covered invalid IDs, other-split requests,
  unavailable checkouts, and identical API responses after changing the
  expected test grids in a synthetic fixture.
- Live browser checks at 375, 768, and 1,440 pixels covered loading,
  search and filters, pagination, URL history, rectangular grid geometry,
  zoom, and a bookmarked task with two test inputs. The same page recovered
  via Retry after a backend outage. All ten palette entries match the
  pinned ARC-AGI-1 stylesheet.
- The 497 Python tests, production build, TypeScript check, and `pip check`
  passed. The desktop Explorer and symbolic solver sources were preserved,
  and seven historical benchmark artifacts matched their recorded digests.

## Observatory F.3 - Web-Based Perception Inspector - 2027-01-03

- Added development-only scene, object, relationship, correspondence and
  export routes. The Inspector reuses the ARC grid and Phase 2 engine for
  segmentation, overlays, descriptors, verified transforms and hypotheses.
- Dense task `484b58aa` loaded its two scenes without heavy analysis.
  Inspecting one of its 841 output objects generated 840 incident
  relationships, returned a 24-record page, and reused the result for
  paging. The [API measurements](OBSERVATORY_LOCAL_DEV.md#dense-scene-measurements)
  record 20 first and repeat trials, response sizes and reproduction commands.
- All 503 Python tests, the production build, TypeScript checking and both
  live browser scenarios passed. Browser checks covered 375, 768 and
  1,440 px layouts, overlays at multiple zoom levels, object selection,
  verified and heuristic matches, export, and stale responses after
  settings changes and task navigation.

## Implementation and experimental status

Grid-level perception, demonstration correspondence, desktop inspection and
the grid and object DSL are implemented. Single-edit candidate generation,
bounded beam search, perception-guided ranking, cache and pruning ablations,
trace capture, replay, and demonstration verification are available. Neural
and LLM components, routing and the observatory are planned.

No genuinely unseen external evaluation set has been established. The public
held-out evaluation set remains reserved for a frozen protocol.

Fixed-work symbolic accuracy, latency, solver CPU time, cache allocation and
candidate counts are recorded alongside the Phase 1 baseline. The Phase 3
report includes development accuracy-versus-compute curves and failure
analysis. The [experimental protocol](ARCHITECTURE.md#experimental-protocol)
covers future cross-strategy comparisons, cost measurements and calibration.

## Next milestone

Observatory F.4 and research Phase 4 each require a separate milestone
plan and approval.

## Future entries

For each milestone, record the date, objective, files changed, decisions and
rationale, reproduction commands, checks and outcomes, measured results,
limitations, learning takeaways and next step. Add a commit reference only
after an approved commit exists.
