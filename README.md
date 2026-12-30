# AXIOM

## Adaptive Neuro-Symbolic Reasoning Engine

An experimental AI reasoning system designed to
investigate efficient generalization on ARC-AGI.

## Research Objective

Improve the accuracy-cost trade-off of AI inference
through adaptive neuro-symbolic reasoning.

## Development Status

AXIOM can load, visualize and score ARC-AGI-1 training tasks on fixed
development and validation partitions. Benchmark reports compare deterministic
baselines that use single transformations fitting every demonstration.

## Windows development setup

Run these PowerShell commands from the repository root. The tested interpreter
is 64-bit Python 3.11.9. The automated tests use synthetic examples and require
neither an ARC checkout nor a GPU.

For a new checkout, create a virtual environment once. Skip this step if the
project already has a Python 3.11 environment at `.venv`.

```powershell
py -3.11 -m venv .venv
```

Install the pinned development dependencies and AXIOM in editable mode.
Calling the environment's interpreter directly avoids a separate activation step.

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python --version
& $python -m pip install -r requirements-dev.txt -e ".[dev]"
```

The distribution is named `axiom-arc`. Python imports it as `axiom` from
[`src/axiom`](src/axiom/). Edits to Python source are available in a new
interpreter session. Repeat the install after changing package metadata.

## Verify the installation

In the same PowerShell session, check the environment, collect tests and run them.

```powershell
& $python -m pip check
& $python -m pytest --collect-only -q
& $python -m pytest -q
& $python -I -c "import axiom; from importlib.metadata import version; print(axiom.__file__, version('axiom-arc'))"
```

Expect no broken requirements, all tests passing, and a
path ending in `src\axiom\__init__.py` followed by `0.1.0`. The `-I` check
excludes the working directory and `PYTHONPATH` from import resolution.

## Verify ARC-AGI-1 training data

With the [ARC-AGI-1 checkout](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34)
at `datasets/ARC-AGI`, run this separate check from the AXIOM root. The loader
reads JSON files directly under `data/training` and returns tasks keyed by ID.

```powershell
@'
from pathlib import Path
from axiom.data import load_training_tasks

tasks = load_training_tasks(Path("datasets/ARC-AGI"))
assert len(tasks) == 400 and list(tasks) == sorted(tasks)
print(len(tasks), "training tasks loaded")
print(sum(len(task.test_inputs) for task in tasks.values()), "test inputs")
'@ | & $python -
```

Expect 400 tasks and 416 test inputs. Pass a single `SolverTask` to a solver.
Its `demonstrations` contain input/output pairs. Its `test_inputs` contain
only input grids, in file order. Ingestion validates expected outputs separately
and omits them and optional task names from the returned objects.

Each grid is a read-only, two-dimensional NumPy `uint8` array. Copy it before
editing. Invalid records raise `ValueError` with the filename and field location.

## Load an experiment split

Use `load_split` for experiments. The [ARC-AGI-1 split manifest](configs/splits/arc_agi_1.json)
defines the exact task IDs and order. Use **development** (320 tasks) for training
and exploration and **validation** (80 tasks) for internal comparisons. Keep every
derived example in its parent task's partition. The explorer can display both
partitions, so validation results cannot establish performance on unseen data.

Run this check from the AXIOM root with Git on PATH, the editable installation
and the pinned dataset checkout above.

```powershell
@'
from pathlib import Path
from axiom.data import load_split

root = Path("datasets/ARC-AGI")
dev = load_split(root, "development")
val = load_split(root, "validation")
assert (len(dev), len(val)) == (320, 80)
assert dev.keys().isdisjoint(val)
print(len(dev.keys() | val.keys()), "unique training tasks")
'@ | & .\.venv\Scripts\python.exe -
```

Each call checks the manifest checksum, dataset Git revision, tracked training
changes and complete training inventory before parsing the requested partition.
The loader never writes or regenerates the split. If verification fails, check
the checkout and manifest against the reviewed versions. A new split requires a
separately reviewed manifest and an explicit update to the integrity check.

## Run the deterministic baselines

From the AXIOM root, run the [benchmark](scripts/benchmark_baselines.py) with
the pinned training checkout and editable installation.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_baselines.py
```

The script prints separate development and internal validation results for
identity, rotation, reflection, transpose, colour mapping and their combined
priority order at k = 1, 2 and 3. It does not overwrite the recorded results.
See the [fixed rules and measurements](docs/BASELINES.md) for solved counts,
abstentions, failure counts and latency in microseconds.

The combined solver solved 8/320 development tasks (2.50%) and 3/80 validation
tasks (3.75%) on its first attempt. It abstained on all others. Giving it up
to three attempts produced no additional distinct guesses.

## Save and compare benchmark reports

Run either command from the repository root. Each evaluates the 36 configurations
above. The second also compares them with [Milestone 1.6](benchmarks/references/milestone_1_6.json).

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_baselines.py --report
.\.venv\Scripts\python.exe scripts\benchmark_baselines.py --compare benchmarks\references\milestone_1_6.json
```

To compare with another run, pass its `results.json` to `--compare`. The script
prints the new directory under `runs/<experiment_id>/<run_id>/`. Each directory
contains **results.json** (schema version 1) and **summary.md**. Git ignores
these local artifacts. Existing runs are never overwritten.

- **Identity** uses a SHA-256 digest of the schema, configuration and ordered
  split, solver and k combinations. Configuration records the dataset revision,
  manifest hash, split seed, solver settings, budgets, hardware, execution
  settings, project Git revision, working tree status and a digest of Python
  sources in `src/axiom` and `scripts`. Each run gets a UTC timestamp and random
  suffix. A dirty checkout may require uncommitted files to reproduce.
- **Scores** include counts, totals and rates. Coverage requires a valid
  candidate for every input, even if incorrect. Abstention means declining the
  task or leaving an input empty. An invalid grid can coexist with a valid
  candidate or a partial abstention, so failures can overlap these counts.
  Examples identify the first task per issue or miss. Reports omit grids,
  expected answers and solver exceptions.
- **Resources** include valid submitted candidates and process CPU nanoseconds
  for the full evaluation, including loading and scoring. CPU time excludes
  child processes and can have coarse resolution. Solver latency is separate,
  in microseconds per task (individual result records use milliseconds).
  Additional numeric totals with units in their names can be passed to
  [`summarize`](src/axiom/evaluation/reporting.py) through `resources`.
  Unmeasured costs and peak memory appear as `null` or a dash.
- **Comparisons** subtract reference rates in percentage points and latency in
  microseconds. They require compatible schemas, data, split, totals, k and
  budgets. Rows match by solver name unless a caller explicitly supplies
  `reference_solver` to [`compare`](src/axiom/evaluation/comparison.py).
  Different or incomplete hardware or execution metadata triggers a warning.

The [original tables](docs/BASELINES.md) remain the historical record.
The reference preserves all 36 rows at published precision. Coverage follows
from abstentions and zero failures. Unknown run IDs, Git state and per-task
measurements remain unavailable. The recorded solver blob identifies only
the solver source. Internal validation uses training tasks and gives no
evidence of genuinely unseen performance.

## Evaluate a solver

Use `evaluate_split(root, "development", solver, k=1)` from
[`axiom.evaluation`](src/axiom/evaluation/). Only the evaluator reads labeled
records from the verified partition. It calls `solver(task, k=k)` once per
task with demonstrations and test inputs, then scores the complete submission.
The solver receives no task paths, expected outputs or scoring callbacks.

Return one list or tuple of ranked NumPy integer grids per test input, in input
order. For two inputs and a budget of two, `[[a, b], [c]]` submits two guesses
for the first input and one for the second. Return `None` to abstain on a task
or an empty inner list to abstain on one input.

This example evaluates the combined baseline on the development partition.

```powershell
@'
from pathlib import Path
from axiom.baselines import solve
from axiom.evaluation import evaluate_split

report = evaluate_split(Path("datasets/ARC-AGI"), "development", solve, k=3)
print(sum(r.passed for r in report.results), "of", len(report.results), "solved")
print(f"Pass@{report.k} = {report.pass_at_k:.2%}")
'@ | & .\.venv\Scripts\python.exe -
```

Rates are fractions from 0 to 1. Every task stays in the denominator.

| Report field | Meaning |
| --- | --- |
| `exact_match_accuracy` | Fraction of test inputs whose first prediction matches every cell and dimension. |
| `task_accuracy` | Primary metric. Fraction of tasks with first-try matches on every input. |
| `pass_at_k` | Fraction of tasks where every input has a match within its own first k attempts. Ranks may differ across inputs. |
| `failure_rate` | Fraction of tasks with an invalid submission, solver error or timeout. Ordinary misses and abstentions are excluded from the failure count. |
| `mean_latency_ms`, `median_latency_ms`, `p95_latency_ms` | Wall time of each solver call, including failed calls. Excludes dataset loading, worker startup and scoring. |

Per-task results include first matching ranks, valid candidate counts, elapsed
time, abstention and any issue. Invalid grids consume an attempt. A malformed submission or
exceeding the per-input cap invalidates the whole task. Use separate runs for
each budget and compare solvers at the same `k`.

By default trusted solvers run in process. For a per-task inference deadline,
pass `timeout_s` and run from a script with an `if __name__ == "__main__":`
guard. This starts a fresh worker per task and requires a picklable solver
defined at module scope. Worker startup adds wall time outside the measured
call. The solver interface isolates labels but does not restrict filesystem
access by untrusted code.

## Browse the training set

From the AXIOM root, launch the [ARC Dataset Explorer](src/axiom/explorer.py)
in a desktop Matplotlib window. It uses the same local training checkout as
the verification step above.

```powershell
.\.venv\Scripts\python.exe -m axiom.explorer
```

- **Previous** and **Next** follow sorted task IDs and wrap at either end.
- Click **Task ID**, type an ID such as `27a28665` and press Enter. An unknown
  ID leaves the current puzzle on screen.
- The header shows the task ID, position and demonstration count. Read the
  examples from left to right, then down. Dimensions are rows × columns.
  Highlighted test inputs show `?` in place of each expected output.

### Inspect perception

```powershell
.\.venv\Scripts\python.exe -m axiom.explorer --inspect
```

- Use **Entry** to step through demonstrations and test inputs. Click a cell
  to select the active grid and inspect the object at that cell.
- Enter `border`, `whole`, `none`, or a colour from `0` to `9` in
  **Background**, then press Enter. The inferred choices use a unique
  most-frequent colour. Ties include all cells. **Reset settings** restores
  border inference on both grids, 4-connectivity and grouping by colour.
- Toggle **Masks**, **Boxes**, **Centroids**, **Relations**, and **Matches**
  in the sidebar. Relations show up to 16 nearest links for the selected
  object. **Match** and **Transform** browse alternatives in demonstrations.
  Solid green links mark verified matches, and dashed amber links mark
  heuristic hypotheses.
- **Export scene JSON** saves the active grid with its segmentation, objects,
  shape descriptors and applicable enabled analyses in `runs/inspector/`.
  Each export gets a new filename. Test exports contain only the test input.

### Benchmark the perception pipeline

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_phase2.py
```

See the [Phase 2 benchmark report](docs/PHASE2_BENCHMARK.md) for the pinned
development workload, correctness gates, scaling cases and timing results.

## Visualize a training task

After installation, run this example in PowerShell from the repository root.
Change `task_id` to select another training task. Try `27a28665` for a task with
three test inputs.

```powershell
@'
from pathlib import Path
import matplotlib.pyplot as plt
from axiom.data import load_training_tasks
from axiom.visualization import plot_task

task_id = "007bbfb7"
task = load_training_tasks(Path("datasets/ARC-AGI"))[task_id]
fig = plot_task(task, task_id=task_id)
plt.show()
'@ | & .\.venv\Scripts\python.exe -
```

Read examples down each column. Dimensions are rows × columns. Each pair
uses the same cell size, and a question mark replaces each unknown output.
For a single grid, import `plot_grid` from `axiom.visualization` and call
`plot_grid(task.test_inputs[0])`. Both functions return a Matplotlib figure.
For a headless check, replace `plt.show()` with `fig.canvas.draw()` followed by
`plt.close(fig)`. Close each figure when rendering a batch.

## Dependency snapshot

[`pyproject.toml`](pyproject.toml) declares direct requirements.
[`requirements-dev.txt`](requirements-dev.txt) pins NumPy, OpenCV, Matplotlib, pytest and their dependencies
for Windows and Python 3.11. The snapshot excludes the editable project,
bootstrap tools and isolated build dependencies. It does not pin artifact hashes.

When deliberately refreshing the snapshot, use a fresh environment so unrelated
packages cannot enter the file. Run these commands from the repository root,
review the resulting diff and verify the install in another fresh environment.

```powershell
$resolveDir = Join-Path $env:TEMP ("axiom-resolve-" + [guid]::NewGuid().ToString())
py -3.11 -m venv $resolveDir
$resolver = Join-Path $resolveDir "Scripts\python.exe"
& $resolver -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
$pins = & $resolver -m pip freeze --exclude-editable
if ($LASTEXITCODE -ne 0 -or !$pins) { throw "Dependency snapshot failed" }
$pins | Set-Content -Encoding ascii requirements-dev.txt
```

See the [roadmap](ROADMAP.md) and [progress log](docs/PROGRESS.md) for
milestones and verification results.
