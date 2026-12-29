# AXIOM

## Adaptive Neuro-Symbolic Reasoning Engine

An experimental AI reasoning system designed to
investigate efficient generalization on ARC-AGI.

## Research Objective

Improve the accuracy-cost trade-off of AI inference
through adaptive neuro-symbolic reasoning.

## Development Status

Phase 1 is underway. AXIOM can load, validate and visualize ARC-AGI-1 training
tasks and select fixed development and validation partitions. Solving and
scoring are future milestones.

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
[`requirements-dev.txt`](requirements-dev.txt) pins NumPy, Matplotlib, pytest and their dependencies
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
