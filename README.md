# AXIOM

## Adaptive Neuro-Symbolic Reasoning Engine

An experimental AI reasoning system designed to
investigate efficient generalization on ARC-AGI.

## Research Objective

Improve the accuracy-cost trade-off of AI inference
through adaptive neuro-symbolic reasoning.

## Development Status

Phase 1 is underway. The Python package and installation smoke test are
available. Dataset loading and reasoning are future milestones.

## Windows development setup

Run these PowerShell commands from the repository root. The tested interpreter
is 64-bit Python 3.11.9. No ARC dataset or GPU is needed for the smoke test.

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

Expect no broken requirements, one collected and passing smoke test, and a
path ending in `src\axiom\__init__.py` followed by `0.1.0`. The `-I` check
excludes the working directory and `PYTHONPATH` from import resolution.

## Dependency snapshot

[`pyproject.toml`](pyproject.toml) declares direct requirements.
[`requirements-dev.txt`](requirements-dev.txt) pins pytest and its dependencies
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
