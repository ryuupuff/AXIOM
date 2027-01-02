# Observatory local development

The F.1 shell runs on Windows with Python **3.11.9**, Node.js **24.14.1**,
and npm **11.11.0**. Run these commands from the repository root. If
`.venv` already exists with Python 3.11, reuse it.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt -e .
npm.cmd --prefix frontend ci
```

Start FastAPI in one PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn axiom_api.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Start Next.js in a second PowerShell terminal.

```powershell
$env:NEXT_TELEMETRY_DISABLED = "1"
npm.cmd --prefix frontend run dev
```

Open [the local Observatory](http://127.0.0.1:3000/) and select **System status**.
Engine and API versions come from FastAPI. Stop FastAPI with **Ctrl+C** and use
**Refresh connection** to see the disconnected state. Start FastAPI again and
refresh to recover.

## API and data boundary

Both servers bind to loopback. Next.js forwards the two allowlisted API
paths to FastAPI at port 8000. The browser uses its own origin, and the
FastAPI app imports `axiom.dsl` from the installed engine.

| Route | Response |
| --- | --- |
| `GET /api/v1/health` | `status` is `ok`, `api_version` is `v1`, and `engine_version` is the installed AXIOM version. Responses bypass caching. |
| `GET /api/v1/openapi.json` | Machine-readable contract for the v1 API. |

The shell and health API work without an ARC checkout. F.1 opens no task
records and has no dataset or solver endpoints. F.2 will use the pinned
development split through the existing `SolverTask` view and explicitly
serialize demonstration pairs and test inputs. Expected test grids stay in
the evaluator. The grid illustration on Overview is a synthetic fixture.

## Verification

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests backend\tests -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Check Overview and System status at desktop and mobile widths. Use Tab to
reach the skip link, navigation, and refresh control. Compare the version
shown in the browser with a live request through the frontend origin.

```powershell
Invoke-RestMethod http://127.0.0.1:3000/api/v1/health
```
