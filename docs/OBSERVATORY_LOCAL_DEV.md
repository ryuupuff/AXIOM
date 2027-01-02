# Observatory local development

The Observatory runs on Windows with Python **3.11.9**, Node.js **24.14.1**,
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

## Dataset Explorer

Open the [Dataset Explorer](http://127.0.0.1:3000/explorer). The API uses
the pinned ARC-AGI-1 checkout in `datasets/ARC-AGI`. To use the same
verified checkout from a different location, set `$env:AXIOM_DATASET_ROOT`
to its absolute path before starting FastAPI.

Search by a complete or partial task ID and press **Enter**. Filter by
demonstration count and single or multiple test inputs. **Previous** and
**Next** follow the development manifest order. Press **/** to focus
search and **←** or **→** to navigate puzzles when focus is outside
editable controls and grid scroll areas. Zoom applies to the current
puzzle. Select the zoom value to restore **Fit**. The address bar preserves
the task, search, filters, and list page for bookmarking or browser history.

## API and data boundary

Both servers bind to loopback. Next.js forwards the allowlisted API
paths to FastAPI at port 8000. The browser uses its own origin, and the
FastAPI app imports `axiom.dsl` from the installed engine.

| Route | Response |
| --- | --- |
| `GET /api/v1/health` | `status` is `ok`, `api_version` is `v1`, and `engine_version` is the installed AXIOM version. Responses bypass caching. |
| `GET /api/v1/openapi.json` | Machine-readable contract for the v1 API. |
| `GET /api/v1/tasks` | Development task IDs and demonstration and test-input counts. Query with `page` and `page_size` (default 10, maximum 100), case-insensitive substring `q`, `min_demonstrations`, and `test_inputs=single` or `multiple`. The total reflects the filters. |
| `GET /api/v1/tasks/{task_id}` | Demonstration pairs, test inputs, and adjacent development task IDs. Task IDs use eight hexadecimal characters. |

Health works independently of the dataset. The first task request verifies
the manifest and checkout through the existing Python split loader. A
successful load keeps a development-only `SolverTask` snapshot until the
server restarts. The API projects explicit demonstration and test-input
fields. Expected test grids stay in the evaluator. Unknown IDs return
`404`, malformed IDs and unsupported query parameters return `422`, and
an unavailable or unverified checkout returns `503`. The grid illustration
on Overview is a synthetic fixture.

## Verification

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests backend\tests -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Check Explorer at desktop and mobile widths. Open a direct task link,
exercise arrow navigation and search, and zoom a rectangular example.
Stop FastAPI and reload Explorer to verify its error state. Restart FastAPI
and use **Retry** to recover on the same page.

```powershell
Invoke-RestMethod http://127.0.0.1:3000/api/v1/health
Invoke-RestMethod 'http://127.0.0.1:3000/api/v1/tasks?test_inputs=multiple'
```
