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

## Perception Inspector

Choose **Inspect puzzle** in the Explorer or open
[the Inspector](http://127.0.0.1:3000/inspector?task=3c9b0459).
Select a demonstration or test input, then choose the background for each
visible side, 4/8-connectivity, and grouping by colour or foreground.
Border and whole-grid modes exclude a colour only if it is the unique
mode for that region.

Toggle masks, bounding boxes and centroids. Click an occupied cell or
choose a numbered object to inspect it. Open **Relationships** to page
through neighbours of that object, or **Matches** to step through its
demonstration counterparts and verified transform variants. Verified
matches use solid teal outlines. Heuristic hypotheses use dashed amber
outlines. **Export scene JSON** downloads the active input or output
scene in the engine's schema version 1 with inspection metadata.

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
| `GET /api/v1/tasks/{task_id}/scenes/{role}/{entry}` | Resolved segmentation, background candidates, and object bounds, centroids and mask cells. Roles are `demo-input`, `demo-output`, and `test-input`. |
| `GET …/scenes/{role}/{entry}/objects/{object_id}` | Geometry, colour counts, shape classification and symmetries for one object. |
| `GET …/scenes/{role}/{entry}/objects/{object_id}/relationships` | A page of up to 24 relationships involving that object. |
| `GET …/demonstrations/{entry}/correspondence` | A page of up to 24 counterparts for the selected `side` and `object_id`. Verified candidates carry exact transforms. |
| `GET …/scenes/{role}/{entry}/export` | Downloadable scene JSON containing the source grid, masks, colours, and inspection metadata. |

The abbreviated routes share the `/api/v1/tasks/{task_id}` prefix. Entry
and object indices are zero-based. Scene queries accept `background`
(`border`, `whole`, `none`, or `0`–`9`), `connectivity` (`4` or `8`), and
`grouping` (`same_colour` or `foreground`). Correspondence accepts separate
`input_background` and `output_background` choices with the same
connectivity and grouping. Both analysis lists accept a one-based `page`.

Health works independently of the dataset. The first task request verifies
the manifest and checkout through the existing Python split loader. A
successful load keeps a development-only `SolverTask` snapshot until the
server restarts. The API projects explicit demonstration and test-input
fields. Expected test grids stay in the evaluator. Unknown IDs return
`404`, malformed IDs and unsupported query parameters return `422`, and
an unavailable or unverified checkout returns `503`. The grid illustration
on Overview is a synthetic fixture.

## Dense-scene measurements

The Inspector requests object properties, relationships and matches on
demand. A relationship request evaluates at most the other objects in the
selected scene. Correspondence uses grouped raster comparisons with a
2,048-comparison limit and returns `422` with `comparison_limit` if it
exhausts that budget. It defers anchor spatial relationships.

For development task `484b58aa` demonstration 1, the first scene load
found 785 input and 841 output objects and performed zero relationship
enumerations and zero correspondence comparisons. Selecting output object
0 generated 840 incident relationships. Matching input object 0 used
36 grouped raster comparisons and found 841 candidate partners. Each
relationship and match page returned at most 24 entries.

The local ASGI benchmark measured 20 first and repeat requests for each
operation on the same dense pair with no background exclusion,
4-connectivity, and colour grouping. Each trial loaded the development
catalog before timing. "First" uses an empty cache for the named operation.
The object request and export use scenes loaded by the preceding scene
requests. Timings include API serialization and exclude browser and
network time. The table uses median / P95 milliseconds and maximum
response bytes.

| Operation | First median / P95 (ms) | Repeat median / P95 (ms) | Bytes |
| --- | ---: | ---: | ---: |
| Both scene responses | 52.41 / 99.36 | 21.32 / 63.72 | 114,918 |
| Selected object | 5.11 / 6.65 | 2.10 / 3.14 | 328 |
| Relationship page | 13.93 / 17.45 | 2.42 / 2.89 | 7,090 |
| Correspondence page | 23.46 / 28.10 | 3.20 / 3.66 | 19,387 |
| Scene export | 16.47 / 57.41 | 12.66 / 15.34 | 189,457 |

Run `performance-20270102T185013Z-fb019576.json` is under
`runs/observatory-f3/` with SHA-256
`b04c9427a503cf413c5d87671d871a37c62c3a49c6230cc0651cb189c30f2c99`.
The [Phase 2 report](PHASE2_BENCHMARK.md) describes a different protocol
that enumerates all spatial pairs.

## Verification

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests backend\tests -q -W error -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -B -m backend.benchmark_perception --repeats 20
```

With both local servers and the pinned checkout available, run the
Inspector browser tests. They use installed Chrome. Set
`$env:AXIOM_CHROME_PATH` if Chrome is installed elsewhere. To capture
screenshots, set `$env:AXIOM_INSPECTOR_SCREENSHOTS` to an absolute
directory under `runs/`.

```powershell
npm.cmd --prefix frontend run test:inspector
```

Check Explorer at desktop and mobile widths. Open a direct task link,
exercise arrow navigation and search, and zoom a rectangular example.
Stop FastAPI and reload Explorer to verify its error state. Restart FastAPI
and use **Retry** to recover on the same page.

```powershell
Invoke-RestMethod http://127.0.0.1:3000/api/v1/health
Invoke-RestMethod 'http://127.0.0.1:3000/api/v1/tasks?test_inputs=multiple'
```
