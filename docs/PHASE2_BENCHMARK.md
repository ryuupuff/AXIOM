# Phase 2 perception benchmark

Run from the repository root with the pinned development checkout.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -W error
.\.venv\Scripts\python.exe -B scripts\benchmark_phase2.py
```

The runner writes schema-versioned `results.json` and `summary.md` in a new
directory under `runs/phase2/`. Use `--synthetic-only` to exercise the scaling
suite without loading ARC grids. Historical milestone reports retain their
original protocols and measurements.

## Protocol

- Use all 320 pinned development tasks, including 1,034 demonstration pairs
  and 331 solver-visible test inputs. Across these cases there are 2,399
  grids. Cross unique border background (include all cells on ties) and no
  background with 4- or 8-connectivity and same-colour or foreground
  grouping. Resolve the background independently for each grid.
- Use one untimed full warm-up pass and three measured wall-clock passes
  with one OpenCV thread. Report medians and linear-interpolated P95s.
  End-to-end samples start with loaded grids and end with compact JSON
  strings. They include complete spatial pair enumeration. JSON retains
  links incident to the first object and attaches the grouped correspondence
  to the demonstration output. The extraction call includes its internal
  background checks and eager descriptors. The object-properties stage
  measures descriptor access and derived ratios. End-to-end percentiles
  are measured directly.
- Check reconstruction, geometry, the full ordered relationship stream,
  repeated shape analysis and serialization, and grouped transform replay
  in an untimed pass. Candidate and ambiguity counts are per configuration.
  Ambiguity rates use all 1,034 demonstrations as the denominator and
  distinguish alternative counterparts from alternative orientations.
- For scaling, hold 16 isolated objects constant across 8, 16, 24, and 30-cell
  square grids. Hold the grid at 30 × 30 while varying 1, 16, 64, and 225
  objects per side. Use 4-connectivity, same-colour grouping, and unique border
  background. Measure incremental `tracemalloc` peaks separately. The peak
  covers Python-tracked allocations. Native memory and process RSS remain
  unmeasured. Each synthetic latency percentile uses three samples.

Representation fidelity and verified transform replay are correctness
measures for the selected segmentation. Semantic object-detection accuracy
requires ground-truth object annotations.

## Verified results

All 270 tests passed. Across eight development configurations, the untimed
gates checked **19,192 scene interpretations**, **8,272
demonstration runs**, **7,202,837 ordered relationship records**, and
**194,512 shared transform replays** with zero failures. Verified groups
share identical local rasters, so each compatible orientation is replayed
once per group. Each repeat matched the relationship stream, shape
descriptors, and serialized JSON. Validation tasks and official evaluation
tasks stayed unopened.

Run `20261230T211141Z-f8ea8c6673a3` used an AMD Ryzen 7 7840HS, Windows
AMD64 10.0.26300, Python 3.11.9, NumPy 2.4.6, and OpenCV 5.1.0.
The working tree was dirty at `5b3d87454465d41ed3ea037ad2f31edf6a6cef79`.
The source digest was `81b7f54396d550fe259f9943486f84c9ce8d6cf0a33082727d348a3aafe388e8`.
The JSON also records the ARC revision and split manifest digest.

The original run artifacts live in the Git-ignored directory
`runs/phase2/20261230T211141Z-f8ea8c6673a3/`. Their SHA-256 digests are
recorded here to identify the measured outputs.

| Artifact | SHA-256 |
| --- | --- |
| `results.json` | `0f9491bd1f69046d13fb160a6d8842173c675e9fe0742cb9f6e98282005286a8` |
| `summary.md` | `6d55c78a40e3ce8b59fd6b476a25d6b837735903b3413a31f683b8e89a678136` |

Each configuration has 3,102 demonstration timings, 993 standalone test
input timings, and 7,197 per-grid stage timings. Candidate counts and
ambiguity describe one pass through the demonstrations. Candidate counts
include verified pairs, colour conflicts, and shape-change hypotheses.
Ambiguity here includes either multiple counterparts or multiple compatible
orientations.

| Configuration | Demo median / P95 (ms) | Test input median / P95 (ms) | Candidate pairs | Ambiguous demos |
| --- | ---: | ---: | ---: | ---: |
| `border/4/same_colour` | 1.98 / 20.17 | 0.71 / 6.37 | 1,141,996 | 72.8% |
| `border/4/foreground` | 0.91 / 5.40 | 0.47 / 2.51 | 190,921 | 39.3% |
| `border/8/same_colour` | 1.58 / 9.96 | 0.58 / 4.07 | 217,245 | 63.6% |
| `border/8/foreground` | 0.62 / 3.27 | 0.34 / 1.60 | 5,619 | 26.0% |
| `none/4/same_colour` | 2.96 / 30.77 | 1.02 / 14.19 | 2,142,855 | 81.7% |
| `none/4/foreground` | 0.44 / 0.67 | 0.15 / 0.27 | 684 | 1.6% |
| `none/8/same_colour` | 2.38 / 13.81 | 0.86 / 5.48 | 248,134 | 73.2% |
| `none/8/foreground` | 0.44 / 0.72 | 0.15 / 0.27 | 684 | 1.6% |

Individual stage timings for `none/4/same_colour`, which had the highest
end-to-end P95. The JSON contains every configuration and separate
counterpart and orientation ambiguity rates.

| Stage | Median (ms) | P95 (ms) |
| --- | ---: | ---: |
| background detection | 0.03 | 0.08 |
| component extraction | 0.10 | 0.55 |
| object properties | 0.01 | 0.06 |
| shape analysis | 0.27 | 2.35 |
| spatial relationships | 0.29 | 5.51 |
| correspondence | 0.67 | 4.36 |
| scene serialization | 0.26 | 2.94 |

### Scaling and memory

| Grid and objects per side | Demo median / P95 (ms) | Spatial pairs, both grids | Correspondence candidates | Peak Python-tracked KiB |
| --- | ---: | ---: | ---: | ---: |
| 8x8 / 16 objects | 3.88 / 4.50 | 240 | 256 | 186.0 |
| 16x16 / 16 objects | 4.20 / 4.27 | 240 | 256 | 203.0 |
| 24x24 / 16 objects | 3.79 / 4.27 | 240 | 256 | 227.3 |
| 30x30 / 1 objects | 1.29 / 1.45 | 0 | 1 | 94.2 |
| 30x30 / 16 objects | 4.61 / 4.73 | 240 | 256 | 252.7 |
| 30x30 / 64 objects | 20.33 / 20.35 | 4,032 | 4,096 | 763.0 |
| 30x30 / 225 objects | 124.62 / 125.49 | 50,400 | 50,625 | 2379.2 |

With 16 objects fixed, median demo time ranged from 3.79 to 4.61 ms as grid
size varied. On a fixed 30 × 30 grid, increasing from 16 to 225 objects per
side raised the median from 4.61 to 124.62 ms. Spatial pairs rose from
240 to 50,400 and traced allocations from 252.7 to 2,379.2 KiB.

## Measured bottlenecks

- **All-pairs spatial analysis.** Under `none/4/same_colour`, task
  `484b58aa` demonstration 1 had 785 input objects and 841 output objects
  on 29 × 29 grids. The slowest full run took **1,258.35 ms** and visited
  **660,940 spatial pairs**. The output spatial stage alone reached
  610.40 ms. The corresponding test input reached 455.55 ms with 686
  objects and 234,955 spatial pairs.
- **Candidate volume and serialization.** The same demonstration produced
  **657,662 candidate pairs** and **5,261,296 verified transform variants**
  in grouped form. A second demonstration of that task reached 71.28 ms for
  correspondence and 99.93 ms for output serialization in separate samples.
  Its two compact payloads totaled 2,664,340 bytes. These are observed maxima
  for this run. All-pairs analysis and the bounded export have separate costs.
- **Configuration trade-off.** Foreground grouping with no excluded
  background collapses each grid to one component. At 4-connectivity, the
  median spatial stage was 0.8 µs with zero pairs, compared with 290.1 µs
  across 3,498,947 pairs under same-colour grouping. Candidate and ambiguity
  counts characterize the selected representation. Full-graph JSON export
  remains unmeasured.

## Proposed Phase 3 follow-ups

Carry grouped correspondences into the DSL and attach explicit budgets to
candidate expansion. Request spatial neighbours and shape analysis on
demand where a candidate rule requires them. Profile cached descriptors
and selective serialization on the dense `484b58aa` cases before choosing
an optimization. These are proposals for later measurement.
