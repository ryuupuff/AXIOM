# Phase 3 symbolic solver benchmark

## Protocol

The [schedule](../configs/benchmarks/symbolic_phase3.json) compares the Phase 1
combined rules with the same typed DSL solver in two modes, all optional search
switches off and cache only. It uses the seed-42 ARC-AGI-1 manifest with
320 development tasks and 80 internal validation tasks. The evaluator scores
exact matches on all test inputs per task. Pass@3 allows each input to match
at any of its three ranks. Each attempt cap gets a separate run.

The development sweep varies one cap at a time around width 6, depth 3 and
128 logical evaluations per task. Each expansion retains up to 24 inferred
candidates with up to four scene settings and 1,024 evidence checks, plus
the solver's fixed geometric fallbacks. Cache mode allows up to 512 entries
and 8 MiB of accounted data per task. Fixed-work runs disable the deadline
and require identical prediction fingerprints, match ranks and logical
search counters between the two modes at every setting.

The common validation budget is selected by highest unoptimized development
pass@1, then fewest total logical evaluations, then schedule order. A freeze
record binds that selection to the development results, source, schedule,
dataset manifest and runtime versions. Validation checks this record before
loading the split and runs each mode once per attempt cap. The public
evaluation split stays reserved.

Latency measures only the solver call. The CPU curves use mean process CPU
time per task, including abstentions. Wall-clock figures use median and P95.
Logical evaluations count search candidates. Physical dispatches count DSL
operations actually executed by the demonstration verifier, where the budget
and cache can affect different counters. Cache memory is the maximum accounted
per-task cache allocation. The runner executes serially with one OpenCV
thread and skips a separate warm-up pass. Four additional counterbalanced
development timing pairs at the reference budget use the original one-second
search deadline and `k=1`.

## Development results

The Phase 1 rerun reproduced **8/320 (2.50%)** at both attempt caps, with
0.039 ms median and 0.054 ms P95 wall latency at `k=1`. The selected symbolic
budget solved **16/320 (5.00%)** in both modes at both attempt caps. Its
19,615 logical evaluations broke the tie with the 256-evaluation budget,
which used 46,655. The reference budget improved from 14 to 15 solved
tasks at `k=3`. The selected budget covered 18 tasks and abstained on 302
at both attempt caps, with zero evaluator errors.

Both modes produced identical predictions and logical work at every fixed
budget. The table gives the plot data in milliseconds per task.

| Width / depth / cap | Pass@1 (of 320) | Total evaluations | Mean CPU off / cache | Wall median / P95 off | Wall median / P95 cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 / 3 / 128, reference | 14 | 33,705 | 118.51 / 108.40 | 80.43 / 312.41 | 74.85 / 278.20 |
| 2 / 3 / 128, selected | 16 | 19,615 | 69.53 / 59.81 | 46.13 / 204.03 | 43.28 / 145.94 |
| 12 / 3 / 128 | 14 | 39,233 | 136.43 / 128.13 | 83.96 / 391.68 | 78.55 / 336.45 |
| 6 / 1 / 128 | 13 | 4,163 | 11.96 / 14.11 | 4.99 / 32.14 | 7.43 / 34.79 |
| 6 / 2 / 128 | 14 | 25,462 | 83.54 / 79.44 | 65.95 / 242.42 | 62.19 / 182.00 |
| 6 / 3 / 32 | 14 | 10,240 | 35.99 / 41.02 | 21.87 / 102.55 | 23.44 / 111.07 |
| 6 / 3 / 64 | 14 | 20,480 | 69.43 / 70.41 | 44.89 / 194.93 | 41.57 / 186.78 |
| 6 / 3 / 256 | 16 | 46,655 | 178.22 / 150.39 | 124.33 / 501.96 | 112.41 / 353.58 |

At the selected budget, caching reduced physical verifier dispatches from
228,438 to 71,336 (68.8%). Evidence checks stayed at 583,042. The aggregate
cache hit rate was 60.9%, with a maximum per-task peak near 8 MiB. The depth-1
and 32-evaluation settings took longer with caching on both wall percentiles.

### Repeated reference timing

All eight one-second reference runs solved the same 14 tasks. Each pair
below reports solver wall milliseconds. Each unoptimized repeat hit four
search deadlines and each cached repeat hit
three. Logical evaluations ranged from 33,633 to 33,642 off and 33,621 to
33,624 with cache. Aggregate cache hits were 62.0% in each repeat.

| Pair order | Off median / P95 | Cache median / P95 |
| --- | ---: | ---: |
| Off then cache | 85.08 / 339.29 | 78.08 / 303.97 |
| Cache then off | 85.29 / 344.43 | 80.01 / 294.15 |
| Off then cache | 91.30 / 356.29 | 80.49 / 302.17 |
| Cache then off | 86.17 / 329.51 | 79.31 / 303.34 |

The reference cache advantage held in both orders on this machine. Paired
reductions ranged from 6.2% to 11.8% at the median and 7.9% to 15.2% at P95.
The direction agrees with the single-pass Milestone 3.6 ablation at the
reference budget. The lower-budget regressions limit that conclusion.

## Frozen validation results

Both symbolic modes solved **4/80 (5.00%)** at both attempt caps, including
all three tasks solved by the Phase 1 baseline (**3/80, 3.75%**). The single
additional validation solve accompanies a much larger per-task compute
budget. Each run had zero evaluator errors. Both symbolic modes matched
predictions and logical work, with 5,453 evaluations and 161,424 evidence
checks per attempt cap. Caching reduced physical verifier dispatches from
66,559 to 22,411, with a 60.3% hit rate and a 7.95 MiB maximum accounted
per-task peak.

| Mode | k | Task pass@1 | Task pass@k | Covered / abstained | Wall median / P95 (ms) | Mean CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 1 combined | 1 | 3 | 3 | 3 / 77 | 0.039 / 0.072 | Below clock resolution |
| Phase 1 combined | 3 | 3 | 3 | 3 / 77 | 0.041 / 0.062 | Below clock resolution |
| Symbolic off | 1 | 4 | 4 | 4 / 76 | 60.48 / 190.17 | 70.90 |
| Symbolic off | 3 | 4 | 4 | 4 / 76 | 59.90 / 187.83 | 73.63 |
| Symbolic cache | 1 | 4 | 4 | 4 / 76 | 56.43 / 126.10 | 64.45 |
| Symbolic cache | 3 | 4 | 4 | 4 / 76 | 52.25 / 131.70 | 64.06 |

## Failure analysis

The taxonomy separates complete submissions that miss at least one test
input from abstentions and execution errors. A task whose demonstrations
increase canvas area exceeds this DSL's expressivity. A budget stop shows
search exhaustion at the measured limits. It leaves the underlying cause
open. A verified program rejected on a test input is counted separately.

For sampled development failures, the runner first raises the candidate and
evidence caps with the same search budget. A candidate-generation limitation
requires a demonstration-verified witness with a typed operation block absent
from the original residual expansion. A second probe raises the search budget
with the original inference limits. Probe findings apply to the sampled puzzles.

The selected development `k=3` run provides five representative traces.

| Outcome | Count | Example and observed evidence |
| --- | ---: | --- |
| Solved | 16 | `3c9b0459` verified a 180° grid rotation and matched at rank one. |
| DSL area limit | 32 | `007bbfb7` requires a larger canvas in all five demonstrations. |
| Search exhaustion | 269 | `00d62c1b` reached the depth cap. It remained unresolved with larger inference caps and with a separate 512-evaluation search probe. |
| Incorrect generalization | 2 | `aabf363d` submitted a demonstration-verified object recolouring and missed on the test. |
| No valid submission | 1 | `42a50994` verified programs on demonstrations, then rejected all test executions. |

A synthetic regression test exercises the candidate-generation category using
a verified crop excluded under a zero candidate cap.

## Reproduce

Run from the repository root with the pinned dataset and Python 3.11 environment.
Use the new run directory printed by the first command.

```powershell
.\.venv\Scripts\python.exe -B scripts\benchmark_symbolic_phase3.py --stage development
.\.venv\Scripts\python.exe -B scripts\benchmark_symbolic_phase3.py --stage validation --run-dir runs\symbolic_phase3\<run-id>
.\.venv\Scripts\python.exe -B -m pytest -q -W error -p no:cacheprovider
```

Each run writes versioned `development.json`, `freeze.json`, `validation.json`,
`failure_traces.json` and `accuracy_vs_compute.png` under the Git-ignored
`runs/symbolic_phase3/` directory. Score rows contain first-match ranks and
prediction fingerprints. Representative traces contain solver-visible inputs,
intermediate grids, generated outputs, operation parameters, failures and
search scores. The development-only probes verify witnesses on demonstrations.

Measured run `20270101T144745Z-ec79ea3054b5` used an AMD Ryzen 7 7840HS with
Windows AMD64 10.0.26300, Python 3.11.9, NumPy 2.4.6 and OpenCV 5.1.0.
The working tree was dirty at `00add0c`. The benchmark source digest was
`5da4e2e3de0ebe32629c39930f1429586d9565afd7b8cb7e7952ebcb7a0fbf12`.
It used ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34`.
The schema-1 freeze and validation files have these on-disk SHA-256 digests.

| Artifact | SHA-256 |
| --- | --- |
| `freeze.json` | `b5ad99c9a7d49cc024b94b62098821f81b26312eb847e88145e5fffc4cab946d` |
| `validation.json` | `92e39086879a79922dad56695002d551a7c7d2b7ea0473c077ad9284081c8c49` |
