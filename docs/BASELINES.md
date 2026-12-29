# Deterministic baselines

## Fixed protocol for Milestone 1.6

The following selection order was set before benchmarking. Use it unchanged
on development and internal validation. No validation feedback, task IDs or
expected test grids participate in rule selection.

| Priority | Family | Rule |
| --- | --- | --- |
| 1 | Identity | Copy the input unchanged. |
| 2–4 | Rotation | Rotate counterclockwise by 90°, 180°, then 270°. |
| 5–6 | Reflection | Reverse columns (left/right), then reverse rows (top/bottom). |
| 7 | Transpose | Exchange rows and columns along the main diagonal. |
| 8 | Colour mapping | Replace each input colour with its demonstrated output colour. |

Run each family alone in its listed order and a combined solver in the full
order. Keep only individual rules that match the dimensions and every cell of
**every demonstration**. Never compose rules. For colour mapping, require equal
input/output shapes and a single consistent destination for each source colour
across all demonstrations. Different sources may share a destination. If any
colour in a test grid lacks a mapping, skip that rule for that input, including
when the unknown colour is zero. Other compatible rules remain eligible.

For each test input independently, keep the first k distinct outputs in priority
order. Duplicates do not consume a slot. Return no guesses for an input when
no rule applies. A task counts as an abstention if any input has no guesses.
Abstentions remain in the denominators.

## Measurement

Use the [fixed manifest](../configs/splits/arc_agi_1.json) and the existing
evaluator. Run each family and the combined solver separately at k = 1, 2 and 3,
first on the 320 development tasks, then on the 80 validation tasks. Use one
sequential CPU run per configuration, with no timeout, extra warm-up or caching.
There is no solver randomness. The split seed is 42.

- **Grids** counts test inputs solved on the first attempt.
- **Tasks** counts tasks solved on the first attempt for every input.
- **Pass@k** requires a correct guess within each input's own budget. Different
  inputs may match at different ranks.
- **Abstained** and **Failures** use the evaluator's task-level counts.
- **Mean, median and P95** measure solver calls in microseconds, including
  abstentions and excluding loading and scoring. Timing varies between runs.

## Results · 2026-12-30

The combined solver solved **8/320 development tasks (2.50%)** and **3/80
internal validation tasks (3.75%)**. It abstained on all other tasks. No
test input received more than one distinct candidate even at k = 3, so extra
attempts did not change accuracy. This is a coverage limitation of these
single-step rules. The validation tasks were previously browsable and are
unsuitable for claims about unseen performance.

Run from the repository root after the [Windows setup](../README.md#windows-development-setup).

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_baselines.py
```

- Windows x64, AMD Ryzen 7 7840HS, Python 3.11.9, NumPy 2.4.6.
- ARC-AGI-1 revision `399030444e0ab0cc8b4e199870fb20b863846f34`.
  Split manifest SHA-256 with LF endings
  `b24753c74033f921861b66a85e689d8a716b5cb4c9b760ccd2462c72bf3b0f3d`.
- Solver Git blob `3b9611a4016bf6d9167e54969abb67611f67cb63`.
  No selection changes were made after running either partition.
- The tables below preserve the single measured run, including timing outliers.
  Mean, median and P95 are **microseconds per task**. The high abstention rate
  means most measurements are for rejecting rules without making predictions.

### Development

| Family | k | Grids | Tasks | Pass@k | Abstained | Failures | Mean | Median | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| identity | 1 | 0/331 (0.00%) | 0/320 (0.00%) | 0/320 (0.00%) | 320/320 (100.00%) | 0 | 4.04 | 3.70 | 5.41 |
| identity | 2 | 0/331 (0.00%) | 0/320 (0.00%) | 0/320 (0.00%) | 320/320 (100.00%) | 0 | 3.42 | 3.40 | 4.30 |
| identity | 3 | 0/331 (0.00%) | 0/320 (0.00%) | 0/320 (0.00%) | 320/320 (100.00%) | 0 | 3.58 | 3.60 | 4.61 |
| rotation | 1 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 17.85 | 17.30 | 27.60 |
| rotation | 2 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 16.21 | 15.20 | 21.11 |
| rotation | 3 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 17.85 | 17.00 | 23.92 |
| reflection | 1 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 6.13 | 6.90 | 8.51 |
| reflection | 2 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 5.76 | 6.60 | 7.71 |
| reflection | 3 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 7.75 | 8.40 | 11.61 |
| transpose | 1 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 3.41 | 2.40 | 5.30 |
| transpose | 2 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 3.49 | 2.75 | 5.50 |
| transpose | 3 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 16.06 | 2.50 | 5.10 |
| colour_mapping | 1 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 8.32 | 9.35 | 16.43 |
| colour_mapping | 2 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 8.48 | 9.00 | 15.42 |
| colour_mapping | 3 | 2/331 (0.60%) | 2/320 (0.62%) | 2/320 (0.62%) | 318/320 (99.38%) | 0 | 8.03 | 9.05 | 15.04 |
| combined | 1 | 8/331 (2.42%) | 8/320 (2.50%) | 8/320 (2.50%) | 312/320 (97.50%) | 0 | 31.54 | 35.40 | 44.90 |
| combined | 2 | 8/331 (2.42%) | 8/320 (2.50%) | 8/320 (2.50%) | 312/320 (97.50%) | 0 | 31.00 | 35.40 | 45.22 |
| combined | 3 | 8/331 (2.42%) | 8/320 (2.50%) | 8/320 (2.50%) | 312/320 (97.50%) | 0 | 31.10 | 34.75 | 44.40 |

### Validation

| Family | k | Grids | Tasks | Pass@k | Abstained | Failures | Mean | Median | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| identity | 1 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 4.30 | 3.60 | 4.90 |
| identity | 2 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 4.47 | 3.45 | 7.11 |
| identity | 3 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 4.36 | 3.55 | 6.33 |
| rotation | 1 | 1/85 (1.18%) | 1/80 (1.25%) | 1/80 (1.25%) | 79/80 (98.75%) | 0 | 23.34 | 22.85 | 27.53 |
| rotation | 2 | 1/85 (1.18%) | 1/80 (1.25%) | 1/80 (1.25%) | 79/80 (98.75%) | 0 | 16.99 | 17.20 | 21.32 |
| rotation | 3 | 1/85 (1.18%) | 1/80 (1.25%) | 1/80 (1.25%) | 79/80 (98.75%) | 0 | 17.89 | 16.85 | 22.99 |
| reflection | 1 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 6.73 | 6.70 | 8.11 |
| reflection | 2 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 6.75 | 6.70 | 8.23 |
| reflection | 3 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 6.85 | 6.75 | 8.21 |
| transpose | 1 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 5.09 | 3.55 | 7.44 |
| transpose | 2 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 4.34 | 3.30 | 8.16 |
| transpose | 3 | 0/85 (0.00%) | 0/80 (0.00%) | 0/80 (0.00%) | 80/80 (100.00%) | 0 | 4.60 | 3.80 | 5.80 |
| colour_mapping | 1 | 2/85 (2.35%) | 2/80 (2.50%) | 2/80 (2.50%) | 78/80 (97.50%) | 0 | 10.74 | 9.80 | 28.08 |
| colour_mapping | 2 | 2/85 (2.35%) | 2/80 (2.50%) | 2/80 (2.50%) | 78/80 (97.50%) | 0 | 9.49 | 9.20 | 20.84 |
| colour_mapping | 3 | 2/85 (2.35%) | 2/80 (2.50%) | 2/80 (2.50%) | 78/80 (97.50%) | 0 | 13.73 | 11.75 | 30.71 |
| combined | 1 | 3/85 (3.53%) | 3/80 (3.75%) | 3/80 (3.75%) | 77/80 (96.25%) | 0 | 34.59 | 35.60 | 64.18 |
| combined | 2 | 3/85 (3.53%) | 3/80 (3.75%) | 3/80 (3.75%) | 77/80 (96.25%) | 0 | 33.72 | 36.05 | 50.27 |
| combined | 3 | 3/85 (3.53%) | 3/80 (3.75%) | 3/80 (3.75%) | 77/80 (96.25%) | 0 | 33.96 | 36.25 | 50.36 |
