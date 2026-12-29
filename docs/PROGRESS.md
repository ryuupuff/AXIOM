# AXIOM development progress

**Last inspection** — 2026-12-29, local time in India

**Last completed milestone** — [Milestone 0](../ROADMAP.md#milestone-0--project-governance-and-research-foundations), project governance and research foundations

**Status** — Owner reviewed and approved the four foundational documents.
Milestone 1.1 has not started.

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

## Implementation and experimental status

No loader, visualization, evaluator, baseline, perception module, DSL, search
engine, neural model, LLM integration, adaptive router, trace recorder, backend
or frontend has been implemented. No tracked dependency manifest exists yet.

The proposed 320/80 task split within training is pending Milestone 1.4.
No genuinely unseen external evaluation set has been established. The public
held-out evaluation set remains reserved for a frozen protocol.

No benchmarks have run. Accuracy, latency, compute, memory, token use and cost
are unmeasured. Accuracy-versus-compute and accuracy-versus-cost curves,
calibration and abstention studies, ablations and failure analysis are planned
under the [experimental protocol](ARCHITECTURE.md#experimental-protocol).

## Next milestone

**1.1 — Project structure and reproducibility** is pending separate approval.
First discuss package layout, dependency management and test discovery. Review
alternatives and present a verification plan before changing the workspace.

## Future entries

For each milestone, record the date, objective, files changed, decisions and
rationale, reproduction commands, checks and outcomes, measured results,
limitations, learning takeaways and next step. Add a commit reference only
after an approved commit exists.
