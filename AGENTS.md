# AXIOM engineering instructions

AXIOM investigates whether adaptive neuro-symbolic reasoning improves generalization
per unit of compute or cost on ARC-AGI. Treat every performance claim as a hypothesis
until supported by reproducible measurements.

## Start each session

1. Read [progress](docs/PROGRESS.md) and the active milestone in the [roadmap](ROADMAP.md).
   Consult [architecture](docs/ARCHITECTURE.md) for relevant decisions and constraints.
2. Inspect Git status and relevant files. Preserve unrelated work. Use the project's
   Python 3.11 virtual environment on Windows.
3. Work on one milestone at a time. Present the plan in 3–5 concise, practical
   bullets covering the purpose, key design decisions, relevant trade-offs,
   proposed changes and acceptance tests. Use fewer bullets for simple changes.
   Wait for explicit approval before implementing. Approval of one milestone
   does not authorize the next.

## Implement and test

- Prioritize implementation, testing and measurable progress. Skip lengthy
  tutorials on routine engineering tasks. Explain theory in depth only when
  explicitly requested.
- Write modular, typed, readable Python. Test important behavior and failure cases
  with pytest. Justify new dependencies. Measure before optimizing.
- Separate development, validation and public held-out evaluation. Never tune on
  held-out tasks. Only the evaluator may access expected test outputs. Keep them out
  of solver inputs, prompts, traces, caches and routing decisions.
- Record data revisions, splits, configurations, seeds, budgets and measured outcomes,
  including failures. Label estimates and missing measurements. Never invent results.
- Keep secrets, datasets, virtual environments, raw run artifacts and large weights
  out of Git. Obtain explicit approval before committing, pushing, deploying or
  performing destructive operations.

## Close each milestone

Verify acceptance criteria and inspect the diff and working tree. Update progress
and any affected decisions within the approved scope. Keep the summary short.
Report what changed, why, measured results, how to repeat the checks and any
limitations. Recommend a conventional commit message after successful verification.
Wait for approval.
