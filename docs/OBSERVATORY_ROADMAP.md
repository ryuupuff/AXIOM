# AXIOM Reasoning Observatory

This local frontend prototype has its own milestones. The
[research roadmap](../ROADMAP.md) retains Phases 4–9 and their acceptance
criteria. The prototype can inform Phase 8. Public deployment requires
separate approval.

| Milestone | Scope |
| --- | --- |
| F.1 · Application Foundation | Loopback FastAPI service, versioned health contract, responsive Next.js shell, and live connection status. |
| F.2 · ARC Dataset Explorer | Browse the 320 pinned development tasks, with demonstration pairs and test inputs. Introduce TanStack Query for task requests. |
| F.3 · Perception Inspector | Show masks, bounds, and segmentation settings with the existing extractor. Request relationships and correspondence on demand. |
| F.4 · Symbolic Solver | Run the existing interpreter and solver with validated budgets. Show demonstration verification, predictions, abstention, and termination. |
| F.5 · Search and Execution Traces | Use React Flow to explore candidate search trees and replay bounded execution traces, including failures. |
| F.6 · Benchmark Analytics | Use Recharts to display measured development accuracy versus compute from versioned artifacts, including run provenance and units. |
| F.7 · Local Integration | Verify the local workflows and define the capability and telemetry contracts for later neural, hybrid, and adaptive strategies. |

The [local development guide](OBSERVATORY_LOCAL_DEV.md) covers the F.1
toolchain, API contract and verification. The backend API is the boundary
for future development-only dataset access and solver-visible task data.
