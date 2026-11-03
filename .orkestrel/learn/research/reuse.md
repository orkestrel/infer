# Fleet reuse map

The fleet package behind each job of the decision model, reconciled on 2026-11-03 against the installed guides in `guides/`, the lockfile, and registry readings. A verified fact cites its source. An inference says so. `research/distillate.md` § 3 holds the seams the research proposes.

## Jobs

| Job | Owner and seam | Declared | What it adds |
| --- | --- | --- | --- |
| Typed state, candidates, boundary guards | `@orkestrel/contract`: `recordOf`, `arrayOf`, `literalOf`, `holds`, `isFiniteNumber`, the shape DSL | yes | In use. Extend it to the candidate set. |
| A decision answer and refusal | `@orkestrel/agent`: `JudgeInterface`, `JudgeRequest`, `JudgeQuestion`, `JudgeAnswer` (holds a distribution), `JudgeResult` with `refusals`, `JudgeError` (`@orkestrel/agent` `guides/agent.md`) | no | The contract a local learned judge implements. `createSystemOneJudge` already speaks the System One decision protocol behind this interface, so a Jev-shaped model has a published seam. |
| Eligibility and authored decisions | `@orkestrel/qualifier`, `@orkestrel/rater`, `@orkestrel/program` | no | Authored rules: filter legal candidates, rate them, decide. The research does not name them. They might supply the deterministic control a learned model has to beat. Inference, read from guide taglines. |
| Correctness oracle | `@orkestrel/reason` | yes (dev) | Exact evaluation. Stays deterministic. |
| Evaluation | `@orkestrel/study`: arms, scenarios, rubric, sealed custody, `achieved`, `unsuccessful`, `unknown` | yes (dev) | Drives `tests/studies`. Regret metrics stay local. |
| Off-thread work | `@orkestrel/worker`, `@orkestrel/pool`, `@orkestrel/queue` | `worker` (dev) | Node only; see G1 in `gaps.md`. |
| Frozen artifact | `@orkestrel/contract` `cloneJSONValue`; `@orkestrel/codec` only if a binary header returns | yes, `codec` no | In use. The version 1 guard stays local. |
| Fitting, optimizer, calibration | no fleet owner | n/a | This package's own job. Inference: a guide search for gradient, optimizer, and calibration vocabulary was not inspected match by match. |

## Overlap rulings

Each row rules an overlap `research/code.md` § 3 reports.

| Local | Package | Ruling | Reason |
| --- | --- | --- | --- |
| `isRegression*`, `cloneRegression` | `contract` | adopted | Uses its primitives; the version, width, and deviation invariants stay local. |
| `RegressionError` | `contract` | adopted | `holds` and `INTRINSICS`. |
| `CostError` | `contract` | adopted | Moved from `instanceof` to `holds` and `INTRINSICS` in this folder's first commit. |
| `matchesCostResults` | `contract` | keep local | The installed declarations export no deep-equality walk (read 2026-11-03). |
| `CostEngine`, `CostNodeExecutor`, `CostNodeWorker` | `reason`, `worker` | adopted | Direct use. |
| `CostBrowserJob`, `CostBrowserExecutor` | `worker` | keep local | `Job` leases a `NodeThread`; see G1. |
| `AbortController` at call sites | `abort` | keep local | A platform primitive; `abort` adds trace ids and parent links nothing here reads. |
| `#yield` in `CostStudy` | `timeout` | keep local | A macrotask yield, not a deadline. |
| `COST_EPOCHS`, `REGRESSION_LIMITS` | `budget` | keep local | Static validation bounds, not a running tally. |
| paging in `CostApplication` | `table` | keep local | A fixed slice with no sort or filter. |
| `createElementNS` in `CostChart` | `html` | keep local | `html` is an AST tokenizer. |
| browser `Worker[]` | `pool` | decide in the design round | Pays only if workers persist across batches. |
| `CostSession` `change` callback | `emitter` | decide in the design round | `.claude/rules/patterns.md` § Stateful emitters names the emitter for an entity with lifecycle transitions. The session has one listener, and the design round decides whether the session stays. |
| `CostStudy` | `study` | decide in the design round | Measures, fits, and grades in one generator; `study` seals custody and grades separately. |

## Manifest classes

Read on 2026-11-03 against `@orkestrel/scaffold` `src/core/constants.ts`.

| Class | Packages |
| --- | --- |
| Imported by published `src` | `contract` |
| Imported by the private `app` | `reason`, `worker` |
| Imported by tests or vendored proofs | `test`, `study`, `guide`, `scaffold` |
| Planned by scaffold for this workspace's shape, with no import | `probe`, `browser`, `capture`, `html`, `emitter`, `middleware`, `router`, `server` |

No declared package is a removal candidate. `middleware`, `router`, `server`, `emitter`, and `html` are planned by the `app/browser` and `app/server` selections, so dropping them is a decision about the app shape (Q3 in `plan.md`).
