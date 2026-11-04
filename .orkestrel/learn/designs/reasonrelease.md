# Unit brief: `@orkestrel/reason` 0.0.17, refuse by default

> `plan.md` O24 replaces this brief's version bump, migration table, and release commit: corrections land as ordinary commits, and the design session bumps at publish time.

**Goal.** Ship rulings 1 to 11 of `designs/semantics.md`, with its amendments, in the `reason` checkout alone, committed locally and held before any upload. The other five packages wait for this one to be proven and reviewed.

**Size.** Medium for this package by `AGENTS.md`: a public contract change. One review pass on numbered claims by a reviewer who did not write it, and scoped gates, then the tree-wide gates once because a release follows.

**Acceptance.**

1. Every row of `research/failopen.md` that the ruling names for `reason` reads as ruled, with a test that fails on the old behaviour.
2. A check, a rule, and a logical result carry `state`, and no boolean `met`, `applied` on a rule, or `conclusion` survives. `RuleResult` carries `checks`. Every result carries `unread` and `defaulted`.
3. `success === (errors.length === 0)` holds on every path, an unread run included.
4. Forward reads phase A, phase B, and the stuck step as ruled. Backward re-evaluates the goal after a candidate fires. The retraction case, the positive cycle, the negative cycle, and the depth cap each read as ruled.
5. `validate` is deep and on by default, memoized by definition identity, and errors on everything ruling 8 names, the stratification check included.
6. The string rows of ruling 7 read unread in both directions, with their controls settled.
7. The door refuses a wrong type and an unknown key, fills a declared default, and reports it.
8. The seam 2 cases refuse at the `reason` layer with live controls, and under `program` through `swap`, which is restored with an empty diff before anything commits.
9. A mutation probe reddens the named test for each load-bearing line.
10. The guide states the rules, its fences run, and parity passes.
11. The version reads 0.0.17 and the release commit body carries the migration table and a plain breaking note, including that stored replays break.

**Bounds.** Edit `reason` only, apart from the temporary pin in `program`. No `scaffold`, no `agent`. No push, no upload. Every gate on Node 22.23.4 with `OLLAMA_HOST=http://127.0.0.1:1`. If the stratification check refuses a legitimate definition in the family's guides or tests, tell the design session and do not narrow it.

**Pins that change.** `tests/src/core/operators/Evaluator.test.ts` restates about half its cases, because the ruling changes what absence and type confusion read. `tests/src/core/reasoners/LogicalReasoner.test.ts:240,261,416,427,711,722,733,751,825,891` and `tests/src/core/reasoners/QuantitativeReasoner.test.ts:246,392,429,648,660,666,672,739` restate. `tests/src/core/Reason.test.ts:177,256`, `tests/src/core/operators/Aggregator.test.ts:75,159,155,267`, `tests/src/core/operators/Transformer.test.ts:151`, and `tests/src/core/reasoners/SymbolicReasoner.test.ts:158,284,812` restate. Each states the new behaviour in its own title.
