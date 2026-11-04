# What Codex should read when it returns

Nothing here gates a unit (`plan.md` O23). Each row is a second reading I want from a different model, ordered by what a wrong answer would cost. The design session merges this list into its own.

| Read | Subject | The question | Why me reading it is not enough |
| --- | --- | --- | --- |
| 1 | The `reason` 0.0.17 engine diff | Falsify the three-state reads, the Kleene connectives, the two-phase fixpoint, closing, and stratification, in both strategies | I wrote it, and backward closing changed once on a reading of my own |
| 2 | The restated `reason` tests | Did any expected value move to agree with the engine rather than the ruling? Start with the 115 flips in `tmp/flip-evaluator.txt` and the `Quantitative` and `Symbolic` restatements | I restated them after the engine existed, which is the shape of the mistake `tests.md` warns about |
| 3 | The text rule against `contract`'s parsers | Rerun `tmp/a6-table.mjs` and try to find a row where a coercion changes the answer and the read still settles | The rule rests on parser behaviour I read once |
| 4 | `research/failopen.md` | Rerun the audit blind, with `contract` included | My own audit, 64 rows, marked by me |
| 5 | `research/seam.md` T0 to T1c | Re-derive the reported numbers from the raw rows | I made one labelling error here already, at T0 |
| 6 | The viewer's removal | Does anything still reach for what left, and did `src/styles` have another consumer? | A deletion's failures are the ones gates do not name |
