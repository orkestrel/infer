# The family read: verdict

The design session's independent read of `qualifier` `32da0ee`, `rater` `fb78d84`, and `interpret` `5104318`, on 2026-11-04. Delete this file when its last row closes.

The design session ruled the remedies. Each row takes a failing test first and a mutation probe on its load-bearing line. Rows 1, 2, 3, 5, and 6 landed in `interpret` `0e776fd`, each with both, and the design session's `orkestrel-falsify` round re-audits them. Delivery still carries 95 latent errors behind a question, as `research/refusal.md` § After the family read holds, and the design session rules on those next.

| Row | Severity | Finding | Remedy | State |
| --- | --- | --- | --- | --- |
| 1 | High | `interpret` ignores the exact reader. With one required numeric mapping, `value 50k` gives `{value:50}`, `$1.2M` gives `{value:1.2}`, and `3-4` gives `{value:3}`, with no question asked. | Assign from the spans and values of `readNumbers`. An unreadable occurrence asks and gives up no digit fragments. | landed: 4 failed and 49 passed before, 53 passed after, with its mutation probe's restore proven. Corpus total of 1,200: 72 right, 1,128 asked, 0 silent before, and 80, 1,120, and 0 after |
| 2 | High | Nearest-in-clause is no evidence. `value is not 20`, `value for 20 people`, and `value unknown fee 20` each give `{value:20}`. | An anchor claims a number only when the number sits directly beside it, with only a closed list between: `is`, `of`, `at`, `to`, `=`, `:`, and an article. A negation in the clause, or any other word between them, asks. | landed |
| 3 | High | The reader reports wrong unflagged values. `1e3` reads as `1` and a foreign `3`, `one thousand million` as `1000`, and `0.0000000001k` as `0`. | Mark unsupported exponent and scale compositions unreadable, and refuse a value that rounding changes. | landed |
| 4 | Medium | Definition contracts do not imply their guards. `shape: 42`, `null`, `{}`, and `{type:'nonsense'}` pass `is` and fail the guard, in all three packages, through `jsonShape()` in each `shapers.ts`. | Validate nested shape structure at the contract boundary, through what `contract` publishes (`plan.md` O26, which withdrew the design session's deferral). Until then, each contract states the gap in TSDoc and the guide, and a test pins it, `program` included. | open. `designs/shapeshape.md` holds the ruling, and its writer is building in `contract`. The statement and pin are committed in `reason`, `qualifier`, `rater`, `interpret`, and `program` as a stopgap, until each takes it up. |
| 5 | Medium | A sole array mapping fills with no anchor: `calculate arithmetic 42` gives `{value:[42]}`. | Require an anchor before collecting. | landed |
| 6 | Low | `ReadNumber.phoneLike` is a compound public member. | Rename it by `.claude/rules/names.md`, with the other names in one commit. | landed, with the other names |

Held in that read: the unread-referral path in `qualifier`, refused lines and totals in `rater`, low-confidence and unclaimed asks, recipe ties, and foreign flags.
