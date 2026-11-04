# Fail-open audit of the `reason` family

Read 2026-11-03 at the checkouts of `reason` (`773ec3a`), `qualifier` (`9b80122`), `rater` (`fe93527`), `interpret` (`ff9c507`), `program` (`2a6f3f9`), and `brief` (`ece91ac`), all clean, at the design session's word after the user ruled that the default must refuse (O21). Read-only, and nothing here is ruled. Only row R1's family was run, in `research/seam/seam2.txt`; every other row is from reading the source and its tests.

Each row marks what happens when absence, `null`, a wrong type, an unknown key, an empty set, or an unread input yields a value, a pass, or success. **Wrong** means it should refuse. **Debatable** means there is a real case on both sides. **Correct** means it should stand. "Pin" is the test that holds today's behaviour; tests live under `tests/src/core/` in each package, and "none found" means a search of that package's tests found none, which is weaker than none existing.

**Who breaks:** no sibling `package.json` outside these six and `learn` declares any of them, so `supervisor`, `agent`, and `study` are outside. `learn` imports from them in `app/`, which goes by O21. The six hold about 2,200 unit tests under `tests/src`.

## `reason`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| R1 | `operators/Evaluator.ts:41-44,59-78` | A missing field, `null`, or wrong type reads false on `equals`, `above`, `below`, `from`, `to`, `any`, `between`, and true on `not`, `none`, `outside`, with no error | `operators/Evaluator.test.ts:69,92,102,186,218,258` | Those tests, and `CheckResult.met` stops being a plain boolean | **Wrong.** Run end to end: `credit below 600` with no `credit` returns `approved` |
| R2 | `helpers.ts:126-132`, `operators/Evaluator.ts:78` | A malformed range reads false on `between` and true on `outside` | `helpers.test.ts:977`, `operators/Evaluator.test.ts:258` | Malformed definitions only | **Wrong.** It is an invalid definition, and `outside` fires on it |
| R3 | `operators/Evaluator.ts:47`, `reasoners/LogicalReasoner.ts:583` | An unknown operator gives `met: false` with an `error`, and the logical reasoner reads only `.met`, so the restriction passes with `success: true` | `operators/Evaluator.test.ts:381` holds the catch, none found for the drop | Nothing valid | **Wrong.** The error exists and is thrown away |
| R4 | `reasoners/LogicalReasoner.ts:171,576` | A rule with an unread premise is `applied: false`, and `success` counts only malformed rules | none found | `LogicalResult` gains a third state | **Wrong.** Unread and false are one value today |
| R5 | `reasoners/LogicalReasoner.ts:478-494,495-512,593-596` | `not` is true over an unread operand, `implies` is vacuously true, and backward chaining negates by failure | `reasoners/LogicalReasoner.test.ts:416,427` | Only the unknown row of each truth table | **Wrong** on unread, **correct** on known values |
| R6 | `reasoners/LogicalReasoner.ts:480,497,594,596` | `not` over no operands and `implies` over fewer than two are true | `reasoners/LogicalReasoner.test.ts:416` | Malformed definitions only | **Wrong.** A malformed premise fires a rule |
| R7 | `reasoners/LogicalReasoner.ts:280-283,344` | A rule with no premises errors going forward and fires going backward | `reasoners/LogicalReasoner.test.ts:825` | That test | **Wrong.** One rule, two answers |
| R8 | `reasoners/LogicalReasoner.ts:209-242,322,397`, `reasoners/InferentialReasoner.ts:271-311,382` | Hitting the depth cap truncates derivation with `success: true` | `reasoners/LogicalReasoner.test.ts:240,261,711,722,733,751,891`, `reasoners/InferentialReasoner.test.ts:459,751` | Those tests, and a cycle becomes a refusal | **Wrong.** An unsettled derivation is no result. The visited-rule guard is separate and fine |
| R9 | `reasoners/LogicalReasoner.ts:188,254-255,305-306` | No rules gives `conclusion: false`, `success: true`, and `conclusion` is only the last rule's state | `reasoners/LogicalReasoner.test.ts:391` | That test | **Debatable.** It claims nothing true, but `validate` calls it invalid and is off by default |
| R10 | `reasoners/LogicalReasoner.ts:196,247`, `reasoners/QuantitativeReasoner.ts:155`, `reasoners/SymbolicReasoner.ts:155,186`, `reasoners/InferentialReasoner.ts:224,258,328,338,391` | A non-object rule, group, equation, or fact is skipped silently | `helpers.test.ts:296` for the sort | Ill-typed definitions only | **Wrong.** A dropped restriction is a pass |
| R11 | `constants.ts:21`, `Reason.ts:74,157` | `validate` defaults off, so an invalid definition runs | `Reason.test.ts:177` | One validation per run, and callers running invalid definitions | **Debatable.** I lean on, since R9, R13, and R21 only matter while it is off. The cost is per call |
| R12 | `reasoners/QuantitativeReasoner.ts:276-283` | An unresolved factor without `required` is dropped with a trace line only, so `sum` adds 0, `product` multiplies by 1, `average` shrinks its denominator, and `minimum` and `maximum` ignore it | `reasoners/QuantitativeReasoner.test.ts:440,929` | Every line and pass with optional factors, until declared | **Wrong.** Run: `approved` with the amount short. "Contributes 0" is true only of `sum` |
| R13 | `reasoners/QuantitativeReasoner.ts:164-167,190`, `operators/Aggregator.ts:43`, `helpers.ts:156-168` | Nothing applied gives `sum` and `average` 0 and `product` 1 with `success: true`. `minimum` and `maximum` already give `NaN` and an error | `operators/Aggregator.test.ts:34,89,135`, `helpers.test.ts:987-991`, `rater` `Rater.test.ts:555` | The `rater` test, and any definition that is purely conditional | **Wrong** in the reasoner, **correct** in the aggregator, where these are identities |
| R14 | `reasoners/QuantitativeReasoner.ts:204-207,252` | A group with no factors, or none whose checks hold, is unapplied | `reasoners/QuantitativeReasoner.test.ts:886` | Conditional groups | **Correct** when checks read false, which is authored. **Wrong** when a check is unread, by R16 |
| R15 | `reasoners/QuantitativeReasoner.ts:221-229` | A `strict` group with a missing source drops the whole group with no error | `reasoners/QuantitativeReasoner.test.ts:392,410` | Those tests read unmet checks, which stand | **Wrong** on an unread source, **correct** on unmet checks |
| R16 | `reasoners/QuantitativeReasoner.ts:264-272` | An unread factor check counts as unmet, with no error unless `required` | `reasoners/QuantitativeReasoner.test.ts:429` | Conditional factors over absent fields | **Wrong** on unread, **correct** on false |
| R17 | `types.ts:247`, `reasoners/QuantitativeReasoner.ts:269,279`, `factories.ts:964-970` | `Factor.required` is opt-in, and factories leave it off | `reasoners/QuantitativeReasoner.test.ts:419,429` | Every factory call site | **Wrong.** It is the one safe path, and it is off |
| R18 | `helpers.ts:204,209,215,217,221,231,234` | `fallback` serves five triggers: absent, wrong type, unknown table key, no matching band, no source | `reasoners/QuantitativeReasoner.test.ts:246,310,323,362,660,666,672,739,1216` | All of them | **Wrong** on wrong type and no source. **Debatable** on absent, unknown key, and no band, which an author can mean |
| R19 | `helpers.ts:209,220`, `reasoners/SymbolicReasoner.ts:139`, `contract` `parsers.ts:110-126` | Numeric strings coerce, hex, exponent, and padding included, while `Evaluator` demands a number, so one subject reads 700 in a factor and nothing at a gate | `reasoners/QuantitativeReasoner.test.ts:648`, `reasoners/SymbolicReasoner.test.ts:284` | Callers passing strings. `contract` keeps its parser, and `reason` stops using it | **Wrong.** The inconsistency alone settles it |
| R20 | `helpers.ts:216` | A lookup stringifies its key, so `1` and `'1'` collide, `true` matches `'true'`, and an object is `[object Object]` | `reasoners/QuantitativeReasoner.test.ts:316,1223` | Numeric-keyed tables | **Debatable.** Numeric keys need some form, and a declared kind settles it |
| R21 | `operators/Transformer.ts:42` | An unknown transform is a silent no-op | `operators/Transformer.test.ts:151` | Malformed definitions only | **Wrong** |
| R22 | `operators/Aggregator.ts:83`, `helpers.ts:167` | An unknown aggregation is 0 | `operators/Aggregator.test.ts:267`, `helpers.test.ts:994` | Malformed definitions only | **Wrong** |
| R23 | `operators/Aggregator.ts:45,64` | A zero total weight averages to 0, and weights of the wrong length are ignored | `operators/Aggregator.test.ts:75,155,159` | Those tests | **Debatable.** No weight is no data, like `minimum`. The length case is unreachable from the reasoner |
| R24 | `reasoners/SymbolicReasoner.ts:137-146,151,248,292`, `interpret` `helpers.ts:551` | Every numeric subject key binds and overrides `variables`, no equations is success, and an absent right operand is 0 | `reasoners/SymbolicReasoner.test.ts:158,284,330,616,812` | Those tests | **Wrong** on the absent operand. **Debatable** on the rest. An unbound variable already errors, which is **correct** |
| R25 | `helpers.ts:656-657`, `reasoners/InferentialReasoner.ts:207,249-252,313,369` | `null`, objects, and arrays make no fact, and deriving nothing is `success: true` | `reasoners/InferentialReasoner.test.ts:302,517,549,666` | Those tests | **Debatable,** and I lean correct: it reports nothing derived and claims nothing. It has no seat yet (O21) |

## `qualifier`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| Q1 | `helpers.ts:511-516` | `combineEligibilities([])` is `eligible` | `helpers.test.ts:60` | Zero-finding qualifications | **Correct** as a function once every rule was read. No restriction fired, and none was unread |
| Q2 | `helpers.ts:487-496`, `Qualifier.ts:260-268` | A rule left unread becomes a finding with `applied: false`, which has no effect on eligibility | none found | `Finding` gains a state | **Wrong.** This is where Q1 goes wrong |
| Q3 | `helpers.ts:449` | A ruling whose rule is absent from the result reads not applied, which includes a disabled rule | `helpers.test.ts:560` | `enabled: false` rules with rulings | **Debatable.** Disabling is authored, and validation catches a truly missing rule |
| Q4 | `Qualifier.ts:198-200` | No passes, a logical pass with no ruling, and a derivation nothing reads are warnings | `helpers.test.ts:639`, `program` `tests/setup.test.ts:623` | That fixture | **Correct** on no passes, which is an authored "no conditions". **Debatable** on a pass with no ruling, whose rules fire to no effect |
| Q5 | `helpers.ts:323-325` | A derived score is `result.value`, so a dropped factor reads 0 and `below 10` returns `denied` with `success: true` | none found | Falls away with R12 | **Wrong.** Run. A missing field can falsely refuse as well as falsely pass |
| Q6 | `Qualifier.ts:281` | A failed pass stops the run and reads `referral` | `Qualifier.test.ts:637` | Nothing | **Correct,** and a trap: if unread becomes `success: false`, this hides a later restriction that `Qualifier.test.ts:311` says outranks referral |
| Q7 | `helpers.ts:62` | A missing message token renders as nothing, so `Limit is ` reaches a reader | `helpers.test.ts:91` | That test | **Debatable.** Display only, and no decision moves |
| Q8 | `helpers.ts:250-255` | `any` or `none` over an empty list is skipped as a premise, while `none []` always fires, so a rule can fire with no evidence | `helpers.test.ts:508`, `reason` `operators/Evaluator.test.ts:218` | Those tests | **Debatable.** I lean invalid definition |
| Q9 | `helpers.ts:193-207` | `met` is always set, so the "not evaluated" state `Premise` documents is unreachable from a rule | `helpers.test.ts:189` covers rendering only | Premises gain the state | **Wrong.** The rendering already exists |

## `rater`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| T1 | `Rater.ts:82-84` | Rating no lines is `success: true` with no total | `Rater.test.ts:227` | That test | **Correct.** No amount is claimed, and `program` reads it as `unrated` |
| T2 | `helpers.ts:397-401` | `total` sums the lines that succeeded, beside `success: false`, and `program` hands it to the authority | `helpers.test.ts:241-243` for the sum | Consumers of a partial total | **Wrong.** A total of some lines is not the total |
| T3 | `Rater.ts:61,122` | A line's definition is never validated, so R11 applies here with no way to turn it on from `rate` | none found | R13's cases | **Debatable,** with R11 |

## `program`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| P1 | `programs/Program.ts:360-361` | The authority runs on `{ outcome }` alone, so a rule reading a subject field always reads absent, never limits, and returns `approved` | none found | Nothing valid | **Wrong.** `validate` should refuse a read outside `outcome` |
| P2 | `helpers.ts:286,292` | `outcome.total` is omitted with no rating, so a limit on it passes | `helpers.test.ts:280` | Eligibility-only programs with a `total` limit | **Wrong.** Same path as R1 |
| P3 | `helpers.ts:644-656` | An absent, `NaN`, or string aggregate value adds nothing, so a batch cap is understated and passes | `helpers.test.ts:885-893` | Sparse batches | **Wrong** where a gate reads it |
| P4 | `helpers.ts:619-621` | A missing partition and `''` share one group, and an object stringifies | `programs/Program.test.ts:921`, `guides/program.md:340` | That test | **Wrong.** Unknowns pool into a real group's cap |
| P5 | `helpers.ts:79-87` | Only reserved keys are refused, so a misspelt `licenced` is accepted and `licensed` reads absent | none found | Any subject with extra keys | **Wrong,** and it holds across the family, since no package refuses an unknown key |
| P6 | `helpers.ts:110-118` | An absent scope rates the line | `helpers.test.ts:107` | Nothing | **Correct** once unread refuses, and inherits R1 until then |
| P7 | `helpers.ts:145-162,342-350` | Eligibility-only reads `eligible`, and `approved` follows eligibility with nothing limited | `tests/setup.test.ts:623` | Nothing | **Correct.** The logic is right, and its inputs are the defect |
| P8 | `programs/Program.ts:393-396`, `helpers.ts:805-808,933` | `execute([])` is `success: true`, count 0, sums 0 | `programs/Program.test.ts:577,1022` | Those tests | **Correct.** Nothing is claimed |

## `interpret`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| I1 | `stages/Clarifier.ts:239` | A mapping without `required` never asks | `stages/Clarifier.test.ts:290` | Every recipe, until declared | **Wrong** |
| I2 | `stages/Clarifier.ts:240-241`, `constants.ts:49` | A default has confidence 1, so a required field filled by a default never asks | none found | Recipes pairing the two | **Wrong** |
| I3 | `stages/Clarifier.ts:138-151` | Defaults fill any unread field | `stages/Clarifier.test.ts:80` | Depends on the ruling's reach | **Debatable.** Correct for a declared optional, wrong for a required field |
| I4 | `stages/Clarifier.ts:107-135`, `constants.ts:46` | A previous call's value fills a field, and two unclassified intents count as one domain | `stages/Clarifier.test.ts:28,45,60` | Conversational use, which needs an explicit context | **Wrong** by default |
| I5 | `stages/Clarifier.ts:176-180`, `helpers.ts:541-556` | A computation that cannot resolve, divides by zero, or cycles leaves a gap with no question unless a required mapping names it | `stages/Clarifier.test.ts:158,209,224,242` | Those tests | **Wrong.** The gap is right, and the silence is not |
| I6 | `EntityCompiler.ts:105-121`, `constants.ts:43` | An unmatched field takes the next number at 0.7, above the 0.3 floor | `helpers.test.ts:172,210` | The terse form, `calculate loan 300000 5 30` | **Wrong** by default. Draft 3 proposed a recipe opt-in |
| I7 | `EntityCompiler.ts:26-36` | A single mapping collects every number, incidental ones included | `helpers.test.ts:93`, `integration.test.ts:96,104` | Statistics recipes | **Debatable.** I lean opt-in |
| I8 | `EntityCompiler.ts:68,80-92` | A word claims its nearest number in either direction, and fuzzy matches count | `helpers.test.ts:194` | Those tests | **Wrong.** Measured in R1 |
| I9 | `Interpret.ts:206-211` | A number no field claims vanishes, with no record | none found | Nothing | **Wrong.** An unread input with no trace |
| I10 | `helpers.ts:156-166` | `$50k` reads 50, and `-1` reads 1 | `helpers.test.ts:82` for the sign | That test | **Wrong.** Wrong values with no doubt raised |
| I11 | `Interpret.ts:306-320` | `subject` is present beside unresolved ambiguities, with `failures: []` | `Interpret.test.ts:107` | That test | **Debatable.** It is documented, and a consumer must read `ambiguities`. The model's run rule does |
| I12 | `helpers.ts:455-471`, `Interpret.ts:215` | A one-axis match scores 0.5, clears the 0.3 floor, and the first recipe wins a tie | `helpers.test.ts:259,442` | Those tests | **Wrong.** The right recipe by luck |
| I13 | `stages/Generator.ts:85-88` | Overall confidence averages defaults in at 1 | `stages/Generator.test.ts:29` for the mean | That test | **Debatable.** It reads higher the less was stated |

## `brief`

| # | Where, under `src/core` | Today | Pin | If it refuses | Mark and reason |
| --- | --- | --- | --- | --- | --- |
| B1 | `helpers.ts:1328-1342` | Every entity becomes an `extracted` given, defaults and carried values included | `helpers.test.ts:1207` | That test | **Wrong.** A default reaches an executor as a fact |
| B2 | `helpers.ts:718-719` | An open gap with no recorded assumption is runnable, with a warning | `helpers.test.ts:181` | That test | **Wrong.** An unanswered question proceeds on nothing |
| B3 | `BriefCompiler.ts:424` | An unread `output` becomes `markdown` | none found | Callers omitting it | **Debatable.** It is a deliverable format, not a fact, and the gate does not see it |
| B4 | `helpers.ts:342-375` | `overlaps`, `ungranted`, and `blocking` equal 0 hold on an empty manifest | `helpers.test.ts:208-248` | Empty manifests | **Debatable.** Nothing is granted, so little can go wrong |
| B5 | `BriefCompiler.ts:406-425` | An unread section is empty, and the gate refuses on no outcomes or proofs | `helpers.test.ts:249` | Nothing | **Correct** |
| B6 | `BriefCompiler.ts:160-161,365-380` | Refuses when the verdict is absent or false, and a contained failure adds a blocking gap | `BriefCompiler.test.ts:146` | Nothing | **Correct,** and the posture to copy |
