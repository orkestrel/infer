# One real decision through the family

What a scratch run found on 2026-11-04, on the family's local builds at `contract` `4dff475`, `reason` `2e93149`, `qualifier` `a2fc74e`, `rater` `ec9e642`, `interpret` `0e776fd`, and `program` `11033b8`, before any of M1's code. One decision: an equipment loan with a shape of four fields, a qualifier with two rulings, one rated line, and an authority. No reader, and one decision is no population, so nothing here measures a bar.

## What held

| Message states | Family's answer |
| --- | --- |
| Every required field | `eligible`, `approved`, total present |
| A value a ruling refuses | `ineligible`, `denied` |
| No value for a required field | no subject, and a question on that field. Answering it through `createClarifier` and `createGenerator` gives `approved` or `denied` by the value |
| An answer the shape refuses, `-3` for a minimum of 0 | the door asks again on that field, with the fault |
| No value for an optional field a reached rule reads | `incomplete`, no decision, and a `missing` fault naming the field. Answering it decides |

`designs/route.md` § Build item 5 needs no code of its own, because no family code holds a static guard requiring every read field. `program` already answers through the engine's reached-field faults, so the model turns those faults into questions.

The run took about 1.9 ms per message with no reader, on Node, over 200 repeats of one message.

## What the sketch in § Sequence meets

- **A reused `interpret` carries values between messages.** By default one instance keeps 16 prior interpretations, and fills an unstated field from an earlier message in the same domain with provenance `carried` and no question. A message stating no `years` took `years: 5` from the message before it, and `program` approved it. `history: 0` stops this, proven on the same messages, so the model takes it. The corpus readings are clean, because their scorers build a fresh instance per message.
- **Neither decided nor asked.** An authority's `limit` gives `eligible`, `success: true`, no `decision`, and no fault, so there is nothing to ask and no decision to return. A run that fails on anything but an input, and a person choosing "none of these", land in the same place. The result needs a third form.
- **`decide` cannot stay synchronous.** `interpret` and `program.execute` are synchronous, and `designs/route.md` § Build item 3 makes the reader asynchronous. Bar 1 wants the same call with a reader and without one, so the call returns a promise from M1 or breaks at M2.
- **A recipe's selection has no way in.** `interpret(text)` takes only the text. `matchRecipe` needs a domain word in the message, so even an instance holding one recipe says `NO_RECIPE`, and its question names domains, not recipes. The public stages do honor a selection: `scanNumbers`, `assignEntities`, `findUnclaimedNumbers`, then `clarify` and `generate`. `assignEntities`'s signature is moving under `family-audit-verdict.md` row 9.
- **The answer to "which request" is no field.** It re-enters with a selection rather than going through an answer of `{ field: value }`.
- **A decision takes 61 formatted lines today.** Bar 1 says under 40. The family's builders need a shape, the rules, the rulings, a rating, a program, an authority of one rule at least, and an `interpret` recipe with a mapping per field, a `definition` the model never runs, and domain words that sit in the extractor and not in the recipe. Reaching the bar means this package's recipe form derives those, and M1 measures it.
- **No browser run.** The sketch asked for Chromium, and `workspace.md` gives a browser test project only to a workspace with a browser environment. The user ruled it out (`plan.md` O29): the package is environment agnostic, so it lives in core, and a browser or server face appears only at a seam that truly needs one.

## Comparing an import's cost on a loaded host

A number from another moment can't say what a change cost. `reason` read 37.57 ms on the new `contract`, past a 35 ms line set earlier against a 33.5 ms baseline, and that looked like a regression from the change. Run side by side, 25 interleaved fresh processes per row in one lane ticket, with the same `reason` build, so host load falls on each row alike:

| Target | Median | Min | Max |
| --- | --- | --- | --- |
| `reason`, old `contract` `4dff475` | 35.78 ms | 34.50 | 57.50 |
| `reason`, new `contract` `32b987b` | 36.68 ms | 35.30 | 48.71 |
| `contract` `4dff475` alone | 10.03 ms | 9.53 | 17.05 |
| `contract` `32b987b` alone | 10.12 ms | 9.66 | 12.90 |

The change adds about 0.9 ms, 2.5 percent. The old build reads 35.78 ms on this host today, so the line was calibrated on a quieter moment, and the first reading's rise was mostly host load. The method, for the debrief's record under `plan.md` O32: on a loaded host, compare builds interleaved in one ticket, and don't compare against a number from another moment.

## Reading the recipe with nothing else

Bar 1's second half, read on `learn` `8d4ac62`. A fresh reader on another engine got the 30 lines of the loan's declaration and six messages, with no file and no guide, and said what each returns. It reached the right direction on all six: approved at 80 percent, denied at 85 percent twice, sent for review at 75 percent, asks for collateral at 65 percent, and, on an amount past the limit, "can't decide or declined" at 45 percent, where the model returned `undecided`. The design session read bar 1 as met.

It named three things it had to guess, which the guide now states: what `total` and `limit` mean and what a breach returns, what a missing optional field does inside a rule, and the outcome vocabulary, including what happens when nothing is met.

**A leak test must read what a person reads.** The sixth answer read `The authority limit "cap" applies.`, and the author never wrote `cap`. The form's brief forbade a generated key reaching a person, and its test checked for the key's prefix, so it passed. The reader found it in one run. `createRecipe` now gives its limit a sentence. For the debrief's record under `plan.md` O32: state such a test as what appears in the text a person reads, not as the absence of one known string.
