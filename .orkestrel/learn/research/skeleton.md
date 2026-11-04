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
- **No Chromium path for a core-only package.** `workspace.md` gives a browser test project only to a workspace with a browser environment, and this package has none. `@orkestrel/study` has no browser face, because the browser study that ran here was this package's own `app/`. `plan.md` § Sequence holds the ruling: a throwaway measurement, comparing Chromium's answers with Node's. `@orkestrel/test` declares `playwright` only as an optional peer, so that throwaway reads it from another checkout and adds nothing to `package.json`.
