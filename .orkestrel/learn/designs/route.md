# The skeleton's route

The design session's ruling of 2026-11-04 on the composed model's first route, under the delegation it carried from the user. The skeleton in this repository builds to this file, and `designs/settled.md` holds the semantics underneath it.

## Build

Build the small composition: one shape, bundle validation, reader proposals, provenance, questions and validated answers, then program execution, with provider adapters outside core.

1. **Recipe.** Use an explicit validated selection when one exists. Otherwise accept `interpret`'s unique recipe only when the reader agrees. Disagreement, or `interpret` finding no recipe, asks which request applies, with "none of these" as an option.
2. **Asking.** Ask on every doubt. Asking only when the answer would change waits under § Cut.
3. **The reader's seat.** The reader is asynchronous and host-supplied, sits in this package's orchestration before final defaults and computations, and stays out of the synchronous `interpret`.
4. **What the reader may do.** The reader proposes and never decides. A contract proves a value admissible, and it does not prove that the value describes the field, so an uncorroborated value stays a proposal. Model uncertainty must not become an optional default. When readers disagree on a field, ask about that field. A validated answer resolves the field.
5. **Read fields.** Replace the static guard that requires every read field with the engine's reached-field faults. Required shape fields still block at the door, and missing information follows `incomplete` (`plan.md` O22).
6. **Superseded values.** Ask when every occurrence supporting a proposed value is explicitly superseded: an earlier number before `sorry` or `hang on`, or right after `used to be` or `used to cost`. Ask, and never substitute the rival value.

## The skeleton's rulings

The design session ruled these on 2026-11-04, on what `research/skeleton.md` found.

- **The call.** `decide` and `answer` return promises from the first build, so the reader arrives without a change to the call.
- **Three forms.** A result is decided, asked, or undecided. `undecided` carries `reasons`, for an authority's limit, a run that fails on anything but an input, and a person choosing "none of these". `submitted` on a referral stays a decision.
- **Selection.** `decide(message, { recipe })` is the explicit selection in § Build item 1. A one-recipe model selects nothing implicitly, so off-topic text still reaches "none of these", and a host that knows its decision passes `recipe`. The question names recipes, not domains.
- **The recipe form derives only.** Anything it cannot derive without guessing stays declared. If that keeps a decision above bar 1's 40 lines, the count and the lines go to the design session, which rules on the bar. No guess is added to meet it.
- **Read fields.** § Build item 5 builds no guard, because no family code holds one. Reached-field faults become questions.
- **An asked result shows what was read.** It carries each value read so far, with its provenance, in the same `basis` form as a decided result, so a host can say "I read 440 panels; what's your budget?". `answer` reads none of it back. An answer on a declared field that was not asked resolves it, because that is how a correction arrives.
- **An asked result is input.** A host or browser may hold it between calls, so it is plain JSON that crosses a contract, and `answer` derives everything again from the message and the validated answers. An edited value in it cannot decide anything.
- **An answer clears nothing it was not asked.** A latent wrong value stays visible in `basis` after answers close the question.
- **`interpret` stops carrying by default.** `family-audit-verdict.md` row 10 holds this. The model passes `history: 0` until that build lands.
- **The deletion.** Removing the regressor, `dense*`, and `app/` is the skeleton's last commit, on its own, as the user approved on 2026-11-04 (`plan.md` O28).
- **The authoring form.** The design session ruled on 2026-11-04, on M1's 62 lines, that the excess is the author saying things twice: a rule, a conclusion nobody reads, and a ruling pointing back at the rule. So this package gains a factory compiling to the family's definitions, deriving only what the author has said, and returning the same recipe the model takes today, so the model keeps one path and full definitions stay available. It holds two rule kinds, a restriction and a referral, each with its premises and message, plus `total` naming the rated field and `limit`. Roughly `createRecipe({ id, name, words, shape, rules: [createRestriction('history', [createAtom('years', 'below', 2)], 'Two years in business are required.')], total: 'amount', limit: 2000000 })`, with names under `names.md` and the `surface` rule, and an expected 25 lines to be counted. A table test proves this form and the hand-built recipe give identical results on every path. `limit` is required, and `limit: null` states no limit, so absence refuses, as the user ruled, and an author cannot forget it. If `program` cannot emit a decision without inventing a rule that reads oddly in `basis`, that goes to the design session, and `program` does not change for it. A multi-factor rating or several lines build the full definition directly, and the guide says so. No third form goes in until a recipe needs one, and no family builder changes.
  The preparation reads 26 lines for the loan's declaration, 30 with imports, and the design session ruled what it asked. `limit: null` compiles to a rule with `enabled: false`, so the raw trace says `Skipped rule "cap" (disabled)`, a true statement of what the author said, and one test proves `reasons` and `basis` never mention it. "Identical results" means status, decision, basis, questions, answers, and `reasons`, and a compiler test checks generated ids and labels separately, because whole-result equality would force guessed labels. A generated conclusion key such as `@learn:rule:history` reaches nothing a person reads, and its prefix sits in one constant, because the package's name is still the user's to pick.

## The reader's request

The bundle takes an optional host function, shaped roughly `(request: { system, user, schema }) => Promise<string>`. This package takes no provider dependency. With no function supplied, `interpret` reads alone.

- List each recipe's field names in the recipe choice list, as `- solar: Solar installation (panels, watts, budget, batteries, sun)`. The recipe rule in § Build item 1 still decides: the reader's choice counts only where it agrees with `interpret`.
- Compile the proposal schema from the shape, with every field nullable so the reader has to address it. `null` means not stated: on a required field that asks, and on an optional field it takes the default, with the `typed` check guarding that.
- Build the prompt from the shape: `Request: <name>`, then `Fields:` with `- key: description` per field, then `Message: <text>`.
- Put no examples in the system prompt. The prompt that ran reads: "You fill a JSON object from one message. For each field, copy the number the message states for that field, or give null when the message does not state one. If the message changes a value, give the current value. Do not scale, convert, calculate, or estimate a number, and do not use one number for two fields."
- Pass the output through the bundle's contract, then the exact checks `appears`, `unshared`, and `typed`. A proposed value then goes through the same door as any other value before a decision, so nothing about being proposed skips validation. A field that fails any check becomes a question.
- A reader may name a field for a number nothing anchored, and it may not overrule a doubt the law named. So a proposal whose only support carries a `following-word` or `preceding-word` refusal stays a proposal and asks, which is what § Build item 4 says of an uncorroborated value. `amount 3 миллиона` with a reply of 3 reached `decided approved` without this. A proposed value carries provenance `proposed`, and `basis` records which reader filled what.

## Measured

`research/reader.md` holds every reading behind this route and the limits to quote with them. Validate the superseded-value check on fresh data before quoting it as a result.

## Cut

Leave each of these out of the skeleton:

- a generic hypothetical engine, and asking only when the answer would change;
- automatic vocabulary fitting;
- weight fitting without independent outcome labels;
- a copy of `assign` in this package;
- competing required and default declarations;
- importing `brief` machinery only to represent contract questions.

## Report

Count wrong accepted and latent errors separately, and carry latent errors through the answer path in tests.

## Open

Run these two checks on the CPU before relying on the reader's checks:

- Whether the number reader's flags plus the shape's `min` and `max` hold the same line as `typed` without `assign`. When they do not, state what is missing, and leave `assign` where it is.
- Whether a shape's own bounds hold, because the earlier run read bounds a rule's author wrote.
