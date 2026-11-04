# The skeleton's route

The design session's ruling of 2026-11-04 on the composed model's first route, under the delegation it carried from the user. The skeleton in this repository builds to this file, and `designs/settled.md` holds the semantics underneath it. The design session holds the receipts for every figure here.

## Build

Build the small composition: one shape, bundle validation, reader proposals, provenance, questions and validated answers, then program execution, with provider adapters outside core.

1. **Recipe.** Use an explicit validated selection when one exists. Otherwise accept `interpret`'s unique recipe only when the reader agrees. Disagreement, or `interpret` finding no recipe, asks which request applies, with "none of these" as an option.
2. **Asking.** Ask on every doubt. Asking only when the answer would change waits under § Cut.
3. **The reader's seat.** The reader is asynchronous and host-supplied, sits in this package's orchestration before final defaults and computations, and stays out of the synchronous `interpret`.
4. **What the reader may do.** The reader proposes and never decides. A contract proves a value admissible, and it does not prove that the value describes the field, so an uncorroborated value stays a proposal. Model uncertainty must not become an optional default. When readers disagree on a field, ask about that field. A validated answer resolves the field.
5. **Read fields.** Replace the static guard that requires every read field with the engine's reached-field faults. Required shape fields still block at the door, and missing information follows `incomplete` (`plan.md` O22).
6. **Superseded values.** Ask when every occurrence supporting a proposed value is explicitly superseded: an earlier number before `sorry` or `hang on`, or right after `used to be` or `used to cost`. Ask, and never substitute the rival value.

## The reader's request

The bundle takes an optional host function, shaped roughly `(request: { system, user, schema }) => Promise<string>`. This package takes no provider dependency. With no function supplied, `interpret` reads alone.

- Compile the proposal schema from the shape, with every field nullable so the reader has to address it. `null` means not stated: on a required field that asks, and on an optional field it takes the default, with the `typed` check guarding that.
- Build the prompt from the shape: `Request: <name>`, then `Fields:` with `- key: description` per field, then `Message: <text>`.
- Put no examples in the system prompt. The prompt that ran reads: "You fill a JSON object from one message. For each field, copy the number the message states for that field, or give null when the message does not state one. If the message changes a value, give the current value. Do not scale, convert, calculate, or estimate a number, and do not use one number for two fields."
- Pass the output through the bundle's contract, then the exact checks `appears`, `unshared`, and `typed`, then the same bind check. A field that fails any check becomes a question. A proposed value carries provenance `proposed`, and `basis` records which reader filled what.

## Measured

Each figure is a reading on saved rows, across 1,200 messages unless it says otherwise, and each counts extraction, not decisions: the corpus recipes only sum their fields.

| Reading | Right | Questions | Wrong |
| --- | --- | --- | --- |
| Recipe rule, choices | 792 | 408 | 0 |
| Recipe rule joined with `typed` fills, subjects | 378 | 815 | 7 accepted |
| Superseded-value check, before | 547 | 621 | 32 |
| Superseded-value check, after | 547 | 628 | 25 |

Validate the superseded-value check on fresh data before quoting it as a result. Refusing an unsupported request is unmeasured.

## Cut

Leave each of these out of the skeleton:

- a generic hypothetical engine, and asking only when the answer would change;
- automatic vocabulary fitting;
- weight fitting without independent outcome labels;
- a copy of `assign` in this package;
- competing required and default declarations;
- importing `brief` machinery only to represent contract questions.

## Report

Count wrong accepted and latent errors separately. The saved scorer counts a wrong unasked field as silent even when another question blocks delivery, so carry latent errors through the answer path in tests.

Quote these limits with every figure: language-model writers only, real traffic unread by the owner's choice, truth measured as agreement with the program, and one small reader at one seed.

## Open

Run these two checks on the CPU before relying on the reader's checks:

- Whether the number reader's flags plus the shape's `min` and `max` hold the same line as `typed` without `assign`. When they do not, state what is missing, and leave `assign` where it is.
- Whether a shape's own bounds hold, because the earlier run read bounds a rule's author wrote.
