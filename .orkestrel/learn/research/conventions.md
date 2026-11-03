# Conventions from the Agent campaign

Advice the `@orkestrel/agent` campaign's session returned on 2026-11-03, carried as input to the design round. It grants no authority, and this package has not verified it. Every path names a file in that package's `.orkestrel/agent/`, and every O number names its `plan.md` § Rulings. Its gates read the smallest model only, so "conditional on the model" is unread there, not disproved.

## What a decision model owes Agent

- Speak `JudgeInterface`: distributions out, a `Refusal` when it cannot answer, and an `id` and `model` naming exactly what changes an answer. A retrain is a new identity and re-asks every stored judgment once, so count that cost.
- Stay deterministic and host-independent. A hydrated ledger must reproduce byte-identical selections in the browser and Node, in TypeScript with no native code.
- Honor `signal` and stay fast. The loop awaits a judge cooperatively, so a slow or deaf judge holds a cancelled run. The judge was 31.1 percent of records minutes there.
- Treat its output as data, never authority. It never writes `system`, and it never clears `ask` or `consequential`. Treat anything it reads as untrusted.
- Meet the user's bar there: "I don't want us to just guess, especially for the machinery we have built to ineffectively guess or tune to a specific default." A learned switch beats a fixed option only on a reading that survives the following rules.
- A first task candidate, which that session marks an unmeasured guess: the correction-pair question in the classifier, which is bounded, repeated, and recorded through goal 77. Its labels come from a small judge, so they are not truth.

## API shapes

| Shape | Ruling there | Source |
| --- | --- | --- |
| `JudgeQuestion` discriminated by `form` | worked | `src/core/types.ts` in `@orkestrel/agent` |
| Answers hold only a returned distribution | worked | same |
| `Refusal { missing }` lists keys and invents no probability; an id is in answers or refusals, never both | worked: abstention is a typed absence, never a low score | same |
| `Judgment` records its question, sources, state, model, and time, frozen, matched by JSON value | worked; text comparison broke on a key-sorting store | `designs/authority.md` |
| `Authority` verdicts allow, deny, or ask, with `ask` a host boolean and a `consequential` floor no rule clears | worked | `designs/authority.md` |
| A `model` identity holding fields that do not change the distribution | do not repeat: the seed cost a re-ask of 184 held judgments | O158, O164 |
| A numeric knob no reading ever named a value for | do not repeat: `correction.limit` was removed | `designs/measurement.md` |
| Any text member on a selection that can reach `system` | do not repeat | `designs/boundary.md` |
| A result named with an -ing word | do not repeat | `.claude/rules/names.md` in `@orkestrel/scaffold` |

That package has no artifact version field to offer. A restored record can keep a different member order, so never rely on bytes across a store.

## Experiment rules

- Write each gate before data, one row each with its cheapest check, promotion gate, and removal (`designs/measurement.md` § Gates). Reading a clause differently after data is an override, stated with the raw figures first.
- Default a switch off and name it for the outcome. Retire it in one commit that deletes its condition, helpers, tests, guide rows, study key, and profile.
- Keep the shipped default fixed under a study; study profiles carry pushed settings (O120, O121).
- Keep a selection honest: frozen closures with a fingerprint, paired arms from a sealed seed, noise arms, blind labelers, each gate read once.
- Run the cheapest pilot first. A labeling pilot of 129 seconds would have shown the moving tail's outcome floor before the campaign built it (O163).
- Replay one failing case before launching a gate over a shape logged as "cause unread".
- Check a cap's hole with a direct predicate, because an outcome gate cannot see it.

## Findings on winners

No arm won consistently there. Every gain was mechanical and conditional on conversation shape, and each carried a cost elsewhere: narrowing on bursts, layout on lookups, cumulative on length. Its load-selector question ended with no selector (O120, O121).

## Measurement rules

- Trust byte equality of products, selection digests, call and request counts, zero-cost forecasts, and mutation probes that name what reddens.
- Ask of each population first whether the metric can fail. A population where the default has regret near 0 sits at a floor. Report the base rate and the default's row beside each policy.
- Derive a tie band from an A/A rerun per cell, and confirm the repeat can perturb the outcome. A noise arm with products equal to the base reports 0, which means unmeasured, not quiet.
- Report regret percent with absolute regret and its denominator, because small-cost cells blow up.
- Treat one held-out session as one trajectory (`tenets.md` § Evaluation).
- Choosing among arms on one held-out set is selection: freeze the rule and read it once.
- Expect small samples to hurt. At 15 tasks there, an `improves` reading needed about 4 of 15 with no unknowns, and about 8 with 2 unknowns per arm.
- Name a text's size spread, because uniform short messages flatter anything that scales with text.
- Price a policy's overhead against the real work it protects.
