# Ask once

M5's written contract, on paper. Nothing here is built. It takes the recipe question and the field questions into one exchange, so a person is asked once, and it closes a path where a person can decide under a recipe they never chose. The candidate comes from the floor only, with no reader.

## What it answers

- **The exposure.** `decide` chooses a recipe from a unique word, and an asked result carries it as `recipe`. `answer` trusts that field and reads under it (`DecisionModel.#answer`). So a person answering a field question decides under a recipe nobody confirmed. In the fresh batch, 15 of 21 near-domain rows hold a recipe at first read on the build before S1. The harness answers those with `none`, so no reading shows what a person's answer would do.
- **The two exchanges.** When no recipe word is named, the recipe question and the field questions are separate exchanges, because the field questions depend on the recipe.
- **The tied rule's two wrong classes.** H2 read a rule that chooses a recipe when every required field of exactly one recipe is tied by its own anchor, and that recipe has at least two required fields. Two cases decided the wrong recipe: an alias on one of two recipes sharing fields, and a two-field recipe with everyday fields, deciding on bookings. The design session ruled that rule off the route and made it this contract's candidate source. Confirmation is what makes those rows safe.

## States

| State | Where it lives | What may read it |
| --- | --- | --- |
| **Candidate** | `candidate`, on an asked result with no `recipe` | A host, to show a person. Nothing in this package reads it into a program. |
| **Confirmed** | `recipe`, on a result | The route, as today. |

`recipe` on a result means confirmed, and it means nothing else. A recipe a person hasn't confirmed is never in that field.

## Where a candidate comes from

| What the floor finds at first read, with no reader | Result today | Under this contract |
| --- | --- | --- |
| One recipe word, every required field read, nothing in doubt | decided | **Unchanged.** A person isn't asked anything, so there's no exchange to carry it. The limit below names the cost. |
| One recipe word, a question remains | asked, with `recipe` | **Asked, with `candidate` and no `recipe`.** Source `word`. Its questions sit inside the candidate. |
| No recipe word, every required field of exactly one recipe tied by its own anchor, and that recipe has at least two required fields | recipe question | **Asked, with `candidate`.** Source `fields`. It has no field questions, so the exchange is a confirmation showing what was read. |
| No recipe word, two recipes qualify | recipe question | **The no-candidate case.** |
| No recipe word, nothing qualifies | recipe question | **The no-candidate case.** |
| Two recipe words | recipe question | **The no-candidate case.** Declaring another request as its own recipe relies on this. |

A one-field recipe never qualifies by `fields`, because "2 people" alone can't say which request it is.

**The no-candidate case stays exactly as it is:** the recipe question lists the ids and `none`, `decide(message, { recipe })` selects, and the field questions follow as a second exchange. Asking once isn't possible when no recipe is proposed, and this contract doesn't guess one.

**With a reader,** `decide` behaves as it does today and proposes no candidate. The reader's choice as a candidate is a separate question, and it waits until a reader is under test again.

## Types, to agree first

H3, M5, and M7 all touch these, so they're agreed before any of them is built.

```ts
/** Names why the floor proposed a recipe: its word, or its tied fields. */
export type DecisionModelCandidateSource = 'word' | 'fields'

/** A recipe proposed for a person to confirm. Nothing reads it into a program. */
export interface DecisionModelCandidate {
	readonly recipe: string
	readonly source: DecisionModelCandidateSource
	readonly basis: readonly Entity[]
	readonly questions: readonly Ambiguity[]
}

/** A person's choice on a candidate, with answers for the recipe they chose. */
export interface DecisionModelConfirmation {
	readonly recipe: string
	readonly answers?: JSONRecord
}

export interface DecisionModelResult {
	// Every existing field stays.
	readonly candidate?: DecisionModelCandidate
}

export interface DecisionModelInterface {
	// `decide`, `answer`, and `destroy` stay.
	/** Applies a person's choice to a held candidate, scoping answers to the recipe they confirmed. */
	confirm(
		held: unknown,
		confirmation: unknown,
		options?: DecisionModelCallOptions,
	): Promise<DecisionModelResult>
}
```

An asked result with a `candidate` holds the recipe question in `questions`, so a host that doesn't know this field still asks which recipe applies and still works. Its top-level `basis` is empty and its `answers` are empty, because nothing is confirmed.

## The exchange

```ts
const first = await model.decide('I need a table, there are 5 of us')
if (first.status === 'asked' && first.candidate !== undefined) {
	// Show the candidate's name, what it read, and its questions, together.
	const next = await model.confirm(first, {
		recipe: first.candidate.recipe,
		answers: { people: 5 },
	})
}
```

| The person says | Call | Result |
| --- | --- | --- |
| Yes, and answers | `confirm(held, { recipe: candidate, answers })` | Reads under that recipe with those answers. Decided, or asked with `recipe` for what's left. |
| Yes, no answers | `confirm(held, { recipe: candidate })` | Reads under that recipe. Decided, or asked with `recipe`. |
| A different recipe | `confirm(held, { recipe: other, answers })` | **The answers are discarded, even a field both recipes declare.** Reads the other recipe with none. Decided, or asked with `recipe`, which that recipe's questions then follow. |
| None of these | `confirm(held, { recipe: 'none' })` | Undecided, with `NO_RECIPE`, as `decide` gives today. |
| An id that doesn't exist | `confirm(held, { recipe: unknown })` | Refused, as `decide` refuses it today. |

`answer` on a result with no `recipe` keeps refusing, with its sentence directing to the confirmation, and that refusal is already in `DecisionModel.#answer`.

## Invariants

Each is a test, and a review's numbered claim.

1. An asked result with a `candidate` has no `recipe`, no `decision`, no `result`, empty `answers`, and an empty top-level `basis`.
2. **No path runs a program on an unconfirmed candidate.** Building a candidate reads the floor's fields and stops. A candidate with every field read still returns asked, with no decision computed.
3. `answer` on a candidate-only held result returns undecided and reads nothing.
4. `confirm` on the candidate's recipe reads that recipe with the answers, which are validated as `answer` validates them.
5. `confirm` on another recipe reads it with no answers, including a field name both recipes declare, and the result's `answers` are empty.
6. `confirm` with `none` is undecided with `NO_RECIPE`, and it reads nothing.
7. `confirm` on a held result with no `candidate` refuses and reads nothing. A held result is untrusted input: the `candidate` is checked against the message by reading it again, and a forged candidate that isn't what the floor proposes is refused.
8. Two qualifying recipes, or two recipe words, give no `candidate`.
9. A one-field recipe never gets source `fields`.
10. A `word` candidate holds the same fields and the same refusals the asked result holds today, so a host loses nothing it can show.
11. The result crosses JSON, and its contract refuses a `candidate` of another shape.
12. Nothing in the package confirms on a person's behalf. A guide states that a host mustn't either.

## What it costs and what it can't do

- **It changes the result for a word-chosen asked row,** from `recipe` to `candidate`, with no shim. Every consumer changes in the same change, the harness included.
- **A word-chosen decided row still has no confirmation.** A wrong recipe word still decides: `reservation` chose `booking` on 58 hotel rows as declared. Declarations, read through H2's contradiction counts, are what address that, and this contract doesn't.
- **A person can confirm wrongly,** or a careless host can confirm for them. The `trip` rows are safe only if someone actually reads the question. This moves the decision to the person. It doesn't prove the person is right.
- **The no-candidate case still takes two exchanges,** and no contract can make it one without proposing a recipe.

## How it's measured, once built

A people rule, written before the read and holding no language model, stands in for the person: it confirms a candidate that's the row's true recipe and answers what it knows, says `none` on a near-domain row, and switches on a wrong candidate. Saved traces can't measure this, because they hold no such exchange.

Report, beside each other, on human rows, on the same split discipline as H1:

- Exchanges to a result, per row, against today's route.
- Wrong decisions and wrong bindings, on both denominators.
- Near-domain and off-topic rows deciding, which must read 0 when the rule says `none`.
- What changes if the rule confirms every candidate, which is the careless host. That's the cost of a person not reading, and it's reported as such.

A fix read here is read on a corpus that didn't prompt it. The 95 percent bar's redefinition as one exchange waits for this, and it's the user's.

## Decisions for the design session

1. **`confirm` as its own method, against extending `answer`.** Recommendation: its own method. `answer` means "for the recipe already held", and overloading it would make a recipe a kind of answer, with a field name that can collide. It also keeps the existing refusal as the safety.
2. **A word-chosen asked row becomes a candidate, against only `fields` rows.** Recommendation: both. The exposure above is on word-chosen rows, and closing it is half this contract's value. It's a visible change for a host, and it adds no exchange.
3. **`fields` candidates need the rule on the route only as a candidate.** The user's call on the tied rule is about deciding. This contract uses it only to propose, so it reads as no decision on that question, and it's still the user's to overrule.
