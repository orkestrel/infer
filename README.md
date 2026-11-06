# @orkestrel/learn

> Environment-agnostic TypeScript decisions from declared shapes and rules.

**Retired on 2026-11-06, and never published.** The commit `Prune the learn campaign folder` says what was kept and where it went, and `git log --all -- .orkestrel/learn/plan.md` holds the campaign's record.

Define a decision with vocabulary, an input shape, eligibility rules, a rating, and an authority. Call `createDecisionModel`, then `decide` with a message. The result contains a decision and its basis, a question, or reasons no decision could be made. Pass answers or corrections to `answer` to continue.

The model composes the Orkestrel interpretation and decision packages. An optional host reader proposes values through the same calls; exact checks and declared rules decide what can proceed. A failed reader falls back to interpretation and records its failure. Caller cancellation rejects with the signal's reason. The package takes no provider dependency and makes no claim of training or calibrated probabilities. It is unpublished. See the [learner guide](guides/learn.md) for the equipment-loan example, reader function, and result contract.

Use Node 22.18.0 or later and npm 11.6.0 or later. Install the locked dependencies with `npm ci`.

## Verify changes

Run the gates in sequence:

```sh
npm run format:check
npm run lint:check
npm run check
npm run build
npm test
npm run test:distribution
```

## Read further

See the [guide index](guides/README.md) for the public API and the directory map, and [AGENTS.md](AGENTS.md) for the Scaffold convention authority.
