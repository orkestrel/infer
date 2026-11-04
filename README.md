# @orkestrel/learn

> Environment-agnostic TypeScript decisions from declared shapes and rules.

Define a decision with vocabulary, an input shape, eligibility rules, a rating, and an authority. Call `createDecisionModel`, then `decide` with a message. The result contains a decision and its basis, a question, or reasons no decision could be made. Pass answers or corrections to `answer` to continue.

The model composes the Orkestrel interpretation and decision packages without a language-model reader. It makes no claim of training or calibrated probabilities. The package is unpublished. See the [learner guide](guides/learn.md) for the complete equipment-loan example and result contract.

The regression API and execution-cost experiment remain in this working tree. They are separate from the decision model. The [campaign record](.orkestrel/learn/README.md) holds the experiment and its measurements.

## Run the study

You need Node 22.18.0 or later and npm 11.6.0 or later. Install the locked dependencies, build the server application, then run it. The study writes its output under `tmp/studies`:

```sh
npm ci
npm run build:app:server
npm run serve -- --output tmp/studies/node-study.json
```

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

The numerical Study comparison stays outside those chains. Run it when you change the learner:

```sh
npm run test:studies
```

## Read further

See the [guide index](guides/README.md) for the public API and the directory map, and [AGENTS.md](AGENTS.md) for the Scaffold convention authority.
