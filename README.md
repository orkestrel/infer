# @orkestrel/learn

> Portable TypeScript regression with a measured execution-cost study.

This package is a working experiment toward an environment-agnostic decision model, made and trained in TypeScript on the Orkestrel packages. The package name and the folder are provisional, and the package is unpublished.

`src/core` fits a small scalar predictor with no host dependency: linear when the hidden width is zero, otherwise one `tanh` hidden layer, frozen into a versioned JSON artifact. `app/` is its first experiment: it measures the same `@orkestrel/reason` workload inline and across two workers, fits the predictor to those timings, and compares its route choices with fixed and fitted controls on held-out workloads.

The recorded result favors always running inline: a learned policy picks the same routes and adds its own overhead. The estimates are elapsed milliseconds, not probabilities, so nothing here is a calibrated decision yet. See the [campaign record](.orkestrel/learn/README.md) for the research, the measurements, and the next step.

## Run the visual study

You need Node 22.18.0 or later and npm 11.6.0 or later. Install the locked dependencies, start the browser application, open the local URL Vite prints, and select **Start study**:

```sh
npm ci
npm run dev
```

Keep the tab visible while collecting timings, because background throttling changes the experiment. The finished study exports as JSON.

## Run the Node study

Build the server application, then run it. The study writes its output under `tmp/studies`:

```sh
npm run build:app:server
npm run serve -- --output tmp/studies/node-study.json
```

## Verify changes

Install a Chromium browser for the browser suites, then run the gates in sequence:

```sh
node node_modules/playwright/cli.js install chromium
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
