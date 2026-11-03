# @orkestrel/learn

> Portable TypeScript regression with a measured execution-cost study.

This working package trains a small predictor in JavaScript and shows what it learns. Its first application measures the same `@orkestrel/reason` workload inline and across two workers, fits a linear model and an eight-unit neural model, and compares their choices on held-out workloads.

The browser shows live measurements, training loss, predicted costs, and a policy comparison. Every plotted measurement comes from the machine running the study. The Node command runs the same experiment through `@orkestrel/worker/server`.

A separate `@orkestrel/study` comparison tests the learner against an exact curve, retains the weaker baseline, and checks a longer fit on development and reserved confirmation inputs. See the [learning comparison guide](STUDY.md) for the declared experiment, measured result, and evidence.

## Research revision

This revision adds training-only threshold and affine cost controls, per-case decisions and regret-first comparison. The public core and dependency lock are unchanged. Read [MODEL.md](MODEL.md), [PLAN.md](PLAN.md) and the [preserved report](research/deep-research-report.md).

Focused direct-source checks passed. Complete locked gates remain pending; see [reports/revision.md](reports/revision.md). Earlier verification records describe earlier source.

## Run the visual study

Use Node 22.18.0 or later and npm 11.6.0 or later. Install the locked dependencies and start the browser application:

```sh
npm ci
npm run dev
```

Open the local URL Vite prints and select **Start study**. The completed study can be exported as JSON. Keep the tab visible while collecting timings; background throttling changes the experiment.

For the compiled browser application, run these commands:

```sh
npm run build
npm run preview
```

For the equivalent Node study, run these commands:

```sh
npm run build:app:server
npm run serve -- --output tmp/studies/node-study.json
```

## Continue development

The package has one reusable core and one private application. For a continuation, start with the [handoff](HANDOFF.md) and [intent and research decisions](RESEARCH.md). See the [guide index](guides/README.md), the [learner guide](guides/learn.md), the [application guide](APPLICATION.md), and the [learning comparison guide](STUDY.md) for the API, measurement method, and evidence. See [AGENTS.md](AGENTS.md) for the installed Scaffold convention authority.

The Node example writes local output under `tmp/studies`. Preserve the delivered reports under `reports/` when collecting another session.

The project is an experiment, with no npm publication or agent routing enabled. A learned policy can lose to always running inline. The comparison uses recorded held-out timings plus measured prediction overhead; it does not establish a live scheduling improvement. See the [interpretation limits](APPLICATION.md#interpret-the-comparison) before using a result to change an agent harness.

The [original feasibility archive](reference/README.md) remains available as historical evidence. The cost study trains only on its own timing observations.

## Verify changes

The standard checks use the Scaffold toolchain. Install a Chromium browser for the browser suites, then run the checks in sequence:

```sh
node node_modules/playwright/cli.js install chromium
npm run format:check
npm run lint:check
npm run check
npm run build
npm test
npm run test:distribution
```

An existing compatible Chromium executable can be selected with the `PLAYWRIGHT_EXECUTABLE_PATH` environment variable. See the [validation guide](APPLICATION.md#verify-the-project) for focused commands and browser setup.

Run the numerical Study comparison separately when changing the learner or its experiment:

```sh
npm run test:studies
```

This suite runs after dependency installation without a browser or application build. Scaffold keeps it outside the ordinary verification chains.
