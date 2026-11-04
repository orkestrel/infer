# Test learning with Study

Moved unchanged from commit `87a6463`. Its status sentences and links describe that commit; `plan.md` § State holds the state. The study files left in `a6a25c4`, so its run instructions and implementation rows describe that commit's parent, `bcf4813`, and M3 restores them from there for the model (`plan.md` O31). It stays as M3's prior art.

> Research revision: the Study harness and preserved evidence below are unchanged. Prior execution is historical, not a rerun. Added baseline proofs belong to the ordinary application helper suite. Current checks are in [reports/revision.md](reports/revision.md); future placement Study arms are in [PLAN.md](PLAN.md).

The `@orkestrel/study` comparison tests whether additional fitting improves the actual learner on withheld inputs, while checking that JSON restoration preserves its predictions. The recorded comparison exposed a limit in the earlier single-query test: the 220-epoch model misses the declared error tolerance on a broader population. One fixed 880-epoch candidate passes both the development population and a separately reserved confirmation population.

This comparison uses a small analytic curve so that correctness has an exact target. The browser execution-cost experiment remains available through `npm run dev`; see the [application guide](APPLICATION.md) for that workload and its visual controls.

## Run the comparison

After `npm ci`, run the dedicated suite:

```sh
npm run test:studies
```

The command runs the actual TypeScript learner, writes native Study evidence into a temporary directory, seals and reopens it, grades the retained observations, checks the expected outcomes, and removes the temporary directory. It needs no browser, model download, external model service, or built application. An ordinary passing test means that the whole comparison behaved as declared; it does not mean that every arm learned successfully.

The pure grading checks run with the standard setup suite:

```sh
npm run test:setup
```

Scaffold keeps `test:studies` outside `test`, `check`, `build`, and `prepublishOnly`. Run it explicitly when changing the learner, the fixture, or the study harness. `@orkestrel/study` is a development dependency; the published learner and visual application gain no Study runtime dependency.

## Read the declared experiment

The comparison fixes these settings before execution:

| Setting             | Value                                                         |
| ------------------- | ------------------------------------------------------------- |
| Target curve        | `2 * Math.tanh(1.4 * x - 0.3) + 0.5`                          |
| Training inputs     | 9 values from -2 through 2 in increments of 0.5               |
| Architecture        | 1 input, 4 tanh units, 1 output; 13 parameters                |
| Initial arm         | Actual epoch-zero artifact, before any fitting update         |
| Baseline arm        | 220 epochs                                                    |
| Trained arm         | 880 epochs                                                    |
| Shared options      | Rate 0.05, seed 12, decay 0                                   |
| Development inputs  | -1.75, -0.75, 0.25, 1.25                                      |
| Confirmation inputs | -1.25, -0.25, 0.75, 1.75                                      |
| Accuracy criterion  | Every absolute output error in the population is at most 0.15 |
| Schedule            | Initial, baseline, trained; one repetition, no retries        |

The development inputs revealed the baseline's limitation and informed the longer fit. The confirmation inputs were reserved before that candidate ran. Neither population overlaps the training inputs. Execution receives the combined withheld inputs; only the rubric contains population membership and expected outputs.

The comparison changes only the epoch count. The 880-epoch candidate is one bounded refinement, with no search over learning rate, architecture, seed, or tolerance. The existing fast unit test still checks its narrower 220-epoch example at input 0.25. The Study comparison adds evidence about the broader populations.

## Interpret the recorded result

The following values come from the retained native evidence and assessment in [regression-study-evidence.tar.gz](reports/regression-study-evidence.tar.gz). The [native Study report](reports/regression-study-report.json) contains the result identity, complete arm scores, and operational counts.

| Arm        | Final training loss | Largest development error | Largest confirmation error | Accuracy              |
| ---------- | ------------------- | ------------------------- | -------------------------- | --------------------- |
| Initial    | 1.020438            | 2.750727                  | 3.093047                   | Both populations fail |
| 220 epochs | 0.007666            | 0.234574                  | 0.345481                   | Both populations fail |
| 880 epochs | 0.001506            | 0.099019                  | 0.144223                   | Both populations pass |

Training loss is the learner's normalized mean half-squared loss. The error columns are absolute differences in the curve's output units. These quantities use different scales.

The baseline misses the threshold on 3 of 4 development inputs and 2 of 4 confirmation inputs. The longer fit passes all 8 withheld inputs. All three arms pass exact artifact/prediction restoration and the complete-evidence criterion. The native report therefore gives the initial and baseline arms 2 achieved criteria out of 4, and the trained arm 4 out of 4. Those fractions count distinct criteria; they are not prediction-accuracy percentages or confidence estimates.

The candidate's largest confirmation error, 0.144223, is close to the 0.15 limit. One deterministic curve and one seed establish a reproducible mechanism result. They do not establish broad regression accuracy, replicated training quality, mobile latency, or a scheduling improvement. The earlier cost reports still favor the always-inline baseline for their recorded workload.

## Follow the implementation

The integration uses the existing Orkestrel packages at their own boundaries:

| File or package                    | Responsibility                                                                             |
| ---------------------------------- | ------------------------------------------------------------------------------------------ |
| `tests/setupStudy.ts`              | Declared fixture, native driver/session, separate grader, and execution/assessment helpers |
| `tests/studies/regression.test.ts` | Full comparison through actual training, saved evidence, restoration, and native scores    |
| `tests/setupStudy.test.ts`         | Wrong predictions, missing evidence, broken restoration, and incomplete observations       |
| `@orkestrel/study`                 | Schedule, bounded goal execution, evidence custody, grading, and report calculation        |
| `@orkestrel/contract`              | Runtime value checks and canonical data comparison                                         |
| `@orkestrel/test`                  | Scratch-directory ownership, iterator collection, and cooperative delay                    |

Each arm opens isolated learner state and executes `fit`, `predict`, then `restore`. The four criteria check development accuracy, confirmation accuracy, restoration, and complete evidence. The complete-evidence criterion covers the fit goal and the full retained goal horizon. An absent attempt or required evidence produces `unknown`, rather than a successful grade.

The profile declares cooperative request/goal limits of 5 seconds, trial limits of 15 seconds, and a series limit of 30 seconds. It also declares finite byte and call/token allowances required by Study's bounds contract. This driver makes no model calls and records no fabricated model usage. These are in-process cooperative limits, without a separate process supervisor.

Study fingerprints actual source, dependency, harness, fixture, and profile bytes, verifies the inspected inventories after execution, and seals the evidence before grading. The manifest explicitly identifies this as an in-process source study. The hashes provide provenance; they do not turn the run into captured-byte execution, process isolation, or portable replay.

## Preserve a run or continue the fixture

The reusable helpers are `executeRegressionStudy(directory, signal)` and `assessRegressionStudy(result)` in the test harness. The caller supplies an absent output directory beneath an existing parent. The first helper returns a reopened native sealed result; the second writes and reopens the native assessment. Use Study's `computeStudyReport(result, REGRESSION_STUDY_RUBRIC, assessment)` function for a machine-readable report. The on-demand test demonstrates the complete call sequence.

The delivered evidence archive preserves the native manifest, attempts, JSONL observations, seal, rubric, and assessment without formatting their sealed bytes. Its result identifier is `26c08cb6-2f12-4acc-8855-df209f6d173a`. The readable JSON report sits beside that archive. Runtime dependencies, generated applications, and installed packages are absent from this evidence archive.

## Retain a fresh study

For a run that remains on disk, create a local test under the runtime probe directory with the following content. This uses the existing source aliases through Scaffold's probe project and keeps each run in its own directory:

```ts
import { computeStudyReport } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
	REGRESSION_STUDY_RUBRIC,
	assessRegressionStudy,
	executeRegressionStudy,
} from '../../tests/setupStudy.js'

it('retains a complete numerical study', async () => {
	await mkdir('tmp/studies', { recursive: true })
	const directory = await mkdtemp('tmp/studies/regression-')
	const result = await executeRegressionStudy(
		join(directory, 'result'),
		new AbortController().signal,
	)
	const assessment = await assessRegressionStudy(result)
	const report = computeStudyReport(result, REGRESSION_STUDY_RUBRIC, assessment)
	await writeFile(join(directory, 'report.json'), `${JSON.stringify(report, null, 2)}\n`)
	expect(result.status).toBe('sealed')
	expect(assessment.judgments).toHaveLength(12)
	console.log('Retained study:', directory)
}, 30_000)
```

After saving that file, run it from the project root:

```sh
npm run test:probe -- tmp/probes/retain-study.test.ts
```

The command prints the retained directory. It contains `result/` with the native execution and grading files, plus `report.json` with the readable native report. Preserve that directory or archive it under a distinct evidence name before cleaning the temporary directory. Keep sealed JSON and JSONL bytes unchanged. The delivered evidence under `reports/` remains a separate recorded run.

After retaining the result, remove the temporary probe while leaving its evidence directory available:

```sh
node -e "require('node:fs').rmSync('tmp/probes/retain-study.test.ts')"
```

## Continue the fixture

For another refinement, declare the candidate and reserve its confirmation inputs before running it. Preserve failed controls and record the decision that used development evidence. Test a different curve or a real Orkestrel workload before widening the learner's claims. Keep the browser cost model's own workload, architecture, and epoch settings separate from this numerical fixture.
