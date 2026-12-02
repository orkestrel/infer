// Seals the supplement `addenda`. S1_MODE=digests reads that every earlier set's seal still holds,
// reads the supplement's digests, its strata, and its rows, checks that no result of it exists, and
// runs `study check` over it. S1_MODE=rehearse runs its whole schedule, one `study execute` a trial,
// against a protocol server on the recorder's port, with Ollama taken out: it writes only under
// tmp/studies/s1-sets-addenda-rehearsal/, where the server appends to its own log, and repeats in
// tickets until it reports `left` 0. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/addendaSeal.test.ts
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isRecord } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import { collectStudyEvidence, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_SEALS,
	STUDY_QWEN35_SETS,
	createStudyQwen35Server,
	readStudyPort,
	readStudyQwen35Profile,
	readStudyQwen35Set,
	readStudyQwen35Strata,
} from '../../../tests/setupStudy.ts'
import { NAME } from './addenda.ts'
import { PORT, ROOT } from './serve.ts'

const MODE = process.env.S1_MODE ?? 'digests'
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')
const OUT = join(ROOT, 'tmp', 'studies', 's1-sets-addenda-rehearsal')
const BUDGET = 250_000

function runStudy(
	args: readonly string[],
): Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }> {
	return new Promise((done) =>
		execFile(
			process.execPath,
			[STUDY, ...args],
			{ cwd: ROOT, windowsHide: true, maxBuffer: 64 * 1024 * 1024 },
			(error, stdout, stderr) =>
				done({
					code: error === null ? 0 : typeof error.code === 'number' ? error.code : 1,
					stdout,
					stderr,
				}),
		),
	)
}

it(
	'reads the seals and checks the supplement',
	{ timeout: 280_000, skip: MODE !== 'digests' },
	async () => {
		for (const name of STUDY_QWEN35_SETS)
			expect((await readStudyQwen35Set(name)).digests).toEqual(STUDY_QWEN35_SEALS[name])
		const { declaration, digests, files } = await readStudyQwen35Set(NAME)
		console.log(JSON.stringify({ name: NAME, digests, scenarios: files.length - 1 }))
		const strata = readStudyQwen35Strata(declaration.rubric.criteria)
		for (const stratum of strata)
			console.log(
				JSON.stringify({
					stratum: stratum.stratum,
					main: stratum.main,
					reserve: stratum.reserve,
					control: stratum.control,
					open: stratum.open,
				}),
			)
		expect(
			strata
				.flatMap((stratum) => [
					...stratum.main,
					...stratum.reserve,
					...stratum.open,
					...stratum.control,
				])
				.toSorted(),
		).toEqual([...declaration.definition.scenarios].toSorted())
		expect(
			strata.filter((stratum) => stratum.main.length > 0 && stratum.reserve.length === 0),
		).toEqual([])
		expect(strata.flatMap((stratum) => stratum.open).toSorted()).toEqual(
			declaration.definition.scenarios.filter((id) => id.startsWith(`${NAME}-open-`)).toSorted(),
		)
		console.log(
			JSON.stringify({
				rows: declaration.scenarios.map((scenario) => {
					const input = scenario.goals[0]?.input
					const note = declaration.rubric.criteria
						.filter((criterion) => criterion.id === `${scenario.id}-recorded`)
						.map((criterion): unknown => criterion.assertion)
						.filter(isRecord)[0]
					return [
						scenario.id,
						note?.stratum,
						note?.role,
						note?.form ?? note?.cap,
						note?.picture,
						note?.of,
						isRecord(input) ? String(input.body).length : 0,
					]
				}),
				rules: declaration.rubric.criteria
					.map((criterion) => criterion.id)
					.filter((id) => id.startsWith('rule-')),
			}),
		)
		expect(existsSync(join(ROOT, 'tmp', 'studies', NAME))).toBe(false)
		const began = performance.now()
		const run = await runStudy(['check', NAME, '--profile', 'qwen35'])
		console.log(
			JSON.stringify({
				check: run.code,
				seconds: Math.round(performance.now() - began) / 1000,
				stdout: run.stdout.slice(0, 600),
				stderr: run.code === 0 ? undefined : run.stderr.slice(-3000),
			}),
		)
		expect(run.code).toBe(0)
	},
)

// One `study execute` per trial, as the recorder runs it, over the whole schedule, in tickets: a
// ticket skips every trial it already rehearsed and starts no trial its budget cannot hold.
it(
	'rehearses the supplement against a protocol server',
	{ timeout: 290_000, skip: MODE !== 'rehearse' },
	async () => {
		const began = performance.now()
		const provider = (await readStudyQwen35Profile()).provider
		if (provider === undefined) throw new Error('No provider')
		const { declaration } = await readStudyQwen35Set(NAME)
		const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
		const pending = schedule.filter((trial) => !existsSync(join(OUT, trial.id)))
		expect(await readStudyPort(PORT)).toBe(true)
		mkdirSync(OUT, { recursive: true })
		const log = join(OUT, 'server.log')
		writeFileSync(log, '')
		const server = createStudyQwen35Server({
			model: provider.model,
			digest: provider.digest.model ?? '',
			vram: 0,
			log,
		})
		await new Promise<void>((done) => server.listen(PORT, '127.0.0.1', done))
		const walls: number[] = []
		try {
			for (const trial of pending) {
				if (performance.now() - began + Math.max(25_000, ...walls) > BUDGET) break
				const out = join(OUT, trial.id)
				const started = performance.now()
				const run = await runStudy([
					'execute',
					NAME,
					'--profile',
					'qwen35',
					'--trial',
					trial.id,
					'--out',
					out,
				])
				walls.push(performance.now() - started)
				if (run.code !== 0)
					throw new Error(
						`${trial.id} exited ${run.code}: ${run.stdout.slice(0, 2000)} ${run.stderr.slice(-2000)}`,
					)
				const result = await readStudyResult(out)
				if (result.status !== 'sealed') throw new Error(`${trial.id} did not seal`)
				const statuses = Object.values(await collectStudyEvidence(result))
					.flat()
					.filter((row) => row.event === 'reply')
					.map((row) => (isRecord(row.value) ? row.value.status : null))
				expect(result.attempts.flatMap((attempt) => attempt.failure ?? [])).toEqual([])
				expect(statuses).toEqual([200])
				expect(result.manifest.identity.fixtures).toBe(STUDY_QWEN35_ADDENDA_SEALS.fixtures)
			}
		} finally {
			await new Promise<void>((done) => server.close(() => done()))
			console.log(
				JSON.stringify({
					scheduled: schedule.length,
					rehearsed: walls.length,
					left: pending.length - walls.length,
					longestSeconds: Math.round(Math.max(0, ...walls) / 100) / 10,
					ticketSeconds: Math.round((performance.now() - began) / 100) / 10,
				}),
			)
		}
	},
)
