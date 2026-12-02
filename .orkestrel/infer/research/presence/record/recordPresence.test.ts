// Records Ollama's answers to step 1's sealed sets in short, resumable tickets, after the seals are
// committed. Every ticket serves the s1-sets store with one dedicated CPU-only daemon, started and
// stopped by its process tree, and runs one `study execute <set> --profile qwen35 --trial <id>` per
// pending scenario, so each trial seals its own result under tmp/studies/<set>/<trial>. A ticket skips
// every trial a sealed result already holds, and starts no trial its budget cannot hold, so a later
// ticket resumes where this one stopped. A directory an interrupted execution left stays; the trial's
// next attempt writes <trial>-try<n>. Learn answers nothing. Never rebuild dist/ while a recording is
// open. Run from learn's root, STUDY_OLLAMA naming the binary:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/record.test.ts
//   S1_MODE=record   records pending trials; S1_SETS=<set,...> limits the sets (default every set
//                    of step 1; the supplement `addenda` records only when named),
//                    S1_BUDGET=<seconds> bounds the ticket (default 250)
//   S1_MODE=summary  reads every sealed trial: identities, placements, replies' statuses, draft
//                    lines, the images floor from Ollama's replies, and each result's seal
// The daemon's whole standard error is appended to tmp/studies/s1-sets/daemon.log; each ticket
// records OLLAMA_FLASH_ATTENTION as each trial's identity row also does.
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import {
	collectStudyEvidence,
	readStudyDeclaration,
	readStudyResult,
} from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN35_ADDENDA,
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_PRESENCE,
	STUDY_QWEN35_PRESENCE_SEALS,
	STUDY_QWEN35_SEALS,
	STUDY_QWEN35_SETS,
	readStudyPort,
	readStudyQwen35Profile,
} from '../../../tests/setupStudy.ts'
import { MODEL, PORT, STORE, prepareStore, serveStore, stopStore } from './serve.ts'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const SETS = (process.env.S1_SETS ?? STUDY_QWEN35_SETS.join(',')).split(',').filter(Boolean)
const BUDGET = Number(process.env.S1_BUDGET ?? '250') * 1000
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')

// The least room, in milliseconds, a set's next trial needs before it starts: a large image's raw
// row read 69 s of model time before the seal, every other row under 10 s, and one `study execute`
// over one trial read 13 to 15 s with the daemon taken out.
const ROOM: Readonly<Record<string, number>> = Object.freeze({
	renders: 20_000,
	replies: 30_000,
	images: 110_000,
	draft: 30_000,
	penalty: 30_000,
	addenda: 30_000,
})

// The seals a recorded trial's fixtures digest is read against.
const SEALS = Object.freeze({
	...STUDY_QWEN35_SEALS,
	[STUDY_QWEN35_ADDENDA]: STUDY_QWEN35_ADDENDA_SEALS,
	[STUDY_QWEN35_PRESENCE]: STUDY_QWEN35_PRESENCE_SEALS,
})

// A trial whose reply can run to its cap also needs the cap's own time: the supplement's priced
// thinking replies generated 25 and 27 tokens a second, so 45 ms a token leaves a margin, beside 25 s
// for the execution and a model load.
const PER_TOKEN = 45
const OVERHEAD = 25_000

function runStudy(
	args: readonly string[],
): Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }> {
	return new Promise((done) =>
		execFile(
			process.execPath,
			[STUDY, ...args],
			{ cwd: ROOT, windowsHide: true, maxBuffer: 256 * 1024 * 1024 },
			(error, stdout, stderr) =>
				done({
					code: error === null ? 0 : typeof error.code === 'number' ? error.code : 1,
					stdout,
					stderr,
				}),
		),
	)
}

function listAttempts(set: string, trial: string): readonly string[] {
	const results = join(ROOT, 'tmp', 'studies', set)
	if (!existsSync(results)) return []
	return readdirSync(results).filter((name) => name === trial || name.startsWith(`${trial}-try`))
}

// Reads one attempt's sealed, complete result and what it retained, or undefined.
async function readAttempt(set: string, name: string) {
	try {
		const result = await readStudyResult(join(ROOT, 'tmp', 'studies', set, name))
		if (result.status !== 'sealed') return undefined
		if (result.attempts.some((attempt) => attempt.failure !== undefined)) return undefined
		const rows = Object.values(await collectStudyEvidence(result)).flat()
		const read = (event: string) => rows.find((row) => row.event === event)?.value
		const reply = read('reply')
		const placement = read('placement')
		return {
			name,
			result: result.manifest.id,
			seal: result.seal.id,
			identity: result.manifest.identity,
			daemon: read('identity'),
			reply: isRecord(reply) ? reply : undefined,
			vram:
				isRecord(placement) && isArray(placement.models)
					? placement.models.filter(isRecord).map((model) => model.vram)
					: [],
			draft: read('draft'),
		}
	} catch {
		return undefined
	}
}

async function readDone(set: string, trial: string) {
	for (const name of listAttempts(set, trial)) {
		const attempt = await readAttempt(set, name)
		if (attempt?.reply !== undefined) return attempt
	}
	return undefined
}

async function readPending() {
	const pending = []
	for (const set of SETS) {
		const declaration = await readStudyDeclaration(ROOT, set)
		const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
		for (const trial of schedule) {
			if ((await readDone(set, trial.id)) !== undefined) continue
			const input = declaration.scenarios.find((scenario) => scenario.id === trial.scenario)
				?.goals[0]?.input
			const body = isRecord(input) && isString(input.body) ? parseJSON(input.body) : undefined
			const options = isRecord(body) && isRecord(body.options) ? body.options : undefined
			const predict = options?.num_predict
			if (!isNumber(predict)) throw new Error(`${trial.scenario} states no cap`)
			pending.push({ set, trial, predict })
		}
	}
	return pending
}

it(
	'records pending trials within the ticket’s budget',
	{ timeout: 295_000, skip: MODE !== 'record' },
	async () => {
		const began = performance.now()
		const pending = await readPending()
		console.log(
			JSON.stringify({
				sets: SETS,
				pending: pending.length,
				flash: process.env.OLLAMA_FLASH_ATTENTION ?? null,
			}),
		)
		if (pending.length === 0) return
		expect(await readStudyPort(PORT)).toBe(true)
		// The store is created once; each trial's identity row then checks the served model's digest
		// against the profile's before its request.
		if (!existsSync(join(STORE, 'manifests-v2', 'ollama.com', 'library', ...MODEL.split(':')))) {
			const profile = await readStudyQwen35Profile()
			const [model] = await prepareStore()
			expect(model).toMatchObject({ name: MODEL, digest: profile.provider?.digest.model })
		}
		const daemon = await serveStore()
		const walls: number[] = []
		try {
			for (const { set, trial, predict } of pending) {
				const longest = Math.max(0, ...walls.slice(-4))
				const room = Math.max(ROOM[set] ?? 30_000, longest * 1.2, OVERHEAD + predict * PER_TOKEN)
				if (performance.now() - began + room > BUDGET) break
				const attempts = listAttempts(set, trial.id).length
				const name = attempts === 0 ? trial.id : `${trial.id}-try${attempts + 1}`
				mkdirSync(join(ROOT, 'tmp', 'studies', set), { recursive: true })
				const started = performance.now()
				const run = await runStudy([
					'execute',
					set,
					'--profile',
					'qwen35',
					'--trial',
					trial.id,
					'--out',
					join(ROOT, 'tmp', 'studies', set, name),
				])
				const wall = performance.now() - started
				walls.push(wall)
				if (run.code !== 0)
					throw new Error(
						`${set} ${trial.id} exited ${run.code}: ${run.stdout.slice(0, 2000)} ${run.stderr.slice(-2000)}`,
					)
				const attempt = await readAttempt(set, name)
				if (attempt === undefined) throw new Error(`${set} ${trial.id} did not seal complete`)
				const body = isRecord(attempt.reply?.body) ? attempt.reply.body : {}
				console.log(
					JSON.stringify({
						set,
						trial: trial.id,
						scenario: trial.scenario,
						result: attempt.result,
						seal: attempt.seal,
						fixtures: attempt.identity.fixtures,
						status: attempt.reply?.status,
						prompt: body.prompt_eval_count,
						eval: body.eval_count,
						reason: body.done_reason,
						vram: attempt.vram,
						draft: attempt.draft,
						seconds: Math.round(wall / 100) / 10,
					}),
				)
				expect(attempt.identity.fixtures).toBe(SEALS[set]?.fixtures)
				expect(attempt.vram.length).toBeGreaterThan(0)
				expect(attempt.vram.every((value) => value === 0)).toBe(true)
			}
		} finally {
			await stopStore(daemon)
			console.log(
				JSON.stringify({
					recorded: walls.length,
					left: pending.length - walls.length,
					ticketSeconds: Math.round((performance.now() - began) / 100) / 10,
					free: await readStudyPort(PORT),
					log: readFileSync(join(ROOT, 'tmp', 'studies', 's1-sets', 'daemon.log')).length,
				}),
			)
		}
	},
)

it(
	'reads the sealed trials of each set',
	{ timeout: 295_000, skip: MODE !== 'summary' },
	async () => {
		for (const set of SETS) {
			const declaration = await readStudyDeclaration(ROOT, set)
			const schedule = buildStudySchedule(declaration.definition, declaration.scenarios)
			const done = []
			for (const trial of schedule) {
				const attempt = await readDone(set, trial.id)
				if (attempt !== undefined) done.push({ trial, attempt })
			}
			const decisive = done.map(({ trial, attempt }) => {
				const body = isRecord(attempt.reply?.body) ? attempt.reply.body : {}
				const entries = isArray(body.logprobs) ? body.logprobs.filter(isRecord) : []
				return {
					scenario: trial.scenario,
					decisive: entries.filter((entry) => {
						const [first, second] = isArray(entry.top_logprobs) ? entry.top_logprobs : []
						return (
							isRecord(first) &&
							isRecord(second) &&
							Number(first.logprob) - Number(second.logprob) >= 1
						)
					}).length,
				}
			})
			const main = declaration.rubric.criteria
				.map((criterion): unknown => criterion.assertion)
				.filter(isRecord)
				.filter((assertion) => assertion.rule === 'stratum')
				.flatMap((assertion) => (isArray(assertion.main) ? assertion.main.filter(isString) : []))
			console.log(
				JSON.stringify({
					set,
					scheduled: schedule.length,
					sealed: done.length,
					missing: schedule
						.filter((trial) => !done.some((entry) => entry.trial.id === trial.id))
						.map((trial) => trial.id),
					identities: Object.fromEntries(
						(
							[
								'runtime',
								'content',
								'agent',
								'subject',
								'provider',
								'instrument',
								'profile',
								'fixtures',
							] as const
						).map((key) => [key, [...new Set(done.map((entry) => entry.attempt.identity[key]))]]),
					),
					daemon: [...new Set(done.map((entry) => JSON.stringify(entry.attempt.daemon)))],
					statuses: Object.fromEntries(
						done
							.filter((entry) => entry.attempt.reply?.status !== 200)
							.map((entry) => [entry.trial.scenario, entry.attempt.reply?.status]),
					),
					vram: [...new Set(done.flatMap((entry) => entry.attempt.vram))],
					mainDecisive: decisive
						.filter((row) => main.includes(row.scenario))
						.reduce((sum, row) => sum + row.decisive, 0),
					seals: Object.fromEntries(
						done.map((entry) => [entry.trial.scenario, entry.attempt.seal]),
					),
				}),
			)
		}
	},
)
