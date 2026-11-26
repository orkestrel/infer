// Records Ollama's replies to the Qwen3.5 set in short, resumable tickets, and prepares the store the
// `qwen` profile pins. Every ticket runs one dedicated CPU-only daemon, started and stopped by its
// process tree through the tracked `StudyGenerationDaemon`, and one `study execute qwen --trial` per
// scenario over the `ollama` goal alone, so each trial seals its own result under
// tmp/studies/qwen/<trial>. A ticket skips every trial a sealed result already holds, and starts no
// trial its budget cannot hold, so a later ticket resumes where this one stopped. A directory an
// interrupted execution left stays; the trial's next attempt writes <trial>-<n>. Run from learn's root:
//   QWN_MODE=prepare   prepares the store and prints the model's inventory digest
//   QWN_MODE=record    records pending trials; QWN_TRIALS=<ids,comma> limits them, QWN_BUDGET=<seconds>
//                      bounds the ticket (default 240)
//   QWN_MODE=summary   reads every sealed trial and prints each stratum's decisive positions, from
//                      Ollama's replies alone
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-seal/record.test.ts
// STUDY_OLLAMA names the Ollama binary. Learn answers nothing.
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, readdirSync } from 'node:fs'
import { createServer } from 'node:net'
import { join } from 'node:path'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { buildStudySchedule } from '@orkestrel/study'
import { collectStudyEvidence, readStudyDeclaration, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	collectStudyAgreementRows,
	countStudyAgreementDecisive,
	isStudyAgreementAssertion,
	readStudyAgreementClean,
	selectStudyAgreementScenarios,
} from '../../../studies/generation/index.ts'
import type { StudyAgreementContinuation } from '../../../studies/generation/index.ts'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'
import { STUDY_QWEN_FILE, STUDY_QWEN_SEALS } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const MODE = process.env.QWN_MODE ?? ''
const BUDGET = Number(process.env.QWN_BUDGET ?? '240') * 1000
const ONLY = (process.env.QWN_TRIALS ?? '').split(',').filter(Boolean)
const PORT = 11449
const ORIGIN = `http://127.0.0.1:${PORT}`
const STORE = join(ROOT, 'tmp', 'studies', 'qwn-seal-store')
const RESULTS = join(ROOT, 'tmp', 'studies', 'qwen')
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')
const MODEL = STUDY_QWEN_FILE.model

function readFree(): Promise<boolean> {
	return new Promise((done) => {
		const server = createServer()
		server.once('error', () => done(false))
		server.listen(PORT, '127.0.0.1', () => server.close(() => done(true)))
	})
}

function buildDaemon(): StudyGenerationDaemon {
	const executable = process.env.STUDY_OLLAMA ?? ''
	if (!existsSync(executable)) throw new Error('STUDY_OLLAMA names no Ollama executable')
	return new StudyGenerationDaemon({ executable, url: ORIGIN, store: STORE, workspace: ROOT })
}

// Reads the digest of the served model's model layer from the store's manifest.
function readLayer(): string | undefined {
	const [model = '', tag = 'latest'] = MODEL.split(':')
	const path = join(STORE, 'manifests-v2', 'ollama.com', 'library', model, tag)
	if (!existsSync(path)) return undefined
	const manifest = parseJSON(readFileSync(path, 'utf8'))
	const layers = isRecord(manifest) && isArray(manifest.layers) ? manifest.layers : []
	const layer = layers
		.filter(isRecord)
		.find((entry) => entry.mediaType === 'application/vnd.ollama.image.model')
	return isString(layer?.digest) ? layer.digest : undefined
}

function readPinned(): string {
	const profile = parseJSON(readFileSync(join(ROOT, 'studies', 'generation', 'profiles', 'qwen.json'), 'utf8'))
	const provider = isRecord(profile) && isRecord(profile.provider) ? profile.provider : undefined
	const digest = isRecord(provider?.digest) ? provider.digest.model : undefined
	if (!isString(digest)) throw new Error('The profile pins no model digest')
	return digest
}

function runStudy(args: readonly string[]): Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }> {
	return new Promise((done) =>
		execFile(process.execPath, [STUDY, ...args], { cwd: ROOT, windowsHide: true, maxBuffer: 256 * 1024 * 1024 }, (error, stdout, stderr) =>
			done({ code: error === null ? 0 : typeof error.code === 'number' ? error.code : 1, stdout, stderr }),
		),
	)
}

function listAttempts(trial: string): readonly string[] {
	if (!existsSync(RESULTS)) return []
	return readdirSync(RESULTS).filter((name) => name === trial || name.startsWith(`${trial}-try`))
}

// Reads one attempt's sealed result and what it retained, or undefined when it did not seal.
async function readAttempt(name: string) {
	try {
		const result = await readStudyResult(join(RESULTS, name))
		if (result.status !== 'sealed') return undefined
		const evidence = await collectStudyEvidence(result)
		const rows = collectStudyAgreementRows({ manifest: result.manifest, evidence }, 'learn')
		const placements = Object.values(evidence)
			.flat()
			.filter((row) => row.event === 'placement')
			.flatMap((row) => (isRecord(row.value) && isArray(row.value.models) ? row.value.models : []))
			.filter(isRecord)
		return {
			manifest: result.manifest,
			seal: result.seal.id,
			continuations: rows.continuations,
			readings: rows.readings.size,
			vram: placements.map((placement) => placement.vram),
			models: placements.map((placement) => placement.name),
		}
	} catch {
		return undefined
	}
}

async function readDone(trial: string) {
	for (const name of listAttempts(trial)) {
		const attempt = await readAttempt(name)
		if (attempt !== undefined && attempt.continuations.size === 1) return { name, ...attempt }
	}
	return undefined
}

async function readSchedule() {
	const declaration = await readStudyDeclaration(ROOT, 'qwen')
	return {
		declaration,
		schedule: buildStudySchedule(declaration.definition, declaration.scenarios),
	}
}

it('prepares the store the profile pins', { timeout: 280_000, skip: MODE !== 'prepare' }, async () => {
	expect(await readFree()).toBe(true)
	const began = performance.now()
	const [model] = await buildDaemon().prepare([{ name: MODEL, file: join(ROOT, 'tmp', 'ref', 'qwen35', 'model.gguf') }])
	console.log(JSON.stringify({ model, layer: readLayer(), seconds: (performance.now() - began) / 1000 }))
	expect(model?.blob).toBe(STUDY_QWEN_FILE.blob)
	expect(readLayer()).toBe(`sha256:${STUDY_QWEN_FILE.blob}`)
	expect(await readFree()).toBe(true)
})

it('records pending trials within the ticket’s budget', { timeout: 290_000, skip: MODE !== 'record' }, async () => {
	const began = performance.now()
	const { schedule } = await readSchedule()
	const wanted = ONLY.length === 0 ? schedule : schedule.filter((trial) => ONLY.includes(trial.id))
	expect(ONLY.length === 0 || wanted.length === ONLY.length).toBe(true)
	const pending: typeof wanted[number][] = []
	for (const trial of wanted) if ((await readDone(trial.id)) === undefined) pending.push(trial)
	console.log(JSON.stringify({ scheduled: schedule.length, wanted: wanted.length, pending: pending.length }))
	if (pending.length === 0) return
	expect(readLayer()).toBe(`sha256:${STUDY_QWEN_FILE.blob}`)
	expect(readPinned()).toBe(STUDY_QWEN_FILE.inventory)
	expect(await readFree()).toBe(true)
	mkdirSync(RESULTS, { recursive: true })
	const daemon = buildDaemon()
	const recorded: number[] = []
	try {
		const identity = await daemon.start([{ name: MODEL, digest: STUDY_QWEN_FILE.inventory }])
		console.log(JSON.stringify({ version: identity.version, pid: identity.pid, startedAfter: (performance.now() - began) / 1000 }))
		for (const trial of pending) {
			// A trial starts only while the budget holds the longest trial so far and half again.
			const room = Math.max(40_000, ...recorded.map((wall) => wall * 1.5))
			if (performance.now() - began + room > BUDGET) break
			const attempts = listAttempts(trial.id).length
			const name = attempts === 0 ? trial.id : `${trial.id}-try${attempts + 1}`
			const started = performance.now()
			const run = await runStudy(['execute', 'qwen', '--profile', 'qwen', '--trial', trial.id, '--goals', 'ollama..ollama', '--out', join(RESULTS, name)])
			const wall = performance.now() - started
			recorded.push(wall)
			if (run.code !== 0) throw new Error(`${trial.id} exited ${run.code}: ${run.stdout.slice(0, 2000)} ${run.stderr.slice(-2000)}`)
			const attempt = await readAttempt(name)
			if (attempt === undefined) throw new Error(`${trial.id} did not seal`)
			const continuation = attempt.continuations.get(trial.scenario)
			console.log(
				JSON.stringify({
					trial: trial.id,
					scenario: trial.scenario,
					out: name,
					result: attempt.manifest.id,
					seal: attempt.seal,
					fixtures: attempt.manifest.identity.fixtures,
					selection: ONLY.length === 0 ? undefined : attempt.manifest.selection,
					prompt: continuation?.prompt,
					entries: continuation?.entries.length,
					clean: readStudyAgreementClean(continuation).length,
					decisive: countStudyAgreementDecisive([trial.scenario], attempt.continuations),
					vram: attempt.vram,
					seconds: Math.round(wall / 100) / 10,
				}),
			)
			expect(attempt.manifest.identity.fixtures).toBe(STUDY_QWEN_SEALS.fixtures)
			expect(attempt.readings).toBe(0)
			expect(attempt.vram.length).toBeGreaterThan(0)
			expect(attempt.vram.every((value) => value === 0)).toBe(true)
			expect(attempt.models.every((value) => value === MODEL)).toBe(true)
		}
	} finally {
		const stopped = await daemon.stop()
		console.log(JSON.stringify({ stopped, free: await readFree(), recorded: recorded.length, left: pending.length - recorded.length, ticketSeconds: Math.round((performance.now() - began) / 100) / 10 }))
		expect(stopped).toBe(true)
	}
	expect(await readFree()).toBe(true)
})

it('reads each stratum’s decisive positions from the sealed trials', { timeout: 290_000, skip: MODE !== 'summary' }, async () => {
	const { declaration, schedule } = await readSchedule()
	const continuations = new Map<string, StudyAgreementContinuation>()
	const fixtures = new Set<string>()
	// Each identity the results carry besides the fixtures: one value each shows one build, one
	// runtime, one instrument, and one profile across the whole recording.
	const identities = new Map<string, Set<string>>()
	const vram: unknown[] = []
	const models = new Set<unknown>()
	let readings = 0
	let retried = 0
	const missing: string[] = []
	for (const trial of schedule) {
		const done = await readDone(trial.id)
		if (done === undefined) missing.push(trial.id)
		else {
			fixtures.add(done.manifest.identity.fixtures)
			for (const key of ['runtime', 'content', 'agent', 'subject', 'provider', 'instrument', 'profile'] as const)
				identities.set(key, (identities.get(key) ?? new Set()).add(done.manifest.identity[key]))
			vram.push(...done.vram)
			for (const model of done.models) models.add(model)
			readings += done.readings
			if (listAttempts(trial.id).length > 1) retried += 1
			for (const [id, continuation] of done.continuations) continuations.set(id, continuation)
		}
	}
	console.log(JSON.stringify({ scheduled: schedule.length, sealed: continuations.size, missing: missing.length, retried, readings, placements: vram.length, vram: [...new Set(vram)], models: [...models], fixtures: [...fixtures], identities: Object.fromEntries([...identities].map(([key, values]) => [key, [...values]])) }))
	expect([...fixtures]).toEqual([STUDY_QWEN_SEALS.fixtures])
	expect(readings).toBe(0)
	for (const criterion of declaration.rubric.criteria) {
		const assertion = criterion.assertion
		if (!criterion.id.endsWith('-floor') || !isStudyAgreementAssertion(assertion)) continue
		const selection = selectStudyAgreementScenarios(assertion, continuations)
		const members = [...assertion.main, ...assertion.reserve]
		// Ollama's own prompt counts and clean positions over a list: what a forced read would walk.
		const measure = (ids: readonly string[]) => ({
			members: ids.length,
			prompt: ids.reduce((sum, id) => sum + (continuations.get(id)?.prompt ?? 0), 0),
			positions: ids.reduce((sum, id) => sum + readStudyAgreementClean(continuations.get(id)).length, 0),
			decisive: countStudyAgreementDecisive(ids, continuations),
		})
		console.log(
			JSON.stringify({
				stratum: assertion.stratum,
				read: selection.scenarios.length,
				drawn: selection.scenarios.length - assertion.main.length,
				missing: selection.missing.length,
				positions: selection.positions,
				decisive: selection.decisive,
				allMembers: countStudyAgreementDecisive(members, continuations),
				merged: members.filter((id) => readStudyAgreementClean(continuations.get(id)).length < (continuations.get(id)?.entries.length ?? 0)).length,
				selected: measure(selection.scenarios),
				subset: measure(assertion.main.slice(0, 4)),
			}),
		)
	}
	// Times from this unit's own ticket journals: each trial's wall time and each ticket's duration.
	const journals = readdirSync(join(ROOT, 'tmp', 'units')).filter((name) => /^qwn-seal-(trials|record-\d+)\.jsonl$/.test(name))
	const texts = journals.map((name) => readFileSync(join(ROOT, 'tmp', 'units', name), 'utf8'))
	const trialSeconds = texts.flatMap((text) => [...text.matchAll(/^\{"trial":.*"seconds":([\d.]+)\}/gm)].map((match) => Number(match[1]))).toSorted((left, right) => left - right)
	const ticketSeconds = texts.flatMap((text) => [...text.matchAll(/^\{"stopped":true.*"ticketSeconds":([\d.]+)\}/gm)].map((match) => Number(match[1])))
	const laneSeconds = texts.flatMap((text) => [...text.matchAll(/duration_ms=(\d+)/g)].map((match) => Number(match[1]) / 1000))
	const longest = texts.flatMap((text) => [...text.matchAll(/recorded":(\d+),/g)].map((match) => Number(match[1])))
	const created: string[] = []
	for (const trial of schedule) {
		const done = await readDone(trial.id)
		if (done !== undefined) created.push(done.manifest.created)
	}
	const ordered = created.toSorted()
	console.log(
		JSON.stringify({
			journals: journals.length,
			trials: trialSeconds.length,
			trialSum: Math.round(trialSeconds.reduce((sum, value) => sum + value, 0)),
			trialLeast: trialSeconds[0],
			trialMedian: trialSeconds[Math.floor(trialSeconds.length / 2)],
			trialGreatest: trialSeconds.at(-1),
			daemonTickets: ticketSeconds.length,
			ticketGreatest: Math.max(...ticketSeconds),
			laneTickets: laneSeconds.length,
			laneSum: Math.round(laneSeconds.reduce((sum, value) => sum + value, 0)),
			laneGreatest: Math.max(...laneSeconds),
			recordedSum: longest.reduce((sum, value) => sum + value, 0),
			first: ordered[0],
			last: ordered.at(-1),
		}),
	)
})
