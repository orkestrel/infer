// Records Ollama's replies on `qwen3.5:4b-q4_K_M` in short, resumable tickets. Every ticket runs one
// dedicated CPU-only daemon over the store the `qwen4b` profile pins, started and stopped by its
// process tree through the tracked `StudyGenerationDaemon`, and one `study execute <study> --trial`
// per scenario over the `ollama` goal alone, so each trial seals its own result under
// tmp/studies/<out>/<trial>. A ticket skips every trial a sealed result already holds, and starts no
// trial its budget cannot hold, so a later ticket resumes where this one stopped. A directory an
// interrupted execution left stays; the trial's next attempt writes <trial>-try<n>. Learn answers
// nothing. Run from learn's root:
//   QWB_MODE=record    records pending trials; QWB_TRIALS=<ids,comma> limits them, QWB_BUDGET=<seconds>
//                      bounds the ticket (default 240), QWB_ROOM=<seconds> is the least room a trial
//                      needs before it starts (default 90)
//   QWB_MODE=summary   reads every sealed trial and prints the stratum's decisive positions, from
//                      Ollama's replies alone
//   QWB_STUDY=qwen     prices trials on the 0.8B set's declaration instead, writing under
//                      tmp/studies/s1-seal-price (default `qwen4b`, writing under tmp/studies/qwen4b)
// The price read before the seal (2026-11-28): `r1-s8-a1,r1-s16-a1` with QWB_STUDY=qwen took 23.2 s
// and 41.0 s, so record with QWB_ROOM=65.
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-seal/record.test.ts
// STUDY_OLLAMA names the Ollama binary.
import type { StudyAgreementContinuation } from '../../../studies/generation/index.ts'
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, readdirSync } from 'node:fs'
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
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'
import {
	STUDY_QWEN4B_FILE,
	STUDY_QWEN4B_SEALS,
	STUDY_QWEN_SEALS,
	readStudyPort,
	readStudyProfile,
} from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const MODE = process.env.QWB_MODE ?? ''
const STUDY_NAME = process.env.QWB_STUDY ?? 'qwen4b'
const BUDGET = Number(process.env.QWB_BUDGET ?? '240') * 1000
const ROOM = Number(process.env.QWB_ROOM ?? '90') * 1000
const ONLY = (process.env.QWB_TRIALS ?? '').split(',').filter(Boolean)
const PORT = 11451
const ORIGIN = `http://127.0.0.1:${PORT}`
const STORE = join(ROOT, 'tmp', 'studies', 'qwen4b-store')
const RESULTS = join(ROOT, 'tmp', 'studies', STUDY_NAME === 'qwen4b' ? 'qwen4b' : 's1-seal-price')
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')
const MODEL = STUDY_QWEN4B_FILE.model
// The fixtures digest every result of the executed declaration must carry.
const SEAL = (STUDY_NAME === 'qwen' ? STUDY_QWEN_SEALS : STUDY_QWEN4B_SEALS).fixtures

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
	const declaration = await readStudyDeclaration(ROOT, STUDY_NAME)
	return {
		declaration,
		schedule: buildStudySchedule(declaration.definition, declaration.scenarios),
	}
}

it('records pending trials within the ticket’s budget', { timeout: 290_000, skip: MODE !== 'record' }, async () => {
	const began = performance.now()
	const { schedule } = await readSchedule()
	const wanted = ONLY.length === 0 ? schedule : schedule.filter((trial) => ONLY.includes(trial.id))
	expect(ONLY.length === 0 || wanted.length === ONLY.length).toBe(true)
	const checked = await Promise.all(
		wanted.map(async (trial) => ({ trial, done: await readDone(trial.id) })),
	)
	const pending = checked.filter((entry) => entry.done === undefined).map((entry) => entry.trial)
	console.log(JSON.stringify({ scheduled: schedule.length, wanted: wanted.length, pending: pending.length }))
	if (pending.length === 0) return
	expect(readLayer()).toBe(`sha256:${STUDY_QWEN4B_FILE.blob}`)
	const pinned = (await readStudyProfile(STUDY_QWEN4B_FILE.profile)).provider?.digest.model ?? ''
	expect(pinned).toBe(STUDY_QWEN4B_FILE.inventory)
	expect(await readStudyPort(PORT)).toBe(true)
	mkdirSync(RESULTS, { recursive: true })
	const daemon = buildDaemon()
	const recorded: number[] = []
	try {
		const identity = await daemon.start([{ name: MODEL, digest: pinned }])
		console.log(
			JSON.stringify({
				version: identity.version,
				pid: identity.pid,
				startedAfter: Math.round((performance.now() - began) / 100) / 10,
			}),
		)
		for (const trial of pending) {
			// A trial starts only while the budget holds the room it needs: the stated least room, or
			// half again the longest trial this ticket recorded.
			const room = Math.max(ROOM, ...recorded.map((wall) => wall * 1.5))
			if (performance.now() - began + room > BUDGET) break
			const attempts = listAttempts(trial.id).length
			const name = attempts === 0 ? trial.id : `${trial.id}-try${attempts + 1}`
			const started = performance.now()
			const run = await runStudy([
				'execute',
				STUDY_NAME,
				'--profile',
				'qwen4b',
				'--trial',
				trial.id,
				'--goals',
				'ollama..ollama',
				'--out',
				join(RESULTS, name),
			])
			const wall = performance.now() - started
			recorded.push(wall)
			if (run.code !== 0)
				throw new Error(`${trial.id} exited ${run.code}: ${run.stdout.slice(0, 2000)} ${run.stderr.slice(-2000)}`)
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
					prompt: continuation?.prompt,
					entries: continuation?.entries.length,
					reason: continuation?.reason,
					clean: readStudyAgreementClean(continuation).length,
					decisive: countStudyAgreementDecisive([trial.scenario], attempt.continuations),
					vram: attempt.vram,
					seconds: Math.round(wall / 100) / 10,
				}),
			)
			expect(attempt.manifest.identity.fixtures).toBe(SEAL)
			expect(attempt.readings).toBe(0)
			expect(attempt.vram.length).toBeGreaterThan(0)
			expect(attempt.vram.every((value) => value === 0)).toBe(true)
			expect(attempt.models.every((value) => value === MODEL)).toBe(true)
		}
	} finally {
		const stopped = await daemon.stop()
		console.log(
			JSON.stringify({
				stopped,
				free: await readStudyPort(PORT),
				recorded: recorded.length,
				left: pending.length - recorded.length,
				ticketSeconds: Math.round((performance.now() - began) / 100) / 10,
			}),
		)
		expect(stopped).toBe(true)
	}
	expect(await readStudyPort(PORT)).toBe(true)
})

it('reads the stratum’s decisive positions from the sealed trials', { timeout: 290_000, skip: MODE !== 'summary' }, async () => {
	const { declaration, schedule } = await readSchedule()
	const checked = await Promise.all(
		schedule.map(async (trial) => ({ trial, done: await readDone(trial.id) })),
	)
	const sealed = checked.flatMap((entry) => (entry.done === undefined ? [] : [entry.done]))
	const continuations = new Map<string, StudyAgreementContinuation>(
		sealed.flatMap((done) => [...done.continuations]),
	)
	// Each identity the results carry besides the fixtures: one value each shows one build, one
	// runtime, one instrument, and one profile across the whole recording.
	const identities = Object.fromEntries(
		(['runtime', 'content', 'agent', 'subject', 'provider', 'instrument', 'profile'] as const).map(
			(key) => [key, [...new Set(sealed.map((done) => done.manifest.identity[key]))]],
		),
	)
	console.log(
		JSON.stringify({
			scheduled: schedule.length,
			sealed: sealed.length,
			missing: checked.filter((entry) => entry.done === undefined).map((entry) => entry.trial.id),
			readings: sealed.reduce((sum, done) => sum + done.readings, 0),
			vram: [...new Set(sealed.flatMap((done) => done.vram))],
			models: [...new Set(sealed.flatMap((done) => done.models))],
			fixtures: [...new Set(sealed.map((done) => done.manifest.identity.fixtures))],
			identities,
		}),
	)
	expect([...new Set(sealed.map((done) => done.manifest.identity.fixtures))]).toEqual([SEAL])
	for (const criterion of declaration.rubric.criteria) {
		const assertion = criterion.assertion
		if (!criterion.id.endsWith('-floor') || !isStudyAgreementAssertion(assertion)) continue
		const selection = selectStudyAgreementScenarios(assertion, continuations)
		const members = [...assertion.main, ...assertion.reserve]
		console.log(
			JSON.stringify({
				stratum: assertion.stratum,
				read: selection.scenarios.length,
				drawn: selection.scenarios.length - assertion.main.length,
				missing: selection.missing,
				positions: selection.positions,
				decisive: selection.decisive,
				allMembers: countStudyAgreementDecisive(members, continuations),
				merged: members.filter(
					(id) =>
						readStudyAgreementClean(continuations.get(id)).length <
						(continuations.get(id)?.entries.length ?? 0),
				).length,
				prompt: selection.scenarios.reduce((sum, id) => sum + (continuations.get(id)?.prompt ?? 0), 0),
			}),
		)
	}
})
