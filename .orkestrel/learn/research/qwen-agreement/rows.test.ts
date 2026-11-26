// Computes learn's forced rows over the committed Qwen3.5 replay, in the strict mode on 15 Node
// workers, in resumable pieces. Each scenario's read is written to
// tmp/probes/qwn-agree/pieces/<arm>/<id>.json as soon as it ends, so a later ticket, or a ticket the
// lane ended, resumes. The probe compares no pick with Ollama's token and computes no agreement.
//   QWN_MODE=read   QWN_ARM=clean|flipped   QWN_BUDGET=<seconds>   QWN_LONG=skip (the window stop)
//   QWN_MODE=merge  writes tmp/probes/qwn-agree/rows.json and prints each arm's rows digest
// Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-agree/rows.test.ts
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { computeTopK, createBackbone, createThreadExecutor, MemorySource, readGGUFHeader } from '@src/core'
import { createNodeThreadHost } from '@src/server'
import {
	STUDY_AGREEMENT_STRATA,
	StudyAgreementReader,
	isStudyAgreementReading,
	parseStudyAgreementReplay,
	readStudyAgreementClean,
	readStudyGenerationSettings,
	selectStudyAgreementScenarios,
} from '../../../studies/generation/index.ts'
import type { StudyAgreementReading, StudyAgreementReplay } from '../../../studies/generation/index.ts'
import { QWEN35_DIGEST, QWEN35_ROOT } from '../../../tests/setupServer.ts'
import {
	STUDY_QWEN_TENSOR,
	computeStudyRowsDigest,
	flipStudyByte,
	flipStudyScales,
	readStudyProfile,
	scanStudyFault,
} from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const MODE = process.env.QWN_MODE ?? ''
const ARM = process.env.QWN_ARM ?? 'clean'
const BUDGET = Number(process.env.QWN_BUDGET ?? '235') * 1000
const SKIP_LONG = process.env.QWN_LONG === 'skip'
const HOME = join(ROOT, 'tmp', 'probes', 'qwn-agree')
const ARMS = ['clean', 'flipped'] as const

async function readReplay(): Promise<StudyAgreementReplay> {
	const replay = parseStudyAgreementReplay(await readFile(join(ROOT, 'tests', 'service', 'fixtures', 'qwen.json'), 'utf8'))
	if (replay === undefined) throw new Error('The fixture holds no replay')
	return replay
}

// The scenarios an arm reads, each with its stratum: the reserve rule's selection over the clean
// arm's criteria, or the control subset's for the flipped arm. In stratum order, long last.
function selectScenarios(replay: StudyAgreementReplay, arm: string): ReadonlyArray<readonly [string, string]> {
	const criteria = replay.recording.criteria.filter((criterion) => arm === 'clean' || criterion.id.endsWith('-subset'))
	const found = new Map<string, string>()
	for (const stratum of STUDY_AGREEMENT_STRATA)
		for (const criterion of criteria.filter((entry) => entry.assertion.stratum === stratum))
			for (const id of selectStudyAgreementScenarios(criterion.assertion, replay.recording.continuations).scenarios)
				found.set(id, stratum)
	return [...found]
}

function countForwards(replay: StudyAgreementReplay, id: string): number {
	const continuation = replay.recording.continuations.get(id)
	return (continuation?.prompt ?? 0) + readStudyAgreementClean(continuation).length
}

function readPiece(arm: string, id: string) {
	const path = join(HOME, 'pieces', arm, `${id}.json`)
	if (!existsSync(path)) return undefined
	const value = parseJSON(readFileSync(path, 'utf8'))
	if (!isRecord(value) || !isNumber(value.forwards) || !isNumber(value.milliseconds) || !isString(value.digest))
		throw new Error(`${path} is malformed`)
	const reading: StudyAgreementReading | undefined = isStudyAgreementReading(value.reading) ? value.reading : undefined
	if (reading === undefined && !isString(value.fault)) throw new Error(`${path} holds no reading and no fault`)
	return { forwards: value.forwards, milliseconds: value.milliseconds, digest: value.digest, reading }
}

it(`reads pending ${ARM} rows within the ticket's budget`, { timeout: 285_000, skip: MODE !== 'read' }, async () => {
	const began = performance.now()
	const replay = await readReplay()
	const selected = selectScenarios(replay, ARM)
	const pending = selected.filter(([id, stratum]) => readPiece(ARM, id) === undefined && !(SKIP_LONG && stratum === 'long'))
	const total = pending.reduce((sum, [id]) => sum + countForwards(replay, id), 0)
	// The first clean piece reads one prose and one long prompt first, to price both ends.
	const opening = ARM === 'clean' && pending.length === selected.length
		? [pending.find(([, stratum]) => stratum === 'prose'), pending.find(([, stratum]) => stratum === 'long')].flatMap((entry) => (entry === undefined ? [] : [entry]))
		: []
	const order = [...opening, ...pending.filter((entry) => !opening.includes(entry))]
	console.log(JSON.stringify({ arm: ARM, selected: selected.length, pending: pending.length, forwards: total }))
	if (order.length === 0) return
	const settings = readStudyGenerationSettings(await readStudyProfile('qwen'))
	const bytes = new Uint8Array(await readFile(join(QWEN35_ROOT, 'model.gguf')))
	let loaded: Uint8Array<ArrayBuffer> = bytes
	if (ARM === 'flipped') {
		const plant = flipStudyScales(bytes, readGGUFHeader(bytes), STUDY_QWEN_TENSOR)
		const scan = scanStudyFault(bytes, plant, flipStudyByte)
		console.log(JSON.stringify({ named: plant.named, changed: scan.changed, exact: scan.exact }))
		expect(scan.exact).toBe(true)
		loaded = plant.bytes
	}
	const backbone = await createBackbone(new MemorySource(loaded), {
		executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
		strict: true,
		limit: settings.limit,
	})
	const done: Array<{ forwards: number; milliseconds: number }> = []
	try {
		if (ARM === 'clean') expect(backbone.digest).toBe(QWEN35_DIGEST)
		else expect(backbone.digest).not.toBe(QWEN35_DIGEST)
		console.log(JSON.stringify({ strict: backbone.strict, limit: backbone.limit, digest: backbone.digest, loadedAfter: Math.round(performance.now() - began) / 1000 }))
		const reader = new StudyAgreementReader({ backbone, computeTopK })
		mkdirSync(join(HOME, 'pieces', ARM), { recursive: true })
		for (const [id, stratum] of order) {
			const forwards = countForwards(replay, id)
			// The slowest rate any read of this ticket showed, with a margin; 60 ms before any read.
			const rate = done.length === 0 ? 60 : Math.max(...done.map((entry) => entry.milliseconds / entry.forwards)) * 1.2
			if (done.length > 0 && performance.now() - began + forwards * rate > BUDGET) break
			const prompt = replay.recording.prompts.get(id)
			const continuation = replay.recording.continuations.get(id)
			if (prompt === undefined || continuation === undefined) throw new Error(`${id} is not in the replay`)
			const started = performance.now()
			const outcome = await reader.read(prompt, continuation)
			const milliseconds = performance.now() - started
			done.push({ forwards, milliseconds })
			writeFileSync(
				join(HOME, 'pieces', ARM, `${id}.json`),
				`${JSON.stringify({ id, stratum, digest: backbone.digest, forwards, milliseconds, ...(outcome.success ? { reading: outcome.value } : { fault: outcome.error }) })}\n`,
			)
			console.log(JSON.stringify({ id, stratum, forwards, seconds: Math.round(milliseconds / 100) / 10, perForward: Math.round((milliseconds / forwards) * 10) / 10, fault: outcome.success ? undefined : outcome.error }))
		}
	} finally {
		await backbone.destroy()
	}
	const forwards = done.reduce((sum, entry) => sum + entry.forwards, 0)
	const milliseconds = done.reduce((sum, entry) => sum + entry.milliseconds, 0)
	console.log(JSON.stringify({ arm: ARM, read: done.length, left: order.length - done.length, forwards, seconds: Math.round(milliseconds / 100) / 10, perForward: Math.round((milliseconds / Math.max(1, forwards)) * 100) / 100, leftForwards: total - forwards, ticketSeconds: Math.round(performance.now() - began) / 1000 }))
})

it('merges the pieces into the rows file and prints each arm’s digest', { timeout: 280_000, skip: MODE !== 'merge' }, async () => {
	const replay = await readReplay()
	const merged = ARMS.map((arm) => {
		const pieces = selectScenarios(replay, arm)
			.map(([id, stratum]) => ({ id, stratum, piece: readPiece(arm, id) }))
			.filter((entry) => !(SKIP_LONG && entry.stratum === 'long' && entry.piece === undefined))
		const missing = pieces.filter((entry) => entry.piece === undefined).map((entry) => entry.id)
		expect(missing).toEqual([])
		const read = pieces.flatMap((entry) => (entry.piece === undefined ? [] : [{ ...entry, piece: entry.piece }]))
		const readings = read
			.flatMap((entry) => (entry.piece.reading === undefined ? [] : [[entry.id, entry.piece.reading] as const]))
			.toSorted(([left], [right]) => left.localeCompare(right))
		const harness = read.flatMap((entry) => (entry.piece.reading === undefined ? [entry.id] : [])).toSorted()
		const forwards = read.reduce((sum, entry) => sum + entry.piece.forwards, 0)
		const milliseconds = read.reduce((sum, entry) => sum + entry.piece.milliseconds, 0)
		const strata = STUDY_AGREEMENT_STRATA.map((stratum) => {
			const own = read.filter((entry) => entry.stratum === stratum)
			const count = own.reduce((sum, entry) => sum + entry.piece.forwards, 0)
			const time = own.reduce((sum, entry) => sum + entry.piece.milliseconds, 0)
			return { stratum, scenarios: own.length, forwards: count, seconds: Math.round(time / 100) / 10, perForward: Math.round((time / Math.max(1, count)) * 10) / 10 }
		})
		console.log(
			JSON.stringify({
				arm,
				scenarios: read.length,
				readings: readings.length,
				harness,
				bases: [...new Set(read.map((entry) => entry.piece.digest))],
				forwards,
				seconds: Math.round(milliseconds / 100) / 10,
				perForward: Math.round((milliseconds / Math.max(1, forwards)) * 100) / 100,
				strata,
				digest: computeStudyRowsDigest({ readings: new Map(readings), harness: new Set(harness) }),
			}),
		)
		return [arm, { readings, harness }] as const
	})
	const text = `${JSON.stringify({ version: '1', ...Object.fromEntries(merged) })}\n`
	writeFileSync(join(HOME, 'rows.json'), text)
	console.log(JSON.stringify({ bytes: Buffer.byteLength(text), file: createHash('sha256').update(text).digest('hex') }))
})
