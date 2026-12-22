// Measures one shipped base, Q8_0 or Q4_K_M, against reference logits a full-precision run exported,
// on the WebGPU forward under the locked runtime profile, one window at a time, and reports forward
// divergence, loss, highest-token agreement, and the largest logit difference at each context class.
// Each window's points go to the journal, so a later slice skips the windows an earlier one measured.
// The report is written once every window is measured. Run it under the device lane, per slice:
//   node studies/measureParity.ts --reference tmp/parity/reference.json --model tmp/parity/q8_0.gguf \
//     --journal tmp/parity/q8_0.ndjson --out tmp/parity/q8_0.json --budget 540 [--logit 0.3]
import type { ParityLine, ParityWindow } from './evaluation/types.ts'
import { decodeBase64 } from '@orkestrel/codec'
import { arrayOf, isString } from '@orkestrel/contract'
import { readGGUF } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { closeSync, openSync, readFileSync, readSync, statSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { EVALUATION_RATE, EVALUATION_SCHEMAS } from './evaluation/constants.ts'
import { buildParityReport, computePoint, scanHeader, scanReference } from './evaluation/helpers.ts'
import { EvaluationJournal } from './evaluation/journals/EvaluationJournal.ts'
import { parseReference } from './evaluation/parsers.ts'
import {
	digestFile,
	readOptions,
	resolveEvaluationPath,
	verifyFile,
} from './evaluation/server/helpers.ts'
import { BrowserSession } from './evaluation/sessions/BrowserSession.ts'
import { isParityLine } from './evaluation/validators.ts'

const WORKSPACE = resolve(import.meta.dirname, '..')

/** Reads little-endian F32 values from a byte array. */
function readSingles(bytes: Uint8Array): Float32Array {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	return Float32Array.from({ length: bytes.byteLength / 4 }, (_, index) =>
		view.getFloat32(4 * index, true),
	)
}

/** Decodes one base64 row of little-endian F32 logits. */
function decodeRow(text: string): Float32Array {
	const bytes = decodeBase64(text)
	if (bytes === undefined || bytes.byteLength % 4 !== 0) {
		throw new Error('The page returned a row that is not base64 F32 logits.')
	}
	return readSingles(bytes)
}

/** Reads one reference row of logits from the logits file. */
function readReferenceRow(descriptor: number, row: number, vocabulary: number): Float32Array {
	const bytes = new Uint8Array(4 * vocabulary)
	const read = readSync(descriptor, bytes, 0, bytes.byteLength, row * bytes.byteLength)
	if (read !== bytes.byteLength) throw new Error(`The logits file ends inside row ${row}.`)
	return readSingles(bytes)
}

/** Compares one window's shipped rows with its reference rows. */
function compareWindow(
	window: ParityWindow,
	shipped: readonly Float32Array[],
	descriptor: number,
	first: number,
	vocabulary: number,
): ParityLine['points'] {
	return window.positions.map((position, index) => {
		const row = shipped[index]
		const next = window.tokens[position + 1]
		if (row === undefined || next === undefined) {
			throw new Error(`The window ${window.id} lost the row at ${position}.`)
		}
		return computePoint(
			readReferenceRow(descriptor, first + index, vocabulary),
			row,
			next,
			window.bearing[index] === true,
		)
	})
}

const options = readOptions(process.argv.slice(2))
const referencePath = resolve(options.get('reference') ?? '')
const modelPath = resolve(options.get('model') ?? '')
const out = options.get('out')
const journalPath = options.get('journal')
const logitOption = options.get('logit')
const logit = logitOption === undefined ? undefined : Number(logitOption)
const deadline = Date.now() + 1000 * Number(options.get('budget') ?? '540')
if (options.get('reference') === undefined || options.get('model') === undefined) {
	throw new Error('Pass --reference and --model.')
}
if (out === undefined || journalPath === undefined) throw new Error('Pass --out and --journal.')
if (logit !== undefined && !(Number.isFinite(logit) && logit > 0)) {
	throw new Error(`The logit ceiling ${String(logitOption)} is not a positive number.`)
}

const digest = await digestFile(referencePath)
const reference = parseReference(readFileSync(referencePath, 'utf8'))
const logitsPath = resolveEvaluationPath(dirname(referencePath), reference.logits)
const problems = scanReference(reference, statSync(logitsPath).size)
if (problems.length > 0) throw new Error(problems.join('\n'))
await verifyFile(logitsPath, reference.logits.sha256)
const model = await digestFile(modelPath)
const candidate = reference.candidates.find((entry) => entry.sha256 === model)
if (candidate === undefined) {
	throw new Error(`The model digests to ${model}, which the reference names as no candidate.`)
}
const header = await readGGUF(await createFileSource(modelPath))
const mismatches = scanHeader(header, candidate)
if (mismatches.length > 0) throw new Error(mismatches.join('\n'))

const journal = new EvaluationJournal(resolve(journalPath))
const lines = journal
	.read()
	.filter(isParityLine)
	.filter((line) => line.reference === digest && line.model === model)
const measured = new Set(lines.map((line) => line.window))
const starts = reference.windows.map((_, index) =>
	reference.windows.slice(0, index).reduce((sum, window) => sum + window.positions.length, 0),
)
const pending = reference.windows.flatMap((window, index) =>
	measured.has(window.id) ? [] : [{ window, first: starts[index] ?? 0 }],
)
const kept: ParityLine[] = [...lines]
if (pending.length > 0) {
	const session = new BrowserSession(WORKSPACE)
	const descriptor = openSync(logitsPath, 'r')
	try {
		const { origin, browser } = await session.start([
			{ name: 'model.gguf', path: modelPath, sha256: model },
		])
		const context = Math.max(...pending.map(({ window }) => window.context))
		console.log(
			JSON.stringify({
				browser,
				loaded: await session.call('load', {
					url: `${origin}/model.gguf`,
					sha256: model,
					context,
					prefixes: 0,
					packs: [],
				}),
			}),
		)
		for (const { window, first } of pending) {
			if (Date.now() + window.tokens.length * EVALUATION_RATE.prefill > deadline) break
			const rows = await session.call('read', {
				tokens: window.tokens,
				positions: window.positions,
			})
			if (!arrayOf(isString)(rows)) throw new Error(`The window ${window.id} read no rows.`)
			const line: ParityLine = {
				schema: EVALUATION_SCHEMAS.line,
				reference: digest,
				model,
				window: window.id,
				points: compareWindow(window, rows.map(decodeRow), descriptor, first, reference.vocabulary),
			}
			journal.append(line)
			kept.push(line)
		}
	} finally {
		closeSync(descriptor)
		await session.destroy()
	}
}

const remaining = reference.windows.length - kept.length
if (remaining === 0) {
	const report = buildParityReport(reference, digest, candidate, kept, logit)
	writeFileSync(resolve(out), `${JSON.stringify(report, null, '\t')}\n`)
	console.log(
		JSON.stringify({
			candidate,
			passed: report.passed,
			judgments: report.judgments.map((judgment) => ({
				context: judgment.context,
				breaches: judgment.breaches,
				metrics: judgment.metrics,
			})),
		}),
	)
}
console.log(
	JSON.stringify({ reference: digest, model, windows: reference.windows.length, remaining }),
)
