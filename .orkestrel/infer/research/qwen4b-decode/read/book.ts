// The 4B read's records: the two files, the resumable rows file, and each ticket's host reading. The
// readings themselves come from rule.ts, which this file leaves unchanged.
import type { ByteSourceInterface, GGUFHeader, GGUFTensor } from '@src/core'
import type { DecodeProduct, DecodeTally } from './rule.js'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { createReadStream, existsSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { cpus, freemem, totalmem } from 'node:os'
import { join } from 'node:path'
import { pipeline } from 'node:stream/promises'
import {
	arrayOf,
	isBoolean,
	isFiniteNumber,
	isString,
	parseJSON,
	recordOf,
} from '@orkestrel/contract'
import { computeTensorBytes, readGGUF } from '@src/core'
import { createFileSource } from '@src/server'
import { listDecodeTensors } from './files.js'
import { isDecodeFormat } from './rule.js'

export const DECODE_ROOT = process.cwd()
export const DECODE_FOLDER = join(DECODE_ROOT, 'tmp', 'probes', 's1-decode-read')
export const DECODE_COMMITTED = join(
	DECODE_ROOT,
	'.orkestrel',
	'learn',
	'research',
	'qwen4b-decode',
)
export const DECODE_ROWS = join(DECODE_FOLDER, 'rows-4b.jsonl')
export const DECODE_TICKETS = join(DECODE_FOLDER, 'tickets-4b.jsonl')
export const DECODE_IDENTITY = join(DECODE_FOLDER, 'identity-4b.json')

/** Holds the two files and the SHA-256 the brief states for each. */
export const DECODE_FILES = Object.freeze({
	file: Object.freeze({
		path: join(DECODE_ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf'),
		digest: 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50',
	}),
	reference: Object.freeze({
		path: join(DECODE_ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf'),
		digest: 'bb5b8b1308515427ca45544a46ec828f7a5472a505f2e8c9e60f26ce665a4a4d',
	}),
})

/** Holds one tensor's row of the rows file. */
export interface DecodeRowRecord {
	readonly position: number
	readonly name: string
	readonly format: string
	readonly dimensions: readonly number[]
	readonly row: number
	readonly tally: DecodeTally
	readonly product: DecodeProduct
	readonly share: number
	readonly seconds: { readonly read: number; readonly rule: number; readonly kernel: number }
	readonly ticket: string
}

/** Holds a file's size and modification time, which a ticket compares with the identity run's. */
export interface DecodeStamp {
	readonly size: number
	readonly modified: number
}

export const isDecodeStamp = recordOf({ size: isFiniteNumber, modified: isFiniteNumber })

export const isDecodeIdentity = recordOf({
	file: recordOf({ digest: isString, stamp: isDecodeStamp }),
	reference: recordOf({ digest: isString, stamp: isDecodeStamp }),
	probes: arrayOf(recordOf({ name: isString, probe: isString, committed: isString })),
	gate: isBoolean,
})

export const isDecodeRowRecord = recordOf({
	position: isFiniteNumber,
	name: isString,
	format: isDecodeFormat,
	dimensions: arrayOf(isFiniteNumber),
	row: isFiniteNumber,
	tally: recordOf({
		elements: isFiniteNumber,
		checked: isFiniteNumber,
		zero: isFiniteNumber,
		uneven: isFiniteNumber,
		ends: isFiniteNumber,
		failed: isFiniteNumber,
		blocks: arrayOf(isFiniteNumber),
		ratio: isFiniteNumber,
		strays: isFiniteNumber,
	}),
	product: recordOf({
		kernel: isFiniteNumber,
		decoded: isFiniteNumber,
		bound: isFiniteNumber,
		exact: isBoolean,
		passed: isBoolean,
	}),
	share: isFiniteNumber,
	seconds: recordOf({ read: isFiniteNumber, rule: isFiniteNumber, kernel: isFiniteNumber }),
	ticket: isString,
})

/** Reads a file's SHA-256 as a stream. */
export async function computeDecodeDigest(path: string): Promise<string> {
	const hash = createHash('sha256')
	await pipeline(createReadStream(path), hash)
	return hash.digest('hex')
}

/** Reads a file's size and modification time. */
export function readDecodeStamp(path: string): DecodeStamp {
	const { size, mtimeMs } = statSync(path)
	return { size, modified: mtimeMs }
}

/**
 * Reads the identity run's record and compares both files with it.
 *
 * @throws Thrown when the record is absent or malformed, a digest differs from the brief's, a probe
 * differs from its committed copy, the gate did not hold, or a file changed since the digest.
 */
export function checkDecodeIdentity(): void {
	const found = parseJSON(readFileSync(DECODE_IDENTITY, 'utf8'))
	if (!isDecodeIdentity(found)) throw new Error('Refused: the identity record is malformed')
	for (const side of ['file', 'reference'] as const) {
		const stamp = readDecodeStamp(DECODE_FILES[side].path)
		if (
			found[side].digest !== DECODE_FILES[side].digest ||
			stamp.size !== found[side].stamp.size ||
			stamp.modified !== found[side].stamp.modified
		)
			throw new Error(`Refused: the ${side} is not the one the identity run read`)
	}
	if (!found.gate || found.probes.some((entry) => entry.probe !== entry.committed))
		throw new Error('Refused: the gate or a committed probe copy does not hold')
}

/** Opens both files as range sources and reads their headers. */
export async function openDecodePair() {
	const source = await createFileSource(DECODE_FILES.file.path)
	const base = await createFileSource(DECODE_FILES.reference.path)
	const header = await readGGUF(source)
	return {
		source,
		header,
		base,
		reference: await readGGUF(base),
		tensors: listDecodeTensors(header),
	}
}

/**
 * Picks the reference tensor of a compressed tensor's name.
 *
 * @throws Thrown when the reference holds no BF16 or F32 tensor of its name and extents.
 */
export function pickDecodeTruth(reference: GGUFHeader, tensor: GGUFTensor) {
	const truth = reference.tensors.find((entry) => entry.name === tensor.name)
	if (truth === undefined || (truth.format !== 'BF16' && truth.format !== 'F32'))
		throw new Error(`Refused: ${tensor.name} has no BF16 or F32 reference`)
	if (truth.dimensions.join() !== tensor.dimensions.join())
		throw new Error(`Refused: ${tensor.name} and its reference hold other extents`)
	return { tensor: truth, precision: truth.format }
}

/** Reads one tensor's bytes by range. */
export function readDecodeRange(
	source: ByteSourceInterface,
	header: GGUFHeader,
	tensor: GGUFTensor,
): Promise<Uint8Array> {
	return source.read(header.offset + tensor.offset, computeTensorBytes(tensor))
}

/**
 * Reads the rows file's complete lines, and rewrites the file without a line a stopped ticket left
 * unfinished.
 *
 * @throws Thrown when a complete line is no row, or a row's position is not its line's.
 */
export function readDecodeRows(path: string): readonly DecodeRowRecord[] {
	if (!existsSync(path)) return []
	const text = readFileSync(path, 'utf8')
	const lines = text.split('\n').slice(0, -1)
	if (!text.endsWith('\n')) writeFileSync(path, lines.map((line) => `${line}\n`).join(''))
	return lines.map((line, index) => {
		const row = parseJSON(line)
		if (!isDecodeRowRecord(row) || row.position !== index)
			throw new Error(`Refused: line ${index} of the rows file is no row of its position`)
		return row
	})
}

/** Counts the process rows of a `tasklist` CSV listing whose image has a name. */
export function countDecodeProcesses(rows: readonly string[], image: string): number {
	return rows.filter((row) => row.startsWith(`"${image}"`)).length
}

/** Reads the host's memory and its process counts, the other load a ticket ran under. */
export function readDecodeHost() {
	const rows = execFileSync('tasklist', ['/NH', '/FO', 'CSV'], { encoding: 'utf8' })
		.split('\n')
		.filter((row) => row.startsWith('"'))
	return {
		cpus: cpus().length,
		total: totalmem(),
		free: freemem(),
		processes: rows.length,
		node: countDecodeProcesses(rows, 'node.exe'),
		conhost: countDecodeProcesses(rows, 'conhost.exe'),
	}
}
