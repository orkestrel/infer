// The gate of Fable's decoder design, before any quantized block is read. It reads both files'
// headers through learn's GGUF reader and reads the data of the `q4_K_M` file's F32 tensors and of
// the same names in Ollama's `qwen3.5:4b-bf16` reference, and no other tensor data. Its conditions,
// fixed before the first run:
//   names    every tensor name of the `q4_K_M` file is in the reference; extra reference names are
//            listed and unread
//   shapes   each shared name holds the same dimension list, stored in the reference as BF16 or F32
//   weights  the file holds 177 F32 tensors, each element finite on both sides and within 1 rounding
//            unit of the reference widened: the spacing of the reference's own format at the
//            reference value (2^(e-7) for BF16, 2^(e-23) for F32, e the value's binary exponent,
//            -126 for a zero or subnormal value)
// Its controls, each of which must fail under the same code:
//   planted  one reference element moved by 8 units is the one element past 1 unit in its tensor
//   crossed  each F32 tensor read against the next F32 tensor of its shape, which must flag pairs
//   altered  a reference list with one shared name removed and one dimension list reversed reports
//            exactly those two
// It writes `tmp/studies/s1-decode-ref/gate.json`. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-ref/gate.test.ts
import type { ByteSourceInterface, GGUFFormat, GGUFHeader, GGUFTensor } from '@src/core'
import { mkdirSync, writeFileSync } from 'node:fs'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { readGGUF, readGGUFTensor } from '@src/core'
import { createFileSource } from '@src/server'
import { computeStudyFileDigest } from '../../../studies/generation/index.ts'

const ROOT = process.cwd()
const FILE = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
const REFERENCE = join(ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf')
const OUTPUT = join(ROOT, 'tmp', 'studies', 's1-decode-ref')
const BLOB = 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50'
const REFERENCE_SIZE = 8_666_611_968
const WEIGHTS = 177
const BOUND = 1
const SHIFT = 8

type Unit = 'BF16' | 'F32'

interface Comparison {
	readonly name: string
	readonly format: Unit
	readonly elements: number
	readonly exact: number
	readonly halved: number
	readonly beyond: number
	readonly units: number
	readonly difference: number
	readonly unbounded: number
}

interface Scan {
	readonly missing: readonly string[]
	readonly extra: readonly string[]
	readonly reshaped: readonly string[]
	readonly stored: readonly string[]
}

function computeUnit(value: number, format: Unit): number {
	const bits = new Uint32Array(Float32Array.of(value).buffer)[0] ?? 0
	const field = (bits >>> 23) & 0xff
	const exponent = field === 0 ? -126 : field - 127
	return 2 ** (exponent - (format === 'BF16' ? 7 : 23))
}

function compareValues(
	name: string,
	format: Unit,
	values: Float32Array,
	reference: Float32Array,
): Comparison {
	if (values.length === 0 || values.length !== reference.length)
		throw new Error(`${name} holds ${values.length} values against ${reference.length}`)
	const units = Float64Array.from(values, (value, index) => {
		const other = reference[index] ?? Number.NaN
		return Math.abs(value - other) / computeUnit(other, format)
	})
	const differences = Float64Array.from(values, (value, index) =>
		Math.abs(value - (reference[index] ?? Number.NaN)),
	)
	return {
		name,
		format,
		elements: values.length,
		exact: differences.filter((difference) => difference === 0).length,
		halved: units.filter((unit) => unit > 0.5).length,
		beyond: units.filter((unit) => unit > BOUND).length,
		units: units.reduce((most, unit) => Math.max(most, unit), 0),
		difference: differences.reduce((most, difference) => Math.max(most, difference), 0),
		unbounded: values.filter(
			(value, index) => !Number.isFinite(value) || !Number.isFinite(reference[index]),
		).length,
	}
}

function scanTensors(tensors: readonly GGUFTensor[], reference: readonly GGUFTensor[]): Scan {
	const held = new Map(reference.map((tensor) => [tensor.name, tensor]))
	const named = new Set(tensors.map((tensor) => tensor.name))
	const shared = tensors.flatMap((tensor) => {
		const other = held.get(tensor.name)
		return other === undefined ? [] : [{ tensor, other }]
	})
	return {
		missing: tensors.filter((tensor) => !held.has(tensor.name)).map((tensor) => tensor.name),
		extra: reference.filter((tensor) => !named.has(tensor.name)).map((tensor) => tensor.name),
		reshaped: shared
			.filter(
				({ tensor, other }) =>
					JSON.stringify(tensor.dimensions) !== JSON.stringify(other.dimensions),
			)
			.map(({ tensor }) => tensor.name),
		stored: shared
			.filter(({ other }) => other.format !== 'BF16' && other.format !== 'F32')
			.map(({ tensor }) => tensor.name),
	}
}

function countFormats(header: GGUFHeader): Readonly<Partial<Record<GGUFFormat, number>>> {
	return Object.fromEntries(
		[...Map.groupBy(header.tensors, (tensor) => tensor.format)].map(([format, held]) => [
			format,
			held.length,
		]),
	)
}

function describeHeader(header: GGUFHeader): Readonly<Record<string, string>> {
	return Object.fromEntries(
		[...header.metadata].flatMap(([key, entry]) =>
			key.startsWith('general.') && entry.encoding !== 'array'
				? [[key, String(entry.value)]]
				: [],
		),
	)
}

function readUnitFormat(tensor: GGUFTensor): Unit {
	if (tensor.format !== 'BF16' && tensor.format !== 'F32')
		throw new Error(`${tensor.name} is stored as ${tensor.format} in the reference`)
	return tensor.format
}

async function comparePair(
	source: ByteSourceInterface,
	header: GGUFHeader,
	tensor: GGUFTensor,
	other: ByteSourceInterface,
	reference: GGUFHeader,
	target: GGUFTensor,
): Promise<Comparison> {
	return compareValues(
		tensor.name,
		readUnitFormat(target),
		await readGGUFTensor(source, header, tensor),
		await readGGUFTensor(other, reference, target),
	)
}

it('holds the reference to the file’s names, shapes, and F32 weights', { timeout: 280_000 }, async () => {
	const began = performance.now()
	expect(await computeStudyFileDigest(FILE)).toBe(BLOB)
	const source = await createFileSource(FILE)
	const other = await createFileSource(REFERENCE)
	expect(other.size).toBe(REFERENCE_SIZE)
	const header = await readGGUF(source)
	const reference = await readGGUF(other)
	const scan = scanTensors(header.tensors, reference.tensors)
	const held = new Map(reference.tensors.map((tensor) => [tensor.name, tensor]))
	const shared = header.tensors.flatMap((tensor) => {
		const target = held.get(tensor.name)
		return target === undefined
			? []
			: [
					{
						name: tensor.name,
						dimensions: tensor.dimensions,
						format: tensor.format,
						reference: { dimensions: target.dimensions, format: target.format },
					},
				]
	})
	const named = scan.missing.length === 0 && shared.length === header.tensors.length
	const shaped = scan.reshaped.length === 0 && scan.stored.length === 0
	const identity = {
		file: {
			size: source.size,
			tensors: header.tensors.length,
			formats: countFormats(header),
			general: describeHeader(header),
		},
		reference: {
			size: other.size,
			tensors: reference.tensors.length,
			formats: countFormats(reference),
			general: describeHeader(reference),
		},
	}
	mkdirSync(OUTPUT, { recursive: true })
	// A names or shapes failure stops here, with no weight read.
	if (!named || !shaped) {
		writeFileSync(
			join(OUTPUT, 'gate.json'),
			`${JSON.stringify({ passed: false, identity, scan, shared }, undefined, '\t')}\n`,
		)
		console.log(JSON.stringify({ passed: false, identity, scan }))
		expect([scan.missing, scan.reshaped, scan.stored]).toEqual([[], [], []])
	}

	const weights = header.tensors.flatMap((tensor) => {
		const target = held.get(tensor.name)
		return tensor.format === 'F32' && target !== undefined ? [{ tensor, target }] : []
	})
	const comparisons: Comparison[] = []
	for (const { tensor, target } of weights)
		comparisons.push(await comparePair(source, header, tensor, other, reference, target))
	const unbounded = comparisons.filter((entry) => entry.unbounded > 0)
	const beyond = comparisons.filter((entry) => entry.beyond > 0)
	const worst = comparisons.toSorted((left, right) => right.units - left.units).slice(0, 5)
	const weighed =
		comparisons.length === WEIGHTS && unbounded.length === 0 && beyond.length === 0

	const [first] = weights
	if (first === undefined) throw new Error('The file shares no F32 tensor with the reference')
	const values = await readGGUFTensor(source, header, first.tensor)
	const moved = await readGGUFTensor(other, reference, first.target)
	const unit = readUnitFormat(first.target)
	const element = Math.floor(moved.length / 2)
	const planted = moved.map((value, index) =>
		index === element ? value + SHIFT * computeUnit(value, unit) : value,
	)
	const plantedRead = compareValues(first.tensor.name, unit, values, planted)

	const groups = [
		...Map.groupBy(weights, (entry) => JSON.stringify(entry.tensor.dimensions)).values(),
	].filter((group) => group.length > 1)
	const crossings = groups.flatMap((group) =>
		group.map((entry, index) => ({
			tensor: entry.tensor,
			target: (group[(index + 1) % group.length] ?? entry).target,
		})),
	)
	const crossed: Comparison[] = []
	for (const { tensor, target } of crossings)
		crossed.push(await comparePair(source, header, tensor, other, reference, target))

	const removed = first.tensor.name
	const reversible = header.tensors.find(
		(tensor) =>
			tensor.name !== removed &&
			tensor.dimensions.length === 2 &&
			tensor.dimensions[0] !== tensor.dimensions[1],
	)
	if (reversible === undefined) throw new Error('No matrix to reverse')
	const altered = scanTensors(
		header.tensors,
		reference.tensors.flatMap((tensor) => {
			if (tensor.name === removed) return []
			return tensor.name === reversible.name
				? [{ ...tensor, dimensions: tensor.dimensions.toReversed() }]
				: [tensor]
		}),
	)
	const controls = {
		planted: {
			tensor: first.tensor.name,
			element,
			beyond: plantedRead.beyond,
			units: plantedRead.units,
		},
		crossed: {
			pairs: crossed.length,
			flagged: crossed.filter((entry) => entry.beyond > 0).length,
			passed: crossed.filter((entry) => entry.beyond === 0).map((entry) => entry.name),
		},
		altered: {
			removed,
			reversed: reversible.name,
			missing: altered.missing,
			reshaped: altered.reshaped,
		},
	}
	const passed = named && shaped && weighed
	const summary = {
		passed,
		identity,
		scan: {
			missing: scan.missing,
			extra: scan.extra,
			reshaped: scan.reshaped,
			stored: scan.stored,
			shared: shared.length,
			referenceFormats: Object.fromEntries(
				[...Map.groupBy(shared, (entry) => `${entry.format}->${entry.reference.format}`)].map(
					([pair, rows]) => [pair, rows.length],
				),
			),
		},
		weights: {
			tensors: comparisons.length,
			elements: comparisons.reduce((total, entry) => total + entry.elements, 0),
			exact: comparisons.reduce((total, entry) => total + entry.exact, 0),
			halved: comparisons.reduce((total, entry) => total + entry.halved, 0),
			beyond: beyond.map((entry) => entry.name),
			unbounded: unbounded.map((entry) => entry.name),
			units: comparisons.reduce((most, entry) => Math.max(most, entry.units), 0),
			difference: comparisons.reduce((most, entry) => Math.max(most, entry.difference), 0),
			formats: Object.fromEntries(
				[...Map.groupBy(comparisons, (entry) => entry.format)].map(([format, rows]) => [
					format,
					rows.length,
				]),
			),
			worst,
		},
		controls,
		seconds: (performance.now() - began) / 1000,
		freeGiB: Math.round(freemem() / 2 ** 30),
	}
	writeFileSync(
		join(OUTPUT, 'gate.json'),
		`${JSON.stringify({ ...summary, tensors: shared, comparisons, crossed }, undefined, '\t')}\n`,
	)
	console.log(JSON.stringify(summary))
	expect([plantedRead.beyond, crossed.length > 0, controls.crossed.flagged > 0]).toEqual([
		1,
		true,
		true,
	])
	expect([altered.missing, altered.reshaped]).toEqual([[removed], [reversible.name]])
	expect([comparisons.length, unbounded, beyond]).toEqual([WEIGHTS, [], []])
	expect(passed).toBe(true)
})
