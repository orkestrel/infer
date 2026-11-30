import type { ByteSourceInterface, GGUFHeader } from '@src/core'
import type { DecodeEntry, DecodeRecord } from '../../setup.js'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { beforeAll, describe, expect, it } from 'vitest'
import { GGUF_BLOCKS, importBase, readArchitecture, readGGUF, readGGUFHeader } from '@src/core'
import { createFileSource } from '@src/server'
import {
	DECODE_BLOCK_CONTROLS,
	DECODE_EDGES,
	DECODE_FILE_SIZES,
	DECODE_FLIP_CONTROL,
	DECODE_LIVE_TENSORS,
	DECODE_REHEARSALS,
	DECODE_ROWS_DIGEST,
	DECODE_ROWS_TOTALS,
	buildDecodeBlock,
	buildDecodeFaults,
	buildDecodeReference,
	computeDecodeCenter,
	findDecodeReference,
	findDecodeTensor,
	isolateDecodeTensor,
	listDecodeTensors,
	parseDecodeRecords,
	plantDecodeFault,
	readDecodeControl,
	readDecodeData,
	readDecodeEntry,
	readDecodeFile,
	readDecodeRange,
	readDecodeTensor,
	scanDecodeChange,
	summarizeDecodeEntries,
} from '../../setup.js'
import {
	INSTRUCT_ROOT,
	OLLAMA_MODELS,
	WORKSPACE_ROOT,
	readCheckpointFiles,
} from '../../setupServer.js'
import {
	STUDY_FAULT_REGIONS,
	STUDY_QWEN4B_TENSOR,
	flipStudyScales,
	swapStudyByte,
} from '../../setupStudy.js'

// These proofs read learn's `widenTensor` and its strict kernel against unquantized weights by the
// decoder rule in tests/setup.ts. The rehearsal reads Ollama's SmolLM2-135M-Instruct files against
// the pinned safetensors. The 4B suite scores the committed rows
// tests/services/ollama/fixtures/decodeRows.json and reads some of their tensors again from
// Ollama's `qwen3.5:4b-q4_K_M` and `4b-bf16` blobs, saved git-ignored as
// tmp/ref/qwen35-4b/model.gguf and tmp/ref/qwen35-4b-bf16/model.gguf.

describe('readDecodeTensor', () => {
	it('passes a gap of half a step with the Q8_0 allowance and fails a wider one', () => {
		const block = buildDecodeBlock('Q8_0', [[0, 0x3c00]])
		const tally = readDecodeTensor(
			{ name: 'bound', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
			block,
			buildDecodeReference(32, [
				[0, 0.5622],
				[1, -0.5622],
				[2, 0.5624],
				[3, -0.5624],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 2, ends: 0, blocks: [0] })
	})

	it('passes a Q6_K end code whose reference lies beyond that end and fails an interior code', () => {
		// d = 1 and each sub-block scale 1; element 0 holds code 31, element 1 code 0, the rest -32.
		const block = buildDecodeBlock('Q6_K', [
			[208, 0x3c00],
			...Array.from({ length: 16 }, (_, subblock): [number, number] => [192 + subblock, 1]),
			[0, 0x000f],
			[128, 0x0203],
		])
		const truth = Array.from({ length: 253 }, (_, index): [number, number] => [index + 3, -32])
		const tally = readDecodeTensor(
			{ name: 'ends', dimensions: [256, 1], format: 'Q6_K', offset: 0 },
			block,
			buildDecodeReference(256, [...truth, [0, 40], [1, 5], [2, -50]]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 256, failed: 1, ends: 2, strays: 0 })
	})

	it('passes a Q5_0 reference beyond the high end alone', () => {
		// d = 1; element 0 holds code 15, every other element code -16.
		const block = buildDecodeBlock('Q5_0', [
			[0, 0x3c00],
			[2, 0x0001],
			[6, 0x000f],
		])
		const truth = Array.from({ length: 30 }, (_, index): [number, number] => [index + 2, -16])
		const tally = readDecodeTensor(
			{ name: 'high', dimensions: [32, 1], format: 'Q5_0', offset: 0 },
			block,
			buildDecodeReference(32, [...truth, [0, 15.9], [1, -17]]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 1, ends: 1, strays: 0 })
	})

	it('counts Q4_K zero-step sub-blocks apart and judges both ends of the others', () => {
		// d = 1, dmin = 0, sub-block 0 scale 1; elements 0 to 2 hold codes 15, 0, and 7.
		const block = buildDecodeBlock('Q4_K', [
			[0, 0x3c00],
			[4, 0x0001],
			[16, 0x000f],
			[18, 0x0007],
		])
		const tally = readDecodeTensor(
			{ name: 'zero', dimensions: [256, 1], format: 'Q4_K', offset: 0 },
			block,
			buildDecodeReference(256, [
				[0, 20],
				[1, -3],
				[2, 9],
				[200, 5],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, zero: 7, uneven: 0, failed: 1, ends: 2 })
	})

	it('passes a Q4_K midpoint tie that single precision rounds away and fails a wider miss', () => {
		// d = 1, dmin = 1, sub-block 0 scale 2 and minimum 1: step 2, shift 1, so codes 0 and 1 meet at
		// 0. The quantizer computes (x + 1) / 2 in single precision, which is 0.5 for x = 1e-9, and
		// rounds that tie to code 0, level -1. A miss of 1e-6 stays a failure.
		const block = buildDecodeBlock('Q4_K', [
			[0, 0x3c00],
			[2, 0x3c00],
			[4, 0x0002],
			[8, 0x0001],
		])
		const level = Array.from({ length: 30 }, (_, index): [number, number] => [index + 2, -1])
		const tally = readDecodeTensor(
			{ name: 'tie', dimensions: [256, 1], format: 'Q4_K', offset: 0 },
			block,
			buildDecodeReference(256, [...level, [0, 1e-9], [1, 1e-6]]),
			'F32',
		)
		expect(Math.fround(Math.fround(Math.fround(1e-9) + 1) / 2)).toBe(0.5)
		expect(tally).toMatchObject({ checked: 32, zero: 7, failed: 1, ends: 0, strays: 0 })
	})

	it('passes a Q8_0 maximum whose subnormal scale rounded down and fails a wider miss', () => {
		// The block maximum is 127 d with d = 20.49 spacings of 2^-24, which stores as h = 20 of them.
		const half = 20 * 2 ** -24
		const scale = half + 0.49 * 2 ** -24
		const block = buildDecodeBlock('Q8_0', [
			[0, 0x0014],
			[2, 0x7f7f],
		])
		const tally = readDecodeTensor(
			{ name: 'subnormal', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
			block,
			buildDecodeReference(32, [
				[0, 127 * scale],
				[1, 127 * half + 5e-6],
			]),
			'F32',
		)
		expect(tally).toMatchObject({ checked: 32, failed: 1, ends: 0, strays: 0 })
	})

	it.each(DECODE_EDGES)(
		'passes a $format gap equal to its bound and fails one reference unit past it',
		({ format, words, rest, edge, past }) => {
			const { elements } = GGUF_BLOCKS[format]
			const tallies = [edge, past].map((truth) =>
				readDecodeTensor(
					{ name: 'edge', dimensions: [elements, 1], format, offset: 0 },
					buildDecodeBlock(format, words),
					buildDecodeReference(
						elements,
						Array.from({ length: elements }, (_, index): [number, number] => [
							index,
							index === 0 ? truth : rest,
						]),
					),
					'F32',
				),
			)
			expect(tallies[0]).toMatchObject({ failed: 0, ends: 0, ratio: 1, strays: 0 })
			expect(tallies[1]).toMatchObject({ failed: 1, ends: 0, strays: 0 })
		},
	)

	it('refuses a verdict on a reference value that is not finite', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'nan', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', [[0, 0x3c00]]),
				buildDecodeReference(32, [[5, Number.NaN]]),
				'F32',
			),
		).toThrow('Refused')
	})

	it('refuses a verdict on a scale that is not finite', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'scale', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', [[0, 0x7c00]]),
				buildDecodeReference(32, []),
				'F32',
			),
		).toThrow('non-finite scale')
	})

	it('refuses a verdict on a tensor with no judged element', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'flat', dimensions: [32, 1], format: 'Q8_0', offset: 0 },
				buildDecodeBlock('Q8_0', []),
				buildDecodeReference(32, []),
				'F32',
			),
		).toThrow('Refused')
	})

	it('refuses a verdict on an empty tensor', () => {
		expect(() =>
			readDecodeTensor(
				{ name: 'empty', dimensions: [32, 0], format: 'Q8_0', offset: 0 },
				new Uint8Array(0),
				new Uint8Array(0),
				'F32',
			),
		).toThrow('Refused')
	})

	describe('readDecodeFile on SmolLM2-135M-Instruct’s compressed files', () => {
		const read: { base?: Uint8Array } = {}

		beforeAll(async () => {
			const files = await readCheckpointFiles(INSTRUCT_ROOT)
			read.base = importBase(files.weights, files.tokenizer, files.config, files.settings)
		})

		it.for(DECODE_REHEARSALS)(
			'reads the %s file clean and fails each planted fault in one block',
			{ timeout: 280_000 },
			async ([key, faults, totals]) => {
				const model = requireValue(
					OLLAMA_MODELS.find((entry) => entry.key === key),
					`Ollama’s ${key} file`,
				)
				const base = requireValue(read.base, 'the imported reference')
				const reference = readGGUFHeader(base)
				const bytes = new Uint8Array(await readFile(model.path))
				const header = readGGUFHeader(bytes)
				const architecture = readArchitecture(header.metadata)
				const planters = buildDecodeFaults(STUDY_FAULT_REGIONS, swapStudyByte)
				const clean = summarizeDecodeEntries(readDecodeFile(bytes, header, base, reference))
				const planted = faults.map(([name, failed]) => {
					const fault = planters[name]
					const tensor = findDecodeTensor(header, fault.format)
					const { row, block } = computeDecodeCenter(tensor)
					const start = header.offset + tensor.offset + block * GGUF_BLOCKS[fault.format].bytes
					const copy = plantDecodeFault(bytes, start, fault)
					return {
						name,
						failed,
						tensor: tensor.name,
						block,
						summary: summarizeDecodeEntries(readDecodeFile(copy, header, base, reference)),
						control: readDecodeControl(
							architecture,
							tensor,
							readDecodeData(bytes, header, tensor),
							readDecodeData(copy, header, tensor),
							row,
						),
					}
				})
				console.info(
					`${model.name}: ${JSON.stringify({
						clean: clean.formats,
						planted: planted.map(({ name, tensor, block, summary, control }) => ({
							name,
							tensor,
							block,
							failures: summary.failures.length,
							formats: summary.formats,
							control,
						})),
					})}`,
				)
				expect(clean.formats).toStrictEqual(totals)
				expect(clean.failures).toStrictEqual([])
				expect(clean.unpassed).toStrictEqual([])
				expect(
					planted.map(({ summary }) =>
						Object.values(summary.formats).reduce((sum, total) => sum + total.failed, 0),
					),
				).toStrictEqual(planted.map(({ failed }) => failed))
				expect(planted.map(({ summary }) => summary.failures)).toStrictEqual(
					planted.map(({ tensor, block }) => [[tensor, block]]),
				)
				expect(planted.flatMap(({ summary }) => summary.unpassed)).toStrictEqual([])
				expect(
					planted.map(({ control }) => [
						control.honest.passed,
						control.planted.passed,
						control.mismatched.passed,
					]),
				).toStrictEqual(planted.map(() => [true, true, false]))
			},
		)
	})

	describe('readDecodeEntry on the qwen3.5:4b-q4_K_M file', () => {
		const read: {
			digest?: string
			records?: readonly DecodeRecord[]
			source?: ByteSourceInterface
			base?: ByteSourceInterface
			header?: GGUFHeader
			reference?: GGUFHeader
			live?: ReadonlyMap<
				string,
				{ readonly data: Uint8Array; readonly truth: Uint8Array; readonly entry: DecodeEntry }
			>
		} = {}

		beforeAll(async () => {
			const text = await readFile(
				join(WORKSPACE_ROOT, 'tests', 'services', 'ollama', 'fixtures', 'decodeRows.json'),
				'utf8',
			)
			read.digest = createHash('sha256').update(text).digest('hex')
			read.records = requireValue(parseDecodeRecords(text), 'the committed rows')
			const source = await createFileSource(
				join(WORKSPACE_ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf'),
			)
			const base = await createFileSource(
				join(WORKSPACE_ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf'),
			)
			const header = await readGGUF(source)
			const reference = await readGGUF(base)
			read.source = source
			read.base = base
			read.header = header
			read.reference = reference
			const architecture = readArchitecture(header.metadata)
			const tensors = listDecodeTensors(header)
			read.live = new Map(
				await Promise.all(
					[...DECODE_LIVE_TENSORS, STUDY_QWEN4B_TENSOR].map(async (name) => {
						const position = tensors.findIndex((entry) => entry.name === name)
						const tensor = requireValue(tensors[position], `the compressed tensor ${name}`)
						const found = findDecodeReference(reference, tensor)
						const data = await readDecodeRange(source, header, tensor)
						const truth = await readDecodeRange(base, reference, found.tensor)
						const entry = readDecodeEntry(
							architecture,
							tensor,
							data,
							truth,
							found.precision,
							position,
						)
						return [name, { data, truth, entry }] as const
					}),
				),
			)
		})

		it('reads the committed rows under their pinned digest, in their positions', () => {
			expect(read.digest).toBe(DECODE_ROWS_DIGEST)
			expect(requireValue(read.records, 'the rows')).toHaveLength(249)
		})

		it('matches each row to the compressed tensor of both files at its position', () => {
			const records = requireValue(read.records, 'the rows')
			const header = requireValue(read.header, 'the file’s header')
			const reference = requireValue(read.reference, 'the reference’s header')
			const tensors = listDecodeTensors(header)
			expect([
				requireValue(read.source, 'the file').size,
				requireValue(read.base, 'the reference').size,
			]).toStrictEqual([DECODE_FILE_SIZES.file, DECODE_FILE_SIZES.reference])
			expect(
				records.map(({ position, name, format, dimensions, row }) => ({
					position,
					name,
					format,
					dimensions,
					row,
				})),
			).toStrictEqual(
				tensors.map((tensor, position) => ({
					position,
					name: tensor.name,
					format: tensor.format,
					dimensions: tensor.dimensions,
					row: computeDecodeCenter(tensor).row,
				})),
			)
			expect(
				new Set(tensors.map((tensor) => findDecodeReference(reference, tensor).precision)),
			).toStrictEqual(new Set(['BF16']))
		})

		it('holds no failing element over every compressed tensor, by format as recorded', () => {
			const summary = summarizeDecodeEntries(requireValue(read.records, 'the rows'))
			console.info(`Rows by format: ${JSON.stringify(summary.formats)}`)
			expect(summary.formats).toStrictEqual(DECODE_ROWS_TOTALS)
			expect(Object.values(summary.formats).reduce((sum, total) => sum + total.elements, 0)).toBe(
				4_204_789_760,
			)
			expect(summary.failures).toStrictEqual([])
			expect(summary.unpassed).toStrictEqual([])
		})

		it.for(DECODE_LIVE_TENSORS)('reads %s again from both files as its row holds it', (name) => {
			const live = requireValue(read.live?.get(name), `the live read of ${name}`)
			const { format, tally, row, product } = requireValue(
				read.records?.find((record) => record.name === name),
				`the row of ${name}`,
			)
			console.info(`Live read: ${JSON.stringify(live.entry)}`)
			expect(live.entry.tally.failed).toBe(0)
			expect(live.entry).toStrictEqual({ name, format, tally, row, product })
		})

		it('reads one live tensor of each compressed format the rows hold', () => {
			const records = requireValue(read.records, 'the rows')
			expect(
				new Set(DECODE_LIVE_TENSORS.map((name) => read.live?.get(name)?.entry.format)),
			).toStrictEqual(new Set(records.map((record) => record.format)))
		})

		it.for(DECODE_BLOCK_CONTROLS)(
			'fails the planted %s fault of %s in its block alone',
			([name, tensorName, block, changed, failed]) => {
				const header = requireValue(read.header, 'the file’s header')
				const live = requireValue(read.live?.get(tensorName), `the live read of ${tensorName}`)
				const fault = buildDecodeFaults(STUDY_FAULT_REGIONS, swapStudyByte)[name]
				const tensor = findDecodeTensor(header, fault.format)
				const center = computeDecodeCenter(tensor)
				const size = GGUF_BLOCKS[fault.format].bytes
				const copy = plantDecodeFault(live.data, center.block * size, fault)
				const change = scanDecodeChange(live.data, copy)
				const found = findDecodeReference(requireValue(read.reference, 'the reference'), tensor)
				const tally = readDecodeTensor(tensor, copy, live.truth, found.precision)
				const control = readDecodeControl(
					readArchitecture(header.metadata),
					tensor,
					live.data,
					copy,
					center.row,
				)
				console.info(`Planted ${name}: ${JSON.stringify({ tensorName, change, tally, control })}`)
				expect([tensor.name, center.block]).toStrictEqual([tensorName, block])
				expect(live.entry.tally.failed).toBe(0)
				expect(change.count).toBe(changed)
				expect(change.first).toBeGreaterThanOrEqual(block * size)
				expect(change.last).toBeLessThan((block + 1) * size)
				expect(tally.failed).toBe(failed)
				expect(tally.blocks).toStrictEqual([block])
				expect([
					control.honest.passed,
					control.planted.passed,
					control.mismatched.passed,
				]).toStrictEqual([true, true, false])
			},
		)

		it('fails the planted exponent flip in every block of its tensor', () => {
			const header = requireValue(read.header, 'the file’s header')
			const live = requireValue(read.live?.get(STUDY_QWEN4B_TENSOR), 'the live read')
			const { format, tally, row, product } = requireValue(
				read.records?.find((record) => record.name === STUDY_QWEN4B_TENSOR),
				'the flipped tensor’s row',
			)
			const tensor = requireValue(
				header.tensors.find((entry) => entry.name === STUDY_QWEN4B_TENSOR),
				'the flipped tensor',
			)
			const plant = flipStudyScales(
				live.data,
				isolateDecodeTensor(header, tensor),
				STUDY_QWEN4B_TENSOR,
			)
			const change = scanDecodeChange(live.data, plant.bytes)
			const found = findDecodeReference(requireValue(read.reference, 'the reference'), tensor)
			const planted = readDecodeTensor(tensor, plant.bytes, live.truth, found.precision)
			const control = readDecodeControl(
				readArchitecture(header.metadata),
				tensor,
				live.data,
				plant.bytes,
				computeDecodeCenter(tensor).row,
			)
			console.info(
				`Planted flip: ${JSON.stringify({ change, failed: planted.failed, blocks: planted.blocks.length, ratio: planted.ratio, control })}`,
			)
			expect(live.entry).toStrictEqual({
				name: STUDY_QWEN4B_TENSOR,
				format,
				tally,
				row,
				product,
			})
			expect(live.entry.tally.failed).toBe(0)
			expect([plant.named, change.count]).toStrictEqual([
				DECODE_FLIP_CONTROL.changed,
				DECODE_FLIP_CONTROL.changed,
			])
			expect(planted.failed).toBe(DECODE_FLIP_CONTROL.failed)
			expect(planted.blocks).toHaveLength(DECODE_FLIP_CONTROL.blocks)
			expect([
				control.honest.passed,
				control.planted.passed,
				control.mismatched.passed,
			]).toStrictEqual([true, true, false])
		})
	})
})
