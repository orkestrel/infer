import type { BackboneOptions } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	buildMatrixParts,
	buildPassBinding,
	buildPassWeights,
	computeMemoryLayout,
	computePassGroups,
	computePassStateLayout,
	computePassTable,
	computeRotaryImage,
	computeRotaryTable,
	isInferError,
	PASS_PROGRAMS,
	planPasses,
	readFloatBits,
	repackQ8_0Run,
	resolvePassProgram,
} from '@src/core'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	PASS_ARCHITECTURE,
	PASS_LIMITS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

describe('planPasses', () => {
	const held: { llama?: BackboneOptions; hybrid?: BackboneOptions } = {}

	beforeAll(async () => {
		held.llama = await createBackboneOptions(buildTinyBase(), 12)
		held.hybrid = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		await Promise.all([held.llama.executor.destroy(), held.hybrid.executor.destroy()])
	})

	it('plans a cold forward whose every binding sits aligned inside its buffer and within the limits', () => {
		for (const options of [
			requireValue(held.llama, 'the llama options'),
			requireValue(held.hybrid, 'the hybrid options'),
		]) {
			const { architecture, limit } = options.context
			const plan = planPasses({
				architecture,
				weights: options.weights,
				limit,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: architecture.layers,
			})
			expect(plan.caches.buffers.length).toBeGreaterThanOrEqual(1)
			expect(plan.buffers).toStrictEqual([
				computePassStateLayout(architecture, limit).length,
				computePassTable({
					architecture,
					weights: options.weights,
					limit,
					limits: PASS_LIMITS,
					count: 3,
					past: 0,
					depth: architecture.layers,
				}) +
					4 * limit * architecture.rotary,
				...plan.caches.buffers,
			])
			expect(plan.passes[0]?.program).toBe('embed')
			expect(plan.passes.at(-1)?.program).toBe('add')
			const bindings = plan.passes.flatMap((pass) => pass.bindings)
			expect(
				bindings.filter(
					(binding) =>
						binding.offset % PASS_LIMITS.alignment !== 0 ||
						binding.size % 4 !== 0 ||
						binding.size > PASS_LIMITS.binding ||
						binding.offset + binding.size > (plan.buffers[binding.buffer] ?? 0),
				),
			).toStrictEqual([])
			expect(
				plan.passes.filter((pass) => pass.groups.some((count) => count > PASS_LIMITS.groups)),
			).toStrictEqual([])
			expect(plan.passes.every((pass) => pass.bindings[0]?.buffer === 0)).toBe(true)
		}
	})

	it('runs each block as its mixer and its feed-forward half, the delta blocks cold from row 0 alone', () => {
		const hybrid = requireValue(held.hybrid, 'the hybrid options')
		const { architecture, limit } = hybrid.context
		const input = {
			architecture,
			weights: hybrid.weights,
			limit,
			limits: PASS_LIMITS,
			count: 2,
			past: 0,
			depth: 1,
		}
		const cold = planPasses(input).passes
		const warm = planPasses({ ...input, past: 5 }).passes
		expect(cold.filter((pass) => pass.program === 'recur')).toHaveLength(1)
		expect(cold.filter((pass) => pass.program === 'attend')).toHaveLength(0)
		// The convolve pass's last parameter and the recur pass's tenth say whether the state starts from zeros.
		expect(cold.find((pass) => pass.program === 'convolve')?.parameters.at(-1)).toBe(1)
		expect(warm.find((pass) => pass.program === 'convolve')?.parameters.at(-1)).toBe(0)
		expect(cold.find((pass) => pass.program === 'recur')?.parameters[9]).toBe(1)
		expect(warm.find((pass) => pass.program === 'recur')?.parameters[9]).toBe(0)
		const every = planPasses({ ...input, depth: architecture.layers }).passes
		expect(every.filter((pass) => pass.program === 'attend')).toHaveLength(1)
		expect(every.filter((pass) => pass.program === 'gate')).toHaveLength(
			2 * architecture.layers - 1,
		)
	})

	it('splits the embedding by rows across bindings, covering each row once, when a small binding holds the state', () => {
		const llama = requireValue(held.llama, 'the llama options')
		const { architecture, limit } = llama.context
		const state = computePassStateLayout(architecture, limit).length
		const plan = planPasses({
			architecture,
			weights: llama.weights,
			limit,
			limits: { ...PASS_LIMITS, binding: state },
			count: 1,
			past: 0,
			depth: 1,
		})
		const embeds = plan.passes.filter((pass) => pass.program === 'embed')
		expect(embeds.length).toBeGreaterThan(1)
		// An embed pass's fourth parameter is its first token, and its third its rows.
		expect(embeds.map((pass) => pass.parameters[3])).toStrictEqual(
			embeds.map((_, index) =>
				embeds.slice(0, index).reduce((sum, pass) => sum + (pass.parameters[2] ?? 0), 0),
			),
		)
		expect(embeds.reduce((sum, pass) => sum + (pass.parameters[2] ?? 0), 0)).toBe(
			TINY_ARCHITECTURE.vocabulary,
		)
	})

	it('refuses rows past the limit, no rows, and a depth past the blocks with ARGUMENT', () => {
		const llama = requireValue(held.llama, 'the llama options')
		const { architecture, limit } = llama.context
		const input = {
			architecture,
			weights: llama.weights,
			limit,
			limits: PASS_LIMITS,
			count: 2,
			past: 0,
			depth: 1,
		}
		for (const change of [
			{ count: 0 },
			{ past: limit - 1 },
			{ depth: architecture.layers + 1 },
			{ past: -1 },
		]) {
			const error = captureError(() => planPasses({ ...input, ...change }))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		}
		expect(planPasses({ ...input, past: limit - 2 }).passes.length).toBeGreaterThan(0)
	})

	it('refuses a state past the binding limit, and a buffer past the buffer limit, with DEVICE', () => {
		const llama = requireValue(held.llama, 'the llama options')
		const { architecture, limit } = llama.context
		const state = computePassStateLayout(architecture, limit).length
		const input = {
			architecture,
			weights: llama.weights,
			limit,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: 1,
		}
		for (const limits of [
			{ ...PASS_LIMITS, binding: state - 4 },
			{ ...PASS_LIMITS, buffer: state - 4 },
		]) {
			const error = captureError(() => planPasses({ ...input, limits }))
			expect(isInferError(error) && error.code).toBe('DEVICE')
		}
	})
})

describe('buildPassWeights', () => {
	const held: { hybrid?: BackboneOptions } = {}

	beforeAll(async () => {
		held.hybrid = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		await held.hybrid.executor.destroy()
	})

	it('copies the weights, repacks each Q8_0 run in place, and appends the rotary table', () => {
		const hybrid = requireValue(held.hybrid, 'the hybrid options')
		const { architecture, limit, memory } = hybrid.context
		const input = {
			architecture,
			weights: hybrid.weights,
			limit,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: 1,
		}
		const bytes = new Uint8Array(memory.buffer)
		const weights = buildPassWeights(bytes, input)
		const base = computeMemoryLayout(architecture, limit).weights
		const { embedding, norm } = hybrid.weights
		expect(embedding.format).toBe('Q8_0')
		const size = (embedding.rows * architecture.dimension * 34) / 32
		expect(weights.length).toBe(planPasses(input).buffers[1])
		expect(weights.subarray(embedding.offset - base, embedding.offset - base + size)).toStrictEqual(
			repackQ8_0Run(bytes.subarray(embedding.offset, embedding.offset + size)),
		)
		expect(weights.subarray(norm - base, norm - base + 4 * architecture.dimension)).toStrictEqual(
			bytes.subarray(norm, norm + 4 * architecture.dimension),
		)
		const table = computePassTable(input)
		expect(new Float32Array(weights.buffer, table)).toStrictEqual(
			computeRotaryImage(architecture, limit),
		)
	})
})

describe('repackQ8_0Run', () => {
	it("moves every block's 32 codes ahead, block after block, then every block's scale", () => {
		const blocks = Uint8Array.from({ length: 68 }, (_, index) => index)
		const packed = repackQ8_0Run(blocks)
		expect(Array.from(packed.subarray(0, 32))).toStrictEqual(
			Array.from({ length: 32 }, (_, at) => at + 2),
		)
		expect(Array.from(packed.subarray(32, 64))).toStrictEqual(
			Array.from({ length: 32 }, (_, at) => at + 36),
		)
		expect(Array.from(packed.subarray(64))).toStrictEqual([0, 1, 34, 35])
	})

	it('returns any window of a repacked run equal to the same window of the whole run', () => {
		// Three whole blocks and 5 stray bytes, which no window reads.
		const blocks = Uint8Array.from({ length: 107 }, (_, index) => (index * 37 + 11) % 256)
		const whole = Array.from({ length: 102 }, (_, at) =>
			at < 96
				? blocks[Math.floor(at / 32) * 34 + 2 + (at % 32)]
				: blocks[Math.floor((at - 96) / 2) * 34 + (at % 2)],
		)
		expect(Array.from(repackQ8_0Run(blocks))).toStrictEqual(whole)
		for (const [start, end] of [
			[0, 102],
			[0, 0],
			[5, 9],
			[31, 33],
			[17, 80],
			[95, 97],
			[60, 101],
			[96, 102],
			[97, 100],
			[101, 102],
		] as const) {
			expect(Array.from(repackQ8_0Run(blocks, start, end))).toStrictEqual(whole.slice(start, end))
		}
		expect(Array.from(repackQ8_0Run(blocks, 50))).toStrictEqual(whole.slice(50))
	})
})

describe('computeRotaryImage', () => {
	it('rounds the rotary table once, a fourth-axis pair turning by position 0', () => {
		const table = computeRotaryTable(PASS_ARCHITECTURE, 8)
		expect(computeRotaryImage(PASS_ARCHITECTURE, 8)).toStrictEqual(Float32Array.from(table))
		const sectioned = { ...PASS_ARCHITECTURE, sections: [1, 1, 0, 1] }
		const image = computeRotaryImage(sectioned, 8)
		// Pair 2 sits in the fourth axis, so every row's pair 2 holds position 0's cosine and sine.
		expect([image[2 * (5 * 4 + 2)], image[2 * (5 * 4 + 2) + 1]]).toStrictEqual([1, 0])
		expect(image[2 * (5 * 4)]).toBe(Math.fround(table[2 * (5 * 4)] ?? 0))
	})
})

describe('resolvePassProgram', () => {
	it('picks the decode entry below 4 activation rows and the tile32 entry from 4', () => {
		const pass = { program: 'multiply', format: 'Q8_0', bindings: [], groups: [1, 1, 1] } as const
		expect(resolvePassProgram({ ...pass, parameters: [0, 0, 1, 32, 0, 0, 1, 3] }).entry).toBe(
			'decode',
		)
		expect(resolvePassProgram({ ...pass, parameters: [0, 0, 1, 32, 0, 0, 1, 4] }).entry).toBe(
			'tile32',
		)
	})

	it('resolves every program and refuses a format-less embed with ARGUMENT', () => {
		for (const program of PASS_PROGRAMS) {
			const selection = resolvePassProgram({
				program,
				format: 'Q4_K',
				bindings: [],
				groups: [1, 1, 1],
				parameters: [0, 0, 0, 0, 0, 0, 0, 1],
			})
			expect(selection.program).toBe(program)
		}
		const error = captureError(() =>
			resolvePassProgram({ program: 'embed', bindings: [], groups: [1, 1, 1], parameters: [] }),
		)
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})
})

describe('readFloatBits', () => {
	it('reads single-precision bits, a signed zero and the least subnormal included', () => {
		expect([readFloatBits(1), readFloatBits(-0), readFloatBits(2 ** -149)]).toStrictEqual([
			0x3f80_0000, 0x8000_0000, 1,
		])
	})
})

describe('computePassGroups', () => {
	it('spreads workgroups past the per-axis limit onto the y axis, and refuses past its square with DEVICE', () => {
		expect(computePassGroups(70_000, PASS_LIMITS)).toStrictEqual([65_535, 2, 1])
		expect(computePassGroups(0, PASS_LIMITS)).toStrictEqual([1, 1, 1])
		const error = captureError(() => computePassGroups(65_535 * 65_535 + 1, PASS_LIMITS))
		expect(isInferError(error) && error.code).toBe('DEVICE')
	})
})

describe('buildPassBinding', () => {
	it('rounds the offset down to the alignment and the size up to a word, and refuses past the binding limit', () => {
		expect(buildPassBinding(1, 1_000, 1_062, PASS_LIMITS)).toStrictEqual([
			{ buffer: 1, offset: 768, size: 296 },
			232,
		])
		const error = captureError(() => buildPassBinding(0, 0, PASS_LIMITS.binding + 1, PASS_LIMITS))
		expect(isInferError(error) && error.code).toBe('DEVICE')
	})
})

describe('buildMatrixParts', () => {
	it("binds a Q8_0 part's codes and scales apart, its rows within the binding limit", () => {
		const parts = buildMatrixParts(
			{ ...PASS_LIMITS, binding: 1_024 },
			{ offset: 0, format: 'Q8_0', rows: 40 },
			96,
		)
		// Codes take 96 bytes a row from byte 0 and scales 6 a row from byte 3,840; a part's first row
		// sits 192 bytes past its aligned binding from the second part on, so those parts hold 8 rows.
		expect(parts.map(([first, rows]) => [first, rows])).toStrictEqual([
			[0, 10],
			[10, 8],
			[18, 8],
			[26, 8],
			[34, 6],
		])
		const [, , bindings, offsets] = requireValue(parts[1], 'the second part')
		expect(bindings).toStrictEqual([
			{ buffer: 1, offset: 768, size: 960 },
			{ buffer: 1, offset: 3_840, size: 108 },
		])
		expect(offsets).toStrictEqual([192, 60])
	})

	it('refuses a binding that holds no row with DEVICE', () => {
		const error = captureError(() =>
			buildMatrixParts({ ...PASS_LIMITS, binding: 64 }, { offset: 0, format: 'F32', rows: 4 }, 96),
		)
		expect(isInferError(error) && error.code).toBe('DEVICE')
	})
})
