import type { PassDevice } from '../../../setupBrowser.js'
import type { OptimizerStep, PassDispatch, ShaderFeatures, TrainPlan } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createWGSLFragment, createWGSLProgram, createWGSLSession } from '@orkestrel/wgsl'
import {
	BACKWARD_PROGRAMS,
	buildAttendPass,
	buildExpertPass,
	buildFactorPass,
	buildGatePass,
	buildMixturePass,
	buildPassBuffers,
	buildPassValues,
	buildRoutePasses,
	computeExpertRoute,
	createGraphicsBackward,
	createKernelBackward,
	createPassBuffer,
	FORWARD_FAMILIES,
	FORWARD_FRAGMENTS,
	fusePasses,
	narrowHalf,
	PASS_PROGRAMS,
	planPasses,
	repackQ8_0Run,
	resolvePassProgram,
	widenTensor,
} from '@src/core'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildCompressedBase,
	buildEmbedCase,
	buildMoEBase,
	buildMultiplyCase,
	buildPassBlockCase,
	buildPassFaultCase,
	buildPassKernelCase,
	buildTinyHybridBase,
	checkPassOutput,
	createBackboneOptions,
	matchesBits,
	PASS_BLOCK_CASES,
	PASS_BLOCK_TOKENS,
	PASS_FAULT_ROW,
	PASS_KERNEL_CASES,
	PASS_NIBBLES,
	PASS_SPLIT_BINDING,
	pickKernelBackwardOptions,
	TINY_HYBRID_LIMIT,
	writeMoEFormatSlice,
} from '../../../setup.js'
import {
	openPassDevice,
	runBatchedMultiplyFast,
	runMoEFastPass,
	runPassCase,
	runRaggedAttendSlotsPass,
} from '../../../setupBrowser.js'

// Each pass program runs alone on hand tensors on this page's WebGPU device, then the planner runs
// whole blocks of the tiny bases, each within its bound of the CPU path fixed before the device ran.
// Both suites run on the one device the first of them opens.
const held: { opened?: PassDevice | undefined } = {}

describe('FORWARD_PROGRAMS', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

	afterAll(() => {
		held.opened?.device.destroy()
		held.opened = undefined
	})

	it('covers every pass program with a kernel case, a planned and fused granitemoe or hybrid block, or an expertBucket dispatch', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const options = await createBackboneOptions(buildMoEBase(), 8)
		await options.executor.destroy()
		const planned = planPasses({
			architecture: options.context.architecture,
			weights: options.weights,
			limit: 8,
			limits: opened.limits,
			count: 3,
			past: 0,
			depth: options.context.architecture.layers,
		}).passes
		const plannedSingle = planPasses({
			architecture: options.context.architecture,
			weights: options.weights,
			limit: 8,
			limits: opened.limits,
			count: 1,
			past: 1,
			depth: options.context.architecture.layers,
		}).passes
		const hybrid = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		await hybrid.executor.destroy()
		const plannedHybrid = planPasses({
			architecture: hybrid.context.architecture,
			weights: hybrid.weights,
			limit: TINY_HYBRID_LIMIT,
			limits: opened.limits,
			count: 1,
			past: 0,
			depth: hybrid.context.architecture.layers,
		}).passes
		const bucket: PassDispatch = {
			program: 'expertBucket',
			bindings: [
				{ buffer: 0, offset: 0, size: 24 },
				{ buffer: 1, offset: 0, size: 128 },
			],
			groups: [1, 1, 1],
			parameters: [0, 6, 4, 7, 2, 2],
		}
		const programs = new Set([
			...PASS_KERNEL_CASES.flatMap(([name]) =>
				buildPassKernelCase(name, opened.limits).steps.flatMap((step) =>
					step.passes.map((pass) => pass.program),
				),
			),
			...planned.map((pass) => pass.program),
			...fusePasses(planned, { limits: opened.limits, strict: true }).map((pass) => pass.program),
			...fusePasses(plannedSingle, { limits: opened.limits, strict: false }).map(
				(pass) => pass.program,
			),
			...fusePasses(plannedHybrid, { limits: opened.limits, strict: true }).map(
				(pass) => pass.program,
			),
			...fusePasses([bucket], { limits: opened.limits, strict: false }).map((pass) => pass.program),
		])
		expect([...programs].toSorted()).toStrictEqual([...PASS_PROGRAMS].toSorted())
	})

	it('routes, weights, tallies, and lists experts as exact 32-bit words whose float reading is subnormal', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const logits = Float32Array.of(0.1, 2, -1, 1.5, 3, 3, 0, -2, -1, -1, 4, 0.5)
		const state = new Float32Array(96)
		state.set(logits)
		const passes = buildRoutePasses(
			opened.limits,
			{ buffer: 0, offset: 0, size: 384 },
			{
				logits: { offset: 0, stride: 4 },
				routes: 16,
				weights: 32,
				count: 3,
				experts: 4,
				active: 2,
				fault: 48,
				mask: 49,
				lists: { counts: 64, items: 80 },
			},
		)
		const output = await runPassCase(opened.device, {
			name: 'route',
			buffers: [new Uint8Array(state.buffer), new Uint8Array(16)],
			steps: [{ writes: [], passes }],
			output: [0, 96],
			reference: new Float64Array(0),
			bounds: new Float64Array(0),
			width: 96,
		})
		const words = new Uint32Array(output.buffer)
		const route = computeExpertRoute(logits, 4, 2, 3, true)
		expect(Array.from(words.subarray(16, 22))).toStrictEqual(Array.from(route.indices))
		expect(Array.from(words.subarray(16, 22))).toStrictEqual([1, 3, 0, 1, 2, 3])
		expect(output[17]).toBeLessThan(1e-38)
		expect(
			Array.from(output.subarray(32, 38), (value, index) =>
				Math.abs(value - (route.weights[index] ?? 0)),
			).every((gap) => gap < 1e-5),
		).toBe(true)
		expect([words[48], words[49]]).toStrictEqual([0, 0b1111])
		expect(Array.from(words.subarray(64, 69))).toStrictEqual([0, 1, 3, 4, 6])
		expect(Array.from(words.subarray(80, 86))).toStrictEqual([2, 0, 3, 4, 1, 5])
	})

	it('sets the route fault word for a non-finite router logit', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const state = new Float32Array(96)
		state.set(Float32Array.of(0.1, 2, -1, 1.5, 3, Number.NaN, 0, -2, -1, -1, 4, 0.5))
		const output = await runPassCase(opened.device, {
			name: 'route fault',
			buffers: [new Uint8Array(state.buffer), new Uint8Array(16)],
			steps: [
				{
					writes: [],
					passes: buildRoutePasses(
						opened.limits,
						{ buffer: 0, offset: 0, size: 384 },
						{
							logits: { offset: 0, stride: 4 },
							routes: 16,
							weights: 32,
							count: 3,
							experts: 4,
							active: 2,
							fault: 48,
							mask: 49,
						},
					),
				},
			],
			output: [48, 1],
			reference: new Float64Array(0),
			bounds: new Float64Array(0),
			width: 1,
		})
		expect(new Uint32Array(output.buffer)[0]).toBe(1)
	})

	it.for(['F32', 'Q8_0'] as const)(
		'multiplies each routed item by its %s expert and its transpose, writing zero past the expert count',
		async (format) => {
			const opened = requireValue(held.opened, 'the pass device')
			const [experts, rows, columns] = [3, 8, 32]
			const stride = format === 'F32' ? 4 * rows * columns : (rows * columns * 34) / 32
			const stored = new Uint8Array(experts * stride)
			writeMoEFormatSlice(stored, 0, format, experts * rows * columns, 9)
			const weights = new Uint8Array(experts * stride)
			for (let expert = 0; expert < experts; expert += 1) {
				const slice = stored.subarray(expert * stride, (expert + 1) * stride)
				weights.set(format === 'F32' ? slice : repackQ8_0Run(slice), expert * stride)
			}
			const matrices = Array.from({ length: experts }, (_, expert) =>
				widenTensor(stored.subarray(expert * stride, (expert + 1) * stride), format),
			)
			const routes = [2, 0, 1, 7]
			const state = new Float32Array(448)
			state.set(Float32Array.from({ length: 2 * columns }, (_, at) => ((at % 7) - 3) * 0.125))
			state.set(
				Float32Array.from({ length: 4 * rows }, (_, at) => ((at % 5) - 2) * 0.25),
				256,
			)
			new Uint32Array(state.buffer).set(routes, 64)
			const binding = { buffer: 0, offset: 0, size: 4 * state.length }
			const stack = { offset: 0, format, rows, experts, stride }
			const output = await runPassCase(opened.device, {
				name: `expert ${format}`,
				buffers: [new Uint8Array(state.buffer), weights],
				steps: [
					{
						writes: [],
						passes: [
							buildExpertPass(opened.limits, binding, stack, {
								columns,
								count: 4,
								routes: 64,
								source: { offset: 0, stride: columns, spread: 2 },
								destination: { offset: 128, stride: rows },
								accumulate: false,
								transpose: false,
							}),
							buildExpertPass(opened.limits, binding, stack, {
								columns,
								count: 4,
								routes: 64,
								source: { offset: 256, stride: rows, spread: 1 },
								destination: { offset: 320, stride: columns },
								accumulate: false,
								transpose: true,
							}),
						],
					},
				],
				output: [128, 320],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: 320,
			})
			const forward = routes.flatMap((expert, item) =>
				Array.from({ length: rows }, (_, row) => {
					const matrix = matrices[expert]
					return matrix === undefined
						? 0
						: Array.from(
								{ length: columns },
								(__, column) =>
									(matrix[row * columns + column] ?? 0) *
									(state[Math.floor(item / 2) * columns + column] ?? 0),
							).reduce((sum, value) => sum + value, 0)
				}),
			)
			const gradient = routes.flatMap((expert, item) =>
				Array.from({ length: columns }, (_, column) => {
					const matrix = matrices[expert]
					return matrix === undefined
						? 0
						: Array.from(
								{ length: rows },
								(__, row) =>
									(state[256 + item * rows + row] ?? 0) * (matrix[row * columns + column] ?? 0),
							).reduce((sum, value) => sum + value, 0)
				}),
			)
			const gaps = [
				...forward.map(
					(value, index) => Math.abs(value - (output[index] ?? 0)) / (1 + Math.abs(value)),
				),
				...gradient.map(
					(value, index) => Math.abs(value - (output[192 + index] ?? 0)) / (1 + Math.abs(value)),
				),
			]
			expect(Math.max(...gaps)).toBeLessThan(1e-5)
			expect(Array.from(output.subarray(24, 32))).toStrictEqual(Array.from({ length: 8 }, () => 0))
			expect(forward.slice(24).every((value) => value === 0)).toBe(true)
			expect(forward.slice(0, 24).some((value) => value !== 0)).toBe(true)
		},
	)

	it('mixes each token routed outputs by their weights and scales rows by one factor', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const state = new Float32Array(64)
		state.set(Float32Array.from({ length: 16 }, (_, at) => at - 6))
		state.set(Float32Array.of(0.25, 0.75, 0.5, 0.5), 16)
		const binding = { buffer: 0, offset: 0, size: 256 }
		const output = await runPassCase(opened.device, {
			name: 'mixture and factor',
			buffers: [new Uint8Array(state.buffer), new Uint8Array(16)],
			steps: [
				{
					writes: [],
					passes: [
						buildMixturePass(opened.limits, binding, {
							output: { offset: 0, stride: 4 },
							weights: 16,
							active: 2,
							destination: { offset: 32, stride: 4 },
							count: 2,
							width: 4,
							accumulate: false,
						}),
						buildFactorPass(opened.limits, binding, {
							source: { offset: 32, stride: 4 },
							destination: { offset: 48, stride: 4 },
							count: 2,
							width: 4,
							scale: 0.5,
						}),
					],
				},
			],
			output: [32, 24],
			reference: new Float64Array(0),
			bounds: new Float64Array(0),
			width: 24,
		})
		const mixed = [
			0.25 * -6 + 0.75 * -2,
			0.25 * -5 + 0.75 * -1,
			0.25 * -4 + 0.75 * 0,
			0.25 * -3 + 0.75 * 1,
			0.5 * 2 + 0.5 * 6,
			0.5 * 3 + 0.5 * 7,
			0.5 * 4 + 0.5 * 8,
			0.5 * 5 + 0.5 * 9,
		]
		expect(Array.from(output.subarray(0, 8))).toStrictEqual(mixed)
		expect(Array.from(output.subarray(16, 24))).toStrictEqual(mixed.map((value) => value / 2))
	})

	it.for(PASS_KERNEL_CASES.map(([name]) => name))(
		'holds the %s case within its bound of the CPU path',
		async (name) => {
			const opened = requireValue(held.opened, 'the pass device')
			const kase = buildPassKernelCase(name, opened.limits)
			const check = checkPassOutput(kase, await runPassCase(opened.device, kase))
			expect(check.refusal).toBeUndefined()
			expect(
				check.ratio,
				`${name} on ${opened.vendor}: element ${check.worst}`,
			).toBeLessThanOrEqual(1)
		},
	)

	it.for(['nibble', 'q5', 'ql', 'scale'] as const)(
		'fails the planted %s decoder fault in its own row alone',
		async (fault) => {
			const opened = requireValue(held.opened, 'the pass device')
			const kase = buildPassFaultCase(fault, opened.limits)
			const check = checkPassOutput(kase, await runPassCase(opened.device, kase))
			expect(check.ratio).toBeGreaterThan(1)
			expect([...new Set(check.failing.map((index) => index % kase.width))]).toStrictEqual([
				PASS_FAULT_ROW,
			])
		},
	)

	it('lands a nibble swap in the Q4_K unpack past its bound', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const [order, swapped] = PASS_NIBBLES
		const reader = FORWARD_FRAGMENTS.readerQ4_K
		expect(reader.source.replace(order, swapped)).not.toBe(reader.source)
		const mutatedReader = createWGSLFragment({
			name: reader.name,
			source: reader.source.replace(order, swapped),
			uses: [...reader.uses],
		})
		const kase = buildEmbedCase('Q4_K', opened.limits)
		const check = checkPassOutput(
			kase,
			await runPassCase(opened.device, kase, (program) =>
				createWGSLProgram({
					name: program.name,
					entry: program.entry,
					slots: program.slots,
					uniform: program.uniform,
					uses: program.fragments.map((fragment) =>
						fragment === reader ? mutatedReader : fragment,
					),
				}),
			),
		)
		expect(check.ratio).toBeGreaterThan(1)
	})

	it.for([
		['F32', 3],
		['Q8_0', 3],
		['F32', 9],
		['Q8_0', 9],
	] as const)(
		'equals the unsplit %s product over %s rows when a small binding splits the matrix',
		async ([format, count]) => {
			const opened = requireValue(held.opened, 'the pass device')
			const whole = buildMultiplyCase(format, count, opened.limits)
			const split = buildMultiplyCase(format, count, {
				...opened.limits,
				binding: PASS_SPLIT_BINDING,
			})
			expect(whole.steps[0]?.passes).toHaveLength(1)
			expect(split.steps[0]?.passes.length).toBeGreaterThan(1)
			expect(
				matchesBits(
					await runPassCase(opened.device, split),
					await runPassCase(opened.device, whole),
				),
			).toBe(true)
		},
	)

	it.for(['F32', 'Q8_0'] as const)(
		'equals the unsplit %s embedding when a small binding splits it',
		async (format) => {
			const opened = requireValue(held.opened, 'the pass device')
			const whole = buildEmbedCase(format, opened.limits)
			const split = buildEmbedCase(format, { ...opened.limits, binding: PASS_SPLIT_BINDING })
			expect(split.steps[0]?.passes.length).toBeGreaterThan(1)
			expect(
				matchesBits(
					await runPassCase(opened.device, split),
					await runPassCase(opened.device, whole),
				),
			).toBe(true)
		},
	)

	it('matches the CPU reference within 1e-4 on multiply.Q8_0.fast and multiply.Q8_0.gateFast across 11 batched rows', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const count = 11
		const kase = buildMultiplyCase('Q8_0', count, opened.limits)
		const baseStep = requireValue(kase.steps[0], 'Q8_0 step')
		const fastPasses = fusePasses(baseStep.passes, { limits: opened.limits, strict: false })
		expect(resolvePassProgram(requireValue(fastPasses[0], 'fast pass'))).toStrictEqual({
			program: 'multiply',
			format: 'Q8_0',
			entry: 'fast',
		})
		const fastOut = await runPassCase(opened.device, {
			...kase,
			steps: [{ ...baseStep, passes: fastPasses }],
		})
		const multMaxDiff = fastOut.reduce(
			(best, val, index) => Math.max(best, Math.abs(val - (kase.reference[index] ?? 0))),
			0,
		)
		expect(multMaxDiff).toBeLessThanOrEqual(1e-4)
		const fastCheck = checkPassOutput(kase, fastOut)
		expect(fastCheck.refusal).toBeUndefined()
		expect(fastCheck.ratio).toBeLessThanOrEqual(1)

		// Now fuse multiply + gate at count = 11 into multiply.Q8_0.gateFast and verify SwiGLU output.
		const width = kase.width
		const half = width / 2
		const baseState = requireValue(kase.buffers[0], 'state buffer')
		const gateDestWords = baseState.byteLength / 4
		const extendedState = new Uint8Array(baseState.byteLength + count * half * 4)
		extendedState.set(baseState)
		const stateBind = { buffer: 0, offset: 0, size: extendedState.byteLength }
		const baseMult = requireValue(baseStep.passes[0], 'base multiply')
		const gateInput = [
			{
				...baseMult,
				bindings: [stateBind, ...baseMult.bindings.slice(1)],
			},
			buildGatePass(opened.limits, stateBind, {
				source: kase.output[0],
				destination: gateDestWords,
				width: half,
				count,
			}),
		]
		const gateFused = fusePasses(gateInput, { limits: opened.limits, strict: false })
		expect(gateFused).toHaveLength(1)
		expect(resolvePassProgram(requireValue(gateFused[0], 'gateFast pass'))).toStrictEqual({
			program: 'multiply',
			format: 'Q8_0',
			entry: 'gateFast',
		})
		const gateRef = Float64Array.from({ length: count * half }, (_, index) => {
			const token = Math.floor(index / half)
			const col = index % half
			const g = kase.reference[token * width + col] ?? 0
			const u = kase.reference[token * width + half + col] ?? 0
			return (g / (1 + Math.exp(-g))) * u
		})
		const gateOut = await runPassCase(opened.device, {
			name: 'multiply Q8_0 gateFast 11',
			buffers: [extendedState, ...kase.buffers.slice(1)],
			steps: [{ writes: [], passes: gateFused }],
			output: [gateDestWords, count * half],
			reference: gateRef,
			bounds: kase.bounds.slice(0, count * half),
			width: half,
		})
		const gateMaxDiff = gateOut.reduce(
			(best, val, index) => Math.max(best, Math.abs(val - (gateRef[index] ?? 0))),
			0,
		)
		expect(gateMaxDiff).toBeLessThanOrEqual(1e-4)
	})

	it.for(['F32', 'BF16', 'Q4_K', 'Q6_K'] as const)(
		'matches CPU reference within 1e-4 on multiply.%s.{fast,gateFast} across batched rows (count = 1, 4, 8, 11)',
		async (format) => {
			const opened = requireValue(held.opened, 'the pass device')
			for (const count of [1, 4, 8, 11]) {
				const result = await runBatchedMultiplyFast(opened, format, count)
				expect(result.multEntry).toStrictEqual({ program: 'multiply', format, entry: 'fast' })
				expect(result.gateEntry).toStrictEqual({ program: 'multiply', format, entry: 'gateFast' })
				expect(result.multMaxDiff).toBeLessThanOrEqual(1e-4)
				expect(result.gateMaxDiff).toBeLessThanOrEqual(1e-4)
				expect(result.multCheck.refusal).toBeUndefined()
				expect(result.multCheck.ratio).toBeLessThanOrEqual(1)
			}
		},
	)

	it('matches CPU reference within 1e-4 on odd-column multiply.F32.{fast,gateFast} at count = 5 and columns = 5', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const oddCol = await runBatchedMultiplyFast(opened, 'F32', 5, 5)
		expect(oddCol.multEntry).toStrictEqual({
			program: 'multiply',
			format: 'F32',
			entry: 'fast',
		})
		expect(oddCol.gateEntry).toStrictEqual({
			program: 'multiply',
			format: 'F32',
			entry: 'gateFast',
		})
		expect(oddCol.multMaxDiff).toBeLessThanOrEqual(1e-4)
		expect(oddCol.gateMaxDiff).toBeLessThanOrEqual(1e-4)
	})

	it('matches CPU reference within 1e-4 on odd-pair multiply.BF16.{fast,gateFast} at count = 5 and columns = 6', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const oddPair = await runBatchedMultiplyFast(opened, 'BF16', 5, 6)
		expect(oddPair.multEntry).toStrictEqual({
			program: 'multiply',
			format: 'BF16',
			entry: 'fast',
		})
		expect(oddPair.gateEntry).toStrictEqual({
			program: 'multiply',
			format: 'BF16',
			entry: 'gateFast',
		})
		expect(oddPair.multMaxDiff).toBeLessThanOrEqual(1e-4)
		expect(oddPair.gateMaxDiff).toBeLessThanOrEqual(1e-4)
	})

	it.for(['F32', 'BF16', 'Q8_0', 'Q4_K', 'Q6_K'] as const)(
		'matches CPU reference within 1e-4 on non-multiple-of-8 rows multiply.%s.{fast,gateFast} at rows = 12 and count = 5',
		async (format) => {
			const opened = requireValue(held.opened, 'the pass device')
			const columns = format === 'Q8_0' ? 64 : format === 'F32' || format === 'BF16' ? 8 : 256
			const result = await runBatchedMultiplyFast(opened, format, 5, columns, 12)
			expect(result.multEntry).toStrictEqual({ program: 'multiply', format, entry: 'fast' })
			expect(result.gateEntry).toStrictEqual({ program: 'multiply', format, entry: 'gateFast' })
			expect(result.multMaxDiff).toBeLessThanOrEqual(1e-4)
			expect(result.gateMaxDiff).toBeLessThanOrEqual(1e-4)
			expect(result.multCheck.refusal).toBeUndefined()
			expect(result.multCheck.ratio).toBeLessThanOrEqual(1)
		},
	)

	it.for(['BF16', 'Q4_K', 'Q6_K'] as const)(
		'matches CPU reference within 5e-4 on %s expert.fast and expertGate.fast including out-of-range zeroing',
		async (format) => {
			const opened = requireValue(held.opened, 'the pass device')
			const result = await runMoEFastPass(opened, format)
			expect(result.expertEntry).toStrictEqual({ program: 'expert', format, entry: 'fast' })
			expect(result.gateEntry).toStrictEqual({ program: 'expertGate', format, entry: 'fast' })
			expect(result.expertMaxDiff).toBeLessThanOrEqual(1e-4)
			expect(result.gateMaxDiff).toBeLessThanOrEqual(5e-4)
			expect(result.expertOutZero).toBe(true)
			expect(result.gateOutZero).toBe(true)
		},
	)

	it('produces bit-identical routes and weights in route.combined for count == 1 and count == 2', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const cases = [
			{
				label: '8-expert',
				experts: 8,
				active: 4,
				row0: Float32Array.of(0.1, -0.3, 0.7, -1.1, 0.5, -0.2, 0.4, -0.8),
				row1: Float32Array.of(0.2, 0.1, -0.5, 0.3, -0.4, 0.8, -0.1, 0.0),
			},
			{
				label: '40-expert asymmetric',
				experts: 40,
				active: 8,
				row0: Float32Array.from({ length: 40 }, (_, expert) =>
					expert === 0 ? 0 : -7 - 0.03 * expert,
				),
				row1: Float32Array.from({ length: 40 }, (_, expert) => -0.15 * expert),
			},
		]
		for (const item of cases) {
			const [single, pair] = await Promise.all(
				[1, 2].map(async (count) => {
					const state = new Float32Array(192)
					state.set(item.row0, 0)
					if (count > 1) state.set(item.row1, item.experts)
					const raw = buildRoutePasses(
						opened.limits,
						{ buffer: 0, offset: 0, size: state.byteLength },
						{
							logits: { offset: 0, stride: item.experts },
							routes: 96,
							weights: 128,
							count,
							experts: item.experts,
							active: item.active,
							fault: 160,
							mask: 164,
						},
					)
					const fused = fusePasses(raw, { limits: opened.limits, strict: true })
					expect(fused).toHaveLength(1)
					expect(resolvePassProgram(requireValue(fused[0], 'route.combined pass'))).toStrictEqual({
						program: 'route',
						entry: 'combined',
					})
					const out = await runPassCase(opened.device, {
						name: `route.combined ${item.label} count=${count}`,
						buffers: [new Uint8Array(state.buffer)],
						steps: [{ writes: [], passes: fused }],
						output: [96, 48],
						reference: new Float64Array(48),
						bounds: new Float64Array(48),
						width: 1,
					})
					return new Uint32Array(out.buffer, out.byteOffset, out.length)
				}),
			)
			const singleWords = requireValue(single, `${item.label} count == 1 words`)
			const pairWords = requireValue(pair, `${item.label} count == 2 words`)
			expect(Array.from(singleWords.subarray(0, item.active))).toStrictEqual(
				Array.from(pairWords.subarray(0, item.active)),
			)
			expect(Array.from(singleWords.subarray(32, 32 + item.active))).toStrictEqual(
				Array.from(pairWords.subarray(32, 32 + item.active)),
			)
		}
	})

	it('masks only bits below shape.experts in routeFused when shape.used exceeds shape.experts', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const state = new Float32Array(96)
		state.set(Float32Array.of(0.5, 1.5, -0.25, 0.75), 0)
		const weights = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
		const pass: PassDispatch = {
			program: 'routeFused',
			bindings: [
				{ buffer: 0, offset: 0, size: state.byteLength },
				{ buffer: 1, offset: 0, size: weights.byteLength },
			],
			groups: [1, 1, 1],
			parameters: [0, 4, 0, 16, 32, 48, 4, 6, 64, 68],
		}
		const out = await runPassCase(opened.device, {
			name: 'routeFused experts=4 used=6 mask guard',
			buffers: [new Uint8Array(state.buffer), new Uint8Array(weights.buffer)],
			steps: [{ writes: [], passes: [pass] }],
			output: [64, 5],
			reference: new Float64Array(5),
			bounds: new Float64Array(5),
			width: 1,
		})
		const words = new Uint32Array(out.buffer, out.byteOffset, out.length)
		expect(words[0]).toBe(1)
		expect(words[4]).toBe(0b1111)
	})

	it('buckets routed items into expert tiles of at most tileM items, splitting a large expert and zeroing the tail', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const routes = Uint32Array.of(2, 0, 2, 3, 2, 0)
		const buckets = new Uint8Array(4 * 32)
		const pass: PassDispatch = {
			program: 'expertBucket',
			bindings: [
				{ buffer: 1, offset: 0, size: routes.byteLength },
				{ buffer: 0, offset: 0, size: buckets.byteLength },
			],
			groups: [1, 1, 1],
			parameters: [0, 6, 4, 7, 2, 2],
		}
		const output = await runPassCase(opened.device, {
			name: 'expertBucket items=6 experts=4 tileM=2',
			buffers: [buckets, new Uint8Array(routes.buffer)],
			steps: [{ writes: [], passes: [pass] }],
			output: [0, 32],
			reference: new Float64Array(0),
			bounds: new Float64Array(0),
			width: 32,
		})
		const words = new Uint32Array(output.buffer)
		const itemsBase = 4 + 7 * 3
		expect(Array.from(words.subarray(0, 4))).toStrictEqual([4, itemsBase, 0, 0])
		expect(Array.from(words.subarray(4, itemsBase))).toStrictEqual([
			0, 0, 2, 2, 2, 2, 2, 4, 1, 3, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		])
		const items = Array.from(words.subarray(itemsBase, itemsBase + 6))
		expect(items.slice(0, 2).toSorted((left, right) => left - right)).toStrictEqual([1, 5])
		expect(items.slice(2, 5).toSorted((left, right) => left - right)).toStrictEqual([0, 2, 4])
		expect(items.slice(5)).toStrictEqual([3])
	})

	it('keeps strict attend.main on 2-pass global-peak softmax and promotes !strict to 1-pass attend.fast beyond 64 positions', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const positions = 65
		const state = new Float32Array(256)
		state[0] = 1
		state[16] = -0.1
		state[17] = 0
		for (let i = 2; i < 64; i += 1) state[16 + i] = -100
		state[16 + 64] = 0.2
		state[128] = 1
		const basePass = buildAttendPass(
			opened.limits,
			{ buffer: 0, offset: 0, size: state.byteLength },
			{
				query: { offset: 0, stride: 1, pitch: 1 },
				keys: 16,
				values: 128,
				span: 1,
				destination: { offset: 240, stride: 1 },
				past: positions - 1,
				count: 1,
				heads: 1,
				ratio: 1,
				width: 1,
				scale: 1,
			},
		)
		const fastBasePass = buildAttendPass(
			opened.limits,
			{ buffer: 0, offset: 0, size: state.byteLength },
			{
				query: { offset: 0, stride: 1, pitch: 1 },
				keys: 16,
				values: 128,
				span: 1,
				destination: { offset: 240, stride: 1 },
				past: positions - 1,
				count: 9,
				heads: 1,
				ratio: 1,
				width: 1,
				scale: 1,
			},
		)
		const strictPasses = fusePasses([basePass], { limits: opened.limits, strict: true })
		const decodePasses = fusePasses([basePass], { limits: opened.limits, strict: false })
		const fastPasses = fusePasses([fastBasePass], { limits: opened.limits, strict: false })
		expect(resolvePassProgram(requireValue(strictPasses[0], 'strict attend'))).toStrictEqual({
			program: 'attend',
			entry: 'main',
		})
		expect(resolvePassProgram(requireValue(decodePasses[0], 'decode attend'))).toStrictEqual({
			program: 'attend',
			entry: 'decode',
		})
		expect(resolvePassProgram(requireValue(fastPasses[0], 'fast attend'))).toStrictEqual({
			program: 'attend',
			entry: 'fast',
		})
		const strictOut = await runPassCase(opened.device, {
			name: 'attend.main strict positions=65',
			buffers: [new Uint8Array(state.buffer)],
			steps: [{ writes: [], passes: strictPasses }],
			output: [240, 1],
			reference: Float64Array.of(0),
			bounds: Float64Array.of(1),
			width: 1,
		})
		const decodeOut = await runPassCase(opened.device, {
			name: 'attend.decode positions=65',
			buffers: [new Uint8Array(state.buffer)],
			steps: [{ writes: [], passes: decodePasses }],
			output: [240, 1],
			reference: Float64Array.of(0),
			bounds: Float64Array.of(1),
			width: 1,
		})
		const fastOut = await runPassCase(opened.device, {
			name: 'attend.fast positions=65',
			buffers: [new Uint8Array(state.buffer)],
			steps: [{ writes: [], passes: fastPasses }],
			output: [240, 1],
			reference: Float64Array.of(0),
			bounds: Float64Array.of(1),
			width: 1,
		})
		const expected2Pass = Math.fround(
			Math.fround(Math.exp(Math.fround(-0.1 - 0.2))) /
				Math.fround(
					Math.fround(
						Math.fround(Math.exp(Math.fround(-0.1 - 0.2))) +
							Math.fround(Math.exp(Math.fround(0 - 0.2))),
					) + Math.fround(Math.exp(0)),
				),
		)
		expect(strictOut[0]).toBe(expected2Pass)
		expect(Math.abs((decodeOut[0] ?? 0) - expected2Pass)).toBeLessThan(1e-6)
		expect(Math.abs((fastOut[0] ?? 0) - expected2Pass)).toBeLessThan(1e-6)
	})

	it('isolates heterogeneous per-slot positions and tile peaks in attend.slots and attend.slotsDecode', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const result = await runRaggedAttendSlotsPass(opened)
		expect(result.strictEntry).toStrictEqual({ program: 'attend', entry: 'slots' })
		expect(result.fastEntry).toStrictEqual({ program: 'attend', entry: 'slotsDecode' })
		expect(Math.abs((result.strictOut[0] ?? 0) - result.ref0)).toBeLessThan(1e-5)
		expect(Math.abs((result.strictOut[1] ?? 0) - result.ref1)).toBeLessThan(1e-5)
		expect(Math.abs((result.fastOut[0] ?? 0) - result.ref0)).toBeLessThan(1e-5)
		expect(Math.abs((result.fastOut[1] ?? 0) - result.ref1)).toBeLessThan(1e-5)
	})

	it.for([
		['Q4_K', 9, 'tile32'],
		['Q4_K', 40, 'tile'],
		['BF16', 9, 'tile32'],
		['BF16', 40, 'tile'],
	] as const)(
		'matches CPU reference within 1e-4 on hoisted %s multiply.%s at count=%d and breaks on Q4_K nibble mutation',
		async ([format, count, entry]) => {
			const opened = requireValue(held.opened, 'the pass device')
			const kase = buildMultiplyCase(format, count, opened.limits)
			const lastPass = requireValue(
				kase.steps.at(-1)?.passes.at(-1),
				`the ${format} multiply.${entry} pass`,
			)
			expect(resolvePassProgram(lastPass)).toStrictEqual({
				program: 'multiply',
				format,
				entry,
			})
			const out = await runPassCase(opened.device, kase)
			const check = checkPassOutput(kase, out)
			expect(check.refusal).toBeUndefined()
			expect(check.ratio).toBeLessThanOrEqual(1)
			const targetFrag =
				format === 'Q4_K'
					? requireValue(
							FORWARD_FAMILIES.multiply.Q4_K[entry].fragments.find((frag) =>
								frag.source.includes('q & 0xfu'),
							),
							'the Q4_K tile fragment',
						)
					: undefined
			const mutated =
				targetFrag === undefined
					? undefined
					: createWGSLFragment({
							name: targetFrag.name,
							source: targetFrag.source.replace('q & 0xfu', '(q >> 4u) & 0xfu'),
							uses: [...targetFrag.uses],
							variants: targetFrag.variants.map((variant) => ({
								...variant,
								source: variant.source.replace('q & 0xfu', '(q >> 4u) & 0xfu'),
							})),
						})
			const mutatedCheck =
				mutated === undefined
					? undefined
					: checkPassOutput(
							kase,
							await runPassCase(opened.device, kase, (program) =>
								createWGSLProgram({
									name: program.name,
									entry: program.entry,
									slots: program.slots,
									uniform: program.uniform,
									uses: program.fragments.map((fragment) =>
										fragment === targetFrag ? mutated : fragment,
									),
								}),
							),
						)
			expect(mutatedCheck === undefined ? 2 : mutatedCheck.ratio).toBeGreaterThan(1)
		},
	)

	it.for([64, 256])(
		'matches Float64 attention reference across GQA ratio=4 (heads=8, groups=2, width=%d) in attend.fast, attend.slotsFast, and attend.slotsF16Fast',
		async (width) => {
			const opened = requireValue(held.opened, 'the pass device')
			const count = 9
			const past = 70
			const totalPos = past + count
			const heads = 8
			const groups = 2
			const ratio = 4
			const span = groups * width
			const queryStride = heads * width
			const scale = 1 / Math.sqrt(width)
			const qSize = count * queryStride
			const kvSize = totalPos * span
			const stateLen = qSize + 2 * kvSize + qSize
			const state = new Float32Array(stateLen)
			const qOff = 0
			const kOff = qSize
			const vOff = qSize + kvSize
			const dstOff = qSize + 2 * kvSize
			for (let i = 0; i < qSize; i += 1) {
				state[qOff + i] = (((i * 17) % 19) - 9) * 0.04
			}
			for (let i = 0; i < kvSize; i += 1) {
				state[kOff + i] = (((i * 13) % 23) - 11) * 0.03
				state[vOff + i] = (((i * 29) % 17) - 8) * 0.05
			}
			const references = new Float64Array(qSize)
			for (let token = 0; token < count; token += 1) {
				const positions = past + token + 1
				for (let headIdx = 0; headIdx < heads; headIdx += 1) {
					const bundle = Math.floor(headIdx / ratio)
					const qBase = qOff + token * queryStride + headIdx * width
					const scores = Array.from({ length: positions }, (_, pos) => {
						const kBase = kOff + pos * span + bundle * width
						let dot = 0
						for (let d = 0; d < width; d += 1) {
							dot += (state[qBase + d] ?? 0) * (state[kBase + d] ?? 0)
						}
						return dot * scale
					})
					const peak = Math.max(...scores)
					const weights = scores.map((s) => Math.exp(s - peak))
					const mass = weights.reduce((a, b) => a + b, 0)
					const outBase = token * queryStride + headIdx * width
					for (let d = 0; d < width; d += 1) {
						let acc = 0
						for (let pos = 0; pos < positions; pos += 1) {
							const vBase = vOff + pos * span + bundle * width
							acc += (weights[pos] ?? 0) * (state[vBase + d] ?? 0)
						}
						references[outBase + d] = acc / mass
					}
				}
			}
			const stateBind = { buffer: 0, offset: 0, size: state.byteLength }
			const fastRaw = buildAttendPass(opened.limits, stateBind, {
				query: { offset: qOff, stride: queryStride, pitch: width },
				keys: kOff,
				values: vOff,
				span,
				destination: { offset: dstOff, stride: queryStride },
				past,
				count,
				heads,
				ratio,
				width,
				scale,
			})
			const fastPasses = fusePasses([fastRaw], { limits: opened.limits, strict: false })
			expect(resolvePassProgram(requireValue(fastPasses[0], 'gqa fast'))).toStrictEqual({
				program: 'attend',
				entry: 'fast',
			})
			const fastOut = await runPassCase(opened.device, {
				name: `gqa fast width=${width}`,
				buffers: [new Uint8Array(state.buffer)],
				steps: [{ writes: [], passes: fastPasses }],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			const fastDiff = fastOut.reduce(
				(best, val, idx) => Math.max(best, Math.abs(val - (references[idx] ?? 0))),
				0,
			)
			expect(fastDiff).toBeLessThan(1e-4)

			// Verify batched slotsFast and slotsF16Fast with two heterogeneous slots sharing ratio=4 K/V.
			const slotStride = 2 * kvSize
			const rowTable = 2 * slotStride
			const spanTable = rowTable + 2 * count
			const header = spanTable
			const cacheF32 = new Float32Array(header + 4)
			const cacheF32Words = new Uint32Array(cacheF32.buffer)
			cacheF32.set(state.subarray(kOff, kOff + kvSize), 0)
			cacheF32.set(state.subarray(vOff, vOff + kvSize), kvSize)
			cacheF32.set(state.subarray(kOff, kOff + kvSize), slotStride)
			cacheF32.set(state.subarray(vOff, vOff + kvSize), slotStride + kvSize)
			for (let t = 0; t < count; t += 1) {
				cacheF32Words[rowTable + 2 * t] = t % 2
				cacheF32Words[rowTable + 2 * t + 1] = past + t
			}
			cacheF32Words[header] = slotStride
			cacheF32Words[header + 1] = rowTable
			cacheF32Words[header + 2] = spanTable
			cacheF32Words[header + 3] = 0
			const slotsF32Bind = { buffer: 1, offset: 0, size: cacheF32.byteLength }
			const slotsRaw = buildAttendPass(opened.limits, stateBind, {
				query: { offset: qOff, stride: queryStride, pitch: width },
				keys: 0,
				values: kvSize,
				span,
				destination: { offset: dstOff, stride: queryStride },
				past: totalPos,
				count,
				heads,
				ratio,
				width,
				scale,
			})
			const slotsFastPasses = fusePasses(
				[
					{
						...slotsRaw,
						bindings: [stateBind, slotsF32Bind],
						parameters: [...slotsRaw.parameters, 0, 1],
					},
				],
				{ limits: opened.limits, strict: false },
			)
			expect(resolvePassProgram(requireValue(slotsFastPasses[0], 'gqa slotsFast'))).toStrictEqual({
				program: 'attend',
				entry: 'slotsFast',
			})
			const slotsOut = await runPassCase(opened.device, {
				name: `gqa slotsFast width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF32.buffer)],
				steps: [{ writes: [], passes: slotsFastPasses }],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			const slotsDiff = slotsOut.reduce(
				(best, val, idx) => Math.max(best, Math.abs(val - (references[idx] ?? 0))),
				0,
			)
			expect(slotsDiff).toBeLessThan(1e-4)

			// Packed u32 F16 cache (2 f16 values per u32 word).
			const kvWords = kvSize >> 1
			const f16SlotWords = 2 * kvWords
			const f16RowTable = 2 * f16SlotWords
			const f16Header = f16RowTable + 2 * count
			const stateWords = new Uint32Array(state.buffer)
			const cacheF16Words = new Uint32Array(f16Header + 4)
			for (let s = 0; s < 2; s += 1) {
				const base = s * f16SlotWords
				for (let w = 0; w < kvWords; w += 1) {
					const kLo = narrowHalf(stateWords[kOff + 2 * w] ?? 0)
					const kHi = narrowHalf(stateWords[kOff + 2 * w + 1] ?? 0)
					cacheF16Words[base + w] = kLo | (kHi << 16)
					const vLo = narrowHalf(stateWords[vOff + 2 * w] ?? 0)
					const vHi = narrowHalf(stateWords[vOff + 2 * w + 1] ?? 0)
					cacheF16Words[base + kvWords + w] = vLo | (vHi << 16)
				}
			}
			for (let t = 0; t < count; t += 1) {
				cacheF16Words[f16RowTable + 2 * t] = t % 2
				cacheF16Words[f16RowTable + 2 * t + 1] = past + t
			}
			cacheF16Words[f16Header] = f16SlotWords
			cacheF16Words[f16Header + 1] = f16RowTable
			cacheF16Words[f16Header + 2] = f16Header
			cacheF16Words[f16Header + 3] = 0
			const slotsF16Bind = { buffer: 1, offset: 0, size: cacheF16Words.byteLength }
			const slotsF16Raw = buildAttendPass(opened.limits, stateBind, {
				query: { offset: qOff, stride: queryStride, pitch: width },
				keys: 0,
				values: kvWords,
				span: span >> 1,
				destination: { offset: dstOff, stride: queryStride },
				past: totalPos,
				count,
				heads,
				ratio,
				width,
				scale,
			})
			const slotsF16Pass: PassDispatch = {
				...slotsF16Raw,
				bindings: [stateBind, slotsF16Bind],
				groups: [count * groups, 1, 1],
				parameters: [...slotsF16Raw.parameters, 1, 2],
			}
			expect(resolvePassProgram(slotsF16Pass)).toStrictEqual({
				program: 'attend',
				entry: 'slotsF16Fast',
			})
			const slotsF16Out = await runPassCase(opened.device, {
				name: `gqa slotsF16Fast width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF16Words.buffer)],
				steps: [{ writes: [], passes: [slotsF16Pass] }],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			const slotsF16Diff = slotsF16Out.reduce(
				(best, val, idx) => Math.max(best, Math.abs(val - (references[idx] ?? 0))),
				0,
			)
			expect(slotsF16Out.some((v) => Math.abs(v) > 1e-3)).toBe(true)
			expect(slotsF16Diff).toBeLessThan(1e-3)
			expect(
				slotsF16Out.some(
					(_, idx) => Math.abs((slotsF16Out[idx] ?? 0) + (references[idx] ?? 0)) > 1e-4,
				),
			).toBe(true)
		},
	)

	it.for([64, 256])(
		'matches Float64 attention reference across GQA ratio=4 (heads=8, groups=2, width=%d, count=4) in attend.slotsDecode and attend.slotsF16Decode and writes 0 when positions is 0',
		async (width) => {
			const opened = requireValue(held.opened, 'the pass device')
			const count = 4
			const slotPos = [3, 18, 35, 71] as const
			const totalPos = 72
			const heads = 8
			const groups = 2
			const ratio = 4
			const span = groups * width
			const queryStride = heads * width
			const scale = 1 / Math.sqrt(width)
			const qSize = count * queryStride
			const kvSize = totalPos * span
			const state = new Float32Array(qSize + qSize)
			const qOff = 0
			const dstOff = qSize
			for (let i = 0; i < qSize; i += 1) {
				state[qOff + i] = (((i * 19) % 23) - 11) * 0.04
			}
			const f32SlotElems = 2 * kvSize
			const f32RowTable = 2 * f32SlotElems
			const f32Header = f32RowTable + 2 * count
			const cacheF32 = new Float32Array(f32Header + 4)
			const cacheF32Words = new Uint32Array(cacheF32.buffer)
			for (let s = 0; s < 2; s += 1) {
				const base = s * f32SlotElems
				for (let i = 0; i < kvSize; i += 1) {
					cacheF32[base + i] = ((((i + s * 17) * 13) % 29) - 14) * 0.03
					cacheF32[base + kvSize + i] = ((((i + s * 31) * 7) % 19) - 9) * 0.05
				}
			}
			for (let t = 0; t < count; t += 1) {
				cacheF32Words[f32RowTable + 2 * t] = t % 2
				cacheF32Words[f32RowTable + 2 * t + 1] = slotPos[t] ?? 0
			}
			cacheF32Words[f32Header] = f32SlotElems
			cacheF32Words[f32Header + 1] = f32RowTable
			cacheF32Words[f32Header + 2] = f32Header
			cacheF32Words[f32Header + 3] = 0

			const references = new Float64Array(qSize)
			for (let token = 0; token < count; token += 1) {
				const slot = token % 2
				const slotBase = slot * f32SlotElems
				const positions = Math.min(totalPos, (slotPos[token] ?? 0) + 1)
				for (let headIdx = 0; headIdx < heads; headIdx += 1) {
					const bundle = Math.floor(headIdx / ratio)
					const qBase = qOff + token * queryStride + headIdx * width
					const scores = Array.from({ length: positions }, (_, pos) => {
						const kBase = slotBase + pos * span + bundle * width
						let dot = 0
						for (let d = 0; d < width; d += 1) {
							dot += (state[qBase + d] ?? 0) * (cacheF32[kBase + d] ?? 0)
						}
						return dot * scale
					})
					const peak = Math.max(...scores)
					const weights = scores.map((s) => Math.exp(s - peak))
					const mass = weights.reduce((a, b) => a + b, 0)
					const outBase = token * queryStride + headIdx * width
					for (let d = 0; d < width; d += 1) {
						let sum = 0
						for (let pos = 0; pos < positions; pos += 1) {
							const vBase = slotBase + kvSize + pos * span + bundle * width
							sum += ((weights[pos] ?? 0) / mass) * (cacheF32[vBase + d] ?? 0)
						}
						references[outBase + d] = sum
					}
				}
			}

			const stateBind = { buffer: 0, offset: 0, size: state.byteLength }
			const slotsF32Bind = { buffer: 1, offset: 0, size: cacheF32.byteLength }
			const slotsF32Raw = buildAttendPass(opened.limits, stateBind, {
				query: { offset: qOff, stride: queryStride, pitch: width },
				keys: 0,
				values: kvSize,
				span,
				destination: { offset: dstOff, stride: queryStride },
				past: totalPos,
				count,
				heads,
				ratio,
				width,
				scale,
			})
			const f32Passes = fusePasses(
				[
					{
						...slotsF32Raw,
						bindings: [stateBind, slotsF32Bind],
						parameters: [...slotsF32Raw.parameters, 0, 1],
					},
				],
				{ limits: opened.limits, strict: false },
			)
			expect(resolvePassProgram(requireValue(f32Passes[0], 'slotsDecode'))).toStrictEqual({
				program: 'attend',
				entry: 'slotsDecode',
			})
			const f32Out = await runPassCase(opened.device, {
				name: `gqa slotsDecode width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF32.buffer)],
				steps: [{ writes: [], passes: f32Passes }],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			expect(
				f32Out.reduce(
					(best, val, idx) => Math.max(best, Math.abs(val - (references[idx] ?? 0))),
					0,
				),
			).toBeLessThan(1e-4)

			const kvWords = kvSize >> 1
			const f16SlotWords = 2 * kvWords
			const f16RowTable = 2 * f16SlotWords
			const f16Header = f16RowTable + 2 * count
			const f32Bits = new Uint32Array(cacheF32.buffer)
			const cacheF16Words = new Uint32Array(f16Header + 4)
			for (let s = 0; s < 2; s += 1) {
				const srcBase = s * f32SlotElems
				const dstBase = s * f16SlotWords
				for (let w = 0; w < kvWords; w += 1) {
					const kLo = narrowHalf(f32Bits[srcBase + 2 * w] ?? 0)
					const kHi = narrowHalf(f32Bits[srcBase + 2 * w + 1] ?? 0)
					cacheF16Words[dstBase + w] = kLo | (kHi << 16)
					const vLo = narrowHalf(f32Bits[srcBase + kvSize + 2 * w] ?? 0)
					const vHi = narrowHalf(f32Bits[srcBase + kvSize + 2 * w + 1] ?? 0)
					cacheF16Words[dstBase + kvWords + w] = vLo | (vHi << 16)
				}
			}
			for (let t = 0; t < count; t += 1) {
				cacheF16Words[f16RowTable + 2 * t] = t % 2
				cacheF16Words[f16RowTable + 2 * t + 1] = slotPos[t] ?? 0
			}
			cacheF16Words[f16Header] = f16SlotWords
			cacheF16Words[f16Header + 1] = f16RowTable
			cacheF16Words[f16Header + 2] = f16Header
			cacheF16Words[f16Header + 3] = 0
			const slotsF16Bind = { buffer: 1, offset: 0, size: cacheF16Words.byteLength }
			const slotsF16Raw = buildAttendPass(opened.limits, stateBind, {
				query: { offset: qOff, stride: queryStride, pitch: width },
				keys: 0,
				values: kvWords,
				span: span >> 1,
				destination: { offset: dstOff, stride: queryStride },
				past: totalPos,
				count,
				heads,
				ratio,
				width,
				scale,
			})
			const f16Passes = fusePasses(
				[
					{
						...slotsF16Raw,
						bindings: [stateBind, slotsF16Bind],
						parameters: [...slotsF16Raw.parameters, 0, 2],
					},
				],
				{ limits: opened.limits, strict: false },
			)
			expect(resolvePassProgram(requireValue(f16Passes[0], 'slotsF16Decode'))).toStrictEqual({
				program: 'attend',
				entry: 'slotsF16Decode',
			})
			const f16Out = await runPassCase(opened.device, {
				name: `gqa slotsF16Decode width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF16Words.buffer)],
				steps: [{ writes: [], passes: f16Passes }],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			expect(
				f16Out.reduce(
					(best, val, idx) => Math.max(best, Math.abs(val - (references[idx] ?? 0))),
					0,
				),
			).toBeLessThan(1e-3)

			// Zero-position guard: past = 0 yields finite 0.0 without NaN (-inf - (-inf)).
			const zeroF32 = requireValue(f32Passes[0], 'zero f32')
			const zeroF16 = requireValue(f16Passes[0], 'zero f16')
			const zeroF32Out = await runPassCase(opened.device, {
				name: `zero positions slotsDecode width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF32.buffer)],
				steps: [
					{
						writes: [],
						passes: [
							{ ...zeroF32, parameters: zeroF32.parameters.map((v, i) => (i === 8 ? 0 : v)) },
						],
					},
				],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			const zeroF16Out = await runPassCase(opened.device, {
				name: `zero positions slotsF16Decode width=${width}`,
				buffers: [new Uint8Array(state.buffer), new Uint8Array(cacheF16Words.buffer)],
				steps: [
					{
						writes: [],
						passes: [
							{ ...zeroF16, parameters: zeroF16.parameters.map((v, i) => (i === 8 ? 0 : v)) },
						],
					},
				],
				output: [dstOff, qSize],
				reference: new Float64Array(0),
				bounds: new Float64Array(0),
				width: qSize,
			})
			expect(zeroF32Out.every((v) => v === 0)).toBe(true)
			expect(zeroF16Out.every((v) => v === 0)).toBe(true)
		},
	)
})

describe('planPasses', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

	afterAll(() => {
		held.opened?.device.destroy()
		held.opened = undefined
	})

	it.for(PASS_BLOCK_CASES)(
		'holds %s within its bound of the strict CPU forward',
		async ([name, base, limit, split, depth]) => {
			const opened = requireValue(held.opened, 'the pass device')
			const kase = await buildPassBlockCase(
				name,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				split,
				depth,
				opened.limits,
			)
			const check = checkPassOutput(kase, await runPassCase(opened.device, kase))
			expect(check.refusal).toBeUndefined()
			expect(
				check.ratio,
				`${name} on ${opened.vendor}: element ${check.worst}`,
			).toBeLessThanOrEqual(1)
		},
	)

	it('lands a block whose feed-forward normalization reads the wrong gain past its bound', async () => {
		const opened = requireValue(held.opened, 'the pass device')
		const [name, base, limit, split, depth] = requireValue(PASS_BLOCK_CASES[0], 'a block case')
		const kase = await buildPassBlockCase(
			name,
			base(),
			limit,
			PASS_BLOCK_TOKENS,
			split,
			depth,
			opened.limits,
			true,
		)
		expect(checkPassOutput(kase, await runPassCase(opened.device, kase)).ratio).toBeGreaterThan(1)
	})
})

describe('BACKWARD_PROGRAMS skinny F32', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

	afterAll(() => {
		held.opened?.device.destroy()
		held.opened = undefined
	})

	it.for([5, 63] as const)(
		'matches the f64 reference on skinnyMultiply.main over 3 rows of 1000 columns at %s tokens',
		async (count) => {
			const opened = requireValue(held.opened, 'the pass device')
			const [rows, columns] = [3, 1000]
			const weights = Float32Array.from(
				{ length: rows * columns },
				(_, index) => 0.3 + 0.5 * Math.sin(0.37 * index),
			)
			const activations = Float32Array.from(
				{ length: count * columns },
				(_, index) => 0.2 + 0.5 * Math.cos(0.11 * index),
			)
			const state = new Float32Array(count * columns + count * rows)
			state.set(activations)
			const reference = Array.from({ length: count * rows }, (_, index) =>
				Array.from(
					{ length: columns },
					(__, column) =>
						(weights[(index % rows) * columns + column] ?? 0) *
						(activations[Math.floor(index / rows) * columns + column] ?? 0),
				).reduce((sum, value) => sum + value, 0),
			)
			const stateBuffer = createPassBuffer(opened.device, state.byteLength)
			const weightBuffer = createPassBuffer(opened.device, weights.byteLength)
			const session = createWGSLSession(opened.device, {
				extensions: { f16: false, subgroups: false },
			})
			onTestFinished(async () => {
				await session.destroy()
				stateBuffer.destroy()
				weightBuffer.destroy()
			})
			opened.device.queue.writeBuffer(stateBuffer, 0, state)
			opened.device.queue.writeBuffer(weightBuffer, 0, weights)
			const statement = await session.prepare(BACKWARD_PROGRAMS.skinnyMultiply.main)
			const batch = session.batch()
			batch.encode(
				statement.bind(
					buildPassBuffers(
						statement.program,
						[
							{ buffer: 0, offset: 0, size: state.byteLength },
							{ buffer: 1, offset: 0, size: weights.byteLength },
						],
						[stateBuffer, weightBuffer],
					),
				),
				buildPassValues(statement.program.uniform.struct, [
					0,
					0,
					rows,
					columns,
					0,
					count * columns,
					rows,
					count,
				]),
				[count, 1, 1],
			)
			const bytes = batch.read(stateBuffer, 4 * count * columns, 4 * count * rows)
			await batch.execute()
			const output = new Float32Array(await bytes)
			const gaps = Array.from(output, (value, index) => value - (reference[index] ?? 0))
			const peak = Math.max(...reference.map((value) => Math.abs(value)))
			const worst = reference
				.map((value, index) => ({ value, gap: Math.abs(gaps[index] ?? 0) }))
				.filter((entry) => Math.abs(entry.value) > 1e-6 * peak)
				.reduce((best, entry) => Math.max(best, entry.gap / Math.abs(entry.value)), 0)
			expect(output).toHaveLength(count * rows)
			expect(Math.hypot(...gaps) / Math.hypot(...reference)).toBeLessThanOrEqual(1e-5)
			expect(worst).toBeLessThanOrEqual(1e-4)
		},
	)

	it.for([
		[5, 0],
		[5, 1],
		[63, 0],
		[63, 1],
	] as const)(
		'matches the f64 reference on skinnyTranspose.main over 1000 rows of 3 columns at %s tokens and accumulate %s',
		async ([count, accumulate]) => {
			const opened = requireValue(held.opened, 'the pass device')
			const [rows, columns] = [1000, 3]
			const weights = Float32Array.from(
				{ length: rows * columns },
				(_, index) => 0.3 + 0.5 * Math.sin(0.37 * index),
			)
			const gradients = Float32Array.from(
				{ length: count * rows },
				(_, index) => 0.2 + 0.5 * Math.cos(0.11 * index),
			)
			const seed = Float32Array.from(
				{ length: count * columns },
				(_, index) => 1 + (index % 7) * 0.25,
			)
			const state = new Float32Array(count * rows + count * columns)
			state.set(gradients)
			state.set(seed, count * rows)
			const reference = Array.from(
				{ length: count * columns },
				(_, index) =>
					accumulate * (seed[index] ?? 0) +
					Array.from(
						{ length: rows },
						(__, row) =>
							(weights[row * columns + (index % columns)] ?? 0) *
							(gradients[Math.floor(index / columns) * rows + row] ?? 0),
					).reduce((sum, value) => sum + value, 0),
			)
			const stateBuffer = createPassBuffer(opened.device, state.byteLength)
			const weightBuffer = createPassBuffer(opened.device, weights.byteLength)
			const session = createWGSLSession(opened.device, {
				extensions: { f16: false, subgroups: false },
			})
			onTestFinished(async () => {
				await session.destroy()
				stateBuffer.destroy()
				weightBuffer.destroy()
			})
			opened.device.queue.writeBuffer(stateBuffer, 0, state)
			opened.device.queue.writeBuffer(weightBuffer, 0, weights)
			const statement = await session.prepare(BACKWARD_PROGRAMS.skinnyTranspose.main)
			const batch = session.batch()
			batch.encode(
				statement.bind(
					buildPassBuffers(
						statement.program,
						[
							{ buffer: 0, offset: 0, size: state.byteLength },
							{ buffer: 1, offset: 0, size: weights.byteLength },
						],
						[stateBuffer, weightBuffer],
					),
				),
				buildPassValues(statement.program.uniform.struct, [
					0,
					0,
					rows,
					columns,
					0,
					rows,
					count * rows,
					columns,
					count,
					accumulate,
				]),
				[count, 1, 1],
			)
			const bytes = batch.read(stateBuffer, 4 * count * rows, 4 * count * columns)
			await batch.execute()
			const output = new Float32Array(await bytes)
			const gaps = Array.from(output, (value, index) => value - (reference[index] ?? 0))
			const peak = Math.max(...reference.map((value) => Math.abs(value)))
			const worst = reference
				.map((value, index) => ({ value, gap: Math.abs(gaps[index] ?? 0) }))
				.filter((entry) => Math.abs(entry.value) > 1e-6 * peak)
				.reduce((best, entry) => Math.max(best, entry.gap / Math.abs(entry.value)), 0)
			expect(output).toHaveLength(count * columns)
			expect(Math.hypot(...gaps) / Math.hypot(...reference)).toBeLessThanOrEqual(1e-5)
			expect(worst).toBeLessThanOrEqual(1e-4)
		},
	)

	it.for([
		['skinnyMultiply', [0, 0, 3, 1000, 0, 5000, 3, 5]],
		['skinnyTranspose', [0, 0, 1000, 3, 0, 1000, 5000, 3, 5, 1]],
	] as const)('keeps %s bit-identical with and without subgroups', async ([name, parameters]) => {
		const opened = requireValue(held.opened, 'the pass device')
		const weights = Float32Array.from(
			{ length: 3000 },
			(_, index) => 0.3 + 0.5 * Math.sin(0.37 * index),
		)
		const state = Float32Array.from(
			{ length: 5015 },
			(_, index) => 0.2 + 0.5 * Math.cos(0.11 * index),
		)
		const outputs = await Promise.all(
			[false, opened.device.features.has('subgroups')].map(async (subgroups) => {
				const stateBuffer = createPassBuffer(opened.device, state.byteLength)
				const weightBuffer = createPassBuffer(opened.device, weights.byteLength)
				const session = createWGSLSession(opened.device, {
					extensions: { f16: false, subgroups },
				})
				try {
					opened.device.queue.writeBuffer(stateBuffer, 0, state)
					opened.device.queue.writeBuffer(weightBuffer, 0, weights)
					const statement = await session.prepare(BACKWARD_PROGRAMS[name].main)
					const batch = session.batch()
					batch.encode(
						statement.bind(
							buildPassBuffers(
								statement.program,
								[
									{ buffer: 0, offset: 0, size: state.byteLength },
									{ buffer: 1, offset: 0, size: weights.byteLength },
								],
								[stateBuffer, weightBuffer],
							),
						),
						buildPassValues(statement.program.uniform.struct, parameters),
						[5, 1, 1],
					)
					const bytes = batch.read(stateBuffer, 0, state.byteLength)
					await batch.execute()
					return new Float32Array(await bytes)
				} finally {
					await session.destroy()
					stateBuffer.destroy()
					weightBuffer.destroy()
				}
			}),
		)
		const plain = requireValue(outputs[0], 'the output without subgroups')
		const grouped = requireValue(outputs[1], 'the output with subgroups')
		expect(outputs).toHaveLength(2)
		expect(plain.subarray(5000).some((value) => value !== 0)).toBe(true)
		expect(matchesBits(plain, grouped)).toBe(true)
	})

	it('holds strict gradients and loss against the CPU path, fast gradients within 1e-5 of both, and fast gradient bits across subgroups', async () => {
		const { twin } = buildCompressedBase()
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 8,
			adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'ffn_down'], seed: 31 },
		}
		const example = {
			tokens: Uint32Array.from({ length: 8 }, (_, index) => (index * 5 + 1) % 16),
			prompt: 2,
		}
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		const kernelOptions = await createBackboneOptions(twin, 16)
		const kernel = createKernelBackward(pickKernelBackwardOptions(kernelOptions))
		const variants: ReadonlyArray<{
			readonly strict: boolean
			readonly features: Partial<ShaderFeatures>
		}> = [
			{ strict: true, features: { f16: false } },
			{ strict: false, features: { f16: false } },
			{ strict: false, features: { f16: false, subgroups: false } },
		]
		const graphics = await Promise.all(
			variants.map(async (variant) => {
				const options = await createBackboneOptions(twin, 16)
				await options.executor.destroy()
				return createGraphicsBackward({
					context: { ...options.context, strict: variant.strict },
					weights: options.weights,
					features: variant.features,
				})
			}),
		)
		const arms = [kernel, ...graphics]
		onTestFinished(async () => {
			await Promise.all(arms.map((arm) => arm.destroy()))
			await kernelOptions.executor.destroy()
		})
		await Promise.all(arms.map((arm) => arm.configure(plan)))
		const seeded = (await kernel.snapshot()).map((tensor) => ({
			...tensor,
			values: tensor.name.endsWith('.lora_b')
				? Float32Array.from(tensor.values, (_, index) => ((index % 5) - 2) * 0.05)
				: tensor.values,
		}))
		await Promise.all(arms.map((arm) => arm.restore(seeded)))
		const readings = await Promise.all(
			arms.map(async (arm) => {
				await arm.zero()
				return arm.accumulate(example)
			}),
		)
		await Promise.all(arms.map((arm) => arm.step(probe)))
		const slabs = (await Promise.all(arms.map((arm) => arm.snapshot()))).map((state) =>
			state.filter((tensor) => tensor.name.includes('.lora_')),
		)
		const cpu = requireValue(slabs[0], 'the CPU slabs')
		const strict = requireValue(slabs[1], 'the strict slabs')
		const fast = requireValue(slabs[2], 'the fast slabs')
		const plain = requireValue(slabs[3], 'the non-subgroup slabs')
		const losses = readings.map((reading) => reading.loss)
		const gaps = [
			[strict, cpu],
			[fast, cpu],
			[fast, strict],
		].map(([got, reference]) =>
			requireValue(got, 'the compared slabs')
				.map((tensor, slab) => {
					const expected = requireValue(reference, 'the reference slabs')[slab]
					const target = requireValue(expected, 'the reference slab').first
					const gap = Array.from(tensor.first, (value, index) => value - (target[index] ?? 0))
					const peak = Math.max(...Array.from(target, (value) => Math.abs(value)))
					return {
						l2: Math.hypot(...gap) / Math.hypot(...target),
						peak: Math.max(...gap.map((value) => Math.abs(value))) / peak,
						max: Array.from(target, (value, index) => ({
							value,
							gap: Math.abs(gap[index] ?? 0),
						}))
							.filter((entry) => Math.abs(entry.value) > 1e-2 * peak)
							.reduce((best, entry) => Math.max(best, entry.gap / Math.abs(entry.value)), 0),
					}
				})
				.reduce(
					(best, entry) => ({
						l2: Math.max(best.l2, entry.l2),
						peak: Math.max(best.peak, entry.peak),
						max: Math.max(best.max, entry.max),
					}),
					{ l2: 0, peak: 0, max: 0 },
				),
		)
		const cpuLoss = requireValue(losses[0], 'the CPU loss')
		const lossGaps = losses.map((loss) => Math.abs(loss - cpuLoss) / Math.abs(cpuLoss))
		expect(cpu.length).toBeGreaterThan(0)
		expect(gaps.map((gap) => gap.l2)).toStrictEqual(gaps.map((gap) => Math.min(gap.l2, 1e-5)))
		expect(gaps.map((gap) => gap.peak)).toStrictEqual(gaps.map((gap) => Math.min(gap.peak, 1e-5)))
		expect(gaps.map((gap) => gap.max)).toStrictEqual(gaps.map((gap) => Math.min(gap.max, 1e-4)))
		expect(lossGaps).toStrictEqual(lossGaps.map((gap) => Math.min(gap, 1e-6)))
		expect(
			fast.every((tensor, slab) =>
				matchesBits(tensor.first, requireValue(strict[slab], 'the strict slab').first),
			),
		).toBe(false)
		expect(
			plain.every((tensor, slab) =>
				matchesBits(tensor.first, requireValue(fast[slab], 'the fast slab').first),
			),
		).toBe(true)
	})
})
