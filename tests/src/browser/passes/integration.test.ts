import type { PassDevice } from '../../../setupBrowser.js'
import type { PassDispatch } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createWGSLFragment, createWGSLProgram } from '@orkestrel/wgsl'
import {
	buildAttendPass,
	buildExpertPass,
	buildFactorPass,
	buildGatePass,
	buildMixturePass,
	buildRoutePasses,
	computeExpertRoute,
	FORWARD_FRAGMENTS,
	fusePasses,
	PASS_PROGRAMS,
	planPasses,
	repackQ8_0Run,
	resolvePassProgram,
	widenTensor,
} from '@src/core'
import { beforeAll, describe, expect, it } from 'vitest'
import {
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
	TINY_HYBRID_LIMIT,
	writeMoEFormatSlice,
} from '../../../setup.js'
import { openPassDevice, runPassCase } from '../../../setupBrowser.js'

// Each pass program runs alone on hand tensors on this page's WebGPU device, then the planner runs
// whole blocks of the tiny bases, each within its bound of the CPU path fixed before the device ran.
// Both suites run on the one device the first of them opens.
const held: { opened?: PassDevice } = {}

describe('FORWARD_PROGRAMS', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

	it('covers every pass program with a kernel case or a planned and fused granitemoe or hybrid block', async () => {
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
		const kase = buildMultiplyCase('Q4_K', 9, opened.limits)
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
		const strictPasses = fusePasses([basePass], { limits: opened.limits, strict: true })
		const fastPasses = fusePasses([basePass], { limits: opened.limits, strict: false })
		expect(resolvePassProgram(requireValue(strictPasses[0], 'strict attend'))).toStrictEqual({
			program: 'attend',
			entry: 'main',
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
		expect(Math.abs((fastOut[0] ?? 0) - expected2Pass)).toBeLessThan(1e-6)
	})
})

describe('planPasses', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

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
