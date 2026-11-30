import type { PassDevice } from '../../../setupBrowser.js'
import { requireValue } from '@orkestrel/test'
import { MULTIPLY_SOURCES, PASS_PROGRAMS } from '@src/core'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	buildEmbedCase,
	buildMultiplyCase,
	buildPassBlockCase,
	buildPassFaultCase,
	buildPassKernelCase,
	checkPassOutput,
	matchesBits,
	PASS_BLOCK_CASES,
	PASS_BLOCK_TOKENS,
	PASS_FAULT_ROW,
	PASS_KERNEL_CASES,
	PASS_NIBBLES,
	PASS_SPLIT_BINDING,
} from '../../../setup.js'
import { openPassDevice, runPassCase } from '../../../setupBrowser.js'

// Each pass program runs alone on hand tensors on this page's WebGPU device, then the planner runs
// whole blocks of the tiny bases, each within its bound of the CPU path fixed before the device ran.
// Both suites run on the one device the first of them opens.
const held: { opened?: PassDevice } = {}

describe('PASS_SOURCES', { timeout: 120_000 }, () => {
	beforeAll(async () => {
		held.opened ??= await openPassDevice()
	}, 120_000)

	it('covers every pass program with a kernel case', () => {
		const opened = requireValue(held.opened, 'the pass device')
		const programs = new Set(
			PASS_KERNEL_CASES.flatMap(([name]) =>
				buildPassKernelCase(name, opened.limits).steps.flatMap((step) =>
					step.passes.map((pass) => pass.program),
				),
			),
		)
		expect([...programs].toSorted()).toStrictEqual([...PASS_PROGRAMS].toSorted())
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
		expect(MULTIPLY_SOURCES.Q4_K.replace(order, swapped)).not.toBe(MULTIPLY_SOURCES.Q4_K)
		const kase = buildMultiplyCase('Q4_K', 3, opened.limits)
		const check = checkPassOutput(
			kase,
			await runPassCase(opened.device, kase, (source) => source.replace(order, swapped)),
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
