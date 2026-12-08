import { describe, expect, it } from 'vitest'
import {
	buildF64Model,
	checkF64FiniteDiff,
	evaluateF64Backward,
	F64_LLAMA_ARCH,
	F64_QWEN35_EQUAL_ARCH,
	F64_QWEN35_GROUPED_ARCH,
} from '../../../setup.js'

const LLAMA_TOKENS: readonly number[] = [1, 5, 3, 9, 2, 11, 7, 4]
const QWEN_TOKENS: readonly number[] = [2, 7, 4, 11, 1, 8, 3, 14, 6, 12, 0, 9, 5, 13, 10, 15]

describe('KernelBackward Float64 finite differences', () => {
	it(
		'matches central finite differences within 1e-7 across every parameter of tied llama with lora',
		{ timeout: 15_000 },
		() => {
			const model = buildF64Model(F64_LLAMA_ARCH, {
				tied: true,
				seed: 17,
				lora: { rank: 2, alpha: 4 },
			})
			const report = checkF64FiniteDiff(model, LLAMA_TOKENS, 2, 3, 1e-5, 1)
			expect(report.checked).toBeGreaterThan(5000)
			expect(report.maxError).toBeLessThanOrEqual(1e-7)
			expect(report.cosine).toBeGreaterThan(0.999999999)
		},
	)

	it(
		'matches central finite differences within 1e-7 across every parameter of untied llama',
		{ timeout: 15_000 },
		() => {
			const model = buildF64Model(F64_LLAMA_ARCH, { tied: false, seed: 23 })
			const report = checkF64FiniteDiff(model, LLAMA_TOKENS, 3, 3, 1e-5, 1)
			expect(report.checked).toBeGreaterThan(5000)
			expect(report.maxError).toBeLessThanOrEqual(1e-7)
			expect(report.cosine).toBeGreaterThan(0.999999999)
		},
	)

	it(
		'matches central finite differences within 1e-7 on qwen35 with equal keys and values, partial rotary, high z, and 4-segment handoffs',
		{ timeout: 20_000 },
		() => {
			const model = buildF64Model(F64_QWEN35_EQUAL_ARCH, {
				tied: true,
				seed: 31,
				lora: { rank: 2, alpha: 4 },
				highZ: true,
			})
			const report = checkF64FiniteDiff(model, QWEN_TOKENS, 3, 5, 1e-5, 11)
			expect(report.checked).toBeGreaterThan(1500)
			expect(report.maxError).toBeLessThanOrEqual(1e-7)
			expect(report.cosine).toBeGreaterThan(0.999999999)
		},
	)

	it(
		'matches central finite differences within 1e-7 on qwen35 with grouped gk=2 gv=4, partial rotary, high z, and 4-segment handoffs',
		{ timeout: 30_000 },
		() => {
			const model = buildF64Model(F64_QWEN35_GROUPED_ARCH, {
				tied: false,
				seed: 41,
				highZ: true,
			})
			const report = checkF64FiniteDiff(model, QWEN_TOKENS, 4, 5, 1e-5, 9)
			expect(report.checked).toBeGreaterThan(2000)
			expect(report.maxError).toBeLessThanOrEqual(1e-7)
			expect(report.cosine).toBeGreaterThan(0.999999999)
		},
	)

	it('reproduces unsegmented gradients bit-for-bit across 4-segment checkpointing on qwen35', () => {
		const model = buildF64Model(F64_QWEN35_GROUPED_ARCH, { tied: true, seed: 53, highZ: true })
		const segmented = evaluateF64Backward(model, QWEN_TOKENS, 3, 5)
		const full = evaluateF64Backward(model, QWEN_TOKENS, 3, QWEN_TOKENS.length)
		const diffs = [...segmented.grads.entries()].map(([name, grad]) => {
			const ref = full.grads.get(name) ?? new Float64Array()
			return grad.reduce(
				(worst, value, idx) => Math.max(worst, Math.abs(value - (ref[idx] ?? 0))),
				0,
			)
		})
		expect(segmented.loss).toBe(full.loss)
		expect(Math.max(...diffs)).toBeLessThanOrEqual(1e-12)
	})

	it.for([
		['flipRopeSin', F64_LLAMA_ARCH, LLAMA_TOKENS, false, 1e-3] as const,
		['dropGqaGroup', F64_LLAMA_ARCH, LLAMA_TOKENS, false, 1e-3] as const,
		['dropDeltaOuter', F64_QWEN35_GROUPED_ARCH, QWEN_TOKENS, true, 1e-4] as const,
		['zeroCrossSegmentDS', F64_QWEN35_GROUPED_ARCH, QWEN_TOKENS, true, 1e-4] as const,
		['flipSoftplusHighZ', F64_QWEN35_GROUPED_ARCH, QWEN_TOKENS, true, 1e-5] as const,
		['perturbBoundaryWindow', F64_QWEN35_GROUPED_ARCH, QWEN_TOKENS, true, 1e-4] as const,
	])(
		'catches planted defect %s through finite-difference negative controls',
		{ timeout: 30_000 },
		([fault, architecture, tokens, highZ, floor]) => {
			const model = buildF64Model(architecture, { tied: true, seed: 67, highZ })
			const report = checkF64FiniteDiff(model, tokens, 2, 5, 1e-5, 17, fault)
			expect(report.maxError).toBeGreaterThan(floor)
		},
	)
})
