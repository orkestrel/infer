import { requireValue } from '@orkestrel/test'
import {
	Adapter,
	computeMemoryLayout,
	createKernelBackward,
	createKernelForward,
	DELTA_WY_CHUNK,
	digestBytes,
	isAdapterOptions,
	isInferError,
	isSectionOptions,
	isTokenSpan,
	KernelBackward,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildCompressedBase,
	buildFormatPlan,
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyUntiedBase,
	checkKernelFiniteDiff,
	createBackboneOptions,
	createConfiguredBackward,
	matchesParameterSnapshots,
	probeBackwardGradients,
	requireAdapterOptions,
	requireSectionOptions,
	runBackwardSteps,
	TINY_HYBRID_LIMIT,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

const LLAMA_SPAN = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 } as const
const HYBRID_SPAN = {
	tokens: Uint32Array.of(2, 5, 1, 7, 4, 9, 3, 6, 8, 10, 11, 12, 13, 14, 15, 16),
	prompt: 3,
} as const
const HYBRID_SECTION_SPAN = {
	tokens: Uint32Array.of(2, 5, 1, 7, 4, 9, 3, 6),
	prompt: 2,
} as const

describe('KernelBackward', () => {
	it(
		'matches Tier 2 central finite differences on Q4_K llama base with rank-4 lora across all 7 targets',
		{ timeout: 60_000 },
		async () => {
			const { compressed } = buildCompressedBase(buildFormatPlan('Q4_K'))
			const { backward, options } = await createConfiguredBackward(compressed, 16, {
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 4, alpha: 8, seed: 11 },
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			// Step once so lora_b is non-zero and exercises both down and up gradients.
			await runBackwardSteps(backward, LLAMA_SPAN, 1, 1, 5e-2)
			const report = await checkKernelFiniteDiff(backward, LLAMA_SPAN, 1e-3, 4)
			expect(backward).toBeInstanceOf(KernelBackward)
			expect(report.checked).toBeGreaterThan(80)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(report.maxError).toBeLessThanOrEqual(2e-3)
		},
	)

	it(
		'matches Tier 2 central finite differences on Q8_0 qwen35 base with rank-4 lora across all 12 adapter targets',
		{ timeout: 60_000 },
		async () => {
			const base = buildTinyHybridBase(13, undefined, [], 'Q8_0')
			const { backward, options } = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 4, alpha: 8, seed: 19 },
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			await runBackwardSteps(backward, HYBRID_SPAN, 1, 1, 5e-2)
			const report = await checkKernelFiniteDiff(backward, HYBRID_SPAN, 1e-3, 3)
			expect(report.checked).toBeGreaterThan(100)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(report.maxError).toBeLessThanOrEqual(2e-3)
		},
	)

	it('matches Tier 2 central finite differences across untied llama section targets including embeddings, norms, and output', async () => {
		const base = buildTinyUntiedBase()
		const { backward, options } = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: {
				layers: [0, 1],
				targets: [
					'attn_norm',
					'attn_q',
					'attn_k',
					'attn_v',
					'attn_output',
					'ffn_norm',
					'ffn_gate',
					'ffn_up',
					'ffn_down',
					'token_embd',
					'output_norm',
					'output',
				],
			},
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		const report = await checkKernelFiniteDiff(backward, LLAMA_SPAN, 1e-3, 6)
		expect(report.checked).toBeGreaterThan(100)
		expect(report.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(report.maxError).toBeLessThanOrEqual(2e-3)
	})

	it(
		'matches Tier 2 central finite differences across all qwen35 section targets including delta conv, dt, a, ssm_norm, and q/k norms',
		{ timeout: 60_000 },
		async () => {
			const base = buildTinyHybridBase(13, undefined, [], 'Q8_0')
			const { backward, options } = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
				mode: 'section',
				segment: 5,
				section: {
					layers: [2, 3],
					targets: [
						'attn_norm',
						'attn_q',
						'attn_k',
						'attn_v',
						'attn_q_norm',
						'attn_k_norm',
						'attn_output',
						'attn_qkv',
						'attn_gate',
						'ssm_beta',
						'ssm_alpha',
						'ssm_conv1d',
						'ssm_dt',
						'ssm_a',
						'ssm_norm',
						'ssm_out',
						'post_attention_norm',
						'ffn_gate',
						'ffn_up',
						'ffn_down',
						'output_norm',
					],
				},
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			const report = await checkKernelFiniteDiff(backward, HYBRID_SECTION_SPAN, 1e-3, 3)
			expect(report.checked).toBeGreaterThan(80)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(report.maxError).toBeLessThanOrEqual(2e-3)
		},
	)

	it(
		'matches Tier 2 central finite differences across a multi-chunk Compact WY hybrid segment spanning two chunks',
		{ timeout: 60_000 },
		async () => {
			const base = buildTinyHybridBase(13, undefined, [], 'F32')
			const tokens = Uint32Array.from({ length: 75 }, (_, index) => (index * 11 + 3) % 264)
			const span = { tokens, prompt: 4 }
			const chunkCount = Math.ceil(tokens.length / DELTA_WY_CHUNK)
			expect(chunkCount).toBe(2)
			const { backward, options } = await createConfiguredBackward(base, 160, {
				mode: 'section',
				segment: 75,
				section: {
					layers: [2, 3],
					targets: [
						'attn_qkv',
						'ssm_beta',
						'ssm_alpha',
						'ssm_conv1d',
						'ssm_dt',
						'ssm_a',
						'ssm_norm',
						'ssm_out',
						'attn_q_norm',
						'attn_k_norm',
					],
				},
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			const report = await checkKernelFiniteDiff(backward, span, 1e-3, 3)
			expect(report.checked).toBeGreaterThan(20)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(report.maxError).toBeLessThanOrEqual(2e-3)
		},
	)

	it('matches segmented K=5 gradients against unsegmented K=L gradients within 1e-6 on Q8_0 qwen35', async () => {
		const base = buildTinyHybridBase(19, undefined, [], 'Q8_0')
		const segmented = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
			mode: 'adapter',
			segment: 5,
			adapter: { rank: 4, alpha: 8, seed: 29 },
		})
		const full = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
			mode: 'adapter',
			segment: HYBRID_SPAN.tokens.length,
			adapter: { rank: 4, alpha: 8, seed: 29 },
		})
		onTestFinished(async () => {
			await segmented.backward.destroy()
			await segmented.options.executor.destroy()
			await full.backward.destroy()
			await full.options.executor.destroy()
		})
		await runBackwardSteps(full.backward, HYBRID_SPAN, 1, 1, 2e-2)
		const sharedWeights = await full.backward.snapshot()
		await segmented.backward.restore(sharedWeights)
		const gradSeg = await probeBackwardGradients(segmented.backward, HYBRID_SPAN)
		const gradFull = await probeBackwardGradients(full.backward, HYBRID_SPAN)
		const maxDiff = gradSeg.reduce((worst, state, idx) => {
			const other = requireValue(gradFull[idx], 'matching full grad')
			return state.first.reduce((inner, val, elem) => {
				const ref = other.first[elem] ?? 0
				const denom = Math.max(1, Math.abs(val), Math.abs(ref))
				return Math.max(inner, Math.abs(val - ref) / denom)
			}, worst)
		}, 0)
		expect(maxDiff).toBeLessThanOrEqual(1e-6)
	})

	it('leaves frozen base weight bytes in kernel memory SHA-256 immutable across adapter and LISA training', async () => {
		const base = buildTinyHybridBase(23, undefined, [], 'Q8_0')
		const { backward, options } = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
			mode: 'section',
			segment: 64,
			section: { blocks: 1, interval: 2, norms: true, format: 'BF16' },
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		const layout = computeMemoryLayout(options.context.architecture, options.context.limit)
		const rawBytes = new Uint8Array(
			options.context.memory.buffer,
			layout.weights,
			options.weights.length - layout.weights,
		)
		const digestBefore = await digestBytes(rawBytes.slice())
		await runBackwardSteps(backward, HYBRID_SPAN, 1, 5, 1e-2)
		const digestAfter = await digestBytes(rawBytes.slice())
		expect(digestAfter).toBe(digestBefore)
	})

	it('rotates LISA active blocks while preserving anchor norms, bounding active moments, and exporting a valid section patch', async () => {
		const base = buildTinyHybridBase(29, undefined, [], 'Q8_0')
		const { backward, options } = await createConfiguredBackward(base, TINY_HYBRID_LIMIT, {
			mode: 'section',
			segment: 64,
			section: { blocks: 1, interval: 2, norms: true, format: 'Q8_0' },
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		const snap0 = await backward.snapshot()
		const activeLayers0 = new Set(
			snap0
				.filter((state) => state.first.length > 0 && state.name.includes('ffn_down'))
				.map((state) => state.name),
		)
		expect(activeLayers0.size).toBe(1)
		await runBackwardSteps(backward, HYBRID_SPAN, 1, 4, 1e-2)
		const snap4 = await backward.snapshot()
		const activeDown4 = snap4.filter(
			(state) => state.first.length > 0 && state.name.includes('ffn_down'),
		)
		const inactiveOverlays4 = snap4.filter((state) => state.first.length === 0)
		const anchorNorms4 = snap4.filter(
			(state) => state.first.length > 0 && state.name.includes('norm'),
		)
		expect(activeDown4).toHaveLength(1)
		expect(inactiveOverlays4.length).toBeGreaterThan(0)
		expect(anchorNorms4.length).toBeGreaterThanOrEqual(8)

		const exported = await backward.export()
		expect(isSectionOptions(exported)).toBe(true)
		const section = new Section(requireSectionOptions(exported))
		const forward = createKernelForward({
			context: options.context,
			weights: options.weights,
			executor: options.executor,
			patch: section,
		})
		onTestFinished(() => forward.destroy())
		const scored = await requireValue(forward.score, 'forward score').call(forward, {
			sequence: Array.from(HYBRID_SPAN.tokens),
			prompt: HYBRID_SPAN.prompt,
			check: () => undefined,
		})
		await backward.zero()
		const reading = await backward.accumulate(HYBRID_SPAN)
		// Base is Q8_0 (KernelForward quantizes block-0 activations to int8 while KernelBackward keeps F32; F32 parity <= 1e-5).
		expect(Math.abs(scored.loss - reading.loss)).toBeLessThanOrEqual(2e-2)
	})

	it('produces bit-exact 10-step weights and exports across 5-step snapshot, restore, and 5-step resume in adapter, LISA, and stochastic LISA section modes', async () => {
		const base = buildTinyBase()
		const plans = [
			{ mode: 'adapter' as const, segment: 4, adapter: { rank: 4, alpha: 8, seed: 37 } },
			{
				mode: 'section' as const,
				segment: 4,
				section: { blocks: 1, interval: 3, norms: true, format: 'BF16' as const },
			},
			{
				mode: 'section' as const,
				segment: 4,
				section: {
					blocks: 1,
					interval: 3,
					norms: true,
					format: 'BF16' as const,
					stochastic: true,
					seed: 41,
				},
			},
		] as const
		for (const plan of plans) {
			const continuous = await createConfiguredBackward(base, 16, plan)
			const resumed = await createConfiguredBackward(base, 16, plan)
			onTestFinished(async () => {
				await continuous.backward.destroy()
				await continuous.options.executor.destroy()
				await resumed.backward.destroy()
				await resumed.options.executor.destroy()
			})
			await runBackwardSteps(continuous.backward, LLAMA_SPAN, 1, 10, 1e-2)
			await runBackwardSteps(resumed.backward, LLAMA_SPAN, 1, 5, 1e-2)
			const checkpoint = await resumed.backward.snapshot()
			const fresh = await createConfiguredBackward(base, 16, plan)
			onTestFinished(async () => {
				await fresh.backward.destroy()
				await fresh.options.executor.destroy()
			})
			await fresh.backward.restore(checkpoint)
			await runBackwardSteps(fresh.backward, LLAMA_SPAN, 6, 5, 1e-2)
			const expected = await continuous.backward.snapshot()
			const actual = await fresh.backward.snapshot()
			expect(matchesParameterSnapshots(actual, expected)).toBe(true)
			const exported = await fresh.backward.export()
			expect(exported.digest).toBe((await continuous.backward.export()).digest)
		}
	})

	it('keeps LISA overlays bit-identical to the default when stochastic is false and draws them deterministically by seed when true', async () => {
		const base = buildTinyBase()
		const section = { blocks: 1, interval: 1, norms: true, format: 'BF16' } as const
		const nearest = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section,
		})
		const explicit = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { ...section, stochastic: false, seed: 9 },
		})
		const first = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { ...section, stochastic: true, seed: 9 },
		})
		const again = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { ...section, stochastic: true, seed: 9 },
		})
		const other = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { ...section, stochastic: true, seed: 10 },
		})
		const runs = [nearest, explicit, first, again, other]
		onTestFinished(async () => {
			for (const run of runs) {
				await run.backward.destroy()
				await run.options.executor.destroy()
			}
		})
		await runBackwardSteps(nearest.backward, LLAMA_SPAN, 1, 6, 1e-2)
		await runBackwardSteps(explicit.backward, LLAMA_SPAN, 1, 6, 1e-2)
		await runBackwardSteps(first.backward, LLAMA_SPAN, 1, 6, 1e-2)
		await runBackwardSteps(again.backward, LLAMA_SPAN, 1, 6, 1e-2)
		await runBackwardSteps(other.backward, LLAMA_SPAN, 1, 6, 1e-2)
		const nearestSnap = await nearest.backward.snapshot()
		const explicitSnap = await explicit.backward.snapshot()
		const firstSnap = await first.backward.snapshot()
		const againSnap = await again.backward.snapshot()
		const otherSnap = await other.backward.snapshot()
		expect(nearestSnap.some((state) => state.first.length === 0)).toBe(true)
		expect(matchesParameterSnapshots(explicitSnap, nearestSnap)).toBe(true)
		expect(matchesParameterSnapshots(againSnap, firstSnap)).toBe(true)
		expect(matchesParameterSnapshots(firstSnap, nearestSnap)).toBe(false)
		expect(matchesParameterSnapshots(otherSnap, firstSnap)).toBe(false)
		expect((await explicit.backward.export()).digest).toBe((await nearest.backward.export()).digest)
		expect((await again.backward.export()).digest).toBe((await first.backward.export()).digest)
		expect((await other.backward.export()).digest).not.toBe((await first.backward.export()).digest)
	})

	it('produces bit-exact 10-step weights and exports across 5-step snapshot, restore, and 5-step resume in Q8_0 stochastic LISA mode and snapshots section getters once', async () => {
		const hybridBase = buildTinyHybridBase(13, undefined, [], 'Q8_0')
		const q80Plan = {
			mode: 'section' as const,
			segment: 4,
			section: {
				blocks: 1,
				interval: 2,
				norms: true,
				format: 'Q8_0' as const,
				targets: ['ssm_out', 'attn_output', 'ffn_down'] as const,
				stochastic: true,
				seed: 41,
			},
		}
		const continuous = await createConfiguredBackward(hybridBase, TINY_HYBRID_LIMIT, q80Plan)
		const resumed = await createConfiguredBackward(hybridBase, TINY_HYBRID_LIMIT, q80Plan)
		const fresh = await createConfiguredBackward(hybridBase, TINY_HYBRID_LIMIT, q80Plan)
		onTestFinished(async () => {
			await continuous.backward.destroy()
			await continuous.options.executor.destroy()
			await resumed.backward.destroy()
			await resumed.options.executor.destroy()
			await fresh.backward.destroy()
			await fresh.options.executor.destroy()
		})
		await runBackwardSteps(continuous.backward, HYBRID_SECTION_SPAN, 1, 10, 1e-2)
		await runBackwardSteps(resumed.backward, HYBRID_SECTION_SPAN, 1, 5, 1e-2)
		await fresh.backward.restore(await resumed.backward.snapshot())
		await runBackwardSteps(fresh.backward, HYBRID_SECTION_SPAN, 6, 5, 1e-2)
		expect(
			matchesParameterSnapshots(
				await fresh.backward.snapshot(),
				await continuous.backward.snapshot(),
			),
		).toBe(true)
		expect((await fresh.backward.export()).digest).toBe((await continuous.backward.export()).digest)

		const reads: string[] = []
		const onceSection = Object.defineProperties(
			{ blocks: 1, interval: 2, norms: true, format: 'BF16' as const },
			{
				stochastic: {
					enumerable: true,
					get(): boolean {
						reads.push('stochastic')
						return true
					},
				},
				seed: {
					enumerable: true,
					get(): number {
						reads.push('seed')
						return reads.filter((key) => key === 'seed').length === 1 ? 11 : 99
					},
				},
			},
		)
		const getterOpts = await createBackboneOptions(buildTinyBase(), 16)
		const getterBackward = createKernelBackward({
			context: getterOpts.context,
			weights: getterOpts.weights,
			executor: getterOpts.executor,
		})
		onTestFinished(async () => {
			await getterBackward.destroy()
			await getterOpts.executor.destroy()
		})
		await getterBackward.configure({ mode: 'section', segment: 4, section: onceSection })
		expect(reads).toStrictEqual(['stochastic', 'seed'])
	})

	it('exports a valid Adapter whose KernelForward score matches the backward training loss', async () => {
		const base = buildTinyBase()
		const { backward, options } = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 4, alpha: 8, seed: 43 },
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		const { losses } = await runBackwardSteps(backward, LLAMA_SPAN, 1, 5, 5e-2)
		expect(losses.at(-1)).toBeLessThan(losses[0] ?? Number.POSITIVE_INFINITY)
		const exported = await backward.export()
		expect(isAdapterOptions(exported)).toBe(true)
		const adapter = new Adapter(requireAdapterOptions(exported))
		const forward = createKernelForward({
			context: options.context,
			weights: options.weights,
			executor: options.executor,
			adapter,
		})
		onTestFinished(() => forward.destroy())
		const scored = await requireValue(forward.score, 'forward score').call(forward, {
			sequence: Array.from(LLAMA_SPAN.tokens),
			prompt: LLAMA_SPAN.prompt,
			check: () => undefined,
		})
		await backward.zero()
		const reading = await backward.accumulate(LLAMA_SPAN)
		expect(Math.abs(scored.loss - reading.loss)).toBeLessThanOrEqual(1e-5)
	})

	it('rejects aborted signals with ABORT, unconfigured calls with ARGUMENT, and calls after destroy with DESTROYED', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		const backward = createKernelBackward({
			context: options.context,
			weights: options.weights,
			executor: options.executor,
			base: options.digest,
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		const unconfigured = await backward.zero().catch((error: unknown) => error)
		expect(isInferError(unconfigured)).toBe(true)
		expect(unconfigured).toMatchObject({ code: 'ARGUMENT' })

		await backward.configure({ mode: 'adapter', adapter: { rank: 2, alpha: 4 } })
		const controller = new AbortController()
		controller.abort('stop')
		const aborted = await backward
			.accumulate(LLAMA_SPAN, controller.signal)
			.catch((error: unknown) => error)
		expect(isInferError(aborted)).toBe(true)
		expect(aborted).toMatchObject({ code: 'ABORT' })

		await backward.destroy()
		await backward.destroy()
		const destroyed = await backward.zero().catch((error: unknown) => error)
		expect(isInferError(destroyed)).toBe(true)
		expect(destroyed).toMatchObject({ code: 'DESTROYED' })
	})

	it(
		'matches central finite differences on granitemoe 3D LoRA adapters across attn_q, router, and all stacked expert projections',
		{ timeout: 60_000 },
		async () => {
			const base = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 31 })
			const moeSpan = { tokens: Uint32Array.of(1, 5, 9, 3, 12, 7), prompt: 2 } as const
			const { backward, options } = await createConfiguredBackward(base, 16, {
				mode: 'adapter',
				segment: 64,
				adapter: {
					rank: 2,
					alpha: 4,
					seed: 19,
					targets: ['attn_q', 'ffn_gate_inp', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'],
				},
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			// Step twice so lora_b is well-conditioned across both 2D and 3D targets despite 0.22 residual scaling.
			await runBackwardSteps(backward, moeSpan, 1, 2, 2e-1)
			const report = await checkKernelFiniteDiff(backward, moeSpan, 2e-3, 3)
			expect(report.checked).toBeGreaterThanOrEqual(20)
			expect(report.maxError).toBeLessThan(1e-3)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)

			// Exported 3D adapter matches KernelForward.score loss and round-trips through snapshot/restore.
			const snap = await backward.snapshot()
			const exported = await backward.export()
			expect(isAdapterOptions(exported)).toBe(true)
			const adapterOpts = requireAdapterOptions(exported)
			expect(
				adapterOpts.pairs.some(
					(pair) =>
						pair.target === 'ffn_gate_exps' && pair.experts === TINY_MOE_ARCHITECTURE.moe?.experts,
				),
			).toBe(true)
			const forward = createKernelForward({
				context: options.context,
				weights: options.weights,
				executor: options.executor,
				adapter: new Adapter(adapterOpts),
			})
			onTestFinished(() => forward.destroy())
			const scored = await requireValue(forward.score, 'forward score').call(forward, {
				sequence: Array.from(moeSpan.tokens),
				prompt: moeSpan.prompt,
				check: () => undefined,
			})
			await backward.zero()
			const reading = await backward.accumulate(moeSpan)
			expect(Math.abs(scored.loss - reading.loss)).toBeLessThanOrEqual(1e-5)
			await runBackwardSteps(backward, moeSpan, 1, 1, 5e-2)
			await backward.restore(snap)
			expect(matchesParameterSnapshots(await backward.snapshot(), snap)).toBe(true)
		},
	)

	it(
		'matches central finite differences on granitemoe 3D full-rank sections across router, stacked experts, norms, and token embeddings',
		{ timeout: 60_000 },
		async () => {
			const base = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 37 })
			const moeSpan = { tokens: Uint32Array.of(2, 6, 10, 4, 14, 8), prompt: 2 } as const
			const { backward, options } = await createConfiguredBackward(base, 16, {
				mode: 'section',
				segment: 64,
				section: {
					targets: [
						'ffn_gate_inp',
						'ffn_gate_exps',
						'ffn_up_exps',
						'ffn_down_exps',
						'ffn_norm',
						'output_norm',
						'token_embd',
					],
				},
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})
			const report = await checkKernelFiniteDiff(backward, moeSpan, 1e-3, 3)
			expect(report.checked).toBeGreaterThanOrEqual(20)
			expect(report.maxError).toBeLessThan(1e-3)
			expect(report.cosine).toBeGreaterThanOrEqual(0.99995)

			// Exported 3D section matches KernelForward.score loss.
			await runBackwardSteps(backward, moeSpan, 1, 2, 1e-2)
			const exported = await backward.export()
			expect(isSectionOptions(exported)).toBe(true)
			const sectionOpts = requireSectionOptions(exported)
			expect(
				sectionOpts.entries.some(
					(entry) =>
						entry.target === 'ffn_down_exps' &&
						entry.experts === TINY_MOE_ARCHITECTURE.moe?.experts,
				),
			).toBe(true)
			const forward = createKernelForward({
				context: options.context,
				weights: options.weights,
				executor: options.executor,
				patch: new Section(sectionOpts),
			})
			onTestFinished(() => forward.destroy())
			const scored = await requireValue(forward.score, 'forward score').call(forward, {
				sequence: Array.from(moeSpan.tokens),
				prompt: moeSpan.prompt,
				check: () => undefined,
			})
			await backward.zero()
			const reading = await backward.accumulate(moeSpan)
			expect(Math.abs(scored.loss - reading.loss)).toBeLessThanOrEqual(1e-5)
		},
	)

	it(
		'cancels gradients identically for opposite signed TokenSpan scales in strict adapter mode',
		{ timeout: 30_000 },
		async () => {
			expect(
				isTokenSpan({ tokens: LLAMA_SPAN.tokens, prompt: LLAMA_SPAN.prompt, scale: -1.5 }),
			).toBe(true)
			expect(isTokenSpan({ tokens: LLAMA_SPAN.tokens, prompt: LLAMA_SPAN.prompt, scale: 0 })).toBe(
				false,
			)
			expect(
				isTokenSpan({ tokens: LLAMA_SPAN.tokens, prompt: LLAMA_SPAN.prompt, scale: Number.NaN }),
			).toBe(false)
			expect(
				isTokenSpan({
					tokens: LLAMA_SPAN.tokens,
					prompt: LLAMA_SPAN.prompt,
					scale: Number.POSITIVE_INFINITY,
				}),
			).toBe(false)

			const { backward, options } = await createConfiguredBackward(buildTinyBase(), 16, {
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 4, alpha: 8, seed: 11 },
			})
			onTestFinished(async () => {
				await backward.destroy()
				await options.executor.destroy()
			})

			await runBackwardSteps(backward, LLAMA_SPAN, 1, 1, 5e-2)
			await backward.zero()
			await backward.accumulate({ ...LLAMA_SPAN, scale: 1.5 })
			const baselineNorm = await backward.step({
				step: 2,
				rate: 0,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
			expect(baselineNorm).toBeGreaterThan(1e-3)

			await backward.zero()
			const positive = await backward.accumulate({ ...LLAMA_SPAN, scale: 1.5 })
			const negative = await backward.accumulate({ ...LLAMA_SPAN, scale: -1.5 })
			const norm = await backward.step({
				step: 3,
				rate: 1e-3,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
			expect(positive.loss).toBeGreaterThan(0)
			expect(Math.abs(negative.loss + positive.loss)).toBeLessThanOrEqual(1e-6)
			expect(norm).toBeLessThanOrEqual(1e-6)

			await expect(backward.accumulate({ ...LLAMA_SPAN, scale: 0 })).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
			await expect(backward.accumulate({ ...LLAMA_SPAN, scale: Number.NaN })).rejects.toMatchObject(
				{
					code: 'ARGUMENT',
				},
			)
		},
	)
})
