import { requireValue } from '@orkestrel/test'
import type { OptimizerStep } from '@src/core'
import {
	Adapter,
	computeMemoryLayout,
	computeParameterReading,
	createKernelBackward,
	createKernelForward,
	DELTA_WY_CHUNK,
	digestBytes,
	importBase,
	isAdapterOptions,
	isInferError,
	isOptimizerStep,
	isParameterReading,
	isSectionOptions,
	isStepReading,
	isTokenSpan,
	KernelBackward,
	quantizeBase,
	Section,
	stepAdamW,
	VOCABULARY_STRIP,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildCompressedBase,
	buildConfigJSON,
	buildFixtureModel,
	buildFixtureSafetensors,
	buildFixtureValues,
	buildFormatPlan,
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyUntiedBase,
	buildFixtureTokenizerJSON,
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

	it('matches sequential accumulate across KernelBackward.batch, handles empty [], validates spans, and honors AbortSignal', async () => {
		const base = buildTinyBase()
		const seq = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 4, alpha: 8, seed: 11 },
		})
		const bat = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 4, alpha: 8, seed: 11 },
		})
		onTestFinished(async () => {
			await seq.backward.destroy()
			await seq.options.executor.destroy()
			await bat.backward.destroy()
			await bat.options.executor.destroy()
		})

		expect(await bat.backward.batch([])).toStrictEqual([])

		const firstSpan = LLAMA_SPAN
		const secondSpan = {
			tokens: Uint32Array.from(LLAMA_SPAN.tokens, (id, idx) => (id + idx + 1) % 16),
			prompt: 2,
			scale: 0.75,
		}
		const spans = [firstSpan, secondSpan]
		await seq.backward.zero()
		await bat.backward.zero()
		const seqReadings = [
			await seq.backward.accumulate(firstSpan),
			await seq.backward.accumulate(secondSpan),
		]
		const batReadings = await bat.backward.batch(spans)
		expect(batReadings).toStrictEqual(seqReadings)

		const optStep = {
			step: 1,
			rate: 1e-3,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		expect(await bat.backward.step(optStep)).toBe(await seq.backward.step(optStep))
		expect(
			matchesParameterSnapshots(await bat.backward.snapshot(), await seq.backward.snapshot()),
		).toBe(true)

		await expect(
			bat.backward.batch([{ tokens: Uint32Array.of(1, 2, 3, 4), prompt: 4 }]),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		const controller = new AbortController()
		controller.abort('stop')
		await expect(bat.backward.batch(spans, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it(
		'clamps segment to active FORWARD_CHUNK so limit=1024 segment=1024 preserves base weights and matches segment=64 on token_embd.weight',
		{ timeout: 60_000 },
		async () => {
			const base = buildTinyBase()
			const section = {
				targets: [
					'token_embd',
					'attn_norm',
					'attn_q',
					'attn_k',
					'attn_v',
					'attn_output',
					'ffn_norm',
					'ffn_gate',
					'ffn_up',
					'ffn_down',
					'output_norm',
				],
			} as const
			const longSpan = {
				tokens: Uint32Array.from({ length: 1024 }, (_, i) => (i * 37 + 7) % 264),
				prompt: 16,
			}
			const clampRun = await createConfiguredBackward(base, 1024, {
				mode: 'section',
				segment: 1024,
				section,
			})
			const refRun = await createConfiguredBackward(base, 1024, {
				mode: 'section',
				segment: 64,
				section,
			})
			onTestFinished(async () => {
				await clampRun.backward.destroy()
				await clampRun.options.executor.destroy()
				await refRun.backward.destroy()
				await refRun.options.executor.destroy()
			})
			const weightsOffset = computeMemoryLayout(clampRun.options.context.architecture, 1024).weights
			const beforeDigest = await digestBytes(
				new Uint8Array(clampRun.options.context.memory.buffer.slice(weightsOffset)),
			)
			await clampRun.backward.zero()
			await refRun.backward.zero()
			const clampRead = await clampRun.backward.accumulate(longSpan)
			const refRead = await refRun.backward.accumulate(longSpan)
			const afterDigest = await digestBytes(
				new Uint8Array(clampRun.options.context.memory.buffer.slice(weightsOffset)),
			)
			expect(afterDigest).toBe(beforeDigest)
			expect(clampRead.count).toBe(refRead.count)
			expect(Math.abs(clampRead.loss - refRead.loss)).toBeLessThanOrEqual(1e-5)

			const optStep = {
				step: 1,
				rate: 1e-2,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			}
			await clampRun.backward.step(optStep)
			await refRun.backward.step(optStep)
			const clampSnap = await clampRun.backward.snapshot()
			const refSnap = await refRun.backward.snapshot()
			expect(clampSnap.length).toBe(refSnap.length)
			expect(clampSnap.some((entry) => entry.name === 'token_embd.weight')).toBe(true)
			for (let i = 0; i < refSnap.length; i += 1) {
				const clamped = requireValue(clampSnap[i], 'clamped snapshot entry')
				const reference = requireValue(refSnap[i], 'reference snapshot entry')
				expect(clamped.name).toBe(reference.name)
				let maxDiff = 0
				for (let j = 0; j < reference.first.length; j += 1) {
					maxDiff = Math.max(maxDiff, Math.abs((clamped.first[j] ?? 0) - (reference.first[j] ?? 0)))
				}
				expect(maxDiff, `${clamped.name} segment=1024 vs 64 maxDiff`).toBeLessThanOrEqual(1e-5)
			}
		},
	)

	it('computes non-mutating ParameterReading telemetry via measure() matching exact step deltas and opt-in detailed per-token losses', async () => {
		expect(
			isParameterReading({
				name: 'w',
				shape: [2, 3],
				gradient: 0.5,
				peak: 0.3,
				weight: 2,
				update: 0.01,
			}),
		).toBe(true)
		expect(
			isParameterReading({
				name: 'poisoned',
				shape: [2],
				gradient: Number.NaN,
				peak: Number.POSITIVE_INFINITY,
				weight: 1,
				update: Number.NaN,
			}),
		).toBe(true)
		expect(
			isParameterReading({
				name: 'neg',
				shape: [2],
				gradient: -0.1,
				peak: 0.1,
				weight: 1,
				update: 0,
			}),
		).toBe(false)
		expect(isTokenSpan({ tokens: Uint32Array.of(1, 2, 3), prompt: 1, detailed: true })).toBe(true)
		expect(isStepReading({ loss: 1.2, count: 2, losses: Float32Array.of(1.0, 1.4) })).toBe(true)
		expect(isStepReading({ loss: 1.2, count: 2, losses: Float32Array.of(1.0) })).toBe(false)
		expect(isStepReading({ loss: 1.2, count: 2, losses: Float32Array.of(-0.1, 2.5) })).toBe(false)

		const helperState = {
			name: 'test.weight',
			shape: [4],
			values: Float32Array.of(1, -2, 0.5, 0.25),
			first: Float32Array.of(0.1, -0.2, 0.05, 0),
			second: Float32Array.of(0.01, 0.04, 0.0025, 0.001),
		}
		const helperGrad = Float32Array.of(0.5, -1.5, 0.25, 0)
		const optUpdate = {
			step: 3,
			rate: 1e-2,
			decay: 0.1,
			first: 0.9,
			second: 0.99,
			epsilon: 1e-8,
			clip: 1,
			scale: 0.5,
		}
		const clipScale = 0.75
		const computed = computeParameterReading(helperState, helperGrad, optUpdate, clipScale, 3)
		expect(computed.peak).toBeCloseTo(1.5 * 0.5, 12)
		const refBefore = helperState.values.slice()
		const afterValues = helperState.values.slice()
		const afterFirst = helperState.first.slice()
		const afterSecond = helperState.second.slice()
		stepAdamW(afterValues, helperGrad, afterFirst, afterSecond, optUpdate, 0.5, clipScale, 3)
		let expectedDeltaSq = 0
		for (let i = 0; i < afterValues.length; i += 1) {
			const diff = (afterValues[i] ?? 0) - (refBefore[i] ?? 0)
			expectedDeltaSq += diff * diff
		}
		expect(computed.update).toBeCloseTo(Math.sqrt(expectedDeltaSq), 12)

		const base = buildTinyBase()
		const { backward, options } = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, seed: 7 },
		})
		onTestFinished(async () => {
			await backward.destroy()
			await options.executor.destroy()
		})
		await backward.zero()
		const plain = await backward.accumulate(LLAMA_SPAN)
		expect(plain.losses).toBeUndefined()
		await backward.zero()
		const detailed = await backward.accumulate({ ...LLAMA_SPAN, scale: 0.5, detailed: true })
		const losses = requireValue(detailed.losses, 'detailed token losses')
		expect(losses.length).toBe(detailed.count)
		const meanLoss = losses.reduce((sum, entry) => sum + entry, 0) / Math.max(1, losses.length)
		expect(Math.abs(meanLoss * 0.5 - detailed.loss)).toBeLessThanOrEqual(1e-6)

		const snapBefore = await backward.snapshot()
		const stepUpdate = {
			step: 1,
			rate: 5e-3,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0.2,
			scale: 0.5,
		}
		const measured = await backward.measure(stepUpdate)
		const snapAfterMeasure = await backward.snapshot()
		expect(matchesParameterSnapshots(snapBefore, snapAfterMeasure)).toBe(true)
		expect(measured).toHaveLength(snapBefore.length)
		const globalNorm = await backward.step(stepUpdate)
		const snapAfterStep = await backward.snapshot()
		let sumSq = 0
		for (let t = 0; t < measured.length; t += 1) {
			const m = requireValue(measured[t], 'measured reading')
			const before = requireValue(snapBefore[t], 'before snapshot')
			const after = requireValue(snapAfterStep[t], 'after snapshot')
			expect(m.name).toBe(before.name)
			expect(isParameterReading(m)).toBe(true)
			sumSq += m.gradient * m.gradient
			let actualUpdateSq = 0
			for (let i = 0; i < before.values.length; i += 1) {
				const d = (after.values[i] ?? 0) - (before.values[i] ?? 0)
				actualUpdateSq += d * d
			}
			expect(Math.abs(m.update - Math.sqrt(actualUpdateSq))).toBeLessThanOrEqual(1e-6)
		}
		expect(Math.abs(Math.sqrt(sumSq) - globalNorm)).toBeLessThanOrEqual(1e-6)

		// Per-tensor LoRA+ scaling & weight freeze through OptimizerStep.parameters
		const loraPairBase = buildTinyBase()
		const loraScaleSetup = await createConfiguredBackward(loraPairBase, 16, {
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'attn_v'], seed: 13 },
		})
		onTestFinished(async () => {
			await loraScaleSetup.backward.destroy()
			await loraScaleSetup.options.executor.destroy()
		})
		await loraScaleSetup.backward.zero()
		await loraScaleSetup.backward.accumulate(LLAMA_SPAN)
		const beforeLoraScale = await loraScaleSetup.backward.snapshot()
		const qA = requireValue(
			beforeLoraScale.find((s) => s.name === 'blk.0.attn_q.weight.lora_a'),
			'lora_a',
		)
		const qB = requireValue(
			beforeLoraScale.find((s) => s.name === 'blk.0.attn_q.weight.lora_b'),
			'lora_b',
		)
		const vA = requireValue(
			beforeLoraScale.find((s) => s.name === 'blk.0.attn_v.weight.lora_a'),
			'frozen lora_a',
		)
		const unknownUpdate = {
			step: 1,
			rate: 1e-3,
			decay: 0.1,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: { 'blk.99.missing.weight.lora_a': { rate: 2 } },
		}
		await expect(loraScaleSetup.backward.measure(unknownUpdate)).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(loraScaleSetup.backward.step(unknownUpdate)).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			matchesParameterSnapshots(beforeLoraScale, await loraScaleSetup.backward.snapshot()),
		).toBe(true)

		const loraPlusUpdate = {
			step: 1,
			rate: 1e-3,
			decay: 0.1,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: {
				[qB.name]: { rate: 8, decay: 0 },
				[vA.name]: { rate: 0 },
			},
		}
		expect(isOptimizerStep(loraPlusUpdate)).toBe(true)
		const loraMeasured = await loraScaleSetup.backward.measure(loraPlusUpdate)
		await loraScaleSetup.backward.step(loraPlusUpdate)
		const afterLoraScale = await loraScaleSetup.backward.snapshot()
		for (let t = 0; t < loraMeasured.length; t += 1) {
			const m = requireValue(loraMeasured[t], 'lora measured')
			const before = requireValue(beforeLoraScale[t], 'lora before')
			const after = requireValue(afterLoraScale[t], 'lora after')
			let deltaSq = 0
			for (let i = 0; i < before.values.length; i += 1) {
				const d = (after.values[i] ?? 0) - (before.values[i] ?? 0)
				deltaSq += d * d
			}
			expect(Math.abs(m.update - Math.sqrt(deltaSq))).toBeLessThanOrEqual(1e-6)
		}
		const afterFrozenVA = requireValue(
			afterLoraScale.find((s) => s.name === vA.name),
			'frozen vA after step',
		)
		expect(Array.from(afterFrozenVA.values)).toStrictEqual(Array.from(vA.values))
		const afterQA = requireValue(
			afterLoraScale.find((s) => s.name === qA.name),
			'unscaled qA after step',
		)
		const afterQB = requireValue(
			afterLoraScale.find((s) => s.name === qB.name),
			'scaled qB after step',
		)
		expect(afterQA.values.some((val, i) => val !== qA.values[i])).toBe(true)
		expect(afterQB.values.some((val, i) => val !== qB.values[i])).toBe(true)

		// Section + LISA mode: valid inactive LISA key silently skipped; unknown key refused atomically
		const lisaBase = buildTinyBase()
		const lisaSetup = await createConfiguredBackward(lisaBase, 16, {
			mode: 'section',
			segment: 4,
			section: {
				layers: [0, 1],
				targets: ['attn_q'],
				blocks: 1,
				interval: 2,
				norms: false,
			},
		})
		onTestFinished(async () => {
			await lisaSetup.backward.destroy()
			await lisaSetup.options.executor.destroy()
		})
		await lisaSetup.backward.zero()
		await lisaSetup.backward.accumulate(LLAMA_SPAN)
		const lisaBefore = await lisaSetup.backward.snapshot()
		const activeKey = requireValue(lisaBefore[0]?.name, 'active LISA key')
		const inactiveKey =
			activeKey === 'blk.0.attn_q.weight' ? 'blk.1.attn_q.weight' : 'blk.0.attn_q.weight'
		await expect(
			lisaSetup.backward.step({
				step: 1,
				rate: 1e-3,
				decay: 0.01,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
				parameters: { 'blk.0.ffn_gate.weight': { rate: 2 } },
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(matchesParameterSnapshots(lisaBefore, await lisaSetup.backward.snapshot())).toBe(true)
		await expect(
			lisaSetup.backward.step({
				step: 1,
				rate: 1e-3,
				decay: 0.01,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
				parameters: { [inactiveKey]: { rate: 4 }, [activeKey]: { rate: 0 } },
			}),
		).resolves.toBeGreaterThanOrEqual(0)
		const lisaAfter = await lisaSetup.backward.snapshot()
		expect(Array.from(requireValue(lisaAfter[0], 'lisa frozen').values)).toStrictEqual(
			Array.from(requireValue(lisaBefore[0], 'lisa before').values),
		)

		// Cautious AdamW across mixed 1D norms + 2D section matrices + invalid cautious refusal
		const baseCau = buildTinyBase()
		const setupStd = await createConfiguredBackward(baseCau, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_norm', 'attn_q'], norms: true },
		})
		const setupCau = await createConfiguredBackward(baseCau, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_norm', 'attn_q'], norms: true },
		})
		onTestFinished(async () => {
			await setupStd.backward.destroy()
			await setupStd.options.executor.destroy()
			await setupCau.backward.destroy()
			await setupCau.options.executor.destroy()
		})
		const badCautious: OptimizerStep = {
			step: 1,
			rate: 1e-3,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			cautious: true,
		}
		Reflect.set(badCautious, 'cautious', 'yes')
		await expect(setupCau.backward.step(badCautious)).rejects.toMatchObject({ code: 'ARGUMENT' })
		for (let stepIdx = 1; stepIdx <= 2; stepIdx += 1) {
			await setupStd.backward.zero()
			await setupCau.backward.zero()
			await setupStd.backward.accumulate(LLAMA_SPAN)
			await setupCau.backward.accumulate(LLAMA_SPAN)
			const cauUpdate: OptimizerStep = {
				step: stepIdx,
				rate: 2e-3,
				decay: 0.05,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
				cautious: true,
			}
			const readingCau = await setupCau.backward.measure(cauUpdate)
			const beforeCau = await setupCau.backward.snapshot()
			await setupStd.backward.step({ ...cauUpdate, cautious: false })
			await setupCau.backward.step(cauUpdate)
			const afterCau = await setupCau.backward.snapshot()
			for (let t = 0; t < readingCau.length; t += 1) {
				const r = requireValue(readingCau[t], 'cautious reading')
				const b = requireValue(beforeCau[t], 'cautious before')
				const a = requireValue(afterCau[t], 'cautious after')
				expect(r.alignment).toBeGreaterThanOrEqual(0)
				expect(r.alignment).toBeLessThanOrEqual(1)
				expect(a.values.every(Number.isFinite)).toBe(true)
				let deltaSq = 0
				for (let i = 0; i < b.values.length; i += 1) {
					const d = (a.values[i] ?? 0) - (b.values[i] ?? 0)
					deltaSq += d * d
				}
				expect(Math.abs(r.update - Math.sqrt(deltaSq))).toBeLessThanOrEqual(1e-6)
			}
		}
		const afterStd = await setupStd.backward.snapshot()
		const afterCau = await setupCau.backward.snapshot()
		const normStd = requireValue(
			afterStd.find((s) => s.shape.length === 1),
			'std 1d norm',
		)
		const normCau = requireValue(
			afterCau.find((s) => s.shape.length === 1),
			'cau 1d norm',
		)
		expect(Array.from(normCau.values)).toStrictEqual(Array.from(normStd.values))
	})

	it('honors Option-A TokenSpan.weights for gradients, zero-weight masking, detailed losses, extreme ratios, and validation', async () => {
		const base = buildTinyBase()
		const ref = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 4, alpha: 8, seed: 11 },
		})
		const dut = await createConfiguredBackward(base, 16, {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 4, alpha: 8, seed: 11 },
		})
		onTestFinished(async () => {
			await ref.backward.destroy()
			await ref.options.executor.destroy()
			await dut.backward.destroy()
			await dut.options.executor.destroy()
		})

		await runBackwardSteps(ref.backward, LLAMA_SPAN, 1, 1, 5e-2)
		await runBackwardSteps(dut.backward, LLAMA_SPAN, 1, 1, 5e-2)

		// Uniform constant weights match unweighted accumulate.
		const targetCount = LLAMA_SPAN.tokens.length - LLAMA_SPAN.prompt
		const uniformWeights = new Float32Array(targetCount).fill(3.25)
		await ref.backward.zero()
		await dut.backward.zero()
		const refUnweighted = await ref.backward.accumulate({ ...LLAMA_SPAN, detailed: true })
		const dutUniform = await dut.backward.accumulate({
			...LLAMA_SPAN,
			detailed: true,
			weights: uniformWeights,
		})
		expect(dutUniform.count).toBe(refUnweighted.count)
		expect(Math.abs(dutUniform.loss - refUnweighted.loss)).toBeLessThanOrEqual(1e-6)
		expect(dutUniform.losses).toStrictEqual(refUnweighted.losses)
		const refGradsUniform = await probeBackwardGradients(ref.backward, LLAMA_SPAN)
		const dutGradsUniform = await probeBackwardGradients(dut.backward, {
			...LLAMA_SPAN,
			weights: uniformWeights,
		})
		const maxUniformDiff = refGradsUniform.reduce((worst, state, idx) => {
			const other = requireValue(dutGradsUniform[idx], 'matching uniform grad')
			return state.first.reduce(
				(inner, val, elem) => Math.max(inner, Math.abs(val - (other.first[elem] ?? 0))),
				worst,
			)
		}, 0)
		expect(maxUniformDiff).toBeLessThanOrEqual(1e-6)

		// Central finite differences match upweighted + zero-masked target spans.
		const sparseWeights = Float32Array.of(0.1, 0, 8.5, 0, 0.4, 0)
		const weightedSpan = { ...LLAMA_SPAN, weights: sparseWeights, detailed: true }
		const fdReport = await checkKernelFiniteDiff(dut.backward, weightedSpan, 1e-3, 3)
		expect(fdReport.cosine).toBeGreaterThanOrEqual(0.9999)
		await dut.backward.zero()
		const weightedReading = await dut.backward.accumulate(weightedSpan)
		expect(weightedReading.count).toBe(targetCount)
		const rawLosses = requireValue(weightedReading.losses, 'detailed weighted losses')
		const unmaskedLosses = requireValue(refUnweighted.losses, 'detailed unweighted losses')
		expect(rawLosses).toHaveLength(targetCount)
		expect(rawLosses.every((v) => Number.isFinite(v) && v >= 0)).toBe(true)
		expect(Array.from(rawLosses)).toStrictEqual(Array.from(unmaskedLosses))

		// Single-slot weight matches an all-zero-except-slot weighting and ignores masked tokens.
		await ref.backward.zero()
		await dut.backward.zero()
		const slotTwoOne = await ref.backward.accumulate({
			...LLAMA_SPAN,
			weights: Float32Array.of(0, 0, 1, 0, 0, 0),
		})
		const slotTwoHundred = await dut.backward.accumulate({
			...LLAMA_SPAN,
			weights: Float32Array.of(0, 0, 100, 0, 0, 0),
		})
		expect(Math.abs(slotTwoOne.loss - slotTwoHundred.loss)).toBeLessThanOrEqual(1e-6)
		const refSingleGrads = await probeBackwardGradients(ref.backward, {
			...LLAMA_SPAN,
			weights: Float32Array.of(0, 0, 1, 0, 0, 0),
		})
		const dutSingleGrads = await probeBackwardGradients(dut.backward, {
			...LLAMA_SPAN,
			weights: Float32Array.of(0, 0, 100, 0, 0, 0),
		})
		const maxSingleDiff = refSingleGrads.reduce((worst, state, idx) => {
			const other = requireValue(dutSingleGrads[idx], 'matching single-slot grad')
			return state.first.reduce(
				(inner, val, elem) => Math.max(inner, Math.abs(val - (other.first[elem] ?? 0))),
				worst,
			)
		}, 0)
		expect(maxSingleDiff).toBe(0)

		// Negative scale combines cleanly with weights to cancel gradients exactly.
		await dut.backward.zero()
		const posWeighted = await dut.backward.accumulate({
			...LLAMA_SPAN,
			scale: 1.5,
			weights: sparseWeights,
		})
		const negWeighted = await dut.backward.accumulate({
			...LLAMA_SPAN,
			scale: -1.5,
			weights: sparseWeights,
		})
		expect(Math.abs(posWeighted.loss + negWeighted.loss)).toBeLessThanOrEqual(1e-6)
		const canceledNorm = await dut.backward.step({
			step: 3,
			rate: 1e-3,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		expect(canceledNorm).toBeLessThanOrEqual(1e-6)

		// Extreme dynamic range (subnormal 1e-40 alongside 1e37) stays finite.
		await dut.backward.zero()
		const extremeReading = await dut.backward.accumulate({
			...LLAMA_SPAN,
			weights: Float32Array.of(1e-40, 0, 1e37, 1e-40, 0, 0),
		})
		expect(Number.isFinite(extremeReading.loss)).toBe(true)

		await expect(
			dut.backward.accumulate({ ...LLAMA_SPAN, weights: Float32Array.of(1, 2) }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			dut.backward.accumulate({ ...LLAMA_SPAN, weights: new Float32Array(targetCount) }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			dut.backward.accumulate({
				...LLAMA_SPAN,
				weights: Float32Array.of(1, -1, 1, 1, 1, 1),
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('tracks Knuth TwoSum compensation through KernelBackward step, measure, snapshot, restore, and LISA', async () => {
		const base = buildTinyBase()
		const plain = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		})
		const compEngine = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		})
		const lisaComp = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0, 1], targets: ['attn_q'], blocks: 1, interval: 1, norms: true },
		})
		onTestFinished(async () => {
			await plain.backward.destroy()
			await plain.options.executor.destroy()
			await compEngine.backward.destroy()
			await compEngine.options.executor.destroy()
			await lisaComp.backward.destroy()
			await lisaComp.options.executor.destroy()
		})

		const plainOpt: OptimizerStep = {
			step: 1,
			rate: 1e-8,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		for (let step = 1; step <= 15; step += 1) {
			await plain.backward.zero()
			await plain.backward.accumulate(LLAMA_SPAN)
			await plain.backward.step({ ...plainOpt, step, compensated: false })

			await compEngine.backward.zero()
			await compEngine.backward.accumulate(LLAMA_SPAN)
			const reading = await compEngine.backward.measure({ ...plainOpt, step, compensated: true })
			expect(reading.some((item) => item.update > 0)).toBe(true)
			await compEngine.backward.step({ ...plainOpt, step, compensated: true })
		}
		const midSnap = await compEngine.backward.snapshot()
		expect(midSnap.every((item) => item.compensation !== undefined)).toBe(true)
		await compEngine.backward.restore(midSnap)
		for (let step = 16; step <= 25; step += 1) {
			await plain.backward.zero()
			await plain.backward.accumulate(LLAMA_SPAN)
			await plain.backward.step({ ...plainOpt, step, compensated: false })

			await compEngine.backward.zero()
			await compEngine.backward.accumulate(LLAMA_SPAN)
			const reading = await compEngine.backward.measure({ ...plainOpt, step, compensated: true })
			expect(reading.some((item) => item.update > 0)).toBe(true)
			await compEngine.backward.step({ ...plainOpt, step, compensated: true })
		}

		const plainSnap = await plain.backward.snapshot()
		const compSnap = await compEngine.backward.snapshot()
		expect(plainSnap.every((item) => item.compensation === undefined)).toBe(true)
		expect(compSnap.every((item) => item.compensation !== undefined)).toBe(true)
		expect(compSnap.some((item) => item.compensation?.some((val) => val !== 0) === true)).toBe(true)
		expect(matchesParameterSnapshots(compSnap, midSnap)).toBe(false)
		expect(matchesParameterSnapshots(compSnap, plainSnap)).toBe(false)
		await compEngine.backward.restore(midSnap)
		const restoredMidSnap = await compEngine.backward.snapshot()
		expect(matchesParameterSnapshots(restoredMidSnap, midSnap)).toBe(true)

		// LISA rotates layer 1 -> layer 0 at round 2 (`selectLisaLayers([0, 1], 1, 2)`), preserving active anchor compensation and folding leaving block compensation cleanly
		for (let step = 1; step <= 2; step += 1) {
			await lisaComp.backward.zero()
			await lisaComp.backward.accumulate(LLAMA_SPAN)
			await lisaComp.backward.step({ ...plainOpt, step, rate: 1e-4, compensated: true })
		}
		const lisaSnap = await lisaComp.backward.snapshot()
		const inactiveOverlay = requireValue(
			lisaSnap.find((s) => s.first.length === 0),
			'inactive LISA overlay',
		)
		expect(inactiveOverlay.compensation).toBeUndefined()
		expect(
			lisaSnap.filter((s) => s.first.length > 0).every((s) => s.compensation !== undefined),
		).toBe(true)
		await lisaComp.backward.restore(lisaSnap)
	})

	it('clears compensation state across true, false, and true AdamW steps to match a fresh engine', async () => {
		const base = buildTinyBase()
		const switched = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		})
		const fresh = await createConfiguredBackward(base, 16, {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		})
		onTestFinished(async () => {
			await switched.backward.destroy()
			await switched.options.executor.destroy()
			await fresh.backward.destroy()
			await fresh.options.executor.destroy()
		})

		const opt: OptimizerStep = {
			step: 1,
			rate: 1e-8,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		for (let step = 1; step <= 10; step += 1) {
			await switched.backward.zero()
			await switched.backward.accumulate(LLAMA_SPAN)
			await switched.backward.step({ ...opt, step, compensated: true })
		}
		const compSnap = await switched.backward.snapshot()
		expect(compSnap.some((item) => item.compensation?.some((val) => val !== 0) === true)).toBe(true)

		await switched.backward.zero()
		await switched.backward.accumulate(LLAMA_SPAN)
		await switched.backward.step({ ...opt, step: 11, compensated: false })
		const clearedSnap = await switched.backward.snapshot()
		expect(clearedSnap.every((item) => item.compensation === undefined)).toBe(true)

		await fresh.backward.restore(clearedSnap)
		for (let step = 12; step <= 16; step += 1) {
			await switched.backward.zero()
			await switched.backward.accumulate(LLAMA_SPAN)
			await switched.backward.step({ ...opt, step, compensated: true })

			await fresh.backward.zero()
			await fresh.backward.accumulate(LLAMA_SPAN)
			await fresh.backward.step({ ...opt, step, compensated: true })
		}
		expect(
			matchesParameterSnapshots(
				await switched.backward.snapshot(),
				await fresh.backward.snapshot(),
			),
		).toBe(true)
	})

	it('preserves Float64 decay accuracy across two-stage EFT when step dominates weight decay', () => {
		const rate = 1e-1
		const decay = 1e-8
		const opt: OptimizerStep = {
			step: 1,
			rate,
			decay,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
			compensated: true,
		}
		const wStd = Float32Array.of(1.0, -1.5)
		const cStd = Float32Array.of(0, 0)
		const wCau = Float32Array.of(1.0, -1.5)
		const cCau = Float32Array.of(0, 0)
		const wOracle = Float64Array.of(1.0, -1.5)
		const decayRate = rate * decay
		const posGrad = Float32Array.of(1.0, 1.0)
		const negGrad = Float32Array.of(-1.0, -1.0)

		for (let step = 1; step <= 1000; step += 1) {
			const g = step % 2 === 1 ? posGrad : negGrad
			const sign = step % 2 === 1 ? 1 : -1
			const step64 = (rate * sign) / (1 + 1e-8)
			for (let i = 0; i < wOracle.length; i += 1) {
				const wo = wOracle[i] ?? 0
				wOracle[i] = wo - (wo * decayRate + step64)
			}
			stepAdamW(
				wStd,
				g,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				{ ...opt, step },
				1,
				1,
				step,
				undefined,
				undefined,
				cStd,
			)
			stepAdamW(
				wCau,
				g,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				{ ...opt, step, cautious: true },
				1,
				1,
				step,
				undefined,
				[2, 1],
				cCau,
			)
		}

		for (let i = 0; i < wOracle.length; i += 1) {
			const oracle = wOracle[i] ?? 0
			const stdRel = Math.abs((wStd[i] ?? 0) + (cStd[i] ?? 0) - oracle) / Math.abs(oracle)
			const cauRel = Math.abs((wCau[i] ?? 0) + (cCau[i] ?? 0) - oracle) / Math.abs(oracle)
			expect(stdRel).toBeLessThan(1e-8)
			expect(cauRel).toBeLessThan(1e-8)
		}
	})

	it(
		'matches Tier 2 finite differences on Option 2 geometry (hd=64, GQA 2:1) Q4_K_M mixed tied-Q6_K base across adapter and section/LISA modes',
		{ timeout: 60_000 },
		async () => {
			const hidden = 256
			const kv = 128
			const ffn = 512
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				...([0, 1] as const).flatMap(
					(layer): ReadonlyArray<readonly [string, readonly number[]]> => [
						[`model.layers.${layer}.input_layernorm.weight`, [hidden]],
						[`model.layers.${layer}.self_attn.q_proj.weight`, [hidden, hidden]],
						[`model.layers.${layer}.self_attn.k_proj.weight`, [kv, hidden]],
						[`model.layers.${layer}.self_attn.v_proj.weight`, [kv, hidden]],
						[`model.layers.${layer}.self_attn.o_proj.weight`, [hidden, hidden]],
						[`model.layers.${layer}.post_attention_layernorm.weight`, [hidden]],
						[`model.layers.${layer}.mlp.gate_proj.weight`, [ffn, hidden]],
						[`model.layers.${layer}.mlp.up_proj.weight`, [ffn, hidden]],
						[`model.layers.${layer}.mlp.down_proj.weight`, [hidden, ffn]],
					],
				),
				['model.norm.weight', [hidden]],
			]
			const f32Base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const size = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, size), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
						)
						return { name, dtype: 'F32' as const, shape, bytes: new Uint8Array(vals.buffer) }
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 4,
					num_key_value_heads: 2,
					num_hidden_layers: 2,
					max_position_embeddings: 256,
				}),
			)
			const q4kmBase = quantizeBase(f32Base, 'Q4_K_M')
			const adapterDut = await createConfiguredBackward(q4kmBase, 32, {
				mode: 'adapter',
				segment: 64,
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
				},
			})
			onTestFinished(async () => {
				await adapterDut.backward.destroy()
				await adapterDut.options.executor.destroy()
			})
			expect(adapterDut.options.weights.embedding.format).toBe('Q6_K')
			expect(
				adapterDut.options.weights.blocks.some((b) => b.gate.every((g) => g.format === 'Q4_K')),
			).toBe(true)
			expect(adapterDut.options.weights.blocks.some((b) => b.down.format === 'Q6_K')).toBe(true)

			const span = { tokens: Uint32Array.of(1, 7, 15, 29, 43, 61, 83, 101), prompt: 2 } as const
			const adapterReport = await checkKernelFiniteDiff(adapterDut.backward, span, 1e-3, 4)
			expect(adapterReport.cosine).toBeGreaterThanOrEqual(0.999)
			await adapterDut.backward.zero()
			const r1 = await adapterDut.backward.accumulate(span)
			expect(Number.isFinite(r1.loss)).toBe(true)
			await adapterDut.backward.step({
				step: 1,
				rate: 5e-4,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			})
			await adapterDut.backward.zero()
			const r2 = await adapterDut.backward.accumulate(span)
			expect(Number.isFinite(r2.loss)).toBe(true)

			const sectionDut = await createConfiguredBackward(q4kmBase, 32, {
				mode: 'section',
				segment: 64,
				section: {
					targets: ['token_embd', 'attn_norm', 'ffn_down'],
					blocks: 1,
					interval: 1,
					norms: true,
				},
			})
			onTestFinished(async () => {
				await sectionDut.backward.destroy()
				await sectionDut.options.executor.destroy()
			})
			const sectionReport = await checkKernelFiniteDiff(sectionDut.backward, span, 1e-3, 4)
			expect(sectionReport.cosine).toBeGreaterThanOrEqual(0.999)
		},
	)

	it(
		'matches finite differences and single-row parity across VOCABULARY_STRIP single-strip (16384) and multi-strip (16385) readout batching',
		{ timeout: 60_000 },
		async () => {
			for (const vocab of [VOCABULARY_STRIP, VOCABULARY_STRIP + 1]) {
				const hidden = 32
				const ffn = 128
				const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
					['model.embed_tokens.weight', [vocab, hidden]],
					['model.layers.0.input_layernorm.weight', [hidden]],
					['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
					['model.layers.0.self_attn.k_proj.weight', [16, hidden]],
					['model.layers.0.self_attn.v_proj.weight', [16, hidden]],
					['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
					['model.layers.0.post_attention_layernorm.weight', [hidden]],
					['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
					['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
					['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
					['model.norm.weight', [hidden]],
				]
				const extraVocab = Object.fromEntries(
					Array.from({ length: vocab - 264 }, (_, i) => [`<v${264 + i}>`, 264 + i]),
				)
				const base = importBase(
					buildFixtureSafetensors(
						specs.map(([name, shape], index) => {
							const size = shape.reduce((acc, dim) => acc * dim, 1)
							const vals = Float32Array.from(buildFixtureValues(index, size), (v) =>
								name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
							)
							return { name, dtype: 'F32' as const, shape, bytes: new Uint8Array(vals.buffer) }
						}),
					),
					buildFixtureTokenizerJSON({ model: buildFixtureModel({}, extraVocab) }),
					buildConfigJSON({
						hidden_size: hidden,
						intermediate_size: ffn,
						num_attention_heads: 2,
						num_key_value_heads: 1,
						num_hidden_layers: 1,
						vocab_size: vocab,
						max_position_embeddings: 256,
					}),
				)
				const tokens = Uint32Array.of(1, 42, 300, vocab - 1, 17, 512, 99, 255)
				const span = { tokens, prompt: 2 } as const

				const plan = {
					mode: 'section',
					segment: 64,
					section: { targets: ['ffn_down', 'output_norm', 'token_embd'], norms: true },
				} as const
				const dutStrict = await createConfiguredBackward(base, 128, plan)
				onTestFinished(async () => {
					await dutStrict.backward.destroy()
					await dutStrict.options.executor.destroy()
				})
				const report = await checkKernelFiniteDiff(dutStrict.backward, span, 1e-3, 4)
				expect(report.cosine).toBeGreaterThanOrEqual(0.9999)

				// Compare multi-row batched #readoutBackward (batchSize >= 4) against single-row scaled accumulation.
				const singleDut = await createConfiguredBackward(base, 128, plan)
				onTestFinished(async () => {
					await singleDut.backward.destroy()
					await singleDut.options.executor.destroy()
				})
				await dutStrict.backward.zero()
				const multiReading = await dutStrict.backward.accumulate(span)
				const targetCount = tokens.length - span.prompt
				await singleDut.backward.zero()
				const singleLosses: number[] = []
				for (let t = 0; t < targetCount; t += 1) {
					const weights = new Float32Array(targetCount)
					weights[t] = 1
					const part = await singleDut.backward.accumulate({
						tokens,
						prompt: span.prompt,
						weights,
						scale: 1 / targetCount,
					})
					singleLosses.push(part.loss)
				}
				const singleLossSum = singleLosses.reduce((sum, item) => sum + item, 0)
				expect(Math.abs(multiReading.loss - singleLossSum)).toBeLessThan(1e-5)
				const probeOpt = {
					step: 1,
					rate: 1e-3,
					decay: 0,
					first: 0.9,
					second: 0.999,
					epsilon: 1e-8,
					clip: 0,
				} as const
				await dutStrict.backward.step(probeOpt)
				await singleDut.backward.step(probeOpt)
				const multiSnap = await dutStrict.backward.snapshot()
				const singleSnap = await singleDut.backward.snapshot()
				for (const [idx, entry] of multiSnap.entries()) {
					const singleEntry = requireValue(singleSnap[idx], 'matching single-row entry')
					for (let j = 0; j < entry.first.length; j += 1) {
						expect(Math.abs((entry.first[j] ?? 0) - (singleEntry.first[j] ?? 0))).toBeLessThan(1e-6)
					}
				}
			}
		},
	)
})
