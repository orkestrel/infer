import {
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	WGSL_EFT,
	WGSL_USAGE,
} from '@orkestrel/wgsl'
import type { OptimizerStep, ParameterState, TokenSpan, TrainPlan } from '@src/core'
import { requireValue } from '@orkestrel/test'
import {
	alignOffset,
	BACKWARD_LIMITS,
	BACKWARD_PROGRAMS,
	buildAdamWPasses,
	buildPassBuffers,
	buildPassValues,
	createGraphicsBackward,
	createKernelBackward,
	createPassBuffer,
	DELTA_WY_CHUNK,
	FORWARD_PROGRAMS,
	GraphicsBackward,
	importBase,
	isParameterReading,
	planPasses,
	quantizeBase,
	readDeviceLimits,
	readFloatBits,
	readShaderFeatures,
	resolveGraphicsDevice,
	stepAdamW,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildCompressedBase,
	buildConfigJSON,
	buildFixtureSafetensors,
	buildFixtureValues,
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyUntiedBase,
	buildFixtureTokenizerJSON,
	createBackboneOptions,
	pickKernelBackwardOptions,
	runBackwardSteps,
	TINY_HYBRID_LIMIT,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'
import {
	compareBackwardGradients,
	compareVectors,
	openPassDevice,
	recordDevice,
	runBackwardParity,
	snapshotsMatchBits,
	verifyGpuFiniteDiff,
} from '../../../setupBrowser.js'

describe('GraphicsBackward', { timeout: 180_000 }, () => {
	it('passes Tier 2 central finite differences (cos >= 0.99995, maxDiff <= 2e-3) for llama adapter and section plans', async () => {
		const base = buildTinyBase()
		const options = await createBackboneOptions(base, 16)
		await options.executor.destroy()
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }

		// Adapter mode (LoRA across attention + FFN)
		await backward.configure({
			mode: 'adapter',
			segment: 4,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_v', 'ffn_gate', 'ffn_down'],
				seed: 11,
			},
		})
		// Warm up lora_b from zero so lora_a gradients are non-zero for FD check
		const initSnap = await backward.snapshot()
		await backward.restore(
			initSnap.map((tensor) =>
				tensor.name.endsWith('.lora_b')
					? {
							...tensor,
							values: Float32Array.from(tensor.values, (_, i) => ((i % 5) - 2) * 0.05),
						}
					: tensor,
			),
		)
		const adapterFd = await verifyGpuFiniteDiff(backward, example, 6, 1e-3)
		expect(adapterFd.samples).toBeGreaterThan(20)
		expect(adapterFd.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(adapterFd.maxDiff).toBeLessThanOrEqual(2e-3)

		// Static section mode (projections + norms + token_embd)
		await backward.configure({
			mode: 'section',
			segment: 4,
			section: {
				layers: [0, 2],
				targets: ['attn_q', 'attn_output', 'ffn_down', 'attn_norm', 'output_norm', 'token_embd'],
			},
		})
		const sectionFd = await verifyGpuFiniteDiff(backward, example, 4, 1e-3)
		expect(sectionFd.samples).toBeGreaterThan(20)
		expect(sectionFd.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(sectionFd.maxDiff).toBeLessThanOrEqual(2e-3)
	})

	it('passes Tier 2 central finite differences (cos >= 0.99995, maxDiff <= 2e-3) for qwen35 hybrid DeltaNet across multi-segment boundaries', async () => {
		const base = buildTinyHybridBase(13, undefined, [], 'Q8_0')
		const options = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await options.executor.destroy()
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		// Length 8 with segment = 3 forces 3 segments -> tests reverse-time dState & dsFuture handoffs!
		const example = { tokens: Uint32Array.of(2, 5, 1, 7, 4, 9, 3, 6), prompt: 2 }

		// Qwen35 adapter mode (DeltaNet + gated/normed attention over Q8_0 base)
		const adapterPlan: TrainPlan = {
			mode: 'adapter',
			segment: 3,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: [
					'attn_qkv',
					'attn_gate',
					'ssm_beta',
					'ssm_alpha',
					'ssm_out',
					'attn_q',
					'ffn_down',
				],
				seed: 19,
			},
		}
		const gradParity = await compareBackwardGradients(
			base,
			TINY_HYBRID_LIMIT,
			adapterPlan,
			example,
			1,
			5e-2,
		)
		expect(gradParity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(gradParity.maxDiff).toBeLessThanOrEqual(5e-4)
		const cpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		const cpuOracle = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		onTestFinished(async () => {
			await cpuOracle.destroy()
			await cpuOpts.executor.destroy()
		})
		await backward.configure(adapterPlan)
		await cpuOracle.configure(adapterPlan)
		// Warm up LoRA B with one realistic AdamW step so both A and B carry non-zero gradients
		await backward.zero()
		await backward.accumulate(example)
		await backward.step({
			step: 1,
			rate: 5e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		const adapterFd = await verifyGpuFiniteDiff(backward, example, 4, 1e-3, cpuOracle)
		expect(adapterFd.samples).toBeGreaterThan(20)
		expect(adapterFd.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(adapterFd.maxDiff).toBeLessThanOrEqual(2e-3)

		// Qwen35 section mode on F32 base (including ssm_conv1d, ssm_dt, ssm_a, ssm_norm, attn_q_norm, attn_k_norm)
		const f32Base = buildTinyHybridBase(13, undefined, [], 'F32')
		const secGpuOpts = await createBackboneOptions(f32Base, TINY_HYBRID_LIMIT)
		await secGpuOpts.executor.destroy()
		const secBackward = await createGraphicsBackward({
			context: secGpuOpts.context,
			weights: secGpuOpts.weights,
		})
		const secCpuOpts = await createBackboneOptions(f32Base, TINY_HYBRID_LIMIT)
		const secCpuOracle = createKernelBackward(pickKernelBackwardOptions(secCpuOpts))
		onTestFinished(async () => {
			await secBackward.destroy()
			await secCpuOracle.destroy()
			await secCpuOpts.executor.destroy()
		})
		const sectionPlan: TrainPlan = {
			mode: 'section',
			segment: 3,
			section: {
				layers: [2, 3],
				targets: [
					'ssm_conv1d',
					'ssm_dt',
					'ssm_a',
					'ssm_norm',
					'ssm_out',
					'attn_q_norm',
					'attn_k_norm',
					'post_attention_norm',
				],
			},
		}
		const secGradParity = await compareBackwardGradients(
			f32Base,
			TINY_HYBRID_LIMIT,
			sectionPlan,
			example,
			0,
		)
		expect(secGradParity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(secGradParity.maxDiff).toBeLessThanOrEqual(5e-4)
		await secBackward.configure(sectionPlan)
		await secCpuOracle.configure(sectionPlan)
		const sectionFd = await verifyGpuFiniteDiff(secBackward, example, 4, 1e-3, secCpuOracle)
		expect(sectionFd.samples).toBeGreaterThan(20)
		expect(sectionFd.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(sectionFd.maxDiff).toBeLessThanOrEqual(2e-3)
	})

	it('matches KernelBackward and Tier 2 finite differences across a multi-chunk Compact WY hybrid segment spanning two chunks', async () => {
		const f32Base = buildTinyHybridBase(13, undefined, [], 'F32')
		const limit = 160
		const tokens = Uint32Array.from({ length: 75 }, (_, index) => (index * 11 + 3) % 264)
		const example = { tokens, prompt: 4 }
		const chunkCount = Math.ceil(tokens.length / DELTA_WY_CHUNK)
		expect(chunkCount).toBe(2)
		const sectionPlan: TrainPlan = {
			mode: 'section',
			segment: 75,
			section: {
				layers: [2, 3],
				targets: [
					'ssm_conv1d',
					'ssm_dt',
					'ssm_a',
					'ssm_norm',
					'ssm_out',
					'attn_q_norm',
					'attn_k_norm',
					'post_attention_norm',
				],
			},
		}
		const gradParity = await compareBackwardGradients(f32Base, limit, sectionPlan, example, 0)
		expect(gradParity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(gradParity.maxDiff).toBeLessThanOrEqual(5e-4)

		const gpuOpts = await createBackboneOptions(f32Base, limit)
		await gpuOpts.executor.destroy()
		const gpuBackward = await createGraphicsBackward({
			context: gpuOpts.context,
			weights: gpuOpts.weights,
		})
		const cpuOpts = await createBackboneOptions(f32Base, limit)
		const cpuOracle = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		onTestFinished(async () => {
			await gpuBackward.destroy()
			await cpuOracle.destroy()
			await cpuOpts.executor.destroy()
		})
		await gpuBackward.configure(sectionPlan)
		await cpuOracle.configure(sectionPlan)
		const sectionFd = await verifyGpuFiniteDiff(gpuBackward, example, 2, 1e-3, cpuOracle)
		expect(sectionFd.samples).toBeGreaterThan(15)
		expect(sectionFd.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(sectionFd.maxDiff).toBeLessThanOrEqual(2e-3)
	})

	it('matches CPU KernelBackward over 20 AdamW steps (loss diff <= 1e-4, param cosine >= 0.9999) with decreasing loss', async () => {
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }

		// 1. Llama adapter 20-step parity
		const llamaPlan: TrainPlan = {
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'attn_v', 'ffn_down'], seed: 7 },
		}
		const llamaParity = await runBackwardParity(buildTinyBase(), 16, llamaPlan, example, 20, 2e-2)
		expect(llamaParity.maxLossDiff).toBeLessThanOrEqual(1e-4)
		expect(llamaParity.minCosine).toBeGreaterThanOrEqual(0.9999)
		expect(llamaParity.gpuLosses[19] ?? 99).toBeLessThan(llamaParity.gpuLosses[0] ?? 0)

		// 2. Qwen35 hybrid DeltaNet section 20-step parity (with LISA rotation every 5 steps!)
		const hybridPlan: TrainPlan = {
			mode: 'section',
			segment: 3,
			section: {
				layers: [0, 1, 2, 3],
				blocks: 1,
				interval: 5,
				norms: true,
				format: 'BF16',
				targets: ['ssm_out', 'attn_output', 'ffn_down'],
			},
		}
		const hybridParity = await runBackwardParity(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
			hybridPlan,
			example,
			20,
			2e-4,
		)
		// Steps 1-5 prior to deterministic BF16 LISA rotation hold <= 1e-4; a single weight near a BF16 midpoint can flip by 1 BF16 ULP after step 5 across GPU vendors.
		for (let i = 0; i < 5; i += 1) {
			expect(
				Math.abs((hybridParity.cpuLosses[i] ?? 0) - (hybridParity.gpuLosses[i] ?? 0)),
			).toBeLessThanOrEqual(1e-4)
		}
		expect(hybridParity.maxLossDiff).toBeLessThanOrEqual(2.5e-4)
		expect(hybridParity.minCosine).toBeGreaterThanOrEqual(0.9999)
		expect(hybridParity.gpuLosses[19] ?? 99).toBeLessThan(hybridParity.gpuLosses[0] ?? 0)

		// 3. Qwen35 hybrid stochastic LISA parity (BF16 and Q8_0 across CPU vs WebGPU)
		for (const format of ['BF16', 'Q8_0'] as const) {
			const stochasticPlan: TrainPlan = {
				mode: 'section',
				segment: 3,
				section: {
					layers: [0, 1, 2, 3],
					blocks: 1,
					interval: 2,
					norms: true,
					format,
					targets: ['ssm_out', 'attn_output', 'ffn_down'],
					stochastic: true,
					seed: 43,
				},
			}
			const stochasticParity = await runBackwardParity(
				buildTinyHybridBase(13, 264, [], 'F32'),
				TINY_HYBRID_LIMIT,
				stochasticPlan,
				example,
				6,
				2e-4,
			)
			expect(stochasticParity.maxLossDiff).toBeLessThanOrEqual(1e-4)
			expect(stochasticParity.minCosine).toBeGreaterThanOrEqual(0.9999)
		}
	})

	it('resumes bit-exact across 5 + snapshot + restore + 5 steps in adapter, LISA, and stochastic LISA section modes and exports valid digests', async () => {
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }
		const plans: readonly TrainPlan[] = [
			{
				mode: 'adapter',
				segment: 4,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'], seed: 5 },
			},
			{
				mode: 'section',
				segment: 4,
				section: {
					layers: [0, 1, 2],
					blocks: 1,
					interval: 3,
					norms: true,
					format: 'BF16',
					targets: ['attn_output', 'ffn_down'],
				},
			},
			{
				mode: 'section',
				segment: 4,
				section: {
					layers: [0, 1, 2],
					blocks: 1,
					interval: 3,
					norms: true,
					format: 'BF16',
					targets: ['attn_output', 'ffn_down'],
					stochastic: true,
					seed: 41,
				},
			},
		]
		for (const plan of plans) {
			const optsA = await createBackboneOptions(buildTinyBase(), 16)
			await optsA.executor.destroy()
			const optsB = await createBackboneOptions(buildTinyBase(), 16)
			await optsB.executor.destroy()
			const continuous = await createGraphicsBackward({
				context: optsA.context,
				weights: optsA.weights,
			})
			const resumed = await createGraphicsBackward({
				context: optsB.context,
				weights: optsB.weights,
			})
			onTestFinished(async () => {
				await continuous.destroy()
				await resumed.destroy()
			})
			await continuous.configure(plan)
			await resumed.configure(plan)
			for (let step = 1; step <= 5; step += 1) {
				const update: OptimizerStep = {
					step,
					rate: 1e-2,
					decay: 1e-2,
					first: 0.9,
					second: 0.999,
					epsilon: 1e-8,
					clip: 1,
				}
				await continuous.zero()
				await continuous.accumulate(example)
				await continuous.step(update)
			}
			const mid = await continuous.snapshot()
			await resumed.restore(mid)
			for (let step = 6; step <= 10; step += 1) {
				const update: OptimizerStep = {
					step,
					rate: 1e-2,
					decay: 1e-2,
					first: 0.9,
					second: 0.999,
					epsilon: 1e-8,
					clip: 1,
				}
				await continuous.zero()
				await continuous.accumulate(example)
				await continuous.step(update)
				await resumed.zero()
				await resumed.accumulate(example)
				await resumed.step(update)
			}
			const snapA = await continuous.snapshot()
			const snapB = await resumed.snapshot()
			expect(snapshotsMatchBits(snapA, snapB)).toBe(true)
			const expA = await continuous.export()
			const expB = await resumed.export()
			expect(expA.digest).toBe(expB.digest)
		}

		// Q8_0 stochastic LISA 5+5 resume on hybrid base (ffn_down columns = 32 -> Q8_0 blocks)
		const q80Plan: TrainPlan = {
			mode: 'section',
			segment: 3,
			section: {
				layers: [0, 1, 2, 3],
				blocks: 1,
				interval: 2,
				norms: true,
				format: 'Q8_0',
				targets: ['ssm_out', 'attn_output', 'ffn_down'],
				stochastic: true,
				seed: 41,
			},
		}
		const optsQ8A = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		await optsQ8A.executor.destroy()
		const optsQ8B = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		await optsQ8B.executor.destroy()
		const contQ8 = await createGraphicsBackward({
			context: optsQ8A.context,
			weights: optsQ8A.weights,
		})
		const resQ8 = await createGraphicsBackward({
			context: optsQ8B.context,
			weights: optsQ8B.weights,
		})
		onTestFinished(async () => {
			await contQ8.destroy()
			await resQ8.destroy()
		})
		await contQ8.configure(q80Plan)
		await resQ8.configure(q80Plan)
		await runBackwardSteps(contQ8, example, 1, 5, 1e-2)
		await resQ8.restore(await contQ8.snapshot())
		await runBackwardSteps(contQ8, example, 6, 5, 1e-2)
		await runBackwardSteps(resQ8, example, 6, 5, 1e-2)
		expect(snapshotsMatchBits(await contQ8.snapshot(), await resQ8.snapshot())).toBe(true)
		expect((await contQ8.export()).digest).toBe((await resQ8.export()).digest)
	})

	it('keeps LISA overlays bit-identical to the default when stochastic is false and draws them deterministically by seed when true', async () => {
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }
		const section = {
			layers: [0, 1, 2],
			blocks: 1,
			interval: 1,
			norms: true,
			format: 'BF16',
			targets: ['attn_output', 'ffn_down'],
		} as const
		const plans: readonly TrainPlan[] = [
			{ mode: 'section', segment: 4, section },
			{ mode: 'section', segment: 4, section: { ...section, stochastic: false, seed: 9 } },
			{ mode: 'section', segment: 4, section: { ...section, stochastic: true, seed: 9 } },
			{ mode: 'section', segment: 4, section: { ...section, stochastic: true, seed: 9 } },
			{ mode: 'section', segment: 4, section: { ...section, stochastic: true, seed: 10 } },
		]
		const runs: Array<{ readonly snapshot: readonly ParameterState[]; readonly digest: string }> =
			[]
		for (const plan of plans) {
			const options = await createBackboneOptions(buildTinyBase(), 16)
			await options.executor.destroy()
			const backward = await createGraphicsBackward({
				context: options.context,
				weights: options.weights,
			})
			onTestFinished(() => backward.destroy())
			await backward.configure(plan)
			await runBackwardSteps(backward, example, 1, 6, 1e-2)
			const snapshot = await backward.snapshot()
			const exported = await backward.export()
			runs.push({ snapshot, digest: exported.digest })
		}
		const nearest = requireValue(runs[0], 'the round-to-nearest run')
		const explicit = requireValue(runs[1], 'the explicit stochastic: false run')
		const first = requireValue(runs[2], 'the first seed 9 run')
		const again = requireValue(runs[3], 'the second seed 9 run')
		const other = requireValue(runs[4], 'the seed 10 run')
		expect(nearest.snapshot.some((state) => state.first.length === 0)).toBe(true)
		expect(snapshotsMatchBits(explicit.snapshot, nearest.snapshot)).toBe(true)
		expect(explicit.digest).toBe(nearest.digest)
		expect(snapshotsMatchBits(again.snapshot, first.snapshot)).toBe(true)
		expect(again.digest).toBe(first.digest)
		expect(snapshotsMatchBits(first.snapshot, nearest.snapshot)).toBe(false)
		expect(snapshotsMatchBits(other.snapshot, first.snapshot)).toBe(false)
		expect(other.digest).not.toBe(first.digest)
	})

	it('reads back strictly 12 scalar bytes during step() and rejects ABORT, unconfigured ARGUMENT, and post-destroy DESTROYED', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const backward = new GraphicsBackward(device, {
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(async () => {
			await backward.destroy()
			device.destroy()
		})

		// Unconfigured refusal
		await expect(backward.zero()).rejects.toMatchObject({ code: 'ARGUMENT' })

		await backward.configure({
			mode: 'adapter',
			adapter: { rank: 2, alpha: 4, targets: ['attn_q'], seed: 3 },
		})
		await backward.zero()
		await backward.accumulate({ tokens: Uint32Array.of(3, 0, 5, 2), prompt: 2 })

		// Record copyBufferToBuffer byte sizes during step() -> strictly 12 bytes!
		const copySizes: number[] = []
		const origCreate = device.createCommandEncoder.bind(device)
		Object.defineProperty(device, 'createCommandEncoder', {
			configurable: true,
			value: (desc?: GPUCommandEncoderDescriptor) => {
				const enc = origCreate(desc)
				const origCopy = enc.copyBufferToBuffer.bind(enc)
				Object.defineProperty(enc, 'copyBufferToBuffer', {
					configurable: true,
					value: (src: GPUBuffer, srcOff: number, dst: GPUBuffer, dstOff: number, size: number) => {
						copySizes.push(size)
						origCopy(src, srcOff, dst, dstOff, size)
					},
				})
				return enc
			},
		})
		const norm = await backward.step({
			step: 1,
			rate: 1e-2,
			decay: 1e-2,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		expect(Number.isFinite(norm)).toBe(true)
		expect(copySizes).toStrictEqual([12])

		// ABORT signal refusal
		const stop = new AbortController()
		stop.abort()
		await expect(
			backward.accumulate({ tokens: Uint32Array.of(3, 0, 5, 2), prompt: 2 }, stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })

		// DESTROYED refusal + idempotent destroy
		await backward.destroy()
		await expect(backward.zero()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(backward.destroy()).resolves.toBeUndefined()
	})

	it('catches planted negative controls on WGSL AdamW bias correction and norm clipping', async () => {
		const { device } = await openPassDevice()
		const total = 16
		const params = Float32Array.from({ length: total }, (_, i) => (i - 8) * 0.1)
		const grads = Float32Array.from({ length: total }, () => 2.5)
		const firsts = Float32Array.from({ length: total }, () => -0.25)
		const seconds = Float32Array.from({ length: total }, () => 0.1)
		const scalars = new Float32Array(260)
		const update: OptimizerStep = {
			step: 2,
			rate: 1e-2,
			decay: 1e-2,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0.5,
		}
		const ref = params.slice()
		const refM = firsts.slice()
		const refV = seconds.slice()
		const norm = Math.sqrt(total * 2.5 * 2.5)
		stepAdamW(ref, grads, refM, refV, update, 1, update.clip / (norm + 1e-12), 2)

		// Corrupt AdamW WGSL by dropping clip scaling and first-moment bias correction
		const goodSource = FORWARD_PROGRAMS.adamw.update.entry.source
		const brokenClipSource = goodSource.replace(
			'bitcast<f32>(shape.gradScale) * scalars[3u]',
			'bitcast<f32>(shape.gradScale)',
		)
		const brokenBiasSource = goodSource.replace('m / bitcast<f32>(shape.corr1)', 'm')
		expect(brokenClipSource).not.toBe(goodSource)
		expect(brokenBiasSource).not.toBe(goodSource)

		const brokenClip = createWGSLProgram({
			name: 'adamw.update.noclip',
			entry: { ...FORWARD_PROGRAMS.adamw.update.entry, source: brokenClipSource },
			slots: FORWARD_PROGRAMS.adamw.update.slots,
			uniform: FORWARD_PROGRAMS.adamw.update.uniform,
			uses: FORWARD_PROGRAMS.adamw.update.fragments,
		})
		const brokenBias = createWGSLProgram({
			name: 'adamw.update.nobias',
			entry: { ...FORWARD_PROGRAMS.adamw.update.entry, source: brokenBiasSource },
			slots: FORWARD_PROGRAMS.adamw.update.slots,
			uniform: FORWARD_PROGRAMS.adamw.update.uniform,
			uses: FORWARD_PROGRAMS.adamw.update.fragments,
		})
		const bParams = createPassBuffer(device, params.byteLength)
		const bGrads = createPassBuffer(device, grads.byteLength)
		const bFirst = createPassBuffer(device, firsts.byteLength)
		const bSecond = createPassBuffer(device, seconds.byteLength)
		const bScalars = createPassBuffer(device, scalars.byteLength)
		const passes = buildAdamWPasses(
			readDeviceLimits(device.limits),
			[
				{ buffer: 0, offset: 0, size: bParams.size },
				{ buffer: 1, offset: 0, size: bGrads.size },
				{ buffer: 2, offset: 0, size: bFirst.size },
				{ buffer: 3, offset: 0, size: bSecond.size },
				{ buffer: 4, offset: 0, size: bScalars.size },
			],
			{ total, update, gradScale: 1, slices: [{ offset: 0, length: total, localStep: 2 }] },
		)
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(async () => {
			await session.destroy()
			bParams.destroy()
			bGrads.destroy()
			bFirst.destroy()
			bSecond.destroy()
			bScalars.destroy()
			device.destroy()
		})
		const [sNorm, sRed, sGood, sNoClip, sNoBias] = await Promise.all([
			session.prepare(FORWARD_PROGRAMS.adamw.norm),
			session.prepare(FORWARD_PROGRAMS.adamw.reduce),
			session.prepare(FORWARD_PROGRAMS.adamw.update),
			session.prepare(brokenClip),
			session.prepare(brokenBias),
		])
		const bufs = [bParams, bGrads, bFirst, bSecond, bScalars]
		const outputs: Float32Array[] = []
		for (const statement of [sGood, sNoClip, sNoBias]) {
			device.queue.writeBuffer(bParams, 0, params)
			device.queue.writeBuffer(bGrads, 0, grads)
			device.queue.writeBuffer(bFirst, 0, firsts)
			device.queue.writeBuffer(bSecond, 0, seconds)
			device.queue.writeBuffer(bScalars, 0, scalars)
			const batch = session.batch()
			for (const [programStatement, pass] of [
				[sNorm, requireValue(passes[0], 'p0')],
				[sRed, requireValue(passes[1], 'p1')],
				[statement, requireValue(passes[2], 'p2')],
			] as const) {
				batch.encode(
					programStatement.bind(buildPassBuffers(programStatement.program, pass.bindings, bufs)),
					buildPassValues(programStatement.program.uniform.struct, pass.parameters),
					pass.groups,
				)
			}
			const outBytes = batch.read(bParams, 0, params.byteLength)
			await batch.execute()
			outputs.push(new Float32Array(await outBytes))
		}
		const goodOut = requireValue(outputs[0], 'goodOut')
		const noClipOut = requireValue(outputs[1], 'noClipOut')
		const noBiasOut = requireValue(outputs[2], 'noBiasOut')
		expect(compareVectors(goodOut, ref).maxDiff).toBeLessThan(1e-6)
		expect(compareVectors(noClipOut, ref).maxDiff).toBeGreaterThan(1e-4)
		expect(compareVectors(noBiasOut, ref).maxDiff).toBeGreaterThan(1e-4)

		// Sub-ULP f32 decay cancellation check: rate * decay = 2e-8 vanishes under `1.0 - rate * decay` in f32
		const brokenRetainSource = goodSource.replace(
			'let decayRate = rate * bitcast<f32>(shape.decay);\n\tlet w = params[at];\n\tparams[at] = w - (w * decayRate + (rate * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon)));',
			'let retain = 1.0 - rate * bitcast<f32>(shape.decay);\n\tparams[at] = params[at] * retain - (rate * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon));',
		)
		expect(brokenRetainSource).not.toBe(goodSource)
		const brokenRetain = createWGSLProgram({
			name: 'adamw.update.noretain',
			entry: { ...FORWARD_PROGRAMS.adamw.update.entry, source: brokenRetainSource },
			slots: FORWARD_PROGRAMS.adamw.update.slots,
			uniform: FORWARD_PROGRAMS.adamw.update.uniform,
			uses: FORWARD_PROGRAMS.adamw.update.fragments,
		})
		const sNoRetain = await session.prepare(brokenRetain)
		const subParams = Float32Array.from({ length: total }, () => 1.0)
		const subGrads = Float32Array.from({ length: total }, () => 1.0)
		const subMoments = new Float32Array(total)
		const subUpdate: OptimizerStep = {
			step: 1,
			rate: 2e-8,
			decay: 1,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		const cpuSub = subParams.slice()
		stepAdamW(cpuSub, subGrads, subMoments.slice(), subMoments.slice(), subUpdate, 1, 1, 1)
		const subPasses = buildAdamWPasses(
			readDeviceLimits(device.limits),
			[
				{ buffer: 0, offset: 0, size: bParams.size },
				{ buffer: 1, offset: 0, size: bGrads.size },
				{ buffer: 2, offset: 0, size: bFirst.size },
				{ buffer: 3, offset: 0, size: bSecond.size },
				{ buffer: 4, offset: 0, size: bScalars.size },
			],
			{
				total,
				update: subUpdate,
				gradScale: 1,
				slices: [{ offset: 0, length: total, localStep: 1 }],
			},
		)
		const subOutputs: Float32Array[] = []
		for (const stmt of [sGood, sNoRetain]) {
			device.queue.writeBuffer(bParams, 0, subParams)
			device.queue.writeBuffer(bGrads, 0, subGrads)
			device.queue.writeBuffer(bFirst, 0, subMoments)
			device.queue.writeBuffer(bSecond, 0, subMoments)
			device.queue.writeBuffer(bScalars, 0, scalars)
			const batch = session.batch()
			for (const [programStatement, pass] of [
				[sNorm, requireValue(subPasses[0], 'sp0')],
				[sRed, requireValue(subPasses[1], 'sp1')],
				[stmt, requireValue(subPasses[2], 'sp2')],
			] as const) {
				batch.encode(
					programStatement.bind(buildPassBuffers(programStatement.program, pass.bindings, bufs)),
					buildPassValues(programStatement.program.uniform.struct, pass.parameters),
					pass.groups,
				)
			}
			const outBytes = batch.read(bParams, 0, subParams.byteLength)
			await batch.execute()
			subOutputs.push(new Float32Array(await outBytes))
		}
		expect(cpuSub[0]).toBeLessThan(1.0)
		expect(requireValue(subOutputs[0], 'fixedSub')[0]).toBe(cpuSub[0])
		expect(requireValue(subOutputs[1], 'brokenRetain')[0]).toBe(1.0)
	})

	it('matches KernelBackward across multi-tile collaborative attention backward at L=64 and head=64', async () => {
		const { twin } = buildCompressedBase()
		const tokens = Uint32Array.from({ length: 64 }, (_, index) => (index * 5 + 1) % 16)
		const example = { tokens, prompt: 8 }
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 32,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
				seed: 23,
			},
		}
		const parity = await compareBackwardGradients(twin, 64, plan, example, 1, 2e-2)
		expect(parity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(parity.maxDiff).toBeLessThanOrEqual(1e-4)
	})

	it('matches KernelBackward across multi-tile multi-segment attention backward at L=160, seg=80 and head=16', async () => {
		const hidden = 96
		const kvWidth = 48
		const ffn = 128
		const layers = 2
		const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
			['model.embed_tokens.weight', [264, hidden]],
			...Array.from(
				{ length: layers },
				(_, layer): ReadonlyArray<readonly [string, readonly number[]]> => [
					[`model.layers.${layer}.input_layernorm.weight`, [hidden]],
					[`model.layers.${layer}.self_attn.q_proj.weight`, [hidden, hidden]],
					[`model.layers.${layer}.self_attn.k_proj.weight`, [kvWidth, hidden]],
					[`model.layers.${layer}.self_attn.v_proj.weight`, [kvWidth, hidden]],
					[`model.layers.${layer}.self_attn.o_proj.weight`, [hidden, hidden]],
					[`model.layers.${layer}.post_attention_layernorm.weight`, [hidden]],
					[`model.layers.${layer}.mlp.gate_proj.weight`, [ffn, hidden]],
					[`model.layers.${layer}.mlp.up_proj.weight`, [ffn, hidden]],
					[`model.layers.${layer}.mlp.down_proj.weight`, [hidden, ffn]],
				],
			).flat(),
			['model.norm.weight', [hidden]],
		]
		const base = importBase(
			buildFixtureSafetensors(
				specs.map(([name, shape], index) => {
					const count = shape.reduce((acc, dim) => acc * dim, 1)
					const vals = Float32Array.from(buildFixtureValues(index, count), (value) =>
						name.endsWith('norm.weight') ? 1 + value / 120 : value / 128,
					)
					return {
						name,
						dtype: 'F32' as const,
						shape,
						bytes: new Uint8Array(vals.buffer),
					}
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: hidden,
				intermediate_size: ffn,
				num_attention_heads: 6,
				num_key_value_heads: 3,
				num_hidden_layers: layers,
			}),
		)
		const tokens = Uint32Array.from({ length: 160 }, (_, index) => (index * 7 + 3) % 16)
		const example = { tokens, prompt: 8 }
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 80,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
				seed: 29,
			},
		}
		const parity = await compareBackwardGradients(base, 160, plan, example, 1, 2e-2)
		expect(parity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(parity.maxDiff).toBeLessThanOrEqual(1e-4)
	})

	it('matches KernelBackward across multi-tile query and KV splits on head=64 (L=96, seg=80) and partial-chunk widths (head=12, head=20)', async () => {
		const { twin } = buildCompressedBase()
		const head64Parity = await compareBackwardGradients(
			twin,
			96,
			{
				mode: 'adapter',
				segment: 80,
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
					seed: 31,
				},
			},
			{ tokens: Uint32Array.from({ length: 96 }, (_, index) => (index * 5 + 3) % 16), prompt: 8 },
			1,
			2e-2,
		)
		expect(head64Parity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(head64Parity.maxDiff).toBeLessThanOrEqual(1e-4)

		for (const geometry of [
			{ hidden: 48, heads: 4, groups: 2, ffn: 64, length: 72, seed: 37, mult: 11, add: 1 },
			{ hidden: 80, heads: 4, groups: 2, ffn: 96, length: 72, seed: 41, mult: 13, add: 5 },
		]) {
			const kvWidth = (geometry.hidden / geometry.heads) * geometry.groups
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, geometry.hidden]],
				['model.layers.0.input_layernorm.weight', [geometry.hidden]],
				['model.layers.0.self_attn.q_proj.weight', [geometry.hidden, geometry.hidden]],
				['model.layers.0.self_attn.k_proj.weight', [kvWidth, geometry.hidden]],
				['model.layers.0.self_attn.v_proj.weight', [kvWidth, geometry.hidden]],
				['model.layers.0.self_attn.o_proj.weight', [geometry.hidden, geometry.hidden]],
				['model.layers.0.post_attention_layernorm.weight', [geometry.hidden]],
				['model.layers.0.mlp.gate_proj.weight', [geometry.ffn, geometry.hidden]],
				['model.layers.0.mlp.up_proj.weight', [geometry.ffn, geometry.hidden]],
				['model.layers.0.mlp.down_proj.weight', [geometry.hidden, geometry.ffn]],
				['model.norm.weight', [geometry.hidden]],
			]
			const base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const count = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, count), (value) =>
							name.endsWith('norm.weight') ? 1 + value / 120 : value / 128,
						)
						return {
							name,
							dtype: 'F32' as const,
							shape,
							bytes: new Uint8Array(vals.buffer),
						}
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: geometry.hidden,
					intermediate_size: geometry.ffn,
					num_attention_heads: geometry.heads,
					num_key_value_heads: geometry.groups,
					num_hidden_layers: 1,
				}),
			)
			const parity = await compareBackwardGradients(
				base,
				geometry.length,
				{
					mode: 'adapter',
					segment: geometry.length,
					adapter: {
						rank: 2,
						alpha: 4,
						targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
						seed: geometry.seed,
					},
				},
				{
					tokens: Uint32Array.from(
						{ length: geometry.length },
						(_, index) => (index * geometry.mult + geometry.add) % 16,
					),
					prompt: 8,
				},
				1,
				2e-2,
			)
			expect(parity.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(parity.maxDiff).toBeLessThanOrEqual(1e-4)
		}
	})

	it('coalesces compute passes and reuses cached bind groups with zero steady-state allocations on repeated steps', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const backward = new GraphicsBackward(device, {
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(async () => {
			await backward.destroy()
			device.destroy()
		})
		await backward.configure({
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'attn_v', 'ffn_down'], seed: 17 },
		})
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }

		const counts = { bindGroups: 0, passes: 0, dispatches: 0 }
		const origBindGroup = device.createBindGroup.bind(device)
		Object.defineProperty(device, 'createBindGroup', {
			configurable: true,
			value: (desc: GPUBindGroupDescriptor) => {
				counts.bindGroups += 1
				return origBindGroup(desc)
			},
		})
		const origCreate = device.createCommandEncoder.bind(device)
		Object.defineProperty(device, 'createCommandEncoder', {
			configurable: true,
			value: (desc?: GPUCommandEncoderDescriptor) => {
				const enc = origCreate(desc)
				const origBegin = enc.beginComputePass.bind(enc)
				Object.defineProperty(enc, 'beginComputePass', {
					configurable: true,
					value: (passDesc?: GPUComputePassDescriptor) => {
						counts.passes += 1
						const pass = origBegin(passDesc)
						const origDispatch = pass.dispatchWorkgroups.bind(pass)
						Object.defineProperty(pass, 'dispatchWorkgroups', {
							configurable: true,
							value: (x: number, y?: number, z?: number) => {
								counts.dispatches += 1
								origDispatch(x, y, z)
							},
						})
						return pass
					},
				})
				return enc
			},
		})

		await backward.zero()
		const first = await backward.accumulate(example)
		const step1BindGroups = counts.bindGroups
		const step1Passes = counts.passes
		const step1Dispatches = counts.dispatches

		counts.bindGroups = 0
		counts.passes = 0
		counts.dispatches = 0
		await backward.zero()
		const second = await backward.accumulate(example)

		expect(step1BindGroups).toBeGreaterThan(0)
		expect(step1Dispatches).toBeGreaterThan(step1Passes * 3)
		expect(counts.bindGroups).toBe(0)
		expect(counts.passes).toBe(step1Passes)
		expect(counts.dispatches).toBe(step1Dispatches)
		expect(Math.abs(second.loss - first.loss)).toBeLessThanOrEqual(1e-6)
	})

	it('matches lossStrip through shifted f32 lossCache across multiple strips including vocabulary above 16_384', async () => {
		const { device } = await openPassDevice()
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		const [sStripStats, sStripFin, sStripGrad, sCacheStats, sCacheGrad] = await Promise.all([
			session.prepare(BACKWARD_PROGRAMS.lossStrip.stats),
			session.prepare(BACKWARD_PROGRAMS.lossStrip.finalize),
			session.prepare(BACKWARD_PROGRAMS.lossStrip.grad),
			session.prepare(BACKWARD_PROGRAMS.lossCache.stats),
			session.prepare(BACKWARD_PROGRAMS.lossCache.grad),
		])
		const cases = [
			{ rows: 4, stripWidth: 32, vocab: 64, targets: Uint32Array.of(5, 37, 19, 61) },
			{ rows: 2, stripWidth: 16_384, vocab: 16_417, targets: Uint32Array.of(5, 16_400) },
		] as const
		const buffers: GPUBuffer[] = []
		onTestFinished(async () => {
			await session.destroy()
			for (const buffer of buffers) buffer.destroy()
			device.destroy()
		})
		for (const { rows, stripWidth, vocab, targets } of cases) {
			const numStrips = Math.ceil(vocab / stripWidth)
			const gradScale = 1 / rows
			const allLogits = Float32Array.from(
				{ length: rows * vocab },
				(_, idx) => (((idx * 37 + 11) % 101) / 100) * 26 - 8,
			)
			const stateFloats = rows * stripWidth
			const accumFloats = 260 + rows * (4 + numStrips)
			const stripBuf = createPassBuffer(device, stateFloats * 4)
			const cacheStateBuf = createPassBuffer(device, stateFloats * 4)
			const tokenBuf = createPassBuffer(device, targets.byteLength)
			const stripAccumBuf = createPassBuffer(device, accumFloats * 4)
			const cacheAccumBuf = createPassBuffer(device, accumFloats * 4)
			const cacheBuf = createPassBuffer(device, rows * vocab * 4)
			buffers.push(stripBuf, cacheStateBuf, tokenBuf, stripAccumBuf, cacheAccumBuf, cacheBuf)
			device.queue.writeBuffer(tokenBuf, 0, targets)

			const stripGrads: Float32Array[] = []
			const cacheGrads: Float32Array[] = []
			const statsOffset = 260
			const logprobsOffset = 260 + rows * 3
			const peaksOffset = 260 + rows * 4

			// Pass 1: run all strips on lossStrip and lossCache
			for (let s = 0; s < numStrips; s += 1) {
				const v0 = s * stripWidth
				const vRows = Math.min(stripWidth, vocab - v0)
				const stripData = new Float32Array(stateFloats)
				for (let r = 0; r < rows; r += 1) {
					stripData.set(allLogits.subarray(r * vocab + v0, r * vocab + v0 + vRows), r * vRows)
				}
				device.queue.writeBuffer(stripBuf, 0, stripData)
				device.queue.writeBuffer(cacheStateBuf, 0, stripData)
				const stripBindings = [
					{ buffer: 0, offset: 0, size: stripBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: stripAccumBuf.size },
				] as const
				const stripParams = [
					0,
					0,
					statsOffset,
					logprobsOffset,
					0,
					rows,
					vRows,
					v0,
					s === 0 ? 1 : 0,
					readFloatBits(gradScale),
					0,
					0,
					0,
				]
				const cacheBindings = [
					{ buffer: 0, offset: 0, size: cacheStateBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: cacheAccumBuf.size },
					{ buffer: 3, offset: 0, size: cacheBuf.size },
				] as const
				const cacheParams = [...stripParams.slice(0, 10), vocab, peaksOffset, numStrips, s, 0, 0, 0]
				const batch = session.batch()
				batch.encode(
					sStripStats.bind(
						buildPassBuffers(sStripStats.program, stripBindings, [
							stripBuf,
							tokenBuf,
							stripAccumBuf,
						]),
					),
					buildPassValues(sStripStats.program.uniform.struct, stripParams),
					[rows, 1, 1],
				)
				batch.encode(
					sCacheStats.bind(
						buildPassBuffers(sCacheStats.program, cacheBindings, [
							cacheStateBuf,
							tokenBuf,
							cacheAccumBuf,
							cacheBuf,
						]),
					),
					buildPassValues(sCacheStats.program.uniform.struct, cacheParams),
					[rows, 1, 1],
				)
				await batch.execute()
			}

			// Pass 2: finalize + compute dZ on all strips (lossCache skips reloading logits!)
			for (let s = 0; s < numStrips; s += 1) {
				const v0 = s * stripWidth
				const vRows = Math.min(stripWidth, vocab - v0)
				const stripData = new Float32Array(stateFloats)
				for (let r = 0; r < rows; r += 1) {
					stripData.set(allLogits.subarray(r * vocab + v0, r * vocab + v0 + vRows), r * vRows)
				}
				device.queue.writeBuffer(stripBuf, 0, stripData)
				// Overwrite cacheStateBuf with NaN-safe sentinel to prove grad reads cacheBuf, not state!
				device.queue.writeBuffer(
					cacheStateBuf,
					0,
					Float32Array.from({ length: stateFloats }, () => -999),
				)
				const stripBindings = [
					{ buffer: 0, offset: 0, size: stripBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: stripAccumBuf.size },
				] as const
				const cacheBindings = [
					{ buffer: 0, offset: 0, size: cacheStateBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: cacheAccumBuf.size },
					{ buffer: 3, offset: 0, size: cacheBuf.size },
				] as const
				const finParams = [
					0,
					0,
					statsOffset,
					logprobsOffset,
					0,
					rows,
					vRows,
					0,
					0,
					readFloatBits(gradScale),
					0,
					0,
					0,
				]
				const stripGradParams = [
					0,
					0,
					statsOffset,
					logprobsOffset,
					0,
					rows,
					vRows,
					v0,
					0,
					readFloatBits(gradScale),
					0,
					0,
					0,
				]
				const cacheGradParams = [
					...stripGradParams.slice(0, 10),
					vocab,
					peaksOffset,
					numStrips,
					s,
					0,
					0,
					0,
				]
				const batch = session.batch()
				batch.encode(
					sStripFin.bind(
						buildPassBuffers(sStripFin.program, stripBindings, [stripBuf, tokenBuf, stripAccumBuf]),
					),
					buildPassValues(sStripFin.program.uniform.struct, finParams),
					[1, 1, 1],
				)
				batch.encode(
					sStripFin.bind(
						buildPassBuffers(sStripFin.program, stripBindings, [
							cacheStateBuf,
							tokenBuf,
							cacheAccumBuf,
						]),
					),
					buildPassValues(sStripFin.program.uniform.struct, finParams),
					[1, 1, 1],
				)
				batch.encode(
					sStripGrad.bind(
						buildPassBuffers(sStripGrad.program, stripBindings, [
							stripBuf,
							tokenBuf,
							stripAccumBuf,
						]),
					),
					buildPassValues(sStripGrad.program.uniform.struct, stripGradParams),
					[Math.ceil((rows * vRows) / 64), 1, 1],
				)
				batch.encode(
					sCacheGrad.bind(
						buildPassBuffers(sCacheGrad.program, cacheBindings, [
							cacheStateBuf,
							tokenBuf,
							cacheAccumBuf,
							cacheBuf,
						]),
					),
					buildPassValues(sCacheGrad.program.uniform.struct, cacheGradParams),
					[Math.ceil((rows * vRows) / 64), 1, 1],
				)
				const stripBytes = batch.read(stripBuf, 0, rows * vRows * 4)
				const cacheBytes = batch.read(cacheStateBuf, 0, rows * vRows * 4)
				await batch.execute()
				stripGrads.push(new Float32Array(await stripBytes))
				cacheGrads.push(new Float32Array(await cacheBytes))
			}

			for (let s = 0; s < numStrips; s += 1) {
				const cmp = compareVectors(
					requireValue(cacheGrads[s], 'cached grad strip'),
					requireValue(stripGrads[s], 'exact grad strip'),
				)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.999999)
				expect(cmp.maxDiff).toBeLessThanOrEqual(1e-6)
			}
		}
	})

	it('runs shader-f16 tiled backward GEMMs with tight parity against f32 fallback', async () => {
		const { compressed } = buildCompressedBase()
		const tokens = Uint32Array.from({ length: 64 }, (_, index) => (index * 5 + 1) % 16)
		const example = { tokens, prompt: 8 }
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 64,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'], seed: 31 },
		}
		const optsA = await createBackboneOptions(compressed, 64)
		await optsA.executor.destroy()
		const optsB = await createBackboneOptions(compressed, 64)
		await optsB.executor.destroy()
		const [f16Device] = await resolveGraphicsDevice(
			{ features: { f16: true } },
			'The shader-f16 parity check',
		)
		expect(f16Device.features.has('shader-f16')).toBe(true)
		expect(readShaderFeatures(f16Device, false, { f16: true }).f16).toBe(true)
		const f32Back = await createGraphicsBackward({
			context: { ...optsA.context, strict: false },
			weights: optsA.weights,
			features: { f16: false },
		})
		const f16Back = await createGraphicsBackward({
			context: { ...optsB.context, strict: false },
			weights: optsB.weights,
			device: f16Device,
			features: { f16: true },
		})
		onTestFinished(async () => {
			await f32Back.destroy()
			await f16Back.destroy()
			f16Device.destroy()
		})
		await f32Back.configure(plan)
		await f16Back.configure(plan)
		await f32Back.zero()
		await f16Back.zero()
		const r32 = await f32Back.accumulate(example)
		const r16 = await f16Back.accumulate(example)
		expect(Math.abs(r16.loss - r32.loss)).toBeLessThanOrEqual(5e-4)
		const update: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await f32Back.step(update)
		await f16Back.step(update)
		const snap32 = await f32Back.snapshot()
		const snap16 = await f16Back.snapshot()
		for (let i = 0; i < snap32.length; i += 1) {
			const cmp = compareVectors(
				requireValue(snap16[i], 'f16 tensor').values,
				requireValue(snap32[i], 'f32 tensor').values,
			)
			expect(cmp.cosine).toBeGreaterThanOrEqual(0.9999)
		}
	})

	it('matches KernelBackward gradients on a granitemoe base for stacked expert, router, and attention LoRA pairs across segments', async () => {
		const parity = await compareBackwardGradients(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
			{
				mode: 'adapter',
				segment: 3,
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['attn_q', 'ffn_gate_inp', 'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'],
					seed: 11,
				},
			},
			{ tokens: Uint32Array.of(3, 9, 5, 2, 7, 1, 4, 8), prompt: 2 },
			1,
			5e-2,
		)
		expect(parity.cosine).toBeGreaterThanOrEqual(0.9999)
		expect(parity.maxDiff).toBeLessThanOrEqual(1e-3)
	})

	it('matches KernelBackward gradients on a granitemoe base for stacked expert, router, norm, embedding, and readout sections', async () => {
		const parity = await compareBackwardGradients(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
			{
				mode: 'section',
				segment: 3,
				section: {
					layers: [0, 1],
					targets: [
						'ffn_gate_exps',
						'ffn_up_exps',
						'ffn_down_exps',
						'ffn_gate_inp',
						'ffn_norm',
						'attn_output',
						'token_embd',
						'output_norm',
					],
				},
			},
			{ tokens: Uint32Array.of(3, 9, 5, 2, 7, 1, 4, 8), prompt: 2 },
			0,
		)
		expect(parity.cosine).toBeGreaterThanOrEqual(0.9999)
		expect(parity.maxDiff).toBeLessThanOrEqual(1e-3)
	})

	it('trains a granitemoe adapter for 6 steps within 1e-3 of the KernelBackward losses and lowers its loss', async () => {
		const parity = await runBackwardParity(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
			{
				mode: 'adapter',
				segment: 3,
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['ffn_gate_exps', 'ffn_down_exps', 'ffn_gate_inp'],
					seed: 5,
				},
			},
			{ tokens: Uint32Array.of(3, 9, 5, 2, 7, 1), prompt: 2 },
			6,
			2e-2,
		)
		expect(parity.maxLossDiff).toBeLessThanOrEqual(1e-3)
		expect(parity.minCosine).toBeGreaterThanOrEqual(0.999)
		expect(parity.gpuLosses[5] ?? 99).toBeLessThan(parity.gpuLosses[0] ?? 0)
	})

	it('snapshots and exports stacked LoRA pairs and sections in their [experts, rows, columns] shapes', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await options.executor.destroy()
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'adapter',
			adapter: { rank: 2, alpha: 4, layers: [0], targets: ['ffn_gate_exps'], seed: 3 },
		})
		const adapterStates = await backward.snapshot()
		expect(adapterStates.map((state) => [state.name, state.shape])).toStrictEqual([
			['blk.0.ffn_gate_exps.weight.lora_a', [4, 2, 32]],
			['blk.0.ffn_gate_exps.weight.lora_b', [4, 16, 2]],
		])
		const exported = await backward.export()
		expect('pairs' in exported ? exported.pairs.map((pair) => pair.experts) : []).toStrictEqual([4])
		await backward.configure({
			mode: 'section',
			section: { layers: [1], targets: ['ffn_down_exps'] },
		})
		const sectionStates = await backward.snapshot()
		expect(sectionStates.map((state) => [state.name, state.shape])).toStrictEqual([
			['blk.1.ffn_down_exps.weight', [4, 32, 16]],
		])
		expect(sectionStates[0]?.values).toHaveLength(4 * 32 * 16)
	})

	it('rejects an accumulate whose router reads a non-finite logit with ARGUMENT', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await options.executor.destroy()
		const router = requireValue(options.weights.blocks[1]?.experts, 'the expert block').router
		new Float32Array(
			options.context.memory.buffer,
			router.offset,
			options.context.architecture.dimension,
		).fill(Number.NaN)
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'adapter',
			adapter: { rank: 2, alpha: 4, targets: ['attn_q'], seed: 3 },
		})
		await backward.zero()
		await expect(
			backward.accumulate({ tokens: Uint32Array.of(3, 9, 5), prompt: 1 }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses head widths past BACKWARD_LIMITS.headLimit with UNSUPPORTED', async () => {
		const denseOptions = await createBackboneOptions(buildTinyBase(), 16)
		await denseOptions.executor.destroy()
		const wideHeadContext = {
			...denseOptions.context,
			architecture: {
				...denseOptions.context.architecture,
				head: BACKWARD_LIMITS.headLimit + 64,
			},
		}
		await expect(
			createGraphicsBackward({ context: wideHeadContext, weights: denseOptions.weights }),
		).rejects.toMatchObject({ code: 'UNSUPPORTED' })
	})

	it('keeps a borrowed GPUDevice usable after destroy and destroys an owned GPUDevice', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const { device: borrowed } = await openPassDevice()
		onTestFinished(() => borrowed.destroy())
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
			device: borrowed,
		})
		await backward.configure({
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q'], seed: 5 },
		})
		await backward.zero()
		const reading = await backward.accumulate({
			tokens: Uint32Array.of(3, 0, 5, 2),
			prompt: 2,
		})
		expect(Number.isFinite(reading.loss)).toBe(true)

		await backward.destroy()

		// Prove the borrowed device still allocates, encodes, and submits cleanly with zero GPU errors.
		borrowed.pushErrorScope('out-of-memory')
		borrowed.pushErrorScope('validation')
		const probe = createPassBuffer(borrowed, 64)
		const encoder = borrowed.createCommandEncoder()
		encoder.clearBuffer(probe, 0, 64)
		borrowed.queue.submit([encoder.finish()])
		await borrowed.queue.onSubmittedWorkDone()
		expect(await borrowed.popErrorScope()).toBeNull()
		expect(await borrowed.popErrorScope()).toBeNull()
		probe.destroy()

		// Prove an owned device transitions to lost with reason 'destroyed' on destroy().
		const { device: ownedDevice } = await openPassDevice()
		const ownedLoss = ownedDevice.lost
		const ownedBackward = new GraphicsBackward(ownedDevice, {
			context: options.context,
			weights: options.weights,
			owned: true,
		})
		await ownedBackward.destroy()
		expect((await ownedLoss).reason).toBe('destroyed')
	})

	it('falls back to per-buffer reads in snapshot when three parameter buffers exceed maxBufferSize', async () => {
		const plan: TrainPlan = {
			mode: 'section',
			segment: 4,
			section: {
				layers: [0, 1, 2],
				blocks: 3,
				interval: 3,
				norms: true,
				format: 'F32',
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
			},
		}
		const example = { tokens: Uint32Array.of(3, 0, 5, 2), prompt: 2 }
		const update: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 1e-2,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		const refOpts = await createBackboneOptions(buildTinyBase(), 16)
		await refOpts.executor.destroy()
		const reference = await createGraphicsBackward({
			context: refOpts.context,
			weights: refOpts.weights,
		})
		onTestFinished(() => reference.destroy())
		await reference.configure(plan)
		await reference.zero()
		await reference.accumulate(example)
		await reference.step(update)
		const refSnap = await reference.snapshot()
		const paramBytes = refSnap.reduce((sum, item) => sum + item.values.byteLength, 0)
		expect(paramBytes).toBeGreaterThan(0)

		const cappedOpts = await createBackboneOptions(buildTinyBase(), 16)
		await cappedOpts.executor.destroy()
		const { device: rawDevice } = await openPassDevice()
		const tightLimit = 3 * paramBytes - 1024
		expect(tightLimit).toBeGreaterThan(Math.max(paramBytes, cappedOpts.weights.length))
		expect(tightLimit).toBeLessThan(3 * paramBytes)
		const record = recordDevice(rawDevice)
		const cappedLimits = new Proxy(rawDevice.limits, {
			get(target, property) {
				if (property === 'maxBufferSize') return tightLimit
				return Reflect.get(target, property, target)
			},
		})
		const cappedDevice = new Proxy(rawDevice, {
			get(target, property) {
				if (property === 'limits') return cappedLimits
				const value: unknown = Reflect.get(target, property, target)
				return typeof value === 'function' ? value.bind(target) : value
			},
		})
		const capped = new GraphicsBackward(cappedDevice, {
			context: cappedOpts.context,
			weights: cappedOpts.weights,
		})
		onTestFinished(async () => {
			await capped.destroy()
			rawDevice.destroy()
		})
		await capped.configure(plan)
		await capped.zero()
		await capped.accumulate(example)
		await capped.step(update)
		const before = record.buffers.calls.length
		const cappedSnap = await capped.snapshot()
		const created = record.buffers.calls.slice(before).map(([buffer]) => buffer)
		const stagingSizes = created
			.filter((buffer) => (buffer.usage & WGSL_USAGE.read) !== 0)
			.map((buffer) => buffer.size)
		expect(stagingSizes).toHaveLength(3)
		expect(stagingSizes.every((size) => size >= paramBytes && size <= tightLimit)).toBe(true)
		expect(snapshotsMatchBits(cappedSnap, refSnap)).toBe(true)
	})

	it('cancels gradients across WebGPU readout and backward passes for opposite signed TokenSpan scales', async () => {
		const example = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const backward = await createGraphicsBackward({
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v', 'ffn_down'], seed: 11 },
		})
		await runBackwardSteps(backward, example, 1, 1, 5e-2)
		await backward.zero()
		await backward.accumulate({ ...example, scale: 1.5 })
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
		const positive = await backward.accumulate({ ...example, scale: 1.5 })
		const negative = await backward.accumulate({ ...example, scale: -1.5 })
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
		expect(Math.abs(negative.loss + positive.loss)).toBeLessThanOrEqual(1e-4)
		expect(norm).toBeLessThanOrEqual(1e-5)
		await expect(backward.accumulate({ ...example, scale: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('maintains multi-segment activation-cache parity across Llama and Qwen3.5 in strict and fast modes', async () => {
		const llamaExample = {
			tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 19 + 3) % 264),
			prompt: 4,
		}
		const llamaParity = await runBackwardParity(
			buildTinyBase(),
			32,
			{
				mode: 'adapter',
				segment: 4,
				adapter: {
					rank: 2,
					alpha: 4,
					targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_down'],
					seed: 31,
				},
			},
			llamaExample,
			2,
			1e-2,
		)
		expect(llamaParity.maxLossDiff).toBeLessThanOrEqual(1e-4)
		expect(llamaParity.minCosine).toBeGreaterThanOrEqual(0.99995)

		const hybridExample = {
			tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 23 + 5) % 264),
			prompt: 4,
		}
		const hybridParity = await runBackwardParity(
			buildTinyHybridBase(19, 264, [], 'Q8_0'),
			TINY_HYBRID_LIMIT,
			{
				mode: 'section',
				segment: 4,
				section: {
					layers: [0, 1, 2, 3],
					targets: [
						'attn_q',
						'attn_k',
						'attn_v',
						'attn_output',
						'attn_norm',
						'ffn_gate',
						'ffn_up',
						'ffn_down',
						'post_attention_norm',
						'output_norm',
					],
				},
			},
			hybridExample,
			2,
			1e-2,
		)
		expect(hybridParity.maxLossDiff).toBeLessThanOrEqual(5e-4)
		expect(hybridParity.minCosine).toBeGreaterThanOrEqual(0.9999)
	})

	it('matches KernelBackward on split-row normBwd.dgain (rows >= 32, strict: false) and handles lazy zero -> step', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 128)
		const gpuOpts = await createBackboneOptions(base, 128)
		await gpuOpts.executor.destroy()
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const gpu = await createGraphicsBackward({
			context: { ...gpuOpts.context, strict: false },
			weights: gpuOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 96,
			section: {
				layers: [0, 1, 2],
				norms: true,
				targets: ['attn_q', 'attn_output', 'attn_norm', 'ffn_norm', 'output_norm'],
			},
		}
		await cpu.configure(plan)
		await gpu.configure(plan)
		const before = await gpu.snapshot()
		await gpu.zero()
		const zeroNorm = await gpu.step({
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		expect(zeroNorm).toBe(0)
		const afterEmpty = await gpu.snapshot()
		expect(snapshotsMatchBits(before, afterEmpty)).toBe(true)

		const longSpan = {
			tokens: Uint32Array.from({ length: 96 }, (_, i) => (i * 37 + 7) % 264),
			prompt: 16,
		}
		await cpu.zero()
		await gpu.zero()
		const cpuRead = await cpu.accumulate(longSpan)
		const gpuRead = await gpu.accumulate(longSpan)
		expect(Math.abs(gpuRead.loss - cpuRead.loss)).toBeLessThanOrEqual(1e-4)
		const update: OptimizerStep = {
			step: 2,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await cpu.step(update)
		await gpu.step(update)
		const cpuSnap = await cpu.snapshot()
		const gpuSnap = await gpu.snapshot()
		expect(cpuSnap.length).toBe(gpuSnap.length)
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], 'cpu tensor')
			const g = requireValue(gpuSnap[i], 'gpu tensor')
			const cmp = compareVectors(c.values, g.values)
			expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
		}
	})

	it('matches KernelBackward at head=32 (count=64 GEMMs + attendBwd lanes=2) and head=64 under subgroups on and off', async () => {
		const head32Hidden = 64
		const head32KvWidth = 32
		const head32Ffn = 96
		const head32Specs: ReadonlyArray<readonly [string, readonly number[]]> = [
			['model.embed_tokens.weight', [264, head32Hidden]],
			['model.layers.0.input_layernorm.weight', [head32Hidden]],
			['model.layers.0.self_attn.q_proj.weight', [head32Hidden, head32Hidden]],
			['model.layers.0.self_attn.k_proj.weight', [head32KvWidth, head32Hidden]],
			['model.layers.0.self_attn.v_proj.weight', [head32KvWidth, head32Hidden]],
			['model.layers.0.self_attn.o_proj.weight', [head32Hidden, head32Hidden]],
			['model.layers.0.post_attention_layernorm.weight', [head32Hidden]],
			['model.layers.0.mlp.gate_proj.weight', [head32Ffn, head32Hidden]],
			['model.layers.0.mlp.up_proj.weight', [head32Ffn, head32Hidden]],
			['model.layers.0.mlp.down_proj.weight', [head32Hidden, head32Ffn]],
			['model.norm.weight', [head32Hidden]],
		]
		const head32Base = importBase(
			buildFixtureSafetensors(
				head32Specs.map(([name, shape], index) => {
					const count = shape.reduce((acc, dim) => acc * dim, 1)
					const vals = Float32Array.from(buildFixtureValues(index, count), (value) =>
						name.endsWith('norm.weight') ? 1 + value / 120 : value / 128,
					)
					return {
						name,
						dtype: 'F32' as const,
						shape,
						bytes: new Uint8Array(vals.buffer),
					}
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: head32Hidden,
				intermediate_size: head32Ffn,
				num_attention_heads: 2,
				num_key_value_heads: 1,
				num_hidden_layers: 1,
			}),
		)
		const head32Parity = await compareBackwardGradients(
			head32Base,
			64,
			{
				mode: 'section',
				segment: 64,
				section: {
					layers: [0],
					targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_down'],
				},
			},
			{ tokens: Uint32Array.from({ length: 64 }, (_, index) => (index * 11 + 3) % 16), prompt: 8 },
			1,
			1e-2,
		)
		expect(head32Parity.cosine).toBeGreaterThanOrEqual(0.99995)
		expect(head32Parity.maxDiff).toBeLessThanOrEqual(1e-4)

		const { twin } = buildCompressedBase()
		const cpuOpts = await createBackboneOptions(twin, 64)
		await cpuOpts.executor.destroy()
		const cpuOpts2 = await createBackboneOptions(twin, 64)
		const gpuOptsA = await createBackboneOptions(twin, 64)
		const gpuOptsB = await createBackboneOptions(twin, 64)
		await gpuOptsA.executor.destroy()
		await gpuOptsB.executor.destroy()
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts2))
		const gpuShared = await createGraphicsBackward({
			context: { ...gpuOptsA.context, strict: false },
			weights: gpuOptsA.weights,
			features: { subgroups: false, f16: false },
		})
		const gpuSubgroups = await createGraphicsBackward({
			context: { ...gpuOptsB.context, strict: false },
			weights: gpuOptsB.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await gpuShared.destroy()
			await gpuSubgroups.destroy()
			await cpu.destroy()
			await cpuOpts2.executor.destroy()
		})
		const head64Plan: TrainPlan = {
			mode: 'adapter',
			segment: 64,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
				seed: 43,
			},
		}
		await cpu.configure(head64Plan)
		await gpuShared.configure(head64Plan)
		await gpuSubgroups.configure(head64Plan)
		const head64Span = {
			tokens: Uint32Array.from({ length: 64 }, (_, i) => (i * 19 + 5) % 16),
			prompt: 8,
		}
		await cpu.zero()
		await gpuShared.zero()
		await gpuSubgroups.zero()
		const cpuRead = await cpu.accumulate(head64Span)
		const sharedRead = await gpuShared.accumulate(head64Span)
		const subgroupRead = await gpuSubgroups.accumulate(head64Span)
		expect(Math.abs(sharedRead.loss - cpuRead.loss)).toBeLessThanOrEqual(1e-4)
		expect(Math.abs(subgroupRead.loss - cpuRead.loss)).toBeLessThanOrEqual(1e-4)
		const update: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await cpu.step(update)
		await gpuShared.step(update)
		await gpuSubgroups.step(update)
		const cpuSnap = await cpu.snapshot()
		const sharedSnap = await gpuShared.snapshot()
		const subgroupSnap = await gpuSubgroups.snapshot()
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], 'cpu tensor')
			const s = requireValue(sharedSnap[i], 'shared tensor')
			const g = requireValue(subgroupSnap[i], 'subgroup tensor')
			expect(compareVectors(c.values, s.values).cosine).toBeGreaterThanOrEqual(0.99995)
			expect(compareVectors(c.values, g.values).cosine).toBeGreaterThanOrEqual(0.99995)
		}
	})

	it('matches KernelBackward at head=16, count=128 (outer.tile + splitK reduce + transpose.tile + attendBwd 2-half split)', async () => {
		const hidden = 128
		const kvWidth = 64
		const ffn = 128
		const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
			['model.embed_tokens.weight', [264, hidden]],
			['model.layers.0.input_layernorm.weight', [hidden]],
			['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
			['model.layers.0.self_attn.k_proj.weight', [kvWidth, hidden]],
			['model.layers.0.self_attn.v_proj.weight', [kvWidth, hidden]],
			['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
			['model.layers.0.post_attention_layernorm.weight', [hidden]],
			['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
			['model.norm.weight', [hidden]],
		]
		const base = importBase(
			buildFixtureSafetensors(
				specs.map(([name, shape], index) => {
					const size = shape.reduce((acc, dim) => acc * dim, 1)
					const vals = Float32Array.from(buildFixtureValues(index, size), (value) =>
						name.endsWith('norm.weight') ? 1 + value / 120 : value / 128,
					)
					return {
						name,
						dtype: 'F32' as const,
						shape,
						bytes: new Uint8Array(vals.buffer),
					}
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: hidden,
				intermediate_size: ffn,
				num_attention_heads: 8,
				num_key_value_heads: 4,
				num_hidden_layers: 1,
			}),
		)
		const cpuOpts = await createBackboneOptions(base, 128)
		const gpuOpts = await createBackboneOptions(base, 128)
		await gpuOpts.executor.destroy()
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const gpu = await createGraphicsBackward({
			context: { ...gpuOpts.context, strict: false },
			weights: gpuOpts.weights,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 128,
			section: {
				layers: [0],
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
			},
		}
		await cpu.configure(plan)
		await gpu.configure(plan)
		const span = {
			tokens: Uint32Array.from({ length: 128 }, (_, i) => (i * 23 + 9) % 16),
			prompt: 16,
		}
		await cpu.zero()
		await gpu.zero()
		const cpuRead = await cpu.accumulate(span)
		const gpuRead = await gpu.accumulate(span)
		expect(Math.abs(gpuRead.loss - cpuRead.loss)).toBeLessThanOrEqual(1e-4)
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		await cpu.step(probe)
		await gpu.step(probe)
		const cpuGradSnap = await cpu.snapshot()
		const gpuGradSnap = await gpu.snapshot()
		expect(cpuGradSnap.length).toBe(gpuGradSnap.length)
		for (let i = 0; i < cpuGradSnap.length; i += 1) {
			const c = requireValue(cpuGradSnap[i], 'cpu grad tensor')
			const g = requireValue(gpuGradSnap[i], 'gpu grad tensor')
			const cmp = compareVectors(c.first, g.first)
			expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
			expect(cmp.maxDiff).toBeLessThanOrEqual(1e-4)
			expect(compareVectors(c.values, g.values).cosine).toBeGreaterThanOrEqual(0.99995)
		}
	})

	it('matches KernelBackward across GraphicsBackward.batch for packed single-segment (with token_embd), packed multi-segment strided caches, heterogeneous spans, Qwen3.5 DeltaNet, and []', async () => {
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}

		// 1. Packed single-segment B=4, L=64, seg=64 with active token_embd (scatterEmb tokensOffset = 0).
		{
			const base = buildTinyBase()
			const cpuOpts = await createBackboneOptions(base, 64)
			const gpuOpts = await createBackboneOptions(base, 64)
			await gpuOpts.executor.destroy()
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: false },
				weights: gpuOpts.weights,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			})
			const plan: TrainPlan = {
				mode: 'section',
				segment: 64,
				section: {
					layers: [0, 1],
					targets: [
						'token_embd',
						'attn_q',
						'attn_k',
						'attn_v',
						'attn_output',
						'ffn_gate',
						'ffn_up',
						'ffn_down',
					],
				},
			}
			await cpu.configure(plan)
			await gpu.configure(plan)
			expect(await gpu.batch([])).toStrictEqual([])

			const spans = Array.from({ length: 4 }, (_item, b) => ({
				tokens: Uint32Array.from({ length: 64 }, (_tok, i) => (b * 5 + i * 7 + 3) % 16),
				prompt: 8,
				scale: 0.5,
			}))
			await cpu.zero()
			await gpu.zero()
			const cpuReadings = []
			for (const span of spans) cpuReadings.push(await cpu.accumulate(span))
			const gpuReadings = await gpu.batch(spans)
			expect(gpuReadings).toHaveLength(4)
			for (let b = 0; b < 4; b += 1) {
				expect(gpuReadings[b]?.count).toBe(cpuReadings[b]?.count)
				expect(
					Math.abs((gpuReadings[b]?.loss ?? 0) - (cpuReadings[b]?.loss ?? 0)),
				).toBeLessThanOrEqual(1e-4)
			}
			await cpu.step(probe)
			await gpu.step(probe)
			const cpuSnap = await cpu.snapshot()
			const gpuSnap = await gpu.snapshot()
			expect(cpuSnap.length).toBe(gpuSnap.length)
			for (let i = 0; i < cpuSnap.length; i += 1) {
				const c = requireValue(cpuSnap[i], 'cpu grad')
				const g = requireValue(gpuSnap[i], 'gpu grad')
				const cmp = compareVectors(c.first, g.first)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
				expect(cmp.maxDiff).toBeLessThanOrEqual(1e-4)
			}
		}

		// 2. Packed multi-segment B=3, L=96, seg=32 exercising strided copies + attnCache/ffnCache + non-uniform prompt/scale & mixed heterogeneous fallback.
		{
			const base = buildTinyBase()
			const cpuOpts = await createBackboneOptions(base, 96)
			const gpuOpts = await createBackboneOptions(base, 96)
			await gpuOpts.executor.destroy()
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: false },
				weights: gpuOpts.weights,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			})
			const plan: TrainPlan = {
				mode: 'adapter',
				segment: 32,
				adapter: { rank: 4, alpha: 8, seed: 13 },
			}
			await cpu.configure(plan)
			await gpu.configure(plan)

			const packedSpans = [
				{
					tokens: Uint32Array.from({ length: 96 }, (_, i) => (i * 3 + 1) % 16),
					prompt: 12,
					scale: 1,
				},
				{
					tokens: Uint32Array.from({ length: 96 }, (_, i) => (i * 5 + 2) % 16),
					prompt: 12,
					scale: 1,
				},
				{
					tokens: Uint32Array.from({ length: 96 }, (_, i) => (i * 7 + 4) % 16),
					prompt: 12,
					scale: 1,
				},
			]
			await cpu.zero()
			await gpu.zero()
			const cpuPacked = []
			for (const span of packedSpans) cpuPacked.push(await cpu.accumulate(span))
			const gpuPacked = await gpu.batch(packedSpans)
			expect(gpuPacked).toHaveLength(3)
			for (let b = 0; b < 3; b += 1) {
				expect(gpuPacked[b]?.count).toBe(cpuPacked[b]?.count)
				expect(Math.abs((gpuPacked[b]?.loss ?? 0) - (cpuPacked[b]?.loss ?? 0))).toBeLessThanOrEqual(
					1e-4,
				)
			}
			await cpu.step(probe)
			await gpu.step(probe)
			const cpuSnap2 = await cpu.snapshot()
			const gpuSnap2 = await gpu.snapshot()
			for (let i = 0; i < cpuSnap2.length; i += 1) {
				const c = requireValue(cpuSnap2[i], 'cpu multi-seg grad')
				const g = requireValue(gpuSnap2[i], 'gpu multi-seg grad')
				const cmp = compareVectors(c.first, g.first)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
				expect(cmp.maxDiff).toBeLessThanOrEqual(1e-4)
			}

			// Heterogeneous prompts/scales (same length) + heterogeneous lengths in one mixed batch.
			const mixedSpans = [
				{
					tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 11 + 1) % 16),
					prompt: 4,
					scale: 0.5,
				},
				{
					tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 13 + 3) % 16),
					prompt: 10,
					scale: 1.5,
				},
				{
					tokens: Uint32Array.from({ length: 32 }, (_, i) => (i * 17 + 5) % 16),
					prompt: 6,
					scale: 1,
				},
			]
			await cpu.zero()
			await gpu.zero()
			const cpuMixed = []
			for (const span of mixedSpans) cpuMixed.push(await cpu.accumulate(span))
			const gpuMixed = await gpu.batch(mixedSpans)
			expect(gpuMixed).toHaveLength(3)
			for (let b = 0; b < 3; b += 1) {
				expect(gpuMixed[b]?.count).toBe(cpuMixed[b]?.count)
				expect(Math.abs((gpuMixed[b]?.loss ?? 0) - (cpuMixed[b]?.loss ?? 0))).toBeLessThanOrEqual(
					1e-4,
				)
			}
			await cpu.step(probe)
			await gpu.step(probe)
			const cpuMixedSnap = await cpu.snapshot()
			const gpuMixedSnap = await gpu.snapshot()
			for (let i = 0; i < cpuMixedSnap.length; i += 1) {
				const c = requireValue(cpuMixedSnap[i], 'cpu mixed grad')
				const g = requireValue(gpuMixedSnap[i], 'gpu mixed grad')
				const cmp = compareVectors(c.first, g.first)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
				expect(cmp.maxDiff).toBeLessThanOrEqual(1e-4)
			}
		}

		// 3. Qwen3.5 hybrid DeltaNet batch (!strict DP-packed B=2 + strict:true pipelined fallback).
		{
			const base = buildTinyHybridBase()
			const cpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
			const gpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
			const strictOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
			await gpuOpts.executor.destroy()
			await strictOpts.executor.destroy()
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: false },
				weights: gpuOpts.weights,
			})
			const strictGpu = await createGraphicsBackward({
				context: { ...strictOpts.context, strict: true },
				weights: strictOpts.weights,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				await strictGpu.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			})
			const plan: TrainPlan = {
				mode: 'adapter',
				segment: 16,
				adapter: { rank: 2, alpha: 4, seed: 7 },
			}
			await cpu.configure(plan)
			await gpu.configure(plan)
			await strictGpu.configure(plan)
			const hybridSpans = [
				{
					tokens: Uint32Array.from({ length: 24 }, (_, i) => (i * 3 + 1) % 16),
					prompt: 4,
					scale: 1,
				},
				{
					tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 5 + 2) % 16),
					prompt: 3,
					scale: 0.75,
				},
			]
			const initialGpuSnap = await gpu.snapshot()
			await cpu.zero()
			await gpu.zero()
			const cpuHybrid = []
			for (const span of hybridSpans) cpuHybrid.push(await cpu.accumulate(span))
			const gpuHybrid = await gpu.batch(hybridSpans)
			expect(gpuHybrid).toHaveLength(2)
			for (let b = 0; b < 2; b += 1) {
				expect(gpuHybrid[b]?.count).toBe(cpuHybrid[b]?.count)
				expect(Math.abs((gpuHybrid[b]?.loss ?? 0) - (cpuHybrid[b]?.loss ?? 0))).toBeLessThanOrEqual(
					1e-4,
				)
			}
			await cpu.step(probe)
			await gpu.step(probe)
			const cpuHybridSnap = await cpu.snapshot()
			const gpuHybridSnap = await gpu.snapshot()
			for (let i = 0; i < cpuHybridSnap.length; i += 1) {
				const c = requireValue(cpuHybridSnap[i], 'cpu hybrid grad')
				const g = requireValue(gpuHybridSnap[i], 'gpu hybrid grad')
				const cmp = compareVectors(c.first, g.first)
				const peak = c.first.reduce((best, val) => Math.max(best, Math.abs(val)), 1)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
				expect(cmp.maxDiff / peak).toBeLessThanOrEqual(5e-3)
			}

			// !strict DP-packed gpu.batch vs sequential gpu.accumulate from identical restored initial weights.
			await gpu.restore(initialGpuSnap)
			await gpu.zero()
			const seqGpuHybrid = []
			for (const span of hybridSpans) seqGpuHybrid.push(await gpu.accumulate(span))
			for (let b = 0; b < 2; b += 1) {
				expect(gpuHybrid[b]?.count).toBe(seqGpuHybrid[b]?.count)
				expect(
					Math.abs((gpuHybrid[b]?.loss ?? 0) - (seqGpuHybrid[b]?.loss ?? 0)),
				).toBeLessThanOrEqual(1e-5)
			}
			await gpu.step(probe)
			const seqGpuHybridSnap = await gpu.snapshot()
			for (let i = 0; i < gpuHybridSnap.length; i += 1) {
				const batG = requireValue(gpuHybridSnap[i], 'gpu batch hybrid grad')
				const seqG = requireValue(seqGpuHybridSnap[i], 'gpu seq hybrid grad')
				const cmp = compareVectors(seqG.first, batG.first)
				const peak = seqG.first.reduce((best, val) => Math.max(best, Math.abs(val)), 1)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99999)
				expect(cmp.maxDiff / peak).toBeLessThanOrEqual(5e-3)
			}

			// strict:true keeps pipelined sequential execution matching strict sequential accumulate within 1e-5.
			await strictGpu.restore(initialGpuSnap)
			await strictGpu.zero()
			await strictGpu.batch(hybridSpans)
			await strictGpu.step(probe)
			const strictBatSnap = await strictGpu.snapshot()
			await strictGpu.restore(initialGpuSnap)
			await strictGpu.zero()
			for (const span of hybridSpans) await strictGpu.accumulate(span)
			await strictGpu.step(probe)
			const strictSeqSnap = await strictGpu.snapshot()
			for (let i = 0; i < strictBatSnap.length; i += 1) {
				const batS = requireValue(strictBatSnap[i], 'strict batch hybrid grad')
				const seqS = requireValue(strictSeqSnap[i], 'strict seq hybrid grad')
				const cmp = compareVectors(seqS.first, batS.first)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.999999)
				expect(cmp.maxDiff).toBeLessThanOrEqual(1e-5)
			}
		}
	})

	it('matches KernelBackward across Wave 2C kernels at B=6 L=128 (totalLen=768): wideMultiply, outer.tile128, attendBwd width=32 exp2, and striped scatterEmb', async () => {
		const hidden = 128
		const kvWidth = 64
		const ffn = 512
		const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
			['model.embed_tokens.weight', [264, hidden]],
			['model.layers.0.input_layernorm.weight', [hidden]],
			['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
			['model.layers.0.self_attn.k_proj.weight', [kvWidth, hidden]],
			['model.layers.0.self_attn.v_proj.weight', [kvWidth, hidden]],
			['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
			['model.layers.0.post_attention_layernorm.weight', [hidden]],
			['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
			['model.norm.weight', [hidden]],
		]
		const base = importBase(
			buildFixtureSafetensors(
				specs.map(([name, shape], index) => {
					const size = shape.reduce((acc, dim) => acc * dim, 1)
					const vals = Float32Array.from(buildFixtureValues(index, size), (value) =>
						name.endsWith('norm.weight') ? 1 + value / 120 : value / 128,
					)
					return {
						name,
						dtype: 'F32' as const,
						shape,
						bytes: new Uint8Array(vals.buffer),
					}
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: hidden,
				intermediate_size: ffn,
				num_attention_heads: 4,
				num_key_value_heads: 2,
				num_hidden_layers: 1,
			}),
		)
		const cpuOpts = await createBackboneOptions(base, 128)
		const gpuOpts = await createBackboneOptions(base, 128)
		await gpuOpts.executor.destroy()
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const gpu = await createGraphicsBackward({
			context: { ...gpuOpts.context, strict: false },
			weights: gpuOpts.weights,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 128,
			section: {
				layers: [0],
				targets: [
					'token_embd',
					'attn_q',
					'attn_k',
					'attn_v',
					'attn_output',
					'ffn_gate',
					'ffn_up',
					'ffn_down',
					'output',
				],
			},
		}
		await cpu.configure(plan)
		await gpu.configure(plan)
		const spans = Array.from({ length: 6 }, (_b, b) => ({
			tokens: Uint32Array.from({ length: 128 }, (_i, i) => (i * (17 + b * 4) + b * 7 + 1) % 32),
			prompt: 8,
			scale: 0.25,
		}))
		await cpu.zero()
		await gpu.zero()
		const cpuReads = []
		for (const span of spans) cpuReads.push(await cpu.accumulate(span))
		const gpuReads = await gpu.batch(spans)
		expect(gpuReads).toHaveLength(6)
		for (let b = 0; b < 6; b += 1) {
			expect(Math.abs((gpuReads[b]?.loss ?? 0) - (cpuReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-4,
			)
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
		await cpu.step(probe)
		await gpu.step(probe)
		const cpuSnap = await cpu.snapshot()
		const gpuSnap = await gpu.snapshot()
		expect(gpuSnap.length).toBe(cpuSnap.length)
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], 'cpu wave2c tensor')
			const g = requireValue(gpuSnap[i], 'gpu wave2c tensor')
			const cmp = compareVectors(c.first, g.first)
			expect(cmp.cosine).toBeGreaterThanOrEqual(0.99999)
			expect(cmp.maxDiff).toBeLessThanOrEqual(1e-4)
		}
	})

	it('matches single-bank GraphicsBackward and KernelBackward in multi-bank and rotary-spill modes across Llama F32, Q8_0, and Qwen3.5 hybrid DeltaNet', async () => {
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}
		const probeLimits = await openPassDevice()
		const limits = probeLimits.limits
		probeLimits.device.destroy()

		const { compressed: q8Llama } = buildCompressedBase()
		const bankCases: ReadonlyArray<{
			readonly label: string
			readonly base: Uint8Array<ArrayBuffer>
			readonly limit: number
			readonly plans: readonly TrainPlan[]
			readonly example: { readonly tokens: Uint32Array; readonly prompt: number }
			readonly capMode: 'multi' | 'spill'
			readonly minBanks: number
			readonly requireRotarySpill: boolean
			readonly cpuMaxDiff: number
		}> = [
			{
				label: 'llama-f32-multi-section',
				base: buildTinyBase(),
				limit: 16,
				capMode: 'multi',
				minBanks: 3,
				requireRotarySpill: false,
				// Intel Gen-9 strict vs CPU already reaches 4.86e-4 across 4-layer DeltaNet + attention.
				cpuMaxDiff: 1e-3,
				example: {
					tokens: Uint32Array.from({ length: 12 }, (_, i) => (i * 5 + 1) % 16),
					prompt: 2,
				},
				plans: [
					{
						mode: 'section',
						segment: 12,
						section: {
							layers: [0, 1],
							targets: [
								'token_embd',
								'attn_q',
								'attn_k',
								'attn_v',
								'attn_output',
								'ffn_gate',
								'ffn_up',
								'ffn_down',
								'output_norm',
								'output',
							],
						},
					},
				],
			},
			{
				label: 'llama-q8-multi-adapter',
				base: q8Llama,
				limit: 16,
				capMode: 'multi',
				minBanks: 3,
				requireRotarySpill: false,
				cpuMaxDiff: 5e-3,
				example: {
					tokens: Uint32Array.from({ length: 12 }, (_, i) => (i * 3 + 2) % 16),
					prompt: 2,
				},
				plans: [
					{
						mode: 'adapter',
						segment: 12,
						adapter: { rank: 4, alpha: 8, seed: 7 },
					},
				],
			},
			{
				label: 'llama-q8-rotary-spill-adapter',
				base: q8Llama,
				limit: 16,
				capMode: 'spill',
				minBanks: 1,
				requireRotarySpill: true,
				cpuMaxDiff: 5e-3,
				example: {
					tokens: Uint32Array.from({ length: 12 }, (_, i) => (i * 3 + 2) % 16),
					prompt: 2,
				},
				plans: [
					{
						mode: 'adapter',
						segment: 12,
						adapter: { rank: 4, alpha: 8, seed: 11 },
					},
				],
			},
			{
				label: 'qwen35-f32-multi-lisa-section',
				base: buildTinyHybridBase(13, undefined, [], 'F32'),
				limit: TINY_HYBRID_LIMIT,
				capMode: 'multi',
				minBanks: 3,
				requireRotarySpill: false,
				// Intel Gen-9 strict vs CPU already reaches 4.86e-4 across 4-layer DeltaNet + attention.
				cpuMaxDiff: 1e-3,
				example: {
					tokens: Uint32Array.from({ length: 20 }, (_, i) => (i * 7 + 3) % 264),
					prompt: 4,
				},
				plans: [
					{
						mode: 'section',
						segment: 10,
						section: {
							layers: [0, 1],
							targets: [
								'token_embd',
								'ssm_conv1d',
								'ssm_dt',
								'ssm_a',
								'ssm_norm',
								'ssm_out',
								'attn_q_norm',
								'attn_k_norm',
								'post_attention_norm',
								'output',
							],
						},
					},
					{
						mode: 'section',
						segment: 10,
						section: {
							layers: [2, 3],
							targets: [
								'token_embd',
								'ssm_conv1d',
								'ssm_dt',
								'ssm_a',
								'ssm_norm',
								'ssm_out',
								'attn_q_norm',
								'attn_k_norm',
								'post_attention_norm',
								'output',
							],
						},
					},
				],
			},
			{
				label: 'qwen35-q8-spill-adapter',
				base: buildTinyHybridBase(13, undefined, [], 'Q8_0'),
				limit: TINY_HYBRID_LIMIT,
				capMode: 'spill',
				minBanks: 1,
				requireRotarySpill: true,
				cpuMaxDiff: 5e-3,
				example: {
					tokens: Uint32Array.from({ length: 20 }, (_, i) => (i * 11 + 5) % 264),
					prompt: 4,
				},
				plans: [
					{
						mode: 'adapter',
						segment: 10,
						adapter: { rank: 2, alpha: 4, seed: 19 },
					},
				],
			},
		]

		for (const item of bankCases) {
			const cpuOpts = await createBackboneOptions(item.base, item.limit)
			const singleOpts = await createBackboneOptions(item.base, item.limit)
			await singleOpts.executor.destroy()
			const multiOpts = await createBackboneOptions(item.base, item.limit)
			await multiOpts.executor.destroy()
			const fullSpan = multiOpts.weights.length - multiOpts.weights.embedding.offset
			const chosenCap =
				item.capMode === 'spill'
					? alignOffset(fullSpan, limits.alignment)
					: alignOffset(Math.max(1024, Math.ceil(fullSpan / 4)), limits.alignment)
			const plan = planPasses({
				architecture: multiOpts.context.architecture,
				weights: multiOpts.weights,
				limit: item.limit,
				limits,
				count: 1,
				past: 0,
				depth: multiOpts.weights.blocks.length,
				cap: chosenCap,
			})
			expect(plan.banks.length, `${item.label} bank count`).toBeGreaterThanOrEqual(item.minBanks)
			expect(plan.buffers.length, `${item.label} buffer count`).toBeGreaterThanOrEqual(
				1 + plan.banks.length + (item.requireRotarySpill ? 1 : 0),
			)
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const single = await createGraphicsBackward({
				context: { ...singleOpts.context, strict: false },
				weights: singleOpts.weights,
			})
			const multi = await createGraphicsBackward({
				context: { ...multiOpts.context, strict: false },
				weights: multiOpts.weights,
				cap: chosenCap,
			})
			try {
				for (let p = 0; p < item.plans.length; p += 1) {
					const activePlan = requireValue(item.plans[p], `${item.label} plan`)
					await cpu.configure(activePlan)
					await single.configure(activePlan)
					await multi.configure(activePlan)
					await cpu.zero()
					await single.zero()
					await multi.zero()
					const cRead = await cpu.accumulate(item.example)
					const sRead = await single.accumulate(item.example)
					const mRead = await multi.accumulate(item.example)
					expect(
						Math.abs(mRead.loss - sRead.loss),
						`${item.label} single vs multi loss`,
					).toBeLessThanOrEqual(1e-5)
					expect(
						Math.abs(mRead.loss - cRead.loss),
						`${item.label} cpu vs multi loss`,
					).toBeLessThanOrEqual(1e-4)
					await cpu.step({ ...probe, step: p + 1 })
					await single.step({ ...probe, step: p + 1 })
					await multi.step({ ...probe, step: p + 1 })
					const cpuSnap = await cpu.snapshot()
					const singleSnap = await single.snapshot()
					const multiSnap = await multi.snapshot()
					expect(multiSnap.length).toBe(singleSnap.length)
					expect(multiSnap.length).toBe(cpuSnap.length)
					for (let i = 0; i < multiSnap.length; i += 1) {
						const c = requireValue(cpuSnap[i], `${item.label} cpu param`)
						const s = requireValue(singleSnap[i], `${item.label} single param`)
						const m = requireValue(multiSnap[i], `${item.label} multi param`)
						const sm = compareVectors(s.first, m.first)
						expect(sm.cosine, `${item.label} ${s.name} single/multi cos`).toBeGreaterThanOrEqual(
							0.99999,
						)
						expect(sm.maxDiff, `${item.label} ${s.name} single/multi maxDiff`).toBeLessThanOrEqual(
							1e-5,
						)
						const cm = compareVectors(c.first, m.first)
						expect(cm.cosine, `${item.label} ${c.name} cpu/multi cos`).toBeGreaterThanOrEqual(
							0.99995,
						)
						expect(cm.maxDiff, `${item.label} ${c.name} cpu/multi maxDiff`).toBeLessThanOrEqual(
							item.cpuMaxDiff,
						)
					}
				}
			} finally {
				await multi.destroy()
				await single.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			}
		}
	})

	it('matches KernelBackward in packed batch() on multi-segment Qwen3.5 hybrid DeltaNet across LoRA adapter and section modes', async () => {
		const probe: OptimizerStep = {
			step: 1,
			rate: 1e-7,
			decay: 0,
			first: 0,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0,
		}

		// 1. Qwen3.5 Q8_0 LoRA adapter mode: B=4, L=48, seg=16 (3 segments) with mixed prompt and scale
		{
			const base = buildTinyHybridBase(13, undefined, [], 'Q8_0')
			const cpuOpts = await createBackboneOptions(base, 48)
			const gpuOpts = await createBackboneOptions(base, 48)
			await gpuOpts.executor.destroy()
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: false },
				weights: gpuOpts.weights,
			})
			try {
				const plan: TrainPlan = {
					mode: 'adapter',
					segment: 16,
					adapter: { rank: 2, alpha: 4, seed: 17 },
				}
				await cpu.configure(plan)
				await gpu.configure(plan)
				const spans = [
					{
						tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 3 + 1) % 264),
						prompt: 4,
						scale: 1,
					},
					{
						tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 5 + 2) % 264),
						prompt: 8,
						scale: 0.5,
					},
					{
						tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 7 + 3) % 264),
						prompt: 6,
						scale: 0.75,
					},
					{
						tokens: Uint32Array.from({ length: 48 }, (_, i) => (i * 11 + 5) % 264),
						prompt: 10,
						scale: 0.25,
					},
				]
				const initial = await gpu.snapshot()
				await cpu.zero()
				await gpu.zero()
				const cpuReads = []
				for (const span of spans) cpuReads.push(await cpu.accumulate(span))
				const gpuReads = await gpu.batch(spans)
				expect(gpuReads).toHaveLength(4)
				for (let b = 0; b < 4; b += 1) {
					expect(gpuReads[b]?.count).toBe(cpuReads[b]?.count)
					expect(Math.abs((gpuReads[b]?.loss ?? 0) - (cpuReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
						1e-4,
					)
				}
				await cpu.step(probe)
				await gpu.step(probe)
				const cpuSnap = await cpu.snapshot()
				const gpuSnap = await gpu.snapshot()
				expect(gpuSnap.length).toBe(cpuSnap.length)

				// Match sequential gpu.accumulate from identical restored initial weights first
				await gpu.restore(initial)
				await gpu.zero()
				const seqReads = []
				for (const span of spans) seqReads.push(await gpu.accumulate(span))
				for (let b = 0; b < 4; b += 1) {
					expect(Math.abs((gpuReads[b]?.loss ?? 0) - (seqReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
						1e-5,
					)
				}
				await gpu.step(probe)
				const seqSnap = await gpu.snapshot()
				for (let i = 0; i < gpuSnap.length; i += 1) {
					const bat = requireValue(gpuSnap[i], 'gpu batch delta adapter grad')
					const seq = requireValue(seqSnap[i], 'gpu seq delta adapter grad')
					const cmp = compareVectors(seq.first, bat.first)
					expect(cmp.cosine, `${bat.name} non-strict seq vs bat cos`).toBeGreaterThanOrEqual(
						0.99999,
					)
				}

				for (let i = 0; i < cpuSnap.length; i += 1) {
					const c = requireValue(cpuSnap[i], 'cpu packed delta adapter grad')
					const g = requireValue(gpuSnap[i], 'gpu packed delta adapter grad')
					const cmp = compareVectors(c.first, g.first)
					expect(cmp.cosine, `${c.name} cpu vs gpu cos`).toBeGreaterThanOrEqual(0.99995)
				}

				// Strict F32 parity: packed batch() matches sequential accumulate() within 1e-5 relative diff
				const strictOpts = await createBackboneOptions(base, 48)
				await strictOpts.executor.destroy()
				const strictGpu = await createGraphicsBackward({
					context: { ...strictOpts.context, strict: true },
					weights: strictOpts.weights,
				})
				try {
					await strictGpu.configure(plan)
					await strictGpu.restore(initial)
					await strictGpu.zero()
					const strictBatReads = await strictGpu.batch(spans)
					await strictGpu.step(probe)
					const strictBatSnap = await strictGpu.snapshot()
					await strictGpu.restore(initial)
					await strictGpu.zero()
					const strictSeqReads = []
					for (const span of spans) strictSeqReads.push(await strictGpu.accumulate(span))
					for (let b = 0; b < 4; b += 1) {
						expect(
							Math.abs((strictBatReads[b]?.loss ?? 0) - (strictSeqReads[b]?.loss ?? 0)),
						).toBeLessThanOrEqual(1e-5)
					}
					await strictGpu.step(probe)
					const strictSeqSnap = await strictGpu.snapshot()
					expect(strictBatSnap.length).toBe(strictSeqSnap.length)
					for (let i = 0; i < strictBatSnap.length; i += 1) {
						const bat = requireValue(strictBatSnap[i], 'strict batch delta adapter grad')
						const seq = requireValue(strictSeqSnap[i], 'strict seq delta adapter grad')
						const cmp = compareVectors(seq.first, bat.first)
						expect(cmp.cosine, `${bat.name} strict seq vs bat cos`).toBeGreaterThanOrEqual(0.999999)
						let relMax = 0
						for (let j = 0; j < seq.first.length; j += 1) {
							const sv = seq.first[j] ?? 0
							const bv = bat.first[j] ?? 0
							const rd = Math.abs(sv - bv) / Math.max(1, Math.abs(sv), Math.abs(bv))
							relMax = Math.max(relMax, rd)
						}
						expect(relMax, `${bat.name} strict seq vs bat relDiff`).toBeLessThanOrEqual(5e-5)
					}
				} finally {
					await strictGpu.destroy()
				}
			} finally {
				await gpu.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			}
		}

		// 2. Qwen3.5 F32 full-rank section mode: B=4, L=144, seg=72 (2 segments x 2 Compact WY chunks)
		{
			const base = buildTinyHybridBase(13, undefined, [], 'F32')
			const limit = 144
			const cpuOpts = await createBackboneOptions(base, limit)
			const gpuOpts = await createBackboneOptions(base, limit)
			await gpuOpts.executor.destroy()
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: false },
				weights: gpuOpts.weights,
			})
			try {
				const plan: TrainPlan = {
					mode: 'section',
					segment: 72,
					section: {
						layers: [0, 1, 2, 3],
						targets: [
							'token_embd',
							'ssm_conv1d',
							'ssm_dt',
							'ssm_a',
							'ssm_norm',
							'ssm_out',
							'attn_q_norm',
							'attn_k_norm',
							'post_attention_norm',
							'output',
						],
					},
				}
				await cpu.configure(plan)
				await gpu.configure(plan)
				const spans = [
					{
						tokens: Uint32Array.from({ length: limit }, (_, i) => (i * 3 + 1) % 264),
						prompt: 4,
						scale: 1,
					},
					{
						tokens: Uint32Array.from({ length: limit }, (_, i) => (i * 5 + 2) % 264),
						prompt: 8,
						scale: 0.5,
					},
					{
						tokens: Uint32Array.from({ length: limit }, (_, i) => (i * 7 + 3) % 264),
						prompt: 6,
						scale: 0.75,
					},
					{
						tokens: Uint32Array.from({ length: limit }, (_, i) => (i * 11 + 5) % 264),
						prompt: 12,
						scale: 0.25,
					},
				]
				const initial = await gpu.snapshot()
				await cpu.zero()
				await gpu.zero()
				const cpuReads = []
				for (const span of spans) cpuReads.push(await cpu.accumulate(span))
				const gpuReads = await gpu.batch(spans)
				expect(gpuReads).toHaveLength(4)
				for (let b = 0; b < 4; b += 1) {
					expect(gpuReads[b]?.count).toBe(cpuReads[b]?.count)
					expect(Math.abs((gpuReads[b]?.loss ?? 0) - (cpuReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
						1e-4,
					)
				}
				await cpu.step(probe)
				await gpu.step(probe)
				const cpuSnap = await cpu.snapshot()
				const gpuSnap = await gpu.snapshot()
				expect(gpuSnap.length).toBe(cpuSnap.length)
				for (let i = 0; i < cpuSnap.length; i += 1) {
					const c = requireValue(cpuSnap[i], 'cpu packed delta section grad')
					const g = requireValue(gpuSnap[i], 'gpu packed delta section grad')
					const cmp = compareVectors(c.first, g.first)
					expect(cmp.cosine, `${c.name} cpu vs gpu section cos`).toBeGreaterThanOrEqual(0.99995)
					let relMax = 0
					for (let j = 0; j < c.first.length; j += 1) {
						const cv = c.first[j] ?? 0
						const gv = g.first[j] ?? 0
						const rd = Math.abs(cv - gv) / Math.max(1, Math.abs(cv), Math.abs(gv))
						relMax = Math.max(relMax, rd)
					}
					expect(relMax, `${c.name} cpu vs gpu section relDiff`).toBeLessThanOrEqual(5e-4)
				}

				// Match sequential gpu.accumulate from identical restored initial weights
				await gpu.restore(initial)
				await gpu.zero()
				const seqReads = []
				for (const span of spans) seqReads.push(await gpu.accumulate(span))
				for (let b = 0; b < 4; b += 1) {
					expect(Math.abs((gpuReads[b]?.loss ?? 0) - (seqReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
						1e-5,
					)
				}
				await gpu.step(probe)
				const seqSnap = await gpu.snapshot()
				for (let i = 0; i < gpuSnap.length; i += 1) {
					const bat = requireValue(gpuSnap[i], 'gpu batch delta section grad')
					const seq = requireValue(seqSnap[i], 'gpu seq delta section grad')
					const cmp = compareVectors(seq.first, bat.first)
					expect(
						cmp.cosine,
						`${bat.name} seq vs bat cos=${cmp.cosine} maxDiff=${cmp.maxDiff}`,
					).toBeGreaterThanOrEqual(0.99999)
					let relMax = 0
					for (let j = 0; j < seq.first.length; j += 1) {
						const sv = seq.first[j] ?? 0
						const bv = bat.first[j] ?? 0
						const rd = Math.abs(sv - bv) / Math.max(1, Math.abs(sv), Math.abs(bv))
						relMax = Math.max(relMax, rd)
					}
					expect(relMax, `${bat.name} seq vs bat relDiff=${relMax}`).toBeLessThanOrEqual(1e-5)
				}
			} finally {
				await gpu.destroy()
				await cpu.destroy()
				await cpuOpts.executor.destroy()
			}
		}
	})

	it('matches KernelBackward across limit=1024 segment=1024 including token_embd.weight without scratch overflow', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 1024)
		const gpuOpts = await createBackboneOptions(base, 1024)
		await gpuOpts.executor.destroy()
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const gpu = await createGraphicsBackward({
			context: { ...gpuOpts.context, strict: true },
			weights: gpuOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 1024,
			section: {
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
			},
		}
		await cpu.configure(plan)
		await gpu.configure(plan)
		const longSpan = {
			tokens: Uint32Array.from({ length: 1024 }, (_, i) => (i * 37 + 7) % 264),
			prompt: 16,
		}
		await cpu.zero()
		await gpu.zero()
		const cpuRead = await cpu.accumulate(longSpan)
		const gpuRead = await gpu.accumulate(longSpan)
		expect(gpuRead.count).toBe(cpuRead.count)
		expect(Math.abs(gpuRead.loss - cpuRead.loss)).toBeLessThanOrEqual(1e-5)

		const optStep: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await cpu.step(optStep)
		await gpu.step(optStep)
		const cpuSnap = await cpu.snapshot()
		const gpuSnap = await gpu.snapshot()
		expect(gpuSnap.length).toBe(cpuSnap.length)
		expect(gpuSnap.some((entry) => entry.name === 'token_embd.weight')).toBe(true)
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], 'cpu limit=1024 seg=1024 snapshot')
			const g = requireValue(gpuSnap[i], 'gpu limit=1024 seg=1024 snapshot')
			expect(g.name).toBe(c.name)
			const cmp = compareVectors(c.first, g.first)
			expect(cmp.cosine, `${c.name} cpu vs gpu cos`).toBeGreaterThanOrEqual(0.999999)
			expect(cmp.maxDiff, `${c.name} cpu vs gpu maxDiff`).toBeLessThanOrEqual(1e-5)
		}
	})

	it('matches strict mode across tallMultiply, tallTranspose, wideOuter, and attendBwd 128-thread dispatch thresholds', async () => {
		const w3cTensors: ReadonlyArray<readonly [name: string, shape: readonly number[]]> = [
			['model.embed_tokens.weight', [264, 64]],
			['model.layers.0.input_layernorm.weight', [64]],
			['model.layers.0.self_attn.q_proj.weight', [64, 64]],
			['model.layers.0.self_attn.k_proj.weight', [32, 64]],
			['model.layers.0.self_attn.v_proj.weight', [32, 64]],
			['model.layers.0.self_attn.o_proj.weight', [64, 64]],
			['model.layers.0.post_attention_layernorm.weight', [64]],
			['model.layers.0.mlp.gate_proj.weight', [512, 64]],
			['model.layers.0.mlp.up_proj.weight', [512, 64]],
			['model.layers.0.mlp.down_proj.weight', [64, 512]],
			['model.norm.weight', [64]],
		]
		const bytes = importBase(
			buildFixtureSafetensors(
				w3cTensors.map(([name, shape], index) => {
					const vals = Float32Array.from(
						buildFixtureValues(
							index,
							shape.reduce((product, extent) => product * extent, 1),
						),
						(v) => (name.endsWith('norm.weight') ? 1 + v / 120 : v / 64),
					)
					return { name, dtype: 'F32', shape, bytes: new Uint8Array(vals.buffer) }
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: 64,
				intermediate_size: 512,
				num_attention_heads: 8,
				num_key_value_heads: 4,
				num_hidden_layers: 1,
				max_position_embeddings: 1024,
			}),
		)
		const strictOpts = await createBackboneOptions(bytes, 512)
		const fastOpts = await createBackboneOptions(bytes, 512)
		await strictOpts.executor.destroy()
		await fastOpts.executor.destroy()
		const strictGpu = await createGraphicsBackward({
			context: { ...strictOpts.context, strict: true },
			weights: strictOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		const fastGpu = await createGraphicsBackward({
			context: { ...fastOpts.context, strict: false },
			weights: fastOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await strictGpu.destroy()
			await fastGpu.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 512,
			section: {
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
			},
		}
		await strictGpu.configure(plan)
		await fastGpu.configure(plan)
		const spans = Array.from({ length: 4 }, (_item, b) => ({
			tokens: Uint32Array.from({ length: 512 }, (_token, i) => (i * 37 + b * 19 + 5) % 264),
			prompt: 16,
		}))
		await strictGpu.zero()
		await fastGpu.zero()
		const strictReads = await strictGpu.batch(spans)
		const fastReads = await fastGpu.batch(spans)
		expect(fastReads).toHaveLength(4)
		for (let b = 0; b < 4; b += 1) {
			expect(fastReads[b]?.count).toBe(strictReads[b]?.count)
			expect(Math.abs((fastReads[b]?.loss ?? 0) - (strictReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-5,
			)
		}
		const optStep: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await strictGpu.step(optStep)
		await fastGpu.step(optStep)
		const strictSnap = await strictGpu.snapshot()
		const fastSnap = await fastGpu.snapshot()
		expect(fastSnap).toHaveLength(strictSnap.length)
		for (let i = 0; i < strictSnap.length; i += 1) {
			const s = requireValue(strictSnap[i], 'strict wave3c snapshot')
			const f = requireValue(fastSnap[i], 'fast wave3c snapshot')
			expect(f.name).toBe(s.name)
			const cmp = compareVectors(s.first, f.first)
			expect(cmp.cosine, `${s.name} strict vs wave3c cos`).toBeGreaterThanOrEqual(0.999999)
			expect(cmp.maxDiff, `${s.name} strict vs wave3c maxDiff`).toBeLessThanOrEqual(1e-5)
		}
	})

	it('preserves zero-overhead readbacks when off and matches KernelBackward on measure() and single/multi-segment detailed batches', async () => {
		const base = buildTinyBase()
		const gpuOpts = await createBackboneOptions(base, 16)
		const cpuOpts = await createBackboneOptions(base, 16)
		await gpuOpts.executor.destroy()
		const { device } = await openPassDevice()
		const backward = new GraphicsBackward(device, {
			context: gpuOpts.context,
			weights: gpuOpts.weights,
		})
		const cpu = createKernelBackward({
			context: cpuOpts.context,
			weights: cpuOpts.weights,
			executor: cpuOpts.executor,
		})
		onTestFinished(async () => {
			await backward.destroy()
			device.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})

		const copySizes: number[] = []
		const origCreate = device.createCommandEncoder.bind(device)
		Object.defineProperty(device, 'createCommandEncoder', {
			configurable: true,
			value: (desc?: GPUCommandEncoderDescriptor) => {
				const enc = origCreate(desc)
				const origCopy = enc.copyBufferToBuffer.bind(enc)
				Object.defineProperty(enc, 'copyBufferToBuffer', {
					configurable: true,
					value: (src: GPUBuffer, srcOff: number, dst: GPUBuffer, dstOff: number, size: number) => {
						copySizes.push(size)
						origCopy(src, srcOff, dst, dstOff, size)
					},
				})
				return enc
			},
		})

		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 3,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_v', 'ffn_gate', 'ffn_down'],
				seed: 5,
			},
		}
		await backward.configure(plan)
		await cpu.configure(plan)
		const spanA = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1, 4, 6), prompt: 2 }
		const spanB = { tokens: Uint32Array.of(2, 4, 6, 1, 3, 5, 7, 0), prompt: 2 }

		// Plain batch readback must read only scalar header `(4 + 2) * 4 = 24` bytes (zero extra telemetry copies).
		await backward.zero()
		const plainReads = await backward.batch([spanA, spanB])
		expect(plainReads[0]?.losses).toBeUndefined()
		expect(plainReads[1]?.losses).toBeUndefined()
		expect(copySizes.at(-1)).toBe(24)

		// Mixed plain + detailed across multi-segment packed batch (`segment = 3 < seqLen = 8`).
		copySizes.length = 0
		await backward.zero()
		await cpu.zero()
		const gpuMixed = await backward.batch([
			spanA,
			{ ...spanB, detailed: true, scale: 0.5 },
			spanB,
			{ ...spanA, detailed: true },
		])
		const cpuMixed = await cpu.batch([
			spanA,
			{ ...spanB, detailed: true, scale: 0.5 },
			spanB,
			{ ...spanA, detailed: true },
		])
		expect(gpuMixed[0]?.losses).toBeUndefined()
		expect(gpuMixed[2]?.losses).toBeUndefined()
		for (const idx of [1, 3] as const) {
			const gLosses = requireValue(gpuMixed[idx]?.losses, `gpu detailed losses[${idx}]`)
			const cLosses = requireValue(cpuMixed[idx]?.losses, `cpu detailed losses[${idx}]`)
			expect(gLosses.length).toBe(cLosses.length)
			for (let t = 0; t < cLosses.length; t += 1) {
				expect(Math.abs((gLosses[t] ?? 0) - (cLosses[t] ?? 0))).toBeLessThanOrEqual(1e-5)
			}
		}

		// Non-mutating measure() parity vs KernelBackward + step() norm agreement.
		const snapBefore = await backward.snapshot()
		const optStep: OptimizerStep = {
			step: 1,
			rate: 5e-3,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 0.2,
			scale: 0.5,
		}
		const gpuMeasure = await backward.measure(optStep)
		const cpuMeasure = await cpu.measure(optStep)
		const snapAfterMeasure = await backward.snapshot()
		expect(snapshotsMatchBits(snapBefore, snapAfterMeasure)).toBe(true)
		expect(gpuMeasure).toHaveLength(cpuMeasure.length)
		for (let i = 0; i < cpuMeasure.length; i += 1) {
			const gm = requireValue(gpuMeasure[i], 'gpu measure')
			const cm = requireValue(cpuMeasure[i], 'cpu measure')
			expect(isParameterReading(gm)).toBe(true)
			expect(gm.name).toBe(cm.name)
			const gradTol = Math.max(1e-5, Math.abs(cm.gradient) * 1e-4)
			const weightTol = Math.max(1e-5, Math.abs(cm.weight) * 1e-4)
			const updateTol = Math.max(1e-5, Math.abs(cm.update) * 1e-4)
			expect(Math.abs(gm.gradient - cm.gradient), `${gm.name} grad`).toBeLessThanOrEqual(gradTol)
			expect(Math.abs(gm.peak - cm.peak), `${gm.name} peak`).toBeLessThanOrEqual(gradTol)
			expect(Math.abs(gm.weight - cm.weight), `${gm.name} weight`).toBeLessThanOrEqual(weightTol)
			expect(Math.abs(gm.update - cm.update), `${gm.name} update`).toBeLessThanOrEqual(updateTol)
		}
		copySizes.length = 0
		await backward.step(optStep)
		expect(copySizes).toStrictEqual([12])
	})

	it('maintains strict vs fast parity under low-norm Q/K cancellation, sharp logits, opposite-sign batch scales, and multi-step d192x4@2K trajectory', async () => {
		const tensors: ReadonlyArray<readonly [name: string, shape: readonly number[]]> = [
			['model.embed_tokens.weight', [264, 192]],
			...Array.from({ length: 4 }, (_, layer) => [
				[`model.layers.${layer}.input_layernorm.weight`, [192]] as const,
				[`model.layers.${layer}.self_attn.q_proj.weight`, [192, 192]] as const,
				[`model.layers.${layer}.self_attn.k_proj.weight`, [96, 192]] as const,
				[`model.layers.${layer}.self_attn.v_proj.weight`, [96, 192]] as const,
				[`model.layers.${layer}.self_attn.o_proj.weight`, [192, 192]] as const,
				[`model.layers.${layer}.post_attention_layernorm.weight`, [192]] as const,
				[`model.layers.${layer}.mlp.gate_proj.weight`, [512, 192]] as const,
				[`model.layers.${layer}.mlp.up_proj.weight`, [512, 192]] as const,
				[`model.layers.${layer}.mlp.down_proj.weight`, [192, 512]] as const,
			]).flat(),
			['model.norm.weight', [192]],
		]
		const bytes = importBase(
			buildFixtureSafetensors(
				tensors.map(([name, shape], index) => {
					const vals = Float32Array.from(
						buildFixtureValues(
							index,
							shape.reduce((product, extent) => product * extent, 1),
						),
						(v) => {
							if (name.endsWith('norm.weight')) return 1 + v / 120
							// Layer 0 uses ~1.8e-4 low-norm Q/K (tests dP - D cancellation); Layer 1 uses ~0.3 sharp Q/K logits.
							if (
								name.includes('layers.0.') &&
								(name.includes('q_proj') || name.includes('k_proj'))
							) {
								return v * 1e-5
							}
							if (
								name.includes('layers.1.') &&
								(name.includes('q_proj') || name.includes('k_proj'))
							) {
								return v / 60
							}
							return v / 900
						},
					)
					return { name, dtype: 'F32', shape, bytes: new Uint8Array(vals.buffer) }
				}),
			),
			buildFixtureTokenizerJSON(),
			buildConfigJSON({
				hidden_size: 192,
				intermediate_size: 512,
				num_attention_heads: 12,
				num_key_value_heads: 6,
				num_hidden_layers: 4,
				max_position_embeddings: 2048,
			}),
		)
		const strictOpts = await createBackboneOptions(bytes, 2048)
		const fastOpts = await createBackboneOptions(bytes, 2048)
		await strictOpts.executor.destroy()
		await fastOpts.executor.destroy()
		const strictGpu = await createGraphicsBackward({
			context: { ...strictOpts.context, strict: true },
			weights: strictOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		const fastGpu = await createGraphicsBackward({
			context: { ...fastOpts.context, strict: false },
			weights: fastOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await strictGpu.destroy()
			await fastGpu.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 2048,
			section: {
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
			},
		}
		await strictGpu.configure(plan)
		await fastGpu.configure(plan)
		// Step 1 with opposite-sign batch scales (stresses outer splitK cancellation & tallTranspose).
		const b0 = Array.from({ length: 4 }, (_, b) => ({
			tokens: Uint32Array.from({ length: 2048 }, (__, i) => (i * 41 + b * 23 + 3) % 264),
			prompt: 32,
			scale: b % 2 === 0 ? 1 : -1,
			detailed: b === 0,
		}))
		await strictGpu.zero()
		await fastGpu.zero()
		const sR0 = await strictGpu.batch(b0)
		const fR0 = await fastGpu.batch(b0)
		for (let b = 0; b < 4; b += 1) {
			expect(Math.abs((fR0[b]?.loss ?? 0) - (sR0[b]?.loss ?? 0))).toBeLessThanOrEqual(5e-6)
		}
		const sL0 = requireValue(sR0[0]?.losses, 'strict detailed[0]')
		const fL0 = requireValue(fR0[0]?.losses, 'fast detailed[0]')
		for (let t = 0; t < sL0.length; t += 1) {
			expect(Math.abs((fL0[t] ?? 0) - (sL0[t] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
		const stepBase = {
			rate: 5e-4,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await strictGpu.step({ ...stepBase, step: 1 })
		await fastGpu.step({ ...stepBase, step: 1 })
		const sSnap1 = await strictGpu.snapshot()
		const fSnap1 = await fastGpu.snapshot()
		for (let i = 0; i < sSnap1.length; i += 1) {
			const s = requireValue(sSnap1[i], 'strict adv step1')
			const f = requireValue(fSnap1[i], 'fast adv step1')
			const cmp = compareVectors(s.first, f.first)
			expect(cmp.cosine, `${s.name} step1 cos`).toBeGreaterThanOrEqual(0.999999)
			expect(cmp.maxDiff, `${s.name} step1 maxDiff`).toBeLessThanOrEqual(1e-5)
		}

		// Steps 2..5 multi-step trajectory drift check on normal positive batch.
		for (let st = 2; st <= 5; st += 1) {
			const bi = Array.from({ length: 4 }, (_, b) => ({
				tokens: Uint32Array.from(
					{ length: 2048 },
					(__, i) => (i * 41 + b * 23 + st * 13 + 3) % 264,
				),
				prompt: 32,
				scale: 1,
				detailed: b === 0,
			}))
			await strictGpu.zero()
			await fastGpu.zero()
			const sr = await strictGpu.batch(bi)
			const fr = await fastGpu.batch(bi)
			for (let b = 0; b < 4; b += 1) {
				expect(
					Math.abs((fr[b]?.loss ?? 0) - (sr[b]?.loss ?? 0)),
					`step ${st} loss[${b}]`,
				).toBeLessThanOrEqual(5e-6)
			}
			await strictGpu.step({ ...stepBase, step: st })
			await fastGpu.step({ ...stepBase, step: st })
		}
		const sSnap5 = await strictGpu.snapshot()
		const fSnap5 = await fastGpu.snapshot()
		for (let i = 0; i < sSnap5.length; i += 1) {
			const s = requireValue(sSnap5[i], 'strict adv step5')
			const f = requireValue(fSnap5[i], 'fast adv step5')
			const cmp = compareVectors(s.values, f.values)
			expect(cmp.cosine, `${s.name} step5 param cos`).toBeGreaterThanOrEqual(0.999999)
		}
	})

	it('matches CPU, strict GPU, and fast GPU bit-tight across OptimizerStep.parameters, f32 decay cancellation fix, and atomic unknown-key refusal', async () => {
		const base = buildTinyBase()
		const optionsCpu = await createBackboneOptions(base, 16)
		const optionsStrict = await createBackboneOptions(base, 16)
		const optionsFast = await createBackboneOptions(base, 16)
		const cpu = await createKernelBackward(pickKernelBackwardOptions(optionsCpu))
		const strictGpu = await createGraphicsBackward({
			context: { ...optionsStrict.context, strict: true },
			weights: optionsStrict.weights,
		})
		const fastGpu = await createGraphicsBackward({
			context: optionsFast.context,
			weights: optionsFast.weights,
		})
		onTestFinished(async () => {
			await cpu.destroy()
			await strictGpu.destroy()
			await fastGpu.destroy()
			await optionsCpu.executor.destroy()
			await optionsStrict.executor.destroy()
			await optionsFast.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'attn_v'], seed: 23 },
		}
		await cpu.configure(plan)
		await strictGpu.configure(plan)
		await fastGpu.configure(plan)
		const span = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }
		await cpu.zero()
		await strictGpu.zero()
		await fastGpu.zero()
		await cpu.accumulate(span)
		await strictGpu.accumulate(span)
		await fastGpu.accumulate(span)
		const warmupStep: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await cpu.step(warmupStep)
		await strictGpu.step(warmupStep)
		await fastGpu.step(warmupStep)
		await cpu.zero()
		await strictGpu.zero()
		await fastGpu.zero()
		await cpu.accumulate(span)
		await strictGpu.accumulate(span)
		await fastGpu.accumulate(span)

		const beforeFast = await fastGpu.snapshot()
		const badStep: OptimizerStep = {
			step: 2,
			rate: 1e-4,
			decay: 0.05,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: { 'blk.99.missing.weight.lora_a': { rate: 2 } },
		}
		await expect(fastGpu.measure(badStep)).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(fastGpu.step(badStep)).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(snapshotsMatchBits(beforeFast, await fastGpu.snapshot())).toBe(true)

		const scaledStep: OptimizerStep = {
			step: 2,
			rate: 1e-4,
			decay: 0.05,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: {
				'blk.0.attn_q.weight.lora_a': { rate: 1e-2, decay: 1e-3 },
				'blk.0.attn_q.weight.lora_b': { rate: 16, decay: 0 },
				'blk.0.attn_v.weight.lora_a': { rate: 0 },
			},
		}
		const cpuMeasure = await cpu.measure(scaledStep)
		const strictMeasure = await strictGpu.measure(scaledStep)
		const fastMeasure = await fastGpu.measure(scaledStep)
		expect(strictMeasure.length).toBe(cpuMeasure.length)
		for (let i = 0; i < cpuMeasure.length; i += 1) {
			const c = requireValue(cpuMeasure[i], 'cpu measure')
			const s = requireValue(strictMeasure[i], 'strict measure')
			const f = requireValue(fastMeasure[i], 'fast measure')
			expect(Math.abs(s.update - c.update)).toBeLessThanOrEqual(1e-5)
			expect(Math.abs(f.update - c.update)).toBeLessThanOrEqual(1e-5)
		}

		await cpu.step(scaledStep)
		await strictGpu.step(scaledStep)
		await fastGpu.step(scaledStep)
		const cpuSnap = await cpu.snapshot()
		const strictSnap = await strictGpu.snapshot()
		const fastSnap = await fastGpu.snapshot()
		expect(strictSnap).toHaveLength(cpuSnap.length)
		expect(fastSnap).toHaveLength(cpuSnap.length)
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], 'cpu snap')
			const s = requireValue(strictSnap[i], 'strict snap')
			const f = requireValue(fastSnap[i], 'fast snap')
			expect(s.name).toBe(c.name)
			expect(f.name).toBe(c.name)
			expect(compareVectors(s.values, c.values).maxDiff).toBeLessThanOrEqual(1e-5)
			expect(compareVectors(f.values, c.values).maxDiff).toBeLessThanOrEqual(1e-5)
			expect(compareVectors(s.first, c.first).maxDiff).toBeLessThanOrEqual(1e-5)
			expect(compareVectors(f.first, c.first).maxDiff).toBeLessThanOrEqual(1e-5)
		}

		// Frozen parameter remains bit-identical
		const vABefore = requireValue(
			beforeFast.find((s) => s.name === 'blk.0.attn_v.weight.lora_a'),
			'vA before',
		)
		const vAAfter = requireValue(
			fastSnap.find((s) => s.name === 'blk.0.attn_v.weight.lora_a'),
			'vA after',
		)
		expect(Array.from(vAAfter.values)).toStrictEqual(Array.from(vABefore.values))

		// Verify 5e-9 weight decay actually moved non-zero weights even on small gradient/frozen grad scale
		const qABefore = requireValue(
			beforeFast.find((s) => s.name === 'blk.0.attn_q.weight.lora_a'),
			'qA before',
		)
		const qAAfterStrict = requireValue(
			strictSnap.find((s) => s.name === 'blk.0.attn_q.weight.lora_a'),
			'qA after strict',
		)
		const qAAfterCpu = requireValue(
			cpuSnap.find((s) => s.name === 'blk.0.attn_q.weight.lora_a'),
			'qA after cpu',
		)
		expect(compareVectors(qAAfterStrict.values, qAAfterCpu.values).maxDiff).toBeLessThanOrEqual(
			1e-6,
		)
		expect(qAAfterStrict.values.some((v, idx) => v !== qABefore.values[idx])).toBe(true)
	})

	it('matches CPU, strict GPU, and coalesced fast GPU across section Cautious AdamW, alignment telemetry, 1D norm skip, 0.25 floor, and zero-aligned decay', async () => {
		const base = buildTinyBase()
		const optionsCpu = await createBackboneOptions(base, 16)
		const optionsStrict = await createBackboneOptions(base, 16)
		const optionsFast = await createBackboneOptions(base, 16)
		const cpu = await createKernelBackward(pickKernelBackwardOptions(optionsCpu))
		const strictGpu = await createGraphicsBackward({
			context: { ...optionsStrict.context, strict: true },
			weights: optionsStrict.weights,
		})
		const fastGpu = await createGraphicsBackward({
			context: optionsFast.context,
			weights: optionsFast.weights,
		})
		onTestFinished(async () => {
			await cpu.destroy()
			await strictGpu.destroy()
			await fastGpu.destroy()
			await optionsCpu.executor.destroy()
			await optionsStrict.executor.destroy()
			await optionsFast.executor.destroy()
		})
		const plan: TrainPlan = {
			mode: 'section',
			segment: 4,
			section: {
				layers: [0],
				targets: ['attn_norm', 'attn_q', 'attn_k', 'attn_v', 'ffn_norm', 'ffn_gate', 'ffn_up'],
				norms: true,
			},
		}
		await cpu.configure(plan)
		await strictGpu.configure(plan)
		await fastGpu.configure(plan)
		const span = { tokens: Uint32Array.of(3, 0, 5, 2, 7, 1), prompt: 2 }

		for (let stepIdx = 1; stepIdx <= 2; stepIdx += 1) {
			await cpu.zero()
			await strictGpu.zero()
			await fastGpu.zero()
			await cpu.accumulate(span)
			await strictGpu.accumulate(span)
			await fastGpu.accumulate(span)
			const cautiousUpdate: OptimizerStep = {
				step: stepIdx,
				rate: 1e-3,
				decay: 0.05,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
				cautious: true,
			}
			const cpuMeasure = await cpu.measure(cautiousUpdate)
			const strictMeasure = await strictGpu.measure(cautiousUpdate)
			const fastMeasure = await fastGpu.measure(cautiousUpdate)
			expect(strictMeasure.length).toBe(cpuMeasure.length)
			for (let i = 0; i < cpuMeasure.length; i += 1) {
				const c = requireValue(cpuMeasure[i], 'cpu cautious measure')
				const s = requireValue(strictMeasure[i], 'strict cautious measure')
				const f = requireValue(fastMeasure[i], 'fast cautious measure')
				expect(isParameterReading(s)).toBe(true)
				expect(isParameterReading(f)).toBe(true)
				expect(Math.abs((s.alignment ?? -1) - (c.alignment ?? -2))).toBeLessThanOrEqual(1e-4)
				expect(Math.abs((f.alignment ?? -1) - (c.alignment ?? -2))).toBeLessThanOrEqual(1e-4)
				expect(Math.abs(s.update - c.update)).toBeLessThanOrEqual(1e-5)
				expect(Math.abs(f.update - c.update)).toBeLessThanOrEqual(1e-5)
			}
			await cpu.step(cautiousUpdate)
			await strictGpu.step(cautiousUpdate)
			await fastGpu.step(cautiousUpdate)
			const cpuSnap = await cpu.snapshot()
			const strictSnap = await strictGpu.snapshot()
			const fastSnap = await fastGpu.snapshot()
			for (let i = 0; i < cpuSnap.length; i += 1) {
				const c = requireValue(cpuSnap[i], 'cpu cautious snap')
				const s = requireValue(strictSnap[i], 'strict cautious snap')
				const f = requireValue(fastSnap[i], 'fast cautious snap')
				expect(s.values.every(Number.isFinite) && f.values.every(Number.isFinite)).toBe(true)
				expect(compareVectors(s.values, c.values).maxDiff).toBeLessThanOrEqual(1e-5)
				expect(compareVectors(f.values, c.values).maxDiff).toBeLessThanOrEqual(1e-5)
				expect(compareVectors(s.first, c.first).maxDiff).toBeLessThanOrEqual(1e-5)
				expect(compareVectors(f.first, c.first).maxDiff).toBeLessThanOrEqual(1e-5)
			}
		}

		// Adversarial 0%-aligned and <= 25% sparse floor parity on device adamw.{count,tally,cautious}
		const adversarialUpdate: OptimizerStep = {
			step: 3,
			rate: 1e-2,
			decay: 0.5,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 10,
			cautious: true,
		}
		const { device } = await openPassDevice()
		const limits = readDeviceLimits(device.limits)
		const total = 128
		const bytes = total * 4
		const bParams = createPassBuffer(device, bytes)
		const bGrads = createPassBuffer(device, bytes)
		const bFirst = createPassBuffer(device, bytes)
		const bSecond = createPassBuffer(device, bytes)
		const bScalars = createPassBuffer(device, (BACKWARD_LIMITS.scalarWords + 256) * 4)
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(async () => {
			await session.destroy()
			bParams.destroy()
			bGrads.destroy()
			bFirst.destroy()
			bSecond.destroy()
			bScalars.destroy()
			device.destroy()
		})
		const cpuP = new Float32Array(total).fill(2)
		const cpuG = new Float32Array(total)
		const cpuM = new Float32Array(total)
		const cpuV = new Float32Array(total).fill(0.01)
		// Slice A [0..64): 0/64 aligned; Slice B [64..128): 4/64 = 6.25% aligned (clamped to 0.25 => 4x, NOT 16x)
		for (let i = 0; i < 64; i += 1) {
			cpuG[i] = 0.25
			cpuM[i] = -5
		}
		for (let i = 64; i < 128; i += 1) {
			cpuG[i] = 0.25
			cpuM[i] = i < 68 ? 1 : -5
		}
		const refPA = cpuP.subarray(0, 64).slice()
		const refMA = cpuM.subarray(0, 64).slice()
		const refVA = cpuV.subarray(0, 64).slice()
		stepAdamW(
			refPA,
			cpuG.subarray(0, 64),
			refMA,
			refVA,
			adversarialUpdate,
			1,
			1,
			3,
			undefined,
			[8, 8],
		)
		const refPB = cpuP.subarray(64, 128).slice()
		const refMB = cpuM.subarray(64, 128).slice()
		const refVB = cpuV.subarray(64, 128).slice()
		stepAdamW(
			refPB,
			cpuG.subarray(64, 128),
			refMB,
			refVB,
			adversarialUpdate,
			1,
			1,
			3,
			undefined,
			[8, 8],
		)

		device.queue.writeBuffer(bParams, 0, cpuP)
		device.queue.writeBuffer(bGrads, 0, cpuG)
		device.queue.writeBuffer(bFirst, 0, cpuM)
		device.queue.writeBuffer(bSecond, 0, cpuV)
		device.queue.writeBuffer(bScalars, 0, new Float32Array(BACKWARD_LIMITS.scalarWords + 256))
		const [stNorm, stRed, stCnt, stTally, stCau] = await Promise.all([
			session.prepare(FORWARD_PROGRAMS.adamw.norm),
			session.prepare(FORWARD_PROGRAMS.adamw.reduce),
			session.prepare(FORWARD_PROGRAMS.adamw.count),
			session.prepare(FORWARD_PROGRAMS.adamw.tally),
			session.prepare(FORWARD_PROGRAMS.adamw.cautious),
		])
		const stmtByMode = new Map([
			[0, stNorm],
			[1, stRed],
			[3, stCnt],
			[4, stTally],
			[5, stCau],
		])
		const bufs = [bParams, bGrads, bFirst, bSecond, bScalars]
		const passes = buildAdamWPasses(
			limits,
			[
				{ buffer: 0, offset: 0, size: bParams.size },
				{ buffer: 1, offset: 0, size: bGrads.size },
				{ buffer: 2, offset: 0, size: bFirst.size },
				{ buffer: 3, offset: 0, size: bSecond.size },
				{ buffer: 4, offset: 0, size: bScalars.size },
			],
			{
				total,
				update: adversarialUpdate,
				gradScale: 1,
				slices: [
					{ offset: 0, length: 64, localStep: 3, cautious: true },
					{ offset: 64, length: 64, localStep: 3, cautious: true },
				],
			},
		)
		const batch = session.batch()
		for (const pass of passes) {
			const stmt = requireValue(stmtByMode.get(pass.parameters[0] ?? 0), 'adamw stmt')
			batch.encode(
				stmt.bind(buildPassBuffers(stmt.program, pass.bindings, bufs)),
				buildPassValues(stmt.program.uniform.struct, pass.parameters),
				pass.groups,
			)
		}
		const gpuOutBytes = batch.read(bParams, 0, bytes)
		await batch.execute()
		const gpuOut = new Float32Array(await gpuOutBytes)
		expect(gpuOut.every(Number.isFinite)).toBe(true)
		expect(compareVectors(gpuOut.subarray(0, 64), refPA).maxDiff).toBeLessThanOrEqual(1e-6)
		expect(compareVectors(gpuOut.subarray(64, 128), refPB).maxDiff).toBeLessThanOrEqual(1e-6)
		// Slice A (0% aligned): exact decoupled weight decay 2 * (1 - 0.01 * 0.5) = 1.99
		expect(gpuOut[0]).toBeCloseTo(2 * (1 - 1e-2 * 0.5), 6)
		// Slice B (6.25% aligned -> 4x scale from 0.25 floor): strictly tighter than 16x
		expect(gpuOut[64]).toBeCloseTo(refPB[0] ?? 0, 6)
		expect(gpuOut[70]).toBeCloseTo(2 * (1 - 1e-2 * 0.5), 6)
	})

	it('matches KernelBackward across GPU Option-A TokenSpan.weights (zero-mask, detailed losses, negative scale, extreme weights, strict & fast)', async () => {
		const llama = buildTinyUntiedBase()
		const qwen = buildTinyHybridBase(13, undefined, [], 'Q8_0')
		const configs = [
			{
				label: 'llama-fast',
				base: llama,
				limit: 16,
				strict: false,
				plan: {
					mode: 'adapter',
					segment: 4,
					adapter: { rank: 2, alpha: 4, seed: 11 },
				} satisfies TrainPlan,
				tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8),
				prompt: 2,
				weights: Float32Array.of(0.1, 0, 7.5, 0, 1.4, 0),
			},
			{
				label: 'llama-strict',
				base: llama,
				limit: 16,
				strict: true,
				plan: {
					mode: 'adapter',
					segment: 4,
					adapter: { rank: 2, alpha: 4, seed: 11 },
				} satisfies TrainPlan,
				tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8),
				prompt: 2,
				weights: Float32Array.of(1e-40, 0, 1e37, 0, 1e-40, 0),
			},
			{
				label: 'qwen35-fast',
				base: qwen,
				limit: TINY_HYBRID_LIMIT,
				strict: false,
				plan: {
					mode: 'adapter',
					segment: 8,
					adapter: { rank: 2, alpha: 4, seed: 19 },
				} satisfies TrainPlan,
				tokens: Uint32Array.of(2, 5, 1, 7, 4, 9, 3, 6, 8, 10),
				prompt: 3,
				weights: Float32Array.of(0.25, 0, 4.5, 0, 1.25, 0.5, 0),
			},
		] as const

		for (const cfg of configs) {
			const cpuOpts = await createBackboneOptions(cfg.base, cfg.limit)
			const gpuOpts = await createBackboneOptions(cfg.base, cfg.limit)
			const cpu = await createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: cfg.strict },
				weights: gpuOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			await cpu.configure(cfg.plan)
			await gpu.configure(cfg.plan)
			await runBackwardSteps(cpu, { tokens: cfg.tokens, prompt: cfg.prompt }, 1, 1, 2e-2)
			await runBackwardSteps(gpu, { tokens: cfg.tokens, prompt: cfg.prompt }, 1, 1, 2e-2)
			await cpu.zero()
			await gpu.zero()

			const span = {
				tokens: cfg.tokens,
				prompt: cfg.prompt,
				weights: cfg.weights,
				detailed: true,
			}
			const cpuRes = await cpu.accumulate(span)
			const gpuRes = await gpu.accumulate(span)
			expect(gpuRes.count).toBe(cpuRes.count)
			expect(Number.isFinite(gpuRes.loss)).toBe(true)
			expect(Math.abs(gpuRes.loss - cpuRes.loss)).toBeLessThanOrEqual(
				Math.max(1e-4, Math.abs(cpuRes.loss) * 5e-4),
			)
			const cLosses = requireValue(cpuRes.losses, `${cfg.label} cpu losses`)
			const gLosses = requireValue(gpuRes.losses, `${cfg.label} gpu losses`)
			expect(gLosses).toHaveLength(cLosses.length)
			for (let t = 0; t < cLosses.length; t += 1) {
				expect(Math.abs((gLosses[t] ?? 0) - (cLosses[t] ?? 0))).toBeLessThanOrEqual(
					Math.max(2e-4, Math.abs(cLosses[t] ?? 0) * 5e-4),
				)
			}

			// Opposite-sign scale cancels gradients cleanly on GPU.
			await gpu.accumulate({ ...span, scale: -1, detailed: false })
			const zeroStep: OptimizerStep = {
				step: 2,
				rate: 0,
				decay: 0,
				first: 0,
				second: 0,
				epsilon: 1e-8,
				clip: 0,
			}
			const cancelNorm = await gpu.step(zeroStep)
			expect(cancelNorm).toBeLessThanOrEqual(1e-5)

			await cpu.zero()
			await gpu.zero()
			await cpu.accumulate(span)
			await gpu.accumulate(span)
			await cpu.step({ ...zeroStep, step: 3 })
			await gpu.step({ ...zeroStep, step: 3 })
			const cSnap = await cpu.snapshot()
			const gSnap = await gpu.snapshot()
			for (let p = 0; p < cSnap.length; p += 1) {
				const cmp = compareVectors(
					requireValue(gSnap[p], 'gpu snap').first,
					requireValue(cSnap[p], 'cpu snap').first,
				)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99995)
			}
			await cpu.destroy()
			await gpu.destroy()
			await cpuOpts.executor.destroy()
			await gpuOpts.executor.destroy()
		}
	})

	it('packs heterogeneous-length !strict batches across Llama (zero pad emb[0] grad), Qwen3.5, and MoE with exact input-order readings and compact scalar readbacks', async () => {
		const llama = buildTinyUntiedBase()
		const qwen = buildTinyHybridBase(13, undefined, [], 'Q8_0')
		const moe = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const probeStep: OptimizerStep = {
			step: 1,
			rate: 0,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
		}

		// Heterogeneous batch spans (no token ID 0 in any span, unsorted lengths, mixed weights/scales/detailed)
		const suites = [
			{
				label: 'llama-section-embd',
				base: llama,
				limit: 16,
				plan: {
					mode: 'section',
					segment: 4,
					section: { layers: [0], targets: ['token_embd', 'attn_q', 'output'], norms: true },
				} satisfies TrainPlan,
				checkZeroEmbRow: true,
				examples: [
					{ tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8, 10, 12), prompt: 2, scale: 0.5 },
					{
						tokens: Uint32Array.of(2, 4, 6, 8, 10),
						prompt: 1,
						detailed: true,
						weights: Float32Array.of(0.5, 0, 2.5, 1),
					},
					{ tokens: Uint32Array.of(3, 5, 7, 9, 11, 13, 14, 15, 2, 4, 6, 8), prompt: 4, scale: 1.5 },
					{ tokens: Uint32Array.of(4, 6, 8, 10, 12, 14), prompt: 2, detailed: true },
				],
			},
			{
				label: 'qwen35-lora',
				base: qwen,
				limit: TINY_HYBRID_LIMIT,
				plan: {
					mode: 'adapter',
					segment: 6,
					adapter: { rank: 2, alpha: 4, seed: 17 },
				} satisfies TrainPlan,
				checkZeroEmbRow: false,
				examples: [
					{ tokens: Uint32Array.of(2, 5, 1, 7, 4, 9, 3, 6, 8, 10, 11, 12), prompt: 3 },
					{
						tokens: Uint32Array.of(1, 4, 7, 2, 5, 8, 3),
						prompt: 2,
						weights: Float32Array.of(0.2, 0, 3, 1.5, 0.3),
						detailed: true,
					},
					{ tokens: Uint32Array.of(3, 6, 9, 12, 4, 7, 10, 13, 5), prompt: 2, scale: 0.75 },
				],
			},
			{
				label: 'moe-lora',
				base: moe,
				limit: 16,
				plan: {
					mode: 'adapter',
					segment: 4,
					adapter: { rank: 2, alpha: 4, seed: 29 },
				} satisfies TrainPlan,
				checkZeroEmbRow: false,
				examples: [
					{ tokens: Uint32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9), prompt: 2 },
					{ tokens: Uint32Array.of(2, 3, 4, 5, 6), prompt: 1, scale: 1.25 },
					{
						tokens: Uint32Array.of(3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
						prompt: 3,
						weights: Float32Array.of(1, 0, 2, 0, 1, 0.5, 0.5, 0),
					},
				],
			},
		] as const

		for (const suite of suites) {
			const seqOpts = await createBackboneOptions(suite.base, suite.limit)
			const batOpts = await createBackboneOptions(suite.base, suite.limit)
			const { device: batDevice } = await openPassDevice()
			const copySizes: number[] = []
			const origCreate = batDevice.createCommandEncoder.bind(batDevice)
			Object.defineProperty(batDevice, 'createCommandEncoder', {
				configurable: true,
				value: (desc?: GPUCommandEncoderDescriptor) => {
					const enc = origCreate(desc)
					const origCopy = enc.copyBufferToBuffer.bind(enc)
					Object.defineProperty(enc, 'copyBufferToBuffer', {
						configurable: true,
						value: (
							src: GPUBuffer,
							srcOff: number,
							dst: GPUBuffer,
							dstOff: number,
							size: number,
						) => {
							copySizes.push(size)
							origCopy(src, srcOff, dst, dstOff, size)
						},
					})
					return enc
				},
			})
			const seqGpu = await createGraphicsBackward({
				context: { ...seqOpts.context, strict: false },
				weights: seqOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			const batGpu = new GraphicsBackward(batDevice, {
				context: { ...batOpts.context, strict: false },
				weights: batOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			await seqGpu.configure(suite.plan)
			await batGpu.configure(suite.plan)
			const warmSpan = suite.examples[0]
			await seqGpu.accumulate(warmSpan)
			await batGpu.accumulate(warmSpan)
			await seqGpu.step({ ...probeStep, rate: 2e-2 })
			await batGpu.step({ ...probeStep, rate: 2e-2 })
			await seqGpu.zero()
			await batGpu.zero()

			const seqReadings = []
			for (const ex of suite.examples) {
				seqReadings.push(await seqGpu.accumulate(ex))
			}
			copySizes.length = 0
			const batReadings = await batGpu.batch(suite.examples)
			expect(batReadings).toHaveLength(suite.examples.length)
			for (let i = 0; i < suite.examples.length; i += 1) {
				const sr = requireValue(seqReadings[i], `${suite.label} seq[${i}]`)
				const br = requireValue(batReadings[i], `${suite.label} bat[${i}]`)
				expect(br.count).toBe(sr.count)
				expect(Math.abs(br.loss - sr.loss)).toBeLessThanOrEqual(
					Math.max(1e-4, Math.abs(sr.loss) * 1e-4),
				)
				expect(br.losses?.length).toBe(sr.losses?.length)
			}

			await seqGpu.step({ ...probeStep, step: 2 })
			await batGpu.step({ ...probeStep, step: 2 })
			const sSnap = await seqGpu.snapshot()
			const bSnap = await batGpu.snapshot()
			for (let p = 0; p < sSnap.length; p += 1) {
				const sp = requireValue(sSnap[p], 'seq param')
				const bp = requireValue(bSnap[p], 'bat param')
				const cmp = compareVectors(bp.first, sp.first)
				expect(cmp.cosine).toBeGreaterThanOrEqual(0.99999)
			}
			const embParam = bSnap.find((entry) => entry.name === 'token_embd.weight')
			const embPadZero =
				embParam === undefined || !suite.checkZeroEmbRow
					? true
					: Array.from(embParam.first.subarray(0, embParam.shape[1] ?? 0)).every((v) => v === 0)
			expect(embPadZero).toBe(true)
			expect(Math.min(...copySizes)).toBeLessThanOrEqual(4 * (4 + suite.examples.length))

			await seqGpu.destroy()
			await batGpu.destroy()
			batDevice.destroy()
			await seqOpts.executor.destroy()
			await batOpts.executor.destroy()
		}
	})

	it('matches sequential and KernelBackward across B=2 multi-chunk non-multiple-of-64 Compact WY segments (segLen = 96)', async () => {
		const f32Base = buildTinyHybridBase(13, undefined, [], 'F32')
		const limit = 160
		const segLen = 96
		expect(segLen % DELTA_WY_CHUNK).toBe(32)
		const plan: TrainPlan = {
			mode: 'section',
			segment: segLen,
			section: {
				layers: [2, 3],
				targets: [
					'ssm_conv1d',
					'ssm_dt',
					'ssm_a',
					'ssm_norm',
					'ssm_out',
					'attn_q_norm',
					'attn_k_norm',
					'post_attention_norm',
				],
			},
		}
		const examples = [
			{
				tokens: Uint32Array.from({ length: segLen }, (_, index) => (index * 11 + 3) % 264),
				prompt: 4,
			},
			{
				tokens: Uint32Array.from({ length: segLen }, (_, index) => (index * 7 + 19) % 264),
				prompt: 6,
			},
		]
		const probeStep: OptimizerStep = {
			step: 1,
			rate: 0,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
		}

		for (const strict of [false, true]) {
			const seqOpts = await createBackboneOptions(f32Base, limit)
			const batOpts = await createBackboneOptions(f32Base, limit)
			const cpuOpts = await createBackboneOptions(f32Base, limit)
			const seqGpu = await createGraphicsBackward({
				context: { ...seqOpts.context, strict },
				weights: seqOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			const batGpu = await createGraphicsBackward({
				context: { ...batOpts.context, strict },
				weights: batOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			const cpuOracle = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			onTestFinished(async () => {
				await seqGpu.destroy()
				await batGpu.destroy()
				await cpuOracle.destroy()
				await seqOpts.executor.destroy()
				await batOpts.executor.destroy()
				await cpuOpts.executor.destroy()
			})

			await seqGpu.configure(plan)
			await batGpu.configure(plan)
			await cpuOracle.configure(plan)

			const seqReadings = []
			for (const ex of examples) {
				seqReadings.push(await seqGpu.accumulate(ex))
				await cpuOracle.accumulate(ex)
			}
			const batReadings = await batGpu.batch(examples)
			expect(batReadings).toHaveLength(examples.length)
			for (let i = 0; i < examples.length; i += 1) {
				const sr = requireValue(seqReadings[i], `seq[${i}]`)
				const br = requireValue(batReadings[i], `bat[${i}]`)
				expect(br.count).toBe(sr.count)
				expect(Math.abs(br.loss - sr.loss)).toBeLessThanOrEqual(1e-5)
			}

			await seqGpu.step(probeStep)
			await batGpu.step(probeStep)
			await cpuOracle.step(probeStep)
			const seqSnap = await seqGpu.snapshot()
			const batSnap = await batGpu.snapshot()
			const cpuSnap = await cpuOracle.snapshot()
			for (let p = 0; p < seqSnap.length; p += 1) {
				const sp = requireValue(seqSnap[p], 'seq param')
				const bp = requireValue(batSnap[p], 'bat param')
				const cp = requireValue(cpuSnap[p], 'cpu param')
				const seqVsBat = compareVectors(bp.first, sp.first)
				const cpuVsBat = compareVectors(bp.first, cp.first)
				expect(seqVsBat.cosine).toBeGreaterThanOrEqual(0.99999)
				expect(seqVsBat.maxDiff).toBeLessThanOrEqual(1e-5)
				expect(cpuVsBat.cosine).toBeGreaterThanOrEqual(0.99995)
				expect(cpuVsBat.maxDiff).toBeLessThanOrEqual(5e-4)
			}
		}
	})

	it('matches KernelBackward across opt-in Knuth TwoSum compensated AdamW (cautious false/true, sub-ULP progress, snapshot/restore, and LISA)', async () => {
		const f32Base = buildTinyUntiedBase()
		const limit = 16
		const span: TokenSpan = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 }

		for (const cautious of [false, true]) {
			const gpuOpts = await createBackboneOptions(f32Base, limit)
			const cpuOpts = await createBackboneOptions(f32Base, limit)
			const gpu = await createGraphicsBackward({
				context: { ...gpuOpts.context, strict: true },
				weights: gpuOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			onTestFinished(async () => {
				await gpu.destroy()
				await cpu.destroy()
				await gpuOpts.executor.destroy()
				await cpuOpts.executor.destroy()
			})

			const plan: TrainPlan = {
				mode: 'section',
				segment: 4,
				section: { layers: [0, 1], targets: ['attn_q'], blocks: 1, interval: 2, norms: true },
			}
			await gpu.configure(plan)
			await cpu.configure(plan)

			const opt: OptimizerStep = {
				step: 1,
				rate: 2e-7,
				decay: 0.01,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
				cautious,
				compensated: true,
			}

			for (let step = 1; step <= 3; step += 1) {
				await gpu.zero()
				await cpu.zero()
				await gpu.accumulate(span)
				await cpu.accumulate(span)

				const gpuMeas = await gpu.measure({ ...opt, step })
				const cpuMeas = await cpu.measure({ ...opt, step })
				for (let i = 0; i < cpuMeas.length; i += 1) {
					const g = requireValue(gpuMeas[i], `gpu meas[${i}]`)
					const c = requireValue(cpuMeas[i], `cpu meas[${i}]`)
					expect(Math.abs(g.update - c.update)).toBeLessThanOrEqual(1e-7)
				}

				await gpu.step({ ...opt, step })
				await cpu.step({ ...opt, step })
			}
			const midGpu = await gpu.snapshot()
			await gpu.restore(midGpu)
			await gpu.zero()
			await cpu.zero()
			await gpu.accumulate(span)
			await cpu.accumulate(span)
			await gpu.step({ ...opt, step: 4 })
			await cpu.step({ ...opt, step: 4 })

			const gpuSnap = await gpu.snapshot()
			const cpuSnap = await cpu.snapshot()
			expect(gpuSnap).toHaveLength(cpuSnap.length)
			for (let i = 0; i < cpuSnap.length; i += 1) {
				const g = requireValue(gpuSnap[i], `gpu snap[${i}]`)
				const c = requireValue(cpuSnap[i], `cpu snap[${i}]`)
				expect(compareVectors(g.values, c.values).maxDiff).toBeLessThanOrEqual(1e-6)
				expect(
					compareVectors(
						g.compensation ?? new Float32Array(0),
						c.compensation ?? new Float32Array(0),
					).maxDiff,
				).toBeLessThanOrEqual(1e-6)
			}
		}

		// Sub-ULP GPU progress check on |w| = 1.0 norms where naive F32 stalls
		const naiveOpts = await createBackboneOptions(f32Base, limit)
		const compOpts = await createBackboneOptions(f32Base, limit)
		const naiveGpu = await createGraphicsBackward({
			context: { ...naiveOpts.context, strict: false },
			weights: naiveOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		const compGpu = await createGraphicsBackward({
			context: { ...compOpts.context, strict: false },
			weights: compOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		onTestFinished(async () => {
			await naiveGpu.destroy()
			await compGpu.destroy()
			await naiveOpts.executor.destroy()
			await compOpts.executor.destroy()
		})
		const normPlan: TrainPlan = {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		}
		await naiveGpu.configure(normPlan)
		await compGpu.configure(normPlan)
		const initNorm = requireValue(
			(await naiveGpu.snapshot()).find((s) => s.name.includes('_norm.weight')),
			'init norm',
		)
		const tailOpt: OptimizerStep = {
			step: 1,
			rate: 5e-9,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
		}
		for (let step = 1; step <= 40; step += 1) {
			await naiveGpu.zero()
			await compGpu.zero()
			await naiveGpu.accumulate(span)
			await compGpu.accumulate(span)
			await naiveGpu.step({ ...tailOpt, step, compensated: false })
			await compGpu.step({ ...tailOpt, step, compensated: true })
		}
		const naiveFinal = await naiveGpu.snapshot()
		const compFinal = await compGpu.snapshot()
		expect(naiveFinal.every((s) => s.compensation === undefined)).toBe(true)
		expect(
			compFinal.some((s) => s.compensation !== undefined && s.compensation.some((v) => v !== 0)),
		).toBe(true)
		const naiveNorm = requireValue(
			naiveFinal.find((s) => s.name.includes('_norm.weight')),
			'naive norm',
		)
		const compNorm = requireValue(
			compFinal.find((s) => s.name.includes('_norm.weight')),
			'comp norm',
		)
		// With |w| in [0.75, 1.25] and step ~5e-9 (< 0.17 * half-ULP), naive norms stall bit-for-bit while compensated advances
		expect(naiveNorm.values.every((v, idx) => v === initNorm.values[idx])).toBe(true)
		expect(compNorm.values.some((v, idx) => v !== initNorm.values[idx])).toBe(true)
	})

	it('resets stale compensation across true, false, and true AdamW steps and matches KernelBackward on two-stage decay EFT', async () => {
		const f32Base = buildTinyUntiedBase()
		const limit = 16
		const span: TokenSpan = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 }

		// (a) true -> false -> true stale-residual reset + KernelBackward parity
		const gpuOpts = await createBackboneOptions(f32Base, limit)
		const freshGpuOpts = await createBackboneOptions(f32Base, limit)
		const cpuOpts = await createBackboneOptions(f32Base, limit)
		const gpu = await createGraphicsBackward({
			context: { ...gpuOpts.context, strict: true },
			weights: gpuOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		const freshGpu = await createGraphicsBackward({
			context: { ...freshGpuOpts.context, strict: true },
			weights: freshGpuOpts.weights,
			languages: navigator.gpu.wgslLanguageFeatures,
		})
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		onTestFinished(async () => {
			await gpu.destroy()
			await freshGpu.destroy()
			await cpu.destroy()
			await gpuOpts.executor.destroy()
			await freshGpuOpts.executor.destroy()
			await cpuOpts.executor.destroy()
		})

		const plan: TrainPlan = {
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['attn_q'], norms: true },
		}
		await gpu.configure(plan)
		await freshGpu.configure(plan)
		await cpu.configure(plan)

		const subOpt: OptimizerStep = {
			step: 1,
			rate: 5e-9,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
		}
		for (let step = 1; step <= 5; step += 1) {
			await gpu.zero()
			await cpu.zero()
			await gpu.accumulate(span)
			await cpu.accumulate(span)
			await gpu.step({ ...subOpt, step, compensated: true })
			await cpu.step({ ...subOpt, step, compensated: true })
		}
		const activeGpuSnap = await gpu.snapshot()
		expect(
			activeGpuSnap.some(
				(s) => s.compensation !== undefined && s.compensation.some((v) => v !== 0),
			),
		).toBe(true)

		await gpu.zero()
		await cpu.zero()
		await gpu.accumulate(span)
		await cpu.accumulate(span)
		await gpu.step({ ...subOpt, step: 6, compensated: false })
		await cpu.step({ ...subOpt, step: 6, compensated: false })
		const clearedGpuSnap = await gpu.snapshot()
		const clearedCpuSnap = await cpu.snapshot()
		expect(clearedGpuSnap.every((s) => s.compensation === undefined)).toBe(true)
		expect(clearedCpuSnap.every((s) => s.compensation === undefined)).toBe(true)

		await freshGpu.restore(clearedGpuSnap)
		for (let step = 7; step <= 10; step += 1) {
			await gpu.zero()
			await freshGpu.zero()
			await cpu.zero()
			await gpu.accumulate(span)
			await freshGpu.accumulate(span)
			await cpu.accumulate(span)
			await gpu.step({ ...subOpt, step, compensated: true })
			await freshGpu.step({ ...subOpt, step, compensated: true })
			await cpu.step({ ...subOpt, step, compensated: true })
		}
		const resumedGpuSnap = await gpu.snapshot()
		const freshResumedGpuSnap = await freshGpu.snapshot()
		const resumedCpuSnap = await cpu.snapshot()
		expect(snapshotsMatchBits(resumedGpuSnap, freshResumedGpuSnap)).toBe(true)
		for (let i = 0; i < resumedCpuSnap.length; i += 1) {
			const g = requireValue(resumedGpuSnap[i], `resumed gpu snap[${i}]`)
			const c = requireValue(resumedCpuSnap[i], `resumed cpu snap[${i}]`)
			expect(compareVectors(g.values, c.values).maxDiff).toBeLessThanOrEqual(1e-6)
			expect(
				compareVectors(g.compensation ?? new Float32Array(0), c.compensation ?? new Float32Array(0))
					.maxDiff,
			).toBeLessThanOrEqual(1e-6)
		}

		// (b) 2-stage decay-separated EFT parity with KernelBackward when |step| >> |w * decayRate|
		for (const cautious of [false, true]) {
			const dGpuOpts = await createBackboneOptions(f32Base, limit)
			const dCpuOpts = await createBackboneOptions(f32Base, limit)
			const dGpu = await createGraphicsBackward({
				context: { ...dGpuOpts.context, strict: true },
				weights: dGpuOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			})
			const dCpu = createKernelBackward(pickKernelBackwardOptions(dCpuOpts))
			onTestFinished(async () => {
				await dGpu.destroy()
				await dCpu.destroy()
				await dGpuOpts.executor.destroy()
				await dCpuOpts.executor.destroy()
			})
			await dGpu.configure(plan)
			await dCpu.configure(plan)
			const decayDomOpt: OptimizerStep = {
				step: 1,
				rate: 5e-2,
				decay: 1e-7,
				first: 0,
				second: 0,
				epsilon: 1e-8,
				clip: 0,
				cautious,
				compensated: true,
			}
			for (let step = 1; step <= 6; step += 1) {
				await dGpu.zero()
				await dCpu.zero()
				await dGpu.accumulate(span)
				await dCpu.accumulate(span)
				await dGpu.step({ ...decayDomOpt, step })
				await dCpu.step({ ...decayDomOpt, step })
			}
			const dGpuSnap = await dGpu.snapshot()
			const dCpuSnap = await dCpu.snapshot()
			for (let i = 0; i < dCpuSnap.length; i += 1) {
				const g = requireValue(dGpuSnap[i], `decay gpu snap[${i}]`)
				const c = requireValue(dCpuSnap[i], `decay cpu snap[${i}]`)
				expect(compareVectors(g.values, c.values).maxDiff).toBeLessThanOrEqual(1e-6)
				expect(
					compareVectors(
						g.compensation ?? new Float32Array(0),
						c.compensation ?? new Float32Array(0),
					).maxDiff,
				).toBeLessThanOrEqual(1e-6)
			}
		}

		// (c) Live WebGPU adapter non-reassociation proof: computeExactSum(1.0, 2^-25).tail !== 0
		const { device } = await openPassDevice()
		const program = createWGSLProgram({
			name: 'probe.eftNonReassoc',
			entry: {
				name: 'main',
				size: [1, 1, 1],
				source: /* wgsl */ `
	let pair = computeExactSum(inputs[0], inputs[1]);
	outputs[0] = pair.head;
	outputs[1] = pair.tail;
`,
			},
			slots: {
				inputs: { access: 'read', element: 'f32' },
				outputs: { access: 'read_write', element: 'f32' },
			},
			uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
			uses: [WGSL_EFT],
		})
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		const inBuf = createPassBuffer(device, 16)
		const outBuf = createPassBuffer(device, 16)
		onTestFinished(async () => {
			await session.destroy()
			inBuf.destroy()
			outBuf.destroy()
			device.destroy()
		})
		const tinySubUlp = 2 ** -25
		device.queue.writeBuffer(inBuf, 0, Float32Array.of(1.0, tinySubUlp, 0, 0))
		const statement = await session.prepare(program)
		const batch = session.batch()
		batch.encode(
			statement.bind({
				inputs: { buffer: inBuf },
				outputs: { buffer: outBuf },
			}),
			{ count: 1 },
			[1, 1, 1],
		)
		const outBytes = batch.read(outBuf, 0, 16)
		await batch.execute()
		const eftOut = new Float32Array(await outBytes)
		expect(eftOut[0]).toBe(1.0)
		expect(eftOut[1]).toBe(tinySubUlp)
	})

	it.for([{ head: 32 }, { head: 48 }, { head: 64 }])(
		'matches strict mode and KernelBackward across attendBwd Fast64 at head=$head under subgroups on and off',
		async ({ head }) => {
			const hidden = head * 2
			const kv = head
			const ffn = hidden * 2
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				['model.layers.0.input_layernorm.weight', [hidden]],
				['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
				['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
				['model.layers.0.post_attention_layernorm.weight', [hidden]],
				['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
				['model.norm.weight', [hidden]],
			]
			const baseBytes = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const count = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, count), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 96,
						)
						return { name, dtype: 'F32' as const, shape, bytes: new Uint8Array(vals.buffer) }
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 2,
					num_key_value_heads: 1,
					num_hidden_layers: 1,
					max_position_embeddings: 256,
				}),
			)
			const [cpuOpts, strictOpts, fastOpts, sharedOpts] = await Promise.all([
				createBackboneOptions(baseBytes, 128),
				createBackboneOptions(baseBytes, 128),
				createBackboneOptions(baseBytes, 128),
				createBackboneOptions(baseBytes, 128),
			])
			await Promise.all([
				strictOpts.executor.destroy(),
				fastOpts.executor.destroy(),
				sharedOpts.executor.destroy(),
			])
			const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
			const [strictGpu, fastSubgroups, fastShared] = await Promise.all([
				createGraphicsBackward({
					context: { ...strictOpts.context, strict: true },
					weights: strictOpts.weights,
					languages: navigator.gpu.wgslLanguageFeatures,
				}),
				createGraphicsBackward({
					context: { ...fastOpts.context, strict: false },
					weights: fastOpts.weights,
					languages: navigator.gpu.wgslLanguageFeatures,
				}),
				createGraphicsBackward({
					context: { ...sharedOpts.context, strict: false },
					weights: sharedOpts.weights,
					features: { subgroups: false, f16: false },
				}),
			])
			onTestFinished(async () => {
				await Promise.all([
					strictGpu.destroy(),
					fastSubgroups.destroy(),
					fastShared.destroy(),
					cpu.destroy(),
					cpuOpts.executor.destroy(),
				])
			})
			const plan: TrainPlan = {
				mode: 'section',
				segment: 80,
				section: {
					layers: [0],
					targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output'],
				},
			}
			await cpu.configure(plan)
			await strictGpu.configure(plan)
			await fastSubgroups.configure(plan)
			await fastShared.configure(plan)
			const spans: readonly TokenSpan[] = [
				{
					tokens: Uint32Array.from({ length: 128 }, (_, i) => (i * 13 + 3) % 64),
					prompt: 8,
				},
				{
					tokens: Uint32Array.from({ length: 128 }, (_, i) => (i * 17 + 9) % 64),
					prompt: 12,
				},
			]
			await cpu.zero()
			await strictGpu.zero()
			await fastSubgroups.zero()
			await fastShared.zero()
			const cpuReads = await cpu.batch(spans)
			const strictReads = await strictGpu.batch(spans)
			const subReads = await fastSubgroups.batch(spans)
			const sharedReads = await fastShared.batch(spans)
			expect(subReads).toHaveLength(2)
			expect(sharedReads).toHaveLength(2)
			expect(Math.abs((subReads[0]?.loss ?? 0) - (cpuReads[0]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-4,
			)
			expect(Math.abs((sharedReads[0]?.loss ?? 0) - (cpuReads[0]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-4,
			)
			expect(Math.abs((subReads[1]?.loss ?? 0) - (strictReads[1]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-5,
			)
			const optStep: OptimizerStep = {
				step: 1,
				rate: 1e-2,
				decay: 0,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			}
			await cpu.step(optStep)
			await strictGpu.step(optStep)
			await fastSubgroups.step(optStep)
			await fastShared.step(optStep)
			const cpuSnap = await cpu.snapshot()
			const strictSnap = await strictGpu.snapshot()
			const subSnap = await fastSubgroups.snapshot()
			const sharedSnap = await fastShared.snapshot()
			expect(subSnap).toHaveLength(cpuSnap.length)
			expect(sharedSnap).toHaveLength(cpuSnap.length)
			cpuSnap.forEach((c, i) => {
				const st = requireValue(strictSnap[i], `strict snap[${i}]`)
				const su = requireValue(subSnap[i], `subgroups snap[${i}]`)
				const sh = requireValue(sharedSnap[i], `shared snap[${i}]`)
				expect(compareVectors(st.first, su.first).cosine).toBeGreaterThanOrEqual(0.99999)
				expect(compareVectors(st.first, su.first).maxDiff).toBeLessThanOrEqual(1e-5)
				expect(compareVectors(st.first, sh.first).cosine).toBeGreaterThanOrEqual(0.99999)
				expect(compareVectors(st.first, sh.first).maxDiff).toBeLessThanOrEqual(1e-5)
				expect(compareVectors(c.first, su.first).cosine).toBeGreaterThanOrEqual(0.99995)
				expect(compareVectors(c.first, su.first).maxDiff).toBeLessThanOrEqual(1e-4)
				expect(compareVectors(c.first, sh.first).cosine).toBeGreaterThanOrEqual(0.99995)
				expect(compareVectors(c.first, sh.first).maxDiff).toBeLessThanOrEqual(1e-4)
				expect(compareVectors(c.values, su.values).cosine).toBeGreaterThanOrEqual(0.99995)
				expect(compareVectors(c.values, sh.values).cosine).toBeGreaterThanOrEqual(0.99995)
				expect(compareVectors(st.values, su.values).cosine).toBeGreaterThanOrEqual(0.99995)
				expect(compareVectors(st.values, sh.values).cosine).toBeGreaterThanOrEqual(0.99995)
			})
		},
	)

	it('matches strict mode and KernelBackward across Q8_0 backward linear passes using wideMultiplyQ8_0 and tallTransposeQ8_0', async () => {
		const hidden = 256
		const kv = 128
		const ffn = 512
		const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
			['model.embed_tokens.weight', [264, hidden]],
			['model.layers.0.input_layernorm.weight', [hidden]],
			['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
			['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
			['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
			['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
			['model.layers.0.post_attention_layernorm.weight', [hidden]],
			['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
			['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
			['model.norm.weight', [hidden]],
		]
		const f32Base = importBase(
			buildFixtureSafetensors(
				specs.map(([name, shape], index) => {
					const count = shape.reduce((acc, dim) => acc * dim, 1)
					const vals = Float32Array.from(buildFixtureValues(index, count), (v) =>
						name.endsWith('norm.weight') ? 1 + v / 120 : v / 512,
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
				num_hidden_layers: 1,
				max_position_embeddings: 512,
			}),
		)
		const q8Base = quantizeBase(f32Base, 'Q8_0')
		const [cpuOpts, strictOpts, fastOpts] = await Promise.all([
			createBackboneOptions(q8Base, 256),
			createBackboneOptions(q8Base, 256),
			createBackboneOptions(q8Base, 256),
		])
		await Promise.all([strictOpts.executor.destroy(), fastOpts.executor.destroy()])
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const [strictGpu, fastGpu] = await Promise.all([
			createGraphicsBackward({
				context: { ...strictOpts.context, strict: true },
				weights: strictOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			}),
			createGraphicsBackward({
				context: { ...fastOpts.context, strict: false },
				weights: fastOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			}),
		])
		onTestFinished(async () => {
			await Promise.all([
				strictGpu.destroy(),
				fastGpu.destroy(),
				cpu.destroy(),
				cpuOpts.executor.destroy(),
			])
		})
		const plan: TrainPlan = {
			mode: 'adapter',
			segment: 256,
			adapter: {
				rank: 2,
				alpha: 4,
				targets: ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
				seed: 19,
			},
		}
		await cpu.configure(plan)
		await strictGpu.configure(plan)
		await fastGpu.configure(plan)
		const spans: readonly TokenSpan[] = Array.from({ length: 4 }, (_, b) => ({
			tokens: Uint32Array.from({ length: 256 }, (__, i) => (i * 23 + b * 11 + 3) % 64),
			prompt: 8,
		}))
		await cpu.zero()
		await strictGpu.zero()
		await fastGpu.zero()
		const cpuReads = await cpu.batch(spans)
		const strictReads = await strictGpu.batch(spans)
		const fastReads = await fastGpu.batch(spans)
		expect(fastReads).toHaveLength(4)
		spans.forEach((_, b) => {
			expect(Math.abs((fastReads[b]?.loss ?? 0) - (strictReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-5,
			)
			expect(Math.abs((fastReads[b]?.loss ?? 0) - (cpuReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-4,
			)
		})
		const optStep: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		await cpu.step(optStep)
		await strictGpu.step(optStep)
		await fastGpu.step(optStep)
		const cpuSnap = await cpu.snapshot()
		const strictSnap = await strictGpu.snapshot()
		const fastSnap = await fastGpu.snapshot()
		expect(fastSnap).toHaveLength(strictSnap.length)
		cpuSnap.forEach((c, i) => {
			const s = requireValue(strictSnap[i], `q8 strict snap[${i}]`)
			const f = requireValue(fastSnap[i], `q8 fast snap[${i}]`)
			expect(f.name).toBe(s.name)
			const sfGrad = compareVectors(s.first, f.first)
			expect(sfGrad.cosine, `${s.name} Q8_0 strict vs fast grad cos`).toBeGreaterThanOrEqual(
				0.99999,
			)
			expect(sfGrad.maxDiff, `${s.name} Q8_0 strict vs fast grad maxDiff`).toBeLessThanOrEqual(1e-5)
			const cfGrad = compareVectors(c.first, f.first)
			expect(cfGrad.cosine, `${s.name} Q8_0 cpu vs fast grad cos`).toBeGreaterThanOrEqual(0.9999)
			expect(cfGrad.maxDiff, `${s.name} Q8_0 cpu vs fast grad maxDiff`).toBeLessThanOrEqual(1e-4)
			const sf = compareVectors(s.values, f.values)
			expect(sf.cosine, `${s.name} Q8_0 strict vs fast cos`).toBeGreaterThanOrEqual(0.999)
			const cf = compareVectors(c.values, f.values)
			expect(cf.cosine, `${s.name} Q8_0 cpu vs fast cos`).toBeGreaterThanOrEqual(0.999)
		})
	})

	it('maintains 0-ULP strict backward determinism and multi-segment parity across dedicated layerKV/layerGrad and banked entry buffers on Llama and Qwen3.5', async () => {
		const llamaBase = buildTinyBase()
		const [cpuOpts, strictAOpts, strictBOpts, singleSegOpts] = await Promise.all([
			createBackboneOptions(llamaBase, 32),
			createBackboneOptions(llamaBase, 32),
			createBackboneOptions(llamaBase, 32),
			createBackboneOptions(llamaBase, 32),
		])
		const cpu = createKernelBackward(pickKernelBackwardOptions(cpuOpts))
		const [strictA, strictB, singleSeg] = await Promise.all([
			createGraphicsBackward({
				context: { ...strictAOpts.context, strict: true },
				weights: strictAOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			}),
			createGraphicsBackward({
				context: { ...strictBOpts.context, strict: true },
				weights: strictBOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			}),
			createGraphicsBackward({
				context: { ...singleSegOpts.context, strict: true },
				weights: singleSegOpts.weights,
				languages: navigator.gpu.wgslLanguageFeatures,
			}),
		])
		onTestFinished(async () => {
			await Promise.all([
				strictA.destroy(),
				strictB.destroy(),
				singleSeg.destroy(),
				cpu.destroy(),
				cpuOpts.executor.destroy(),
				strictAOpts.executor.destroy(),
				strictBOpts.executor.destroy(),
				singleSegOpts.executor.destroy(),
			])
		})
		const sectionTargets = [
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
		] as const
		const multiSegPlan: TrainPlan = {
			mode: 'section',
			segment: 8,
			section: { targets: sectionTargets },
		}
		const singleSegPlan: TrainPlan = {
			mode: 'section',
			segment: 32,
			section: { targets: sectionTargets },
		}
		await cpu.configure(multiSegPlan)
		await strictA.configure(multiSegPlan)
		await strictB.configure(multiSegPlan)
		await singleSeg.configure(singleSegPlan)
		const spans: readonly TokenSpan[] = [
			{ tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 17 + 3) % 264), prompt: 4 },
			{ tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 29 + 7) % 264), prompt: 4 },
		]
		await cpu.zero()
		await strictA.zero()
		await strictB.zero()
		await singleSeg.zero()
		const cpuReads = await cpu.batch(spans)
		const strictAReads = await strictA.batch(spans)
		const strictBReads = await strictB.batch(spans)
		const singleReads = await singleSeg.batch(spans)
		for (let b = 0; b < spans.length; b += 1) {
			expect(strictAReads[b]?.loss).toBe(strictBReads[b]?.loss)
			expect(
				Math.abs((strictAReads[b]?.loss ?? 0) - (singleReads[b]?.loss ?? 0)),
			).toBeLessThanOrEqual(1e-5)
			expect(Math.abs((strictAReads[b]?.loss ?? 0) - (cpuReads[b]?.loss ?? 0))).toBeLessThanOrEqual(
				1e-4,
			)
		}
		const optStep: OptimizerStep = {
			step: 1,
			rate: 1e-2,
			decay: 1e-2,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		const cpuNorm = await cpu.step(optStep)
		const strictANorm = await strictA.step(optStep)
		const strictBNorm = await strictB.step(optStep)
		const singleNorm = await singleSeg.step(optStep)
		expect(strictANorm).toBe(strictBNorm)
		expect(Math.abs(strictANorm - singleNorm)).toBeLessThanOrEqual(1e-4)
		expect(Math.abs(strictANorm - cpuNorm)).toBeLessThanOrEqual(1e-3)
		const cpuSnap = await cpu.snapshot()
		const strictASnap = await strictA.snapshot()
		const strictBSnap = await strictB.snapshot()
		const singleSnap = await singleSeg.snapshot()
		expect(snapshotsMatchBits(strictASnap, strictBSnap)).toBe(true)
		for (let i = 0; i < cpuSnap.length; i += 1) {
			const c = requireValue(cpuSnap[i], `llama cpu snap[${i}]`)
			const a = requireValue(strictASnap[i], `llama strictA snap[${i}]`)
			const s = requireValue(singleSnap[i], `llama singleSeg snap[${i}]`)
			expect(compareVectors(a.first, s.first).maxDiff).toBeLessThanOrEqual(1e-8)
			// AdamW step 1 amplifies ~1e-10 multi-segment Float32 grad noise near |g| ~ epsilon (1e-8) by ~rate/epsilon.
			expect(compareVectors(a.values, s.values).cosine).toBeGreaterThanOrEqual(0.999999)
			expect(compareVectors(a.values, s.values).maxDiff).toBeLessThanOrEqual(2e-4)
			expect(compareVectors(c.first, a.first).cosine).toBeGreaterThanOrEqual(0.9999)
			expect(compareVectors(c.values, a.values).cosine).toBeGreaterThanOrEqual(0.9999)
		}

		// Hybrid Qwen3.5 (gated + normed attention + DeltaNet) strict multi-segment parity.
		const hybridParity = await runBackwardParity(
			buildTinyHybridBase(23, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
			{
				mode: 'section',
				segment: 8,
				section: {
					layers: [0, 1, 2, 3],
					targets: [
						'attn_q',
						'attn_k',
						'attn_v',
						'attn_q_norm',
						'attn_k_norm',
						'attn_output',
						'attn_norm',
						'ffn_gate',
						'ffn_up',
						'ffn_down',
						'post_attention_norm',
						'output_norm',
					],
				},
			},
			{ tokens: Uint32Array.from({ length: 16 }, (_, i) => (i * 31 + 5) % 264), prompt: 4 },
			2,
			1e-2,
		)
		expect(hybridParity.maxLossDiff).toBeLessThanOrEqual(1e-4)
		expect(hybridParity.minCosine).toBeGreaterThanOrEqual(0.99995)
	})

	it('matches single-window and multi-window WebGPU AdamW step and clip parity across standard, cautious, and compensated modes', async () => {
		const { device } = await openPassDevice()
		const total = 2048
		const slabBytes = total * 4
		const initParams = Float32Array.from(
			{ length: total },
			(_, i) => Math.sin(i * 0.13 + 0.5) * 0.5,
		)
		const initGrads = Float32Array.from({ length: total }, (_, i) => Math.cos(i * 0.19 - 0.3) * 0.8)
		const initFirst = Float32Array.from({ length: total }, (_, i) => Math.sin(i * 0.07 - 0.2) * 0.1)
		const initSecond = Float32Array.from(
			{ length: total },
			(_, i) => 0.02 + Math.abs(Math.sin(i * 0.11)) * 0.05,
		)
		const initComp = Float32Array.from({ length: total }, (_, i) => ((i % 7) - 3) * 1e-7)
		const initScalars = new Float32Array(260)

		const bParams = createPassBuffer(device, slabBytes)
		const bGrads = createPassBuffer(device, slabBytes)
		const bFirst = createPassBuffer(device, slabBytes)
		const bSecond = createPassBuffer(device, slabBytes)
		const bScalars = createPassBuffer(device, initScalars.byteLength)
		const bComp = createPassBuffer(device, slabBytes)
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(async () => {
			await session.destroy()
			bParams.destroy()
			bGrads.destroy()
			bFirst.destroy()
			bSecond.destroy()
			bScalars.destroy()
			bComp.destroy()
			device.destroy()
		})

		const [sNorm, sReduce, sUpdate, sCount, sTally, sCautious, sUpdateComp, sCautiousComp] =
			await Promise.all([
				session.prepare(FORWARD_PROGRAMS.adamw.norm),
				session.prepare(FORWARD_PROGRAMS.adamw.reduce),
				session.prepare(FORWARD_PROGRAMS.adamw.update),
				session.prepare(FORWARD_PROGRAMS.adamw.count),
				session.prepare(FORWARD_PROGRAMS.adamw.tally),
				session.prepare(FORWARD_PROGRAMS.adamw.cautious),
				session.prepare(FORWARD_PROGRAMS.adamw.updateCompensated),
				session.prepare(FORWARD_PROGRAMS.adamw.cautiousCompensated),
			])
		const statementsByMode = new Map([
			[0, sNorm],
			[1, sReduce],
			[2, sUpdate],
			[3, sCount],
			[4, sTally],
			[5, sCautious],
			[6, sUpdateComp],
			[7, sCautiousComp],
		])
		const buffers = [bParams, bGrads, bFirst, bSecond, bScalars, bComp]
		const fullLimits = readDeviceLimits(device.limits)
		const tightLimits = { ...fullLimits, binding: 2048 }
		const slabBindings: readonly [
			{ readonly buffer: number; readonly offset: number; readonly size: number },
			{ readonly buffer: number; readonly offset: number; readonly size: number },
			{ readonly buffer: number; readonly offset: number; readonly size: number },
			{ readonly buffer: number; readonly offset: number; readonly size: number },
			{ readonly buffer: number; readonly offset: number; readonly size: number },
		] = [
			{ buffer: 0, offset: 0, size: bParams.size },
			{ buffer: 1, offset: 0, size: bGrads.size },
			{ buffer: 2, offset: 0, size: bFirst.size },
			{ buffer: 3, offset: 0, size: bSecond.size },
			{ buffer: 4, offset: 0, size: bScalars.size },
		]
		const compBinding = { buffer: 5, offset: 0, size: bComp.size }
		const variants: ReadonlyArray<{
			readonly label: string
			readonly cautious: boolean
			readonly compensated: boolean
			readonly clip: number
			readonly maxDiff: number
		}> = [
			{ label: 'standard-unclipped', cautious: false, compensated: false, clip: 0, maxDiff: 0 },
			{ label: 'standard-clipped', cautious: false, compensated: false, clip: 0.5, maxDiff: 1e-6 },
			{ label: 'cautious-clipped', cautious: true, compensated: false, clip: 0.5, maxDiff: 1e-6 },
			{ label: 'compensated-unclipped', cautious: false, compensated: true, clip: 0, maxDiff: 0 },
			{
				label: 'compensated-clipped',
				cautious: false,
				compensated: true,
				clip: 0.5,
				maxDiff: 1e-6,
			},
			{
				label: 'cautious-compensated-clipped',
				cautious: true,
				compensated: true,
				clip: 0.5,
				maxDiff: 1e-6,
			},
		]

		for (const variant of variants) {
			const update: OptimizerStep = {
				step: 3,
				rate: 1e-2,
				decay: 1e-2,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: variant.clip,
				cautious: variant.cautious,
				compensated: variant.compensated,
			}
			const slices = [
				{ offset: 0, length: 17, localStep: 2, cautious: variant.cautious },
				{
					offset: 17,
					length: total - 17,
					localStep: 3,
					rate: 5e-3,
					decay: 0,
					cautious: variant.cautious,
				},
			]
			const singlePasses = buildAdamWPasses(fullLimits, slabBindings, {
				total,
				update,
				gradScale: 0.75,
				...(variant.compensated ? { compensation: compBinding } : {}),
				slices,
			})
			const multiPasses = buildAdamWPasses(tightLimits, slabBindings, {
				total,
				update,
				gradScale: 0.75,
				...(variant.compensated ? { compensation: compBinding } : {}),
				slices,
			})
			expect(multiPasses.length).toBeGreaterThan(singlePasses.length)
			for (const pass of multiPasses) {
				for (const binding of pass.bindings) {
					expect(binding.size).toBeLessThanOrEqual(tightLimits.binding)
					expect(binding.offset % tightLimits.alignment).toBe(0)
				}
			}

			const results: Array<{
				readonly params: Float32Array
				readonly first: Float32Array
				readonly second: Float32Array
				readonly comp: Float32Array
				readonly scalars: Float32Array
			}> = []
			for (const passList of [singlePasses, multiPasses]) {
				device.queue.writeBuffer(bParams, 0, initParams)
				device.queue.writeBuffer(bGrads, 0, initGrads)
				device.queue.writeBuffer(bFirst, 0, initFirst)
				device.queue.writeBuffer(bSecond, 0, initSecond)
				device.queue.writeBuffer(bComp, 0, initComp)
				device.queue.writeBuffer(bScalars, 0, initScalars)
				const batch = session.batch()
				for (const pass of passList) {
					const mode = pass.parameters[0] ?? 0
					const stmt = requireValue(statementsByMode.get(mode), `adamw statement mode ${mode}`)
					batch.encode(
						stmt.bind(buildPassBuffers(stmt.program, pass.bindings, buffers)),
						buildPassValues(stmt.program.uniform.struct, pass.parameters),
						pass.groups,
					)
				}
				const outParams = batch.read(bParams, 0, slabBytes)
				const outFirst = batch.read(bFirst, 0, slabBytes)
				const outSecond = batch.read(bSecond, 0, slabBytes)
				const outComp = batch.read(bComp, 0, slabBytes)
				const outScalars = batch.read(bScalars, 0, 16)
				await batch.execute()
				results.push({
					params: new Float32Array(await outParams),
					first: new Float32Array(await outFirst),
					second: new Float32Array(await outSecond),
					comp: new Float32Array(await outComp),
					scalars: new Float32Array(await outScalars),
				})
			}

			const single = requireValue(results[0], `${variant.label} single`)
			const multi = requireValue(results[1], `${variant.label} multi`)
			expect(
				Math.abs((single.scalars[2] ?? 0) - (multi.scalars[2] ?? 0)),
				`${variant.label} normSq`,
			).toBeLessThanOrEqual(1e-4)
			expect(
				Math.abs((single.scalars[3] ?? 0) - (multi.scalars[3] ?? 0)),
				`${variant.label} clipScale`,
			).toBeLessThanOrEqual(1e-6)
			expect(
				compareVectors(single.params, multi.params).maxDiff,
				`${variant.label} params`,
			).toBeLessThanOrEqual(variant.maxDiff)
			expect(
				compareVectors(single.first, multi.first).maxDiff,
				`${variant.label} first`,
			).toBeLessThanOrEqual(variant.maxDiff)
			expect(
				compareVectors(single.second, multi.second).maxDiff,
				`${variant.label} second`,
			).toBeLessThanOrEqual(variant.maxDiff)
			expect(
				compareVectors(single.comp, multi.comp).maxDiff,
				`${variant.label} comp`,
			).toBeLessThanOrEqual(variant.maxDiff)
		}
	})
})
