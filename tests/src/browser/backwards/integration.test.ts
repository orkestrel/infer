import { createWGSLProgram, createWGSLSession, WGSL_USAGE } from '@orkestrel/wgsl'
import type { OptimizerStep, ParameterState, TrainPlan } from '@src/core'
import { requireValue } from '@orkestrel/test'
import {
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
	buildTokenizerJSON,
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
		expect(hybridParity.maxLossDiff).toBeLessThanOrEqual(1e-4)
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
		onTestFinished(() => backward.destroy())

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
		onTestFinished(() => device.destroy())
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
			buildTokenizerJSON(),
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
				buildTokenizerJSON(),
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
		onTestFinished(() => backward.destroy())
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

	it('matches lossStrip through shifted f16 lossCache across multiple strips', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const rows = 4
		const stripWidth = 32
		const numStrips = 2
		const vocab = stripWidth * numStrips
		const vocabPairs = vocab / 2
		const gradScale = 1 / rows
		const targets = Uint32Array.of(5, 37, 19, 61)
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
		const cacheBuf = createPassBuffer(device, rows * vocabPairs * 4)
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(async () => {
			await session.destroy()
			stripBuf.destroy()
			cacheStateBuf.destroy()
			tokenBuf.destroy()
			stripAccumBuf.destroy()
			cacheAccumBuf.destroy()
			cacheBuf.destroy()
		})
		device.queue.writeBuffer(tokenBuf, 0, targets)
		const [sStripStats, sStripFin, sStripGrad, sCacheStats, sCacheGrad] = await Promise.all([
			session.prepare(BACKWARD_PROGRAMS.lossStrip.stats),
			session.prepare(BACKWARD_PROGRAMS.lossStrip.finalize),
			session.prepare(BACKWARD_PROGRAMS.lossStrip.grad),
			session.prepare(BACKWARD_PROGRAMS.lossCache.stats),
			session.prepare(BACKWARD_PROGRAMS.lossCache.grad),
		])

		const stripGrads: Float32Array[] = []
		const cacheGrads: Float32Array[] = []
		const statsOffset = 260
		const logprobsOffset = 260 + rows * 3
		const peaksOffset = 260 + rows * 4

		// Pass 1: run both strips on lossStrip and lossCache
		for (let s = 0; s < numStrips; s += 1) {
			const stripData = new Float32Array(stateFloats)
			for (let r = 0; r < rows; r += 1) {
				stripData.set(
					allLogits.subarray(r * vocab + s * stripWidth, r * vocab + (s + 1) * stripWidth),
					r * stripWidth,
				)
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
				stripWidth,
				s * stripWidth,
				s === 0 ? 1 : 0,
				readFloatBits(gradScale),
			]
			const cacheBindings = [
				{ buffer: 0, offset: 0, size: cacheStateBuf.size },
				{ buffer: 1, offset: 0, size: tokenBuf.size },
				{ buffer: 2, offset: 0, size: cacheAccumBuf.size },
				{ buffer: 3, offset: 0, size: cacheBuf.size },
			] as const
			const cacheParams = [...stripParams, vocabPairs, peaksOffset, numStrips, s]
			const batch = session.batch()
			batch.encode(
				sStripStats.bind(
					buildPassBuffers(sStripStats.program, stripBindings, [stripBuf, tokenBuf, stripAccumBuf]),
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

		// Pass 2: finalize + compute dZ on both strips (lossCache skips reloading logits!)
		for (let s = 0; s < numStrips; s += 1) {
			const stripData = new Float32Array(stateFloats)
			for (let r = 0; r < rows; r += 1) {
				stripData.set(
					allLogits.subarray(r * vocab + s * stripWidth, r * vocab + (s + 1) * stripWidth),
					r * stripWidth,
				)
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
				stripWidth,
				0,
				0,
				readFloatBits(gradScale),
			]
			const stripGradParams = [
				0,
				0,
				statsOffset,
				logprobsOffset,
				0,
				rows,
				stripWidth,
				s * stripWidth,
				0,
				readFloatBits(gradScale),
			]
			const cacheGradParams = [...stripGradParams, vocabPairs, peaksOffset, numStrips, s]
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
					buildPassBuffers(sStripGrad.program, stripBindings, [stripBuf, tokenBuf, stripAccumBuf]),
				),
				buildPassValues(sStripGrad.program.uniform.struct, stripGradParams),
				[Math.ceil((rows * stripWidth) / 64), 1, 1],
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
				[Math.ceil((rows * (stripWidth / 2)) / 64), 1, 1],
			)
			const stripBytes = batch.read(stripBuf, 0, stateFloats * 4)
			const cacheBytes = batch.read(cacheStateBuf, 0, stateFloats * 4)
			await batch.execute()
			stripGrads.push(new Float32Array(await stripBytes))
			cacheGrads.push(new Float32Array(await cacheBytes))
		}

		for (let s = 0; s < numStrips; s += 1) {
			const cmp = compareVectors(
				requireValue(cacheGrads[s], 'cached grad strip'),
				requireValue(stripGrads[s], 'exact grad strip'),
			)
			expect(cmp.cosine).toBeGreaterThanOrEqual(0.99999)
			expect(cmp.maxDiff).toBeLessThanOrEqual(5e-4)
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
		onTestFinished(() => f16Device.destroy())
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
		onTestFinished(() => probe.destroy())
		const encoder = borrowed.createCommandEncoder()
		encoder.clearBuffer(probe, 0, 64)
		borrowed.queue.submit([encoder.finish()])
		await borrowed.queue.onSubmittedWorkDone()
		expect(await borrowed.popErrorScope()).toBeNull()
		expect(await borrowed.popErrorScope()).toBeNull()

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
		onTestFinished(() => rawDevice.destroy())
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
		onTestFinished(() => capped.destroy())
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
})
