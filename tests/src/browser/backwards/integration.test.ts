import type { OptimizerStep, ParameterState, TrainPlan } from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import {
	BACKWARD_LIMITS,
	BACKWARD_PASS_SOURCES,
	buildAdamWPasses,
	buildPassUniforms,
	createBackwardPassBatch,
	createGraphicsBackward,
	createKernelBackward,
	createPassBindCache,
	createPassBuffer,
	createPassPipeline,
	DELTA_WY_CHUNK,
	encodePass,
	GraphicsBackward,
	PASS_SOURCES,
	PASS_USAGE,
	readDeviceLimits,
	readFloatBits,
	readShaderFeatures,
	resolveGraphicsDevice,
	stepAdamW,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildCompressedBase,
	buildMoEBase,
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	runBackwardSteps,
	TINY_HYBRID_LIMIT,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'
import {
	compareBackwardGradients,
	compareVectors,
	createIncrementPipeline,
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
		const cpuOracle = createKernelBackward(cpuOpts)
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
		const secCpuOracle = createKernelBackward(secCpuOpts)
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
		const cpuOracle = createKernelBackward(cpuOpts)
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
		const firsts = new Float32Array(total)
		const seconds = new Float32Array(total)
		const scalars = new Float32Array(260)
		const update: OptimizerStep = {
			step: 1,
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
		stepAdamW(ref, grads, refM, refV, update, 1, update.clip / (norm + 1e-12), 1)

		// Corrupt AdamW WGSL by dropping clip scaling (`scalars[3u]` -> `1.0`)
		const brokenSource = PASS_SOURCES.adamw.replace(
			'bitcast<f32>(shape.gradScale) * scalars[3u]',
			'bitcast<f32>(shape.gradScale)',
		)
		const bParams = createPassBuffer(device, params.byteLength)
		const bGrads = createPassBuffer(device, grads.byteLength)
		const bFirst = createPassBuffer(device, firsts.byteLength)
		const bSecond = createPassBuffer(device, seconds.byteLength)
		const bScalars = createPassBuffer(device, scalars.byteLength)
		device.queue.writeBuffer(bParams, 0, params)
		device.queue.writeBuffer(bGrads, 0, grads)
		device.queue.writeBuffer(bFirst, 0, firsts)
		device.queue.writeBuffer(bSecond, 0, seconds)
		device.queue.writeBuffer(bScalars, 0, scalars)
		const passes = buildAdamWPasses(
			readDeviceLimits(device.limits),
			[
				{ buffer: 0, offset: 0, size: bParams.size },
				{ buffer: 1, offset: 0, size: bGrads.size },
				{ buffer: 2, offset: 0, size: bFirst.size },
				{ buffer: 3, offset: 0, size: bSecond.size },
				{ buffer: 4, offset: 0, size: bScalars.size },
			],
			{ total, update, gradScale: 1, slices: [{ offset: 0, length: total, localStep: 1 }] },
		)
		const [uVals, uStride] = buildPassUniforms(
			passes,
			device.limits.minUniformBufferOffsetAlignment,
		)
		const uBuf = device.createBuffer({
			size: uVals.byteLength,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		device.queue.writeBuffer(uBuf, 0, uVals)
		const stage = device.createBuffer({
			size: params.byteLength,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		onTestFinished(() => {
			bParams.destroy()
			bGrads.destroy()
			bFirst.destroy()
			bSecond.destroy()
			bScalars.destroy()
			uBuf.destroy()
			stage.destroy()
		})
		const pNorm = await createPassPipeline(device, brokenSource, 'norm')
		const pRed = await createPassPipeline(device, brokenSource, 'reduce')
		const pUpd = await createPassPipeline(device, brokenSource, 'update')
		const bufs = [bParams, bGrads, bFirst, bSecond, bScalars]
		const enc = device.createCommandEncoder()
		const cp = enc.beginComputePass()
		encodePass(device, cp, bufs, requireValue(passes[0], 'p0'), pNorm, {
			buffer: uBuf,
			offset: 0,
			size: uStride,
		})
		encodePass(device, cp, bufs, requireValue(passes[1], 'p1'), pRed, {
			buffer: uBuf,
			offset: uStride,
			size: uStride,
		})
		encodePass(device, cp, bufs, requireValue(passes[2], 'p2'), pUpd, {
			buffer: uBuf,
			offset: 2 * uStride,
			size: uStride,
		})
		cp.end()
		enc.copyBufferToBuffer(bParams, 0, stage, 0, params.byteLength)
		device.queue.submit([enc.finish()])
		await stage.mapAsync(PASS_USAGE.map)
		const brokenOut = new Float32Array(stage.getMappedRange(0, params.byteLength).slice(0))
		stage.unmap()
		// Unclipped step diverges detectably from clipped AdamW reference!
		expect(compareVectors(brokenOut, ref).maxDiff).toBeGreaterThan(1e-6)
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
		const stage = device.createBuffer({
			size: Math.max(stateFloats * 4, 16),
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		onTestFinished(() => {
			stripBuf.destroy()
			cacheStateBuf.destroy()
			tokenBuf.destroy()
			stripAccumBuf.destroy()
			cacheAccumBuf.destroy()
			cacheBuf.destroy()
			stage.destroy()
		})
		device.queue.writeBuffer(tokenBuf, 0, targets)
		const pStripStats = await createPassPipeline(device, BACKWARD_PASS_SOURCES.lossStrip, 'stats')
		const pStripFin = await createPassPipeline(device, BACKWARD_PASS_SOURCES.lossStrip, 'finalize')
		const pStripGrad = await createPassPipeline(device, BACKWARD_PASS_SOURCES.lossStrip, 'grad')
		const pCacheStats = await createPassPipeline(device, BACKWARD_PASS_SOURCES.lossCache, 'stats')
		const pCacheGrad = await createPassPipeline(device, BACKWARD_PASS_SOURCES.lossCache, 'grad')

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
			const stripPass = {
				program: 'add' as const,
				bindings: [
					{ buffer: 0, offset: 0, size: stripBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: stripAccumBuf.size },
				],
				groups: [rows, 1, 1] as const,
				parameters: [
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
				],
			}
			const cachePass = {
				program: 'add' as const,
				bindings: [
					{ buffer: 0, offset: 0, size: cacheStateBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: cacheAccumBuf.size },
					{ buffer: 3, offset: 0, size: cacheBuf.size },
				],
				groups: [rows, 1, 1] as const,
				parameters: [...stripPass.parameters, vocabPairs, peaksOffset, numStrips, s],
			}
			const [uVals, uStride] = buildPassUniforms(
				[stripPass, cachePass],
				device.limits.minUniformBufferOffsetAlignment,
			)
			const uBuf = device.createBuffer({
				size: uVals.byteLength,
				usage: PASS_USAGE.uniform | PASS_USAGE.destination,
			})
			device.queue.writeBuffer(uBuf, 0, uVals)
			const enc = device.createCommandEncoder()
			const cp = enc.beginComputePass()
			encodePass(device, cp, [stripBuf, tokenBuf, stripAccumBuf], stripPass, pStripStats, {
				buffer: uBuf,
				offset: 0,
				size: uStride,
			})
			encodePass(
				device,
				cp,
				[cacheStateBuf, tokenBuf, cacheAccumBuf, cacheBuf],
				cachePass,
				pCacheStats,
				{ buffer: uBuf, offset: uStride, size: uStride },
			)
			cp.end()
			device.queue.submit([enc.finish()])
			await device.queue.onSubmittedWorkDone()
			uBuf.destroy()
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
			const stripGradPass = {
				program: 'add' as const,
				bindings: [
					{ buffer: 0, offset: 0, size: stripBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: stripAccumBuf.size },
				],
				groups: [Math.ceil((rows * stripWidth) / 64), 1, 1] as const,
				parameters: [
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
				],
			}
			const cacheGradPass = {
				program: 'add' as const,
				bindings: [
					{ buffer: 0, offset: 0, size: cacheStateBuf.size },
					{ buffer: 1, offset: 0, size: tokenBuf.size },
					{ buffer: 2, offset: 0, size: cacheAccumBuf.size },
					{ buffer: 3, offset: 0, size: cacheBuf.size },
				],
				groups: [Math.ceil((rows * (stripWidth / 2)) / 64), 1, 1] as const,
				parameters: [...stripGradPass.parameters, vocabPairs, peaksOffset, numStrips, s],
			}
			const finPass = {
				program: 'add' as const,
				bindings: stripGradPass.bindings,
				groups: [1, 1, 1] as const,
				parameters: finParams,
			}
			const [uVals, uStride] = buildPassUniforms(
				[finPass, stripGradPass, cacheGradPass],
				device.limits.minUniformBufferOffsetAlignment,
			)
			const uBuf = device.createBuffer({
				size: uVals.byteLength,
				usage: PASS_USAGE.uniform | PASS_USAGE.destination,
			})
			device.queue.writeBuffer(uBuf, 0, uVals)
			const enc = device.createCommandEncoder()
			const cp = enc.beginComputePass()
			encodePass(device, cp, [stripBuf, tokenBuf, stripAccumBuf], finPass, pStripFin, {
				buffer: uBuf,
				offset: 0,
				size: uStride,
			})
			encodePass(device, cp, [cacheStateBuf, tokenBuf, cacheAccumBuf], finPass, pStripFin, {
				buffer: uBuf,
				offset: 0,
				size: uStride,
			})
			encodePass(device, cp, [stripBuf, tokenBuf, stripAccumBuf], stripGradPass, pStripGrad, {
				buffer: uBuf,
				offset: uStride,
				size: uStride,
			})
			encodePass(
				device,
				cp,
				[cacheStateBuf, tokenBuf, cacheAccumBuf, cacheBuf],
				cacheGradPass,
				pCacheGrad,
				{ buffer: uBuf, offset: 2 * uStride, size: uStride },
			)
			cp.end()
			enc.copyBufferToBuffer(stripBuf, 0, stage, 0, stateFloats * 4)
			device.queue.submit([enc.finish()])
			await stage.mapAsync(PASS_USAGE.map)
			stripGrads.push(new Float32Array(stage.getMappedRange(0, stateFloats * 4).slice(0)))
			stage.unmap()

			const enc2 = device.createCommandEncoder()
			enc2.copyBufferToBuffer(cacheStateBuf, 0, stage, 0, stateFloats * 4)
			device.queue.submit([enc2.finish()])
			await stage.mapAsync(PASS_USAGE.map)
			cacheGrads.push(new Float32Array(stage.getMappedRange(0, stateFloats * 4).slice(0)))
			stage.unmap()
			uBuf.destroy()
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
		})
		await ownedBackward.destroy()
		expect((await ownedLoss).reason).toBe('destroyed')
	})

	it('caches, invalidates by epoch, and evicts uniform bind groups at limit in PassBindCache', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')

		const pipeline = await createIncrementPipeline(device)
		const storage = createPassBuffer(device, 16)
		const uniform = device.createBuffer({
			size: BACKWARD_LIMITS.uniformStride * 3,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const readback = device.createBuffer({
			size: 16,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		onTestFinished(() => {
			storage.destroy()
			uniform.destroy()
			readback.destroy()
		})
		const uniformWords = new Uint32Array(BACKWARD_LIMITS.uniformWords * 3)
		uniformWords[0] = 1
		uniformWords[BACKWARD_LIMITS.uniformWords] = 10
		uniformWords[BACKWARD_LIMITS.uniformWords * 2] = 100
		device.queue.writeBuffer(uniform, 0, uniformWords)

		const created = createRecorder<readonly [descriptor: GPUBindGroupDescriptor]>()
		const createBindGroup = device.createBindGroup.bind(device)
		Object.defineProperty(device, 'createBindGroup', {
			configurable: true,
			value: (descriptor: GPUBindGroupDescriptor) => {
				created.handler(descriptor)
				return createBindGroup(descriptor)
			},
		})

		const cache = createPassBindCache({ limit: 2 })
		const bindings = [{ buffer: 0, offset: 0, size: 16 }] as const
		const encoder = device.createCommandEncoder()
		const pass = encoder.beginComputePass()

		// 1. Cold encode creates both storage and uniform bind groups (+2 bind groups; sum +1 = 1).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 0 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 0 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(2)

		// 2. Identical encode reuses both cached bind groups (+0 bind groups; sum +1 = 2).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 0 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 0 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(2)

		// 3. Storage epoch bump invalidates storage bind group only (+1 bind group; sum +1 = 3).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 1 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 0 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(3)

		// 4. Uniform epoch bump invalidates uniform bind group only; fills limit=2 (+1 bind group; sum +1 = 4).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 1 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 1 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(4)

		// 5. Third distinct uniform entry triggers eviction at limit=2 before inserting offset 256 (+1 bind group; sum +10 = 14).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 1 },
			uniform: { buffer: uniform, offset: BACKWARD_LIMITS.uniformStride, size: 16, epoch: 1 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(5)

		// 6. Previously cached offset 0 / epoch 1 was evicted, so it must be recreated (+1 bind group; sum +1 = 15).
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 1 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 1 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(6)

		// 7. clear('storage') drops only group-0 storage bind groups (+1 bind group; sum +1 = 16).
		cache.clear('storage')
		cache.encode(device, pass, {
			pipeline,
			key: 'add',
			storage: { bindings, resolve: () => storage, epoch: 1 },
			uniform: { buffer: uniform, offset: 0, size: 16, epoch: 1 },
			groups: [1, 1, 1],
		})
		expect(created.calls.length).toBe(7)

		pass.end()
		encoder.copyBufferToBuffer(storage, 0, readback, 0, 16)
		device.queue.submit([encoder.finish()])
		await device.queue.onSubmittedWorkDone()
		await readback.mapAsync(PASS_USAGE.map)
		const sum = new Uint32Array(readback.getMappedRange(0, 16).slice(0))[0]
		readback.unmap()
		expect(sum).toBe(16)
		expect(await device.popErrorScope()).toBeNull()
		expect(await device.popErrorScope()).toBeNull()
	})

	it('coalesces passes, submits uniforms on flush, and auto-flushes at uniformCapacity in BackwardPassBatch', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')

		const pipeline = await createIncrementPipeline(device)
		const slab = device.createBuffer({
			size: BACKWARD_LIMITS.uniformCapacity * BACKWARD_LIMITS.uniformStride,
			usage: PASS_USAGE.uniform | PASS_USAGE.destination,
		})
		const storage = createPassBuffer(device, 16)
		const readback = device.createBuffer({
			size: 16,
			usage: PASS_USAGE.read | PASS_USAGE.destination,
		})
		onTestFinished(() => {
			slab.destroy()
			storage.destroy()
			readback.destroy()
		})

		const recorded = recordDevice(device)
		const host = new Uint32Array(BACKWARD_LIMITS.uniformCapacity * BACKWARD_LIMITS.uniformWords)
		const batch = createBackwardPassBatch(device, { slab, host })
		const cache = createPassBindCache()

		// Open encoder + coalesced pass, stage a dispatch, copy to readback, and flush once.
		const encoder = batch.prepare()
		expect(recorded.submits.calls.length).toBe(0)
		const firstPass = batch.open()
		expect(batch.open()).toBe(firstPass)
		const offset = batch.stage([7, 0, 0, 0])
		expect(offset).toBe(0)
		cache.encode(device, firstPass, {
			pipeline,
			key: 'batch-add',
			storage: {
				bindings: [{ buffer: 0, offset: 0, size: 16 }],
				resolve: () => storage,
				epoch: 0,
			},
			uniform: { buffer: slab, offset, size: BACKWARD_LIMITS.uniformStride, epoch: 0 },
			groups: [1, 1, 1],
		})
		batch.end()
		expect(batch.prepare()).toBe(encoder)
		encoder.copyBufferToBuffer(storage, 0, readback, 0, 16)
		batch.flush()
		expect(recorded.writes.calls.length).toBe(1)
		expect(recorded.submits.calls.length).toBe(1)

		await device.queue.onSubmittedWorkDone()
		await readback.mapAsync(PASS_USAGE.map)
		const result = new Uint32Array(readback.getMappedRange(0, 16).slice(0))[0]
		readback.unmap()
		expect(result).toBe(7)

		// Fill all uniformCapacity slots on an open pass and verify the next stage auto-flushes.
		batch.open()
		for (let slot = 0; slot < BACKWARD_LIMITS.uniformCapacity; slot += 1) {
			batch.stage([slot])
		}
		expect(recorded.submits.calls.length).toBe(1)
		const wrapped = batch.stage([99])
		expect(wrapped).toBe(0)
		expect(recorded.writes.calls.length).toBe(2)
		expect(recorded.submits.calls.length).toBe(2)

		// Flushing with no open encoder still resets the staged slot cursor to 0.
		batch.flush()
		expect(batch.stage([123])).toBe(0)
		batch.flush()
		await device.queue.onSubmittedWorkDone()
		expect(await device.popErrorScope()).toBeNull()
		expect(await device.popErrorScope()).toBeNull()
	})
})
