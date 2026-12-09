import type { DiffuserOptions, DiffuserProgress, DiffuserSchedule } from '@src/core'
import { createPNGDecoder, createPNGEncoder, isImageError } from '@orkestrel/image'
import { captureError, requireValue } from '@orkestrel/test'
import {
	CLIPTokenizer,
	compileKernel,
	computeDiffuserNoiseScale,
	createDiffuser,
	createDiffuserAdapter,
	DIFFUSER_BAND_ROWS,
	DIFFUSER_NOISE_STREAM,
	DIFFUSER_STEP_STREAM,
	Diffuser,
	isDiffuser,
	isDiffuserLatent,
	isInferError,
	loadDiffuserSource,
	MemorySource,
	packDiffuserWeights,
	prepareDiffuserImage,
	prepareDiffuserMask,
	readDiffuserComponent,
	readDiffuserSafetensors,
	resolveDiffuserSchedule,
	sampleDiffuserNoise,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDiffuserEncoderBundle,
	buildDiffuserFixture,
	buildDiffuserLoRASafetensors,
	buildDiffuserTensorData,
	buildFixtureSafetensors,
	buildSyntheticMask,
	buildSyntheticRaster,
	computeReferenceCLIP,
	computeReferenceUNet,
	computeReferenceVAE,
	computeReferenceVAEEncoder,
	convertNCHWToRGB,
	transposeSequenceToNCHW,
} from '../../../setup.js'

describe('Diffuser', () => {
	it('matches the FP64 NCHW reference oracle and WASM/TS bit-parity on CFG sd1 across HF, sharded, and GGUF sources', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F16', 11)
		const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')
		const fastModule = requireValue(compileKernel(false, false), 'fast SIMD kernel')
		const prompt = 'a red apple'
		const negative = 'cat'
		const seed = 42
		const side = 32
		const latentSide = side / 8
		const latentPixels = latentSide * latentSide
		const latentCount = latentPixels * bundle.architecture.unet.channels
		const guidance = bundle.architecture.schedule.guidance
		const schedule = resolveDiffuserSchedule(bundle.architecture, { prompt, steps: 2 })

		const [hfLoaded, shardedLoaded, ggufLoaded] = await Promise.all([
			loadDiffuserSource(bundle.source, 64, true),
			loadDiffuserSource(bundle.sharded, 64, true),
			loadDiffuserSource(new MemorySource(bundle.gguf), 64, true),
		])
		const [context, weights, digest, tokOptions] = hfLoaded
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sd1 tokenizer options'))

		// Independent FP64 NCHW reference execution matching the CFG denoising trajectory.
		const condRef = computeReferenceCLIP(
			tokenizer.encode(prompt),
			bundle.architecture.clip,
			bundle.weights.clip,
		)
		const uncondRef = computeReferenceCLIP(
			tokenizer.encode(negative),
			bundle.architecture.clip,
			bundle.weights.clip,
		)
		const initNoiseNHWC = sampleDiffuserNoise(latentCount, seed, 0, DIFFUSER_NOISE_STREAM)
		const initLatentNCHW = transposeSequenceToNCHW(
			Float64Array.from(initNoiseNHWC, (v) => v * schedule.scale),
			bundle.architecture.unet.channels,
			latentPixels,
		)
		const finalRefLatent = schedule.steps.reduce<Float64Array>((current, step) => {
			const scaled = Float64Array.from(current, (v) => v * step.input)
			const uncondPred = computeReferenceUNet(
				scaled,
				latentSide,
				latentSide,
				step.timestep,
				uncondRef,
				bundle.architecture.clip.length,
				bundle.architecture.unet,
				bundle.weights.unet,
				guidance,
			)
			const condPred = computeReferenceUNet(
				scaled,
				latentSide,
				latentSide,
				step.timestep,
				condRef,
				bundle.architecture.clip.length,
				bundle.architecture.unet,
				bundle.weights.unet,
				guidance,
			)
			return Float64Array.from(current, (x, idx) => {
				const u = uncondPred[idx] ?? 0
				const c = condPred[idx] ?? 0
				return step.state * x + step.output * (u + guidance * (c - u))
			})
		}, initLatentNCHW)
		const vaeRef = computeReferenceVAE(
			finalRefLatent,
			latentSide,
			latentSide,
			bundle.architecture.vae,
			bundle.weights.vae,
		)
		const refRGB = convertNCHWToRGB(vaeRef, side, side, false)

		const wasmDiffuser = new Diffuser({
			context: { ...context, module: wasmModule },
			weights,
			tokenizer,
			digest,
		})
		const tsDiffuser = new Diffuser({
			context,
			weights,
			tokenizer,
			digest,
		})
		const fastDiffuser = new Diffuser({
			context: { ...context, strict: false, module: fastModule },
			weights,
			tokenizer,
			digest,
		})
		const shardedDiffuser = new Diffuser({
			context: { ...shardedLoaded[0], module: wasmModule },
			weights: shardedLoaded[1],
			tokenizer,
			digest: shardedLoaded[2],
		})
		const ggufDiffuser = new Diffuser({
			context: { ...ggufLoaded[0], module: wasmModule },
			weights: ggufLoaded[1],
			tokenizer,
			digest: ggufLoaded[2],
		})
		onTestFinished(async () => {
			await Promise.all([
				wasmDiffuser.destroy(),
				tsDiffuser.destroy(),
				fastDiffuser.destroy(),
				shardedDiffuser.destroy(),
				ggufDiffuser.destroy(),
			])
		})

		expect(isDiffuser(wasmDiffuser)).toBe(true)
		expect(wasmDiffuser.architecture).toStrictEqual(context.architecture)
		expect(wasmDiffuser.digest).toBe(digest)
		expect(wasmDiffuser.strict).toBe(true)
		expect(wasmDiffuser.limit).toBe(64)

		const request = { prompt, negative, width: side, height: side, steps: 2, seed }
		const [wasmRes, tsRes, fastRes, shardedRes, ggufRes] = await Promise.all([
			wasmDiffuser.generate(request),
			tsDiffuser.generate(request),
			fastDiffuser.generate(request),
			shardedDiffuser.generate(request),
			ggufDiffuser.generate(request),
		])

		expect(wasmRes.seed).toBe(seed)
		expect(wasmRes.steps).toBe(2)
		expect(wasmRes.raster.width).toBe(side)
		expect(wasmRes.raster.height).toBe(side)
		expect(Array.from(wasmRes.raster.samples)).toStrictEqual(Array.from(tsRes.raster.samples))
		expect(Array.from(shardedRes.raster.samples)).toStrictEqual(Array.from(wasmRes.raster.samples))
		expect(Array.from(ggufRes.raster.samples)).toStrictEqual(Array.from(wasmRes.raster.samples))

		const refDiffs = Array.from(wasmRes.raster.samples, (v, i) => Math.abs(v - (refRGB[i] ?? 0)))
		expect(Math.max(...refDiffs)).toBeLessThanOrEqual(1)
		const exactRatio = refDiffs.filter((d) => d === 0).length / refDiffs.length
		expect(exactRatio).toBeGreaterThanOrEqual(0.995)

		const fastDiffs = Array.from(fastRes.raster.samples, (v, i) => Math.abs(v - (refRGB[i] ?? 0)))
		expect(Math.max(...fastDiffs)).toBeLessThanOrEqual(1)
	})

	it.for([
		{
			label: 'sd2 HF 32x32',
			variant: 'sd2' as const,
			container: 'hf' as const,
			side: 32,
			steps: 2,
		},
		{
			label: 'sd2 GGUF 32x32',
			variant: 'sd2' as const,
			container: 'gguf' as const,
			side: 32,
			steps: 2,
		},
		{
			label: 'lcm HF 32x32',
			variant: 'lcm' as const,
			container: 'hf' as const,
			side: 32,
			steps: 2,
		},
		{
			label: 'lcm GGUF 32x32',
			variant: 'lcm' as const,
			container: 'gguf' as const,
			side: 32,
			steps: 2,
		},
		{
			label: 'sdxs HF 32x32',
			variant: 'sdxs' as const,
			container: 'hf' as const,
			side: 32,
			steps: 1,
		},
		{
			label: 'sdxs GGUF 32x32',
			variant: 'sdxs' as const,
			container: 'gguf' as const,
			side: 32,
			steps: 1,
		},
		{
			label: 'sdxs HF 64x64',
			variant: 'sdxs' as const,
			container: 'hf' as const,
			side: 64,
			steps: 1,
		},
	] as const)(
		'matches the FP64 NCHW reference oracle and WASM/TS bit-parity on $label',
		async ({ variant, container, side, steps }) => {
			const bundle = buildDiffuserFixture(variant, 'F16', 19)
			const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')
			const sourceMap = { hf: bundle.source, gguf: new MemorySource(bundle.gguf) } as const
			const [context, weights, digest, tokOptions] = await loadDiffuserSource(
				sourceMap[container],
				64,
				true,
			)
			const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'variant tokenizer options'))
			const prompt = 'a red apple'
			const seed = 77
			const latentSide = side / 8
			const latentPixels = latentSide * latentSide
			const latentCount = latentPixels * bundle.architecture.unet.channels
			const guidance = bundle.architecture.schedule.guidance
			const schedule = resolveDiffuserSchedule(bundle.architecture, { prompt, steps })

			const condRef = computeReferenceCLIP(
				tokenizer.encode(prompt),
				bundle.architecture.clip,
				bundle.weights.clip,
			)
			const initNoiseNHWC = sampleDiffuserNoise(latentCount, seed, 0, DIFFUSER_NOISE_STREAM)
			const initLatentNCHW = transposeSequenceToNCHW(
				Float64Array.from(initNoiseNHWC, (v) => v * schedule.scale),
				bundle.architecture.unet.channels,
				latentPixels,
			)
			const finalRefLatent = schedule.steps.reduce<Float64Array>((current, step, index) => {
				const scaled = Float64Array.from(current, (v) => v * step.input)
				const pred = computeReferenceUNet(
					scaled,
					latentSide,
					latentSide,
					step.timestep,
					condRef,
					bundle.architecture.clip.length,
					bundle.architecture.unet,
					bundle.weights.unet,
					guidance,
				)
				const stepNoiseNCHW = transposeSequenceToNCHW(
					Float64Array.from(
						sampleDiffuserNoise(latentCount, seed, index + 1, DIFFUSER_STEP_STREAM),
					),
					bundle.architecture.unet.channels,
					latentPixels,
				)
				return Float64Array.from(
					current,
					(x, idx) =>
						step.state * x +
						step.output * (pred[idx] ?? 0) +
						step.noise * (stepNoiseNCHW[idx] ?? 0),
				)
			}, initLatentNCHW)
			const vaeRef = computeReferenceVAE(
				finalRefLatent,
				latentSide,
				latentSide,
				bundle.architecture.vae,
				bundle.weights.vae,
			)
			const refRGB = convertNCHWToRGB(vaeRef, side, side, bundle.architecture.vae.tiny === true)

			const wasmDiffuser = new Diffuser({
				context: { ...context, module: wasmModule },
				weights,
				tokenizer,
				digest,
			})
			const tsDiffuser = new Diffuser({
				context,
				weights,
				tokenizer,
				digest,
			})
			onTestFinished(async () => {
				await Promise.all([wasmDiffuser.destroy(), tsDiffuser.destroy()])
			})

			const request = { prompt, width: side, height: side, steps, guidance, seed }
			const [wasmRes, tsRes] = await Promise.all([
				wasmDiffuser.generate(request),
				tsDiffuser.generate(request),
			])
			const wasmVsTs = Array.from(wasmRes.raster.samples, (v, i) =>
				Math.abs(v - (tsRes.raster.samples[i] ?? 0)),
			)
			expect(Math.max(...wasmVsTs)).toBeLessThanOrEqual(1)
			expect(wasmVsTs.filter((d) => d === 0).length / wasmVsTs.length).toBeGreaterThanOrEqual(0.999)
			const diffs = Array.from(wasmRes.raster.samples, (v, i) => Math.abs(v - (refRGB[i] ?? 0)))
			expect(Math.max(...diffs)).toBeLessThanOrEqual(1)
			const exactRatio = diffs.filter((d) => d === 0).length / diffs.length
			expect(exactRatio).toBeGreaterThanOrEqual(0.995)
		},
	)

	it.for(['F32', 'F16', 'BF16', 'Q8_0', 'Q4_K'] as const)(
		'matches WASM SIMD, TS fallback, and FP64 reference oracle across %s GGUF weights',
		async (format) => {
			const bundle = buildDiffuserFixture('sd1', format, 31)
			const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')
			const [context, weights, digest, tokOptions] = await loadDiffuserSource(
				new MemorySource(bundle.gguf),
				64,
				true,
			)
			const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'gguf tokenizer options'))
			const wasmDiffuser = new Diffuser({
				context: { ...context, module: wasmModule },
				weights,
				tokenizer,
				digest,
			})
			const tsDiffuser = new Diffuser({
				context,
				weights,
				tokenizer,
				digest,
			})
			onTestFinished(async () => {
				await Promise.all([wasmDiffuser.destroy(), tsDiffuser.destroy()])
			})
			const request = {
				prompt: 'a red apple',
				width: 32,
				height: 32,
				steps: 1,
				guidance: 1,
				seed: 9,
			}
			const [wasmRes, tsRes] = await Promise.all([
				wasmDiffuser.generate(request),
				tsDiffuser.generate(request),
			])
			expect(wasmRes.raster.samples).toHaveLength(32 * 32 * 3)
			const wasmVsTs = Array.from(wasmRes.raster.samples, (v, i) =>
				Math.abs(v - (tsRes.raster.samples[i] ?? 0)),
			)
			expect(Math.max(...wasmVsTs)).toBeLessThanOrEqual(1)
			expect(wasmVsTs.filter((d) => d === 0).length / wasmVsTs.length).toBeGreaterThanOrEqual(0.999)

			const schedule = resolveDiffuserSchedule(bundle.architecture, {
				prompt: request.prompt,
				steps: 1,
			})
			const condRef = computeReferenceCLIP(
				tokenizer.encode(request.prompt),
				bundle.architecture.clip,
				bundle.weights.clip,
			)
			const initLatent = transposeSequenceToNCHW(
				Float64Array.from(
					sampleDiffuserNoise(4 * 4 * 4, request.seed, 0, DIFFUSER_NOISE_STREAM),
					(v) => v * schedule.scale,
				),
				4,
				16,
			)
			const step0 = schedule.steps[0] ?? { timestep: 999, input: 1, state: 1, output: 0, noise: 0 }
			const predRef = computeReferenceUNet(
				Float64Array.from(initLatent, (v) => v * step0.input),
				4,
				4,
				step0.timestep,
				condRef,
				bundle.architecture.clip.length,
				bundle.architecture.unet,
				bundle.weights.unet,
				1,
			)
			const nextRef = Float64Array.from(
				initLatent,
				(x, i) => step0.state * x + step0.output * (predRef[i] ?? 0),
			)
			const refRGB = convertNCHWToRGB(
				computeReferenceVAE(nextRef, 4, 4, bundle.architecture.vae, bundle.weights.vae),
				32,
				32,
				false,
			)
			const diffs = Array.from(wasmRes.raster.samples, (v, i) => Math.abs(v - (refRGB[i] ?? 0)))
			expect(Math.max(...diffs)).toBeLessThanOrEqual(1)
			const exactRatio = diffs.filter((d) => d === 0).length / diffs.length
			expect(exactRatio).toBeGreaterThanOrEqual(0.99)
		},
	)

	it.for(['F32', 'F16', 'BF16'] as const)(
		'matches F32, F16, and BF16 HF safetensors identically for seeded weights (%s)',
		async (format) => {
			const baseline = buildDiffuserFixture('sdxs', 'F32', 23)
			const bundle = buildDiffuserFixture('sdxs', format, 23)
			const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')
			const [baseCtx, baseW, baseDigest, baseTok] = await loadDiffuserSource(
				baseline.source,
				32,
				true,
			)
			const [ctx, weights, digest, tok] = await loadDiffuserSource(bundle.source, 32, true)
			const tokenizer = new CLIPTokenizer(requireValue(tok ?? baseTok, 'sdxs tokenizer options'))
			const refDiffuser = new Diffuser({
				context: { ...baseCtx, module: wasmModule },
				weights: baseW,
				tokenizer,
				digest: baseDigest,
			})
			const curDiffuser = new Diffuser({
				context: { ...ctx, module: wasmModule },
				weights,
				tokenizer,
				digest,
			})
			onTestFinished(async () => {
				await Promise.all([refDiffuser.destroy(), curDiffuser.destroy()])
			})
			const req = { prompt: 'a red apple', width: 32, height: 32, steps: 1, seed: 13 }
			const [refRes, curRes] = await Promise.all([
				refDiffuser.generate(req),
				curDiffuser.generate(req),
			])
			expect(Array.from(curRes.raster.samples)).toStrictEqual(Array.from(refRes.raster.samples))
		},
	)

	it('is deterministic per seed, responds to prompt/negative/seed changes, and round-trips through PNG', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F16', 17)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sd1 tokenizer options'))
		const diffuser = new Diffuser({
			context: { ...context, module: requireValue(compileKernel(true, false), 'SIMD kernel') },
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => diffuser.destroy())

		const first = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'cat',
			steps: 1,
			seed: 7,
		})
		const repeat = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'cat',
			steps: 1,
			seed: 7,
		})
		const otherSeed = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'cat',
			steps: 1,
			seed: 8,
		})
		const otherPrompt = await diffuser.generate({
			prompt: 'cat',
			negative: 'cat',
			steps: 1,
			seed: 7,
		})
		const otherNegative = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'a red apple',
			steps: 1,
			seed: 7,
		})
		const autoSeed = await diffuser.generate({ prompt: 'a red apple', steps: 1 })

		expect(Array.from(repeat.raster.samples)).toStrictEqual(Array.from(first.raster.samples))
		expect(Array.from(otherSeed.raster.samples)).not.toStrictEqual(Array.from(first.raster.samples))
		expect(Array.from(otherPrompt.raster.samples)).not.toStrictEqual(
			Array.from(first.raster.samples),
		)
		expect(Array.from(otherNegative.raster.samples)).not.toStrictEqual(
			Array.from(first.raster.samples),
		)
		expect(Number.isInteger(autoSeed.seed) && autoSeed.seed >= 0 && autoSeed.seed < 2 ** 32).toBe(
			true,
		)

		const noCfgA = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'cat',
			steps: 1,
			guidance: 1,
			seed: 7,
		})
		const noCfgB = await diffuser.generate({
			prompt: 'a red apple',
			negative: 'a red apple',
			steps: 1,
			guidance: 1,
			seed: 7,
		})
		expect(Array.from(noCfgB.raster.samples)).toStrictEqual(Array.from(noCfgA.raster.samples))

		// LCM embeds guidance through time_embedding.cond_proj in a single UNet pass.
		const lcmBundle = buildDiffuserFixture('lcm', 'F16', 17)
		const [lcmCtx, lcmW, lcmDigest, lcmTok] = await loadDiffuserSource(lcmBundle.source, 32, true)
		const lcmDiffuser = new Diffuser({
			context: { ...lcmCtx, module: requireValue(compileKernel(true, false), 'SIMD kernel') },
			weights: lcmW,
			tokenizer: new CLIPTokenizer(requireValue(lcmTok, 'lcm tokenizer options')),
			digest: lcmDigest,
		})
		onTestFinished(() => lcmDiffuser.destroy())
		const lcmG1 = await lcmDiffuser.generate({
			prompt: 'a red apple',
			steps: 2,
			guidance: 1,
			seed: 7,
		})
		const lcmG8 = await lcmDiffuser.generate({
			prompt: 'a red apple',
			steps: 2,
			guidance: 8,
			seed: 7,
		})
		expect(Array.from(lcmG8.raster.samples)).not.toStrictEqual(Array.from(lcmG1.raster.samples))

		const png = createPNGEncoder(first.raster).encode()
		const decoded = createPNGDecoder(png).decode()
		expect(decoded.width).toBe(first.raster.width)
		expect(decoded.height).toBe(first.raster.height)
		expect(Array.from(decoded.samples)).toStrictEqual(Array.from(first.raster.samples))
	})

	it('emits exact progress logs, honors custom schedules, and serializes concurrent calls cleanly', async () => {
		const bundle = buildDiffuserFixture('sdxs', 'F16', 29)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const diffuser = new Diffuser({
			context: { ...context, module: requireValue(compileKernel(true, false), 'SIMD kernel') },
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => diffuser.destroy())

		const customSchedule: DiffuserSchedule = {
			scale: 1,
			steps: [
				{ timestep: 750, input: 1, state: 0.5, output: 0.5, noise: 0 },
				{ timestep: 250, input: 1, state: 0.5, output: 0.5, noise: 0 },
			],
		}
		const recorded: DiffuserProgress[] = []
		const scheduled = await diffuser.generate({
			prompt: 'a red apple',
			schedule: customSchedule,
			seed: 3,
			progress: (entry) => {
				recorded.push(entry)
			},
		})
		expect(scheduled.steps).toBe(2)
		expect(recorded).toStrictEqual([
			{ step: 1, steps: 2, timestep: 750 },
			{ step: 2, steps: 2, timestep: 250 },
		])

		// Concurrent generations must serialize over shared scratch memory and match solo runs.
		const soloA = await diffuser.generate({ prompt: 'a red apple', steps: 2, seed: 101 })
		const soloB = await diffuser.generate({ prompt: 'cat', steps: 2, seed: 202 })
		const [concA, concB] = await Promise.all([
			diffuser.generate({ prompt: 'a red apple', steps: 2, seed: 101 }),
			diffuser.generate({ prompt: 'cat', steps: 2, seed: 202 }),
		])
		expect(Array.from(concA.raster.samples)).toStrictEqual(Array.from(soloA.raster.samples))
		expect(Array.from(concB.raster.samples)).toStrictEqual(Array.from(soloB.raster.samples))
	})

	it('honors pre-aborted signals, mid-step aborts, and post-destroy teardown cleanly', async () => {
		const bundle = buildDiffuserFixture('sdxs', 'F16', 43)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const diffuser = new Diffuser({
			context: { ...context, module: requireValue(compileKernel(true, false), 'SIMD kernel') },
			weights,
			tokenizer,
			digest,
		})

		const alreadyAborted = new AbortController()
		alreadyAborted.abort()
		await expect(
			diffuser.generate({
				prompt: 'a red apple',
				steps: 2,
				seed: 1,
				signal: alreadyAborted.signal,
			}),
		).rejects.toMatchObject({ name: 'InferError', code: 'ABORT' })

		const midController = new AbortController()
		const seen: DiffuserProgress[] = []
		await expect(
			diffuser.generate({
				prompt: 'a red apple',
				steps: 3,
				seed: 5,
				signal: midController.signal,
				progress: (entry) => {
					seen.push(entry)
					midController.abort()
				},
			}),
		).rejects.toMatchObject({ name: 'InferError', code: 'ABORT' })
		expect(seen).toHaveLength(1)
		expect(seen[0]?.step).toBe(1)
		expect(seen[0]?.steps).toBe(3)

		// Destroy while a generation is queued, then verify subsequent calls reject with DESTROYED.
		const pending = diffuser.generate({ prompt: 'a red apple', steps: 2, seed: 9 })
		const destroying = diffuser.destroy()
		await Promise.allSettled([pending, destroying])
		await expect(
			diffuser.generate({ prompt: 'a red apple', steps: 1, seed: 1 }),
		).rejects.toMatchObject({ name: 'InferError', code: 'DESTROYED' })
		await expect(diffuser.destroy()).resolves.toBeUndefined()
	})

	it('refuses invalid constructor options, mismatched WASM modules, invalid requests, and missing tensors with distinguishing context', async () => {
		const bundle = buildDiffuserFixture('sdxs', 'F16', 53)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const baseOptions = { context, weights, tokenizer, digest }

		expect(captureError(() => Reflect.construct(Diffuser, [null]))).toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
		})
		const withExtra: DiffuserOptions = Object.assign({}, baseOptions, { extra: true })
		expect(captureError(() => new Diffuser(withExtra))).toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { field: 'extra' },
		})
		expect(captureError(() => new Diffuser({ ...baseOptions, digest: 'bad' }))).toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { digest: 'bad' },
		})
		expect(
			captureError(
				() =>
					new Diffuser({
						...baseOptions,
						tokenizer: new CLIPTokenizer({
							tokens: ['a', 'b', 'c'],
							merges: [],
							begin: 0,
							end: 1,
							pad: 2,
							length: context.architecture.clip.length,
						}),
					}),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { vocabulary: 3, expected: context.architecture.clip.vocabulary },
		})
		expect(
			captureError(
				() =>
					new Diffuser({
						...baseOptions,
						context: { ...context, memory: new WebAssembly.Memory({ initial: 1 }) },
					}),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { bytes: 65_536 },
		})
		expect(
			captureError(
				() =>
					new Diffuser({
						...baseOptions,
						context: {
							...context,
							module: requireValue(compileKernel(true, true), 'shared SIMD kernel'),
						},
					}),
			),
		).toMatchObject({ name: 'InferError', code: 'ARGUMENT' })

		const diffuser = new Diffuser(baseOptions)
		onTestFinished(() => diffuser.destroy())

		await expect(Reflect.apply(diffuser.generate, diffuser, [null])).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { request: 'object' },
		})
		await expect(
			Reflect.apply(diffuser.generate, diffuser, [{ prompt: 42 }]),
		).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT', context: { prompt: 'number' } })
		await expect(
			Reflect.apply(diffuser.generate, diffuser, [{ prompt: 'ok', negative: 7 }]),
		).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { negative: 'number' },
		})
		await expect(diffuser.generate({ prompt: 'ok', width: 24 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { width: 24, limit: 32 },
		})
		await expect(diffuser.generate({ prompt: 'ok', height: 64 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { height: 64, limit: 32 },
		})
		await expect(diffuser.generate({ prompt: 'ok', steps: 0 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { steps: 0 },
		})
		await expect(diffuser.generate({ prompt: 'ok', guidance: -1 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { guidance: -1 },
		})
		await expect(diffuser.generate({ prompt: 'ok', seed: -1 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { seed: -1 },
		})
		await expect(
			diffuser.generate({ prompt: 'ok', schedule: { scale: 1, steps: [] } }),
		).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT', context: { schedule: true } })
		await expect(
			Reflect.apply(diffuser.generate, diffuser, [{ prompt: 'ok', signal: { aborted: true } }]),
		).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT', context: { signal: 'object' } })

		// Missing, out-of-bounds, misaligned, short-byte, and mismatched-shape tensors reject with structured FORMAT errors.
		const brokenClip = new Map(weights.clip)
		brokenClip.delete('embeddings.token_embedding.weight')
		expect(
			captureError(
				() => new Diffuser({ ...baseOptions, weights: { ...weights, clip: brokenClip } }),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'embeddings.token_embedding.weight' },
		})

		const tokTensor = requireValue(
			weights.clip.get('embeddings.token_embedding.weight'),
			'token embedding descriptor',
		)
		const oobClip = new Map(weights.clip)
		oobClip.set('embeddings.token_embedding.weight', {
			...tokTensor,
			offset: context.memory.buffer.byteLength,
		})
		expect(
			captureError(() => new Diffuser({ ...baseOptions, weights: { ...weights, clip: oobClip } })),
		).toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'embeddings.token_embedding.weight' },
		})

		const misalignedClip = new Map(weights.clip)
		misalignedClip.set('embeddings.token_embedding.weight', { ...tokTensor, offset: 1 })
		expect(
			captureError(
				() => new Diffuser({ ...baseOptions, weights: { ...weights, clip: misalignedClip } }),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'embeddings.token_embedding.weight', offset: 1 },
		})

		const biasTensor = requireValue(
			weights.clip.get('encoder.layers.0.self_attn.q_proj.bias'),
			'q_proj bias descriptor',
		)
		const oobBiasClip = new Map(weights.clip)
		oobBiasClip.set('encoder.layers.0.self_attn.q_proj.bias', {
			...biasTensor,
			offset: context.memory.buffer.byteLength,
		})
		expect(
			captureError(
				() => new Diffuser({ ...baseOptions, weights: { ...weights, clip: oobBiasClip } }),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'encoder.layers.0.self_attn.q_proj.bias' },
		})

		const fc1Tensor = requireValue(
			weights.clip.get('encoder.layers.0.mlp.fc1.weight'),
			'fc1 weight descriptor',
		)
		const shortBytesClip = new Map(weights.clip)
		shortBytesClip.set('encoder.layers.0.mlp.fc1.weight', {
			...fc1Tensor,
			bytes: 4,
		})
		expect(
			captureError(
				() => new Diffuser({ ...baseOptions, weights: { ...weights, clip: shortBytesClip } }),
			),
		).toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'encoder.layers.0.mlp.fc1.weight' },
		})

		// Runtime #checkTensor also refuses a live map descriptor tampered with after construction.
		const liveClip = new Map(weights.clip)
		const liveDiffuser = new Diffuser({
			...baseOptions,
			weights: { ...weights, clip: liveClip },
		})
		onTestFinished(() => liveDiffuser.destroy())
		liveClip.set('encoder.layers.0.mlp.fc1.weight', {
			...fc1Tensor,
			bytes: 4,
		})
		await expect(
			liveDiffuser.generate({ prompt: 'a red apple', steps: 1, seed: 1 }),
		).rejects.toMatchObject({
			name: 'InferError',
			code: 'FORMAT',
			context: { name: 'encoder.layers.0.mlp.fc1.weight' },
		})
	})

	it('produces prompt-dependent 1-step and 4-step LCM outputs instead of decoding raw initial noise', async () => {
		const lcm = buildDiffuserFixture('lcm', 'F16', 59)
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(lcm.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'lcm tokenizer options'))
		const diffuser = new Diffuser({ context, weights, tokenizer, digest })
		onTestFinished(() => diffuser.destroy())
		const oneStepApple = await diffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 1,
			seed: 42,
		})
		const oneStepCat = await diffuser.generate({
			prompt: 'cat',
			width: 32,
			height: 32,
			steps: 1,
			seed: 42,
		})
		const fourStepApple = await diffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 4,
			seed: 42,
		})
		expect(oneStepApple.steps).toBe(1)
		expect(fourStepApple.steps).toBe(4)
		expect(oneStepApple.raster.samples).not.toStrictEqual(oneStepCat.raster.samples)
		expect(fourStepApple.raster.samples).not.toStrictEqual(oneStepApple.raster.samples)
	})

	it('generates with multi-band F16 partial tails (> DIFFUSER_BAND_ROWS), unaligned columns, and UNetMidBlock2D without middle attention', async () => {
		const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')

		// 1. Partial-tail F16 multi-band widening (rows = 70 = 64 + 6) and unaligned columns = 70 on fc2.
		const sdxs = buildDiffuserFixture('sdxs', 'F16', 61)
		const [, , digest, tokOptions] = await loadDiffuserSource(sdxs.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const [[rawClip], [rawUNet], [rawVAE]] = await Promise.all([
			readDiffuserComponent(sdxs.source.clip),
			readDiffuserComponent(sdxs.source.unet),
			readDiffuserComponent(sdxs.source.vae),
		])
		const tailWidth = DIFFUSER_BAND_ROWS + 6
		const dim = sdxs.architecture.clip.dimension
		const refClip70 = new Map(sdxs.weights.clip)
		const replacedClip = [
			...rawClip.filter(
				(tensor) => !tensor.name.includes('.mlp.fc1.') && !tensor.name.includes('.mlp.fc2.weight'),
			),
			...Array.from({ length: sdxs.architecture.clip.layers }, (_, layer) => {
				const fc1W = buildDiffuserTensorData([tailWidth, dim], 'weight', 'F16', 900 + layer * 10)
				const fc1B = buildDiffuserTensorData([tailWidth], 'bias', 'F16', 901 + layer * 10)
				const fc2W = buildDiffuserTensorData([dim, tailWidth], 'weight', 'F16', 902 + layer * 10)
				refClip70.set(`encoder.layers.${layer}.mlp.fc1.weight`, {
					shape: [tailWidth, dim],
					values: fc1W.values,
				})
				refClip70.set(`encoder.layers.${layer}.mlp.fc1.bias`, {
					shape: [tailWidth],
					values: fc1B.values,
				})
				refClip70.set(`encoder.layers.${layer}.mlp.fc2.weight`, {
					shape: [dim, tailWidth],
					values: fc2W.values,
				})
				return [
					{
						name: `text_model.encoder.layers.${layer}.mlp.fc1.weight`,
						dimensions: [dim, tailWidth],
						format: 'F16' as const,
						bytes: fc1W.safetensorsBytes,
					},
					{
						name: `text_model.encoder.layers.${layer}.mlp.fc1.bias`,
						dimensions: [tailWidth],
						format: 'F16' as const,
						bytes: fc1B.safetensorsBytes,
					},
					{
						name: `text_model.encoder.layers.${layer}.mlp.fc2.weight`,
						dimensions: [tailWidth, dim],
						format: 'F16' as const,
						bytes: fc2W.safetensorsBytes,
					},
				]
			}).flat(),
		]
		const arch70 = {
			...sdxs.architecture,
			clip: { ...sdxs.architecture.clip, feedforward: tailWidth },
		}
		const [ctx70, w70] = packDiffuserWeights(arch70, replacedClip, rawUNet, rawVAE, 32, true)
		expect(w70.clip.get('encoder.layers.0.mlp.fc1.weight')?.rows).toBe(tailWidth)
		expect(w70.clip.get('encoder.layers.0.mlp.fc2.weight')?.columns).toBe(tailWidth)
		const wasm70 = new Diffuser({
			context: { ...ctx70, module: wasmModule },
			weights: w70,
			tokenizer,
			digest,
		})
		const ts70 = new Diffuser({ context: ctx70, weights: w70, tokenizer, digest })
		onTestFinished(async () => {
			await Promise.all([wasm70.destroy(), ts70.destroy()])
		})
		const req70 = { prompt: 'a red apple', width: 32, height: 32, steps: 1, seed: 15 }
		const [resWasm70, resTs70] = await Promise.all([wasm70.generate(req70), ts70.generate(req70)])
		const wasmTs70 = Array.from(resWasm70.raster.samples, (v, i) =>
			Math.abs(v - (resTs70.raster.samples[i] ?? 0)),
		)
		expect(Math.max(...wasmTs70)).toBeLessThanOrEqual(1)
		const sched70 = resolveDiffuserSchedule(arch70, { prompt: req70.prompt, steps: 1 })
		const step0 = requireValue(sched70.steps[0], 'step 0')
		const cond70 = computeReferenceCLIP(tokenizer.encode(req70.prompt), arch70.clip, refClip70)
		const init70 = transposeSequenceToNCHW(
			Float64Array.from(
				sampleDiffuserNoise(4 * 4 * 4, req70.seed, 0, DIFFUSER_NOISE_STREAM),
				(v) => v * sched70.scale,
			),
			4,
			16,
		)
		const pred70 = computeReferenceUNet(
			Float64Array.from(init70, (v) => v * step0.input),
			4,
			4,
			step0.timestep,
			cond70,
			arch70.clip.length,
			arch70.unet,
			sdxs.weights.unet,
			1,
		)
		const next70 = Float64Array.from(
			init70,
			(x, i) => step0.state * x + step0.output * (pred70[i] ?? 0),
		)
		const refRGB70 = convertNCHWToRGB(
			computeReferenceVAE(next70, 4, 4, arch70.vae, sdxs.weights.vae),
			32,
			32,
			true,
		)
		const diffs70 = Array.from(resWasm70.raster.samples, (v, i) => Math.abs(v - (refRGB70[i] ?? 0)))
		expect(Math.max(...diffs70)).toBeLessThanOrEqual(1)
		expect(diffs70.filter((d) => d === 0).length / diffs70.length).toBeGreaterThanOrEqual(0.995)

		// 2. UNetMidBlock2D: unet.middle with transformers: 0 runs resnets.{0,1} without mid_block.attentions.0.
		const sd1 = buildDiffuserFixture('sd1', 'F16', 67)
		const [sd1Ctx, sd1W, sd1Digest, sd1Tok] = await loadDiffuserSource(sd1.source, 32, true)
		const sd1Tokenizer = new CLIPTokenizer(requireValue(sd1Tok, 'sd1 tokenizer options'))
		const unetNoMidAttn = new Map(
			[...sd1W.unet.entries()].filter(([name]) => !name.startsWith('mid_block.attentions.')),
		)
		const mid2DArch = {
			...sd1Ctx.architecture,
			unet: { ...sd1Ctx.architecture.unet, middle: { transformers: 0, heads: 0, head: 0 } },
		}
		const { middle: _omitted, ...unetWithoutMid } = sd1Ctx.architecture.unet
		const noMidArch = { ...sd1Ctx.architecture, unet: unetWithoutMid }
		const mid2DWasm = new Diffuser({
			context: { ...sd1Ctx, architecture: mid2DArch, module: wasmModule },
			weights: { ...sd1W, unet: unetNoMidAttn },
			tokenizer: sd1Tokenizer,
			digest: sd1Digest,
		})
		const mid2DTs = new Diffuser({
			context: { ...sd1Ctx, architecture: mid2DArch },
			weights: { ...sd1W, unet: unetNoMidAttn },
			tokenizer: sd1Tokenizer,
			digest: sd1Digest,
		})
		const noMidWasm = new Diffuser({
			context: { ...sd1Ctx, architecture: noMidArch, module: wasmModule },
			weights: { ...sd1W, unet: unetNoMidAttn },
			tokenizer: sd1Tokenizer,
			digest: sd1Digest,
		})
		onTestFinished(async () => {
			await Promise.all([mid2DWasm.destroy(), mid2DTs.destroy(), noMidWasm.destroy()])
		})
		const midReq = { prompt: 'a red apple', width: 32, height: 32, steps: 1, guidance: 1, seed: 21 }
		const [midWasmRes, midTsRes, noMidRes] = await Promise.all([
			mid2DWasm.generate(midReq),
			mid2DTs.generate(midReq),
			noMidWasm.generate(midReq),
		])
		const midDiffs = Array.from(midWasmRes.raster.samples, (v, i) =>
			Math.abs(v - (midTsRes.raster.samples[i] ?? 0)),
		)
		expect(Math.max(...midDiffs)).toBeLessThanOrEqual(1)
		expect(Array.from(midWasmRes.raster.samples)).not.toStrictEqual(
			Array.from(noMidRes.raster.samples),
		)
	})

	it('applies exact 1e-6 epsilon on SpatialTransformer outer GroupNorm under low-variance activations', async () => {
		const bundle = buildDiffuserFixture('sdxs', 'F32', 41)
		const [rawUnet] = readDiffuserSafetensors(bundle.unetBytes)
		const attenuated = new Set([
			'conv_in.weight',
			'conv_in.bias',
			'down_blocks.0.resnets.0.conv2.weight',
			'down_blocks.0.resnets.0.conv2.bias',
		])
		const scaledUnetWeights = new Map(bundle.weights.unet)
		const scaledEntries = rawUnet.map((tensor) => {
			const shape = tensor.dimensions.toReversed()
			const sourceF32 = new Float32Array(tensor.bytes.slice().buffer)
			const f32 = attenuated.has(tensor.name)
				? Float32Array.from(sourceF32, (value) => Math.fround(value * 1e-3))
				: tensor.name === 'down_blocks.0.attentions.0.norm.bias'
					? Float32Array.from(sourceF32, (_value, index) => (index % 2 === 0 ? 1 : -1))
					: tensor.name === 'down_blocks.0.attentions.0.proj_out.weight'
						? Float32Array.from(sourceF32, (value) => Math.fround(value * 6))
						: sourceF32
			if (f32 !== sourceF32) {
				scaledUnetWeights.set(tensor.name, { shape, values: Float64Array.from(f32) })
			}
			return {
				name: tensor.name,
				dtype: 'F32',
				shape,
				bytes: new Uint8Array(f32.buffer),
			}
		})
		const scaledSource = {
			...bundle.source,
			unet: {
				...bundle.source.unet,
				weights: new MemorySource(buildFixtureSafetensors(scaledEntries)),
			},
		}
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(scaledSource, 64, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const diffuser = new Diffuser({
			context: {
				...context,
				module: requireValue(compileKernel(true, false), 'strict SIMD kernel'),
			},
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => diffuser.destroy())

		const prompt = 'a red apple'
		const seed = 42
		const result = await diffuser.generate({ prompt, width: 32, height: 32, steps: 1, seed })
		const schedule = resolveDiffuserSchedule(bundle.architecture, { prompt, steps: 1 })
		const step0 = requireValue(schedule.steps[0], 'first sdxs step')
		const condRef = computeReferenceCLIP(
			tokenizer.encode(prompt),
			bundle.architecture.clip,
			bundle.weights.clip,
		)
		const initNCHW = transposeSequenceToNCHW(
			Float64Array.from(
				sampleDiffuserNoise(4 * 4 * 4, seed, 0, DIFFUSER_NOISE_STREAM),
				(v) => v * schedule.scale,
			),
			4,
			16,
		)
		const scaledIn = Float64Array.from(initNCHW, (v) => v * step0.input)
		const predRef = computeReferenceUNet(
			scaledIn,
			4,
			4,
			step0.timestep,
			condRef,
			bundle.architecture.clip.length,
			bundle.architecture.unet,
			scaledUnetWeights,
			1,
		)
		const nextLatent = Float64Array.from(
			initNCHW,
			(v, i) => step0.state * v + step0.output * (predRef[i] ?? 0),
		)
		const refRGB = convertNCHWToRGB(
			computeReferenceVAE(nextLatent, 4, 4, bundle.architecture.vae, bundle.weights.vae),
			32,
			32,
			true,
		)
		const maxDiff = Array.from(result.raster.samples, (v, i) =>
			Math.abs(v - (refRGB[i] ?? 0)),
		).reduce((a, b) => Math.max(a, b), 0)
		expect(maxDiff).toBeLessThanOrEqual(1)
	})

	it('executes SpatialTransformer blocks with heads * head !== channels and non-4x GEGLU width cleanly', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F32', 53)
		const stage0 = requireValue(bundle.architecture.unet.stages[0], 'sd1 stage 0')
		const inner = 4
		const ffWidth = 320
		const ffProjRows = ffWidth * 2
		const arch = {
			...bundle.architecture,
			unet: {
				...bundle.architecture.unet,
				stages: [{ ...stage0, heads: 1, head: inner }, ...bundle.architecture.unet.stages.slice(1)],
			},
		}
		const [rawClip] = await readDiffuserComponent(bundle.source.clip)
		const [rawUnet] = readDiffuserSafetensors(bundle.unetBytes)
		const [rawVae] = readDiffuserSafetensors(bundle.vaeBytes)
		const prefixes = [
			'down_blocks.0.attentions.0.',
			'up_blocks.1.attentions.0.',
			'up_blocks.1.attentions.1.',
		]
		const customUnet = rawUnet.map((tensor) => {
			const matched = prefixes.find((prefix) => tensor.name.startsWith(prefix))
			if (matched === undefined) return tensor
			const suffix = tensor.name.slice(matched.length)
			if (suffix === 'norm.weight' || suffix === 'norm.bias' || suffix === 'proj_out.bias') {
				return tensor
			}
			const dims =
				suffix === 'proj_in.weight'
					? tensor.dimensions.length === 4
						? [1, 1, stage0.channels, inner]
						: [stage0.channels, inner]
					: suffix === 'proj_out.weight'
						? tensor.dimensions.length === 4
							? [1, 1, inner, stage0.channels]
							: [inner, stage0.channels]
						: suffix === 'transformer_blocks.0.attn2.to_k.weight' ||
							  suffix === 'transformer_blocks.0.attn2.to_v.weight'
							? [arch.unet.context, inner]
							: suffix === 'transformer_blocks.0.ff.net.0.proj.weight'
								? [inner, ffProjRows]
								: suffix === 'transformer_blocks.0.ff.net.0.proj.bias'
									? [ffProjRows]
									: suffix === 'transformer_blocks.0.ff.net.2.weight'
										? [ffWidth, inner]
										: suffix.endsWith('.weight') && tensor.dimensions.length === 2
											? [inner, inner]
											: [inner]
			const count = dims.reduce((acc, dim) => acc * dim, 1)
			const values = Float32Array.from({ length: count }, (_unused, index) =>
				suffix.endsWith('norm1.weight') ||
				suffix.endsWith('norm2.weight') ||
				suffix.endsWith('norm3.weight')
					? 1
					: ((index % 13) - 6) * 0.04,
			)
			return {
				name: tensor.name,
				dimensions: dims,
				format: 'F32' as const,
				bytes: new Uint8Array(values.buffer),
			}
		})
		const [context, weights] = packDiffuserWeights(arch, rawClip, customUnet, rawVae, 32, true)
		const [, , digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sd1 tokenizer options'))
		const diffuser = new Diffuser({
			context: { ...context, module: requireValue(compileKernel(true, false), 'SIMD kernel') },
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => diffuser.destroy())

		const first = await diffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 1,
			seed: 19,
		})
		const second = await diffuser.generate({
			prompt: 'cat',
			width: 32,
			height: 32,
			steps: 1,
			seed: 19,
		})
		expect(first.raster.samples.some((sample) => sample !== 0)).toBe(true)
		expect(Array.from(second.raster.samples)).not.toStrictEqual(Array.from(first.raster.samples))
	})

	it.for([
		{ label: 'AutoencoderKL (shift=0)', variant: 'sd1' as const, shift: 0 },
		{ label: 'AutoencoderKL (shift=0.1159)', variant: 'sd1' as const, shift: 0.1159 },
		{ label: 'AutoencoderTiny (TAESD)', variant: 'sdxs' as const, shift: 0 },
	])(
		'encodes and decodes via VAE matching FP64 NCHW oracle across HF, GGUF, WASM, and TS for $label',
		async ({ variant, shift }) => {
			const bundle = buildDiffuserEncoderBundle(variant, 'F16', 53, { shift })
			const wasmModule = requireValue(compileKernel(true, false), 'strict SIMD kernel')
			const raster = buildSyntheticRaster(32, 32, 13)
			const [hfLoaded, ggufLoaded] = await Promise.all([
				loadDiffuserSource(bundle.source, 64, true),
				loadDiffuserSource(new MemorySource(bundle.gguf), 64, true),
			])
			const [hfCtx, hfWeights, hfDigest, hfTok] = hfLoaded
			const [ggufCtx, ggufWeights, ggufDigest, ggufTok] = ggufLoaded
			expect(hfCtx.architecture.vae.encoder).toBe(true)
			expect(ggufCtx.architecture.vae.encoder).toBe(true)

			const wasmDiffuser = new Diffuser({
				context: { ...hfCtx, module: wasmModule },
				weights: hfWeights,
				tokenizer: new CLIPTokenizer(requireValue(hfTok, 'hf tok')),
				digest: hfDigest,
			})
			const tsDiffuser = new Diffuser({
				context: hfCtx,
				weights: hfWeights,
				tokenizer: new CLIPTokenizer(requireValue(hfTok, 'hf tok')),
				digest: hfDigest,
			})
			const ggufDiffuser = new Diffuser({
				context: { ...ggufCtx, module: wasmModule },
				weights: ggufWeights,
				tokenizer: new CLIPTokenizer(requireValue(ggufTok, 'gguf tok')),
				digest: ggufDigest,
			})
			onTestFinished(() => {
				wasmDiffuser.destroy()
				tsDiffuser.destroy()
				ggufDiffuser.destroy()
			})

			const [wasmLatent, tsLatent, ggufLatent] = await Promise.all([
				wasmDiffuser.encode(raster),
				tsDiffuser.encode(raster),
				ggufDiffuser.encode(raster),
			])
			expect(isDiffuserLatent(wasmLatent)).toBe(true)
			expect([wasmLatent.width, wasmLatent.height, wasmLatent.channels]).toStrictEqual([4, 4, 4])
			// WASM/TS float32 parity (within 1e-5) and HF/GGUF parity (accounting for GGUF default shift=0).
			let maxWasmTsDiff = 0
			let maxGgufDiff = 0
			const shiftOffset = shift * bundle.architecture.vae.scale
			for (let i = 0; i < wasmLatent.samples.length; i += 1) {
				const w = wasmLatent.samples[i] ?? 0
				maxWasmTsDiff = Math.max(maxWasmTsDiff, Math.abs(w - (tsLatent.samples[i] ?? 0)))
				maxGgufDiff = Math.max(
					maxGgufDiff,
					Math.abs(w - ((ggufLatent.samples[i] ?? 0) - shiftOffset)),
				)
			}
			expect(maxWasmTsDiff).toBeLessThan(1e-5)
			expect(maxGgufDiff).toBeLessThan(1e-6)

			// Compare against independent FP64 NCHW encoder oracle.
			const refNCHW = computeReferenceVAEEncoder(
				raster.samples,
				32,
				32,
				bundle.architecture.vae,
				bundle.weights.vae,
			)
			const plane = wasmLatent.width * wasmLatent.height
			let maxErr = 0
			for (let p = 0; p < plane; p += 1) {
				for (let c = 0; c < wasmLatent.channels; c += 1) {
					const actual = wasmLatent.samples[p * wasmLatent.channels + c] ?? 0
					const expected = refNCHW[c * plane + p] ?? 0
					maxErr = Math.max(maxErr, Math.abs(actual - expected))
				}
			}
			expect(maxErr).toBeLessThan(2e-3)

			// Decode matches FP64 NCHW decoder oracle.
			const decoded = await wasmDiffuser.decode(wasmLatent)
			expect([decoded.width, decoded.height]).toStrictEqual([32, 32])
			const latentNCHW = transposeSequenceToNCHW(
				Float64Array.from(wasmLatent.samples),
				wasmLatent.channels,
				plane,
			)
			const refRGB = convertNCHWToRGB(
				computeReferenceVAE(latentNCHW, 4, 4, bundle.architecture.vae, bundle.weights.vae),
				32,
				32,
				variant === 'sdxs',
			)
			let maxByteDiff = 0
			for (let i = 0; i < refRGB.length; i += 1) {
				maxByteDiff = Math.max(maxByteDiff, Math.abs((decoded.samples[i] ?? 0) - (refRGB[i] ?? 0)))
			}
			expect(maxByteDiff).toBeLessThanOrEqual(1)
		},
	)

	it('rejects asynchronously from encode and decode on invalid inputs, aborts, destroyed instances, and decoder-only checkpoints', async () => {
		const decoderOnly = buildDiffuserFixture('sd1', 'F16', 19)
		const diffuser = await createDiffuser(decoderOnly.source, { limit: 64 })
		onTestFinished(() => diffuser.destroy())
		const raster = buildSyntheticRaster(32, 32, 3)

		// Decoder-only checkpoint rejects encode with UNSUPPORTED.
		await expect(diffuser.encode(raster)).rejects.toMatchObject({ code: 'UNSUPPORTED' })
		await expect(
			diffuser.generate({ prompt: 'a red apple', image: raster, width: 32, height: 32, steps: 2 }),
		).rejects.toMatchObject({ code: 'UNSUPPORTED' })

		// Invalid raster dimensions / non-multiples / exceeding limit reject with ARGUMENT.
		await expect(diffuser.encode(buildSyntheticRaster(30, 32, 3))).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(diffuser.encode(buildSyntheticRaster(128, 32, 3))).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			diffuser.encode({ width: 32, height: 32, samples: new Uint8Array(10) }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		// Invalid latent rejects decode with ARGUMENT.
		await expect(
			diffuser.decode({ width: 4, height: 4, channels: 3, samples: new Float32Array(4 * 4 * 3) }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			diffuser.decode({
				width: 16,
				height: 16,
				channels: 4,
				samples: new Float32Array(16 * 16 * 4),
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		// Aborted signal rejects with ABORT.
		const controller = new AbortController()
		controller.abort()
		await expect(diffuser.encode(raster, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
		await expect(
			diffuser.decode(
				{ width: 4, height: 4, channels: 4, samples: new Float32Array(4 * 4 * 4) },
				controller.signal,
			),
		).rejects.toMatchObject({ code: 'ABORT' })

		// Destroyed diffuser rejects with DESTROYED.
		diffuser.destroy()
		await expect(diffuser.encode(raster)).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(
			diffuser.decode({ width: 4, height: 4, channels: 4, samples: new Float32Array(4 * 4 * 4) }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('runs img2img with strength slicing, strength=0 clean round-trip, image resizing, and unified noise scaling', async () => {
		const bundle = buildDiffuserEncoderBundle('sd1', 'F16', 61)
		const diffuser = await createDiffuser(bundle.source, { limit: 64 })
		onTestFinished(() => diffuser.destroy())
		const raster = buildSyntheticRaster(32, 32, 21)

		// prepareDiffuserImage resizes mismatched rasters and maps ImageError to InferError('ARGUMENT').
		const resized = prepareDiffuserImage(buildSyntheticRaster(16, 16, 21), 32, 32, false)
		expect(resized).toHaveLength(32 * 32 * 3)
		const badRasterErr = captureError(() =>
			prepareDiffuserImage({ width: 4, height: 4, samples: new Uint8Array(1) }, 4, 4, false),
		)
		expect(isInferError(badRasterErr) ? badRasterErr.code : undefined).toBe('ARGUMENT')
		const oversizeErr = captureError(() =>
			prepareDiffuserImage(buildSyntheticRaster(4, 4, 1), 70_000, 4, false),
		)
		expect(isInferError(oversizeErr) ? oversizeErr.code : undefined).toBe('ARGUMENT')
		expect(isInferError(oversizeErr) ? isImageError(oversizeErr.cause) : false).toBe(true)

		// Unified computeDiffuserNoiseScale across Euler (input = sqrt(alpha)) and DDIM/LCM (input = 1).
		const sched = bundle.architecture.schedule
		const [ddimSig, ddimNoise] = computeDiffuserNoiseScale(sched, 500, 1)
		expect(ddimSig * ddimSig + ddimNoise * ddimNoise).toBeCloseTo(1, 12)
		const [eulerSig, eulerNoise] = computeDiffuserNoiseScale(sched, 500, ddimSig)
		expect(eulerSig).toBeCloseTo(1, 12)
		expect(eulerNoise).toBeCloseTo(ddimNoise / ddimSig, 12)

		// strength === 0 performs 0 denoising steps and equals decode(encode(image)) bit-for-bit.
		const directDecoded = await diffuser.decode(await diffuser.encode(raster))
		const zeroResult = await diffuser.generate({
			prompt: 'a red apple',
			image: raster,
			strength: 0,
			width: 32,
			height: 32,
			steps: 4,
			seed: 7,
		})
		expect(zeroResult.steps).toBe(0)
		expect(Array.from(zeroResult.raster.samples)).toStrictEqual(Array.from(directDecoded.samples))

		// strength = 0.5 slices 4 steps down to 2 steps and diverges from both strength=0 and txt2img.
		const halfResult = await diffuser.generate({
			prompt: 'a red apple',
			image: raster,
			strength: 0.5,
			width: 32,
			height: 32,
			steps: 4,
			seed: 7,
		})
		const txtResult = await diffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 4,
			seed: 7,
		})
		expect(halfResult.steps).toBe(2)
		expect(Array.from(halfResult.raster.samples)).not.toStrictEqual(
			Array.from(zeroResult.raster.samples),
		)
		expect(Array.from(halfResult.raster.samples)).not.toStrictEqual(
			Array.from(txtResult.raster.samples),
		)
	})

	it('performs 4-channel RePaint inpainting and 9-channel native inpainting UNet inference', async () => {
		// prepareDiffuserMask exact box-area averaging + binarization.
		const halfMask = buildSyntheticMask(32, 32, { x0: 16, y0: 0, x1: 32, y1: 32 })
		const maskLatent = prepareDiffuserMask(halfMask, 4, 4)
		expect(maskLatent).toHaveLength(16)
		for (let y = 0; y < 4; y += 1) {
			expect(maskLatent[y * 4 + 0]).toBe(0)
			expect(maskLatent[y * 4 + 1]).toBe(0)
			expect(maskLatent[y * 4 + 2]).toBe(1)
			expect(maskLatent[y * 4 + 3]).toBe(1)
		}

		// 4-channel RePaint path.
		const repaintBundle = buildDiffuserEncoderBundle('sd1', 'F16', 71)
		const repaintDiffuser = await createDiffuser(repaintBundle.source, { limit: 64 })
		onTestFinished(() => repaintDiffuser.destroy())
		const image = buildSyntheticRaster(32, 32, 9)

		// mask without image must reject with ARGUMENT.
		await expect(
			repaintDiffuser.generate({
				prompt: 'a red apple',
				mask: halfMask,
				width: 32,
				height: 32,
				steps: 2,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		// All-black mask (0 everywhere) preserves the encoded reference latent through RePaint.
		const blackMask = buildSyntheticMask(32, 32, { x0: 0, y0: 0, x1: 0, y1: 0 })
		const whiteMask = buildSyntheticMask(32, 32, { x0: 0, y0: 0, x1: 32, y1: 32 })
		const roundTrip = await repaintDiffuser.decode(await repaintDiffuser.encode(image))
		const kept = await repaintDiffuser.generate({
			prompt: 'a red apple',
			image,
			mask: blackMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 13,
		})
		const repainted = await repaintDiffuser.generate({
			prompt: 'a red apple',
			image,
			mask: whiteMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 13,
		})
		const partial = await repaintDiffuser.generate({
			prompt: 'a red apple',
			image,
			mask: halfMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 13,
		})
		expect(Array.from(kept.raster.samples)).toStrictEqual(Array.from(roundTrip.samples))
		expect(Array.from(repainted.raster.samples)).not.toStrictEqual(Array.from(roundTrip.samples))
		expect(Array.from(partial.raster.samples)).not.toStrictEqual(Array.from(kept.raster.samples))
		expect(Array.from(partial.raster.samples)).not.toStrictEqual(
			Array.from(repainted.raster.samples),
		)

		// 9-channel native inpainting UNet across both HF safetensors and GGUF.
		const inpaintBundle = buildDiffuserEncoderBundle('sd1', 'F16', 79, { inpaint: true })
		const [hfInpaint, ggufInpaint] = await Promise.all([
			createDiffuser(inpaintBundle.source, { limit: 64 }),
			createDiffuser(new MemorySource(inpaintBundle.gguf), { limit: 64 }),
		])
		onTestFinished(() => {
			hfInpaint.destroy()
			ggufInpaint.destroy()
		})
		expect(hfInpaint.architecture.unet.inputs).toBe(9)
		expect(ggufInpaint.architecture.unet.inputs).toBe(9)
		const hfOut = await hfInpaint.generate({
			prompt: 'a red apple',
			image,
			mask: halfMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 17,
		})
		const ggufOut = await ggufInpaint.generate({
			prompt: 'a red apple',
			image,
			mask: halfMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 17,
		})
		expect(Array.from(ggufOut.raster.samples)).toStrictEqual(Array.from(hfOut.raster.samples))
	})

	it('applies CLIP and UNet LoRA adapters via createDiffuser and guarantees 0-LSB and identical digest at scale 0', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F16', 83)
		const loraBytes = buildDiffuserLoRASafetensors([
			{
				prefix: 'lora_te_text_model_encoder_layers_0_self_attn_q_proj',
				style: 'kohya',
				shapeDown: [2, 16],
				shapeUp: [16, 2],
				down: Array.from({ length: 32 }, (_, i) => ((i % 5) - 2) / 4),
				up: Array.from({ length: 32 }, (_, i) => ((i % 7) - 3) / 4),
				alpha: 4,
			},
			{
				prefix: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q',
				style: 'kohya',
				shapeDown: [2, 8],
				shapeUp: [8, 2],
				down: Array.from({ length: 16 }, (_, i) => ((i % 3) - 1) / 2),
				up: Array.from({ length: 16 }, (_, i) => ((i % 5) - 2) / 2),
				alpha: 4,
			},
			{
				prefix: 'lora_unet_down_blocks_0_resnets_0_conv1',
				style: 'kohya',
				shapeDown: [2, 8, 3, 3],
				shapeUp: [8, 2, 1, 1],
				down: Array.from({ length: 2 * 8 * 9 }, (_, i) => ((i % 9) - 4) / 8),
				up: Array.from({ length: 16 }, (_, i) => ((i % 5) - 2) / 4),
				alpha: 2,
			},
		])
		const adapter = await createDiffuserAdapter(new MemorySource(loraBytes))
		const [base, zeroAdapted, adapted] = await Promise.all([
			createDiffuser(bundle.source, { limit: 64 }),
			createDiffuser(bundle.source, { limit: 64, adapters: [adapter.scaled(0)] }),
			createDiffuser(bundle.source, { limit: 64, adapters: [adapter] }),
		])
		onTestFinished(() => {
			base.destroy()
			zeroAdapted.destroy()
			adapted.destroy()
		})

		expect(zeroAdapted.digest).toBe(base.digest)
		expect(adapted.digest).not.toBe(base.digest)

		const req = { prompt: 'a red apple', width: 32, height: 32, steps: 2, seed: 29 }
		const [baseRes, zeroRes, adaptedRes] = await Promise.all([
			base.generate(req),
			zeroAdapted.generate(req),
			adapted.generate(req),
		])
		expect(Array.from(zeroRes.raster.samples)).toStrictEqual(Array.from(baseRes.raster.samples))
		expect(Array.from(adaptedRes.raster.samples)).not.toStrictEqual(
			Array.from(baseRes.raster.samples),
		)
	})
})
