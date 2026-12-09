import type { OptionFieldsFor } from '@orkestrel/contract'
import type { Raster } from '@orkestrel/image'
import type {
	CLIPTokenizerInterface,
	DiffuserArchitecture,
	DiffuserContext,
	DiffuserInterface,
	DiffuserLatent,
	DiffuserLayout,
	DiffuserOptions,
	DiffuserRequest,
	DiffuserResult,
	DiffuserTensor,
	DiffuserWeights,
	Digest,
	WeightFormat,
} from '../types.js'
import {
	isObject,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { isTimeoutSignal } from '@orkestrel/timeout'
import {
	ACTIVATION_FORMATS,
	DIFFUSER_ALIGNMENT,
	DIFFUSER_BAND_ROWS,
	DIFFUSER_NOISE_STREAM,
	DIFFUSER_STEP_STREAM,
	DIFFUSER_STRENGTH,
	DIFFUSER_STRIP_LIMIT,
	GGUF_BLOCKS,
} from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
	attendDiffuser,
	buildHalfTable,
	checkDestroyed,
	checkDiffuserLatent,
	checkDiffuserOptions,
	checkDiffuserRequest,
	checkDiffuserWeights,
	checkSignal,
	computeActivationBytes,
	computeDiffuserLayout,
	computeDiffuserNoiseScale,
	computeExactGELU,
	computeGEGLU,
	computeGroupNorm,
	computeLayerNorm,
	computeQ4_KDot,
	computeQ5_0Dot,
	computeQ6_KDot,
	computeQ8_0Dot,
	computeQuickGELU,
	computeReLU,
	computeSiLU,
	computeTimestepEmbedding,
	concatChannels,
	multiplyBF16Rows,
	multiplyBlockRows,
	multiplyRows,
	packIm2ColStrip,
	prepareDiffuserImage,
	prepareDiffuserMask,
	quantizeInputRows,
	rasterizeVAEOutput,
	readExport,
	renderMultiplyExport,
	resolveDiffuserSchedule,
	sampleDiffuserNoise,
	upsampleNearest2x,
	widenTensor,
	yieldTurn,
} from '../helpers.js'
import { isCLIPTokenizer } from '../validators.js'

/**
 * Generates 8-bit RGB rasters from text prompts over a latent diffusion pipeline on CPU and
 * WebAssembly SIMD.
 *
 * @remarks
 * A diffuser runs over a `DiffuserContext` whose linear memory holds the packed CLIP, UNet, and
 * VAE weights located by `weights`, alongside an optional compiled WebAssembly SIMD kernel module
 * linked against that memory. The constructor refuses malformed options with the `ARGUMENT` code
 * through `checkDiffuserOptions`, builds a single 65,536-entry half-precision lookup table for
 * banded `F16` widening, and instantiates `context.module` during construction when supplied.
 *
 * `generate` runs the CLIP text encoder, initializes deterministic Philox4x32 latent noise, loops
 * through the resolved denoising schedule (running sequential unconditional and conditional UNet
 * passes when classifier-free guidance exceeds `1` on non-guidance-distilled checkpoints), decodes
 * the final latent through either `AutoencoderKL` or `AutoencoderTiny` (`TAESD`), and converts the
 * decoded RGB channels into a clamped 8-bit `Raster`. Three-by-three convolutions stream through
 * strip-tiled im2col bounded by `DIFFUSER_STRIP_LIMIT`, while `1x1` convolutions and linear
 * projections skip im2col.
 *
 * Calls serialize in arrival order through an internal set of active promises because they share
 * the memory's scratch regions. Each generation yields between CLIP, every denoising step, and VAE
 * decoding so an `AbortSignal` rejects with the `ABORT` code and `destroy` rejects with the
 * `DESTROYED` code promptly. `destroy` waits for in-flight generations and rejects later calls.
 *
 * @example
 * ```ts
 * const diffuser = new Diffuser({ context, weights, tokenizer, digest })
 * const result = await diffuser.generate({ prompt: 'a red apple', width: 512, height: 512, seed: 42 })
 * result.raster.samples.length // 512 * 512 * 3
 * await diffuser.destroy()
 * ```
 */
export class Diffuser implements DiffuserInterface {
	readonly #context: DiffuserContext
	readonly #memory: WebAssembly.Memory
	readonly #weights: DiffuserWeights
	readonly #tokenizer: CLIPTokenizerInterface
	readonly #digest: Digest
	readonly #layout: DiffuserLayout
	readonly #view: Float32Array
	readonly #u16: Uint16Array
	readonly #halfTable: Float32Array<ArrayBuffer>
	readonly #instance: WebAssembly.Instance | undefined
	readonly #generations = new Set<Promise<unknown>>()
	#destroyed = false

	/**
	 * Creates a CPU and WebAssembly diffuser over preloaded model memory, weight offsets, and a CLIP
	 * tokenizer.
	 *
	 * @remarks
	 * Throws with the `ARGUMENT` code when `options` fails `checkDiffuserOptions` or when
	 * `context.module` does not link to `context.memory`.
	 *
	 * @param options - The packed memory context, component weight maps, CLIP tokenizer, and digest
	 */
	constructor(options: DiffuserOptions) {
		const { context, weights, tokenizer, digest } = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is DiffuserContext =>
						isObject(value) &&
						'memory' in value &&
						'strict' in value &&
						'architecture' in value &&
						'limit' in value,
				),
				weights: requiredOption(
					(value): value is DiffuserWeights =>
						isObject(value) &&
						'clip' in value &&
						'unet' in value &&
						'vae' in value &&
						'length' in value,
				),
				tokenizer: requiredOption(isCLIPTokenizer),
				digest: requiredOption(isString),
			} satisfies OptionFieldsFor<DiffuserOptions>,
			{
				door: 'Diffuser',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkDiffuserOptions(options)
					}
					const cause = optionFaultToError(fault, 'Diffuser')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkDiffuserOptions(candidate)
				},
			},
		)
		checkDiffuserWeights(context.architecture, weights, context.memory.buffer.byteLength)
		const maxTensorSpan: readonly [number, number] | undefined = [
			...[...weights.clip.entries()]
				.filter(
					([name]) =>
						name !== 'embeddings.token_embedding.weight' &&
						name !== 'embeddings.position_embedding.weight',
				)
				.map(([, tensor]) => tensor),
			...weights.unet.values(),
			...weights.vae.values(),
		].reduce<readonly [number, number] | undefined>(
			(best, tensor) =>
				best === undefined
					? [tensor.rows, tensor.columns]
					: [Math.max(best[0], tensor.rows), Math.max(best[1], tensor.columns)],
			undefined,
		)
		this.#context = context
		this.#memory = context.memory
		this.#weights = weights
		this.#tokenizer = tokenizer
		this.#digest = digest
		this.#layout = computeDiffuserLayout(
			context.architecture,
			weights.length,
			context.limit,
			maxTensorSpan,
		)
		this.#view = new Float32Array(context.memory.buffer)
		this.#u16 = new Uint16Array(context.memory.buffer)
		this.#halfTable = buildHalfTable()
		this.#instance = context.module === undefined ? undefined : this.#instantiate(context.module)
	}

	/** Describes the diffusion model architecture run by this diffuser. */
	get architecture(): DiffuserArchitecture {
		return this.#context.architecture
	}

	/** Holds the 64-character lowercase SHA-256 digest of the loaded model sources. */
	get digest(): Digest {
		return this.#digest
	}

	/** True when relaxed math paths are disabled; false otherwise. */
	get strict(): boolean {
		return this.#context.strict
	}

	/** Holds the maximum output side length in pixels admitted by `generate`. */
	get limit(): number {
		return this.#context.limit
	}

	/**
	 * Generates one 8-bit RGB raster conditioned on `request.prompt` within `limit`.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code when `request` fails `checkDiffuserRequest`, with the
	 * `ABORT` code when `request.signal` aborts, and with the `DESTROYED` code after `destroy`.
	 *
	 * @param request - The prompt, size, step, guidance, seed, schedule, progress, and signal options
	 * @returns The decoded 8-bit RGB raster, resolved unsigned 32-bit seed, and executed step count
	 */
	async generate(request: DiffuserRequest): Promise<DiffuserResult> {
		checkDestroyed(this.#destroyed, 'The diffuser')
		checkDiffuserRequest(request, this.#context.architecture, this.#context.limit)
		if (request.image !== undefined && this.#context.architecture.vae.encoder !== true) {
			throw new InferError('This diffuser checkpoint carries no VAE encoder weights.', {
				code: 'UNSUPPORTED',
			})
		}
		checkSignal(request.signal, 'The generation')
		const run = this.#generate(Array.from(this.#generations), request)
		this.#generations.add(run)
		try {
			return await run
		} finally {
			this.#generations.delete(run)
		}
	}

	/**
	 * Encodes one 8-bit RGB raster into a scaled diffusion latent tensor through the VAE encoder.
	 *
	 * @remarks
	 * Rejects asynchronously with `DESTROYED` after `destroy`, `ARGUMENT` for invalid rasters or
	 * dimensions outside `limit` or indivisible by the VAE downsample factor, `ABORT` when `signal`
	 * aborts, and `UNSUPPORTED` when the loaded checkpoint carries no VAE encoder weights.
	 *
	 * @param image - The 8-bit RGB raster to encode
	 * @param signal - Optional abort signal
	 * @returns The encoded NHWC diffusion latent
	 */
	async encode(image: Raster, signal?: AbortSignal): Promise<DiffuserLatent> {
		checkDestroyed(this.#destroyed, 'The diffuser')
		if (signal !== undefined && !isTimeoutSignal(signal)) {
			throw new InferError('A diffuser encode call needs a native AbortSignal as its signal.', {
				code: 'ARGUMENT',
			})
		}
		checkSignal(signal, 'The encode')
		const { vae } = this.#context.architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const prepared = prepareDiffuserImage(
			image,
			image?.width ?? 0,
			image?.height ?? 0,
			vae.tiny === true,
		)
		if (
			image.width > this.#context.limit ||
			image.height > this.#context.limit ||
			image.width % vaeFactor !== 0 ||
			image.height % vaeFactor !== 0
		) {
			throw new InferError(
				`Encode image dimensions ${image.width}x${image.height} must be positive multiples of ${vaeFactor} within limit ${this.#context.limit}.`,
				{
					code: 'ARGUMENT',
					context: {
						width: image.width,
						height: image.height,
						stride: vaeFactor,
						limit: this.#context.limit,
					},
				},
			)
		}
		if (vae.encoder !== true) {
			throw new InferError('This diffuser checkpoint carries no VAE encoder weights.', {
				code: 'UNSUPPORTED',
			})
		}
		const run = this.#encode(
			Array.from(this.#generations),
			prepared,
			image.width,
			image.height,
			signal,
		)
		this.#generations.add(run)
		try {
			return await run
		} finally {
			this.#generations.delete(run)
		}
	}

	/**
	 * Decodes one scaled diffusion latent tensor into an 8-bit RGB raster through the VAE decoder.
	 *
	 * @remarks
	 * Rejects asynchronously with `DESTROYED` after `destroy`, `ARGUMENT` when `latent` fails
	 * `checkDiffuserLatent` or `signal` is not an `AbortSignal`, and `ABORT` when `signal` aborts.
	 *
	 * @param latent - The NHWC diffusion latent to decode
	 * @param signal - Optional abort signal
	 * @returns The decoded 8-bit RGB raster
	 */
	async decode(latent: DiffuserLatent, signal?: AbortSignal): Promise<Raster> {
		checkDestroyed(this.#destroyed, 'The diffuser')
		if (signal !== undefined && !isTimeoutSignal(signal)) {
			throw new InferError('A diffuser decode call needs a native AbortSignal as its signal.', {
				code: 'ARGUMENT',
			})
		}
		checkDiffuserLatent(latent, this.#context.architecture, this.#context.limit)
		checkSignal(signal, 'The decode')
		const run = this.#decode(Array.from(this.#generations), latent, signal)
		this.#generations.add(run)
		try {
			return await run
		} finally {
			this.#generations.delete(run)
		}
	}

	/** Waits for active generations and rejects further calls; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#generations))
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The diffuser')
		checkSignal(signal, 'The generation')
	}

	#instantiate(module: WebAssembly.Module): WebAssembly.Instance {
		try {
			return new WebAssembly.Instance(module, {
				env: { memory: this.#memory, exp: Math.exp },
			})
		} catch (error) {
			throw new InferError(
				'The diffuser kernel module does not link to the memory: a shared module needs a shared memory, and an unshared module an unshared one.',
				{ code: 'ARGUMENT', cause: error },
			)
		}
	}

	async #encode(
		prior: ReadonlyArray<Promise<unknown>>,
		prepared: Float32Array<ArrayBuffer>,
		width: number,
		height: number,
		signal: AbortSignal | undefined,
	): Promise<DiffuserLatent> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const { vae } = this.#context.architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const samples = this.#encodeVAE(prepared, height, width)
		await yieldTurn()
		this.#check(signal)
		return {
			width: width / vaeFactor,
			height: height / vaeFactor,
			channels: vae.channels,
			samples,
		}
	}

	async #decode(
		prior: ReadonlyArray<Promise<unknown>>,
		latent: DiffuserLatent,
		signal: AbortSignal | undefined,
	): Promise<Raster> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const { vae } = this.#context.architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const decoded = this.#decodeVAE(latent.samples, latent.height, latent.width)
		await yieldTurn()
		this.#check(signal)
		return rasterizeVAEOutput(
			decoded,
			latent.width * vaeFactor,
			latent.height * vaeFactor,
			vae.tiny === true,
		)
	}

	async #generate(
		prior: ReadonlyArray<Promise<unknown>>,
		request: DiffuserRequest,
	): Promise<DiffuserResult> {
		await Promise.allSettled(prior)
		this.#check(request.signal)
		const { architecture, limit } = this.#context
		const width = request.width ?? limit
		const height = request.height ?? limit
		const vaeFactor = 2 ** Math.max(0, architecture.vae.stages.length - 1)
		const latentWidth = width / vaeFactor
		const latentHeight = height / vaeFactor
		const latentPlane = latentHeight * latentWidth
		const guidance = request.guidance ?? architecture.schedule.guidance
		const seed = request.seed ?? Math.floor(Math.random() * 0x1_0000_0000) >>> 0
		const schedule = resolveDiffuserSchedule(architecture, request)
		const useCFG = architecture.unet.guidance === undefined && guidance > 1
		const unetInputs = architecture.unet.inputs ?? architecture.unet.channels
		const isInpaintUNet = unetInputs === 2 * architecture.unet.channels + 1

		const preparedImage =
			request.image === undefined
				? undefined
				: prepareDiffuserImage(request.image, width, height, architecture.vae.tiny === true)
		const z0 =
			preparedImage === undefined ? undefined : this.#encodeVAE(preparedImage, height, width)
		const latentMask =
			request.mask !== undefined
				? prepareDiffuserMask(request.mask, latentWidth, latentHeight)
				: isInpaintUNet
					? new Float32Array(latentPlane).fill(1)
					: undefined
		const maskedLatent = !isInpaintUNet
			? undefined
			: preparedImage !== undefined && request.mask !== undefined
				? this.#encodeVAE(
						this.#maskImage(preparedImage, prepareDiffuserMask(request.mask, width, height)),
						height,
						width,
					)
				: new Float32Array(latentPlane * architecture.unet.channels)

		const strength = request.strength ?? DIFFUSER_STRENGTH
		const totalSteps = schedule.steps.length
		const activeCount =
			z0 === undefined
				? totalSteps
				: strength === 0
					? 0
					: Math.max(1, Math.min(totalSteps, Math.floor(totalSteps * strength)))
		const activeSteps = schedule.steps.slice(totalSteps - activeCount)

		const cond = activeSteps.length > 0 ? this.#encodePrompt(request.prompt) : undefined
		const uncond =
			activeSteps.length > 0 && useCFG ? this.#encodePrompt(request.negative ?? '') : undefined
		await yieldTurn()
		this.#check(request.signal)

		const latentCount = latentPlane * architecture.unet.channels
		const firstStep = activeSteps[0]
		const [initStateScale, initNoiseScale] =
			z0 !== undefined && firstStep !== undefined
				? computeDiffuserNoiseScale(architecture.schedule, firstStep.timestep, firstStep.input)
				: ([0, schedule.scale] as const)
		const initialNoise =
			z0 === undefined || firstStep !== undefined
				? sampleDiffuserNoise(latentCount, seed, 0, DIFFUSER_NOISE_STREAM)
				: undefined
		const initialLatent =
			z0 === undefined
				? Float32Array.from(initialNoise ?? new Float32Array(latentCount), (value) =>
						Math.fround(value * initNoiseScale),
					)
				: firstStep === undefined
					? z0
					: Float32Array.from(z0, (value, idx) =>
							Math.fround(initStateScale * value + initNoiseScale * (initialNoise?.[idx] ?? 0)),
						)

		const useRepaint = z0 !== undefined && latentMask !== undefined && !isInpaintUNet
		const finalLatent = await activeSteps.reduce<Promise<Float32Array<ArrayBuffer>>>(
			async (previous, step, index) => {
				const current = await previous
				this.#check(request.signal)
				const scaled =
					step.input === 1
						? current
						: Float32Array.from(current, (value) => Math.fround(value * step.input))
				const unetInput =
					isInpaintUNet && latentMask !== undefined && maskedLatent !== undefined
						? this.#packInpaintInput(
								scaled,
								latentMask,
								maskedLatent,
								latentPlane,
								architecture.unet.channels,
							)
						: scaled
				const pred =
					useCFG && uncond !== undefined && cond !== undefined
						? this.#blendCFG(
								this.#runUNet(
									unetInput,
									latentHeight,
									latentWidth,
									step.timestep,
									uncond,
									guidance,
								),
								this.#runUNet(unetInput, latentHeight, latentWidth, step.timestep, cond, guidance),
								guidance,
							)
						: this.#runUNet(
								unetInput,
								latentHeight,
								latentWidth,
								step.timestep,
								cond ?? new Float32Array(0),
								guidance,
							)
				const stepNoise =
					step.noise > 0
						? sampleDiffuserNoise(latentCount, seed, index + 1, DIFFUSER_STEP_STREAM)
						: undefined
				const stepped = Float32Array.from(current, (value, pos) =>
					Math.fround(
						step.state * value +
							step.output * (pred[pos] ?? 0) +
							(stepNoise === undefined ? 0 : step.noise * (stepNoise[pos] ?? 0)),
					),
				)
				const next =
					useRepaint && z0 !== undefined && latentMask !== undefined
						? this.#blendRepaint(
								stepped,
								z0,
								latentMask,
								latentPlane,
								architecture.unet.channels,
								activeSteps[index + 1],
								seed,
								index + 1,
							)
						: stepped
				request.progress?.({
					step: index + 1,
					steps: activeSteps.length,
					timestep: step.timestep,
				})
				await yieldTurn()
				this.#check(request.signal)
				return next
			},
			Promise.resolve(initialLatent),
		)

		const decoded = this.#decodeVAE(finalLatent, latentHeight, latentWidth)
		const raster = rasterizeVAEOutput(decoded, width, height, architecture.vae.tiny === true)
		return { raster, seed, steps: activeSteps.length }
	}

	#encodePrompt(prompt: string): Float32Array<ArrayBuffer> {
		const { clip } = this.#context.architecture
		const weights = this.#weights.clip
		const tokens = this.#tokenizer.encode(prompt)
		const tokenEmb = this.#require(weights, 'embeddings.token_embedding.weight')
		const posEmb = this.#require(weights, 'embeddings.position_embedding.weight')
		if (tokenEmb.rows < clip.vocabulary || tokenEmb.columns !== clip.dimension) {
			throw new InferError(
				`CLIP token embedding shape [${tokenEmb.rows}, ${tokenEmb.columns}] is incompatible with [${clip.vocabulary}, ${clip.dimension}].`,
				{ code: 'FORMAT', context: { name: 'embeddings.token_embedding.weight' } },
			)
		}
		if (posEmb.rows < clip.length || posEmb.columns !== clip.dimension) {
			throw new InferError(
				`CLIP position embedding shape [${posEmb.rows}, ${posEmb.columns}] is incompatible with [${clip.length}, ${clip.dimension}].`,
				{ code: 'FORMAT', context: { name: 'embeddings.position_embedding.weight' } },
			)
		}
		const initial = new Float32Array(clip.length * clip.dimension)
		for (let pos = 0; pos < clip.length; pos += 1) {
			const tok = tokens[pos] ?? clip.pad
			const tokRow = this.#readRow(tokenEmb, tok)
			const posRow = this.#readRow(posEmb, pos)
			const base = pos * clip.dimension
			for (let d = 0; d < clip.dimension; d += 1) {
				initial[base + d] = Math.fround((tokRow[d] ?? 0) + (posRow[d] ?? 0))
			}
		}
		const runLayers = Math.max(0, clip.layers - (clip.skip - 1))
		const headDim = clip.dimension / clip.heads
		const encoded = Array.from({ length: runLayers }).reduce<Float32Array<ArrayBuffer>>(
			(state, _unused, layer) => {
				const prefix = `encoder.layers.${layer}`
				const norm1 = computeLayerNorm(
					state,
					this.#vector(weights, `${prefix}.layer_norm1.weight`),
					this.#vector(weights, `${prefix}.layer_norm1.bias`),
					clip.length,
					clip.dimension,
					clip.epsilon,
				)
				const q = this.#linear(norm1, clip.length, weights, `${prefix}.self_attn.q_proj`)
				const k = this.#linear(norm1, clip.length, weights, `${prefix}.self_attn.k_proj`)
				const v = this.#linear(norm1, clip.length, weights, `${prefix}.self_attn.v_proj`)
				const attended = attendDiffuser(
					q,
					k,
					v,
					clip.length,
					clip.length,
					clip.heads,
					headDim,
					true,
				)
				const attnOut = this.#linear(attended, clip.length, weights, `${prefix}.self_attn.out_proj`)
				const afterAttn = this.#addVectors(state, attnOut)
				const norm2 = computeLayerNorm(
					afterAttn,
					this.#vector(weights, `${prefix}.layer_norm2.weight`),
					this.#vector(weights, `${prefix}.layer_norm2.bias`),
					clip.length,
					clip.dimension,
					clip.epsilon,
				)
				const fc1 = this.#linear(norm2, clip.length, weights, `${prefix}.mlp.fc1`)
				const activated =
					clip.activation === 'quickgelu' ? computeQuickGELU(fc1) : computeExactGELU(fc1)
				const fc2 = this.#linear(activated, clip.length, weights, `${prefix}.mlp.fc2`)
				return this.#addVectors(afterAttn, fc2)
			},
			initial,
		)
		if (!clip.norm) return encoded
		return computeLayerNorm(
			encoded,
			this.#vector(weights, 'final_layer_norm.weight'),
			this.#vector(weights, 'final_layer_norm.bias'),
			clip.length,
			clip.dimension,
			clip.epsilon,
		)
	}

	#runUNet(
		latent: Float32Array<ArrayBuffer>,
		height: number,
		width: number,
		timestep: number,
		context: Float32Array<ArrayBuffer>,
		guidance: number,
	): Float32Array<ArrayBuffer> {
		const { clip, unet } = this.#context.architecture
		const weights = this.#weights.unet
		const tBase = computeTimestepEmbedding(timestep, unet.model, true, 0)
		const tInput =
			unet.guidance === undefined
				? tBase
				: this.#addVectors(
						tBase,
						this.#multiplyMatrix(
							computeTimestepEmbedding((guidance - 1) * 1000, unet.guidance, false, 1),
							1,
							this.#require(weights, 'time_embedding.cond_proj.weight'),
						),
					)
		const tMid = computeSiLU(this.#linear(tInput, 1, weights, 'time_embedding.linear_1'))
		const tEmb = this.#linear(tMid, 1, weights, 'time_embedding.linear_2')
		const stem = this.#conv(
			latent,
			height,
			width,
			unet.inputs ?? unet.channels,
			weights,
			'conv_in',
			1,
			1,
		)

		const downState = unet.stages.reduce<{
			readonly values: Float32Array<ArrayBuffer>
			readonly channels: number
			readonly height: number
			readonly width: number
			readonly skips: ReadonlyArray<{
				readonly values: Float32Array<ArrayBuffer>
				readonly channels: number
				readonly height: number
				readonly width: number
			}>
		}>(
			(acc, stage, s) => {
				const afterBlocks = Array.from({ length: stage.layers }).reduce<typeof acc>(
					(prev, _unused, l) => {
						const res = this.#runResNet(
							prev.values,
							prev.channels,
							stage.channels,
							prev.height,
							prev.width,
							unet.groups,
							unet.epsilon,
							`down_blocks.${s}.resnets.${l}`,
							weights,
							tEmb,
						)
						const next =
							stage.transformers > 0
								? this.#runSpatialTransformer(
										res,
										stage.channels,
										prev.height,
										prev.width,
										context,
										clip.length,
										unet.groups,
										stage.transformers,
										stage.heads,
										stage.head,
										stage.cross === true,
										`down_blocks.${s}.attentions.${l}`,
										weights,
									)
								: res
						return {
							values: next,
							channels: stage.channels,
							height: prev.height,
							width: prev.width,
							skips: [
								...prev.skips,
								{ values: next, channels: stage.channels, height: prev.height, width: prev.width },
							],
						}
					},
					acc,
				)
				if (!stage.downsample) return afterBlocks
				const nextHeight = Math.floor((afterBlocks.height + 1) / 2)
				const nextWidth = Math.floor((afterBlocks.width + 1) / 2)
				const ds = this.#conv(
					afterBlocks.values,
					afterBlocks.height,
					afterBlocks.width,
					afterBlocks.channels,
					weights,
					`down_blocks.${s}.downsamplers.0.conv`,
					2,
					1,
				)
				return {
					values: ds,
					channels: afterBlocks.channels,
					height: nextHeight,
					width: nextWidth,
					skips: [
						...afterBlocks.skips,
						{
							values: ds,
							channels: afterBlocks.channels,
							height: nextHeight,
							width: nextWidth,
						},
					],
				}
			},
			{
				values: stem,
				channels: unet.model,
				height,
				width,
				skips: [{ values: stem, channels: unet.model, height, width }],
			},
		)

		const midRes0 =
			unet.middle === undefined
				? undefined
				: this.#runResNet(
						downState.values,
						downState.channels,
						downState.channels,
						downState.height,
						downState.width,
						unet.groups,
						unet.epsilon,
						'mid_block.resnets.0',
						weights,
						tEmb,
					)
		const midAttn =
			unet.middle === undefined || midRes0 === undefined
				? undefined
				: unet.middle.transformers > 0
					? this.#runSpatialTransformer(
							midRes0,
							downState.channels,
							downState.height,
							downState.width,
							context,
							clip.length,
							unet.groups,
							unet.middle.transformers,
							unet.middle.heads,
							unet.middle.head,
							false,
							'mid_block.attentions.0',
							weights,
						)
					: midRes0
		const midValues =
			unet.middle === undefined || midAttn === undefined
				? downState.values
				: this.#runResNet(
						midAttn,
						downState.channels,
						downState.channels,
						downState.height,
						downState.width,
						unet.groups,
						unet.epsilon,
						'mid_block.resnets.1',
						weights,
						tEmb,
					)

		const upState = unet.stages.reduce<{
			readonly values: Float32Array<ArrayBuffer>
			readonly channels: number
			readonly height: number
			readonly width: number
			readonly skips: ReadonlyArray<{
				readonly values: Float32Array<ArrayBuffer>
				readonly channels: number
				readonly height: number
				readonly width: number
			}>
		}>(
			(acc, _unused, u) => {
				const stage = unet.stages[unet.stages.length - 1 - u]
				if (stage === undefined) return acc
				const afterBlocks = Array.from({ length: stage.layers + 1 }).reduce<typeof acc>(
					(prev, _block, l) => {
						const skip = prev.skips[prev.skips.length - 1]
						if (skip === undefined) {
							throw new InferError('UNet skip stack exhausted during up-stage decoding.', {
								code: 'FORMAT',
								context: { stage: u, block: l },
							})
						}
						const merged = concatChannels(
							prev.values,
							skip.values,
							prev.height * prev.width,
							prev.channels,
							skip.channels,
						)
						const res = this.#runResNet(
							merged,
							prev.channels + skip.channels,
							stage.channels,
							prev.height,
							prev.width,
							unet.groups,
							unet.epsilon,
							`up_blocks.${u}.resnets.${l}`,
							weights,
							tEmb,
						)
						const next =
							stage.transformers > 0
								? this.#runSpatialTransformer(
										res,
										stage.channels,
										prev.height,
										prev.width,
										context,
										clip.length,
										unet.groups,
										stage.transformers,
										stage.heads,
										stage.head,
										stage.cross === true,
										`up_blocks.${u}.attentions.${l}`,
										weights,
									)
								: res
						return {
							values: next,
							channels: stage.channels,
							height: prev.height,
							width: prev.width,
							skips: prev.skips.slice(0, -1),
						}
					},
					acc,
				)
				const pairedDown = unet.stages[unet.stages.length - 2 - u]
				if (pairedDown === undefined || !pairedDown.downsample) return afterBlocks
				const up = upsampleNearest2x(
					afterBlocks.values,
					afterBlocks.height,
					afterBlocks.width,
					afterBlocks.channels,
				)
				const upHeight = afterBlocks.height * 2
				const upWidth = afterBlocks.width * 2
				const upConv = this.#conv(
					up,
					upHeight,
					upWidth,
					afterBlocks.channels,
					weights,
					`up_blocks.${u}.upsamplers.0.conv`,
					1,
					1,
				)
				return {
					values: upConv,
					channels: afterBlocks.channels,
					height: upHeight,
					width: upWidth,
					skips: afterBlocks.skips,
				}
			},
			{
				values: midValues,
				channels: downState.channels,
				height: downState.height,
				width: downState.width,
				skips: downState.skips,
			},
		)

		const normOut = computeGroupNorm(
			upState.values,
			this.#vector(weights, 'conv_norm_out.weight'),
			this.#vector(weights, 'conv_norm_out.bias'),
			upState.height * upState.width,
			upState.channels,
			unet.groups,
			unet.epsilon,
		)
		return this.#conv(
			computeSiLU(normOut),
			upState.height,
			upState.width,
			upState.channels,
			weights,
			'conv_out',
			1,
			1,
		)
	}

	#encodeVAE(
		image: Float32Array<ArrayBuffer>,
		height: number,
		width: number,
	): Float32Array<ArrayBuffer> {
		const { vae } = this.#context.architecture
		const weights = this.#weights.vae
		const encStages = vae.stages.toReversed()
		const encLayers =
			vae.tiny === true
				? vae.layers.toReversed()
				: vae.layers.toReversed().map((count) => Math.max(1, count - 1))
		const c0 = encStages[0] ?? 16
		if (vae.tiny === true) {
			const stem = this.#conv(image, height, width, vae.out, weights, 'encoder.conv_in', 1, 1)
			const last = encStages.reduce<{
				readonly values: Float32Array<ArrayBuffer>
				readonly channels: number
				readonly height: number
				readonly width: number
			}>(
				(acc, stageChannels, s) => {
					const blockCount = encLayers[s] ?? 1
					const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
						(prev, _unused, l) => {
							const prefix = `encoder.down_blocks.${s}.resnets.${l}`
							const c1 = computeReLU(
								this.#conv(
									prev.values,
									prev.height,
									prev.width,
									prev.channels,
									weights,
									`${prefix}.conv1`,
									1,
									1,
								),
							)
							const c2 = computeReLU(
								this.#conv(
									c1,
									prev.height,
									prev.width,
									stageChannels,
									weights,
									`${prefix}.conv2`,
									1,
									1,
								),
							)
							const c3 = this.#conv(
								c2,
								prev.height,
								prev.width,
								stageChannels,
								weights,
								`${prefix}.conv3`,
								1,
								1,
							)
							const skip =
								prev.channels === stageChannels && !weights.has(`${prefix}.conv_shortcut.weight`)
									? prev.values
									: this.#conv(
											prev.values,
											prev.height,
											prev.width,
											prev.channels,
											weights,
											`${prefix}.conv_shortcut`,
											1,
											0,
										)
							return {
								values: computeReLU(this.#addVectors(c3, skip)),
								channels: stageChannels,
								height: prev.height,
								width: prev.width,
							}
						},
						acc,
					)
					if (s >= encStages.length - 1) return afterBlocks
					const nextChannels = encStages[s + 1] ?? afterBlocks.channels
					const nextHeight = Math.floor((afterBlocks.height + 2 - 3) / 2) + 1
					const nextWidth = Math.floor((afterBlocks.width + 2 - 3) / 2) + 1
					const ds = this.#conv(
						afterBlocks.values,
						afterBlocks.height,
						afterBlocks.width,
						afterBlocks.channels,
						weights,
						`encoder.down_blocks.${s}.downsamplers.0.conv`,
						2,
						1,
					)
					return {
						values: ds,
						channels: nextChannels,
						height: nextHeight,
						width: nextWidth,
					}
				},
				{ values: stem, channels: c0, height, width },
			)
			const raw = this.#conv(
				last.values,
				last.height,
				last.width,
				last.channels,
				weights,
				'encoder.conv_out',
				1,
				1,
			)
			return vae.scale === 1 && vae.shift === 0
				? raw
				: Float32Array.from(raw, (value) => Math.fround((value - vae.shift) * vae.scale))
		}
		const stem = this.#conv(image, height, width, vae.out, weights, 'encoder.conv_in', 1, 1)
		const asymmetric = vae.padded !== true
		const down = encStages.reduce<{
			readonly values: Float32Array<ArrayBuffer>
			readonly channels: number
			readonly height: number
			readonly width: number
		}>(
			(acc, stageChannels, s) => {
				const blockCount = encLayers[s] ?? 1
				const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
					(prev, _unused, l) => ({
						values: this.#runResNet(
							prev.values,
							prev.channels,
							stageChannels,
							prev.height,
							prev.width,
							vae.groups,
							vae.epsilon,
							`encoder.down_blocks.${s}.resnets.${l}`,
							weights,
						),
						channels: stageChannels,
						height: prev.height,
						width: prev.width,
					}),
					acc,
				)
				if (s >= encStages.length - 1) return afterBlocks
				const pad = asymmetric ? 0 : 1
				const nextHeight = asymmetric
					? Math.floor((afterBlocks.height + 1 - 3) / 2) + 1
					: Math.floor((afterBlocks.height + 2 - 3) / 2) + 1
				const nextWidth = asymmetric
					? Math.floor((afterBlocks.width + 1 - 3) / 2) + 1
					: Math.floor((afterBlocks.width + 2 - 3) / 2) + 1
				const ds = this.#conv(
					afterBlocks.values,
					afterBlocks.height,
					afterBlocks.width,
					afterBlocks.channels,
					weights,
					`encoder.down_blocks.${s}.downsamplers.0.conv`,
					2,
					pad,
					asymmetric,
				)
				return {
					values: ds,
					channels: afterBlocks.channels,
					height: nextHeight,
					width: nextWidth,
				}
			},
			{ values: stem, channels: c0, height, width },
		)
		const mid0 = this.#runResNet(
			down.values,
			down.channels,
			down.channels,
			down.height,
			down.width,
			vae.groups,
			vae.epsilon,
			'encoder.mid_block.resnets.0',
			weights,
		)
		const midAttn = vae.attention
			? this.#runVAEMidAttention(
					mid0,
					down.channels,
					down.height,
					down.width,
					vae.groups,
					vae.epsilon,
					weights,
					'encoder.mid_block.attentions.0',
				)
			: mid0
		const mid1 = this.#runResNet(
			midAttn,
			down.channels,
			down.channels,
			down.height,
			down.width,
			vae.groups,
			vae.epsilon,
			'encoder.mid_block.resnets.1',
			weights,
		)
		const normOut = computeGroupNorm(
			mid1,
			this.#vector(weights, 'encoder.conv_norm_out.weight'),
			this.#vector(weights, 'encoder.conv_norm_out.bias'),
			down.height * down.width,
			down.channels,
			vae.groups,
			vae.epsilon,
		)
		const convOut = this.#conv(
			computeSiLU(normOut),
			down.height,
			down.width,
			down.channels,
			weights,
			'encoder.conv_out',
			1,
			1,
		)
		const moments =
			vae.pre === true
				? this.#conv(
						convOut,
						down.height,
						down.width,
						vae.channels * 2,
						weights,
						'quant_conv',
						1,
						0,
					)
				: convOut
		const pixels = down.height * down.width
		const out = new Float32Array(pixels * vae.channels)
		for (let p = 0; p < pixels; p += 1) {
			const srcBase = p * (vae.channels * 2)
			const dstBase = p * vae.channels
			for (let c = 0; c < vae.channels; c += 1) {
				out[dstBase + c] = Math.fround(((moments[srcBase + c] ?? 0) - vae.shift) * vae.scale)
			}
		}
		return out
	}

	#decodeVAE(
		latent: Float32Array<ArrayBuffer>,
		height: number,
		width: number,
	): Float32Array<ArrayBuffer> {
		const { vae } = this.#context.architecture
		const weights = this.#weights.vae
		const unscaled = Float32Array.from(latent, (value) =>
			Math.fround(value / vae.scale + vae.shift),
		)
		const c0 = vae.stages[0] ?? 16
		if (vae.tiny === true) {
			const clamped = Float32Array.from(unscaled, (value) => Math.fround(Math.tanh(value / 3) * 3))
			const stem = computeReLU(
				this.#conv(clamped, height, width, vae.channels, weights, 'decoder.conv_in', 1, 1),
			)
			const last = vae.stages.reduce<{
				readonly values: Float32Array<ArrayBuffer>
				readonly channels: number
				readonly height: number
				readonly width: number
			}>(
				(acc, stageChannels, u) => {
					const blockCount = vae.layers[u] ?? 1
					const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
						(prev, _unused, l) => {
							const prefix = `decoder.up_blocks.${u}.resnets.${l}`
							const c1 = computeReLU(
								this.#conv(
									prev.values,
									prev.height,
									prev.width,
									prev.channels,
									weights,
									`${prefix}.conv1`,
									1,
									1,
								),
							)
							const c2 = computeReLU(
								this.#conv(
									c1,
									prev.height,
									prev.width,
									stageChannels,
									weights,
									`${prefix}.conv2`,
									1,
									1,
								),
							)
							const c3 = this.#conv(
								c2,
								prev.height,
								prev.width,
								stageChannels,
								weights,
								`${prefix}.conv3`,
								1,
								1,
							)
							const skip =
								prev.channels === stageChannels && !weights.has(`${prefix}.conv_shortcut.weight`)
									? prev.values
									: this.#conv(
											prev.values,
											prev.height,
											prev.width,
											prev.channels,
											weights,
											`${prefix}.conv_shortcut`,
											1,
											0,
										)
							return {
								values: computeReLU(this.#addVectors(c3, skip)),
								channels: stageChannels,
								height: prev.height,
								width: prev.width,
							}
						},
						acc,
					)
					if (u >= vae.stages.length - 1) return afterBlocks
					const up = upsampleNearest2x(
						afterBlocks.values,
						afterBlocks.height,
						afterBlocks.width,
						afterBlocks.channels,
					)
					const upHeight = afterBlocks.height * 2
					const upWidth = afterBlocks.width * 2
					const upConv = this.#conv(
						up,
						upHeight,
						upWidth,
						afterBlocks.channels,
						weights,
						`decoder.up_blocks.${u}.upsamplers.0.conv`,
						1,
						1,
					)
					return {
						values: upConv,
						channels: afterBlocks.channels,
						height: upHeight,
						width: upWidth,
					}
				},
				{ values: stem, channels: c0, height, width },
			)
			return this.#conv(
				last.values,
				last.height,
				last.width,
				last.channels,
				weights,
				'decoder.conv_out',
				1,
				1,
			)
		}

		const entry = vae.post
			? this.#conv(unscaled, height, width, vae.channels, weights, 'post_quant_conv', 1, 0)
			: unscaled
		const stem = this.#conv(entry, height, width, vae.channels, weights, 'decoder.conv_in', 1, 1)
		const mid0 = this.#runResNet(
			stem,
			c0,
			c0,
			height,
			width,
			vae.groups,
			vae.epsilon,
			'decoder.mid_block.resnets.0',
			weights,
		)
		const midAttn = vae.attention
			? this.#runVAEMidAttention(
					mid0,
					c0,
					height,
					width,
					vae.groups,
					vae.epsilon,
					weights,
					'decoder.mid_block.attentions.0',
				)
			: mid0
		const mid1 = this.#runResNet(
			midAttn,
			c0,
			c0,
			height,
			width,
			vae.groups,
			vae.epsilon,
			'decoder.mid_block.resnets.1',
			weights,
		)
		const last = vae.stages.reduce<{
			readonly values: Float32Array<ArrayBuffer>
			readonly channels: number
			readonly height: number
			readonly width: number
		}>(
			(acc, stageChannels, u) => {
				const blockCount = vae.layers[u] ?? 1
				const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
					(prev, _unused, l) => ({
						values: this.#runResNet(
							prev.values,
							prev.channels,
							stageChannels,
							prev.height,
							prev.width,
							vae.groups,
							vae.epsilon,
							`decoder.up_blocks.${u}.resnets.${l}`,
							weights,
						),
						channels: stageChannels,
						height: prev.height,
						width: prev.width,
					}),
					acc,
				)
				if (u >= vae.stages.length - 1) return afterBlocks
				const up = upsampleNearest2x(
					afterBlocks.values,
					afterBlocks.height,
					afterBlocks.width,
					afterBlocks.channels,
				)
				const upHeight = afterBlocks.height * 2
				const upWidth = afterBlocks.width * 2
				const upConv = this.#conv(
					up,
					upHeight,
					upWidth,
					afterBlocks.channels,
					weights,
					`decoder.up_blocks.${u}.upsamplers.0.conv`,
					1,
					1,
				)
				return {
					values: upConv,
					channels: afterBlocks.channels,
					height: upHeight,
					width: upWidth,
				}
			},
			{ values: mid1, channels: c0, height, width },
		)
		const normOut = computeGroupNorm(
			last.values,
			this.#vector(weights, 'decoder.conv_norm_out.weight'),
			this.#vector(weights, 'decoder.conv_norm_out.bias'),
			last.height * last.width,
			last.channels,
			vae.groups,
			vae.epsilon,
		)
		return this.#conv(
			computeSiLU(normOut),
			last.height,
			last.width,
			last.channels,
			weights,
			'decoder.conv_out',
			1,
			1,
		)
	}

	#runResNet(
		input: Float32Array<ArrayBuffer>,
		inChannels: number,
		outChannels: number,
		height: number,
		width: number,
		groups: number,
		epsilon: number,
		prefix: string,
		weights: ReadonlyMap<string, DiffuserTensor>,
		timeEmbedding?: Float32Array<ArrayBuffer>,
	): Float32Array<ArrayBuffer> {
		const pixels = height * width
		const norm1 = computeGroupNorm(
			input,
			this.#vector(weights, `${prefix}.norm1.weight`),
			this.#vector(weights, `${prefix}.norm1.bias`),
			pixels,
			inChannels,
			groups,
			epsilon,
		)
		const conv1 = this.#conv(
			computeSiLU(norm1),
			height,
			width,
			inChannels,
			weights,
			`${prefix}.conv1`,
			1,
			1,
		)
		const afterTime =
			timeEmbedding === undefined
				? conv1
				: this.#addChannelBias(
						conv1,
						this.#linear(computeSiLU(timeEmbedding), 1, weights, `${prefix}.time_emb_proj`),
						pixels,
						outChannels,
					)
		const norm2 = computeGroupNorm(
			afterTime,
			this.#vector(weights, `${prefix}.norm2.weight`),
			this.#vector(weights, `${prefix}.norm2.bias`),
			pixels,
			outChannels,
			groups,
			epsilon,
		)
		const conv2 = this.#conv(
			computeSiLU(norm2),
			height,
			width,
			outChannels,
			weights,
			`${prefix}.conv2`,
			1,
			1,
		)
		const skip =
			inChannels === outChannels && !weights.has(`${prefix}.conv_shortcut.weight`)
				? input
				: this.#conv(input, height, width, inChannels, weights, `${prefix}.conv_shortcut`, 1, 0)
		return this.#addVectors(conv2, skip)
	}

	#runSpatialTransformer(
		input: Float32Array<ArrayBuffer>,
		channels: number,
		height: number,
		width: number,
		context: Float32Array<ArrayBuffer>,
		contextLength: number,
		groups: number,
		transformers: number,
		heads: number,
		head: number,
		cross: boolean,
		prefix: string,
		weights: ReadonlyMap<string, DiffuserTensor>,
	): Float32Array<ArrayBuffer> {
		const pixels = height * width
		const inner = heads * head
		// Transformer2DModel outer GroupNorm uses 1e-6 across SD 1.x, SD 2.x, LCM, and SDXS.
		const normed = computeGroupNorm(
			input,
			this.#vector(weights, `${prefix}.norm.weight`),
			this.#vector(weights, `${prefix}.norm.bias`),
			pixels,
			channels,
			groups,
			1e-6,
		)
		const projected = this.#linear(normed, pixels, weights, `${prefix}.proj_in`)
		const transformed = Array.from({ length: transformers }).reduce<Float32Array<ArrayBuffer>>(
			(state, _unused, block) => {
				const bp = `${prefix}.transformer_blocks.${block}`
				const norm1 = computeLayerNorm(
					state,
					this.#vector(weights, `${bp}.norm1.weight`),
					this.#vector(weights, `${bp}.norm1.bias`),
					pixels,
					inner,
					1e-5,
				)
				const kv1 = cross ? context : norm1
				const kv1Length = cross ? contextLength : pixels
				const q1 = this.#multiplyMatrix(
					norm1,
					pixels,
					this.#require(weights, `${bp}.attn1.to_q.weight`),
				)
				const k1 = this.#multiplyMatrix(
					kv1,
					kv1Length,
					this.#require(weights, `${bp}.attn1.to_k.weight`),
				)
				const v1 = this.#multiplyMatrix(
					kv1,
					kv1Length,
					this.#require(weights, `${bp}.attn1.to_v.weight`),
				)
				const a1 = attendDiffuser(q1, k1, v1, pixels, kv1Length, heads, head, false)
				const h1 = this.#addVectors(
					state,
					this.#linear(a1, pixels, weights, `${bp}.attn1.to_out.0`),
				)
				const norm2 = computeLayerNorm(
					h1,
					this.#vector(weights, `${bp}.norm2.weight`),
					this.#vector(weights, `${bp}.norm2.bias`),
					pixels,
					inner,
					1e-5,
				)
				const q2 = this.#multiplyMatrix(
					norm2,
					pixels,
					this.#require(weights, `${bp}.attn2.to_q.weight`),
				)
				const k2 = this.#multiplyMatrix(
					context,
					contextLength,
					this.#require(weights, `${bp}.attn2.to_k.weight`),
				)
				const v2 = this.#multiplyMatrix(
					context,
					contextLength,
					this.#require(weights, `${bp}.attn2.to_v.weight`),
				)
				const a2 = attendDiffuser(q2, k2, v2, pixels, contextLength, heads, head, false)
				const h2 = this.#addVectors(h1, this.#linear(a2, pixels, weights, `${bp}.attn2.to_out.0`))
				const norm3 = computeLayerNorm(
					h2,
					this.#vector(weights, `${bp}.norm3.weight`),
					this.#vector(weights, `${bp}.norm3.bias`),
					pixels,
					inner,
					1e-5,
				)
				const gegluIn = this.#linear(norm3, pixels, weights, `${bp}.ff.net.0.proj`)
				const gegluOut = computeGEGLU(gegluIn, pixels, gegluIn.length / (pixels * 2))
				const ffOut = this.#linear(gegluOut, pixels, weights, `${bp}.ff.net.2`)
				return this.#addVectors(h2, ffOut)
			},
			projected,
		)
		const projOut = this.#linear(transformed, pixels, weights, `${prefix}.proj_out`)
		return this.#addVectors(input, projOut)
	}

	#runVAEMidAttention(
		input: Float32Array<ArrayBuffer>,
		channels: number,
		height: number,
		width: number,
		groups: number,
		epsilon: number,
		weights: ReadonlyMap<string, DiffuserTensor>,
		prefix: string,
	): Float32Array<ArrayBuffer> {
		const pixels = height * width
		const normed = computeGroupNorm(
			input,
			this.#vector(weights, `${prefix}.group_norm.weight`),
			this.#vector(weights, `${prefix}.group_norm.bias`),
			pixels,
			channels,
			groups,
			epsilon,
		)
		const q = this.#linear(normed, pixels, weights, `${prefix}.to_q`)
		const k = this.#linear(normed, pixels, weights, `${prefix}.to_k`)
		const v = this.#linear(normed, pixels, weights, `${prefix}.to_v`)
		const attended = attendDiffuser(q, k, v, pixels, pixels, 1, channels, false)
		const projected = this.#linear(attended, pixels, weights, `${prefix}.to_out`)
		return this.#addVectors(input, projected)
	}

	#conv(
		input: Float32Array<ArrayBuffer>,
		height: number,
		width: number,
		inChannels: number,
		weights: ReadonlyMap<string, DiffuserTensor>,
		prefix: string,
		stride: number,
		pad: number,
		asymmetric = false,
	): Float32Array<ArrayBuffer> {
		const weight = this.#require(weights, `${prefix}.weight`)
		const bias = this.#optional(weights, `${prefix}.bias`)
		const kernelHeight = weight.shape.length === 4 ? (weight.shape[1] ?? 1) : 1
		const kernelWidth = weight.shape.length === 4 ? (weight.shape[2] ?? 1) : 1
		if (kernelHeight === 1 && kernelWidth === 1 && stride === 1 && pad === 0 && !asymmetric) {
			return this.#multiplyMatrix(input, height * width, weight, bias)
		}
		const padTotal = asymmetric ? 1 : 2 * pad
		const outHeight = Math.floor((height + padTotal - kernelHeight) / stride) + 1
		const outWidth = Math.floor((width + padTotal - kernelWidth) / stride) + 1
		const colWidth = kernelHeight * kernelWidth * inChannels
		const stripRows = Math.max(
			1,
			Math.min(outHeight, Math.floor(DIFFUSER_STRIP_LIMIT / (outWidth * colWidth * 4))),
		)
		const output = new Float32Array(outHeight * outWidth * weight.rows)
		for (let rowStart = 0; rowStart < outHeight; rowStart += stripRows) {
			const rowCount = Math.min(stripRows, outHeight - rowStart)
			const strip = packIm2ColStrip(
				input,
				height,
				width,
				inChannels,
				kernelHeight,
				kernelWidth,
				stride,
				pad,
				rowStart,
				rowCount,
				outWidth,
			)
			const chunk = this.#multiplyMatrix(strip, rowCount * outWidth, weight, bias)
			output.set(chunk, rowStart * outWidth * weight.rows)
		}
		return output
	}

	#linear(
		input: Float32Array<ArrayBuffer>,
		count: number,
		weights: ReadonlyMap<string, DiffuserTensor>,
		prefix: string,
	): Float32Array<ArrayBuffer> {
		return this.#multiplyMatrix(
			input,
			count,
			this.#require(weights, `${prefix}.weight`),
			this.#optional(weights, `${prefix}.bias`),
		)
	}

	#multiplyMatrix(
		input: Float32Array<ArrayBuffer>,
		count: number,
		tensor: DiffuserTensor,
		bias?: DiffuserTensor,
	): Float32Array<ArrayBuffer> {
		const { rows, columns, format, offset } = tensor
		const output = new Float32Array(count * rows)
		if (count === 0) return output
		const checkedBias = bias === undefined ? undefined : this.#checkTensor(bias, 'bias')
		const biasVec =
			checkedBias === undefined
				? undefined
				: widenTensor(
						new Uint8Array(this.#memory.buffer, checkedBias.offset, checkedBias.bytes),
						checkedBias.format,
					)
		const actBytes = this.#layout.quantized - this.#layout.activations
		const quantBytes = this.#layout.length - this.#layout.quantized
		const isQuantized = format !== 'F32' && format !== 'F16' && format !== 'BF16'
		if ((columns + rows) * 4 + DIFFUSER_ALIGNMENT > actBytes) {
			throw new InferError(
				`Diffuser matrix multiply [${rows}, ${columns}] exceeds activation workspace (${actBytes} bytes).`,
				{ code: 'FORMAT', context: { rows, columns, actBytes } },
			)
		}
		if (format === 'F16' && columns * 4 > quantBytes) {
			throw new InferError(
				`Diffuser F16 matrix multiply [${rows}, ${columns}] exceeds band scratch (${quantBytes} bytes).`,
				{ code: 'FORMAT', context: { rows, columns, quantBytes } },
			)
		}
		if (isQuantized && computeActivationBytes(format, columns) > quantBytes) {
			throw new InferError(
				`Diffuser ${format} matrix multiply [${rows}, ${columns}] exceeds quantized scratch (${quantBytes} bytes).`,
				{ code: 'FORMAT', context: { rows, columns, format, quantBytes } },
			)
		}
		const maxActChunk = Math.max(
			1,
			Math.floor((actBytes - DIFFUSER_ALIGNMENT) / ((columns + rows) * 4)),
		)
		const maxChunk = isQuantized
			? Math.min(
					maxActChunk,
					Math.max(1, Math.floor(quantBytes / computeActivationBytes(format, columns))),
				)
			: maxActChunk
		const view = this.#view
		const u16 = this.#u16
		const halfTable = this.#halfTable
		const inByteOffset = this.#layout.activations
		const inFloatOffset = inByteOffset / 4
		const quantByteOffset = this.#layout.quantized
		const quantFloatOffset = quantByteOffset / 4
		const canWasmFloat = this.#instance !== undefined && columns % 4 === 0

		for (let tokenStart = 0; tokenStart < count; tokenStart += maxChunk) {
			const chunkCount = Math.min(maxChunk, count - tokenStart)
			view.set(
				input.subarray(tokenStart * columns, (tokenStart + chunkCount) * columns),
				inFloatOffset,
			)
			const outByteOffset = inByteOffset + alignOffset(chunkCount * columns * 4, DIFFUSER_ALIGNMENT)
			const outFloatOffset = outByteOffset / 4
			if (format === 'F16') {
				const bandLimit = Math.max(
					1,
					Math.min(DIFFUSER_BAND_ROWS, Math.floor(quantBytes / (columns * 4))),
				)
				for (let rowStart = 0; rowStart < rows; rowStart += bandLimit) {
					const bandRows = Math.min(bandLimit, rows - rowStart)
					const bandElements = bandRows * columns
					const srcHalfBase = offset / 2 + rowStart * columns
					for (let i = 0; i < bandElements; i += 1) {
						view[quantFloatOffset + i] = halfTable[u16[srcHalfBase + i] ?? 0] ?? 0
					}
					if (canWasmFloat && this.#instance !== undefined) {
						readExport(this.#instance, 'multiply')(
							quantByteOffset,
							inByteOffset,
							outByteOffset + rowStart * 4,
							bandRows,
							columns,
							chunkCount,
							rows,
							0,
							bandRows,
						)
					} else {
						multiplyRows(
							this.#memory,
							quantByteOffset,
							inByteOffset,
							outByteOffset + rowStart * 4,
							bandRows,
							columns,
							chunkCount,
							rows,
							0,
							bandRows,
						)
					}
				}
			} else if (format === 'F32') {
				if (canWasmFloat && this.#instance !== undefined) {
					readExport(this.#instance, 'multiply')(
						offset,
						inByteOffset,
						outByteOffset,
						rows,
						columns,
						chunkCount,
						rows,
						0,
						rows,
					)
				} else {
					multiplyRows(
						this.#memory,
						offset,
						inByteOffset,
						outByteOffset,
						rows,
						columns,
						chunkCount,
						rows,
						0,
						rows,
					)
				}
			} else if (format === 'BF16') {
				if (canWasmFloat && this.#instance !== undefined) {
					readExport(this.#instance, 'multiplyBF16')(
						offset,
						inByteOffset,
						outByteOffset,
						rows,
						columns,
						chunkCount,
						rows,
						0,
						rows,
					)
				} else {
					multiplyBF16Rows(
						this.#memory,
						offset,
						inByteOffset,
						outByteOffset,
						rows,
						columns,
						chunkCount,
						rows,
						0,
						rows,
					)
				}
			} else {
				this.#multiplyQuantized(
					format,
					offset,
					inByteOffset,
					quantByteOffset,
					outByteOffset,
					rows,
					columns,
					chunkCount,
				)
			}
			if (biasVec === undefined) {
				output.set(
					view.subarray(outFloatOffset, outFloatOffset + chunkCount * rows),
					tokenStart * rows,
				)
			} else {
				for (let t = 0; t < chunkCount; t += 1) {
					const srcRow = outFloatOffset + t * rows
					const dstRow = (tokenStart + t) * rows
					for (let r = 0; r < rows; r += 1) {
						output[dstRow + r] = Math.fround((view[srcRow + r] ?? 0) + (biasVec[r] ?? 0))
					}
				}
			}
		}
		return output
	}

	#multiplyQuantized(
		format: Exclude<WeightFormat, 'F32' | 'BF16'>,
		weightOffset: number,
		inByteOffset: number,
		quantByteOffset: number,
		outByteOffset: number,
		rows: number,
		columns: number,
		count: number,
	): void {
		const activation = ACTIVATION_FORMATS[format]
		if (this.#instance !== undefined) {
			readExport(this.#instance, `quantize${activation}`)(
				inByteOffset,
				quantByteOffset,
				columns,
				count,
			)
			readExport(this.#instance, renderMultiplyExport(format))(
				weightOffset,
				quantByteOffset,
				outByteOffset,
				rows,
				columns,
				count,
				rows,
				0,
				rows,
			)
			return
		}
		quantizeInputRows(this.#memory, format, inByteOffset / 4, quantByteOffset, count, columns)
		const dot =
			format === 'Q8_0'
				? computeQ8_0Dot
				: format === 'Q5_0'
					? computeQ5_0Dot
					: format === 'Q4_K'
						? computeQ4_KDot
						: computeQ6_KDot
		multiplyBlockRows(
			this.#memory,
			dot,
			format,
			weightOffset,
			quantByteOffset,
			outByteOffset,
			rows,
			columns,
			count,
			rows,
			0,
			rows,
		)
	}

	#readRow(tensor: DiffuserTensor, rowIndex: number): Float32Array<ArrayBuffer> {
		if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= tensor.rows) {
			throw new InferError(
				`Diffuser embedding row index ${String(rowIndex)} is outside 0..${tensor.rows - 1}.`,
				{ code: 'ARGUMENT', context: { rowIndex, rows: tensor.rows } },
			)
		}
		const block = GGUF_BLOCKS[tensor.format]
		const rowBytes = (tensor.columns / block.elements) * block.bytes
		const slice = new Uint8Array(this.#memory.buffer, tensor.offset + rowIndex * rowBytes, rowBytes)
		return widenTensor(slice, tensor.format)
	}

	#vector(map: ReadonlyMap<string, DiffuserTensor>, name: string): Float32Array<ArrayBuffer> {
		const tensor = this.#require(map, name)
		return widenTensor(
			new Uint8Array(this.#memory.buffer, tensor.offset, tensor.bytes),
			tensor.format,
		)
	}

	#require(map: ReadonlyMap<string, DiffuserTensor>, name: string): DiffuserTensor {
		const tensor = map.get(name)
		if (tensor === undefined) {
			throw new InferError(`Missing diffuser weight tensor "${name}".`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		return this.#checkTensor(tensor, name)
	}

	#optional(map: ReadonlyMap<string, DiffuserTensor>, name: string): DiffuserTensor | undefined {
		const tensor = map.get(name)
		return tensor === undefined ? undefined : this.#checkTensor(tensor, name)
	}

	#checkTensor(tensor: DiffuserTensor, name: string): DiffuserTensor {
		const block = GGUF_BLOCKS[tensor.format]
		const alignment =
			tensor.format === 'F32' ? 4 : tensor.format === 'F16' || tensor.format === 'BF16' ? 2 : 1
		const length = this.#memory.buffer.byteLength
		const expectedBytes =
			Number.isInteger(tensor.rows) &&
			tensor.rows > 0 &&
			Number.isInteger(tensor.columns) &&
			tensor.columns > 0 &&
			tensor.columns % block.elements === 0
				? tensor.rows * (tensor.columns / block.elements) * block.bytes
				: -1
		if (
			!Number.isInteger(tensor.offset) ||
			tensor.offset < 0 ||
			!Number.isInteger(tensor.bytes) ||
			tensor.bytes < 0 ||
			tensor.offset + tensor.bytes > length ||
			tensor.offset % alignment !== 0 ||
			expectedBytes < 0 ||
			tensor.bytes !== expectedBytes
		) {
			throw new InferError(
				`Diffuser weight tensor "${name}" (${tensor.format}) has invalid span [${String(tensor.offset)}, ${String(tensor.offset + tensor.bytes)}) for [${String(tensor.rows)}, ${String(tensor.columns)}] within ${length} bytes.`,
				{
					code: 'FORMAT',
					context: {
						name,
						offset: tensor.offset,
						bytes: tensor.bytes,
						expected: expectedBytes,
						format: tensor.format,
					},
				},
			)
		}
		return tensor
	}

	#addVectors(
		left: Float32Array<ArrayBuffer>,
		right: Float32Array<ArrayBuffer>,
	): Float32Array<ArrayBuffer> {
		const output = new Float32Array(left.length)
		for (let i = 0; i < left.length; i += 1) {
			output[i] = Math.fround((left[i] ?? 0) + (right[i] ?? 0))
		}
		return output
	}

	#addChannelBias(
		input: Float32Array<ArrayBuffer>,
		bias: Float32Array<ArrayBuffer>,
		pixels: number,
		channels: number,
	): Float32Array<ArrayBuffer> {
		const output = new Float32Array(pixels * channels)
		for (let p = 0; p < pixels; p += 1) {
			const base = p * channels
			for (let c = 0; c < channels; c += 1) {
				output[base + c] = Math.fround((input[base + c] ?? 0) + (bias[c] ?? 0))
			}
		}
		return output
	}

	#maskImage(
		image: Float32Array<ArrayBuffer>,
		mask: Float32Array<ArrayBuffer>,
	): Float32Array<ArrayBuffer> {
		const pixels = mask.length
		const output = new Float32Array(image.length)
		for (let p = 0; p < pixels; p += 1) {
			const keep = (mask[p] ?? 0) >= 0.5 ? 0 : 1
			const base = p * 3
			output[base] = Math.fround((image[base] ?? 0) * keep)
			output[base + 1] = Math.fround((image[base + 1] ?? 0) * keep)
			output[base + 2] = Math.fround((image[base + 2] ?? 0) * keep)
		}
		return output
	}

	#packInpaintInput(
		scaled: Float32Array<ArrayBuffer>,
		mask: Float32Array<ArrayBuffer>,
		maskedLatent: Float32Array<ArrayBuffer>,
		pixels: number,
		channels: number,
	): Float32Array<ArrayBuffer> {
		const stride = channels * 2 + 1
		const output = new Float32Array(pixels * stride)
		for (let p = 0; p < pixels; p += 1) {
			const srcBase = p * channels
			const dstBase = p * stride
			for (let c = 0; c < channels; c += 1) {
				output[dstBase + c] = scaled[srcBase + c] ?? 0
			}
			output[dstBase + channels] = mask[p] ?? 0
			for (let c = 0; c < channels; c += 1) {
				output[dstBase + channels + 1 + c] = maskedLatent[srcBase + c] ?? 0
			}
		}
		return output
	}

	#blendRepaint(
		stepped: Float32Array<ArrayBuffer>,
		reference: Float32Array<ArrayBuffer>,
		mask: Float32Array<ArrayBuffer>,
		pixels: number,
		channels: number,
		nextStep: { readonly timestep: number; readonly input: number } | undefined,
		seed: number,
		stepIndex: number,
	): Float32Array<ArrayBuffer> {
		const [stateScale, noiseScale] =
			nextStep === undefined
				? ([1, 0] as const)
				: computeDiffuserNoiseScale(
						this.#context.architecture.schedule,
						nextStep.timestep,
						nextStep.input,
					)
		const noise =
			noiseScale === 0
				? undefined
				: sampleDiffuserNoise(pixels * channels, seed, stepIndex, DIFFUSER_NOISE_STREAM)
		const output = new Float32Array(pixels * channels)
		for (let p = 0; p < pixels; p += 1) {
			const weight = mask[p] ?? 0
			const keep = 1 - weight
			const base = p * channels
			for (let c = 0; c < channels; c += 1) {
				const idx = base + c
				const refVal =
					stateScale * (reference[idx] ?? 0) +
					(noise === undefined ? 0 : noiseScale * (noise[idx] ?? 0))
				output[idx] = Math.fround(weight * (stepped[idx] ?? 0) + keep * refVal)
			}
		}
		return output
	}

	#blendCFG(
		uncond: Float32Array<ArrayBuffer>,
		cond: Float32Array<ArrayBuffer>,
		guidance: number,
	): Float32Array<ArrayBuffer> {
		const output = new Float32Array(uncond.length)
		for (let i = 0; i < uncond.length; i += 1) {
			const u = uncond[i] ?? 0
			output[i] = Math.fround(u + guidance * ((cond[i] ?? 0) - u))
		}
		return output
	}
}
