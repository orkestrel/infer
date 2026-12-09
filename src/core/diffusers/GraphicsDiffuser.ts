import type { OptionFieldsFor } from '@orkestrel/contract'
import type { Raster } from '@orkestrel/image'
import type {
	WGSLBatchInterface,
	WGSLSessionInterface,
	WGSLStatementInterface,
} from '@orkestrel/wgsl'
import type {
	DeviceLimits,
	DiffuserArchitecture,
	DiffuserContext,
	DiffuserInterface,
	DiffuserLatent,
	DiffuserRequest,
	DiffuserResult,
	DiffuserTensor,
	DiffuserWeights,
	Digest,
	GGUFFormat,
	GraphicsDiffuserOptions,
	PassBinding,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isObject,
	isRecord,
	isString,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { isTimeoutSignal } from '@orkestrel/timeout'
import { createWGSLSession } from '@orkestrel/wgsl'
import {
	DIFFUSER_HEAD_LIMIT,
	DIFFUSER_SHADERS,
	DIFFUSER_STRENGTH,
	GGUF_BLOCKS,
	PASS_WORKGROUP,
} from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	alignOffset,
	checkDestroyed,
	checkDiffuserLatent,
	checkDiffuserOptions,
	checkDiffuserRequest,
	checkDiffuserWeights,
	checkSignal,
	computeDiffuserNoiseScale,
	computePassGroups,
	computeTimestepEmbedding,
	createPassBuffer,
	planDiffuserBanks,
	prepareDiffuserImage,
	prepareDiffuserMask,
	rasterizeVAEOutput,
	readDeviceLimits,
	readShaderFeatures,
	resolveDiffuserSchedule,
	widenTensor,
	wrapWGSLError,
	yieldTurn,
} from '../helpers.js'
import { isCLIPTokenizer } from '../validators.js'

/**
 * Generates 8-bit RGB rasters from text prompts on a WebGPU device using GPU-native CLIP text
 * encoding, conditional UNet denoising, and `AutoencoderKL` or `AutoencoderTiny` VAE decoding.
 *
 * @remarks
 * Runs every compute pass on one `@orkestrel/wgsl` session over immutable weight banks planned by
 * `planDiffuserBanks`, four activation scratch buffers, one auxiliary conditioning buffer, and one
 * latent buffer. When a VAE activation exceeds `maxStorageBufferBindingSize`, the decoder splits
 * channels into two halves across disjoint scratch buffers so `512x512` generation fits inside a
 * 128 MiB storage binding limit. Where `options.owned` is `true`, `destroy()` releases every
 * buffer and the session and destroys the device; otherwise (`owned: false`, default) the device
 * remains open.
 *
 * @example
 * ```ts
 * const diffuser = new GraphicsDiffuser(device, { context, weights, tokenizer, digest })
 * await diffuser.warmup()
 * const result = await diffuser.generate({ prompt: 'a mountain lake', width: 512, height: 512 })
 * await diffuser.destroy()
 * ```
 */
export class GraphicsDiffuser implements DiffuserInterface {
	readonly #device: GPUDevice
	readonly #owned: boolean
	readonly #session: WGSLSessionInterface
	readonly #memoryBytes: number
	readonly #tokenEmbeddingBytes: Uint8Array<ArrayBuffer>
	readonly #positionEmbeddingBytes: Uint8Array<ArrayBuffer>
	readonly #architecture: DiffuserArchitecture
	readonly #weights: DiffuserWeights
	readonly #tokenizer: GraphicsDiffuserOptions['tokenizer']
	readonly #digest: Digest
	readonly #strict: boolean
	readonly #limit: number
	readonly #limits: DeviceLimits
	readonly #bankBuffers: readonly GPUBuffer[]
	readonly #slices: ReadonlyMap<number, readonly [binding: PassBinding, delta: number]>
	readonly #act: readonly [GPUBuffer, GPUBuffer, GPUBuffer, GPUBuffer]
	readonly #auxBuffer: GPUBuffer
	readonly #latentBuffer: GPUBuffer
	readonly #condOffset: number
	readonly #uncondOffset: number
	readonly #tembOffset: number
	readonly #uncondPredOffset: number
	readonly #refLatentOffset: number
	readonly #maskedLatentOffset: number
	readonly #maskOffset: number
	readonly #convFormats: readonly GGUFFormat[]
	readonly #active = new Set<Promise<unknown>>()
	#compiled:
		| {
				readonly groupnorm: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['groupnorm']['slots'],
					(typeof DIFFUSER_SHADERS)['groupnorm']['uniform']['struct']['fields']
				>
				readonly silu: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['silu']['slots'],
					(typeof DIFFUSER_SHADERS)['silu']['uniform']['struct']['fields']
				>
				readonly relu: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['relu']['slots'],
					(typeof DIFFUSER_SHADERS)['relu']['uniform']['struct']['fields']
				>
				readonly geglu: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['geglu']['slots'],
					(typeof DIFFUSER_SHADERS)['geglu']['uniform']['struct']['fields']
				>
				readonly quickgelu: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['quickgelu']['slots'],
					(typeof DIFFUSER_SHADERS)['quickgelu']['uniform']['struct']['fields']
				>
				readonly gelu: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['gelu']['slots'],
					(typeof DIFFUSER_SHADERS)['gelu']['uniform']['struct']['fields']
				>
				readonly layernorm: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['layernorm']['slots'],
					(typeof DIFFUSER_SHADERS)['layernorm']['uniform']['struct']['fields']
				>
				readonly bias: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['bias']['slots'],
					(typeof DIFFUSER_SHADERS)['bias']['uniform']['struct']['fields']
				>
				readonly add: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['add']['slots'],
					(typeof DIFFUSER_SHADERS)['add']['uniform']['struct']['fields']
				>
				readonly upsample: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['upsample']['slots'],
					(typeof DIFFUSER_SHADERS)['upsample']['uniform']['struct']['fields']
				>
				readonly attend: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['attend']['slots'],
					(typeof DIFFUSER_SHADERS)['attend']['uniform']['struct']['fields']
				>
				readonly step: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['step']['slots'],
					(typeof DIFFUSER_SHADERS)['step']['uniform']['struct']['fields']
				>
				readonly noise: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['noise']['slots'],
					(typeof DIFFUSER_SHADERS)['noise']['uniform']['struct']['fields']
				>
				readonly blend: WGSLStatementInterface<
					(typeof DIFFUSER_SHADERS)['blend']['slots'],
					(typeof DIFFUSER_SHADERS)['blend']['uniform']['struct']['fields']
				>
				readonly conv: ReadonlyMap<
					GGUFFormat,
					WGSLStatementInterface<
						(typeof DIFFUSER_SHADERS)['conv']['F32']['slots'],
						(typeof DIFFUSER_SHADERS)['conv']['F32']['uniform']['struct']['fields']
					>
				>
		  }
		| undefined
	#preparing: Promise<void> | undefined
	#destroyed = false

	/**
	 * Creates a WebGPU latent diffuser over an active `GPUDevice`, opens its `@orkestrel/wgsl`
	 * session, uploads packed weight banks from `options.context.memory`, and allocates reusable
	 * scratch buffers sized for `options.context.limit`.
	 *
	 * @param device - The WebGPU device
	 * @param options - Diffusion context, weight maps, CLIP tokenizer, digest, ownership, and shader flags
	 */
	constructor(device: GPUDevice, options: GraphicsDiffuserOptions) {
		const resolved = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is DiffuserContext =>
						isObject(value) &&
						'memory' in value &&
						'architecture' in value &&
						'limit' in value &&
						'strict' in value,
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
				features: optionalOption(isRecord),
				languages: optionalOption(
					(value): value is NonNullable<GraphicsDiffuserOptions['languages']> =>
						isArray(value) || isObject(value),
				),
				owned: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<GraphicsDiffuserOptions>,
			{
				door: 'GraphicsDiffuser',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'GraphicsDiffuser')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkDiffuserOptions(candidate)
					const { clip, unet, vae } = candidate.context.architecture
					const clipHead = clip.dimension / clip.heads
					if (!Number.isInteger(clipHead) || clipHead <= 0 || clipHead > DIFFUSER_HEAD_LIMIT) {
						throw new InferError(
							`CLIP attention head width ${String(clipHead)} must be an integer from 1 to ${DIFFUSER_HEAD_LIMIT}.`,
							{
								code: 'ARGUMENT',
								context: { component: 'clip', head: clipHead, limit: DIFFUSER_HEAD_LIMIT },
							},
						)
					}
					for (const [index, stage] of unet.stages.entries()) {
						if (stage.transformers > 0 && stage.head > DIFFUSER_HEAD_LIMIT) {
							throw new InferError(
								`UNet stage ${index} attention head width ${stage.head} exceeds ${DIFFUSER_HEAD_LIMIT}.`,
								{
									code: 'ARGUMENT',
									context: {
										component: 'unet',
										stage: index,
										head: stage.head,
										limit: DIFFUSER_HEAD_LIMIT,
									},
								},
							)
						}
					}
					if (
						unet.middle !== undefined &&
						unet.middle.transformers > 0 &&
						unet.middle.head > DIFFUSER_HEAD_LIMIT
					) {
						throw new InferError(
							`UNet middle attention head width ${unet.middle.head} exceeds ${DIFFUSER_HEAD_LIMIT}.`,
							{
								code: 'ARGUMENT',
								context: {
									component: 'unet',
									stage: 'middle',
									head: unet.middle.head,
									limit: DIFFUSER_HEAD_LIMIT,
								},
							},
						)
					}
					const vaeMidHead = vae.stages[0] ?? 0
					if (vae.attention && vae.tiny !== true && vaeMidHead > DIFFUSER_HEAD_LIMIT) {
						throw new InferError(
							`VAE middle attention head width ${vaeMidHead} exceeds ${DIFFUSER_HEAD_LIMIT}.`,
							{
								code: 'ARGUMENT',
								context: { component: 'vae', head: vaeMidHead, limit: DIFFUSER_HEAD_LIMIT },
							},
						)
					}
				},
			},
		)
		const { context, weights, tokenizer, digest, features, owned } = resolved
		const languages =
			resolved.languages ??
			(typeof navigator === 'object' && navigator !== null
				? navigator.gpu?.wgslLanguageFeatures
				: undefined)
		try {
			const memoryBuffer = context.memory.buffer
			const memoryBytes = memoryBuffer.byteLength
			checkDiffuserWeights(context.architecture, weights, memoryBytes)
			const limits = readDeviceLimits(device.limits)
			const [banks, slices] = planDiffuserBanks(weights, limits)
			for (const [start, length] of banks) {
				if (start + length > memoryBytes) {
					throw new InferError(
						`Diffuser weight bank [${start}, ${start + length}) exceeds memory length ${memoryBytes}.`,
						{
							code: 'FORMAT',
							context: { start, length, bytes: memoryBytes },
						},
					)
				}
			}
			const sizing = this.#planScratch(context.architecture, weights, context.limit, limits)
			const shader = readShaderFeatures(device, context.strict, features)
			const tokTensor = weights.clip.get('embeddings.token_embedding.weight')
			const posTensor = weights.clip.get('embeddings.position_embedding.weight')
			if (tokTensor === undefined || posTensor === undefined) {
				throw new InferError('Diffuser checkpoint is missing CLIP embedding tensors.', {
					code: 'FORMAT',
				})
			}
			const tokenEmbeddingBytes = new Uint8Array(
				memoryBuffer.slice(tokTensor.offset, tokTensor.offset + tokTensor.bytes),
			)
			const positionEmbeddingBytes = new Uint8Array(
				memoryBuffer.slice(posTensor.offset, posTensor.offset + posTensor.bytes),
			)
			const session = createWGSLSession(device, {
				extensions: { f16: shader.f16, subgroups: shader.subgroups },
				...(languages === undefined ? {} : { languages }),
			})
			const allocated: GPUBuffer[] = []
			try {
				const bankBuffers = banks.map(([start, length]) => {
					const buffer = createPassBuffer(device, length)
					allocated.push(buffer)
					device.queue.writeBuffer(buffer, 0, new Uint8Array(memoryBuffer, start, length))
					return buffer
				})
				const act0 = createPassBuffer(device, sizing.actBytes)
				allocated.push(act0)
				const act1 = createPassBuffer(device, sizing.actBytes)
				allocated.push(act1)
				const act2 = createPassBuffer(device, sizing.actBytes)
				allocated.push(act2)
				const act3 = createPassBuffer(device, sizing.actBytes)
				allocated.push(act3)
				const auxBuffer = createPassBuffer(device, sizing.auxBytes)
				allocated.push(auxBuffer)
				const latentBuffer = createPassBuffer(device, sizing.latentBytes)
				allocated.push(latentBuffer)

				this.#device = device
				this.#owned = owned
				this.#memoryBytes = memoryBytes
				this.#tokenEmbeddingBytes = tokenEmbeddingBytes
				this.#positionEmbeddingBytes = positionEmbeddingBytes
				this.#architecture = context.architecture
				this.#weights = weights
				this.#tokenizer = tokenizer
				this.#digest = digest
				this.#strict = context.strict
				this.#limit = context.limit
				this.#limits = limits
				this.#slices = slices
				this.#condOffset = sizing.condOffset
				this.#uncondOffset = sizing.uncondOffset
				this.#tembOffset = sizing.tembOffset
				this.#uncondPredOffset = sizing.uncondPredOffset
				this.#refLatentOffset = sizing.refLatentOffset
				this.#maskedLatentOffset = sizing.maskedLatentOffset
				this.#maskOffset = sizing.maskOffset
				this.#convFormats = Array.from(
					new Set<GGUFFormat>([
						...Array.from(weights.clip.values(), (tensor) => tensor.format),
						...Array.from(weights.unet.values(), (tensor) => tensor.format),
						...Array.from(weights.vae.values(), (tensor) => tensor.format),
					]),
				)
				this.#session = session
				this.#bankBuffers = bankBuffers
				this.#act = [act0, act1, act2, act3]
				this.#auxBuffer = auxBuffer
				this.#latentBuffer = latentBuffer
			} catch (error) {
				for (const buffer of allocated) buffer.destroy()
				void session.destroy()
				throw error
			}
		} catch (error) {
			if (owned) device.destroy()
			throw error
		}
	}

	get architecture(): DiffuserArchitecture {
		return this.#architecture
	}

	get digest(): Digest {
		return this.#digest
	}

	get strict(): boolean {
		return this.#strict
	}

	get limit(): number {
		return this.#limit
	}

	/**
	 * Prepares every required `DIFFUSER_SHADERS` compute pipeline on this session so steady-state
	 * `generate` calls compile no shader.
	 */
	async warmup(): Promise<void> {
		this.#check(undefined)
		const run = this.#prepare()
		this.#active.add(run)
		try {
			await run
			this.#check(undefined)
		} finally {
			this.#active.delete(run)
		}
	}

	/**
	 * Generates one 8-bit RGB raster matching the conditioning prompt and request bounds on WebGPU.
	 *
	 * @param request - The prompt, dimensions, seed, schedule overrides, progress callback, and abort signal
	 * @returns The decoded raster, resolved seed, and executed denoising step count
	 */
	async generate(request: DiffuserRequest): Promise<DiffuserResult> {
		this.#check(undefined)
		checkDiffuserRequest(request, this.#architecture, this.#limit)
		if (request.image !== undefined && this.#architecture.vae.encoder !== true) {
			throw new InferError('This graphics diffuser checkpoint carries no VAE encoder weights.', {
				code: 'UNSUPPORTED',
			})
		}
		this.#check(request.signal)
		const run = this.#generate(Array.from(this.#active), request)
		this.#active.add(run)
		try {
			return await run
		} finally {
			this.#active.delete(run)
		}
	}

	/**
	 * Encodes one 8-bit RGB raster into a scaled diffusion latent tensor through the WebGPU VAE
	 * encoder.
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
		this.#check(undefined)
		if (signal !== undefined && !isTimeoutSignal(signal)) {
			throw new InferError(
				'A graphics diffuser encode call needs a native AbortSignal as its signal.',
				{ code: 'ARGUMENT' },
			)
		}
		this.#check(signal)
		const { vae } = this.#architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const prepared = prepareDiffuserImage(
			image,
			image?.width ?? 0,
			image?.height ?? 0,
			vae.tiny === true,
		)
		if (
			image.width > this.#limit ||
			image.height > this.#limit ||
			image.width % vaeFactor !== 0 ||
			image.height % vaeFactor !== 0
		) {
			throw new InferError(
				`Encode image dimensions ${image.width}x${image.height} must be positive multiples of ${vaeFactor} within limit ${this.#limit}.`,
				{
					code: 'ARGUMENT',
					context: {
						width: image.width,
						height: image.height,
						stride: vaeFactor,
						limit: this.#limit,
					},
				},
			)
		}
		if (vae.encoder !== true) {
			throw new InferError('This graphics diffuser checkpoint carries no VAE encoder weights.', {
				code: 'UNSUPPORTED',
			})
		}
		const run = this.#encode(Array.from(this.#active), prepared, image.width, image.height, signal)
		this.#active.add(run)
		try {
			return await run
		} finally {
			this.#active.delete(run)
		}
	}

	/**
	 * Decodes one scaled diffusion latent tensor into an 8-bit RGB raster through the WebGPU VAE
	 * decoder.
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
		this.#check(undefined)
		if (signal !== undefined && !isTimeoutSignal(signal)) {
			throw new InferError(
				'A graphics diffuser decode call needs a native AbortSignal as its signal.',
				{ code: 'ARGUMENT' },
			)
		}
		checkDiffuserLatent(latent, this.#architecture, this.#limit)
		this.#check(signal)
		const run = this.#decode(Array.from(this.#active), latent, signal)
		this.#active.add(run)
		try {
			return await run
		} finally {
			this.#active.delete(run)
		}
	}

	/**
	 * Waits for active generations and pipeline preparation, destroys the session and every allocated
	 * GPU buffer, and destroys the WebGPU device when the diffuser owns it.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled([
			...Array.from(this.#active),
			...(this.#preparing === undefined ? [] : [this.#preparing]),
		])
		await this.#session.destroy()
		for (const buffer of this.#bankBuffers) buffer.destroy()
		for (const buffer of this.#act) buffer.destroy()
		this.#auxBuffer.destroy()
		this.#latentBuffer.destroy()
		if (this.#owned) this.#device.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The diffuser')
		checkSignal(signal, 'The generation')
	}

	#measureTransformerPeak(
		unetWeights: ReadonlyMap<string, DiffuserTensor>,
		prefixes: readonly string[],
		transformers: number,
		channels: number,
		inner: number,
		plane: number,
		clipLength: number,
	): number {
		if (transformers <= 0) return 0
		const maxFFProjRows = prefixes.reduce((peak, prefix) => {
			const blockPeak = Array.from({ length: transformers }).reduce<number>((best, _unused, b) => {
				const proj = unetWeights.get(`${prefix}.transformer_blocks.${b}.ff.net.0.proj.weight`)
				return Math.max(best, proj?.rows ?? inner * 8)
			}, 0)
			return Math.max(peak, blockPeak)
		}, 0)
		return Math.max(
			plane * channels,
			plane * inner,
			plane * (maxFFProjRows / 2),
			plane * channels +
				Math.max(3 * plane * inner, plane * inner + 2 * clipLength * inner, plane * maxFFProjRows),
		)
	}

	#planScratch(
		architecture: DiffuserArchitecture,
		weights: DiffuserWeights,
		limit: number,
		limits: DeviceLimits,
	): {
		readonly actBytes: number
		readonly auxBytes: number
		readonly latentBytes: number
		readonly condOffset: number
		readonly uncondOffset: number
		readonly tembOffset: number
		readonly uncondPredOffset: number
		readonly refLatentOffset: number
		readonly maskedLatentOffset: number
		readonly maskOffset: number
	} {
		const { clip, unet, vae } = architecture
		const maxBind = Math.min(limits.binding, limits.buffer)
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const maxLatSide = Math.max(1, Math.floor(limit / vaeFactor))
		const maxLatPlane = maxLatSide * maxLatSide
		const maxLatElements = maxLatPlane * unet.channels

		const clipPeak = Math.max(3 * clip.length * clip.dimension, clip.length * clip.feedforward)

		const downSim = unet.stages.reduce<{
			readonly side: number
			readonly current: number
			readonly skipTotal: number
			readonly peak: number
			readonly skips: ReadonlyArray<{ readonly side: number; readonly channels: number }>
		}>(
			(acc, stage, s) => {
				const plane = acc.side * acc.side
				const stPeak = this.#measureTransformerPeak(
					weights.unet,
					Array.from({ length: stage.layers }, (_unused, l) => `down_blocks.${s}.attentions.${l}`),
					stage.transformers,
					stage.channels,
					stage.heads * stage.head,
					plane,
					clip.length,
				)
				const stagePeak = Math.max(acc.peak, plane * stage.channels, stPeak)
				const afterLayers = {
					side: acc.side,
					current: stage.channels,
					skipTotal: acc.skipTotal + stage.layers * plane * stage.channels,
					peak: stagePeak,
					skips: [
						...acc.skips,
						...Array.from({ length: stage.layers }, () => ({
							side: acc.side,
							channels: stage.channels,
						})),
					],
				}
				if (!stage.downsample) return afterLayers
				const nextSide = Math.floor((acc.side + 2 - 3) / 2) + 1
				const nextPlane = nextSide * nextSide
				return {
					side: nextSide,
					current: afterLayers.current,
					skipTotal: afterLayers.skipTotal + nextPlane * afterLayers.current,
					peak: Math.max(afterLayers.peak, nextPlane * afterLayers.current),
					skips: [...afterLayers.skips, { side: nextSide, channels: afterLayers.current }],
				}
			},
			{
				side: maxLatSide,
				current: unet.model,
				skipTotal: maxLatPlane * unet.model,
				peak: maxLatPlane * unet.model,
				skips: [{ side: maxLatSide, channels: unet.model }],
			},
		)

		const midPlane = downSim.side * downSim.side
		const midPeak =
			unet.middle !== undefined && unet.middle.transformers > 0
				? this.#measureTransformerPeak(
						weights.unet,
						['mid_block.attentions.0'],
						unet.middle.transformers,
						downSim.current,
						unet.middle.heads * unet.middle.head,
						midPlane,
						clip.length,
					)
				: midPlane * downSim.current

		const upSim = unet.stages.reduce<{
			readonly side: number
			readonly current: number
			readonly consumed: number
			readonly peak: number
		}>(
			(acc, _unused, u) => {
				const stage = unet.stages[unet.stages.length - 1 - u]
				if (stage === undefined) return acc
				const plane = acc.side * acc.side
				const afterBlocks = Array.from({ length: stage.layers + 1 }).reduce<typeof acc>(
					(state, _unusedBlock, l) => {
						const skip = downSim.skips[downSim.skips.length - 1 - state.consumed]
						const skipC = skip?.channels ?? unet.model
						const concatElems = plane * (state.current + skipC)
						const stPeak = this.#measureTransformerPeak(
							weights.unet,
							[`up_blocks.${u}.attentions.${l}`],
							stage.transformers,
							stage.channels,
							stage.heads * stage.head,
							plane,
							clip.length,
						)
						return {
							side: state.side,
							current: stage.channels,
							consumed: state.consumed + 1,
							peak: Math.max(state.peak, concatElems, plane * stage.channels, stPeak),
						}
					},
					acc,
				)
				const pairedDown = unet.stages[unet.stages.length - 2 - u]
				if (pairedDown === undefined || !pairedDown.downsample) return afterBlocks
				const nextSide = afterBlocks.side * 2
				return {
					side: nextSide,
					current: afterBlocks.current,
					consumed: afterBlocks.consumed,
					peak: Math.max(afterBlocks.peak, nextSide * nextSide * afterBlocks.current),
				}
			},
			{
				side: downSim.side,
				current: downSim.current,
				consumed: 0,
				peak: Math.max(downSim.peak, midPeak),
			},
		)

		const unetPeak = Math.max(
			upSim.peak,
			downSim.skipTotal,
			maxLatPlane * (unet.inputs ?? unet.channels),
		)
		const vaeMidC = vae.stages[0] ?? 16
		const vaeMidPeak =
			vae.attention && vae.tiny !== true ? 3 * maxLatPlane * vaeMidC : maxLatPlane * vaeMidC

		const vaeEncPeak =
			vae.encoder !== true
				? 0
				: vae.stages.toReversed().reduce<{
						readonly side: number
						readonly peak: number
					}>(
						(acc, stageC, s) => {
							const stageElems = acc.side * acc.side * stageC
							const stageBytes = stageElems * 4
							if (stageBytes > maxBind) {
								throw new InferError(
									`VAE encoder stage ${s} tensor (${stageBytes} B) passes device binding limit (${maxBind} B).`,
									{ code: 'DEVICE', context: { stage: s, bytes: stageBytes, binding: maxBind } },
								)
							}
							const nextSide =
								s < vae.stages.length - 1 ? Math.max(1, Math.floor(acc.side / 2)) : acc.side
							return { side: nextSide, peak: Math.max(acc.peak, stageElems) }
						},
						{
							side: limit,
							peak: Math.max(vaeMidPeak, limit * limit * vae.out, maxLatPlane * vae.channels * 2),
						},
					).peak

		const vaeSim = vae.stages.reduce<{
			readonly side: number
			readonly current: number
			readonly peak: number
		}>(
			(acc, stageC, u) => {
				const plane = acc.side * acc.side
				const stageElems = plane * stageC
				const stageBytes = stageElems * 4
				if (stageBytes > maxBind) {
					throw new InferError(
						`VAE stage ${u} output tensor (${stageBytes} B) passes device binding limit (${maxBind} B).`,
						{ code: 'DEVICE', context: { stage: u, bytes: stageBytes, binding: maxBind } },
					)
				}
				const peakWithStage = Math.max(acc.peak, stageElems)
				if (u >= vae.stages.length - 1) {
					return { side: acc.side, current: stageC, peak: peakWithStage }
				}
				const nextSide = acc.side * 2
				const upElems = nextSide * nextSide * stageC
				const upBytes = upElems * 4
				if (upBytes > maxBind) {
					const halfBytes = (upElems / 2) * 4
					const groupsOk =
						vae.tiny === true ||
						vae.groups === 0 ||
						(vae.groups % 2 === 0 && (stageC / 2) % (vae.groups / 2) === 0)
					if (stageC % 2 !== 0 || !groupsOk || halfBytes > maxBind) {
						throw new InferError(
							`VAE stage ${u} upsampled tensor (${upBytes} B) cannot split cleanly within binding limit (${maxBind} B).`,
							{ code: 'DEVICE', context: { stage: u, bytes: upBytes, binding: maxBind } },
						)
					}
					return {
						side: nextSide,
						current: stageC,
						peak: Math.max(peakWithStage, upElems / 2),
					}
				}
				return { side: nextSide, current: stageC, peak: Math.max(peakWithStage, upElems) }
			},
			{ side: maxLatSide, current: vaeMidC, peak: Math.max(vaeMidPeak, limit * limit * vae.out) },
		)

		const actFloats = Math.max(
			clipPeak,
			unetPeak,
			vaeSim.peak,
			vaeEncPeak,
			maxLatElements,
			unet.model,
			unet.time,
			unet.guidance ?? 0,
		)
		const actBytes = alignOffset(Math.max(16, actFloats * 4), 16)
		const condSpan = clip.length * clip.dimension
		const condOffset = 0
		const uncondOffset = condOffset + condSpan
		const tembOffset = uncondOffset + condSpan
		const uncondPredOffset = tembOffset + unet.time
		const refLatentOffset = uncondPredOffset + maxLatElements
		const maskedLatentOffset = refLatentOffset + maxLatElements
		const maskOffset = maskedLatentOffset + maxLatElements
		const auxBytes = alignOffset(Math.max(16, (maskOffset + maxLatPlane) * 4), 16)
		const latentBytes = alignOffset(Math.max(16, maxLatElements * 4), 16)

		if (actBytes > maxBind) {
			throw new InferError(
				`Diffuser activation buffer (${actBytes} B) passes device limits (${limits.buffer}, ${limits.binding}).`,
				{
					code: 'DEVICE',
					context: { bytes: actBytes, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		if (auxBytes > maxBind) {
			throw new InferError(
				`Diffuser auxiliary buffer (${auxBytes} B) passes device limits (${limits.buffer}, ${limits.binding}).`,
				{
					code: 'DEVICE',
					context: { bytes: auxBytes, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		if (latentBytes > maxBind) {
			throw new InferError(
				`Diffuser latent buffer (${latentBytes} B) passes device limits (${limits.buffer}, ${limits.binding}).`,
				{
					code: 'DEVICE',
					context: { bytes: latentBytes, buffer: limits.buffer, binding: limits.binding },
				},
			)
		}
		return {
			actBytes,
			auxBytes,
			latentBytes,
			condOffset,
			uncondOffset,
			tembOffset,
			uncondPredOffset,
			refLatentOffset,
			maskedLatentOffset,
			maskOffset,
		}
	}

	#prepare(): Promise<void> {
		this.#preparing ??= this.#compile()
		return this.#preparing
	}

	#ready() {
		if (this.#compiled === undefined) {
			throw new InferError('Diffuser statements are not prepared.', { code: 'DEVICE' })
		}
		return this.#compiled
	}

	async #compile(): Promise<void> {
		this.#check(undefined)
		const session = this.#session
		try {
			const [
				groupnorm,
				silu,
				relu,
				geglu,
				quickgelu,
				gelu,
				layernorm,
				bias,
				add,
				upsample,
				attend,
				step,
				noise,
				blend,
				convEntries,
			] = await Promise.all([
				session.prepare(DIFFUSER_SHADERS.groupnorm),
				session.prepare(DIFFUSER_SHADERS.silu),
				session.prepare(DIFFUSER_SHADERS.relu),
				session.prepare(DIFFUSER_SHADERS.geglu),
				session.prepare(DIFFUSER_SHADERS.quickgelu),
				session.prepare(DIFFUSER_SHADERS.gelu),
				session.prepare(DIFFUSER_SHADERS.layernorm),
				session.prepare(DIFFUSER_SHADERS.bias),
				session.prepare(DIFFUSER_SHADERS.add),
				session.prepare(DIFFUSER_SHADERS.upsample),
				session.prepare(DIFFUSER_SHADERS.attend),
				session.prepare(DIFFUSER_SHADERS.step),
				session.prepare(DIFFUSER_SHADERS.noise),
				session.prepare(DIFFUSER_SHADERS.blend),
				Promise.all(
					this.#convFormats.map(
						async (format) =>
							[format, await session.prepare(DIFFUSER_SHADERS.conv[format])] as const,
					),
				),
			])
			this.#check(undefined)
			this.#compiled = {
				groupnorm,
				silu,
				relu,
				geglu,
				quickgelu,
				gelu,
				layernorm,
				bias,
				add,
				upsample,
				attend,
				step,
				noise,
				blend,
				conv: new Map(convEntries),
			}
		} catch (cause) {
			this.#preparing = undefined
			throw isInferError(cause) ? cause : wrapWGSLError(cause)
		}
	}

	#checkTensor(tensor: DiffuserTensor, name: string): DiffuserTensor {
		const block = GGUF_BLOCKS[tensor.format]
		const align =
			tensor.format === 'F32' ? 4 : tensor.format === 'F16' || tensor.format === 'BF16' ? 2 : 1
		const memoryBytes = this.#memoryBytes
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
			!Number.isInteger(tensor.bytes) ||
			tensor.offset < 0 ||
			tensor.bytes < 0 ||
			tensor.offset + tensor.bytes > memoryBytes ||
			tensor.offset % align !== 0 ||
			tensor.bytes % align !== 0 ||
			expectedBytes < 0 ||
			tensor.bytes !== expectedBytes
		) {
			throw new InferError(
				`Diffuser tensor ${JSON.stringify(name)} span [${tensor.offset}, ${tensor.offset + tensor.bytes}) is invalid for ${tensor.format} [${String(tensor.rows)}, ${String(tensor.columns)}] in ${memoryBytes} bytes.`,
				{
					code: 'FORMAT',
					context: {
						name,
						offset: tensor.offset,
						bytes: tensor.bytes,
						expected: expectedBytes,
						format: tensor.format,
						memory: memoryBytes,
					},
				},
			)
		}
		return tensor
	}

	#tensor(map: ReadonlyMap<string, DiffuserTensor>, name: string): DiffuserTensor {
		const found = map.get(name)
		if (found === undefined) {
			throw new InferError(`Diffuser checkpoint is missing tensor ${JSON.stringify(name)}.`, {
				code: 'FORMAT',
				context: { name },
			})
		}
		return this.#checkTensor(found, name)
	}

	#optionalTensor(
		map: ReadonlyMap<string, DiffuserTensor>,
		name: string,
	): DiffuserTensor | undefined {
		const found = map.get(name)
		return found === undefined ? undefined : this.#checkTensor(found, name)
	}

	#weightSlice(tensor: DiffuserTensor): readonly [binding: GPUBufferBinding, delta: number] {
		const found = this.#slices.get(tensor.offset)
		if (found === undefined) {
			throw new InferError(`Diffuser weight slice at offset ${tensor.offset} is absent.`, {
				code: 'FORMAT',
				context: { offset: tensor.offset },
			})
		}
		const [slice, delta] = found
		const buffer = this.#bankBuffers[slice.buffer]
		if (buffer === undefined) {
			throw new InferError(`Diffuser weight bank ${slice.buffer} is absent.`, {
				code: 'DEVICE',
				context: { bank: slice.buffer },
			})
		}
		return [{ buffer, offset: slice.offset, size: slice.size }, delta]
	}

	#paramFormat(format: GGUFFormat): number {
		return format === 'F16' ? 1 : format === 'BF16' ? 30 : 0
	}

	#freeBuffers(used: readonly GPUBuffer[]): readonly GPUBuffer[] {
		return this.#act.filter((buffer) => !used.includes(buffer))
	}

	#encodeConv(
		batch: WGSLBatchInterface,
		params: {
			readonly weight: DiffuserTensor
			readonly source: GPUBuffer
			readonly sourceOffset: number
			readonly destination: GPUBuffer
			readonly destinationOffset: number
			readonly inHeight: number
			readonly inWidth: number
			readonly inChannels: number
			readonly inChannelOffset: number
			readonly fullInChannels: number
			readonly outHeight: number
			readonly outWidth: number
			readonly outStride: number
			readonly rows: number
			readonly rowOffset: number
			readonly kernelHeight: number
			readonly kernelWidth: number
			readonly strideY: number
			readonly strideX: number
			readonly padY: number
			readonly padX: number
			readonly accumulate: number
		},
	): void {
		const statement = this.#ready().conv.get(params.weight.format)
		if (statement === undefined) {
			throw new InferError(`Conv shader for weight format ${params.weight.format} is absent.`, {
				code: 'DEVICE',
				context: { format: params.weight.format },
			})
		}
		const [weights, delta] = this.#weightSlice(params.weight)
		batch.encode(
			statement.bind({
				source: { buffer: params.source },
				destination: { buffer: params.destination },
				weights,
			}),
			{
				weights: delta,
				columns: params.weight.columns,
				rows: params.rows,
				rowOffset: params.rowOffset,
				source: params.sourceOffset,
				destination: params.destinationOffset,
				inHeight: params.inHeight,
				inWidth: params.inWidth,
				inChannels: params.inChannels,
				inChannelOffset: params.inChannelOffset,
				fullInChannels: params.fullInChannels,
				outHeight: params.outHeight,
				outWidth: params.outWidth,
				outStride: params.outStride,
				kernelHeight: params.kernelHeight,
				kernelWidth: params.kernelWidth,
				strideY: params.strideY,
				strideX: params.strideX,
				padY: params.padY,
				padX: params.padX,
				accumulate: params.accumulate,
			},
			[Math.ceil(params.rows / 32), Math.ceil((params.outHeight * params.outWidth) / 32), 1],
		)
	}

	#encodeBias(
		batch: WGSLBatchInterface,
		state: GPUBuffer,
		destination: number,
		biasTensor: DiffuserTensor,
		biasOffset: number,
		width: number,
		count: number,
	): void {
		const [bias, delta] = this.#weightSlice(biasTensor)
		batch.encode(
			this.#ready().bias.bind({ state: { buffer: state }, bias }),
			{
				destination,
				bias: delta,
				biasOffset,
				width,
				count,
				format: this.#paramFormat(biasTensor.format),
			},
			computePassGroups(Math.ceil((count * width) / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeLinear(
		batch: WGSLBatchInterface,
		params: {
			readonly weight: DiffuserTensor
			readonly bias?: DiffuserTensor | undefined
			readonly source: GPUBuffer
			readonly sourceOffset: number
			readonly destination: GPUBuffer
			readonly destinationOffset: number
			readonly count: number
			readonly inWidth: number
			readonly outWidth: number
		},
	): void {
		this.#encodeConv(batch, {
			weight: params.weight,
			source: params.source,
			sourceOffset: params.sourceOffset,
			destination: params.destination,
			destinationOffset: params.destinationOffset,
			inHeight: params.count,
			inWidth: 1,
			inChannels: params.inWidth,
			inChannelOffset: 0,
			fullInChannels: params.inWidth,
			outHeight: params.count,
			outWidth: 1,
			outStride: params.outWidth,
			rows: params.outWidth,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 0,
		})
		if (params.bias !== undefined) {
			this.#encodeBias(
				batch,
				params.destination,
				params.destinationOffset,
				params.bias,
				0,
				params.outWidth,
				params.count,
			)
		}
	}

	#encodeActivation(
		batch: WGSLBatchInterface,
		kind: 'silu' | 'relu' | 'quickgelu' | 'gelu',
		state: GPUBuffer,
		offset: number,
		length: number,
	): void {
		batch.encode(
			this.#ready()[kind].bind({ state: { buffer: state } }),
			{ offset, length },
			computePassGroups(Math.ceil(length / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeGroupNorm(
		batch: WGSLBatchInterface,
		params: {
			readonly source: GPUBuffer
			readonly sourceOffset: number
			readonly destination: GPUBuffer
			readonly destinationOffset: number
			readonly gain: DiffuserTensor
			readonly bias: DiffuserTensor
			readonly spatial: number
			readonly channels: number
			readonly groups: number
			readonly paramOffset: number
			readonly epsilon: number
		},
	): void {
		const [gain, gainDelta] = this.#weightSlice(params.gain)
		const [bias, biasDelta] = this.#weightSlice(params.bias)
		batch.encode(
			this.#ready().groupnorm.bind({
				source: { buffer: params.source },
				destination: { buffer: params.destination },
				gain,
				bias,
			}),
			{
				source: params.sourceOffset,
				destination: params.destinationOffset,
				gain: gainDelta,
				bias: biasDelta,
				spatial: params.spatial,
				channels: params.channels,
				groups: params.groups,
				paramOffset: params.paramOffset,
				gainFormat: this.#paramFormat(params.gain.format),
				biasFormat: this.#paramFormat(params.bias.format),
				affine: 1,
				epsilon: params.epsilon,
			},
			computePassGroups(params.groups, this.#limits),
		)
	}

	#encodeLayerNorm(
		batch: WGSLBatchInterface,
		params: {
			readonly source: GPUBuffer
			readonly sourceOffset: number
			readonly destination: GPUBuffer
			readonly destinationOffset: number
			readonly gain: DiffuserTensor
			readonly bias: DiffuserTensor
			readonly count: number
			readonly width: number
			readonly epsilon: number
		},
	): void {
		const [gain, gainDelta] = this.#weightSlice(params.gain)
		const [bias, biasDelta] = this.#weightSlice(params.bias)
		batch.encode(
			this.#ready().layernorm.bind({
				source: { buffer: params.source },
				destination: { buffer: params.destination },
				gain,
				bias,
			}),
			{
				source: params.sourceOffset,
				destination: params.destinationOffset,
				gain: gainDelta,
				bias: biasDelta,
				count: params.count,
				width: params.width,
				gainFormat: this.#paramFormat(params.gain.format),
				biasFormat: this.#paramFormat(params.bias.format),
				affine: 1,
				epsilon: params.epsilon,
			},
			computePassGroups(params.count, this.#limits),
		)
	}

	#encodeAdd(
		batch: WGSLBatchInterface,
		params: {
			readonly source: GPUBuffer
			readonly sourceBase: number
			readonly sourceStride: number
			readonly sourceCol: number
			readonly destination: GPUBuffer
			readonly destinationBase: number
			readonly destinationStride: number
			readonly destinationCol: number
			readonly width: number
			readonly count: number
			readonly sourceScale: number
			readonly destinationScale: number
		},
	): void {
		batch.encode(
			this.#ready().add.bind({
				source: { buffer: params.source },
				destination: { buffer: params.destination },
			}),
			{
				source: params.sourceBase,
				destination: params.destinationBase,
				sourceStride: params.sourceStride,
				destinationStride: params.destinationStride,
				sourceOffset: params.sourceCol,
				destinationOffset: params.destinationCol,
				width: params.width,
				count: params.count,
				sourceScale: params.sourceScale,
				destinationScale: params.destinationScale,
			},
			computePassGroups(Math.ceil((params.count * params.width) / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeAttend(
		batch: WGSLBatchInterface,
		params: {
			readonly queries: GPUBuffer
			readonly queriesOffset: number
			readonly keys: GPUBuffer
			readonly keysOffset: number
			readonly values: GPUBuffer
			readonly valuesOffset: number
			readonly destination: GPUBuffer
			readonly destinationOffset: number
			readonly queryCount: number
			readonly keyCount: number
			readonly heads: number
			readonly head: number
			readonly causal: boolean
		},
	): void {
		const width = params.heads * params.head
		batch.encode(
			this.#ready().attend.bind({
				queries: { buffer: params.queries },
				keys: { buffer: params.keys },
				values: { buffer: params.values },
				destination: { buffer: params.destination },
			}),
			{
				queries: params.queriesOffset,
				keys: params.keysOffset,
				values: params.valuesOffset,
				destination: params.destinationOffset,
				queriesStride: width,
				keysStride: width,
				valuesStride: width,
				destinationStride: width,
				queryCount: params.queryCount,
				keyCount: params.keyCount,
				heads: params.heads,
				head: params.head,
				causal: params.causal ? 1 : 0,
				scale: 1 / Math.sqrt(params.head),
			},
			computePassGroups(params.queryCount * params.heads, this.#limits),
		)
	}

	#encodeUpsample(
		batch: WGSLBatchInterface,
		params: {
			readonly source: GPUBuffer
			readonly sourceBase: number
			readonly sourceStride: number
			readonly sourceCol: number
			readonly destination: GPUBuffer
			readonly destinationBase: number
			readonly destinationStride: number
			readonly destinationCol: number
			readonly inHeight: number
			readonly inWidth: number
			readonly channels: number
		},
	): void {
		const total = params.inHeight * 2 * params.inWidth * 2 * params.channels
		batch.encode(
			this.#ready().upsample.bind({
				source: { buffer: params.source },
				destination: { buffer: params.destination },
			}),
			{
				source: params.sourceBase,
				destination: params.destinationBase,
				inHeight: params.inHeight,
				inWidth: params.inWidth,
				sourceStride: params.sourceStride,
				sourceOffset: params.sourceCol,
				destinationStride: params.destinationStride,
				destinationOffset: params.destinationCol,
				channels: params.channels,
			},
			computePassGroups(Math.ceil(total / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeStep(
		batch: WGSLBatchInterface,
		params: {
			readonly latent: GPUBuffer
			readonly prediction: GPUBuffer
			readonly predictionOffset: number
			readonly length: number
			readonly seed: number
			readonly step: number
			readonly clamp: boolean
			readonly state: number
			readonly output: number
			readonly noise: number
			readonly shift: number
		},
	): void {
		const blocks = Math.ceil(params.length / 4)
		batch.encode(
			this.#ready().step.bind({
				latent: { buffer: params.latent },
				prediction: { buffer: params.prediction },
			}),
			{
				latent: 0,
				prediction: params.predictionOffset,
				length: params.length,
				seed: params.seed,
				step: params.step,
				clamp: params.clamp ? 1 : 0,
				state: params.state,
				output: params.output,
				noise: params.noise,
				shift: params.shift,
			},
			computePassGroups(Math.ceil(blocks / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeNoise(
		batch: WGSLBatchInterface,
		destination: GPUBuffer,
		length: number,
		seed: number,
		step: number,
		scale: number,
	): void {
		const blocks = Math.ceil(length / 4)
		batch.encode(
			this.#ready().noise.bind({ destination: { buffer: destination } }),
			{ destination: 0, length, seed, step, scale },
			computePassGroups(Math.ceil(blocks / PASS_WORKGROUP), this.#limits),
		)
	}

	#encodeBlend(
		batch: WGSLBatchInterface,
		params: {
			readonly latent: GPUBuffer
			readonly reference: GPUBuffer
			readonly referenceOffset: number
			readonly mask: GPUBuffer
			readonly maskOffset: number
			readonly spatial: number
			readonly channels: number
			readonly seed: number
			readonly step: number
			readonly state: number
			readonly noise: number
		},
	): void {
		const blocks = Math.ceil((params.spatial * params.channels) / 4)
		batch.encode(
			this.#ready().blend.bind({
				latent: { buffer: params.latent },
				reference: { buffer: params.reference },
				mask: { buffer: params.mask },
			}),
			{
				latent: 0,
				reference: params.referenceOffset,
				mask: params.maskOffset,
				spatial: params.spatial,
				channels: params.channels,
				seed: params.seed,
				step: params.step,
				state: params.state,
				noise: params.noise,
			},
			computePassGroups(Math.ceil(blocks / PASS_WORKGROUP), this.#limits),
		)
	}

	#buildCLIPInput(text: string): Float32Array {
		const { clip } = this.#architecture
		const tokens = this.#tokenizer.encode(text)
		const tokTensor = this.#tensor(this.#weights.clip, 'embeddings.token_embedding.weight')
		const posTensor = this.#tensor(this.#weights.clip, 'embeddings.position_embedding.weight')
		if (!Number.isInteger(posTensor.rows) || posTensor.rows < clip.length) {
			throw new InferError(
				`CLIP position embedding has ${posTensor.rows} rows, fewer than sequence length ${clip.length}.`,
				{
					code: 'FORMAT',
					context: {
						name: 'embeddings.position_embedding.weight',
						rows: posTensor.rows,
						expected: clip.length,
					},
				},
			)
		}
		if (
			!Number.isInteger(tokTensor.rows) ||
			tokTensor.rows <= 0 ||
			tokTensor.bytes % tokTensor.rows !== 0
		) {
			throw new InferError(
				`CLIP token embedding shape (${tokTensor.rows} rows, ${tokTensor.bytes} bytes) is invalid.`,
				{
					code: 'FORMAT',
					context: {
						name: 'embeddings.token_embedding.weight',
						rows: tokTensor.rows,
						bytes: tokTensor.bytes,
					},
				},
			)
		}
		const tokRowBytes = tokTensor.bytes / tokTensor.rows
		const posValues = widenTensor(this.#positionEmbeddingBytes, posTensor.format)
		const embedded = new Float32Array(clip.length * clip.dimension)
		for (let t = 0; t < clip.length; t += 1) {
			const tokenId = tokens[t] ?? clip.pad
			if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= tokTensor.rows) {
				throw new InferError(
					`CLIP token id ${String(tokenId)} is outside vocabulary [0, ${tokTensor.rows}).`,
					{ code: 'ARGUMENT', context: { token: tokenId, vocabulary: tokTensor.rows } },
				)
			}
			const tokRow = widenTensor(
				this.#tokenEmbeddingBytes.subarray(tokenId * tokRowBytes, (tokenId + 1) * tokRowBytes),
				tokTensor.format,
			)
			const base = t * clip.dimension
			for (let d = 0; d < clip.dimension; d += 1) {
				embedded[base + d] = Math.fround((tokRow[d] ?? 0) + (posValues[base + d] ?? 0))
			}
		}
		return embedded
	}

	#encodeCLIP(batch: WGSLBatchInterface, text: string, auxDestinationOffset: number): void {
		const { clip } = this.#architecture
		const clipWeights = this.#weights.clip
		const [act0, act1, act2] = this.#act
		const seqElems = clip.length * clip.dimension
		const head = clip.dimension / clip.heads
		const activeLayers = clip.layers - (clip.skip - 1)

		batch.write({ buffer: act0 }, this.#buildCLIPInput(text))

		for (let layer = 0; layer < activeLayers; layer += 1) {
			const prefix = `encoder.layers.${layer}`
			this.#encodeLayerNorm(batch, {
				source: act0,
				sourceOffset: 0,
				destination: act1,
				destinationOffset: 0,
				gain: this.#tensor(clipWeights, `${prefix}.layer_norm1.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.layer_norm1.bias`),
				count: clip.length,
				width: clip.dimension,
				epsilon: clip.epsilon,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.self_attn.q_proj.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.self_attn.q_proj.bias`),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: 0,
				count: clip.length,
				inWidth: clip.dimension,
				outWidth: clip.dimension,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.self_attn.k_proj.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.self_attn.k_proj.bias`),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: seqElems,
				count: clip.length,
				inWidth: clip.dimension,
				outWidth: clip.dimension,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.self_attn.v_proj.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.self_attn.v_proj.bias`),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: seqElems * 2,
				count: clip.length,
				inWidth: clip.dimension,
				outWidth: clip.dimension,
			})
			this.#encodeAttend(batch, {
				queries: act2,
				queriesOffset: 0,
				keys: act2,
				keysOffset: seqElems,
				values: act2,
				valuesOffset: seqElems * 2,
				destination: act1,
				destinationOffset: 0,
				queryCount: clip.length,
				keyCount: clip.length,
				heads: clip.heads,
				head,
				causal: true,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.self_attn.out_proj.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.self_attn.out_proj.bias`),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: 0,
				count: clip.length,
				inWidth: clip.dimension,
				outWidth: clip.dimension,
			})
			this.#encodeAdd(batch, {
				source: act2,
				sourceBase: 0,
				sourceStride: clip.dimension,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: clip.dimension,
				destinationCol: 0,
				width: clip.dimension,
				count: clip.length,
				sourceScale: 1,
				destinationScale: 1,
			})
			this.#encodeLayerNorm(batch, {
				source: act0,
				sourceOffset: 0,
				destination: act1,
				destinationOffset: 0,
				gain: this.#tensor(clipWeights, `${prefix}.layer_norm2.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.layer_norm2.bias`),
				count: clip.length,
				width: clip.dimension,
				epsilon: clip.epsilon,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.mlp.fc1.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.mlp.fc1.bias`),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: 0,
				count: clip.length,
				inWidth: clip.dimension,
				outWidth: clip.feedforward,
			})
			this.#encodeActivation(
				batch,
				clip.activation === 'quickgelu' ? 'quickgelu' : 'gelu',
				act2,
				0,
				clip.length * clip.feedforward,
			)
			this.#encodeLinear(batch, {
				weight: this.#tensor(clipWeights, `${prefix}.mlp.fc2.weight`),
				bias: this.#tensor(clipWeights, `${prefix}.mlp.fc2.bias`),
				source: act2,
				sourceOffset: 0,
				destination: act1,
				destinationOffset: 0,
				count: clip.length,
				inWidth: clip.feedforward,
				outWidth: clip.dimension,
			})
			this.#encodeAdd(batch, {
				source: act1,
				sourceBase: 0,
				sourceStride: clip.dimension,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: clip.dimension,
				destinationCol: 0,
				width: clip.dimension,
				count: clip.length,
				sourceScale: 1,
				destinationScale: 1,
			})
		}

		if (clip.norm) {
			this.#encodeLayerNorm(batch, {
				source: act0,
				sourceOffset: 0,
				destination: this.#auxBuffer,
				destinationOffset: auxDestinationOffset,
				gain: this.#tensor(clipWeights, 'final_layer_norm.weight'),
				bias: this.#tensor(clipWeights, 'final_layer_norm.bias'),
				count: clip.length,
				width: clip.dimension,
				epsilon: clip.epsilon,
			})
		} else {
			this.#encodeAdd(batch, {
				source: act0,
				sourceBase: 0,
				sourceStride: clip.dimension,
				sourceCol: 0,
				destination: this.#auxBuffer,
				destinationBase: auxDestinationOffset,
				destinationStride: clip.dimension,
				destinationCol: 0,
				width: clip.dimension,
				count: clip.length,
				sourceScale: 1,
				destinationScale: 0,
			})
		}
	}

	#encodeTimestep(batch: WGSLBatchInterface, timestep: number, guidance: number): void {
		const { unet } = this.#architecture
		const unetWeights = this.#weights.unet
		const [act0, act1, act2] = this.#act
		const tBase = computeTimestepEmbedding(timestep, unet.model, true, 0)
		batch.write({ buffer: act0 }, tBase)
		if (unet.guidance !== undefined) {
			const gBase = computeTimestepEmbedding((guidance - 1) * 1000, unet.guidance, false, 1)
			batch.write({ buffer: act1 }, gBase)
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, 'time_embedding.cond_proj.weight'),
				source: act1,
				sourceOffset: 0,
				destination: act2,
				destinationOffset: 0,
				count: 1,
				inWidth: unet.guidance,
				outWidth: unet.model,
			})
			this.#encodeAdd(batch, {
				source: act2,
				sourceBase: 0,
				sourceStride: unet.model,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: unet.model,
				destinationCol: 0,
				width: unet.model,
				count: 1,
				sourceScale: 1,
				destinationScale: 1,
			})
		}
		this.#encodeLinear(batch, {
			weight: this.#tensor(unetWeights, 'time_embedding.linear_1.weight'),
			bias: this.#tensor(unetWeights, 'time_embedding.linear_1.bias'),
			source: act0,
			sourceOffset: 0,
			destination: act1,
			destinationOffset: 0,
			count: 1,
			inWidth: unet.model,
			outWidth: unet.time,
		})
		this.#encodeActivation(batch, 'silu', act1, 0, unet.time)
		this.#encodeLinear(batch, {
			weight: this.#tensor(unetWeights, 'time_embedding.linear_2.weight'),
			bias: this.#tensor(unetWeights, 'time_embedding.linear_2.bias'),
			source: act1,
			sourceOffset: 0,
			destination: this.#auxBuffer,
			destinationOffset: this.#tembOffset,
			count: 1,
			inWidth: unet.time,
			outWidth: unet.time,
		})
		// Every UNet ResNet applies SiLU to temb before time_emb_proj; activate in-place per step.
		this.#encodeActivation(batch, 'silu', this.#auxBuffer, this.#tembOffset, unet.time)
	}

	#encodeUNetResNet(
		batch: WGSLBatchInterface,
		inBuf: GPUBuffer,
		inChannels: number,
		outChannels: number,
		height: number,
		width: number,
		prefix: string,
	): GPUBuffer {
		const { unet } = this.#architecture
		const unetWeights = this.#weights.unet
		const plane = height * width
		const [workA, workB] = this.#freeBuffers([inBuf, this.#act[3]])
		if (workA === undefined || workB === undefined) {
			throw new InferError('UNet ResNet requires two free scratch buffers.', { code: 'DEVICE' })
		}
		this.#encodeGroupNorm(batch, {
			source: inBuf,
			sourceOffset: 0,
			destination: workA,
			destinationOffset: 0,
			gain: this.#tensor(unetWeights, `${prefix}.norm1.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.norm1.bias`),
			spatial: plane,
			channels: inChannels,
			groups: unet.groups,
			paramOffset: 0,
			epsilon: unet.epsilon,
		})
		this.#encodeActivation(batch, 'silu', workA, 0, plane * inChannels)
		this.#encodeConv(batch, {
			weight: this.#tensor(unetWeights, `${prefix}.conv1.weight`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: 0,
			inHeight: height,
			inWidth: width,
			inChannels,
			inChannelOffset: 0,
			fullInChannels: inChannels,
			outHeight: height,
			outWidth: width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			workB,
			0,
			this.#tensor(unetWeights, `${prefix}.conv1.bias`),
			0,
			outChannels,
			plane,
		)
		this.#encodeLinear(batch, {
			weight: this.#tensor(unetWeights, `${prefix}.time_emb_proj.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.time_emb_proj.bias`),
			source: this.#auxBuffer,
			sourceOffset: this.#tembOffset,
			destination: workA,
			destinationOffset: 0,
			count: 1,
			inWidth: unet.time,
			outWidth: outChannels,
		})
		this.#encodeAdd(batch, {
			source: workA,
			sourceBase: 0,
			sourceStride: 0,
			sourceCol: 0,
			destination: workB,
			destinationBase: 0,
			destinationStride: outChannels,
			destinationCol: 0,
			width: outChannels,
			count: plane,
			sourceScale: 1,
			destinationScale: 1,
		})
		this.#encodeGroupNorm(batch, {
			source: workB,
			sourceOffset: 0,
			destination: workA,
			destinationOffset: 0,
			gain: this.#tensor(unetWeights, `${prefix}.norm2.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.norm2.bias`),
			spatial: plane,
			channels: outChannels,
			groups: unet.groups,
			paramOffset: 0,
			epsilon: unet.epsilon,
		})
		this.#encodeActivation(batch, 'silu', workA, 0, plane * outChannels)
		this.#encodeConv(batch, {
			weight: this.#tensor(unetWeights, `${prefix}.conv2.weight`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: 0,
			inHeight: height,
			inWidth: width,
			inChannels: outChannels,
			inChannelOffset: 0,
			fullInChannels: outChannels,
			outHeight: height,
			outWidth: width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			workB,
			0,
			this.#tensor(unetWeights, `${prefix}.conv2.bias`),
			0,
			outChannels,
			plane,
		)
		const shortcutWeight = this.#optionalTensor(unetWeights, `${prefix}.conv_shortcut.weight`)
		if (inChannels === outChannels && shortcutWeight === undefined) {
			this.#encodeAdd(batch, {
				source: inBuf,
				sourceBase: 0,
				sourceStride: outChannels,
				sourceCol: 0,
				destination: workB,
				destinationBase: 0,
				destinationStride: outChannels,
				destinationCol: 0,
				width: outChannels,
				count: plane,
				sourceScale: 1,
				destinationScale: 1,
			})
		} else {
			this.#encodeConv(batch, {
				weight: shortcutWeight ?? this.#tensor(unetWeights, `${prefix}.conv_shortcut.weight`),
				source: inBuf,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				inHeight: height,
				inWidth: width,
				inChannels,
				inChannelOffset: 0,
				fullInChannels: inChannels,
				outHeight: height,
				outWidth: width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 1,
				kernelWidth: 1,
				strideY: 1,
				strideX: 1,
				padY: 0,
				padX: 0,
				accumulate: 0,
			})
			const shortcutBias = this.#optionalTensor(unetWeights, `${prefix}.conv_shortcut.bias`)
			if (shortcutBias !== undefined) {
				this.#encodeBias(batch, workA, 0, shortcutBias, 0, outChannels, plane)
			}
			this.#encodeAdd(batch, {
				source: workA,
				sourceBase: 0,
				sourceStride: outChannels,
				sourceCol: 0,
				destination: workB,
				destinationBase: 0,
				destinationStride: outChannels,
				destinationCol: 0,
				width: outChannels,
				count: plane,
				sourceScale: 1,
				destinationScale: 1,
			})
		}
		return workB
	}

	#encodeSpatialTransformer(
		batch: WGSLBatchInterface,
		inBuf: GPUBuffer,
		channels: number,
		height: number,
		width: number,
		contextOffset: number,
		transformers: number,
		heads: number,
		head: number,
		cross: boolean,
		prefix: string,
	): GPUBuffer {
		const { clip, unet } = this.#architecture
		const unetWeights = this.#weights.unet
		const plane = height * width
		const featureElems = plane * channels
		const inner = heads * head
		const innerElems = plane * inner
		const [workA, workB] = this.#freeBuffers([inBuf, this.#act[3]])
		if (workA === undefined || workB === undefined) {
			throw new InferError('SpatialTransformer requires two free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		// Outer SpatialTransformer GroupNorm fixes epsilon = 1e-6 per Diffusers Transformer2DModel.
		this.#encodeGroupNorm(batch, {
			source: inBuf,
			sourceOffset: 0,
			destination: workA,
			destinationOffset: 0,
			gain: this.#tensor(unetWeights, `${prefix}.norm.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.norm.bias`),
			spatial: plane,
			channels,
			groups: unet.groups,
			paramOffset: 0,
			epsilon: 1e-6,
		})
		this.#encodeLinear(batch, {
			weight: this.#tensor(unetWeights, `${prefix}.proj_in.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.proj_in.bias`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: 0,
			count: plane,
			inWidth: channels,
			outWidth: inner,
		})
		// Outer residual remains intact in inBuf[0 .. featureElems); scratch inside inBuf starts at featureElems.
		const scratchBase = featureElems
		for (let block = 0; block < transformers; block += 1) {
			const bPrefix = `${prefix}.transformer_blocks.${block}`
			this.#encodeLayerNorm(batch, {
				source: workB,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				gain: this.#tensor(unetWeights, `${bPrefix}.norm1.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.norm1.bias`),
				count: plane,
				width: inner,
				epsilon: 1e-5,
			})
			const kv1Buf = cross ? this.#auxBuffer : workA
			const kv1Off = cross ? contextOffset : 0
			const kv1Len = cross ? clip.length : plane
			const kv1Width = cross ? unet.context : inner
			const q1Off = scratchBase
			const k1Off = q1Off + innerElems
			const v1Off = k1Off + kv1Len * inner
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn1.to_q.weight`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: q1Off,
				count: plane,
				inWidth: inner,
				outWidth: inner,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn1.to_k.weight`),
				source: kv1Buf,
				sourceOffset: kv1Off,
				destination: inBuf,
				destinationOffset: k1Off,
				count: kv1Len,
				inWidth: kv1Width,
				outWidth: inner,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn1.to_v.weight`),
				source: kv1Buf,
				sourceOffset: kv1Off,
				destination: inBuf,
				destinationOffset: v1Off,
				count: kv1Len,
				inWidth: kv1Width,
				outWidth: inner,
			})
			this.#encodeAttend(batch, {
				queries: inBuf,
				queriesOffset: q1Off,
				keys: inBuf,
				keysOffset: k1Off,
				values: inBuf,
				valuesOffset: v1Off,
				destination: workA,
				destinationOffset: 0,
				queryCount: plane,
				keyCount: kv1Len,
				heads,
				head,
				causal: false,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn1.to_out.0.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.attn1.to_out.0.bias`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: scratchBase,
				count: plane,
				inWidth: inner,
				outWidth: inner,
			})
			this.#encodeAdd(batch, {
				source: inBuf,
				sourceBase: scratchBase,
				sourceStride: inner,
				sourceCol: 0,
				destination: workB,
				destinationBase: 0,
				destinationStride: inner,
				destinationCol: 0,
				width: inner,
				count: plane,
				sourceScale: 1,
				destinationScale: 1,
			})
			this.#encodeLayerNorm(batch, {
				source: workB,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				gain: this.#tensor(unetWeights, `${bPrefix}.norm2.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.norm2.bias`),
				count: plane,
				width: inner,
				epsilon: 1e-5,
			})
			const q2Off = scratchBase
			const k2Off = q2Off + innerElems
			const v2Off = k2Off + clip.length * inner
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn2.to_q.weight`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: q2Off,
				count: plane,
				inWidth: inner,
				outWidth: inner,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn2.to_k.weight`),
				source: this.#auxBuffer,
				sourceOffset: contextOffset,
				destination: inBuf,
				destinationOffset: k2Off,
				count: clip.length,
				inWidth: unet.context,
				outWidth: inner,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn2.to_v.weight`),
				source: this.#auxBuffer,
				sourceOffset: contextOffset,
				destination: inBuf,
				destinationOffset: v2Off,
				count: clip.length,
				inWidth: unet.context,
				outWidth: inner,
			})
			this.#encodeAttend(batch, {
				queries: inBuf,
				queriesOffset: q2Off,
				keys: inBuf,
				keysOffset: k2Off,
				values: inBuf,
				valuesOffset: v2Off,
				destination: workA,
				destinationOffset: 0,
				queryCount: plane,
				keyCount: clip.length,
				heads,
				head,
				causal: false,
			})
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.attn2.to_out.0.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.attn2.to_out.0.bias`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: scratchBase,
				count: plane,
				inWidth: inner,
				outWidth: inner,
			})
			this.#encodeAdd(batch, {
				source: inBuf,
				sourceBase: scratchBase,
				sourceStride: inner,
				sourceCol: 0,
				destination: workB,
				destinationBase: 0,
				destinationStride: inner,
				destinationCol: 0,
				width: inner,
				count: plane,
				sourceScale: 1,
				destinationScale: 1,
			})
			this.#encodeLayerNorm(batch, {
				source: workB,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				gain: this.#tensor(unetWeights, `${bPrefix}.norm3.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.norm3.bias`),
				count: plane,
				width: inner,
				epsilon: 1e-5,
			})
			const ffProj = this.#tensor(unetWeights, `${bPrefix}.ff.net.0.proj.weight`)
			const ffWidth = ffProj.rows / 2
			this.#encodeLinear(batch, {
				weight: ffProj,
				bias: this.#tensor(unetWeights, `${bPrefix}.ff.net.0.proj.bias`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: scratchBase,
				count: plane,
				inWidth: inner,
				outWidth: ffProj.rows,
			})
			batch.encode(
				this.#ready().geglu.bind({
					source: { buffer: inBuf },
					destination: { buffer: workA },
				}),
				{ source: scratchBase, destination: 0, count: plane, width: ffWidth },
				computePassGroups(Math.ceil((plane * ffWidth) / PASS_WORKGROUP), this.#limits),
			)
			this.#encodeLinear(batch, {
				weight: this.#tensor(unetWeights, `${bPrefix}.ff.net.2.weight`),
				bias: this.#tensor(unetWeights, `${bPrefix}.ff.net.2.bias`),
				source: workA,
				sourceOffset: 0,
				destination: inBuf,
				destinationOffset: scratchBase,
				count: plane,
				inWidth: ffWidth,
				outWidth: inner,
			})
			this.#encodeAdd(batch, {
				source: inBuf,
				sourceBase: scratchBase,
				sourceStride: inner,
				sourceCol: 0,
				destination: workB,
				destinationBase: 0,
				destinationStride: inner,
				destinationCol: 0,
				width: inner,
				count: plane,
				sourceScale: 1,
				destinationScale: 1,
			})
		}
		this.#encodeLinear(batch, {
			weight: this.#tensor(unetWeights, `${prefix}.proj_out.weight`),
			bias: this.#tensor(unetWeights, `${prefix}.proj_out.bias`),
			source: workB,
			sourceOffset: 0,
			destination: workA,
			destinationOffset: 0,
			count: plane,
			inWidth: inner,
			outWidth: channels,
		})
		this.#encodeAdd(batch, {
			source: workA,
			sourceBase: 0,
			sourceStride: channels,
			sourceCol: 0,
			destination: inBuf,
			destinationBase: 0,
			destinationStride: channels,
			destinationCol: 0,
			width: channels,
			count: plane,
			sourceScale: 1,
			destinationScale: 1,
		})
		return inBuf
	}

	#encodeUNetMiddle(
		batch: WGSLBatchInterface,
		inBuf: GPUBuffer,
		channels: number,
		height: number,
		width: number,
		contextOffset: number,
	): GPUBuffer {
		const { middle } = this.#architecture.unet
		if (middle === undefined) return inBuf
		const mid0 = this.#encodeUNetResNet(
			batch,
			inBuf,
			channels,
			channels,
			height,
			width,
			'mid_block.resnets.0',
		)
		const midAttn =
			middle.transformers > 0
				? this.#encodeSpatialTransformer(
						batch,
						mid0,
						channels,
						height,
						width,
						contextOffset,
						middle.transformers,
						middle.heads,
						middle.head,
						false,
						'mid_block.attentions.0',
					)
				: mid0
		return this.#encodeUNetResNet(
			batch,
			midAttn,
			channels,
			channels,
			height,
			width,
			'mid_block.resnets.1',
		)
	}

	#encodeUNet(
		batch: WGSLBatchInterface,
		latHeight: number,
		latWidth: number,
		inputScale: number,
		contextOffset: number,
	): GPUBuffer {
		const { unet } = this.#architecture
		const unetWeights = this.#weights.unet
		const [act0, act1, , skipBuf] = this.#act
		const latPlane = latHeight * latWidth

		const inChannels = unet.inputs ?? unet.channels
		if (inChannels === unet.channels) {
			// Scale noisy latent into act0 as UNet input without modifying #latentBuffer.
			this.#encodeAdd(batch, {
				source: this.#latentBuffer,
				sourceBase: 0,
				sourceStride: unet.channels,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: unet.channels,
				destinationCol: 0,
				width: unet.channels,
				count: latPlane,
				sourceScale: inputScale,
				destinationScale: 0,
			})
		} else {
			// Concatenate scaled latent (C), spatial mask (1), and masked image latent (C) into act0.
			this.#encodeAdd(batch, {
				source: this.#latentBuffer,
				sourceBase: 0,
				sourceStride: unet.channels,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: inChannels,
				destinationCol: 0,
				width: unet.channels,
				count: latPlane,
				sourceScale: inputScale,
				destinationScale: 0,
			})
			this.#encodeAdd(batch, {
				source: this.#auxBuffer,
				sourceBase: this.#maskOffset,
				sourceStride: 1,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: inChannels,
				destinationCol: unet.channels,
				width: 1,
				count: latPlane,
				sourceScale: 1,
				destinationScale: 0,
			})
			this.#encodeAdd(batch, {
				source: this.#auxBuffer,
				sourceBase: this.#maskedLatentOffset,
				sourceStride: unet.channels,
				sourceCol: 0,
				destination: act0,
				destinationBase: 0,
				destinationStride: inChannels,
				destinationCol: unet.channels + 1,
				width: unet.channels,
				count: latPlane,
				sourceScale: 1,
				destinationScale: 0,
			})
		}
		// Stem conv_in: act0 -> act1, then push onto skipBuf.
		this.#encodeConv(batch, {
			weight: this.#tensor(unetWeights, 'conv_in.weight'),
			source: act0,
			sourceOffset: 0,
			destination: act1,
			destinationOffset: 0,
			inHeight: latHeight,
			inWidth: latWidth,
			inChannels,
			inChannelOffset: 0,
			fullInChannels: inChannels,
			outHeight: latHeight,
			outWidth: latWidth,
			outStride: unet.model,
			rows: unet.model,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			act1,
			0,
			this.#tensor(unetWeights, 'conv_in.bias'),
			0,
			unet.model,
			latPlane,
		)
		this.#encodeAdd(batch, {
			source: act1,
			sourceBase: 0,
			sourceStride: unet.model,
			sourceCol: 0,
			destination: skipBuf,
			destinationBase: 0,
			destinationStride: unet.model,
			destinationCol: 0,
			width: unet.model,
			count: latPlane,
			sourceScale: 1,
			destinationScale: 0,
		})

		const downState = unet.stages.reduce<{
			readonly buffer: GPUBuffer
			readonly channels: number
			readonly height: number
			readonly width: number
			readonly skipCursor: number
			readonly skips: ReadonlyArray<{
				readonly offset: number
				readonly channels: number
				readonly height: number
				readonly width: number
			}>
		}>(
			(acc, stage, s) => {
				const afterBlocks = Array.from({ length: stage.layers }).reduce<typeof acc>(
					(state, _unused, l) => {
						const afterRes = this.#encodeUNetResNet(
							batch,
							state.buffer,
							state.channels,
							stage.channels,
							state.height,
							state.width,
							`down_blocks.${s}.resnets.${l}`,
						)
						const nextBuf =
							stage.transformers > 0
								? this.#encodeSpatialTransformer(
										batch,
										afterRes,
										stage.channels,
										state.height,
										state.width,
										contextOffset,
										stage.transformers,
										stage.heads,
										stage.head,
										stage.cross === true,
										`down_blocks.${s}.attentions.${l}`,
									)
								: afterRes
						const plane = state.height * state.width
						this.#encodeAdd(batch, {
							source: nextBuf,
							sourceBase: 0,
							sourceStride: stage.channels,
							sourceCol: 0,
							destination: skipBuf,
							destinationBase: state.skipCursor,
							destinationStride: stage.channels,
							destinationCol: 0,
							width: stage.channels,
							count: plane,
							sourceScale: 1,
							destinationScale: 0,
						})
						return {
							buffer: nextBuf,
							channels: stage.channels,
							height: state.height,
							width: state.width,
							skipCursor: state.skipCursor + plane * stage.channels,
							skips: [
								...state.skips,
								{
									offset: state.skipCursor,
									channels: stage.channels,
									height: state.height,
									width: state.width,
								},
							],
						}
					},
					acc,
				)
				if (!stage.downsample) return afterBlocks
				const outH = Math.floor((afterBlocks.height + 2 - 3) / 2) + 1
				const outW = Math.floor((afterBlocks.width + 2 - 3) / 2) + 1
				const [dsBuf] = this.#freeBuffers([afterBlocks.buffer, skipBuf])
				if (dsBuf === undefined) {
					throw new InferError('UNet downsample requires a free scratch buffer.', {
						code: 'DEVICE',
					})
				}
				this.#encodeConv(batch, {
					weight: this.#tensor(unetWeights, `down_blocks.${s}.downsamplers.0.conv.weight`),
					source: afterBlocks.buffer,
					sourceOffset: 0,
					destination: dsBuf,
					destinationOffset: 0,
					inHeight: afterBlocks.height,
					inWidth: afterBlocks.width,
					inChannels: afterBlocks.channels,
					inChannelOffset: 0,
					fullInChannels: afterBlocks.channels,
					outHeight: outH,
					outWidth: outW,
					outStride: afterBlocks.channels,
					rows: afterBlocks.channels,
					rowOffset: 0,
					kernelHeight: 3,
					kernelWidth: 3,
					strideY: 2,
					strideX: 2,
					padY: 1,
					padX: 1,
					accumulate: 0,
				})
				this.#encodeBias(
					batch,
					dsBuf,
					0,
					this.#tensor(unetWeights, `down_blocks.${s}.downsamplers.0.conv.bias`),
					0,
					afterBlocks.channels,
					outH * outW,
				)
				this.#encodeAdd(batch, {
					source: dsBuf,
					sourceBase: 0,
					sourceStride: afterBlocks.channels,
					sourceCol: 0,
					destination: skipBuf,
					destinationBase: afterBlocks.skipCursor,
					destinationStride: afterBlocks.channels,
					destinationCol: 0,
					width: afterBlocks.channels,
					count: outH * outW,
					sourceScale: 1,
					destinationScale: 0,
				})
				return {
					buffer: dsBuf,
					channels: afterBlocks.channels,
					height: outH,
					width: outW,
					skipCursor: afterBlocks.skipCursor + outH * outW * afterBlocks.channels,
					skips: [
						...afterBlocks.skips,
						{
							offset: afterBlocks.skipCursor,
							channels: afterBlocks.channels,
							height: outH,
							width: outW,
						},
					],
				}
			},
			{
				buffer: act1,
				channels: unet.model,
				height: latHeight,
				width: latWidth,
				skipCursor: latPlane * unet.model,
				skips: [{ offset: 0, channels: unet.model, height: latHeight, width: latWidth }],
			},
		)

		const midBuf = this.#encodeUNetMiddle(
			batch,
			downState.buffer,
			downState.channels,
			downState.height,
			downState.width,
			contextOffset,
		)

		const upState = unet.stages.reduce<{
			readonly buffer: GPUBuffer
			readonly channels: number
			readonly height: number
			readonly width: number
			readonly consumed: number
		}>(
			(acc, _unused, u) => {
				const stage = unet.stages[unet.stages.length - 1 - u]
				if (stage === undefined) return acc
				const afterBlocks = Array.from({ length: stage.layers + 1 }).reduce<typeof acc>(
					(state, _unusedBlock, l) => {
						const skip = downState.skips[downState.skips.length - 1 - state.consumed]
						if (skip === undefined) return state
						const [concatBuf] = this.#freeBuffers([state.buffer, skipBuf])
						if (concatBuf === undefined) {
							throw new InferError('UNet up-block concat requires a free scratch buffer.', {
								code: 'DEVICE',
							})
						}
						const plane = state.height * state.width
						const totalC = state.channels + skip.channels
						this.#encodeAdd(batch, {
							source: state.buffer,
							sourceBase: 0,
							sourceStride: state.channels,
							sourceCol: 0,
							destination: concatBuf,
							destinationBase: 0,
							destinationStride: totalC,
							destinationCol: 0,
							width: state.channels,
							count: plane,
							sourceScale: 1,
							destinationScale: 0,
						})
						this.#encodeAdd(batch, {
							source: skipBuf,
							sourceBase: skip.offset,
							sourceStride: skip.channels,
							sourceCol: 0,
							destination: concatBuf,
							destinationBase: 0,
							destinationStride: totalC,
							destinationCol: state.channels,
							width: skip.channels,
							count: plane,
							sourceScale: 1,
							destinationScale: 0,
						})
						const afterRes = this.#encodeUNetResNet(
							batch,
							concatBuf,
							totalC,
							stage.channels,
							state.height,
							state.width,
							`up_blocks.${u}.resnets.${l}`,
						)
						const nextBuf =
							stage.transformers > 0
								? this.#encodeSpatialTransformer(
										batch,
										afterRes,
										stage.channels,
										state.height,
										state.width,
										contextOffset,
										stage.transformers,
										stage.heads,
										stage.head,
										stage.cross === true,
										`up_blocks.${u}.attentions.${l}`,
									)
								: afterRes
						return {
							buffer: nextBuf,
							channels: stage.channels,
							height: state.height,
							width: state.width,
							consumed: state.consumed + 1,
						}
					},
					acc,
				)
				const pairedDown = unet.stages[unet.stages.length - 2 - u]
				if (pairedDown === undefined || !pairedDown.downsample) return afterBlocks
				const [upBuf, convBuf] = this.#freeBuffers([afterBlocks.buffer, skipBuf])
				if (upBuf === undefined || convBuf === undefined) {
					throw new InferError('UNet upsample requires two free scratch buffers.', {
						code: 'DEVICE',
					})
				}
				this.#encodeUpsample(batch, {
					source: afterBlocks.buffer,
					sourceBase: 0,
					sourceStride: afterBlocks.channels,
					sourceCol: 0,
					destination: upBuf,
					destinationBase: 0,
					destinationStride: afterBlocks.channels,
					destinationCol: 0,
					inHeight: afterBlocks.height,
					inWidth: afterBlocks.width,
					channels: afterBlocks.channels,
				})
				const nextH = afterBlocks.height * 2
				const nextW = afterBlocks.width * 2
				this.#encodeConv(batch, {
					weight: this.#tensor(unetWeights, `up_blocks.${u}.upsamplers.0.conv.weight`),
					source: upBuf,
					sourceOffset: 0,
					destination: convBuf,
					destinationOffset: 0,
					inHeight: nextH,
					inWidth: nextW,
					inChannels: afterBlocks.channels,
					inChannelOffset: 0,
					fullInChannels: afterBlocks.channels,
					outHeight: nextH,
					outWidth: nextW,
					outStride: afterBlocks.channels,
					rows: afterBlocks.channels,
					rowOffset: 0,
					kernelHeight: 3,
					kernelWidth: 3,
					strideY: 1,
					strideX: 1,
					padY: 1,
					padX: 1,
					accumulate: 0,
				})
				this.#encodeBias(
					batch,
					convBuf,
					0,
					this.#tensor(unetWeights, `up_blocks.${u}.upsamplers.0.conv.bias`),
					0,
					afterBlocks.channels,
					nextH * nextW,
				)
				return {
					buffer: convBuf,
					channels: afterBlocks.channels,
					height: nextH,
					width: nextW,
					consumed: afterBlocks.consumed,
				}
			},
			{
				buffer: midBuf,
				channels: downState.channels,
				height: downState.height,
				width: downState.width,
				consumed: 0,
			},
		)

		const [normBuf, outBuf] = this.#freeBuffers([upState.buffer, skipBuf])
		if (normBuf === undefined || outBuf === undefined) {
			throw new InferError('UNet output head requires two free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		const outPlane = upState.height * upState.width
		this.#encodeGroupNorm(batch, {
			source: upState.buffer,
			sourceOffset: 0,
			destination: normBuf,
			destinationOffset: 0,
			gain: this.#tensor(unetWeights, 'conv_norm_out.weight'),
			bias: this.#tensor(unetWeights, 'conv_norm_out.bias'),
			spatial: outPlane,
			channels: upState.channels,
			groups: unet.groups,
			paramOffset: 0,
			epsilon: unet.epsilon,
		})
		this.#encodeActivation(batch, 'silu', normBuf, 0, outPlane * upState.channels)
		this.#encodeConv(batch, {
			weight: this.#tensor(unetWeights, 'conv_out.weight'),
			source: normBuf,
			sourceOffset: 0,
			destination: outBuf,
			destinationOffset: 0,
			inHeight: upState.height,
			inWidth: upState.width,
			inChannels: upState.channels,
			inChannelOffset: 0,
			fullInChannels: upState.channels,
			outHeight: upState.height,
			outWidth: upState.width,
			outStride: unet.channels,
			rows: unet.channels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			outBuf,
			0,
			this.#tensor(unetWeights, 'conv_out.bias'),
			0,
			unet.channels,
			outPlane,
		)
		return outBuf
	}

	#encodeVAEUpsampleStage(
		batch: WGSLBatchInterface,
		state: {
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		},
		stageIndex: number,
	): {
		readonly lo: GPUBuffer
		readonly hi: GPUBuffer | undefined
		readonly channels: number
		readonly height: number
		readonly width: number
	} {
		const vaeWeights = this.#weights.vae
		const nextH = state.height * 2
		const nextW = state.width * 2
		const nextPlane = nextH * nextW
		const nextBytes = nextPlane * state.channels * 4
		const maxBind = Math.min(this.#limits.binding, this.#limits.buffer)
		const upWeight = this.#tensor(
			vaeWeights,
			`decoder.up_blocks.${stageIndex}.upsamplers.0.conv.weight`,
		)
		const upBias = this.#optionalTensor(
			vaeWeights,
			`decoder.up_blocks.${stageIndex}.upsamplers.0.conv.bias`,
		)

		if (state.hi !== undefined) {
			throw new InferError('VAE upsample does not admit an already split input tensor.', {
				code: 'DEVICE',
				context: { stage: stageIndex, height: state.height, width: state.width },
			})
		}
		if (nextBytes <= maxBind) {
			const [upBuf, convBuf] = this.#freeBuffers([state.lo])
			if (upBuf === undefined || convBuf === undefined) {
				throw new InferError('VAE upsample requires two free scratch buffers.', { code: 'DEVICE' })
			}
			this.#encodeUpsample(batch, {
				source: state.lo,
				sourceBase: 0,
				sourceStride: state.channels,
				sourceCol: 0,
				destination: upBuf,
				destinationBase: 0,
				destinationStride: state.channels,
				destinationCol: 0,
				inHeight: state.height,
				inWidth: state.width,
				channels: state.channels,
			})
			this.#encodeConv(batch, {
				weight: upWeight,
				source: upBuf,
				sourceOffset: 0,
				destination: convBuf,
				destinationOffset: 0,
				inHeight: nextH,
				inWidth: nextW,
				inChannels: state.channels,
				inChannelOffset: 0,
				fullInChannels: state.channels,
				outHeight: nextH,
				outWidth: nextW,
				outStride: state.channels,
				rows: state.channels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			if (upBias !== undefined) {
				this.#encodeBias(batch, convBuf, 0, upBias, 0, state.channels, nextPlane)
			}
			return { lo: convBuf, hi: undefined, channels: state.channels, height: nextH, width: nextW }
		}

		// Split upsample output across two disjoint scratch buffers when H*W*C*4 passes maxStorageBufferBindingSize.
		const half = state.channels / 2
		const [upLo, upHi, freeThird] = this.#freeBuffers([state.lo])
		if (upLo === undefined || upHi === undefined || freeThird === undefined) {
			throw new InferError('Split VAE upsample requires three free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		this.#encodeUpsample(batch, {
			source: state.lo,
			sourceBase: 0,
			sourceStride: state.channels,
			sourceCol: 0,
			destination: upLo,
			destinationBase: 0,
			destinationStride: half,
			destinationCol: 0,
			inHeight: state.height,
			inWidth: state.width,
			channels: half,
		})
		this.#encodeUpsample(batch, {
			source: state.lo,
			sourceBase: 0,
			sourceStride: state.channels,
			sourceCol: half,
			destination: upHi,
			destinationBase: 0,
			destinationStride: half,
			destinationCol: 0,
			inHeight: state.height,
			inWidth: state.width,
			channels: half,
		})
		// state.lo and freeThird are both free destinations for split-output 3x3 upsampler conv.
		const dstLo = state.lo
		const dstHi = freeThird
		this.#encodeConv(batch, {
			weight: upWeight,
			source: upLo,
			sourceOffset: 0,
			destination: dstLo,
			destinationOffset: 0,
			inHeight: nextH,
			inWidth: nextW,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: nextH,
			outWidth: nextW,
			outStride: half,
			rows: half,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeConv(batch, {
			weight: upWeight,
			source: upHi,
			sourceOffset: 0,
			destination: dstLo,
			destinationOffset: 0,
			inHeight: nextH,
			inWidth: nextW,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: nextH,
			outWidth: nextW,
			outStride: half,
			rows: half,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 1,
		})
		this.#encodeConv(batch, {
			weight: upWeight,
			source: upLo,
			sourceOffset: 0,
			destination: dstHi,
			destinationOffset: 0,
			inHeight: nextH,
			inWidth: nextW,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: nextH,
			outWidth: nextW,
			outStride: half,
			rows: half,
			rowOffset: half,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeConv(batch, {
			weight: upWeight,
			source: upHi,
			sourceOffset: 0,
			destination: dstHi,
			destinationOffset: 0,
			inHeight: nextH,
			inWidth: nextW,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: nextH,
			outWidth: nextW,
			outStride: half,
			rows: half,
			rowOffset: half,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 1,
		})
		if (upBias !== undefined) {
			this.#encodeBias(batch, dstLo, 0, upBias, 0, half, nextPlane)
			this.#encodeBias(batch, dstHi, 0, upBias, half, half, nextPlane)
		}
		return { lo: dstLo, hi: dstHi, channels: state.channels, height: nextH, width: nextW }
	}

	#encodeKLVAEResNet(
		batch: WGSLBatchInterface,
		state: {
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		},
		outChannels: number,
		prefix: string,
	): {
		readonly lo: GPUBuffer
		readonly hi: GPUBuffer | undefined
		readonly channels: number
		readonly height: number
		readonly width: number
	} {
		const { vae } = this.#architecture
		const vaeWeights = this.#weights.vae
		const plane = state.height * state.width

		if (state.hi === undefined) {
			const [workA, workB] = this.#freeBuffers([state.lo])
			if (workA === undefined || workB === undefined) {
				throw new InferError('VAE ResNet requires two free scratch buffers.', { code: 'DEVICE' })
			}
			this.#encodeGroupNorm(batch, {
				source: state.lo,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				gain: this.#tensor(vaeWeights, `${prefix}.norm1.weight`),
				bias: this.#tensor(vaeWeights, `${prefix}.norm1.bias`),
				spatial: plane,
				channels: state.channels,
				groups: vae.groups,
				paramOffset: 0,
				epsilon: vae.epsilon,
			})
			this.#encodeActivation(batch, 'silu', workA, 0, plane * state.channels)
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, `${prefix}.conv1.weight`),
				source: workA,
				sourceOffset: 0,
				destination: workB,
				destinationOffset: 0,
				inHeight: state.height,
				inWidth: state.width,
				inChannels: state.channels,
				inChannelOffset: 0,
				fullInChannels: state.channels,
				outHeight: state.height,
				outWidth: state.width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				workB,
				0,
				this.#tensor(vaeWeights, `${prefix}.conv1.bias`),
				0,
				outChannels,
				plane,
			)
			this.#encodeGroupNorm(batch, {
				source: workB,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				gain: this.#tensor(vaeWeights, `${prefix}.norm2.weight`),
				bias: this.#tensor(vaeWeights, `${prefix}.norm2.bias`),
				spatial: plane,
				channels: outChannels,
				groups: vae.groups,
				paramOffset: 0,
				epsilon: vae.epsilon,
			})
			this.#encodeActivation(batch, 'silu', workA, 0, plane * outChannels)
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, `${prefix}.conv2.weight`),
				source: workA,
				sourceOffset: 0,
				destination: workB,
				destinationOffset: 0,
				inHeight: state.height,
				inWidth: state.width,
				inChannels: outChannels,
				inChannelOffset: 0,
				fullInChannels: outChannels,
				outHeight: state.height,
				outWidth: state.width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				workB,
				0,
				this.#tensor(vaeWeights, `${prefix}.conv2.bias`),
				0,
				outChannels,
				plane,
			)
			const shortcutWeight = this.#optionalTensor(vaeWeights, `${prefix}.conv_shortcut.weight`)
			if (state.channels === outChannels && shortcutWeight === undefined) {
				this.#encodeAdd(batch, {
					source: state.lo,
					sourceBase: 0,
					sourceStride: outChannels,
					sourceCol: 0,
					destination: workB,
					destinationBase: 0,
					destinationStride: outChannels,
					destinationCol: 0,
					width: outChannels,
					count: plane,
					sourceScale: 1,
					destinationScale: 1,
				})
			} else {
				this.#encodeConv(batch, {
					weight: shortcutWeight ?? this.#tensor(vaeWeights, `${prefix}.conv_shortcut.weight`),
					source: state.lo,
					sourceOffset: 0,
					destination: workA,
					destinationOffset: 0,
					inHeight: state.height,
					inWidth: state.width,
					inChannels: state.channels,
					inChannelOffset: 0,
					fullInChannels: state.channels,
					outHeight: state.height,
					outWidth: state.width,
					outStride: outChannels,
					rows: outChannels,
					rowOffset: 0,
					kernelHeight: 1,
					kernelWidth: 1,
					strideY: 1,
					strideX: 1,
					padY: 0,
					padX: 0,
					accumulate: 0,
				})
				const shortcutBias = this.#optionalTensor(vaeWeights, `${prefix}.conv_shortcut.bias`)
				if (shortcutBias !== undefined) {
					this.#encodeBias(batch, workA, 0, shortcutBias, 0, outChannels, plane)
				}
				this.#encodeAdd(batch, {
					source: workA,
					sourceBase: 0,
					sourceStride: outChannels,
					sourceCol: 0,
					destination: workB,
					destinationBase: 0,
					destinationStride: outChannels,
					destinationCol: 0,
					width: outChannels,
					count: plane,
					sourceScale: 1,
					destinationScale: 1,
				})
			}
			return {
				lo: workB,
				hi: undefined,
				channels: outChannels,
				height: state.height,
				width: state.width,
			}
		}

		// Split-input -> unsplit-output ResNet (for example 512x512 Stage 3 ResNet 0: 256 -> 128).
		const half = state.channels / 2
		const halfGroups = vae.groups / 2
		const [shortcutBuf, workBuf] = this.#freeBuffers([state.lo, state.hi])
		if (shortcutBuf === undefined || workBuf === undefined) {
			throw new InferError('Split VAE ResNet requires two free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		const shortcutWeight = this.#tensor(vaeWeights, `${prefix}.conv_shortcut.weight`)
		const shortcutBias = this.#optionalTensor(vaeWeights, `${prefix}.conv_shortcut.bias`)
		this.#encodeConv(batch, {
			weight: shortcutWeight,
			source: state.lo,
			sourceOffset: 0,
			destination: shortcutBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 0,
		})
		this.#encodeConv(batch, {
			weight: shortcutWeight,
			source: state.hi,
			sourceOffset: 0,
			destination: shortcutBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 1,
		})
		if (shortcutBias !== undefined) {
			this.#encodeBias(batch, shortcutBuf, 0, shortcutBias, 0, outChannels, plane)
		}

		const norm1Gain = this.#tensor(vaeWeights, `${prefix}.norm1.weight`)
		const norm1Bias = this.#tensor(vaeWeights, `${prefix}.norm1.bias`)
		const conv1Weight = this.#tensor(vaeWeights, `${prefix}.conv1.weight`)
		const conv1Bias = this.#tensor(vaeWeights, `${prefix}.conv1.bias`)
		// Lower half: norm1 -> silu -> conv1(acc=0) into state.lo after norm1 consumes state.lo.
		this.#encodeGroupNorm(batch, {
			source: state.lo,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			gain: norm1Gain,
			bias: norm1Bias,
			spatial: plane,
			channels: half,
			groups: halfGroups,
			paramOffset: 0,
			epsilon: vae.epsilon,
		})
		this.#encodeActivation(batch, 'silu', workBuf, 0, plane * half)
		this.#encodeConv(batch, {
			weight: conv1Weight,
			source: workBuf,
			sourceOffset: 0,
			destination: state.lo,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		// Upper half: norm1 -> silu -> conv1(acc=1) into state.lo.
		this.#encodeGroupNorm(batch, {
			source: state.hi,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			gain: norm1Gain,
			bias: norm1Bias,
			spatial: plane,
			channels: half,
			groups: halfGroups,
			paramOffset: half,
			epsilon: vae.epsilon,
		})
		this.#encodeActivation(batch, 'silu', workBuf, 0, plane * half)
		this.#encodeConv(batch, {
			weight: conv1Weight,
			source: workBuf,
			sourceOffset: 0,
			destination: state.lo,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 1,
		})
		this.#encodeBias(batch, state.lo, 0, conv1Bias, 0, outChannels, plane)

		// Unsplit norm2 -> silu -> conv2 + shortcut.
		this.#encodeGroupNorm(batch, {
			source: state.lo,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			gain: this.#tensor(vaeWeights, `${prefix}.norm2.weight`),
			bias: this.#tensor(vaeWeights, `${prefix}.norm2.bias`),
			spatial: plane,
			channels: outChannels,
			groups: vae.groups,
			paramOffset: 0,
			epsilon: vae.epsilon,
		})
		this.#encodeActivation(batch, 'silu', workBuf, 0, plane * outChannels)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.conv2.weight`),
			source: workBuf,
			sourceOffset: 0,
			destination: state.lo,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: outChannels,
			inChannelOffset: 0,
			fullInChannels: outChannels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			state.lo,
			0,
			this.#tensor(vaeWeights, `${prefix}.conv2.bias`),
			0,
			outChannels,
			plane,
		)
		this.#encodeAdd(batch, {
			source: shortcutBuf,
			sourceBase: 0,
			sourceStride: outChannels,
			sourceCol: 0,
			destination: state.lo,
			destinationBase: 0,
			destinationStride: outChannels,
			destinationCol: 0,
			width: outChannels,
			count: plane,
			sourceScale: 1,
			destinationScale: 1,
		})
		return {
			lo: state.lo,
			hi: undefined,
			channels: outChannels,
			height: state.height,
			width: state.width,
		}
	}

	#encodeTinyVAEResNet(
		batch: WGSLBatchInterface,
		state: {
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		},
		outChannels: number,
		prefix: string,
	): {
		readonly lo: GPUBuffer
		readonly hi: GPUBuffer | undefined
		readonly channels: number
		readonly height: number
		readonly width: number
	} {
		const vaeWeights = this.#weights.vae
		const plane = state.height * state.width
		const skipWeight = this.#optionalTensor(vaeWeights, `${prefix}.conv_shortcut.weight`)
		const skipBias = this.#optionalTensor(vaeWeights, `${prefix}.conv_shortcut.bias`)

		if (state.hi === undefined) {
			const [workA, workB] = this.#freeBuffers([state.lo])
			if (workA === undefined || workB === undefined) {
				throw new InferError('Tiny VAE block requires two free scratch buffers.', {
					code: 'DEVICE',
				})
			}
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, `${prefix}.conv1.weight`),
				source: state.lo,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				inHeight: state.height,
				inWidth: state.width,
				inChannels: state.channels,
				inChannelOffset: 0,
				fullInChannels: state.channels,
				outHeight: state.height,
				outWidth: state.width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				workA,
				0,
				this.#tensor(vaeWeights, `${prefix}.conv1.bias`),
				0,
				outChannels,
				plane,
			)
			this.#encodeActivation(batch, 'relu', workA, 0, plane * outChannels)
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, `${prefix}.conv2.weight`),
				source: workA,
				sourceOffset: 0,
				destination: workB,
				destinationOffset: 0,
				inHeight: state.height,
				inWidth: state.width,
				inChannels: outChannels,
				inChannelOffset: 0,
				fullInChannels: outChannels,
				outHeight: state.height,
				outWidth: state.width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				workB,
				0,
				this.#tensor(vaeWeights, `${prefix}.conv2.bias`),
				0,
				outChannels,
				plane,
			)
			this.#encodeActivation(batch, 'relu', workB, 0, plane * outChannels)
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, `${prefix}.conv3.weight`),
				source: workB,
				sourceOffset: 0,
				destination: workA,
				destinationOffset: 0,
				inHeight: state.height,
				inWidth: state.width,
				inChannels: outChannels,
				inChannelOffset: 0,
				fullInChannels: outChannels,
				outHeight: state.height,
				outWidth: state.width,
				outStride: outChannels,
				rows: outChannels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				workA,
				0,
				this.#tensor(vaeWeights, `${prefix}.conv3.bias`),
				0,
				outChannels,
				plane,
			)
			if (skipWeight !== undefined) {
				this.#encodeConv(batch, {
					weight: skipWeight,
					source: state.lo,
					sourceOffset: 0,
					destination: workB,
					destinationOffset: 0,
					inHeight: state.height,
					inWidth: state.width,
					inChannels: state.channels,
					inChannelOffset: 0,
					fullInChannels: state.channels,
					outHeight: state.height,
					outWidth: state.width,
					outStride: outChannels,
					rows: outChannels,
					rowOffset: 0,
					kernelHeight: 1,
					kernelWidth: 1,
					strideY: 1,
					strideX: 1,
					padY: 0,
					padX: 0,
					accumulate: 0,
				})
				if (skipBias !== undefined) {
					this.#encodeBias(batch, workB, 0, skipBias, 0, outChannels, plane)
				}
				this.#encodeAdd(batch, {
					source: workB,
					sourceBase: 0,
					sourceStride: outChannels,
					sourceCol: 0,
					destination: workA,
					destinationBase: 0,
					destinationStride: outChannels,
					destinationCol: 0,
					width: outChannels,
					count: plane,
					sourceScale: 1,
					destinationScale: 1,
				})
			} else {
				this.#encodeAdd(batch, {
					source: state.lo,
					sourceBase: 0,
					sourceStride: outChannels,
					sourceCol: 0,
					destination: workA,
					destinationBase: 0,
					destinationStride: outChannels,
					destinationCol: 0,
					width: outChannels,
					count: plane,
					sourceScale: 1,
					destinationScale: 1,
				})
			}
			this.#encodeActivation(batch, 'relu', workA, 0, plane * outChannels)
			return {
				lo: workA,
				hi: undefined,
				channels: outChannels,
				height: state.height,
				width: state.width,
			}
		}

		// Split-input -> unsplit-output Tiny VAE block.
		const half = state.channels / 2
		const [shortcutBuf, workBuf] = this.#freeBuffers([state.lo, state.hi])
		if (shortcutBuf === undefined || workBuf === undefined || skipWeight === undefined) {
			throw new InferError('Split Tiny VAE block requires shortcut weight and two free buffers.', {
				code: 'DEVICE',
			})
		}
		this.#encodeConv(batch, {
			weight: skipWeight,
			source: state.lo,
			sourceOffset: 0,
			destination: shortcutBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 0,
		})
		this.#encodeConv(batch, {
			weight: skipWeight,
			source: state.hi,
			sourceOffset: 0,
			destination: shortcutBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 1,
		})
		if (skipBias !== undefined) {
			this.#encodeBias(batch, shortcutBuf, 0, skipBias, 0, outChannels, plane)
		}
		const conv1Weight = this.#tensor(vaeWeights, `${prefix}.conv1.weight`)
		this.#encodeConv(batch, {
			weight: conv1Weight,
			source: state.lo,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: 0,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeConv(batch, {
			weight: conv1Weight,
			source: state.hi,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: half,
			inChannelOffset: half,
			fullInChannels: state.channels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 1,
		})
		this.#encodeBias(
			batch,
			workBuf,
			0,
			this.#tensor(vaeWeights, `${prefix}.conv1.bias`),
			0,
			outChannels,
			plane,
		)
		this.#encodeActivation(batch, 'relu', workBuf, 0, plane * outChannels)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.conv2.weight`),
			source: workBuf,
			sourceOffset: 0,
			destination: state.lo,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: outChannels,
			inChannelOffset: 0,
			fullInChannels: outChannels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			state.lo,
			0,
			this.#tensor(vaeWeights, `${prefix}.conv2.bias`),
			0,
			outChannels,
			plane,
		)
		this.#encodeActivation(batch, 'relu', state.lo, 0, plane * outChannels)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.conv3.weight`),
			source: state.lo,
			sourceOffset: 0,
			destination: workBuf,
			destinationOffset: 0,
			inHeight: state.height,
			inWidth: state.width,
			inChannels: outChannels,
			inChannelOffset: 0,
			fullInChannels: outChannels,
			outHeight: state.height,
			outWidth: state.width,
			outStride: outChannels,
			rows: outChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			workBuf,
			0,
			this.#tensor(vaeWeights, `${prefix}.conv3.bias`),
			0,
			outChannels,
			plane,
		)
		this.#encodeAdd(batch, {
			source: shortcutBuf,
			sourceBase: 0,
			sourceStride: outChannels,
			sourceCol: 0,
			destination: workBuf,
			destinationBase: 0,
			destinationStride: outChannels,
			destinationCol: 0,
			width: outChannels,
			count: plane,
			sourceScale: 1,
			destinationScale: 1,
		})
		this.#encodeActivation(batch, 'relu', workBuf, 0, plane * outChannels)
		return {
			lo: workBuf,
			hi: undefined,
			channels: outChannels,
			height: state.height,
			width: state.width,
		}
	}

	#encodeVAEPostQuant(batch: WGSLBatchInterface, latHeight: number, latWidth: number): GPUBuffer {
		const { vae } = this.#architecture
		if (!vae.post) return this.#latentBuffer
		const vaeWeights = this.#weights.vae
		const [act0] = this.#act
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, 'post_quant_conv.weight'),
			source: this.#latentBuffer,
			sourceOffset: 0,
			destination: act0,
			destinationOffset: 0,
			inHeight: latHeight,
			inWidth: latWidth,
			inChannels: vae.channels,
			inChannelOffset: 0,
			fullInChannels: vae.channels,
			outHeight: latHeight,
			outWidth: latWidth,
			outStride: vae.channels,
			rows: vae.channels,
			rowOffset: 0,
			kernelHeight: 1,
			kernelWidth: 1,
			strideY: 1,
			strideX: 1,
			padY: 0,
			padX: 0,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			act0,
			0,
			this.#tensor(vaeWeights, 'post_quant_conv.bias'),
			0,
			vae.channels,
			latHeight * latWidth,
		)
		return act0
	}

	#encodeVAEMidAttention(
		batch: WGSLBatchInterface,
		mid0: {
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		},
		prefix: string,
	): {
		readonly lo: GPUBuffer
		readonly hi: GPUBuffer | undefined
		readonly channels: number
		readonly height: number
		readonly width: number
	} {
		const { vae } = this.#architecture
		if (!vae.attention) return mid0
		const vaeWeights = this.#weights.vae
		const [workA, workB] = this.#freeBuffers([mid0.lo])
		if (workA === undefined || workB === undefined) {
			throw new InferError('VAE middle attention requires two free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		const latPlane = mid0.height * mid0.width
		const midC = mid0.channels
		const midElems = latPlane * midC
		this.#encodeGroupNorm(batch, {
			source: mid0.lo,
			sourceOffset: 0,
			destination: workA,
			destinationOffset: 0,
			gain: this.#tensor(vaeWeights, `${prefix}.group_norm.weight`),
			bias: this.#tensor(vaeWeights, `${prefix}.group_norm.bias`),
			spatial: latPlane,
			channels: midC,
			groups: vae.groups,
			paramOffset: 0,
			epsilon: vae.epsilon,
		})
		this.#encodeLinear(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.to_q.weight`),
			bias: this.#optionalTensor(vaeWeights, `${prefix}.to_q.bias`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: 0,
			count: latPlane,
			inWidth: midC,
			outWidth: midC,
		})
		this.#encodeLinear(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.to_k.weight`),
			bias: this.#optionalTensor(vaeWeights, `${prefix}.to_k.bias`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: midElems,
			count: latPlane,
			inWidth: midC,
			outWidth: midC,
		})
		this.#encodeLinear(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.to_v.weight`),
			bias: this.#optionalTensor(vaeWeights, `${prefix}.to_v.bias`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: midElems * 2,
			count: latPlane,
			inWidth: midC,
			outWidth: midC,
		})
		this.#encodeAttend(batch, {
			queries: workB,
			queriesOffset: 0,
			keys: workB,
			keysOffset: midElems,
			values: workB,
			valuesOffset: midElems * 2,
			destination: workA,
			destinationOffset: 0,
			queryCount: latPlane,
			keyCount: latPlane,
			heads: 1,
			head: midC,
			causal: false,
		})
		this.#encodeLinear(batch, {
			weight: this.#tensor(vaeWeights, `${prefix}.to_out.weight`),
			bias: this.#optionalTensor(vaeWeights, `${prefix}.to_out.bias`),
			source: workA,
			sourceOffset: 0,
			destination: workB,
			destinationOffset: 0,
			count: latPlane,
			inWidth: midC,
			outWidth: midC,
		})
		this.#encodeAdd(batch, {
			source: workB,
			sourceBase: 0,
			sourceStride: midC,
			sourceCol: 0,
			destination: mid0.lo,
			destinationBase: 0,
			destinationStride: midC,
			destinationCol: 0,
			width: midC,
			count: latPlane,
			sourceScale: 1,
			destinationScale: 1,
		})
		return mid0
	}

	#encodeVAE(batch: WGSLBatchInterface, latHeight: number, latWidth: number): GPUBuffer {
		const { vae } = this.#architecture
		const vaeWeights = this.#weights.vae
		const [act0, act1] = this.#act
		const latPlane = latHeight * latWidth
		const latElements = latPlane * vae.channels

		// Unscale latent in-place (with AutoencoderTiny tanh(z / 3) * 3 clamp when tiny is true).
		this.#encodeStep(batch, {
			latent: this.#latentBuffer,
			prediction: this.#auxBuffer,
			predictionOffset: 0,
			length: latElements,
			seed: 0,
			step: 0,
			clamp: vae.tiny === true,
			state: 1 / vae.scale,
			output: 0,
			noise: 0,
			shift: vae.shift,
		})

		const midC = vae.stages[0] ?? 16
		if (vae.tiny === true) {
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, 'decoder.conv_in.weight'),
				source: this.#latentBuffer,
				sourceOffset: 0,
				destination: act0,
				destinationOffset: 0,
				inHeight: latHeight,
				inWidth: latWidth,
				inChannels: vae.channels,
				inChannelOffset: 0,
				fullInChannels: vae.channels,
				outHeight: latHeight,
				outWidth: latWidth,
				outStride: midC,
				rows: midC,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				act0,
				0,
				this.#tensor(vaeWeights, 'decoder.conv_in.bias'),
				0,
				midC,
				latPlane,
			)
			this.#encodeActivation(batch, 'relu', act0, 0, latPlane * midC)

			const last = vae.stages.reduce<{
				readonly lo: GPUBuffer
				readonly hi: GPUBuffer | undefined
				readonly channels: number
				readonly height: number
				readonly width: number
			}>(
				(stageState, stageC, u) => {
					const blockCount = vae.layers[u] ?? 1
					const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
						(prev, _unused, l) =>
							this.#encodeTinyVAEResNet(batch, prev, stageC, `decoder.up_blocks.${u}.resnets.${l}`),
						stageState,
					)
					return u < vae.stages.length - 1
						? this.#encodeVAEUpsampleStage(batch, afterBlocks, u)
						: afterBlocks
				},
				{ lo: act0, hi: undefined, channels: midC, height: latHeight, width: latWidth },
			)
			const [outBuf] = this.#freeBuffers(last.hi === undefined ? [last.lo] : [last.lo, last.hi])
			if (outBuf === undefined) {
				throw new InferError('Tiny VAE output conv requires a free scratch buffer.', {
					code: 'DEVICE',
				})
			}
			const outPlane = last.height * last.width
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, 'decoder.conv_out.weight'),
				source: last.lo,
				sourceOffset: 0,
				destination: outBuf,
				destinationOffset: 0,
				inHeight: last.height,
				inWidth: last.width,
				inChannels: last.channels,
				inChannelOffset: 0,
				fullInChannels: last.channels,
				outHeight: last.height,
				outWidth: last.width,
				outStride: vae.out,
				rows: vae.out,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			this.#encodeBias(
				batch,
				outBuf,
				0,
				this.#tensor(vaeWeights, 'decoder.conv_out.bias'),
				0,
				vae.out,
				outPlane,
			)
			return outBuf
		}

		// AutoencoderKL path.
		const entrySource = this.#encodeVAEPostQuant(batch, latHeight, latWidth)
		const stemDst = entrySource === act0 ? act1 : act0
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, 'decoder.conv_in.weight'),
			source: entrySource,
			sourceOffset: 0,
			destination: stemDst,
			destinationOffset: 0,
			inHeight: latHeight,
			inWidth: latWidth,
			inChannels: vae.channels,
			inChannelOffset: 0,
			fullInChannels: vae.channels,
			outHeight: latHeight,
			outWidth: latWidth,
			outStride: midC,
			rows: midC,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			stemDst,
			0,
			this.#tensor(vaeWeights, 'decoder.conv_in.bias'),
			0,
			midC,
			latPlane,
		)
		const mid0 = this.#encodeKLVAEResNet(
			batch,
			{ lo: stemDst, hi: undefined, channels: midC, height: latHeight, width: latWidth },
			midC,
			'decoder.mid_block.resnets.0',
		)
		const afterMidAttn = this.#encodeVAEMidAttention(batch, mid0, 'decoder.mid_block.attentions.0')
		const mid1 = this.#encodeKLVAEResNet(batch, afterMidAttn, midC, 'decoder.mid_block.resnets.1')

		const last = vae.stages.reduce<{
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		}>((stageState, stageC, u) => {
			const blockCount = vae.layers[u] ?? 1
			const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
				(prev, _unused, l) =>
					this.#encodeKLVAEResNet(batch, prev, stageC, `decoder.up_blocks.${u}.resnets.${l}`),
				stageState,
			)
			return u < vae.stages.length - 1
				? this.#encodeVAEUpsampleStage(batch, afterBlocks, u)
				: afterBlocks
		}, mid1)

		const [normBuf, outBuf] = this.#freeBuffers(
			last.hi === undefined ? [last.lo] : [last.lo, last.hi],
		)
		if (normBuf === undefined || outBuf === undefined) {
			throw new InferError('VAE output head requires two free scratch buffers.', { code: 'DEVICE' })
		}
		const outPlane = last.height * last.width
		this.#encodeGroupNorm(batch, {
			source: last.lo,
			sourceOffset: 0,
			destination: normBuf,
			destinationOffset: 0,
			gain: this.#tensor(vaeWeights, 'decoder.conv_norm_out.weight'),
			bias: this.#tensor(vaeWeights, 'decoder.conv_norm_out.bias'),
			spatial: outPlane,
			channels: last.channels,
			groups: vae.groups,
			paramOffset: 0,
			epsilon: vae.epsilon,
		})
		this.#encodeActivation(batch, 'silu', normBuf, 0, outPlane * last.channels)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, 'decoder.conv_out.weight'),
			source: normBuf,
			sourceOffset: 0,
			destination: outBuf,
			destinationOffset: 0,
			inHeight: last.height,
			inWidth: last.width,
			inChannels: last.channels,
			inChannelOffset: 0,
			fullInChannels: last.channels,
			outHeight: last.height,
			outWidth: last.width,
			outStride: vae.out,
			rows: vae.out,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		this.#encodeBias(
			batch,
			outBuf,
			0,
			this.#tensor(vaeWeights, 'decoder.conv_out.bias'),
			0,
			vae.out,
			outPlane,
		)
		return outBuf
	}

	#encodeVAEEncoder(
		batch: WGSLBatchInterface,
		prepared: Float32Array<ArrayBuffer>,
		height: number,
		width: number,
		destination: GPUBuffer,
		destinationOffset: number,
	): void {
		const { vae } = this.#architecture
		const vaeWeights = this.#weights.vae
		const [act0, act1] = this.#act
		const encStages = vae.stages.toReversed()
		const encLayers =
			vae.tiny === true
				? vae.layers.toReversed()
				: vae.layers.toReversed().map((count) => Math.max(1, count - 1))
		const c0 = encStages[0] ?? 16
		batch.write({ buffer: act0 }, prepared)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, 'encoder.conv_in.weight'),
			source: act0,
			sourceOffset: 0,
			destination: act1,
			destinationOffset: 0,
			inHeight: height,
			inWidth: width,
			inChannels: vae.out,
			inChannelOffset: 0,
			fullInChannels: vae.out,
			outHeight: height,
			outWidth: width,
			outStride: c0,
			rows: c0,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		const stemBias = this.#optionalTensor(vaeWeights, 'encoder.conv_in.bias')
		if (stemBias !== undefined) {
			this.#encodeBias(batch, act1, 0, stemBias, 0, c0, height * width)
		}
		if (vae.tiny === true) {
			const last = encStages.reduce<{
				readonly lo: GPUBuffer
				readonly hi: GPUBuffer | undefined
				readonly channels: number
				readonly height: number
				readonly width: number
			}>(
				(stageState, stageC, s) => {
					const blockCount = encLayers[s] ?? 1
					const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
						(prev, _unused, l) =>
							this.#encodeTinyVAEResNet(
								batch,
								prev,
								stageC,
								`encoder.down_blocks.${s}.resnets.${l}`,
							),
						stageState,
					)
					if (s >= encStages.length - 1) return afterBlocks
					const nextChannels = encStages[s + 1] ?? afterBlocks.channels
					const nextHeight = Math.floor((afterBlocks.height + 2 - 3) / 2) + 1
					const nextWidth = Math.floor((afterBlocks.width + 2 - 3) / 2) + 1
					const [dsBuf] = this.#freeBuffers([afterBlocks.lo])
					if (dsBuf === undefined) {
						throw new InferError('Tiny VAE encoder downsample requires a free scratch buffer.', {
							code: 'DEVICE',
						})
					}
					const dsPrefix = `encoder.down_blocks.${s}.downsamplers.0.conv`
					this.#encodeConv(batch, {
						weight: this.#tensor(vaeWeights, `${dsPrefix}.weight`),
						source: afterBlocks.lo,
						sourceOffset: 0,
						destination: dsBuf,
						destinationOffset: 0,
						inHeight: afterBlocks.height,
						inWidth: afterBlocks.width,
						inChannels: afterBlocks.channels,
						inChannelOffset: 0,
						fullInChannels: afterBlocks.channels,
						outHeight: nextHeight,
						outWidth: nextWidth,
						outStride: nextChannels,
						rows: nextChannels,
						rowOffset: 0,
						kernelHeight: 3,
						kernelWidth: 3,
						strideY: 2,
						strideX: 2,
						padY: 1,
						padX: 1,
						accumulate: 0,
					})
					const dsBias = this.#optionalTensor(vaeWeights, `${dsPrefix}.bias`)
					if (dsBias !== undefined) {
						this.#encodeBias(batch, dsBuf, 0, dsBias, 0, nextChannels, nextHeight * nextWidth)
					}
					return {
						lo: dsBuf,
						hi: undefined,
						channels: nextChannels,
						height: nextHeight,
						width: nextWidth,
					}
				},
				{ lo: act1, hi: undefined, channels: c0, height, width },
			)
			const [outBuf] = this.#freeBuffers([last.lo])
			if (outBuf === undefined) {
				throw new InferError('Tiny VAE encoder output conv requires a free scratch buffer.', {
					code: 'DEVICE',
				})
			}
			const latPlane = last.height * last.width
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, 'encoder.conv_out.weight'),
				source: last.lo,
				sourceOffset: 0,
				destination: outBuf,
				destinationOffset: 0,
				inHeight: last.height,
				inWidth: last.width,
				inChannels: last.channels,
				inChannelOffset: 0,
				fullInChannels: last.channels,
				outHeight: last.height,
				outWidth: last.width,
				outStride: vae.channels,
				rows: vae.channels,
				rowOffset: 0,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			})
			const outBias = this.#optionalTensor(vaeWeights, 'encoder.conv_out.bias')
			if (outBias !== undefined) {
				this.#encodeBias(batch, outBuf, 0, outBias, 0, vae.channels, latPlane)
			}
			if (vae.shift !== 0) {
				this.#encodeStep(batch, {
					latent: outBuf,
					prediction: this.#auxBuffer,
					predictionOffset: 0,
					length: latPlane * vae.channels,
					seed: 0,
					step: 0,
					clamp: false,
					state: vae.scale,
					output: 0,
					noise: 0,
					shift: -vae.shift * vae.scale,
				})
			}
			this.#encodeAdd(batch, {
				source: outBuf,
				sourceBase: 0,
				sourceStride: vae.channels,
				sourceCol: 0,
				destination,
				destinationBase: destinationOffset,
				destinationStride: vae.channels,
				destinationCol: 0,
				width: vae.channels,
				count: latPlane,
				sourceScale: vae.shift === 0 ? vae.scale : 1,
				destinationScale: 0,
			})
			return
		}
		const asymmetric = vae.padded !== true
		const down = encStages.reduce<{
			readonly lo: GPUBuffer
			readonly hi: GPUBuffer | undefined
			readonly channels: number
			readonly height: number
			readonly width: number
		}>(
			(stageState, stageC, s) => {
				const blockCount = encLayers[s] ?? 1
				const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
					(prev, _unused, l) =>
						this.#encodeKLVAEResNet(batch, prev, stageC, `encoder.down_blocks.${s}.resnets.${l}`),
					stageState,
				)
				if (s >= encStages.length - 1) return afterBlocks
				const pad = asymmetric ? 0 : 1
				const nextHeight = asymmetric
					? Math.floor((afterBlocks.height + 1 - 3) / 2) + 1
					: Math.floor((afterBlocks.height + 2 - 3) / 2) + 1
				const nextWidth = asymmetric
					? Math.floor((afterBlocks.width + 1 - 3) / 2) + 1
					: Math.floor((afterBlocks.width + 2 - 3) / 2) + 1
				const [dsBuf] = this.#freeBuffers([afterBlocks.lo])
				if (dsBuf === undefined) {
					throw new InferError('VAE encoder downsample requires a free scratch buffer.', {
						code: 'DEVICE',
					})
				}
				const dsPrefix = `encoder.down_blocks.${s}.downsamplers.0.conv`
				this.#encodeConv(batch, {
					weight: this.#tensor(vaeWeights, `${dsPrefix}.weight`),
					source: afterBlocks.lo,
					sourceOffset: 0,
					destination: dsBuf,
					destinationOffset: 0,
					inHeight: afterBlocks.height,
					inWidth: afterBlocks.width,
					inChannels: afterBlocks.channels,
					inChannelOffset: 0,
					fullInChannels: afterBlocks.channels,
					outHeight: nextHeight,
					outWidth: nextWidth,
					outStride: afterBlocks.channels,
					rows: afterBlocks.channels,
					rowOffset: 0,
					kernelHeight: 3,
					kernelWidth: 3,
					strideY: 2,
					strideX: 2,
					padY: pad,
					padX: pad,
					accumulate: 0,
				})
				const dsBias = this.#optionalTensor(vaeWeights, `${dsPrefix}.bias`)
				if (dsBias !== undefined) {
					this.#encodeBias(batch, dsBuf, 0, dsBias, 0, afterBlocks.channels, nextHeight * nextWidth)
				}
				return {
					lo: dsBuf,
					hi: undefined,
					channels: afterBlocks.channels,
					height: nextHeight,
					width: nextWidth,
				}
			},
			{ lo: act1, hi: undefined, channels: c0, height, width },
		)
		const mid0 = this.#encodeKLVAEResNet(batch, down, down.channels, 'encoder.mid_block.resnets.0')
		const afterMidAttn = this.#encodeVAEMidAttention(batch, mid0, 'encoder.mid_block.attentions.0')
		const mid1 = this.#encodeKLVAEResNet(
			batch,
			afterMidAttn,
			down.channels,
			'encoder.mid_block.resnets.1',
		)
		const [normBuf, convOutBuf, quantBuf] = this.#freeBuffers([mid1.lo])
		if (normBuf === undefined || convOutBuf === undefined || quantBuf === undefined) {
			throw new InferError('VAE encoder output head requires three free scratch buffers.', {
				code: 'DEVICE',
			})
		}
		const latPlane = mid1.height * mid1.width
		const momentChannels = vae.channels * 2
		this.#encodeGroupNorm(batch, {
			source: mid1.lo,
			sourceOffset: 0,
			destination: normBuf,
			destinationOffset: 0,
			gain: this.#tensor(vaeWeights, 'encoder.conv_norm_out.weight'),
			bias: this.#tensor(vaeWeights, 'encoder.conv_norm_out.bias'),
			spatial: latPlane,
			channels: mid1.channels,
			groups: vae.groups,
			paramOffset: 0,
			epsilon: vae.epsilon,
		})
		this.#encodeActivation(batch, 'silu', normBuf, 0, latPlane * mid1.channels)
		this.#encodeConv(batch, {
			weight: this.#tensor(vaeWeights, 'encoder.conv_out.weight'),
			source: normBuf,
			sourceOffset: 0,
			destination: convOutBuf,
			destinationOffset: 0,
			inHeight: mid1.height,
			inWidth: mid1.width,
			inChannels: mid1.channels,
			inChannelOffset: 0,
			fullInChannels: mid1.channels,
			outHeight: mid1.height,
			outWidth: mid1.width,
			outStride: momentChannels,
			rows: momentChannels,
			rowOffset: 0,
			kernelHeight: 3,
			kernelWidth: 3,
			strideY: 1,
			strideX: 1,
			padY: 1,
			padX: 1,
			accumulate: 0,
		})
		const convOutBias = this.#optionalTensor(vaeWeights, 'encoder.conv_out.bias')
		if (convOutBias !== undefined) {
			this.#encodeBias(batch, convOutBuf, 0, convOutBias, 0, momentChannels, latPlane)
		}
		const momentsBuf = vae.pre === true ? quantBuf : convOutBuf
		if (vae.pre === true) {
			this.#encodeConv(batch, {
				weight: this.#tensor(vaeWeights, 'quant_conv.weight'),
				source: convOutBuf,
				sourceOffset: 0,
				destination: quantBuf,
				destinationOffset: 0,
				inHeight: mid1.height,
				inWidth: mid1.width,
				inChannels: momentChannels,
				inChannelOffset: 0,
				fullInChannels: momentChannels,
				outHeight: mid1.height,
				outWidth: mid1.width,
				outStride: momentChannels,
				rows: momentChannels,
				rowOffset: 0,
				kernelHeight: 1,
				kernelWidth: 1,
				strideY: 1,
				strideX: 1,
				padY: 0,
				padX: 0,
				accumulate: 0,
			})
			const quantBias = this.#optionalTensor(vaeWeights, 'quant_conv.bias')
			if (quantBias !== undefined) {
				this.#encodeBias(batch, quantBuf, 0, quantBias, 0, momentChannels, latPlane)
			}
		}
		if (vae.shift === 0) {
			this.#encodeAdd(batch, {
				source: momentsBuf,
				sourceBase: 0,
				sourceStride: momentChannels,
				sourceCol: 0,
				destination,
				destinationBase: destinationOffset,
				destinationStride: vae.channels,
				destinationCol: 0,
				width: vae.channels,
				count: latPlane,
				sourceScale: vae.scale,
				destinationScale: 0,
			})
		} else {
			this.#encodeAdd(batch, {
				source: momentsBuf,
				sourceBase: 0,
				sourceStride: momentChannels,
				sourceCol: 0,
				destination: normBuf,
				destinationBase: 0,
				destinationStride: vae.channels,
				destinationCol: 0,
				width: vae.channels,
				count: latPlane,
				sourceScale: 1,
				destinationScale: 0,
			})
			this.#encodeStep(batch, {
				latent: normBuf,
				prediction: this.#auxBuffer,
				predictionOffset: 0,
				length: latPlane * vae.channels,
				seed: 0,
				step: 0,
				clamp: false,
				state: vae.scale,
				output: 0,
				noise: 0,
				shift: -vae.shift * vae.scale,
			})
			this.#encodeAdd(batch, {
				source: normBuf,
				sourceBase: 0,
				sourceStride: vae.channels,
				sourceCol: 0,
				destination,
				destinationBase: destinationOffset,
				destinationStride: vae.channels,
				destinationCol: 0,
				width: vae.channels,
				count: latPlane,
				sourceScale: 1,
				destinationScale: 0,
			})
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
		await this.#prepare()
		this.#check(signal)
		const { vae } = this.#architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const latWidth = width / vaeFactor
		const latHeight = height / vaeFactor
		const latElements = latWidth * latHeight * vae.channels
		const batch = this.#session.batch()
		try {
			this.#encodeVAEEncoder(batch, prepared, height, width, this.#latentBuffer, 0)
			const readback = batch.read(this.#latentBuffer, 0, latElements * 4)
			const [, bytes] = await Promise.all([batch.execute(signal), readback])
			return {
				width: latWidth,
				height: latHeight,
				channels: vae.channels,
				samples: new Float32Array(bytes),
			}
		} catch (cause) {
			if (!batch.submitted) batch.abort()
			throw wrapWGSLError(cause)
		}
	}

	async #decode(
		prior: ReadonlyArray<Promise<unknown>>,
		latent: DiffuserLatent,
		signal: AbortSignal | undefined,
	): Promise<Raster> {
		await Promise.allSettled(prior)
		this.#check(signal)
		await this.#prepare()
		this.#check(signal)
		const { vae } = this.#architecture
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const width = latent.width * vaeFactor
		const height = latent.height * vaeFactor
		const batch = this.#session.batch()
		try {
			batch.write({ buffer: this.#latentBuffer }, latent.samples)
			const decodedBuffer = this.#encodeVAE(batch, latent.height, latent.width)
			const readback = batch.read(decodedBuffer, 0, height * width * vae.out * 4)
			const [, bytes] = await Promise.all([batch.execute(signal), readback])
			return rasterizeVAEOutput(new Float32Array(bytes), width, height, vae.tiny === true)
		} catch (cause) {
			if (!batch.submitted) batch.abort()
			throw wrapWGSLError(cause)
		}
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

	async #generate(
		prior: ReadonlyArray<Promise<unknown>>,
		request: DiffuserRequest,
	): Promise<DiffuserResult> {
		await Promise.allSettled(prior)
		this.#check(request.signal)
		await this.#prepare()
		this.#check(request.signal)

		const { unet, vae, schedule: scheduleDefaults } = this.#architecture
		const width = request.width ?? this.#limit
		const height = request.height ?? this.#limit
		const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
		const latHeight = height / vaeFactor
		const latWidth = width / vaeFactor
		const latPlane = latHeight * latWidth
		const latElements = latPlane * unet.channels
		const guidance = request.guidance ?? scheduleDefaults.guidance
		const schedule = resolveDiffuserSchedule(this.#architecture, request)
		const seed = request.seed ?? globalThis.crypto.getRandomValues(new Uint32Array(1))[0] ?? 0
		const useCFG = unet.guidance === undefined && guidance > 1
		const unetInputs = unet.inputs ?? unet.channels
		const isInpaintUNet = unetInputs === 2 * unet.channels + 1
		const hasImage = request.image !== undefined
		const strength = request.strength ?? DIFFUSER_STRENGTH
		const totalSteps = schedule.steps.length
		const activeCount = !hasImage
			? totalSteps
			: strength === 0
				? 0
				: Math.max(1, Math.min(totalSteps, Math.floor(totalSteps * strength)))
		const activeSteps = schedule.steps.slice(totalSteps - activeCount)
		const useRepaint = hasImage && request.mask !== undefined && !isInpaintUNet

		const batch = this.#session.batch()
		try {
			if (request.image !== undefined) {
				const preparedImage = prepareDiffuserImage(request.image, width, height, vae.tiny === true)
				this.#encodeVAEEncoder(
					batch,
					preparedImage,
					height,
					width,
					this.#auxBuffer,
					this.#refLatentOffset,
				)
				if (request.mask !== undefined) {
					const latentMask = prepareDiffuserMask(request.mask, latWidth, latHeight)
					batch.write({ buffer: this.#auxBuffer, offset: this.#maskOffset * 4 }, latentMask)
					if (isInpaintUNet) {
						const pixelMask = prepareDiffuserMask(request.mask, width, height)
						const maskedImage = this.#maskImage(preparedImage, pixelMask)
						this.#encodeVAEEncoder(
							batch,
							maskedImage,
							height,
							width,
							this.#auxBuffer,
							this.#maskedLatentOffset,
						)
					}
				} else if (isInpaintUNet) {
					batch.write(
						{ buffer: this.#auxBuffer, offset: this.#maskOffset * 4 },
						new Float32Array(latPlane).fill(1),
					)
					batch.write(
						{ buffer: this.#auxBuffer, offset: this.#maskedLatentOffset * 4 },
						new Float32Array(latElements),
					)
				}
			} else if (isInpaintUNet) {
				batch.write(
					{ buffer: this.#auxBuffer, offset: this.#maskOffset * 4 },
					new Float32Array(latPlane).fill(1),
				)
				batch.write(
					{ buffer: this.#auxBuffer, offset: this.#maskedLatentOffset * 4 },
					new Float32Array(latElements),
				)
			}

			if (activeSteps.length > 0) {
				this.#encodeCLIP(batch, request.prompt, this.#condOffset)
				if (useCFG) {
					this.#encodeCLIP(batch, request.negative ?? '', this.#uncondOffset)
				}
			}

			const firstStep = activeSteps[0]
			if (!hasImage) {
				this.#encodeNoise(batch, this.#latentBuffer, latElements, seed, 0, schedule.scale)
			} else if (firstStep === undefined) {
				this.#encodeAdd(batch, {
					source: this.#auxBuffer,
					sourceBase: this.#refLatentOffset,
					sourceStride: unet.channels,
					sourceCol: 0,
					destination: this.#latentBuffer,
					destinationBase: 0,
					destinationStride: unet.channels,
					destinationCol: 0,
					width: unet.channels,
					count: latPlane,
					sourceScale: 1,
					destinationScale: 0,
				})
			} else {
				const [sig0, noi0] = computeDiffuserNoiseScale(
					scheduleDefaults,
					firstStep.timestep,
					firstStep.input,
				)
				this.#encodeNoise(batch, this.#latentBuffer, latElements, seed, 0, noi0)
				this.#encodeAdd(batch, {
					source: this.#auxBuffer,
					sourceBase: this.#refLatentOffset,
					sourceStride: unet.channels,
					sourceCol: 0,
					destination: this.#latentBuffer,
					destinationBase: 0,
					destinationStride: unet.channels,
					destinationCol: 0,
					width: unet.channels,
					count: latPlane,
					sourceScale: sig0,
					destinationScale: 1,
				})
			}

			for (const [stepIndex, step] of activeSteps.entries()) {
				this.#encodeTimestep(batch, step.timestep, guidance)
				if (useCFG) {
					const uncondOut = this.#encodeUNet(
						batch,
						latHeight,
						latWidth,
						step.input,
						this.#uncondOffset,
					)
					this.#encodeAdd(batch, {
						source: uncondOut,
						sourceBase: 0,
						sourceStride: unet.channels,
						sourceCol: 0,
						destination: this.#auxBuffer,
						destinationBase: this.#uncondPredOffset,
						destinationStride: unet.channels,
						destinationCol: 0,
						width: unet.channels,
						count: latPlane,
						sourceScale: 1,
						destinationScale: 0,
					})
					const condOut = this.#encodeUNet(batch, latHeight, latWidth, step.input, this.#condOffset)
					this.#encodeAdd(batch, {
						source: this.#auxBuffer,
						sourceBase: this.#uncondPredOffset,
						sourceStride: unet.channels,
						sourceCol: 0,
						destination: condOut,
						destinationBase: 0,
						destinationStride: unet.channels,
						destinationCol: 0,
						width: unet.channels,
						count: latPlane,
						sourceScale: 1 - guidance,
						destinationScale: guidance,
					})
					this.#encodeStep(batch, {
						latent: this.#latentBuffer,
						prediction: condOut,
						predictionOffset: 0,
						length: latElements,
						seed,
						step: stepIndex + 1,
						clamp: false,
						state: step.state,
						output: step.output,
						noise: step.noise,
						shift: 0,
					})
				} else {
					const predOut = this.#encodeUNet(batch, latHeight, latWidth, step.input, this.#condOffset)
					this.#encodeStep(batch, {
						latent: this.#latentBuffer,
						prediction: predOut,
						predictionOffset: 0,
						length: latElements,
						seed,
						step: stepIndex + 1,
						clamp: false,
						state: step.state,
						output: step.output,
						noise: step.noise,
						shift: 0,
					})
				}
				if (useRepaint) {
					const nextStep = activeSteps[stepIndex + 1]
					const [blendState, blendNoise] =
						nextStep === undefined
							? ([1, 0] as const)
							: computeDiffuserNoiseScale(scheduleDefaults, nextStep.timestep, nextStep.input)
					this.#encodeBlend(batch, {
						latent: this.#latentBuffer,
						reference: this.#auxBuffer,
						referenceOffset: this.#refLatentOffset,
						mask: this.#auxBuffer,
						maskOffset: this.#maskOffset,
						spatial: latPlane,
						channels: unet.channels,
						seed: nextStep === undefined ? 0 : seed,
						step: nextStep === undefined ? 0 : stepIndex + 1,
						state: blendState,
						noise: blendNoise,
					})
				}
				batch.flush()
				await yieldTurn()
				this.#check(request.signal)
				request.progress?.({
					step: stepIndex + 1,
					steps: activeSteps.length,
					timestep: step.timestep,
				})
				this.#check(request.signal)
			}

			const decodedBuffer = this.#encodeVAE(batch, latHeight, latWidth)
			const readback = batch.read(decodedBuffer, 0, height * width * vae.out * 4)
			const [, bytes] = await Promise.all([batch.execute(request.signal), readback])
			const decoded = new Float32Array(bytes)
			return {
				raster: rasterizeVAEOutput(decoded, width, height, vae.tiny === true),
				seed,
				steps: activeSteps.length,
			}
		} catch (cause) {
			if (!batch.submitted) batch.abort()
			throw wrapWGSLError(cause)
		}
	}
}
