import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	AdapterTarget,
	DeltaBlock,
	DeltaCache,
	DeltaLayout,
	DeltaWYScratch,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	MixerInterface,
	MixerOptions,
	RotaryPosition,
	RoundLayout,
	SectionInterface,
	WeightLayout,
} from '../types.js'
import { isObject, optionFaultToError, requiredOption, resolveOptions } from '@orkestrel/contract'
import { CONVOLUTION_TAPS, DELTA_WY_CHUNK } from '../constants.js'
import { InferError } from '../errors.js'
import {
	applyLayerAdapters,
	applySectionMatrix,
	buildRunCommands,
	computeChannels,
	computeContextRound,
	computeDecay,
	computeDeltaLogDecay,
	computeDeltaProjection,
	computeMemoryLayout,
	computeMixers,
	computeRowScale,
	computeSigmoid,
	createDeltaWYScratch,
	exponentiate,
	forwardDeltaWY,
	writeNormedRows,
	writeUnitRows,
} from '../helpers.js'

/**
 * Mixes a hybrid decoder's tokens through its gated delta blocks: a causal convolution and the gated
 * delta rule over each block's window and matrices.
 *
 * @remarks
 * `mix` runs the delta normalization and the fused projection of each token's channels, gate, betas,
 * and alphas; the executor's convolution of the channels over the block's window; on the calling
 * thread, each query and key head scaled to unit length, each beta replaced by its sigmoid, and when
 * `!context.strict`, `count > 1`, and `!executor.shared` (or no compiled module), chunks of up to `DELTA_WY_CHUNK` tokens evaluated through
 * `forwardDeltaWY` in log-difference decay coordinates instead of per-token `computeDecay` and
 * `executor.recur`; otherwise (including shared compiled worker executors) each alpha is replaced by its value head's decay factor,
 * `computeDecay`, followed by the executor's delta rule over the value heads; on the calling thread, each output head's RMS normalization with the block's one gated gain,
 * beside the token's gate; the executor's SwiGLU gate, which multiplies each normalized output by the
 * SiLU of its gate; and the output projection into the normed rows. The calling thread's steps run in
 * double precision, storing each element in single precision, and exponentiate as the context's mode
 * does. `clear` zeroes the block's window and matrices. A `mix` asked to keep its rows copies the
 * fused projection rows, before the convolution reads them, into the block's rows of the
 * `RoundLayout` region, and `replay` writes the first of them back and reruns the convolution, the
 * per-token steps, and the delta rule over them alone. Construction refuses an architecture with no
 * delta blocks with the `ARGUMENT` code. The mixer opens no command recording: it calls the
 * executor's `execute` before each step the calling thread runs over the kernel memory, so a
 * recording the forward opened runs first, and it copies every token's gate row in one `copy` where
 * the executor holds one.
 *
 * @example
 * ```ts
 * const mixer = new DeltaMixer({ context, executor, weights })
 * mixer.clear(0)
 * mixer.mix(0, tokens.length, 0)
 * ```
 */
export class DeltaMixer implements MixerInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #weights: WeightLayout
	readonly #delta: DeltaBlock
	readonly #layout: MemoryLayout
	readonly #round: RoundLayout
	readonly #ranks: ReadonlyMap<number, number>
	readonly #view: Float32Array
	readonly #wyScratch: DeltaWYScratch
	#logDecayScratch: Float32Array = new Float32Array(0)
	#patch: SectionInterface | undefined

	/**
	 * Creates the delta mixer of a hybrid backbone.
	 *
	 * @param options - The context the executor started on, the started executor, and where the base's
	 * weights sit in the context's memory
	 */
	constructor(options: MixerOptions) {
		const { context, executor, weights } = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is ExecutorContext =>
						isObject(value) &&
						'memory' in value &&
						'strict' in value &&
						'architecture' in value &&
						'limit' in value,
				),
				executor: requiredOption(
					(value): value is ExecutorInterface =>
						isObject(value) &&
						'shared' in value &&
						'start' in value &&
						'multiply' in value &&
						'destroy' in value,
				),
				weights: requiredOption(
					(value): value is WeightLayout =>
						isObject(value) &&
						'embedding' in value &&
						'blocks' in value &&
						'norm' in value &&
						'length' in value,
				),
			} satisfies OptionFieldsFor<MixerOptions>,
			{
				door: 'DeltaMixer',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'DeltaMixer')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.context.architecture.delta === undefined) {
						throw new InferError('The architecture has no delta blocks for a delta mixer to run.', {
							code: 'ARGUMENT',
						})
					}
				},
			},
		)
		const delta = context.architecture.delta
		if (delta === undefined) {
			throw new InferError('The architecture has no delta blocks for a delta mixer to run.', {
				code: 'ARGUMENT',
			})
		}
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#delta = delta
		this.#layout = computeMemoryLayout(context.architecture, context.limit, context.offset)
		this.#round = computeContextRound(context, weights.length)
		this.#ranks = new Map(
			computeMixers(context.architecture)
				.flatMap((mixer, layer) => (mixer === 'delta' ? [layer] : []))
				.map((layer, rank) => [layer, rank]),
		)
		this.#view = new Float32Array(context.memory.buffer)
		this.#wyScratch = createDeltaWYScratch(delta.head, DELTA_WY_CHUNK, delta.keys)
	}

	/**
	 * Mixes `count` tokens through one delta block after the tokens its window and matrices hold,
	 * writing the output projection into the normed rows.
	 *
	 * @param layer - The block, a delta block
	 * @param count - The number of tokens
	 * @param _past - The number of tokens the block has read, which its window and matrices carry
	 * @param _positions - Unread: a delta block takes no position
	 * @param keep - If `true`, keeps the block's projection rows for `replay`; if `false`, keeps
	 * nothing. Default: `false`
	 * @param adapter - Optional active LoRA adapter applied to projection and output slices
	 */
	mix(
		layer: number,
		count: number,
		_past: number,
		_positions?: readonly RotaryPosition[],
		keep = false,
		adapter?: AdapterInterface,
		patch?: SectionInterface,
	): void {
		const [block, cache] = this.#read(layer)
		this.#patch = patch
		const { architecture, strict } = this.#context
		const { dimension, epsilon } = architecture
		const channels = computeChannels(this.#delta)
		const { values, head } = this.#delta
		const stride = computeDeltaProjection(this.#delta)
		const { activations, projected, normed, product } = this.#layout
		const inner = values * head
		const view = this.#view
		if (keep) this.#check(count)
		const normPatch = patch?.entry('attn_norm', layer)
		if (normPatch !== undefined) {
			this.#executor.execute?.()
			this.#normalizeOverride(
				normPatch.values,
				activations + this.#layout.residual,
				activations + normed,
				count,
				dimension,
				epsilon,
			)
		} else if (this.#executor.normalize !== undefined) {
			this.#executor.normalize({
				gain: block.delta,
				source: activations + this.#layout.residual,
				target: activations + normed,
				rows: count,
				width: dimension,
				epsilon,
			})
		} else {
			this.#executor.execute?.()
			writeNormedRows(
				view,
				block.delta / 4,
				activations + this.#layout.residual,
				activations + normed,
				count,
				dimension,
				epsilon,
			)
		}
		const qkvPatch = patch?.entry('attn_qkv', layer)
		const gatePatch = patch?.entry('attn_gate', layer)
		const betaPatch = patch?.entry('ssm_beta', layer)
		const alphaPatch = patch?.entry('ssm_alpha', layer)
		if (
			qkvPatch === undefined ||
			gatePatch === undefined ||
			betaPatch === undefined ||
			alphaPatch === undefined
		) {
			for (const command of buildRunCommands(
				block.projection,
				dimension,
				normed,
				projected,
				stride,
				count,
			)) {
				this.#executor.multiply(command)
			}
		}
		if (
			qkvPatch !== undefined ||
			gatePatch !== undefined ||
			betaPatch !== undefined ||
			alphaPatch !== undefined
		) {
			this.#executor.execute?.()
		}
		if (qkvPatch !== undefined) {
			applySectionMatrix(
				view,
				qkvPatch.values,
				0,
				qkvPatch.rows,
				dimension,
				activations + normed,
				activations + projected,
				stride,
				count,
				strict,
			)
		}
		if (gatePatch !== undefined) {
			applySectionMatrix(
				view,
				gatePatch.values,
				0,
				gatePatch.rows,
				dimension,
				activations + normed,
				activations + projected + channels,
				stride,
				count,
				strict,
			)
		}
		if (betaPatch !== undefined) {
			applySectionMatrix(
				view,
				betaPatch.values,
				0,
				betaPatch.rows,
				dimension,
				activations + normed,
				activations + projected + channels + inner,
				stride,
				count,
				strict,
			)
		}
		if (alphaPatch !== undefined) {
			applySectionMatrix(
				view,
				alphaPatch.values,
				0,
				alphaPatch.rows,
				dimension,
				activations + normed,
				activations + projected + channels + inner + values,
				stride,
				count,
				strict,
			)
		}
		if (this.#adapts(adapter, layer, ['attn_qkv', 'attn_gate', 'ssm_beta', 'ssm_alpha'])) {
			this.#executor.execute?.()
		}
		applyLayerAdapters(
			view,
			adapter,
			layer,
			[
				['attn_qkv', activations + normed, activations + projected, stride],
				['attn_gate', activations + normed, activations + projected + channels, stride],
				['ssm_beta', activations + normed, activations + projected + channels + inner, stride],
				[
					'ssm_alpha',
					activations + normed,
					activations + projected + channels + inner + values,
					stride,
				],
			],
			count,
			strict,
		)
		if (keep) {
			this.#executor.execute?.()
			const rows = activations + projected
			view.copyWithin(this.#kept(layer), rows, rows + count * stride)
		}
		this.#advance(layer, block, cache, count, patch)
		const { gated } = this.#layout
		const ssmNormPatch = patch?.entry('ssm_norm', layer)
		if (ssmNormPatch !== undefined || this.#executor.normalize === undefined) {
			this.#executor.execute?.()
		}
		for (let token = 0; token < count; token += 1) {
			const row = activations + gated + 2 * token * inner
			if (ssmNormPatch !== undefined) {
				this.#normalizeOverride(
					ssmNormPatch.values,
					row + inner,
					row + inner,
					values,
					head,
					epsilon,
				)
			} else if (this.#executor.normalize !== undefined) {
				this.#executor.normalize({
					gain: block.norm,
					source: row + inner,
					target: row + inner,
					rows: values,
					width: head,
					epsilon,
				})
			} else {
				writeNormedRows(view, block.norm / 4, row + inner, row + inner, values, head, epsilon)
			}
		}
		if (this.#executor.copy === undefined) {
			this.#executor.execute?.()
			for (let token = 0; token < count; token += 1) {
				const gate = activations + projected + token * stride + channels
				view.copyWithin(activations + gated + 2 * token * inner, gate, gate + inner)
			}
		} else if (count > 0) {
			this.#executor.copy({
				source: activations + projected + channels,
				target: activations + gated,
				width: inner,
				count,
				stride,
				pitch: 2 * inner,
			})
		}
		this.#executor.gate({ input: gated, output: product, width: inner, count })
		const outPatch = patch?.entry('ssm_out', layer)
		if (outPatch !== undefined) {
			this.#executor.execute?.()
			applySectionMatrix(
				view,
				outPatch.values,
				0,
				outPatch.rows,
				inner,
				activations + product,
				activations + normed,
				dimension,
				count,
				strict,
			)
		} else {
			for (const command of buildRunCommands(
				[block.output],
				inner,
				product,
				normed,
				dimension,
				count,
			)) {
				this.#executor.multiply(command)
			}
		}
		if (this.#adapts(adapter, layer, ['ssm_out'])) this.#executor.execute?.()
		applyLayerAdapters(
			view,
			adapter,
			layer,
			[['ssm_out', activations + product, activations + normed, dimension]],
			count,
			strict,
		)
	}

	/**
	 * Zeroes one delta block's window and matrices.
	 *
	 * @param layer - The block, a delta block
	 */
	clear(layer: number): void {
		const [, cache] = this.#read(layer)
		const { values, head } = this.#delta
		this.#executor.execute?.()
		this.#view.fill(0, cache.window, cache.matrix + values * head * head)
	}

	/**
	 * Writes the first `count` projection rows the block's last kept `mix` holds back into the fused
	 * projection rows, then reruns its convolution, the per-token steps, and its delta rule over them.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when `count` is no integer from 0 to the round's `rows`, or the
	 * memory ends before the `RoundLayout` region does.
	 *
	 * @param layer - The block, a delta block
	 * @param count - The number of kept rows to rerun
	 *
	 * @example
	 * ```ts
	 * mixer.mix(0, 3, past, undefined, true)
	 * restoreDeltaState(memory, architecture, layout, state)
	 * mixer.replay(0, 2) // block 0 holds what a mix of the first 2 rows alone leaves
	 * ```
	 */
	replay(layer: number, count: number): void {
		const [block, cache] = this.#read(layer)
		this.#check(count)
		if (count === 0) return
		const rows = this.#layout.activations + this.#layout.projected
		const kept = this.#kept(layer)
		this.#executor.execute?.()
		this.#view.copyWithin(rows, kept, kept + count * computeDeltaProjection(this.#delta))
		this.#advance(layer, block, cache, count, this.#patch)
	}

	// Runs the convolution over `count` fused projection rows, then scales each query and key head to
	// unit length, replaces each beta by its sigmoid and each alpha by its decay, and runs the delta rule.
	#advance(
		layer: number,
		block: DeltaLayout,
		cache: DeltaCache,
		count: number,
		patch?: SectionInterface,
	): void {
		const { strict, architecture } = this.#context
		const { epsilon } = architecture
		const { keys, values, head } = this.#delta
		const channels = computeChannels(this.#delta)
		const stride = computeDeltaProjection(this.#delta)
		const inner = values * head
		const start = this.#layout.activations + this.#layout.projected
		const view = this.#view
		const convPatch = patch?.entry('ssm_conv1d', layer)
		if (convPatch !== undefined) {
			this.#executor.execute?.()
			this.#convolveOverride(convPatch.values, cache.window, start, count, channels, stride, strict)
		} else {
			this.#executor.convolve({ layer, weight: block.taps, count })
		}
		if (this.#executor.unit !== undefined) {
			this.#executor.unit({
				base: start,
				stride,
				rows: 2 * keys,
				width: head,
				epsilon,
				count,
			})
		} else {
			this.#executor.execute?.()
			for (let token = 0; token < count; token += 1) {
				writeUnitRows(view, start + token * stride, 2 * keys, head, epsilon)
			}
		}
		const biasPatch = patch?.entry('ssm_dt', layer)
		const factorPatch = patch?.entry('ssm_a', layer)
		if (!strict && count > 1 && !(this.#executor.shared && this.#context.module !== undefined)) {
			this.#executor.execute?.()
			const biases = block.bias / 4
			const factors = block.decay / 4
			const decayLength = count * values
			if (this.#logDecayScratch.length < decayLength) {
				this.#logDecayScratch = new Float32Array(decayLength)
			}
			const logDecay = this.#logDecayScratch.subarray(0, decayLength)
			for (let token = 0; token < count; token += 1) {
				const row = start + token * stride
				const betas = row + channels + inner
				const alphas = betas + values
				for (let index = 0; index < values; index += 1) {
					view[betas + index] = computeSigmoid(view[betas + index] ?? 0, false)
					const bias =
						biasPatch === undefined ? (view[biases + index] ?? 0) : (biasPatch.values[index] ?? 0)
					const factor =
						factorPatch === undefined
							? (view[factors + index] ?? 0)
							: (factorPatch.values[index] ?? 0)
					logDecay[token * values + index] = computeDeltaLogDecay(
						view[alphas + index] ?? 0,
						bias,
						factor,
						false,
					)
				}
			}
			const scratch = this.#wyScratch
			const scale = Math.fround(1 / Math.sqrt(head))
			const outBase = this.#layout.activations + this.#layout.gated + inner
			for (let chunkStart = 0; chunkStart < count; chunkStart += DELTA_WY_CHUNK) {
				const chunkLength = Math.min(DELTA_WY_CHUNK, count - chunkStart)
				const queryOffset = start + chunkStart * stride
				forwardDeltaWY(
					view,
					view,
					view,
					view,
					logDecay,
					view,
					view,
					chunkLength,
					keys,
					values,
					head,
					scale,
					scratch,
					queryOffset,
					stride,
					queryOffset + keys * head,
					stride,
					queryOffset + 2 * keys * head,
					stride,
					queryOffset + channels + inner,
					stride,
					chunkStart * values,
					values,
					cache.matrix,
					outBase + 2 * chunkStart * inner,
					2 * inner,
				)
			}
			return
		}
		if (
			biasPatch === undefined &&
			factorPatch === undefined &&
			this.#executor.decay !== undefined
		) {
			this.#executor.decay({
				base: start + channels + inner,
				stride,
				bias: block.bias,
				factor: block.decay,
				values,
				count,
			})
		} else {
			this.#executor.execute?.()
			const biases = block.bias / 4
			const factors = block.decay / 4
			for (let token = 0; token < count; token += 1) {
				const row = start + token * stride
				const betas = row + channels + inner
				const alphas = betas + values
				for (let index = 0; index < values; index += 1) {
					view[betas + index] = computeSigmoid(view[betas + index] ?? 0, strict)
					const bias =
						biasPatch === undefined ? (view[biases + index] ?? 0) : (biasPatch.values[index] ?? 0)
					const factor =
						factorPatch === undefined
							? (view[factors + index] ?? 0)
							: (factorPatch.values[index] ?? 0)
					view[alphas + index] = computeDecay(view[alphas + index] ?? 0, bias, factor, strict)
				}
			}
		}
		this.#executor.recur({ layer, count })
	}

	// Reports whether an active adapter holds a pair for the block at one of the targets, so its slices
	// run on the calling thread.
	#adapts(
		adapter: AdapterInterface | undefined,
		layer: number,
		targets: readonly AdapterTarget[],
	): boolean {
		return (
			adapter !== undefined &&
			adapter.scale !== 0 &&
			adapter.pairs.some((pair) => pair.layer === layer && targets.includes(pair.target))
		)
	}

	// RMS-normalizes `rows` contiguous slices of `width` elements using an out-of-band `Float32Array` gain override.
	#normalizeOverride(
		gain: Float32Array,
		source: number,
		target: number,
		rows: number,
		width: number,
		epsilon: number,
	): void {
		const view = this.#view
		for (let row = 0; row < rows; row += 1) {
			const src = source + row * width
			const dst = target + row * width
			const scale = computeRowScale(view, src, width, epsilon)
			for (let lane = 0; lane < width; lane += 1) {
				view[dst + lane] = (gain[lane] ?? 0) * (view[src + lane] ?? 0) * scale
			}
		}
	}

	// Runs causal 4-tap depthwise convolution with an out-of-band `Float32Array` taps override.
	#convolveOverride(
		taps: Float32Array,
		window: number,
		source: number,
		count: number,
		channels: number,
		stride: number,
		strict: boolean,
	): void {
		const view = this.#view
		for (let channel = 0; channel < channels; channel += 1) {
			const base = channel * CONVOLUTION_TAPS
			const oldest = taps[base] ?? 0
			const older = taps[base + 1] ?? 0
			const old = taps[base + 2] ?? 0
			const own = taps[base + 3] ?? 0
			let first = view[window + channel] ?? 0
			let second = view[window + channels + channel] ?? 0
			let third = view[window + 2 * channels + channel] ?? 0
			for (let token = 0; token < count; token += 1) {
				const at = source + token * stride + channel
				const input = view[at] ?? 0
				const sum = oldest * first + older * second + old * third + own * input
				view[at] = sum / (1 + (strict ? exponentiate(-sum) : Math.exp(-sum)))
				first = second
				second = third
				third = input
			}
			view[window + channel] = first
			view[window + channels + channel] = second
			view[window + 2 * channels + channel] = third
		}
	}

	// Gives the element offset of a delta block's kept projection rows in the round region.
	#kept(layer: number): number {
		const rank = this.#ranks.get(layer) ?? 0
		const { projections, rows } = this.#round
		return projections / 4 + rank * rows * computeDeltaProjection(this.#delta)
	}

	// Refuses a kept row count past the round's rows, or a memory that ends before the round region.
	#check(count: number): void {
		const { rows, length } = this.#round
		const bytes = this.#context.memory.buffer.byteLength
		if (!Number.isInteger(count) || count < 0 || count > rows || bytes < length) {
			throw new InferError(
				`A delta block keeps 0 to ${rows} rows in a round region ending at byte ${length}; it was asked for ${count} in a memory of ${bytes} bytes.`,
				{ code: 'ARGUMENT', context: { count, rows, bytes, length } },
			)
		}
	}

	// Reads one block's weights and cache, refusing a block that runs another mixer.
	#read(layer: number): readonly [DeltaLayout, DeltaCache] {
		const block = this.#weights.blocks[layer]
		const cache = this.#layout.blocks[layer]
		if (block?.mixer !== 'delta' || cache?.mixer !== 'delta') {
			throw new InferError(`Block ${layer} is no delta block of the weights.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return [block, cache]
	}
}
