import type {
	DeltaBlock,
	DeltaCache,
	DeltaLayout,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	MixerInterface,
	MixerOptions,
	WeightLayout,
} from '../types.js'
import { LearnError } from '../errors.js'
import {
	buildRunCommands,
	computeChannels,
	computeDecay,
	computeDeltaProjection,
	computeMemoryLayout,
	computeSigmoid,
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
 * thread, each query and key head scaled to unit length, each beta replaced by its sigmoid, and each
 * alpha by its value head's decay factor, `computeDecay`; the executor's delta rule over the value
 * heads; on the calling thread, each output head's RMS normalization with the block's one gated gain,
 * beside the token's gate; the executor's SwiGLU gate, which multiplies each normalized output by the
 * SiLU of its gate; and the output projection into the normed rows. The calling thread's steps run in
 * double precision, storing each element in single precision, and exponentiate as the context's mode
 * does. `clear` zeroes the block's window and matrices. Construction refuses an architecture with no
 * delta blocks with the `ARGUMENT` code.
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
	readonly #view: Float32Array

	/**
	 * Creates the delta mixer of a hybrid backbone.
	 *
	 * @param options - The context the executor started on, the started executor, and where the base's
	 * weights sit in the context's memory
	 */
	constructor(options: MixerOptions) {
		const { context, executor, weights } = options
		const { delta } = context.architecture
		if (delta === undefined) {
			throw new LearnError('The architecture has no delta blocks for a delta mixer to run.', {
				code: 'ARGUMENT',
			})
		}
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#delta = delta
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#view = new Float32Array(context.memory.buffer)
	}

	/**
	 * Mixes `count` tokens through one delta block after the tokens its window and matrices hold,
	 * writing the output projection into the normed rows.
	 *
	 * @param layer - The block, a delta block
	 * @param count - The number of tokens
	 * @param _past - The number of tokens the block has read, which its window and matrices carry
	 */
	mix(layer: number, count: number, _past: number): void {
		const [block] = this.#read(layer)
		const { architecture, strict } = this.#context
		const { dimension, epsilon } = architecture
		const delta = this.#delta
		const channels = computeChannels(delta)
		const stride = computeDeltaProjection(delta)
		const { keys, values, head } = delta
		const inner = values * head
		const { activations, projected, normed, gated, product } = this.#layout
		const view = this.#view
		writeNormedRows(
			view,
			block.delta / 4,
			activations + this.#layout.residual,
			activations + normed,
			count,
			dimension,
			epsilon,
		)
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
		this.#executor.convolve({ layer, weight: block.taps, count })
		const biases = block.bias / 4
		const factors = block.decay / 4
		for (let token = 0; token < count; token += 1) {
			const row = activations + projected + token * stride
			writeUnitRows(view, row, 2 * keys, head, epsilon)
			const betas = row + channels + inner
			const alphas = betas + values
			for (let index = 0; index < values; index += 1) {
				view[betas + index] = computeSigmoid(view[betas + index] ?? 0, strict)
				view[alphas + index] = computeDecay(
					view[alphas + index] ?? 0,
					view[biases + index] ?? 0,
					view[factors + index] ?? 0,
					strict,
				)
			}
		}
		this.#executor.recur({ layer, count })
		for (let token = 0; token < count; token += 1) {
			const row = activations + gated + 2 * token * inner
			writeNormedRows(view, block.norm / 4, row + inner, row + inner, values, head, epsilon)
			const gate = activations + projected + token * stride + channels
			view.copyWithin(row, gate, gate + inner)
		}
		this.#executor.gate({ input: gated, output: product, width: inner, count })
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

	/**
	 * Zeroes one delta block's window and matrices.
	 *
	 * @param layer - The block, a delta block
	 */
	clear(layer: number): void {
		const [, cache] = this.#read(layer)
		const { values, head } = this.#delta
		this.#view.fill(0, cache.window, cache.matrix + values * head * head)
	}

	// Reads one block's weights and cache, refusing a block that runs another mixer.
	#read(layer: number): readonly [DeltaLayout, DeltaCache] {
		const block = this.#weights.blocks[layer]
		const cache = this.#layout.blocks[layer]
		if (block?.mixer !== 'delta' || cache?.mixer !== 'delta') {
			throw new LearnError(`Block ${layer} is no delta block of the weights.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return [block, cache]
	}
}
