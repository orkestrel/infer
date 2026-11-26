import type {
	AttentionCache,
	AttentionLayout,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	MixerInterface,
	MixerOptions,
	WeightLayout,
} from '../types.js'
import { ARCHITECTURE_FAMILIES } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	buildRunCommands,
	computeMemoryLayout,
	computeProjection,
	computeRotaryTable,
	computeSigmoid,
	writeNormedRows,
} from '../helpers.js'

/**
 * Mixes a decoder's tokens through its attention blocks: causal attention over each block's cache of
 * keys and values.
 *
 * @remarks
 * `mix` runs, for each token, the attention normalization, the fused projection, and, on the calling
 * thread, the steps its family's `ARCHITECTURE_FAMILIES` entry names: where `gated` is `true`, each
 * query head's gate, stored as its sigmoid in the `gates` rows, and the query heads moved together over
 * the gates; where `normed` is `true`, each query and key head's RMS normalization with its block's
 * gain; and the rotation of each query and key head's first `rotary` elements at the token's position,
 * pairing adjacent elements where `interleaved` is `true` and elements half the rotary width apart
 * otherwise. It caches the keys and values at the position, runs the executor's attention pass, scales
 * each output by its gate where `gated` is `true`, and writes the output projection into the normed
 * rows. The calling thread's steps run in double precision, storing each element in single precision,
 * and the sigmoid exponentiates as the context's mode does. A forward reads only cache rows it has
 * written, so `clear` has nothing to reset. Construction refuses an architecture with no attention
 * block with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const mixer = new AttentionMixer({ context, executor, weights })
 * mixer.clear(29)
 * mixer.mix(29, tokens.length, 0)
 * ```
 */
export class AttentionMixer implements MixerInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #weights: WeightLayout
	readonly #layout: MemoryLayout
	readonly #rotary: Float64Array
	readonly #view: Float32Array

	/**
	 * Creates the attention mixer of a backbone.
	 *
	 * @param options - The context the executor started on, the started executor, and where the base's
	 * weights sit in the context's memory
	 */
	constructor(options: MixerOptions) {
		const { context, executor, weights } = options
		if (!weights.blocks.some((block) => block.mixer === 'attention')) {
			throw new LearnError('The weights place no attention block for an attention mixer to run.', {
				code: 'ARGUMENT',
			})
		}
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#rotary = computeRotaryTable(context.architecture, context.limit)
		this.#view = new Float32Array(context.memory.buffer)
	}

	/**
	 * Mixes `count` tokens at positions `past` onward through one attention block, writing the output
	 * projection into the normed rows.
	 *
	 * @param layer - The block, an attention block
	 * @param count - The number of tokens
	 * @param past - The number of tokens the block's cache already holds
	 */
	mix(layer: number, count: number, past: number): void {
		const [block, cache] = this.#read(layer)
		const { architecture, strict } = this.#context
		const { family, dimension, queries, groups, head, epsilon } = architecture
		const { gated, normed } = ARCHITECTURE_FAMILIES[family]
		const projection = computeProjection(architecture)
		const width = queries * head
		const span = groups * head
		const keyed = (gated ? 2 : 1) * width
		const { activations, projected, attended, residual, gates } = this.#layout
		const view = this.#view
		writeNormedRows(
			view,
			block.attention / 4,
			activations + residual,
			activations + this.#layout.normed,
			count,
			dimension,
			epsilon,
		)
		for (const command of buildRunCommands(
			block.projection,
			dimension,
			this.#layout.normed,
			projected,
			projection,
			count,
		)) {
			this.#executor.multiply(command)
		}
		for (let token = 0; token < count; token += 1) {
			const position = past + token
			const row = activations + projected + token * projection
			if (gated) this.#gate(row, activations + gates + token * width, strict)
			if (normed) {
				writeNormedRows(view, (block.query ?? 0) / 4, row, row, queries, head, epsilon)
				writeNormedRows(view, (block.key ?? 0) / 4, row + keyed, row + keyed, groups, head, epsilon)
			}
			this.#rotate(row, queries, position)
			this.#rotate(row + keyed, groups, position)
			view.copyWithin(cache.keys + position * span, row + keyed, row + keyed + span)
			view.copyWithin(cache.values + position * span, row + keyed + span, row + keyed + 2 * span)
		}
		this.#executor.attend({ layer, count, past })
		if (gated) {
			const output = activations + attended
			const scales = activations + gates
			for (let index = 0; index < count * width; index += 1) {
				view[output + index] = (view[output + index] ?? 0) * (view[scales + index] ?? 0)
			}
		}
		for (const command of buildRunCommands(
			[block.output],
			width,
			attended,
			this.#layout.normed,
			dimension,
			count,
		)) {
			this.#executor.multiply(command)
		}
	}

	/**
	 * Resets nothing: a forward from position 0 writes every key and value row it reads.
	 *
	 * @param layer - The block, an attention block
	 */
	clear(layer: number): void {
		this.#read(layer)
	}

	// Reads one block's weights and cache, refusing a block that runs another mixer.
	#read(layer: number): readonly [AttentionLayout, AttentionCache] {
		const block = this.#weights.blocks[layer]
		const cache = this.#layout.blocks[layer]
		if (block?.mixer !== 'attention' || cache?.mixer !== 'attention') {
			throw new LearnError(`Block ${layer} is no attention block of the weights.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return [block, cache]
	}

	// Stores each query head's gate as its sigmoid, then moves each query head over the gate before it.
	#gate(row: number, target: number, strict: boolean): void {
		const { queries, head } = this.#context.architecture
		const view = this.#view
		for (let index = 0; index < queries * head; index += 1) {
			const lane = index % head
			const gate = view[row + (index - lane) * 2 + head + lane] ?? 0
			view[target + index] = computeSigmoid(gate, strict)
		}
		for (let index = 1; index < queries; index += 1) {
			view.copyWithin(row + index * head, row + 2 * index * head, row + 2 * index * head + head)
		}
	}

	// Rotates the first `rotary` elements of `heads` heads of one row in place by a position's angles.
	#rotate(offset: number, heads: number, position: number): void {
		const { family, head, rotary } = this.#context.architecture
		const { interleaved } = ARCHITECTURE_FAMILIES[family]
		const half = rotary / 2
		const view = this.#view
		const table = this.#rotary
		for (let index = 0; index < heads * half; index += 1) {
			const pair = index % half
			const angle = 2 * (position * half + pair)
			const cosine = table[angle] ?? 0
			const sine = table[angle + 1] ?? 0
			const start = offset + Math.floor(index / half) * head + (interleaved ? 2 * pair : pair)
			const partner = interleaved ? start + 1 : start + half
			const first = view[start] ?? 0
			const second = view[partner] ?? 0
			view[start] = first * cosine - second * sine
			view[partner] = second * cosine + first * sine
		}
	}
}
