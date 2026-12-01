import type {
	AdapterInterface,
	DeltaBlock,
	DeltaCache,
	DeltaLayout,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	MixerInterface,
	MixerOptions,
	RotaryPosition,
	RoundLayout,
	WeightLayout,
} from '../types.js'
import { LearnError } from '../errors.js'
import {
	applyLayerAdapters,
	buildRunCommands,
	computeChannels,
	computeDecay,
	computeDeltaProjection,
	computeMemoryLayout,
	computeMixers,
	computeRoundLayout,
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
 * does. `clear` zeroes the block's window and matrices. A `mix` asked to keep its rows copies the
 * fused projection rows, before the convolution reads them, into the block's rows of the
 * `RoundLayout` region, and `replay` writes the first of them back and reruns the convolution, the
 * per-token steps, and the delta rule over them alone. Construction refuses an architecture with no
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
	readonly #round: RoundLayout
	readonly #ranks: ReadonlyMap<number, number>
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
		this.#round = computeRoundLayout(context.architecture, weights.length)
		this.#ranks = new Map(
			computeMixers(context.architecture)
				.flatMap((mixer, layer) => (mixer === 'delta' ? [layer] : []))
				.map((layer, rank) => [layer, rank]),
		)
		this.#view = new Float32Array(context.memory.buffer)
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
	): void {
		const [block] = this.#read(layer)
		const { architecture, strict } = this.#context
		const { dimension, epsilon } = architecture
		const channels = computeChannels(this.#delta)
		const { values, head } = this.#delta
		const stride = computeDeltaProjection(this.#delta)
		const { activations, projected, normed, product } = this.#layout
		const inner = values * head
		const view = this.#view
		if (keep) this.#check(count)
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
			const rows = activations + projected
			view.copyWithin(this.#kept(layer), rows, rows + count * stride)
		}
		this.#advance(layer, block, count)
		const { gated } = this.#layout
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
		const [block] = this.#read(layer)
		this.#check(count)
		if (count === 0) return
		const rows = this.#layout.activations + this.#layout.projected
		const kept = this.#kept(layer)
		this.#view.copyWithin(rows, kept, kept + count * computeDeltaProjection(this.#delta))
		this.#advance(layer, block, count)
	}

	// Runs the convolution over `count` fused projection rows, then scales each query and key head to
	// unit length, replaces each beta by its sigmoid and each alpha by its decay, and runs the delta rule.
	#advance(layer: number, block: DeltaLayout, count: number): void {
		const { strict, architecture } = this.#context
		const { epsilon } = architecture
		const { keys, values, head } = this.#delta
		const channels = computeChannels(this.#delta)
		const stride = computeDeltaProjection(this.#delta)
		const inner = values * head
		const start = this.#layout.activations + this.#layout.projected
		const view = this.#view
		this.#executor.convolve({ layer, weight: block.taps, count })
		const biases = block.bias / 4
		const factors = block.decay / 4
		for (let token = 0; token < count; token += 1) {
			const row = start + token * stride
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
			throw new LearnError(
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
			throw new LearnError(`Block ${layer} is no delta block of the weights.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return [block, cache]
	}
}
