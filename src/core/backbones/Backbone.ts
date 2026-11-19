import type {
	Architecture,
	BackboneInterface,
	BlockLayout,
	Digest,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	TokenizerInterface,
} from '../types.js'
import { LearnError } from '../errors.js'
import {
	checkForward,
	checkSignal,
	computeHead,
	computeMemoryLayout,
	computeProjection,
	computeRotaryTable,
	exponentiate,
	yieldTurn,
} from '../helpers.js'

/**
 * Embeds token states with a Llama base whose weights an executor's memory holds, frozen.
 *
 * @remarks
 * `createBackbone` loads the base and starts the executor, then constructs this class over the
 * executor's context, so the class is reached through that factory. Each `embed` runs a cold
 * forward over the state's tokens at positions 0 onward: per block, the attention normalization,
 * the fused projection, the rotation of each query and key head's adjacent pairs, the cached keys
 * and values, the attention pass, the output projection, the residual sum, the feed-forward
 * normalization, the fused gate and up projection, the SiLU gate, the down projection, and the
 * residual sum. It stops after `depth` blocks, applies the final normalization to each token, and
 * averages the tokens. The executor runs the projections and the attention pass; the calling thread
 * runs the rest in double precision, storing each element in single precision. The strict mode
 * computes the SiLU gate through `exponentiate`, and the fast mode through `Math.exp`; both read the
 * rotary table `computeRotaryTable` builds with the host's `Math.cos` and `Math.sin`.
 *
 * Calls run one at a time, in the order they arrive, because they share the memory's activation
 * rows. Each forward checks its signal and `destroy` when its turn comes, and yields to the host
 * between blocks and checks them again, so an abort rejects with the `ABORT` code and a `destroy`
 * with the `DESTROYED` code at the next block. `destroy` waits for the forwards in flight, then
 * destroys the executor.
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(source, createSerialExecutor())
 * const feature = await backbone.embed(backbone.tokenizer.encode('Refund my order'), 18)
 * await backbone.destroy()
 * ```
 */
export class Backbone implements BackboneInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #digest: Digest
	readonly #tokenizer: TokenizerInterface
	readonly #layout: MemoryLayout
	readonly #rotary: Float64Array
	readonly #view: Float32Array
	readonly #forwards = new Set<Promise<Float32Array<ArrayBuffer>>>()
	#destroyed = false

	/**
	 * Creates a backbone over an executor started on a context whose memory holds a base's weights.
	 *
	 * @param context - The context the executor started on, its weights laid out as
	 * `computeMemoryLayout` places them
	 * @param executor - The started executor, which the backbone then owns
	 * @param digest - The digest of the base file
	 * @param tokenizer - The base file's tokenizer
	 */
	constructor(
		context: ExecutorContext,
		executor: ExecutorInterface,
		digest: Digest,
		tokenizer: TokenizerInterface,
	) {
		this.#context = context
		this.#executor = executor
		this.#digest = digest
		this.#tokenizer = tokenizer
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#rotary = computeRotaryTable(context.architecture, context.limit)
		this.#view = new Float32Array(context.memory.buffer)
	}

	get architecture(): Architecture {
		return this.#context.architecture
	}

	get digest(): Digest {
		return this.#digest
	}

	get tokenizer(): TokenizerInterface {
		return this.#tokenizer
	}

	get strict(): boolean {
		return this.#context.strict
	}

	get limit(): number {
		return this.#context.limit
	}

	/**
	 * Embeds one state at a feature depth.
	 *
	 * @param tokens - The state's token ids, from 1 to `limit` of them
	 * @param depth - The number of decoder blocks to run, from 1 to `architecture.layers`
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(
		tokens: readonly number[],
		depth: number,
		signal?: AbortSignal,
	): Promise<Float32Array<ArrayBuffer>> {
		this.#check(signal)
		const state = Array.from(tokens)
		checkForward(state, depth, this.#context.architecture, this.#context.limit)
		const forward = this.#forward(Array.from(this.#forwards), state, depth, signal)
		this.#forwards.add(forward)
		try {
			return await forward
		} finally {
			this.#forwards.delete(forward)
		}
	}

	/** Waits for the forwards in flight, then destroys the executor; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#forwards))
		await this.#executor.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		if (this.#destroyed) {
			throw new LearnError('The backbone has been destroyed.', { code: 'DESTROYED' })
		}
		checkSignal(signal, 'The forward')
	}

	// Waits for every forward that arrived earlier, then runs this one block by block.
	async #forward(
		prior: ReadonlyArray<Promise<unknown>>,
		tokens: readonly number[],
		depth: number,
		signal: AbortSignal | undefined,
	): Promise<Float32Array<ArrayBuffer>> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const { dimension } = this.#context.architecture
		const residual = this.#layout.activations + this.#layout.residual
		for (const [index, token] of tokens.entries()) {
			this.#view.copyWithin(
				residual + index * dimension,
				token * dimension,
				(token + 1) * dimension,
			)
		}
		for (const [layer, block] of this.#layout.blocks.slice(0, depth).entries()) {
			if (layer > 0) {
				await yieldTurn()
				this.#check(signal)
			}
			this.#attend(layer, block, tokens.length)
			this.#feed(block, tokens.length)
		}
		return this.#pool(tokens.length)
	}

	// Runs one block's attention half: normalize, project, rotate and cache, attend, project, add.
	#attend(layer: number, block: BlockLayout, count: number): void {
		const { architecture } = this.#context
		const { dimension, queries, groups } = architecture
		const projection = computeProjection(architecture)
		const span = groups * computeHead(architecture)
		const { activations, projected, attended, normed } = this.#layout
		this.#normalize(block.attention, count)
		this.#executor.multiply({
			weight: block.projection,
			rows: projection,
			columns: dimension,
			input: normed,
			output: projected,
			count,
		})
		for (let token = 0; token < count; token += 1) {
			const row = activations + projected + token * projection
			this.#rotate(row, queries, token)
			this.#rotate(row + dimension, groups, token)
			this.#view.copyWithin(block.keys + token * span, row + dimension, row + dimension + span)
			this.#view.copyWithin(
				block.values + token * span,
				row + dimension + span,
				row + dimension + 2 * span,
			)
		}
		this.#executor.attend({ layer, count, past: 0 })
		this.#executor.multiply({
			weight: block.output,
			rows: dimension,
			columns: dimension,
			input: attended,
			output: normed,
			count,
		})
		this.#add(count)
	}

	// Runs one block's feed-forward half: normalize, project to gate and up, gate, project down, add.
	#feed(block: BlockLayout, count: number): void {
		const { dimension, width } = this.#context.architecture
		const { activations, normed, gated, product } = this.#layout
		const view = this.#view
		const strict = this.#context.strict
		this.#normalize(block.feedforward, count)
		this.#executor.multiply({
			weight: block.gate,
			rows: 2 * width,
			columns: dimension,
			input: normed,
			output: gated,
			count,
		})
		for (let index = 0; index < count * width; index += 1) {
			const token = Math.floor(index / width)
			const row = activations + gated + token * 2 * width + index - token * width
			const gate = view[row] ?? 0
			const exponential = strict ? exponentiate(-gate) : Math.exp(-gate)
			view[activations + product + index] = (gate / (1 + exponential)) * (view[row + width] ?? 0)
		}
		this.#executor.multiply({
			weight: block.down,
			rows: dimension,
			columns: width,
			input: product,
			output: normed,
			count,
		})
		this.#add(count)
	}

	// Writes each token's residual row, RMS-normalized and scaled by a gain, into its normed row.
	#normalize(gain: number, count: number): void {
		const { dimension } = this.#context.architecture
		const view = this.#view
		const source = this.#layout.activations + this.#layout.residual
		const target = this.#layout.activations + this.#layout.normed
		for (let token = 0; token < count; token += 1) {
			const row = token * dimension
			const scale = this.#scale(source + row)
			for (let lane = 0; lane < dimension; lane += 1) {
				view[target + row + lane] =
					(view[gain + lane] ?? 0) * (view[source + row + lane] ?? 0) * scale
			}
		}
	}

	// Computes the RMS normalization's scale of one row: 1 / sqrt(mean(x^2) + epsilon).
	#scale(offset: number): number {
		const { dimension, epsilon } = this.#context.architecture
		const view = this.#view
		let squares = 0
		for (let index = 0; index < dimension; index += 1) {
			const value = view[offset + index] ?? 0
			squares += value * value
		}
		return 1 / Math.sqrt(squares / dimension + epsilon)
	}

	// Rotates the adjacent pairs of `heads` heads of one row in place by a position's angles.
	#rotate(offset: number, heads: number, position: number): void {
		const half = computeHead(this.#context.architecture) / 2
		const view = this.#view
		const table = this.#rotary
		for (let index = 0; index < heads * half; index += 1) {
			const angle = 2 * (position * half + (index % half))
			const cosine = table[angle] ?? 0
			const sine = table[angle + 1] ?? 0
			const first = view[offset + 2 * index] ?? 0
			const second = view[offset + 2 * index + 1] ?? 0
			view[offset + 2 * index] = first * cosine - second * sine
			view[offset + 2 * index + 1] = second * cosine + first * sine
		}
	}

	// Adds each token's normed row, which holds a projection's output, into its residual row.
	#add(count: number): void {
		const length = count * this.#context.architecture.dimension
		const view = this.#view
		const residual = this.#layout.activations + this.#layout.residual
		const normed = this.#layout.activations + this.#layout.normed
		for (let index = 0; index < length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (view[normed + index] ?? 0)
		}
	}

	// Averages the tokens' final-normalized residual rows, each rounded to single precision first.
	#pool(count: number): Float32Array<ArrayBuffer> {
		const { dimension } = this.#context.architecture
		const view = this.#view
		const source = this.#layout.activations + this.#layout.residual
		const gain = this.#layout.norm
		const scales = Array.from({ length: count }, (_, token) =>
			this.#scale(source + token * dimension),
		)
		return Float32Array.from({ length: dimension }, (_, lane) => {
			let sum = 0
			for (let token = 0; token < count; token += 1) {
				sum += Math.fround(
					(view[gain + lane] ?? 0) *
						(view[source + token * dimension + lane] ?? 0) *
						(scales[token] ?? 0),
				)
			}
			return sum / count
		})
	}
}
