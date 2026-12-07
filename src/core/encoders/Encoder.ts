import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	Digest,
	EncoderInterface,
	EncoderOptions,
	ExecutorInterface,
	ImageEmbedding,
	ImageTensor,
	MatrixLayout,
	NormLayout,
	Projector,
	ProjectorLayout,
	VisionContext,
	VisionLayout,
} from '../types.js'
import {
	isObject,
	isString,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { InferError } from '../errors.js'
import {
	buildGELUTable,
	checkDestroyed,
	checkEncoderImage,
	checkEncoderOptions,
	checkSignal,
	computePatchAngles,
	computePatchPositions,
	computeTableGELU,
	computeVisionLayout,
	digestBytes,
	rotatePatchRows,
	writePatchRows,
	yieldTurn,
} from '../helpers.js'

/**
 * Encodes a prepared image into rows of a text model's embedding space with a projector file's vision
 * encoder, whose weights an executor's memory of its own holds, frozen.
 *
 * @remarks
 * An encoder runs over an executor already started on a `VisionContext` whose memory holds the
 * projector's weights where the options' `weights` places them; `createEncoder` loads a projector
 * file, starts the executor, and constructs one. The memory and the executor are the encoder's own,
 * apart from every backbone's, so a projector's bytes never add to a text model's memory. The
 * constructor refuses with the `ARGUMENT` code what `checkEncoderOptions` reads from the options.
 *
 * `encode` runs llama.cpp's `qwen3vl` graph (`tools/mtmd/models/qwen3vl.cpp:3-186`) over the image's
 * patches, in the order `computePatchOrder` gives: the two patch convolution kernels, summed; the
 * patch bias; the position embedding `computePatchPositions` resizes; and in each block the layer
 * normalization, the fused query, key, and value projection with its bias, the two-axis rotary of
 * `rotatePatchRows`, the unmasked attention of the executor's `attend` over every patch, the output
 * projection with its bias and the residual sum, the second layer normalization, the up projection
 * with its bias, the GELU of `computeGELU`, the down projection with its bias, and the residual sum.
 * Then the final layer normalization, and the merger: each token's `merge * merge` patch rows read as
 * one row, the hidden projection with its bias, the GELU, and the output projection with its bias,
 * which writes one row of `projection` values per token in raster order of the token grid. The
 * executor runs the projections, the attention, the residual sums where it has an `add`, the
 * biases where it has a `bias`, the layer normalizations where it has a `center`, and the GELU
 * where it has an `activate`; it runs the attention in the arithmetic `attendRows` states where the
 * context carries no module, and through the module's `attendTile` export where it carries one.
 * The calling thread runs the rest, and each of those passes the executor lacks, in the same
 * arithmetic, so both paths give the same bits. Without a `center`, its layer normalization keeps
 * one centered row, which the constructor allocates and `destroy` releases, so no row allocates.
 *
 * The constructor writes the 65,536-entry half-precision GELU table `buildGELUTable` builds into the
 * memory at the `table` offset `computeVisionLayout` places, a single copy that the executor's
 * `activate` and the calling thread's GELU both read.
 *
 * Calls run one at a time, in the order they arrive, because they share the memory's activation
 * rows. Each encode checks its signal and `destroy` when its turn comes, and yields to the host
 * between blocks and checks them again, so an abort rejects with the `ABORT` code and a `destroy`
 * with the `DESTROYED` code at the next block. No check follows the last block's. `destroy` waits for
 * the encodes in flight, then destroys the executor.
 *
 * @example
 * ```ts
 * const encoder = new Encoder({ context, weights, executor, digest })
 * const embedding = await encoder.encode(image)
 * embedding.values.length === image.grid.columns * image.grid.rows * context.projector.projection // true
 * await encoder.destroy()
 * ```
 */
export class Encoder implements EncoderInterface {
	readonly #context: VisionContext
	readonly #executor: ExecutorInterface
	readonly #digest: Digest
	readonly #weights: ProjectorLayout
	readonly #layout: VisionLayout
	readonly #view: Float32Array
	readonly #words: Uint32Array
	readonly #encodes = new Set<Promise<ImageEmbedding>>()
	#centered: Float32Array | undefined
	#destroyed = false

	/**
	 * Creates an encoder over an executor started on a vision context whose memory holds a
	 * projector's weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code as `checkEncoderOptions` states. It writes the GELU table into
	 * the memory at the layout's `table` offset, and allocates the centered row only for an executor
	 * without a `center`.
	 *
	 * @param options - The vision context the executor started on, where the projector's weights sit
	 * in its memory, the started executor, which the encoder then owns, and the projector file's
	 * digest
	 */
	constructor(options: EncoderOptions) {
		const { context, weights, executor, digest } = resolveOptions(
			options,
			{
				context: requiredOption(
					(value): value is VisionContext =>
						isObject(value) && 'memory' in value && 'projector' in value && 'limit' in value,
				),
				weights: requiredOption(
					(value): value is ProjectorLayout =>
						isObject(value) &&
						'patch' in value &&
						'blocks' in value &&
						'hidden' in value &&
						'output' in value,
				),
				executor: requiredOption(
					(value): value is ExecutorInterface =>
						isObject(value) &&
						'shared' in value &&
						'start' in value &&
						'multiply' in value &&
						'destroy' in value,
				),
				digest: requiredOption(isString),
			} satisfies OptionFieldsFor<EncoderOptions>,
			{
				door: 'Encoder',
				refuse: (fault) => {
					if (fault.reason !== 'record' && fault.reason !== 'unknown' && fault.reason !== 'read') {
						checkEncoderOptions(options)
					}
					const cause = optionFaultToError(fault, 'Encoder')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkEncoderOptions(candidate)
				},
			},
		)
		this.#context = context
		this.#executor = executor
		this.#digest = digest
		this.#weights = weights
		this.#layout = computeVisionLayout(context.projector, context.limit)
		this.#view = new Float32Array(context.memory.buffer)
		this.#words = new Uint32Array(context.memory.buffer)
		if (this.#view.length >= this.#layout.table + 0x1_0000) {
			this.#view.set(buildGELUTable(), this.#layout.table)
		}
		this.#centered =
			executor.center === undefined ? new Float32Array(context.projector.dimension) : undefined
	}

	get projector(): Projector {
		return this.#context.projector
	}

	get digest(): Digest {
		return this.#digest
	}

	get strict(): boolean {
		return this.#context.strict
	}

	get limit(): number {
		return this.#context.limit
	}

	/**
	 * Encodes one prepared image into embedding rows.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code for an image `checkEncoderImage` refuses.
	 *
	 * @param image - The prepared image, of at most `limit` tokens
	 * @param signal - Cancels the forward at its next check; it then rejects with the `ABORT` code
	 * @returns The image's rows, grid, and digest
	 */
	async encode(image: ImageTensor, signal?: AbortSignal): Promise<ImageEmbedding> {
		this.#check(signal)
		checkEncoderImage(image, this.#context.projector, this.#context.limit)
		const forward = this.#encode(Array.from(this.#encodes), image, signal)
		this.#encodes.add(forward)
		try {
			return await forward
		} finally {
			this.#encodes.delete(forward)
		}
	}

	/** Waits for the encodes in flight, then destroys the executor; a second call does nothing. */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		await Promise.allSettled(Array.from(this.#encodes))
		this.#centered = undefined
		await this.#executor.destroy()
	}

	#check(signal: AbortSignal | undefined): void {
		checkDestroyed(this.#destroyed, 'The encoder')
		checkSignal(signal, 'The encode')
	}

	// Waits for every encode that arrived earlier, then runs the graph over the image.
	async #encode(
		prior: ReadonlyArray<Promise<unknown>>,
		image: ImageTensor,
		signal: AbortSignal | undefined,
	): Promise<ImageEmbedding> {
		await Promise.allSettled(prior)
		this.#check(signal)
		const { projector } = this.#context
		const { dimension, heads, width, patch, merge, projection } = projector
		const { patches, residual, normed, projected, attended, up, merged, output } = this.#layout
		const columns = image.grid.width / patch
		const rows = image.grid.height / patch
		const count = columns * rows
		const tokens = count / (merge * merge)
		const head = dimension / heads
		const hidden = merge * merge * dimension
		const view = this.#view
		writePatchRows(view, patches, image, projector)
		// Each temporal kernel convolves the same still frame, and their outputs sum.
		for (const [index, kernel] of this.#weights.patch.entries()) {
			this.#multiply(kernel, 3 * patch * patch, patches, index === 0 ? residual : normed, count)
			if (index > 0) this.#add(normed, count * dimension)
		}
		this.#shift(this.#weights.bias, residual, dimension, count)
		this.#place(computePatchPositions(view, this.#weights.position / 4, projector, columns, rows))
		const angles = computePatchAngles(head, columns, rows, merge)
		for (const [layer, block] of this.#weights.blocks.entries()) {
			if (layer > 0) {
				await yieldTurn()
				this.#check(signal)
			}
			this.#normalize(block.attention, count)
			this.#multiply(block.projection.matrix, dimension, normed, projected, count)
			this.#shift(block.projection.bias, projected, 3 * dimension, count)
			rotatePatchRows(view, projected, angles, count, heads, head)
			this.#executor.attend({ patches: count })
			this.#multiply(block.output.matrix, dimension, attended, normed, count)
			this.#shift(block.output.bias, normed, dimension, count)
			this.#add(normed, count * dimension)
			this.#normalize(block.feedforward, count)
			this.#multiply(block.up.matrix, dimension, normed, up, count)
			this.#shift(block.up.bias, up, width, count)
			this.#activate(up, count * width)
			this.#multiply(block.down.matrix, width, up, normed, count)
			this.#shift(block.down.bias, normed, dimension, count)
			this.#add(normed, count * dimension)
		}
		this.#normalize(this.#weights.norm, count)
		this.#multiply(this.#weights.hidden.matrix, hidden, normed, merged, tokens)
		this.#shift(this.#weights.hidden.bias, merged, hidden, tokens)
		this.#activate(merged, tokens * hidden)
		this.#multiply(this.#weights.output.matrix, hidden, merged, output, tokens)
		this.#shift(this.#weights.output.bias, output, projection, tokens)
		const values = view.slice(output, output + tokens * projection)
		return { grid: image.grid, values, digest: await digestBytes(new Uint8Array(values.buffer)) }
	}

	// Multiplies `count` rows of `columns` elements by a matrix into rows as wide as its rows.
	#multiply(
		matrix: MatrixLayout,
		columns: number,
		input: number,
		output: number,
		count: number,
	): void {
		this.#executor.multiply({
			weight: matrix.offset,
			format: matrix.format,
			rows: matrix.rows,
			columns,
			input,
			output,
			stride: matrix.rows,
			count,
		})
	}

	// Writes the residual rows layer-normalized with a normalization's gain and bias into the normed
	// rows: through the executor's `center` where it has one, and otherwise on the calling thread in
	// the arithmetic `writeLayerNormRows` states, over one centered row the encoder keeps.
	#normalize(norm: NormLayout, count: number): void {
		const { dimension, epsilon } = this.#context.projector
		const { residual, normed } = this.#layout
		if (this.#executor.center !== undefined) {
			this.#executor.center({
				gain: norm.gain,
				bias: norm.bias,
				source: residual,
				target: normed,
				rows: count,
				width: dimension,
				epsilon,
			})
			return
		}
		const view = this.#view
		const gain = norm.gain / 4
		const bias = norm.bias / 4
		const centered = this.#centered ?? new Float32Array(dimension)
		for (let row = 0; row < count; row += 1) {
			const start = residual + row * dimension
			let sum = 0
			for (let lane = 0; lane < dimension; lane += 1) sum += view[start + lane] ?? 0
			const mean = Math.fround(Math.fround(sum) / dimension)
			let squares = 0
			for (let lane = 0; lane < dimension; lane += 1) {
				centered[lane] = (view[start + lane] ?? 0) - mean
				squares += Math.fround((centered[lane] ?? 0) * (centered[lane] ?? 0))
			}
			const scale = Math.fround(
				1 / Math.fround(Math.sqrt(Math.fround(Math.fround(squares / dimension) + epsilon))),
			)
			for (let lane = 0; lane < dimension; lane += 1) {
				view[normed + row * dimension + lane] =
					Math.fround(Math.fround((centered[lane] ?? 0) * scale) * (view[gain + lane] ?? 0)) +
					(view[bias + lane] ?? 0)
			}
		}
	}

	// Adds `length` elements from `source` into the residual rows: through the executor's `add` where
	// it has one, and in single precision on the calling thread otherwise.
	#add(source: number, length: number): void {
		const { residual } = this.#layout
		if (this.#executor.add !== undefined) {
			this.#executor.add({ base: residual, source, length })
			return
		}
		const view = this.#view
		for (let index = 0; index < length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (view[source + index] ?? 0)
		}
	}

	// Adds a bias at a byte offset to each of `count` rows of `width` elements: through the
	// executor's `bias` where it has one, and in single precision on the calling thread otherwise.
	#shift(bias: number, target: number, width: number, count: number): void {
		if (this.#executor.bias !== undefined) {
			this.#executor.bias({ bias, target, width, count })
			return
		}
		const view = this.#view
		const gain = bias / 4
		for (let row = 0; row < count; row += 1) {
			const start = target + row * width
			for (let lane = 0; lane < width; lane += 1) {
				view[start + lane] = (view[start + lane] ?? 0) + (view[gain + lane] ?? 0)
			}
		}
	}

	// Adds the position embedding's rows into the residual rows, in single precision.
	#place(positions: Float32Array): void {
		const view = this.#view
		const { residual } = this.#layout
		for (let index = 0; index < positions.length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (positions[index] ?? 0)
		}
	}

	// Replaces `length` elements in place with their GELU, read from the half-precision table in the
	// memory: through the executor's `activate` where it has one, and on the calling thread
	// otherwise.
	#activate(offset: number, length: number): void {
		if (this.#executor.activate !== undefined) {
			this.#executor.activate({ target: offset, length })
			return
		}
		const view = this.#view
		const words = this.#words
		const table = view.subarray(this.#layout.table, this.#layout.table + 0x1_0000)
		for (let index = 0; index < length; index += 1) {
			view[offset + index] = computeTableGELU(
				table,
				view[offset + index] ?? 0,
				words[offset + index] ?? 0,
			)
		}
	}
}
