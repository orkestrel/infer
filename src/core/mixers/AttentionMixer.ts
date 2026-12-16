import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	AdapterInterface,
	AdapterTarget,
	AttentionCache,
	AttentionLayout,
	ExecutorContext,
	ExecutorInterface,
	MemoryLayout,
	MixerInterface,
	MixerOptions,
	RotaryPosition,
	SectionInterface,
	WeightFormat,
	WeightLayout,
} from '../types.js'
import { isObject, optionFaultToError, requiredOption, resolveOptions } from '@orkestrel/contract'
import { ACTIVATION_FORMATS, ARCHITECTURE_FAMILIES } from '../constants.js'
import { InferError } from '../errors.js'
import {
	alignOffset,
	applyLayerAdapters,
	applySectionMatrix,
	buildRunCommands,
	computeActivationBytes,
	computeMemoryLayout,
	computeProjection,
	computeRotaryAxes,
	computeRotaryTable,
	computeRowScale,
	computeSigmoid,
	writeNormedRows,
} from '../helpers.js'

/**
 * Mixes a decoder's tokens through its attention blocks: causal attention over each block's cache of
 * keys and values.
 *
 * @remarks
 * `mix` runs, for each token, the attention normalization, the fused projection, and the steps its
 * family's `ARCHITECTURE_FAMILIES` entry names: where `gated` is `true`, each query head's gate
 * copied into `gates` and the query heads moved together (on the calling thread through `#gate` when
 * `executor.copy` or `executor.modulate` is absent); where `normed` is `true`, each query and key
 * head's RMS normalization with its block's gain; and the rotation of each query and key head's first
 * `rotary` elements at the token's `RotaryPosition`, pairing adjacent elements where `interleaved` is
 * `true` and elements half the rotary width apart otherwise. Each pair turns by the axis
 * `computeRotaryAxes` gives it, and a pair of the fourth axis by position 0. It caches the keys and
 * values at the token's cache row, runs the executor's attention pass, modulates each output by its
 * gate sigmoid where `gated` is `true` (through `executor.modulate` when present), and writes the output
 * projection into the normed rows. The calling thread's steps run in double precision, storing each
 * element in single precision, and the sigmoid exponentiates as the context's mode does.
 * A forward reads only cache rows it has written, so `clear` and `replay` have nothing to reset or
 * rerun, and `mix` keeps nothing. `mix` opens no command recording: it calls the executor's `execute`
 * before each step the calling thread runs over the kernel memory, so a recording the forward opened
 * runs first, and it copies the keys and values through the executor's `copy` where present. Where
 * the quantized rows the block's matrices take leave room, the rotation table sits at the end of the
 * quantized region, so a recording runs past it; otherwise the table sits at the region's start after
 * an `execute`. Construction refuses an architecture with no attention block with
 * the `ARGUMENT` code, and `mix` refuses positions of another count than its tokens, or an axis value
 * that is no integer from 0 to below the context's `limit`, with the `ARGUMENT` code.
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
	#rotary: Float64Array
	readonly #axes: readonly number[]
	readonly #view: Float32Array
	readonly #memoryF64: Float64Array
	readonly #maxScratchPerToken: number
	#lastTableOffset = -1
	#lastPos0 = -1
	#lastPos1 = -1
	#lastPos2 = -1

	/**
	 * Creates the attention mixer of a backbone.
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
				door: 'AttentionMixer',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'AttentionMixer')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (!candidate.weights.blocks.some((block) => block.mixer === 'attention')) {
						throw new InferError(
							'The weights place no attention block for an attention mixer to run.',
							{
								code: 'ARGUMENT',
							},
						)
					}
				},
			},
		)
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#layout = computeMemoryLayout(context.architecture, context.limit, context.offset)
		this.#rotary = new Float64Array(0)
		this.#axes = computeRotaryAxes(context.architecture)
		this.#view = new Float32Array(context.memory.buffer)
		this.#memoryF64 = new Float64Array(context.memory.buffer)
		this.#maxScratchPerToken = this.#computeMaxScratch(weights)
	}

	/**
	 * Mixes `count` tokens into cache rows `past` onward through one attention block, each turning by
	 * its rotary position, writing the output projection into the normed rows.
	 *
	 * @param layer - The block, an attention block
	 * @param count - The number of tokens
	 * @param past - The number of tokens the block's cache already holds
	 * @param positions - Each token's rotary position, in order. Default: `[past + i, past + i, past + i]`
	 * for token `i`
	 * @param _keep - Unread: an attention block keeps nothing for `replay`
	 * @param adapter - Optional active LoRA adapter applied to query, key, value, and output slices
	 */
	mix(
		layer: number,
		count: number,
		past: number,
		positions?: readonly RotaryPosition[],
		_keep?: boolean,
		adapter?: AdapterInterface,
		patch?: SectionInterface,
	): void {
		const [block, cache] = this.#read(layer)
		this.#check(count, positions)
		const needed =
			positions === undefined
				? past + count
				: positions.reduce(
						(best, position) =>
							Math.max(
								best,
								(position[0] ?? 0) + 1,
								(position[1] ?? 0) + 1,
								(position[2] ?? 0) + 1,
							),
						past + count,
					)
		this.#ensureRotary(needed)
		const { architecture, strict } = this.#context
		const { family, dimension, queries, groups, head, rotary, epsilon } = architecture
		const { gated, interleaved, normed } = ARCHITECTURE_FAMILIES[family]
		const projection = computeProjection(architecture)
		const width = queries * head
		const span = groups * head
		const keyed = (gated ? 2 : 1) * width
		const { activations, projected, attended, residual, gates } = this.#layout
		const view = this.#view
		const attnNormPatch = patch?.entry('attn_norm', layer)
		if (attnNormPatch !== undefined) {
			this.#executor.execute?.()
			this.#normalizeOverride(
				attnNormPatch.values,
				activations + residual,
				activations + this.#layout.normed,
				count,
				dimension,
				epsilon,
			)
		} else if (this.#executor.normalize !== undefined) {
			this.#executor.normalize({
				gain: block.attention,
				source: activations + residual,
				target: activations + this.#layout.normed,
				rows: count,
				width: dimension,
				epsilon,
			})
		} else {
			this.#executor.execute?.()
			writeNormedRows(
				view,
				block.attention / 4,
				activations + residual,
				activations + this.#layout.normed,
				count,
				dimension,
				epsilon,
			)
		}
		const qPatch = patch?.entry('attn_q', layer)
		const kPatch = patch?.entry('attn_k', layer)
		const vPatch = patch?.entry('attn_v', layer)
		if (qPatch === undefined || kPatch === undefined || vPatch === undefined) {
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
		}
		if (qPatch !== undefined || kPatch !== undefined || vPatch !== undefined) {
			this.#executor.execute?.()
		}
		if (qPatch !== undefined) {
			applySectionMatrix(
				view,
				qPatch.values,
				0,
				qPatch.rows,
				dimension,
				activations + this.#layout.normed,
				activations + projected,
				projection,
				count,
				strict,
			)
		}
		if (kPatch !== undefined) {
			applySectionMatrix(
				view,
				kPatch.values,
				0,
				kPatch.rows,
				dimension,
				activations + this.#layout.normed,
				activations + projected + keyed,
				projection,
				count,
				strict,
			)
		}
		if (vPatch !== undefined) {
			applySectionMatrix(
				view,
				vPatch.values,
				0,
				vPatch.rows,
				dimension,
				activations + this.#layout.normed,
				activations + projected + keyed + span,
				projection,
				count,
				strict,
			)
		}
		if (this.#adapts(adapter, layer, ['attn_q', 'attn_k', 'attn_v'])) this.#executor.execute?.()
		applyLayerAdapters(
			view,
			adapter,
			layer,
			[
				['attn_q', activations + this.#layout.normed, activations + projected, projection],
				['attn_k', activations + this.#layout.normed, activations + projected + keyed, projection],
				[
					'attn_v',
					activations + this.#layout.normed,
					activations + projected + keyed + span,
					projection,
				],
			],
			count,
			strict,
		)
		const qNormPatch = patch?.entry('attn_q_norm', layer)
		const kNormPatch = patch?.entry('attn_k_norm', layer)
		const half = rotary / 2
		const ropeBytes = 8 * count * rotary
		const alignedRope = alignOffset(ropeBytes, 8)
		const canRotateWasm =
			this.#executor.rotate !== undefined &&
			this.#layout.quantized + ropeBytes <= this.#layout.weights
		const canNormalizeWasm =
			canRotateWasm &&
			qNormPatch === undefined &&
			kNormPatch === undefined &&
			this.#executor.normalize !== undefined
		const canGateWasm =
			canRotateWasm &&
			this.#executor.copy !== undefined &&
			this.#executor.modulate !== undefined &&
			(!normed || canNormalizeWasm)
		const pinned =
			canRotateWasm &&
			this.#layout.quantized + this.#scratch(block, count) + alignedRope <= this.#layout.weights
		if ((gated && !canGateWasm) || !canRotateWasm || (normed && !canNormalizeWasm)) {
			this.#executor.execute?.()
		}
		const commandsPerToken = (gated ? (queries > 1 ? 2 : 1) : 0) + (normed ? 2 : 0)
		const coalescedCommands =
			(gated ? queries + (queries > 1 ? queries - 1 : 0) : 0) + (normed ? queries + groups : 0)
		if (
			count > 1 &&
			canRotateWasm &&
			(!gated || canGateWasm) &&
			(!normed || canNormalizeWasm) &&
			commandsPerToken > 0 &&
			coalescedCommands < count * commandsPerToken
		) {
			if (gated) {
				for (let q = 0; q < queries; q += 1) {
					this.#executor.copy?.({
						source: activations + projected + head + q * 2 * head,
						target: activations + gates + q * head,
						width: head,
						count,
						stride: projection,
						pitch: width,
					})
				}
				for (let q = 1; q < queries; q += 1) {
					this.#executor.copy?.({
						source: activations + projected + q * 2 * head,
						target: activations + projected + q * head,
						width: head,
						count,
						stride: projection,
						pitch: projection,
					})
				}
			}
			if (normed) {
				for (let q = 0; q < queries; q += 1) {
					this.#executor.normalize?.({
						gain: block.query ?? 0,
						source: activations + projected + q * head,
						target: activations + projected + q * head,
						rows: count,
						width: head,
						stride: projection,
						spacing: projection,
						epsilon,
					})
				}
				for (let g = 0; g < groups; g += 1) {
					this.#executor.normalize?.({
						gain: block.key ?? 0,
						source: activations + projected + keyed + g * head,
						target: activations + projected + keyed + g * head,
						rows: count,
						width: head,
						stride: projection,
						spacing: projection,
						epsilon,
					})
				}
			}
		} else {
			for (let token = 0; token < count; token += 1) {
				const row = activations + projected + token * projection
				if (gated) {
					if (canGateWasm) {
						this.#executor.copy?.({
							source: row + head,
							target: activations + gates + token * width,
							width: head,
							count: queries,
							stride: 2 * head,
							pitch: head,
						})
						if (queries > 1) {
							this.#executor.copy?.({
								source: row + 2 * head,
								target: row + head,
								width: head,
								count: queries - 1,
								stride: 2 * head,
								pitch: head,
							})
						}
					} else {
						this.#gate(row, activations + gates + token * width, strict)
					}
				}
				if (normed) {
					if (qNormPatch !== undefined) {
						this.#normalizeOverride(qNormPatch.values, row, row, queries, head, epsilon)
					} else if (this.#executor.normalize !== undefined) {
						this.#executor.normalize({
							gain: block.query ?? 0,
							source: row,
							target: row,
							rows: queries,
							width: head,
							epsilon,
						})
					} else {
						writeNormedRows(view, (block.query ?? 0) / 4, row, row, queries, head, epsilon)
					}
					if (kNormPatch !== undefined) {
						this.#normalizeOverride(
							kNormPatch.values,
							row + keyed,
							row + keyed,
							groups,
							head,
							epsilon,
						)
					} else if (this.#executor.normalize !== undefined) {
						this.#executor.normalize({
							gain: block.key ?? 0,
							source: row + keyed,
							target: row + keyed,
							rows: groups,
							width: head,
							epsilon,
						})
					} else {
						writeNormedRows(
							view,
							(block.key ?? 0) / 4,
							row + keyed,
							row + keyed,
							groups,
							head,
							epsilon,
						)
					}
				}
				if (!canRotateWasm) {
					const slot = past + token
					const position = positions?.[token] ?? [slot, slot, slot]
					this.#rotate(row, queries, position)
					this.#rotate(row + keyed, groups, position)
				}
			}
		}
		if (canRotateWasm) {
			if (!pinned) this.#executor.execute?.()
			const tableOffset = pinned ? this.#layout.weights - alignedRope : this.#layout.quantized
			const tableBase = tableOffset >>> 3
			const table = this.#memoryF64
			const singlePosition = count === 1 ? (positions?.[0] ?? [past, past, past]) : undefined
			const cacheValid =
				count === 1 &&
				pinned &&
				this.#layout.quantized + this.#maxScratchPerToken + alignedRope <= this.#layout.weights
			if (
				cacheValid &&
				singlePosition !== undefined &&
				tableOffset === this.#lastTableOffset &&
				singlePosition[0] === this.#lastPos0 &&
				singlePosition[1] === this.#lastPos1 &&
				singlePosition[2] === this.#lastPos2
			) {
				// Reuses the already-populated pinned single-token cos/sin rotary table.
			} else {
				for (let token = 0; token < count; token += 1) {
					const slot = past + token
					const position = positions?.[token] ?? [slot, slot, slot]
					const dstBase = tableBase + token * rotary
					for (let pair = 0; pair < half; pair += 1) {
						const value = position[this.#axes[pair] ?? 3] ?? 0
						const angle = 2 * (value * half + pair)
						table[dstBase + 2 * pair] = this.#rotary[angle] ?? 1
						table[dstBase + 2 * pair + 1] = this.#rotary[angle + 1] ?? 0
					}
				}
				if (cacheValid && singlePosition !== undefined) {
					this.#lastTableOffset = tableOffset
					this.#lastPos0 = singlePosition[0]
					this.#lastPos1 = singlePosition[1]
					this.#lastPos2 = singlePosition[2]
				} else {
					this.#lastTableOffset = -1
				}
			}
			this.#executor.rotate?.({
				base: activations + projected,
				stride: projection,
				heads: queries,
				head,
				pairs: half,
				interleaved,
				table: tableOffset,
				count,
			})
			this.#executor.rotate?.({
				base: activations + projected + keyed,
				stride: projection,
				heads: groups,
				head,
				pairs: half,
				interleaved,
				table: tableOffset,
				count,
			})
		}
		if (this.#executor.copy === undefined) {
			this.#executor.execute?.()
			for (let token = 0; token < count; token += 1) {
				const slot = past + token
				const row = activations + projected + token * projection
				view.copyWithin(cache.keys + slot * span, row + keyed, row + keyed + span)
				view.copyWithin(cache.values + slot * span, row + keyed + span, row + keyed + 2 * span)
			}
		} else if (count > 0) {
			this.#executor.copy({
				source: activations + projected + keyed,
				target: cache.keys + past * span,
				width: span,
				count,
				stride: projection,
				pitch: span,
			})
			this.#executor.copy({
				source: activations + projected + keyed + span,
				target: cache.values + past * span,
				width: span,
				count,
				stride: projection,
				pitch: span,
			})
		}
		this.#executor.attend({ layer, count, past })
		if (gated) {
			if (canGateWasm) {
				this.#executor.modulate?.({
					target: activations + attended,
					gate: activations + gates,
					length: count * width,
				})
			} else {
				this.#executor.execute?.()
				const output = activations + attended
				const scales = activations + gates
				for (let index = 0; index < count * width; index += 1) {
					view[output + index] = (view[output + index] ?? 0) * (view[scales + index] ?? 0)
				}
			}
		}
		const outPatch = patch?.entry('attn_output', layer)
		if (outPatch !== undefined) {
			this.#executor.execute?.()
			applySectionMatrix(
				view,
				outPatch.values,
				0,
				outPatch.rows,
				width,
				activations + attended,
				activations + this.#layout.normed,
				dimension,
				count,
				strict,
			)
		} else {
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
		if (this.#adapts(adapter, layer, ['attn_output'])) this.#executor.execute?.()
		applyLayerAdapters(
			view,
			adapter,
			layer,
			[['attn_output', activations + attended, activations + this.#layout.normed, dimension]],
			count,
			strict,
		)
	}

	/**
	 * Resets nothing: a forward from position 0 writes every key and value row it reads.
	 *
	 * @param layer - The block, an attention block
	 */
	clear(layer: number): void {
		this.#read(layer)
	}

	/**
	 * Reruns nothing: a forward reads only the key and value rows it wrote, so the rows past the kept
	 * ones are never read.
	 *
	 * @param layer - The block, an attention block
	 * @param _count - Unread: the number of kept rows
	 *
	 * @example
	 * ```ts
	 * mixer.replay(3, 1) // leaves block 3's key and value rows as they are
	 * ```
	 */
	replay(layer: number, _count: number): void {
		this.#read(layer)
	}

	// Refuses positions of another count than the tokens, or an axis value the rotary table lacks.
	#check(count: number, positions: readonly RotaryPosition[] | undefined): void {
		if (positions === undefined) return
		const { limit } = this.#context
		const fits =
			positions.length === count &&
			positions.every((position) =>
				position.every((value) => Number.isInteger(value) && value >= 0 && value < limit),
			)
		if (!fits) {
			throw new InferError(
				`An attention block turns ${count} tokens by ${positions.length} rotary positions; it needs one per token, each axis an integer from 0 to below ${limit}.`,
				{ code: 'ARGUMENT', context: { count, positions: positions.length, limit } },
			)
		}
	}

	// Reads one block's weights and cache, refusing a block that runs another mixer.
	#read(layer: number): readonly [AttentionLayout, AttentionCache] {
		const block = this.#weights.blocks[layer]
		const cache = this.#layout.blocks[layer]
		if (block?.mixer !== 'attention' || cache?.mixer !== 'attention') {
			throw new InferError(`Block ${layer} is no attention block of the weights.`, {
				code: 'ARGUMENT',
				context: { layer },
			})
		}
		return [block, cache]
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

	// Counts the bytes the quantized rows of `count` tokens take for the widest multiply the block's
	// layer records: its projection, output, feed-forward, and router matrices, 0 where all are F32.
	#scratch(block: AttentionLayout, count: number): number {
		const { dimension, queries, head, width } = this.#context.architecture
		const router: ReadonlyArray<readonly [WeightFormat, number]> =
			block.experts === undefined ? [] : [[block.experts.router.format, dimension]]
		const rows: ReadonlyArray<readonly [WeightFormat, number]> = [
			...block.projection.map(({ format }): readonly [WeightFormat, number] => [format, dimension]),
			[block.output.format, queries * head],
			...block.gate.map(({ format }): readonly [WeightFormat, number] => [format, dimension]),
			[block.down.format, width],
			...router,
		]
		const widest = Math.max(
			0,
			...rows.map(([format, columns]) =>
				ACTIVATION_FORMATS[format] === 'F32' ? 0 : computeActivationBytes(format, columns),
			),
		)
		return count * widest
	}

	// Returns the maximum 1-token quantized scratch requirement across every block in the model so
	// pinned rotary-table caching is skipped whenever any intermediate block could overlap it.
	#computeMaxScratch(weights: WeightLayout): number {
		const { dimension, queries, head, width, delta } = this.#context.architecture
		const deltaInner = delta === undefined ? dimension : delta.values * delta.head
		return weights.blocks.reduce((best, item) => {
			const formats: ReadonlyArray<readonly [WeightFormat, number]> =
				item.mixer === 'attention'
					? [
							...item.projection.map(({ format }): readonly [WeightFormat, number] => [
								format,
								dimension,
							]),
							[item.output.format, queries * head],
							...item.gate.map(({ format }): readonly [WeightFormat, number] => [
								format,
								dimension,
							]),
							[item.down.format, width],
							...(item.experts === undefined
								? []
								: [[item.experts.router.format, dimension] as const]),
						]
					: [
							...item.projection.map(({ format }): readonly [WeightFormat, number] => [
								format,
								dimension,
							]),
							[item.output.format, deltaInner],
							...item.gate.map(({ format }): readonly [WeightFormat, number] => [
								format,
								dimension,
							]),
							[item.down.format, width],
							...(item.experts === undefined
								? []
								: [[item.experts.router.format, dimension] as const]),
						]
			const blockMax = Math.max(
				0,
				...formats.map(([format, columns]) =>
					ACTIVATION_FORMATS[format] === 'F32' ? 0 : computeActivationBytes(format, columns),
				),
			)
			return Math.max(best, blockMax)
		}, 0)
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

	// Rotates the first `rotary` elements of `heads` heads of one row in place, each pair by its axis's
	// value of the position, and a pair of the fourth axis by position 0.
	#rotate(offset: number, heads: number, position: RotaryPosition): void {
		const { family, head, rotary } = this.#context.architecture
		const { interleaved } = ARCHITECTURE_FAMILIES[family]
		const half = rotary / 2
		const view = this.#view
		const table = this.#rotary
		const axes = this.#axes
		for (let index = 0; index < heads * half; index += 1) {
			const pair = index % half
			const value = position[axes[pair] ?? 3] ?? 0
			const angle = 2 * (value * half + pair)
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

	// Grows the CPU rotary cos/sin table lazily in power-of-two chunks up to `context.limit`.
	#ensureRotary(needed: number): void {
		const { architecture, limit } = this.#context
		if (architecture.rotary <= 0) return
		const current = this.#rotary.length / architecture.rotary
		if (needed <= current) return
		const target = Math.min(limit, Math.max(2048, 2 ** Math.ceil(Math.log2(Math.max(1, needed)))))
		if (target <= current) return
		this.#rotary = computeRotaryTable(architecture, target)
	}
}
