import type {
	AdaptCommand,
	AdapterInterface,
	AttentionCache,
	BlockLayout,
	BlockMixer,
	CacheState,
	DeltaCache,
	DeltaState,
	EmbedCommand,
	ExecutorContext,
	ExecutorInterface,
	ForwardInterface,
	ForwardResult,
	KernelForwardOptions,
	LoadCommand,
	MemoryLayout,
	MixerInterface,
	PredictCommand,
	PrefillResult,
	PrefixesCommand,
	RestoreCommand,
	RoundCommand,
	RoundLayout,
	RoundResult,
	SaveCommand,
	ScoreCommand,
	ScoreResult,
	SectionCommand,
	SectionInterface,
	SequenceEntry,
	ShiftCommand,
	WeightLayout,
} from '../types.js'
import { isFiniteNumber } from '@orkestrel/contract'
import { ARCHITECTURE_FAMILIES, GGUF_BLOCKS, VOCABULARY_STRIP } from '../constants.js'
import { LearnError } from '../errors.js'
import {
	applyLayerAdapters,
	applySectionMatrix,
	buildRunCommands,
	checkAdapterBinding,
	checkCount,
	checkDestroyed,
	checkSectionBinding,
	computeMemoryLayout,
	computeRotaryAxes,
	computeRotarySlice,
	computeRotaryTable,
	computeRoundLayout,
	computeRowPasses,
	computeRowScale,
	copyDeltaState,
	countSequenceRows,
	exponentiate,
	renderNumber,
	restoreDeltaState,
	writeNormedRows,
	writeSequenceRows,
	yieldTurn,
} from '../helpers.js'
import { AttentionMixer } from '../mixers/AttentionMixer.js'
import { DeltaMixer } from '../mixers/DeltaMixer.js'

/**
 * Runs a backbone's whole forward pass on the CPU, over the kernel memory, with the mixers and the
 * executor: the CPU half of the forward seam.
 *
 * @remarks
 * A forward runs a sequence's rows into cache rows `past` onward: each token id's embedding row and
 * each image token's row stand in the residual rows, and each row turns by its `RotaryPosition`, as
 * `computeRotaryPositions` places it. Per block, it runs the mixer the block's layout names (an
 * `AttentionMixer` or a `DeltaMixer`, one of each the architecture's blocks run), the residual sum,
 * the feed-forward normalization, the fused gate and up projection, the SiLU gate, the down
 * projection, and the residual sum. A forward from position 0 first clears each block it runs. The
 * executor runs the projections, the attention pass, the convolution, the delta rule, and the SiLU
 * gate, whose exponential is `exponentiate` in the strict mode and `Math.exp` in the fast mode; the
 * calling thread runs the rest in double precision, storing each element in single precision. Both
 * modes read the rotary table `computeRotaryTable` builds with the host's `Math.cos` and `Math.sin`,
 * and a delta block's softplus reads the host's `Math.log1p`. Each matrix keeps its file's format,
 * and each multiply names it, one multiply per run of a fused matrix whose parts differ in format.
 *
 * `embed` stops after `depth` blocks, applies the final normalization to each token, and averages the
 * tokens. `predict` applies the final normalization to its last row and multiplies it by the
 * embedding into the logits row. `verify` runs the rows before its last `count` as `predict` runs
 * them, copies the delta blocks' states on a base with delta blocks when those rows hold at least
 * one, since a round from row 0 clears every block and copies none, then runs the last `count` in
 * one forward that keeps their projection rows, and writes each one's final-normalized state and its
 * logits into the `RoundLayout` region after the weights. The copy goes into one set of arrays the
 * forward allocates at construction and every round reuses, so a round's `state` holds until the
 * next round; after a transfer detaches those arrays, each round copies into fresh ones. `prefill`
 * runs rows `past` onward as `predict` runs them, then copies each row's final-normalized state out
 * of the normed rows and projects the last row as `predict` does. `restore` writes a round's copy
 * back and reruns every block's state over the kept rows it names. `save` copies each attention
 * block's first `rows` key and value rows, and every delta block's window and matrices, out of the
 * kernel memory into fresh arrays, and `load`
 * writes such a copy back, so the blocks hold what they held at the `save`. `shift`, on a base of
 * attention blocks alone, moves each attention block's key and value rows after the dropped run down
 * over it and turns each moved key back by the dropped count: each rotary pair turns by the angle
 * `computeRotaryTable` holds for that count, in double precision, stored in single precision, and a
 * pair of the fourth axis does not turn. It refuses a base with delta blocks with the `UNSUPPORTED`
 * code.
 *
 * The options' `chunk` runs a `predict`, a `prefill`, and the rows before a round's checked ones in
 * passes of at most `chunk` rows, each through every block before the next pass starts, as
 * `KernelForwardOptions` states; `prefill` copies each pass's final-normalized states out before the
 * next pass reuses the activation rows. The constructor refuses a `chunk` that is no positive
 * integer with the `ARGUMENT` code.
 *
 * Before each block after the first, a forward yields to the host and calls its command's `check`,
 * so a throw there rejects the command at that block; no check follows the last block's. The forward
 * trusts its options and its commands as the backbone admits them: that `executor` started on
 * `context`, that the weights sit where `weights` places them, and that the memory holds the
 * `RoundLayout` region a round writes. `destroy` holds nothing to release; the backbone destroys the
 * executor, and every later command rejects with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * const forward = new KernelForward({ context, weights, executor })
 * const feature = await forward.embed({ tokens, depth: 2, check: () => undefined })
 * feature.length === context.architecture.dimension // true
 * const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
 * logits.length === context.architecture.vocabulary // true
 * await forward.destroy()
 * ```
 */
export class KernelForward implements ForwardInterface {
	readonly #context: ExecutorContext
	readonly #executor: ExecutorInterface
	readonly #weights: WeightLayout
	readonly #layout: MemoryLayout
	readonly #round: RoundLayout
	readonly #mixers: ReadonlyMap<BlockMixer, MixerInterface>
	readonly #view: Float32Array
	readonly #chunk: number | undefined
	readonly #rotary: Float64Array
	readonly #axes: readonly number[]
	readonly #copies: DeltaState | undefined
	#adapter: AdapterInterface | undefined
	#patch: SectionInterface | undefined
	#destroyed = false

	/**
	 * Creates the CPU half of the forward seam over a started executor's context and a base's weights.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code for a `chunk` that is no positive integer or an adapter with a
	 * non-finite scale, and with the `BINDING` code when an initial adapter or section patch does not
	 * fit the architecture.
	 *
	 * @param options - The context the executor started on, where the base's weights sit in its
	 * memory, the started executor, which the backbone owns, optional initial LoRA adapter, optional
	 * initial full-rank section patch, and the most rows one pass runs. Default chunk: none, so each
	 * forward runs its rows in one pass
	 */
	constructor(options: KernelForwardOptions) {
		const { context, weights, executor, chunk, adapter, patch } = options
		if (chunk !== undefined) checkCount(chunk, 'A forward', 'chunk')
		if (adapter !== undefined) {
			if (!isFiniteNumber(adapter.scale)) {
				throw new LearnError(
					`A forward adapter needs a finite scale; it received ${renderNumber(adapter.scale)}.`,
					{ code: 'ARGUMENT', context: { scale: adapter.scale } },
				)
			}
			checkAdapterBinding(adapter, context.architecture)
		}
		if (patch !== undefined) {
			checkSectionBinding(patch, context.architecture)
		}
		this.#context = context
		this.#executor = executor
		this.#weights = weights
		this.#chunk = chunk
		this.#adapter = adapter
		this.#patch = patch
		this.#rotary = computeRotaryTable(context.architecture, context.limit)
		this.#axes = computeRotaryAxes(context.architecture)
		this.#layout = computeMemoryLayout(context.architecture, context.limit)
		this.#round = computeRoundLayout(context.architecture, weights.length)
		const mixers = new Set(weights.blocks.map((block) => block.mixer))
		this.#mixers = new Map<BlockMixer, MixerInterface>([
			...(mixers.has('attention')
				? [['attention', new AttentionMixer({ context, executor, weights })] as const]
				: []),
			...(mixers.has('delta')
				? [['delta', new DeltaMixer({ context, executor, weights })] as const]
				: []),
		])
		this.#view = new Float32Array(context.memory.buffer)
		this.#copies = mixers.has('delta')
			? copyDeltaState(context.memory, context.architecture, this.#layout, 0)
			: undefined
	}

	/**
	 * Runs a state cold through its first `depth` blocks and pools its final-normalized rows.
	 *
	 * @param command - The state's tokens, the depth, and the stop check
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(command: EmbedCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { tokens, depth, check } = command
		await this.#pass(tokens, 0, tokens.length, depth, check, false)
		return this.#pool(tokens.length)
	}

	/**
	 * Runs a sequence's rows from `past` on through every block and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(command: PredictCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, check } = command
		const [count] = await this.#forward(sequence, past, countSequenceRows(sequence), check, false)
		return this.#project(count)
	}

	/**
	 * Runs a verification round over a sequence's last `count` rows.
	 *
	 * @param command - The sequence, the rows its caches hold, the rows to check, and the stop check
	 * @returns Each checked row's final state and logits, and the delta state before them, in arrays
	 * the next round reuses
	 *
	 * @example
	 * ```ts
	 * const round = await forward.verify({ sequence: [...tokens, ...proposals], past, count: 3, check })
	 * round.logits.length // 3
	 * ```
	 */
	async verify(command: RoundCommand): Promise<RoundResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, count, check } = command
		const { architecture } = this.#context
		const rows = countSequenceRows(sequence)
		const mark = rows - count
		if (past < mark) await this.#forward(sequence, past, mark, check, false)
		const hybrid = this.#mixers.has('delta')
		// A round from row 0 clears every block before its forward, so the blocks hold another
		// sequence's state there: it copies none, and a later rewind into it runs cold.
		const state = hybrid && mark > 0 ? this.#save(mark) : undefined
		await this.#pass(sequence, mark, rows, architecture.layers, check, hybrid)
		return { ...this.#gather(count), ...(state === undefined ? {} : { state }) }
	}

	/**
	 * Runs a sequence's rows from `past` on through every block in one forward, keeps each row's final
	 * state, and projects its last row.
	 *
	 * @param command - The sequence, the rows its caches hold, and the stop check
	 * @returns Each row's final state, and the last row's logits
	 *
	 * @example
	 * ```ts
	 * const opening = await forward.prefill({ sequence: prompt, past: 0, check })
	 * opening.states.length === prompt.length // true
	 * ```
	 */
	async prefill(command: PredictCommand): Promise<PrefillResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, past, check } = command
		const rows = countSequenceRows(sequence)
		const [count, states] = await this.#forward(sequence, past, rows, check, true)
		return { states, logits: this.#project(count) }
	}

	/**
	 * Writes a round's delta state back and reruns the first `count` of its kept rows.
	 *
	 * @param command - The round's delta state and the number of kept rows to rerun
	 *
	 * @example
	 * ```ts
	 * await forward.restore({ state, count: 1 }) // the delta blocks hold the round's first kept row
	 * ```
	 */
	async restore(command: RestoreCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { architecture, memory } = this.#context
		restoreDeltaState(memory, architecture, this.#layout, command.state)
		for (const [layer, block] of this.#weights.blocks.entries()) {
			this.#mixers.get(block.mixer)?.replay(layer, command.count)
		}
	}

	/**
	 * Copies the cache rows the blocks hold of a sequence's first `rows` rows out of the kernel memory.
	 *
	 * @param command - The number of cache rows to copy
	 * @returns A fresh copy of those rows, and of the delta blocks' state after them
	 *
	 * @example
	 * ```ts
	 * const cache = await forward.save({ rows: 12 })
	 * cache.rows // 12
	 * ```
	 */
	async save(command: SaveCommand): Promise<CacheState> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { rows } = command
		const { architecture, memory } = this.#context
		const length = rows * architecture.groups * architecture.head
		const blocks = this.#attention()
		const view = this.#view
		return {
			rows,
			keys: blocks.map((block) => view.slice(block.keys, block.keys + length)),
			values: blocks.map((block) => view.slice(block.values, block.values + length)),
			...(this.#mixers.has('delta')
				? { delta: copyDeltaState(memory, architecture, this.#layout, rows) }
				: {}),
		}
	}

	/**
	 * Writes a copy a `save` returned back into the kernel memory.
	 *
	 * @param command - The copy to write back
	 *
	 * @example
	 * ```ts
	 * await forward.load({ state: cache }) // a predict from `cache.rows` continues the saved sequence
	 * ```
	 */
	async load(command: LoadCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { state } = command
		const { architecture, memory } = this.#context
		for (const [index, block] of this.#attention().entries()) {
			this.#view.set(state.keys[index] ?? new Float32Array(), block.keys)
			this.#view.set(state.values[index] ?? new Float32Array(), block.values)
		}
		if (state.delta !== undefined) {
			restoreDeltaState(memory, architecture, this.#layout, state.delta)
		}
	}

	/**
	 * Drops a run of cache rows after the kept ones and moves the later rows down, turning their keys
	 * back by the dropped count.
	 *
	 * @remarks
	 * Rejects with the `UNSUPPORTED` code on a base with delta blocks, whose state cannot drop a row.
	 *
	 * @param command - The kept rows, the dropped rows, and the rows the blocks hold
	 *
	 * @example
	 * ```ts
	 * await forward.shift({ keep: 4, discard: 62, rows: 127 }) // the blocks then hold 65 rows
	 * ```
	 */
	async shift(command: ShiftCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		if (this.#mixers.has('delta')) {
			throw new LearnError(
				"A forward over delta blocks drops no cache row, since a delta block's state cannot return to an earlier row; run the cut sequence again from row 0.",
				{ code: 'UNSUPPORTED' },
			)
		}
		const { keep, discard, rows } = command
		const { groups, head } = this.#context.architecture
		const span = groups * head
		const view = this.#view
		for (const block of this.#attention()) {
			view.copyWithin(
				block.keys + keep * span,
				block.keys + (keep + discard) * span,
				block.keys + rows * span,
			)
			view.copyWithin(
				block.values + keep * span,
				block.values + (keep + discard) * span,
				block.values + rows * span,
			)
			for (let row = keep; row < rows - discard; row += 1) {
				this.#turn(block.keys + row * span, discard)
			}
		}
	}

	/**
	 * Binds or clears the active LoRA adapter on this forward without mutating base weights.
	 *
	 * @remarks
	 * Rejects with the `DESTROYED` code after `destroy`, with the `ARGUMENT` code when `scale` is
	 * non-finite, and with the `BINDING` code when the adapter does not fit the architecture.
	 *
	 * @param command - The adapter to bind (or undefined to clear) and optional scale override
	 *
	 * @example
	 * ```ts
	 * await forward.adapt({ adapter, scale: 0.5 })
	 * ```
	 */
	async adapt(command: AdaptCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		if (command.scale !== undefined && !isFiniteNumber(command.scale)) {
			throw new LearnError(
				`A forward adapter needs a finite scale; it received ${renderNumber(command.scale)}.`,
				{ code: 'ARGUMENT', context: { scale: command.scale } },
			)
		}
		if (command.adapter === undefined) {
			this.#adapter = undefined
			return
		}
		const scale = command.scale ?? command.adapter.scale
		if (!isFiniteNumber(scale)) {
			throw new LearnError(
				`A forward adapter needs a finite scale; it received ${renderNumber(scale)}.`,
				{ code: 'ARGUMENT', context: { scale } },
			)
		}
		checkAdapterBinding(command.adapter, this.#context.architecture)
		this.#adapter =
			scale === command.adapter.scale ? command.adapter : command.adapter.scaled(scale)
	}

	/**
	 * Binds or clears an immutable full-rank section patch on this forward without mutating base
	 * weights.
	 *
	 * @param command - The section patch to bind, or undefined to clear
	 */
	async section(command: SectionCommand): Promise<void> {
		checkDestroyed(this.#destroyed, 'The forward')
		if (command.patch !== undefined) {
			checkSectionBinding(command.patch, this.#context.architecture)
		}
		this.#patch = command.patch
	}

	/**
	 * Evaluates teacher-forced next-token cross-entropy loss and per-position log-probabilities over
	 * a sequence using vocabulary strip-mining (`VOCABULARY_STRIP`) without exceeding `layout.logits`.
	 *
	 * @param command - The sequence, prompt boundary, and stop check
	 * @returns Mean cross-entropy loss, scored token count, and per-position log-probabilities
	 */
	async score(command: ScoreCommand): Promise<ScoreResult> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { sequence, prompt, check } = command
		const { dimension, vocabulary, layers } = this.#context.architecture
		const { activations, normed, logits } = this.#layout
		const strict = this.#context.strict
		const totalRows = countSequenceRows(sequence)
		const count = totalRows - prompt
		const targets = new Uint32Array(count)
		let cursor = 0
		for (let idx = 0; idx < sequence.length; idx += 1) {
			const entry = sequence[idx]
			if (entry === undefined) continue
			if (typeof entry === 'number') {
				if (cursor >= prompt) targets[cursor - prompt] = entry
				cursor += 1
			} else {
				cursor += entry.grid.columns * entry.grid.rows
			}
		}
		const logprobs = new Float32Array(count)
		const lossSum = new Float64Array(1)
		const readoutPatch =
			this.#patch?.entry('output') ??
			(this.#weights.output === undefined ? this.#patch?.entry('token_embd') : undefined)
		const readout = this.#weights.output ?? this.#weights.embedding
		const { elements: blockElements, bytes: blockBytes } = GGUF_BLOCKS[readout.format]
		const rowBytes = (dimension / blockElements) * blockBytes
		const stripWidth = Math.min(VOCABULARY_STRIP, vocabulary)
		const batchSize = Math.max(1, Math.floor(vocabulary / stripWidth))
		const view = this.#view
		const passes = computeRowPasses(0, totalRows, this.#chunk ?? 64)
		for (const [start, end] of passes) {
			if (start > 0) {
				await yieldTurn()
				check()
			}
			await this.#pass(sequence, start, end, layers, check, false)
			const hitStart = Math.max(start, prompt - 1)
			const hitEnd = Math.min(end, totalRows - 1)
			if (hitEnd <= hitStart) continue
			const hitCount = hitEnd - hitStart
			this.#normalize(
				this.#weights.norm,
				hitStart - start,
				hitCount,
				this.#patch?.entry('output_norm')?.values,
			)
			for (let batch = 0; batch < hitCount; batch += batchSize) {
				const bCount = Math.min(batchSize, hitCount - batch)
				const maxVal = new Float64Array(bCount).fill(Number.NEGATIVE_INFINITY)
				const sumExp = new Float64Array(bCount)
				const targetLogit = new Float64Array(bCount)
				for (let v0 = 0; v0 < vocabulary; v0 += stripWidth) {
					const vRows = Math.min(stripWidth, vocabulary - v0)
					if (readoutPatch !== undefined) {
						applySectionMatrix(
							view,
							readoutPatch.values,
							v0,
							vRows,
							dimension,
							activations + normed + batch * dimension,
							activations + logits,
							vRows,
							bCount,
							strict,
						)
					} else {
						this.#executor.multiply({
							weight: readout.offset + v0 * rowBytes,
							format: readout.format,
							rows: vRows,
							columns: dimension,
							input: normed + batch * dimension,
							output: logits,
							stride: vRows,
							count: bCount,
						})
					}
					for (let r = 0; r < bCount; r += 1) {
						const rowOff = activations + logits + r * vRows
						const targetId = targets[hitStart + batch + r - (prompt - 1)] ?? 0
						if (targetId >= v0 && targetId < v0 + vRows) {
							targetLogit[r] = view[rowOff + (targetId - v0)] ?? 0
						}
						let stripMax = Number.NEGATIVE_INFINITY
						for (let c = 0; c < vRows; c += 1) {
							const val = view[rowOff + c] ?? 0
							if (val > stripMax) stripMax = val
						}
						const prevMax = maxVal[r] ?? Number.NEGATIVE_INFINITY
						const newMax = stripMax > prevMax ? stripMax : prevMax
						const prevSum = sumExp[r] ?? 0
						const rescaled =
							prevSum > 0 && newMax > prevMax
								? prevSum * (strict ? exponentiate(prevMax - newMax) : Math.exp(prevMax - newMax))
								: prevSum
						let sum = rescaled
						for (let c = 0; c < vRows; c += 1) {
							const diff = (view[rowOff + c] ?? 0) - newMax
							sum += strict ? exponentiate(diff) : Math.exp(diff)
						}
						maxVal[r] = newMax
						sumExp[r] = sum
					}
				}
				for (let r = 0; r < bCount; r += 1) {
					const pos = hitStart + batch + r - (prompt - 1)
					const lp = (targetLogit[r] ?? 0) - ((maxVal[r] ?? 0) + Math.log(sumExp[r] ?? 1))
					logprobs[pos] = Math.fround(lp)
					lossSum[0] = (lossSum[0] ?? 0) - lp
				}
			}
		}
		return { loss: (lossSum[0] ?? 0) / count, count, logprobs }
	}

	/**
	 * Computes mean-pooled prefix embeddings for every prefix `tokens[0..t]` at `depth` in a single
	 * causal forward pass using `Float64` running sums.
	 *
	 * @param command - The token ids, depth, and stop check
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 */
	async prefixes(command: PrefixesCommand): Promise<Float32Array<ArrayBuffer>> {
		checkDestroyed(this.#destroyed, 'The forward')
		const { tokens, depth, check } = command
		const { dimension } = this.#context.architecture
		const { activations, normed } = this.#layout
		const length = tokens.length
		const list = Array.from(tokens)
		const out = new Float32Array(length * dimension)
		const running = new Float64Array(dimension)
		const gainOverride = this.#patch?.entry('output_norm')?.values
		const view = this.#view
		const passes = computeRowPasses(0, length, this.#chunk ?? 64)
		for (const [start, end] of passes) {
			if (start > 0) {
				await yieldTurn()
				check()
			}
			await this.#pass(list, start, end, depth, check, false)
			const passCount = end - start
			this.#normalize(this.#weights.norm, 0, passCount, gainOverride)
			for (let r = 0; r < passCount; r += 1) {
				const t = start + r
				const divisor = t + 1
				const srcOff = activations + normed + r * dimension
				const dstOff = t * dimension
				for (let lane = 0; lane < dimension; lane += 1) {
					const next = (running[lane] ?? 0) + (view[srcOff + lane] ?? 0)
					running[lane] = next
					out[dstOff + lane] = next / divisor
				}
			}
		}
		return out
	}

	/** Marks the forward destroyed, so every later command rejects; a second call does nothing. */
	async destroy(): Promise<void> {
		this.#destroyed = true
	}

	// Lists the attention blocks' caches, in layer order.
	#attention(): readonly AttentionCache[] {
		return this.#layout.blocks.flatMap((block) => (block.mixer === 'attention' ? [block] : []))
	}

	// Lists the delta blocks' caches, in layer order.
	#delta(): readonly DeltaCache[] {
		return this.#layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
	}

	// Copies every delta block's window and matrices into the arrays the forward keeps for its rounds,
	// or into fresh arrays once a transfer has detached those, and names the rows the blocks have read.
	#save(past: number): DeltaState {
		const { architecture, memory } = this.#context
		const copies = this.#copies
		if (
			copies === undefined ||
			[...copies.windows, ...copies.matrices].some((copy) => copy.length === 0)
		) {
			return copyDeltaState(memory, architecture, this.#layout, past)
		}
		const view = this.#view
		const blocks = this.#delta()
		for (const [index, copy] of copies.windows.entries()) {
			const start = blocks[index]?.window ?? 0
			copy.set(view.subarray(start, start + copy.length))
		}
		for (const [index, copy] of copies.matrices.entries()) {
			const start = blocks[index]?.matrix ?? 0
			copy.set(view.subarray(start, start + copy.length))
		}
		return { past, windows: copies.windows, matrices: copies.matrices }
	}

	// Runs rows `from` to before `to` of a sequence through every block in passes of at most the
	// options' `chunk` rows, yielding and checking before each pass after the first, and returns the
	// last pass's row count, with each row's final state when `states` is `true`.
	async #forward(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		check: () => void,
		states: boolean,
	): Promise<readonly [count: number, states: readonly Float32Array[]]> {
		const rows = computeRowPasses(from, to, this.#chunk)
		const passes: Array<readonly Float32Array[]> = []
		for (const [start, end] of rows) {
			if (start > from) {
				await yieldTurn()
				check()
			}
			await this.#pass(sequence, start, end, this.#context.architecture.layers, check, false)
			passes.push(states ? this.#states(end - start) : [])
		}
		return [to - (rows.at(-1)?.[0] ?? from), passes.flat()]
	}

	// Final-normalizes the first `count` residual rows into the normed rows and returns a copy of each.
	#states(count: number): readonly Float32Array[] {
		const { dimension } = this.#context.architecture
		const normed = this.#layout.activations + this.#layout.normed
		this.#normalize(this.#weights.norm, 0, count, this.#patch?.entry('output_norm')?.values)
		return Array.from({ length: count }, (_, row) =>
			this.#view.slice(normed + row * dimension, normed + (row + 1) * dimension),
		)
	}

	// Turns the rotary elements of each key head of one cache row back by `count` positions, each pair
	// by the angle the rotary table holds for that count, and a pair of the fourth axis not at all.
	#turn(offset: number, count: number): void {
		const { family, groups, head, rotary } = this.#context.architecture
		const { interleaved } = ARCHITECTURE_FAMILIES[family]
		const half = rotary / 2
		const view = this.#view
		const table = this.#rotary
		for (let index = 0; index < groups * half; index += 1) {
			const pair = index % half
			const value = (this.#axes[pair] ?? 3) === 3 ? 0 : count
			const angle = 2 * (value * half + pair)
			const cosine = table[angle] ?? 0
			const sine = table[angle + 1] ?? 0
			const start = offset + Math.floor(index / half) * head + (interleaved ? 2 * pair : pair)
			const partner = interleaved ? start + 1 : start + half
			const first = view[start] ?? 0
			const second = view[partner] ?? 0
			view[start] = first * cosine + second * sine
			view[partner] = second * cosine - first * sine
		}
	}

	// Runs rows `from` to before `to` of a sequence through `depth` blocks in one pass, yielding and
	// checking between blocks; a pass from position 0 clears each block before it runs.
	async #pass(
		sequence: readonly SequenceEntry[],
		from: number,
		to: number,
		depth: number,
		check: () => void,
		keep: boolean,
	): Promise<void> {
		const { dimension } = this.#context.architecture
		const count = to - from
		const residual = this.#layout.activations + this.#layout.residual
		writeSequenceRows(
			this.#context.memory,
			this.#weights.embedding,
			dimension,
			sequence,
			from,
			to,
			residual,
			this.#patch?.entry('token_embd')?.values,
		)
		const positions = computeRotarySlice(sequence, from, to)
		for (const [layer, block] of this.#weights.blocks.slice(0, depth).entries()) {
			if (layer > 0) {
				await yieldTurn()
				check()
			}
			const mixer = this.#mixers.get(block.mixer)
			if (mixer === undefined) {
				throw new LearnError(`The forward holds no ${block.mixer} mixer for block ${layer}.`, {
					code: 'ARGUMENT',
					context: { layer },
				})
			}
			if (from === 0) mixer.clear(layer)
			mixer.mix(layer, count, from, positions, keep, this.#adapter, this.#patch)
			this.#add(count)
			this.#feed(layer, block, count)
		}
	}

	// Runs one block's feed-forward half: normalize, project to gate and up, gate, project down, add.
	#feed(layer: number, block: BlockLayout, count: number): void {
		const { dimension, width } = this.#context.architecture
		const { activations, normed, gated, product } = this.#layout
		const strict = this.#context.strict
		const ffnNormPatch =
			this.#patch?.entry('ffn_norm', layer) ?? this.#patch?.entry('post_attention_norm', layer)
		this.#normalize(block.feedforward, 0, count, ffnNormPatch?.values)
		const gatePatch = this.#patch?.entry('ffn_gate', layer)
		const upPatch = this.#patch?.entry('ffn_up', layer)
		if (gatePatch === undefined || upPatch === undefined) {
			for (const command of buildRunCommands(
				block.gate,
				dimension,
				normed,
				gated,
				2 * width,
				count,
			)) {
				this.#executor.multiply(command)
			}
		}
		if (gatePatch !== undefined) {
			applySectionMatrix(
				this.#view,
				gatePatch.values,
				0,
				gatePatch.rows,
				dimension,
				activations + normed,
				activations + gated,
				2 * width,
				count,
				strict,
			)
		}
		if (upPatch !== undefined) {
			applySectionMatrix(
				this.#view,
				upPatch.values,
				0,
				upPatch.rows,
				dimension,
				activations + normed,
				activations + gated + width,
				2 * width,
				count,
				strict,
			)
		}
		applyLayerAdapters(
			this.#view,
			this.#adapter,
			layer,
			[
				['ffn_gate', activations + normed, activations + gated, 2 * width],
				['ffn_up', activations + normed, activations + gated + width, 2 * width],
			],
			count,
			strict,
		)
		this.#executor.gate({ input: gated, output: product, width, count })
		const downPatch = this.#patch?.entry('ffn_down', layer)
		if (downPatch !== undefined) {
			applySectionMatrix(
				this.#view,
				downPatch.values,
				0,
				downPatch.rows,
				width,
				activations + product,
				activations + normed,
				dimension,
				count,
				strict,
			)
		} else {
			for (const command of buildRunCommands(
				[block.down],
				width,
				product,
				normed,
				dimension,
				count,
			)) {
				this.#executor.multiply(command)
			}
		}
		applyLayerAdapters(
			this.#view,
			this.#adapter,
			layer,
			[['ffn_down', activations + product, activations + normed, dimension]],
			count,
			strict,
		)
		this.#add(count)
	}

	// Writes `count` residual rows from row `first`, RMS-normalized and scaled by the gain at a byte
	// offset (or an out-of-band gain override), into the normed rows from row 0.
	#normalize(gain: number, first: number, count: number, override?: Float32Array): void {
		const { dimension, epsilon } = this.#context.architecture
		const { activations, residual, normed } = this.#layout
		const source = activations + residual + first * dimension
		const target = activations + normed
		if (override !== undefined) {
			const view = this.#view
			for (let row = 0; row < count; row += 1) {
				const src = source + row * dimension
				const dst = target + row * dimension
				const scale = computeRowScale(view, src, dimension, epsilon)
				for (let lane = 0; lane < dimension; lane += 1) {
					view[dst + lane] = (override[lane] ?? 0) * (view[src + lane] ?? 0) * scale
				}
			}
			return
		}
		if (this.#executor.normalize !== undefined) {
			this.#executor.normalize({ gain, source, target, rows: count, width: dimension, epsilon })
			return
		}
		writeNormedRows(this.#view, gain / 4, source, target, count, dimension, epsilon)
	}

	// Adds each token's normed row, which holds a projection's output, into its residual row.
	#add(count: number): void {
		const length = count * this.#context.architecture.dimension
		const residual = this.#layout.activations + this.#layout.residual
		const normed = this.#layout.activations + this.#layout.normed
		if (this.#executor.add !== undefined) {
			this.#executor.add({ base: residual, source: normed, length })
			return
		}
		const view = this.#view
		for (let index = 0; index < length; index += 1) {
			view[residual + index] = (view[residual + index] ?? 0) + (view[normed + index] ?? 0)
		}
	}

	// Averages the tokens' final-normalized residual rows, each rounded to single precision first.
	#pool(count: number): Float32Array<ArrayBuffer> {
		const { dimension, epsilon } = this.#context.architecture
		const view = this.#view
		const source = this.#layout.activations + this.#layout.residual
		const override = this.#patch?.entry('output_norm')?.values
		const gain = this.#weights.norm / 4
		const scales = Array.from({ length: count }, (_, token) =>
			computeRowScale(view, source + token * dimension, dimension, epsilon),
		)
		return Float32Array.from({ length: dimension }, (_, lane) => {
			const weight = override === undefined ? (view[gain + lane] ?? 0) : (override[lane] ?? 0)
			let sum = 0
			for (let token = 0; token < count; token += 1) {
				sum += Math.fround(
					weight * (view[source + token * dimension + lane] ?? 0) * (scales[token] ?? 0),
				)
			}
			return sum / count
		})
	}

	// Final-normalizes the last of `count` residual rows into the first normed row, multiplies it by
	// the output projection (untied `output.weight` or tied `token_embd.weight`, respecting any active
	// section patch) into the logits row, and returns a copy of that row.
	#project(count: number): Float32Array<ArrayBuffer> {
		const { dimension, vocabulary } = this.#context.architecture
		const { activations, normed, logits } = this.#layout
		this.#normalize(this.#weights.norm, count - 1, 1, this.#patch?.entry('output_norm')?.values)
		const readoutPatch =
			this.#patch?.entry('output') ??
			(this.#weights.output === undefined ? this.#patch?.entry('token_embd') : undefined)
		if (readoutPatch !== undefined) {
			applySectionMatrix(
				this.#view,
				readoutPatch.values,
				0,
				vocabulary,
				dimension,
				activations + normed,
				activations + logits,
				vocabulary,
				1,
				this.#context.strict,
			)
		} else {
			const readout = this.#weights.output ?? this.#weights.embedding
			for (const command of buildRunCommands([readout], dimension, normed, logits, vocabulary, 1)) {
				this.#executor.multiply(command)
			}
		}
		return this.#view.slice(activations + logits, activations + logits + vocabulary)
	}

	// Final-normalizes the first `count` residual rows into the round's state rows, multiplies them by
	// the output projection into the round's logits rows, and returns a copy of each row.
	#gather(count: number): ForwardResult {
		const { dimension, vocabulary } = this.#context.architecture
		const { activations, normed } = this.#layout
		const states = this.#round.states / 4
		const logits = this.#round.logits / 4
		const view = this.#view
		this.#normalize(this.#weights.norm, 0, count, this.#patch?.entry('output_norm')?.values)
		view.copyWithin(states, activations + normed, activations + normed + count * dimension)
		const readoutPatch =
			this.#patch?.entry('output') ??
			(this.#weights.output === undefined ? this.#patch?.entry('token_embd') : undefined)
		if (readoutPatch !== undefined) {
			applySectionMatrix(
				view,
				readoutPatch.values,
				0,
				vocabulary,
				dimension,
				activations + normed,
				logits,
				vocabulary,
				count,
				this.#context.strict,
			)
		} else {
			const readout = this.#weights.output ?? this.#weights.embedding
			for (const command of buildRunCommands(
				[readout],
				dimension,
				normed,
				logits - activations,
				vocabulary,
				count,
			)) {
				this.#executor.multiply(command)
			}
		}
		return {
			states: Array.from({ length: count }, (_, row) =>
				view.slice(states + row * dimension, states + (row + 1) * dimension),
			),
			logits: Array.from({ length: count }, (_, row) =>
				view.slice(logits + row * vocabulary, logits + (row + 1) * vocabulary),
			),
		}
	}
}
