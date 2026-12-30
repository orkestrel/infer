import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	MaskFrame,
	MaskThread,
	SchemaGrammar,
	SchemaMaskInterface,
	SchemaMaskOptions,
	SchemaMaskState,
	SchemaNode,
	TokenizerInterface,
} from '../types.js'
import {
	attempt,
	defaultOption,
	isBoolean,
	isNonNegativeInteger,
	isNumber,
	isObject,
	isSafeInteger,
	optionalOption,
	optionFaultToError,
	parseJSON,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { SCHEMA_FORCE_LIMIT, SCHEMA_SPACE_LIMIT, UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import {
	compareTokenBytes,
	computeCommonPrefixBytes,
	computeMaskLength,
	matchesElements,
	matchesHexDigit,
	matchesJSONSpace,
	renderMaskFrameKey,
} from '../helpers.js'
import { parseUTF8Lead } from '../parsers.js'
import { isPositiveInteger, isSchemaGrammar, isSchemaMaskState } from '../validators.js'

/**
 * Enforces a compiled JSON Schema grammar over next-token logits, lazily caching `Uint32Array`
 * valid-token bitmasks per grammar state across byte-level BPE pieces and split multi-byte UTF-8
 * sequences.
 *
 * @remarks
 * Operates at the UTF-8 byte level over `tokenizer.bytes(id)`, grouping vocabulary tokens by first
 * byte so each unseen grammar state inspects only tokens whose opening byte is valid. Unbounded
 * JSON string interior and closing-suffix classes are indexed lazily per `(tokenizer, vocabulary)`
 * and ORed in word time with exact prefix/suffix validation. Every token in `tokenizer.specials`
 * outside `tokenizer.ends` is excluded from indexing, forced prefixes, and grammar transitions.
 * Non-accepting states mask every token in `tokenizer.ends` to `-Infinity`; accepting root completion
 * states admit `tokenizer.ends` and mask trailing non-end tokens. Construction refuses an invalid
 * grammar or non-positive vocabulary size with the `ARGUMENT` code.
 *
 * An object holds its declared keys in the grammar's order. A required key cannot be left out, an
 * optional key can be left out in its place and cannot follow a later key, and a key that
 * `additionalProperties` admits follows every declared key. While a declared required key is due, a
 * declared key takes its plain `JSON.stringify` spelling.
 *
 * `SchemaMask` is stateless (`clear()` returns an immutable initial state), so callers enforcing
 * fixed schemas across requests can pre-compile and reuse one `SchemaMask` instance rather than
 * constructing per request. Vocabulary indices, lazy string primitive bitsets, and resolved bitmask
 * and forced-token maps are shared automatically across instances bound to the same
 * `(tokenizer, grammar, vocabulary, compact)` through `WeakMap` caches.
 *
 * @example
 * ```ts
 * const grammar = compileSchemaGrammar({ type: 'boolean' })
 * const mask = new SchemaMask({ grammar, tokenizer })
 * const state = mask.clear()
 * mask.mask(state, logits)
 * ```
 */
export class SchemaMask implements SchemaMaskInterface {
	static readonly #decoder = new TextDecoder()
	static readonly #fatalDecoder = new TextDecoder('utf-8', { fatal: true })
	static readonly #vocabularyCache = new WeakMap<
		TokenizerInterface,
		Map<
			number,
			{
				readonly pieces: ReadonlyArray<Uint8Array | undefined>
				readonly sortedPieces: ReadonlyArray<{
					readonly bytes: Uint8Array
					readonly ids: readonly number[]
				}>
				readonly lcp: Uint32Array<ArrayBuffer>
				readonly hasLargeExpToken: boolean
				readonly byteTokens: Int32Array<ArrayBuffer>
				readonly byteEnd: Uint32Array<ArrayBuffer>
				readonly stringCache: Map<
					string,
					{
						readonly interiorBits: Uint32Array<ArrayBuffer>
						readonly interiorByUnits: ReadonlyArray<{
							readonly units: number
							readonly ids: readonly number[]
						}>
						readonly boundedInteriorCache: Map<number, Uint32Array<ArrayBuffer>>
						readonly freeStringBits: Uint32Array<ArrayBuffer>
						readonly emptySuffixClosing: ReadonlyArray<{
							readonly prefixChars: number
							readonly ids: readonly number[]
						}>
						readonly closingSuffixes: ReadonlyArray<{
							readonly bytes: Uint8Array
							readonly allIds: readonly number[]
							readonly byChars: ReadonlyArray<{
								readonly prefixChars: number
								readonly ids: readonly number[]
							}>
						}>
						readonly closingSuffixLcp: Uint32Array<ArrayBuffer>
						readonly closingSuffixByteEnd: Uint32Array<ArrayBuffer>
						readonly closingPieces: ReadonlyArray<{
							readonly bytes: Uint8Array
							readonly ids: readonly number[]
						}>
						readonly closingPieceLcp: Uint32Array<ArrayBuffer>
						readonly closingPieceByteEnd: Uint32Array<ArrayBuffer>
						readonly maxStringUnits: number
					}
				>
			}
		>
	>()
	static readonly #maskCache = new WeakMap<
		TokenizerInterface,
		WeakMap<
			SchemaGrammar,
			Map<
				string,
				{
					readonly bitmasks: Map<string, Uint32Array>
					readonly forced: Map<string, readonly number[] | undefined>
				}
			>
		>
	>()
	readonly #grammar: SchemaGrammar
	readonly #tokenizer: TokenizerInterface
	readonly #forcedEnabled: boolean
	readonly #compact: boolean
	readonly #spaceLimit: number
	readonly #ends: readonly number[]
	readonly #endsSet: ReadonlySet<number>
	readonly #specials: ReadonlySet<number>
	readonly #prefix: number | undefined
	readonly #nullBytes: Uint8Array
	readonly #trueBytes: Uint8Array
	readonly #falseBytes: Uint8Array
	readonly #initial: SchemaMaskState
	readonly #done: SchemaMaskState
	#cache: Map<string, Uint32Array> = new Map()
	#forced: Map<string, readonly number[] | undefined> = new Map()
	#vocabulary = 0
	#pieces: ReadonlyArray<Uint8Array | undefined> = []
	#sortedPieces: ReadonlyArray<{
		readonly bytes: Uint8Array
		readonly ids: readonly number[]
	}> = []
	#lcp = new Uint32Array(0)
	#hasLargeExpToken = false
	#byteTokens = new Int32Array(256).fill(-1)
	#byteEnd = new Uint32Array(256)
	#stringCache: Map<
		string,
		{
			readonly interiorBits: Uint32Array<ArrayBuffer>
			readonly interiorByUnits: ReadonlyArray<{
				readonly units: number
				readonly ids: readonly number[]
			}>
			readonly boundedInteriorCache: Map<number, Uint32Array<ArrayBuffer>>
			readonly freeStringBits: Uint32Array<ArrayBuffer>
			readonly emptySuffixClosing: ReadonlyArray<{
				readonly prefixChars: number
				readonly ids: readonly number[]
			}>
			readonly closingSuffixes: ReadonlyArray<{
				readonly bytes: Uint8Array
				readonly allIds: readonly number[]
				readonly byChars: ReadonlyArray<{
					readonly prefixChars: number
					readonly ids: readonly number[]
				}>
			}>
			readonly closingSuffixLcp: Uint32Array<ArrayBuffer>
			readonly closingSuffixByteEnd: Uint32Array<ArrayBuffer>
			readonly closingPieces: ReadonlyArray<{
				readonly bytes: Uint8Array
				readonly ids: readonly number[]
			}>
			readonly closingPieceLcp: Uint32Array<ArrayBuffer>
			readonly closingPieceByteEnd: Uint32Array<ArrayBuffer>
			readonly maxStringUnits: number
		}
	> = new Map()

	/**
	 * Creates a schema mask bound to a compiled grammar and tokenizer.
	 *
	 * @param options - The compiled grammar, tokenizer, and optional vocabulary size
	 */
	constructor(options: SchemaMaskOptions) {
		const resolved = resolveOptions(
			options,
			{
				grammar: requiredOption(isSchemaGrammar),
				tokenizer: requiredOption(
					(value): value is TokenizerInterface =>
						isObject(value) && 'ends' in value && 'specials' in value && 'bytes' in value,
				),
				vocabulary: optionalOption(isNumber),
				forced: defaultOption(isBoolean, true),
				compact: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<SchemaMaskOptions>,
			{
				door: 'SchemaMask',
				refuse: (fault) => {
					if (fault.key === 'grammar') {
						return new InferError('A schema mask requires a compiled SchemaGrammar.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.key === 'vocabulary') {
						return new InferError(
							`A schema mask requires a positive integer vocabulary size; it received ${String(fault.received)}.`,
							{ code: 'ARGUMENT', context: { vocabulary: fault.received } },
						)
					}
					const cause = optionFaultToError(fault, 'SchemaMask')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.vocabulary !== undefined && !isPositiveInteger(candidate.vocabulary)) {
						throw new InferError(
							`A schema mask requires a positive integer vocabulary size; it received ${String(candidate.vocabulary)}.`,
							{ code: 'ARGUMENT', context: { vocabulary: candidate.vocabulary } },
						)
					}
				},
			},
		)
		this.#grammar = resolved.grammar
		this.#tokenizer = resolved.tokenizer
		this.#forcedEnabled = resolved.forced
		this.#compact = resolved.compact
		this.#spaceLimit = resolved.compact ? 0 : SCHEMA_SPACE_LIMIT
		this.#ends = [...resolved.tokenizer.ends]
		this.#endsSet = new Set(resolved.tokenizer.ends)
		this.#specials = resolved.tokenizer.specials
		const empty = attempt(() => resolved.tokenizer.encode(''))
		this.#prefix = empty.success && empty.value.length === 1 ? empty.value[0] : undefined
		this.#nullBytes = UTF8_ENCODER.encode('null')
		this.#trueBytes = UTF8_ENCODER.encode('true')
		this.#falseBytes = UTF8_ENCODER.encode('false')
		const rootFrame: MaskFrame = { phase: 'value', node: this.#grammar.root, spaces: 0 }
		this.#initial = this.#buildState([this.#buildThread([rootFrame])])
		this.#done = Object.freeze({
			key: 'done',
			accepted: true,
			free: false,
			threads: Object.freeze([]),
		})
		this.#bindSharedCaches(0)
		if (resolved.vocabulary !== undefined) {
			this.#indexVocabulary(resolved.vocabulary)
		}
	}

	get grammar(): SchemaGrammar {
		return this.#grammar
	}

	/** True if `force` emits BPE-safe deterministic token runs; false if forcing is disabled. */
	get forced(): boolean {
		return this.#forcedEnabled
	}

	/** True if structural JSON whitespace outside strings is disallowed; false otherwise. */
	get compact(): boolean {
		return this.#compact
	}

	/**
	 * Returns a fresh initial mask state positioned before the root JSON value.
	 *
	 * @returns The initial immutable mask state
	 */
	clear(): SchemaMaskState {
		return this.#initial
	}

	/**
	 * Checks whether the grammar state represents a complete valid JSON document.
	 *
	 * @param state - The grammar state to inspect
	 * @returns True if end-of-generation is admitted in this state; false otherwise
	 */
	accepts(state: SchemaMaskState): boolean {
		if (!isSchemaMaskState(state)) {
			throw new InferError('A schema mask requires a valid SchemaMaskState.', { code: 'ARGUMENT' })
		}
		return state.accepted
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * the given grammar state.
	 *
	 * @param state - The current grammar state
	 * @param vocabulary - The model's vocabulary size
	 * @returns A fresh allowed-token bitset, or undefined when unavailable
	 */
	bitset(state: SchemaMaskState, vocabulary: number): Uint32Array | undefined {
		if (!isSchemaMaskState(state)) {
			throw new InferError('A schema mask requires a valid SchemaMaskState.', { code: 'ARGUMENT' })
		}
		if (!isNonNegativeInteger(vocabulary) || !isSafeInteger(vocabulary)) {
			throw new InferError(
				`A schema mask bitset requires a non-negative safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		if (vocabulary === 0) return new Uint32Array(0)
		return new Uint32Array(this.#resolveBitmask(state, vocabulary))
	}

	/**
	 * Masks every disallowed token logit to `-Infinity` in place for the given grammar state.
	 *
	 * @param state - The current grammar state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: SchemaMaskState, logits: Float32Array): void {
		if (!isSchemaMaskState(state)) {
			throw new InferError('A schema mask requires a valid SchemaMaskState.', { code: 'ARGUMENT' })
		}
		if (logits.length === 0) return
		const bitmask = this.#resolveBitmask(state, logits.length)
		for (let wordIndex = 0; wordIndex < bitmask.length; wordIndex += 1) {
			const word = bitmask[wordIndex] ?? 0
			if (word === 0xffffffff) continue
			const base = wordIndex * 32
			const limit = Math.min(logits.length, base + 32)
			if (word === 0) {
				for (let id = base; id < limit; id += 1) {
					logits[id] = Number.NEGATIVE_INFINITY
				}
				continue
			}
			for (let id = base; id < limit; id += 1) {
				if ((word & (1 << (id - base))) === 0) {
					logits[id] = Number.NEGATIVE_INFINITY
				}
			}
		}
	}

	// Returns the cached allowed-token bitset for `state` at `vocabulary`, indexing if needed.
	#resolveBitmask(state: SchemaMaskState, vocabulary: number): Uint32Array {
		if (this.#vocabulary !== vocabulary) {
			this.#indexVocabulary(vocabulary)
		}
		const cacheKey = this.#bitmaskCacheKey(state)
		const cached = this.#cache.get(cacheKey)
		if (cached !== undefined) {
			this.#cache.delete(cacheKey)
			this.#cache.set(cacheKey, cached)
			return cached
		}
		const bitmask = this.#computeBitmask(state)
		if (this.#cache.size >= 256) {
			const oldest = this.#cache.keys().next()
			if (oldest.done !== true && oldest.value !== undefined) {
				this.#cache.delete(oldest.value)
			}
		}
		this.#cache.set(cacheKey, bitmask)
		return bitmask
	}

	/**
	 * Advances a grammar state by one emitted token id, refusing disallowed tokens with `ARGUMENT`.
	 *
	 * @param state - The current grammar state
	 * @param token - The emitted token id
	 * @returns The next immutable grammar state
	 */
	advance(state: SchemaMaskState, token: number): SchemaMaskState {
		if (!isSchemaMaskState(state)) {
			throw new InferError('A schema mask requires a valid SchemaMaskState.', { code: 'ARGUMENT' })
		}
		if (this.#endsSet.has(token)) {
			if (!state.accepted) {
				throw new InferError(
					`Token ${token} is an end-of-generation token disallowed in non-accepting grammar state ${JSON.stringify(state.key)}.`,
					{ code: 'ARGUMENT', context: { token, state: state.key } },
				)
			}
			return this.#done
		}
		if (this.#specials.has(token)) {
			throw new InferError(
				`Token ${String(token)} is a special token disallowed in grammar state ${JSON.stringify(state.key)}.`,
				{ code: 'ARGUMENT', context: { token, state: state.key } },
			)
		}
		const bytes = this.#readTokenBytes(token)
		if (bytes === undefined || bytes.length === 0) {
			throw new InferError(
				`Token ${String(token)} carries no content bytes admitted in grammar state ${JSON.stringify(state.key)}.`,
				{ code: 'ARGUMENT', context: { token, state: state.key } },
			)
		}
		const next = this.#stepBytes(state.threads, bytes)
		if (next.length === 0) {
			throw new InferError(
				`Token ${token} is disallowed in grammar state ${JSON.stringify(state.key)}.`,
				{ code: 'ARGUMENT', context: { token, state: state.key } },
			)
		}
		return this.#buildState(next)
	}

	/**
	 * Returns BPE-safe deterministic forced token ids implied by the current grammar state, failing
	 * closed to `undefined` when `forced` is `false`, when a non-terminal run cannot be verified
	 * because the vocabulary is unindexed, or when an admitted vocabulary token merges across the
	 * forced boundary.
	 *
	 * @param state - The grammar state to inspect
	 * @returns BPE-safe deterministic forced token ids, or undefined when sampling must choose
	 */
	force(state: SchemaMaskState): readonly number[] | undefined {
		if (!isSchemaMaskState(state)) {
			throw new InferError('A schema mask requires a valid SchemaMaskState.', { code: 'ARGUMENT' })
		}
		if (!this.#forcedEnabled || state.threads.length === 0) return undefined
		if (this.#forced.has(state.key)) {
			const cached = this.#forced.get(state.key)
			this.#forced.delete(state.key)
			this.#forced.set(state.key, cached)
			return cached
		}
		const sim = { current: state }
		const collected: number[] = []
		const simStates: SchemaMaskState[] = [state]
		for (
			let step = 0;
			step < SCHEMA_FORCE_LIMIT && collected.length < SCHEMA_FORCE_LIMIT;
			step += 1
		) {
			const chunk = this.#nextForcedBytes(sim.current)
			if (chunk === undefined || chunk.length === 0) break
			const [advanced, ok] = this.#advanceForcedChunk(sim.current, chunk, collected, simStates)
			sim.current = advanced
			if (!ok) break
		}
		const result = this.#encodeForcedBytes(collected, sim.current, simStates)
		if (this.#forced.size >= 512) {
			const oldest = this.#forced.keys().next()
			if (oldest.done !== true && oldest.value !== undefined) {
				this.#forced.delete(oldest.value)
			}
		}
		this.#forced.set(state.key, result)
		return result
	}

	// Binds instance bitmask and forced caches to the WeakMap entry shared across (tokenizer, grammar, vocabulary, compact).
	#bindSharedCaches(vocabulary: number): void {
		const existingByTokenizer = SchemaMask.#maskCache.get(this.#tokenizer)
		const byGrammar = existingByTokenizer ?? new WeakMap()
		if (existingByTokenizer === undefined) {
			SchemaMask.#maskCache.set(this.#tokenizer, byGrammar)
		}
		const existingByGrammar = byGrammar.get(this.#grammar)
		const byVocab = existingByGrammar ?? new Map()
		if (existingByGrammar === undefined) {
			byGrammar.set(this.#grammar, byVocab)
		}
		const cacheSlot = `${vocabulary}:${this.#compact ? '1' : '0'}`
		const existingEntry = byVocab.get(cacheSlot)
		if (existingEntry !== undefined) {
			this.#cache = existingEntry.bitmasks
			this.#forced = existingEntry.forced
			return
		}
		const created = Object.freeze({
			bitmasks: new Map<string, Uint32Array>(),
			forced: new Map<string, readonly number[] | undefined>(),
		})
		byVocab.set(cacheSlot, created)
		this.#cache = created.bitmasks
		this.#forced = created.forced
	}

	// Builds cached token byte pieces and UTF-8 byte-sorted LCP index for a vocabulary size.
	#indexVocabulary(vocabulary: number): void {
		this.#bindSharedCaches(vocabulary)
		this.#vocabulary = vocabulary
		this.#pieces = []
		const cached = SchemaMask.#vocabularyCache.get(this.#tokenizer)?.get(vocabulary)
		if (cached !== undefined) {
			this.#pieces = cached.pieces
			this.#sortedPieces = cached.sortedPieces
			this.#lcp = cached.lcp
			this.#hasLargeExpToken = cached.hasLargeExpToken
			this.#byteTokens = cached.byteTokens
			this.#byteEnd = cached.byteEnd
			this.#stringCache = cached.stringCache
			return
		}
		const pieces: Array<Uint8Array | undefined> = Array.from(
			{ length: vocabulary },
			() => undefined,
		)
		const byText = new Map<string, { readonly bytes: Uint8Array; readonly ids: number[] }>()
		const byteTokens = new Int32Array(256).fill(-1)
		const largeExpPattern = /[eE]\+?0*(?:2[89][0-9]|[3-9][0-9]{2}|[1-9][0-9]{3})/u
		const flags = { hasLargeExp: false }
		for (let id = 0; id < vocabulary; id += 1) {
			if (this.#endsSet.has(id) || this.#specials.has(id)) continue
			const bytes = this.#readTokenBytes(id)
			if (bytes === undefined || bytes.length === 0) continue
			pieces[id] = bytes
			let rawKey = ''
			let hasExp = false
			for (let index = 0; index < bytes.length; index += 1) {
				const byte = bytes[index] ?? 0
				if (byte === 0x65 || byte === 0x45) hasExp = true
				rawKey += String.fromCharCode(byte)
			}
			if (!flags.hasLargeExp && hasExp && largeExpPattern.test(rawKey)) {
				flags.hasLargeExp = true
			}
			const group = byText.get(rawKey)
			if (group === undefined) {
				byText.set(rawKey, { bytes, ids: [id] })
			} else {
				group.ids.push(id)
			}
			const lead = bytes[0]
			if (lead !== undefined && bytes.length === 1 && byteTokens[lead] === -1) {
				byteTokens[lead] = id
			}
		}
		const sorted = Object.freeze(
			Array.from(byText.values())
				.sort((a, b) => compareTokenBytes(a.bytes, b.bytes))
				.map((entry) => Object.freeze({ bytes: entry.bytes, ids: Object.freeze(entry.ids) })),
		)
		const lcp = this.#buildLcp(sorted)
		const byteEnd = this.#buildByteEnd(sorted)
		const stringCache = new Map()
		const frozenPieces = Object.freeze(pieces)
		const existing = SchemaMask.#vocabularyCache.get(this.#tokenizer)
		const bySize = existing ?? new Map()
		if (existing === undefined) {
			SchemaMask.#vocabularyCache.set(this.#tokenizer, bySize)
		}
		bySize.set(
			vocabulary,
			Object.freeze({
				pieces: frozenPieces,
				sortedPieces: sorted,
				lcp,
				hasLargeExpToken: flags.hasLargeExp,
				byteTokens,
				byteEnd,
				stringCache,
			}),
		)
		this.#pieces = frozenPieces
		this.#sortedPieces = sorted
		this.#lcp = lcp
		this.#hasLargeExpToken = flags.hasLargeExp
		this.#byteTokens = byteTokens
		this.#byteEnd = byteEnd
		this.#stringCache = stringCache
	}

	// Reads one token's UTF-8 bytes from cache or tokenizer, returning undefined when out of range.
	#readTokenBytes(token: number): Uint8Array | undefined {
		if (Number.isInteger(token) && token >= 0 && token < this.#pieces.length) {
			const cached = this.#pieces[token]
			if (cached !== undefined) return cached
		}
		const result = attempt(() => this.#tokenizer.bytes(token))
		return result.success ? result.value : undefined
	}

	// Computes the Uint32Array valid-token bitmask using lazy string bitsets and byte-sorted LCP scans.
	#computeBitmask(state: SchemaMaskState): Uint32Array {
		const words = new Uint32Array(Math.ceil(this.#vocabulary / 32))
		if (state.accepted) {
			for (const endId of this.#ends) {
				if (endId >= 0 && endId < this.#vocabulary) {
					const wordIndex = endId >>> 5
					words[wordIndex] = (words[wordIndex] ?? 0) | (1 << (endId & 31))
				}
			}
		}
		if (state.threads.length === 0) return words
		const needsStringIndex = state.threads.some((thread) => {
			const top = thread.frames[thread.frames.length - 1]
			return (
				top !== undefined &&
				((top.phase === 'string' && top.escape === 0 && top.owed === 0) ||
					(top.phase === 'openKey' && top.escape === 0 && top.owed === 0) ||
					(top.phase === 'unique' && top.escape === 0 && top.owed === 0))
			)
		})
		const stringIndex = needsStringIndex ? this.#resolveStringIndex() : undefined
		const stringThreads: MaskThread[] = []
		const openKeyThreads: MaskThread[] = []
		const uniqueThreads: MaskThread[] = []
		const generalThreads: MaskThread[] = []
		for (const thread of state.threads) {
			const top = thread.frames[thread.frames.length - 1]
			if (
				top !== undefined &&
				stringIndex !== undefined &&
				top.phase === 'string' &&
				top.escape === 0 &&
				top.owed === 0
			) {
				stringThreads.push(thread)
			} else if (
				top !== undefined &&
				stringIndex !== undefined &&
				top.phase === 'openKey' &&
				top.escape === 0 &&
				top.owed === 0
			) {
				openKeyThreads.push(thread)
			} else if (
				top !== undefined &&
				stringIndex !== undefined &&
				top.phase === 'unique' &&
				top.escape === 0 &&
				top.owed === 0
			) {
				uniqueThreads.push(thread)
			} else {
				generalThreads.push(thread)
			}
		}
		if (stringIndex !== undefined) {
			for (const thread of stringThreads) {
				this.#applyStringThreadBitmask(words, thread, stringIndex)
			}
			for (const thread of openKeyThreads) {
				const top = thread.frames[thread.frames.length - 1]
				const parent = thread.frames[thread.frames.length - 2]
				const rawNode =
					top !== undefined && top.phase === 'openKey' && top.node !== -1
						? this.#grammar.nodes[top.node]
						: undefined
				const namesMax =
					rawNode !== undefined && rawNode.form === 'object' ? rawNode.names?.max : undefined
				if (namesMax === undefined || top === undefined || top.phase !== 'openKey') {
					this.#orWords(words, stringIndex.interiorBits)
				} else {
					const left = namesMax - SchemaMask.#measureOpenKeyUnits(top.raw)
					if (left < 0) continue
					if (
						parent !== undefined &&
						parent.phase === 'object' &&
						rawNode !== undefined &&
						rawNode.form === 'object' &&
						this.#hasBlockedPrefix(rawNode, parent, top.raw, namesMax)
					) {
						this.#scanLcpPieces(words, [thread], this.#sortedPieces, this.#lcp, this.#byteEnd)
						continue
					}
					if (left >= stringIndex.maxStringUnits) {
						this.#orWords(words, stringIndex.interiorBits)
					} else if (left > 0) {
						this.#orWords(words, this.#resolveBoundedInteriorBits(stringIndex, left))
					}
				}
				this.#scanLcpPieces(
					words,
					[thread],
					stringIndex.closingPieces,
					stringIndex.closingPieceLcp,
					stringIndex.closingPieceByteEnd,
				)
			}
			for (const thread of uniqueThreads) {
				const top = thread.frames[thread.frames.length - 1]
				const parent = thread.frames[thread.frames.length - 2]
				if (top === undefined || top.phase !== 'unique' || parent?.phase !== 'array') {
					continue
				}
				const seen = parent.seen ?? []
				const left = top.max - SchemaMask.#measureOpenKeyUnits(top.raw)
				if (left < 0) continue
				if (this.#hasBlockedUniquePrefix(seen, top.raw, top.max)) {
					this.#scanLcpPieces(words, [thread], this.#sortedPieces, this.#lcp, this.#byteEnd)
					continue
				}
				if (left >= stringIndex.maxStringUnits) {
					this.#orWords(words, stringIndex.interiorBits)
				} else if (left > 0) {
					this.#orWords(words, this.#resolveBoundedInteriorBits(stringIndex, left))
				}
				this.#scanLcpPieces(
					words,
					[thread],
					stringIndex.closingPieces,
					stringIndex.closingPieceLcp,
					stringIndex.closingPieceByteEnd,
				)
			}
		}
		if (generalThreads.length > 0) {
			this.#scanLcpPieces(words, generalThreads, this.#sortedPieces, this.#lcp, this.#byteEnd)
		}
		return words
	}

	// Lazily classifies sorted pieces once per (tokenizer, vocabulary) for primitive string and openKey fast paths.
	#resolveStringIndex(): {
		readonly interiorBits: Uint32Array<ArrayBuffer>
		readonly interiorByUnits: ReadonlyArray<{
			readonly units: number
			readonly ids: readonly number[]
		}>
		readonly boundedInteriorCache: Map<number, Uint32Array<ArrayBuffer>>
		readonly freeStringBits: Uint32Array<ArrayBuffer>
		readonly emptySuffixClosing: ReadonlyArray<{
			readonly prefixChars: number
			readonly ids: readonly number[]
		}>
		readonly closingSuffixes: ReadonlyArray<{
			readonly bytes: Uint8Array
			readonly allIds: readonly number[]
			readonly byChars: ReadonlyArray<{
				readonly prefixChars: number
				readonly ids: readonly number[]
			}>
		}>
		readonly closingSuffixLcp: Uint32Array<ArrayBuffer>
		readonly closingSuffixByteEnd: Uint32Array<ArrayBuffer>
		readonly closingPieces: ReadonlyArray<{
			readonly bytes: Uint8Array
			readonly ids: readonly number[]
		}>
		readonly closingPieceLcp: Uint32Array<ArrayBuffer>
		readonly closingPieceByteEnd: Uint32Array<ArrayBuffer>
		readonly maxStringUnits: number
	} {
		const cached = this.#stringCache.get('string')
		if (cached !== undefined) return cached
		const wordCount = Math.ceil(this.#vocabulary / 32)
		const interiorBits = new Uint32Array(wordCount)
		const interiorByUnitsMap = new Map<number, number[]>()
		const boundedInteriorCache = new Map<number, Uint32Array<ArrayBuffer>>()
		const freeStringBits = new Uint32Array(wordCount)
		const emptyByChars = new Map<number, number[]>()
		const suffixMap = new Map<
			string,
			{
				readonly suffix: Uint8Array
				readonly allIds: number[]
				readonly byChars: Map<number, number[]>
			}
		>()
		const closingPieces: Array<{ readonly bytes: Uint8Array; readonly ids: readonly number[] }> = []
		const bounds = { maxUnits: 0 }
		for (const entry of this.#sortedPieces) {
			const cls = this.#classifyStringBytes(entry.bytes)
			if (cls.form === 'invalid') continue
			if (cls.form === 'interior') {
				if (cls.units > bounds.maxUnits) bounds.maxUnits = cls.units
				this.#setTokenBits(interiorBits, entry.ids)
				this.#setTokenBits(freeStringBits, entry.ids)
				const bucket = interiorByUnitsMap.get(cls.units)
				if (bucket === undefined) {
					interiorByUnitsMap.set(cls.units, [...entry.ids])
				} else {
					for (const id of entry.ids) bucket.push(id)
				}
				continue
			}
			if (cls.prefixChars > bounds.maxUnits) bounds.maxUnits = cls.prefixChars
			closingPieces.push(entry)
			if (cls.suffix.length === 0) {
				this.#setTokenBits(freeStringBits, entry.ids)
				const bucket = emptyByChars.get(cls.prefixChars)
				if (bucket === undefined) {
					emptyByChars.set(cls.prefixChars, [...entry.ids])
				} else {
					for (const id of entry.ids) bucket.push(id)
				}
				continue
			}
			let key = ''
			for (let idx = 0; idx < cls.suffix.length; idx += 1) {
				key += String.fromCharCode(cls.suffix[idx] ?? 0)
			}
			const existing = suffixMap.get(key)
			const allIds: number[] = []
			const byChars = new Map<number, number[]>()
			const group =
				existing ??
				Object.freeze({
					suffix: cls.suffix,
					allIds,
					byChars,
				})
			if (existing === undefined) suffixMap.set(key, group)
			for (const id of entry.ids) group.allIds.push(id)
			const bucket = group.byChars.get(cls.prefixChars)
			if (bucket === undefined) {
				group.byChars.set(cls.prefixChars, [...entry.ids])
			} else {
				for (const id of entry.ids) bucket.push(id)
			}
		}
		const interiorByUnits = Object.freeze(
			Array.from(interiorByUnitsMap.entries())
				.sort(([left], [right]) => left - right)
				.map(([units, ids]) => Object.freeze({ units, ids: Object.freeze(ids) })),
		)
		const emptySuffixClosing = Object.freeze(
			Array.from(emptyByChars.entries()).map(([prefixChars, ids]) =>
				Object.freeze({ prefixChars, ids: Object.freeze(ids) }),
			),
		)
		const closingSuffixes = Object.freeze(
			Array.from(suffixMap.values())
				.sort((left, right) => compareTokenBytes(left.suffix, right.suffix))
				.map((group) =>
					Object.freeze({
						bytes: group.suffix,
						allIds: Object.freeze(group.allIds),
						byChars: Object.freeze(
							Array.from(group.byChars.entries()).map(([prefixChars, ids]) =>
								Object.freeze({ prefixChars, ids: Object.freeze(ids) }),
							),
						),
					}),
				),
		)
		const frozenClosingPieces = Object.freeze(closingPieces)
		const built = Object.freeze({
			interiorBits,
			interiorByUnits,
			boundedInteriorCache,
			freeStringBits,
			emptySuffixClosing,
			closingSuffixes,
			closingSuffixLcp: this.#buildLcp(closingSuffixes),
			closingSuffixByteEnd: this.#buildByteEnd(closingSuffixes),
			closingPieces: frozenClosingPieces,
			closingPieceLcp: this.#buildLcp(frozenClosingPieces),
			closingPieceByteEnd: this.#buildByteEnd(frozenClosingPieces),
			maxStringUnits: bounds.maxUnits,
		})
		this.#stringCache.set('string', built)
		return built
	}

	// Lazily builds and caches the cumulative interior-token bitset admitting pieces with units <= left.
	#resolveBoundedInteriorBits(
		stringIndex: {
			readonly interiorByUnits: ReadonlyArray<{
				readonly units: number
				readonly ids: readonly number[]
			}>
			readonly boundedInteriorCache: Map<number, Uint32Array<ArrayBuffer>>
		},
		left: number,
	): Uint32Array<ArrayBuffer> {
		const cached = stringIndex.boundedInteriorCache.get(left)
		if (cached !== undefined) return cached
		const bits = new Uint32Array(Math.ceil(this.#vocabulary / 32))
		for (const group of stringIndex.interiorByUnits) {
			if (group.units > left) break
			this.#setTokenBits(bits, group.ids)
		}
		stringIndex.boundedInteriorCache.set(left, bits)
		return bits
	}

	// ORs cached interior/quote bits and steps unique closing suffixes for a string thread without scanning interior tokens.
	#applyStringThreadBitmask(
		words: Uint32Array,
		thread: MaskThread,
		stringIndex: {
			readonly interiorBits: Uint32Array<ArrayBuffer>
			readonly interiorByUnits: ReadonlyArray<{
				readonly units: number
				readonly ids: readonly number[]
			}>
			readonly boundedInteriorCache: Map<number, Uint32Array<ArrayBuffer>>
			readonly freeStringBits: Uint32Array<ArrayBuffer>
			readonly emptySuffixClosing: ReadonlyArray<{
				readonly prefixChars: number
				readonly ids: readonly number[]
			}>
			readonly closingSuffixes: ReadonlyArray<{
				readonly bytes: Uint8Array
				readonly allIds: readonly number[]
				readonly byChars: ReadonlyArray<{
					readonly prefixChars: number
					readonly ids: readonly number[]
				}>
			}>
			readonly closingSuffixLcp: Uint32Array<ArrayBuffer>
			readonly closingSuffixByteEnd: Uint32Array<ArrayBuffer>
			readonly maxStringUnits: number
		},
	): void {
		const top = thread.frames[thread.frames.length - 1]
		if (top === undefined || top.phase !== 'string') return
		const needed = Math.max(0, top.min - top.length)
		const left = top.max === undefined ? Number.POSITIVE_INFINITY : top.max - top.length
		if (left < 0) return
		if (needed === 0 && left >= stringIndex.maxStringUnits) {
			this.#orWords(words, stringIndex.freeStringBits)
		} else {
			if (left >= stringIndex.maxStringUnits) {
				this.#orWords(words, stringIndex.interiorBits)
			} else if (left > 0) {
				this.#orWords(words, this.#resolveBoundedInteriorBits(stringIndex, left))
			}
			for (const group of stringIndex.emptySuffixClosing) {
				if (group.prefixChars >= needed && group.prefixChars <= left) {
					this.#setTokenBits(words, group.ids)
				}
			}
		}
		const rest = thread.frames.slice(0, -1)
		if (rest.length === 0) return
		const suffixes = stringIndex.closingSuffixes
		const lcp = stringIndex.closingSuffixLcp
		const byteEnd = stringIndex.closingSuffixByteEnd
		const stack: Array<readonly MaskThread[]> = [[this.#buildThread(rest)]]
		const cursor = { index: 0, valid: 0, fail: Number.POSITIVE_INFINITY }
		while (cursor.index < suffixes.length) {
			const i = cursor.index
			const common = lcp[i] ?? 0
			if (common >= cursor.fail) {
				cursor.index = i + 1
				continue
			}
			const entry = suffixes[i]
			if (entry === undefined) {
				cursor.index = i + 1
				continue
			}
			const bytes = entry.bytes
			const startDepth = Math.min(common, cursor.valid)
			const matched = this.#advanceLcpPiece(stack, startDepth, bytes)
			if (matched < bytes.length) {
				cursor.valid = matched
				cursor.fail = matched + 1
				if (matched === 0) {
					const lead = bytes[0]
					const end = lead === undefined ? 0 : (byteEnd[lead] ?? 0)
					cursor.index = end > i + 1 ? end : i + 1
				} else {
					cursor.index = i + 1
				}
				continue
			}
			cursor.valid = bytes.length
			cursor.fail = Number.POSITIVE_INFINITY
			if (needed === 0 && left >= stringIndex.maxStringUnits) {
				this.#setTokenBits(words, entry.allIds)
			} else {
				for (const group of entry.byChars) {
					if (group.prefixChars >= needed && group.prefixChars <= left) {
						this.#setTokenBits(words, group.ids)
					}
				}
			}
			cursor.index = i + 1
		}
	}

	// Scans sorted pieces with LCP prefix reuse and O(1) first-byte bucket skipping on depth-0 mismatches.
	#scanLcpPieces(
		words: Uint32Array,
		threads: readonly MaskThread[],
		pieces: ReadonlyArray<{ readonly bytes: Uint8Array; readonly ids: readonly number[] }>,
		lcp: Uint32Array<ArrayBuffer>,
		byteEnd: Uint32Array<ArrayBuffer>,
	): void {
		const stack: Array<readonly MaskThread[]> = [threads]
		const cursor = { index: 0, valid: 0, fail: Number.POSITIVE_INFINITY }
		while (cursor.index < pieces.length) {
			const i = cursor.index
			const common = lcp[i] ?? 0
			if (common >= cursor.fail) {
				cursor.index = i + 1
				continue
			}
			const entry = pieces[i]
			if (entry === undefined) {
				cursor.index = i + 1
				continue
			}
			const bytes = entry.bytes
			const startDepth = Math.min(common, cursor.valid)
			const matched = this.#advanceLcpPiece(stack, startDepth, bytes)
			if (matched < bytes.length) {
				cursor.valid = matched
				cursor.fail = matched + 1
				if (matched === 0) {
					const lead = bytes[0]
					const end = lead === undefined ? 0 : (byteEnd[lead] ?? 0)
					cursor.index = end > i + 1 ? end : i + 1
				} else {
					cursor.index = i + 1
				}
				continue
			}
			cursor.valid = bytes.length
			cursor.fail = Number.POSITIVE_INFINITY
			this.#setTokenBits(words, entry.ids)
			cursor.index = i + 1
		}
	}

	// Advances cached LCP thread stack across `bytes[startDepth..]` and returns matched depth.
	#advanceLcpPiece(
		stack: Array<readonly MaskThread[]>,
		startDepth: number,
		bytes: Uint8Array,
	): number {
		for (let d = startDepth; d < bytes.length; d += 1) {
			const prev = stack[d]
			const byte = bytes[d]
			if (prev === undefined || byte === undefined) return d
			const next = this.#stepByte(prev, byte)
			if (next.length === 0) return d
			stack[d + 1] = next
		}
		return bytes.length
	}

	// Renders a canonical bitmask cache key collapsing equivalent unbounded number prefixes.
	#bitmaskCacheKey(state: SchemaMaskState): string {
		const threadKeys: string[] = []
		for (const thread of state.threads) {
			const frameKeys: string[] = []
			for (const frame of thread.frames) {
				frameKeys.push(this.#renderBitmaskFrameKey(frame))
			}
			threadKeys.push(frameKeys.join('/'))
		}
		return `${state.accepted ? '1' : '0'}:${threadKeys.join('|')}`
	}

	// Renders one stack frame key for bitmask lookup while keeping `state.key` & `force()` exact.
	#renderBitmaskFrameKey(frame: MaskFrame): string {
		if (frame.phase !== 'number') return renderMaskFrameKey(frame)
		const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
		const unbounded =
			rawNode === undefined ||
			(rawNode.form === 'number' && rawNode.min === undefined && rawNode.max === undefined)
		const integer = rawNode !== undefined && rawNode.form === 'number' ? rawNode.integer : false
		if (
			!unbounded ||
			frame.text.includes('e') ||
			frame.text.includes('E') ||
			(!integer && this.#hasLargeExpToken)
		) {
			return renderMaskFrameKey(frame)
		}
		// The finite automaton phase of an exponent-free unbounded number prefix.
		const phase =
			frame.text === ''
				? 'empty'
				: frame.text === '-'
					? 'sign'
					: frame.text === '0' || frame.text === '-0'
						? 'zero'
						: frame.text.endsWith('.')
							? 'point'
							: frame.text.includes('.')
								? 'fraction'
								: 'whole'
		const rem = 24 - frame.text.length
		return `n${frame.node}:${phase}:${rem}`
	}

	// Builds longest-common-prefix byte counts across a sorted slice of byte pieces.
	#buildLcp(pieces: ReadonlyArray<{ readonly bytes: Uint8Array }>): Uint32Array<ArrayBuffer> {
		const lcp = new Uint32Array(pieces.length)
		for (let i = 1; i < pieces.length; i += 1) {
			const prev = pieces[i - 1]?.bytes
			const curr = pieces[i]?.bytes
			if (prev !== undefined && curr !== undefined) {
				const limit = Math.min(prev.length, curr.length)
				lcp[i] = limit
				for (let prefix = 0; prefix < limit; prefix += 1) {
					if (prev[prefix] !== curr[prefix]) {
						lcp[i] = prefix
						break
					}
				}
			}
		}
		return lcp
	}

	// Builds exclusive end indices for each opening byte bucket in a sorted piece array.
	#buildByteEnd(pieces: ReadonlyArray<{ readonly bytes: Uint8Array }>): Uint32Array<ArrayBuffer> {
		const byteEnd = new Uint32Array(256)
		for (let i = 0; i < pieces.length; i += 1) {
			const lead = pieces[i]?.bytes[0]
			if (lead !== undefined) byteEnd[lead] = i + 1
		}
		return byteEnd
	}

	// Classifies a token byte sequence as string interior, closing quote + suffix, or string-invalid.
	#classifyStringBytes(
		bytes: Uint8Array,
	):
		| { readonly form: 'interior'; readonly units: number }
		| { readonly form: 'closing'; readonly prefixChars: number; readonly suffix: Uint8Array }
		| { readonly form: 'invalid' } {
		const st = { escape: 0, owed: 0, low: 0x80, high: 0xbf, chars: 0 }
		for (let i = 0; i < bytes.length; i += 1) {
			const byte = bytes[i]
			if (byte === undefined) return { form: 'invalid' }
			if (st.owed > 0) {
				if (byte < st.low || byte > st.high) return { form: 'invalid' }
				st.owed -= 1
				if (st.owed > 0) {
					st.low = 0x80
					st.high = 0xbf
				} else {
					st.chars += 1
					st.low = 0x80
					st.high = 0xbf
				}
			} else if (st.escape === 1) {
				if (byte === 0x75) {
					st.escape = 2
				} else if (
					byte === 0x22 ||
					byte === 0x5c ||
					byte === 0x2f ||
					byte === 0x62 ||
					byte === 0x66 ||
					byte === 0x6e ||
					byte === 0x72 ||
					byte === 0x74
				) {
					st.escape = 0
					st.chars += 1
				} else {
					return { form: 'invalid' }
				}
			} else if (st.escape >= 2) {
				if (!matchesHexDigit(byte)) return { form: 'invalid' }
				if (st.escape < 5) {
					st.escape += 1
				} else {
					st.escape = 0
					st.chars += 1
				}
			} else if (byte === 0x22) {
				return { form: 'closing', prefixChars: st.chars, suffix: bytes.subarray(i + 1) }
			} else if (byte === 0x5c) {
				st.escape = 1
			} else if (byte >= 0x20 && byte <= 0x7f) {
				st.chars += 1
			} else {
				const utf8 = parseUTF8Lead(byte)
				if (utf8 === undefined) return { form: 'invalid' }
				st.owed = utf8[0]
				st.low = utf8[1]
				st.high = utf8[2]
			}
		}
		const units = st.chars + (st.escape > 0 ? 1 : 0) + (st.owed > 0 ? 1 : 0)
		return { form: 'interior', units }
	}

	// Sets one bit per token id in a packed 32-bit bitset.
	#setTokenBits(words: Uint32Array, ids: readonly number[]): void {
		for (const tokenId of ids) {
			const wordIndex = tokenId >>> 5
			words[wordIndex] = (words[wordIndex] ?? 0) | (1 << (tokenId & 31))
		}
	}

	// Performs bitwise OR of `source` into `target` in place across 32-bit words.
	#orWords(target: Uint32Array, source: Uint32Array): void {
		for (let i = 0; i < source.length; i += 1) {
			target[i] = (target[i] ?? 0) | (source[i] ?? 0)
		}
	}

	// Steps threads through all bytes of a token piece.
	#stepBytes(threads: readonly MaskThread[], bytes: Uint8Array): readonly MaskThread[] {
		return this.#stepBytesFrom(threads, bytes, 0)
	}

	// Steps threads through bytes[start..bytes.length - 1], stopping early if all threads die.
	#stepBytesFrom(
		initial: readonly MaskThread[],
		bytes: Uint8Array,
		start: number,
	): readonly MaskThread[] {
		let current = initial
		for (let index = start; index < bytes.length; index += 1) {
			const byte = bytes[index]
			if (byte === undefined) return []
			current = this.#stepByte(current, byte)
			if (current.length === 0) return []
		}
		return current
	}

	// Steps every active thread by one UTF-8 byte and deduplicates resulting threads by key.
	#stepByte(threads: readonly MaskThread[], byte: number): readonly MaskThread[] {
		const seen = new Map<string, MaskThread>()
		for (const thread of threads) {
			const nextStacks = this.#stepFrames(thread.frames, byte)
			for (const frames of nextStacks) {
				const built = this.#buildThread(frames)
				if (!seen.has(built.key)) {
					seen.set(built.key, built)
				}
			}
		}
		return Array.from(seen.values())
	}

	// Steps one pushdown frame stack by one UTF-8 byte.
	#stepFrames(frames: readonly MaskFrame[], byte: number): ReadonlyArray<readonly MaskFrame[]> {
		if (frames.length === 0) return []
		const top = frames[frames.length - 1]
		if (top === undefined) return []
		const rest = frames.slice(0, -1)
		switch (top.phase) {
			case 'value':
				return this.#stepValue(rest, top.node, top.spaces, byte)
			case 'bytes':
				return this.#stepLiteralBytes(rest, top.bytes, top.offset, byte)
			case 'enum':
				return this.#stepEnum(rest, top.node, top.offset, top.choices, byte)
			case 'string':
				return this.#stepString(rest, top, byte)
			case 'number':
				return this.#stepNumber(rest, top.node, top.text, byte)
			case 'array':
				return this.#stepArray(rest, top, byte)
			case 'object':
				return this.#stepObject(rest, top, byte)
			case 'key':
				return this.#stepKey(rest, top.node, top.offset, top.choices, byte)
			case 'openKey':
				return this.#stepOpenKey(rest, top, byte)
			case 'unique':
				return this.#stepUnique(rest, top, byte)
		}
	}

	// Steps a value frame expecting any JSON value admitted by grammar.nodes[nodeIndex].
	#stepValue(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		spaces: number,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (spaces < this.#spaceLimit && matchesJSONSpace(byte)) {
			return [[...rest, { phase: 'value', node: nodeIndex, spaces: spaces + 1 }]]
		}
		const node: SchemaNode =
			nodeIndex === -1 ? { form: 'any' } : (this.#grammar.nodes[nodeIndex] ?? { form: 'any' })
		switch (node.form) {
			case 'null':
				return this.#stepLiteralBytes(rest, this.#nullBytes, 0, byte)
			case 'boolean':
				return [
					...this.#stepLiteralBytes(rest, this.#trueBytes, 0, byte),
					...this.#stepLiteralBytes(rest, this.#falseBytes, 0, byte),
				]
			case 'literal':
				return this.#stepLiteralBytes(rest, node.bytes, 0, byte)
			case 'enum':
				return this.#stepEnum(
					rest,
					nodeIndex,
					0,
					node.values.map((_, index) => index),
					byte,
				)
			case 'string':
				return byte === 0x22
					? [
							[
								...rest,
								{
									phase: 'string',
									min: node.min,
									...(node.max === undefined ? {} : { max: node.max }),
									length: 0,
									escape: 0,
									owed: 0,
									low: 0x80,
									high: 0xbf,
									astral: false,
								},
							],
						]
					: []
			case 'number':
				return this.#stepNumber(rest, nodeIndex, '', byte)
			case 'array':
				return byte === 0x5b
					? [
							[
								...rest,
								{
									phase: 'array',
									node: nodeIndex,
									stage: 'open',
									count: 0,
									spaces: 0,
									...(node.unique === true ? { seen: [] } : {}),
								},
							],
						]
					: []
			case 'object':
				return byte === 0x7b
					? [[...rest, { phase: 'object', node: nodeIndex, stage: 'open', seen: [], spaces: 0 }]]
					: []
			case 'union':
				return node.branches.flatMap((branch) =>
					this.#stepValue(rest, branch, SCHEMA_SPACE_LIMIT, byte),
				)
			case 'any':
				return this.#stepAny(rest, byte)
		}
	}

	// Steps an unconstrained JSON value node, capping recursive container depth to stay finite.
	#stepAny(rest: readonly MaskFrame[], byte: number): ReadonlyArray<readonly MaskFrame[]> {
		if (byte === 0x6e) return this.#stepLiteralBytes(rest, this.#nullBytes, 0, byte)
		if (byte === 0x74) return this.#stepLiteralBytes(rest, this.#trueBytes, 0, byte)
		if (byte === 0x66) return this.#stepLiteralBytes(rest, this.#falseBytes, 0, byte)
		if (byte === 0x22) {
			return [
				[
					...rest,
					{
						phase: 'string',
						min: 0,
						length: 0,
						escape: 0,
						owed: 0,
						low: 0x80,
						high: 0xbf,
						astral: false,
					},
				],
			]
		}
		if (byte === 0x2d || (byte >= 0x30 && byte <= 0x39)) {
			return this.#stepNumber(rest, -1, '', byte)
		}
		if (rest.length < 20 && byte === 0x5b) {
			return [[...rest, { phase: 'array', node: -1, stage: 'open', count: 0, spaces: 0 }]]
		}
		if (rest.length < 20 && byte === 0x7b) {
			return [[...rest, { phase: 'object', node: -1, stage: 'open', seen: [], spaces: 0 }]]
		}
		return []
	}

	// Steps an exact UTF-8 byte sequence frame.
	#stepLiteralBytes(
		rest: readonly MaskFrame[],
		bytes: Uint8Array,
		offset: number,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (bytes[offset] !== byte) return []
		if (offset + 1 === bytes.length) return [rest]
		return [[...rest, { phase: 'bytes', bytes, offset: offset + 1 }]]
	}

	// Steps an enum literal alternation frame, supporting prefix-overlapping numeric literals.
	#stepEnum(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		offset: number,
		choices: readonly number[],
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const node = this.#grammar.nodes[nodeIndex]
		if (node === undefined || node.form !== 'enum') return []
		const partial: number[] = []
		const completed: Array<readonly MaskFrame[]> = []
		for (const choice of choices) {
			const literal = node.values[choice]
			if (literal === undefined || literal[offset] !== byte) continue
			if (offset + 1 === literal.length) {
				if (completed.length === 0) completed.push(rest)
			} else {
				partial.push(choice)
			}
		}
		return partial.length > 0
			? [
					...completed,
					[...rest, { phase: 'enum', node: nodeIndex, offset: offset + 1, choices: partial }],
				]
			: completed
	}

	// Steps a JSON string interior frame, handling escapes, length bounds, and split multi-byte UTF-8.
	#stepString(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'string' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (frame.owed > 0) {
			if (byte < frame.low || byte > frame.high) return []
			const left = frame.owed - 1
			if (left > 0) {
				return [[...rest, { ...frame, owed: left, low: 0x80, high: 0xbf }]]
			}
			const nextLength = computeMaskLength(frame.length, 1, frame.min, frame.max)
			return [
				[...rest, { ...frame, length: nextLength, owed: 0, low: 0x80, high: 0xbf, astral: false }],
			]
		}
		if (frame.escape === 1) {
			if (byte === 0x75) {
				return [[...rest, { ...frame, escape: 2 }]]
			}
			if (
				byte === 0x22 ||
				byte === 0x5c ||
				byte === 0x2f ||
				byte === 0x62 ||
				byte === 0x66 ||
				byte === 0x6e ||
				byte === 0x72 ||
				byte === 0x74
			) {
				const nextLength = computeMaskLength(frame.length, 1, frame.min, frame.max)
				return [[...rest, { ...frame, escape: 0, length: nextLength }]]
			}
			return []
		}
		if (frame.escape >= 2) {
			if (!matchesHexDigit(byte)) return []
			if (frame.escape < 5) {
				const nextEscape = frame.escape === 2 ? 3 : frame.escape === 3 ? 4 : 5
				return [[...rest, { ...frame, escape: nextEscape }]]
			}
			const nextLength = computeMaskLength(frame.length, 1, frame.min, frame.max)
			return [[...rest, { ...frame, escape: 0, length: nextLength }]]
		}
		if (byte === 0x22) {
			return frame.length >= frame.min ? [rest] : []
		}
		if (byte === 0x5c) {
			if (frame.max !== undefined && frame.length + 1 > frame.max) return []
			return [[...rest, { ...frame, escape: 1 }]]
		}
		if (byte >= 0x20 && byte <= 0x7f) {
			if (frame.max !== undefined && frame.length + 1 > frame.max) return []
			const nextLength = computeMaskLength(frame.length, 1, frame.min, frame.max)
			return [[...rest, { ...frame, length: nextLength }]]
		}
		const utf8 = parseUTF8Lead(byte)
		if (utf8 === undefined) return []
		if (frame.max !== undefined && frame.length + 1 > frame.max) return []
		return [[...rest, { ...frame, owed: utf8[0], low: utf8[1], high: utf8[2], astral: utf8[3] }]]
	}

	// Steps a JSON number frame, extending the prefix or closing the number into its parent container.
	#stepNumber(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		text: string,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const results: Array<readonly MaskFrame[]> = []
		if (
			(byte >= 0x30 && byte <= 0x39) ||
			byte === 0x2d ||
			byte === 0x2b ||
			byte === 0x2e ||
			byte === 0x65 ||
			byte === 0x45
		) {
			const next = `${text}${String.fromCharCode(byte)}`
			if (this.#isFeasibleNumberPrefix(nodeIndex, next)) {
				results.push([...rest, { phase: 'number', node: nodeIndex, text: next }])
			}
		}
		if (text.length > 0 && rest.length > 0 && this.#isCompleteNumber(nodeIndex, text)) {
			results.push(...this.#stepFrames(rest, byte))
		}
		return results
	}

	// Steps an array container frame across opening, element separation, and closing stages.
	#stepArray(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'array' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
		const item = rawNode !== undefined && rawNode.form === 'array' ? rawNode.element : -1
		const prefix = rawNode !== undefined && rawNode.form === 'array' ? rawNode.prefix : undefined
		const min = rawNode !== undefined && rawNode.form === 'array' ? rawNode.min : 0
		const max = rawNode !== undefined && rawNode.form === 'array' ? rawNode.max : undefined
		const unique = rawNode !== undefined && rawNode.form === 'array' && rawNode.unique === true
		const elemNode = item === -1 ? undefined : this.#grammar.nodes[item]
		const slotItem =
			prefix !== undefined && frame.count < prefix.length ? (prefix[frame.count] ?? -1) : item
		const countCap = prefix === undefined ? min : Math.max(min, prefix.length)
		if (frame.spaces < this.#spaceLimit && matchesJSONSpace(byte)) {
			return [[...rest, { ...frame, spaces: frame.spaces + 1 }]]
		}
		if (frame.stage === 'open') {
			const results: Array<readonly MaskFrame[]> = []
			if (byte === 0x5d && frame.count >= min) {
				results.push(rest)
			}
			if (max === undefined || frame.count < max) {
				const nextCount = max === undefined ? Math.min(frame.count + 1, countCap) : frame.count + 1
				const parent: MaskFrame = {
					phase: 'array',
					node: frame.node,
					stage: 'after',
					count: nextCount,
					spaces: 0,
					...(frame.seen === undefined ? {} : { seen: frame.seen }),
				}
				if (unique && elemNode?.form === 'string' && elemNode.max !== undefined) {
					if (byte === 0x22) {
						results.push([
							...rest,
							parent,
							{
								phase: 'unique',
								node: frame.node,
								min: elemNode.min,
								max: elemNode.max,
								escape: 0,
								owed: 0,
								low: 0,
								high: 0,
								raw: '',
							},
						])
					}
					return results
				}
				for (const frames of this.#stepValue(
					[...rest, parent],
					slotItem,
					SCHEMA_SPACE_LIMIT,
					byte,
				)) {
					results.push(frames)
				}
			}
			return results
		}
		if (frame.stage === 'after') {
			if (byte === 0x5d && frame.count >= min) return [rest]
			if (byte === 0x2c && (max === undefined || frame.count < max)) {
				if (
					unique &&
					elemNode?.form === 'string' &&
					elemNode.max === 0 &&
					frame.seen?.includes('') === true
				) {
					return []
				}
				return [[...rest, { ...frame, stage: 'comma', spaces: 0 }]]
			}
			return []
		}
		const nextCount = max === undefined ? Math.min(frame.count + 1, countCap) : frame.count + 1
		const parent: MaskFrame = {
			phase: 'array',
			node: frame.node,
			stage: 'after',
			count: nextCount,
			spaces: 0,
			...(frame.seen === undefined ? {} : { seen: frame.seen }),
		}
		if (unique && elemNode?.form === 'string' && elemNode.max !== undefined) {
			if (byte !== 0x22) return []
			return [
				[
					...rest,
					parent,
					{
						phase: 'unique',
						node: frame.node,
						min: elemNode.min,
						max: elemNode.max,
						escape: 0,
						owed: 0,
						low: 0,
						high: 0,
						raw: '',
					},
				],
			]
		}
		return this.#stepValue([...rest, parent], slotItem, SCHEMA_SPACE_LIMIT, byte)
	}

	// Steps an object container frame across open, key, colon, value, comma, and close stages.
	#stepObject(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'object' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
		const properties = rawNode !== undefined && rawNode.form === 'object' ? rawNode.properties : []
		const required = rawNode !== undefined && rawNode.form === 'object' ? rawNode.required : []
		const additional = rawNode !== undefined && rawNode.form === 'object' ? rawNode.additional : -1
		const max = rawNode !== undefined && rawNode.form === 'object' ? rawNode.max : undefined
		const namesMax =
			rawNode !== undefined && rawNode.form === 'object' ? rawNode.names?.max : undefined
		const currentCount = frame.count ?? frame.seen.length
		const withinMax = max === undefined || currentCount < max
		const openCapacity =
			additional !== false &&
			(namesMax === undefined ||
				namesMax > 0 ||
				(!frame.seen.includes('') &&
					rawNode?.form === 'object' &&
					rawNode.refused?.includes('') !== true))
		if (frame.spaces < this.#spaceLimit && matchesJSONSpace(byte)) {
			return [[...rest, { ...frame, spaces: frame.spaces + 1 }]]
		}
		const allRequired = required.every((name) => frame.seen.includes(name))
		if (frame.stage === 'open') {
			const results: Array<readonly MaskFrame[]> = []
			if (byte === 0x7d && allRequired) {
				results.push(rest)
			}
			if (withinMax) {
				results.push(
					...this.#startObjectKey(
						rest,
						frame,
						properties,
						required,
						additional,
						openCapacity,
						byte,
					),
				)
			}
			return results
		}
		if (frame.stage === 'colon') {
			if (byte === 0x3a) {
				return [[...rest, { ...frame, stage: 'beforeValue', spaces: 0 }]]
			}
			return []
		}
		if (frame.stage === 'beforeValue') {
			const valueNode = frame.active ?? -1
			const parent: MaskFrame = {
				phase: 'object',
				node: frame.node,
				stage: 'after',
				seen: frame.seen,
				spaces: 0,
				...(frame.count === undefined ? {} : { count: frame.count }),
			}
			return this.#stepValue([...rest, parent], valueNode, SCHEMA_SPACE_LIMIT, byte)
		}
		if (frame.stage === 'after') {
			if (byte === 0x7d && allRequired) return [rest]
			if (
				byte === 0x2c &&
				withinMax &&
				(openCapacity ||
					this.#findKeys(properties, required, frame.seen, currentCount, max)[0].length > 0)
			) {
				return [[...rest, { ...frame, stage: 'comma', spaces: 0 }]]
			}
			return []
		}
		return withinMax
			? this.#startObjectKey(rest, frame, properties, required, additional, openCapacity, byte)
			: []
	}

	// Finds the declared keys that can come next in declared order while reserving `max` budget
	// slots for unseen required keys; `due` is true when a required key bounds the choice range.
	#findKeys(
		properties: ReadonlyArray<{ readonly name: string }>,
		required: readonly string[],
		seen: readonly string[],
		count: number,
		max: number | undefined,
	): readonly [choices: readonly number[], due: boolean] {
		const start = properties.findLastIndex((prop) => seen.includes(prop.name)) + 1
		const stop = properties.findIndex(
			(prop, index) => index >= start && required.includes(prop.name),
		)
		const requiredLeft = required.filter((name) => !seen.includes(name)).length
		if (max !== undefined && count + requiredLeft >= max) {
			return stop !== -1 ? [[stop], true] : [[], false]
		}
		const end = stop === -1 ? properties.length : stop + 1
		return [Array.from({ length: end - start }, (_, index) => start + index), stop !== -1]
	}

	// Starts matching the next property key inside an object frame.
	#startObjectKey(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'object' }>,
		properties: ReadonlyArray<{ readonly name: string }>,
		required: readonly string[],
		additional: number | false,
		openCapacity: boolean,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const currentCount = frame.count ?? frame.seen.length
		const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
		const max = rawNode !== undefined && rawNode.form === 'object' ? rawNode.max : undefined
		const [choices, due] = this.#findKeys(properties, required, frame.seen, currentCount, max)
		if (additional === false || due || !openCapacity) {
			if (choices.length === 0) return []
			return this.#stepKey([...rest, frame], frame.node, 0, choices, byte)
		}
		if (byte !== 0x22) return []
		return [
			[
				...rest,
				frame,
				{
					phase: 'openKey',
					node: frame.node,
					escape: 0,
					owed: 0,
					low: 0x80,
					high: 0xbf,
					raw: '',
				},
			],
		]
	}

	// Steps a literal match over the declared property keys that can come next.
	#stepKey(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		offset: number,
		choices: readonly number[],
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const node = this.#grammar.nodes[nodeIndex]
		if (node === undefined || node.form !== 'object') return []
		const parent = rest[rest.length - 1]
		if (parent === undefined || parent.phase !== 'object') return []
		const ancestors = rest.slice(0, -1)
		const partial: number[] = []
		const completed: Array<readonly MaskFrame[]> = []
		for (const choice of choices) {
			const prop = node.properties[choice]
			if (prop === undefined || prop.bytes[offset] !== byte) continue
			if (offset + 1 === prop.bytes.length) {
				const seen = [...parent.seen, prop.name].toSorted()
				const nextCount =
					node.max === undefined ? undefined : (parent.count ?? parent.seen.length) + 1
				completed.push([
					...ancestors,
					{
						phase: 'object',
						node: nodeIndex,
						stage: 'colon',
						seen,
						active: prop.node,
						spaces: 0,
						...(nextCount === undefined ? {} : { count: nextCount }),
					},
				])
			} else {
				partial.push(choice)
			}
		}
		return partial.length > 0
			? [
					...completed,
					[...rest, { phase: 'key', node: nodeIndex, offset: offset + 1, choices: partial }],
				]
			: completed
	}

	// Steps an open-schema object property key string match, decoding the key on closing quote.
	#stepOpenKey(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'openKey' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (frame.owed > 0) {
			if (byte < frame.low || byte > frame.high) return []
			const nextOwed = frame.owed - 1
			const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
			if (nextOwed === 0 && this.#isBlockedFullOpenKey(rest, frame.node, nextRaw)) return []
			return [
				[
					...rest,
					{
						...frame,
						owed: nextOwed,
						low: 0x80,
						high: 0xbf,
						raw: nextRaw,
					},
				],
			]
		}
		if (frame.escape === 1) {
			if (byte === 0x75) {
				return [[...rest, { ...frame, escape: 2, raw: `${frame.raw}u` }]]
			}
			if (
				byte === 0x22 ||
				byte === 0x5c ||
				byte === 0x2f ||
				byte === 0x62 ||
				byte === 0x66 ||
				byte === 0x6e ||
				byte === 0x72 ||
				byte === 0x74
			) {
				return [[...rest, { ...frame, escape: 0, raw: `${frame.raw}${String.fromCharCode(byte)}` }]]
			}
			return []
		}
		if (frame.escape >= 2) {
			if (!matchesHexDigit(byte)) return []
			const nextEscape =
				frame.escape === 2 ? 3 : frame.escape === 3 ? 4 : frame.escape === 4 ? 5 : 0
			return [
				[
					...rest,
					{ ...frame, escape: nextEscape, raw: `${frame.raw}${String.fromCharCode(byte)}` },
				],
			]
		}
		if (byte === 0x22) {
			const parent = rest[rest.length - 1]
			if (parent === undefined || parent.phase !== 'object') return []
			const ancestors = rest.slice(0, -1)
			const decoded = SchemaMask.#decoder.decode(
				Uint8Array.from(frame.raw, (char) => char.charCodeAt(0)),
			)
			const parsed = parseJSON(`"${decoded}"`)
			if (typeof parsed !== 'string') return []
			const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
			if (rawNode?.form === 'object' && rawNode.refused?.includes(parsed) === true) return []
			if (
				rawNode?.form === 'object' &&
				rawNode.names !== undefined &&
				Array.from(parsed).length > rawNode.names.max
			) {
				return []
			}
			const properties =
				rawNode !== undefined && rawNode.form === 'object' ? rawNode.properties : []
			const required = rawNode !== undefined && rawNode.form === 'object' ? rawNode.required : []
			const additional =
				rawNode !== undefined && rawNode.form === 'object' ? rawNode.additional : -1
			const max = rawNode !== undefined && rawNode.form === 'object' ? rawNode.max : undefined
			const currentCount = parent.count ?? parent.seen.length
			if (max !== undefined && currentCount >= max) return []
			const [choices] = this.#findKeys(properties, required, parent.seen, currentCount, max)
			const index = properties.findIndex((entry) => entry.name === parsed)
			if (index !== -1 && !choices.includes(index)) return []
			if (parent.seen.includes(parsed)) return []
			const prop = properties[index]
			const active = prop !== undefined ? prop.node : additional === false ? -1 : additional
			// No declared key follows an undeclared one, so the last declared key counts as passed;
			// every admitted key joins `seen` so open-map objects refuse duplicates too.
			const passed = prop === undefined ? properties.slice(-1).map((entry) => entry.name) : []
			const seen = Array.from(new Set([...parent.seen, parsed, ...passed])).toSorted()
			const nextCount = max === undefined ? undefined : currentCount + 1
			return [
				[
					...ancestors,
					{
						phase: 'object',
						node: frame.node,
						stage: 'colon',
						seen,
						active,
						spaces: 0,
						...(nextCount === undefined ? {} : { count: nextCount }),
					},
				],
			]
		}
		const rawOpenNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
		const openNamesMax =
			rawOpenNode !== undefined && rawOpenNode.form === 'object'
				? rawOpenNode.names?.max
				: undefined
		if (byte === 0x5c) {
			if (
				openNamesMax !== undefined &&
				SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > openNamesMax
			) {
				return []
			}
			return [[...rest, { ...frame, escape: 1, raw: `${frame.raw}\\` }]]
		}
		if (byte >= 0x20 && byte <= 0x7f) {
			if (
				openNamesMax !== undefined &&
				SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > openNamesMax
			) {
				return []
			}
			const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
			if (
				openNamesMax !== undefined &&
				SchemaMask.#measureOpenKeyUnits(nextRaw) === openNamesMax &&
				this.#isBlockedFullOpenKey(rest, frame.node, nextRaw)
			) {
				return []
			}
			return [[...rest, { ...frame, raw: nextRaw }]]
		}
		const utf8 = parseUTF8Lead(byte)
		if (utf8 === undefined) return []
		if (
			openNamesMax !== undefined &&
			SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > openNamesMax
		) {
			return []
		}
		return [
			[
				...rest,
				{
					...frame,
					owed: utf8[0],
					low: utf8[1],
					high: utf8[2],
					raw: `${frame.raw}${String.fromCharCode(byte)}`,
				},
			],
		]
	}

	// Returns true when any blocked full-length key has the decoded `raw` prefix.
	#hasBlockedPrefix(
		rawNode: Extract<SchemaNode, { readonly form: 'object' }>,
		parent: Extract<MaskFrame, { readonly phase: 'object' }>,
		raw: string,
		namesMax: number,
	): boolean {
		const decoded = SchemaMask.#decoder.decode(Uint8Array.from(raw, (char) => char.charCodeAt(0)))
		const currentCount = parent.count ?? parent.seen.length
		const [choices] = this.#findKeys(
			rawNode.properties,
			rawNode.required,
			parent.seen,
			currentCount,
			rawNode.max,
		)
		const blocked = new Set<string>([...parent.seen, ...(rawNode.refused ?? [])])
		for (let i = 0; i < rawNode.properties.length; i += 1) {
			const prop = rawNode.properties[i]
			if (prop !== undefined && !choices.includes(i)) blocked.add(prop.name)
		}
		for (const name of blocked) {
			if (Array.from(name).length === namesMax && name.startsWith(decoded)) return true
		}
		return false
	}

	// Steps a unique bounded string array element, enforcing decoded-value uniqueness before closing quote.
	#stepUnique(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'unique' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (frame.owed > 0) {
			if (byte < frame.low || byte > frame.high) return []
			const nextOwed = frame.owed - 1
			const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
			if (nextOwed === 0 && this.#isBlockedFullUnique(rest, frame.max, nextRaw)) return []
			return [
				[
					...rest,
					{
						...frame,
						owed: nextOwed,
						low: 0x80,
						high: 0xbf,
						raw: nextRaw,
					},
				],
			]
		}
		if (frame.escape === 1) {
			if (byte === 0x75) {
				return [[...rest, { ...frame, escape: 2, raw: `${frame.raw}u` }]]
			}
			if (
				byte === 0x22 ||
				byte === 0x5c ||
				byte === 0x2f ||
				byte === 0x62 ||
				byte === 0x66 ||
				byte === 0x6e ||
				byte === 0x72 ||
				byte === 0x74
			) {
				const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
				if (this.#isBlockedFullUnique(rest, frame.max, nextRaw)) return []
				return [[...rest, { ...frame, escape: 0, raw: nextRaw }]]
			}
			return []
		}
		if (frame.escape >= 2) {
			if (!matchesHexDigit(byte)) return []
			const nextEscape =
				frame.escape === 2 ? 3 : frame.escape === 3 ? 4 : frame.escape === 4 ? 5 : 0
			const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
			if (nextEscape === 0 && this.#isBlockedFullUnique(rest, frame.max, nextRaw)) return []
			return [[...rest, { ...frame, escape: nextEscape, raw: nextRaw }]]
		}
		if (byte === 0x22) {
			const parent = rest[rest.length - 1]
			if (parent === undefined || parent.phase !== 'array') return []
			const ancestors = rest.slice(0, -1)
			const decoded = SchemaMask.#decoder.decode(
				Uint8Array.from(frame.raw, (char) => char.charCodeAt(0)),
			)
			const parsed = parseJSON(`"${decoded}"`)
			if (typeof parsed !== 'string') return []
			const units = Array.from(parsed).length
			if (units < frame.min || units > frame.max) return []
			const prior = parent.seen ?? []
			if (prior.includes(parsed)) return []
			const seen = Array.from(new Set([...prior, parsed])).toSorted()
			return [[...ancestors, { ...parent, stage: 'after', seen, spaces: 0 }]]
		}
		if (byte === 0x5c) {
			if (SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > frame.max) return []
			return [[...rest, { ...frame, escape: 1, raw: `${frame.raw}\\` }]]
		}
		if (byte >= 0x20 && byte <= 0x7f) {
			if (SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > frame.max) return []
			const nextRaw = `${frame.raw}${String.fromCharCode(byte)}`
			if (this.#isBlockedFullUnique(rest, frame.max, nextRaw)) return []
			return [[...rest, { ...frame, raw: nextRaw }]]
		}
		const utf8 = parseUTF8Lead(byte)
		if (utf8 === undefined) return []
		if (SchemaMask.#measureOpenKeyUnits(frame.raw) + 1 > frame.max) return []
		return [
			[
				...rest,
				{
					...frame,
					owed: utf8[0],
					low: utf8[1],
					high: utf8[2],
					raw: `${frame.raw}${String.fromCharCode(byte)}`,
				},
			],
		]
	}

	// Returns true when any previously seen max-length string shares the decoded `raw` prefix.
	#hasBlockedUniquePrefix(seen: readonly string[], raw: string, max: number): boolean {
		const decoded = SchemaMask.#decoder.decode(Uint8Array.from(raw, (char) => char.charCodeAt(0)))
		for (const value of seen) {
			if (Array.from(value).length === max && value.startsWith(decoded)) return true
		}
		return false
	}

	// Returns true when `nextRaw` completes a previously seen string at `max` code points.
	#isBlockedFullUnique(rest: readonly MaskFrame[], max: number, nextRaw: string): boolean {
		const parent = rest[rest.length - 1]
		if (parent === undefined || parent.phase !== 'array') return false
		if (SchemaMask.#measureOpenKeyUnits(nextRaw) !== max) return false
		const decoded = SchemaMask.#decoder.decode(
			Uint8Array.from(nextRaw, (char) => char.charCodeAt(0)),
		)
		const parsed = parseJSON(`"${decoded}"`)
		if (typeof parsed !== 'string') return false
		return parent.seen?.includes(parsed) === true
	}

	// Returns true when `nextRaw` completes a blocked key exactly at `names.max`.
	#isBlockedFullOpenKey(rest: readonly MaskFrame[], nodeIndex: number, nextRaw: string): boolean {
		const rawNode = nodeIndex === -1 ? undefined : this.#grammar.nodes[nodeIndex]
		if (rawNode === undefined || rawNode.form !== 'object' || rawNode.names === undefined) {
			return false
		}
		const parent = rest[rest.length - 1]
		if (parent === undefined || parent.phase !== 'object') return false
		if (SchemaMask.#measureOpenKeyUnits(nextRaw) !== rawNode.names.max) return false
		const decoded = SchemaMask.#decoder.decode(
			Uint8Array.from(nextRaw, (char) => char.charCodeAt(0)),
		)
		const parsed = parseJSON(`"${decoded}"`)
		if (typeof parsed !== 'string') return false
		if (rawNode.refused?.includes(parsed) === true || parent.seen.includes(parsed)) return true
		const currentCount = parent.count ?? parent.seen.length
		const [choices] = this.#findKeys(
			rawNode.properties,
			rawNode.required,
			parent.seen,
			currentCount,
			rawNode.max,
		)
		const index = rawNode.properties.findIndex((entry) => entry.name === parsed)
		return index !== -1 && !choices.includes(index)
	}

	// Counts Unicode code points committed in an openKey raw JSON byte buffer (matching `#stepString`).
	static #measureOpenKeyUnits(raw: string): number {
		const scan = { units: 0, escape: 0, owed: 0 }
		for (let index = 0; index < raw.length; index += 1) {
			const byte = raw.charCodeAt(index)
			if (scan.owed > 0) {
				scan.owed -= 1
				continue
			}
			if (scan.escape === 1) {
				scan.escape = byte === 0x75 ? 2 : 0
				continue
			}
			if (scan.escape >= 2) {
				scan.escape = scan.escape < 5 ? scan.escape + 1 : 0
				continue
			}
			if (byte === 0x5c) {
				scan.units += 1
				scan.escape = 1
				continue
			}
			if (byte >= 0x20 && byte <= 0x7f) {
				scan.units += 1
				continue
			}
			const utf8 = parseUTF8Lead(byte)
			if (utf8 === undefined) continue
			scan.units += 1
			scan.owed = utf8[0]
		}
		return scan.units
	}

	// Checks whether a partial number string can still be extended to a valid number satisfying bounds.
	#isFeasibleNumberPrefix(nodeIndex: number, next: string): boolean {
		const rawNode = nodeIndex === -1 ? undefined : this.#grammar.nodes[nodeIndex]
		const integer = rawNode !== undefined && rawNode.form === 'number' ? rawNode.integer : false
		const min = rawNode !== undefined && rawNode.form === 'number' ? rawNode.min : undefined
		const max = rawNode !== undefined && rawNode.form === 'number' ? rawNode.max : undefined
		const minOpen =
			rawNode !== undefined && rawNode.form === 'number' ? rawNode.exclusive.min : false
		const maxOpen =
			rawNode !== undefined && rawNode.form === 'number' ? rawNode.exclusive.max : false
		const bounded = min !== undefined || max !== undefined
		const cap = bounded ? 18 : 24
		if (next.length > cap) return false
		if (next === '-') return min === undefined || min < 0
		if (next === '0') {
			if (integer) return this.#isCompleteNumber(nodeIndex, '0')
			const maxOk = max === undefined || (maxOpen ? 0 < max : 0 <= max)
			const minOk = min === undefined || 1 > min
			return maxOk && minOk
		}
		if (next === '-0') {
			if (min !== undefined && min >= 0) return false
			if (integer) return this.#isCompleteNumber(nodeIndex, '0')
			const minOk = min === undefined || (minOpen ? 0 > min : 0 >= min)
			const maxOk = max === undefined || -1 < max
			return minOk && maxOk
		}
		if (/^[1-9][0-9]*$/u.test(next)) {
			if (!bounded) return true
			const base = Number(next)
			if (!Number.isFinite(base)) return false
			if (integer) {
				if (max !== undefined && base > max) return false
				if (min === undefined) return true
				let factor = 1
				for (let power = 0; power < 18; power += 1) {
					const low = base * factor
					if (max !== undefined && low > max) return false
					const high = (base + 1) * factor - 1
					if (high >= min) return true
					factor *= 10
				}
				return false
			}
			let factor = 1
			for (let power = 0; power < 18; power += 1) {
				const low = base * factor
				if (max !== undefined && (maxOpen ? low >= max : low > max)) return false
				const high = (base + 1) * factor
				if (min === undefined || high > min) return true
				factor *= 10
			}
			return false
		}
		if (/^-[1-9][0-9]*$/u.test(next)) {
			if (min !== undefined && min >= 0) return false
			if (!bounded) return true
			const mag = Number(next.slice(1))
			if (!Number.isFinite(mag)) return false
			if (integer) {
				if (min !== undefined && -mag < min) return false
				if (max === undefined) return true
				let factor = 1
				for (let power = 0; power < 18; power += 1) {
					const high = -mag * factor
					if (min !== undefined && high < min) return false
					const low = -(mag + 1) * factor + 1
					if (low <= max) return true
					factor *= 10
				}
				return false
			}
			let factor = 1
			for (let power = 0; power < 18; power += 1) {
				const high = -mag * factor
				if (min !== undefined && (minOpen ? high <= min : high < min)) return false
				const low = -(mag + 1) * factor
				if (max === undefined || low < max) return true
				factor *= 10
			}
			return false
		}
		if (/^-?(?:0|[1-9][0-9]*)\.[0-9]*$/u.test(next)) {
			if (integer) return false
			const dot = next.indexOf('.')
			const fracLen = next.length - dot - 1
			if (next.length === cap && fracLen === 0) return false
			if (bounded && fracLen > 14) return false
			if (!bounded) return true
			const value = Number(fracLen === 0 ? `${next}0` : next)
			if (!Number.isFinite(value)) return false
			const ulp = 10 ** -fracLen
			const negative = next.startsWith('-')
			const boundsOk = negative
				? (min === undefined || (minOpen ? value > min : value >= min)) &&
					(max === undefined || value - ulp < max)
				: (max === undefined || (maxOpen ? value < max : value <= max)) &&
					(min === undefined || value + ulp > min)
			if (!boundsOk) return false
			if (next.length === cap || fracLen === 14) {
				return this.#isCompleteNumber(nodeIndex, next)
			}
			return true
		}
		if (
			!integer &&
			!bounded &&
			/^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?[eE][+-]?[0-9]{0,3}$/u.test(next)
		) {
			if (next.length === cap) return this.#isCompleteNumber(nodeIndex, next)
			return true
		}
		return false
	}

	// Checks whether a number string is a syntactically complete JSON number satisfying node bounds.
	#isCompleteNumber(nodeIndex: number, text: string): boolean {
		const rawNode = nodeIndex === -1 ? undefined : this.#grammar.nodes[nodeIndex]
		const integer = rawNode !== undefined && rawNode.form === 'number' ? rawNode.integer : false
		const pattern = integer
			? /^-?(?:0|[1-9][0-9]*)$/u
			: /^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$/u
		if (!pattern.test(text)) return false
		const value = Number(text)
		if (!Number.isFinite(value)) return false
		if (integer && !Number.isInteger(value)) return false
		if (rawNode === undefined || rawNode.form !== 'number') return true
		if (
			rawNode.min !== undefined &&
			(rawNode.exclusive.min ? value <= rawNode.min : value < rawNode.min)
		) {
			return false
		}
		if (
			rawNode.max !== undefined &&
			(rawNode.exclusive.max ? value >= rawNode.max : value > rawNode.max)
		) {
			return false
		}
		return true
	}

	// Advances simulated grammar state through a forced byte chunk up to SCHEMA_FORCE_LIMIT.
	#advanceForcedChunk(
		initial: SchemaMaskState,
		chunk: Uint8Array,
		collected: number[],
		simStates: SchemaMaskState[],
	): readonly [state: SchemaMaskState, ok: boolean] {
		const take = Math.min(chunk.length, SCHEMA_FORCE_LIMIT - collected.length)
		const cur = { current: initial }
		for (let index = 0; index < take; index += 1) {
			const byte = chunk[index]
			if (byte === undefined) break
			const nextThreads = this.#stepByte(cur.current.threads, byte)
			if (nextThreads.length === 0) return [cur.current, false]
			cur.current = this.#buildState(nextThreads)
			collected.push(byte)
			simStates.push(cur.current)
		}
		return [cur.current, true]
	}

	// Returns the next forced byte sequence implied by a single non-accepting thread, or undefined.
	#nextForcedBytes(state: SchemaMaskState): Uint8Array | undefined {
		if (state.accepted || state.threads.length !== 1) return undefined
		const thread = state.threads[0]
		if (thread === undefined) return undefined
		const top = thread.frames[thread.frames.length - 1]
		if (top === undefined) return undefined
		switch (top.phase) {
			case 'value':
				return this.#forcedForValueNode(top.node)
			case 'bytes':
				return top.bytes.subarray(top.offset)
			case 'enum': {
				const node = this.#grammar.nodes[top.node]
				if (node === undefined || node.form !== 'enum') return undefined
				const suffixes: Uint8Array[] = []
				for (const choice of top.choices) {
					const literal = node.values[choice]
					if (literal === undefined || top.offset >= literal.length) return undefined
					suffixes.push(literal.subarray(top.offset))
				}
				return computeCommonPrefixBytes(suffixes)
			}
			case 'key': {
				const node = this.#grammar.nodes[top.node]
				if (node === undefined || node.form !== 'object') return undefined
				const suffixes: Uint8Array[] = []
				for (const choice of top.choices) {
					const prop = node.properties[choice]
					if (prop === undefined || top.offset >= prop.bytes.length) return undefined
					suffixes.push(prop.bytes.subarray(top.offset))
				}
				return computeCommonPrefixBytes(suffixes)
			}
			case 'string':
				if (
					top.max !== undefined &&
					top.length >= top.max &&
					top.length >= top.min &&
					top.escape === 0 &&
					top.owed === 0
				) {
					return Uint8Array.of(0x22)
				}
				return undefined
			case 'number':
			case 'openKey':
				return undefined
			case 'array': {
				const rawNode = top.node === -1 ? undefined : this.#grammar.nodes[top.node]
				const item = rawNode !== undefined && rawNode.form === 'array' ? rawNode.element : -1
				const prefix =
					rawNode !== undefined && rawNode.form === 'array' ? rawNode.prefix : undefined
				const min = rawNode !== undefined && rawNode.form === 'array' ? rawNode.min : 0
				const max = rawNode !== undefined && rawNode.form === 'array' ? rawNode.max : undefined
				const slotItem =
					prefix !== undefined && top.count < prefix.length ? (prefix[top.count] ?? -1) : item
				if (top.stage === 'open') {
					if (max !== undefined && top.count >= max) return Uint8Array.of(0x5d)
					if (top.count < min) return this.#forcedForValueNode(slotItem)
					return undefined
				}
				if (top.stage === 'after') {
					if (top.count < min) {
						return max !== undefined && top.count >= max ? undefined : Uint8Array.of(0x2c)
					}
					if (max !== undefined && top.count >= max) return Uint8Array.of(0x5d)
					return undefined
				}
				return max === undefined || top.count < max ? this.#forcedForValueNode(slotItem) : undefined
			}
			case 'object': {
				const rawNode = top.node === -1 ? undefined : this.#grammar.nodes[top.node]
				const properties =
					rawNode !== undefined && rawNode.form === 'object' ? rawNode.properties : []
				const required = rawNode !== undefined && rawNode.form === 'object' ? rawNode.required : []
				const additional =
					rawNode !== undefined && rawNode.form === 'object' ? rawNode.additional : -1
				const max = rawNode !== undefined && rawNode.form === 'object' ? rawNode.max : undefined
				const namesMax =
					rawNode !== undefined && rawNode.form === 'object' ? rawNode.names?.max : undefined
				const currentCount = top.count ?? top.seen.length
				const allRequired = required.every((name) => top.seen.includes(name))
				if (top.stage === 'colon') return Uint8Array.of(0x3a)
				if (top.stage === 'beforeValue') return this.#forcedForValueNode(top.active ?? -1)
				const [choices, due] = this.#findKeys(properties, required, top.seen, currentCount, max)
				const openCapacity =
					additional !== false &&
					(namesMax === undefined ||
						namesMax > 0 ||
						(!top.seen.includes('') &&
							rawNode?.form === 'object' &&
							rawNode.refused?.includes('') !== true))
				const canAddMore =
					(max === undefined || currentCount < max) && (openCapacity || choices.length > 0)
				if (top.stage !== 'comma' && allRequired) {
					return canAddMore ? undefined : Uint8Array.of(0x7d)
				}
				if (!canAddMore) return undefined
				if (top.stage === 'after') return Uint8Array.of(0x2c)
				if (openCapacity && !due) return Uint8Array.of(0x22)
				return computeCommonPrefixBytes(
					choices.flatMap((choice) => properties[choice]?.bytes ?? []),
				)
			}
		}
	}

	// Returns deterministic opening bytes for one grammar value node, or undefined when branched.
	#forcedForValueNode(nodeIndex: number): Uint8Array | undefined {
		if (nodeIndex === -1) return undefined
		const node = this.#grammar.nodes[nodeIndex]
		if (node === undefined) return undefined
		switch (node.form) {
			case 'null':
				return this.#nullBytes
			case 'literal':
				return node.bytes
			case 'enum':
				return computeCommonPrefixBytes(node.values)
			case 'string':
				return Uint8Array.of(0x22)
			case 'array':
				return Uint8Array.of(0x5b)
			case 'object':
				return Uint8Array.of(0x7b)
			case 'union': {
				if (node.branches.length === 0) return undefined
				const prefixes: Uint8Array[] = []
				for (const branch of node.branches) {
					const prefix = this.#forcedForValueNode(branch)
					if (prefix === undefined || prefix.length === 0) return undefined
					prefixes.push(prefix)
				}
				return computeCommonPrefixBytes(prefixes)
			}
			case 'boolean':
			case 'number':
			case 'any':
				return undefined
		}
	}

	// Encodes collected forced bytes into BPE-safe tokenizer ids and appends canonical EOS when complete.
	#encodeForcedBytes(
		collected: readonly number[],
		sim: SchemaMaskState,
		simStates: readonly SchemaMaskState[],
	): readonly number[] | undefined {
		const eos =
			this.#tokenizer.end !== undefined && this.#endsSet.has(this.#tokenizer.end)
				? this.#tokenizer.end
				: this.#ends[0]
		const canClose =
			sim.accepted &&
			sim.threads.length > 0 &&
			sim.threads.every((thread) => thread.frames.length === 0) &&
			eos !== undefined &&
			(this.#vocabulary === 0 || (eos >= 0 && eos < this.#vocabulary))
		if (collected.length === 0) {
			return canClose ? Object.freeze([eos]) : undefined
		}
		const raw = Uint8Array.from(collected)
		const utf8 = this.#encodeForcedUtf8(raw)
		if (utf8 !== undefined) {
			if (utf8.tokens.length === 0) return undefined
			if (utf8.covered === raw.length && canClose) {
				return Object.freeze([...utf8.tokens, eos])
			}
			if (this.#vocabulary === 0) return undefined
			return this.#trimBpeSafeUtf8(utf8.tokens, raw, simStates)
		}
		const single = this.#encodeForcedSingleBytes(raw)
		if (single === undefined || single.tokens.length === 0 || this.#vocabulary === 0) {
			return undefined
		}
		for (let j = 0; j < single.tokens.length; j += 1) {
			const cutThreads = simStates[j + 1]?.threads ?? []
			if (this.#hasAdmittedExtension(cutThreads, raw.subarray(j, j + 1))) {
				return j > 0 ? Object.freeze(single.tokens.slice(0, j)) : undefined
			}
		}
		const tokens =
			single.covered === raw.length && canClose ? [...single.tokens, eos] : [...single.tokens]
		return Object.freeze(tokens)
	}

	// Trims a candidate forced token sequence at any interior or token-start merge extending across cut.
	#trimBpeSafeUtf8(
		tokens: readonly number[],
		raw: Uint8Array,
		simStates: readonly SchemaMaskState[],
	): readonly number[] | undefined {
		const offsets: number[] = [0]
		for (let index = 0; index < tokens.length; index += 1) {
			const tok = tokens[index]
			if (tok === undefined) return undefined
			const bytes = this.#readTokenBytes(tok)
			if (bytes === undefined || bytes.length === 0) return undefined
			offsets.push((offsets[index] ?? 0) + bytes.length)
		}
		const trim = { k: tokens.length }
		const endCut = offsets[trim.k] ?? 0
		const endThreads = simStates[endCut]?.threads ?? []
		// Phase A checks every byte offset crossing the branch boundary so interior merges (for example `":`) are trimmed.
		for (let p = 0; p < endCut; p += 1) {
			if (this.#hasAdmittedExtension(endThreads, raw.subarray(p, endCut))) {
				for (let j = 0; j < tokens.length; j += 1) {
					const start = offsets[j] ?? 0
					const nextStart = offsets[j + 1] ?? 0
					if (p >= start && p < nextStart) {
						trim.k = j
						break
					}
				}
				break
			}
		}
		// Phase B iterates token-start checks at the trimmed cut until no token boundary can be extended.
		while (trim.k > 0) {
			const cut = offsets[trim.k] ?? 0
			const cutThreads = simStates[cut]?.threads ?? []
			const step = { trimmed: false }
			for (let j = 0; j < trim.k; j += 1) {
				const start = offsets[j] ?? 0
				if (this.#hasAdmittedExtension(cutThreads, raw.subarray(start, cut))) {
					trim.k = j
					step.trimmed = true
					break
				}
			}
			if (!step.trimmed) break
		}
		return trim.k > 0 ? Object.freeze(tokens.slice(0, trim.k)) : undefined
	}

	// Checks in O(log V + tail) whether any admitted vocabulary token strictly starts with `prefix`.
	#hasAdmittedExtension(cutThreads: readonly MaskThread[], prefix: Uint8Array): boolean {
		const sorted = this.#sortedPieces
		if (sorted.length === 0 || prefix.length === 0 || cutThreads.length === 0) return false
		const bounds = { lo: 0, hi: sorted.length }
		while (bounds.lo < bounds.hi) {
			const mid = (bounds.lo + bounds.hi) >>> 1
			const candidate = sorted[mid]
			if (candidate !== undefined && compareTokenBytes(candidate.bytes, prefix) < 0) {
				bounds.lo = mid + 1
			} else {
				bounds.hi = mid
			}
		}
		const lo = bounds.lo
		const first = sorted[lo]
		if (first === undefined || !matchesElements(first.bytes.subarray(0, prefix.length), prefix))
			return false
		const lcp = this.#lcp
		const stack: Array<readonly MaskThread[]> = [cutThreads]
		const cursor = { valid: 0, fail: Number.POSITIVE_INFINITY }
		const tracker = { hasPrev: false }
		for (let i = lo; i < sorted.length; i += 1) {
			if (i > lo && (lcp[i] ?? 0) < prefix.length) break
			const entry = sorted[i]
			if (entry === undefined) continue
			const bytes = entry.bytes
			if (bytes.length <= prefix.length) continue
			const commonTail = tracker.hasPrev ? Math.max(0, (lcp[i] ?? 0) - prefix.length) : 0
			tracker.hasPrev = true
			if (commonTail >= cursor.fail) continue
			const startTail = Math.min(commonTail, cursor.valid)
			const matchedTail = this.#advanceLcpTail(stack, startTail, bytes, prefix.length)
			if (matchedTail === bytes.length - prefix.length) return true
			cursor.valid = matchedTail
			cursor.fail = matchedTail + 1
		}
		return false
	}

	// Advances cached LCP thread stack across `bytes[prefixLen + startTail..]` and returns tail depth.
	#advanceLcpTail(
		stack: Array<readonly MaskThread[]>,
		startTail: number,
		bytes: Uint8Array,
		prefixLen: number,
	): number {
		const tailLen = bytes.length - prefixLen
		for (let d = startTail; d < tailLen; d += 1) {
			const prev = stack[d]
			const byte = bytes[prefixLen + d]
			if (prev === undefined || byte === undefined) return d
			const next = this.#stepByte(prev, byte)
			if (next.length === 0) return d
			stack[d + 1] = next
		}
		return tailLen
	}

	// Encodes the longest complete valid UTF-8 prefix of forced bytes through tokenizer.encode.
	#encodeForcedUtf8(
		raw: Uint8Array,
	): { readonly tokens: readonly number[]; readonly covered: number } | undefined {
		const maxTrim = Math.min(3, raw.length - 1)
		for (let trim = 0; trim <= maxTrim; trim += 1) {
			const slice = raw.subarray(0, raw.length - trim)
			const decoded = attempt(() => SchemaMask.#fatalDecoder.decode(slice))
			if (!decoded.success || decoded.value.length === 0) continue
			const encoded = attempt(() => this.#tokenizer.encode(decoded.value, { special: false }))
			if (!encoded.success) return undefined
			const tokens =
				this.#prefix !== undefined && encoded.value[0] === this.#prefix
					? encoded.value.slice(1)
					: encoded.value
			if (tokens.length === 0) return undefined
			if (!this.#matchesEncodedBytes(tokens, slice)) return undefined
			return { tokens, covered: slice.length }
		}
		return undefined
	}

	// Encodes forced bytes token-by-token through single-byte vocabulary entries when indexed.
	#encodeForcedSingleBytes(
		raw: Uint8Array,
	): { readonly tokens: readonly number[]; readonly covered: number } | undefined {
		if (this.#vocabulary === 0) return undefined
		const tokens: number[] = []
		for (let index = 0; index < raw.length; index += 1) {
			const byte = raw[index]
			if (byte === undefined) break
			const tok = this.#byteTokens[byte] ?? -1
			if (tok === -1 || tok >= this.#vocabulary) break
			tokens.push(tok)
		}
		return tokens.length === 0 ? undefined : { tokens, covered: tokens.length }
	}

	// Verifies that candidate forced token ids decode byte-for-byte to the expected forced byte slice.
	#matchesEncodedBytes(tokens: readonly number[], expected: Uint8Array): boolean {
		const offset = { current: 0 }
		for (const tok of tokens) {
			if (this.#endsSet.has(tok) || this.#specials.has(tok)) return false
			if (this.#vocabulary > 0 && (tok < 0 || tok >= this.#vocabulary)) return false
			const bytes = this.#readTokenBytes(tok)
			if (bytes === undefined || bytes.length === 0) return false
			if (offset.current + bytes.length > expected.length) return false
			for (let index = 0; index < bytes.length; index += 1) {
				if (bytes[index] !== expected[offset.current + index]) return false
			}
			offset.current += bytes.length
		}
		return offset.current === expected.length
	}

	// Builds an immutable canonical SchemaMaskState from live threads.
	#buildState(threads: readonly MaskThread[]): SchemaMaskState {
		const ordered = threads.toSorted((left, right) =>
			left.key < right.key ? -1 : left.key > right.key ? 1 : 0,
		)
		const accepted = ordered.some(
			(thread) =>
				thread.frames.length === 0 ||
				(thread.frames.length === 1 &&
					thread.frames[0]?.phase === 'number' &&
					this.#isCompleteNumber(thread.frames[0].node, thread.frames[0].text)),
		)
		const key = ordered.map((thread) => thread.key).join('|')
		return Object.freeze({
			key,
			accepted,
			free: false,
			threads: Object.freeze(ordered),
		})
	}

	// Builds an immutable MaskThread with a canonical frame-stack key.
	#buildThread(frames: readonly MaskFrame[]): MaskThread {
		const key = frames.map(renderMaskFrameKey).join('/')
		return Object.freeze({
			key,
			frames: Object.freeze(frames),
		})
	}
}
