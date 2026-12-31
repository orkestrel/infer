import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	ClosureField,
	ClosureMaskInterface,
	ClosureMaskOptions,
	ClosureMaskState,
	ClosureRule,
	MaskInterface,
	MaskState,
	TokenizerInterface,
} from '../types.js'
import {
	isObject,
	isSafeInteger,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { CLOSURE_MASK_CACHE_LIMIT, UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import {
	matchesClosurePath,
	matchesClosurePrefix,
	matchesClosureRange,
	parseClosurePath,
	renderClosureStateKey,
} from '../helpers.js'
import { parseUTF8Lead } from '../parsers.js'
import {
	isClosureMaskState,
	isClosureRule,
	isMaskInterface,
	isPositiveInteger,
} from '../validators.js'

/**
 * Enforces dynamic identifier definition/reference closure on top of an inner `MaskInterface`
 * using a byte-level JSON lexical tracker and declarative {@link ClosureRule} definitions.
 *
 * @remarks
 * `ClosureMask` contains zero domain-specific field names and tolerates optional JSON whitespace
 * independently of `SchemaMask.compact`. Inside definition, reference, and selector strings,
 * backslash escapes (`0x5c`) are refused so decoded equality holds directly without escape
 * aliasing. Plain strings lex standard JSON escapes and split multi-byte UTF-8 sequences.
 * Unmatched selector values transition to `'idle'` and delegate `bitset`, `force`, `mask`,
 * `accepts`, and `free` straight to `inner`. When `inner` and closure admit no token in a
 * non-accepted state, `bitset`/`mask` fall back to `tokenizer.ends` and advancing an end token
 * transitions to `'spent'`, preventing deadlock without silently repairing malformed output.
 *
 * @example
 * ```ts
 * const mask = new ClosureMask({ inner, tokenizer, rule })
 * const state = mask.clear()
 * mask.accepts(state) // false
 * ```
 */
export class ClosureMask<
	TInner extends MaskState = MaskState,
> implements ClosureMaskInterface<TInner> {
	static readonly #vocabCache = new WeakMap<
		TokenizerInterface,
		Map<
			number,
			{
				readonly pieces: ReadonlyArray<Uint8Array | undefined>
				readonly quoteOrSlashBits: Uint32Array
				readonly safeAsciiBits: Uint32Array
				readonly safePlainBits: Uint32Array
				readonly maxTokenBytes: number
				readonly byteTokens: Int32Array
				readonly byteEnd: Uint32Array
				readonly charsetCache: Map<
					string,
					{
						readonly headOk: Uint8Array
						readonly tailOk: Uint8Array
						readonly tailBits: Uint32Array
						readonly headTailBits: Uint32Array
						readonly tailLenLe: readonly Uint32Array[]
						readonly tailLenEq: readonly Uint32Array[]
						readonly tailLongBits: Uint32Array
						readonly headTailLenLe: readonly Uint32Array[]
						readonly headTailLenEq: readonly Uint32Array[]
						readonly headTailLongBits: Uint32Array
						readonly maxBucket: number
					}
				>
			}
		>
	>()

	readonly #inner: MaskInterface<TInner>
	readonly #tokenizer: TokenizerInterface
	readonly #rule: ClosureRule
	readonly #ends: readonly number[]
	readonly #endsSet: ReadonlySet<number>
	readonly #specials: ReadonlySet<number>
	readonly #selector: ClosureField | undefined
	readonly #selectorValues: ReadonlyMap<string, number>
	readonly #branches: ReadonlyArray<{
		readonly scopes: ReadonlyArray<{
			readonly name: string
			readonly root: ClosureField | undefined
		}>
		readonly definitions: ReadonlyArray<{
			readonly scope: string
			readonly field: ClosureField
			readonly keyed: boolean
			readonly headOk: Uint8Array | undefined
			readonly tailOk: Uint8Array | undefined
			readonly charsetKey: string | undefined
			readonly limit: number | undefined
			readonly refused: ReadonlySet<string>
			readonly distinct: readonly string[]
			readonly required: boolean
			readonly holderDepth: number
			readonly commitDepth: number | undefined
			readonly blockedFull: ReadonlySet<string>
		}>
		readonly references: ReadonlyArray<{
			readonly field: ClosureField
			readonly scopes: readonly string[]
			readonly literals: readonly string[]
			readonly limit: number | undefined
		}>
		readonly allFields: readonly ClosureField[]
	}>
	readonly #allRuleFields: readonly ClosureField[]
	readonly #bitsetCache = new Map<string, Uint32Array | undefined>()
	readonly #initial: ClosureMaskState<TInner>
	#vocabulary = 0
	#vocabIndex:
		| {
				readonly pieces: ReadonlyArray<Uint8Array | undefined>
				readonly quoteOrSlashBits: Uint32Array
				readonly safeAsciiBits: Uint32Array
				readonly safePlainBits: Uint32Array
				readonly maxTokenBytes: number
				readonly byteTokens: Int32Array
				readonly byteEnd: Uint32Array
				readonly charsetCache: Map<
					string,
					{
						readonly headOk: Uint8Array
						readonly tailOk: Uint8Array
						readonly tailBits: Uint32Array
						readonly headTailBits: Uint32Array
						readonly tailLenLe: readonly Uint32Array[]
						readonly tailLenEq: readonly Uint32Array[]
						readonly tailLongBits: Uint32Array
						readonly headTailLenLe: readonly Uint32Array[]
						readonly headTailLenEq: readonly Uint32Array[]
						readonly headTailLongBits: Uint32Array
						readonly maxBucket: number
					}
				>
		  }
		| undefined

	/**
	 * Creates a closure mask wrapping an inner mask over a tokenizer and validated rule.
	 *
	 * @param options - Inner mask, tokenizer, declarative closure rule, and optional vocabulary bound
	 */
	constructor(options: ClosureMaskOptions<TInner>) {
		const resolved = resolveOptions(
			options,
			{
				inner: requiredOption((value): value is MaskInterface<TInner> => isMaskInterface(value)),
				tokenizer: requiredOption(
					(value): value is TokenizerInterface => isObject(value) && 'bytes' in value,
				),
				rule: requiredOption(isClosureRule),
				vocabulary: optionalOption(isPositiveInteger),
			} satisfies OptionFieldsFor<ClosureMaskOptions<TInner>>,
			{
				door: 'ClosureMask',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'ClosureMask')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		this.#inner = resolved.inner
		this.#tokenizer = resolved.tokenizer
		this.#rule = resolved.rule
		this.#ends = [...resolved.tokenizer.ends]
		this.#endsSet = new Set(resolved.tokenizer.ends)
		this.#specials = resolved.tokenizer.specials
		this.#selector = resolved.rule.selector

		const selectorMap = new Map<string, number>()
		const compiledBranches = resolved.rule.branches.map((branch, branchIndex) => {
			if (branch.values !== undefined) {
				for (const value of branch.values) selectorMap.set(value, branchIndex)
			}
			const literalByScope = new Map<string, Set<string>>()
			for (const ref of branch.references) {
				if (ref.literals === undefined) continue
				for (const scope of ref.scopes) {
					const found = literalByScope.get(scope)
					const bucket = found ?? new Set<string>()
					if (found === undefined) literalByScope.set(scope, bucket)
					for (const lit of ref.literals) bucket.add(lit)
				}
			}
			const definitions = branch.definitions.map((def) => {
				const refused = new Set<string>(def.refused ?? [])
				const scopeLiterals = literalByScope.get(def.scope)
				if (scopeLiterals !== undefined) {
					for (const lit of scopeLiterals) refused.add(lit)
				}
				const headOk =
					def.charset === undefined ? undefined : ClosureMask.#buildAsciiTable(def.charset.head)
				const tailOk =
					def.charset === undefined ? undefined : ClosureMask.#buildAsciiTable(def.charset.tail)
				const charsetKey =
					def.charset === undefined ? undefined : `${def.charset.head}\0${def.charset.tail}`
				const lastRange = ClosureMask.#findLastRangeIndex(def.field)
				const firstRange = ClosureMask.#findFirstRangeIndex(def.field)
				const keyed = def.keyed === true
				const holderDepth = keyed
					? def.field.length
					: firstRange === undefined
						? def.field.length
						: firstRange
				const commitDepth = keyed || lastRange === undefined ? undefined : lastRange + 1
				const blockedFull = new Set<string>()
				if (def.limit !== undefined) {
					for (const item of refused) {
						if (ClosureMask.#countCodePoints(item) === def.limit) blockedFull.add(item)
					}
				}
				return {
					scope: def.scope,
					field: def.field,
					keyed,
					headOk,
					tailOk,
					charsetKey,
					limit: def.limit,
					refused,
					distinct: def.distinct ?? [],
					required: def.required === true,
					holderDepth,
					commitDepth,
					blockedFull,
				}
			})
			const references = branch.references.map((ref) => ({
				field: ref.field,
				scopes: ref.scopes,
				literals: ref.literals ?? [],
				limit: ref.limit,
			}))
			const allFields: ClosureField[] = [
				...definitions.map((def) => def.field),
				...references.map((ref) => ref.field),
			]
			return {
				scopes: branch.scopes.map((scope) => ({ name: scope.name, root: scope.root })),
				definitions,
				references,
				allFields,
			}
		})

		this.#selectorValues = selectorMap
		this.#branches = compiledBranches
		this.#allRuleFields = compiledBranches.flatMap((branch) => branch.allFields)
		const innerInitial = this.#inner.clear()
		const initialBranch = this.#selector === undefined ? 0 : undefined
		this.#initial = this.#makeState('open', innerInitial, initialBranch, [], {}, [])
		if (resolved.vocabulary !== undefined) {
			this.#ensureVocab(resolved.vocabulary)
		}
	}

	get inner(): MaskInterface<TInner> {
		return this.#inner
	}

	get rule(): ClosureRule {
		return this.#rule
	}

	/**
	 * Returns the fresh immutable initial closure mask state.
	 *
	 * @returns The initial mask state
	 */
	clear(): ClosureMaskState<TInner> {
		return this.#initial
	}

	/**
	 * Checks whether `state` represents a complete valid document with no held names or unsatisfied
	 * required definitions.
	 *
	 * @param state - The closure mask state to inspect
	 * @returns True if end-of-generation is admitted; false otherwise
	 */
	accepts(state: ClosureMaskState<TInner>): boolean {
		this.#assertState(state)
		if (state.phase === 'spent') return true
		if (state.phase === 'idle') return this.#innerAccepts(state.inner)
		if (!this.#innerAccepts(state.inner) || state.held.length > 0) return false
		if (state.branch === undefined) return this.#selector === undefined
		const branch = this.#branches[state.branch]
		if (branch === undefined) return false
		for (const def of branch.definitions) {
			if (!def.required) continue
			const names = state.names[def.scope]
			if (names === undefined || names.length === 0) return false
		}
		return true
	}

	/**
	 * Masks disallowed token logits in place for `state`.
	 *
	 * @param state - The current closure mask state
	 * @param logits - Next-token logits modified in place
	 */
	mask(state: ClosureMaskState<TInner>, logits: Float32Array): void {
		this.#assertState(state)
		if (state.phase === 'idle') {
			this.#inner.mask(state.inner, logits)
			return
		}
		if (state.phase === 'spent') {
			this.#maskEndsOnly(logits)
			return
		}
		const words = this.bitset(state, logits.length)
		if (words === undefined) {
			this.#inner.mask(state.inner, logits)
			return
		}
		const length = logits.length
		for (let id = 0; id < length; id += 1) {
			if (((words[id >>> 5] ?? 0) & (1 << (id & 31))) === 0) {
				logits[id] = Number.NEGATIVE_INFINITY
			}
		}
	}

	/**
	 * Advances `state` by one emitted token id across both `inner` and the closure tracker.
	 *
	 * @param state - The current closure mask state
	 * @param token - The emitted token id
	 * @returns The next immutable closure mask state
	 */
	advance(state: ClosureMaskState<TInner>, token: number): ClosureMaskState<TInner> {
		this.#assertState(state)
		if (!isSafeInteger(token) || token < 0) {
			throw new InferError(
				`A closure mask requires a non-negative safe integer token id; it received ${String(token)}.`,
				{ code: 'ARGUMENT', context: { token } },
			)
		}
		if (state.phase === 'spent') {
			if (this.#endsSet.has(token)) return state
			throw new InferError('A spent closure mask admits only end-of-generation tokens.', {
				code: 'ARGUMENT',
				context: { token },
			})
		}
		if (state.phase === 'idle') {
			const nextInner = this.#inner.advance(state.inner, token)
			return this.#makeState('idle', nextInner, state.branch, [], {}, [])
		}
		if (this.#endsSet.has(token)) {
			if (this.accepts(state)) {
				const nextInner = this.#inner.advance(state.inner, token)
				return this.#makeState(
					'spent',
					nextInner,
					state.branch,
					state.frames,
					state.names,
					state.held,
				)
			}
			// Backstop: accept end token into 'spent' only when inner ∩ closure has zero admitted tokens.
			if (this.#vocabulary > 0 && this.#isEmptyIntersection(state, this.#vocabulary)) {
				return this.#makeState(
					'spent',
					state.inner,
					state.branch,
					state.frames,
					state.names,
					state.held,
				)
			}
			throw new InferError('Closure mask refused premature end-of-generation token.', {
				code: 'ARGUMENT',
				context: { token },
			})
		}
		const stepped = this.#stepToken(state, token)
		if (stepped === undefined) {
			throw new InferError(`Closure mask refused token ${String(token)} in current state.`, {
				code: 'ARGUMENT',
				context: { token, key: state.key },
			})
		}
		const nextInner = this.#inner.advance(state.inner, token)
		return this.#makeState(
			stepped.phase,
			nextInner,
			stepped.branch,
			stepped.frames,
			stepped.names,
			stepped.held,
		)
	}

	/**
	 * Returns the longest prefix of `inner.force(state.inner)` admitted by closure transitions, or
	 * undefined when none is admitted.
	 *
	 * @param state - The current closure mask state
	 * @returns Admitted forced token ids, or undefined
	 */
	force(state: ClosureMaskState<TInner>): readonly number[] | undefined {
		this.#assertState(state)
		if (state.phase === 'idle') return this.#inner.force?.(state.inner)
		if (state.phase === 'spent') return undefined
		const candidate = this.#inner.force?.(state.inner)
		if (candidate === undefined || candidate.length === 0) return undefined
		const loop = { cursor: state }
		const prefix: number[] = []
		for (const token of candidate) {
			if (this.#endsSet.has(token)) {
				if (!this.accepts(loop.cursor)) break
				prefix.push(token)
				break
			}
			const stepped = this.#stepToken(loop.cursor, token)
			if (stepped === undefined) break
			const nextInner = this.#inner.advance(loop.cursor.inner, token)
			loop.cursor = this.#makeState(
				stepped.phase,
				nextInner,
				stepped.branch,
				stepped.frames,
				stepped.names,
				stepped.held,
			)
			prefix.push(token)
			if (loop.cursor.phase === 'idle') {
				const tailIndex = prefix.length
				if (tailIndex < candidate.length) {
					prefix.push(...candidate.slice(tailIndex))
				}
				break
			}
		}
		return prefix.length === 0 ? undefined : prefix
	}

	/**
	 * Returns a fresh packed allowed-token bitset of `Math.ceil(vocabulary / 32)` 32-bit words for
	 * `state`, or delegates straight to `inner.bitset` when `phase` is `'idle'`.
	 *
	 * @param state - The current closure mask state
	 * @param vocabulary - The model's vocabulary size
	 * @returns Packed allowed-token bitset, or undefined when idle and unconstrained
	 */
	bitset(state: ClosureMaskState<TInner>, vocabulary: number): Uint32Array | undefined {
		this.#assertState(state)
		if (!isPositiveInteger(vocabulary)) {
			throw new InferError(
				`A closure mask bitset requires a positive safe integer vocabulary size; it received ${String(vocabulary)}.`,
				{ code: 'ARGUMENT', context: { vocabulary } },
			)
		}
		if (state.phase === 'idle') return this.#inner.bitset?.(state.inner, vocabulary)
		if (state.phase === 'spent') return this.#buildEndsBitset(vocabulary)
		const cacheKey = `${String(vocabulary)}:${state.key}`
		const cached = this.#bitsetCache.get(cacheKey)
		if (cached !== undefined) {
			this.#bitsetCache.delete(cacheKey)
			this.#bitsetCache.set(cacheKey, cached)
			return cached.slice()
		}
		const computed = this.#computeBitset(state, vocabulary)
		if (this.#bitsetCache.size >= CLOSURE_MASK_CACHE_LIMIT) {
			const oldest = this.#bitsetCache.keys().next().value
			if (oldest !== undefined) this.#bitsetCache.delete(oldest)
		}
		this.#bitsetCache.set(cacheKey, computed)
		return computed.slice()
	}

	// Checks whether state was produced by a ClosureMask and matches valid structural shape.
	#assertState(state: ClosureMaskState<TInner>): void {
		if (!isClosureMaskState(state)) {
			throw new InferError('A closure mask requires a state its clear or advance built.', {
				code: 'ARGUMENT',
			})
		}
	}

	// Masks every token except `tokenizer.ends` to negative infinity.
	#maskEndsOnly(logits: Float32Array): void {
		const length = logits.length
		for (let id = 0; id < length; id += 1) {
			if (!this.#endsSet.has(id)) logits[id] = Number.NEGATIVE_INFINITY
		}
	}

	// Checks whether `inner` accepts end-of-generation at `innerState`.
	#innerAccepts(innerState: TInner): boolean {
		const candidate: unknown = Reflect.get(this.#inner, 'accepts')
		if (typeof candidate === 'function') {
			return Reflect.apply(candidate, this.#inner, [innerState]) === true
		}
		return innerState.accepted
	}

	// Checks whether `inner ∩ closure` admits zero non-end tokens at `state`.
	#isEmptyIntersection(state: ClosureMaskState<TInner>, vocabulary: number): boolean {
		const words = this.#computeBitsetRaw(state, vocabulary)
		for (let w = 0; w < words.length; w += 1) {
			if ((words[w] ?? 0) !== 0) return false
		}
		return true
	}

	// Computes the allowed-token bitset including the 'spent' end-token backstop.
	#computeBitset(state: ClosureMaskState<TInner>, vocabulary: number): Uint32Array {
		const out = this.#computeBitsetRaw(state, vocabulary)
		let anyAllowed = false
		for (let w = 0; w < out.length; w += 1) {
			if ((out[w] ?? 0) !== 0) {
				anyAllowed = true
				break
			}
		}
		if (!anyAllowed && !this.accepts(state)) {
			for (const endId of this.#ends) {
				if (endId < vocabulary) out[endId >>> 5] = (out[endId >>> 5] ?? 0) | (1 << (endId & 31))
			}
		}
		return out
	}

	// Computes the raw `inner ∩ closure` allowed-token bitset without applying the spent backstop.
	#computeBitsetRaw(state: ClosureMaskState<TInner>, vocabulary: number): Uint32Array {
		const index = this.#ensureVocab(vocabulary)
		const innerWords = this.#readInnerBitset(state.inner, vocabulary)
		const wordCount = Math.ceil(vocabulary / 32)
		const out = new Uint32Array(wordCount)
		const top = state.frames[state.frames.length - 1]

		if (top !== undefined && top.phase === 'string') {
			if (top.role === 'plain' && top.escape === 0 && top.owed === 0) {
				for (let w = 0; w < wordCount; w += 1) {
					const innerWord = innerWords[w] ?? 0
					const allowed = innerWord & (index.safePlainBits[w] ?? 0)
					out[w] = allowed
					const check = innerWord & ~allowed
					if (check !== 0) this.#stepWordBits(state, check, w * 32, out, index.pieces)
				}
				return this.#applyEndsBit(state, out, vocabulary)
			}
			if (top.role === 'selector' && top.owed === 0) {
				for (let w = 0; w < wordCount; w += 1) {
					const innerWord = innerWords[w] ?? 0
					const safe = innerWord & (index.safeAsciiBits[w] ?? 0)
					out[w] = safe
					const rest = innerWord & ~safe
					if (rest !== 0) this.#stepWordBits(state, rest, w * 32, out, index.pieces)
				}
				return this.#applyEndsBit(state, out, vocabulary)
			}
			if (top.role === 'definition' && state.branch !== undefined && top.index !== undefined) {
				const branch = this.#branches[state.branch]
				const def = branch?.definitions[top.index]
				if (def !== undefined) {
					const csIndex =
						def.charsetKey === undefined || def.headOk === undefined || def.tailOk === undefined
							? undefined
							: this.#ensureCharsetIndex(index, def.charsetKey, def.headOk, def.tailOk)
					if (csIndex !== undefined) {
						const len = ClosureMask.#countCodePoints(top.text)
						const isHead = len === 0
						const baseBits = isHead ? csIndex.headTailBits : csIndex.tailBits
						const lenLe = isHead ? csIndex.headTailLenLe : csIndex.tailLenLe
						const lenEq = isHead ? csIndex.headTailLenEq : csIndex.tailLenEq
						const longBits = isHead ? csIndex.headTailLongBits : csIndex.tailLongBits
						const room = def.limit === undefined ? Number.POSITIVE_INFINITY : def.limit - 1 - len
						const exactLen = def.limit === undefined ? -1 : def.limit - len
						const bulkWords =
							room >= index.maxTokenBytes
								? baseBits
								: room >= csIndex.maxBucket
									? lenLe[csIndex.maxBucket]
									: room >= 1
										? lenLe[room]
										: undefined
						const exactWords =
							def.limit === undefined
								? undefined
								: exactLen >= 1 && exactLen <= csIndex.maxBucket
									? lenEq[exactLen]
									: exactLen > csIndex.maxBucket
										? longBits
										: undefined
						for (let w = 0; w < wordCount; w += 1) {
							const innerWord = innerWords[w] ?? 0
							if (innerWord === 0) continue
							const bulk = bulkWords === undefined ? 0 : innerWord & (bulkWords[w] ?? 0)
							out[w] = bulk
							const checkMask =
								(exactWords === undefined ? 0 : (exactWords[w] ?? 0)) |
								(index.quoteOrSlashBits[w] ?? 0)
							const check = innerWord & checkMask & ~bulk
							if (check !== 0) this.#stepWordBits(state, check, w * 32, out, index.pieces)
						}
						return this.#applyEndsBit(state, out, vocabulary)
					}
				}
			}
			if (top.role === 'reference' && state.branch !== undefined && top.index !== undefined) {
				const candidates = this.#collectRefCandidates(state, top.index)
				const prefixBytes = ClosureMask.#textToRawBytes(top.text)
				const nextBytes = new Set<number>()
				const refScan = { exactMatch: false }
				for (const entry of candidates) {
					const bytes = UTF8_ENCODER.encode(entry)
					if (bytes.length < prefixBytes.length) continue
					const matched = ClosureMask.#bytesPrefix(bytes, prefixBytes)
					if (!matched) continue
					if (bytes.length === prefixBytes.length) {
						refScan.exactMatch = true
					} else {
						const nextByte = bytes[prefixBytes.length]
						if (nextByte !== undefined) nextBytes.add(nextByte)
					}
				}
				if (refScan.exactMatch) nextBytes.add(0x22)
				for (const byte of nextBytes) {
					const start = byte === 0 ? 0 : (index.byteEnd[byte - 1] ?? 0)
					const end = index.byteEnd[byte] ?? 0
					for (let pos = start; pos < end; pos += 1) {
						const tid = index.byteTokens[pos] ?? -1
						if (tid < 0 || ((innerWords[tid >>> 5] ?? 0) & (1 << (tid & 31))) === 0) continue
						if (this.#stepToken(state, tid) !== undefined) {
							out[tid >>> 5] = (out[tid >>> 5] ?? 0) | (1 << (tid & 31))
						}
					}
				}
				return this.#applyEndsBit(state, out, vocabulary)
			}
		}

		for (let w = 0; w < wordCount; w += 1) {
			const word = innerWords[w] ?? 0
			if (word !== 0) this.#stepWordBits(state, word, w * 32, out, index.pieces)
		}
		return this.#applyEndsBit(state, out, vocabulary)
	}

	// Tests every set bit in `word` (starting at token offset `base`) through `#stepToken`.
	#stepWordBits(
		state: ClosureMaskState<TInner>,
		word: number,
		base: number,
		out: Uint32Array,
		pieces: ReadonlyArray<Uint8Array | undefined>,
	): void {
		const scan = { bits: word }
		while (scan.bits !== 0) {
			const lsb = scan.bits & -scan.bits
			const bit = 31 - Math.clz32(lsb)
			const tid = base + bit
			if (pieces[tid] !== undefined && this.#stepToken(state, tid) !== undefined) {
				out[tid >>> 5] = (out[tid >>> 5] ?? 0) | (1 << (tid & 31))
			}
			scan.bits ^= lsb
		}
	}

	// Sets end-of-generation bits when `accepts(state)` holds.
	#applyEndsBit(
		state: ClosureMaskState<TInner>,
		out: Uint32Array,
		vocabulary: number,
	): Uint32Array {
		if (!this.accepts(state)) return out
		for (const endId of this.#ends) {
			if (endId < vocabulary) out[endId >>> 5] = (out[endId >>> 5] ?? 0) | (1 << (endId & 31))
		}
		return out
	}

	// Builds a bitset admitting only `tokenizer.ends` tokens.
	#buildEndsBitset(vocabulary: number): Uint32Array {
		const out = new Uint32Array(Math.ceil(vocabulary / 32))
		for (const endId of this.#ends) {
			if (endId < vocabulary) out[endId >>> 5] = (out[endId >>> 5] ?? 0) | (1 << (endId & 31))
		}
		return out
	}

	// Reads `inner.bitset` or probes `inner.mask` over zero logits when `inner.bitset` is absent.
	#readInnerBitset(innerState: TInner, vocabulary: number): Uint32Array {
		const direct = this.#inner.bitset?.(innerState, vocabulary)
		if (direct !== undefined) return direct
		const logits = new Float32Array(vocabulary)
		this.#inner.mask(innerState, logits)
		const words = new Uint32Array(Math.ceil(vocabulary / 32))
		for (let id = 0; id < vocabulary; id += 1) {
			if (logits[id] !== Number.NEGATIVE_INFINITY) {
				words[id >>> 5] = (words[id >>> 5] ?? 0) | (1 << (id & 31))
			}
		}
		return words
	}

	// Steps closure lexer state across one token's UTF-8 bytes; returns undefined when refused.
	#stepToken(
		state: ClosureMaskState<TInner>,
		token: number,
	):
		| {
				readonly phase: 'open' | 'idle'
				readonly branch: number | undefined
				readonly frames: ClosureMaskState<TInner>['frames']
				readonly names: ClosureMaskState<TInner>['names']
				readonly held: ClosureMaskState<TInner>['held']
		  }
		| undefined {
		if (this.#specials.has(token) && !this.#endsSet.has(token)) return undefined
		const bytes = this.#tokenizer.bytes(token)
		if (bytes.length === 0) return undefined
		let phase: 'open' | 'idle' = state.phase === 'idle' ? 'idle' : 'open'
		let branch = state.branch
		let frames: ClosureMaskState<TInner>['frames'] = state.frames
		let names: ClosureMaskState<TInner>['names'] = state.names
		let held: ClosureMaskState<TInner>['held'] = state.held

		for (let i = 0; i < bytes.length; i += 1) {
			if (phase === 'idle') break
			const byte = bytes[i] ?? 0
			const next = this.#stepByte(phase, branch, frames, names, held, byte)
			if (next === undefined) return undefined
			phase = next.phase
			branch = next.branch
			frames = next.frames
			names = next.names
			held = next.held
		}
		return { phase, branch, frames, names, held }
	}

	// Steps closure lexer state by one UTF-8 byte.
	#stepByte(
		phase: 'open',
		branch: number | undefined,
		frames: ClosureMaskState<TInner>['frames'],
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
		byte: number,
	):
		| {
				readonly phase: 'open' | 'idle'
				readonly branch: number | undefined
				readonly frames: ClosureMaskState<TInner>['frames']
				readonly names: ClosureMaskState<TInner>['names']
				readonly held: ClosureMaskState<TInner>['held']
		  }
		| undefined {
		const isSpace = byte === 0x20 || byte === 0x09 || byte === 0x0a || byte === 0x0d
		const top = frames[frames.length - 1]
		if (top === undefined) {
			if (isSpace) return { phase, branch, frames, names, held }
			return this.#openValue(phase, branch, frames, names, held, byte)
		}

		if (top.phase === 'string') {
			return this.#stepStringByte(phase, branch, frames, names, held, top, byte)
		}

		if (top.phase === 'scalar') {
			if (
				(byte >= 0x30 && byte <= 0x39) ||
				(byte >= 0x61 && byte <= 0x7a) ||
				byte === 0x2d ||
				byte === 0x2b ||
				byte === 0x2e ||
				byte === 0x45
			) {
				return { phase, branch, frames, names, held }
			}
			const popped = frames.slice(0, -1)
			const parent = popped[popped.length - 1]
			if (parent === undefined) {
				return isSpace ? { phase, branch, frames: popped, names, held } : undefined
			}
			return this.#stepByte(phase, branch, this.#markContainerAfter(popped), names, held, byte)
		}

		if (top.phase === 'object') {
			if (isSpace) return { phase, branch, frames, names, held }
			if (top.stage === 'open' || top.stage === 'key') {
				if (byte === 0x7d && top.stage === 'open') {
					return this.#closeContainer(phase, branch, frames, names, held)
				}
				if (byte === 0x22) {
					const path = parseClosurePath(frames)
					const defIdx = this.#findKeyedDefinition(branch, path)
					const nextFrames: ClosureMaskState<TInner>['frames'] = [
						...frames.slice(0, -1),
						{ phase: 'object', stage: 'colon', count: top.count },
						{
							phase: 'string',
							role: defIdx === undefined ? 'plain' : 'definition',
							...(defIdx === undefined ? {} : { index: defIdx }),
							text: '',
							escape: 0,
							owed: 0,
						},
					]
					return { phase, branch, frames: nextFrames, names, held }
				}
				return undefined
			}
			if (top.stage === 'colon') {
				if (byte !== 0x3a) return undefined
				const nextFrames: ClosureMaskState<TInner>['frames'] = [
					...frames.slice(0, -1),
					{
						phase: 'object',
						stage: 'value',
						...(top.name === undefined ? {} : { name: top.name }),
						count: top.count,
					},
				]
				return { phase, branch, frames: nextFrames, names, held }
			}
			if (top.stage === 'value') {
				return this.#openValue(phase, branch, frames, names, held, byte)
			}
			// stage === 'after'
			if (byte === 0x2c) {
				const nextFrames: ClosureMaskState<TInner>['frames'] = [
					...frames.slice(0, -1),
					{ phase: 'object', stage: 'key', count: top.count },
				]
				return { phase, branch, frames: nextFrames, names, held }
			}
			if (byte === 0x7d) {
				return this.#closeContainer(phase, branch, frames, names, held)
			}
			return undefined
		}

		// top.phase === 'array'
		if (isSpace) return { phase, branch, frames, names, held }
		if (top.stage === 'open') {
			if (byte === 0x5d) return this.#closeContainer(phase, branch, frames, names, held)
			return this.#openValue(phase, branch, frames, names, held, byte)
		}
		if (top.stage === 'value') {
			return this.#openValue(phase, branch, frames, names, held, byte)
		}
		// stage === 'after'
		if (byte === 0x2c) {
			const nextFrames: ClosureMaskState<TInner>['frames'] = [
				...frames.slice(0, -1),
				{ phase: 'array', stage: 'value', count: top.count },
			]
			return { phase, branch, frames: nextFrames, names, held }
		}
		if (byte === 0x5d) {
			return this.#closeContainer(phase, branch, frames, names, held)
		}
		return undefined
	}

	// Opens any JSON value at the current path and enforces selector-order, empty-set element suppression, and string slot roles.
	#openValue(
		phase: 'open',
		branch: number | undefined,
		frames: ClosureMaskState<TInner>['frames'],
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
		byte: number,
	):
		| {
				readonly phase: 'open' | 'idle'
				readonly branch: number | undefined
				readonly frames: ClosureMaskState<TInner>['frames']
				readonly names: ClosureMaskState<TInner>['names']
				readonly held: ClosureMaskState<TInner>['held']
		  }
		| undefined {
		const path = parseClosurePath(frames)
		const top = frames[frames.length - 1]
		// Before selector closes, forbid entering any rule field (but allow the root and selector path itself).
		if (
			branch === undefined &&
			this.#selector !== undefined &&
			path.length > 0 &&
			!matchesClosurePath(this.#selector, path) &&
			!matchesClosurePrefix(this.#selector, path)
		) {
			for (const ruleField of this.#allRuleFields) {
				if (matchesClosurePath(ruleField, path) || matchesClosurePrefix(ruleField, path)) {
					return undefined
				}
			}
		}
		// Empty-set Layer 2: refuse opening an array element if a descendant reference has zero candidates.
		if (top !== undefined && top.phase === 'array' && branch !== undefined) {
			if (this.#hasEmptyDescendantReference(branch, path, names)) return undefined
		}

		if (byte === 0x7b) {
			return {
				phase,
				branch,
				frames: [...frames, { phase: 'object', stage: 'open', count: 0 }],
				names,
				held,
			}
		}
		if (byte === 0x5b) {
			return {
				phase,
				branch,
				frames: [...frames, { phase: 'array', stage: 'open', count: 0 }],
				names,
				held,
			}
		}
		if (byte === 0x22) {
			if (
				branch === undefined &&
				this.#selector !== undefined &&
				matchesClosurePath(this.#selector, path)
			) {
				return {
					phase,
					branch,
					frames: [...frames, { phase: 'string', role: 'selector', text: '', escape: 0, owed: 0 }],
					names,
					held,
				}
			}
			const refIdx = this.#findReference(branch, path)
			if (refIdx !== undefined) {
				return {
					phase,
					branch,
					frames: [
						...frames,
						{ phase: 'string', role: 'reference', index: refIdx, text: '', escape: 0, owed: 0 },
					],
					names,
					held,
				}
			}
			const defIdx = this.#findValueDefinition(branch, path)
			if (defIdx !== undefined) {
				return {
					phase,
					branch,
					frames: [
						...frames,
						{ phase: 'string', role: 'definition', index: defIdx, text: '', escape: 0, owed: 0 },
					],
					names,
					held,
				}
			}
			return {
				phase,
				branch,
				frames: [...frames, { phase: 'string', role: 'plain', text: '', escape: 0, owed: 0 }],
				names,
				held,
			}
		}
		if (
			(byte >= 0x30 && byte <= 0x39) ||
			byte === 0x2d ||
			byte === 0x74 ||
			byte === 0x66 ||
			byte === 0x6e
		) {
			return { phase, branch, frames: [...frames, { phase: 'scalar' }], names, held }
		}
		return undefined
	}

	// Steps one UTF-8 byte inside an active string frame.
	#stepStringByte(
		phase: 'open',
		branch: number | undefined,
		frames: ClosureMaskState<TInner>['frames'],
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
		top: Extract<ClosureMaskState<TInner>['frames'][number], { readonly phase: 'string' }>,
		byte: number,
	):
		| {
				readonly phase: 'open' | 'idle'
				readonly branch: number | undefined
				readonly frames: ClosureMaskState<TInner>['frames']
				readonly names: ClosureMaskState<TInner>['names']
				readonly held: ClosureMaskState<TInner>['held']
		  }
		| undefined {
		const rest = frames.slice(0, -1)
		if (top.role === 'plain') {
			const parent = rest[rest.length - 1]
			const isKey = parent !== undefined && parent.phase === 'object' && parent.stage === 'colon'
			if (top.owed > 0) {
				if ((byte & 0xc0) !== 0x80) return undefined
				return {
					phase,
					branch,
					frames: [
						...rest,
						{
							...top,
							owed: top.owed - 1,
							...(isKey ? { text: `${top.text}${String.fromCharCode(byte)}` } : {}),
						},
					],
					names,
					held,
				}
			}
			if (top.escape === 1) {
				if (byte === 0x75) {
					return { phase, branch, frames: [...rest, { ...top, escape: 2 }], names, held }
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
					return {
						phase,
						branch,
						frames: [
							...rest,
							{
								...top,
								escape: 0,
								...(isKey ? { text: `${top.text}${String.fromCharCode(byte)}` } : {}),
							},
						],
						names,
						held,
					}
				}
				return undefined
			}
			if (top.escape >= 2) {
				const hex =
					(byte >= 0x30 && byte <= 0x39) ||
					(byte >= 0x41 && byte <= 0x46) ||
					(byte >= 0x61 && byte <= 0x66)
				if (!hex) return undefined
				const nextEscape: 0 | 1 | 2 | 3 | 4 | 5 =
					top.escape === 2 ? 3 : top.escape === 3 ? 4 : top.escape === 4 ? 5 : 0
				return { phase, branch, frames: [...rest, { ...top, escape: nextEscape }], names, held }
			}
			if (byte === 0x5c) {
				return { phase, branch, frames: [...rest, { ...top, escape: 1 }], names, held }
			}
			if (byte === 0x22) {
				return this.#closePlainString(phase, branch, rest, top.text, names, held)
			}
			if (byte < 0x20) return undefined
			if (byte >= 0x80) {
				const lead = parseUTF8Lead(byte)
				if (lead === undefined) return undefined
				return {
					phase,
					branch,
					frames: [
						...rest,
						{
							...top,
							owed: lead[0],
							...(isKey ? { text: `${top.text}${String.fromCharCode(byte)}` } : {}),
						},
					],
					names,
					held,
				}
			}
			if (isKey) {
				return {
					phase,
					branch,
					frames: [...rest, { ...top, text: `${top.text}${String.fromCharCode(byte)}` }],
					names,
					held,
				}
			}
			return { phase, branch, frames, names, held }
		}

		// Refuse backslash escapes inside selector, definition, and reference slots.
		if (byte === 0x5c) return undefined

		if (top.role === 'selector') {
			if (byte === 0x22) {
				const matched = this.#selectorValues.get(top.text)
				const nextFrames = this.#markContainerAfter(rest)
				if (matched === undefined) {
					return { phase: 'idle', branch: undefined, frames: [], names: {}, held: [] }
				}
				return { phase: 'open', branch: matched, frames: nextFrames, names, held }
			}
			if (byte < 0x20 || byte > 0x7e) return undefined
			return {
				phase,
				branch,
				frames: [...rest, { ...top, text: `${top.text}${String.fromCharCode(byte)}` }],
				names,
				held,
			}
		}

		if (top.role === 'definition') {
			if (branch === undefined || top.index === undefined) return undefined
			const def = this.#branches[branch]?.definitions[top.index]
			if (def === undefined) return undefined
			if (byte === 0x22) {
				if (top.text.length === 0) return undefined
				if (this.#isBlockedDefinition(def, top.text, names, held)) return undefined
				const nextFrames = this.#markContainerAfter(rest)
				if (def.keyed) {
					// Keyed definition commits immediately on key close; parent object now expects ':'.
					const parent = rest[rest.length - 1]
					const updatedParent: ClosureMaskState<TInner>['frames'] =
						parent !== undefined && parent.phase === 'object'
							? [
									...rest.slice(0, -1),
									{ phase: 'object', stage: 'colon', name: top.text, count: parent.count },
								]
							: nextFrames
					return {
						phase,
						branch,
						frames: updatedParent,
						names: this.#addScopeName(names, def.scope, top.text),
						held,
					}
				}
				if (def.commitDepth === undefined) {
					return {
						phase,
						branch,
						frames: nextFrames,
						names: this.#addScopeName(names, def.scope, top.text),
						held,
					}
				}
				return {
					phase,
					branch,
					frames: nextFrames,
					names,
					held: [...held, [def.scope, top.text]],
				}
			}
			if (byte < 0x20 || byte > 0x7e) return undefined
			const table = top.text.length === 0 ? def.headOk : def.tailOk
			if (table !== undefined && table[byte] !== 1) return undefined
			const nextText = `${top.text}${String.fromCharCode(byte)}`
			if (def.limit !== undefined) {
				if (nextText.length > def.limit) return undefined
				if (
					nextText.length === def.limit &&
					this.#isBlockedDefinition(def, nextText, names, held)
				) {
					return undefined
				}
			}
			return {
				phase,
				branch,
				frames: [...rest, { ...top, text: nextText }],
				names,
				held,
			}
		}

		// top.role === 'reference'
		if (branch === undefined || top.index === undefined) return undefined
		const candidates = this.#collectRefCandidates({ names, branch }, top.index)
		if (byte === 0x22) {
			const prefix = ClosureMask.#textToRawBytes(top.text)
			for (const candidate of candidates) {
				const candBytes = UTF8_ENCODER.encode(candidate)
				if (ClosureMask.#bytesEqual(prefix, candBytes)) {
					return {
						phase,
						branch,
						frames: this.#markContainerAfter(rest),
						names,
						held,
					}
				}
			}
			return undefined
		}
		if (byte < 0x20) return undefined
		const nextBytes = ClosureMask.#appendByte(ClosureMask.#textToRawBytes(top.text), byte)
		for (const candidate of candidates) {
			const candBytes = UTF8_ENCODER.encode(candidate)
			if (candBytes.length >= nextBytes.length && ClosureMask.#bytesPrefix(candBytes, nextBytes)) {
				return {
					phase,
					branch,
					frames: [...rest, { ...top, text: `${top.text}${String.fromCharCode(byte)}` }],
					names,
					held,
				}
			}
		}
		return undefined
	}

	// Closes a plain string (either object key or value), storing key text on parent object frame.
	#closePlainString(
		phase: 'open',
		branch: number | undefined,
		rest: ClosureMaskState<TInner>['frames'],
		text: string,
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
	): {
		readonly phase: 'open'
		readonly branch: number | undefined
		readonly frames: ClosureMaskState<TInner>['frames']
		readonly names: ClosureMaskState<TInner>['names']
		readonly held: ClosureMaskState<TInner>['held']
	} {
		const parent = rest[rest.length - 1]
		if (parent !== undefined && parent.phase === 'object' && parent.stage === 'colon') {
			return {
				phase,
				branch,
				frames: [
					...rest.slice(0, -1),
					{ phase: 'object', stage: 'colon', name: text, count: parent.count },
				],
				names,
				held,
			}
		}
		return {
			phase,
			branch,
			frames: this.#markContainerAfter(rest),
			names,
			held,
		}
	}

	// Closes an object or array container after checking required definitions, committing held names, and resetting scope roots.
	#closeContainer(
		phase: 'open',
		branch: number | undefined,
		frames: ClosureMaskState<TInner>['frames'],
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
	):
		| {
				readonly phase: 'open'
				readonly branch: number | undefined
				readonly frames: ClosureMaskState<TInner>['frames']
				readonly names: ClosureMaskState<TInner>['names']
				readonly held: ClosureMaskState<TInner>['held']
		  }
		| undefined {
		const top = frames[frames.length - 1]
		if (top === undefined || (top.phase !== 'object' && top.phase !== 'array')) return undefined
		const containerPath = parseClosurePath(frames.slice(0, -1))
		const nextState = { names, held }

		if (branch !== undefined) {
			const compiled = this.#branches[branch]
			if (compiled !== undefined) {
				// Enforce required definitions whose holder is closing at this exact container path.
				for (const def of compiled.definitions) {
					if (!def.required) continue
					const holderPath = def.field.slice(0, def.holderDepth)
					if (
						holderPath.length === containerPath.length &&
						matchesClosurePath(holderPath, containerPath) &&
						top.count === 0
					) {
						return undefined
					}
				}
				// Commit held value definitions whose enclosing range element is closing.
				if (nextState.held.length > 0) {
					const closeDepth = frames.length - 1
					const leftHeld: Array<readonly [string, string]> = []
					for (const pair of nextState.held) {
						const [scope, name] = pair
						const shouldCommit = compiled.definitions.some(
							(def) =>
								def.scope === scope &&
								def.commitDepth !== undefined &&
								def.commitDepth === closeDepth &&
								matchesClosurePrefix(def.field, containerPath),
						)
						if (shouldCommit) {
							nextState.names = this.#addScopeName(nextState.names, scope, name)
						} else {
							leftHeld.push(pair)
						}
					}
					nextState.held = leftHeld
				}
				// Reset scopes whose declared root matches the closing container path.
				for (const scope of compiled.scopes) {
					if (scope.root !== undefined && matchesClosurePath(scope.root, containerPath)) {
						if (nextState.names[scope.name] !== undefined) {
							const copy: Record<string, readonly string[]> = { ...nextState.names }
							delete copy[scope.name]
							nextState.names = copy
						}
						if (nextState.held.some(([heldScope]) => heldScope === scope.name)) {
							nextState.held = nextState.held.filter(([heldScope]) => heldScope !== scope.name)
						}
					}
				}
			}
		}

		const popped = frames.slice(0, -1)
		return {
			phase,
			branch,
			frames: popped.length === 0 ? [] : this.#markContainerAfter(popped),
			names: nextState.names,
			held: nextState.held,
		}
	}

	// Marks the innermost container frame as awaiting a comma or closing delimiter and increments its element count.
	#markContainerAfter(
		frames: ClosureMaskState<TInner>['frames'],
	): ClosureMaskState<TInner>['frames'] {
		const last = frames[frames.length - 1]
		if (last === undefined) return frames
		if (last.phase === 'object') {
			return [...frames.slice(0, -1), { phase: 'object', stage: 'after', count: last.count + 1 }]
		}
		if (last.phase === 'array') {
			return [...frames.slice(0, -1), { phase: 'array', stage: 'after', count: last.count + 1 }]
		}
		return frames
	}

	// Checks whether `name` is refused, already committed in own/distinct scopes, or staged in `held`.
	#isBlockedDefinition(
		def: {
			readonly scope: string
			readonly refused: ReadonlySet<string>
			readonly distinct: readonly string[]
		},
		name: string,
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
	): boolean {
		if (def.refused.has(name)) return true
		const own = names[def.scope]
		if (own !== undefined && own.includes(name)) return true
		for (const other of def.distinct) {
			const list = names[other]
			if (list !== undefined && list.includes(name)) return true
		}
		for (const [heldScope, heldName] of held) {
			if (heldName === name && (heldScope === def.scope || def.distinct.includes(heldScope))) {
				return true
			}
		}
		return false
	}

	// Returns the compiled branch definition matching object keys at `path`, or undefined.
	#findKeyedDefinition(
		branch: number | undefined,
		path: ReadonlyArray<string | number>,
	): number | undefined {
		if (branch === undefined) return undefined
		const defs = this.#branches[branch]?.definitions
		if (defs === undefined) return undefined
		for (let i = 0; i < defs.length; i += 1) {
			const def = defs[i]
			if (def !== undefined && def.keyed && matchesClosurePath(def.field, path)) return i
		}
		return undefined
	}

	// Returns the compiled branch definition matching a string value at `path`, or undefined.
	#findValueDefinition(
		branch: number | undefined,
		path: ReadonlyArray<string | number>,
	): number | undefined {
		if (branch === undefined) return undefined
		const defs = this.#branches[branch]?.definitions
		if (defs === undefined) return undefined
		for (let i = 0; i < defs.length; i += 1) {
			const def = defs[i]
			if (def !== undefined && !def.keyed && matchesClosurePath(def.field, path)) return i
		}
		return undefined
	}

	// Returns the compiled branch reference matching a string value at `path`, or undefined.
	#findReference(
		branch: number | undefined,
		path: ReadonlyArray<string | number>,
	): number | undefined {
		if (branch === undefined) return undefined
		const refs = this.#branches[branch]?.references
		if (refs === undefined) return undefined
		for (let i = 0; i < refs.length; i += 1) {
			const ref = refs[i]
			if (ref !== undefined && matchesClosurePath(ref.field, path)) return i
		}
		return undefined
	}

	// Checks whether opening an element in the innermost array enclosing a reference leads to zero candidates.
	#hasEmptyDescendantReference(
		branch: number,
		arrayPath: ReadonlyArray<string | number>,
		names: ClosureMaskState<TInner>['names'],
	): boolean {
		const compiled = this.#branches[branch]
		if (compiled === undefined) return false
		const parentIdx = arrayPath[arrayPath.length - 1]
		if (typeof parentIdx !== 'number') return false
		const arrPath = arrayPath.slice(0, -1)
		for (let i = 0; i < compiled.references.length; i += 1) {
			const ref = compiled.references[i]
			if (ref === undefined || ref.field.length <= arrPath.length) continue
			// Only block the innermost array directly containing the reference so outer containers with empty inner arrays still open.
			const lastRange = ClosureMask.#findLastRangeIndex(ref.field)
			if (lastRange !== undefined && lastRange !== arrPath.length) continue
			if (lastRange === undefined) {
				const lastNum = ref.field.findLastIndex((seg) => typeof seg === 'number')
				if (lastNum !== arrPath.length) continue
			}
			const prefixMatch = matchesClosurePath(ref.field.slice(0, arrPath.length), arrPath)
			const seg = ref.field[arrPath.length]
			if (!prefixMatch || seg === undefined || typeof seg === 'string') continue
			if (typeof seg === 'number' ? seg !== parentIdx : !matchesClosureRange(seg, parentIdx)) {
				continue
			}
			if (this.#collectRefCandidates({ names, branch }, i).length === 0) {
				// Skip blocking when a sibling definition inside the same element populates a scope read by this reference (for example, SSA `id` + optional `left`).
				const suppliedByElement = compiled.definitions.some((def) => {
					if (!ref.scopes.includes(def.scope) || def.field.length <= arrPath.length) return false
					if (!matchesClosurePath(def.field.slice(0, arrPath.length), arrPath)) return false
					const defSeg = def.field[arrPath.length]
					if (defSeg === undefined || typeof defSeg === 'string') return false
					return typeof defSeg === 'number'
						? defSeg === parentIdx
						: matchesClosureRange(defSeg, parentIdx)
				})
				if (!suppliedByElement) return true
			}
		}
		return false
	}

	// Collects admitted candidate strings for reference index `refIndex` respecting `limit`.
	#collectRefCandidates(
		state: { readonly branch?: number; readonly names: ClosureMaskState<TInner>['names'] },
		refIndex: number,
	): readonly string[] {
		if (state.branch === undefined) return []
		const ref = this.#branches[state.branch]?.references[refIndex]
		if (ref === undefined) return []
		const out: string[] = []
		const seen = new Set<string>()
		for (const scope of ref.scopes) {
			const list = state.names[scope]
			if (list === undefined) continue
			for (const name of list) {
				if (seen.has(name)) continue
				if (ref.limit !== undefined && ClosureMask.#countCodePoints(name) > ref.limit) continue
				seen.add(name)
				out.push(name)
			}
		}
		for (const literal of ref.literals) {
			if (seen.has(literal)) continue
			if (ref.limit !== undefined && ClosureMask.#countCodePoints(literal) > ref.limit) continue
			seen.add(literal)
			out.push(literal)
		}
		return out
	}

	// Returns a new frozen `names` record with `name` appended to `scope`.
	#addScopeName(
		names: ClosureMaskState<TInner>['names'],
		scope: string,
		name: string,
	): ClosureMaskState<TInner>['names'] {
		const prev = names[scope] ?? []
		if (prev.includes(name)) return names
		return Object.freeze({ ...names, [scope]: Object.freeze([...prev, name]) })
	}

	// Builds one frozen immutable `ClosureMaskState` with canonical key.
	#makeState(
		phase: 'open' | 'idle' | 'spent',
		inner: TInner,
		branch: number | undefined,
		frames: ClosureMaskState<TInner>['frames'],
		names: ClosureMaskState<TInner>['names'],
		held: ClosureMaskState<TInner>['held'],
	): ClosureMaskState<TInner> {
		const frozenFrames = Object.freeze(frames.map((frame) => Object.freeze(frame)))
		const accepted =
			phase === 'spent' ||
			(phase === 'idle'
				? this.#innerAccepts(inner)
				: this.#innerAccepts(inner) &&
					held.length === 0 &&
					this.#allRequiredSatisfied(branch, names))
		const free = phase === 'idle' ? inner.free : false
		const key = renderClosureStateKey(phase, inner.key, branch, frozenFrames, names, held)
		const frozenHeld: ReadonlyArray<readonly [scope: string, name: string]> = Object.freeze(
			held.map((pair): readonly [scope: string, name: string] => Object.freeze([pair[0], pair[1]])),
		)
		return Object.freeze({
			key,
			accepted,
			free,
			phase,
			inner,
			...(branch === undefined ? {} : { branch }),
			frames: frozenFrames,
			names,
			held: frozenHeld,
		})
	}

	// Checks whether every required definition of `branch` holds at least one committed name.
	#allRequiredSatisfied(
		branch: number | undefined,
		names: ClosureMaskState<TInner>['names'],
	): boolean {
		if (branch === undefined) return this.#selector === undefined
		const compiled = this.#branches[branch]
		if (compiled === undefined) return false
		for (const def of compiled.definitions) {
			if (!def.required) continue
			const list = names[def.scope]
			if (list === undefined || list.length === 0) return false
		}
		return true
	}

	// Ensures per-(tokenizer, vocabulary) fast byte indices are initialized.
	#ensureVocab(vocabulary: number): {
		readonly pieces: ReadonlyArray<Uint8Array | undefined>
		readonly quoteOrSlashBits: Uint32Array
		readonly safeAsciiBits: Uint32Array
		readonly safePlainBits: Uint32Array
		readonly maxTokenBytes: number
		readonly byteTokens: Int32Array
		readonly byteEnd: Uint32Array
		readonly charsetCache: Map<
			string,
			{
				readonly headOk: Uint8Array
				readonly tailOk: Uint8Array
				readonly tailBits: Uint32Array
				readonly headTailBits: Uint32Array
				readonly tailLenLe: readonly Uint32Array[]
				readonly tailLenEq: readonly Uint32Array[]
				readonly tailLongBits: Uint32Array
				readonly headTailLenLe: readonly Uint32Array[]
				readonly headTailLenEq: readonly Uint32Array[]
				readonly headTailLongBits: Uint32Array
				readonly maxBucket: number
			}
		>
	} {
		if (this.#vocabIndex !== undefined && this.#vocabulary === vocabulary) return this.#vocabIndex
		const foundByVocab = ClosureMask.#vocabCache.get(this.#tokenizer)
		const byVocab = foundByVocab ?? new Map()
		if (foundByVocab === undefined) ClosureMask.#vocabCache.set(this.#tokenizer, byVocab)
		const cached = byVocab.get(vocabulary)
		if (cached !== undefined) {
			this.#vocabulary = vocabulary
			this.#vocabIndex = cached
			return cached
		}
		const wordCount = Math.ceil(vocabulary / 32)
		const pieces: Array<Uint8Array | undefined> = new Array(vocabulary)
		const quoteOrSlashBits = new Uint32Array(wordCount)
		const safeAsciiBits = new Uint32Array(wordCount)
		const safePlainBits = new Uint32Array(wordCount)
		const counts = new Uint32Array(256)
		let maxTokenBytes = 0
		for (let id = 0; id < vocabulary; id += 1) {
			if (this.#specials.has(id) && !this.#endsSet.has(id)) {
				pieces[id] = undefined
				continue
			}
			const bytes = this.#tokenizer.bytes(id)
			if (bytes.length === 0 || (this.#endsSet.has(id) && this.#specials.has(id))) {
				pieces[id] = undefined
				continue
			}
			pieces[id] = bytes
			if (bytes.length > maxTokenBytes) maxTokenBytes = bytes.length
			const first = bytes[0] ?? 0
			counts[first] = (counts[first] ?? 0) + 1
			const scan = { ascii: true, plain: true, hasQuoteOrSlash: false, owed: 0 }
			for (let j = 0; j < bytes.length; j += 1) {
				const b = bytes[j] ?? 0
				if (scan.owed > 0) {
					scan.ascii = false
					if ((b & 0xc0) === 0x80) {
						scan.owed -= 1
					} else {
						scan.plain = false
						scan.owed = 0
						if (b === 0x22 || b === 0x5c) scan.hasQuoteOrSlash = true
					}
					continue
				}
				if (b === 0x22 || b === 0x5c) {
					scan.hasQuoteOrSlash = true
					scan.ascii = false
					scan.plain = false
				} else if (b < 0x20 || b === 0x7f) {
					scan.ascii = false
					if (b < 0x20) scan.plain = false
				} else if (b >= 0x80) {
					scan.ascii = false
					const lead = parseUTF8Lead(b)
					if (lead === undefined) {
						scan.plain = false
					} else {
						scan.owed = lead[0]
					}
				}
			}
			if (scan.owed !== 0) scan.plain = false
			if (scan.hasQuoteOrSlash) {
				quoteOrSlashBits[id >>> 5] = (quoteOrSlashBits[id >>> 5] ?? 0) | (1 << (id & 31))
			}
			if (scan.ascii) {
				safeAsciiBits[id >>> 5] = (safeAsciiBits[id >>> 5] ?? 0) | (1 << (id & 31))
			}
			if (scan.plain) {
				safePlainBits[id >>> 5] = (safePlainBits[id >>> 5] ?? 0) | (1 << (id & 31))
			}
		}
		const byteEnd = new Uint32Array(256)
		let total = 0
		for (let b = 0; b < 256; b += 1) {
			total += counts[b] ?? 0
			byteEnd[b] = total
		}
		const cursor = new Uint32Array(256)
		for (let b = 1; b < 256; b += 1) cursor[b] = byteEnd[b - 1] ?? 0
		const byteTokens = new Int32Array(total)
		for (let id = 0; id < vocabulary; id += 1) {
			const bytes = pieces[id]
			if (bytes === undefined) continue
			const first = bytes[0] ?? 0
			const pos = cursor[first] ?? 0
			byteTokens[pos] = id
			cursor[first] = pos + 1
		}
		// Also exclude non-special zero-length tokens and leave `ends` handled by `#applyEndsBit`.
		const built = {
			pieces,
			quoteOrSlashBits,
			safeAsciiBits,
			safePlainBits,
			maxTokenBytes,
			byteTokens,
			byteEnd,
			charsetCache: new Map(),
		}
		byVocab.set(vocabulary, built)
		this.#vocabulary = vocabulary
		this.#vocabIndex = built
		return built
	}

	// Lazily builds token bitsets and per-length prefix buckets for one ASCII head/tail charset pair.
	#ensureCharsetIndex(
		vocab: {
			readonly pieces: ReadonlyArray<Uint8Array | undefined>
			readonly safePlainBits: Uint32Array
			readonly maxTokenBytes: number
			readonly charsetCache: Map<
				string,
				{
					readonly headOk: Uint8Array
					readonly tailOk: Uint8Array
					readonly tailBits: Uint32Array
					readonly headTailBits: Uint32Array
					readonly tailLenLe: readonly Uint32Array[]
					readonly tailLenEq: readonly Uint32Array[]
					readonly tailLongBits: Uint32Array
					readonly headTailLenLe: readonly Uint32Array[]
					readonly headTailLenEq: readonly Uint32Array[]
					readonly headTailLongBits: Uint32Array
					readonly maxBucket: number
				}
			>
		},
		charsetKey: string,
		headOk: Uint8Array,
		tailOk: Uint8Array,
	): {
		readonly headOk: Uint8Array
		readonly tailOk: Uint8Array
		readonly tailBits: Uint32Array
		readonly headTailBits: Uint32Array
		readonly tailLenLe: readonly Uint32Array[]
		readonly tailLenEq: readonly Uint32Array[]
		readonly tailLongBits: Uint32Array
		readonly headTailLenLe: readonly Uint32Array[]
		readonly headTailLenEq: readonly Uint32Array[]
		readonly headTailLongBits: Uint32Array
		readonly maxBucket: number
	} {
		const cached = vocab.charsetCache.get(charsetKey)
		if (cached !== undefined) return cached
		const wordCount = vocab.safePlainBits.length
		const maxBucket = Math.min(vocab.maxTokenBytes, 32)
		const tailBits = new Uint32Array(wordCount)
		const headTailBits = new Uint32Array(wordCount)
		const tailLenEq = Array.from({ length: maxBucket + 1 }, () => new Uint32Array(wordCount))
		const headTailLenEq = Array.from({ length: maxBucket + 1 }, () => new Uint32Array(wordCount))
		const tailLongBits = new Uint32Array(wordCount)
		const headTailLongBits = new Uint32Array(wordCount)
		for (let id = 0; id < vocab.pieces.length; id += 1) {
			const bytes = vocab.pieces[id]
			if (bytes === undefined) continue
			const wordIdx = id >>> 5
			const bit = 1 << (id & 31)
			const scan = { allTail: true, headTail: true }
			for (let j = 0; j < bytes.length; j += 1) {
				const b = bytes[j] ?? 0
				if (b >= 128) {
					scan.allTail = false
					scan.headTail = false
					break
				}
				if (tailOk[b] !== 1) scan.allTail = false
				if (j === 0 ? headOk[b] !== 1 : tailOk[b] !== 1) scan.headTail = false
				if (!scan.allTail && !scan.headTail) break
			}
			if (scan.allTail) {
				tailBits[wordIdx] = (tailBits[wordIdx] ?? 0) | bit
				const bucket = bytes.length <= maxBucket ? tailLenEq[bytes.length] : tailLongBits
				if (bucket !== undefined) bucket[wordIdx] = (bucket[wordIdx] ?? 0) | bit
			}
			if (scan.headTail) {
				headTailBits[wordIdx] = (headTailBits[wordIdx] ?? 0) | bit
				const bucket = bytes.length <= maxBucket ? headTailLenEq[bytes.length] : headTailLongBits
				if (bucket !== undefined) bucket[wordIdx] = (bucket[wordIdx] ?? 0) | bit
			}
		}
		const tailLenLe = Array.from({ length: maxBucket + 1 }, () => new Uint32Array(wordCount))
		const headTailLenLe = Array.from({ length: maxBucket + 1 }, () => new Uint32Array(wordCount))
		for (let len = 1; len <= maxBucket; len += 1) {
			const prevTail = tailLenLe[len - 1]
			const curTail = tailLenLe[len]
			const eqTail = tailLenEq[len]
			const prevHead = headTailLenLe[len - 1]
			const curHead = headTailLenLe[len]
			const eqHead = headTailLenEq[len]
			if (
				prevTail === undefined ||
				curTail === undefined ||
				eqTail === undefined ||
				prevHead === undefined ||
				curHead === undefined ||
				eqHead === undefined
			) {
				continue
			}
			for (let w = 0; w < wordCount; w += 1) {
				curTail[w] = (prevTail[w] ?? 0) | (eqTail[w] ?? 0)
				curHead[w] = (prevHead[w] ?? 0) | (eqHead[w] ?? 0)
			}
		}
		const built = {
			headOk,
			tailOk,
			tailBits,
			headTailBits,
			tailLenLe,
			tailLenEq,
			tailLongBits,
			headTailLenLe,
			headTailLenEq,
			headTailLongBits,
			maxBucket,
		}
		vocab.charsetCache.set(charsetKey, built)
		return built
	}

	static #buildAsciiTable(chars: string): Uint8Array {
		const table = new Uint8Array(128)
		for (let i = 0; i < chars.length; i += 1) {
			const code = chars.charCodeAt(i)
			if (code < 128) table[code] = 1
		}
		return table
	}

	static #findFirstRangeIndex(field: ClosureField): number | undefined {
		for (let i = 0; i < field.length; i += 1) {
			if (Array.isArray(field[i])) return i
		}
		return undefined
	}

	static #findLastRangeIndex(field: ClosureField): number | undefined {
		for (let i = field.length - 1; i >= 0; i -= 1) {
			if (Array.isArray(field[i])) return i
		}
		return undefined
	}

	static #countCodePoints(text: string): number {
		const counter = { count: 0 }
		for (const _ of text) counter.count += 1
		return counter.count
	}

	static #textToRawBytes(text: string): Uint8Array {
		const out = new Uint8Array(text.length)
		for (let i = 0; i < text.length; i += 1) out[i] = text.charCodeAt(i) & 0xff
		return out
	}

	static #appendByte(bytes: Uint8Array, byte: number): Uint8Array {
		const out = new Uint8Array(bytes.length + 1)
		out.set(bytes)
		out[bytes.length] = byte
		return out
	}

	static #bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
		if (left.length !== right.length) return false
		for (let i = 0; i < left.length; i += 1) {
			if (left[i] !== right[i]) return false
		}
		return true
	}

	static #bytesPrefix(full: Uint8Array, prefix: Uint8Array): boolean {
		for (let i = 0; i < prefix.length; i += 1) {
			if (full[i] !== prefix[i]) return false
		}
		return true
	}
}
