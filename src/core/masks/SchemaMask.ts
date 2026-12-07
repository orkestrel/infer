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
	isNumber,
	isObject,
	optionalOption,
	optionFaultToError,
	parseJSON,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { UTF8_ENCODER } from '../constants.js'
import { InferError } from '../errors.js'
import { isPositiveInteger, isSchemaGrammar, isSchemaMaskState } from '../validators.js'

/**
 * Enforces a compiled JSON Schema grammar over next-token logits, lazily caching `Uint32Array`
 * valid-token bitmasks per grammar state across byte-level BPE pieces and split multi-byte UTF-8
 * sequences.
 *
 * @remarks
 * Operates at the UTF-8 byte level over `tokenizer.bytes(id)`, grouping vocabulary tokens by first
 * byte so each unseen grammar state inspects only tokens whose opening byte is valid. Non-accepting
 * states mask every token in `tokenizer.ends` to `-Infinity`; accepting root completion states admit
 * `tokenizer.ends` and mask trailing non-end tokens. Construction refuses an invalid grammar or
 * non-positive vocabulary size with the `ARGUMENT` code.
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
	readonly #grammar: SchemaGrammar
	readonly #tokenizer: TokenizerInterface
	readonly #ends: readonly number[]
	readonly #endsSet: ReadonlySet<number>
	readonly #nullBytes: Uint8Array
	readonly #trueBytes: Uint8Array
	readonly #falseBytes: Uint8Array
	readonly #initial: SchemaMaskState
	readonly #done: SchemaMaskState
	readonly #cache = new Map<string, Uint32Array>()
	#vocabulary = 0
	#pieces: ReadonlyArray<Uint8Array | undefined> = []
	#buckets: ReadonlyArray<readonly number[]> = []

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
						isObject(value) && 'ends' in value && 'bytes' in value,
				),
				vocabulary: optionalOption(isNumber),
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
		this.#ends = [...resolved.tokenizer.ends]
		this.#endsSet = new Set(resolved.tokenizer.ends)
		this.#nullBytes = UTF8_ENCODER.encode('null')
		this.#trueBytes = UTF8_ENCODER.encode('true')
		this.#falseBytes = UTF8_ENCODER.encode('false')
		const rootFrame: MaskFrame = { phase: 'value', node: this.#grammar.root, spaced: true }
		this.#initial = this.#buildState([this.#buildThread([rootFrame])])
		this.#done = Object.freeze({
			key: 'done',
			accepted: true,
			free: false,
			threads: Object.freeze([]),
		})
		if (resolved.vocabulary !== undefined) {
			this.#indexVocabulary(resolved.vocabulary)
		}
	}

	get grammar(): SchemaGrammar {
		return this.#grammar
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
		if (this.#vocabulary !== logits.length) {
			this.#indexVocabulary(logits.length)
		}
		const cached = this.#cache.get(state.key)
		const bitmask = cached ?? this.#computeBitmask(state)
		if (cached === undefined) {
			this.#cache.set(state.key, bitmask)
		}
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

	// Builds cached token byte pieces and first-byte buckets for a vocabulary size.
	#indexVocabulary(vocabulary: number): void {
		this.#cache.clear()
		this.#vocabulary = vocabulary
		const pieces: Array<Uint8Array | undefined> = Array.from(
			{ length: vocabulary },
			() => undefined,
		)
		const buckets: number[][] = Array.from({ length: 256 }, () => [])
		for (let id = 0; id < vocabulary; id += 1) {
			if (this.#endsSet.has(id)) continue
			const bytes = this.#readTokenBytes(id)
			if (bytes === undefined || bytes.length === 0) continue
			pieces[id] = bytes
			const lead = bytes[0]
			if (lead !== undefined) {
				buckets[lead]?.push(id)
			}
		}
		this.#pieces = pieces
		this.#buckets = buckets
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

	// Computes the Uint32Array valid-token bitmask for one grammar state using first-byte buckets.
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
		for (let byte = 0; byte < 256; byte += 1) {
			const bucket = this.#buckets[byte]
			if (bucket === undefined || bucket.length === 0) continue
			const afterFirst = this.#stepByte(state.threads, byte)
			if (afterFirst.length === 0) continue
			for (let index = 0; index < bucket.length; index += 1) {
				const tokenId = bucket[index]
				if (tokenId === undefined) continue
				const bytes = this.#pieces[tokenId]
				if (bytes === undefined) continue
				const allowed =
					bytes.length === 1 ? true : this.#stepBytesFrom(afterFirst, bytes, 1).length > 0
				if (allowed) {
					const wordIndex = tokenId >>> 5
					words[wordIndex] = (words[wordIndex] ?? 0) | (1 << (tokenId & 31))
				}
			}
		}
		return words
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
				return this.#stepValue(rest, top.node, top.spaced, byte)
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
		}
	}

	// Steps a value frame expecting any JSON value admitted by grammar.nodes[nodeIndex].
	#stepValue(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		spaced: boolean,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (!spaced && SchemaMask.#isSpace(byte)) {
			return [[...rest, { phase: 'value', node: nodeIndex, spaced: true }]]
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
									pending: 0,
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
					? [[...rest, { phase: 'array', node: nodeIndex, stage: 'open', count: 0, spaced: false }]]
					: []
			case 'object':
				return byte === 0x7b
					? [
							[
								...rest,
								{ phase: 'object', node: nodeIndex, stage: 'open', seen: [], spaced: false },
							],
						]
					: []
			case 'union':
				return node.branches.flatMap((branch) => this.#stepValue(rest, branch, true, byte))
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
						pending: 0,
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
			return [[...rest, { phase: 'array', node: -1, stage: 'open', count: 0, spaced: false }]]
		}
		if (rest.length < 20 && byte === 0x7b) {
			return [[...rest, { phase: 'object', node: -1, stage: 'open', seen: [], spaced: false }]]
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
		const continuing: number[] = []
		const completed: Array<readonly MaskFrame[]> = []
		for (const choice of choices) {
			const literal = node.values[choice]
			if (literal === undefined || literal[offset] !== byte) continue
			if (offset + 1 === literal.length) {
				if (completed.length === 0) completed.push(rest)
			} else {
				continuing.push(choice)
			}
		}
		return continuing.length > 0
			? [
					...completed,
					[...rest, { phase: 'enum', node: nodeIndex, offset: offset + 1, choices: continuing }],
				]
			: completed
	}

	// Steps a JSON string interior frame, handling escapes, length bounds, and split multi-byte UTF-8.
	#stepString(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'string' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (frame.pending > 0) {
			if (byte < frame.low || byte > frame.high) return []
			const remaining = frame.pending - 1
			if (remaining > 0) {
				return [[...rest, { ...frame, pending: remaining, low: 0x80, high: 0xbf }]]
			}
			const nextLength = SchemaMask.#advanceLength(
				frame.length,
				frame.astral ? 2 : 1,
				frame.min,
				frame.max,
			)
			return [
				[
					...rest,
					{ ...frame, length: nextLength, pending: 0, low: 0x80, high: 0xbf, astral: false },
				],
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
				const nextLength = SchemaMask.#advanceLength(frame.length, 1, frame.min, frame.max)
				return [[...rest, { ...frame, escape: 0, length: nextLength }]]
			}
			return []
		}
		if (frame.escape >= 2) {
			if (!SchemaMask.#isHex(byte)) return []
			if (frame.escape < 5) {
				const nextEscape = frame.escape === 2 ? 3 : frame.escape === 3 ? 4 : 5
				return [[...rest, { ...frame, escape: nextEscape }]]
			}
			const nextLength = SchemaMask.#advanceLength(frame.length, 1, frame.min, frame.max)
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
			const nextLength = SchemaMask.#advanceLength(frame.length, 1, frame.min, frame.max)
			return [[...rest, { ...frame, length: nextLength }]]
		}
		const utf8 = SchemaMask.#readUtf8Lead(byte)
		if (utf8 === undefined) return []
		const units = utf8[3] ? 2 : 1
		if (frame.max !== undefined && frame.length + units > frame.max) return []
		return [[...rest, { ...frame, pending: utf8[0], low: utf8[1], high: utf8[2], astral: utf8[3] }]]
	}

	// Steps a JSON number frame, extending the prefix or closing the number into its parent container.
	#stepNumber(
		rest: readonly MaskFrame[],
		nodeIndex: number,
		text: string,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		const results: Array<readonly MaskFrame[]> = []
		if (SchemaMask.#isNumberChar(byte)) {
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
		const min = rawNode !== undefined && rawNode.form === 'array' ? rawNode.min : 0
		const max = rawNode !== undefined && rawNode.form === 'array' ? rawNode.max : undefined
		if (!frame.spaced && SchemaMask.#isSpace(byte)) {
			return [[...rest, { ...frame, spaced: true }]]
		}
		if (frame.stage === 'open') {
			const results: Array<readonly MaskFrame[]> = []
			if (byte === 0x5d && frame.count >= min) {
				results.push(rest)
			}
			if (max === undefined || frame.count < max) {
				const nextCount = max === undefined ? Math.min(frame.count + 1, min) : frame.count + 1
				const parent: MaskFrame = {
					phase: 'array',
					node: frame.node,
					stage: 'after',
					count: nextCount,
					spaced: false,
				}
				results.push(...this.#stepValue([...rest, parent], item, true, byte))
			}
			return results
		}
		if (frame.stage === 'after') {
			if (byte === 0x5d && frame.count >= min) return [rest]
			if (byte === 0x2c && (max === undefined || frame.count < max)) {
				return [[...rest, { ...frame, stage: 'comma', spaced: false }]]
			}
			return []
		}
		const nextCount = max === undefined ? Math.min(frame.count + 1, min) : frame.count + 1
		const parent: MaskFrame = {
			phase: 'array',
			node: frame.node,
			stage: 'after',
			count: nextCount,
			spaced: false,
		}
		return this.#stepValue([...rest, parent], item, true, byte)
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
		if (!frame.spaced && SchemaMask.#isSpace(byte)) {
			return [[...rest, { ...frame, spaced: true }]]
		}
		const allRequired = required.every((name) => frame.seen.includes(name))
		if (frame.stage === 'open') {
			const results: Array<readonly MaskFrame[]> = []
			if (byte === 0x7d && allRequired) {
				results.push(rest)
			}
			results.push(...this.#startObjectKey(rest, frame, properties, additional, byte))
			return results
		}
		if (frame.stage === 'colon') {
			if (byte === 0x3a) {
				return [[...rest, { ...frame, stage: 'beforeValue', spaced: false }]]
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
				spaced: false,
			}
			return this.#stepValue([...rest, parent], valueNode, true, byte)
		}
		if (frame.stage === 'after') {
			if (byte === 0x7d && allRequired) return [rest]
			const canAddMore =
				additional !== false || properties.some((prop) => !frame.seen.includes(prop.name))
			if (byte === 0x2c && canAddMore) {
				return [[...rest, { ...frame, stage: 'comma', spaced: false }]]
			}
			return []
		}
		return this.#startObjectKey(rest, frame, properties, additional, byte)
	}

	// Starts matching the next property key inside an object frame.
	#startObjectKey(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'object' }>,
		properties: ReadonlyArray<{ readonly name: string }>,
		additional: number | false,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (additional === false) {
			const choices = properties.flatMap((prop, index) =>
				frame.seen.includes(prop.name) ? [] : [index],
			)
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
					pending: 0,
					low: 0x80,
					high: 0xbf,
					raw: '',
				},
			],
		]
	}

	// Steps a closed-schema object property key literal match.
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
		const continuing: number[] = []
		const completed: Array<readonly MaskFrame[]> = []
		for (const choice of choices) {
			const prop = node.properties[choice]
			if (prop === undefined || prop.bytes[offset] !== byte) continue
			if (offset + 1 === prop.bytes.length) {
				const seen = [...parent.seen, prop.name].toSorted()
				completed.push([
					...ancestors,
					{
						phase: 'object',
						node: nodeIndex,
						stage: 'colon',
						seen,
						active: prop.node,
						spaced: false,
					},
				])
			} else {
				continuing.push(choice)
			}
		}
		return continuing.length > 0
			? [
					...completed,
					[...rest, { phase: 'key', node: nodeIndex, offset: offset + 1, choices: continuing }],
				]
			: completed
	}

	// Steps an open-schema object property key string match, decoding the key on closing quote.
	#stepOpenKey(
		rest: readonly MaskFrame[],
		frame: Extract<MaskFrame, { readonly phase: 'openKey' }>,
		byte: number,
	): ReadonlyArray<readonly MaskFrame[]> {
		if (frame.pending > 0) {
			if (byte < frame.low || byte > frame.high) return []
			return [
				[
					...rest,
					{
						...frame,
						pending: frame.pending - 1,
						low: 0x80,
						high: 0xbf,
						raw: `${frame.raw}${String.fromCharCode(byte)}`,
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
			if (!SchemaMask.#isHex(byte)) return []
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
			const decoded = new TextDecoder().decode(
				Uint8Array.from(frame.raw, (char) => char.charCodeAt(0)),
			)
			const parsed = parseJSON(`"${decoded}"`)
			if (typeof parsed !== 'string') return []
			const rawNode = frame.node === -1 ? undefined : this.#grammar.nodes[frame.node]
			const prop =
				rawNode !== undefined && rawNode.form === 'object'
					? rawNode.properties.find((entry) => entry.name === parsed)
					: undefined
			const required = rawNode !== undefined && rawNode.form === 'object' ? rawNode.required : []
			const additional =
				rawNode !== undefined && rawNode.form === 'object' ? rawNode.additional : -1
			const active = prop !== undefined ? prop.node : additional === false ? -1 : additional
			const tracked = prop !== undefined || required.includes(parsed)
			const seen =
				tracked && !parent.seen.includes(parsed) ? [...parent.seen, parsed].toSorted() : parent.seen
			return [
				[
					...ancestors,
					{
						phase: 'object',
						node: frame.node,
						stage: 'colon',
						seen,
						active,
						spaced: false,
					},
				],
			]
		}
		if (byte === 0x5c) {
			return [[...rest, { ...frame, escape: 1, raw: `${frame.raw}\\` }]]
		}
		if (byte >= 0x20 && byte <= 0x7f) {
			return [[...rest, { ...frame, raw: `${frame.raw}${String.fromCharCode(byte)}` }]]
		}
		const utf8 = SchemaMask.#readUtf8Lead(byte)
		if (utf8 === undefined) return []
		return [
			[
				...rest,
				{
					...frame,
					pending: utf8[0],
					low: utf8[1],
					high: utf8[2],
					raw: `${frame.raw}${String.fromCharCode(byte)}`,
				},
			],
		]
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
		const key = frames.map((frame) => SchemaMask.#renderFrameKey(frame)).join('/')
		return Object.freeze({
			key,
			frames: Object.freeze(frames),
		})
	}

	// Renders a deterministic string key for one pushdown stack frame.
	static #renderFrameKey(frame: MaskFrame): string {
		switch (frame.phase) {
			case 'value':
				return `v${frame.node}:${frame.spaced ? '1' : '0'}`
			case 'bytes':
				return `b${frame.offset}:${Array.from(frame.bytes.subarray(frame.offset)).join(',')}`
			case 'enum':
				return `e${frame.node}:${frame.offset}:${frame.choices.join(',')}`
			case 'string':
				return `s${frame.min}:${frame.max ?? ''}:${frame.length}:${frame.escape}:${frame.pending}:${frame.low}:${frame.high}:${frame.astral ? '1' : '0'}`
			case 'number':
				return `n${frame.node}:${frame.text}`
			case 'array':
				return `a${frame.node}:${frame.stage}:${frame.count}:${frame.spaced ? '1' : '0'}`
			case 'object':
				return `o${frame.node}:${frame.stage}:${frame.active ?? ''}:${frame.spaced ? '1' : '0'}:${frame.seen.join('\u0000')}`
			case 'key':
				return `k${frame.node}:${frame.offset}:${frame.choices.join(',')}`
			case 'openKey':
				return `ok${frame.node}:${frame.escape}:${frame.pending}:${frame.low}:${frame.high}:${frame.raw}`
		}
	}

	// Advances a string UTF-16 length counter, clamping unbounded strings at minLength for finite cache keys.
	static #advanceLength(
		current: number,
		delta: number,
		min: number,
		max: number | undefined,
	): number {
		return max === undefined ? Math.min(current + delta, min) : current + delta
	}

	// Decodes a UTF-8 multi-byte lead byte into [remaining, nextLow, nextHigh, isAstral].
	static #readUtf8Lead(
		byte: number,
	): readonly [remaining: number, low: number, high: number, astral: boolean] | undefined {
		if (byte >= 0xc2 && byte <= 0xdf) return [1, 0x80, 0xbf, false]
		if (byte === 0xe0) return [2, 0xa0, 0xbf, false]
		if ((byte >= 0xe1 && byte <= 0xec) || byte === 0xee || byte === 0xef) {
			return [2, 0x80, 0xbf, false]
		}
		if (byte === 0xed) return [2, 0x80, 0x9f, false]
		if (byte === 0xf0) return [3, 0x90, 0xbf, true]
		if (byte >= 0xf1 && byte <= 0xf3) return [3, 0x80, 0xbf, true]
		if (byte === 0xf4) return [3, 0x80, 0x8f, true]
		return undefined
	}

	// Checks whether a byte is an RFC 8259 JSON whitespace character.
	static #isSpace(byte: number): boolean {
		return byte === 0x20 || byte === 0x09 || byte === 0x0a || byte === 0x0d
	}

	// Checks whether a byte is an ASCII hexadecimal digit.
	static #isHex(byte: number): boolean {
		return (
			(byte >= 0x30 && byte <= 0x39) ||
			(byte >= 0x41 && byte <= 0x46) ||
			(byte >= 0x61 && byte <= 0x66)
		)
	}

	// Checks whether a byte can appear inside an RFC 8259 JSON number token.
	static #isNumberChar(byte: number): boolean {
		return (
			(byte >= 0x30 && byte <= 0x39) ||
			byte === 0x2d ||
			byte === 0x2b ||
			byte === 0x2e ||
			byte === 0x65 ||
			byte === 0x45
		)
	}
}
