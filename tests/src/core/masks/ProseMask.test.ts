import type { ProseMaskOptions } from '@src/core'
import { captureError } from '@orkestrel/test'
import { buildByteTable, isMaskInterface, ProseMask, TOKEN_TYPES, Tokenizer } from '@src/core'
import { describe, expect, it } from 'vitest'

const ALPHABET = buildByteTable()
const EXTRAS = [
	'{"',
	'```',
	'{"a":1}',
	'Hello {',
	' {"k":',
	' "v"',
	'``',
	'\n{"',
	'\t```',
	'**Outcome**:\n{"budget":',
	'```text',
	'{\n"',
	'`` ',
	'foo`',
	'<|im_end|>',
]
const TOKENS = [...ALPHABET, ...EXTRAS]
const JSON_OPEN = ALPHABET.length
const FENCE = JSON_OPEN + 1
const JSON_FULL = JSON_OPEN + 2
const HELLO_BRACE = JSON_OPEN + 3
const SPACE_JSON = JSON_OPEN + 4
const SPACE_QUOTE = JSON_OPEN + 5
const DOUBLE_TICK = JSON_OPEN + 6
const NL_JSON = JSON_OPEN + 7
const TAB_FENCE = JSON_OPEN + 8
const OUTCOME_JSON = JSON_OPEN + 9
const FENCE_TEXT = JSON_OPEN + 10
const BRACE_NL_QUOTE = JSON_OPEN + 11
const DOUBLE_TICK_SPACE = JSON_OPEN + 12
const SUBWORD_TICK = JSON_OPEN + 13
const END = JSON_OPEN + 14
const TOKENIZER = new Tokenizer({
	tokens: TOKENS,
	types: TOKENS.map((_, id) => (id < END ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
	merges: [],
	patterns: [],
	end: END,
	ends: [END],
})

describe('ProseMask', () => {
	it('refuses delimiter starts while owed, allows prose, and blocks embedded JSON or fences after open', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [END] })
		expect(isMaskInterface(mask)).toBe(true)
		const owed = mask.clear()
		expect(owed).toStrictEqual({ key: 'owed', accepted: false, free: false })

		const owedLogits = new Float32Array(TOKENS.length)
		mask.mask(owed, owedLogits)
		const expectedOwed = [
			0x5b,
			0x60,
			0x7b,
			JSON_OPEN,
			FENCE,
			JSON_FULL,
			SPACE_JSON,
			DOUBLE_TICK,
			NL_JSON,
			TAB_FENCE,
			OUTCOME_JSON,
			FENCE_TEXT,
			BRACE_NL_QUOTE,
			DOUBLE_TICK_SPACE,
			END,
		]
		expect(
			Array.from(owedLogits.keys()).filter((id) => owedLogits[id] === Number.NEGATIVE_INFINITY),
		).toStrictEqual(expectedOwed)
		const owedBits = mask.bitset(owed, TOKENS.length) ?? new Uint32Array()
		expect(
			Array.from(TOKENS.keys()).filter(
				(id) => (((owedBits[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0,
			),
		).toStrictEqual(expectedOwed)

		// Whitespace leaves the state owed.
		for (const blank of [0x09, 0x0a, 0x20]) expect(mask.advance(owed, blank)).toBe(owed)
		// Leading delimiter tokens leave the state owed.
		for (const delim of [0x5b, 0x60, 0x7b, JSON_OPEN, FENCE, JSON_FULL]) {
			expect(mask.advance(owed, delim)).toBe(owed)
		}

		// Plain prose opens and blocks {" and ``` only.
		const open = mask.advance(owed, 0x41)
		expect(open).toStrictEqual({ key: 'open', accepted: true, free: false })
		const openLogits = new Float32Array(TOKENS.length)
		mask.mask(open, openLogits)
		const expectedOpen = [
			JSON_OPEN,
			FENCE,
			JSON_FULL,
			SPACE_JSON,
			NL_JSON,
			TAB_FENCE,
			OUTCOME_JSON,
			FENCE_TEXT,
		]
		expect(
			Array.from(openLogits.keys()).filter((id) => openLogits[id] === Number.NEGATIVE_INFINITY),
		).toStrictEqual(expectedOpen)
		expect(openLogits[END]).toBe(0)
		const openBits = mask.bitset(open, TOKENS.length) ?? new Uint32Array()
		expect(
			Array.from(TOKENS.keys()).filter(
				(id) => (((openBits[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0,
			),
		).toStrictEqual(expectedOpen)
		// Quote is allowed when not immediately after a bare `{`.
		expect(openLogits[0x22]).toBe(0)
		expect(openLogits[SPACE_QUOTE]).toBe(0)

		// Bare `{` after open transitions to brace and refuses quote-initial tokens across whitespace.
		const brace = mask.advance(open, 0x7b)
		expect(brace).toStrictEqual({ key: 'brace', accepted: true, free: false })
		expect(mask.advance(brace, 0x20)).toBe(brace)
		const braceLogits = new Float32Array(TOKENS.length)
		mask.mask(brace, braceLogits)
		const expectedBrace = [
			0x22,
			JSON_OPEN,
			FENCE,
			JSON_FULL,
			SPACE_JSON,
			SPACE_QUOTE,
			NL_JSON,
			TAB_FENCE,
			OUTCOME_JSON,
			FENCE_TEXT,
		]
		expect(
			Array.from(braceLogits.keys()).filter((id) => braceLogits[id] === Number.NEGATIVE_INFINITY),
		).toStrictEqual(expectedBrace)
		expect(braceLogits[END]).toBe(0)
		const braceBits = mask.bitset(brace, TOKENS.length) ?? new Uint32Array()
		expect(
			Array.from(TOKENS.keys()).filter(
				(id) => (((braceBits[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0,
			),
		).toStrictEqual(expectedBrace)

		// Opening prose ending with `{` moves straight to brace.
		expect(mask.advance(owed, HELLO_BRACE)).toBe(brace)
		// Visible non-brace text clears brace back to open.
		expect(mask.advance(brace, 0x41)).toBe(open)

		// Split consecutive backticks cannot assemble ``` across tokens.
		const tick1 = mask.advance(open, 0x60)
		expect(tick1).toStrictEqual({ key: 'tick1', accepted: true, free: false })
		const tick1Logits = new Float32Array(TOKENS.length)
		mask.mask(tick1, tick1Logits)
		expect(tick1Logits[DOUBLE_TICK]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick1Logits[DOUBLE_TICK_SPACE]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick1Logits[0x60]).toBe(0)
		expect(tick1Logits[END]).toBe(0)
		const tick2 = mask.advance(tick1, 0x60)
		expect(tick2).toStrictEqual({ key: 'tick2', accepted: true, free: false })
		const tick2Logits = new Float32Array(TOKENS.length)
		mask.mask(tick2, tick2Logits)
		expect(tick2Logits[0x60]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick2Logits[DOUBLE_TICK]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick2Logits[DOUBLE_TICK_SPACE]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick2Logits[END]).toBe(0)
		expect(mask.advance(open, DOUBLE_TICK)).toBe(tick2)
		expect(mask.advance(open, SUBWORD_TICK)).toBe(tick1)
		expect(mask.advance(mask.advance(open, SUBWORD_TICK), DOUBLE_TICK)).toBe(tick2)
		expect(mask.advance(tick1, 0x41)).toBe(open)
		expect(mask.advance(tick2, 0x41)).toBe(open)
	})

	it('still starts owed when refused is empty', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [] })
		const owed = mask.clear()
		expect(owed).toStrictEqual({ key: 'owed', accepted: false, free: false })
		const logits = new Float32Array(TOKENS.length)
		mask.mask(owed, logits)
		expect(logits[0x7b]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0x5b]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0x60]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[END]).toBe(0)
	})

	it('reuses cached vocabulary analysis across instances over the same tokenizer', () => {
		const first = new ProseMask({ tokenizer: TOKENIZER, refused: [END] })
		const second = new ProseMask({ tokenizer: TOKENIZER, refused: [] })
		const logitsA = new Float32Array(TOKENS.length)
		const logitsB = new Float32Array(TOKENS.length)
		first.mask(first.clear(), logitsA)
		second.mask(second.clear(), logitsB)
		expect(logitsA[END]).toBe(Number.NEGATIVE_INFINITY)
		expect(logitsB[END]).toBe(0)
		expect(logitsB[FENCE]).toBe(Number.NEGATIVE_INFINITY)
	})

	it('refuses malformed options, states, and vocabulary sizes with ARGUMENT', () => {
		for (const options of [
			{},
			{ tokenizer: TOKENIZER },
			{ tokenizer: {}, refused: [] },
			{ tokenizer: TOKENIZER, refused: [-1] },
			{ tokenizer: TOKENIZER, refused: [1.5] },
			{ tokenizer: TOKENIZER, refused: [1], extra: true },
		]) {
			expect(captureError(() => Reflect.construct(ProseMask, [options]))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		const options: ProseMaskOptions = { tokenizer: TOKENIZER, refused: [END] }
		const mask = new ProseMask(options)
		const stray = { key: 'free:0', accepted: false, free: true }
		expect(captureError(() => mask.mask(stray, new Float32Array(1)))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => mask.advance(stray, 1))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => mask.bitset(mask.clear(), -1))).toMatchObject({ code: 'ARGUMENT' })
	})
})
