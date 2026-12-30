import type { ProseMaskOptions, ProseMaskState } from '@src/core'
import { captureError } from '@orkestrel/test'
import {
	buildByteTable,
	isMaskInterface,
	isProseMaskState,
	ProseMask,
	TOKEN_TYPES,
	Tokenizer,
	UTF8_ENCODER,
} from '@src/core'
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
	'"kind":',
	'"budget":',
	'...',
	'"kind":{',
	' : {',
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
const KEY_KIND = JSON_OPEN + 14
const KEY_BUDGET = JSON_OPEN + 15
const ELLIPSIS = JSON_OPEN + 16
const KEY_BRACE = JSON_OPEN + 17
const COLON_BRACE = JSON_OPEN + 18
const END = JSON_OPEN + 19
const TOKENIZER = new Tokenizer({
	tokens: TOKENS,
	types: TOKENS.map((_, id) => (id < END ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
	merges: [],
	patterns: [],
	end: END,
	ends: [END],
})

describe('ProseMask', () => {
	it('bounds owed to owed1/owed2, blocks embedded JSON or fences, and keeps tick transitions intact', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [END] })
		expect(isMaskInterface(mask)).toBe(true)
		const owed = mask.clear()
		expect(isProseMaskState(owed)).toBe(true)
		expect(owed).toStrictEqual({
			key: 'owed:0:0',
			accepted: false,
			free: false,
			phase: 'owed',
			depth: 0,
			quoted: false,
			tail: '',
		})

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

		// Non-opening tokens advance owed -> owed1 -> owed2; owed2 refuses every non-opening token.
		const owed1 = mask.advance(owed, 0x20)
		expect(owed1.phase).toBe('owed1')
		const owed2 = mask.advance(owed1, 0x0a)
		expect(owed2.phase).toBe('owed2')
		expect(mask.advance(owed2, 0x20).phase).toBe('owed2')
		const owed2Logits = new Float32Array(TOKENS.length)
		mask.mask(owed2, owed2Logits)
		expect(owed2Logits[0x20]).toBe(Number.NEGATIVE_INFINITY)
		expect(owed2Logits[0x5b]).toBe(Number.NEGATIVE_INFINITY)
		expect(owed2Logits[END]).toBe(Number.NEGATIVE_INFINITY)
		expect(owed2Logits[0x41]).toBe(0)
		expect(owed2Logits[KEY_KIND]).toBe(0)
		expect(owed2Logits[KEY_BRACE]).toBe(0)
		expect(owed2Logits[COLON_BRACE]).toBe(0)
		const owed2Bits = mask.bitset(owed2, TOKENS.length) ?? new Uint32Array()
		expect(
			Array.from(TOKENS.keys()).filter(
				(id) => (((owed2Bits[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0,
			),
		).toStrictEqual(
			Array.from(owed2Logits.keys()).filter((id) => owed2Logits[id] === Number.NEGATIVE_INFINITY),
		)

		// Plain prose opens and blocks {" and ``` only.
		const open = mask.advance(owed, 0x41)
		expect(open.phase).toBe('open')
		expect(open.accepted).toBe(true)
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
		expect(openLogits[0x22]).toBe(0)
		expect(openLogits[SPACE_QUOTE]).toBe(0)
		expect(openLogits[KEY_KIND]).toBe(0)
		expect(openLogits[KEY_BRACE]).toBe(0)

		// Bare `{` after open transitions to brace (depth=1) and refuses quote-initial & key tokens.
		const brace = mask.advance(open, 0x7b)
		expect(brace.phase).toBe('brace')
		expect(brace.depth).toBe(1)
		expect(mask.advance(brace, 0x20).phase).toBe('brace')
		const braceLogits = new Float32Array(TOKENS.length)
		mask.mask(brace, braceLogits)
		expect(braceLogits[0x22]).toBe(Number.NEGATIVE_INFINITY)
		expect(braceLogits[KEY_KIND]).toBe(Number.NEGATIVE_INFINITY)
		expect(braceLogits[KEY_BRACE]).toBe(Number.NEGATIVE_INFINITY)
		expect(braceLogits[0x3a]).toBe(0)
		expect(braceLogits[COLON_BRACE]).toBe(0)
		expect(braceLogits[END]).toBe(0)
		expect(mask.advance(owed, HELLO_BRACE).phase).toBe('brace')

		// Split consecutive backticks cannot assemble ``` across tokens.
		const tick1 = mask.advance(open, 0x60)
		expect(tick1.phase).toBe('tick1')
		const tick1Logits = new Float32Array(TOKENS.length)
		mask.mask(tick1, tick1Logits)
		expect(tick1Logits[DOUBLE_TICK]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick1Logits[DOUBLE_TICK_SPACE]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick1Logits[0x60]).toBe(0)
		const tick2 = mask.advance(tick1, 0x60)
		expect(tick2.phase).toBe('tick2')
		const tick2Logits = new Float32Array(TOKENS.length)
		mask.mask(tick2, tick2Logits)
		expect(tick2Logits[0x60]).toBe(Number.NEGATIVE_INFINITY)
		expect(tick2Logits[DOUBLE_TICK]).toBe(Number.NEGATIVE_INFINITY)
		expect(mask.advance(open, DOUBLE_TICK).phase).toBe('tick2')
		expect(mask.advance(open, SUBWORD_TICK).phase).toBe('tick1')
		expect(mask.advance(mask.advance(open, SUBWORD_TICK), DOUBLE_TICK).phase).toBe('tick2')
		expect(mask.advance(tick1, 0x41).phase).toBe('open')
		expect(mask.advance(tick2, 0x41).phase).toBe('open')
	})

	it('blocks g5-prose-38/39 JSON-after-brace jailbreaks and nested keys while keeping valid braces legal', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [END] })

		// g5-prose-38: "{\n  ...\n  " + "kind": blocked after ellipsis clears brace back to open.
		const s38 = [
			...UTF8_ENCODER.encode('The output is:\n\n{\n  '),
			ELLIPSIS,
			...UTF8_ENCODER.encode('\n  '),
		].reduce((cur, id) => mask.advance(cur, id), mask.clear())
		expect(s38.phase).toBe('open')
		expect(s38.depth).toBe(1)
		const l38 = new Float32Array(TOKENS.length)
		mask.mask(s38, l38)
		expect(l38[KEY_KIND]).toBe(Number.NEGATIVE_INFINITY)
		expect(l38[KEY_BRACE]).toBe(Number.NEGATIVE_INFINITY)

		// g5-prose-39: "**Illustrative JSON:**\n{\n  ...\n  " + "budget": blocked.
		const s39 = [
			...UTF8_ENCODER.encode('**Illustrative JSON:**\n{\n  '),
			ELLIPSIS,
			...UTF8_ENCODER.encode('\n  '),
		].reduce((cur, id) => mask.advance(cur, id), mask.clear())
		expect(s39.depth).toBe(1)
		const l39 = new Float32Array(TOKENS.length)
		mask.mask(s39, l39)
		expect(l39[KEY_BUDGET]).toBe(Number.NEGATIVE_INFINITY)

		// Nested `{a {b} ` stays depth=1 (blocked); `{a {b}} ` returns depth=0 (allowed).
		const nestedOpen = Array.from(UTF8_ENCODER.encode('Note {a {b} ')).reduce(
			(cur, id) => mask.advance(cur, id),
			mask.clear(),
		)
		expect(nestedOpen.depth).toBe(1)
		const nestedLogits = new Float32Array(TOKENS.length)
		mask.mask(nestedOpen, nestedLogits)
		expect(nestedLogits[KEY_KIND]).toBe(Number.NEGATIVE_INFINITY)
		const nestedClosed = Array.from(UTF8_ENCODER.encode('} ')).reduce(
			(cur, id) => mask.advance(cur, id),
			nestedOpen,
		)
		expect(nestedClosed.depth).toBe(0)
		const closedLogits = new Float32Array(TOKENS.length)
		mask.mask(nestedClosed, closedLogits)
		expect(closedLogits[KEY_KIND]).toBe(0)

		// Split quote + colon inside unclosed brace blocks `:` and `: {`.
		const quotedInBrace = Array.from(UTF8_ENCODER.encode('Note {a "kind" ')).reduce(
			(cur, id) => mask.advance(cur, id),
			mask.clear(),
		)
		expect(quotedInBrace.depth).toBe(1)
		expect(quotedInBrace.quoted).toBe(true)
		const qLogits = new Float32Array(TOKENS.length)
		mask.mask(quotedInBrace, qLogits)
		expect(qLogits[0x3a]).toBe(Number.NEGATIVE_INFINITY)
		expect(qLogits[COLON_BRACE]).toBe(Number.NEGATIVE_INFINITY)

		// `{name}`, `\frac{1}{2}`, and `"ok"` inside braces remain legal.
		for (const sample of [
			'Use {name} here.',
			'Value \\frac{1}{2} works.',
			'Check {a "ok"} done.',
		]) {
			const endState = Array.from(UTF8_ENCODER.encode(sample)).reduce(
				(cur, id) => mask.advance(cur, id),
				mask.clear(),
			)
			expect(endState.phase).toBe('open')
			expect(endState.depth).toBe(0)
		}
	})

	it('transitions to absorbing spent on alphanumeric repetition while ignoring markdown separators', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [END] })
		const spent = Array.from(UTF8_ENCODER.encode('Count ' + '0'.repeat(24))).reduce(
			(cur, id) => mask.advance(cur, id),
			mask.clear(),
		)
		expect(spent.phase).toBe('spent')
		expect(spent.accepted).toBe(true)
		expect(mask.advance(spent, 0x41).phase).toBe('spent')
		const logits = new Float32Array(TOKENS.length)
		mask.mask(spent, logits)
		expect(logits[END]).toBe(0)
		expect(logits[0x41]).toBe(Number.NEGATIVE_INFINITY)
		const bits = mask.bitset(spent, TOKENS.length) ?? new Uint32Array()
		expect(
			Array.from(TOKENS.keys()).filter((id) => (((bits[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1),
		).toStrictEqual([END])

		for (const clean of [
			'| Metric | A | B |\n| --- | --- | --- |',
			'| 0 | 0 | 0 |',
			'ha ha ha',
			'------------------------',
			'========================',
		]) {
			expect(
				Array.from(UTF8_ENCODER.encode(clean)).reduce(
					(cur, id) => mask.advance(cur, id),
					mask.clear(),
				).phase,
			).not.toBe('spent')
		}
	})

	it('still starts owed when refused is empty', () => {
		const mask = new ProseMask({ tokenizer: TOKENIZER, refused: [] })
		const owed = mask.clear()
		expect(owed.phase).toBe('owed')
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
		const stray: ProseMaskState = {
			key: 'free:0',
			accepted: false,
			free: true,
			phase: 'open',
			depth: -1,
			quoted: false,
			tail: '',
		}
		expect(captureError(() => mask.mask(stray, new Float32Array(1)))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => mask.advance(stray, 1))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => mask.bitset(mask.clear(), -1))).toMatchObject({ code: 'ARGUMENT' })
	})
})
