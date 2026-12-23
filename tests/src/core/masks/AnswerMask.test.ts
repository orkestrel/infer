import type { AnswerMaskOptions } from '@src/core'
import { captureError } from '@orkestrel/test'
import { AnswerMask, buildByteTable, isMaskInterface, TOKEN_TYPES, Tokenizer } from '@src/core'
import { describe, expect, it } from 'vitest'

const ALPHABET = buildByteTable()
const TOKENS = [...ALPHABET, '<tool_call>', '<|im_end|>']
const TOOL = ALPHABET.length
const END = TOOL + 1
const TOKENIZER = new Tokenizer({
	tokens: TOKENS,
	types: TOKENS.map((_, id) => (id < TOOL ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
	merges: [],
	patterns: [],
	end: END,
	ends: [END],
})

describe('AnswerMask', () => {
	it('refuses the refused ids until a token with visible text', () => {
		const mask = new AnswerMask({ tokenizer: TOKENIZER, refused: [TOOL, END, TOKENS.length + 40] })
		expect(isMaskInterface(mask)).toBe(true)
		const owed = mask.clear()
		expect(owed).toStrictEqual({ key: 'owed', accepted: false, free: false })
		const logits = new Float32Array(TOKENS.length)
		mask.mask(owed, logits)
		expect(
			Array.from(logits.keys()).filter((id) => logits[id] === Number.NEGATIVE_INFINITY),
		).toStrictEqual([TOOL, END])
		const words = mask.bitset(owed, TOKENS.length) ?? new Uint32Array()
		expect(words).toHaveLength(Math.ceil(TOKENS.length / 32))
		expect(
			Array.from(TOKENS.keys()).filter((id) => (((words[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0),
		).toStrictEqual([TOOL, END])
		// The bits past the vocabulary stay clear.
		expect(words.at(-1)).toBe(0)
		expect(mask.bitset(owed, TOKENS.length + 1)?.at(-1)).toBe(0b100)
		// A line break, a space, and a NUL draw no visible text.
		for (const blank of [0x0a, 0x20, 0x00]) expect(mask.advance(owed, blank)).toBe(owed)
		const open = mask.advance(owed, 0x41)
		expect(open).toStrictEqual({ key: 'open', accepted: true, free: true })
		expect(mask.advance(open, END)).toBe(open)
		expect(mask.bitset(open, TOKENS.length)).toBeUndefined()
		const free = new Float32Array(TOKENS.length)
		mask.mask(open, free)
		expect(free.every((value) => value === 0)).toBe(true)
	})

	it('opens on an admitted tool tag', () => {
		const mask = new AnswerMask({ tokenizer: TOKENIZER, refused: [END] })
		expect(mask.advance(mask.clear(), TOOL)).toMatchObject({ key: 'open', free: true })
	})

	it('starts open where it refuses nothing', () => {
		const mask = new AnswerMask({ tokenizer: TOKENIZER, refused: [] })
		expect(mask.clear()).toStrictEqual({ key: 'open', accepted: true, free: true })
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
			expect(captureError(() => Reflect.construct(AnswerMask, [options]))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		const options: AnswerMaskOptions = { tokenizer: TOKENIZER, refused: [END] }
		const mask = new AnswerMask(options)
		const stray = { key: 'free:0', accepted: false, free: true }
		expect(captureError(() => mask.mask(stray, new Float32Array(1)))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => mask.advance(stray, 1))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => mask.bitset(mask.clear(), -1))).toMatchObject({ code: 'ARGUMENT' })
	})
})
