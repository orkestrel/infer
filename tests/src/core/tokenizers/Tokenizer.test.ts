import { joinBytes, Tokenizer, TOKENIZER_PATTERNS } from '@src/core'
import { captureError } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	buildFixtureTokens,
	buildFixtureTypes,
	CHAT_BASE_TEMPLATE,
	FIXTURE_MERGES,
	FIXTURE_SPECIAL,
	TOKENIZER_SAMPLE,
} from '../../../setup.js'

describe('Tokenizer', () => {
	const tokenizer = new Tokenizer(
		buildFixtureTokens(),
		buildFixtureTypes(),
		FIXTURE_MERGES,
		TOKENIZER_PATTERNS.smollm,
	)

	it('encodes words by merge rank into the ids a hand derivation gives', () => {
		expect(tokenizer.encode('hello world')).toStrictEqual([259, 112, 262, 109, 101])
		expect(tokenizer.encode('hi')).toStrictEqual([105, 106])
		expect(tokenizer.encode('  a')).toStrictEqual([33, 33, 98])
		expect(tokenizer.encode('')).toStrictEqual([])
	})

	it('maps multi-byte characters through the byte-level alphabet', () => {
		expect(tokenizer.encode('é')).toStrictEqual([196, 170])
		expect(tokenizer.encode('😀')).toStrictEqual([241, 160, 153, 129])
	})

	it('splits each digit alone under the SmolLM pre-tokenizer, and runs of digits under GPT-2', () => {
		expect(tokenizer.encode('a12')).toStrictEqual([98, 50, 51])
		const gpt2 = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTypes(),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS['gpt-2'],
		)
		expect(gpt2.encode('a12')).toStrictEqual([98, 263])
	})

	it('splits a control token out of text and decodes it as its own text', () => {
		expect(tokenizer.encode(`hi${FIXTURE_SPECIAL}hi`)).toStrictEqual([105, 106, 0, 105, 106])
		expect(tokenizer.encode(FIXTURE_SPECIAL)).toStrictEqual([0])
		expect(tokenizer.decode([105, 106, 0])).toBe(`hi${FIXTURE_SPECIAL}`)
	})

	it('encodes a control token as bytes when its type is normal', () => {
		const plain = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTokens().map(() => 1),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
		)
		expect(plain.encode(FIXTURE_SPECIAL)).not.toContain(0)
		expect(plain.decode(plain.encode(FIXTURE_SPECIAL))).toBe(FIXTURE_SPECIAL)
	})

	it.each(TOKENIZER_SAMPLE)('round-trips %j exactly', (text) => {
		expect(tokenizer.decode(tokenizer.encode(text))).toBe(text)
	})

	it('decodes a malformed UTF-8 sequence to the replacement character', () => {
		expect(tokenizer.decode([241])).toBe(String.fromCodePoint(0xfffd))
		expect(tokenizer.decode([241, 0])).toBe(`${String.fromCodePoint(0xfffd)}${FIXTURE_SPECIAL}`)
	})

	it('prepends the begin id when prepend is true, and holds it either way', () => {
		const prefixed = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTypes(),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
			0,
			true,
		)
		expect(prefixed.encode('hi')).toStrictEqual([0, 105, 106])
		expect(prefixed.encode('')).toStrictEqual([0])
		expect(prefixed.begin).toBe(0)
		const held = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTypes(),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
			0,
			false,
		)
		expect(held.encode('hi')).toStrictEqual([105, 106])
		expect(held.encode('')).toStrictEqual([])
		expect(held.begin).toBe(0)
		expect([tokenizer.begin, tokenizer.end, tokenizer.template]).toStrictEqual([
			undefined,
			undefined,
			undefined,
		])
	})

	it('holds the end id and the chat template it is given', () => {
		const chat = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTypes(),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
			undefined,
			false,
			105,
			[],
			CHAT_BASE_TEMPLATE,
		)
		expect([chat.begin, chat.end, chat.template]).toStrictEqual([
			undefined,
			105,
			CHAT_BASE_TEMPLATE,
		])
	})

	describe('the end-of-generation set', () => {
		// The fixture's control token, `<|end|>`, is an end-of-generation name; this vocabulary renames
		// it to a control token llama.cpp does not name, so each case reads one source alone.
		const plain = buildFixtureTokens().map((token) =>
			token === FIXTURE_SPECIAL ? '<|tool|>' : token,
		)
		const types = buildFixtureTypes()
		const patterns = TOKENIZER_PATTERNS.smollm

		it('is empty when the vocabulary declares no end id and holds no named token', () => {
			expect(new Tokenizer(plain, types, FIXTURE_MERGES, patterns).ends).toStrictEqual([])
		})

		it('holds the end-of-sequence id, always, whatever its text and type', () => {
			for (const end of [105, 0]) {
				const ending = new Tokenizer(plain, types, FIXTURE_MERGES, patterns, undefined, false, end)
				expect(ending.ends).toStrictEqual([end])
			}
		})

		it('holds a declared end-of-turn id', () => {
			expect(
				new Tokenizer(plain, types, FIXTURE_MERGES, patterns, undefined, false, undefined, [260])
					.ends,
			).toStrictEqual([260])
		})

		it('holds a declared end-of-message id beside the end-of-turn and end-of-sequence ids', () => {
			expect(
				new Tokenizer(plain, types, FIXTURE_MERGES, patterns, undefined, false, 105, [260, 33])
					.ends,
			).toStrictEqual([33, 105, 260])
		})

		it('holds each token whose text llama.cpp names, whatever its type', () => {
			expect(
				new Tokenizer(buildFixtureTokens(), types, FIXTURE_MERGES, patterns).ends,
			).toStrictEqual([0])
			// Id 66 is the byte-level token of `A`, which no fixture merge uses.
			const named = plain.map((token, id) => (id === 66 ? '<|im_end|>' : token))
			expect([plain[66], types[66]]).toStrictEqual(['A', 1])
			expect(new Tokenizer(named, types, FIXTURE_MERGES, patterns).ends).toStrictEqual([66])
		})

		it('holds each id once, ascending, when the sources overlap', () => {
			const tokens = buildFixtureTokens()
			expect(
				new Tokenizer(tokens, types, FIXTURE_MERGES, patterns, undefined, false, 0, [0, 0]).ends,
			).toStrictEqual([0])
			expect(
				new Tokenizer(tokens, types, FIXTURE_MERGES, patterns, undefined, false, 105, [260]).ends,
			).toStrictEqual([0, 105, 260])
		})

		it('holds no beginning-of-sequence id that no source names', () => {
			const prefixed = new Tokenizer(plain, types, FIXTURE_MERGES, patterns, 260, true, 105)
			expect(prefixed.ends).toStrictEqual([105])
			expect(Object.isFrozen(prefixed.ends)).toBe(true)
		})
	})

	describe('bytes', () => {
		it('returns the bytes a byte-level token stands for, even part of a character', () => {
			expect(Array.from(tokenizer.bytes(196))).toStrictEqual([0xc3])
			expect(Array.from(tokenizer.bytes(170))).toStrictEqual([0xa9])
			expect(tokenizer.decode([196])).toBe(String.fromCodePoint(0xfffd))
			expect(
				new TextDecoder().decode(joinBytes([tokenizer.bytes(196), tokenizer.bytes(170)])),
			).toBe('é')
		})

		it('returns a merged token and a control token as their UTF-8 text', () => {
			expect(new TextDecoder().decode(tokenizer.bytes(262))).toBe(' wor')
			expect(new TextDecoder().decode(tokenizer.bytes(0))).toBe(FIXTURE_SPECIAL)
		})

		it('joins, over any encoding, to the bytes of the text it encodes', () => {
			for (const text of TOKENIZER_SAMPLE) {
				const parts = tokenizer.encode(text).map((token) => tokenizer.bytes(token))
				expect(joinBytes(parts)).toStrictEqual(new TextEncoder().encode(text))
			}
		})

		it('returns a fresh array each call', () => {
			const first = tokenizer.bytes(259)
			first.fill(0)
			expect(new TextDecoder().decode(tokenizer.bytes(259))).toBe('hell')
		})

		it('bounds span: no token stands for more bytes', () => {
			const lengths = buildFixtureTokens().map((_, id) => tokenizer.bytes(id).length)
			expect(tokenizer.span).toBe(Math.max(...lengths))
		})

		it('refuses an id outside the vocabulary with ARGUMENT', () => {
			for (const id of [264, -1, 1.5, Number.NaN]) {
				expect(() => tokenizer.bytes(id)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			}
		})
	})

	describe('over a vocabulary that lacks the character of byte 0x04', () => {
		const absent = String.fromCodePoint(0x104)
		const partial = new Tokenizer(
			buildFixtureTokens().filter((token) => token !== absent),
			buildFixtureTypes().slice(1),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
		)

		it('loads, and encodes text without that byte with every later id one lower', () => {
			expect(buildFixtureTokens()).toContain(absent)
			expect(partial.encode('hello world')).toStrictEqual([258, 111, 261, 108, 100])
			expect(partial.decode(partial.encode('hello world'))).toBe('hello world')
		})

		it.each(TOKENIZER_SAMPLE)('round-trips %j exactly', (text) => {
			expect(partial.decode(partial.encode(text))).toBe(text)
		})

		it('refuses text holding that byte with ARGUMENT, naming the byte, where the full vocabulary encodes it', () => {
			expect(tokenizer.encode('a\u0004b')).toStrictEqual([98, 5, 99])
			for (const text of ['a\u0004b', '\u0004', 'hello\u0004world']) {
				expect(() => partial.encode(text)).toThrow(
					expect.objectContaining({
						code: 'ARGUMENT',
						context: expect.objectContaining({ byte: 4 }),
					}),
				)
			}
		})
	})

	it('refuses an id outside the vocabulary with ARGUMENT', () => {
		for (const id of [264, -1, 1.5, Number.NaN]) {
			expect(() => tokenizer.decode([id])).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}
	})

	it('refuses an inconsistent vocabulary with FORMAT', () => {
		expect(
			() => new Tokenizer(buildFixtureTokens(), [1], FIXTURE_MERGES, TOKENIZER_PATTERNS.smollm),
		).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})

	it('refuses a special id outside the vocabulary, and a prepend with no begin id, with FORMAT', () => {
		const tokens = buildFixtureTokens()
		const types = buildFixtureTypes()
		const patterns = TOKENIZER_PATTERNS.smollm
		for (const [fault, begin, prepend, end, ends] of [
			['beginning-of-sequence id 264', 264, false, undefined, []],
			['beginning-of-sequence id -1', -1, false, undefined, []],
			['prepended beginning-of-sequence token with no id', undefined, true, undefined, []],
			['end-of-generation id 264', undefined, false, 264, []],
			['end-of-generation id 1.5', undefined, false, 0, [1.5]],
		] as const) {
			const error = captureError(
				() => new Tokenizer(tokens, types, FIXTURE_MERGES, patterns, begin, prepend, end, ends),
			)
			expect([fault, error]).toMatchObject([
				fault,
				{ code: 'FORMAT', message: expect.stringContaining(fault) },
			])
		}
	})
})
