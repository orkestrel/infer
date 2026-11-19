import { Tokenizer, TOKENIZER_PATTERNS } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildFixtureTokens,
	buildFixtureTypes,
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

	it('prepends the begin id when given', () => {
		const prefixed = new Tokenizer(
			buildFixtureTokens(),
			buildFixtureTypes(),
			FIXTURE_MERGES,
			TOKENIZER_PATTERNS.smollm,
			0,
		)
		expect(prefixed.encode('hi')).toStrictEqual([0, 105, 106])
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
})
