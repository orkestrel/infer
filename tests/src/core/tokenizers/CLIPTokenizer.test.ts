import type { CLIPTokenizerOptions } from '@src/core'
import { buildByteTable, CLIP_CONTEXT_LENGTH, CLIPTokenizer } from '@src/core'
import { captureError } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import { CLIP_FIXTURE_MERGES, CLIP_FIXTURE_TOKENS } from '../../../setup.js'

describe('CLIPTokenizer', () => {
	const alphabet = buildByteTable()
	const begin = CLIP_FIXTURE_TOKENS.length - 2
	const end = CLIP_FIXTURE_TOKENS.length - 1
	const baseOptions: CLIPTokenizerOptions = {
		tokens: CLIP_FIXTURE_TOKENS,
		merges: CLIP_FIXTURE_MERGES,
		begin,
		end,
		pad: end,
	}
	const tokenizer = new CLIPTokenizer(baseOptions)

	it('exposes vocabulary size, default context length, and boundary token ids', () => {
		expect(tokenizer.vocabulary).toBe(CLIP_FIXTURE_TOKENS.length)
		expect(tokenizer.length).toBe(CLIP_CONTEXT_LENGTH)
		expect(tokenizer.begin).toBe(begin)
		expect(tokenizer.end).toBe(end)
		expect(tokenizer.pad).toBe(end)
	})

	it('encodes words by merge rank into fixed-length padded sequences', () => {
		const encoded = tokenizer.encode('a red apple')
		expect(encoded).toHaveLength(CLIP_CONTEXT_LENGTH)
		expect(encoded.slice(0, 5)).toStrictEqual([begin, 320, 513, 517, end])
		expect(encoded.slice(5)).toStrictEqual(
			Array.from({ length: CLIP_CONTEXT_LENGTH - 5 }, () => end),
		)
		expect(tokenizer.decode(encoded)).toBe('a red apple')
	})

	it('merges lower-ranked pairs first when competing merges overlap', () => {
		// Rank 12 ('a a') precedes rank 15 ('a b</w>'), so 'aab' merges as 'aa' + 'b</w>'.
		const preferred = tokenizer.encode('aab')
		expect(preferred.slice(0, 4)).toStrictEqual([begin, 524, 321, end])
		// Reversing the rank order makes 'a b</w>' win first, proving rank order controls merges.
		const swapped = new CLIPTokenizer({
			...baseOptions,
			merges: [...CLIP_FIXTURE_MERGES.slice(0, 12), 'a b</w>', 'a a', 'aa a</w>', 'a b'],
		})
		expect(swapped.encode('aab').slice(0, 4)).toStrictEqual([begin, 64, 527, end])
	})

	it('normalizes unicode to NFC, collapses whitespace, trims, and lowercases without HTML unescaping', () => {
		expect(tokenizer.encode('  A   RED\t\r\nAPPLE  ')).toStrictEqual(
			tokenizer.encode('a red apple'),
		)
		expect(tokenizer.encode('cafe\u0301')).toStrictEqual(tokenizer.encode('caf\u00e9'))
		expect(tokenizer.decode(tokenizer.encode('cafe\u0301'))).toBe('caf\u00e9')
		// HTML entities remain literal characters rather than unescaping '&amp;' to '&'.
		expect(tokenizer.decode(tokenizer.encode('a &amp; b'))).toBe('a & amp ; b')
		expect(tokenizer.encode('a &amp; b')).not.toStrictEqual(tokenizer.encode('a & b'))
	})

	it('frames empty and whitespace-only prompts with begin, end, and pad tokens', () => {
		const empty = tokenizer.encode('')
		expect(empty).toHaveLength(CLIP_CONTEXT_LENGTH)
		expect(empty.slice(0, 3)).toStrictEqual([begin, end, end])
		expect(tokenizer.encode('  \t\n  ')).toStrictEqual(empty)
		expect(tokenizer.decode(empty)).toBe('')
	})

	it('splits contractions, single digits, and embedded special tokens under the CLIP pattern', () => {
		expect(tokenizer.encode("cat's").slice(0, 4)).toStrictEqual([begin, 519, 520, end])
		expect(tokenizer.decode(tokenizer.encode("cat's"))).toBe("cat 's")
		expect(tokenizer.encode("don't").slice(0, 4)).toStrictEqual([begin, 522, 523, end])
		expect(tokenizer.decode(tokenizer.encode("don't"))).toBe("don 't")
		expect(tokenizer.decode(tokenizer.encode("we're i've i'm we'll he'd"))).toBe(
			"we 're i 've i 'm we 'll he 'd",
		)
		// Digits split one character at a time: '4</w>' (275) then '2</w>' (273).
		expect(tokenizer.encode('42').slice(0, 4)).toStrictEqual([begin, 275, 273, end])
		expect(tokenizer.decode(tokenizer.encode('42'))).toBe('4 2')
		// Special tokens embedded in text emit their special ids directly without '</w>'.
		expect(tokenizer.encode('<|startoftext|> a <|endoftext|>').slice(0, 5)).toStrictEqual([
			begin,
			begin,
			320,
			end,
			end,
		])
	})

	it('pads short prompts and truncates overflowing prompts while preserving begin and end', () => {
		const compact = new CLIPTokenizer({ ...baseOptions, length: 6 })
		expect(compact.length).toBe(6)
		expect(compact.encode('a')).toStrictEqual([begin, 320, end, end, end, end])
		expect(compact.encode('a red apple cat')).toStrictEqual([begin, 320, 513, 517, 519, end])
		expect(compact.encode('a red apple cat a red')).toStrictEqual([begin, 320, 513, 517, 519, end])
		const minimal = new CLIPTokenizer({ ...baseOptions, length: 2 })
		expect(minimal.encode('a red apple')).toStrictEqual([begin, end])
		expect(minimal.decode(minimal.encode('a red apple'))).toBe('')
	})

	it('supports OpenCLIP pad id 0 without stripping token 0 before end during decode', () => {
		const openclip = new CLIPTokenizer({ ...baseOptions, pad: 0, length: 8 })
		const encoded = openclip.encode('!?')
		// Token 0 is '!' and token 286 is '?</w>'; trailing zeros after end are padding.
		expect(encoded).toStrictEqual([begin, 0, 286, end, 0, 0, 0, 0])
		expect(openclip.decode(encoded)).toBe('!?')
		expect(openclip.decode(openclip.encode(''))).toBe('')
	})

	it('reassembles multi-byte UTF-8 sequences split across BPE tokens and replaces malformed bytes', () => {
		const accent = tokenizer.encode('é')
		expect(accent.slice(0, 4)).toStrictEqual([
			begin,
			CLIP_FIXTURE_TOKENS.indexOf(alphabet[0xc3] ?? ''),
			CLIP_FIXTURE_TOKENS.indexOf(`${alphabet[0xa9] ?? ''}</w>`),
			end,
		])
		expect(tokenizer.decode(accent)).toBe('é')
		const emoji = tokenizer.encode('😀')
		expect(emoji.slice(0, 6)).toStrictEqual([
			begin,
			CLIP_FIXTURE_TOKENS.indexOf(alphabet[0xf0] ?? ''),
			CLIP_FIXTURE_TOKENS.indexOf(alphabet[0x9f] ?? ''),
			CLIP_FIXTURE_TOKENS.indexOf(alphabet[0x98] ?? ''),
			CLIP_FIXTURE_TOKENS.indexOf(`${alphabet[0x80] ?? ''}</w>`),
			end,
		])
		expect(tokenizer.decode(emoji)).toBe('😀')
		expect(tokenizer.decode(tokenizer.encode('café 😀 red'))).toBe('café 😀 red')
		// Shifted control bytes (code points >= 256 in GPT-2's byte table) round-trip cleanly.
		expect(tokenizer.decode(tokenizer.encode('\u0001'))).toBe('\u0001')
		// Truncating inside a 4-byte emoji yields replacement characters rather than throwing.
		const clipped = new CLIPTokenizer({ ...baseOptions, length: 4 })
		expect(clipped.decode(clipped.encode('😀'))).toBe(String.fromCodePoint(0xfffd))
	})

	it('decodes raw inner token arrays without boundary tokens and decodes empty arrays', () => {
		expect(tokenizer.decode([320, 513, 517])).toBe('a red apple')
		expect(tokenizer.decode([])).toBe('')
	})

	it('isolates internal state from caller mutations to input option arrays', () => {
		const mutableTokens = [...CLIP_FIXTURE_TOKENS]
		const mutableMerges = [...CLIP_FIXTURE_MERGES]
		const isolated = new CLIPTokenizer({
			tokens: mutableTokens,
			merges: mutableMerges,
			begin,
			end,
			pad: end,
			length: 6,
		})
		mutableTokens[320] = 'mutated</w>'
		mutableMerges.length = 0
		expect(isolated.encode('a red')).toStrictEqual([begin, 320, 513, end, end, end])
		expect(isolated.decode([begin, 320, 513, end])).toBe('a red')
	})

	describe('validation and error refusals', () => {
		it('refuses an empty vocabulary, duplicate tokens, or unexpected option fields with ARGUMENT', () => {
			expect(captureError(() => new CLIPTokenizer({ ...baseOptions, tokens: [] }))).toMatchObject({
				code: 'ARGUMENT',
				context: expect.objectContaining({ size: 0 }),
				message: expect.stringContaining('its vocabulary holds no tokens'),
			})
			expect(
				captureError(
					() =>
						new CLIPTokenizer({
							...baseOptions,
							tokens: ['a</w>', 'a</w>'],
							begin: 0,
							end: 1,
							pad: 1,
						}),
				),
			).toMatchObject({
				code: 'ARGUMENT',
				context: { size: 2 },
				message: expect.stringContaining('its vocabulary holds duplicate tokens'),
			})
			const extra: CLIPTokenizerOptions = Object.assign({}, baseOptions, { unknown: true })
			expect(captureError(() => new CLIPTokenizer(extra))).toMatchObject({
				code: 'ARGUMENT',
				context: { field: 'unknown' },
			})
			expect(
				captureError(() => new CLIPTokenizer({ ...baseOptions, begin, end: begin })),
			).toMatchObject({
				code: 'ARGUMENT',
				context: { begin, end: begin },
				message: expect.stringContaining('matches its end id'),
			})
		})

		it.each(['', 'abc', 'a b c', ' a', 'a '])(
			'refuses malformed merge entry %j with ARGUMENT',
			(bad) => {
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, merges: [bad] })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { merge: bad },
					message: expect.stringContaining('not two space-separated symbols'),
				})
			},
		)

		it.each([-1, CLIP_FIXTURE_TOKENS.length])(
			'refuses out-of-range begin, end, or pad id %j with ARGUMENT',
			(invalid) => {
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, begin: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { begin: invalid, size: CLIP_FIXTURE_TOKENS.length },
					message: expect.stringContaining(`its begin id ${String(invalid)}`),
				})
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, end: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { end: invalid, size: CLIP_FIXTURE_TOKENS.length },
					message: expect.stringContaining(`its end id ${String(invalid)}`),
				})
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, pad: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { pad: invalid, size: CLIP_FIXTURE_TOKENS.length },
					message: expect.stringContaining(`its pad id ${String(invalid)}`),
				})
			},
		)

		it.each([1.5, Number.NaN, Number.POSITIVE_INFINITY])(
			'refuses non-integer begin, end, or pad id %j with ARGUMENT',
			(invalid) => {
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, begin: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { field: 'begin' },
				})
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, end: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { field: 'end' },
				})
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, pad: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { field: 'pad' },
				})
			},
		)

		it.each([1, 0, -4])('refuses sequence length %j smaller than 2 with ARGUMENT', (invalid) => {
			expect(
				captureError(() => new CLIPTokenizer({ ...baseOptions, length: invalid })),
			).toMatchObject({
				code: 'ARGUMENT',
				context: { length: invalid },
				message: expect.stringContaining(`its length ${String(invalid)} is smaller than 2`),
			})
		})

		it.each([2.5, Number.NaN])(
			'refuses non-integer sequence length %j with ARGUMENT',
			(invalid) => {
				expect(
					captureError(() => new CLIPTokenizer({ ...baseOptions, length: invalid })),
				).toMatchObject({
					code: 'ARGUMENT',
					context: { field: 'length' },
				})
			},
		)

		it('refuses unmapped symbols during encode on a partial vocabulary with ARGUMENT', () => {
			const partial = new CLIPTokenizer({
				tokens: ['<|startoftext|>', '<|endoftext|>', 'a</w>'],
				merges: [],
				begin: 0,
				end: 1,
				pad: 1,
				length: 4,
			})
			expect(partial.encode('a')).toStrictEqual([0, 2, 1, 1])
			expect(captureError(() => partial.encode('z'))).toMatchObject({
				code: 'ARGUMENT',
				context: { token: 'z</w>' },
				message: expect.stringContaining('no token for'),
			})
		})

		it.each([-1, CLIP_FIXTURE_TOKENS.length, 1.5, Number.NaN])(
			'refuses out-of-range or non-integer decode token id %j even after end with ARGUMENT',
			(invalid) => {
				expect(captureError(() => tokenizer.decode([invalid]))).toMatchObject({
					code: 'ARGUMENT',
					context: { id: invalid, size: CLIP_FIXTURE_TOKENS.length },
					message: expect.stringContaining('outside the vocabulary'),
				})
				expect(captureError(() => tokenizer.decode([begin, 320, end, invalid]))).toMatchObject({
					code: 'ARGUMENT',
					context: { id: invalid, size: CLIP_FIXTURE_TOKENS.length },
					message: expect.stringContaining('outside the vocabulary'),
				})
			},
		)
	})
})
