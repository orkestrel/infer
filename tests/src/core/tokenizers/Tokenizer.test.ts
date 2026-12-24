import type { TokenizerOptions } from '@src/core'
import { joinBytes, splitPieces, Tokenizer, TOKENIZER_PATTERNS, WordMerge } from '@src/core'
import { arrayOf, isRecord } from '@orkestrel/contract'
import { captureError } from '@orkestrel/test'
import { Session } from 'node:inspector/promises'
import { describe, expect, it } from 'vitest'
import {
	buildFixtureTokens,
	buildFixtureTypes,
	buildMergeRanks,
	CHAT_BASE_TEMPLATE,
	encodeByteLevel,
	FIXTURE_MERGES,
	FIXTURE_SPECIAL,
	mergeByRescan,
	TOKENIZER_SAMPLE,
} from '../../../setup.js'

describe('Tokenizer', () => {
	const options: TokenizerOptions = {
		tokens: buildFixtureTokens(),
		types: buildFixtureTypes(),
		merges: FIXTURE_MERGES,
		patterns: TOKENIZER_PATTERNS.smollm,
	}
	const tokenizer = new Tokenizer(options)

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
		const gpt2 = new Tokenizer({ ...options, patterns: TOKENIZER_PATTERNS['gpt-2'] })
		expect(gpt2.encode('a12')).toStrictEqual([98, 263])
	})

	it('splits text at each match of a pattern into the ids a hand derivation gives', () => {
		const matched = new Tokenizer({ ...options, patterns: [/l/gu] })
		expect(matched.encode('hello')).toStrictEqual([257, 109, 109, 112])
		expect(matched.encode('lhe')).toStrictEqual([109, 257])
		expect(matched.encode('hehe')).toStrictEqual([257, 257])
		expect(matched.encode('hello')).toStrictEqual([257, 109, 109, 112])
	})

	it('splits text at each empty match of a pattern, stepping over a whole character', () => {
		const empty = new Tokenizer({ ...options, patterns: [/(?=l)/gu] })
		expect(empty.encode('hello')).toStrictEqual([257, 109, 109, 112])
		expect(empty.encode('ll')).toStrictEqual([109, 109])
		const paired = new Tokenizer({ ...options, patterns: [/(?<=e)/gu] })
		expect(paired.encode('he😀ll')).toStrictEqual([257, 241, 160, 153, 129, 258])
		expect(paired.encode('hell')).toStrictEqual([257, 258])
	})

	it('steps one unit over an empty match without the u flag, which parts a surrogate pair', () => {
		const whole = new Tokenizer({ ...options, patterns: [/x*/gu] })
		expect(whole.encode('😀')).toStrictEqual([241, 160, 153, 129])
		const parted = new Tokenizer({ ...options, patterns: [/x*/g] })
		expect(parted.encode('😀')).toStrictEqual([240, 192, 190, 240, 192, 190])
	})

	it('splits each text from its first character whatever position a caller’s pattern holds', () => {
		const digit = /\p{N}/gu
		digit.lastIndex = 2
		const moved = new Tokenizer({ ...options, patterns: [digit, ...TOKENIZER_PATTERNS['gpt-2']] })
		expect(moved.encode('12')).toStrictEqual([50, 51])
		expect(moved.encode('12')).toStrictEqual([50, 51])
		expect(digit.lastIndex).toBe(2)
		expect(tokenizer.encode('a12')).toStrictEqual([98, 50, 51])
		expect(TOKENIZER_PATTERNS.smollm.map((pattern) => pattern.lastIndex)).toStrictEqual([0, 0])
	})

	it('refuses to split text by a pattern without the g flag, and encodes empty text', () => {
		const single = new Tokenizer({ ...options, patterns: [/l/u] })
		expect(single.encode('')).toStrictEqual([])
		expect(captureError(() => single.encode('hello'))).toBeInstanceOf(TypeError)
	})

	it('splits a control token out of text and decodes it as its own text', () => {
		expect(tokenizer.encode(`hi${FIXTURE_SPECIAL}hi`)).toStrictEqual([105, 106, 0, 105, 106])
		expect(tokenizer.encode(FIXTURE_SPECIAL)).toStrictEqual([0])
		expect(tokenizer.decode([105, 106, 0])).toBe(`hi${FIXTURE_SPECIAL}`)
	})

	it('encodes a long run of plain text beside a control token', () => {
		const text = 'ab '.repeat(200_000)
		const plain = tokenizer.encode(text)
		const cases: ReadonlyArray<readonly [input: string, controls: readonly number[]]> = [
			[`${text}${FIXTURE_SPECIAL}`, [plain.length]],
			[`${FIXTURE_SPECIAL}${text}`, [0]],
			[`${text}${FIXTURE_SPECIAL}${text}`, [plain.length]],
		]
		for (const [input, controls] of cases) {
			const ids = tokenizer.encode(input)
			const rest = ids.filter((id) => id !== 0)
			const expected = input.length > text.length * 2 ? [...plain, ...plain] : plain
			expect(ids).toHaveLength(expected.length + controls.length)
			expect(ids.flatMap((id, index) => (id === 0 ? [index] : []))).toStrictEqual(controls)
			expect(rest).toHaveLength(expected.length)
			expect(rest.findIndex((id, index) => id !== expected[index])).toBe(-1)
		}
	})

	it('encodes a control token as bytes when its type is normal', () => {
		const plain = new Tokenizer({ ...options, types: buildFixtureTokens().map(() => 1) })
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
		const prefixed = new Tokenizer({ ...options, begin: 0, prepend: true })
		expect(prefixed.encode('hi')).toStrictEqual([0, 105, 106])
		expect(prefixed.encode('')).toStrictEqual([0])
		expect(prefixed.begin).toBe(0)
		const held = new Tokenizer({ ...options, begin: 0, prepend: false })
		expect(held.encode('hi')).toStrictEqual([105, 106])
		expect(held.encode('')).toStrictEqual([])
		expect(held.begin).toBe(0)
		expect(new Tokenizer({ ...options, begin: 0 }).encode('hi')).toStrictEqual([105, 106])
		expect([tokenizer.begin, tokenizer.end, tokenizer.template]).toStrictEqual([
			undefined,
			undefined,
			undefined,
		])
	})

	it('holds the end id and the chat template it is given', () => {
		const chat = new Tokenizer({ ...options, end: 105, ends: [], template: CHAT_BASE_TEMPLATE })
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
		const renamed: TokenizerOptions = { ...options, tokens: plain }

		it('is empty when the vocabulary declares no end id and holds no named token', () => {
			expect(new Tokenizer(renamed).ends).toStrictEqual([])
		})

		it('holds the end-of-sequence id, always, whatever its text and type', () => {
			for (const end of [105, 0]) {
				const ending = new Tokenizer({ ...renamed, end })
				expect(ending.ends).toStrictEqual([end])
			}
		})

		it('holds a declared end-of-turn id', () => {
			expect(new Tokenizer({ ...renamed, ends: [260] }).ends).toStrictEqual([260])
		})

		it('holds a declared end-of-message id beside the end-of-turn and end-of-sequence ids', () => {
			expect(new Tokenizer({ ...renamed, end: 105, ends: [260, 33] }).ends).toStrictEqual([
				33, 105, 260,
			])
		})

		it('holds each token whose text llama.cpp names, whatever its type', () => {
			expect(new Tokenizer(options).ends).toStrictEqual([0])
			// Id 66 is the byte-level token of `A`, which no fixture merge uses.
			const named = plain.map((token, id) => (id === 66 ? '<|im_end|>' : token))
			expect([plain[66], types[66]]).toStrictEqual(['A', 1])
			expect(new Tokenizer({ ...renamed, tokens: named }).ends).toStrictEqual([66])
		})

		it('holds each id once, ascending, when the sources overlap', () => {
			expect(new Tokenizer({ ...options, end: 0, ends: [0, 0] }).ends).toStrictEqual([0])
			expect(new Tokenizer({ ...options, end: 105, ends: [260] }).ends).toStrictEqual([0, 105, 260])
		})

		it('holds no beginning-of-sequence id that no source names', () => {
			const prefixed = new Tokenizer({ ...renamed, begin: 260, prepend: true, end: 105 })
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
		const partial = new Tokenizer({
			...options,
			tokens: buildFixtureTokens().filter((token) => token !== absent),
			types: buildFixtureTypes().slice(1),
		})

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
		expect(() => new Tokenizer({ ...options, types: [1] })).toThrow(
			expect.objectContaining({ code: 'FORMAT' }),
		)
	})

	it('refuses a special id outside the vocabulary, and a prepend with no begin id, with FORMAT', () => {
		for (const [fault, begin, prepend, end, ends] of [
			['beginning-of-sequence id 264', 264, false, undefined, []],
			['beginning-of-sequence id -1', -1, false, undefined, []],
			['prepended beginning-of-sequence token with no id', undefined, true, undefined, []],
			['end-of-generation id 264', undefined, false, 264, []],
			['end-of-generation id 1.5', undefined, false, 0, [1.5]],
		] as const) {
			const error = captureError(() => new Tokenizer({ ...options, begin, prepend, end, ends }))
			expect([fault, error]).toMatchObject([
				fault,
				{ code: 'FORMAT', message: expect.stringContaining(fault) },
			])
		}
	})

	it('caches token byte slices without exposing mutable shared backing buffers', () => {
		const first = tokenizer.bytes(259)
		const expected = Uint8Array.from(first)
		first.fill(0)
		const second = tokenizer.bytes(259)
		expect(second).toStrictEqual(expected)
		expect(tokenizer.decode([259, 112, 262, 109, 101])).toBe('hello world')
	})

	describe('the piece cache', () => {
		const ranks = buildMergeRanks(FIXTURE_MERGES, 1)
		const tokens = buildFixtureTokens()
		// Without patterns the whole text is one piece, so a case's length is its piece's length.
		const whole: TokenizerOptions = { ...options, patterns: [] }

		it.each([
			['31 ASCII units', 'hello wor12'.repeat(3).slice(0, 31), 31],
			['32 ASCII units', 'hello wor12'.repeat(3).slice(0, 32), 32],
			['33 ASCII units', 'hello wor12'.repeat(3).slice(0, 33), 33],
			['31 units of multi-byte characters', 'é日ü한'.repeat(8).slice(0, 31), 31],
			['32 units of multi-byte characters', 'é日ü한'.repeat(8), 32],
			['33 units of multi-byte characters', `${'é日ü한'.repeat(8)}é`, 33],
			['31 units of surrogate pairs and one letter', `${'😀'.repeat(15)}h`, 31],
			['32 units of surrogate pairs', '😀'.repeat(16), 32],
			['33 units of surrogate pairs and one letter', `h${'😀'.repeat(16)}`, 33],
			['a joined emoji sequence', '👩‍👩‍👧‍👦', 11],
			['a code snippet', 'if (x[12] !== y) { return `he` }', 32],
			['punctuation and white space', ' \t\r\n.,;:!?—…  ()[]{}', 20],
			['the text of a special token', FIXTURE_SPECIAL, 7],
			['a special token inside other text', `hell${FIXTURE_SPECIAL} wor`, 15],
		])('repeats the rescan reference ids for %s', (_, piece, length) => {
			const expected = mergeByRescan(encodeByteLevel(piece), ranks).map((symbol) =>
				tokens.indexOf(symbol),
			)
			const caching = new Tokenizer(whole)
			const first = caching.encode(piece, { special: false })
			expect(piece).toHaveLength(length)
			expect(first).toStrictEqual(expected)
			expect(caching.encode(piece, { special: false })).toStrictEqual(expected)
			expect(caching.encode(piece, { special: false })).not.toBe(first)
		})

		it('repeats a cold tokenizer’s ids over every split pattern and sample text', () => {
			for (const patterns of Object.values(TOKENIZER_PATTERNS)) {
				const caching = new Tokenizer({ ...options, patterns })
				for (const text of [...TOKENIZER_SAMPLE, ...TOKENIZER_SAMPLE]) {
					expect(caching.encode(text)).toStrictEqual(
						new Tokenizer({ ...options, patterns }).encode(text),
					)
				}
			}
		})

		it('repeats each spelling of a special token whichever spelling it cached first', () => {
			const synthetic: TokenizerOptions = {
				...options,
				tokens: [...buildFixtureTokens(), 'xy'],
				types: [...buildFixtureTypes(), 3],
				merges: [...FIXTURE_MERGES, 'x y'],
			}
			const special = buildFixtureTokens().length
			const literal = { literal: [{ start: 0, end: 2 }] }
			const bytes = [tokens.indexOf('x'), tokens.indexOf('y')]
			const caching = new Tokenizer(synthetic)
			for (let round = 0; round < 2; round += 1) {
				expect(caching.encode('xy', { special: false })).toStrictEqual(bytes)
				expect(caching.encode('xy')).toStrictEqual([special])
				expect(caching.encode('xy', literal)).toStrictEqual(bytes)
				expect(caching.encode('xyxy', literal)).toStrictEqual([...bytes, special])
			}
		})

		it('keeps each instance’s ids apart when two vocabularies share a piece', () => {
			const shifted = new Tokenizer({
				...options,
				tokens: ['<|pad|>', ...buildFixtureTokens()],
				types: [3, ...buildFixtureTypes()],
			})
			const ids = tokenizer.encode('hello world')
			expect(shifted.encode('hello world')).toStrictEqual(ids.map((id) => id + 1))
			expect(tokenizer.encode('hello world')).toStrictEqual(ids)
			expect(new Tokenizer(options).encode('hello world')).toStrictEqual(ids)
		})

		it('keeps its ids when a caller writes over an earlier result', () => {
			const caching = new Tokenizer(whole)
			const first = caching.encode('hello')
			const expected = Array.from(first)
			Reflect.set(first, 0, -1)
			expect(caching.encode('hello')).toStrictEqual(expected)
		})

		it('refuses a byte the vocabulary lacks on every call, and encodes the piece beside it', () => {
			const absent = String.fromCodePoint(0x104)
			const partial = new Tokenizer({
				...options,
				tokens: buildFixtureTokens().filter((token) => token !== absent),
				types: buildFixtureTypes().slice(1),
			})
			for (let round = 0; round < 2; round += 1) {
				expect(() => partial.encode('a\u0004b')).toThrow(
					expect.objectContaining({ code: 'ARGUMENT' }),
				)
				expect(partial.decode(partial.encode('ab'))).toBe('ab')
			}
		})

		it('holds at most 131,072 pieces, and repeats the ids of a piece it dropped', async () => {
			const caching = new Tokenizer(whole)
			const first = caching.encode('hello 0')
			const session = new Session()
			session.connect()
			try {
				Reflect.set(globalThis, 'inspectedTokenizer', caching)
				const { result } = await session.post('Runtime.evaluate', {
					expression: 'globalThis.inspectedTokenizer',
				})
				const objectId = result.objectId ?? ''
				const sizes: Array<string | undefined> = []
				for (const [start, end] of [
					[1, 131_071],
					[131_071, 131_072],
					[131_072, 140_000],
				] as const) {
					for (let index = start; index < end; index += 1) caching.encode(`hello ${index}`)
					// The debugger reads the private map's size without the class exposing it.
					const properties = await session.post('Runtime.getProperties', {
						objectId,
						ownProperties: true,
					})
					const listed: unknown = Reflect.get(properties, 'privateProperties')
					const held: unknown = (arrayOf(isRecord)(listed) ? listed : []).find(
						(property) => property.name === '#pieces',
					)?.value
					sizes.push(
						isRecord(held) && typeof held.description === 'string' ? held.description : undefined,
					)
				}
				expect(sizes).toStrictEqual(['Map(131071)', 'Map(131072)', 'Map(131072)'])
			} finally {
				Reflect.deleteProperty(globalThis, 'inspectedTokenizer')
				session.disconnect()
			}
			expect(caching.encode('hello 0')).toStrictEqual(first)
			expect(caching.encode('hello 139999')).toStrictEqual(
				new Tokenizer(whole).encode('hello 139999'),
			)
		}, 60_000)
	})

	describe('specials and literal-range encoding', () => {
		it('exposes control and defined special ids as a defensive copy', () => {
			const specials = tokenizer.specials
			expect(Array.from(specials)).toStrictEqual([0])
			expect(specials.has(0)).toBe(true)
			expect(specials.has(105)).toBe(false)
			expect(tokenizer.specials).not.toBe(specials)
		})

		it('encodes special text as ordinary BPE tokens when special is false or covered by literal ranges', () => {
			const disabled = tokenizer.encode(`hi${FIXTURE_SPECIAL}hi`, { special: false })
			expect(disabled).not.toContain(0)
			expect(tokenizer.decode(disabled)).toBe(`hi${FIXTURE_SPECIAL}hi`)

			const prompt = `${FIXTURE_SPECIAL}hello ${FIXTURE_SPECIAL} world${FIXTURE_SPECIAL}`
			const literalStart = FIXTURE_SPECIAL.length
			const literalEnd = prompt.length - FIXTURE_SPECIAL.length
			const framed = tokenizer.encode(prompt, {
				literal: [{ start: literalStart, end: literalEnd }],
			})
			expect(framed[0]).toBe(0)
			expect(framed.at(-1)).toBe(0)
			expect(framed.slice(1, -1)).not.toContain(0)
			expect(tokenizer.decode(framed)).toBe(prompt)
		})

		it('preserves BPE merges across template and literal range seams', () => {
			const text = `${FIXTURE_SPECIAL}hello world`
			const plain = tokenizer.encode(text)
			const withLiteral = tokenizer.encode(text, {
				literal: [{ start: FIXTURE_SPECIAL.length + 2, end: text.length }],
			})
			expect(withLiteral).toStrictEqual(plain)
		})

		it('splits any synthetic BPE merge producing a special token id back into raw bytes when special is false', () => {
			const synthetic = new Tokenizer({
				tokens: [...buildFixtureTokens(), 'xy'],
				types: [...buildFixtureTypes(), 3],
				merges: [...FIXTURE_MERGES, 'x y'],
				patterns: TOKENIZER_PATTERNS.smollm,
			})
			const specialId = buildFixtureTokens().length
			expect(synthetic.specials.has(specialId)).toBe(true)
			expect(synthetic.encode('xy')).toStrictEqual([specialId])
			const literalIds = synthetic.encode('xy', { special: false })
			expect(literalIds).not.toContain(specialId)
			expect(synthetic.decode(literalIds)).toBe('xy')
		})

		it('refuses invalid encode options or out-of-bounds literal ranges with ARGUMENT', () => {
			for (const bad of [
				{ special: 'no' },
				{ literal: 'bad' },
				{ literal: [{ start: 2, end: 1 }] },
				{ literal: [{ start: 0, end: 99 }] },
				{ literal: [{ start: -1, end: 1 }] },
			]) {
				const error = captureError(() => Reflect.apply(tokenizer.encode, tokenizer, ['hi', bad]))
				expect(error).toMatchObject({ code: 'ARGUMENT' })
			}
		})

		it('matches WordMerge and mergeByRescan across sample text, every pattern preset, and pieces above 4,096 bytes', () => {
			const fixtureTokens = buildFixtureTokens()
			const tokenIds = new Map(fixtureTokens.map((token, id) => [token, id]))
			const ranks = new Map(FIXTURE_MERGES.map((merge, rank) => [merge, rank]))
			const longWord = 'hello'.repeat(900)
			const samples = [...TOKENIZER_SAMPLE, longWord, `${FIXTURE_SPECIAL}${longWord}world`]
			for (const patterns of Object.values(TOKENIZER_PATTERNS)) {
				const candidate = new Tokenizer({ ...options, patterns })
				for (const text of samples) {
					const expected: number[] = []
					const currentPieces = patterns.reduce<readonly string[]>(
						(pieces, pattern) => pieces.flatMap((piece) => splitPieces(piece, pattern)),
						text.length === 0 ? [] : [text],
					)
					for (const piece of currentPieces) {
						for (const symbol of new WordMerge(encodeByteLevel(piece), { ranks }).execute()) {
							expected.push(tokenIds.get(symbol) ?? -1)
						}
					}
					expect(candidate.encode(text, { special: false })).toStrictEqual(expected)
				}
			}
			const raw = new Tokenizer({ ...options, patterns: [] })
			const rescanned: number[] = []
			for (const symbol of mergeByRescan(encodeByteLevel(longWord), ranks)) {
				rescanned.push(tokenIds.get(symbol) ?? -1)
			}
			expect(raw.encode(longWord, { special: false })).toStrictEqual(rescanned)
		})

		it('gives the last entry precedence when a merge string repeats', () => {
			const repeated = new Tokenizer({
				tokens: [...buildFixtureTokens(), 'ab', 'bc', 'abc'],
				types: [...buildFixtureTypes(), 1, 1, 1],
				merges: ['a b', 'b c', 'a b'],
				patterns: [],
			})
			const base = buildFixtureTokens().length
			expect(repeated.encode('abc')).toStrictEqual([98, base + 1])
		})

		it('encodes lone surrogates identically to U+FFFD inside and outside the cache', () => {
			const patterns: readonly RegExp[] = []
			const raw = new Tokenizer({ ...options, patterns })
			const longLone = `${'a'.repeat(40)}\ud800b`
			const longReplacement = `${'a'.repeat(40)}\ufffdb`
			expect(raw.encode('\ud800')).toStrictEqual(raw.encode('\ufffd'))
			expect(raw.encode('a\udc00b')).toStrictEqual(raw.encode('a\ufffdb'))
			expect(raw.encode(longLone)).toStrictEqual(raw.encode(longReplacement))
		})

		it('encodes a single-ASCII special token as its byte id and refuses a standalone missing byte', () => {
			const tokens = buildFixtureTokens()
			const types = buildFixtureTypes().map((type, id) => (tokens[id] === 'a' ? 3 : type))
			const singleSpecial = new Tokenizer({
				tokens,
				types,
				merges: FIXTURE_MERGES,
				patterns: [],
			})
			expect(singleSpecial.encode('a', { special: false })).toStrictEqual([98])
			const absent = String.fromCodePoint(0x104)
			const partial = new Tokenizer({
				...options,
				tokens: buildFixtureTokens().filter((token) => token !== absent),
				types: buildFixtureTypes().slice(1),
			})
			const error = captureError(() => partial.encode('\u0004'))
			expect(error).toMatchObject({ code: 'ARGUMENT', context: { byte: 4 } })
		})

		it('resolves pair-table hash collisions identically to WordMerge', () => {
			const baseTokens = buildFixtureTokens()
			const extraTokens: string[] = []
			const extraMerges: string[] = []
			const extraTypes: number[] = []
			for (let left = 0; left < 20; left += 1) {
				const a = baseTokens[66 + left] ?? 'a'
				const b = baseTokens[66 + ((left + 1) % 20)] ?? 'b'
				extraTokens.push(`${a}${b}`)
				extraTypes.push(1)
				extraMerges.push(`${a} ${b}`)
			}
			const colliding = new Tokenizer({
				tokens: [...baseTokens, ...extraTokens],
				types: [...buildFixtureTypes(), ...extraTypes],
				merges: [...FIXTURE_MERGES, ...extraMerges],
				patterns: TOKENIZER_PATTERNS.smollm,
			})
			const allMerges = [...FIXTURE_MERGES, ...extraMerges]
			const ranks = new Map(allMerges.map((merge, rank) => [merge, rank]))
			const map = new Map([...baseTokens, ...extraTokens].map((token, id) => [token, id]))
			for (const word of ['AB', 'BC', 'CD', 'DE', 'EF', 'TA', 'ABAB']) {
				const expected: number[] = []
				for (const symbol of new WordMerge(encodeByteLevel(word), { ranks }).execute()) {
					expected.push(map.get(symbol) ?? -1)
				}
				expect(colliding.encode(word)).toStrictEqual(expected)
			}
		})

		it('decodes repeated BOM and invalid UTF-8 sequences cleanly using the stateless shared decoder', () => {
			const first = tokenizer.decode([0xef + 1, 0xbb + 1, 0xbf + 1, 105])
			const invalid = tokenizer.decode([0xff + 1, 0xfe + 1])
			const afterInvalid = tokenizer.decode([105, 106])
			expect(first).toBe('h')
			expect(invalid).toBe('\ufffd\ufffd')
			expect(afterInvalid).toBe('hi')
		})
	})
})
