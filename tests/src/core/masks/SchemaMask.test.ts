import type { JSONSchema } from '@orkestrel/contract'
import type { SchemaDocument, TokenizerInterface } from '@src/core'
import { admitValue, attempt, createContract, parseJSON, schemaToShape } from '@orkestrel/contract'
import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import {
	buildMatrixDefinition,
	captureError,
	filterMatrixDistinct,
	invokeUnchecked,
	parseMatrix,
	requireValue,
	resolveMatrix,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import {
	buildByteTable,
	compileSchemaGrammar,
	createSchemaMask,
	SCHEMA_FORCE_LIMIT,
	SCHEMA_SPACE_LIMIT,
	SchemaMask,
	TOKEN_TYPES,
	Tokenizer,
	UTF8_ENCODER,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	createBpeSchemaTokenizer,
	createSchemaTestTokenizer,
	observeSchemaMaskMatrixCase,
	runConstrainedSampling,
	SCHEMA_MASK_COMPACTS,
	SCHEMA_MASK_CONSTRUCTS,
	SCHEMA_MASK_FORCEDS,
	SCHEMA_MASK_SPLITS,
	SCHEMA_MASK_STEPS,
} from '../../../setup.js'

const MATRIX_FILES = import.meta.glob<string>('../../../fixtures/matrices/schemaMask.md', {
	query: '?raw',
	import: 'default',
	eager: true,
})
const SCHEMA_MASK_MATRIX_TEXT = requireValue(
	MATRIX_FILES['../../../fixtures/matrices/schemaMask.md'],
	'the schemaMask matrix fixture',
)
const GONE_SCHEMA: SchemaDocument = Object.freeze({
	type: 'object',
	properties: { gone: { not: {} } },
})
const INVOICE_SCHEMA: SchemaDocument = Object.freeze({
	type: 'object',
	properties: {
		vendor: { type: 'string' },
		number: { type: 'string' },
		total: { type: 'number' },
		items: {
			type: 'array',
			items: {
				type: 'object',
				properties: { description: { type: 'string' }, amount: { type: 'number' } },
				required: ['description', 'amount'],
				additionalProperties: false,
			},
		},
	},
	required: ['vendor', 'number', 'total', 'items'],
	additionalProperties: false,
})

describe('SchemaMask', () => {
	it('masks end tokens before root completion and admits them once the root object closes', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const schema: SchemaDocument = {
			type: 'object',
			properties: {
				verdict: { enum: ['met', 'unmet'] },
				score: { type: 'integer', minimum: 0, maximum: 10 },
			},
			required: ['verdict', 'score'],
			additionalProperties: false,
		}
		const mask = createSchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer, vocabulary })
		const opening = mask.clear()
		expect(mask.accepts(opening)).toBe(false)
		const openingLogits = new Float32Array(vocabulary)
		mask.mask(opening, openingLogits)
		expect(openingLogits[endId]).toBe(Number.NEGATIVE_INFINITY)
		expect(openingLogits[0x7b]).toBe(0)
		expect(openingLogits[0x5b]).toBe(Number.NEGATIVE_INFINITY)

		const sequence = Array.from(UTF8_ENCODER.encode('{"verdict":"met","score":7}'))
		let state = opening
		for (let index = 0; index < sequence.length - 1; index += 1) {
			state = mask.advance(state, sequence[index] ?? 0)
			expect(mask.accepts(state)).toBe(false)
			const midLogits = new Float32Array(vocabulary)
			mask.mask(state, midLogits)
			expect(midLogits[endId]).toBe(Number.NEGATIVE_INFINITY)
		}
		const closed = mask.advance(state, sequence[sequence.length - 1] ?? 0)
		expect(mask.accepts(closed)).toBe(true)
		const closingLogits = new Float32Array(vocabulary)
		mask.mask(closed, closingLogits)
		expect(closingLogits[endId]).toBe(0)
		expect(closingLogits[0x7b]).toBe(Number.NEGATIVE_INFINITY)
		const done = mask.advance(closed, endId)
		expect(mask.accepts(done)).toBe(true)
	})

	it('enforces split multi-byte UTF-8 continuations across BPE tokens in strings and literals', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		const mask = new SchemaMask({
			grammar: compileSchemaGrammar({ type: 'string', minLength: 1 }),
			tokenizer,
			vocabulary,
		})
		// 2-byte 'é' (0xC3 0xA9) split across caf_lead ([", c, a, f, 0xC3]) and e_cont_quote ([0xA9, "]).
		const afterLead = mask.advance(mask.clear(), ids['caf_lead'] ?? 0)
		expect(mask.accepts(afterLead)).toBe(false)
		const logits = new Float32Array(vocabulary)
		mask.mask(afterLead, logits)
		expect(logits[ids['e_cont_quote'] ?? 0]).toBe(0)
		expect(logits[0xa9]).toBe(0)
		expect(logits[0x22]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0x61]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0xc3]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[endId]).toBe(Number.NEGATIVE_INFINITY)
		const finished = mask.advance(afterLead, ids['e_cont_quote'] ?? 0)
		expect(mask.accepts(finished)).toBe(true)

		// 3-byte '€' (0xE2 0x82 0xAC) and 4-byte astral '🚀' (0xF0 0x9F 0x9A 0x80) split across tokens.
		const afterOpen = mask.advance(mask.clear(), 0x22)
		const afterEuroLead = mask.advance(afterOpen, 0xe2)
		const euroLogits = new Float32Array(vocabulary)
		mask.mask(afterEuroLead, euroLogits)
		expect(euroLogits[ids['euro_tail'] ?? 0]).toBe(0)
		expect(euroLogits[0x22]).toBe(Number.NEGATIVE_INFINITY)
		const afterEuro = mask.advance(afterEuroLead, ids['euro_tail'] ?? 0)
		const afterRocketHi = mask.advance(afterEuro, ids['rocket_hi'] ?? 0)
		const rocketLogits = new Float32Array(vocabulary)
		mask.mask(afterRocketHi, rocketLogits)
		expect(rocketLogits[ids['rocket_lo'] ?? 0]).toBe(0)
		expect(rocketLogits[0x22]).toBe(Number.NEGATIVE_INFINITY)
		const afterRocket = mask.advance(afterRocketHi, ids['rocket_lo'] ?? 0)
		const closed = mask.advance(afterRocket, 0x22)
		expect(mask.accepts(closed)).toBe(true)
		expect(
			parseJSON(
				tokenizer.decode([
					0x22,
					0xe2,
					ids['euro_tail'] ?? 0,
					ids['rocket_hi'] ?? 0,
					ids['rocket_lo'] ?? 0,
					0x22,
				]),
			),
		).toBe('€🚀')

		// Rejects overlong UTF-8 lead (0xC0) and UTF-16 surrogate continuation (0xED followed by 0xA0).
		const openLogits = new Float32Array(vocabulary)
		mask.mask(afterOpen, openLogits)
		expect(openLogits[0xc0]).toBe(Number.NEGATIVE_INFINITY)
		const afterEd = mask.advance(afterOpen, 0xed)
		const edLogits = new Float32Array(vocabulary)
		mask.mask(afterEd, edLogits)
		expect(edLogits[0xa0]).toBe(Number.NEGATIVE_INFINITY)
		expect(edLogits[0x9f]).toBe(0)
	})

	it('enforces numeric bounds, prefix-overlapping enums, escapes, arrays, and anyOf branches', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		// Numeric bounds: exclusive (0, 1) forbids 0 and 1, requires fraction.
		const openUnit = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'number', exclusiveMinimum: 0, exclusiveMaximum: 1 }),
			tokenizer,
			vocabulary,
		})
		const startLogits = new Float32Array(vocabulary)
		openUnit.mask(openUnit.clear(), startLogits)
		expect(startLogits[0x30]).toBe(0)
		expect(startLogits[0x31]).toBe(Number.NEGATIVE_INFINITY)
		expect(startLogits[0x2d]).toBe(Number.NEGATIVE_INFINITY)
		const afterZero = openUnit.advance(openUnit.clear(), 0x30)
		expect(openUnit.accepts(afterZero)).toBe(false)
		const afterDot = openUnit.advance(afterZero, 0x2e)
		expect(openUnit.accepts(afterDot)).toBe(false)
		const afterFive = openUnit.advance(afterDot, 0x35)
		expect(openUnit.accepts(afterFive)).toBe(true)

		// Prefix-overlapping numeric enum [1, 10] accepts after '1' and still permits '0'.
		const overlapMask = createSchemaMask({
			grammar: compileSchemaGrammar({ enum: [1, 10] }),
			tokenizer,
			vocabulary,
		})
		const afterOne = overlapMask.advance(overlapMask.clear(), 0x31)
		expect(overlapMask.accepts(afterOne)).toBe(true)
		const oneLogits = new Float32Array(vocabulary)
		overlapMask.mask(afterOne, oneLogits)
		expect(oneLogits[endId]).toBe(0)
		expect(oneLogits[0x30]).toBe(0)
		const afterTen = overlapMask.advance(afterOne, 0x30)
		expect(overlapMask.accepts(afterTen)).toBe(true)

		// JSON escapes admit \n, \", \u0041 and refuse invalid \x or raw newline.
		const stringMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'string', minLength: 2, maxLength: 4 }),
			tokenizer,
			vocabulary,
		})
		const inString = stringMask.advance(stringMask.clear(), 0x22)
		const strLogits = new Float32Array(vocabulary)
		stringMask.mask(inString, strLogits)
		expect(strLogits[0x0a]).toBe(Number.NEGATIVE_INFINITY)
		expect(strLogits[ids['esc_n'] ?? 0]).toBe(0)
		expect(strLogits[ids['esc_u0041'] ?? 0]).toBe(0)
		const afterBackslash = stringMask.advance(inString, 0x5c)
		const escLogits = new Float32Array(vocabulary)
		stringMask.mask(afterBackslash, escLogits)
		expect(escLogits[0x6e]).toBe(0)
		expect(escLogits[0x78]).toBe(Number.NEGATIVE_INFINITY)

		// Discriminated anyOf with shared prefix {"kind":...}.
		const unionMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				anyOf: [
					{
						type: 'object',
						properties: { kind: { const: 'a' }, x: { type: 'integer', minimum: 1, maximum: 9 } },
						required: ['kind', 'x'],
						additionalProperties: false,
					},
					{
						type: 'object',
						properties: { kind: { const: 'b' }, y: { type: 'boolean' } },
						required: ['kind', 'y'],
						additionalProperties: false,
					},
				],
			}),
			tokenizer,
			vocabulary,
		})
		const bytes = Array.from(UTF8_ENCODER.encode('{"kind":"b","y":true}'))
		let unionState = unionMask.clear()
		for (let index = 0; index < bytes.length; index += 1) {
			unionState = unionMask.advance(unionState, bytes[index] ?? 0)
		}
		expect(unionMask.accepts(unionState)).toBe(true)
	})

	it('caches bitmasks lazily and produces 100% contract-valid JSON across seeded sampling runs', () => {
		const schemas: readonly JSONSchema[] = [
			{
				type: 'object',
				properties: {
					verdict: { enum: ['met', 'unmet'] },
					confidence: { type: 'integer', minimum: 1, maximum: 99 },
					flag: { type: 'boolean' },
				},
				required: ['verdict', 'confidence', 'flag'],
				additionalProperties: false,
			},
			{
				type: 'array',
				items: { enum: ['a', 'b'] },
				minItems: 1,
				maxItems: 3,
			},
			{
				anyOf: [{ enum: ['ok'] }, { type: 'null' }, { type: 'integer', minimum: -5, maximum: 5 }],
			},
		]
		for (const [schemaIndex, schema] of schemas.entries()) {
			const contract = createContract(schemaToShape(schema))
			for (let seed = 1; seed <= 5; seed += 1) {
				const run = runConstrainedSampling(schema, schemaIndex * 100 + seed, 256)
				expect(run.accepted).toBe(true)
				const parsed = parseJSON(run.text)
				expect(parsed).not.toBeUndefined()
				expect(admitValue(contract, parsed).success).toBe(true)
			}
		}
	})

	it('fails planted negative controls when EOS is admitted at unclosed brace or split UTF-8 continuation is skipped', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		const objectSchema: SchemaDocument = {
			type: 'object',
			properties: { ok: { type: 'boolean' } },
			required: ['ok'],
			additionalProperties: false,
		}
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar(objectSchema),
			tokenizer,
			vocabulary,
		})
		// Negative control 1: admitting EOS right after '{' yields unparseable JSON; SchemaMask refuses it.
		const unclosed = mask.advance(mask.clear(), 0x7b)
		expect(mask.accepts(unclosed)).toBe(false)
		expect(captureError(() => mask.advance(unclosed, endId))).toMatchObject({ code: 'ARGUMENT' })
		const unclosedText = tokenizer.decode([0x7b])
		expect(parseJSON(unclosedText)).toBeUndefined()

		// Negative control 2: skipping split-UTF-8 continuation after 0xC3 yields U+FFFD; SchemaMask refuses '"'.
		const strMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'string' }),
			tokenizer,
			vocabulary,
		})
		const midUtf8 = strMask.advance(strMask.clear(), ids['caf_lead'] ?? 0)
		expect(captureError(() => strMask.advance(midUtf8, 0x22))).toMatchObject({ code: 'ARGUMENT' })
		const brokenUtf8 = tokenizer.decode([ids['caf_lead'] ?? 0, 0x22])
		expect(brokenUtf8).toContain('\ufffd')
	})

	it('refuses invalid constructor options and disallowed advance tokens with ARGUMENT', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const grammar = compileSchemaGrammar({ type: 'null' })
		expect(
			captureError(() => createSchemaMask({ grammar, tokenizer, vocabulary: 0 })),
		).toMatchObject({ code: 'ARGUMENT' })
		const mask = createSchemaMask({ grammar, tokenizer, vocabulary })
		expect(captureError(() => mask.advance(mask.clear(), 0x74))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('admits up to SCHEMA_SPACE_LIMIT whitespace bytes at each structural gap and masks the 17th', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { items: { type: 'array', items: { type: 'boolean' }, minItems: 1 } },
				required: ['items'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary,
		})
		const padded = `\n\n${' '.repeat(14)}{\n    "items":   [\n        true\n    ]\n}`
		const bytes = Array.from(UTF8_ENCODER.encode(padded))
		const stepped = { current: mask.clear() }
		for (let index = 0; index < bytes.length; index += 1) {
			stepped.current = mask.advance(stepped.current, bytes[index] ?? 0)
		}
		expect(mask.accepts(stepped.current)).toBe(true)

		const atLimit = { current: mask.clear() }
		for (let count = 0; count < SCHEMA_SPACE_LIMIT; count += 1) {
			atLimit.current = mask.advance(atLimit.current, 0x20)
		}
		const overLimitLogits = new Float32Array(vocabulary)
		mask.mask(atLimit.current, overLimitLogits)
		expect(overLimitLogits[0x20]).toBe(Number.NEGATIVE_INFINITY)
		expect(overLimitLogits[0x7b]).toBe(0)
	})

	it('forces deterministic JSON prefixes, common enum/key prefixes, array bounds, closing quotes, and EOS', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		const statusMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { status: { type: 'boolean' } },
				required: ['status'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary,
		})
		const statusForced = statusMask.force(statusMask.clear())
		expect(statusForced).toBeUndefined()
		const afterOpen = { current: statusMask.advance(statusMask.clear(), ids['open_status'] ?? 0) }
		expect(statusMask.force(afterOpen.current)).toBeUndefined()
		const afterValue = statusMask.advance(afterOpen.current, ids['true'] ?? 0)
		expect(statusMask.force(afterValue)).toStrictEqual([0x7d, endId])
		const afterClose = statusMask.advance(afterValue, 0x7d)
		expect(statusMask.force(afterClose)).toStrictEqual([endId])
		const done = statusMask.advance(afterClose, endId)
		expect(statusMask.force(done)).toBeUndefined()

		const verdictMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { verdict: { type: 'boolean' } },
				required: ['verdict'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary,
		})
		expect(tokenizer.decode([...(verdictMask.force(verdictMask.clear()) ?? [])])).toBe('{"verdict"')

		const enumPrefixMask = createSchemaMask({
			grammar: compileSchemaGrammar({ enum: ['prefix_a', 'prefix_b'] }),
			tokenizer,
			vocabulary,
		})
		expect(tokenizer.decode([...(enumPrefixMask.force(enumPrefixMask.clear()) ?? [])])).toBe(
			'"prefix_',
		)

		const overlapMask = createSchemaMask({
			grammar: compileSchemaGrammar({ enum: [1, 10] }),
			tokenizer,
			vocabulary,
		})
		expect(overlapMask.force(overlapMask.clear())).toStrictEqual([0x31])
		const afterOne = overlapMask.advance(overlapMask.clear(), 0x31)
		expect(overlapMask.force(afterOne)).toBeUndefined()

		const emptyArrayMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'array', items: { type: 'boolean' }, maxItems: 0 }),
			tokenizer,
			vocabulary,
		})
		expect(emptyArrayMask.force(emptyArrayMask.clear())).toStrictEqual([0x5b, 0x5d, endId])

		const fixedStringMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'string', minLength: 1, maxLength: 1 }),
			tokenizer,
			vocabulary,
		})
		const strOpen = fixedStringMask.advance(fixedStringMask.clear(), 0x22)
		expect(fixedStringMask.force(strOpen)).toBeUndefined()
		const strFull = fixedStringMask.advance(strOpen, 0x61)
		expect(fixedStringMask.force(strFull)).toStrictEqual([0x22, endId])

		const unionObjectMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				anyOf: [
					{
						type: 'object',
						properties: { kind: { const: 'a' } },
						required: ['kind'],
						additionalProperties: false,
					},
					{
						type: 'object',
						properties: { kind: { const: 'b' } },
						required: ['kind'],
						additionalProperties: false,
					},
				],
			}),
			tokenizer,
			vocabulary,
		})
		expect(unionObjectMask.force(unionObjectMask.clear())).toStrictEqual([0x7b])
	})

	it('caps forced runs at SCHEMA_FORCE_LIMIT bytes, falls back to single bytes, and invalidates cache on reindex', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const longValue = 'x'.repeat(SCHEMA_FORCE_LIMIT + 32)
		const longMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: longValue }),
			tokenizer,
			vocabulary,
		})
		const firstChunk = longMask.force(longMask.clear()) ?? []
		expect(firstChunk.length).toBeGreaterThan(0)
		expect(tokenizer.bytes(firstChunk[0] ?? 0).length).toBe(1)
		expect(firstChunk.length).toBe(SCHEMA_FORCE_LIMIT)
		const mid = { current: longMask.clear() }
		for (let index = 0; index < firstChunk.length; index += 1) {
			mid.current = longMask.advance(mid.current, firstChunk[index] ?? 0)
		}
		const secondChunk = longMask.force(mid.current) ?? []
		expect(tokenizer.decode([...firstChunk, ...secondChunk.slice(0, -1)])).toBe(`"${longValue}"`)
		expect(secondChunk.at(-1)).toBe(endId)

		const lateVocabMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'ok' }),
			tokenizer,
		})
		expect(lateVocabMask.force(lateVocabMask.clear())).toStrictEqual([
			0x22,
			0x6f,
			0x6b,
			0x22,
			endId,
		])
		lateVocabMask.mask(lateVocabMask.clear(), new Float32Array(vocabulary))
		expect(lateVocabMask.force(lateVocabMask.clear())).toStrictEqual([
			0x22,
			0x6f,
			0x6b,
			0x22,
			endId,
		])
		expect(captureError(() => lateVocabMask.force(JSON.parse('{}')))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('excludes non-end special tokens from mask, advance, and force while keeping ends at acceptance', () => {
		const base = buildByteTable()
		const tokens = [...base, '<|im_end|>', '</think>', '<tool_call>', '<|vision_start|>']
		const endId = base.length
		const thinkCloseId = base.length + 1
		const toolOpenId = base.length + 2
		const visionStartId = base.length + 3
		const types = tokens.map((_, index) =>
			index >= endId ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
		)
		const tokenizer = new Tokenizer({
			tokens,
			types,
			merges: [],
			patterns: [],
			end: endId,
			ends: [endId],
		})
		const stringMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'string' }),
			tokenizer,
			vocabulary: tokens.length,
		})
		const opened = stringMask.advance(stringMask.clear(), 0x22)
		const logits = new Float32Array(tokens.length)
		stringMask.mask(opened, logits)
		expect(logits[thinkCloseId]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[toolOpenId]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[visionStartId]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[endId]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0x3c]).toBe(0)
		for (const specialId of [thinkCloseId, toolOpenId, visionStartId]) {
			expect(captureError(() => stringMask.advance(opened, specialId))).toMatchObject({
				code: 'ARGUMENT',
			})
		}

		const closed = stringMask.advance(opened, 0x22)
		const doneLogits = new Float32Array(tokens.length)
		stringMask.mask(closed, doneLogits)
		expect(doneLogits[endId]).toBe(0)
		expect(doneLogits[thinkCloseId]).toBe(Number.NEGATIVE_INFINITY)

		const constMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: '</think>' }),
			tokenizer,
			vocabulary: tokens.length,
		})
		const forced = constMask.force(constMask.clear()) ?? []
		expect(forced.length).toBeGreaterThan(0)
		expect(forced).not.toContain(thinkCloseId)
		expect(forced.at(-1)).toBe(endId)
		expect(tokenizer.decode(forced.slice(0, -1))).toBe('"</think>"')
	})

	it('exposes packed bitsets matching mask(), lazily indexes vocabularies, owns returned copies, and refuses bad inputs', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const schema: SchemaDocument = {
			type: 'object',
			properties: { ok: { type: 'boolean' } },
			required: ['ok'],
			additionalProperties: false,
		}
		// Construct without pre-indexed vocabulary to verify lazy indexing on bitset().
		const mask = createSchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer })
		const opening = mask.clear()
		const bits0 = requireValue(mask.bitset(opening, vocabulary), 'opening bitset')
		expect(bits0).toBeInstanceOf(Uint32Array)
		expect(bits0.length).toBe(Math.ceil(vocabulary / 32))

		const expectedLogits = new Float32Array(vocabulary)
		mask.mask(opening, expectedLogits)
		for (let id = 0; id < vocabulary; id += 1) {
			const admitted = ((bits0[id >>> 5] ?? 0) & (1 << (id & 31))) !== 0
			expect(admitted).toBe(expectedLogits[id] === 0)
		}

		// Mutating caller's returned array must not corrupt cached mask state.
		bits0.fill(0)
		const bits1 = requireValue(mask.bitset(opening, vocabulary), 'fresh bitset')
		expect(((bits1[0x7b >>> 5] ?? 0) & (1 << (0x7b & 31))) !== 0).toBe(true)
		const checkLogits = new Float32Array(vocabulary)
		mask.mask(opening, checkLogits)
		expect(checkLogits[0x7b]).toBe(0)

		// Advance until root closes and verify endId bit is admitted.
		const state = Array.from(UTF8_ENCODER.encode('{"ok":true}')).reduce(
			(cur, byte) => mask.advance(cur, byte),
			opening,
		)
		const closingBits = requireValue(mask.bitset(state, vocabulary), 'closing bitset')
		expect(((closingBits[endId >>> 5] ?? 0) & (1 << (endId & 31))) !== 0).toBe(true)

		expect(mask.bitset(opening, 0)).toStrictEqual(new Uint32Array(0))
		expect(captureError(() => mask.bitset(opening, -1))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => mask.bitset(opening, 1.5))).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() => invokeUnchecked(mask, mask.bitset, [{ key: 'bad' }, vocabulary])),
		).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('SchemaMask key order', () => {
	it('forces the first declared key of an opened object and refuses a later key', () => {
		// Whole-key tokens make each key one draw, as a trained vocabulary does.
		const { tokenizer, vocabulary } = createBpeSchemaTokenizer(
			['total', 'number', 'vendor', 'items'].flatMap((name) =>
				Array.from(
					{ length: name.length - 1 },
					(_, index) => [name.slice(0, index + 1), name.charAt(index + 1)] as const,
				),
			),
		)
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar(INVOICE_SCHEMA),
			tokenizer,
			vocabulary,
		})
		expect(tokenizer.decode([...(mask.force(mask.clear()) ?? [])])).toMatch(/^\{"vendor":/u)
		const opened = Array.from(UTF8_ENCODER.encode('{"')).reduce(
			(state, byte) => mask.advance(state, byte),
			mask.clear(),
		)
		const logits = new Float32Array(vocabulary)
		mask.mask(opened, logits)
		const admitted = Array.from(logits.entries()).flatMap(([id, logit]) =>
			logit === 0 ? [tokenizer.decode([id])] : [],
		)
		expect(admitted).toStrictEqual(['v', 've', 'ven', 'vend', 'vendo', 'vendor'])
		expect(captureError(() => mask.advance(opened, 0x74))).toMatchObject({ code: 'ARGUMENT' })
	})

	it.each<
		readonly [
			label: string,
			schema: SchemaDocument,
			accepted: readonly string[],
			refused: readonly string[],
		]
	>([
		[
			'required keys of a closed object',
			INVOICE_SCHEMA,
			[
				'{"vendor":"a","number":"1","total":2,"items":[]}',
				'{"vendor":"a","number":"1","total":2,"items":[{"description":"b","amount":3}]}',
			],
			[
				'{"total":2,"vendor":"a","number":"1","items":[]}',
				'{"vendor":"a","total":2,"number":"1","items":[]}',
				'{"vendor":"a","number":"1","total":2}',
				'{"vendor":"a","number":"1","total":2,"items":[{"amount":3,"description":"b"}]}',
			],
		],
		[
			'optional keys of a closed object',
			{
				type: 'object',
				properties: {
					zeta: { type: 'boolean' },
					mid: { type: 'boolean' },
					alpha: { type: 'boolean' },
				},
				required: ['mid'],
				additionalProperties: false,
			},
			[
				'{"mid":true}',
				'{"zeta":true,"mid":true}',
				'{"mid":true,"alpha":true}',
				'{"zeta":true,"mid":true,"alpha":true}',
			],
			[
				'{}',
				'{"zeta":true}',
				'{"zeta":true,"alpha":true,"mid":true}',
				'{"alpha":true,"mid":true}',
				'{"mid":true,"zeta":true}',
				'{"mid":true,"mid":true}',
			],
		],
		[
			'declared and additional keys of an open object',
			{
				type: 'object',
				properties: {
					zeta: { type: 'boolean' },
					mid: { type: 'boolean' },
					alpha: { type: 'boolean' },
				},
				required: ['mid', 'extra'],
				additionalProperties: { type: 'integer' },
			},
			[
				'{"mid":true,"extra":1}',
				'{"zeta":true,"mid":true,"alpha":true,"extra":1}',
				'{"mid":true,"other":1,"extra":1}',
				'{"mid":true,"extra":1,"other":1}',
				'{"mid":true,"al\\u0070ha":true,"extra":1}',
			],
			[
				'{"mid":true}',
				'{"extra":1,"mid":true}',
				'{"other":1,"mid":true,"extra":1}',
				'{"alpha":true,"mid":true,"extra":1}',
				'{"mid":true,"zeta":true,"extra":1}',
				'{"mid":true,"mid":true,"extra":1}',
				'{"m\\u0069d":true,"extra":1}',
				'{"mid":true,"m\\u0069d":1,"extra":1}',
				'{"mid":true,"extra":1,"alpha":true}',
				'{"mid":true,"extra":1,"alpha":1}',
				'{"mid":true,"other":1,"alpha":true,"extra":1}',
			],
		],
		[
			'the branches of a union',
			{
				anyOf: [
					{
						type: 'object',
						properties: { zeta: { type: 'boolean' }, alpha: { type: 'boolean' } },
						required: ['zeta', 'alpha'],
						additionalProperties: false,
					},
					{
						type: 'object',
						properties: { mid: { type: 'boolean' }, beta: { type: 'boolean' } },
						required: ['mid', 'beta'],
						additionalProperties: false,
					},
				],
			},
			['{"zeta":true,"alpha":true}', '{"mid":true,"beta":true}'],
			['{"alpha":true,"zeta":true}', '{"beta":true,"mid":true}'],
		],
	])('accepts %s in the declared order alone', (_label, schema, accepted, refused) => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const mask = createSchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer, vocabulary })
		const admitted = [...accepted, ...refused].filter((text) => {
			const read = attempt(() =>
				Array.from(UTF8_ENCODER.encode(text)).reduce(
					(state, byte) => mask.advance(state, byte),
					mask.clear(),
				),
			)
			return read.success && mask.accepts(read.value)
		})
		expect(admitted).toStrictEqual(accepted)
	})

	it.each<
		readonly [
			label: string,
			keys: Readonly<Record<string, boolean>>,
			open: boolean,
			prefix: string,
			forced: string | undefined,
		]
	>([
		[
			'the prefix the next keys share',
			{ alpha: false, alto: true, zeta: false },
			false,
			'{',
			'"al',
		],
		['the next required key', { zeta: true, alpha: true }, false, '{', '"zeta":'],
		[
			'the required key after a comma',
			{ alpha: false, alto: true, zeta: false },
			false,
			'{"alpha":true,',
			'"alto":',
		],
		[
			'the comma and the required key after a value',
			{ alpha: true, alto: true, zeta: false },
			false,
			'{"alpha":true',
			',"alto":',
		],
		[
			'the closing brace after the last key',
			{ alpha: false, zeta: true },
			false,
			'{"zeta":true',
			'}',
		],
		['the required key of an open object', { zeta: true, alpha: true }, true, '{', '"zeta":'],
		[
			'the required key of an open object after a comma',
			{ zeta: true, alpha: true },
			true,
			'{"zeta":true,',
			'"alpha":',
		],
		[
			'only the quote after the last required key of an open object',
			{ zeta: true, alpha: false },
			true,
			'{"zeta":true,',
			'"',
		],
		[
			'nothing while an optional key or the closing brace can follow',
			{ zeta: true, alpha: false },
			false,
			'{"zeta":true',
			undefined,
		],
	])('forces %s', (_label, keys, open, prefix, forced) => {
		const { tokenizer, vocabulary, endId } = createBpeSchemaTokenizer([])
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: Object.fromEntries(
					Object.keys(keys).map((name) => [name, { type: 'boolean' }]),
				),
				required: Object.keys(keys).filter((name) => keys[name] === true),
				additionalProperties: open,
			}),
			tokenizer,
			vocabulary,
		})
		const state = Array.from(UTF8_ENCODER.encode(prefix)).reduce(
			(current, byte) => mask.advance(current, byte),
			mask.clear(),
		)
		const run = mask.force(state)
		const ids = run?.filter((id) => id !== endId)
		expect(ids === undefined ? undefined : tokenizer.decode(ids)).toBe(forced)
	})
})

describe('SchemaMask refused keys', () => {
	it.each<
		readonly [
			label: string,
			schema: SchemaDocument,
			around: readonly [before: string, after: string],
			open: boolean,
		]
	>([
		['an open object', GONE_SCHEMA, ['', ''], true],
		[
			'an object inside a property',
			{ properties: { outer: GONE_SCHEMA }, required: ['outer'], additionalProperties: false },
			['{"outer":', '}'],
			true,
		],
		['an object inside a union', { anyOf: [{ type: 'null' }, GONE_SCHEMA] }, ['', ''], true],
		[
			'an object with an additional schema',
			{ ...GONE_SCHEMA, additionalProperties: { type: 'integer' } },
			['', ''],
			true,
		],
		['a closed object', { ...GONE_SCHEMA, additionalProperties: false }, ['', ''], false],
	])(
		'refuses the key of a property no value satisfies in %s',
		(_label, schema, [before, after], open) => {
			const { tokenizer, vocabulary } = createBpeSchemaTokenizer([])
			const mask = createSchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary,
			})
			const admitted = [
				'{}',
				'{"other":1}',
				'{"gonex":1}',
				'{"gone":1}',
				'{"g\\u006fne":1}',
				'{"other":1,"gone":1}',
			].filter((text) => {
				const read = attempt(() =>
					Array.from(UTF8_ENCODER.encode(`${before}${text}${after}`)).reduce(
						(state, byte) => mask.advance(state, byte),
						mask.clear(),
					),
				)
				return read.success && mask.accepts(read.value)
			})
			expect(admitted).toStrictEqual(open ? ['{}', '{"other":1}', '{"gonex":1}'] : ['{}'])
		},
	)

	it('admits a longer key while it refuses the closing quote of a refused key', () => {
		const { tokenizer, vocabulary } = createBpeSchemaTokenizer([])
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar(GONE_SCHEMA),
			tokenizer,
			vocabulary,
		})
		const state = Array.from(UTF8_ENCODER.encode('{"gone')).reduce(
			(current, byte) => mask.advance(current, byte),
			mask.clear(),
		)
		const logits = new Float32Array(vocabulary)
		mask.mask(state, logits)
		expect(logits[0x22]).toBe(Number.NEGATIVE_INFINITY)
		expect(logits[0x78]).toBe(0)
	})
})

describe('SchemaMask matrix', () => {
	it('passes parseMatrix, scanMatrix, scanMatrixUnlisted, scanMatrixCases, scanMatrixIdle, scanMatrixSilent, and scanMatrixReason with zero findings', () => {
		const matrix = parseMatrix('schemaMask', SCHEMA_MASK_MATRIX_TEXT)
		expect(matrix.findings).toStrictEqual([])
		expect(scanMatrix(matrix)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'construct', SCHEMA_MASK_CONSTRUCTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'split', SCHEMA_MASK_SPLITS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'step', SCHEMA_MASK_STEPS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'compact', SCHEMA_MASK_COMPACTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'forced', SCHEMA_MASK_FORCEDS)).toStrictEqual([])

		const cases = filterMatrixDistinct(
			SCHEMA_MASK_CONSTRUCTS.flatMap((construct) =>
				SCHEMA_MASK_SPLITS.flatMap((split) =>
					SCHEMA_MASK_STEPS.flatMap((step) =>
						SCHEMA_MASK_COMPACTS.flatMap((compact) =>
							SCHEMA_MASK_FORCEDS.map((forced) =>
								observeSchemaMaskMatrixCase(construct, split, step, compact, forced),
							),
						),
					),
				),
			),
		)
		const subjects = cases.map((entry) => entry.subject)
		expect(scanMatrixCases(matrix, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(matrix, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixIdle(matrix, subjects, 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'outcome', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'validity', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'space', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'forcing', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'cacheSlot', 'today')).toStrictEqual([])
		const reasonEngine = createReason({ reasoners: [createLogicalReasoner()] })
		expect(buildMatrixDefinition(matrix, 'today').rules).toHaveLength(9)
		expect(scanMatrixReason(matrix, subjects, reasonEngine, 'today')).toStrictEqual([])
		expect(
			resolveMatrix(
				matrix,
				{
					construct: 'object',
					split: 'multibyte',
					step: 'closing',
					compact: true,
					forced: true,
				},
				'today',
			),
		).toStrictEqual({
			outcome: 'admitted',
			validity: 'valid',
			space: 'zero',
			forcing: 'enabled',
			cacheSlot: 'one',
		})
	})

	it('reports findings on planted conflicting matrix rows and unlisted constructs', () => {
		const conflictedText = `${SCHEMA_MASK_MATRIX_TEXT.trimEnd()}\n| schemaMask-99 | object | whole | opening | false | false | admitted | valid | bounded | disabled | zero | Planted conflict. | holds | |\n`
		const conflicted = parseMatrix('schemaMask', conflictedText)
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		const matrix = parseMatrix('schemaMask', SCHEMA_MASK_MATRIX_TEXT)
		expect(
			scanMatrixUnlisted(matrix, 'construct', [...SCHEMA_MASK_CONSTRUCTS, 'missing']).length,
		).toBeGreaterThan(0)
	})
})

describe('SchemaMask LCP and number cache key differential oracle', () => {
	it('matches brute-force advance() across unbounded/bounded numbers, e308 exponent guard, shared-prefix tokens, multibyte UTF-8, and >256 LRU eviction', () => {
		const extraPieces = [
			'12',
			'123',
			'12a',
			'.5',
			'.5,',
			'99',
			'10.',
			'e308,',
			'E+300',
			'e-5',
			'😀',
			'😀"',
			'{"u":',
			'"u":',
			'"i":',
			'"b":',
		]
		const base = buildByteTable()
		const extraStrings = extraPieces.map((piece) =>
			Array.from(UTF8_ENCODER.encode(piece), (byte) => base[byte] ?? '').join(''),
		)
		const tokens = [...base, ...extraStrings, '<|im_end|>']
		const eosId = tokens.length - 1
		const types = tokens.map((_, index) =>
			index === eosId ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
		)
		const tokenizer = new Tokenizer({
			tokens,
			types,
			merges: [],
			patterns: [],
			end: eosId,
			ends: [eosId],
		})
		const schema: JSONSchema = {
			type: 'object',
			properties: {
				u: { type: 'number' },
				i: { type: 'integer' },
				b: { type: 'number', minimum: 10, exclusiveMaximum: 100 },
				s: { type: 'string' },
			},
			required: ['u', 'i', 'b', 's'],
			additionalProperties: false,
		}
		const mask = new SchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer })
		const vocab = tokens.length

		const s0 = mask.clear()
		const sU = Array.from(UTF8_ENCODER.encode('{"u":')).reduce(
			(st, byte) => mask.advance(st, byte),
			s0,
		)
		const afterU = Array.from(UTF8_ENCODER.encode('123,"i":')).reduce(
			(st, byte) => mask.advance(st, byte),
			sU,
		)
		const afterB = Array.from(UTF8_ENCODER.encode('42,"b":')).reduce(
			(st, byte) => mask.advance(st, byte),
			afterU,
		)
		const afterS = Array.from(UTF8_ENCODER.encode('55,"s":"hi')).reduce(
			(st, byte) => mask.advance(st, byte),
			afterB,
		)
		// Exercise > 256 distinct states before verifying states across the LRU eviction boundary.
		for (let k = 100; k < 370; k += 1) {
			const st = Array.from(UTF8_ENCODER.encode(String(k).slice(0, 2))).reduce(
				(cur, byte) => mask.advance(cur, byte),
				afterB,
			)
			mask.bitset(st, vocab)
		}

		const probes = [
			[sU, ''],
			[sU, '-'],
			[sU, '0'],
			[sU, '-0'],
			[sU, '12'],
			[sU, '99'],
			[sU, '12.'],
			[sU, '12.3'],
			[sU, '1234567890123456789012'],
			[sU, '12345678901234567890123'],
			[sU, '123456789012345678901234'],
			[afterU, ''],
			[afterU, '-0'],
			[afterU, '1234567890123456789012'],
			[afterB, ''],
			[afterB, '9'],
			[afterB, '10.'],
			[afterS, ''],
			[afterS, '"'],
		] as const

		const mismatches = probes.flatMap(([baseState, suffix]) => {
			const targetState = Array.from(UTF8_ENCODER.encode(suffix)).reduce(
				(cur, byte) => mask.advance(cur, byte),
				baseState,
			)
			const packed = requireValue(mask.bitset(targetState, vocab), 'oracle bitset')
			const oracle = Array.from(
				{ length: vocab },
				(_, id) => attempt(() => mask.advance(targetState, id)).success,
			)
			const got = Array.from(
				{ length: vocab },
				(_, id) => (((packed[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1,
			)
			return JSON.stringify(got) === JSON.stringify(oracle) ? [] : [suffix]
		})
		expect(mismatches).toStrictEqual([])
	})
})

describe('SchemaMask vocabulary index WeakMap cache and multi-mask isolation', () => {
	it('reuses the cached vocabulary index across domains while keeping mask bitsets bit-identical and isolated', () => {
		const { tokenizer, vocabulary, ids } = createSchemaTestTokenizer()
		const byteReads = { count: 0 }
		const trackedTokenizer: TokenizerInterface = Object.assign(
			{
				span: tokenizer.span,
				...(tokenizer.template === undefined ? {} : { template: tokenizer.template }),
				...(tokenizer.begin === undefined ? {} : { begin: tokenizer.begin }),
				...(tokenizer.end === undefined ? {} : { end: tokenizer.end }),
				ends: tokenizer.ends,
				specials: tokenizer.specials,
			},
			{
				encode: (text: string, options?: { readonly special?: boolean }) =>
					tokenizer.encode(text, options),
				decode: (tokens: readonly number[]) => tokenizer.decode(tokens),
				bytes: (token: number) => {
					byteReads.count += 1
					return tokenizer.bytes(token)
				},
			},
		)
		const firstSchema: JSONSchema = {
			type: 'object',
			properties: {
				verdict: { enum: ['met', 'unmet'] },
				score: { type: 'number' },
			},
			required: ['verdict', 'score'],
			additionalProperties: false,
		}
		const secondSchema: JSONSchema = {
			type: 'array',
			items: { type: 'string', minLength: 1 },
			minItems: 1,
			maxItems: 2,
		}
		const first = createSchemaMask({
			grammar: compileSchemaGrammar(firstSchema),
			tokenizer: trackedTokenizer,
			vocabulary,
		})
		const afterFirst = byteReads.count
		expect(afterFirst).toBeGreaterThan(0)

		const second = createSchemaMask({
			grammar: compileSchemaGrammar(secondSchema),
			tokenizer: trackedTokenizer,
			vocabulary,
		})
		expect(byteReads.count).toBe(afterFirst)

		const firstStandalone = createSchemaMask({
			grammar: compileSchemaGrammar(firstSchema),
			tokenizer,
			vocabulary,
		})
		const secondStandalone = createSchemaMask({
			grammar: compileSchemaGrammar(secondSchema),
			tokenizer,
			vocabulary,
		})

		const firstBits = requireValue(first.bitset(first.clear(), vocabulary), 'first bitset')
		const firstRef = requireValue(
			firstStandalone.bitset(firstStandalone.clear(), vocabulary),
			'first ref bitset',
		)
		expect(Array.from(firstBits)).toStrictEqual(Array.from(firstRef))

		const secondBits = requireValue(second.bitset(second.clear(), vocabulary), 'second bitset')
		const secondRef = requireValue(
			secondStandalone.bitset(secondStandalone.clear(), vocabulary),
			'second ref bitset',
		)
		expect(Array.from(secondBits)).toStrictEqual(Array.from(secondRef))
		expect(byteReads.count).toBe(afterFirst)

		// Mutating a returned bitset never affects cached bitsets on either mask.
		firstBits.fill(0)
		expect(Array.from(requireValue(first.bitset(first.clear(), vocabulary)))).toStrictEqual(
			Array.from(firstRef),
		)
		expect(Array.from(requireValue(second.bitset(second.clear(), vocabulary)))).toStrictEqual(
			Array.from(secondRef),
		)

		const afterOpen = second.advance(second.clear(), 0x5b)
		const afterQuote = second.advance(afterOpen, ids['caf_lead'] ?? 0)
		const afterLeadRef = secondStandalone.advance(
			secondStandalone.advance(secondStandalone.clear(), 0x5b),
			ids['caf_lead'] ?? 0,
		)
		expect(Array.from(requireValue(second.bitset(afterQuote, vocabulary)))).toStrictEqual(
			Array.from(requireValue(secondStandalone.bitset(afterLeadRef, vocabulary))),
		)

		// A distinct vocabulary size on the same tokenizer builds and caches its own entry cleanly.
		const smaller = vocabulary - 2
		const smallBits = requireValue(second.bitset(second.clear(), smaller))
		const smallRef = requireValue(secondStandalone.bitset(secondStandalone.clear(), smaller))
		expect(Array.from(smallBits)).toStrictEqual(Array.from(smallRef))
		expect(byteReads.count).toBeGreaterThan(afterFirst)
	})

	it('trims BPE-splitting prefixes safely across JSON delimiters, interior merges, force limits, and unindexed vocabularies', () => {
		const fullBpe = createBpeSchemaTokenizer([
			['{', '"'],
			['"', ':'],
			['":', '"'],
			[':', ' '],
			[':', '-'],
			['"', '"'],
			['":', '""'],
			[',', '"'],
			[',', ' '],
			['"', '}'],
			['"}', ','],
			['}', '}'],
			['[', '"'],
			['[', ']'],
			['{', '}'],
			['1', '0'],
			['_', 'a'],
			['x', 'x'],
			['xx', 'xx'],
			['r', 'e'],
			['a', 's'],
			['re', 'as'],
			['o', 'n'],
			['reas', 'on'],
		])
		const fullTok = fullBpe.tokenizer
		const fullV = fullBpe.vocabulary

		const openDoc: SchemaDocument = {
			oneOf: [
				{
					type: 'object',
					properties: { abstain: { const: true }, reason: { type: 'string' } },
					required: ['abstain', 'reason'],
					additionalProperties: false,
				},
				{
					type: 'object',
					properties: {
						abstain: { const: false },
						amount: { type: 'number' },
					},
					required: ['abstain', 'amount'],
					additionalProperties: false,
				},
			],
		}
		const openMask = createSchemaMask({
			grammar: compileSchemaGrammar(openDoc),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		// Must refuse `{` when `{"` / `{}` are admitted at oneOf root.
		expect(openMask.force(openMask.clear())).toBeUndefined()

		const afterAbstainTrue = fullTok
			.encode('{"abstain":true', { special: false })
			.reduce((state, id) => openMask.advance(state, id), openMask.clear())
		// Trims `":"` (extended by `":"`) while STILL forcing `,"reason` without cascading.
		const reasonForced = openMask.force(afterAbstainTrue) ?? []
		expect(fullTok.decode([...reasonForced])).toBe(',"reason')

		// Without `":""` (V=4K style with only `":` and `":"`), Phase A catches interior `":` at `"`.
		const v4kLike = createBpeSchemaTokenizer([
			['{', '"'],
			['"', ':'],
			['":', '"'],
			[',', '"'],
			['"', '}'],
			['r', 'e'],
			['a', 's'],
			['re', 'as'],
			['o', 'n'],
			['reas', 'on'],
		])
		const v4kMask = createSchemaMask({
			grammar: compileSchemaGrammar(openDoc),
			tokenizer: v4kLike.tokenizer,
			vocabulary: v4kLike.vocabulary,
		})
		const v4kAfterTrue = v4kLike.tokenizer
			.encode('{"abstain":true', { special: false })
			.reduce((state, id) => v4kMask.advance(state, id), v4kMask.clear())
		expect(v4kLike.tokenizer.decode([...(v4kMask.force(v4kAfterTrue) ?? [])])).toBe(',"reason')

		// Colon / comma / quote / close-brace / open-bracket boundary splits.
		const afterReasonKey = v4kLike.tokenizer
			.encode('{"abstain":true,"reason"', { special: false })
			.reduce((state, id) => v4kMask.advance(state, id), v4kMask.clear())
		expect(v4kMask.force(afterReasonKey)).toStrictEqual([0x3a])
		const fullAfterReasonKey = fullTok
			.encode('{"abstain":true,"reason"', { special: false })
			.reduce((state, id) => openMask.advance(state, id), openMask.clear())
		expect(openMask.force(fullAfterReasonKey)).toBeUndefined()

		const intMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { count: { type: 'integer' } },
				required: ['count'],
				additionalProperties: false,
			}),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		// Before an integer, `":` merges `"` with `:` and can extend into `":-`, so force stops cleanly after `{"count`.
		expect(fullTok.decode([...(intMask.force(intMask.clear()) ?? [])])).toBe('{"count')

		const nestedMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { items: { type: 'array', items: { type: 'string' }, minItems: 1 } },
				required: ['items'],
				additionalProperties: false,
			}),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		// Must trim `[` before array elements when `["` is admitted (`fullTok` stops cleanly after `":`).
		expect(fullTok.decode([...(nestedMask.force(nestedMask.clear()) ?? [])])).toBe('{"items":')
		const afterArrColon = fullTok
			.encode('{"items":', { special: false })
			.reduce((state, id) => nestedMask.advance(state, id), nestedMask.clear())
		expect(nestedMask.force(afterArrColon)).toBeUndefined()

		// Optional-member close/comma splits (`}` extended by `}}`/`"},`, `,` extended by `,"`/`", `).
		const optObjMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { a: { type: 'integer' }, b: { type: 'integer' } },
				required: ['a'],
				additionalProperties: false,
			}),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		const afterA = fullTok
			.encode('{"a":1', { special: false })
			.reduce((state, id) => optObjMask.advance(state, id), optObjMask.clear())
		expect(optObjMask.force(afterA)).toBeUndefined()

		// Prefix-overlapping enums: `10` prevents forcing `1`, `_a` trims `_`.
		const numEnumMask = createSchemaMask({
			grammar: compileSchemaGrammar({ enum: [1, 10] }),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		expect(numEnumMask.force(numEnumMask.clear())).toBeUndefined()

		const strEnumMask = createSchemaMask({
			grammar: compileSchemaGrammar({ enum: ['prefix_a', 'prefix_b'] }),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		expect(fullTok.decode([...(strEnumMask.force(strEnumMask.clear()) ?? [])])).toBe('"prefix')

		// Bug D interior merge priority: `"foo"` (through `foo"` -> `"foo"`) ranks ahead of `{"`.
		const priorityBpe = createBpeSchemaTokenizer([
			['f', 'o'],
			['fo', 'o'],
			['foo', '"'],
			['"', 'foo"'],
			['{', '"'],
		])
		// Interior offset `p=1` crosses the branch boundary with `"foo"` even when `{"foo` splits cleanly.
		const atOpenKeyMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { food: { type: 'boolean' }, foo: { type: 'boolean' } },
				required: ['foo'],
				additionalProperties: false,
			}),
			tokenizer: priorityBpe.tokenizer,
			vocabulary: priorityBpe.vocabulary,
		})
		expect(atOpenKeyMask.force(atOpenKeyMask.clear())).toBeUndefined()

		// SCHEMA_FORCE_LIMIT never splits a mergeable `xx`/`xxxx` run across the 64-byte boundary.
		const longBpeMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'x'.repeat(SCHEMA_FORCE_LIMIT + 32) }),
			tokenizer: fullTok,
			vocabulary: fullV,
		})
		const longChunk = longBpeMask.force(longBpeMask.clear()) ?? []
		expect(longChunk.length).toBeGreaterThan(0)
		const midState = longChunk.reduce(
			(state, id) => longBpeMask.advance(state, id),
			longBpeMask.clear(),
		)
		const restChunk = longBpeMask.force(midState) ?? []
		expect(restChunk.at(-1)).toBe(fullBpe.endId)
		expect(fullTok.decode([...longChunk, ...restChunk.slice(0, -1)])).toBe(
			`"${'x'.repeat(SCHEMA_FORCE_LIMIT + 32)}"`,
		)

		// Mid-4-byte emoji at SCHEMA_FORCE_LIMIT prefers trimmed UTF-8 BPE prefix over single-byte fallback.
		const emojiStr = `${'a'.repeat(SCHEMA_FORCE_LIMIT - 2)}\u{1F680}end`
		const emojiBpe = createBpeSchemaTokenizer([
			['a', 'a'],
			['aa', 'aa'],
		])
		const emojiMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: emojiStr }),
			tokenizer: emojiBpe.tokenizer,
			vocabulary: emojiBpe.vocabulary,
		})
		const emojiFirst = emojiMask.force(emojiMask.clear()) ?? []
		expect(emojiFirst.length).toBeGreaterThan(0)
		expect(emojiBpe.tokenizer.bytes(emojiFirst[0] ?? 0).length).toBeLessThanOrEqual(4)
		expect(emojiFirst.some((id) => emojiBpe.tokenizer.bytes(id).length > 1)).toBe(true)

		// Unindexed vocabulary fails closed on non-terminal force(clear), then recovers after bitset/mask.
		const unindexed = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { flag: { type: 'boolean' } },
				required: ['flag'],
				additionalProperties: false,
			}),
			tokenizer: fullTok,
		})
		expect(unindexed.forced).toBe(true)
		expect(unindexed.force(unindexed.clear())).toBeUndefined()
		unindexed.bitset(unindexed.clear(), fullV)
		expect(fullTok.decode([...(unindexed.force(unindexed.clear()) ?? [])])).toBe('{"flag')

		// `forced: false` disables forcing even on terminal states while still validating state and option types.
		const disabled = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'ok' }),
			tokenizer: fullTok,
			vocabulary: fullV,
			forced: false,
		})
		expect(disabled.forced).toBe(false)
		expect(disabled.force(disabled.clear())).toBeUndefined()
		expect(captureError(() => disabled.force(JSON.parse('{}')))).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				invokeUnchecked(SchemaMask, (opts: never) => new SchemaMask(opts), [
					{ grammar: compileSchemaGrammar({ const: 'ok' }), tokenizer: fullTok, forced: 'no' },
				]),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses to split multi-byte UTF-8 continuation fallback tokens when SchemaMask forces across orphan continuation bytes', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'caf\u00e9' }),
			tokenizer,
			vocabulary,
		})
		// Advance mid-UTF-8 through `"caf` + leading 0xC3 byte, leaving `[0xA9, 0x22]` matching `e_cont_quote`.
		const afterLead = mask.advance(mask.clear(), ids['caf_lead'] ?? 0)
		const forced = mask.force(afterLead)
		expect(forced).toBeUndefined()
		const afterTail = mask.advance(afterLead, ids['e_cont_quote'] ?? 0)
		expect(mask.force(afterTail)).toStrictEqual([endId])
	})

	it('matches brute-force advance() bit-for-bit across primitive string, min/max bounds, openKey, and escape states', () => {
		const extraPieces = [
			'hello',
			'foo"',
			'bar",',
			'baz"}',
			'",',
			'"}',
			'"]',
			'", ',
			'":"',
			'\\"',
			'\\"end',
			'foo\\',
			'\\n',
			'\\u0041',
			'\\u004',
			'caf\u00e9',
			'caf',
			'🚀',
			'🚀"',
			'a\nb',
			'a\u0000b',
			'a\u007fb',
			'k":1',
			'extra":true',
			'{"a":',
			'"a":',
			'"b":',
		]
		const base = buildByteTable()
		const extraStrings = extraPieces.map((piece) =>
			Array.from(UTF8_ENCODER.encode(piece), (byte) => base[byte] ?? '').join(''),
		)
		const splitStrings = [
			Array.from([0x63, 0x61, 0x66, 0xc3], (byte) => base[byte] ?? '').join(''),
			Array.from([0xa9, 0x22], (byte) => base[byte] ?? '').join(''),
			Array.from([0xe2, 0x82], (byte) => base[byte] ?? '').join(''),
			Array.from([0xac, 0x22, 0x7d], (byte) => base[byte] ?? '').join(''),
		]
		const tokens = [...base, ...extraStrings, ...splitStrings, '<|im_end|>']
		const eosId = tokens.length - 1
		const types = tokens.map((_, index) =>
			index === eosId ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
		)
		const tokenizer = new Tokenizer({
			tokens,
			types,
			merges: [],
			patterns: [],
			end: eosId,
			ends: [eosId],
		})
		const vocab = tokens.length

		const rootStringMask = new SchemaMask({
			grammar: compileSchemaGrammar({ type: 'string' }),
			tokenizer,
			vocabulary: vocab,
		})
		const minStrMask = new SchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { s: { type: 'string', minLength: 2 } },
				required: ['s'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary: vocab,
		})
		const maxSmallMask = new SchemaMask({
			grammar: compileSchemaGrammar({ type: 'string', minLength: 1, maxLength: 2 }),
			tokenizer,
			vocabulary: vocab,
		})
		const maxLargeMask = new SchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { s: { type: 'string', minLength: 1, maxLength: 32 } },
				required: ['s'],
				additionalProperties: false,
			}),
			tokenizer,
			vocabulary: vocab,
		})
		const openObjMask = new SchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { k: { type: 'integer' } },
				additionalProperties: { type: 'boolean' },
			}),
			tokenizer,
			vocabulary: vocab,
		})
		const openAnyMask = new SchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				additionalProperties: true,
			}),
			tokenizer,
			vocabulary: vocab,
		})
		const unionMask = new SchemaMask({
			grammar: compileSchemaGrammar({
				anyOf: [{ type: 'string' }, { type: 'number' }, { type: 'boolean' }],
			}),
			tokenizer,
			vocabulary: vocab,
		})

		const cases: ReadonlyArray<readonly [string, SchemaMask, string]> = [
			['root-open', rootStringMask, '"'],
			['root-escape', rootStringMask, '"\\'],
			['root-hex', rootStringMask, '"\\u00'],
			['root-utf8', rootStringMask, '"caf'],
			['min2-0', minStrMask, '{"s":"'],
			['min2-1', minStrMask, '{"s":"a'],
			['min2-2', minStrMask, '{"s":"🚀'],
			['min2-3', minStrMask, '{"s":"ab'],
			['max2-open', maxSmallMask, '"'],
			['max2-1', maxSmallMask, '"a'],
			['max2-2', maxSmallMask, '"🚀'],
			['max32-open', maxLargeMask, '{"s":"'],
			['max32-mid', maxLargeMask, `{"s":"${'x'.repeat(28)}`],
			['openKey-obj', openObjMask, '{"'],
			['openKey-prefix', openObjMask, '{"k'],
			['openKey-afterColon', openObjMask, '{"k":'],
			['openKey-repeat', openObjMask, '{"k":1,"k'],
			['openAny-key', openAnyMask, '{"extra'],
			['union-root', unionMask, ''],
			['union-str', unionMask, '"'],
		]

		const mismatches = cases.flatMap(([label, mask, prefix]) => {
			const state = Array.from(UTF8_ENCODER.encode(prefix)).reduce(
				(cur, byte) => mask.advance(cur, byte),
				mask.clear(),
			)
			const packed = requireValue(mask.bitset(state, vocab), `${label} bitset`)
			const oracle = Array.from(
				{ length: vocab },
				(_, id) => attempt(() => mask.advance(state, id)).success,
			)
			const got = Array.from(
				{ length: vocab },
				(_, id) => (((packed[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1,
			)
			return JSON.stringify(got) === JSON.stringify(oracle) ? [] : [label]
		})
		expect(mismatches).toStrictEqual([])

		const splitLeadState = Array.from([0x22, 0xe2]).reduce(
			(cur, byte) => rootStringMask.advance(cur, byte),
			rootStringMask.clear(),
		)
		const splitPacked = requireValue(rootStringMask.bitset(splitLeadState, vocab), 'split bitset')
		const splitOracle = Array.from(
			{ length: vocab },
			(_, id) => attempt(() => rootStringMask.advance(splitLeadState, id)).success,
		)
		const splitGot = Array.from(
			{ length: vocab },
			(_, id) => (((splitPacked[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1,
		)
		expect(splitGot).toStrictEqual(splitOracle)
	})

	it('shares bitmask and forced-token WeakMap caches across instances without cross-grammar or forced-false pollution', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const byteReads = { count: 0 }
		const encodeReads = { count: 0 }
		const trackedTokenizer: TokenizerInterface = Object.assign(
			{
				span: tokenizer.span,
				...(tokenizer.template === undefined ? {} : { template: tokenizer.template }),
				...(tokenizer.begin === undefined ? {} : { begin: tokenizer.begin }),
				...(tokenizer.end === undefined ? {} : { end: tokenizer.end }),
				ends: tokenizer.ends,
				specials: tokenizer.specials,
			},
			{
				encode: (text: string, options?: { readonly special?: boolean }) => {
					encodeReads.count += 1
					return tokenizer.encode(text, options)
				},
				decode: (tokens: readonly number[]) => tokenizer.decode(tokens),
				bytes: (token: number) => {
					byteReads.count += 1
					return tokenizer.bytes(token)
				},
			},
		)
		const sharedGrammar = compileSchemaGrammar({
			type: 'object',
			properties: {
				verdict: { enum: ['met', 'unmet'] },
				note: { type: 'string' },
			},
			required: ['verdict', 'note'],
			additionalProperties: false,
		})
		const altGrammar = compileSchemaGrammar({
			type: 'array',
			items: { type: 'boolean' },
			minItems: 1,
		})

		const m1 = createSchemaMask({ grammar: sharedGrammar, tokenizer: trackedTokenizer, vocabulary })
		const bytesAfterInit = byteReads.count
		expect(bytesAfterInit).toBeGreaterThan(0)
		const encodeBeforeForce = encodeReads.count
		const forced1 = requireValue(m1.force(m1.clear()), 'm1 forced')
		const encodeAfterForce1 = encodeReads.count
		expect(encodeAfterForce1).toBeGreaterThan(encodeBeforeForce)

		const bits1 = requireValue(m1.bitset(m1.clear(), vocabulary), 'm1 clear bitset')
		const openNoteState = UTF8_ENCODER.encode('{"verdict":"met","note":"').reduce(
			(st, byte) => m1.advance(st, byte),
			m1.clear(),
		)
		const noteBits1 = requireValue(m1.bitset(openNoteState, vocabulary), 'm1 note bitset')

		const m2 = createSchemaMask({ grammar: sharedGrammar, tokenizer: trackedTokenizer, vocabulary })
		expect(byteReads.count).toBe(bytesAfterInit)
		const encodeBeforeM2Force = encodeReads.count
		expect(m2.force(m2.clear())).toStrictEqual(forced1)
		expect(encodeReads.count).toBe(encodeBeforeM2Force)
		const bits2 = requireValue(m2.bitset(m2.clear(), vocabulary), 'm2 clear bitset')
		expect(Array.from(bits2)).toStrictEqual(Array.from(bits1))
		expect(Array.from(requireValue(m2.bitset(openNoteState, vocabulary)))).toStrictEqual(
			Array.from(noteBits1),
		)

		// Mutating caller bitset copies never corrupts shared cached entries.
		bits1.fill(0)
		expect(Array.from(requireValue(m2.bitset(m2.clear(), vocabulary)))).toStrictEqual(
			Array.from(bits2),
		)

		// `forced: false` shares bitmasks without overwriting or disabling `forced: true` entries.
		const m3 = createSchemaMask({
			grammar: sharedGrammar,
			tokenizer: trackedTokenizer,
			vocabulary,
			forced: false,
		})
		expect(m3.force(m3.clear())).toBeUndefined()
		expect(m1.force(m1.clear())).toStrictEqual(forced1)
		expect(m2.force(m2.clear())).toStrictEqual(forced1)
		expect(Array.from(requireValue(m3.bitset(m3.clear(), vocabulary)))).toStrictEqual(
			Array.from(bits2),
		)

		// An unindexed instance fails closed at vocabulary=0 without evicting `vocabulary` cache entries.
		const m4 = createSchemaMask({ grammar: sharedGrammar, tokenizer: trackedTokenizer })
		expect(m4.force(m4.clear())).toBeUndefined()
		expect(m1.force(m1.clear())).toStrictEqual(forced1)
		expect(Array.from(requireValue(m4.bitset(m4.clear(), vocabulary)))).toStrictEqual(
			Array.from(bits2),
		)
		const encodeBeforeM4Force = encodeReads.count
		expect(m4.force(m4.clear())).toStrictEqual(forced1)
		expect(encodeReads.count).toBe(encodeBeforeM4Force)

		// Distinct grammars remain isolated while still sharing the cached tokenizer vocabulary index.
		const bytesBeforeAlt = byteReads.count
		const altMask = createSchemaMask({
			grammar: altGrammar,
			tokenizer: trackedTokenizer,
			vocabulary,
		})
		expect(byteReads.count).toBe(bytesBeforeAlt)
		expect(altMask.force(altMask.clear())).toStrictEqual([0x5b])
		expect(Array.from(requireValue(altMask.bitset(altMask.clear(), vocabulary)))).not.toStrictEqual(
			Array.from(bits2),
		)

		// Shared fatal UTF-8 decoder handles forced multi-byte split and single-byte fallback cleanly across repeated calls.
		const multiMask = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'éa' }),
			tokenizer: trackedTokenizer,
			vocabulary,
		})
		const afterQuote = multiMask.advance(multiMask.clear(), '"'.charCodeAt(0))
		const afterPartialUtf8 = multiMask.advance(afterQuote, 0xc3)
		const forcedAfterPartial = requireValue(multiMask.force(afterPartialUtf8))
		expect(trackedTokenizer.decode(forcedAfterPartial.slice(0, -1))).toBe('\ufffda"')
		expect(multiMask.force(multiMask.clear())).toStrictEqual([0x22, 0xc3, 0xa9, 0x61, 0x22, endId])
	})

	it.each([
		['closes a string outright', `${' '.repeat(18)}a"`, `${' '.repeat(19)}"`, 0],
		[
			'closes a string before a suffix',
			`"${' '.repeat(16)},${' '.repeat(2)}`,
			`${' '.repeat(19)}"`,
			0,
		],
		[
			'closes a required character before a suffix',
			`b"${' '.repeat(16)},${' '.repeat(2)}`,
			`a"${' '.repeat(16)},${' '.repeat(2)}`,
			1,
		],
	])(
		'admits every one of many same-byte tokens whose piece %s',
		(_label, text, first, minLength) => {
			const alphabet = buildByteTable()
			const segments = text.split(' ')
			// A space byte has a raw spelling and a byte-level spelling, so each token string is distinct.
			const spellings = Array.from({ length: 2 ** 18 }, (_, spelling) =>
				segments.reduce(
					(built, segment, position) =>
						`${built}${((spelling >> (position - 1)) & 1) === 1 ? alphabet[0x20] : ' '}${segment}`,
				),
			)
			const tokens = [...alphabet, first]
			for (const spelling of spellings) tokens.push(spelling)
			const tokenizer = new Tokenizer({
				tokens,
				types: tokens.map(() => TOKEN_TYPES.normal),
				merges: [],
				patterns: [],
			})
			const mask = new SchemaMask({
				grammar: compileSchemaGrammar({ type: 'array', items: { type: 'string', minLength } }),
				tokenizer,
				vocabulary: tokens.length,
			})
			const open = mask.advance(mask.advance(mask.clear(), 0x5b), 0x22)
			const words = requireValue(mask.bitset(open, tokens.length), 'the string bitset')
			const missing = tokens.findIndex(
				(_, id) => id > alphabet.length && ((words[id >>> 5] ?? 0) & (1 << (id & 31))) === 0,
			)
			expect(missing).toBe(-1)
		},
		30_000,
	)

	it('steps an array element whose union has many branches', () => {
		const branches = Array.from({ length: 600_000 }, () => 2)
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const mask = new SchemaMask({
			grammar: {
				root: 0,
				nodes: [
					{ form: 'array', element: 1, min: 0 },
					{ form: 'union', branches },
					{ form: 'null' },
				],
			},
			tokenizer,
			vocabulary,
			forced: false,
		})
		const state = Array.from(UTF8_ENCODER.encode('[null]')).reduce(
			(current, byte) => mask.advance(current, byte),
			mask.clear(),
		)
		expect(mask.accepts(state)).toBe(true)
	})

	it('refuses duplicate keys in open-map objects including escaped spellings', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const schemas: readonly SchemaDocument[] = [
			{ type: 'object', additionalProperties: { type: 'string' } },
			{
				type: 'object',
				properties: { known: { type: 'string' } },
				additionalProperties: { type: 'string' },
			},
		]
		for (const schema of schemas) {
			const mask = createSchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary,
				forced: false,
			})
			for (const [accepted, rejected] of [
				['{"a":"1","b":"2"}', '{"a":"1","a":"2"}'],
				['{"\\u0061":"1","b":"2"}', '{"\\u0061":"1","a":"2"}'],
			] as const) {
				const okState = Array.from(UTF8_ENCODER.encode(accepted)).reduce(
					(current, byte) => mask.advance(current, byte),
					mask.clear(),
				)
				expect(mask.accepts(okState)).toBe(true)
				const badBytes = Array.from(UTF8_ENCODER.encode(rejected))
				const badResult = badBytes.reduce<{
					state: ReturnType<SchemaMask['clear']>
					died: boolean
				}>(
					(acc, byte) => {
						if (acc.died) return acc
						const probe = attempt(() => mask.advance(acc.state, byte))
						return probe.success
							? { state: probe.value, died: false }
							: { state: acc.state, died: true }
					},
					{ state: mask.clear(), died: false },
				)
				expect(badResult.died || !mask.accepts(badResult.state)).toBe(true)
			}
		}
	})

	it('enforces prefixItems tuple slots alongside trailing items and items: false', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const stepMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				items: { type: 'string' },
				prefixItems: [
					{ type: 'string' },
					{ enum: ['round', 'ceil', 'floor', 'abs'] },
					{ type: 'string' },
				],
				minItems: 3,
				maxItems: 3,
			}),
			tokenizer,
			vocabulary,
			forced: false,
		})
		const validTuple = Array.from(UTF8_ENCODER.encode('["s1","round","x"]')).reduce(
			(current, byte) => stepMask.advance(current, byte),
			stepMask.clear(),
		)
		expect(stepMask.accepts(validTuple)).toBe(true)
		for (const bad of ['["s1","bad","x"]', '["s1","round"]', '["s1","round","x","extra"]']) {
			const res = Array.from(UTF8_ENCODER.encode(bad)).reduce<{
				state: ReturnType<SchemaMask['clear']>
				died: boolean
			}>(
				(acc, byte) => {
					if (acc.died) return acc
					const probe = attempt(() => stepMask.advance(acc.state, byte))
					return probe.success
						? { state: probe.value, died: false }
						: { state: acc.state, died: true }
				},
				{ state: stepMask.clear(), died: false },
			)
			expect(res.died || !stepMask.accepts(res.state)).toBe(true)
		}
		const tailMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				prefixItems: [{ type: 'string' }],
				items: { type: 'integer' },
				minItems: 1,
			}),
			tokenizer,
			vocabulary,
			forced: false,
		})
		const validTail = Array.from(UTF8_ENCODER.encode('["k",1,2]')).reduce(
			(current, byte) => tailMask.advance(current, byte),
			tailMask.clear(),
		)
		expect(tailMask.accepts(validTail)).toBe(true)
		const badTail = Array.from(UTF8_ENCODER.encode('["k","nope"]')).reduce<{
			state: ReturnType<SchemaMask['clear']>
			died: boolean
		}>(
			(acc, byte) => {
				if (acc.died) return acc
				const probe = attempt(() => tailMask.advance(acc.state, byte))
				return probe.success
					? { state: probe.value, died: false }
					: { state: acc.state, died: true }
			},
			{ state: tailMask.clear(), died: false },
		)
		expect(badTail.died || !tailMask.accepts(badTail.state)).toBe(true)
		const closedMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				prefixItems: [{ type: 'boolean' }],
				items: false,
			}),
			tokenizer,
			vocabulary,
			forced: false,
		})
		expect(
			closedMask.accepts(
				Array.from(UTF8_ENCODER.encode('[]')).reduce(
					(current, byte) => closedMask.advance(current, byte),
					closedMask.clear(),
				),
			),
		).toBe(true)
		const overflow = Array.from(UTF8_ENCODER.encode('[true,true]')).reduce<{
			state: ReturnType<SchemaMask['clear']>
			died: boolean
		}>(
			(acc, byte) => {
				if (acc.died) return acc
				const probe = attempt(() => closedMask.advance(acc.state, byte))
				return probe.success
					? { state: probe.value, died: false }
					: { state: acc.state, died: true }
			},
			{ state: closedMask.clear(), died: false },
		)
		expect(overflow.died || !closedMask.accepts(overflow.state)).toBe(true)
		const forcedMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				prefixItems: [{ const: 'op' }, { type: 'integer' }],
				items: { type: 'string' },
				minItems: 2,
				maxItems: 2,
			}),
			tokenizer,
			vocabulary,
			forced: true,
		})
		const openingForced = forcedMask.force(forcedMask.clear()) ?? []
		expect(
			Array.from(openingForced, (id) => new TextDecoder().decode(tokenizer.bytes(id))).join(''),
		).toBe('["op"')
		const afterOp = openingForced.reduce(
			(state, id) => forcedMask.advance(state, id),
			forcedMask.clear(),
		)
		// `createSchemaTestTokenizer` includes multi-byte `", "`, so `,` is not forced over it.
		expect(forcedMask.force(afterOp)).toBeUndefined()
		const afterSecond = Array.from(UTF8_ENCODER.encode(',1')).reduce(
			(state, byte) => forcedMask.advance(state, byte),
			afterOp,
		)
		// Integer `1` can still extend to multi-digit numbers, so `]` is not forced yet.
		expect(forcedMask.force(afterSecond)).toBeUndefined()
		const boolTupleMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				prefixItems: [{ const: 'op' }, { const: true }],
				items: { type: 'string' },
				minItems: 2,
				maxItems: 2,
			}),
			tokenizer,
			vocabulary,
			forced: true,
		})
		const boolForced = boolTupleMask.force(boolTupleMask.clear()) ?? []
		expect(
			Array.from(boolForced.slice(0, -1), (id) =>
				new TextDecoder().decode(tokenizer.bytes(id)),
			).join(''),
		).toBe('["op",true]')
		expect(
			boolForced.reduce((state, id) => boolTupleMask.advance(state, id), boolTupleMask.clear()).key,
		).toBe('done')
	})

	it('masks comma and admits only closing bracket once an array reaches maxItems', () => {
		const alphabet = buildByteTable()
		const endId = alphabet.length
		const tokens = [...alphabet, '<|end|>']
		const tokenizer = new Tokenizer({
			tokens,
			types: tokens.map((_, id) => (id < endId ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
			merges: [],
			patterns: [],
			end: endId,
			ends: [endId],
		})
		const schemas: readonly SchemaDocument[] = [
			{
				type: 'array',
				items: { enum: ['a', 'b'] },
				maxItems: 2,
			},
			{
				type: 'array',
				prefixItems: [{ const: 'a' }, { const: 'b' }],
				items: false,
				maxItems: 2,
			},
		]
		for (const schema of schemas) {
			const mask = createSchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary: tokens.length,
			})
			const afterTwo = Array.from(UTF8_ENCODER.encode('["a","b"')).reduce(
				(state, byte) => mask.advance(state, byte),
				mask.clear(),
			)
			const logits = new Float32Array(tokens.length)
			mask.mask(afterTwo, logits)
			expect(logits[0x2c]).toBe(Number.NEGATIVE_INFINITY)
			expect(logits[0x5d]).toBe(0)
			const admittedVisible = Array.from(logits.keys()).filter(
				(id) => logits[id] === 0 && id !== 0x09 && id !== 0x0a && id !== 0x0d && id !== 0x20,
			)
			expect(admittedVisible).toStrictEqual([0x5d])
		}
	})

	it.each([
		[0, 0],
		[0, 1],
		[0, 2],
		[0, 3],
		[0, 5],
		[0, 32],
		[1, 1],
		[1, 2],
		[1, 3],
		[2, 2],
		[2, 3],
		[2, 5],
		[3, 3],
		[3, 5],
	])(
		'matches byte-by-byte advance for bounded string minLength=%i maxLength=%i and closing suffixes',
		(minLength, maxLength) => {
			const alphabet = buildByteTable()
			const extras = [
				'ab',
				'abc',
				'abcd',
				'abcdef',
				'abcdefgh',
				'\\"',
				'\\\\',
				'\\n',
				'\\t',
				'\\u0041',
				'a\\n',
				'\\u0041b',
				'\\u0041\\n',
				'\\u',
				'\\u1',
				'\\u12',
				'\\u123',
				'a\\',
				'ab\\u12',
				'\\x',
				'\\u12zz',
				'é',
				'aé',
				'éa',
				'éé',
				'€',
				'a€',
				'€a',
				'😀',
				'a😀',
				'😀a',
				'😀😀',
				'a"',
				'ab"',
				'é"',
				'€"',
				'😀"',
				'a😀"',
				'\\\\"',
				'\\""',
				'\\n"',
				'\\u0041"',
				'a\\"',
				'",',
				'"}',
				'"]',
				'a",',
				'ab"}',
				'abc"]',
				'😀",',
				'a😀"}',
				'\\n",',
				'\\u0041"}',
				'""',
				'"x',
			].map((text) =>
				Array.from(UTF8_ENCODER.encode(text), (byte) => alphabet[byte] ?? '').join(''),
			)
			const partialUtf8 = [
				`${alphabet[0xe2] ?? ''}${alphabet[0x82] ?? ''}`,
				`${alphabet[0xf0] ?? ''}${alphabet[0x9f] ?? ''}`,
				`${alphabet[0xf0] ?? ''}${alphabet[0x9f] ?? ''}${alphabet[0x98] ?? ''}`,
				`${alphabet[0x61] ?? ''}${alphabet[0xf0] ?? ''}`,
				`${alphabet[0x61] ?? ''}${alphabet[0xc3] ?? ''}`,
			]
			const endId = alphabet.length + extras.length + partialUtf8.length
			const tokens = [...alphabet, ...extras, ...partialUtf8, '<|end|>']
			const tokenizer = new Tokenizer({
				tokens,
				types: tokens.map((_, id) => (id < endId ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
				merges: [],
				patterns: [],
				end: endId,
				ends: [endId],
			})
			const prefixes: ReadonlyArray<readonly number[]> = [
				[],
				[0x61],
				[0x61, 0x62],
				[0x61, 0x62, 0x63],
				Array.from(UTF8_ENCODER.encode('😀')),
				Array.from(UTF8_ENCODER.encode('é')),
				[0x5c],
				Array.from(UTF8_ENCODER.encode('\\u12')),
				Array.from(UTF8_ENCODER.encode('\\u0041')),
				[0xc3],
				[0xf0],
				[0xf0, 0x9f],
			]
			const vocabulary = tokens.length
			const allIds = Array.from({ length: vocabulary }, (_, id) => id)
			const logits = new Float32Array(vocabulary)
			const bounded: SchemaDocument = { type: 'string', minLength, maxLength }
			const schemas: readonly SchemaDocument[] = [
				bounded,
				{
					type: 'object',
					required: ['a'],
					additionalProperties: false,
					properties: { a: bounded, b: { type: 'string' } },
				},
				{
					type: 'array',
					items: bounded,
					minItems: 1,
					maxItems: 2,
				},
			]
			for (const schema of schemas) {
				const mask = createSchemaMask({
					grammar: compileSchemaGrammar(schema),
					tokenizer,
					vocabulary,
				})
				const openPrefix =
					schema.type === 'object' ? '{"a":"' : schema.type === 'array' ? '["' : '"'
				const baseState = Array.from(UTF8_ENCODER.encode(openPrefix)).reduce(
					(current, byte) => mask.advance(current, byte),
					mask.clear(),
				)
				const reachableStates = prefixes
					.map((suffix) =>
						suffix.reduce<ReturnType<SchemaMask['clear']> | undefined>((current, byte) => {
							const next =
								current === undefined ? undefined : attempt(() => mask.advance(current, byte))
							return next !== undefined && next.success ? next.value : undefined
						}, baseState),
					)
					.filter((entry): entry is ReturnType<SchemaMask['clear']> => entry !== undefined)
				for (const state of reachableStates) {
					const bitset = requireValue(mask.bitset(state, vocabulary))
					logits.fill(0)
					mask.mask(state, logits)
					const expectedIds = allIds.filter((id) => attempt(() => mask.advance(state, id)).success)
					const bitsetIds = allIds.filter(
						(id) => ((bitset[id >>> 5] ?? 0) & (1 << (id & 31))) !== 0,
					)
					const logitIds = allIds.filter((id) => logits[id] !== Number.NEGATIVE_INFINITY)
					expect(bitsetIds).toStrictEqual(expectedIds)
					expect(logitIds).toStrictEqual(expectedIds)
				}
			}
		},
	)

	it('isolates compact and non-compact masks over one grammar/tokenizer/vocabulary cache slot', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const grammar = compileSchemaGrammar({
			type: 'object',
			properties: { ok: { const: true } },
			required: ['ok'],
			additionalProperties: false,
		})
		const relaxed = createSchemaMask({ grammar, tokenizer, vocabulary, compact: false })
		const compact = createSchemaMask({ grammar, tokenizer, vocabulary, compact: true })
		expect(relaxed.compact).toBe(false)
		expect(compact.compact).toBe(true)
		const openRelaxed = relaxed.advance(relaxed.clear(), 0x7b)
		const openCompact = compact.advance(compact.clear(), 0x7b)
		const logitsRelaxed = new Float32Array(vocabulary)
		const logitsCompact = new Float32Array(vocabulary)
		relaxed.mask(openRelaxed, logitsRelaxed)
		compact.mask(openCompact, logitsCompact)
		expect(logitsRelaxed[0x20]).toBe(0)
		expect(logitsRelaxed[0x09]).toBe(0)
		expect(logitsCompact[0x20]).toBe(Number.NEGATIVE_INFINITY)
		expect(logitsCompact[0x09]).toBe(Number.NEGATIVE_INFINITY)
		expect(logitsCompact[0x0a]).toBe(Number.NEGATIVE_INFINITY)
		expect(logitsCompact[0x22]).toBe(0)
		// Querying relaxed again must stay uncorrupted by compact's cache slot.
		const logitsRelaxedAgain = new Float32Array(vocabulary)
		relaxed.mask(openRelaxed, logitsRelaxedAgain)
		expect(logitsRelaxedAgain[0x20]).toBe(0)
		expect(captureError(() => compact.advance(openCompact, 0x20))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(relaxed.advance(openRelaxed, 0x20).accepted).toBe(false)
	})

	it('enforces maxProperties and propertyNames.maxLength with bitset, mask, advance, and force parity', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const schema: SchemaDocument = {
			type: 'object',
			properties: { a: { type: 'string' } },
			additionalProperties: { type: 'string' },
			maxProperties: 2,
			propertyNames: { maxLength: 3 },
		}
		const mask = createSchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer, vocabulary })
		// One declared key + one undeclared key hits maxProperties=2, forcing closing `}` instead of `,`.
		const atMax = Array.from(UTF8_ENCODER.encode('{"a":"x","bb":"y"')).reduce(
			(cur, byte) => mask.advance(cur, byte),
			mask.clear(),
		)
		expect(mask.force(atMax)).toStrictEqual([0x7d, endId])
		const atMaxLogits = new Float32Array(vocabulary)
		mask.mask(atMax, atMaxLogits)
		expect(atMaxLogits[0x2c]).toBe(Number.NEGATIVE_INFINITY)
		expect(atMaxLogits[0x7d]).toBe(0)
		// Optional declared key skipped before undeclared key must NOT inflate count!
		const oneUndeclared = Array.from(UTF8_ENCODER.encode('{"bb":"y"')).reduce(
			(cur, byte) => mask.advance(cur, byte),
			mask.clear(),
		)
		const oneLogits = new Float32Array(vocabulary)
		mask.mask(oneUndeclared, oneLogits)
		expect(oneLogits[0x2c]).toBe(0)
		// A 3-char openKey hits propertyNames.maxLength=3: only `"` closes it, no 4th char allowed.
		const fullKey = Array.from(UTF8_ENCODER.encode('{"abc')).reduce(
			(cur, byte) => mask.advance(cur, byte),
			mask.clear(),
		)
		const keyLogits = new Float32Array(vocabulary)
		mask.mask(fullKey, keyLogits)
		expect(keyLogits[0x22]).toBe(0)
		expect(keyLogits[0x64]).toBe(Number.NEGATIVE_INFINITY)
		const keyBits = requireValue(mask.bitset(fullKey, vocabulary))
		expect(((keyBits[0x22 >>> 5] ?? 0) & (1 << (0x22 & 31))) !== 0).toBe(true)
		expect(((keyBits[0x64 >>> 5] ?? 0) & (1 << (0x64 & 31))) !== 0).toBe(false)
		expect(captureError(() => mask.advance(fullKey, 0x64))).toMatchObject({ code: 'ARGUMENT' })
	})

	it('rejects typeless maxProperties/propertyNames, prevents optional-before-required deadlock, handles names.max=0, counts code points, and blocks duplicate-key dead ends', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		// 5a: typeless schemas with maxProperties or propertyNames are validated and inferred as objects.
		expect(captureError(() => compileSchemaGrammar({ maxProperties: -1 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			captureError(() => compileSchemaGrammar({ propertyNames: { pattern: '^[a-z]+$' } })),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() => compileSchemaGrammar({ type: 'string', maxProperties: Number.NaN })),
		).toMatchObject({ code: 'ARGUMENT' })
		const maxPropsGrammar = compileSchemaGrammar({ maxProperties: 2 })
		expect(maxPropsGrammar.nodes[maxPropsGrammar.root]?.form).toBe('object')
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'object',
					properties: { ab: { type: 'string' } },
					required: ['ab'],
					propertyNames: { maxLength: 1 },
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		// 5b: required key budget reservation prevents optional-before-required deadlock.
		const reserved = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				properties: { a: { type: 'string' }, b: { type: 'string' } },
				required: ['b'],
				additionalProperties: false,
				maxProperties: 1,
			}),
			tokenizer,
			vocabulary,
		})
		const openReserved = reserved.advance(reserved.clear(), 0x7b)
		const openReservedLogits = new Float32Array(vocabulary)
		reserved.mask(openReserved, openReservedLogits)
		expect(openReservedLogits[0x22]).toBe(0)
		expect(
			captureError(() =>
				Array.from(UTF8_ENCODER.encode('{"a":"x"')).reduce(
					(s, b) => reserved.advance(s, b),
					reserved.clear(),
				),
			),
		).toMatchObject({
			code: 'ARGUMENT',
		})
		const okReserved = Array.from(UTF8_ENCODER.encode('{"b":"x"}')).reduce(
			(s, b) => reserved.advance(s, b),
			reserved.clear(),
		)
		expect(reserved.accepts(okReserved)).toBe(true)
		expect(
			captureError(() =>
				compileSchemaGrammar({
					type: 'object',
					required: ['b'],
					additionalProperties: { type: 'string' },
					maxProperties: 1,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		// 5c: propertyNames.maxLength: 0 blocks comma after the sole empty key "".
		const zeroKey = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				additionalProperties: { type: 'string' },
				propertyNames: { maxLength: 0 },
			}),
			tokenizer,
			vocabulary,
		})
		const afterEmpty = Array.from(UTF8_ENCODER.encode('{"":"x"')).reduce(
			(s, b) => zeroKey.advance(s, b),
			zeroKey.clear(),
		)
		const zeroKeyLogits = new Float32Array(vocabulary)
		zeroKey.mask(afterEmpty, zeroKeyLogits)
		expect(zeroKeyLogits[0x2c]).toBe(Number.NEGATIVE_INFINITY)
		expect(zeroKeyLogits[0x7d]).toBe(0)

		// INF-01: astral code points count as 1 in both propertyNames.maxLength and string maxLength.
		const astralKey = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				additionalProperties: { type: 'string', maxLength: 1 },
				propertyNames: { maxLength: 1 },
			}),
			tokenizer,
			vocabulary,
		})
		const astralState = Array.from(UTF8_ENCODER.encode('{"😀":"😀"}')).reduce(
			(s, b) => astralKey.advance(s, b),
			astralKey.clear(),
		)
		expect(astralKey.accepts(astralState)).toBe(true)

		// Duplicate-key dead end at propertyNames.maxLength: after {"ab":"x","ab, quote must be blocked.
		const dupMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'object',
				additionalProperties: { type: 'string' },
				propertyNames: { maxLength: 2 },
			}),
			tokenizer,
			vocabulary,
		})
		const dupState = Array.from(UTF8_ENCODER.encode('{"ab":"x","a')).reduce(
			(s, b) => dupMask.advance(s, b),
			dupMask.clear(),
		)
		const dupLogits = new Float32Array(vocabulary)
		dupMask.mask(dupState, dupLogits)
		expect(dupLogits[0x62]).toBe(Number.NEGATIVE_INFINITY)
	})

	it('enforces decoded-value uniqueness and blocks dead-end duplicates at maxLength on uniqueItems string arrays', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const mask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				items: { type: 'string', maxLength: 4 },
				maxItems: 3,
				uniqueItems: true,
			}),
			tokenizer,
			vocabulary,
			compact: true,
		})
		const distinctState = Array.from(UTF8_ENCODER.encode('["3100","3101"]')).reduce(
			(s, b) => mask.advance(s, b),
			mask.clear(),
		)
		expect(mask.accepts(distinctState)).toBe(true)

		// Direct duplicate refused before closing quote.
		expect(
			captureError(() =>
				Array.from(UTF8_ENCODER.encode('["3100","3100"]')).reduce(
					(s, b) => mask.advance(s, b),
					mask.clear(),
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		// Decoded-value equality: Unicode escape duplicate "\u0061b" collides with "ab".
		expect(
			captureError(() =>
				Array.from(UTF8_ENCODER.encode('["ab","\\u0061b"]')).reduce(
					(s, b) => mask.advance(s, b),
					mask.clear(),
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		// Dead-state negative control: after ["abcd","abc, 'd' is masked while 'e' and '"' remain open.
		const prefixState = Array.from(UTF8_ENCODER.encode('["abcd","abc')).reduce(
			(s, b) => mask.advance(s, b),
			mask.clear(),
		)
		const prefixLogits = new Float32Array(vocabulary)
		mask.mask(prefixState, prefixLogits)
		expect(prefixLogits[0x64]).toBe(Number.NEGATIVE_INFINITY)
		expect(prefixLogits[0x65]).toBe(0)
		expect(prefixLogits[0x22]).toBe(0)

		// maxLength: 0 admits [""] and blocks comma after the sole empty string.
		const zeroMask = createSchemaMask({
			grammar: compileSchemaGrammar({
				type: 'array',
				items: { type: 'string', maxLength: 0 },
				maxItems: 2,
				uniqueItems: true,
			}),
			tokenizer,
			vocabulary,
			compact: true,
		})
		const afterEmpty = Array.from(UTF8_ENCODER.encode('[""')).reduce(
			(s, b) => zeroMask.advance(s, b),
			zeroMask.clear(),
		)
		const zeroLogits = new Float32Array(vocabulary)
		zeroMask.mask(afterEmpty, zeroLogits)
		expect(zeroLogits[0x2c]).toBe(Number.NEGATIVE_INFINITY)
		expect(zeroLogits[0x5d]).toBe(0)
	})
})
