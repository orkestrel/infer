import type { JSONSchema } from '@orkestrel/contract'
import type { SchemaDocument } from '@src/core'
import { admitValue, createContract, parseJSON, schemaToShape } from '@orkestrel/contract'
import {
	captureError,
	filterMatrixDistinct,
	parseMatrix,
	requireValue,
	resolveMatrix,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import {
	compileSchemaGrammar,
	createSchemaMask,
	isLearnError,
	SchemaMask,
	UTF8_ENCODER,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	createSchemaTestTokenizer,
	observeSchemaMaskMatrixCase,
	runConstrainedSampling,
	SCHEMA_MASK_CONSTRUCTS,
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

describe('compileSchemaGrammar', () => {
	it('compiles object, array, string, number, integer, boolean, null, const, enum, and anyOf schemas', () => {
		const schemas: ReadonlyArray<readonly [SchemaDocument, string]> = [
			[{ type: 'null' }, 'null'],
			[{ type: 'boolean' }, 'boolean'],
			[{ const: 'met' }, 'literal'],
			[{ enum: ['met', 'unmet'] }, 'enum'],
			[{ type: 'string', minLength: 1, maxLength: 8 }, 'string'],
			[{ type: 'integer', minimum: 1, maximum: 10 }, 'number'],
			[{ type: 'number', exclusiveMinimum: 0, maximum: 1 }, 'number'],
			[{ type: 'array', items: { type: 'boolean' }, minItems: 1, maxItems: 3 }, 'array'],
			[
				{
					type: 'object',
					properties: { ok: { type: 'boolean' } },
					required: ['ok'],
					additionalProperties: false,
				},
				'object',
			],
			[{ anyOf: [{ type: 'string' }, { type: 'null' }] }, 'union'],
			[{}, 'any'],
		]
		for (const [schema, expectedForm] of schemas) {
			const grammar = compileSchemaGrammar(schema)
			expect(grammar.nodes[grammar.root]?.form).toBe(expectedForm)
		}
	})

	it('refuses unsatisfiable and malformed schemas upfront with ARGUMENT', () => {
		const cyclic: Record<string, unknown> = { type: 'object' }
		cyclic['properties'] = { self: cyclic }
		const refused: readonly SchemaDocument[] = [
			{ type: 'string', enum: [] },
			{ type: 'string', enum: [1, 2] },
			{ type: 'string', const: 42 },
			{
				type: 'object',
				properties: { a: { type: 'boolean' } },
				required: ['a', 'missing'],
				additionalProperties: false,
			},
			{
				type: 'object',
				properties: { a: { type: 'string', enum: [] } },
				required: ['a'],
				additionalProperties: false,
			},
			{ type: 'integer', minimum: 5, maximum: 2 },
			{ type: 'integer', exclusiveMinimum: 1, exclusiveMaximum: 2 },
			{ type: 'number', minimum: 3, exclusiveMaximum: 3 },
			{ type: 'string', minLength: 5, maxLength: 2 },
			{ type: 'array', minItems: 2, maxItems: 1 },
			{ type: 'array', minItems: 1, items: { type: 'string', enum: [] } },
			{ anyOf: [] },
			{ anyOf: [{ type: 'string', enum: [] }] },
			{ not: {} },
			{ type: 'bogus' },
			{ type: 'number', minimum: Number.NaN },
			cyclic,
		]
		for (const schema of refused) {
			const error = captureError(() => compileSchemaGrammar(schema))
			expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		}
	})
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
		const opening = mask.reset()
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
		const afterLead = mask.advance(mask.reset(), ids['caf_lead'] ?? 0)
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
		const afterOpen = mask.advance(mask.reset(), 0x22)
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
		openUnit.mask(openUnit.reset(), startLogits)
		expect(startLogits[0x30]).toBe(0)
		expect(startLogits[0x31]).toBe(Number.NEGATIVE_INFINITY)
		expect(startLogits[0x2d]).toBe(Number.NEGATIVE_INFINITY)
		const afterZero = openUnit.advance(openUnit.reset(), 0x30)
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
		const afterOne = overlapMask.advance(overlapMask.reset(), 0x31)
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
		const inString = stringMask.advance(stringMask.reset(), 0x22)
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
		let unionState = unionMask.reset()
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
				const run = runConstrainedSampling(schema, schemaIndex * 100 + seed, 64)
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
		const unclosed = mask.advance(mask.reset(), 0x7b)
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
		const midUtf8 = strMask.advance(strMask.reset(), ids['caf_lead'] ?? 0)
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
		expect(captureError(() => mask.advance(mask.reset(), 0x74))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('schemaMask matrix', () => {
	it('passes parseMatrix, scanMatrix, scanMatrixUnlisted, scanMatrixCases, scanMatrixIdle, and scanMatrixSilent with zero findings', () => {
		const matrix = parseMatrix('schemaMask', SCHEMA_MASK_MATRIX_TEXT)
		expect(matrix.findings).toStrictEqual([])
		expect(scanMatrix(matrix)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'construct', SCHEMA_MASK_CONSTRUCTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'tokenSplit', SCHEMA_MASK_SPLITS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'step', SCHEMA_MASK_STEPS)).toStrictEqual([])

		const cases = filterMatrixDistinct(
			SCHEMA_MASK_CONSTRUCTS.flatMap((construct) =>
				SCHEMA_MASK_SPLITS.flatMap((tokenSplit) =>
					SCHEMA_MASK_STEPS.map((step) => observeSchemaMaskMatrixCase(construct, tokenSplit, step)),
				),
			),
		)
		const subjects = cases.map((entry) => entry.subject)
		expect(scanMatrixCases(matrix, cases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(matrix, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixIdle(matrix, subjects, 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'outcome', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, subjects, 'validJSON', 'today')).toStrictEqual([])
		expect(
			resolveMatrix(
				matrix,
				{
					construct: 'objectRequired',
					tokenSplit: 'splitMultiByteUTF8',
					step: 'closingAcceptsEOS',
				},
				'today',
			),
		).toStrictEqual({ outcome: 'admitsEOS', validJSON: 'valid' })
	})

	it('reports findings on planted conflicting matrix rows and unlisted constructs', () => {
		const conflictedText = `${SCHEMA_MASK_MATRIX_TEXT.trimEnd()}\n| schemaMask-99 | objectRequired | wholeToken | opening | admitsEOS | valid | Planted conflict. | holds | |\n`
		const conflicted = parseMatrix('schemaMask', conflictedText)
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		const matrix = parseMatrix('schemaMask', SCHEMA_MASK_MATRIX_TEXT)
		expect(
			scanMatrixUnlisted(matrix, 'construct', [...SCHEMA_MASK_CONSTRUCTS, 'missingConstruct'])
				.length,
		).toBeGreaterThan(0)
	})
})
