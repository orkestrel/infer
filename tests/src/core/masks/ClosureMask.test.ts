import type { ClosureRule } from '@src/core'
import { captureError } from '@orkestrel/test'
import {
	buildByteTable,
	ClosureMask,
	compileSchemaGrammar,
	createClosureMask,
	isClosureMaskState,
	isClosureRule,
	isMaskInterface,
	SchemaMask,
	TOKEN_TYPES,
	Tokenizer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildOpenClosureInner,
	buildSchemaClosureMask,
	createFixedForceInner,
	feedClosureText,
	scanClosureBitsetMismatches,
} from '../../../setup.js'

const UNSAFE = ['__proto__', 'constructor', 'prototype'] as const
const OPS = [
	'round',
	'ceil',
	'floor',
	'abs',
	'add',
	'subtract',
	'multiply',
	'divide',
	'percentage',
	'ratio_percent',
	'minimum',
	'maximum',
	'average',
	'power',
] as const
const IDENT_HEAD = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_'
const IDENT_TAIL = `${IDENT_HEAD}0123456789`
const CHARSET = { head: IDENT_HEAD, tail: IDENT_TAIL } as const

const REASON_RULE: ClosureRule = {
	selector: ['kind'],
	branches: [
		{
			values: ['math'],
			scopes: [{ name: 'in' }, { name: 'steps' }],
			definitions: [
				{
					scope: 'in',
					field: ['in'],
					keyed: true,
					charset: CHARSET,
					limit: 24,
					refused: UNSAFE,
					required: true,
				},
				{
					scope: 'steps',
					field: ['steps', [0], 0],
					charset: CHARSET,
					limit: 26,
					distinct: ['in'],
					refused: [...UNSAFE, ...OPS],
					required: true,
				},
			],
			references: [
				{ field: ['steps', [0], [2]], scopes: ['in', 'steps'], limit: 26 },
				{ field: ['out'], scopes: ['steps'], limit: 16 },
			],
		},
		{
			values: ['quantitative'],
			scopes: [{ name: 'in' }],
			definitions: [
				{ scope: 'in', field: ['in'], keyed: true, charset: CHARSET, limit: 24, refused: UNSAFE },
			],
			references: [
				{ field: ['factors', [0], 'from'], scopes: ['in'], literals: ['static'], limit: 24 },
			],
		},
		{
			values: ['logical'],
			scopes: [{ name: 'in' }],
			definitions: [
				{ scope: 'in', field: ['in'], keyed: true, charset: CHARSET, limit: 24, refused: UNSAFE },
			],
			references: [{ field: ['rules', [0], 'when', [0], 'field'], scopes: ['in'], limit: 16 }],
		},
	],
}

const REASON_SCHEMA: Readonly<Record<string, unknown>> = {
	anyOf: [
		{
			type: 'object',
			required: ['kind', 'in', 'steps', 'out'],
			additionalProperties: false,
			properties: {
				kind: { const: 'math' },
				in: {
					type: 'object',
					maxProperties: 6,
					propertyNames: { maxLength: 24 },
					additionalProperties: { type: 'string', maxLength: 16 },
				},
				steps: {
					type: 'array',
					maxItems: 4,
					items: {
						anyOf: [
							{ type: 'array', minItems: 3, maxItems: 3, items: { type: 'string', maxLength: 26 } },
							{ type: 'array', minItems: 4, maxItems: 4, items: { type: 'string', maxLength: 26 } },
						],
					},
				},
				out: { type: 'string', maxLength: 16 },
			},
		},
		{
			type: 'object',
			required: ['kind', 'in', 'factors'],
			additionalProperties: false,
			properties: {
				kind: { const: 'quantitative' },
				in: {
					type: 'object',
					maxProperties: 6,
					propertyNames: { maxLength: 24 },
					additionalProperties: { type: 'string', maxLength: 16 },
				},
				factors: {
					type: 'array',
					maxItems: 4,
					items: {
						type: 'object',
						required: ['id', 'from'],
						additionalProperties: false,
						properties: {
							id: { type: 'string', maxLength: 16 },
							from: { type: 'string', maxLength: 24 },
						},
					},
				},
			},
		},
		{
			type: 'object',
			required: ['kind', 'in', 'rules'],
			additionalProperties: false,
			properties: {
				kind: { const: 'logical' },
				in: {
					type: 'object',
					maxProperties: 6,
					propertyNames: { maxLength: 24 },
					additionalProperties: { type: 'string', maxLength: 16 },
				},
				rules: {
					type: 'array',
					maxItems: 4,
					items: {
						type: 'object',
						required: ['id', 'when', 'then'],
						additionalProperties: false,
						properties: {
							id: { type: 'string', maxLength: 24 },
							when: {
								type: 'array',
								maxItems: 4,
								items: {
									type: 'object',
									required: ['field', 'value'],
									additionalProperties: false,
									properties: {
										field: { type: 'string', maxLength: 16 },
										value: { type: 'number' },
									},
								},
							},
							then: {
								type: 'object',
								required: ['field', 'value'],
								additionalProperties: false,
								properties: {
									field: { type: 'string', maxLength: 16 },
									value: { type: 'boolean' },
								},
							},
						},
					},
				},
			},
		},
		{
			type: 'object',
			required: ['kind', 'question'],
			additionalProperties: false,
			properties: {
				kind: { const: 'clarify' },
				question: { type: 'string', maxLength: 64 },
			},
		},
	],
}

const ALPHABET = buildByteTable()
const EXTRAS = [
	'{"kind":"math",',
	'n1',
	'n2',
	't1',
	't2',
	'","',
	'":"',
	',"',
	'"}',
	'add',
	'static',
	'café',
	'—',
	'€50',
	'<|im_end|>',
]
const TOKENS = [...ALPHABET, ...EXTRAS]
const END = TOKENS.length - 1
const TOKENIZER = new Tokenizer({
	tokens: TOKENS,
	types: TOKENS.map((_, id) => (id < END ? TOKEN_TYPES.normal : TOKEN_TYPES.control)),
	merges: [],
	patterns: [],
	end: END,
	ends: [END],
})

describe('ClosureMask', () => {
	it('validates rules and refuses all eight invalid rule shapes with ARGUMENT', () => {
		expect(isClosureRule(REASON_RULE)).toBe(true)
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		expect(isMaskInterface(mask)).toBe(true)
		expect(isClosureMaskState(mask.clear())).toBe(true)
		expect(
			createClosureMask({ inner: mask.inner, tokenizer: TOKENIZER, rule: REASON_RULE }).rule,
		).toBe(REASON_RULE)

		const invalidRules: readonly unknown[] = [
			{ branches: [] },
			{
				selector: ['kind'],
				branches: [{ scopes: [{ name: 'in' }], definitions: [], references: [] }],
			},
			{ branches: [{ values: ['a'], scopes: [{ name: 'in' }], definitions: [], references: [] }] },
			{
				selector: ['kind'],
				branches: [
					{ values: ['math'], scopes: [{ name: 'in' }], definitions: [], references: [] },
					{ values: ['math'], scopes: [{ name: 'in' }], definitions: [], references: [] },
				],
			},
			{
				branches: [{ scopes: [{ name: 'in' }, { name: 'in' }], definitions: [], references: [] }],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [{ scope: 'other', field: ['in'], keyed: true }],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [{ scope: 'in', field: ['steps', [0]] }],
						references: [{ field: ['steps', [0], 0], scopes: ['in'] }],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [],
						references: [{ field: ['out'], scopes: [] }],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [{ scope: 'in', field: ['in'], keyed: true, limit: 0 }],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{ scope: 'in', field: ['in'], keyed: true, charset: { head: '', tail: 'a' } },
						],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{ scope: 'in', field: ['in'], keyed: true, charset: { head: 'a\\', tail: 'a' } },
						],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{ scope: 'in', field: ['in'], keyed: true, charset: { head: 'a"', tail: 'a' } },
						],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{ scope: 'in', field: ['in'], keyed: true, charset: { head: '\n', tail: 'a' } },
						],
						references: [],
					},
				],
			},
			{
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{ scope: 'in', field: ['in'], keyed: true, charset: { head: 'é', tail: 'a' } },
						],
						references: [],
					},
				],
			},
		]
		for (const bad of invalidRules) {
			expect(isClosureRule(bad)).toBe(false)
			expect(
				captureError(() =>
					Reflect.construct(ClosureMask, [{ inner: mask.inner, tokenizer: TOKENIZER, rule: bad }]),
				),
			).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('admits valid math, quantitative (with static), logical, and clarify JSON documents', () => {
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const validCases = [
			'{"kind":"math","in":{"n1":"10","n2":"5","n3":"2"},"steps":[["t1","add","n1","n2"],["t2","multiply","t1","n3"]],"out":"t2"}',
			'{"kind":"quantitative","in":{"alpha":"73","beta":"8"},"factors":[{"id":"a","from":"alpha"},{"id":"s","from":"static"}]}',
			'{"kind":"logical","in":{"temp":"90"},"rules":[{"id":"r1","when":[{"field":"temp","value":50}],"then":{"field":"alert","value":true}}]}',
			'{"kind":"clarify","question":"Need \\"x\\" and y."}',
		]
		for (const text of validCases) {
			const res = feedClosureText(mask, text, TOKENS.length)
			expect(res.ok).toBe(true)
			expect(res.accepted).toBe(true)
		}
	})

	it('blocks set2.2e math and quantitative defects, shadowing, prototype keys, and backslash escapes', () => {
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const rejected = [
			'{"kind":"math","in":{"n1":"7","n2":"80"},"steps":[["t1","subtract","n1","n2"],["t2","multiply","t1","12"]],"out":"t2"}',
			'{"kind":"math","in":{"n1":"67","n2":"20"},"steps":[["t1","ceil","n1,"]],"out":"t1"}',
			'{"kind":"math","in":{"n1":"32","n2":"16"},"steps":[["t1","abs","n1@n2"]],"out":"t1"}',
			'{"kind":"math","in":{"n1":"76","n2":"16"},"steps":[["t1","ceil","n1"],["t2","ceil","n2"]],"out":"t2,"}',
			'{"kind":"math","in":{"n1":"10"},"steps":[["t1","add","n1","t1"]],"out":"t1"}',
			'{"kind":"math","in":{"n1":"10","n2":"20"},"steps":[["add","add","n1","n2"]],"out":"add"}',
			'{"kind":"math","in":{"n1":"10"},"steps":[["t1","ceil","n1"],["t1","abs","n1"]],"out":"t1"}',
			'{"kind":"math","in":{"part":"10","total":"20"},"steps":[["total","ratio_percent","part","total"]],"out":"total"}',
			'{"kind":"math","in":{"__proto__":"1"},"steps":[["t1","ceil","__proto__"]],"out":"t1"}',
			'{"kind":"math","in":{"constructor":"1"},"steps":[["t1","ceil","constructor"]],"out":"t1"}',
			'{"kind":"math","in":{"prototype":"1"},"steps":[["t1","ceil","prototype"]],"out":"t1"}',
			'{"kind":"math","in":{"\\u006e1":"1"},"steps":[["t1","ceil","n1"]],"out":"t1"}',
			'{"kind":"math","in":{"n1":"1"},"steps":[["t1","ceil","\\u006e1"]],"out":"t1"}',
			'{"kind":"quantitative","in":{"alpha":"73","beta":"8"},"factors":[{"id":"alpha","from":"alpha 73"}]}',
			'{"kind":"logical","in":{"temp":"90"},"rules":[{"id":"r1","when":[{"field":"pressure","value":50}],"then":{"field":"alert","value":true}}]}',
			'{"kind":"math","in":{},"steps":[["t1","ceil","n1"]],"out":"t1"}',
			'{"kind":"math","in":{"n1":"1"},"steps":[],"out":"t1"}',
		]
		for (const text of rejected) {
			const res = feedClosureText(mask, text, TOKENS.length)
			expect(res.ok && res.accepted).toBe(false)
		}
	})

	it('closes empty reference arrays cleanly and falls back to spent when inner intersects empty', () => {
		const logicalMask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const emptyWhen = feedClosureText(
			logicalMask,
			'{"kind":"logical","in":{},"rules":[{"id":"r1","when":[],"then":{"field":"alert","value":true}}]}',
			TOKENS.length,
		)
		expect(emptyWhen.ok && emptyWhen.accepted).toBe(true)
		const blockedWhen = feedClosureText(
			logicalMask,
			'{"kind":"logical","in":{},"rules":[{"id":"r1","when":[{"field":"x","value":1}],"then":{"field":"alert","value":true}}]}',
			TOKENS.length,
		)
		expect(blockedWhen.ok).toBe(false)

		const deadRule: ClosureRule = {
			branches: [
				{
					scopes: [{ name: 'in' }],
					definitions: [
						{ scope: 'in', field: ['in'], keyed: true, required: true, refused: ['a'] },
					],
					references: [],
				},
			],
		}
		const deadSchema: Readonly<Record<string, unknown>> = {
			type: 'object',
			required: ['in'],
			additionalProperties: false,
			properties: {
				in: {
					type: 'object',
					required: ['a'],
					additionalProperties: false,
					properties: { a: { type: 'string' } },
				},
			},
		}
		const deadMask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, deadRule, deadSchema)
		const res = feedClosureText(deadMask, '{"in":{"a', TOKENS.length)
		expect(res.ok).toBe(true)
		const words = deadMask.bitset(res.state, TOKENS.length)
		expect((words?.[END >>> 5] ?? 0) & (1 << (END & 31))).not.toBe(0)
		const spent = deadMask.advance(res.state, END)
		expect(spent.phase).toBe('spent')
		expect(deadMask.accepts(spent)).toBe(true)
	})

	it('delegates idle branches identically, resets root scopes between sibling exports, and matches brute-force bitset oracle', () => {
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const clarify = '{"kind":"clarify",'
		const res = feedClosureText(mask, clarify, TOKENS.length)
		expect(res.ok).toBe(true)
		expect(res.state.phase).toBe('idle')
		expect(mask.bitset(res.state, TOKENS.length)).toStrictEqual(
			mask.inner.bitset?.(res.state.inner, TOKENS.length),
		)
		expect(mask.force(res.state)).toStrictEqual(mask.inner.force?.(res.state.inner))
		expect(res.state.free).toBe(res.state.inner.free)

		// Force matches inner.force when closure admits the prefix (including on a multi-branch start).
		const start = mask.clear()
		expect(mask.force(start)).toStrictEqual(mask.inner.force?.(start.inner))

		// Full-vocab brute-force oracle check at boundary inside math step reference slot.
		const refPrefix = '{"kind":"math","in":{"n1":"10","n2":"5"},"steps":[["t1","add","'
		const refState = feedClosureText(mask, refPrefix, TOKENS.length)
		expect(refState.ok).toBe(true)
		expect(scanClosureBitsetMismatches(mask, refState.state, TOKENS.length, END)).toStrictEqual([])

		// Per-export scope root reset.
		const ssaRule: ClosureRule = {
			branches: [
				{
					scopes: [{ name: 'steps', root: ['exports', [0]] }],
					definitions: [
						{ scope: 'steps', field: ['exports', [0], 'steps', [0], 'id'], charset: CHARSET },
					],
					references: [{ field: ['exports', [0], 'steps', [0], 'left'], scopes: ['steps'] }],
				},
			],
		}
		const ssaMask = new ClosureMask({
			inner: buildOpenClosureInner(TOKENS.length),
			tokenizer: TOKENIZER,
			rule: ssaRule,
			vocabulary: TOKENS.length,
		})
		const ssaOk = feedClosureText(
			ssaMask,
			'{"exports":[{"steps":[{"id":"s1","left":"s2"}]},{"steps":[{"id":"s1"}]}]}',
			TOKENS.length,
		)
		expect(ssaOk.ok).toBe(false)
		const ssaValid = feedClosureText(
			ssaMask,
			'{"exports":[{"steps":[{"id":"s1"},{"id":"s2","left":"s1"}]},{"steps":[{"id":"s1"}]}]}',
			TOKENS.length,
		)
		expect(ssaValid.ok && ssaValid.accepted).toBe(true)
	})

	it('admits escaped quotes in plain values, refuses limit-boundary completions, tolerates whitespace, and returns admitted force prefixes', () => {
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const escapedValue = feedClosureText(
			mask,
			'{"kind":"math","in":{"n1":"say \\"hi\\""},"steps":[["t1","ceil","n1"]],"out":"t1"}',
			TOKENS.length,
		)
		expect(escapedValue.ok && escapedValue.accepted).toBe(true)

		const spacedRule: ClosureRule = {
			selector: ['kind'],
			branches: REASON_RULE.branches,
		}
		const spacedMask = new ClosureMask({
			inner: new SchemaMask({
				grammar: compileSchemaGrammar(REASON_SCHEMA),
				tokenizer: TOKENIZER,
				vocabulary: TOKENS.length,
				compact: false,
			}),
			tokenizer: TOKENIZER,
			rule: spacedRule,
			vocabulary: TOKENS.length,
		})
		const nonCompact = feedClosureText(
			spacedMask,
			'{\n  "kind" : "math" ,\n  "in" : { "n1" : "10" } ,\n  "steps" : [ [ "t1" , "ceil" , "n1" ] ] ,\n  "out" : "t1"\n}',
			TOKENS.length,
		)
		expect(nonCompact.ok && nonCompact.accepted).toBe(true)

		// At exact limit code points, completing a refused or duplicate name is blocked on the final byte.
		const limitRule: ClosureRule = {
			branches: [
				{
					scopes: [{ name: 'in' }],
					definitions: [
						{
							scope: 'in',
							field: ['in'],
							keyed: true,
							charset: CHARSET,
							limit: 3,
							refused: ['bad'],
						},
					],
					references: [],
				},
			],
		}
		const limitMask = new ClosureMask({
			inner: buildOpenClosureInner(TOKENS.length),
			tokenizer: TOKENIZER,
			rule: limitRule,
			vocabulary: TOKENS.length,
		})
		const prefixBad = feedClosureText(limitMask, '{"in":{"ba', TOKENS.length)
		expect(prefixBad.ok).toBe(true)
		const dByte = 'd'.charCodeAt(0)
		const limitWords = limitMask.bitset(prefixBad.state, TOKENS.length)
		expect((limitWords?.[dByte >>> 5] ?? 0) & (1 << (dByte & 31))).toBe(0)
		const dupPrefix = feedClosureText(limitMask, '{"in":{"abc":"1","ab', TOKENS.length)
		expect(dupPrefix.ok).toBe(true)
		const cByte = 'c'.charCodeAt(0)
		const dupWords = limitMask.bitset(dupPrefix.state, TOKENS.length)
		expect((dupWords?.[cByte >>> 5] ?? 0) & (1 << (cByte & 31))).toBe(0)

		// force() returns the longest admitted prefix and returns undefined when the first token is refused.
		const partialMask = new ClosureMask({
			inner: createFixedForceInner('p0', ['{'.charCodeAt(0), '"'.charCodeAt(0), 'a'.charCodeAt(0)]),
			tokenizer: TOKENIZER,
			rule: {
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [{ scope: 'in', field: ['in'], keyed: true, refused: ['a'] }],
						references: [],
					},
				],
			},
			vocabulary: TOKENS.length,
		})
		expect(partialMask.force(partialMask.clear())).toStrictEqual([
			'{'.charCodeAt(0),
			'"'.charCodeAt(0),
			'a'.charCodeAt(0),
		])
		const blockedMask = new ClosureMask({
			inner: createFixedForceInner('b0', ['d'.charCodeAt(0), '"'.charCodeAt(0)]),
			tokenizer: TOKENIZER,
			rule: limitRule,
			vocabulary: TOKENS.length,
		})
		const blockedPrefix = feedClosureText(blockedMask, '{"in":{"ba', TOKENS.length)
		expect(blockedPrefix.ok).toBe(true)
		expect(blockedMask.force(blockedPrefix.state)).toBeUndefined()
		const partialRefusalMask = new ClosureMask({
			inner: createFixedForceInner('r0', ['e'.charCodeAt(0), 'd'.charCodeAt(0)]),
			tokenizer: TOKENIZER,
			rule: {
				branches: [
					{
						scopes: [{ name: 'in' }],
						definitions: [
							{
								scope: 'in',
								field: ['in'],
								keyed: true,
								charset: CHARSET,
								limit: 3,
								refused: ['bed'],
							},
						],
						references: [],
					},
				],
			},
			vocabulary: TOKENS.length,
		})
		const partialRefusalState = feedClosureText(partialRefusalMask, '{"in":{"b', TOKENS.length)
		expect(partialRefusalState.ok).toBe(true)
		expect(partialRefusalMask.force(partialRefusalState.state)).toStrictEqual(['e'.charCodeAt(0)])
	})

	it('admits non-ASCII UTF-8 plain-string tokens and matches bitset against advance in plain and selector slots', () => {
		const mask = buildSchemaClosureMask(TOKENIZER, TOKENS.length, REASON_RULE, REASON_SCHEMA)
		const unicodeDoc = feedClosureText(
			mask,
			'{"kind":"math","in":{"n1":"café — €50"},"steps":[["t1","ceil","n1"]],"out":"t1"}',
			TOKENS.length,
		)
		expect(unicodeDoc.ok && unicodeDoc.accepted).toBe(true)

		// Verify multi-byte tokens ('café', '—', '€50') pass bitset AND advance directly.
		const plainOpen = feedClosureText(mask, '{"kind":"math","in":{"n1":"', TOKENS.length)
		expect(plainOpen.ok).toBe(true)
		expect(scanClosureBitsetMismatches(mask, plainOpen.state, TOKENS.length, END)).toStrictEqual([])
		const plainWords = mask.bitset(plainOpen.state, TOKENS.length)
		for (const piece of ['café', '—', '€50']) {
			const tid = TOKENS.indexOf(piece)
			expect(tid).toBeGreaterThanOrEqual(0)
			expect((plainWords?.[tid >>> 5] ?? 0) & (1 << (tid & 31))).not.toBe(0)
			expect(mask.advance(plainOpen.state, tid).phase).toBe('open')
		}

		// Selector rejects non-ASCII in both bitset and advance.
		const selectorOpen = feedClosureText(mask, '{"kind":"', TOKENS.length)
		expect(selectorOpen.ok).toBe(true)
		expect(scanClosureBitsetMismatches(mask, selectorOpen.state, TOKENS.length, END)).toStrictEqual(
			[],
		)
		const selectorWords = mask.bitset(selectorOpen.state, TOKENS.length)
		const cafeId = TOKENS.indexOf('café')
		expect((selectorWords?.[cafeId >>> 5] ?? 0) & (1 << (cafeId & 31))).toBe(0)
	})
})
