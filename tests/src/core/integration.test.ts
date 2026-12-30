import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import {
	buildMatrixDefinition,
	filterMatrixDistinct,
	renderMatrixFindings,
	requireValue,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixTransitions,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { createBackbone, createSerialExecutor, MemorySource } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	BACKBONE_MATRIX_EVENTS,
	BACKBONE_MATRIX_SPOKEN,
	BACKBONE_MATRIX_STATES,
	collectBackboneMatrixCases,
	collectProviderMatrixCases,
	collectQwen35ParserMatrixCases,
	PROVIDER_MATRIX_MODES,
	PROVIDER_MATRIX_REQUESTS,
	PROVIDER_MATRIX_SPOKEN,
	QWEN35_PARSER_MATRIX_EVENTS,
	QWEN35_PARSER_MATRIX_SPOKEN,
	QWEN35_PARSER_MATRIX_STATES,
	readBackboneMatrix,
	readProviderMatrix,
	readQwen35ParserMatrix,
} from '../../setupServer.js'
import {
	buildCompressedBase,
	COMPRESSED_DIGESTS,
	COMPRESSED_FIXTURES,
	flipEmbeddingScale,
	COMPRESSED_TOLERANCE,
	computeCompressedDigest,
	computeRelativeError,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridBase,
	computeGenerationParity,
	computeHybridMemory,
	computeHybridParity,
	computeParity,
	flipTensorBit,
	HYBRID_DIGEST,
	HYBRID_MEMORY_DIGEST,
	GENERATION_DIGEST,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	PARITY_DIGEST,
	PARITY_STATES,
	buildRotaryHybridBase,
	computeRoundDigest,
	ROUND_DIGEST,
	computeDrafterGenerations,
	DRAFTER_GENERATIONS,
} from '../../setup.js'

const BASE = buildTinyBase()
const CHAT = buildTinyChatBase()
const HYBRID = buildTinyHybridBase()

// K6, the serial half: each compressed fixture, its matrices resident in their file formats, reads
// the committed digest on the serial executor; the Node-worker and Chromium halves read the same
// constants. A flipped block-scale bit moves each digest. The compressed forward stays near its F32 twin,
// whose weights cmp-read's decoders widen, which reads the block multiplies against a mechanism that
// shares no code with them.
describe('the strict forward over compressed fixtures on the serial executor, in Node', () => {
	it.for(COMPRESSED_FIXTURES)(
		'reads the committed digest of the %s fixture, and another when a block-scale bit flips',
		async ([name, plan]) => {
			const { compressed } = buildCompressedBase(plan)
			const digest = await computeCompressedDigest(compressed)
			expect(digest).toBe(COMPRESSED_DIGESTS[name])
			const flipped = await computeCompressedDigest(flipEmbeddingScale(compressed))
			expect(flipped).toMatch(/^[0-9a-f]{64}$/)
			expect(flipped).not.toBe(digest)
		},
	)

	it.for(COMPRESSED_FIXTURES)(
		"predicts the %s fixture's logits near its F32 twin's",
		async ([, plan]) => {
			const { compressed, twin } = buildCompressedBase(plan)
			const options = { executor: createSerialExecutor(), strict: true, limit: 12 }
			const resident = await createBackbone(new MemorySource(compressed), options)
			const widened = await createBackbone(new MemorySource(twin), {
				...options,
				executor: createSerialExecutor(),
			})
			try {
				const tokens = resident.tokenizer.encode('hello world')
				const error = computeRelativeError(
					await widened.predict(tokens),
					await resident.predict(tokens),
				)
				expect(error).toBeGreaterThan(0)
				expect(error).toBeLessThan(COMPRESSED_TOLERANCE)
			} finally {
				await resident.destroy()
				await widened.destroy()
			}
		},
	)
})

// Claim 3, the Node half: one base file and one head file give the same decisions in Node and in
// Chromium. `tests/src/browser/integration.test.ts` runs the same `computeParity` in Chromium, and
// both halves assert the one committed `PARITY_DIGEST`, which covers every state's feature bytes
// and every decision, so both passing proves the hosts read equal bits. The proof runs the strict
// mode, which uses no relaxed SIMD operation and no host exponential, on the serial executor.
//
// What this does not prove: another engine than V8 (Firefox's SpiderMonkey, Safari's
// JavaScriptCore), and the fast mode across CPUs, where relaxed multiply-add may fuse differently.
// The Chromium half also runs this digest through `ThreadExecutor` on `WebThreadHost`, whose Web
// Workers share one memory on the cross-origin isolated page `tests/setupIsolation.ts` holds.
// The hybrid forward's Node serial reading: Node workers in `tests/src/server/integration.test.ts`,
// and Chromium serial and threaded in `tests/src/browser/integration.test.ts`, read the same
// `HYBRID_DIGEST` and `HYBRID_MEMORY_DIGEST`. The planted controls run here, beside the readings
// they control.
describe('the strict hybrid forward on the serial executor, in Node', () => {
	it('reads the committed hybrid digest, and another when one bit of one delta weight flips', async () => {
		expect(await computeHybridParity(HYBRID)).toBe(HYBRID_DIGEST)
		const flipped = await computeHybridParity(flipTensorBit(HYBRID, 'blk.1.ssm_conv1d.weight', 22))
		expect(flipped).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped).not.toBe(HYBRID_DIGEST)
	})

	it('reads the committed hybrid memory digest, and another when the last bit of one delta weight flips', async () => {
		expect(await computeHybridMemory(HYBRID)).toBe(HYBRID_MEMORY_DIGEST)
		const flipped = await computeHybridMemory(flipTensorBit(HYBRID, 'blk.1.ssm_a', 0))
		expect(flipped).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped).not.toBe(HYBRID_MEMORY_DIGEST)
	})
})

describe('the strict forward and a head on the serial executor, in Node', () => {
	it('reads the feature bytes and decisions the committed parity digest names', async () => {
		const parity = await computeParity(BASE)
		expect(parity.decisions).toHaveLength(PARITY_STATES.length)
		expect(new Set(parity.decisions).size).toBeGreaterThan(1)
		expect(parity.digest).toBe(PARITY_DIGEST)
	})

	it('reads another digest when one bit of one weight flips', async () => {
		const parity = await computeParity(BASE)
		const flipped = await computeParity(flipTensorBit(BASE, 'blk.0.attn_q.weight', 22))
		expect(flipped.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped.digest).not.toBe(parity.digest)
		expect(flipped.digest).not.toBe(PARITY_DIGEST)
	})
})

// C24, the Node serial reading: Node threads in `tests/src/server/integration.test.ts`, and Chromium
// serial and threaded in `tests/src/browser/integration.test.ts`, assert the same
// `GENERATION_DIGEST`. The planted controls run here, beside the reading they control.
describe('the strict generations on the serial executor, in Node', () => {
	it('writes the tokens and reasons the committed generation digest names', async () => {
		expect(await computeGenerationParity(CHAT)).toStrictEqual({
			digest: GENERATION_DIGEST,
			generations: GENERATION_DIGEST_OUTPUTS,
		})
	})

	it('reads another generation digest when one bit of one weight flips', async () => {
		const reading = await computeGenerationParity(CHAT)
		const flipped = await computeGenerationParity(flipTensorBit(CHAT, 'blk.0.attn_q.weight', 22))
		expect(flipped.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped.digest).not.toBe(reading.digest)
		expect(flipped.digest).not.toBe(GENERATION_DIGEST)
	})

	it('reads another generation digest when each seed moves by one', async () => {
		const reading = await computeGenerationParity(CHAT)
		const reseeded = await computeGenerationParity(
			CHAT,
			GENERATION_DIGEST_CASES.map((entry) =>
				entry.sampler?.seed === undefined
					? entry
					: { ...entry, sampler: { ...entry.sampler, seed: entry.sampler.seed + 1 } },
			),
		)
		expect(reseeded.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(reseeded.digest).not.toBe(reading.digest)
		expect(reseeded.digest).not.toBe(GENERATION_DIGEST)
	})
})

// A round over an image and its rollback: Node and Chromium read one committed digest.
describe('Drafter', () => {
	it('reads the committed drafter generations on the serial executor: the tokens of a generation without the drafter, at 1, 2, and 4 proposals a step', async () => {
		expect(await computeDrafterGenerations()).toStrictEqual(DRAFTER_GENERATIONS)
	})
})

describe('verify()', () => {
	it('reads the committed round digest on the serial executor, and another when one bit of one delta weight flips', async () => {
		expect(await computeRoundDigest(buildRotaryHybridBase())).toBe(ROUND_DIGEST)
		const flipped = await computeRoundDigest(
			flipTensorBit(buildRotaryHybridBase(), 'blk.1.ssm_conv1d.weight', 22),
		)
		expect(flipped).toMatch(/^[0-9a-f]{64}$/)
		expect(flipped).not.toBe(ROUND_DIGEST)
	})
})

describe('backbone decision matrix', () => {
	it('verifies structure, transitions, catalogs, prose grounding, and every live Backbone/BackbonePool/Adapter case with zero findings', async () => {
		const matrix = readBackboneMatrix()
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(
			renderMatrixFindings(
				scanMatrixTransitions(matrix, {
					states: BACKBONE_MATRIX_STATES,
					events: BACKBONE_MATRIX_EVENTS,
					initial: ['cold'],
					terminal: ['destroyed'],
				}),
			),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'from', BACKBONE_MATRIX_STATES))).toBe(
			'',
		)
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'event', BACKBONE_MATRIX_EVENTS))).toBe(
			'',
		)
		expect(renderMatrixFindings(scanMatrixSpoken(matrix, BACKBONE_MATRIX_SPOKEN))).toBe('')
		const cases = filterMatrixDistinct(await collectBackboneMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(cases).toHaveLength(BACKBONE_MATRIX_STATES.length * BACKBONE_MATRIX_EVENTS.length)
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'to'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'cache'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'result'))).toBe('')
		expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects))).toBe('')
	})

	it(
		'catches planted runtime and matrix defects in negative controls',
		{ timeout: 15_000 },
		async () => {
			const matrix = readBackboneMatrix()
			const skippedClear = await collectBackboneMatrixCases({ skipCacheClear: true })
			expect(scanMatrixCases(matrix, skippedClear).length).toBeGreaterThan(0)
			const skippedShape = await collectBackboneMatrixCases({ skipShapeCheck: true })
			expect(scanMatrixCases(matrix, skippedShape).length).toBeGreaterThan(0)

			const droppedRow = { ...matrix, rows: matrix.rows.slice(1) }
			expect(
				scanMatrixTransitions(droppedRow, {
					states: BACKBONE_MATRIX_STATES,
					events: BACKBONE_MATRIX_EVENTS,
					initial: ['cold'],
					terminal: ['destroyed'],
				}).length,
			).toBeGreaterThan(0)
			const firstRow = requireValue(matrix.rows[0], 'first matrix row')
			const conflicting = {
				...matrix,
				rows: [
					...matrix.rows,
					{
						...firstRow,
						id: 'backbone-999',
						outcomes: firstRow.outcomes.map((outcome) =>
							outcome.key === 'to' ? { ...outcome, value: 'adapted' } : outcome,
						),
					},
				],
			}
			expect(scanMatrix(conflicting).length).toBeGreaterThan(0)
			expect(
				scanMatrixUnlisted(matrix, 'event', [...BACKBONE_MATRIX_EVENTS, 'unlisted']).length,
			).toBeGreaterThan(0)
		},
	)
})

describe('provider decision matrix', () => {
	it(
		'verifies structure, catalogs, prose grounding, and every live InferProvider admission case with zero findings',
		{ timeout: 15_000 },
		async () => {
			const matrix = readProviderMatrix()
			expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
			expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'mode', PROVIDER_MATRIX_MODES))).toBe(
				'',
			)
			expect(
				renderMatrixFindings(scanMatrixUnlisted(matrix, 'request', PROVIDER_MATRIX_REQUESTS)),
			).toBe('')
			expect(renderMatrixFindings(scanMatrixSpoken(matrix, PROVIDER_MATRIX_SPOKEN))).toBe('')
			const cases = filterMatrixDistinct(await collectProviderMatrixCases())
			const subjects = cases.map((entry) => entry.subject)
			expect(cases).toHaveLength(PROVIDER_MATRIX_MODES.length * PROVIDER_MATRIX_REQUESTS.length)
			expect(renderMatrixFindings(scanMatrixCases(matrix, cases))).toBe('')
			expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'result'))).toBe('')
			expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'slot'))).toBe('')
			expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'deltas'))).toBe('')
			expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects))).toBe('')
			const reasonEngine = createReason({ reasoners: [createLogicalReasoner()] })
			expect(buildMatrixDefinition(matrix, 'today').rules).toHaveLength(15)
			expect(renderMatrixFindings(scanMatrixReason(matrix, subjects, reasonEngine, 'today'))).toBe(
				'',
			)
		},
	)

	it(
		'catches planted runtime and matrix defects in negative controls',
		{ timeout: 15_000 },
		async () => {
			const matrix = readProviderMatrix()
			const refusedSchema = await collectProviderMatrixCases({ refuseSchema: true })
			expect(scanMatrixCases(matrix, refusedSchema).length).toBeGreaterThan(0)
			const droppedSlot = await collectProviderMatrixCases({ dropSlot: true })
			expect(scanMatrixCases(matrix, droppedSlot).length).toBeGreaterThan(0)
			const firstRow = requireValue(matrix.rows[0], 'first provider row')
			const conflicting = {
				...matrix,
				rows: [
					...matrix.rows,
					{
						...firstRow,
						id: 'provider-999',
						outcomes: firstRow.outcomes.map((outcome) =>
							outcome.key === 'result' ? { ...outcome, value: 'argument' } : outcome,
						),
					},
				],
			}
			expect(scanMatrix(conflicting).length).toBeGreaterThan(0)
		},
	)
})

describe('qwen35Parser decision matrix', () => {
	it('verifies structure, transitions, catalogs, prose grounding, and every live Qwen35Parser case with zero findings', () => {
		const matrix = readQwen35ParserMatrix()
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(
			renderMatrixFindings(
				scanMatrixTransitions(matrix, {
					states: QWEN35_PARSER_MATRIX_STATES,
					events: QWEN35_PARSER_MATRIX_EVENTS,
					initial: ['thinking', 'content'],
					terminal: ['stopped'],
				}),
			),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'from', QWEN35_PARSER_MATRIX_STATES)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'event', QWEN35_PARSER_MATRIX_EVENTS)),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixSpoken(matrix, QWEN35_PARSER_MATRIX_SPOKEN))).toBe('')
		const cases = filterMatrixDistinct(collectQwen35ParserMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(cases).toHaveLength(
			QWEN35_PARSER_MATRIX_STATES.length * QWEN35_PARSER_MATRIX_EVENTS.length,
		)
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'to'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'channel'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'calls'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'result'))).toBe('')
		expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects))).toBe('')
	})

	it('catches planted runtime and matrix defects in negative controls', () => {
		const matrix = readQwen35ParserMatrix()
		expect(
			scanMatrixCases(matrix, collectQwen35ParserMatrixCases({ skipStopRefusal: true })).length,
		).toBeGreaterThan(0)
		expect(
			scanMatrixCases(matrix, collectQwen35ParserMatrixCases({ skipBadXmlRefusal: true })).length,
		).toBeGreaterThan(0)
		const droppedRow = { ...matrix, rows: matrix.rows.slice(1) }
		expect(
			scanMatrixTransitions(droppedRow, {
				states: QWEN35_PARSER_MATRIX_STATES,
				events: QWEN35_PARSER_MATRIX_EVENTS,
				initial: ['thinking', 'content'],
				terminal: ['stopped'],
			}).length,
		).toBeGreaterThan(0)
	})
})
