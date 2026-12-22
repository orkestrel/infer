import type { BackboneInterface } from '@src/core'
import type {
	EvaluationManifest,
	EvaluationPrompt,
	EvaluationReading,
	EvaluationRecord,
	ParityLine,
	ParityPoint,
	ParityReference,
} from '../../studies/evaluation/types.js'
import { requireValue } from '@orkestrel/test'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { appendFileSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	createAdapter,
	createBackbone,
	createKernelForward,
	createSerialExecutor,
	digestBytes,
	MemorySource,
	readGGUFHeader,
	ROUND_ROWS,
} from '@src/core'
import {
	EVALUATION_RATE,
	EVALUATION_SCHEMAS,
	FIXTURE_SCHEMA,
	PARITY_CEILINGS,
} from '../../studies/evaluation/constants.js'
import {
	buildFixtureBase,
	buildFixturePack,
	buildParityReport,
	buildTokenRun,
	buildVerdict,
	collectChunks,
	compareRecords,
	computeContextClass,
	computeLogProbabilities,
	computeLossCeiling,
	computeMetrics,
	computePoint,
	computeRate,
	computeStepCost,
	judgeParity,
	matchesSealedPath,
	planRounds,
	planSteps,
	readHeadFormat,
	renderStepKey,
	scanHeader,
	scanManifest,
	scanReference,
} from '../../studies/evaluation/helpers.js'
import { EvaluationJournal } from '../../studies/evaluation/journals/EvaluationJournal.js'
import { ForwardMeter } from '../../studies/evaluation/meters/ForwardMeter.js'
import { parseLines, parseManifest, parseRows } from '../../studies/evaluation/parsers.js'
import { ParityReader } from '../../studies/evaluation/readers/ParityReader.js'
import { StepRunner } from '../../studies/evaluation/runners/StepRunner.js'
import { readOptions } from '../../studies/evaluation/server/helpers.js'

const DIGEST = 'a'.repeat(64)
const OTHER = 'b'.repeat(64)

const MANIFEST: EvaluationManifest = {
	schema: EVALUATION_SCHEMAS.manifest,
	model: {
		name: 'browser-1b',
		path: 'base.gguf',
		sha256: DIGEST,
		context: 8192,
		format: 'Q4_K_M',
		head: 'Q6_K',
	},
	packs: [{ label: 'agent', path: 'agent.gguf', sha256: OTHER, base: DIGEST }],
	arms: [
		{ name: 'base-raw', masked: false },
		{ name: 'base-masked', masked: true },
		{ name: 'agent-raw', pack: 'agent', masked: false },
		{ name: 'agent-masked', pack: 'agent', masked: true },
	],
	suites: [{ name: 'g2-dev', role: 'dev', path: 'g2-dev.jsonl', sha256: DIGEST }],
	limit: 32,
}

/** Builds a record of one side of a step, from a reading. */
function buildRecord(
	reuse: 'shared' | 'cold',
	reading: Partial<EvaluationReading> & Pick<EvaluationReading, 'tokens'>,
	context = 4096,
): EvaluationRecord {
	return {
		schema: EVALUATION_SCHEMAS.record,
		key: renderStepKey('g2-dev', 'r1', 'base-raw', reuse),
		suite: 'g2-dev',
		id: 'r1',
		arm: 'base-raw',
		reuse,
		rows: 100,
		context,
		text: '',
		reason: 'limit',
		computed: 100,
		bind: 0,
		prefill: 1000,
		decode: 200,
		...reading,
	}
}

/** Builds a point with the given loss-bearing flag and metrics. */
function buildPoint(bearing: boolean, values: Partial<ParityPoint> = {}): ParityPoint {
	return {
		bearing,
		divergence: 0.001,
		reference: 2,
		shipped: 2.001,
		match: true,
		logit: 0.1,
		...values,
	}
}

/** Builds one window's parity line. */
function buildLine(window: string, points: readonly ParityPoint[]): ParityLine {
	return { schema: EVALUATION_SCHEMAS.line, reference: OTHER, model: DIGEST, window, points }
}

describe('evaluation planning', () => {
	it('refuses every sealed path segment and admits dev paths', () => {
		for (const path of [
			'OrkestrelData/seals/v3/rows.jsonl',
			'tmp/looks.json',
			'keys/seal.key',
			'store/seal-exclusions.sqlite',
			'out/sealed-g2.ndjson',
			'C:\\data\\Sealed\\rows.jsonl',
		]) {
			expect(matchesSealedPath(path)).toBe(true)
		}
		expect(matchesSealedPath('tmp/eval/g2-dev.jsonl')).toBe(false)
		expect(matchesSealedPath('ledger/c-dev.jsonl')).toBe(false)
	})

	it('admits a clean manifest and names every refusal of a broken one', () => {
		expect(scanManifest(MANIFEST)).toStrictEqual([])
		const broken: EvaluationManifest = {
			...MANIFEST,
			model: { ...MANIFEST.model, context: 16_384 },
			packs: [
				{ label: 'agent', path: 'seals/agent.gguf', sha256: OTHER, base: OTHER },
				{ label: 'agent', path: 'agent.gguf', sha256: OTHER, base: DIGEST },
			],
			arms: [...MANIFEST.arms, { name: 'ghost', pack: 'ghost', masked: false }],
			suites: [
				{ name: 'g2-dev', role: 'dev', path: 'sealed-g2.jsonl', sha256: DIGEST },
				{ name: 'g2-dev', role: 'dev', path: 'g2-dev.jsonl', sha256: DIGEST },
			],
		}
		expect(scanManifest(broken)).toStrictEqual([
			'The path seals/agent.gguf names sealed material.',
			'The path sealed-g2.jsonl names sealed material.',
			'The pack label agent repeats.',
			'The suite g2-dev repeats.',
			'The arm ghost binds the pack ghost, which the manifest leaves out.',
			`The pack agent binds the base ${OTHER}; the model is ${DIGEST}.`,
			"The model's context 16384 is past the locked 8192.",
		])
	})

	it('runs every arm of one binding before it switches, sharing each prompt between its arms', () => {
		const first: EvaluationPrompt = { suite: 's', id: 'a', tokens: [5, 6, 7, 8], limit: 4 }
		const second: EvaluationPrompt = { suite: 's', id: 'b', tokens: [5, 6, 9], limit: 4 }
		const shared = planSteps([first, second], MANIFEST.arms, 'shared')
		expect(
			shared.map((step) => [step.prompt.id, step.arm.name, step.shared, step.repeated]),
		).toStrictEqual([
			['a', 'base-raw', 0, true],
			['a', 'base-masked', 3, false],
			['b', 'base-raw', 2, true],
			['b', 'base-masked', 2, false],
			['a', 'agent-raw', 0, true],
			['a', 'agent-masked', 3, false],
			['b', 'agent-raw', 2, true],
			['b', 'agent-masked', 2, false],
		])
		const cold = planSteps([first, second], MANIFEST.arms, 'cold')
		expect(cold.every((step) => step.shared === 0 && !step.repeated)).toBe(true)
		expect(cold.map((step) => step.key)).toStrictEqual(
			shared.map((step) => step.key.replace('"shared"', '"cold"')),
		)
	})

	it('orders chunks so rows that share an opening sit together, the same way every time', () => {
		const entries = [
			{ suite: 's', row: { id: 'z', tokens: [9, 1] } },
			{ suite: 's', row: { id: 'b', tokens: [1, 2, 3] } },
			{ suite: 't', row: { id: 'a', tokens: [1, 2, 4] } },
			{ suite: 's', row: { id: 'a', tokens: [1, 2, 3] } },
			{ suite: 's', row: { id: 'p', prompt: 'hello there' } },
		]
		const chunks = collectChunks(entries, 2)
		expect(
			chunks.map((chunk) => chunk.map((entry) => `${entry.suite}/${entry.row.id}`)),
		).toStrictEqual([['s/a', 's/b'], ['t/a', 's/z'], ['s/p']])
		expect(collectChunks(entries.toReversed(), 2)).toStrictEqual(chunks)
	})

	it('classes rows by context and bounds a step by the rows it must compute', () => {
		expect([4096, 4097, 8192, 8193].map(computeContextClass)).toStrictEqual([
			4096,
			8192,
			8192,
			undefined,
		])
		const [step] = planSteps(
			[{ suite: 's', id: 'a', tokens: Array.from({ length: 1000 }, () => 7), limit: 10 }],
			[{ name: 'raw', masked: false }],
			'shared',
		)
		const planned = requireValue(step)
		expect(computeStepCost(planned, EVALUATION_RATE, false)).toBe(2000 + 1000 * 11 + 10 * 60)
		expect(computeRate([])).toStrictEqual(EVALUATION_RATE)
		expect(
			computeRate([
				buildRecord('shared', {
					tokens: Array.from({ length: 10 }, () => 1),
					computed: 500,
					prefill: 2500,
					decode: 300,
					bind: 900,
				}),
			]),
		).toStrictEqual({ prefill: 5, decode: 30, bind: 900 })
	})
})

describe('evaluation options', () => {
	it('reads named values and bare flags, and refuses a value no flag names', () => {
		expect(readOptions(['--out', 'run', '--verdict', '--chunk', '16'])).toStrictEqual(
			new Map([
				['out', 'run'],
				['verdict', 'true'],
				['chunk', '16'],
			]),
		)
		expect(readOptions(['--out', 'run', '--verdict']).get('verdict')).toBe('true')
		expect(() => readOptions(['run'])).toThrow('The argument run is not an option.')
		expect(() => readOptions(['--out', 'run', 'extra'])).toThrow(
			'The argument extra is not an option.',
		)
	})
})

describe('evaluation journals', () => {
	const scratch = createScratch({ prefix: 'infer-evaluation-' })
	afterAll(() => destroyScratch(scratch))

	it('parses complete lines alone and measures their bytes', () => {
		expect(parseLines('{"a":"é"}\n{"a"')).toStrictEqual({ values: [{ a: 'é' }], length: 11 })
		expect(parseLines('')).toStrictEqual({ values: [], length: 0 })
		expect(() => parseLines('{"a":1}\nnope\n')).toThrow('The line 2 is not JSON.')
	})

	it('parses suite rows and refuses a row with both forms, with neither, or a repeated id', () => {
		expect(
			parseRows('{"id":"r1","prompt":"Hi"}\n{"id":"r2","tokens":[1,2]}', 'g2-dev'),
		).toHaveLength(2)
		expect(() => parseRows('{"id":"r1","prompt":"Hi","tokens":[1]}\n', 'g2-dev')).toThrow(
			'The line 1 of the suite g2-dev is not a row.',
		)
		expect(() => parseRows('{"id":"r1"}\n', 'g2-dev')).toThrow('is not a row')
		expect(() =>
			parseRows('{"id":"r1","prompt":"a"}\n{"id":"r1","prompt":"b"}\n', 'g2-dev'),
		).toThrow('The row r1 repeats in the suite g2-dev.')
		expect(parseManifest(JSON.stringify(MANIFEST))).toStrictEqual(MANIFEST)
		expect(() => parseManifest(JSON.stringify({ ...MANIFEST, schema: 'other' }))).toThrow(
			'is not an orkestrel.evaluation-manifest/v1 document',
		)
	})

	it('cuts a partial last line off and resumes after the last complete one', () => {
		const path = join(scratch.path, 'run', 'records.ndjson')
		const journal = new EvaluationJournal(path)
		expect(journal.read()).toStrictEqual([])
		journal.append({ step: 1 })
		journal.append({ step: 2 })
		appendFileSync(path, '{"step":')
		expect(journal.read()).toStrictEqual([{ step: 1 }, { step: 2 }])
		expect(readFileSync(path, 'utf8')).toBe('{"step":1}\n{"step":2}\n')
		journal.append({ step: 3 })
		expect(new EvaluationJournal(path).read()).toStrictEqual([
			{ step: 1 },
			{ step: 2 },
			{ step: 3 },
		])
	})
})

describe('evaluation comparison', () => {
	const logits = { ids: [4, 2, 9], values: [3, 2, 1], sha256: DIGEST }

	it('pairs a step with its cold twin and finds where their tokens part', () => {
		const shared = buildRecord('shared', { tokens: [1, 2, 3], logits })
		expect(
			compareRecords(shared, buildRecord('cold', { tokens: [1, 2, 3], logits })),
		).toStrictEqual({
			key: '["g2-dev","r1","base-raw"]',
			context: 4096,
			equal: true,
			match: true,
			identical: true,
			logit: 0,
		})
		const parted = compareRecords(
			shared,
			buildRecord('cold', {
				tokens: [1, 5],
				logits: { ids: [2, 4, 7], values: [2.5, 2.75, 0], sha256: OTHER },
			}),
		)
		expect(parted).toStrictEqual({
			key: '["g2-dev","r1","base-raw"]',
			context: 4096,
			equal: false,
			divergence: 1,
			match: false,
			identical: false,
			logit: 0.5,
		})
	})

	it('reads a run cut short as incomplete, and sums the speedup over each context class', () => {
		const records = [
			buildRecord('shared', { tokens: [1], computed: 10, prefill: 100, decode: 100 }),
			buildRecord('cold', { tokens: [1], computed: 100, prefill: 900, decode: 100 }),
		]
		const verdict = buildVerdict(DIGEST, records, 1)
		expect(verdict.complete).toBe(true)
		expect(verdict.equal).toBe(true)
		expect(verdict.match).toBeUndefined()
		expect(
			verdict.speeds.map((speed) => [speed.context, speed.pairs, speed.prefill, speed.total]),
		).toStrictEqual([
			[undefined, 1, 9, 5],
			[4096, 1, 9, 5],
		])
		expect(buildVerdict(DIGEST, records, 2)).toMatchObject({ complete: false, equal: false })
		expect(buildVerdict(DIGEST, records.slice(0, 1), 1)).toMatchObject({
			complete: false,
			equal: false,
		})
		const parted = buildVerdict(
			DIGEST,
			[requireValue(records[0]), buildRecord('cold', { tokens: [2] })],
			1,
		)
		expect(parted.equal).toBe(false)
		expect(parted.mismatches.map((pair) => pair.divergence)).toStrictEqual([0])
	})
})

describe('parity analytics', () => {
	it('computes log-probabilities in double precision without overflow', () => {
		const probabilities = computeLogProbabilities(Float32Array.of(0, 0))
		expect(Array.from(probabilities)).toStrictEqual([-Math.LN2, -Math.LN2])
		const extreme = computeLogProbabilities(Float32Array.of(2 ** 100, -(2 ** 100), 2 ** 100))
		expect(Array.from(extreme)).toStrictEqual([-Math.LN2, -(2 ** 101), -Math.LN2])
		expect(() => computeLogProbabilities(Float32Array.of(0, Number.NaN))).toThrow('not finite')
		expect(() => computeLogProbabilities(new Float32Array(0))).toThrow('holds no value')
	})

	it('measures the forward divergence, both losses, the highest token, and the logit gap', () => {
		const row = Float32Array.of(1, 2, 3, 4)
		expect(computePoint(row, row, 2, true)).toStrictEqual({
			bearing: true,
			divergence: 0,
			reference: -(computeLogProbabilities(row)[2] ?? 0),
			shipped: -(computeLogProbabilities(row)[2] ?? 0),
			match: true,
			logit: 0,
		})
		const shifted = computePoint(row, Float32Array.of(11, 12, 13, 14), 1, true)
		expect(Math.abs(shifted.divergence)).toBeLessThan(1e-12)
		expect(shifted.logit).toBe(10)
		const known = computePoint(
			Float32Array.of(0, 0),
			Float32Array.of(Math.fround(Math.log(3)), 0),
			1,
			true,
		)
		expect(known.divergence).toBeCloseTo(0.5 * Math.log(4 / 3), 6)
		expect(known.reference).toBeCloseTo(Math.LN2, 12)
		expect(known.shipped).toBeCloseTo(Math.log(4), 6)
		expect(known.match).toBe(true)
		const reversed = computePoint(
			Float32Array.of(Math.fround(Math.log(3)), 0),
			Float32Array.of(0, 0),
			1,
			true,
		)
		expect(reversed.divergence).not.toBeCloseTo(known.divergence, 3)
		expect(() => computePoint(row, Float32Array.of(1, 2), 0, true)).toThrow('holds 4 logits')
		expect(() => computePoint(row, row, 4, true)).toThrow('outside the 4-token vocabulary')
	})

	it('averages loss-bearing positions alone', () => {
		const metrics = computeMetrics([
			buildPoint(true, { divergence: 0.002, reference: 1, shipped: 1.01 }),
			buildPoint(true, {
				divergence: 0.004,
				reference: 3,
				shipped: 3.03,
				match: false,
				logit: 0.2,
			}),
			buildPoint(false, { divergence: 9, reference: 9, shipped: 0, match: false, logit: 50 }),
		])
		expect(metrics.positions).toBe(2)
		expect(metrics.divergence).toBeCloseTo(0.003, 12)
		expect(metrics.reference).toBe(2)
		expect(metrics.loss).toBeCloseTo(0.02, 12)
		expect(metrics.match).toBe(0.5)
		expect(metrics.logit).toBe(0.2)
		expect(() => computeMetrics([buildPoint(false)])).toThrow('No compared position bears loss.')
	})

	it('judges Q8_0 and Q4_K_M by their own ceilings, never by each other', () => {
		expect(computeLossCeiling(PARITY_CEILINGS.Q8_0.loss, 0.5)).toBe(0.005)
		expect(computeLossCeiling(PARITY_CEILINGS.Q8_0.loss, 2)).toBe(0.01)
		expect(computeLossCeiling(PARITY_CEILINGS.Q8_0.loss, 10)).toBe(0.025)
		expect(computeLossCeiling(PARITY_CEILINGS.Q4_K_M.loss, 0.5)).toBe(0.025)
		expect(computeLossCeiling(PARITY_CEILINGS.Q4_K_M.loss, 2)).toBe(0.04)
		expect(computeLossCeiling(PARITY_CEILINGS.Q4_K_M.loss, 5)).toBe(0.06)
		const metrics = {
			positions: 100,
			divergence: 0.02,
			reference: 2,
			shipped: 2.03,
			loss: 0.03,
			match: 0.97,
			logit: 1.5,
		}
		expect(judgeParity(8192, metrics, 'Q8_0').breaches).toStrictEqual([
			'divergence',
			'loss',
			'match',
			'logit',
		])
		const loose = judgeParity(8192, metrics, 'Q4_K_M')
		expect(loose.breaches).toStrictEqual([])
		expect(loose.ceilings).toStrictEqual({ divergence: 0.035, loss: 0.04, match: 0.95 })
		expect(judgeParity(8192, metrics, 'Q4_K_M', 1).breaches).toStrictEqual(['logit'])
		expect(
			judgeParity(
				4096,
				{ ...metrics, divergence: 0.008, loss: 0.01, match: 0.985, logit: 0.45 },
				'Q8_0',
			).passed,
		).toBe(true)
		expect(
			judgeParity(4096, { ...metrics, divergence: Number.NaN }, 'Q4_K_M').breaches,
		).toStrictEqual(['divergence'])
	})

	it('groups exported positions into rounds the backbone can verify', () => {
		expect(planRounds([4, 5, 20], 9)).toStrictEqual([
			{ end: 6, count: 2, offsets: [0, 1] },
			{ end: 21, count: 1, offsets: [0] },
		])
		const positions = [0, 3, 8, 9, 10, 17, 18, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
		const rounds = planRounds(positions, ROUND_ROWS)
		expect(rounds.every((round) => round.count >= 1 && round.count <= ROUND_ROWS)).toBe(true)
		expect(
			rounds.flatMap((round) => round.offsets.map((offset) => round.end - round.count + offset)),
		).toStrictEqual(positions)
		expect(planRounds([], ROUND_ROWS)).toStrictEqual([])
	})

	it('refuses a reference whose logits, heads, windows, or path cannot be read', () => {
		const window = {
			id: 'w',
			stratum: 'target' as const,
			context: 4096,
			tokens: [1, 2, 3, 4],
			positions: [0, 2],
			bearing: [true, false],
		}
		const reference: ParityReference = {
			schema: EVALUATION_SCHEMAS.reference,
			origin: 'colab-pytorch',
			precision: 'F32',
			weights: DIGEST,
			vocabulary: 8,
			candidates: [
				{ format: 'Q8_0', head: 'Q8_0', sha256: DIGEST },
				{ format: 'Q4_K_M', head: 'Q6_K', sha256: OTHER },
			],
			windows: [window],
			logits: { path: 'reference.f32', sha256: DIGEST },
		}
		expect(scanReference(reference, 2 * 8 * 4)).toStrictEqual([])
		expect(
			scanReference(
				{
					...reference,
					candidates: [{ format: 'Q4_K_M', head: 'Q4_K', sha256: OTHER }],
					windows: [
						window,
						{ ...window, context: 8192, tokens: [1, 9], positions: [1, 0], bearing: [false] },
					],
					logits: { path: 'seals/reference.f32', sha256: DIGEST },
				},
				4,
			),
		).toStrictEqual([
			'The path seals/reference.f32 names sealed material.',
			'The window w repeats.',
			'The Q4_K_M candidate declares the head Q4_K; the recipe stores a tied head as Q6_K.',
			'The window w holds 2 tokens, which is not the 8192 class.',
			'The window w holds a token outside the 8-token vocabulary.',
			'The window w holds positions out of order or past its last target.',
			'The window w marks 1 of 2 positions.',
			'The window w holds no loss-bearing position.',
			'The logits file holds 4 bytes; 4 rows need 128.',
		])
	})

	it('passes a report only when both context classes are judged and pass', () => {
		const windows = [
			{
				id: 'a',
				stratum: 'target' as const,
				context: 4096,
				tokens: [1, 2, 3],
				positions: [0, 1],
				bearing: [true, true],
			},
			{
				id: 'b',
				stratum: 'general' as const,
				context: 8192,
				tokens: [1, 2, 3],
				positions: [1],
				bearing: [true],
			},
		]
		const reference: ParityReference = {
			schema: EVALUATION_SCHEMAS.reference,
			origin: 'colab-pytorch',
			precision: 'F32',
			weights: DIGEST,
			vocabulary: 8,
			candidates: [{ format: 'Q8_0', head: 'Q8_0', sha256: DIGEST }],
			windows,
			logits: { path: 'reference.f32', sha256: DIGEST },
		}
		const candidate = { format: 'Q8_0' as const, head: 'Q8_0', sha256: DIGEST }
		const passing = buildParityReport(reference, OTHER, candidate, [
			buildLine('a', [buildPoint(true), buildPoint(true)]),
			buildLine('b', [buildPoint(true)]),
		])
		expect(passing.passed).toBe(true)
		expect(passing.judgments.map((judgment) => judgment.context)).toStrictEqual([4096, 8192])
		expect(passing.notes.join(' ')).toContain('kiln')
		expect(passing.notes.join(' ')).toContain('SFT_FORGETTING_BREACH')
		const single = buildParityReport(
			{ ...reference, windows: windows.slice(0, 1) },
			OTHER,
			candidate,
			[buildLine('a', [buildPoint(true), buildPoint(true)])],
		)
		expect(single.passed).toBe(false)
		expect(() =>
			buildParityReport(reference, OTHER, candidate, [buildLine('a', [buildPoint(true)])]),
		).toThrow('The window a has no complete line.')
	})
})

describe('the scaled fixture', () => {
	it('stores the Q4_K_M head as Q6_K and the Q8_0 head as Q8_0, and refuses a wrong declaration', () => {
		const q4 = readGGUFHeader(buildFixtureBase('Q4_K_M'))
		const q8 = readGGUFHeader(buildFixtureBase('Q8_0'))
		expect(readHeadFormat(q4)).toBe('Q6_K')
		expect(readHeadFormat(q8)).toBe('Q8_0')
		expect(scanHeader(q4, { format: 'Q4_K_M', head: 'Q6_K' })).toStrictEqual([])
		expect(scanHeader(q8, { format: 'Q8_0', head: 'Q8_0' })).toStrictEqual([])
		expect(scanHeader(q4, { format: 'Q4_K_M', head: 'Q4_K' })).toStrictEqual([
			'The header stores the output projection as Q6_K, not Q4_K.',
			'A tied Q4_K_M base stores its head as Q6_K, not Q4_K.',
		])
		expect(scanHeader(q8, { format: 'Q4_K_M', head: 'Q6_K' })).toStrictEqual([
			"The header's file type is 7; Q4_K_M is 15.",
			'The header stores the output projection as Q8_0, not Q6_K.',
		])
	})
})

describe('runs on a real backbone', () => {
	const base = buildFixtureBase('F32')
	const held: { shared?: BackboneInterface; cold?: BackboneInterface; reader?: BackboneInterface } =
		{}
	const meters = { shared: new ForwardMeter(), cold: new ForwardMeter() }

	beforeAll(async () => {
		for (const side of ['shared', 'cold'] as const) {
			const executor = createSerialExecutor()
			held[side] = await createBackbone(new MemorySource(base), {
				executor,
				strict: true,
				limit: 512,
				forward: async (options) =>
					meters[side].watch(createKernelForward({ ...options, executor })),
			})
		}
		held.reader = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 512,
		})
	})

	afterAll(async () => {
		await held.shared?.destroy()
		await held.cold?.destroy()
		await held.reader?.destroy()
	})

	it('reads the logits a cold prediction gives at each exported position', async () => {
		const backbone = requireValue(held.reader)
		const tokens = buildTokenRun(11, 64, 3, 768)
		const positions = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40, 62]
		const rows = await new ParityReader(backbone).read({ tokens, positions })
		expect(rows).toHaveLength(positions.length)
		for (const [index, position] of positions.entries()) {
			const expected = await backbone.predict(tokens.slice(0, position + 1))
			const row = requireValue(rows[index])
			const gap = row.reduce(
				(most, value, id) => Math.max(most, Math.abs(value - (expected[id] ?? 0))),
				0,
			)
			expect(gap).toBeLessThan(1e-4)
		}
	})

	it('generates the same tokens whether a step keeps the rows before it or computes them cold', async () => {
		const shared = requireValue(held.shared)
		const cold = requireValue(held.cold)
		const digest = await digestBytes(base)
		const packs = new Map([
			[
				'pack',
				await createAdapter(
					new MemorySource(buildFixturePack(shared.architecture, digest, 4, 404)),
					{ backbone: shared },
				),
			],
		])
		const coldPacks = new Map([
			[
				'pack',
				await createAdapter(new MemorySource(buildFixturePack(cold.architecture, digest, 4, 404)), {
					backbone: cold,
				}),
			],
		])
		const opening = buildTokenRun(21, 96, 3, 768)
		const prompts: readonly EvaluationPrompt[] = [0, 1, 2].map((index) => ({
			suite: 'smoke',
			id: `r${index}`,
			tokens: [...opening, ...buildTokenRun(31 + index, 24, 3, 768)],
			limit: 12,
			schema: FIXTURE_SCHEMA,
		}))
		const arms = [
			{ name: 'base-raw', masked: false },
			{ name: 'base-masked', masked: true },
			{ name: 'pack-raw', pack: 'pack', masked: false },
			{ name: 'pack-masked', pack: 'pack', masked: true },
		]
		const runners = {
			shared: new StepRunner({ backbone: shared, meter: meters.shared, packs }),
			cold: new StepRunner({ backbone: cold, meter: meters.cold, packs: coldPacks }),
		}
		const records: EvaluationRecord[] = []
		for (const side of ['shared', 'cold'] as const) {
			for (const step of planSteps(prompts, arms, side)) {
				const reading = await runners[side].execute(step)
				records.push({
					schema: EVALUATION_SCHEMAS.record,
					key: step.key,
					suite: step.prompt.suite,
					id: step.prompt.id,
					arm: step.arm.name,
					reuse: side,
					rows: step.prompt.tokens.length,
					context: 4096,
					...reading,
				})
				expect(reading.computed).toBeLessThanOrEqual(step.prompt.tokens.length - step.shared)
			}
		}
		const colds = records.filter((record) => record.reuse === 'cold')
		expect(colds.map((record) => record.computed)).toStrictEqual(colds.map((record) => record.rows))
		const verdict = buildVerdict(DIGEST, records, 12)
		expect(verdict.mismatches).toStrictEqual([])
		expect(verdict).toMatchObject({ complete: true, equal: true, match: 1 })
		expect(verdict.logit).toBeLessThan(1e-3)
		const speed = requireValue(verdict.speeds[0])
		expect(speed.shared.computed).toBeLessThan(speed.cold.computed / 3)
		const masked = records.filter((record) => record.arm.endsWith('masked'))
		expect(masked.every((record) => record.text.trimStart().startsWith('{'))).toBe(true)
	})

	it('refuses a masked arm over a row with no schema, and an arm whose pack it never loaded', async () => {
		const runner = new StepRunner({
			backbone: requireValue(held.shared),
			meter: meters.shared,
			packs: new Map(),
		})
		const prompt: EvaluationPrompt = { suite: 's', id: 'r', tokens: [5, 6, 7], limit: 2 }
		const [masked] = planSteps([prompt], [{ name: 'masked', masked: true }], 'shared')
		const [packed] = planSteps(
			[prompt],
			[{ name: 'packed', pack: 'ghost', masked: false }],
			'shared',
		)
		await expect(runner.execute(requireValue(masked))).rejects.toThrow('which holds no schema')
		await expect(runner.execute(requireValue(packed))).rejects.toThrow(
			'which the page never loaded',
		)
	})
})
