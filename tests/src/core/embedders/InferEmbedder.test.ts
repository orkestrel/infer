import type { BackboneInterface } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import { isVectorError } from '@orkestrel/vector'
import {
	Adapter,
	createBackbone,
	createBackbonePool,
	createInferEmbedder,
	createSerialExecutor,
	INFER_EMBED_NAME,
	InferEmbedder,
	MemorySource,
	renderInferEmbedRevision,
	Section,
	SerialExecutor,
} from '@src/core'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildSectionEntry,
	buildTinyBase,
	createEmbedBackboneLens,
	createRecordingExecutor,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const BASE = buildTinyBase()
const DEPTH_FAULTS: ReadonlyArray<readonly [string, number]> = [
	['depth 0', 0],
	['depth -0', -0],
	['depth -1', -1],
	['depth float', 1.5],
	['depth NaN', Number.NaN],
	['depth Infinity', Number.POSITIVE_INFINITY],
	['depth past layers', TINY_ARCHITECTURE.layers + 1],
]
const ID_FAULTS: ReadonlyArray<readonly [string, string]> = [
	['empty id', ''],
	['whitespace id', '   '],
]
const FEATURE_FAULTS: ReadonlyArray<readonly [string, 'nan' | 'infinity' | 'short']> = [
	['nan', 'nan'],
	['infinity', 'infinity'],
	['short', 'short'],
]

describe('InferEmbedder', () => {
	const recording = createRecordingExecutor(new SerialExecutor())
	const held: {
		backbone?: BackboneInterface
		adapter?: Adapter
		patch?: Section
	} = {}

	beforeAll(async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			strict: true,
			limit: 16,
		})
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: backbone.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')],
		})
		const patch = new Section({
			digest: 'b'.repeat(64),
			family: 'llama',
			base: backbone.digest,
			entries: [buildSectionEntry(backbone.architecture, 'output_norm')],
		})
		held.backbone = backbone
		held.adapter = adapter
		held.patch = patch
	})

	afterAll(() => held.backbone?.destroy())

	it('exposes a frozen model identity matching backbone metadata and custom id', () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const defaultEmbedder = createInferEmbedder({ backbone })
		expect(Object.isFrozen(defaultEmbedder.model)).toBe(true)
		expect(defaultEmbedder.model).toStrictEqual({
			provider: INFER_EMBED_NAME,
			id: backbone.digest,
			revision: `v1:base=${backbone.digest}:depth=${String(backbone.architecture.layers)}:strict=true`,
			dimension: backbone.architecture.dimension,
			precision: 'float32',
		})
		const custom = new InferEmbedder({ backbone, depth: 1, id: 'tiny-l1' })
		expect(custom.model.id).toBe('tiny-l1')
		expect(custom.model.revision).not.toBe(defaultEmbedder.model.revision)
		expect(custom.model.revision).toBe(`v1:base=${backbone.digest}:depth=1:strict=true`)
	})

	it.for(DEPTH_FAULTS)('refuses invalid constructor %s with VectorError ARGUMENT', ([, depth]) => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const caught = captureError(() => new InferEmbedder({ backbone, depth }))
		expect(isVectorError(caught)).toBe(true)
		expect(caught).toMatchObject({ code: 'ARGUMENT', context: { field: 'depth' } })
	})

	it.for(ID_FAULTS)('refuses %s with VectorError ARGUMENT', ([, id]) => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const caught = captureError(() => new InferEmbedder({ backbone, id }))
		expect(isVectorError(caught)).toBe(true)
		expect(caught).toMatchObject({ code: 'ARGUMENT', context: { field: 'id' } })
	})

	it('renders canonical revisions across base, depth, strict, non-zero adapter, and patch', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const adapter = requireValue(held.adapter, 'the adapter')
		const patch = requireValue(held.patch, 'the patch')
		const baseRevision = `v1:base=${backbone.digest}:depth=2:strict=true`
		expect(renderInferEmbedRevision(backbone, 2)).toBe(baseRevision)
		expect(renderInferEmbedRevision(backbone, 1)).toBe(
			`v1:base=${backbone.digest}:depth=1:strict=true`,
		)
		await backbone.adapt?.(adapter.scaled(0))
		expect(renderInferEmbedRevision(backbone, 2)).toBe(baseRevision)
		await backbone.adapt?.(adapter.scaled(-0))
		expect(renderInferEmbedRevision(backbone, 2)).toBe(baseRevision)
		await backbone.adapt?.(adapter.scaled(0.5))
		expect(renderInferEmbedRevision(backbone, 2)).toBe(
			`${baseRevision}:adapter=${adapter.digest}@0.5`,
		)
		await backbone.section?.(patch)
		expect(renderInferEmbedRevision(backbone, 2)).toBe(
			`${baseRevision}:adapter=${adapter.digest}@0.5:patch=${patch.digest}`,
		)
		await backbone.adapt?.(undefined)
		expect(renderInferEmbedRevision(backbone, 2)).toBe(`${baseRevision}:patch=${patch.digest}`)
		await backbone.section?.(undefined)
		expect(renderInferEmbedRevision(backbone, 2)).toBe(baseRevision)
	})

	it('returns bit-identical fresh unnormalized Float32Arrays across repeated and interleaved calls', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const embedder = new InferEmbedder({ backbone })
		const first = await embedder.embed(['hello world', 'refund'], { purpose: 'document' })
		const second = await embedder.embed(['refund', 'hello world'], { purpose: 'query' })
		const a1 = requireValue(first[0], 'first[0]')
		const b1 = requireValue(first[1], 'first[1]')
		const b2 = requireValue(second[0], 'second[0]')
		const a2 = requireValue(second[1], 'second[1]')
		expect(a1).toBeInstanceOf(Float32Array)
		expect(a1).not.toBe(a2)
		expect(Array.from(a1)).toStrictEqual(Array.from(a2))
		expect(Array.from(b1)).toStrictEqual(Array.from(b2))
		const normSq = a1.reduce((sum, value) => sum + value * value, 0)
		expect(Math.abs(Math.sqrt(normSq) - 1)).toBeGreaterThan(1e-3)
		a1[0] = 999
		const [replayed] = await embedder.embed(['hello world'])
		expect(replayed?.[0]).toBe(a2[0])
	})

	it('short-circuits empty inputs without leasing or forwarding while honoring abort and drift', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const calls = { count: 0 }
		const lens = createEmbedBackboneLens(backbone, { calls })
		const embedder = new InferEmbedder({ backbone: lens })
		const before = recording.multiplies.count
		expect(await embedder.embed([])).toStrictEqual([])
		expect(calls.count).toBe(0)
		expect(recording.multiplies.count).toBe(before)

		const aborted = await embedder
			.embed([], { signal: AbortSignal.abort() })
			.catch((caught: unknown) => caught)
		expect(isVectorError(aborted)).toBe(true)
		expect(aborted).toMatchObject({ code: 'ABORT' })

		const drifting = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => drifting.destroy())
		const driftEmbedder = new InferEmbedder({ backbone: drifting })
		await drifting.adapt?.(requireValue(held.adapter, 'the adapter'))
		const drifted = await driftEmbedder.embed([]).catch((caught: unknown) => caught)
		expect(isVectorError(drifted)).toBe(true)
		expect(drifted).toMatchObject({ code: 'MISMATCH' })
	})

	it('validates every batch item before the first forward pass', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const calls = { count: 0 }
		const lens = createEmbedBackboneLens(backbone, { calls })
		const embedder = new InferEmbedder({ backbone: lens })
		const before = recording.multiplies.count

		const emptyTail = await embedder.embed(['hello', '']).catch((caught: unknown) => caught)
		expect(isVectorError(emptyTail)).toBe(true)
		expect(emptyTail).toMatchObject({ code: 'ARGUMENT', context: { index: 1 } })

		const overLimit = await embedder
			.embed(['hello', 'a'.repeat(backbone.limit + 1)])
			.catch((caught: unknown) => caught)
		expect(isVectorError(overLimit)).toBe(true)
		expect(overLimit).toMatchObject({ code: 'ARGUMENT', context: { index: 1 } })

		const overBytes = await embedder
			.embed(['hello', 'x'.repeat(backbone.limit * backbone.tokenizer.span + 1)])
			.catch((caught: unknown) => caught)
		expect(isVectorError(overBytes)).toBe(true)
		expect(overBytes).toMatchObject({ code: 'ARGUMENT', context: { index: 1 } })

		expect(calls.count).toBe(0)
		expect(recording.multiplies.count).toBe(before)
	})

	it('wraps tokenizer throws into VectorError ARGUMENT', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const lens = createEmbedBackboneLens(backbone, { encodeThrows: new Error('bad token') })
		const embedder = new InferEmbedder({ backbone: lens })
		const caught = await embedder.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(caught)).toBe(true)
		expect(caught).toMatchObject({ code: 'ARGUMENT', context: { index: 0 } })
	})

	it('detects pre-await adapt/section drift and post-await drift with MISMATCH', async () => {
		const adapter = requireValue(held.adapter, 'the adapter')
		const patch = requireValue(held.patch, 'the patch')

		const adaptBase = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => adaptBase.destroy())
		const adaptEmbedder = new InferEmbedder({ backbone: adaptBase })
		await adaptBase.adapt?.(adapter)
		const adaptDrift = await adaptEmbedder.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(adaptDrift)).toBe(true)
		expect(adaptDrift).toMatchObject({ code: 'MISMATCH' })

		const patchBase = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => patchBase.destroy())
		const patchEmbedder = new InferEmbedder({ backbone: patchBase })
		await patchBase.section?.(patch)
		const patchDrift = await patchEmbedder.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(patchDrift)).toBe(true)
		expect(patchDrift).toMatchObject({ code: 'MISMATCH' })

		const raceBase = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => raceBase.destroy())
		const raceLens = createEmbedBackboneLens(raceBase, { adaptAfter: adapter })
		const raceEmbedder = new InferEmbedder({ backbone: raceLens })
		const raceDrift = await raceEmbedder.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(raceDrift)).toBe(true)
		expect(raceDrift).toMatchObject({ code: 'MISMATCH' })
	})

	it('serves concurrent calls through BackbonePool and maps DESTROYED, ABORT, and EMBED errors', async () => {
		const pool = await createBackbonePool({
			size: 2,
			create: () =>
				createBackbone(new MemorySource(BASE), {
					executor: createSerialExecutor(),
					strict: true,
					limit: 16,
				}),
		})
		const pooled = createInferEmbedder({ backbone: pool })
		const [left, right] = await Promise.all([pooled.embed(['hello']), pooled.embed(['hello'])])
		expect(Array.from(requireValue(left[0], 'left[0]'))).toStrictEqual(
			Array.from(requireValue(right[0], 'right[0]')),
		)
		const aborted = await pooled
			.embed(['hello'], { signal: AbortSignal.abort() })
			.catch((error: unknown) => error)
		expect(isVectorError(aborted)).toBe(true)
		expect(aborted).toMatchObject({ code: 'ABORT' })

		await pool.destroy()
		const destroyed = await pooled.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(destroyed)).toBe(true)
		expect(destroyed).toMatchObject({ code: 'DESTROYED' })

		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const failing = new InferEmbedder({
			backbone: createEmbedBackboneLens(backbone, { throwError: new Error('boom') }),
		})
		const embedErr = await failing.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(embedErr)).toBe(true)
		expect(embedErr).toMatchObject({ code: 'EMBED' })
	})

	it.for(FEATURE_FAULTS)('rejects %s feature vectors with EMBED', async ([, fault]) => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const faulty = new InferEmbedder({
			backbone: createEmbedBackboneLens(backbone, { fault }),
		})
		const caught = await faulty.embed(['hello']).catch((error: unknown) => error)
		expect(isVectorError(caught)).toBe(true)
		expect(caught).toMatchObject({ code: 'EMBED' })
	})

	it('canonicalizes -0 coordinates to +0 without L2 normalizing', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const negZero = new InferEmbedder({
			backbone: createEmbedBackboneLens(backbone, { fault: 'negativeZero' }),
		})
		const [cleaned] = await negZero.embed(['hello'])
		expect(Object.is(cleaned?.[0], 0)).toBe(true)
	})

	it('rejects non-string inputs and invalid purpose values with VectorError ARGUMENT', async () => {
		const backbone = requireValue(held.backbone, 'the embedder backbone')
		const embedder = new InferEmbedder({ backbone })
		const badInput = await Promise.resolve()
			.then(() => Reflect.apply(embedder.embed, embedder, [['hello', 42]]))
			.catch((error: unknown) => error)
		expect(isVectorError(badInput)).toBe(true)
		expect(badInput).toMatchObject({ code: 'ARGUMENT', context: { field: 'inputs' } })

		const badPurpose = await Promise.resolve()
			.then(() => Reflect.apply(embedder.embed, embedder, [['hello'], { purpose: 'rerank' }]))
			.catch((error: unknown) => error)
		expect(isVectorError(badPurpose)).toBe(true)
		expect(badPurpose).toMatchObject({ code: 'ARGUMENT', context: { field: 'purpose' } })
	})
})
