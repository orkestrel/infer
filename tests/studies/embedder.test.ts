import { requireValue } from '@orkestrel/test'
import { computeCosineSimilarity, createVectorStore, isVectorError } from '@orkestrel/vector'
import {
	Adapter,
	createBackbone,
	createBackbonePool,
	createInferEmbedder,
	createSerialExecutor,
	MemorySource,
	renderInferEmbedRevision,
	Section,
} from '@src/core'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildSectionEntry,
	buildTinyBase,
	createEmbedBackboneLens,
	createRecordingExecutor,
	TINY_ARCHITECTURE,
} from '../setup.js'

const BASE = buildTinyBase()
const LOCAL_MODEL_PATH = process.env['INFER_EMBED_STUDY_MODEL']
const HAS_LOCAL_MODEL = LOCAL_MODEL_PATH !== undefined && existsSync(LOCAL_MODEL_PATH)

const CLUSTER_DOCUMENTS: ReadonlyArray<{ readonly id: string; readonly content: string }> = [
	{ id: 'billing-1', content: 'refund order invoice payment' },
	{ id: 'billing-2', content: 'refund order invoice payment' },
	{ id: 'shipping-1', content: 'parcel delivery carrier tracking' },
	{ id: 'auth-1', content: 'password token session login' },
]

describe('InferEmbedder + VectorStore retrieval study', () => {
	it('reproduces bit-exact vectors across repeated and interleaved calls using Object.is', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const embedder = createInferEmbedder({ backbone })

		const first = await embedder.embed(['hello world', 'refund order', 'hello world'])
		const interleaved = await embedder.embed(['refund order', 'hello world'])
		const firstA = requireValue(first[0], 'first[0]')
		const firstB = requireValue(first[1], 'first[1]')
		const thirdA = requireValue(first[2], 'first[2]')
		const secondB = requireValue(interleaved[0], 'interleaved[0]')
		const secondA = requireValue(interleaved[1], 'interleaved[1]')

		expect(firstA.length).toBe(backbone.architecture.dimension)
		expect(firstA).not.toBe(thirdA)
		expect(firstA).not.toBe(secondA)
		expect(Array.from(firstA).every((value, index) => Object.is(value, thirdA[index]))).toBe(true)
		expect(Array.from(firstA).every((value, index) => Object.is(value, secondA[index]))).toBe(true)
		expect(Array.from(firstB).every((value, index) => Object.is(value, secondB[index]))).toBe(true)

		firstA[0] = 999
		const [replayed] = await embedder.embed(['hello world'])
		const replayedA = requireValue(replayed, 'replayed[0]')
		expect(Array.from(replayedA).every((value, index) => Object.is(value, secondA[index]))).toBe(
			true,
		)
	})

	it('separates layer depths by both revision identity and cosine similarity', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const deep = createInferEmbedder({ backbone, depth: backbone.architecture.layers })
		const shallow = createInferEmbedder({ backbone, depth: 1 })

		expect(shallow.model.revision).not.toBe(deep.model.revision)
		expect(shallow.model.revision).toBe(renderInferEmbedRevision(backbone, 1))
		expect(deep.model.revision).toBe(
			renderInferEmbedRevision(backbone, backbone.architecture.layers),
		)

		const [[shallowVec], [deepVec]] = await Promise.all([
			shallow.embed(['refund order invoice']),
			deep.embed(['refund order invoice']),
		])
		const cosine = computeCosineSimilarity(
			requireValue(shallowVec, 'shallowVec'),
			requireValue(deepVec, 'deepVec'),
		)
		expect(Number.isFinite(cosine)).toBe(true)
		expect(cosine).toBeLessThan(1)
	})

	it('propagates VectorError MISMATCH on adapt() and section() drift through VectorStore', async () => {
		const adaptBackbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => adaptBackbone.destroy())
		const adaptStore = createVectorStore(createInferEmbedder({ backbone: adaptBackbone }), {
			metric: 'cosine',
		})
		onTestFinished(() => adaptStore.destroy())
		await adaptStore.open()
		await adaptStore.set({ id: 'doc-1', content: 'refund order' })

		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: adaptBackbone.digest,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')],
		})
		await adaptBackbone.adapt?.(adapter.scaled(0.5))
		const adaptMismatch = await adaptStore
			.search({ text: 'refund order' }, { mode: 'vector' })
			.catch((caught: unknown) => caught)
		expect(isVectorError(adaptMismatch)).toBe(true)
		expect(adaptMismatch).toMatchObject({ code: 'MISMATCH' })

		const patchBackbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => patchBackbone.destroy())
		const patchStore = createVectorStore(createInferEmbedder({ backbone: patchBackbone }), {
			metric: 'cosine',
		})
		onTestFinished(() => patchStore.destroy())
		await patchStore.open()

		const patch = new Section({
			digest: 'b'.repeat(64),
			family: 'llama',
			base: patchBackbone.digest,
			entries: [buildSectionEntry(patchBackbone.architecture, 'output_norm')],
		})
		await patchBackbone.section?.(patch)
		const patchMismatch = await patchStore
			.set({ id: 'doc-2', content: 'shipping tracking' })
			.catch((caught: unknown) => caught)
		expect(isVectorError(patchMismatch)).toBe(true)
		expect(patchMismatch).toMatchObject({ code: 'MISMATCH' })
	})

	it('achieves Recall@1 and deterministic tie-breaks over concurrent BackbonePool retrieval', async () => {
		const pool = await createBackbonePool({
			size: 2,
			create: () =>
				createBackbone(new MemorySource(BASE), {
					executor: createSerialExecutor(),
					strict: true,
					limit: 64,
				}),
		})
		const store = createVectorStore(createInferEmbedder({ backbone: pool }), { metric: 'cosine' })
		onTestFinished(async () => {
			await store.destroy()
			await pool.destroy()
		})
		await store.open()
		await Promise.all(CLUSTER_DOCUMENTS.map((document) => store.set(document)))

		const [billing, shipping, auth] = await Promise.all([
			store.search({ text: 'refund order invoice payment' }, { mode: 'vector', limit: 2 }),
			store.search({ text: 'parcel delivery carrier tracking' }, { mode: 'vector', limit: 1 }),
			store.search({ text: 'password token session login' }, { mode: 'vector', limit: 1 }),
		])

		expect(billing.map((match) => match.id)).toStrictEqual(['billing-1', 'billing-2'])
		expect(shipping[0]?.id).toBe('shipping-1')
		expect(auth[0]?.id).toBe('auth-1')
		expect(billing[0]?.score).toBe(billing[1]?.score)
	})

	it('rejects invalid tail items before forwarding and canonicalizes -0 without normalizing', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const calls = { count: 0 }
		const guarded = createInferEmbedder({
			backbone: createEmbedBackboneLens(backbone, { calls }),
		})
		const before = recording.multiplies.count
		const emptyTail = await guarded.embed(['refund order', '']).catch((caught: unknown) => caught)
		const overTail = await guarded
			.embed(['refund order', 'x'.repeat(backbone.limit + 1)])
			.catch((caught: unknown) => caught)
		expect(isVectorError(emptyTail) && emptyTail.code).toBe('ARGUMENT')
		expect(isVectorError(overTail) && overTail.code).toBe('ARGUMENT')
		expect(calls.count).toBe(0)
		expect(recording.multiplies.count).toBe(before)

		const negZero = createInferEmbedder({
			backbone: createEmbedBackboneLens(backbone, { fault: 'negativeZero' }),
		})
		const [vector] = await negZero.embed(['refund order'])
		const cleaned = requireValue(vector, 'cleaned vector')
		expect(Object.is(cleaned[0], 0)).toBe(true)
		const normSq = Array.from(cleaned).reduce((sum, value) => sum + value * value, 0)
		expect(Math.abs(Math.sqrt(normSq) - 1)).toBeGreaterThan(1e-3)
	})

	it.skipIf(!HAS_LOCAL_MODEL)(
		'runs optional local GGUF embedding probe when INFER_EMBED_STUDY_MODEL is set',
		async () => {
			const modelPath = requireValue(LOCAL_MODEL_PATH, 'INFER_EMBED_STUDY_MODEL')
			expect(modelPath.toLowerCase()).not.toContain('seals')
			const file = await readFile(modelPath)
			const bytes = new Uint8Array(file.buffer, file.byteOffset, file.byteLength)
			const backbone = await createBackbone(new MemorySource(bytes), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 64,
			})
			onTestFinished(() => backbone.destroy())
			const embedder = createInferEmbedder({ backbone })
			const [first, second] = await embedder.embed(['refund my order', 'refund my order'])
			const left = requireValue(first, 'first local vector')
			const right = requireValue(second, 'second local vector')
			expect(left.length).toBe(backbone.architecture.dimension)
			expect(Array.from(left).every((value, index) => Object.is(value, right[index]))).toBe(true)
		},
	)
})
