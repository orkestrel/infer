import { captureError } from '@orkestrel/test'
import {
	computeDrafterLayout,
	createBackbone,
	createGraphicsDrafter,
	digestBytes,
	GraphicsDrafter,
	isInferError,
	MemorySource,
	readDrafterArchitecture,
	readGGUFHeader,
	SerialExecutor,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyDrafterFile, buildTinyHybridBase, TINY_HYBRID_LIMIT } from '../../../setup.js'

describe('GraphicsDrafter', () => {
	it('refuses a mismatched options.device, invalid count, and short memory in the constructor with ARGUMENT', async () => {
		const draft = buildTinyDrafterFile()
		const header = readGGUFHeader(draft)
		const architecture = readDrafterArchitecture(header.metadata)
		const weights = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors)
		const pages = Math.ceil(weights.length / 65_536)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const context = { memory, strict: true, architecture, limit: TINY_HYBRID_LIMIT }
		const digest = await digestBytes(draft)
		const base = await digestBytes(buildTinyHybridBase())

		const mismatch = captureError(() =>
			Reflect.construct(GraphicsDrafter, [
				{},
				{ context, weights, digest, base, count: 2, device: {} },
			]),
		)
		expect(mismatch).toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })

		for (const count of [0, -1, 1.5, Number.NaN]) {
			const badCount = captureError(() =>
				Reflect.construct(GraphicsDrafter, [undefined, { context, weights, digest, base, count }]),
			)
			expect(badCount).toMatchObject({ code: 'ARGUMENT', context: { count } })
		}

		const shortMemory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const shortError = captureError(() =>
			Reflect.construct(GraphicsDrafter, [
				undefined,
				{
					context: { ...context, memory: shortMemory },
					weights,
					digest,
					base,
					count: 2,
				},
			]),
		)
		expect(shortError).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes: shortMemory.buffer.byteLength, needed: weights.length },
		})

		const admittedToDevice = captureError(() =>
			Reflect.construct(GraphicsDrafter, [undefined, { context, weights, digest, base, count: 2 }]),
		)
		expect(admittedToDevice).toBeInstanceOf(TypeError)
		expect(isInferError(admittedToDevice)).toBe(false)
	})

	it('rejects invalid count with ARGUMENT, aborted signal with ABORT, and missing navigator.gpu with HOST from createGraphicsDrafter', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const source = new MemorySource(buildTinyDrafterFile())

		await expect(createGraphicsDrafter(source, { backbone, count: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { count: 0 },
		})

		await expect(
			createGraphicsDrafter(source, {
				backbone,
				count: 2,
				signal: AbortSignal.abort(new Error('stop')),
			}),
		).rejects.toMatchObject({ code: 'ABORT' })

		await expect(createGraphicsDrafter(source, { backbone, count: 2 })).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	})
})
