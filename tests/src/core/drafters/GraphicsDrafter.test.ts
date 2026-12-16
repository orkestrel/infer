import { captureError, createRecorder } from '@orkestrel/test'
import {
	computeDrafterLayout,
	createBackbone,
	createGraphicsDrafter,
	createSampler,
	digestBytes,
	FORWARD_CHUNK,
	GraphicsDrafter,
	isInferError,
	MEMORY_PAGE,
	MemorySource,
	readDrafterArchitecture,
	readGGUFHeader,
	SerialExecutor,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDrafterStates,
	buildTinyDrafterFile,
	buildTinyHybridBase,
	stageNothing,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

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

	it('chunks missing prefixes longer than FORWARD_CHUNK in propose and draft on a mock GPUDevice without overflowing state scratch', async () => {
		const draft = buildTinyDrafterFile()
		const header = readGGUFHeader(draft)
		const architecture = readDrafterArchitecture(header.metadata)
		const limit = FORWARD_CHUNK + 64
		const weights = computeDrafterLayout(architecture, limit, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const context = { memory, strict: true, architecture, limit }
		const digest = await digestBytes(draft)
		const base = await digestBytes(buildTinyHybridBase())

		const tokenWriteBytes: number[] = []
		const readSizes: number[] = []
		const writes = createRecorder()
		const limits = {
			maxBufferSize: 2 ** 30,
			maxStorageBufferBindingSize: 2 ** 30,
			maxStorageBuffersPerShaderStage: 8,
			minStorageBufferOffsetAlignment: 256,
			minUniformBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const device = Object.assign(
			{
				limits,
				features: new Set<string>(),
				lost: new Promise<never>(stageNothing),
				queue: {
					writeBuffer: (
						_buffer: unknown,
						_offset: number,
						data: ArrayBufferView | ArrayBuffer,
						_dataOffset?: number,
						size?: number,
					) => {
						writes.handler(data)
						if (data instanceof Uint32Array) {
							tokenWriteBytes.push(size ?? data.byteLength)
						}
					},
					submit: () => undefined,
					onSubmittedWorkDone: async () => undefined,
				},
				pushErrorScope: () => undefined,
				destroy: () => undefined,
			},
			{
				createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
					size: descriptor.size,
					usage: descriptor.usage,
					destroy: () => undefined,
					mapAsync: async () => undefined,
					getMappedRange: () => {
						readSizes.push(descriptor.size)
						return new ArrayBuffer(descriptor.size)
					},
					unmap: () => undefined,
				}),
				createBindGroupLayout: () => ({}),
				createBindGroup: () => ({}),
				createPipelineLayout: () => ({}),
				createShaderModule: () => ({
					getCompilationInfo: async () => ({ messages: [] }),
				}),
				createComputePipelineAsync: async () => ({}),
				createCommandEncoder: () => ({
					clearBuffer: () => undefined,
					copyBufferToBuffer: () => undefined,
					beginComputePass: () => ({
						setPipeline: () => undefined,
						setBindGroup: () => undefined,
						dispatchWorkgroups: () => undefined,
						end: () => undefined,
					}),
					finish: () => ({}),
				}),
				popErrorScope: async () => null,
			},
		)

		const drafter: GraphicsDrafter = Reflect.construct(GraphicsDrafter, [
			device,
			{ context, weights, digest, base, count: 2 },
		])
		onTestFinished(() => drafter.destroy())

		const promptLength = FORWARD_CHUNK + 24
		const tokens = Array.from(
			{ length: promptLength },
			(_, i) => (i * 13 + 1) % TINY_HYBRID_ARCHITECTURE.vocabulary,
		)
		const states = buildDrafterStates(tokens.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 37)

		const proposed = await drafter.propose(tokens, states)
		expect(proposed).toHaveLength(2)
		expect(tokenWriteBytes).toStrictEqual([4 * FORWARD_CHUNK, 4 * 24])
		expect(readSizes).toHaveLength(1)
		expect(readSizes[0]).toBeGreaterThanOrEqual(16)

		tokenWriteBytes.length = 0
		readSizes.length = 0
		const reversedTokens = [...tokens].reverse()
		const coupled = drafter.draft?.(reversedTokens, states, createSampler({ temperature: 0 }))
		const proposals = await coupled
		expect(proposals).toHaveLength(2)
		expect(tokenWriteBytes).toStrictEqual([4 * FORWARD_CHUNK, 4 * 24, 4])
	})
})
