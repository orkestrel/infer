import { captureError, createRecorder } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import {
	alignOffset,
	computeDrafterLayout,
	computeMemoryLayout,
	computePassStateLayout,
	createBackbone,
	createGraphicsDrafter,
	createSampler,
	digestBytes,
	FORWARD_CHUNK,
	GraphicsDrafter,
	isInferError,
	MEMORY_PAGE,
	MemorySource,
	planPasses,
	readDeviceLimits,
	readDrafterArchitecture,
	readGGUFHeader,
	SerialExecutor,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDrafterStates,
	buildTinyDrafterFile,
	buildTinyHybridBase,
	createMockGraphicsDevice,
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

	it('splits cache buffers from Buffer 0, computes dynamic embedding and unroll indices across rotary spill, and compiles ropeCache.slot and attend.slotDecode', async () => {
		const draft = buildTinyDrafterFile()
		const header = readGGUFHeader(draft)
		const architecture = readDrafterArchitecture(header.metadata)
		const limit = 256
		const weights = computeDrafterLayout(architecture, limit, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const digest = await digestBytes(draft)
		const base = await digestBytes(buildTinyHybridBase())
		const stateLayout = computePassStateLayout(architecture, limit)
		const monoLayout = computeMemoryLayout(architecture, limit)
		expect(stateLayout.length).toBeLessThan(monoLayout.weights)

		// Case 1: Built-in embedding, inline rotary, !strict -> [state(0), weights(1), cache(2), unroll(3)]
		const inlineMock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 26,
			maxStorageBufferBindingSize: 2 ** 26,
		})
		const inlineDrafter: GraphicsDrafter = Reflect.construct(GraphicsDrafter, [
			inlineMock.device,
			{
				context: { memory, strict: false, architecture, limit },
				weights,
				digest,
				base,
				count: 2,
			},
		])
		const states = buildDrafterStates(3, architecture.dimension, 19)
		const proposedInline = await inlineDrafter.propose([1, 2, 3, 4], states)
		expect(proposedInline).toHaveLength(2)
		expect(inlineMock.buffers[0]?.size).toBe(stateLayout.length)
		// Buffer 2 is cache slice, Buffer 3 is unroll buffer
		expect(inlineMock.buffers[2]?.size).toBe(8 * limit * architecture.groups * architecture.head)
		expect(inlineMock.buffers[3]?.size).toBe(16)
		expect(inlineMock.boundIds.has(2)).toBe(true)
		expect(inlineMock.boundIds.has(3)).toBe(true)
		expect(inlineMock.compiled).toContain('ropeCache.slot')
		expect(inlineMock.compiled).toContain('attend.slotDecode')
		for (const entry of inlineMock.bindEntries) {
			expect(entry.offset % 256).toBe(0)
			expect(entry.size).toBeLessThanOrEqual(2 ** 26)
			expect(entry.offset + entry.size).toBeLessThanOrEqual(entry.bufferSize)
		}
		await inlineDrafter.destroy()
		expect(inlineMock.buffers.slice(0, 4).every((buf) => buf.destroyed)).toBe(true)

		// Case 2: Shared borrowed GPU embedding + spilled rotary -> [state(0), weights(1), rotarySpill(2), cache(3), borrowedEmb, unroll(4)]
		const spillCtxLimit = 8
		const spillWeights = computeDrafterLayout(architecture, spillCtxLimit, header.tensors)
		const spillPages = Math.ceil(spillWeights.length / MEMORY_PAGE)
		const spillMemory = new WebAssembly.Memory({ initial: spillPages, maximum: spillPages })
		const spillStateLayout = computePassStateLayout(architecture, spillCtxLimit)
		const spillMonoLayout = computeMemoryLayout(architecture, spillCtxLimit)
		const weightSpan = spillWeights.length - spillMonoLayout.weights
		const tailAligned = alignOffset(weightSpan, 256)
		const rotaryBytes = 4 * spillCtxLimit * architecture.rotary
		const cacheBytes = 8 * spillCtxLimit * architecture.groups * architecture.head
		// Pick maxBufferSize >= max(weightSpan, rotaryBytes, cacheBytes, spillStateLayout.length) and < tailAligned + rotaryBytes so rotary spills!
		const spillLimit = Math.max(
			spillStateLayout.length,
			cacheBytes,
			rotaryBytes,
			alignOffset(weightSpan, 4),
		)
		expect(spillLimit).toBeLessThan(tailAligned + rotaryBytes)
		const spillMock = createMockGraphicsDevice({
			maxBufferSize: spillLimit,
			maxStorageBufferBindingSize: spillLimit,
		})
		const spillPlan = planPasses({
			architecture,
			weights: spillWeights,
			limit: spillCtxLimit,
			limits: readDeviceLimits(spillMock.limits),
			count: 1,
			past: 0,
			depth: 1,
		})
		expect(spillPlan.banks).toHaveLength(1)
		expect(spillPlan.rotary).toStrictEqual({ buffer: 2, offset: 0, size: rotaryBytes })
		expect(spillPlan.caches.blocks[0]?.buffer).toBe(3)
		const borrowedDestroy = createRecorder()
		const borrowedBuffer = {
			id: 999,
			size: spillLimit,
			usage: WGSL_USAGE.storage | WGSL_USAGE.destination | WGSL_USAGE.source,
			destroy: borrowedDestroy.handler,
		}
		const spillDrafter: GraphicsDrafter = Reflect.construct(GraphicsDrafter, [
			spillMock.device,
			{
				context: { memory: spillMemory, strict: false, architecture, limit: spillCtxLimit },
				weights: spillWeights,
				digest,
				base,
				count: 2,
				embedding: {
					embedding: { ...spillWeights.embedding, offset: 0 },
					graphics: {
						device: spillMock.device,
						buffer: borrowedBuffer,
						offset: 0,
						ready: Promise.resolve(),
						check: stageNothing,
					},
					check: stageNothing,
				},
			},
		])
		const proposedSpill = await spillDrafter.propose([1, 2, 3, 4], states)
		expect(proposedSpill).toHaveLength(2)
		// Buffer 0=state, 1=weights, 2=rotarySpill, 3=cache, 4=unroll; borrowedBuffer(999) bound dynamically!
		expect(spillMock.buffers[0]?.size).toBe(spillStateLayout.length)
		expect(spillMock.buffers[2]?.size).toBe(rotaryBytes)
		expect(spillMock.buffers[3]?.size).toBe(cacheBytes)
		expect(spillMock.buffers[4]?.size).toBe(16)
		expect(spillMock.boundIds.has(2)).toBe(true)
		expect(spillMock.boundIds.has(3)).toBe(true)
		expect(spillMock.boundIds.has(4)).toBe(true)
		expect(spillMock.boundIds.has(999)).toBe(true)
		expect(spillMock.compiled).toContain('ropeCache.slot')
		expect(spillMock.compiled).toContain('attend.slotDecode')
		for (const entry of spillMock.bindEntries) {
			expect(entry.offset % 256).toBe(0)
			expect(entry.size).toBeLessThanOrEqual(spillLimit)
			expect(entry.offset + entry.size).toBeLessThanOrEqual(entry.bufferSize)
		}
		const coupledSpill = await spillDrafter.draft?.(
			[4, 3, 2, 1],
			states,
			createSampler({ temperature: 0 }),
		)
		expect(coupledSpill).toHaveLength(2)
		await spillDrafter.destroy()
		expect(spillMock.buffers.slice(0, 5).every((buf) => buf.destroyed)).toBe(true)
		expect(borrowedDestroy.count).toBe(0)

		// Case 3: CPU-memory fallback SharedEmbedding (`!graphics`) allocates owned GPU buffer at `#buffers.length`
		// and destroys it on `destroy()`. Note `Buffer 4` = unroll (size 16), `Buffer 5` = owned fallback embedding.
		const cpuEmbMock = createMockGraphicsDevice({
			maxBufferSize: spillLimit,
			maxStorageBufferBindingSize: spillLimit,
		})
		const cpuEmbDrafter: GraphicsDrafter = Reflect.construct(GraphicsDrafter, [
			cpuEmbMock.device,
			{
				context: { memory: spillMemory, strict: false, architecture, limit: spillCtxLimit },
				weights: spillWeights,
				digest,
				base,
				count: 2,
				embedding: {
					embedding: { ...spillWeights.embedding, offset: spillMonoLayout.weights },
					context: { memory: spillMemory, architecture, limit: spillCtxLimit },
					check: stageNothing,
				},
			},
		])
		const proposedCpuEmb = await cpuEmbDrafter.propose([1, 2, 3, 4], states)
		expect(proposedCpuEmb).toHaveLength(2)
		expect(cpuEmbMock.buffers[4]?.size).toBe(16)
		expect(cpuEmbMock.buffers[5]?.size).toBeGreaterThan(16)
		expect(cpuEmbMock.boundIds.has(4)).toBe(true)
		expect(cpuEmbMock.boundIds.has(5)).toBe(true)
		await cpuEmbDrafter.destroy()
		expect(cpuEmbMock.buffers.slice(0, 6).every((buf) => buf.destroyed)).toBe(true)
	})
})
