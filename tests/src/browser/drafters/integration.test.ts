import { requireValue } from '@orkestrel/test'
import {
	alignOffset,
	Backbone,
	buildGGUF,
	computeDrafterLayout,
	computeTensorBytes,
	createBackbone,
	createDrafter,
	createGraphicsDrafter,
	createGraphicsForward,
	createPassBuffer,
	createSampler,
	createSerialExecutor,
	digestBytes,
	GGUF_ALIGNMENT,
	GraphicsDrafter,
	isInferError,
	MEMORY_PAGE,
	MemorySource,
	readDrafterArchitecture,
	readGGUFHeader,
	readSharedEmbedding,
	widenTensor,
	writeDrafterWeights,
	writeSharedEmbedding,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDrafterStates,
	buildTinyDrafterFile,
	buildTinyHybridBase,
	buildTinyInlineDrafterBundle,
	collectDrafterGeneration,
	createBackboneOptions,
	createTrackingSource,
	DRAFTER_PROMPT,
	pickGraphicsForwardInput,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'
import { openPassDevice, recordDevice } from '../../../setupBrowser.js'

const TOKENS: readonly number[] = [72, 101, 108, 108, 111, 33, 7]

describe('GraphicsDrafter', { timeout: 120_000 }, () => {
	it('matches CPU Drafter proposals on both Q8_0 and F32 draft projections across strict modes, counts, and states', async () => {
		const q8Draft = buildTinyDrafterFile()
		const header = readGGUFHeader(q8Draft)
		const chunks: Uint8Array[] = []
		const records = header.tensors.reduce<
			ReadonlyArray<ReturnType<typeof readGGUFHeader>['tensors'][number]>
		>((placed, tensor) => {
			const raw = q8Draft.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + computeTensorBytes(tensor),
			)
			const widened =
				tensor.name.endsWith('nextn.eh_proj.weight') && tensor.format !== 'F32'
					? new Uint8Array(widenTensor(raw, tensor.format).buffer)
					: raw
			const format = tensor.name.endsWith('nextn.eh_proj.weight') ? 'F32' : tensor.format
			const prior = placed.at(-1)
			const offset =
				prior === undefined
					? 0
					: alignOffset(prior.offset + computeTensorBytes(prior), GGUF_ALIGNMENT)
			const gap = prior === undefined ? 0 : offset - (prior.offset + computeTensorBytes(prior))
			if (gap > 0) chunks.push(new Uint8Array(gap))
			chunks.push(widened)
			return [...placed, { ...tensor, format, offset }]
		}, [])
		const f32Data = new Uint8Array(chunks.reduce((sum, part) => sum + part.byteLength, 0))
		chunks.reduce((cursor, part) => {
			f32Data.set(part, cursor)
			return cursor + part.byteLength
		}, 0)
		const f32Draft = buildGGUF(header.metadata, records, f32Data)
		const baseBytes = buildTinyHybridBase()
		const { dimension } = TINY_HYBRID_ARCHITECTURE

		for (const [label, draftBytes] of [
			['Q8_0', q8Draft],
			['F32', f32Draft],
		] as const) {
			for (const strict of [true, false]) {
				const backbone = await createBackbone(new MemorySource(baseBytes), {
					executor: createSerialExecutor(),
					strict,
					limit: TINY_HYBRID_LIMIT,
				})
				onTestFinished(() => backbone.destroy())

				for (const count of [1, 2, 4]) {
					const cpu = await createDrafter(new MemorySource(draftBytes), {
						backbone,
						executor: createSerialExecutor(),
						count,
					})
					onTestFinished(() => cpu.destroy())

					const gpu = await createGraphicsDrafter(new MemorySource(draftBytes), {
						backbone,
						count,
					})
					onTestFinished(() => gpu.destroy())

					const zeros = Array.from({ length: TOKENS.length - 1 }, () => new Float32Array(dimension))
					const drawn = buildDrafterStates(TOKENS.length - 1, dimension, 5)
					for (const states of [zeros, drawn]) {
						const expected = await cpu.propose(TOKENS, states)
						const actual = await gpu.propose(TOKENS, states)
						expect(actual, `${label} strict=${strict} count=${count}`).toStrictEqual(expected)
					}
				}
			}
		}
	})

	it('reuses and shrinks prefix caches identically to CPU Drafter with zero steady-state GPU allocations', async () => {
		const draftBytes = buildTinyDrafterFile()
		const digest = await digestBytes(draftBytes)
		const header = readGGUFHeader(draftBytes)
		const architecture = readDrafterArchitecture(header.metadata)
		const weights = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors)
		const pages = Math.ceil(weights.length / 65_536)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		writeDrafterWeights(memory, draftBytes, header, weights)
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())

		const cpu = await createDrafter(new MemorySource(draftBytes), {
			backbone,
			executor: createSerialExecutor(),
			count: 3,
		})
		onTestFinished(() => cpu.destroy())

		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const record = recordDevice(opened.device)
		const gpu = new GraphicsDrafter(opened.device, {
			context: { memory, strict: true, architecture, limit: TINY_HYBRID_LIMIT },
			weights,
			digest,
			base: backbone.digest,
			count: 3,
		})
		onTestFinished(() => gpu.destroy())

		const states = buildDrafterStates(TOKENS.length + 2, architecture.dimension, 17)
		expect(await gpu.propose(TOKENS, states.slice(0, TOKENS.length - 1))).toStrictEqual(
			await cpu.propose(TOKENS, states.slice(0, TOKENS.length - 1)),
		)
		const steady = [record.buffers.count, record.groups.count, record.pipelines.count]

		for (const tokens of [TOKENS.slice(0, 3), [...TOKENS, 9, 9], [1, 2, 3, 4], TOKENS, TOKENS]) {
			const fed = states.slice(0, tokens.length - 1)
			expect(await gpu.propose(tokens, fed)).toStrictEqual(await cpu.propose(tokens, fed))
		}
		expect([record.buffers.count, record.groups.count, record.pipelines.count]).toStrictEqual(
			steady,
		)

		const longer = [...TOKENS, 9]
		const mutable = buildDrafterStates(longer.length - 1, architecture.dimension, 21)
		await gpu.propose(TOKENS, mutable.slice(0, -1))
		await cpu.propose(TOKENS, mutable.slice(0, -1))
		requireValue(mutable[2], 'the third state').fill(0.25)
		expect(await gpu.propose(longer, mutable)).toStrictEqual(await cpu.propose(longer, mutable))

		const fifth = requireValue(mutable[4], 'the fifth state')
		const changed = [...mutable.slice(0, 4), fifth.map((value) => value + 1), ...mutable.slice(5)]
		expect(await gpu.propose(longer, changed)).toStrictEqual(await cpu.propose(longer, changed))
	})

	it('supports coupled draft sampling matching CPU Drafter and rejects unsupported samplers or bad arguments', async () => {
		const q8Draft = buildTinyDrafterFile()
		const f32Header = readGGUFHeader(q8Draft)
		const f32Chunks: Uint8Array[] = []
		const f32Records = f32Header.tensors.reduce<
			ReadonlyArray<ReturnType<typeof readGGUFHeader>['tensors'][number]>
		>((placed, tensor) => {
			const raw = q8Draft.subarray(
				f32Header.offset + tensor.offset,
				f32Header.offset + tensor.offset + computeTensorBytes(tensor),
			)
			const widened =
				tensor.format !== 'F32' ? new Uint8Array(widenTensor(raw, tensor.format).buffer) : raw
			const prior = placed.at(-1)
			const offset =
				prior === undefined
					? 0
					: alignOffset(prior.offset + computeTensorBytes(prior), GGUF_ALIGNMENT)
			const gap = prior === undefined ? 0 : offset - (prior.offset + computeTensorBytes(prior))
			if (gap > 0) f32Chunks.push(new Uint8Array(gap))
			f32Chunks.push(widened)
			return [...placed, { ...tensor, format: 'F32' as const, offset }]
		}, [])
		const f32Data = new Uint8Array(f32Chunks.reduce((sum, part) => sum + part.byteLength, 0))
		f32Chunks.reduce((cursor, part) => {
			f32Data.set(part, cursor)
			return cursor + part.byteLength
		}, 0)
		const f32Draft = buildGGUF(f32Header.metadata, f32Records, f32Data)
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())

		const states = buildDrafterStates(TOKENS.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 9)

		const cpuF32 = await createDrafter(new MemorySource(f32Draft), {
			backbone,
			executor: createSerialExecutor(),
			count: 3,
		})
		onTestFinished(() => cpuF32.destroy())
		const gpuF32 = await createGraphicsDrafter(new MemorySource(f32Draft), {
			backbone,
			count: 3,
		})
		onTestFinished(() => gpuF32.destroy())
		const cpuF32Draft = requireValue(cpuF32.draft?.bind(cpuF32), 'cpuF32.draft')
		const gpuF32Draft = requireValue(gpuF32.draft?.bind(gpuF32), 'gpuF32.draft')
		const expectedF32 = await cpuF32Draft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		const actualF32 = await gpuF32Draft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		expect(actualF32.map((entry) => entry.token)).toStrictEqual(
			expectedF32.map((entry) => entry.token),
		)
		for (const [index, entry] of actualF32.entries()) {
			const reference = requireValue(expectedF32[index], `expected F32 proposal ${index}`)
			expect(entry.distribution.ids).toStrictEqual(reference.distribution.ids)
			for (let pos = 0; pos < entry.distribution.ids.length; pos += 1) {
				expect(
					Math.abs(
						(entry.distribution.probabilities[pos] ?? 0) -
							(reference.distribution.probabilities[pos] ?? 0),
					),
				).toBeLessThan(1e-4)
			}
		}

		const cpu = await createDrafter(new MemorySource(q8Draft), {
			backbone,
			executor: createSerialExecutor(),
			count: 3,
		})
		onTestFinished(() => cpu.destroy())

		const gpu = await createGraphicsDrafter(new MemorySource(q8Draft), {
			backbone,
			count: 3,
		})
		onTestFinished(() => gpu.destroy())

		const cpuDraft = requireValue(cpu.draft?.bind(cpu), 'cpu.draft')
		const gpuDraft = requireValue(gpu.draft?.bind(gpu), 'gpu.draft')

		const expected = await cpuDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		const actual = await gpuDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		const actualSecond = await gpuDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.8, topK: 8, seed: 19 }),
		)
		expect(actual).toHaveLength(3)
		expect(actual.map((entry) => entry.token)).toStrictEqual(
			actualSecond.map((entry) => entry.token),
		)
		expect(actual.map((entry) => entry.token)).toStrictEqual(expected.map((entry) => entry.token))
		for (const [index, entry] of actual.entries()) {
			const reference = requireValue(expected[index], `expected proposal ${index}`)
			const repeated = requireValue(actualSecond[index], `repeated proposal ${index}`)
			expect(entry.distribution.ids).toStrictEqual(repeated.distribution.ids)
			const maxWarmDiff = Math.max(
				0,
				...Array.from(entry.distribution.probabilities, (p, pos) =>
					Math.abs(p - (repeated.distribution.probabilities[pos] ?? 0)),
				),
			)
			expect(maxWarmDiff).toBeLessThan(1e-4)
			expect(entry.distribution.ids).toContain(entry.token)
			expect(entry.distribution.probabilities.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 5)
			const refMap = new Map(
				Array.from(reference.distribution.ids, (id, pos) => [
					id,
					reference.distribution.probabilities[pos] ?? 0,
				]),
			)
			const shared = Array.from(entry.distribution.ids).filter((id) => refMap.has(id))
			expect(shared.length).toBeGreaterThanOrEqual(entry.distribution.ids.length - 1)
			// CPU Drafter quantizes activations to Q8_0 before Q8_0 matmuls while GPU reads f32 activations.
			const maxSharedDiff = Math.max(
				0,
				...Array.from(entry.distribution.ids, (id, pos) => {
					const refProb = refMap.get(id)
					return refProb === undefined
						? 0
						: Math.abs((entry.distribution.probabilities[pos] ?? 0) - refProb)
				}),
			)
			expect(maxSharedDiff).toBeLessThan(0.05)
		}

		await expect(gpuDraft(TOKENS, states, { seed: 1, sample: () => 0 })).rejects.toMatchObject({
			code: 'UNSUPPORTED',
		})
		await expect(gpu.propose([], [])).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { tokens: 0 },
		})
	})

	it('produces bit-identical tokens in Backbone.generate for greedy and coupled speculative decoding', async () => {
		const baseBytes = buildTinyHybridBase()
		const draftBytes = buildTinyDrafterFile()

		const plainOptions = await createBackboneOptions(baseBytes, TINY_HYBRID_LIMIT)
		const plainForward = await createGraphicsForward(pickGraphicsForwardInput(plainOptions))
		const plainBackbone = new Backbone({ ...plainOptions, forward: plainForward })
		onTestFinished(() => plainBackbone.destroy())

		const specOptions = await createBackboneOptions(baseBytes, TINY_HYBRID_LIMIT)
		const specForward = await createGraphicsForward(pickGraphicsForwardInput(specOptions))
		const specBackbone = new Backbone({ ...specOptions, forward: specForward })
		onTestFinished(() => specBackbone.destroy())

		const drafter = await createGraphicsDrafter(new MemorySource(draftBytes), {
			backbone: specBackbone,
			count: 3,
		})
		onTestFinished(() => drafter.destroy())

		const [greedyPlain] = await collectDrafterGeneration(
			plainBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		const [greedySpec] = await collectDrafterGeneration(
			specBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
				drafter,
			}),
		)
		expect(greedySpec).toStrictEqual(greedyPlain)

		const [coupledFirst, coupledMeta] = await collectDrafterGeneration(
			specBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0.7, topK: 8, seed: 23 }),
				drafter,
			}),
		)
		const [coupledSecond] = await collectDrafterGeneration(
			specBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0.7, topK: 8, seed: 23 }),
				drafter,
			}),
		)
		expect(coupledFirst).toHaveLength(6)
		expect(coupledFirst).toStrictEqual(coupledSecond)
		expect(coupledMeta.drafter?.generated ?? 0).toBeGreaterThan(0)
	})

	it('enforces AbortSignal, idempotent destroy, DESTROYED refusals, and keeps a borrowed device alive', async () => {
		const draftBytes = buildTinyDrafterFile()
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())

		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const drafter = await createGraphicsDrafter(new MemorySource(draftBytes), {
			backbone,
			count: 2,
			device: opened.device,
		})
		expect(drafter).toBeInstanceOf(GraphicsDrafter)
		expect([drafter.base, drafter.count]).toStrictEqual([backbone.digest, 2])
		expect(drafter.digest).toBe(await digestBytes(draftBytes))

		await expect(
			drafter.propose([1], [], AbortSignal.abort(new Error('stop'))),
		).rejects.toMatchObject({ code: 'ABORT' })

		const controller = new AbortController()
		const inFlight = drafter.propose([1, 2, 3], buildDrafterStates(2, 32, 3), controller.signal)
		controller.abort()
		const aborted = await inFlight.catch((error: unknown) => error)
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')

		const states = buildDrafterStates(2, 32, 4)
		expect(await drafter.propose([1, 2, 3], states)).toHaveLength(2)

		const pending = drafter.propose([1, 2, 3], states)
		await drafter.destroy()
		await drafter.destroy()
		const settled = await pending.catch((error: unknown) => error)
		expect(isInferError(settled) && settled.code).toBe('DESTROYED')
		await expect(drafter.propose([1], [])).rejects.toMatchObject({ code: 'DESTROYED' })

		const probe = createPassBuffer(opened.device, 16)
		probe.destroy()
		await opened.device.queue.onSubmittedWorkDone()
	})

	it('shares backbone GPU buffer 2 for inline combined MTP with 0-ULP parity, borrowed-device safety, and CPU-backbone fallback', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())

		const gpuBackbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			forward: (input, signal) =>
				createGraphicsForward(
					{ ...pickGraphicsForwardInput(input), device: opened.device },
					signal,
				),
		})
		onTestFinished(() => gpuBackbone.destroy())

		const standaloneGpu = await createGraphicsDrafter(new MemorySource(bundle.standalone), {
			backbone: gpuBackbone,
			count: 2,
			device: opened.device,
		})
		onTestFinished(() => standaloneGpu.destroy())

		const tracked = createTrackingSource(bundle.combined)
		const inlineGpu = await createGraphicsDrafter(tracked.source, {
			backbone: gpuBackbone,
			count: 2,
		})
		onTestFinished(() => inlineGpu.destroy())
		expect(tracked.reads.length).toBeLessThanOrEqual(20)

		const states = buildDrafterStates(TOKENS.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 19)
		const expectedProposals = await standaloneGpu.propose(TOKENS, states)
		expect(await inlineGpu.propose(TOKENS, states)).toStrictEqual(expectedProposals)

		const standaloneDraft = requireValue(
			standaloneGpu.draft?.bind(standaloneGpu),
			'standaloneGpu draft',
		)
		const inlineDraft = requireValue(inlineGpu.draft?.bind(inlineGpu), 'inlineGpu draft')
		const expectedCoupled = await standaloneDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.7, topK: 8, seed: 41 }),
		)
		const actualCoupled = await inlineDraft(
			TOKENS,
			states,
			createSampler({ temperature: 0.7, topK: 8, seed: 41 }),
		)
		expect(actualCoupled.map((item) => item.token)).toStrictEqual(
			expectedCoupled.map((item) => item.token),
		)

		const [plainTokens] = await collectDrafterGeneration(
			gpuBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		const [specTokens, specMeta] = await collectDrafterGeneration(
			gpuBackbone.generate(DRAFTER_PROMPT, {
				limit: 6,
				sampler: createSampler({ temperature: 0 }),
				drafter: inlineGpu,
			}),
		)
		expect(specTokens).toStrictEqual(plainTokens)
		expect(specMeta.drafter?.generated ?? 0).toBeGreaterThan(0)

		await inlineGpu.destroy()
		expect(await gpuBackbone.predict(TOKENS)).toHaveLength(TINY_HYBRID_ARCHITECTURE.vocabulary)

		const cpuBackbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => cpuBackbone.destroy())
		const crossDeviceGpu = await createGraphicsDrafter(new MemorySource(bundle.combined), {
			backbone: cpuBackbone,
			count: 2,
			device: opened.device,
		})
		onTestFinished(() => crossDeviceGpu.destroy())
		expect(await crossDeviceGpu.propose(TOKENS, states)).toStrictEqual(expectedProposals)

		const tempBackbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			forward: (input, signal) =>
				createGraphicsForward(
					{ ...pickGraphicsForwardInput(input), device: opened.device },
					signal,
				),
		})
		const tempInline = await createGraphicsDrafter(new MemorySource(bundle.combined), {
			backbone: tempBackbone,
			count: 2,
		})
		onTestFinished(() => tempInline.destroy())
		await tempBackbone.destroy()
		await expect(tempInline.propose(TOKENS, states)).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('reads the compact embedding copy of a released graphics backbone from an inline CPU drafter and from one on another device', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const other = await openPassDevice()
		onTestFinished(() => other.device.destroy())
		const executor = createSerialExecutor()
		const backbone = await createBackbone(new MemorySource(bundle.combined), {
			executor,
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			forward: (input, signal) =>
				createGraphicsForward(
					{ ...pickGraphicsForwardInput(input), device: opened.device },
					signal,
				),
		})
		onTestFinished(() => backbone.destroy())
		const kept = requireValue(readSharedEmbedding(backbone)?.context, 'the compact context')
		await expect(executor.start(kept)).rejects.toMatchObject({ code: 'DESTROYED' })
		expect(await backbone.predict(TOKENS)).toHaveLength(TINY_HYBRID_ARCHITECTURE.vocabulary)

		const reference = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => reference.destroy())
		const states = buildDrafterStates(TOKENS.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 19)
		for (const target of [backbone, reference]) {
			const cpu = await createDrafter(new MemorySource(bundle.combined), {
				backbone: target,
				executor: createSerialExecutor(),
				count: 2,
			})
			onTestFinished(() => cpu.destroy())
			const gpu = await createGraphicsDrafter(new MemorySource(bundle.combined), {
				backbone: target,
				count: 2,
				device: other.device,
			})
			onTestFinished(() => gpu.destroy())
			const standalone = await createDrafter(new MemorySource(bundle.standalone), {
				backbone: reference,
				executor: createSerialExecutor(),
				count: 2,
			})
			onTestFinished(() => standalone.destroy())
			const expected = await standalone.propose(TOKENS, states)
			expect(await cpu.propose(TOKENS, states)).toStrictEqual(expected)
			expect(await gpu.propose(TOKENS, states)).toStrictEqual(expected)
		}
	})

	it('refuses cross-device GPU-only and out-of-bounds SharedEmbedding handles on GraphicsDrafter and falls back cleanly in createGraphicsDrafter', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const openedA = await openPassDevice()
		onTestFinished(() => openedA.device.destroy())
		const openedB = await openPassDevice()
		onTestFinished(() => openedB.device.destroy())

		const gpuBackboneA = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			forward: (input, signal) =>
				createGraphicsForward(
					{ ...pickGraphicsForwardInput(input), device: openedA.device },
					signal,
				),
		})
		onTestFinished(() => gpuBackboneA.destroy())

		const sharedA = requireValue(readSharedEmbedding(gpuBackboneA), 'sharedA')
		const graphicsA = requireValue(sharedA.graphics, 'sharedA.graphics')
		const header = readGGUFHeader(bundle.combined)
		const architecture = readDrafterArchitecture(header.metadata)
		const weights = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors, {
			layers: TINY_HYBRID_ARCHITECTURE.layers,
			shared: true,
		})
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const context = { memory, strict: true, architecture, limit: TINY_HYBRID_LIMIT }
		const digest = '0'.repeat(64)

		// D1: direct new GraphicsDrafter on deviceB with a GPU-only handle from deviceA refuses with ARGUMENT.
		expect(
			() =>
				new GraphicsDrafter(openedB.device, {
					context,
					weights,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: sharedA.embedding,
						graphics: graphicsA,
						check: sharedA.check,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// D2: mismatched embedding rows refuse with ARGUMENT.
		expect(
			() =>
				new GraphicsDrafter(openedA.device, {
					context,
					weights,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: { ...sharedA.embedding, rows: architecture.vocabulary - 1 },
						graphics: graphicsA,
						check: sharedA.check,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// D2: same-device graphics offset past GPUBuffer size refuses with ARGUMENT.
		expect(
			() =>
				new GraphicsDrafter(openedA.device, {
					context,
					weights,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: sharedA.embedding,
						graphics: { ...graphicsA, offset: graphicsA.buffer.size },
						check: sharedA.check,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// D2: CPU-fallback offset past WebAssembly.Memory refuses with ARGUMENT instead of V8 RangeError.
		const tinySharedMemory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		expect(
			() =>
				new GraphicsDrafter(openedB.device, {
					context,
					weights,
					digest,
					base: digest,
					count: 1,
					embedding: {
						embedding: {
							offset: tinySharedMemory.buffer.byteLength - 4,
							format: 'F32',
							rows: architecture.vocabulary,
						},
						context: {
							memory: tinySharedMemory,
							strict: true,
							architecture,
							limit: TINY_HYBRID_LIMIT,
						},
						check: () => undefined,
					},
				}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// D1 factory fallback: createGraphicsDrafter on deviceB with a GPU-only SharedEmbedding on deviceA
		// loads [tokenEmbedding, ...extracted] and matches standalone 0-ULP instead of binding buffer 1.
		const gpuOnlyBackboneA = {
			architecture: gpuBackboneA.architecture,
			digest: gpuBackboneA.digest,
			tokenizer: gpuBackboneA.tokenizer,
			strict: gpuBackboneA.strict,
			limit: gpuBackboneA.limit,
			...(gpuBackboneA.emitter === undefined ? {} : { emitter: gpuBackboneA.emitter }),
			embed: gpuBackboneA.embed.bind(gpuBackboneA),
			predict: gpuBackboneA.predict.bind(gpuBackboneA),
			generate: gpuBackboneA.generate.bind(gpuBackboneA),
			destroy: gpuBackboneA.destroy.bind(gpuBackboneA),
		}
		writeSharedEmbedding(gpuOnlyBackboneA, {
			embedding: sharedA.embedding,
			graphics: graphicsA,
			check: sharedA.check,
		})

		const standaloneB = await createGraphicsDrafter(new MemorySource(bundle.standalone), {
			backbone: gpuBackboneA,
			count: 2,
			device: openedB.device,
		})
		onTestFinished(() => standaloneB.destroy())

		const fallbackB = await createGraphicsDrafter(new MemorySource(bundle.combined), {
			backbone: gpuOnlyBackboneA,
			count: 2,
			device: openedB.device,
		})
		onTestFinished(() => fallbackB.destroy())

		const states = buildDrafterStates(TOKENS.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 23)
		expect(await fallbackB.propose(TOKENS, states)).toStrictEqual(
			await standaloneB.propose(TOKENS, states),
		)
	})
})
