import type {
	BackboneInterface,
	EncoderInput,
	ForwardOptions,
	GGUFHeader,
	GGUFValue,
} from '@src/core'
import type { HeadFixture, RecordingForward } from '../../setup.js'
import {
	Adapter,
	Backbone,
	buildGGUF,
	buildHeadGGUF,
	ChatTemplate,
	CLIPTokenizer,
	computeTensorBytes,
	computeTensorCount,
	createAdapter,
	createChatTemplate,
	createCLIPTokenizer,
	createDiffuser,
	createGraphicsDiffuser,
	createHTTPSource,
	Diffuser,
	digestBytes,
	createBackbone,
	createDrafter,
	createEncoder,
	createGraphicsBackward,
	createGraphicsDrafter,
	createGraphicsEncoder,
	createGraphicsForward,
	createHead,
	createKernelForward,
	computeBindingKey,
	createPeer,
	createPeerHandler,
	createSpeculator,
	Peer,
	Speculator,
	createInferJudge,
	createInferProvider,
	createSampler,
	createTokenizer,
	createSerialExecutor,
	createThreadDeadline,
	createThreadExecutor,
	createThreadStatus,
	isInferError,
	isSeed,
	KernelForward,
	InferJudge,
	InferProvider,
	matchesElements,
	MemorySource,
	QWEN35_PATTERN,
	readGGUFHeader,
	Sampler,
	SerialExecutor,
	SHA256_LIMIT,
	splitPieces,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	ThreadExecutor,
	createForwardWorker,
	createKernelBackward,
	createSharedBackbone,
	createSharedWeights,
	ForwardWorker,
	GraphicsForward,
	readSharedEmbedding,
} from '@src/core'
import {
	captureError,
	createRecorder,
	requireValue,
	waitForAbort,
	waitForDelay,
} from '@orkestrel/test'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDiffuserFixture,
	buildFixtureSafetensors,
	buildHeadFixture,
	buildTinyAdapterGGUF,
	buildTinyDrafterFile,
	createRecordingExecutor,
	buildTinyHybridBase,
	buildTinyWeights,
	computeHybridLogits,
	computeReferenceLogits,
	computeRelativeError,
	createBackboneOptions,
	createRecordingForward,
	createRoundlessForward,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
	buildLayeredBase,
	buildQwen35Metadata,
	buildQwen35Tokens,
	buildTinyBase,
	buildTinyChatBase,
	buildTokenizerMetadata,
	CHAT_BASE_TEMPLATE,
	FIXTURE_SPECIAL,
	createInertHost,
	createRangeFetch,
	createRecordingSource,
	HOSTILE_LAYERS,
	JUDGE_QUESTIONS,
	QWEN35_TEXTS,
	TINY_ARCHITECTURE,
	buildTinyProjector,
	createEncoderOptions,
	pickGraphicsForwardOptions,
	pickKernelForwardOptions,
	TINY_PROJECTORS,
	buildDrafterStates,
	buildTinyInlineDrafterBundle,
	createConfiguredBackward,
	createMockGraphicsDevice,
	matchesBits,
	runBackwardSteps,
	stageNothing,
	wrapByteSource,
} from '../../setup.js'

const BASE = buildTinyBase()
const BASE_HEADER: GGUFHeader = readGGUFHeader(BASE)
const BASE_DATA = BASE.subarray(BASE_HEADER.offset)

describe('createTokenizer', () => {
	it('creates the tokenizer the tokenizer keys define', () => {
		const tokenizer = createTokenizer(buildTokenizerMetadata())
		expect(tokenizer.encode('hello world')).toStrictEqual([259, 112, 262, 109, 101])
		expect(tokenizer.encode(FIXTURE_SPECIAL)).toStrictEqual([0])
	})

	it('reads every token as normal when the token types are absent', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([['tokenizer.ggml.token_type', undefined]]),
		)
		expect(tokenizer.encode(FIXTURE_SPECIAL)).not.toContain(0)
	})

	it('selects the GPT-2 pattern for the gpt-2 pre-tokenizer', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([['tokenizer.ggml.pre', { encoding: 'string', value: 'gpt-2' }]]),
		)
		expect(tokenizer.encode('a12')).toStrictEqual([98, 263])
	})

	it('prepends the begin id when the file asks for it', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([
				['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: true }],
				['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 0 }],
			]),
		)
		expect(tokenizer.encode('hi')).toStrictEqual([0, 105, 106])
		const plain = createTokenizer(
			buildTokenizerMetadata([
				['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: false }],
			]),
		)
		expect(plain.encode('hi')).toStrictEqual([105, 106])
	})

	it('reads the begin id without prepending it, the end id, and the chat template', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([
				['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 105 }],
				['tokenizer.ggml.eos_token_id', { encoding: 'int32', value: 106 }],
				['tokenizer.chat_template', { encoding: 'string', value: CHAT_BASE_TEMPLATE }],
			]),
		)
		expect(tokenizer.encode('hi')).toStrictEqual([105, 106])
		expect([tokenizer.begin, tokenizer.end, tokenizer.template]).toStrictEqual([
			105,
			106,
			CHAT_BASE_TEMPLATE,
		])
		const bare = createTokenizer(buildTokenizerMetadata())
		expect([bare.begin, bare.end, bare.template]).toStrictEqual([undefined, undefined, undefined])
	})

	it('builds the end-of-generation set from the EOS, EOT, and EOM keys and the named tokens', () => {
		const metadata = buildTokenizerMetadata()
		expect(createTokenizer(metadata).ends).toStrictEqual([0])
		for (const [key, id] of [
			['tokenizer.ggml.eos_token_id', 105],
			['tokenizer.ggml.eot_token_id', 106],
			['tokenizer.ggml.eom_token_id', 107],
		] as const) {
			const tokenizer = createTokenizer(
				buildTokenizerMetadata([[key, { encoding: 'uint32', value: id }]]),
			)
			expect([key, tokenizer.ends]).toStrictEqual([key, [0, id]])
		}
	})

	it('reads the tiny chat base: its template, its ids, and its end-of-generation set', () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
		expect(tokenizer.template).toBe(CHAT_BASE_TEMPLATE)
		expect([tokenizer.begin, tokenizer.end, tokenizer.ends]).toStrictEqual([264, 265, [0, 265]])
		expect(tokenizer.encode('<|im_start|>user\nhi<|im_end|>')).toStrictEqual([
			264, 118, 116, 102, 115, 11, 105, 106, 265,
		])
		expect(tokenizer.decode([264, 265])).toBe('<|im_start|><|im_end|>')
	})

	it("encodes texts to the ids Ollama's runner gives them under the Qwen3.5 pre-tokenizer, and to others under another", () => {
		const tokens = buildQwen35Tokens()
		const ids = new Map(
			QWEN35_TEXTS.flatMap(([, emitted, symbols]) =>
				symbols.split(' ').map((symbol, index) => [symbol, emitted[index]] as const),
			),
		)
		const tokenizer = createTokenizer(buildQwen35Metadata('qwen35'))
		for (const [text, emitted, symbols] of QWEN35_TEXTS) {
			expect(symbols.split(' ')).toHaveLength(emitted.length)
			expect(tokenizer.encode(text).map((index) => ids.get(tokens[index] ?? ''))).toStrictEqual(
				emitted,
			)
			expect(tokenizer.decode(tokenizer.encode(text))).toBe(text)
		}
		expect([tokenizer.begin, tokenizer.ends]).toStrictEqual([undefined, [0, 2]])
		// Of the recorded texts, the first merges and the last splits its special tokens out alike under
		// both patterns.
		const other = createTokenizer(buildQwen35Metadata('gpt-2'))
		expect(
			QWEN35_TEXTS.map(([text]) => matchesElements(other.encode(text), tokenizer.encode(text))),
		).toStrictEqual([true, false, false, false, true])
	})

	it('splits each digit, each line end, and each contraction of either case as the Qwen3.5 pre-tokenizer does', () => {
		for (const [text, pieces] of [
			["We'LL pay 12", ['We', "'LL", ' pay', ' ', '1', '2']],
			["it'Sall x'TIS", ['it', "'S", 'all', ' x', "'T", 'IS']],
			[
				"it'S I'M 'RE 'Ve 'D 'T",
				['it', "'S", ' I', "'M", " '", 'RE', " '", 'Ve', " '", 'D', " '", 'T'],
			],
			['x\u{301}y', ['x\u{301}y']],
			['a \n\n b', ['a', ' \n\n', ' b']],
			['a!\r\n\r\nb', ['a', '!\r\n\r\n', 'b']],
			['a   b  ', ['a', '  ', ' b', '  ']],
			['\u{663}\u{2177}', ['\u{663}', '\u{2177}']],
		] as const) {
			expect(splitPieces(text, QWEN35_PATTERN)).toStrictEqual(pieces)
		}
		expect(QWEN35_PATTERN.flags).toBe('gu')
	})

	it('refuses tokenizer keys it cannot read with FORMAT', () => {
		for (const changes of [
			[['tokenizer.ggml.model', { encoding: 'string', value: 'llama' }]],
			[['tokenizer.ggml.model', undefined]],
			[['tokenizer.ggml.pre', { encoding: 'string', value: 'qwen2' }]],
			[['tokenizer.ggml.pre', undefined]],
			[['tokenizer.ggml.tokens', undefined]],
			[['tokenizer.ggml.tokens', { encoding: 'string', value: 'a' }]],
			[['tokenizer.ggml.merges', undefined]],
			[['tokenizer.ggml.token_type', { encoding: 'array', element: 'float32', value: [1] }]],
			[['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: true }]],
			[['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: ['x y'] }]],
			[['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 264 }]],
			[['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: 264 }]],
			[['tokenizer.ggml.eot_token_id', { encoding: 'int32', value: -1 }]],
			[['tokenizer.ggml.eom_token_id', { encoding: 'string', value: '<|eom_id|>' }]],
			[['tokenizer.chat_template', { encoding: 'array', element: 'string', value: ['x'] }]],
		] as const) {
			expect(() => createTokenizer(buildTokenizerMetadata(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
		expect(
			captureError(() =>
				createTokenizer(
					buildTokenizerMetadata([['tokenizer.ggml.pre', { encoding: 'string', value: 'qwen2' }]]),
				),
			),
		).toMatchObject({
			message:
				'The pre-tokenizer is "qwen2"; the runtime reads "smollm", "refact", "gpt-2", "qwen35".',
		})
	})
})

describe('executor factories', () => {
	it('creates a one-thread executor', () => {
		const executor = createSerialExecutor()
		expect(executor).toBeInstanceOf(SerialExecutor)
		expect(executor.shared).toBe(false)
	})

	it('creates a threaded executor over a host', () => {
		const executor = createThreadExecutor(createInertHost(2).host)
		expect(executor).toBeInstanceOf(ThreadExecutor)
		expect(executor.shared).toBe(true)
	})
})

describe('thread host factories', () => {
	it('creates a zeroed shared status buffer of every status slot and the text region after text', () => {
		const status = createThreadStatus()
		expect(status.buffer).toBeInstanceOf(SharedArrayBuffer)
		const { text, ...slots } = THREAD_STATUS_SLOTS
		expect(Object.values(slots).every((slot) => slot < text)).toBe(true)
		// The text region holds THREAD_FAULT_LIMIT + 1 code units of the name, then as many of the message.
		expect(status.byteLength).toBe(
			text * Int32Array.BYTES_PER_ELEMENT +
				2 * (THREAD_FAULT_LIMIT + 1) * Uint16Array.BYTES_PER_ELEMENT,
		)
		expect(status.every((slot) => slot === 0)).toBe(true)
		expect(createThreadStatus().buffer).not.toBe(status.buffer)
	})

	it('creates an unarmed deadline that expires after start and its bound', async () => {
		const deadline = createThreadDeadline(20, undefined)
		expect(deadline.ms).toBe(20)
		await waitForDelay(40)
		expect(deadline.expired).toBe(false)
		const started = performance.now()
		deadline.start()
		await waitForAbort(deadline.signal)
		expect(deadline.expired).toBe(true)
		expect(performance.now() - started).toBeGreaterThanOrEqual(15)
	})

	it('creates a deadline that the caller abort clears rather than expires', async () => {
		const controller = new AbortController()
		const deadline = createThreadDeadline(20, controller.signal)
		deadline.start()
		controller.abort(new Error('stop'))
		await waitForDelay(40)
		expect(deadline.expired).toBe(false)
		expect(deadline.signal.aborted).toBe(false)
	})

	it('refuses a bad bound and a look-alike signal with ARGUMENT, and an aborted signal with ABORT', () => {
		for (const ms of [0, 1.5, MAX_TIMEOUT_MS + 1]) {
			expect(captureError(() => createThreadDeadline(ms, undefined))).toMatchObject({
				code: 'ARGUMENT',
				context: { timeout: ms },
			})
		}
		// A look-alike cannot be typed as an AbortSignal, so the call goes through Reflect.apply, as a
		// JavaScript caller's would.
		expect(
			captureError(() =>
				Reflect.apply(createThreadDeadline, undefined, [20, { aborted: true, reason: 'stop' }]),
			),
		).toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('AbortSignal') })
		const reason = new Error('stop')
		expect(captureError(() => createThreadDeadline(20, AbortSignal.abort(reason)))).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
	})
})

describe('createBackbone', () => {
	it('defaults to the fast mode and the admitted limit of 128 tokens', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
		})
		onTestFinished(() => backbone.destroy())
		expect([backbone.strict, backbone.limit]).toStrictEqual([false, 128])
	})

	it('refuses a limit that is not a positive integer with ARGUMENT, and an aborted load with ABORT', async () => {
		for (const limit of [0, -1, 1.5, Number.NaN]) {
			await expect(
				createBackbone(new MemorySource(BASE), { executor: new SerialExecutor(), limit }),
			).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
		const reason = new Error('stop')
		await expect(
			createBackbone(new MemorySource(BASE), {
				executor: new SerialExecutor(),
				signal: AbortSignal.abort(reason),
			}),
		).rejects.toMatchObject({ code: 'ABORT', cause: reason })
	})

	it(
		'streams a base whose source size reaches SHA256_LIMIT through streamWeights with matching logits',
		{ timeout: 120_000 },
		async () => {
			const virtualSize = SHA256_LIMIT + 64
			const virtualSource = wrapByteSource(virtualSize, async (offset: number, length: number) => {
				const out = new Uint8Array(length)
				if (offset < BASE.length) {
					const copyLength = Math.min(length, BASE.length - offset)
					out.set(BASE.subarray(offset, offset + copyLength), 0)
				}
				return out
			})
			const plain = await createBackbone(new MemorySource(BASE), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const streamed = await createBackbone(virtualSource, {
				executor: createSerialExecutor(),
				strict: true,
			})
			onTestFinished(async () => {
				await Promise.all([plain.destroy(), streamed.destroy()])
			})
			expect(streamed.digest).toMatch(/^[0-9a-f]{64}$/)
			expect(streamed.digest).not.toBe(plain.digest)
			const plainLogits = await plain.predict([1, 2, 3])
			const streamedLogits = await streamed.predict([1, 2, 3])
			expect(matchesBits(plainLogits, streamedLogits)).toBe(true)
		},
	)

	it('refuses a file that is no Llama base the forward reads with FORMAT, leaving the executor unstarted', async () => {
		const executor = new SerialExecutor()
		const ffn = BASE_HEADER.tensors.filter((tensor) => tensor.name !== 'blk.1.ffn_up.weight')
		const narrowed = BASE_HEADER.tensors.map((tensor) =>
			tensor.name === 'blk.0.attn_norm.weight' ? { ...tensor, dimensions: [8] } : tensor,
		)
		const renamed = new Map<string, GGUFValue>([
			...BASE_HEADER.metadata,
			['general.architecture', { encoding: 'string', value: 'qwen2' }],
		])
		for (const bytes of [
			Uint8Array.of(1, 2, 3, 4),
			buildGGUF(BASE_HEADER.metadata, ffn, BASE_DATA),
			buildGGUF(BASE_HEADER.metadata, narrowed, BASE_DATA),
			buildGGUF(renamed, BASE_HEADER.tensors, BASE_DATA),
		]) {
			await expect(createBackbone(new MemorySource(bytes), { executor })).rejects.toMatchObject({
				code: 'FORMAT',
			})
		}
		const backbone = await createBackbone(new MemorySource(BASE), { executor })
		onTestFinished(() => backbone.destroy())
		expect(await backbone.embed([1, 2], 1)).toHaveLength(16)
	})

	it('loads a qwen35 base and predicts within 1e-5 of the reference forward of its file on the compiled strict kernel', async () => {
		const base = buildTinyHybridBase()
		const backbone = await createBackbone(new MemorySource(base), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		expect(backbone.architecture).toStrictEqual(TINY_HYBRID_ARCHITECTURE)
		const tokens = [72, 101, 108, 108, 111]
		const logits = await backbone.predict(tokens)
		const reference = computeHybridLogits(base, tokens, true)
		expect(computeRelativeError(reference, logits)).toBeLessThan(1e-5)
		expect(
			computeRelativeError(computeHybridLogits(base, tokens.slice(1), true), logits),
		).toBeGreaterThan(1e-3)
	})

	it('refuses memory past one WebAssembly memory before allocating it: ARGUMENT for a limit, FORMAT for a base', async () => {
		const executor = new SerialExecutor()
		await expect(
			createBackbone(new MemorySource(BASE), { executor, limit: 2 ** 28 }),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { limit: 2 ** 28 } })
		const widened = new Map<string, GGUFValue>([
			...BASE_HEADER.metadata,
			['llama.feed_forward_length', { encoding: 'uint32', value: 2 ** 30 }],
		])
		await expect(
			createBackbone(new MemorySource(buildGGUF(widened, BASE_HEADER.tensors, BASE_DATA)), {
				executor,
				limit: 1,
			}),
		).rejects.toMatchObject({ code: 'FORMAT', context: { limit: 1 } })
		const backbone = await createBackbone(new MemorySource(BASE), { executor, limit: 2 ** 10 })
		onTestFinished(() => backbone.destroy())
		expect(backbone.limit).toBe(2 ** 10)
	})

	it('refuses a declared layer count its header cannot hold with FORMAT, naming the count, before laying anything out per layer', async () => {
		const executor = new SerialExecutor()
		for (const layers of HOSTILE_LAYERS) {
			const source = new MemorySource(buildLayeredBase(layers))
			const error = await createBackbone(source, { executor }).catch((caught: unknown) => caught)
			expect(isInferError(error)).toBe(true)
			expect(error).toMatchObject({
				code: 'FORMAT',
				context: {
					layers,
					needed: computeTensorCount({ ...TINY_ARCHITECTURE, layers }, true),
					tensors: BASE_HEADER.tensors.length,
				},
				message: expect.stringContaining(String(layers)),
			})
		}
		expect(BASE_HEADER.tensors).toHaveLength(computeTensorCount(TINY_ARCHITECTURE, true))
		const backbone = await createBackbone(
			new MemorySource(buildLayeredBase(TINY_ARCHITECTURE.layers)),
			{ executor },
		)
		onTestFinished(() => backbone.destroy())
		expect(backbone.architecture.layers).toBe(TINY_ARCHITECTURE.layers)
		expect(await backbone.embed([1, 2], TINY_ARCHITECTURE.layers)).toHaveLength(16)
	})

	it('destroys an executor whose start fails and rejects with its failure', async () => {
		const executor = new SerialExecutor()
		await executor.destroy()
		await expect(createBackbone(new MemorySource(BASE), { executor })).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('creates the forward through its forward function over the started context and the weights, passing the signal, and runs every call through it', async () => {
		const base = buildTinyHybridBase()
		const executor = new SerialExecutor()
		const controller = new AbortController()
		const created = createRecorder<readonly [ForwardOptions, AbortSignal | undefined]>()
		const backbone = await createBackbone(new MemorySource(base), {
			executor,
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			signal: controller.signal,
			forward: async (options, signal) => {
				created.handler(options, signal)
				return createRoundlessForward(createKernelForward({ ...options, executor }))
			},
		})
		onTestFinished(() => backbone.destroy())
		expect(created.count).toBe(1)
		const [options, signal] = requireValue(created.calls[0], 'the creation')
		expect(signal).toBe(controller.signal)
		expect([
			options.context.limit,
			options.context.strict,
			options.weights.blocks.length,
		]).toStrictEqual([TINY_HYBRID_LIMIT, true, TINY_HYBRID_ARCHITECTURE.layers])
		await expect(backbone.verify?.([72, 101], 1)).rejects.toMatchObject({ code: 'UNSUPPORTED' })
		const tokens = [72, 101, 108, 108, 111]
		expect(
			computeRelativeError(computeHybridLogits(base, tokens, true), await backbone.predict(tokens)),
		).toBeLessThan(1e-5)
	})

	it('emits one load event after each read, its bytes never decreasing and reaching the size exactly once, last', async () => {
		const loads = createRecorder<[bytes: number, size: number]>()
		const { source, recorder } = createRecordingSource(BASE)
		const backbone = await createBackbone(source, {
			executor: new SerialExecutor(),
			on: { load: loads.handler },
		})
		onTestFinished(() => backbone.destroy())
		expect(recorder.count).toBeGreaterThan(1)
		expect(recorder.calls.at(0)?.[0]).toBe(0)
		expect(loads.calls).toStrictEqual(
			recorder.calls.map(([offset, length]) => [offset + length, BASE.length]),
		)
		const bytes = loads.calls.map(([read]) => read)
		expect(bytes).toStrictEqual(bytes.toSorted((left, right) => left - right))
		expect(bytes.filter((read) => read === BASE.length)).toHaveLength(1)
		expect(loads.calls.at(-1)).toStrictEqual([BASE.length, BASE.length])
		expect(backbone.digest).toBe(await digestBytes(BASE))
	})

	it('emits one load event of 0 bytes for an empty file, then refuses it with FORMAT', async () => {
		const loads = createRecorder<[bytes: number, size: number]>()
		await expect(
			createBackbone(new MemorySource(new Uint8Array(0)), {
				executor: new SerialExecutor(),
				on: { load: loads.handler },
			}),
		).rejects.toMatchObject({ code: 'FORMAT' })
		expect(loads.calls).toStrictEqual([[0, 0]])
	})

	it('routes a throwing load listener to the error handler and completes the load', async () => {
		const failure = new Error('the listener threw')
		const errors = createRecorder<[error: unknown, event: string]>()
		const { source, recorder } = createRecordingSource(BASE)
		const backbone = await createBackbone(source, {
			executor: new SerialExecutor(),
			on: {
				load: () => {
					throw failure
				},
			},
			error: errors.handler,
		})
		onTestFinished(() => backbone.destroy())
		expect(recorder.count).toBeGreaterThan(1)
		expect(errors.calls).toStrictEqual(recorder.calls.map(() => [failure, 'load']))
		expect(backbone.digest).toBe(await digestBytes(BASE))
		expect(await backbone.embed([1, 2], 1)).toHaveLength(16)
	})

	it('destroys the started executor when its forward function rejects, and rejects with that failure', async () => {
		const inert = createInertHost(2)
		const reason = new Error('no forward')
		await expect(
			createBackbone(new MemorySource(BASE), {
				executor: createThreadExecutor(inert.host),
				forward: () => Promise.reject(reason),
			}),
		).rejects.toBe(reason)
		expect([inert.starts.count, inert.destroys.count]).toStrictEqual([1, 1])
	})

	it('refuses a non-positive slot count with ARGUMENT before invoking forward, leaving the executor unstarted', async () => {
		const inert = createInertHost(2)
		const forward = createRecorder<readonly [ForwardOptions, AbortSignal | undefined]>()
		await expect(
			createBackbone(new MemorySource(BASE), {
				executor: createThreadExecutor(inert.host),
				slots: 0,
				forward: async (options, signal) => {
					forward.handler(options, signal)
					return createRoundlessForward(
						createKernelForward({ ...options, executor: new SerialExecutor() }),
					)
				},
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { slots: 0 } })
		expect([forward.count, inert.starts.count, inert.destroys.count]).toStrictEqual([0, 0, 0])
	})

	it('refuses a multi-slot forward without save or load with UNSUPPORTED after destroying both the forward and the executor', async () => {
		const inert = createInertHost(2)
		const executor = createThreadExecutor(inert.host)
		const forwards: RecordingForward[] = []
		await expect(
			createBackbone(new MemorySource(BASE), {
				executor,
				slots: 2,
				forward: async (options) => {
					const recording = createRecordingForward(new KernelForward({ ...options, executor }))
					forwards.push(recording)
					return createRoundlessForward(recording.forward)
				},
			}),
		).rejects.toMatchObject({ code: 'UNSUPPORTED', context: { slots: 2 } })
		expect(forwards).toHaveLength(1)
		expect(forwards[0]?.commands.calls).toStrictEqual([['destroy', undefined]])
		expect([inert.starts.count, inert.destroys.count]).toStrictEqual([1, 1])
	})

	it('retains the construction failure with UNSUPPORTED when forward destroy rejects, still destroying the executor', async () => {
		const inert = createInertHost(2)
		const executor = createThreadExecutor(inert.host)
		const destroys = createRecorder<readonly []>()
		await expect(
			createBackbone(new MemorySource(BASE), {
				executor,
				slots: 2,
				forward: async (options) => {
					const inner = createRoundlessForward(new KernelForward({ ...options, executor }))
					return {
						embed: inner.embed,
						predict: inner.predict,
						destroy: async () => {
							destroys.handler()
							await inner.destroy()
							throw new Error('destroy refused')
						},
					}
				},
			}),
		).rejects.toMatchObject({ code: 'UNSUPPORTED', context: { slots: 2 } })
		expect(destroys.count).toBe(1)
		expect([inert.starts.count, inert.destroys.count]).toStrictEqual([1, 1])
	})
})

describe('createBackbone memory sharing and streamed load', () => {
	it('refuses an unshared memory over a threaded executor with the ARGUMENT code', async () => {
		const executor = createThreadExecutor(createInertHost(2).host)
		await expect(
			createBackbone(new MemorySource(BASE), { executor, strict: true, shared: false }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('lays the weights in a shared memory where shared is true, and in the executor sharing by default', async () => {
		const readings = await Promise.all(
			[true, undefined].map(async (shared) => {
				const recording = createRecordingExecutor(createSerialExecutor())
				const backbone = await createBackbone(new MemorySource(BASE), {
					executor: recording.executor,
					strict: true,
					...(shared === undefined ? {} : { shared }),
				})
				onTestFinished(() => backbone.destroy())
				const context = requireValue(recording.starts.calls[0])[0]
				return context.memory.buffer instanceof SharedArrayBuffer
			}),
		)
		expect(readings).toStrictEqual([true, false])
	})

	it('creates a forward worker that offers destroy alone', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port2.close())
		const worker = createForwardWorker({ port: port1 })
		expect(worker).toBeInstanceOf(ForwardWorker)
		expect(Object.getOwnPropertyNames(ForwardWorker.prototype).toSorted()).toStrictEqual([
			'constructor',
			'destroy',
		])
		await worker.destroy()
	})
})

describe('createBackbone memory release over a graphics forward', () => {
	it('destroys the executor it owns after a llama load, keeps no weights in CPU memory, and tolerates each later destroy', async () => {
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const recording = createRecordingExecutor(createSerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			strict: true,
			limit: 16,
			forward: async (input) =>
				Reflect.construct(GraphicsForward, [mock.device, pickGraphicsForwardOptions(input)]),
		})
		const context = requireValue(recording.starts.calls[0], 'the started context')[0]
		await expect(recording.executor.start(context)).rejects.toMatchObject({ code: 'DESTROYED' })
		const shared = requireValue(readSharedEmbedding(backbone), 'the shared embedding')
		expect(shared.context).toBeUndefined()
		expect(shared.graphics).toBeDefined()
		// The caller's context gains no handle, so a CPU engine over it still reads its memory.
		expect(readSharedEmbedding(context)).toBeUndefined()
		expect([backbone.limit, backbone.strict, backbone.architecture]).toStrictEqual([
			16,
			true,
			context.architecture,
		])
		await backbone.destroy()
		await backbone.destroy()
		await recording.executor.destroy()
		expect(mock.buffers.every((entry) => entry.destroyed)).toBe(true)
	})

	it('keeps a compact copy of a qwen35 token embedding that an inline CPU drafter reads bit for bit', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 26,
			maxStorageBufferBindingSize: 2 ** 26,
		})
		const recording = createRecordingExecutor(createSerialExecutor())
		const backbone = await createBackbone(new MemorySource(bundle.combined), {
			executor: recording.executor,
			strict: true,
			limit: TINY_HYBRID_LIMIT,
			forward: async (input) =>
				Reflect.construct(GraphicsForward, [mock.device, pickGraphicsForwardOptions(input)]),
		})
		onTestFinished(() => backbone.destroy())
		const context = requireValue(recording.starts.calls[0], 'the started context')[0]
		await expect(recording.executor.start(context)).rejects.toMatchObject({ code: 'DESTROYED' })
		const shared = requireValue(readSharedEmbedding(backbone), 'the shared embedding')
		const kept = requireValue(shared.context, 'the compact context')
		expect(kept.memory).not.toBe(context.memory)
		expect(kept.memory.buffer.byteLength).toBeLessThan(context.memory.buffer.byteLength)
		const header = readGGUFHeader(bundle.combined)
		const tensor = requireValue(
			header.tensors.find((entry) => entry.name === 'token_embd.weight'),
			'token_embd.weight',
		)
		const start = header.offset + tensor.offset
		expect(
			new Uint8Array(kept.memory.buffer, shared.embedding.offset, computeTensorBytes(tensor)),
		).toStrictEqual(bundle.combined.slice(start, start + computeTensorBytes(tensor)))

		const reference = await createBackbone(new MemorySource(bundle.combined), {
			executor: createSerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => reference.destroy())
		const tokens = [72, 101, 108, 108, 111, 33, 7]
		const states = buildDrafterStates(tokens.length - 1, TINY_HYBRID_ARCHITECTURE.dimension, 17)
		const [inline, expected] = await Promise.all(
			[backbone, reference].map((target) =>
				createDrafter(new MemorySource(bundle.combined), {
					backbone: target,
					executor: createSerialExecutor(),
					count: 2,
				}),
			),
		)
		onTestFinished(() => requireValue(inline, 'the inline drafter').destroy())
		onTestFinished(() => requireValue(expected, 'the reference drafter').destroy())
		expect(await inline?.propose(tokens, states)).toStrictEqual(
			await requireValue(expected, 'the reference drafter').propose(tokens, states),
		)
	})

	it('keeps the executor of a kernel forward running, and its context shared, after the load', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: recording.executor,
			strict: true,
			forward: async (input) => createKernelForward({ ...input, executor: recording.executor }),
		})
		onTestFinished(() => backbone.destroy())
		const context = requireValue(recording.starts.calls[0], 'the started context')[0]
		expect(readSharedEmbedding(backbone)?.context?.memory).toBe(context.memory)
		expect(await backbone.predict([1, 2, 3])).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		expect(recording.multiplies.count).toBeGreaterThan(0)
	})

	it('leaves a caller-supplied executor and memory of a direct Backbone and of createSharedBackbone usable over a graphics forward', async () => {
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const options = await createBackboneOptions(BASE, 16)
		const graphics: GraphicsForward = Reflect.construct(GraphicsForward, [
			mock.device,
			pickGraphicsForwardOptions(options),
		])
		const direct = new Backbone({ ...options, forward: graphics })
		onTestFinished(() => direct.destroy())
		expect(readSharedEmbedding(direct)?.context?.memory).toBe(options.context.memory)
		const kernel = new KernelForward(pickKernelForwardOptions(options))
		const expected = await kernel.predict({ sequence: [1, 2, 3], past: 0, check: stageNothing })
		expect(expected).toHaveLength(TINY_ARCHITECTURE.vocabulary)

		const weights = await createSharedWeights(new MemorySource(BASE), { slots: 1, limit: 16 })
		const recording = createRecordingExecutor(createSerialExecutor())
		const pooled = await createSharedBackbone(weights, {
			slot: 0,
			executor: recording.executor,
			strict: true,
			forward: async (input) =>
				Reflect.construct(GraphicsForward, [mock.device, pickGraphicsForwardOptions(input)]),
		})
		onTestFinished(() => pooled.destroy())
		expect(readSharedEmbedding(pooled)?.context?.memory).toBe(weights.memory)
		const started = requireValue(recording.starts.calls[0], 'the started context')[0]
		const beside = new KernelForward({
			context: started,
			weights: weights.weights,
			executor: recording.executor,
		})
		// The pool compiles a kernel module and `options` holds none, so the two round differently.
		const logits = await beside.predict({ sequence: [1, 2, 3], past: 0, check: stageNothing })
		expect(computeRelativeError(expected, logits)).toBeLessThan(1e-5)
	})

	it('leaves a kernel backward engine over its own SerialExecutor training on the context the forward received', async () => {
		const mock = createMockGraphicsDevice({
			maxBufferSize: 2 ** 24,
			maxStorageBufferBindingSize: 2 ** 24,
		})
		const received = createRecorder<readonly [ForwardOptions]>()
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
			forward: async (input) => {
				received.handler(input)
				return Reflect.construct(GraphicsForward, [mock.device, pickGraphicsForwardOptions(input)])
			},
		})
		const { context, weights } = requireValue(received.calls[0], 'the forward input')[0]
		const executor = new SerialExecutor()
		await executor.start(context)
		const backward = createKernelBackward({ context, weights, executor, base: backbone.digest })
		onTestFinished(async () => {
			await backward.destroy()
			await executor.destroy()
		})
		const plan = { mode: 'adapter', segment: 64, adapter: { rank: 4, alpha: 8, seed: 43 } } as const
		await backward.configure(plan)
		const span = { tokens: Uint32Array.of(1, 3, 5, 7, 2, 4, 6, 8), prompt: 2 }
		const { losses } = await runBackwardSteps(backward, span, 1, 3, 5e-2)
		await backbone.destroy()
		const after = await runBackwardSteps(backward, span, 4, 2, 5e-2)

		const reference = await createConfiguredBackward(BASE, 16, plan)
		onTestFinished(async () => {
			await reference.backward.destroy()
			await reference.options.executor.destroy()
		})
		const expected = await runBackwardSteps(reference.backward, span, 1, 5, 5e-2)
		expect([...losses, ...after.losses]).toStrictEqual(expected.losses)
	})
})

describe('createKernelForward', () => {
	it('creates the CPU half over a started executor, predicting the reference forward within 1e-5, and leaves the executor to its owner', async () => {
		const options = await createBackboneOptions(BASE, 12)
		onTestFinished(() => options.executor.destroy())
		const tokens = [72, 101, 108]
		const reference = computeReferenceLogits(buildTinyWeights(), TINY_ARCHITECTURE, tokens)
		const forward = createKernelForward(pickKernelForwardOptions(options))
		const logits = await forward.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(computeRelativeError(reference, logits)).toBeLessThan(1e-5)
		await forward.destroy()
		await expect(
			forward.predict({ sequence: tokens, past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		const again = createKernelForward(pickKernelForwardOptions(options))
		const repeated = await again.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(computeRelativeError(reference, repeated)).toBeLessThan(1e-5)
	})
})

describe('createEncoder', () => {
	it('refuses a limit that is no positive integer and a limit past one memory with ARGUMENT, a base file with FORMAT, and an aborted load with ABORT, destroying an executor whose start fails', async () => {
		const bytes = buildTinyProjector(requireValue(TINY_PROJECTORS[0], 'a projector').projector)
		const started = (await createEncoderOptions(bytes, 8)).executor
		const loads: ReadonlyArray<readonly [Uint8Array<ArrayBuffer>, EncoderInput]> = [
			[bytes, { executor: createSerialExecutor(), limit: 0 }],
			[bytes, { executor: createSerialExecutor(), limit: 1 << 24 }],
			[buildTinyBase(), { executor: createSerialExecutor() }],
			[bytes, { executor: createSerialExecutor(), signal: AbortSignal.abort() }],
			[bytes, { executor: started, limit: 8 }],
		]
		const faults = await Promise.all(
			loads.map(async ([file, input]) =>
				createEncoder(new MemorySource(file), input).then(
					() => undefined,
					(error: unknown) => (isInferError(error) ? error.code : error),
				),
			),
		)
		expect(faults).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'FORMAT', 'ABORT', 'ARGUMENT'])
		// The already started executor's second start fails, and the factory destroys it.
		expect(
			captureError(() =>
				started.multiply({
					weight: 0,
					format: 'F32',
					rows: 1,
					columns: 4,
					input: 0,
					output: 0,
					stride: 1,
					count: 1,
				}),
			),
		).toMatchObject({ code: 'DESTROYED' })
	})
})

describe('createDrafter', () => {
	it("loads a draft file onto its own executor, in the backbone's mode and limit, bound to the backbone's digest", async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: new SerialExecutor(),
			strict: true,
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const draft = buildTinyDrafterFile()
		const recording = createRecordingExecutor(new SerialExecutor())
		const drafter = await createDrafter(new MemorySource(draft), {
			backbone,
			executor: recording.executor,
		})
		onTestFinished(() => drafter.destroy())
		const [context] = requireValue(recording.starts.calls[0], 'the drafter context')
		expect([context.strict, context.limit, context.architecture.layers]).toStrictEqual([
			true,
			TINY_HYBRID_LIMIT,
			1,
		])
		expect([drafter.base, drafter.digest, drafter.count]).toStrictEqual([
			backbone.digest,
			await digestBytes(draft),
			2,
		])
	})

	it('refuses a draft of another vocabulary with BINDING, a base file with FORMAT, and a count that is no positive integer with ARGUMENT, starting no executor', async () => {
		const hybrid = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: new SerialExecutor(),
			limit: TINY_HYBRID_LIMIT,
		})
		onTestFinished(() => hybrid.destroy())
		const chat = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: new SerialExecutor(),
			limit: 12,
		})
		onTestFinished(() => chat.destroy())
		const draft = new MemorySource(buildTinyDrafterFile())
		for (const [input, code] of [
			[{ backbone: chat }, 'BINDING'],
			[{ backbone: hybrid, count: 0 }, 'ARGUMENT'],
			[{ backbone: hybrid, count: 1.5 }, 'ARGUMENT'],
		] as const) {
			const recording = createRecordingExecutor(new SerialExecutor())
			await expect(
				createDrafter(draft, { ...input, executor: recording.executor }),
			).rejects.toMatchObject({ code })
			expect(recording.starts.count).toBe(0)
		}
		await expect(
			createDrafter(new MemorySource(buildTinyHybridBase()), {
				backbone: hybrid,
				executor: new SerialExecutor(),
			}),
		).rejects.toMatchObject({ code: 'FORMAT' })
	})
})

describe('createHead', () => {
	const held: {
		backbone?: BackboneInterface
		fixture?: HeadFixture
		bytes?: Uint8Array<ArrayBuffer>
	} = {}

	beforeAll(async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			strict: true,
		})
		held.backbone = backbone
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.choice, backbone.digest, 2, 7)
		held.fixture = fixture
		held.bytes = buildHeadGGUF(fixture.record, fixture.weights)
	})

	afterAll(() => held.backbone?.destroy())

	it('reads a head file bound to its backbone, named by the digest of its bytes', async () => {
		const backbone = requireValue(held.backbone, 'the backbone')
		const fixture = requireValue(held.fixture, 'the head fixture')
		const bytes = requireValue(held.bytes, 'the head file')
		const head = await createHead(new MemorySource(bytes), { backbone })
		expect(head.record).toEqual(fixture.record)
		expect(head.digest).toBe(await digestBytes(bytes))
		expect(head.predict(await backbone.embed([1, 2, 3], 2))).toHaveLength(3)
	})

	it('refuses a head fitted on another base, at a depth past the layers, or over another width with BINDING', async () => {
		const backbone = requireValue(held.backbone, 'the backbone')
		const fixture = requireValue(held.fixture, 'the head fixture')
		const narrow = await buildHeadFixture(JUDGE_QUESTIONS.choice, backbone.digest, 2, 7)
		for (const file of [
			buildHeadGGUF({ ...fixture.record, base: 'f'.repeat(64) }, fixture.weights),
			buildHeadGGUF({ ...fixture.record, depth: 4 }, fixture.weights),
			buildHeadGGUF(narrow.record, {
				matrix: narrow.weights.matrix.subarray(0, 24),
				bias: narrow.weights.bias,
				mean: narrow.weights.mean.subarray(0, 8),
				scale: narrow.weights.scale.subarray(0, 8),
			}),
		]) {
			await expect(createHead(new MemorySource(file), { backbone })).rejects.toMatchObject({
				code: 'BINDING',
			})
		}
	})

	it('refuses a file without a record with RECORD, without a head tensor with FORMAT, and an aborted read with ABORT', async () => {
		const backbone = requireValue(held.backbone, 'the backbone')
		const bytes = requireValue(held.bytes, 'the head file')
		const header = readGGUFHeader(bytes)
		const data = bytes.subarray(header.offset)
		await expect(
			createHead(new MemorySource(buildGGUF(new Map(), header.tensors, data)), { backbone }),
		).rejects.toMatchObject({ code: 'RECORD' })
		await expect(
			createHead(
				new MemorySource(
					buildGGUF(
						header.metadata,
						header.tensors.filter((tensor) => tensor.name !== 'head.scale'),
						data,
					),
				),
				{ backbone },
			),
		).rejects.toMatchObject({ code: 'FORMAT' })
		await expect(
			createHead(new MemorySource(bytes), { backbone, signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('creates an infer judge over the backbone and its heads', async () => {
		const backbone = requireValue(held.backbone, 'the backbone')
		const bytes = requireValue(held.bytes, 'the head file')
		const judge = createInferJudge({
			backbone,
			heads: [await createHead(new MemorySource(bytes), { backbone })],
		})
		expect(judge).toBeInstanceOf(InferJudge)
		expect(judge.name).toBe('infer')
	})
})

describe('createSampler', () => {
	it('creates a sampler under its options, reporting its seed', () => {
		const sampler = createSampler({ temperature: 0.8, topK: 40, topP: 0.9, seed: 7 })
		expect(sampler).toBeInstanceOf(Sampler)
		expect(sampler.seed).toBe(7)
	})

	it('creates a greedy sampler with a drawn seed when given no options', () => {
		const sampler = createSampler()
		expect(sampler.sample(Float32Array.from([1, 3, 3, 2]))).toBe(1)
		expect(isSeed(sampler.seed)).toBe(true)
	})

	it('refuses options out of range with ARGUMENT', () => {
		const refusal = captureError(() => createSampler({ topP: 0 }))
		expect(isInferError(refusal) && [refusal.code, refusal.context]).toStrictEqual([
			'ARGUMENT',
			{ topP: 0 },
		])
	})
})

describe('createPeerHandler', () => {
	it('creates a handler that answers a probe frame with a host reading frame', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const handler = createPeerHandler({ backbone })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		const { reading } = await peer.probe()
		expect(reading.threads).toBeGreaterThanOrEqual(1)
		expect(reading.base).toBe(backbone.digest)
	})

	it('refuses a slots count that is no positive integer with ARGUMENT', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		for (const slots of [0, -1, 1.5, Number.NaN]) {
			const refusal = captureError(() => createPeerHandler({ backbone, slots }))
			expect(isInferError(refusal) && [refusal.code, refusal.context]).toStrictEqual([
				'ARGUMENT',
				{ slots },
			])
		}
	})

	it('accepts the one-slot and the default-slot handlers', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		expect(typeof createPeerHandler({ backbone, slots: 1 })).toBe('function')
		expect(typeof createPeerHandler({ backbone })).toBe('function')
	})
})

describe('createPeer', () => {
	it('creates a peer that carries a probe through its handler', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone }),
			binding: await computeBindingKey(backbone),
			timeout: 5000,
		})
		onTestFinished(() => peer.destroy())
		expect(peer).toBeInstanceOf(Peer)
		expect((await peer.probe()).link.latency).toBeGreaterThan(0)
	})

	it('refuses a binding key that is not 8 bytes with ARGUMENT', () => {
		const refusal = captureError(() =>
			createPeer({ handler: async () => new Uint8Array(16), binding: new Uint8Array(7) }),
		)
		expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
	})

	it('refuses a timeout the timeout package rejects with ARGUMENT', () => {
		for (const timeout of [-1, 1.5, Number.NaN, MAX_TIMEOUT_MS + 1]) {
			const refusal = captureError(() =>
				createPeer({
					handler: async () => new Uint8Array(16),
					binding: new Uint8Array(8),
					timeout,
				}),
			)
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		}
	})
})

describe('createSpeculator', () => {
	it('creates a speculator over a drafter and a verifier', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const speculator = createSpeculator({ drafter: backbone, verifier: backbone, count: 3 })
		onTestFinished(() => speculator.destroy())
		expect(speculator).toBeInstanceOf(Speculator)
	})

	it('refuses a count that is no positive integer with ARGUMENT', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		for (const count of [0, -2, 1.5]) {
			const refusal = captureError(() =>
				createSpeculator({ drafter: backbone, verifier: backbone, count }),
			)
			expect(isInferError(refusal) && [refusal.code, refusal.context]).toStrictEqual([
				'ARGUMENT',
				{ count },
			])
		}
	})

	it('refuses a margin that is negative or not finite with ARGUMENT', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		for (const margin of [-0.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			const refusal = captureError(() =>
				createSpeculator({ drafter: backbone, verifier: backbone, margin }),
			)
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		}
	})
})

describe('createChatTemplate', () => {
	it('creates a chat template that renders with its special-token texts', () => {
		const template = createChatTemplate({
			source: '{{ bos_token }}{% for m in messages %}{{ m.content }}{{ eos_token }}{% endfor %}',
			bosToken: '<s>',
			eosToken: '</s>',
		})
		expect(template).toBeInstanceOf(ChatTemplate)
		expect(template.render([{ id: 'm1', role: 'user', content: 'Hi' }])).toBe('<s>Hi</s>')
	})

	it('refuses as the constructor does', () => {
		const format = captureError(() => createChatTemplate({ source: '{{ x | upper }}' }))
		expect(isInferError(format) && [format.code, format.context?.feature]).toStrictEqual([
			'FORMAT',
			'upper',
		])
		const argument = captureError(() => Reflect.apply(createChatTemplate, undefined, ['{{ x }}']))
		expect(isInferError(argument) && argument.code).toBe('ARGUMENT')
	})
})

describe('createInferProvider', () => {
	it('creates an infer provider over a backbone that names its model by the base digest', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: new SerialExecutor(),
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const provider = createInferProvider({ backbone, sampler: { temperature: 0 }, limit: 2 })
		expect(provider).toBeInstanceOf(InferProvider)
		expect(provider.model).toBe(`infer:${backbone.digest}`)
		expect(
			await provider.generate(
				[{ id: 'm1', role: 'user', content: 'hi' }],
				AbortSignal.timeout(MAX_TIMEOUT_MS),
			),
		).toMatchObject({ usage: { prompt: 21, completion: 2, total: 23 }, truncated: true })
	})

	it('refuses as the constructor does', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: new SerialExecutor(),
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		const format = captureError(() => createInferProvider({ backbone }))
		expect(isInferError(format) && format.code).toBe('FORMAT')
		const argument = captureError(() => createInferProvider({ backbone, limit: 0 }))
		expect(isInferError(argument) && [argument.code, argument.context]).toStrictEqual([
			'ARGUMENT',
			{ limit: 0 },
		])
	})
})

describe('createHTTPSource', () => {
	const bytes = Uint8Array.from({ length: 64 }, (_, index) => index)
	const url = new URL('https://models.test/model.gguf')

	it('reads the size from a one-byte range request', async () => {
		const fixture = createRangeFetch(bytes)
		const source = await createHTTPSource(url, {
			fetch: fixture.fetch,
			headers: { authorization: 'Bearer t' },
		})
		expect(source.size).toBe(64)
		expect(fixture.recorder.calls[0]?.[0]).toBe('bytes=0-0')
		expect(fixture.recorder.calls[0]?.[1].get('authorization')).toBe('Bearer t')
		expect(Array.from(await source.read(5, 2))).toStrictEqual([5, 6])
		expect(fixture.recorder.calls[1]?.[0]).toBe('bytes=5-6')
		expect(fixture.recorder.calls[1]?.[1].get('authorization')).toBe('Bearer t')
	})

	it('refuses a server that ignores ranges, hides Content-Range, or answers an error, with SOURCE', async () => {
		for (const options of [{ ranges: false }, { expose: false }, { status: 404 }, { skew: 1 }]) {
			await expect(
				createHTTPSource(url, { fetch: createRangeFetch(bytes, options).fetch }),
			).rejects.toMatchObject({
				code: 'SOURCE',
			})
		}
		await expect(
			createHTTPSource(url, { fetch: createRangeFetch(new Uint8Array(0)).fetch }),
		).rejects.toMatchObject({
			code: 'SOURCE',
		})
	})

	it('rejects with ABORT for an aborted signal', async () => {
		const fixture = createRangeFetch(bytes, { hold: true })
		await expect(
			createHTTPSource(url, { fetch: fixture.fetch, signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ code: 'ABORT' })
		const controller = new AbortController()
		const pending = createHTTPSource(url, { fetch: fixture.fetch, signal: controller.signal })
		controller.abort()
		await expect(pending).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('createAdapter', () => {
	it('loads a GGUF LoRA file, applies initial scale, and verifies binding against a backbone', async () => {
		const base = buildTinyBase()
		const backbone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
		})
		onTestFinished(() => backbone.destroy())
		const bytes = buildTinyAdapterGGUF(
			backbone.architecture,
			[
				[0, 'attn_q'],
				[1, 'ffn_up'],
			],
			{ base: backbone.digest, seed: 29 },
		)
		const adapter = await createAdapter(new MemorySource(bytes), { backbone, scale: 0.5 })
		expect(adapter).toBeInstanceOf(Adapter)
		expect(adapter.scale).toBe(0.5)
		expect(adapter.base).toBe(backbone.digest)
		const adaptedBackbone = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
			adapter,
		})
		onTestFinished(() => adaptedBackbone.destroy())
		expect(adaptedBackbone.adapter).toBe(adapter)
		const mismatchedBytes = buildTinyAdapterGGUF(backbone.architecture, [[0, 'attn_q']], {
			base: 'f'.repeat(64),
			seed: 31,
		})
		await expect(
			createAdapter(new MemorySource(mismatchedBytes), { backbone }),
		).rejects.toMatchObject({ code: 'BINDING' })
		const mismatchedAdapter = await createAdapter(new MemorySource(mismatchedBytes))
		await expect(
			createBackbone(new MemorySource(base), {
				executor: createSerialExecutor(),
				strict: true,
				limit: 12,
				adapter: mismatchedAdapter,
			}),
		).rejects.toMatchObject({ code: 'BINDING' })
		await expect(
			createAdapter(new MemorySource(bytes), { scale: Number.NaN }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			createAdapter(new MemorySource(bytes), { signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('graphics factories', () => {
	it('rejects with HOST in Node when neither options.device nor navigator.gpu exists, and ABORT when pre-aborted', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		await expect(
			createGraphicsForward({ context: options.context, weights: options.weights }),
		).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
		await expect(
			createGraphicsBackward({ context: options.context, weights: options.weights }),
		).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
		const stop = new AbortController()
		stop.abort()
		await expect(
			createGraphicsForward({ context: options.context, weights: options.weights }, stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })
		await expect(
			createGraphicsBackward({ context: options.context, weights: options.weights }, stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('refuses unknown keys, owned overrides, null options bags, and null devices with ARGUMENT across graphics factories', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		const backbone = new Backbone(options)
		onTestFinished(() => backbone.destroy())
		const encoderBytes = new Uint8Array(64)
		const drafterBytes = buildTinyDrafterFile()
		const encoderFaults: readonly unknown[] = [
			{ typo: 1 },
			{ owned: true },
			null,
			{ device: null },
			{ signal: { aborted: true } },
			{ signal: 42 },
		]
		const forwardFaults: readonly unknown[] = [
			{ context: options.context, weights: options.weights, typo: 1 },
			{ context: options.context, weights: options.weights, owned: true },
			null,
			{ context: options.context, weights: options.weights, device: null },
			{ context: options.context, weights: options.weights, cache: 'Q4_K' },
			{
				context: { ...options.context, strict: true },
				weights: options.weights,
				cache: 'F16',
			},
			{
				context: { ...options.context, strict: false },
				weights: options.weights,
				cache: 'Q8_0',
			},
			{
				context: {
					...options.context,
					strict: false,
					architecture: { ...options.context.architecture, head: 7 },
				},
				weights: options.weights,
				cache: 'F16',
			},
		]
		const backwardFaults: readonly unknown[] = [
			{ context: options.context, weights: options.weights, typo: 1 },
			{ context: options.context, weights: options.weights, owned: true },
			null,
			{ context: options.context, weights: options.weights, device: null },
			{ context: options.context, weights: options.weights, cap: 0 },
			{ context: options.context, weights: options.weights, cap: -1 },
			{ context: options.context, weights: options.weights, cap: 1.5 },
			{ context: options.context, weights: options.weights, cap: Number.NaN },
			{ context: options.context, weights: options.weights, cap: '65536' },
		]
		const drafterFaults: readonly unknown[] = [
			{ backbone, typo: 1 },
			{ backbone, owned: true },
			null,
			{ backbone, device: null },
			{ backbone, signal: { aborted: true } },
			{ backbone, signal: 42 },
		]
		for (const bad of encoderFaults) {
			await expect(
				Reflect.apply(createGraphicsEncoder, undefined, [new MemorySource(encoderBytes), bad]),
			).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
		}
		for (const bad of forwardFaults) {
			await expect(Reflect.apply(createGraphicsForward, undefined, [bad])).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
		}
		for (const bad of backwardFaults) {
			await expect(Reflect.apply(createGraphicsBackward, undefined, [bad])).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
		}
		for (const bad of drafterFaults) {
			await expect(
				Reflect.apply(createGraphicsDrafter, undefined, [new MemorySource(drafterBytes), bad]),
			).rejects.toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})
})

describe('createCLIPTokenizer', () => {
	it('loads a CLIPTokenizer from Hugging Face tokenizer files and from embedded GGUF metadata', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 11)
		const fromHF = await createCLIPTokenizer(fixture.source.tokenizer)
		const fromGGUF = await createCLIPTokenizer(new MemorySource(fixture.gguf))
		expect(fromHF).toBeInstanceOf(CLIPTokenizer)
		expect(fromGGUF).toBeInstanceOf(CLIPTokenizer)
		expect(fromHF.encode('a red apple')).toStrictEqual(fromGGUF.encode('a red apple'))
		expect(fromHF.decode(fromHF.encode('a red apple'))).toBe('a red apple')
	})

	it('refuses invalid sources, non-AbortSignal signals, and aborted signals with ARGUMENT or ABORT', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 11)
		await expect(Reflect.apply(createCLIPTokenizer, undefined, [null])).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
		})
		await expect(
			Reflect.apply(createCLIPTokenizer, undefined, [fixture.source.tokenizer, { aborted: true }]),
		).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { field: 'signal' },
		})
		await expect(
			createCLIPTokenizer(fixture.source.tokenizer, AbortSignal.abort()),
		).rejects.toMatchObject({
			name: 'InferError',
			code: 'ABORT',
		})
	})
})

describe('createDiffuser', () => {
	it('loads HF single, HF sharded, GGUF, and tokenizer-less single-file safetensors with explicit tokenizer sources', async () => {
		const sd1 = buildDiffuserFixture('sd1', 'F16', 19)
		const sdxs = buildDiffuserFixture('sdxs', 'F16', 23)

		const hfDiffuser = await createDiffuser(sd1.source, { limit: 32, strict: true })
		const shardedDiffuser = await createDiffuser(sd1.sharded, { limit: 32, strict: true })
		const ggufDiffuser = await createDiffuser(new MemorySource(sdxs.gguf), {
			limit: 32,
			strict: true,
		})
		onTestFinished(async () => {
			await Promise.all([hfDiffuser.destroy(), shardedDiffuser.destroy(), ggufDiffuser.destroy()])
		})
		expect(hfDiffuser).toBeInstanceOf(Diffuser)
		expect(shardedDiffuser).toBeInstanceOf(Diffuser)
		expect(ggufDiffuser).toBeInstanceOf(Diffuser)

		const [hfRes, shardedRes, ggufRes] = await Promise.all([
			hfDiffuser.generate({ prompt: 'a red apple', steps: 1, guidance: 1, seed: 5 }),
			shardedDiffuser.generate({ prompt: 'a red apple', steps: 1, guidance: 1, seed: 5 }),
			ggufDiffuser.generate({ prompt: 'a red apple', steps: 1, seed: 5 }),
		])
		expect(Array.from(shardedRes.raster.samples)).toStrictEqual(Array.from(hfRes.raster.samples))
		expect(ggufRes.raster.samples).toHaveLength(32 * 32 * 3)

		// Combined single-file safetensors carries no tokenizer; accepts CLIPTokenizer, DiffuserTokenizerSource, or GGUF source.
		const header = readGGUFHeader(sdxs.gguf)
		const combinedSafetensors = buildFixtureSafetensors(
			header.tensors.map((tensor) => ({
				name: tensor.name,
				dtype: 'F16',
				shape: tensor.dimensions.toReversed(),
				bytes: sdxs.gguf.subarray(
					header.offset + tensor.offset,
					header.offset + tensor.offset + computeTensorBytes(tensor),
				),
			})),
		)
		const singleSource = new MemorySource(combinedSafetensors)
		await expect(createDiffuser(singleSource, { limit: 32 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { field: 'tokenizer' },
		})

		const explicitTokenizer = await createCLIPTokenizer(sdxs.source.tokenizer)
		const fromInstance = await createDiffuser(singleSource, {
			limit: 32,
			strict: true,
			tokenizer: explicitTokenizer,
		})
		const fromTokSource = await createDiffuser(singleSource, {
			limit: 32,
			strict: true,
			tokenizer: sdxs.source.tokenizer,
		})
		const fromGGUFTok = await createDiffuser(singleSource, {
			limit: 32,
			strict: true,
			tokenizer: new MemorySource(sdxs.gguf),
		})
		onTestFinished(async () => {
			await Promise.all([fromInstance.destroy(), fromTokSource.destroy(), fromGGUFTok.destroy()])
		})
		const [instRes, srcRes, ggufTokRes] = await Promise.all([
			fromInstance.generate({ prompt: 'a red apple', steps: 1, seed: 5 }),
			fromTokSource.generate({ prompt: 'a red apple', steps: 1, seed: 5 }),
			fromGGUFTok.generate({ prompt: 'a red apple', steps: 1, seed: 5 }),
		])
		expect(Array.from(instRes.raster.samples)).toStrictEqual(Array.from(ggufRes.raster.samples))
		expect(Array.from(srcRes.raster.samples)).toStrictEqual(Array.from(ggufRes.raster.samples))
		expect(Array.from(ggufTokRes.raster.samples)).toStrictEqual(Array.from(ggufRes.raster.samples))
	})

	it('refuses invalid input options with ARGUMENT and pre-aborted signals with ABORT', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 29)
		for (const bad of [null, { limit: 0 }] as const) {
			await expect(
				Reflect.apply(createDiffuser, undefined, [fixture.source, bad]),
			).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT' })
		}
		for (const [bad, field] of [
			[{ typo: 1 }, 'typo'],
			[{ strict: 'yes' }, 'strict'],
			[{ tokenizer: 42 }, 'tokenizer'],
			[{ signal: { aborted: true } }, 'signal'],
		] as const) {
			await expect(
				Reflect.apply(createDiffuser, undefined, [fixture.source, bad]),
			).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT', context: { field } })
		}
		await expect(
			createDiffuser(fixture.source, { limit: 32, signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ name: 'InferError', code: 'ABORT' })
	})
})

describe('createGraphicsDiffuser', () => {
	it('rejects with HOST in Node when neither device nor navigator.gpu exists, ARGUMENT on missing tokenizer or bad options, and ABORT when pre-aborted', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 31)
		await expect(createGraphicsDiffuser(fixture.source, { limit: 32 })).rejects.toMatchObject({
			name: 'InferError',
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
		await expect(
			createGraphicsDiffuser(fixture.source, { limit: 32, signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ name: 'InferError', code: 'ABORT' })

		const header = readGGUFHeader(fixture.gguf)
		const combinedSafetensors = buildFixtureSafetensors(
			header.tensors.map((tensor) => ({
				name: tensor.name,
				dtype: 'F16',
				shape: tensor.dimensions.toReversed(),
				bytes: fixture.gguf.subarray(
					header.offset + tensor.offset,
					header.offset + tensor.offset + computeTensorBytes(tensor),
				),
			})),
		)
		await expect(
			createGraphicsDiffuser(new MemorySource(combinedSafetensors), { limit: 32 }),
		).rejects.toMatchObject({
			name: 'InferError',
			code: 'ARGUMENT',
			context: { field: 'tokenizer' },
		})

		const faults: readonly unknown[] = [
			null,
			{ typo: 1 },
			{ owned: true },
			{ device: null },
			{ limit: 0 },
			{ tokenizer: 42 },
			{ signal: { aborted: true } },
			{ signal: 42 },
		]
		for (const bad of faults) {
			await expect(
				Reflect.apply(createGraphicsDiffuser, undefined, [fixture.source, bad]),
			).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT' })
		}
	})

	it('destroys an internally requested device on startup failure and leaves a borrowed device open', async () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 37)
		const ownedDeviceEnds = createRecorder()
		const scopes = createRecorder()
		const writes = createRecorder()
		const bufferEnds = createRecorder()
		const ownedDevice = {
			limits: {
				maxBufferSize: 2 ** 32,
				maxStorageBufferBindingSize: 2 ** 32,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: 256,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			},
			features: new Set<string>(),
			lost: new Promise<never>(() => undefined),
			pushErrorScope: scopes.handler,
			queue: { writeBuffer: writes.handler },
			destroy: ownedDeviceEnds.handler,
		}
		Object.assign(ownedDevice.queue, { onSubmittedWorkDone: async () => undefined })
		Object.assign(ownedDevice, {
			popErrorScope: async () => null,
			createBuffer: () => ({ destroy: bufferEnds.handler }),
			createBindGroupLayout: () => ({}),
		})
		const originalGpu = Object.getOwnPropertyDescriptor(globalThis.navigator, 'gpu')
		Object.defineProperty(globalThis.navigator, 'gpu', {
			configurable: true,
			value: {
				requestAdapter: async () => ({
					features: new Set<string>(),
					limits: ownedDevice.limits,
					requestDevice: async () => ownedDevice,
				}),
			},
		})
		onTestFinished(() => {
			if (originalGpu === undefined) {
				Reflect.deleteProperty(globalThis.navigator, 'gpu')
			} else {
				Object.defineProperty(globalThis.navigator, 'gpu', originalGpu)
			}
		})
		const mismatchedTokenizer = new CLIPTokenizer({
			tokens: ['<|startoftext|>', '<|endoftext|>', 'x</w>'],
			merges: [],
			begin: 0,
			end: 1,
			pad: 1,
			length: fixture.architecture.clip.length,
		})
		await expect(
			createGraphicsDiffuser(fixture.source, { limit: 32, tokenizer: mismatchedTokenizer }),
		).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT' })
		expect(ownedDeviceEnds.count).toBe(1)

		const borrowedDeviceEnds = createRecorder()
		const borrowedDevice = { ...ownedDevice, destroy: borrowedDeviceEnds.handler }
		await expect(
			Reflect.apply(createGraphicsDiffuser, undefined, [
				fixture.source,
				{ limit: 32, tokenizer: mismatchedTokenizer, device: borrowedDevice },
			]),
		).rejects.toMatchObject({ name: 'InferError', code: 'ARGUMENT' })
		expect(borrowedDeviceEnds.count).toBe(0)
	})
})
