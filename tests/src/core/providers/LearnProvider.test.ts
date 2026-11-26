import type { AgentChunk } from '@orkestrel/agent'
import { createAgent, isProviderAbortError } from '@orkestrel/agent'
import { captureError } from '@orkestrel/test'
import {
	createBackbone,
	createLearnProvider,
	createSampler,
	GGUF_KEYS,
	isLearnError,
	LEARN_MODEL_PREFIX,
	LEARN_PROVIDER_NAME,
	LearnProvider,
	MemorySource,
	QWEN35_CHAT_TEMPLATE,
	SerialExecutor,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildProviderChatBase,
	buildTinyBase,
	buildTinyChatBase,
	buildTinyHybridChatBase,
	collectGeneration,
	collectProviderStream,
	createRecordingExecutor,
	GENERATION_CHAT_PROMPT,
	HYBRID_CHAT_LIMIT,
	HYBRID_CHAT_PROMPT,
	HYBRID_CHAT_REPLY,
	HYBRID_CHAT_SAMPLINGS,
	PROVIDER_ADMISSIONS,
	PROVIDER_CASES,
	PROVIDER_MESSAGES,
	PROVIDER_REFUSALS,
	PROVIDER_STREAMS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
} from '../../../setup.js'

const CHAT = buildTinyChatBase()
const HYBRID_CHAT = buildTinyHybridChatBase()
const SIGNAL = new AbortController().signal
const BLOCKS = 4 * TINY_ARCHITECTURE.layers
const HYBRID_BLOCKS = 4 * TINY_HYBRID_ARCHITECTURE.layers

describe('LearnProvider', () => {
	it.each(PROVIDER_STREAMS)(
		'streams a reply through createAgent whose token chunks join to its content, %s',
		async (_name, sampler, draws) => {
			const backbone = await createBackbone(new MemorySource(CHAT), {
				executor: new SerialExecutor(),
				strict: true,
				limit: 32,
			})
			onTestFinished(() => backbone.destroy())
			const provider = new LearnProvider({ backbone, sampler })
			const run = createAgent(provider).stream({ prompt: { content: 'hi' } })
			const chunks: AgentChunk[] = []
			for await (const chunk of run.events) chunks.push(chunk)
			const result = await run.result
			const tokens = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
			const usages = chunks.flatMap((chunk) => (chunk.category === 'usage' ? [chunk.usage] : []))
			const [generated, reason] = await collectGeneration(
				backbone.generate(backbone.tokenizer.encode(GENERATION_CHAT_PROMPT), {
					sampler: createSampler(draws),
				}),
			)
			expect(reason).toBe('context')
			expect(tokens.length).toBeGreaterThan(1)
			expect(tokens.join('')).toBe(result.content)
			expect(result.content).toBe(backbone.tokenizer.decode(generated))
			expect(result).toMatchObject({
				partial: false,
				usage: { prompt: 21, completion: generated.length, total: 21 + generated.length },
			})
			expect(usages).toStrictEqual([result.usage])
			expect(await provider.generate(PROVIDER_MESSAGES, SIGNAL)).toStrictEqual({
				content: result.content,
				usage: result.usage,
				truncated: true,
			})
		},
	)

	it.each(PROVIDER_CASES)(
		'ends with $reason, its deltas joining to its content, truncated only at a limit, and usage counting the prompt and every draw',
		async (entry) => {
			const recording = createRecordingExecutor(new SerialExecutor())
			const backbone = await createBackbone(new MemorySource(CHAT), {
				executor: recording.executor,
				strict: true,
				limit: entry.context,
			})
			onTestFinished(() => backbone.destroy())
			const provider = new LearnProvider({ backbone, ...entry.options })
			const [deltas, result] = await collectProviderStream(
				provider.stream(PROVIDER_MESSAGES, SIGNAL),
			)
			const forwards = recording.multiplies.count / (BLOCKS + 1)
			expect(deltas.map((delta) => delta.text)).toStrictEqual(entry.deltas)
			expect(deltas.every((delta) => delta.channel === 'content')).toBe(true)
			expect(deltas.map((delta) => delta.text).join('')).toBe(result.content)
			expect(result).toStrictEqual(entry.result)
			expect(result.truncated === true).toBe(entry.reason === 'limit' || entry.reason === 'context')
			expect(result.usage?.prompt).toBe(recording.multiplies.calls[0]?.[0].count)
			expect(result.usage?.prompt).toBe(backbone.tokenizer.encode(GENERATION_CHAT_PROMPT).length)
			expect(result.usage?.completion).toBe(forwards)
			expect(await provider.generate(PROVIDER_MESSAGES, SIGNAL)).toStrictEqual(entry.result)
		},
	)

	it.each(PROVIDER_REFUSALS)(
		'refuses %s with ARGUMENT, named in its context, before any forward',
		async (_name, request, context) => {
			const recording = createRecordingExecutor(new SerialExecutor())
			const backbone = await createBackbone(new MemorySource(CHAT), {
				executor: recording.executor,
				limit: 32,
			})
			onTestFinished(() => backbone.destroy())
			const provider = new LearnProvider({ backbone })
			const generated = await provider
				.generate(request.messages, SIGNAL, request.tools, request.options)
				.catch((error: unknown) => error)
			const streamed = await provider
				.stream(request.messages, SIGNAL, request.tools, request.options)
				.next()
				.catch((error: unknown) => error)
			for (const error of [generated, streamed]) {
				expect(isLearnError(error) && [error.code, error.context]).toStrictEqual([
					'ARGUMENT',
					context,
				])
			}
			expect(recording.multiplies.count).toBe(0)
		},
	)

	it.each(PROVIDER_ADMISSIONS)(
		'admits %s, which asks for nothing it refuses',
		async (_name, request) => {
			const backbone = await createBackbone(new MemorySource(CHAT), {
				executor: new SerialExecutor(),
				strict: true,
				limit: 32,
			})
			onTestFinished(() => backbone.destroy())
			const provider = new LearnProvider({ backbone, sampler: { temperature: 0 }, limit: 2 })
			expect(
				await provider.generate(request.messages, SIGNAL, request.tools, request.options),
			).toStrictEqual({
				content: '\n\n',
				usage: { prompt: 21, completion: 2, total: 23 },
				truncated: true,
			})
		},
	)

	it('ends an abort between tokens and one mid-forward with the text so far, and leaves the backbone writing what a fresh one writes', async () => {
		const reason = new Error('stop')
		const fresh = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => fresh.destroy())
		const alone = await new LearnProvider({
			backbone: fresh,
			sampler: { temperature: 0 },
		}).generate(PROVIDER_MESSAGES, SIGNAL)
		const controller = new AbortController()
		const forward = new AbortController()
		const recording = createRecordingExecutor(new SerialExecutor(), (count) => {
			if (count === BLOCKS + 2) forward.abort(reason)
		})
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: recording.executor,
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const provider = new LearnProvider({ backbone, sampler: { temperature: 0 } })

		const midway = provider.stream(PROVIDER_MESSAGES, forward.signal)
		expect(await midway.next()).toStrictEqual({
			done: false,
			value: { channel: 'content', text: '\n' },
		})
		const cut = await midway.next().catch((error: unknown) => error)
		expect(isProviderAbortError(cut) && [cut.partial, cut.cause]).toStrictEqual([
			{ content: '\n', usage: { prompt: 21, completion: 1, total: 22 } },
			undefined,
		])
		expect(await midway.next()).toStrictEqual({ done: true, value: undefined })
		expect(await provider.generate(PROVIDER_MESSAGES, SIGNAL)).toStrictEqual(alone)

		const between = provider.stream(PROVIDER_MESSAGES, controller.signal)
		expect(await between.next()).toMatchObject({ value: { text: '\n' } })
		expect(await between.next()).toMatchObject({ value: { text: '\n' } })
		controller.abort(reason)
		const stopped = await between.next().catch((error: unknown) => error)
		expect(isProviderAbortError(stopped) && [stopped.partial, stopped.cause]).toStrictEqual([
			{ content: '\n\n', usage: { prompt: 21, completion: 2, total: 23 } },
			undefined,
		])
		expect(await provider.generate(PROVIDER_MESSAGES, SIGNAL)).toStrictEqual(alone)

		const forwarded = recording.multiplies.count
		const early = await provider
			.generate(PROVIDER_MESSAGES, AbortSignal.abort(reason))
			.catch((error: unknown) => error)
		expect(isProviderAbortError(early) && early.partial).toStrictEqual({ content: '' })
		expect(recording.multiplies.count).toBe(forwarded)
		expect(alone.content.startsWith('\n\n')).toBe(true)
	})

	it('settles an agent run aborted mid-stream as partial, holding the token chunks it streamed', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const run = createAgent(new LearnProvider({ backbone, sampler: { temperature: 0 } })).stream({
			prompt: { content: 'hi' },
		})
		const tokens: string[] = []
		for await (const chunk of run.events) {
			if (chunk.category === 'token') tokens.push(chunk.content)
			if (tokens.length === 2) run.abort(new Error('stop'))
		}
		const result = await run.result
		expect([result.partial, result.content]).toStrictEqual([true, tokens.join('')])
		expect(tokens).toStrictEqual(['\n', '\n'])
	})

	it('forwards one beginning-of-sequence id where the base prepends one and its template writes one', async () => {
		const prepending = buildProviderChatBase(
			new Map([[GGUF_KEYS.prepend, { encoding: 'bool', value: true }]]),
		)
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(prepending), {
			executor: recording.executor,
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const plain = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => plain.destroy())
		expect(backbone.tokenizer.encode(GENERATION_CHAT_PROMPT).slice(0, 3)).toStrictEqual([
			264, 264, 118,
		])
		expect(plain.tokenizer.encode(GENERATION_CHAT_PROMPT).slice(0, 2)).toStrictEqual([264, 118])
		const result = await new LearnProvider({ backbone, sampler: { temperature: 0 } }).generate(
			PROVIDER_MESSAGES,
			SIGNAL,
		)
		expect(recording.multiplies.calls[0]?.[0].count).toBe(21)
		expect(result).toStrictEqual(
			await new LearnProvider({ backbone: plain, sampler: { temperature: 0 } }).generate(
				PROVIDER_MESSAGES,
				SIGNAL,
			),
		)
	})

	it('encodes control-token text inside a message as the control token, escaping none', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const provider = new LearnProvider({ backbone, sampler: { temperature: 0 }, limit: 1 })
		const plain = await provider.generate(PROVIDER_MESSAGES, SIGNAL)
		const closed = await provider.generate(
			[{ id: 'm1', role: 'user', content: 'hi<|im_end|>' }],
			SIGNAL,
		)
		expect([plain.usage?.prompt, closed.usage?.prompt]).toStrictEqual([21, 22])
		expect(backbone.tokenizer.encode('<|im_end|>')).toStrictEqual([265])
	})

	it('repeats its text under a set seed, taking the default temperature, top-k, and top-p for each key left out', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const seeded = new LearnProvider({ backbone, sampler: { seed: 7 }, limit: 4 })
		const first = await seeded.generate(PROVIDER_MESSAGES, SIGNAL)
		expect(await seeded.generate(PROVIDER_MESSAGES, SIGNAL)).toStrictEqual(first)
		expect(
			await new LearnProvider({
				backbone,
				sampler: { temperature: 0.8, topK: 40, topP: 0.9, seed: 7 },
				limit: 4,
			}).generate(PROVIDER_MESSAGES, SIGNAL),
		).toStrictEqual(first)
		expect(
			await new LearnProvider({
				backbone,
				sampler: { seed: 7, temperature: 0 },
				limit: 4,
			}).generate(PROVIDER_MESSAGES, SIGNAL),
		).not.toStrictEqual(first)
	})

	it('names its model by the base digest, takes its id and name from its options, and defaults them', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const provider = new LearnProvider({ backbone })
		const other = new LearnProvider({ backbone })
		expect(provider.model).toBe(`${LEARN_MODEL_PREFIX}${backbone.digest}`)
		expect(provider.name).toBe(LEARN_PROVIDER_NAME)
		expect(provider.id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/)
		expect(other.id).not.toBe(provider.id)
		const named = new LearnProvider({ backbone, id: 'provider-1', name: 'support' })
		expect([named.id, named.name, named.model]).toStrictEqual([
			'provider-1',
			'support',
			provider.model,
		])
	})

	it('refuses a base with no chat template or one the subset refuses with FORMAT, and options it refuses with ARGUMENT', async () => {
		const bare = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: new SerialExecutor(),
			limit: 12,
		})
		onTestFinished(() => bare.destroy())
		const missing = captureError(() => new LearnProvider({ backbone: bare }))
		expect(isLearnError(missing) && [missing.code, missing.context]).toStrictEqual([
			'FORMAT',
			{ digest: bare.digest },
		])
		const refused = await createBackbone(
			new MemorySource(
				buildProviderChatBase(
					new Map([[GGUF_KEYS.template, { encoding: 'string', value: '{{ messages | tojson }}' }]]),
				),
			),
			{ executor: new SerialExecutor(), limit: 12 },
		)
		onTestFinished(() => refused.destroy())
		expect(captureError(() => new LearnProvider({ backbone: refused }))).toMatchObject({
			code: 'FORMAT',
		})
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		const sampler = captureError(
			() => new LearnProvider({ backbone, sampler: { temperature: -1, topK: 0 } }),
		)
		expect(isLearnError(sampler) && [sampler.code, sampler.context]).toStrictEqual([
			'ARGUMENT',
			{ temperature: -1, topK: 0 },
		])
		const options = captureError(
			() =>
				new LearnProvider({
					backbone,
					limit: 0,
					stop: ['', 'User:', String.fromCodePoint(0xd800)],
				}),
		)
		expect(isLearnError(options) && [options.code, options.context]).toStrictEqual([
			'ARGUMENT',
			{ limit: 0, stop: [0, 2] },
		])
	})

	it.each(HYBRID_CHAT_SAMPLINGS)(
		'answers one user turn through createAgent on the tiny hybrid chat base under its template option, %s',
		async (_name, options) => {
			const recording = createRecordingExecutor(new SerialExecutor())
			const backbone = await createBackbone(new MemorySource(HYBRID_CHAT), {
				executor: recording.executor,
				strict: true,
				limit: HYBRID_CHAT_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const provider = createLearnProvider({ backbone, template: QWEN35_CHAT_TEMPLATE, ...options })
			const run = createAgent(provider).stream({ prompt: { content: 'hi' } })
			const chunks: AgentChunk[] = []
			for await (const chunk of run.events) chunks.push(chunk)
			const result = await run.result
			const tokens = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
			const usages = chunks.flatMap((chunk) => (chunk.category === 'usage' ? [chunk.usage] : []))
			const prompt = backbone.tokenizer.encode(HYBRID_CHAT_PROMPT).length
			const forwards = recording.multiplies.count / (HYBRID_BLOCKS + 1)
			expect(recording.multiplies.calls[0]?.[0].count).toBe(prompt)
			expect(forwards).toBeGreaterThan(0)
			expect(tokens.join('')).toBe(result.content)
			expect(result.partial).toBe(false)
			expect(result.usage).toStrictEqual({
				prompt,
				completion: forwards,
				total: prompt + forwards,
			})
			expect(usages).toStrictEqual([result.usage])
		},
	)

	it('writes the committed greedy reply on the tiny hybrid chat base, which the backbone alone writes', async () => {
		const backbone = await createBackbone(new MemorySource(HYBRID_CHAT), {
			executor: new SerialExecutor(),
			strict: true,
			limit: HYBRID_CHAT_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const provider = new LearnProvider({
			backbone,
			template: QWEN35_CHAT_TEMPLATE,
			sampler: { temperature: 0 },
			limit: 8,
		})
		const [deltas, result] = await collectProviderStream(provider.stream(PROVIDER_MESSAGES, SIGNAL))
		const [generated] = await collectGeneration(
			backbone.generate(backbone.tokenizer.encode(HYBRID_CHAT_PROMPT), { limit: 8 }),
		)
		expect(deltas.length).toBeGreaterThan(1)
		expect(deltas.map((delta) => delta.text).join('')).toBe(result.content)
		expect(result.content).toBe(backbone.tokenizer.decode(generated))
		expect(result).toStrictEqual(HYBRID_CHAT_REPLY)
	})

	it("renders its template option in place of the base file's, whether that template is admitted, refused, or absent", async () => {
		const options = { executor: new SerialExecutor(), strict: true, limit: HYBRID_CHAT_LIMIT }
		const admitted = await createBackbone(new MemorySource(CHAT), options)
		onTestFinished(() => admitted.destroy())
		const refused = await createBackbone(new MemorySource(HYBRID_CHAT), {
			...options,
			executor: new SerialExecutor(),
		})
		onTestFinished(() => refused.destroy())
		const absent = await createBackbone(new MemorySource(buildTinyBase()), {
			...options,
			executor: new SerialExecutor(),
		})
		onTestFinished(() => absent.destroy())
		expect(captureError(() => new LearnProvider({ backbone: refused }))).toMatchObject({
			code: 'FORMAT',
		})
		expect(captureError(() => new LearnProvider({ backbone: absent }))).toMatchObject({
			code: 'FORMAT',
			context: { digest: absent.digest },
		})
		for (const backbone of [admitted, refused, absent]) {
			const provider = new LearnProvider({
				backbone,
				template: QWEN35_CHAT_TEMPLATE,
				sampler: { temperature: 0 },
				limit: 1,
			})
			const result = await provider.generate(PROVIDER_MESSAGES, SIGNAL)
			expect(result.usage?.prompt).toBe(backbone.tokenizer.encode(HYBRID_CHAT_PROMPT).length)
		}
		const written = new LearnProvider({
			backbone: admitted,
			template: '{% for message in messages %}{{ message.content }}{% endfor %}',
			limit: 1,
		})
		expect((await written.generate(PROVIDER_MESSAGES, SIGNAL)).usage?.prompt).toBe(
			admitted.tokenizer.encode('hi').length,
		)
		const markers = new LearnProvider({
			backbone: admitted,
			template: '{{ bos_token }}{{ eos_token }}',
			limit: 1,
		})
		expect((await markers.generate(PROVIDER_MESSAGES, SIGNAL)).usage?.prompt).toBe(2)
	})

	it('refuses a template option the subset refuses with FORMAT, and one that is not a string with ARGUMENT', async () => {
		const backbone = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 32,
		})
		onTestFinished(() => backbone.destroy())
		expect(
			captureError(() => new LearnProvider({ backbone, template: '{{ messages | tojson }}' })),
		).toMatchObject({ code: 'FORMAT', context: { feature: 'tojson' } })
		for (const given of [null, 7]) {
			const options = { backbone }
			Reflect.set(options, 'template', given)
			expect(captureError(() => new LearnProvider(options))).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('refuses a think of true under a template option before any forward', async () => {
		const recording = createRecordingExecutor(new SerialExecutor())
		const backbone = await createBackbone(new MemorySource(HYBRID_CHAT), {
			executor: recording.executor,
			limit: HYBRID_CHAT_LIMIT,
		})
		onTestFinished(() => backbone.destroy())
		const provider = new LearnProvider({ backbone, template: QWEN35_CHAT_TEMPLATE })
		await expect(
			provider.generate(PROVIDER_MESSAGES, SIGNAL, undefined, { think: true }),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { think: true } })
		expect(recording.multiplies.count).toBe(0)
	})

	it('rejects a prompt that fills the backbone limit and a call on a destroyed backbone with their learn errors', async () => {
		const full = await createBackbone(new MemorySource(CHAT), {
			executor: new SerialExecutor(),
			limit: 21,
		})
		const provider = new LearnProvider({ backbone: full })
		await expect(provider.generate(PROVIDER_MESSAGES, SIGNAL)).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { tokens: 21 },
		})
		await full.destroy()
		const destroyed = await provider
			.generate(PROVIDER_MESSAGES, SIGNAL)
			.catch((error: unknown) => error)
		expect(isLearnError(destroyed) && destroyed.code).toBe('DESTROYED')
		expect(isProviderAbortError(destroyed)).toBe(false)
	})
})
