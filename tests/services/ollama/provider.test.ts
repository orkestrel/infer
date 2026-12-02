import type { AgentChunk } from '@orkestrel/agent'
import type { BackboneInterface } from '@src/core'
import { createAgent } from '@orkestrel/agent'
import { requireValue } from '@orkestrel/test'
import {
	createBackbone,
	createChatTemplate,
	createInferProvider,
	createThreadExecutor,
	importBase,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import type { RecordingBackbone } from '../../setup.js'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	createRecordingBackbone,
	SERVICE_MESSAGES,
	SERVICE_QUESTION,
	UNCLEAN_TEXT,
} from '../../setup.js'
import { INSTRUCT_BASE_DIGEST, INSTRUCT_ROOT, readCheckpointFiles } from '../../setupServer.js'

// The exit criterion's real consumer: `createAgent` with its default options streams a reply from a
// learn provider with its default sampler on the Instruct file, through a backbone at its defaults:
// the fast mode and a 128-token limit. The recording backbone runs every call on that backbone and
// records each generation's prompt, tokens, and reason, which the provider's report must match.
describe('an infer provider on SmolLM2-135M-Instruct through createAgent with default options, over 15 Node workers', () => {
	const held: {
		inner?: BackboneInterface
		recording?: RecordingBackbone
		prompt?: readonly number[]
	} = {}

	beforeAll(async () => {
		const files = await readCheckpointFiles(INSTRUCT_ROOT)
		const inner = await createBackbone(
			new MemorySource(importBase(files.weights, files.tokenizer, files.config, files.settings)),
			{ executor: createThreadExecutor(createNodeThreadHost({ size: 15 })) },
		)
		held.inner = inner
		const recording = createRecordingBackbone(inner)
		held.recording = recording
		const { tokenizer } = recording.backbone
		held.prompt = tokenizer.encode(
			createChatTemplate({
				source: requireValue(tokenizer.template, 'the chat template the Instruct file carries'),
				bosToken: tokenizer.decode([requireValue(tokenizer.begin, 'the begin token')]),
				eosToken: tokenizer.decode([requireValue(tokenizer.end, 'the end token')]),
			}).render(SERVICE_MESSAGES, { addGenerationPrompt: true }),
		)
	})

	afterAll(() => held.inner?.destroy())

	it('streams a reply whose token chunks join to its content, the text of its draws, with usage counting the prompt and every draw, and a model stop only at a limit', async () => {
		const inner = requireValue(held.inner, 'the backbone')
		const { backbone, generations } = requireValue(held.recording, 'the recording backbone')
		const { tokenizer } = backbone
		const prompt = requireValue(held.prompt, 'the rendered prompt')
		expect([inner.digest, inner.strict, inner.limit]).toStrictEqual([
			INSTRUCT_BASE_DIGEST,
			false,
			128,
		])
		const provider = createInferProvider({ backbone })
		const run = createAgent(provider).stream({ prompt: { content: SERVICE_QUESTION } })
		const chunks: AgentChunk[] = []
		for await (const chunk of run.events) chunks.push(chunk)
		const result = await run.result
		const deltas = chunks.flatMap((chunk) => (chunk.category === 'token' ? [chunk.content] : []))
		const [sent, tokens, reason] = requireValue(generations.calls.at(-1), 'the recorded generation')
		console.info(
			`createAgent reply on SmolLM2-135M-Instruct at the provider's default sampler: ${JSON.stringify(result.content)}, ${deltas.length} token chunks, ${tokens.length} tokens, ${reason}, usage ${JSON.stringify(result.usage)}`,
		)
		expect(generations.count).toBe(1)
		expect(sent).toStrictEqual(prompt)
		expect(deltas.length).toBeGreaterThan(0)
		expect(deltas.join('')).toBe(result.content)
		expect(result.content).toBe(tokenizer.decode(tokens))
		expect(result.content).not.toMatch(UNCLEAN_TEXT)
		const completion = tokens.length + (reason === 'end' ? 1 : 0)
		expect(result.usage).toStrictEqual({
			prompt: prompt.length,
			completion,
			total: prompt.length + completion,
		})
		expect(result.partial).toBe(false)
		expect(result.stop?.layer).toBe(reason === 'end' ? undefined : 'model')
	})

	it('reports truncated at its token cap, with usage counting the prompt and the capped draws', async () => {
		const { backbone, generations } = requireValue(held.recording, 'the recording backbone')
		const { tokenizer } = backbone
		const prompt = requireValue(held.prompt, 'the rendered prompt')
		const provider = createInferProvider({ backbone, limit: 4 })
		const reply = await provider.generate(SERVICE_MESSAGES, new AbortController().signal)
		const [sent, tokens, reason] = requireValue(generations.calls.at(-1), 'the recorded generation')
		console.info(
			`provider reply at a 4-token cap: ${JSON.stringify(reply.content)}, ${tokens.length} tokens, ${reason}`,
		)
		expect(sent).toStrictEqual(prompt)
		expect(reply.content).toBe(tokenizer.decode(tokens))
		const completion = tokens.length + (reason === 'end' ? 1 : 0)
		expect(reply.usage).toStrictEqual({
			prompt: prompt.length,
			completion,
			total: prompt.length + completion,
		})
		expect(reply.truncated).toBe(reason === 'end' ? undefined : true)
		expect(reason === 'end' || tokens.length === 4).toBe(true)
	})
})
