import type { Message } from '@orkestrel/agent'
import type { ChatTemplateRenderOptions } from '@src/core'
import type { LlamaServerHandle } from '../../setupLlamacpp.js'
import { join } from 'node:path'
import { requireValue } from '@orkestrel/test'
import { ChatTemplate } from '@src/core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	applyLlamaTemplate,
	readGGUFTemplate,
	resolveLlamaServerPath,
	startLlamaServer,
} from '../../setupLlamacpp.js'
import { OLLAMA_MODELS, QWEN35_PIN } from '../../setupServer.js'

describe('llama-server /apply-template parity', () => {
	const executable = resolveLlamaServerPath()
	const smollmModel = requireValue(OLLAMA_MODELS.find((entry) => entry.key === 'q8')).path
	const qwenModel = join(QWEN35_PIN.root, 'model.gguf')

	describe('the SmolLM2-135M-Instruct template', () => {
		const held: { server?: LlamaServerHandle; template?: ChatTemplate } = {}

		beforeAll(async () => {
			const artifact = await readGGUFTemplate(smollmModel)
			held.template = new ChatTemplate(artifact)
			held.server = await startLlamaServer({ executable, modelPath: smollmModel })
		}, 45_000)

		afterAll(async () => {
			await held.server?.stop()
		})

		it('matches llama-server byte for byte across system, multi-turn, and generation prompt renders', async () => {
			const activeServer = requireValue(held.server)
			const activeTemplate = requireValue(held.template)
			const cases: ReadonlyArray<{
				readonly messages: readonly Message[]
				readonly addGenerationPrompt: boolean
			}> = [
				{
					messages: [{ id: 'm1', role: 'user', content: 'Hi' }],
					addGenerationPrompt: false,
				},
				{
					messages: [
						{ id: 'm1', role: 'system', content: 'Answer concisely.' },
						{ id: 'm2', role: 'user', content: 'Name a color.' },
						{ id: 'm3', role: 'assistant', content: 'Blue.' },
						{ id: 'm4', role: 'user', content: 'Another?' },
					],
					addGenerationPrompt: true,
				},
				{
					messages: [],
					addGenerationPrompt: true,
				},
			]
			for (const entry of cases) {
				const actual = activeTemplate.render(entry.messages, {
					addGenerationPrompt: entry.addGenerationPrompt,
				})
				const expected = await applyLlamaTemplate(activeServer.url, entry.messages, {
					addGenerationPrompt: entry.addGenerationPrompt,
				})
				expect(actual).toBe(expected)
			}
		})

		it('diverges on the negative control when addGenerationPrompt flips', async () => {
			const activeServer = requireValue(held.server)
			const activeTemplate = requireValue(held.template)
			const messages: readonly Message[] = [{ id: 'm1', role: 'user', content: 'Hello' }]
			const actual = activeTemplate.render(messages, { addGenerationPrompt: false })
			const opposite = await applyLlamaTemplate(activeServer.url, messages, {
				addGenerationPrompt: true,
			})
			expect(actual).not.toBe(opposite)
		})
	})

	describe('the Qwen3.5-0.8B template', () => {
		const held: { server?: LlamaServerHandle; template?: ChatTemplate } = {}

		beforeAll(async () => {
			const artifact = await readGGUFTemplate(qwenModel)
			held.template = new ChatTemplate(artifact)
			held.server = await startLlamaServer({ executable, modelPath: qwenModel })
		}, 45_000)

		afterAll(async () => {
			await held.server?.stop()
		})

		it('matches llama-server byte for byte across enableThinking, tools, tool_calls, and reasoning_content', async () => {
			const activeServer = requireValue(held.server)
			const activeTemplate = requireValue(held.template)
			const tools: NonNullable<ChatTemplateRenderOptions['tools']> = [
				{
					name: 'weather',
					description: 'Look up current weather.',
					parameters: {
						type: 'object',
						properties: { city: { type: 'string' } },
						required: ['city'],
					},
				},
			]
			const conversation: readonly Message[] = [
				{ id: 'm1', role: 'system', content: 'Use tools when needed.' },
				{ id: 'm2', role: 'user', content: 'What is the weather in Boston?' },
				{
					id: 'm3',
					role: 'assistant',
					content: '',
					thinking: 'Need weather lookup.',
					calls: [{ id: 'call_1', name: 'weather', arguments: { city: 'Boston' } }],
				},
				{ id: 'm4', role: 'tool', content: '{"temp": 20}', call: 'call_1' },
			]
			for (const enableThinking of [true, false]) {
				const actual = activeTemplate.render(conversation, {
					addGenerationPrompt: true,
					tools,
					enableThinking,
				})
				const expected = await applyLlamaTemplate(activeServer.url, conversation, {
					addGenerationPrompt: true,
					tools,
					enableThinking,
				})
				expect(actual).toBe(expected)
			}
		})

		it('diverges on the negative control when enableThinking flips', async () => {
			const activeServer = requireValue(held.server)
			const activeTemplate = requireValue(held.template)
			const messages: readonly Message[] = [{ id: 'm1', role: 'user', content: 'Think carefully.' }]
			const thinkingOn = activeTemplate.render(messages, {
				addGenerationPrompt: true,
				enableThinking: true,
			})
			const thinkingOff = await applyLlamaTemplate(activeServer.url, messages, {
				addGenerationPrompt: true,
				enableThinking: false,
			})
			expect(thinkingOn).not.toBe(thinkingOff)
		})
	})
})
