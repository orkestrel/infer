import type { Message } from '@orkestrel/agent'
import type { ChatTemplateRenderOptions } from '@src/core'
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { isRecord, isString } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import {
	ChatTemplate,
	GGUF_KEYS,
	readGGUF,
	readMetadataInteger,
	readMetadataString,
	readMetadataStrings,
} from '@src/core'
import { createFileSource } from '@src/server'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { OLLAMA_MODELS, QWEN35_PIN } from '../../setupServer.js'
import { readStudyOllamaExecutable } from '../../setupStudy.js'

interface TemplateArtifact {
	readonly source: string
	readonly bosToken?: string
	readonly eosToken?: string
}

interface LlamaServerHandle {
	readonly url: string
	readonly stop: () => Promise<void>
}

function resolveLlamaServerPath(): string {
	const candidates = [
		join(dirname(readStudyOllamaExecutable()), 'lib', 'ollama', 'llama-server.exe'),
		join(homedir(), 'AppData', 'Local', 'Programs', 'Ollama', 'lib', 'ollama', 'llama-server.exe'),
	]
	for (const candidate of candidates) {
		if (existsSync(candidate)) return candidate
	}
	throw new Error(`Missing llama-server.exe at ${candidates.join(' or ')}`)
}

async function readGGUFTemplate(path: string): Promise<TemplateArtifact> {
	const { metadata } = await readGGUF(await createFileSource(path))
	const source = readMetadataString(metadata, GGUF_KEYS.template)
	if (source === undefined) throw new Error(`Missing ${GGUF_KEYS.template} in ${path}`)
	const tokens = readMetadataStrings(metadata, GGUF_KEYS.tokens) ?? []
	const bosId = readMetadataInteger(metadata, GGUF_KEYS.begin)
	const eosId = readMetadataInteger(metadata, GGUF_KEYS.end)
	const bosToken = bosId === undefined ? undefined : tokens[bosId]
	const eosToken = eosId === undefined ? undefined : tokens[eosId]
	return {
		source,
		...(bosToken === undefined ? {} : { bosToken }),
		...(eosToken === undefined ? {} : { eosToken }),
	}
}

async function reserveLoopbackPort(): Promise<number> {
	const server = createServer()
	await new Promise<void>((resolve, reject) => {
		server.once('error', reject)
		server.listen(0, '127.0.0.1', () => resolve())
	})
	const address = server.address()
	await new Promise<void>((resolve, reject) => {
		server.close((error) => (error === undefined ? resolve() : reject(error)))
	})
	if (!isRecord(address) || typeof address.port !== 'number') {
		throw new Error('Failed to reserve an ephemeral loopback port')
	}
	return address.port
}

async function startLlamaServer(executable: string, modelPath: string): Promise<LlamaServerHandle> {
	const port = await reserveLoopbackPort()
	const url = `http://127.0.0.1:${port}`
	const logs: string[] = []
	const state: { exited?: number } = {}
	const child: ChildProcess = spawn(
		executable,
		['-m', modelPath, '--host', '127.0.0.1', '--port', String(port), '-c', '512', '-ngl', '0'],
		{ stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true },
	)
	child.stdout?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.stderr?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.once('exit', (code) => {
		state.exited = code ?? 0
	})
	const deadline = Date.now() + 30_000
	while (Date.now() < deadline) {
		if (state.exited !== undefined) {
			throw new Error(`llama-server exited early with code ${state.exited}:\n${logs.join('')}`)
		}
		try {
			const response = await fetch(`${url}/health`)
			if (response.ok) {
				return {
					url,
					stop: async () => {
						if (child.exitCode === null && child.signalCode === null) {
							child.kill()
							await new Promise<void>((resolve) => {
								const timer = setTimeout(() => {
									if (child.exitCode === null && child.signalCode === null) child.kill('SIGKILL')
									resolve()
								}, 3000)
								child.once('exit', () => {
									clearTimeout(timer)
									resolve()
								})
							})
						}
					},
				}
			}
		} catch {
			// Server socket is not listening yet.
		}
		await new Promise<void>((resolve) => setTimeout(resolve, 100))
	}
	child.kill('SIGKILL')
	throw new Error(`Timed out waiting for llama-server /health:\n${logs.join('')}`)
}

async function applyLlamaTemplate(
	url: string,
	messages: readonly Message[],
	options: {
		readonly addGenerationPrompt?: boolean
		readonly tools?: ChatTemplateRenderOptions['tools']
		readonly enableThinking?: boolean
	},
): Promise<string> {
	const projectedMessages = messages.map((message) => ({
		role: message.role,
		content: message.content,
		...(message.thinking === undefined ? {} : { reasoning_content: message.thinking }),
		...(message.calls === undefined
			? {}
			: {
					tool_calls: message.calls.map((call) => ({
						...(call.id === undefined ? {} : { id: call.id }),
						type: 'function',
						function: {
							name: call.name,
							arguments: JSON.stringify(call.arguments),
						},
					})),
				}),
		...(message.call === undefined ? {} : { tool_call_id: message.call }),
	}))
	const body: Record<string, unknown> = {
		messages: projectedMessages,
		add_generation_prompt: options.addGenerationPrompt ?? false,
	}
	if (options.tools !== undefined) {
		body.tools = options.tools.map((tool) => ({
			type: 'function',
			function: {
				name: tool.name,
				...(tool.description === undefined ? {} : { description: tool.description }),
				...(tool.parameters === undefined ? {} : { parameters: tool.parameters }),
			},
		}))
	}
	if (options.enableThinking !== undefined) {
		body.chat_template_kwargs = { enable_thinking: options.enableThinking }
	}
	const response = await fetch(`${url}/apply-template`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify(body),
	})
	if (!response.ok) {
		throw new Error(
			`llama-server /apply-template failed (${response.status}): ${await response.text()}`,
		)
	}
	const payload: unknown = await response.json()
	if (!isRecord(payload) || !isString(payload.prompt)) {
		throw new Error(`Unexpected /apply-template response: ${JSON.stringify(payload)}`)
	}
	return payload.prompt
}

describe('llama-server /apply-template parity', () => {
	const executable = resolveLlamaServerPath()
	const smollmModel = requireValue(OLLAMA_MODELS.find((entry) => entry.key === 'q8')).path
	const qwenModel = join(QWEN35_PIN.root, 'model.gguf')

	describe('the SmolLM2-135M-Instruct template', () => {
		const held: { server?: LlamaServerHandle; template?: ChatTemplate } = {}

		beforeAll(async () => {
			const artifact = await readGGUFTemplate(smollmModel)
			held.template = new ChatTemplate(artifact)
			held.server = await startLlamaServer(executable, smollmModel)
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
			held.server = await startLlamaServer(executable, qwenModel)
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
