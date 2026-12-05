import type { Message } from '@orkestrel/agent'
import type { AdapterTarget, Architecture, ChatTemplateRenderOptions } from '@src/core'
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'
import { isArray, isNumber, isRecord, isString, seededRandom } from '@orkestrel/contract'
import { waitForCondition } from '@orkestrel/test'
import { terminateChild } from '@orkestrel/test/server'
import {
	computeTopK,
	GGUF_KEYS,
	readGGUF,
	readMetadataInteger,
	readMetadataString,
	readMetadataStrings,
} from '@src/core'
import { createFileSource } from '@src/server'
import { buildAdapterPair, buildFixtureAdapterGGUF } from './setup.js'
import { readStudyOllamaExecutable } from './setupStudy.js'

/** Describes the handle returned by `startLlamaServer` holding its base URL and termination hook. */
export interface LlamaServerHandle {
	/** Base HTTP origin of the live server (`http://127.0.0.1:<port>`). */
	readonly url: string
	/** Terminates the spawned `llama-server` process tree. */
	readonly stop: () => Promise<void>
}

/** Holds chat template metadata extracted from a GGUF file. */
export interface TemplateArtifact {
	/** Raw Jinja template string from `tokenizer.chat_template`. */
	readonly source: string
	/** Beginning-of-sequence token string if defined in GGUF metadata. */
	readonly bosToken?: string
	/** End-of-sequence token string if defined in GGUF metadata. */
	readonly eosToken?: string
}

/** Holds a single-token completion reading and top log-probabilities returned by `llama-server`. */
export interface ServerCompletionReading {
	/** Top predicted token identifier. */
	readonly token: number
	/** Map from token identifier to natural log-probability. */
	readonly logprobs: ReadonlyMap<number, number>
}

/** Configures startup options accepted by `startLlamaServer`. */
export interface LlamaServerStartOptions {
	/** Filesystem path to the `llama-server` executable. */
	readonly executable: string
	/** Filesystem path to the base GGUF model file. */
	readonly modelPath: string
	/** Optional LoRA adapter GGUF path attached without applying at startup. */
	readonly adapterPath?: string
	/** Startup readiness timeout in milliseconds. */
	readonly timeout?: number
}

/**
 * Resolves the `llama-server.exe` path alongside the configured Ollama binary or local install.
 *
 * @returns Path to an existing `llama-server.exe` binary
 */
export function resolveLlamaServerPath(): string {
	const candidates = [
		join(dirname(readStudyOllamaExecutable()), 'lib', 'ollama', 'llama-server.exe'),
		join(homedir(), 'AppData', 'Local', 'Programs', 'Ollama', 'lib', 'ollama', 'llama-server.exe'),
	]
	for (const candidate of candidates) {
		if (existsSync(candidate)) return candidate
	}
	throw new Error(`Missing llama-server.exe at ${candidates.join(' or ')}`)
}

/**
 * Reads `tokenizer.chat_template` and BOS/EOS tokens from a local GGUF file.
 *
 * @param path - Filesystem path to a GGUF model file
 * @returns Extracted template string and optional boundary tokens
 */
export async function readGGUFTemplate(path: string): Promise<TemplateArtifact> {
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

/**
 * Reserves an available ephemeral TCP port bound to `127.0.0.1`.
 *
 * @returns Port number released after probing
 */
export async function reserveLoopbackPort(): Promise<number> {
	const server = createServer()
	await new Promise<void>((resolve, reject) => {
		server.once('error', reject)
		server.listen(0, '127.0.0.1', () => resolve())
	})
	const address = server.address()
	await new Promise<void>((resolve, reject) => {
		server.close((error) => (error === undefined ? resolve() : reject(error)))
	})
	if (!isRecord(address) || !isNumber(address.port)) {
		throw new Error('Failed to reserve an ephemeral loopback port')
	}
	return address.port
}

/**
 * Spawns `llama-server` on an ephemeral `127.0.0.1` port and waits until `/health` responds OK.
 *
 * @param options - Executable, model path, optional LoRA adapter, and startup timeout
 * @returns Handle holding the live loopback origin and shutdown helper
 */
export async function startLlamaServer(
	options: LlamaServerStartOptions,
): Promise<LlamaServerHandle> {
	const port = await reserveLoopbackPort()
	const url = `http://127.0.0.1:${port}`
	const logs: string[] = []
	const stopController = new AbortController()
	const args = [
		'-m',
		options.modelPath,
		...(options.adapterPath === undefined
			? []
			: ['--lora', options.adapterPath, '--lora-init-without-apply', '-ctk', 'f32', '-ctv', 'f32']),
		'--host',
		'127.0.0.1',
		'--port',
		String(port),
		'-c',
		'512',
		'-ngl',
		'0',
	]
	const child: ChildProcess = spawn(options.executable, args, {
		stdio: ['ignore', 'pipe', 'pipe'],
		windowsHide: true,
	})
	child.stdout?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.stderr?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.once('exit', (code) => {
		stopController.abort(
			new Error(`llama-server exited early with code ${code ?? 0}:\n${logs.join('')}`),
		)
	})
	const budget = options.timeout ?? (options.adapterPath === undefined ? 30_000 : 45_000)
	try {
		await waitForCondition(
			`llama-server /health:\n${logs.join('')}`,
			async () => {
				try {
					const response = await fetch(`${url}/health`)
					return response.ok
				} catch {
					return false
				}
			},
			{ budget, interval: 100, signal: stopController.signal },
		)
		return {
			url,
			stop: () => terminateChild(child),
		}
	} catch (error) {
		await terminateChild(child)
		throw error
	}
}

/**
 * Renders chat messages using a live `llama-server` `/apply-template` endpoint.
 *
 * @param url - Base origin of the running `llama-server`
 * @param messages - Conversation messages to format
 * @param options - Template rendering flags and tool definitions
 * @returns Rendered prompt string returned by `llama-server`
 */
export async function applyLlamaTemplate(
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
		body['tools'] = options.tools.map((tool) => ({
			type: 'function',
			function: {
				name: tool.name,
				...(tool.description === undefined ? {} : { description: tool.description }),
				...(tool.parameters === undefined ? {} : { parameters: tool.parameters }),
			},
		}))
	}
	if (options.enableThinking !== undefined) {
		body['chat_template_kwargs'] = { enable_thinking: options.enableThinking }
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
	if (!isRecord(payload) || !isString(payload['prompt'])) {
		throw new Error(`Unexpected /apply-template response: ${JSON.stringify(payload)}`)
	}
	return payload['prompt']
}

/**
 * Sets adapter scale `0` on a live `llama-server` instance over `POST /lora-adapters`.
 *
 * @param url - Base origin of the running `llama-server`
 * @param scale - Adapter scale applied to slot `0`
 */
export async function setLoraScale(url: string, scale: number): Promise<void> {
	const response = await fetch(`${url}/lora-adapters`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify([{ id: 0, scale }]),
	})
	if (!response.ok) {
		throw new Error(
			`llama-server POST /lora-adapters failed (${response.status}): ${await response.text()}`,
		)
	}
}

/**
 * Reads one greedy next-token prediction and top log-probabilities from `llama-server` `POST /completion`.
 *
 * @param url - Base origin of the running `llama-server`
 * @param prompt - Input token identifiers
 * @returns Predicted token and top log-probabilities map
 */
export async function readServerCompletion(
	url: string,
	prompt: readonly number[],
): Promise<ServerCompletionReading> {
	const response = await fetch(`${url}/completion`, {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify({
			prompt,
			n_predict: 1,
			temperature: 0,
			top_k: 0,
			top_p: 1,
			min_p: 0,
			typical_p: 1,
			repeat_penalty: 1,
			n_probs: 10,
			post_sampling_probs: false,
			cache_prompt: false,
		}),
	})
	if (!response.ok) {
		throw new Error(
			`llama-server POST /completion failed (${response.status}): ${await response.text()}`,
		)
	}
	const body: unknown = await response.json()
	if (!isRecord(body)) {
		throw new Error(`Unexpected /completion response: ${JSON.stringify(body)}`)
	}
	const entries = isArray(body['completion_probabilities']) ? body['completion_probabilities'] : []
	const first = entries[0]
	if (!isRecord(first)) {
		throw new Error(`Missing completion_probabilities[0] in /completion: ${JSON.stringify(body)}`)
	}
	const logprobs = new Map<number, number>()
	if (isArray(first['top_logprobs'])) {
		for (const item of first['top_logprobs']) {
			if (isRecord(item) && isNumber(item['id']) && isNumber(item['logprob'])) {
				logprobs.set(item['id'], item['logprob'])
			}
		}
	} else if (isArray(first['probs'])) {
		for (const item of first['probs']) {
			if (isRecord(item) && isNumber(item['id']) && isNumber(item['prob']) && item['prob'] > 0) {
				logprobs.set(item['id'], Math.log(item['prob']))
			}
		}
	}
	const token = isNumber(first['id'])
		? first['id']
		: isArray(body['tokens']) && isNumber(body['tokens'][0])
			? body['tokens'][0]
			: undefined
	if (token === undefined || logprobs.size === 0) {
		throw new Error(`Incomplete /completion probabilities: ${JSON.stringify(first)}`)
	}
	return { token, logprobs }
}

/**
 * Computes natural log-softmax values for the top 64 logits in `logits`.
 *
 * @param logits - Raw vocabulary logits
 * @returns Map from top-64 token id to log-probability
 */
export function computeLogSoftmax(logits: Float32Array): ReadonlyMap<number, number> {
	const max = logits.reduce(
		(best, value) => (value > best ? value : best),
		Number.NEGATIVE_INFINITY,
	)
	const total = logits.reduce((sum, value) => sum + Math.exp(value - max), 0)
	const offset = max + Math.log(total)
	const map = new Map<number, number>()
	for (const token of computeTopK(logits, 64)) {
		map.set(token, (logits[token] ?? Number.NEGATIVE_INFINITY) - offset)
	}
	return map
}

/**
 * Computes the maximum absolute log-probability discrepancy between `server` readings and `logits`.
 *
 * @param server - Server top token log-probabilities map
 * @param logits - Local vocabulary logits vector
 * @returns Maximum absolute log-probability gap and compared entry count
 */
export function computeLogprobGap(
	server: ReadonlyMap<number, number>,
	logits: Float32Array,
): { readonly maxGap: number; readonly compared: number } {
	const max = logits.reduce(
		(best, value) => (value > best ? value : best),
		Number.NEGATIVE_INFINITY,
	)
	const total = logits.reduce((sum, value) => sum + Math.exp(value - max), 0)
	const offset = max + Math.log(total)
	const gaps = Array.from(server.entries(), ([id, expected]) =>
		Math.abs((logits[id] ?? Number.NEGATIVE_INFINITY) - offset - expected),
	)
	return {
		maxGap: gaps.reduce((best, gap) => (gap > best ? gap : best), 0),
		compared: gaps.length,
	}
}

/**
 * Builds a deterministic rank-4 LoRA GGUF buffer matching `architecture` for live parity tests.
 *
 * @param architecture - Model architecture metadata
 * @param specs - Layer index and adapter target pairs
 * @param seed - PRNG seed controlling weights
 * @param magnitude - Step size scaling quantized PRNG integers
 * @returns Serialized GGUF adapter bytes
 */
export function buildLiveLoraGGUF(
	architecture: Architecture,
	specs: ReadonlyArray<readonly [layer: number, target: AdapterTarget]>,
	seed: number,
	magnitude: number,
): Uint8Array<ArrayBuffer> {
	const rank = 4
	const alpha = 4
	const tensors = specs.flatMap(([layer, target], index) => {
		const pair = buildAdapterPair(architecture, layer, target, rank, alpha, seed + index * 31)
		const random = seededRandom(seed + index * 97 + 13)
		const down = Array.from(
			{ length: pair.rank * pair.columns },
			() => (Math.floor(random() * 9) - 4) * magnitude,
		)
		const up = Array.from(
			{ length: pair.rows * pair.rank },
			() => (Math.floor(random() * 9) - 4) * magnitude,
		)
		return [
			{
				name: `${pair.name}.lora_a`,
				dimensions: [pair.columns, pair.rank],
				format: 'F32' as const,
				values: down,
			},
			{
				name: `${pair.name}.lora_b`,
				dimensions: [pair.rank, pair.rows],
				format: 'F32' as const,
				values: up,
			},
		]
	})
	return buildFixtureAdapterGGUF({
		family: architecture.family,
		alpha,
		tensors,
	})
}
