import type { AdapterTarget, Architecture } from '@src/core'
import type { ChildProcess } from 'node:child_process'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:net'
import { homedir, tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { isArray, isNumber, isRecord, seededRandom } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import {
	computeTopK,
	createAdapter,
	createBackbone,
	createThreadExecutor,
	readArchitecture,
	readGGUF,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { buildAdapterGGUF, buildAdapterPair } from '../../setup.js'
import { OLLAMA_MODELS, QWEN35_PIN } from '../../setupServer.js'
import { readStudyOllamaExecutable } from '../../setupStudy.js'

interface LlamaServerHandle {
	readonly url: string
	readonly stop: () => Promise<void>
}

interface ServerCompletionReading {
	readonly token: number
	readonly logprobs: ReadonlyMap<number, number>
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
	if (!isRecord(address) || !isNumber(address.port)) {
		throw new Error('Failed to reserve an ephemeral loopback port')
	}
	return address.port
}

async function startLlamaServerWithLora(
	executable: string,
	modelPath: string,
	adapterPath: string,
): Promise<LlamaServerHandle> {
	const port = await reserveLoopbackPort()
	const url = `http://127.0.0.1:${port}`
	const logs: string[] = []
	const state: { exited?: number } = {}
	const child: ChildProcess = spawn(
		executable,
		[
			'-m',
			modelPath,
			'--lora',
			adapterPath,
			'--lora-init-without-apply',
			'--host',
			'127.0.0.1',
			'--port',
			String(port),
			'-c',
			'512',
			'-ngl',
			'0',
			'-ctk',
			'f32',
			'-ctv',
			'f32',
		],
		{ stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true },
	)
	child.stdout?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.stderr?.on('data', (chunk: Buffer) => logs.push(chunk.toString('utf8')))
	child.once('exit', (code) => {
		state.exited = code ?? 0
	})
	const deadline = Date.now() + 45_000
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

async function setLoraScale(url: string, scale: number): Promise<void> {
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

async function readServerCompletion(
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
	const entries = isArray(body.completion_probabilities) ? body.completion_probabilities : []
	const first = entries[0]
	if (!isRecord(first)) {
		throw new Error(`Missing completion_probabilities[0] in /completion: ${JSON.stringify(body)}`)
	}
	const logprobs = new Map<number, number>()
	if (isArray(first.top_logprobs)) {
		for (const item of first.top_logprobs) {
			if (isRecord(item) && isNumber(item.id) && isNumber(item.logprob)) {
				logprobs.set(item.id, item.logprob)
			}
		}
	} else if (isArray(first.probs)) {
		for (const item of first.probs) {
			if (isRecord(item) && isNumber(item.id) && isNumber(item.prob) && item.prob > 0) {
				logprobs.set(item.id, Math.log(item.prob))
			}
		}
	}
	const token = isNumber(first.id)
		? first.id
		: isArray(body.tokens) && isNumber(body.tokens[0])
			? body.tokens[0]
			: undefined
	if (token === undefined || logprobs.size === 0) {
		throw new Error(`Incomplete /completion probabilities: ${JSON.stringify(first)}`)
	}
	return { token, logprobs }
}

function computeLogSoftmax(logits: Float32Array): ReadonlyMap<number, number> {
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

function computeLogprobGap(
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

function buildLiveLoraGGUF(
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
	return buildAdapterGGUF({
		family: architecture.family,
		alpha,
		tensors,
	})
}

describe('llama-server --lora parity (C6)', { timeout: 180_000 }, () => {
	const executable = resolveLlamaServerPath()
	const smollmModel = requireValue(OLLAMA_MODELS.find((entry) => entry.key === 'q8')).path
	const qwenModel = join(QWEN35_PIN.root, 'model.gguf')

	describe('the SmolLM2-135M-Instruct Q8_0 (llama) model', () => {
		const held: {
			dir?: string
			adapterPath?: string
			server?: LlamaServerHandle
		} = {}

		beforeAll(async () => {
			const dir = await mkdtemp(join(tmpdir(), 'learn-lora-llama-'))
			held.dir = dir
			const { metadata } = await readGGUF(await createFileSource(smollmModel))
			const architecture = readArchitecture(metadata)
			const bytes = buildLiveLoraGGUF(
				architecture,
				[
					[0, 'attn_q'],
					[0, 'attn_output'],
					[1, 'ffn_gate'],
					[1, 'ffn_down'],
				],
				101,
				3 / 32,
			)
			const adapterPath = join(dir, 'smollm2-rank4.gguf')
			await writeFile(adapterPath, bytes)
			held.adapterPath = adapterPath
			held.server = await startLlamaServerWithLora(executable, smollmModel, adapterPath)
		}, 90_000)

		afterAll(async () => {
			await held.server?.stop()
			if (held.dir !== undefined) {
				await rm(held.dir, { recursive: true, force: true })
			}
		})

		it('matches llama-server at scale 0 and scale 1, and fails planted negative controls', async () => {
			const server = requireValue(held.server)
			const adapterPath = requireValue(held.adapterPath)
			const backbone = await createBackbone(await createFileSource(smollmModel), {
				executor: createThreadExecutor(createNodeThreadHost()),
				strict: true,
				limit: 64,
			})
			try {
				const adapt = requireValue(backbone.adapt, 'backbone adapt').bind(backbone)
				const adapter = await createAdapter(await createFileSource(adapterPath))
				const tokens = backbone.tokenizer.encode('The capital of France is')

				// Explicit POST /lora-adapters scale 0 matches unadapted base.
				await setLoraScale(server.url, 0)
				const serverBase = await readServerCompletion(server.url, tokens)
				const learnBase = await backbone.predict(tokens)
				const learnBaseTop = requireValue(computeTopK(learnBase, 1)[0])
				const baseGap = computeLogprobGap(serverBase.logprobs, learnBase)

				// Explicit POST /lora-adapters scale 1 matches learn Backbone + Adapter.
				await setLoraScale(server.url, 1)
				const serverAdapted = await readServerCompletion(server.url, tokens)
				await adapt(adapter)
				const learnAdapted = await backbone.predict(tokens)
				const learnAdaptedTop = requireValue(computeTopK(learnAdapted, 1)[0])
				const adaptedGap = computeLogprobGap(serverAdapted.logprobs, learnAdapted)
				const baseVsServerAdapted = computeLogprobGap(serverAdapted.logprobs, learnBase)

				expect(baseGap.compared).toBeGreaterThanOrEqual(5)
				expect(learnBaseTop).toBe(serverBase.token)
				expect(
					baseGap.maxGap,
					`baseGap=${baseGap.maxGap} adaptedGap=${adaptedGap.maxGap} shift=${baseVsServerAdapted.maxGap} topBase=${learnBaseTop}/${serverBase.token} topAdapted=${learnAdaptedTop}/${serverAdapted.token}`,
				).toBeLessThan(0.35)
				expect(adaptedGap.compared).toBeGreaterThanOrEqual(5)
				expect(learnAdaptedTop).toBe(serverAdapted.token)
				expect(
					adaptedGap.maxGap,
					`baseGap=${baseGap.maxGap} adaptedGap=${adaptedGap.maxGap} shift=${baseVsServerAdapted.maxGap}`,
				).toBeLessThan(0.35)

				// Verify the LoRA shifts logprobs far past the Q8_0 baseline gap.
				expect(baseVsServerAdapted.maxGap).toBeGreaterThan(1)
				expect(adaptedGap.maxGap).toBeLessThan(baseVsServerAdapted.maxGap / 4)

				// Planted negative control: scale 0 adapter fails to match scale 1 llama-server.
				await adapt(adapter, { scale: 0 })
				const learnZero = await backbone.predict(tokens)
				expect(computeLogprobGap(serverAdapted.logprobs, learnZero).maxGap).toBeGreaterThan(1)

				// Planted negative control: wrong scale fails to match scale 1 llama-server.
				await adapt(adapter, { scale: -1 })
				const learnNegative = await backbone.predict(tokens)
				expect(computeLogprobGap(serverAdapted.logprobs, learnNegative).maxGap).toBeGreaterThan(1)

				// Planted negative control: clearing adapter restores exact base logits matching scale 0.
				await adapt()
				const learnCleared = await backbone.predict(tokens)
				expect(computeLogprobGap(serverBase.logprobs, learnCleared).maxGap).toBeLessThan(0.35)
				expect(computeLogprobGap(serverAdapted.logprobs, learnCleared).maxGap).toBeGreaterThan(1)
				expect(computeLogSoftmax(learnCleared).get(learnBaseTop)).toBe(
					computeLogSoftmax(learnBase).get(learnBaseTop),
				)
			} finally {
				await backbone.destroy()
			}
		})
	})

	describe('the Qwen3.5-0.8B Q8_0 (qwen35 incl. DeltaNet) model', () => {
		const held: {
			dir?: string
			adapterPath?: string
			server?: LlamaServerHandle
		} = {}

		beforeAll(async () => {
			const dir = await mkdtemp(join(tmpdir(), 'learn-lora-qwen35-'))
			held.dir = dir
			const { metadata } = await readGGUF(await createFileSource(qwenModel))
			const architecture = readArchitecture(metadata)
			const bytes = buildLiveLoraGGUF(
				architecture,
				[
					[0, 'attn_qkv'],
					[0, 'ssm_out'],
					[3, 'attn_q'],
					[3, 'ffn_up'],
				],
				202,
				3 / 128,
			)
			const adapterPath = join(dir, 'qwen35-rank4.gguf')
			await writeFile(adapterPath, bytes)
			held.adapterPath = adapterPath
			held.server = await startLlamaServerWithLora(executable, qwenModel, adapterPath)
		}, 90_000)

		afterAll(async () => {
			await held.server?.stop()
			if (held.dir !== undefined) {
				await rm(held.dir, { recursive: true, force: true })
			}
		})

		it('matches llama-server across DeltaNet and full-attention LoRA targets at scale 0 and scale 1, and fails planted negative controls', async () => {
			const server = requireValue(held.server)
			const adapterPath = requireValue(held.adapterPath)
			const backbone = await createBackbone(await createFileSource(qwenModel), {
				executor: createThreadExecutor(createNodeThreadHost()),
				strict: true,
				limit: 64,
			})
			try {
				const adapt = requireValue(backbone.adapt, 'backbone adapt').bind(backbone)
				const adapter = await createAdapter(await createFileSource(adapterPath))
				const tokens = backbone.tokenizer.encode('The capital of France is')

				// Explicit POST /lora-adapters scale 0 matches unadapted base.
				await setLoraScale(server.url, 0)
				const serverBase = await readServerCompletion(server.url, tokens)
				const learnBase = await backbone.predict(tokens)
				const learnBaseTop = requireValue(computeTopK(learnBase, 1)[0])
				const baseGap = computeLogprobGap(serverBase.logprobs, learnBase)

				// Explicit POST /lora-adapters scale 1 matches learn Backbone + Adapter (incl. DeltaNet).
				await setLoraScale(server.url, 1)
				const serverAdapted = await readServerCompletion(server.url, tokens)
				await adapt(adapter)
				const learnAdapted = await backbone.predict(tokens)
				const learnAdaptedTop = requireValue(computeTopK(learnAdapted, 1)[0])
				const adaptedGap = computeLogprobGap(serverAdapted.logprobs, learnAdapted)
				const baseVsServerAdapted = computeLogprobGap(serverAdapted.logprobs, learnBase)

				expect(baseGap.compared).toBeGreaterThanOrEqual(5)
				expect(learnBaseTop).toBe(serverBase.token)
				expect(
					baseGap.maxGap,
					`baseGap=${baseGap.maxGap} adaptedGap=${adaptedGap.maxGap} shift=${baseVsServerAdapted.maxGap} topBase=${learnBaseTop}/${serverBase.token} topAdapted=${learnAdaptedTop}/${serverAdapted.token}`,
				).toBeLessThan(0.35)
				expect(adaptedGap.compared).toBeGreaterThanOrEqual(5)
				expect(learnAdaptedTop).toBe(serverAdapted.token)
				expect(
					adaptedGap.maxGap,
					`baseGap=${baseGap.maxGap} adaptedGap=${adaptedGap.maxGap} shift=${baseVsServerAdapted.maxGap}`,
				).toBeLessThan(0.35)

				// Verify the LoRA shifts logprobs far past the Q8_0 baseline gap.
				expect(baseVsServerAdapted.maxGap).toBeGreaterThan(1)
				expect(adaptedGap.maxGap).toBeLessThan(baseVsServerAdapted.maxGap / 4)

				// Planted negative control: scale 0 fails to match scale 1 llama-server.
				await adapt(adapter, { scale: 0 })
				const learnZero = await backbone.predict(tokens)
				expect(computeLogprobGap(serverAdapted.logprobs, learnZero).maxGap).toBeGreaterThan(1)

				// Planted negative control: wrong scale fails to match scale 1 llama-server.
				await adapt(adapter, { scale: -1 })
				const learnNegative = await backbone.predict(tokens)
				expect(computeLogprobGap(serverAdapted.logprobs, learnNegative).maxGap).toBeGreaterThan(1)

				// Planted negative control: clearing adapter restores exact base logits matching scale 0.
				await adapt()
				const learnCleared = await backbone.predict(tokens)
				expect(computeLogprobGap(serverBase.logprobs, learnCleared).maxGap).toBeLessThan(0.35)
				expect(computeLogprobGap(serverAdapted.logprobs, learnCleared).maxGap).toBeGreaterThan(1)
			} finally {
				await backbone.destroy()
			}
		})
	})
})
