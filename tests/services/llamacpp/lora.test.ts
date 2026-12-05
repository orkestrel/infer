import type { LlamaServerHandle } from '../../setupLlamacpp.js'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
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
import {
	buildLiveLoraGGUF,
	computeLogprobGap,
	computeLogSoftmax,
	readServerCompletion,
	resolveLlamaServerPath,
	setLoraScale,
	startLlamaServer,
} from '../../setupLlamacpp.js'
import { OLLAMA_MODELS, QWEN35_PIN } from '../../setupServer.js'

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
			held.server = await startLlamaServer({ executable, modelPath: smollmModel, adapterPath })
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
			held.server = await startLlamaServer({ executable, modelPath: qwenModel, adapterPath })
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
