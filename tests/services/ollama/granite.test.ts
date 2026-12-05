import type { Architecture, TokenizerInterface } from '@src/core'
import type { HarnessPage } from '../../setupOllama.js'
import { hashStudyBytes } from '@orkestrel/study/server'
import { requireValue } from '@orkestrel/test'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { createBackbone, createThreadExecutor, readGGUF } from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import {
	callHarnessPage,
	HARNESS_LIMIT,
	HARNESS_WORKERS,
	openHarnessPage,
	parseGenerationReply,
	serveModelFile,
} from '../../setupOllama.js'
import {
	computeStudyPrefix,
	createStudyCorruptSource,
	readStudyGraniteOllama,
	readStudyGraniteReady,
	STUDY_GRANITE,
	STUDY_GRANITE_DIGESTS,
	STUDY_GRANITE_IDS,
	STUDY_GRANITE_OLLAMA,
} from '../../setupStudy.js'

// These proofs read Ollama's `granite3.1-moe:1b-instruct-q4_K_M` blob where Ollama keeps it, and ask
// the live daemon on 127.0.0.1:11434 for the same three raw prompts at temperature 0 under seed 0. A
// host with no blob or no daemon holding the model skips every case, so a headless run stays green.
// The strict CPU half runs on Node workers, the strict graphics half in the pinned Chromium on the
// harness page; both draw 16 greedy tokens per prompt, sealed in `STUDY_GRANITE_IDS` as the Step 8b-2
// probe read them, so a kernel migration reproduces the graphics half bit for bit. The planted fault
// flips the exponent of every scale byte of one expert tensor through a reading source, so the
// 834 MB file is never copied.

describe('createBackbone on the granite3.1-moe:1b-instruct-q4_K_M file', () => {
	const read: {
		ready?: boolean
		size?: number
		custody?: string
		strict?: boolean
		architecture?: Architecture
		tokenizer?: TokenizerInterface
		prompts?: ReadonlyArray<readonly number[]>
		cpu?: ReadonlyArray<readonly number[]>
		gpu?: ReadonlyArray<readonly number[]>
		adapter?: boolean
		ollama?: readonly string[]
		faulted?: {
			readonly digest: string
			readonly mutated: number
			readonly tokens: readonly number[]
			readonly errors: readonly string[]
		}
	} = {}
	const held: { host?: HarnessPage; served?: { readonly destroy: () => Promise<void> } } = {}

	beforeAll(async () => {
		read.ready = await readStudyGraniteReady()
		if (!read.ready) return
		const source = await createFileSource(STUDY_GRANITE.path)
		const header = await readGGUF(source)
		read.size = source.size
		const backbone = await createBackbone(source, {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: true,
			limit: HARNESS_LIMIT,
		})
		const prompts: Array<readonly number[]> = []
		const cpu: Array<readonly number[]> = []
		try {
			read.custody = backbone.digest
			read.strict = backbone.strict
			read.architecture = backbone.architecture
			read.tokenizer = backbone.tokenizer
			for (const text of STUDY_GRANITE.prompts) {
				const prompt = [...backbone.tokenizer.encode(text)]
				const tokens: number[] = []
				for await (const token of backbone.generate(prompt, { limit: STUDY_GRANITE.tokens }))
					tokens.push(token)
				prompts.push(prompt)
				cpu.push(tokens)
			}
		} finally {
			await backbone.destroy()
		}
		read.prompts = prompts
		read.cpu = cpu
		const ollama: string[] = []
		for (const text of STUDY_GRANITE.prompts) ollama.push(await readStudyGraniteOllama(text))
		read.ollama = ollama
		const corrupt = createStudyCorruptSource(source, header, STUDY_GRANITE.tensor)
		const faulted = await createBackbone(corrupt.source, {
			executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
			strict: true,
			limit: HARNESS_LIMIT,
		})
		const planted: number[] = []
		const errors: string[] = []
		const digest = faulted.digest
		try {
			for await (const token of faulted.generate(prompts[1] ?? [], {
				limit: STUDY_GRANITE.tokens,
			}))
				planted.push(token)
		} catch (cause) {
			errors.push(cause instanceof Error ? cause.message : String(cause))
		} finally {
			await faulted.destroy()
		}
		read.faulted = { digest, mutated: corrupt.mutated(), tokens: planted, errors }
		const served = await serveModelFile(source)
		held.served = served
		const host = await openHarnessPage({ switched: true, timeout: 120_000 })
		held.host = host
		const gpu: Array<readonly number[]> = []
		for (const prompt of prompts) {
			const reply = requireValue(
				parseGenerationReply(
					await callHarnessPage(
						host,
						'readPageGeneration',
						{
							url: served.url,
							limit: HARNESS_LIMIT,
							prompt,
							tokens: STUDY_GRANITE.tokens,
							workers: HARNESS_WORKERS,
							graphics: true,
							strict: true,
						},
						280_000,
					),
				),
				'the page’s graphics generation',
			)
			read.adapter = reply.adapter?.fallback === false
			gpu.push(reply.tokens)
		}
		read.gpu = gpu
	}, 900_000)

	afterAll(async () => {
		await held.host?.destroy()
		await held.served?.destroy()
	})

	it('loads Ollama’s file in the strict mode under the digest and size Ollama names it by', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		expect(read.size).toBe(STUDY_GRANITE.size)
		expect(read.custody).toBe(STUDY_GRANITE.blob)
		expect(read.strict).toBe(true)
	})

	it('reads the granitemoe family with 24 layers, 32 experts of which 8 are active, and its four scales', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		expect(requireValue(read.architecture, 'the architecture')).toMatchObject({
			family: 'granitemoe',
			layers: 24,
			moe: { experts: 32, active: 8 },
			scales: {
				embedding: 12,
				attention: 0.015625,
				residual: expect.closeTo(0.22, 6),
				logit: 6,
			},
		})
	})

	it('counts the prompts at the tokens Ollama counts, 5, 21, and 10', ({ skip }) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		expect(requireValue(read.prompts, 'the prompts').map((prompt) => prompt.length)).toEqual([
			5, 21, 10,
		])
	})

	it('draws the sealed 16 tokens of every prompt on the CPU half, under the sealed digest', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const cpu = requireValue(read.cpu, 'the CPU tokens')
		expect(cpu).toStrictEqual(STUDY_GRANITE_IDS.cpu)
		expect(hashStudyBytes(JSON.stringify(cpu))).toBe(STUDY_GRANITE_DIGESTS.cpu)
	})

	it('draws the sealed 16 tokens of every prompt on the graphics half, under the sealed digest', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const gpu = requireValue(read.gpu, 'the graphics tokens')
		expect(read.adapter).toBe(true)
		expect(gpu).toStrictEqual(STUDY_GRANITE_IDS.gpu)
		expect(hashStudyBytes(JSON.stringify(gpu))).toBe(STUDY_GRANITE_DIGESTS.gpu)
	})

	it('agrees between both halves on the first token of every prompt and on all 16 tokens of the first two', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const cpu = requireValue(read.cpu, 'the CPU tokens')
		const gpu = requireValue(read.gpu, 'the graphics tokens')
		expect(cpu.map((tokens) => tokens[0])).toEqual([2716, 225, 312])
		expect(gpu.map((tokens) => tokens[0])).toEqual([2716, 225, 312])
		expect(gpu.slice(0, 2)).toStrictEqual(cpu.slice(0, 2))
	})

	it('reads the sealed text from the live daemon on all three prompts', ({ skip }) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		expect(requireValue(read.ollama, 'Ollama’s texts')).toStrictEqual(STUDY_GRANITE_OLLAMA.texts)
	})

	it('matches Ollama’s text on the arithmetic prompt on the CPU half and the graphics half', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const tokenizer = requireValue(read.tokenizer, 'the tokenizer')
		const [, arithmetic = ''] = requireValue(read.ollama, 'Ollama’s texts')
		expect(tokenizer.decode(requireValue(read.cpu, 'the CPU tokens')[1] ?? [])).toBe(arithmetic)
		expect(tokenizer.decode(requireValue(read.gpu, 'the graphics tokens')[1] ?? [])).toBe(
			arithmetic,
		)
	})

	it('shares 42, 20, and 10 characters of text with Ollama on the three prompts, on both halves', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const tokenizer = requireValue(read.tokenizer, 'the tokenizer')
		const ollama = requireValue(read.ollama, 'Ollama’s texts')
		for (const arm of [read.cpu, read.gpu])
			expect(
				requireValue(arm, 'the arm’s tokens').map((tokens, index) =>
					computeStudyPrefix(tokenizer.decode(tokens), ollama[index] ?? ''),
				),
			).toEqual(STUDY_GRANITE_OLLAMA.prefixes)
	})

	it('diverges from the sealed tokens when every scale byte of blk.0.ffn_down_exps.weight is corrupted', ({
		skip,
	}) => {
		skip(read.ready !== true, 'no Granite blob or no Ollama daemon holding the model on this host')
		const faulted = requireValue(read.faulted, 'the planted fault')
		console.info(
			`Planted fault in ${STUDY_GRANITE.tensor}: ${faulted.mutated} bytes corrupted, ${faulted.tokens.length} tokens drawn, errors ${JSON.stringify(faulted.errors)}`,
		)
		expect(faulted.mutated).toBeGreaterThan(0)
		expect(faulted.errors).toStrictEqual([])
		expect(faulted.tokens).toHaveLength(STUDY_GRANITE.tokens)
		expect(faulted.digest).not.toBe(STUDY_GRANITE.blob)
		expect(faulted.tokens).not.toStrictEqual(STUDY_GRANITE_IDS.cpu[1])
		expect(faulted.tokens).not.toStrictEqual(STUDY_GRANITE_IDS.gpu[1])
	})
})
