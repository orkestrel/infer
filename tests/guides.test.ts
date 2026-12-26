// The consumer-side guides-parity entry runs `@orkestrel/guide` against this repository's own
// `guides/README.md` manifest. The constants that follow are this package's own, as is the
// executed section that closes the file.

import type { JudgeQuestion } from '@orkestrel/agent'
import type { CompletionResult, GGUFTensor, GGUFValue, HeadRecord } from '@src/core'
import { writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { GuideCommand } from '@orkestrel/guide/server'
import { readInventory } from '@orkestrel/test/server'
import { createVitest } from 'vitest/node'

/** Every fence language this package's guides are allowed to use. */
const FENCE_LANGUAGES = Object.freeze(['ts'])
/** The fence language whose blocks count as worked examples. */
const EXAMPLE_LANGUAGE = 'ts'
/** The one guide this package sources, whose tagline the README pitch equals. */
const GUIDE_SPEC = 'guides/infer.md'
/** The package identity that binds its manifest, module map, and README pitch. */
const PACKAGE_NAME = '@orkestrel/infer'
/** Each import specifier this package's own guides may resolve against, per published face. */
const MODULES = Object.freeze({
	[PACKAGE_NAME]: 'src/core',
	'@src/core': 'src/core',
	[`${PACKAGE_NAME}/server`]: 'src/server',
	'@src/server': 'src/server',
	[`${PACKAGE_NAME}/browser`]: 'src/browser',
	'@src/browser': 'src/browser',
})
/** Holds the state the flagship fences ask about. */
const STATE = 'I want my money back for this order.'
/** Holds a state that encodes to more tokens than the default limit of 128. */
const LONG_STATE = 'a'.repeat(129)
/** Lists the fence lines whose claims the executed cases assert, so a fence that drops one fails. */
const FENCE_LINES: readonly string[] = Object.freeze([
	'new DataView(magic.buffer).getUint32(0, true) === GGUF_MAGIC // true',
	"result.answers.refund?.form // 'noul'",
	'result.model === `infer:',
	"mixed.refusals // { mood: { missing: ['true', 'false'] } }",
	"isJudgeError(long) && long.code // 'QUESTION'",
	'isJudgeAbortError(cancelled) && cancelled.partial.answers // {}',
	'backbone.tokenizer.decode(tokens) === state // true',
	'feature.length === backbone.architecture.dimension // true',
	'probabilities.length === head.record.labels.length // true',
	'readArchitecture(readGGUFHeader(base).metadata).layers // the num_hidden_layers of config.json',
	'const file = buildGGUF(metadata, tensors, data)',
	'first === second // false: the option order is the label order',
	'executor.attend({ layer: 0, count: 4, past: 0 })',
	'executor.gate({ input: 256, output: 1024, width: 32, count: 4 })',
	'Atomics.store(control, setup.index, setup.index * setup.size + 1)',
	'Array.from(control) // [1, 4, 7]',
	"deltas.join('') === results.at(-1)?.text // true",
	'parts.length <= 8 // true',
	"if (tokenizer.template === undefined) throw new Error('The base file carries no chat template.')",
	'const sampler = createSampler({ temperature: 0.8, topK: 40, topP: 0.9, seed: 7 })',
	'const generation = backbone.generate(encodeProviderPrompt(tokenizer, text), {',
	"results.every((result, index) => result.text.startsWith(results[index - 1]?.text ?? '')) // true",
	'parts.length <= 32 // true',
	'sampler.seed // 7',
	"const run = createAgent(provider).stream({ prompt: { content: 'Where is my refund?' } })",
	"// '<|im_start|>user\\nWhere is order 7?<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'",
	"// '<|im_start|>user\\nWhere is order 7?<|im_end|>\\n'",
	'prompt.startsWith(closed) // true',
	"parser.result.content // 'It ships today.'",
	'const measured = provider.measure(messages)',
	'measured === turn.usage?.prompt // true',
	"measured < backbone.limit // true: a turn refuses a prompt of the backbone's limit or more rows",
	"deltas.join('') === result.content // true",
	"result.usage?.completion // 16, the cap the provider's limit sets",
	'provider.model === `infer:${backbone.digest}` // true',
	"const images = await renderPDFImages(bytes, { preset: 'balanced' })",
	'images.length // 3, one per page of a three-page document',
	'const embeddings = await encodePDFPages(bytes, encoder, { pages: [0] })',
	'embeddings[0].grid.columns * embeddings[0].grid.rows <= encoder.limit // true',
	'nearest.every((value) => value === 1) // true: rounding to nearest drops the 2 ** -9',
	'Math.abs(dithered.reduce((sum, value) => sum + value, 0) / values.length - (1 + 2 ** -9)) < 5e-4 // true',
	'Math.fround(Math.exp(totalLog)) === 0 // true: cumulative chunk decay underflows single precision',
	'Number.isFinite(out[0]) && Math.abs(dAlphaRaw[DELTA_WY_CHUNK - 1] ?? 0) > 1e-3 // true',
	'decoded.width === 32 && decoded.height === 32 // true',
	'decoded.samples.length === 32 * 32 * 3 // true',
])

await new GuideCommand({
	root: new URL('../', import.meta.url),
	patterns: ['src/**/*.ts', 'tests/**/*.ts', 'guides/*.md', '*.md', 'package.json'],
	modules: MODULES,
	languages: FENCE_LANGUAGES,
	language: EXAMPLE_LANGUAGE,
	reader: readInventory,
	runner: createVitest,
}).execute(async ({ files, report, rows }) => {
	const { isRecord, parseJSON } = await import('@orkestrel/contract')
	const { computeSymbolKey, findMissingSymbols } = await import('@orkestrel/guide')
	const { createAgent, isJudgeAbortError, isJudgeError } = await import('@orkestrel/agent')
	const { createPNGDecoder, createPNGEncoder } = await import('@orkestrel/image')
	const { captureError, requireValue, waitForDelay } = await import('@orkestrel/test')
	const { createScratch } = await import('@orkestrel/test/server')
	const { MAX_TIMEOUT_MS } = await import('@orkestrel/timeout')
	const {
		alignOffset,
		backwardDeltaLogDecay,
		backwardDeltaWY,
		buildCompletion,
		buildGGUF,
		buildHeadGGUF,
		computeActivationOffset,
		computeDeltaLogDecay,
		computeMemoryLayout,
		computeProjection,
		computeSectionOrdinal,
		computeSignature,
		CONTROL_SLOTS,
		createBackbone,
		createChatTemplate,
		createDeltaWYScratch,
		createDiffuser,
		createEncoder,
		createHead,
		createHTTPSource,
		createInferJudge,
		createInferProvider,
		createQwen35Format,
		createSampler,
		createSerialExecutor,
		createThreadDeadline,
		createThreadExecutor,
		decodeCompactTensor,
		DELTA_WY_CHUNK,
		digestBytes,
		encodeCompactTensor,
		encodePDFPages,
		encodeProviderPrompt,
		forwardDeltaWY,
		GGUF_ALIGNMENT,
		GGUF_MAGIC,
		importBase,
		importShards,
		isInferError,
		joinBytes,
		KERNEL_PROGRAM,
		MemorySource,
		readArchitecture,
		readGGUFHeader,
		renderPDFImages,
		renderQuestion,
		THREAD_OPCODES,
	} = await import('@src/core')
	const { createFileSource, createNodeThreadHost } = await import('@src/server')
	const { createWebThreadHost } = await import('@src/browser')
	const {
		buildConfigJSON,
		buildDiffuserFixture,
		buildHandGGUF,
		buildHeadFixture,
		buildFixtureSafetensors,
		buildShardNames,
		buildShards,
		buildTinyBase,
		buildTinyChatBase,
		buildTinyProjector,
		buildTinyWeights,
		buildFixtureTokenizerJSON,
		createContext,
		createRangeFetch,
		encodeHandFloat64,
		encodeHandSigned,
		encodeHandString,
		encodeHandUnsigned,
		FIXTURE_INV_FREQ,
		IMAGE_CHAT_ENCODER_LIMIT,
		IMAGE_CHAT_PROJECTOR,
		JUDGE_QUESTIONS,
		readRegion,
		readTinyTensor,
		sendThreadCommand,
		TEST_ARCHITECTURE,
		THROWING_PROGRAM,
		TINY_CONFIG,
		TINY_TENSORS,
	} = await import('./setup.js')
	const { describe, expect, it } = await import('vitest')
	const manifest = parseJSON(requireValue(files['package.json'], 'Missing inventory: package.json'))
	if (!isRecord(manifest)) throw new Error('Invalid package manifest: package.json')
	const guideText = requireValue(files[GUIDE_SPEC], `Missing file: ${GUIDE_SPEC}`)
	const BASE = buildTinyBase()
	const BASE_DIGEST = await digestBytes(BASE)
	const fixture = await buildHeadFixture(JUDGE_QUESTIONS.noul, BASE_DIGEST, 3, 31)
	const HEAD = buildHeadGGUF(fixture.record, fixture.weights)

	it('lists at least one guide in the manifest', () => {
		expect(report.input).toEqual([])
		expect(rows.length).toBeGreaterThan(0)
		expect(rows.map((row) => row.entry.spec)).toContain(GUIDE_SPEC)
	})

	it('opens the README with the guide tagline', () => {
		expect(manifest.name).toBe(PACKAGE_NAME)
		expect(report.pitch).toEqual([])
	})

	describe.for(rows)('$entry.concept', ({ entry, guide, source }) => {
		it('uses only listed fence languages', () => {
			expect(report.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('extracts a non-empty documented surface', () => {
			expect(guide.surface().length).toBeGreaterThan(0)
		})

		it('carries a summary for every documented and declared symbol', () => {
			expect(guide.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
			expect(source.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
		})

		it('re-exports every direct declaration', () => {
			expect(findMissingSymbols(source.exports(), source.surface())).toEqual([])
		})

		it('re-exports only direct declarations', () => {
			expect(findMissingSymbols(source.surface(), source.exports())).toEqual([])
		})

		it('documents every barrel export', () => {
			expect(findMissingSymbols(source.surface(), guide.surface())).toEqual([])
		})

		it('documents only barrel exports', () => {
			expect(findMissingSymbols(guide.surface(), source.surface())).toEqual([])
		})

		it('exposes no hidden module-scope declarations', () => {
			expect(source.hidden().map(computeSymbolKey)).toEqual([])
		})

		it('documents a populated method group', () => {
			expect(report.sections.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps behavioral interfaces and implementing classes in parity', () => {
			expect(report.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.declarations.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps every compared summary and signature equal to its source', () => {
			expect(report.drift.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every Surface function', () => {
			expect(report.examples.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.examples.functions.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every method', () => {
			expect(report.examples.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('imports only real exports in every ```ts fence', () => {
			expect(report.imports.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('resolves every relative link', () => {
			expect(report.links.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('links only to test files that exist', () => {
			expect(report.tests.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})
	})

	// The executed half. Every preceding check reads a name from guide or source text; these cases
	// run the guide's fences over the tiny base the source proofs load and assert what each fence's
	// comments claim. A path, a URL, or a digest placeholder the guide names takes a fixture value.
	describe('flagship fences', () => {
		it('carries the fence lines the transcriptions copy', () => {
			for (const line of FENCE_LINES) expect(guideText).toContain(line)
		})

		it('reads the GGUF magic through a memory source', async () => {
			const source = new MemorySource(BASE)
			const magic = await source.read(0, 4)
			expect(new DataView(magic.buffer).getUint32(0, true)).toBe(GGUF_MAGIC)
		})

		it('asks a question over files and Node worker threads', async () => {
			const scratch = createScratch()
			try {
				const basePath = join(scratch.path, 'base.gguf')
				const headPath = join(scratch.path, 'refund.gguf')
				writeFileSync(basePath, BASE)
				writeFileSync(headPath, HEAD)
				const refund: JudgeQuestion = {
					form: 'noul',
					instructions: 'Does the customer ask for money back?',
					criteria: { true: 'A refund is asked for.', false: 'No refund is asked for.' },
				}
				const state = STATE
				expect(refund).toStrictEqual(JUDGE_QUESTIONS.noul)
				const backbone = await createBackbone(await createFileSource(basePath), {
					executor: createThreadExecutor(createNodeThreadHost()),
					strict: true,
				})
				try {
					const head = await createHead(await createFileSource(headPath), { backbone })
					const judge = createInferJudge({ backbone, heads: [head] })
					const result = await judge.ask(
						{ state, questions: { refund } },
						AbortSignal.timeout(10_000),
					)
					const answer = requireValue(result.answers['refund'], 'an answer to refund')
					expect(answer.form).toBe('noul')
					expect(result.model).toBe(`infer:${backbone.digest}+${head.digest}`)
					if (answer.form !== 'noul') throw new Error('Expected a noul answer')
					expect(answer.noul).toBeGreaterThan(0)
					expect(answer.noul).toBeLessThan(1)
				} finally {
					await backbone.destroy()
				}
			} finally {
				scratch.destroy()
			}
		})

		it('refuses by key, refuses a long state, carries a cancel, and embeds without the judge', async () => {
			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const head = await createHead(new MemorySource(HEAD), { backbone })
				const judge = createInferJudge({ backbone, heads: [head] })
				const refund = JUDGE_QUESTIONS.noul
				const state = STATE
				const mood: JudgeQuestion = { form: 'noul', instructions: 'Is the customer angry?' }
				const mixed = await judge.ask(
					{ state, questions: { refund, mood } },
					AbortSignal.timeout(10_000),
				)
				expect(mixed.answers['refund']?.form).toBe('noul')
				expect(mixed.refusals).toStrictEqual({ mood: { missing: ['true', 'false'] } })
				const renamed = await judge.ask(
					{ state, questions: { ticket: refund } },
					AbortSignal.timeout(10_000),
				)
				expect(renamed.answers['ticket']).toStrictEqual(mixed.answers['refund'])

				expect(backbone.tokenizer.encode(LONG_STATE).length).toBeGreaterThan(backbone.limit)
				const long = await judge
					.ask({ state: LONG_STATE, questions: { refund } }, AbortSignal.timeout(10_000))
					.catch((error: unknown) => error)
				expect(isJudgeError(long) && long.code).toBe('QUESTION')

				const cancelled = await judge
					.ask({ state, questions: { refund } }, AbortSignal.abort())
					.catch((error: unknown) => error)
				expect(isJudgeAbortError(cancelled) && cancelled.partial.answers).toStrictEqual({})

				const tokens = backbone.tokenizer.encode(state)
				expect(backbone.tokenizer.decode(tokens)).toBe(state)
				const feature = await backbone.embed(tokens, head.record.depth)
				expect(feature.length).toBe(backbone.architecture.dimension)
				const probabilities = head.predict(feature)
				expect(probabilities).toHaveLength(head.record.labels.length)
			} finally {
				await backbone.destroy()
			}
		})

		it('streams a greedy generation and joins its deltas into the completion text', async () => {
			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const generation = backbone.generate(backbone.tokenizer.encode('Refund my order'), {
					limit: 8,
				})
				const parts: Uint8Array[] = []
				const results: CompletionResult[] = []
				const deltas: string[] = []
				while (results.at(-1)?.reason === undefined) {
					const step = await generation.next()
					parts.push(...(step.done ? [] : [backbone.tokenizer.bytes(step.value)]))
					const result = buildCompletion(
						joinBytes(parts),
						['\n\n'],
						step.done ? step.value.reason : undefined,
					)
					results.push(result)
					deltas.push(result.text.slice(deltas.join('').length))
				}
				expect(deltas.join('')).toBe(results.at(-1)?.text)
				expect(parts.length).toBeLessThanOrEqual(8)
				expect([parts.length, results.at(-1)?.reason]).toStrictEqual([8, 'limit'])
				expect(
					results.every((result, index) => result.text.startsWith(results[index - 1]?.text ?? '')),
				).toBe(true)
			} finally {
				await backbone.destroy()
			}
		})

		it('renders, generates, and settles a reply from a chat base file on Node worker threads', async () => {
			const scratch = createScratch()
			try {
				const CHAT_PATH = join(scratch.path, 'chat.gguf')
				writeFileSync(CHAT_PATH, buildTinyChatBase())
				const backbone = await createBackbone(await createFileSource(CHAT_PATH), {
					executor: createThreadExecutor(createNodeThreadHost()),
					strict: true,
				})
				try {
					const { tokenizer } = backbone
					if (tokenizer.template === undefined) {
						throw new Error('The base file carries no chat template.')
					}
					const template = createChatTemplate({
						source: tokenizer.template,
						...(tokenizer.begin === undefined
							? {}
							: { bosToken: tokenizer.decode([tokenizer.begin]) }),
						...(tokenizer.end === undefined ? {} : { eosToken: tokenizer.decode([tokenizer.end]) }),
					})
					const text = template.render(
						[{ id: 'm1', role: 'user', content: 'Where is my refund?' }],
						{ addGenerationPrompt: true },
					)
					expect(text).toBe(
						'<|im_start|>user\nWhere is my refund?<|im_end|>\n<|im_start|>assistant\n',
					)
					const sampler = createSampler({ temperature: 0.8, topK: 40, topP: 0.9, seed: 7 })
					const generation = backbone.generate(encodeProviderPrompt(tokenizer, text), {
						sampler,
						limit: 32,
					})
					const parts: Uint8Array[] = []
					const results: CompletionResult[] = []
					while (results.at(-1)?.reason === undefined) {
						const step = await generation.next()
						parts.push(...(step.done ? [] : [tokenizer.bytes(step.value)]))
						const result = buildCompletion(
							joinBytes(parts),
							['\n\n'],
							step.done ? step.value.reason : undefined,
						)
						results.push(result)
					}
					expect(
						results.every((result, index) =>
							result.text.startsWith(results[index - 1]?.text ?? ''),
						),
					).toBe(true)
					expect(parts.length).toBeLessThanOrEqual(32)
					expect(sampler.seed).toBe(7)
					expect(results.at(-1)?.reason).toMatch(/^(end|limit|context|stop)$/)
				} finally {
					await backbone.destroy()
				}
			} finally {
				scratch.destroy()
			}
		})

		it('renders a user turn with thinking off through the Qwen3.5 format and parses the reply', () => {
			const messages = [{ id: 'm1', role: 'user' as const, content: 'Where is order 7?' }]
			const format = createQwen35Format()
			const prompt = format.render(messages, { think: false })
			expect(prompt).toBe(
				'<|im_start|>user\nWhere is order 7?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
			)
			const closed = format.render(messages, { think: false, closed: true })
			expect(closed).toBe('<|im_start|>user\nWhere is order 7?<|im_end|>\n')
			expect(prompt.startsWith(closed)).toBe(true)
			const parser = format.parse(messages, { think: false })
			parser.read('It ships today.')
			parser.stop()
			expect(parser.result.content).toBe('It ships today.')
		})

		it("measures a user turn's rows on the tiny chat base and reads the same count from the turn", async () => {
			const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const provider = createInferProvider({ backbone, sampler: { temperature: 0 }, limit: 16 })
				const messages = [{ id: 'm1', role: 'user' as const, content: 'Where is my refund?' }]
				const measured = provider.measure(messages)
				const turn = await provider.generate(messages, AbortSignal.timeout(10_000))
				expect(measured).toBe(turn.usage?.prompt)
				expect(measured).toBeGreaterThan(0)
				expect(measured).toBeLessThan(backbone.limit)
			} finally {
				await backbone.destroy()
			}
		})

		it('streams a reply through createAgent with an infer provider on the tiny chat base', async () => {
			const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const provider = createInferProvider({ backbone, sampler: { temperature: 0 }, limit: 16 })
				const run = createAgent(provider).stream({ prompt: { content: 'Where is my refund?' } })
				const deltas: string[] = []
				for await (const chunk of run.events) {
					deltas.push(...(chunk.category === 'token' ? [chunk.content] : []))
				}
				const result = await run.result
				expect(deltas.join('')).toBe(result.content)
				expect(result.usage?.completion).toBe(16)
				expect(provider.model).toBe(`infer:${backbone.digest}`)
				expect(deltas.length).toBeGreaterThan(1)
				expect(result.partial).toBe(false)
			} finally {
				await backbone.destroy()
			}
		})

		it('renders a PDF into images and encodes its first page within the encoder limit', async () => {
			const bytes = new Uint8Array(
				await readFile(new URL('fixtures/pdf/pages.pdf', import.meta.url)),
			)
			const encoder = await createEncoder(
				new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)),
				{ executor: createSerialExecutor(), strict: true, limit: IMAGE_CHAT_ENCODER_LIMIT },
			)
			try {
				const images = await renderPDFImages(bytes, { preset: 'balanced' })
				expect(images.length).toBe(3)
				const embeddings = await encodePDFPages(bytes, encoder, { pages: [0] })
				expect(embeddings.length).toBe(1)
				const [first] = embeddings
				expect(first !== undefined && first.grid.columns * first.grid.rows <= encoder.limit).toBe(
					true,
				)
			} finally {
				await encoder.destroy()
			}
		})

		it('picks one thread where the host is not cross-origin isolated', async () => {
			const executor =
				globalThis.crossOriginIsolated === true
					? createThreadExecutor(createWebThreadHost())
					: createSerialExecutor()
			expect(executor.shared).toBe(false)
			const BASE_URL = 'https://models.example.com/smollm2-135m.gguf'
			const source = await createHTTPSource(BASE_URL, { fetch: createRangeFetch(BASE).fetch })
			const backbone = await createBackbone(source, { executor, strict: true })
			try {
				expect(backbone.digest).toBe(BASE_DIGEST)
			} finally {
				await backbone.destroy()
			}
			const host = createWebThreadHost({ size: 1 })
			const context = { ...createContext({ shared: true }), control: new SharedArrayBuffer(64) }
			const refusal = await host.start(KERNEL_PROGRAM, context).catch((error: unknown) => error)
			expect(isInferError(refusal) && refusal.code).toBe('HOST')
			await host.destroy()
		})

		it('imports a base from a checkpoint directory, from its shards, and past bookkeeping', async () => {
			const scratch = createScratch()
			try {
				const CHECKPOINT = scratch.path
				const weights = buildTinyWeights()
				const entries = TINY_TENSORS.map(([name, shape]) => ({
					name,
					dtype: 'F32',
					shape,
					bytes: new Uint8Array(readTinyTensor(weights, name).buffer),
				}))
				const single = buildFixtureSafetensors(entries)
				const tokenizer = buildFixtureTokenizerJSON()
				const config = buildConfigJSON(TINY_CONFIG)
				writeFileSync(join(CHECKPOINT, 'model.safetensors'), single)
				writeFileSync(join(CHECKPOINT, 'tokenizer.json'), tokenizer)
				writeFileSync(join(CHECKPOINT, 'config.json'), config)
				const base = importBase(
					await readFile(join(CHECKPOINT, 'model.safetensors')),
					await readFile(join(CHECKPOINT, 'tokenizer.json'), 'utf8'),
					await readFile(join(CHECKPOINT, 'config.json'), 'utf8'),
				)
				const layers = readArchitecture(readGGUFHeader(base).metadata).layers
				expect(layers).toBe(TINY_CONFIG['num_hidden_layers'])
				expect(base).toStrictEqual(BASE)

				const sharded = buildShards(single, buildShardNames(2))
				expect(importShards(sharded.index, sharded.shards, tokenizer, config)).toStrictEqual(base)
				const kept = importBase(
					buildFixtureSafetensors([...entries, FIXTURE_INV_FREQ]),
					tokenizer,
					config,
				)
				expect(kept).toStrictEqual(base)
				const extra = { ...FIXTURE_INV_FREQ, name: 'model.layers.0.self_attn.extra.weight' }
				const unmapped = buildFixtureSafetensors([...entries, extra])
				const refusal = captureError(() => importBase(unmapped, tokenizer, config))
				expect(isInferError(refusal) && refusal.code).toBe('FORMAT')
				expect(String(refusal)).toContain('model.layers.0.self_attn.extra.weight')
			} finally {
				scratch.destroy()
			}
		})

		it('writes a head file field by field that buildHeadGGUF and createHead agree on', async () => {
			const refund = JUDGE_QUESTIONS.noul
			const DATASET_DIGEST = 'd'.repeat(64)
			const WIDTH = fixture.weights.mean.length
			const { matrix: MATRIX, bias: BIAS, mean: MEAN, scale: SCALE } = fixture.weights

			const labels = ['true', 'false']
			const metadata = new Map<string, GGUFValue>([
				['orkestrel.base', { encoding: 'string', value: BASE_DIGEST }],
				['orkestrel.depth', { encoding: 'uint32', value: 18 }],
				['orkestrel.pooling', { encoding: 'string', value: 'mean' }],
				['orkestrel.signature', { encoding: 'string', value: await computeSignature(refund) }],
				['orkestrel.labels', { encoding: 'array', element: 'string', value: labels }],
				['orkestrel.calibration.temperature', { encoding: 'float64', value: 1.25 }],
				['orkestrel.calibration.bias', { encoding: 'array', element: 'float64', value: [0, 0] }],
				['orkestrel.dataset', { encoding: 'string', value: DATASET_DIGEST }],
				['orkestrel.seed', { encoding: 'float64', value: 7 }],
				['orkestrel.metrics.auc', { encoding: 'float64', value: 0.93 }],
			])
			const values = [MATRIX, BIAS, MEAN, SCALE]
			const sizes = values.map((part) => alignOffset(4 * part.length, GGUF_ALIGNMENT))
			const offsets = sizes.map((_, index) =>
				sizes.slice(0, index).reduce((sum, size) => sum + size, 0),
			)
			const names = ['head.weight', 'head.bias', 'head.mean', 'head.scale']
			const extents = [[WIDTH, labels.length], [labels.length], [WIDTH], [WIDTH]]
			const tensors = names.map((name, index): GGUFTensor => ({
				name,
				dimensions: extents[index] ?? [],
				format: 'F32',
				offset: offsets[index] ?? 0,
			}))
			const data = new Uint8Array(sizes.reduce((sum, size) => sum + size, 0))
			for (const [index, part] of values.entries())
				data.set(new Uint8Array(part.buffer), offsets[index])
			const file = buildGGUF(metadata, tensors, data)

			const record: HeadRecord = {
				base: BASE_DIGEST,
				depth: 18,
				pooling: 'mean',
				signature: await computeSignature(refund),
				labels,
				calibration: { temperature: 1.25, bias: [0, 0] },
				dataset: DATASET_DIGEST,
				seed: 7,
				metrics: { auc: 0.93 },
			}
			expect(file).toStrictEqual(buildHeadGGUF(record, fixture.weights))

			// The same file written byte by byte from the guide's lists, independent of the builder.
			const entries = [
				{ key: 'orkestrel.base', code: 8, payload: encodeHandString(BASE_DIGEST) },
				{ key: 'orkestrel.depth', code: 4, payload: encodeHandUnsigned(3, 4) },
				{ key: 'orkestrel.pooling', code: 8, payload: encodeHandString('mean') },
				{ key: 'orkestrel.signature', code: 8, payload: encodeHandString(record.signature) },
				{
					key: 'orkestrel.labels',
					code: 9,
					payload: [
						...encodeHandUnsigned(8, 4),
						...encodeHandUnsigned(2, 8),
						...labels.flatMap((label) => encodeHandString(label)),
					],
				},
				{ key: 'orkestrel.calibration.temperature', code: 12, payload: encodeHandFloat64(1.25) },
				{
					key: 'orkestrel.calibration.bias',
					code: 9,
					payload: [
						...encodeHandUnsigned(12, 4),
						...encodeHandUnsigned(2, 8),
						...encodeHandFloat64(0),
						...encodeHandFloat64(0),
					],
				},
				{ key: 'orkestrel.dataset', code: 8, payload: encodeHandString(DATASET_DIGEST) },
				{ key: 'orkestrel.seed', code: 12, payload: encodeHandFloat64(7) },
				{ key: 'orkestrel.metrics.auc', code: 12, payload: encodeHandFloat64(0.93) },
			]
			const records = [
				{ name: 'head.weight', dimensions: [WIDTH, 2], code: 0, offset: 0 },
				{ name: 'head.bias', dimensions: [2], code: 0, offset: 4 * WIDTH * 2 },
				{ name: 'head.mean', dimensions: [WIDTH], code: 0, offset: 4 * WIDTH * 2 + 32 },
				{ name: 'head.scale', dimensions: [WIDTH], code: 0, offset: 4 * WIDTH * 3 + 32 },
			]
			const bytes = values.flatMap((part) => [
				...new Uint8Array(part.buffer),
				...Array.from({ length: (32 - ((4 * part.length) % 32)) % 32 }, () => 0),
			])
			const hand = buildHandGGUF({ entries, tensors: records, data: bytes })
			expect(hand).toStrictEqual(buildHeadGGUF({ ...record, depth: 3 }, fixture.weights))

			const backbone = await createBackbone(new MemorySource(BASE), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const head = await createHead(new MemorySource(hand), { backbone })
				expect(head.record).toEqual({ ...record, depth: 3 })

				const signed = entries.map((entry) =>
					entry.key === 'orkestrel.depth'
						? { key: entry.key, code: 5, payload: encodeHandSigned(3, 4) }
						: entry,
				)
				const signedFile = buildHandGGUF({ entries: signed, tensors: records, data: bytes })
				expect((await createHead(new MemorySource(signedFile), { backbone })).record.depth).toBe(3)

				const named = [
					...entries,
					{ key: 'general.name', code: 8, payload: encodeHandString('refund') },
				]
				const namedFile = buildHandGGUF({ entries: named, tensors: records, data: bytes })
				expect((await createHead(new MemorySource(namedFile), { backbone })).record.depth).toBe(3)

				const wide = entries.map((entry) =>
					entry.key === 'orkestrel.depth'
						? { key: entry.key, code: 10, payload: encodeHandUnsigned(3, 8) }
						: entry,
				)
				const wideFile = buildHandGGUF({ entries: wide, tensors: records, data: bytes })
				const widePending = createHead(new MemorySource(wideFile), { backbone })
				const wideRefusal = await widePending.catch((error: unknown) => error)
				expect(isInferError(wideRefusal) && wideRefusal.code).toBe('RECORD')

				const colored = [
					...entries,
					{ key: 'orkestrel.color', code: 8, payload: encodeHandString('red') },
				]
				const coloredFile = buildHandGGUF({ entries: colored, tensors: records, data: bytes })
				const coloredPending = createHead(new MemorySource(coloredFile), { backbone })
				const coloredRefusal = await coloredPending.catch((error: unknown) => error)
				expect(isInferError(coloredRefusal) && coloredRefusal.code).toBe('RECORD')
			} finally {
				await backbone.destroy()
			}
		})

		it('renders the canonical content and signs the option order', async () => {
			const refund = JUDGE_QUESTIONS.noul
			expect(renderQuestion(refund)).toBe(
				'{"criteria":{"false":"No refund is asked for.","true":"A refund is asked for."},"form":"noul","instructions":"Does the customer ask for money back?"}',
			)
			const label: JudgeQuestion = { form: 'choice', criteria: { billing: null, bug: null } }
			const reordered: JudgeQuestion = { form: 'choice', criteria: { bug: null, billing: null } }
			const [first, second] = await Promise.all([
				computeSignature(label),
				computeSignature(reordered),
			])
			expect(first).toMatch(/^[0-9a-f]{64}$/)
			expect(first === second).toBe(false)
		})

		it('runs a multiply, an attention pass, and a gate across Node workers to the serial bits', async () => {
			const CONTEXT = createContext({ shared: true })
			const reference = createContext({ shared: false })
			const executor = createThreadExecutor(createNodeThreadHost({ size: 2 }))
			const serial = createSerialExecutor()
			const weight = computeMemoryLayout(TEST_ARCHITECTURE, 48).weights
			const multiply = {
				weight,
				format: 'F32',
				rows: 64,
				columns: 64,
				input: 0,
				output: 256,
				stride: 64,
				count: 4,
			} as const
			const attend = { layer: 0, count: 4, past: 0 }
			const gate = { input: 256, output: 1024, width: 32, count: 4 }
			const activations = computeActivationOffset(TEST_ARCHITECTURE, 48)
			const attended = activations + 48 * computeProjection(TEST_ARCHITECTURE)
			const before = readRegion(CONTEXT.memory, activations + 256, 4 * 64)
			const ungated = readRegion(CONTEXT.memory, activations + 1024, 4 * 32)
			try {
				await executor.start(CONTEXT)
				executor.multiply({
					weight,
					format: 'F32',
					rows: 64,
					columns: 64,
					input: 0,
					output: 256,
					stride: 64,
					count: 4,
				})
				executor.attend({ layer: 0, count: 4, past: 0 })
				executor.gate({ input: 256, output: 1024, width: 32, count: 4 })
				await serial.start(reference)
				serial.multiply(multiply)
				serial.attend(attend)
				serial.gate(gate)
				const product = readRegion(CONTEXT.memory, activations + 256, 4 * 64)
				expect(product).not.toStrictEqual(before)
				expect(product).toStrictEqual(readRegion(reference.memory, activations + 256, 4 * 64))
				expect(readRegion(CONTEXT.memory, attended, 4 * 64)).toStrictEqual(
					readRegion(reference.memory, attended, 4 * 64),
				)
				const gated = readRegion(CONTEXT.memory, activations + 1024, 4 * 32)
				expect(gated).not.toStrictEqual(ungated)
				expect(gated).toStrictEqual(readRegion(reference.memory, activations + 1024, 4 * 32))
			} finally {
				await executor.destroy()
				await serial.destroy()
			}
		})

		it('wakes a blocked wait with THREAD for a worker that fails after the start, and bounds the start by a deadline', async () => {
			const host = createNodeThreadHost({ size: 2, timeout: 10_000 })
			const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 3) * 4))
			try {
				await host.start(THROWING_PROGRAM, { control: control.buffer })
				sendThreadCommand(control, THREAD_OPCODES.multiply)
				const started = performance.now()
				const refusal = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, 3_000))
				expect(performance.now() - started).toBeLessThan(1_500)
				expect(isInferError(refusal) && refusal.code).toBe('THREAD')
				expect(isInferError(refusal) && refusal.context).toStrictEqual({
					worker: 1,
					name: 'Error',
					message: 'worker 1 fails on its first command',
				})
				const next = captureError(() => host.wait(control, CONTROL_SLOTS.done, 0, 3_000))
				expect(isInferError(next) && next.code).toBe('THREAD')
			} finally {
				await host.destroy()
			}
			const bound = captureError(() => createThreadDeadline(MAX_TIMEOUT_MS + 1, undefined))
			expect(isInferError(bound) && bound.code).toBe('ARGUMENT')
			const controller = new AbortController()
			const deadline = createThreadDeadline(20, controller.signal)
			deadline.start()
			controller.abort()
			await waitForDelay(40)
			expect(deadline.expired).toBe(false)
		})

		it('runs a caller program on three Node workers, each writing its own slot', async () => {
			const program = {
				source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	Atomics.store(control, setup.index, setup.index * setup.size + 1)
	post({ ready: true })
}`,
			}
			const host = createNodeThreadHost({ size: 3 })
			const control = new Int32Array(new SharedArrayBuffer(3 * 4))
			try {
				await host.start(program, { control: control.buffer })
				expect(Array.from(control)).toStrictEqual([1, 4, 7])
			} finally {
				await host.destroy()
			}
		})

		it('keeps a sub-ulp update in expectation under a stochastic overlay dither', () => {
			const values = new Float32Array(4096).fill(1 + 2 ** -9)
			const dither = { seed: 7, step: 12, tensor: computeSectionOrdinal(0, 'ffn_down') }
			const nearest = decodeCompactTensor(encodeCompactTensor(values, 1, values.length, 'BF16'))
			const dithered = decodeCompactTensor(
				encodeCompactTensor(values, 1, values.length, 'BF16', dither),
			)
			expect(nearest.every((value) => value === 1)).toBe(true)
			expect(
				Math.abs(dithered.reduce((sum, value) => sum + value, 0) / values.length - (1 + 2 ** -9)) <
					5e-4,
			).toBe(true)
		})

		it('preserves finite non-vanishing decay gradients under stiff decay with compact WY chunks', () => {
			const scratch = createDeltaWYScratch(4, DELTA_WY_CHUNK, 1)
			const q = new Float32Array(DELTA_WY_CHUNK * 4)
			const k = new Float32Array(DELTA_WY_CHUNK * 4)
			const v = new Float32Array(DELTA_WY_CHUNK * 4)
			for (let step = 0; step < DELTA_WY_CHUNK; step += 1) {
				q[step * 4] = 1
				k[step * 4] = 1
				v[step * 4] = 1
				v[step * 4 + 1] = 2
				v[step * 4 + 2] = 3
				v[step * 4 + 3] = 4
			}
			const beta = new Float32Array(DELTA_WY_CHUNK).fill(0.5)
			const alpha = new Float32Array(DELTA_WY_CHUNK).fill(1.5)
			const bias = Float32Array.of(0)
			const factor = Float32Array.of(-1)
			const logDecay = Float32Array.from(alpha, (value) =>
				computeDeltaLogDecay(value, 0, -1, false),
			)
			const state = new Float32Array(16)
			const out = new Float32Array(DELTA_WY_CHUNK * 4)
			forwardDeltaWY(q, k, v, beta, logDecay, state, out, DELTA_WY_CHUNK, 1, 1, 4, 0.5, scratch)
			const dOut = new Float32Array(DELTA_WY_CHUNK * 4)
			dOut[(DELTA_WY_CHUNK - 1) * 4] = 1
			const dState = Float64Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
			const dLogDecay = new Float32Array(DELTA_WY_CHUNK)
			const dAlphaRaw = new Float32Array(DELTA_WY_CHUNK)
			backwardDeltaWY(
				q,
				k,
				v,
				beta,
				logDecay,
				new Float32Array(16),
				dOut,
				dState,
				new Float32Array(DELTA_WY_CHUNK * 4),
				new Float32Array(DELTA_WY_CHUNK * 4),
				new Float32Array(DELTA_WY_CHUNK * 4),
				new Float32Array(DELTA_WY_CHUNK),
				dLogDecay,
				DELTA_WY_CHUNK,
				1,
				1,
				4,
				0.5,
				scratch,
			)
			backwardDeltaLogDecay(
				alpha,
				beta,
				bias,
				factor,
				new Float32Array(DELTA_WY_CHUNK),
				dLogDecay,
				new Float32Array(DELTA_WY_CHUNK),
				dAlphaRaw,
				undefined,
				undefined,
				DELTA_WY_CHUNK,
				1,
				false,
			)
			const totalLog = logDecay.reduce((sum, value) => sum + value, 0)
			expect(Math.fround(Math.exp(totalLog))).toBe(0)
			expect(Number.isFinite(out[0]) && Math.abs(dAlphaRaw[DELTA_WY_CHUNK - 1] ?? 0) > 1e-3).toBe(
				true,
			)
		})

		it('generates a seeded raster through createDiffuser and round-trips it through @orkestrel/image PNG codec', async () => {
			const bundle = buildDiffuserFixture('sdxs', 'F16', 11)
			const diffuser = await createDiffuser(bundle.source, { limit: 64, strict: true })
			try {
				const result = await diffuser.generate({
					prompt: 'a red apple',
					width: 32,
					height: 32,
					steps: 1,
					seed: 42,
				})
				const png = createPNGEncoder(result.raster).encode()
				const decoded = createPNGDecoder(png).decode()
				expect(decoded.width === 32 && decoded.height === 32).toBe(true)
				expect(decoded.samples.length === 32 * 32 * 3).toBe(true)
				expect(decoded.samples).toStrictEqual(result.raster.samples)
			} finally {
				await diffuser.destroy()
			}
		})
	})
})
