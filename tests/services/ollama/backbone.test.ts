import type { BackboneInterface } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import {
	createBackbone,
	createThreadExecutor,
	importBase,
	MemorySource,
	readGGUFHeader,
	readNamedTensor,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	computeLogits,
	matchesBits,
	rankToken,
	recoverLastState,
	SMOLLM_ARCHITECTURE,
	SPEED_TEXT,
} from '../../setup.js'
import {
	INSTRUCT_MODELS,
	readCheckpointFiles,
	readModelFiles,
	SERVICE_EXECUTORS,
} from '../../setupServer.js'

describe('the forward on SmolLM2-135M over 15 Node workers', () => {
	const held: { base?: Uint8Array<ArrayBuffer>; backbone?: BackboneInterface } = {}

	beforeAll(async () => {
		const files = await readModelFiles()
		const base = importBase(files.weights, files.tokenizer, files.config)
		held.base = base
		const begun = performance.now()
		held.backbone = await createBackbone(new MemorySource(base), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
		})
		console.info(
			`backbone load of the ${base.length}-byte base onto 15 Node workers: ${(performance.now() - begun).toFixed(1)} ms`,
		)
	})

	afterAll(() => held.backbone?.destroy())

	it('loads the base it was given', () => {
		const base = requireValue(held.base, 'the base')
		const backbone = requireValue(held.backbone, 'the backbone')
		expect(backbone.digest).toBe(createHash('sha256').update(base).digest('hex'))
		expect(backbone.architecture).toStrictEqual({
			...SMOLLM_ARCHITECTURE,
			epsilon: Math.fround(SMOLLM_ARCHITECTURE.epsilon),
		})
		expect([backbone.strict, backbone.limit]).toStrictEqual([false, 128])
	})

	it('ranks " Paris" in the top 5 after "The capital of France is" through the tied output embedding', async () => {
		const base = requireValue(held.base, 'the base')
		const backbone = requireValue(held.backbone, 'the backbone')
		const { tokenizer } = backbone
		const embedding = readNamedTensor(
			base,
			readGGUFHeader(base),
			'token_embd.weight',
			[576, 49_152],
		)
		const paris = tokenizer.encode(' Paris')
		const berlin = tokenizer.encode(' Berlin')
		expect([paris.length, berlin.length]).toStrictEqual([1, 1])
		const readings: Array<{ readonly paris: number; readonly berlin: number }> = []
		for (const text of ['The capital of France is', 'The capital of Germany is']) {
			const tokens = tokenizer.encode(text)
			const logits = computeLogits(
				embedding,
				recoverLastState(
					await backbone.embed(tokens, 30),
					await backbone.embed(tokens.slice(0, -1), 30),
					tokens.length,
				),
			)
			readings.push({
				paris: rankToken(logits, paris[0] ?? -1),
				berlin: rankToken(logits, berlin[0] ?? -1),
			})
		}
		const [france, germany] = readings
		console.info(`" Paris" ranks ${france?.paris} after France and ${germany?.paris} after Germany`)
		expect(france?.paris).toBeLessThan(5)
		expect(france?.paris).toBeLessThan(france?.berlin ?? 0)
		expect(germany?.berlin).toBeLessThan(germany?.paris ?? 0)
	})
})

// C1 on each checkpoint the exit criterion reads: a predict that reuses the cached prefix, after an
// extension or a divergence of the cached sequence, gives the logits a predict on a fresh backbone
// gives, bit for bit in the strict mode.
describe.each(INSTRUCT_MODELS)('predict on $name in the strict mode', (model) => {
	describe.each(SERVICE_EXECUTORS)('%s', (_label, create) => {
		const held: {
			base?: Uint8Array<ArrayBuffer>
			backbone?: BackboneInterface
			tokens?: readonly number[]
		} = {}

		beforeAll(async () => {
			const files = await readCheckpointFiles(model.root)
			const base = importBase(files.weights, files.tokenizer, files.config, files.settings)
			held.base = base
			const backbone = await createBackbone(new MemorySource(base), {
				executor: create(),
				strict: true,
			})
			held.backbone = backbone
			held.tokens = backbone.tokenizer.encode(SPEED_TEXT)
		})

		afterAll(() => held.backbone?.destroy())

		it('loads the pinned Instruct file in the strict mode', () => {
			const backbone = requireValue(held.backbone, 'the backbone')
			const tokens = requireValue(held.tokens, 'the tokens')
			expect([backbone.digest, backbone.strict]).toStrictEqual([model.digest, true])
			expect(tokens.length).toBeGreaterThan(41)
		})

		it('predicts an extension of the cached sequence, by many tokens and then by one, to the bits of a fresh backbone', async () => {
			const base = requireValue(held.base, 'the base')
			const backbone = requireValue(held.backbone, 'the backbone')
			const tokens = requireValue(held.tokens, 'the tokens')
			await backbone.predict(tokens.slice(0, 24))
			for (const length of [40, 41]) {
				const fresh = await createBackbone(new MemorySource(base), {
					executor: create(),
					strict: true,
				})
				onTestFinished(() => fresh.destroy())
				const sequence = tokens.slice(0, length)
				expect(matchesBits(await backbone.predict(sequence), await fresh.predict(sequence))).toBe(
					true,
				)
			}
		})

		it('predicts a divergence from the cached sequence to the bits of a fresh backbone, and to other bits than the cached sequence', async () => {
			const base = requireValue(held.base, 'the base')
			const backbone = requireValue(held.backbone, 'the backbone')
			const tokens = requireValue(held.tokens, 'the tokens')
			const cached = await backbone.predict(tokens.slice(0, 40))
			const divergence = [
				...tokens.slice(0, 12),
				...backbone.tokenizer.encode(' and nothing else came of it.'),
			]
			expect(divergence[12]).not.toBe(tokens[12])
			const fresh = await createBackbone(new MemorySource(base), {
				executor: create(),
				strict: true,
			})
			onTestFinished(() => fresh.destroy())
			const logits = await backbone.predict(divergence)
			expect(matchesBits(logits, await fresh.predict(divergence))).toBe(true)
			expect(matchesBits(logits, cached)).toBe(false)
		})
	})
})
