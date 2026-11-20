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
import { afterAll, describe, expect, it } from 'vitest'
import { computeLogits, rankToken, recoverLastState, SMOLLM_ARCHITECTURE } from '../setup.js'
import { readModelFiles } from '../setupServer.js'

describe('the forward on SmolLM2-135M over 15 Node workers', async () => {
	const files = await readModelFiles()
	const base = importBase(files.weights, files.tokenizer, files.config)
	const begun = performance.now()
	const backbone = await createBackbone(new MemorySource(base), {
		executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
	})
	console.info(
		`backbone load of the ${base.length}-byte base onto 15 Node workers: ${(performance.now() - begun).toFixed(1)} ms`,
	)
	const tokenizer = backbone.tokenizer

	afterAll(() => backbone.destroy())

	it('loads the base it was given', () => {
		expect(backbone.digest).toBe(createHash('sha256').update(base).digest('hex'))
		expect(backbone.architecture).toStrictEqual({
			...SMOLLM_ARCHITECTURE,
			epsilon: Math.fround(SMOLLM_ARCHITECTURE.epsilon),
		})
		expect([backbone.strict, backbone.limit]).toStrictEqual([false, 128])
	})

	it('ranks " Paris" in the top 5 after "The capital of France is" through the tied output embedding', async () => {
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
