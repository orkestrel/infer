import { createHash } from 'node:crypto'
import { requireValue } from '@orkestrel/test'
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
import {
	computeLogits,
	computeRelativeError,
	rankToken,
	recoverLastState,
	SMOLLM_ARCHITECTURE,
} from '../setup.js'
import { readLabelledRows, readModelFiles, readProbeFeatures } from '../setupServer.js'

describe('the forward on SmolLM2-135M over 15 Node workers', async () => {
	const files = await readModelFiles()
	const base = importBase(files.weights, files.tokenizer, files.config)
	const begun = performance.now()
	const backbone = await createBackbone(
		new MemorySource(base),
		createThreadExecutor(createNodeThreadHost({ size: 15 })),
	)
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

	it("pools layer-30 features within 1e-4 relative L2 of round one's half-split forward", async () => {
		const rows = await readLabelledRows()
		const features = await readProbeFeatures()
		const encoded = rows.map((row) => ({ row, tokens: tokenizer.encode(row.state) }))
		const longest = encoded.reduce((most, entry) =>
			entry.tokens.length > most.tokens.length ? entry : most,
		)
		const sample = [...encoded.filter((_, index) => index % 69 === 0), longest]
		const errors: number[] = []
		for (const { row, tokens } of sample) {
			const reference = requireValue(features.get(row.id), `round one's feature of ${row.id}`)
			errors.push(computeRelativeError(reference, await backbone.embed(tokens, 30)))
		}
		const first = requireValue(sample[0], 'a sampled row')
		const other = requireValue(sample[1], 'a second sampled row')
		const crossed = computeRelativeError(
			requireValue(features.get(other.row.id), 'a second feature'),
			await backbone.embed(first.tokens, 30),
		)
		const shallow = computeRelativeError(
			requireValue(features.get(first.row.id), 'a first feature'),
			await backbone.embed(first.tokens, 29),
		)
		const largest = Math.max(...errors)
		console.info(
			`layer-30 features of ${sample.length} E1 rows, the longest ${longest.tokens.length} tokens: largest relative L2 ${largest.toExponential(3)} against round one; another row's ${crossed.toExponential(3)}; depth 29's ${shallow.toExponential(3)}`,
		)
		expect(errors.every(Number.isFinite)).toBe(true)
		expect(largest).toBeLessThan(1e-4)
		expect(crossed).toBeGreaterThan(1e-2)
		expect(shallow).toBeGreaterThan(1e-4)
	})
})
