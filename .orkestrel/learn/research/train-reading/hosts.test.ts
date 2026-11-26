// Prints each depth's feature, weight, and file digests of the hybrid head in Node.
import { createBackbone, createSerialExecutor, digestBytes, MemorySource } from '@orkestrel/learn'
import { Trainer } from '@src/core'
import { expect, it } from 'vitest'
import {
	buildTinyBase,
	TINY_HYBRID_ARCHITECTURE,
	TOPIC_QUESTION,
	TOPIC_ROWS,
	viewWeightBytes,
} from '../../../tests/setup.js'

it('prints the stages', async () => {
	const backbone = await createBackbone(new MemorySource(buildTinyBase(TINY_HYBRID_ARCHITECTURE)), {
		executor: createSerialExecutor(),
		strict: true,
	})
	const stages = []
	for (const depth of [1, 2]) {
		const features = []
		for (const row of TOPIC_ROWS) features.push(await backbone.embed(backbone.tokenizer.encode(row.state), depth))
		const joined = new Uint8Array(features.flatMap((feature) => Array.from(new Uint8Array(feature.buffer))))
		const result = await new Trainer({ backbone, depth, question: TOPIC_QUESTION, folds: 3, repeats: 2, penalties: [0.01, 1] }).execute(TOPIC_ROWS)
		const weights = new Uint8Array(viewWeightBytes(result.weights).flatMap((view) => Array.from(view)))
		stages.push({ depth, features: await digestBytes(joined), weights: await digestBytes(weights), file: await digestBytes(result.bytes) })
	}
	console.log(JSON.stringify(stages))
	await backbone.destroy()
	expect(stages.length).toBe(2)
})
