import type { InferProviderResult } from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { join } from 'node:path'
import {
	createBackbone,
	createInferProvider,
	createQwen35Format,
	createThreadExecutor,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { beforeAll, describe, expect, it } from 'vitest'
import { QWEN35_DIGEST, QWEN35_ROOT } from '../../setupServer.js'

const CUE = '\n\nI have reasoned long enough. I will give the final answer now.\n'

describe('bounded reasoning on Qwen3.5-0.8B q8_0 over 15 Node workers', () => {
	const readings = new Map<
		string,
		{
			readonly result: InferProviderResult
			readonly events: ReadonlyArray<readonly [token: number, forced: boolean]>
		}
	>()
	const held = { digest: '', close: [-1], conclusion: [-1] }

	beforeAll(async () => {
		const backbone = await createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			limit: 512,
		})
		try {
			const { tokenizer } = backbone
			held.digest = backbone.digest
			held.close = [...tokenizer.encode('</think>')]
			held.conclusion = [...tokenizer.encode(CUE), ...held.close, ...tokenizer.encode('\n\n')]
			for (const [name, think] of [
				['limit', { limit: 64, cue: CUE }],
				['reserve', { reserve: 128, cue: CUE }],
				['control', true],
			] as const) {
				const heard = createRecorder<readonly [token: number, forced: boolean]>()
				const emitter = requireValue(backbone.emitter, 'the backbone emitter')
				emitter.on('token', heard.handler)
				const result = await createInferProvider({
					backbone,
					format: createQwen35Format(),
					sampler: { temperature: 0 },
					limit: 256,
					think,
				}).generate(
					[
						{
							id: 'sky',
							role: 'user',
							content: 'Explain in three short sentences why the sky is blue.',
						},
					],
					new AbortController().signal,
				)
				emitter.off('token', heard.handler)
				readings.set(name, { result, events: [...heard.calls] })
				console.info(
					`${name}: ${heard.count} tokens, reasoning ${JSON.stringify(result.reasoning)}, usage ${JSON.stringify(result.usage)}, truncated ${result.truncated}, answer ${JSON.stringify(result.content)}`,
				)
			}
		} finally {
			await backbone.destroy()
		}
	})

	// The reserve leaves 128 of 256 tokens for the reasoning and the conclusion together.
	it.each([
		['limit', 64, 0],
		['reserve', 128, 1],
	] as const)('closes the reasoning at its %s and answers', (name, most, share) => {
		const { result, events } = requireValue(readings.get(name), name)
		const { close, conclusion, digest } = held
		expect(digest).toBe(QWEN35_DIGEST)
		expect(close).toHaveLength(1)
		const start = events.findIndex(([, forced]) => forced)
		const forced = events.filter((event) => event[1])
		const closed = events.find(([token]) => token === close[0])
		expect(start).toBe(most - share * conclusion.length)
		expect(forced.map(([token]) => token)).toStrictEqual(conclusion)
		expect(events.slice(start, start + conclusion.length)).toStrictEqual(forced)
		expect(result.reasoning).toStrictEqual({
			tokens: start,
			cut: closed?.[1],
			forced: forced.length,
		})
		expect(result.reasoning?.cut).toBe(true)
		expect(result.content.trim()).not.toBe('')
	})

	it('reasons past both bounds without one, with no forced token and no counts', () => {
		const { result, events } = requireValue(readings.get('control'), 'control')
		expect(events.slice(0, 129).some(([token]) => token === held.close[0])).toBe(false)
		expect(events.length).toBeGreaterThan(128)
		expect(events.some(([, forced]) => forced)).toBe(false)
		expect(result.reasoning).toBeUndefined()
	})
})
