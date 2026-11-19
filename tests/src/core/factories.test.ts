import {
	createTokenizer,
	createSerialExecutor,
	createThreadExecutor,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildTokenizerMetadata, FIXTURE_SPECIAL, createInertHost } from '../../setup.js'

describe('createTokenizer', () => {
	it('creates the tokenizer the tokenizer keys define', () => {
		const tokenizer = createTokenizer(buildTokenizerMetadata())
		expect(tokenizer.encode('hello world')).toStrictEqual([259, 112, 262, 109, 101])
		expect(tokenizer.encode(FIXTURE_SPECIAL)).toStrictEqual([0])
	})

	it('reads every token as normal when the token types are absent', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([['tokenizer.ggml.token_type', undefined]]),
		)
		expect(tokenizer.encode(FIXTURE_SPECIAL)).not.toContain(0)
	})

	it('selects the GPT-2 pattern for the gpt-2 pre-tokenizer', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([['tokenizer.ggml.pre', { encoding: 'string', value: 'gpt-2' }]]),
		)
		expect(tokenizer.encode('a12')).toStrictEqual([98, 263])
	})

	it('prepends the begin id when the file asks for it', () => {
		const tokenizer = createTokenizer(
			buildTokenizerMetadata([
				['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: true }],
				['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 0 }],
			]),
		)
		expect(tokenizer.encode('hi')).toStrictEqual([0, 105, 106])
		const plain = createTokenizer(
			buildTokenizerMetadata([
				['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: false }],
			]),
		)
		expect(plain.encode('hi')).toStrictEqual([105, 106])
	})

	it('refuses tokenizer keys it cannot read with FORMAT', () => {
		for (const changes of [
			[['tokenizer.ggml.model', { encoding: 'string', value: 'llama' }]],
			[['tokenizer.ggml.model', undefined]],
			[['tokenizer.ggml.pre', { encoding: 'string', value: 'qwen2' }]],
			[['tokenizer.ggml.pre', undefined]],
			[['tokenizer.ggml.tokens', undefined]],
			[['tokenizer.ggml.tokens', { encoding: 'string', value: 'a' }]],
			[['tokenizer.ggml.merges', undefined]],
			[['tokenizer.ggml.token_type', { encoding: 'array', element: 'float32', value: [1] }]],
			[['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: true }]],
			[['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: ['x y'] }]],
		] as const) {
			expect(() => createTokenizer(buildTokenizerMetadata(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})
})

describe('executor factories', () => {
	it('creates a one-thread executor', () => {
		const executor = createSerialExecutor()
		expect(executor).toBeInstanceOf(SerialExecutor)
		expect(executor.shared).toBe(false)
	})

	it('creates a threaded executor over a host', () => {
		const executor = createThreadExecutor(createInertHost(2).host)
		expect(executor).toBeInstanceOf(ThreadExecutor)
		expect(executor.shared).toBe(true)
	})
})
