import { buildGGUF, createTokenizer, readGGUFHeader, tokenizerToMetadata } from '@src/core'
import { describe, expect, it } from 'vitest'
import { TOKENIZER_SAMPLE } from '../setup.js'
import { readModelFiles } from '../setupServer.js'

describe('the SmolLM2-135M tokenizer through a GGUF file', async () => {
	const files = await readModelFiles()
	const header = readGGUFHeader(
		buildGGUF(tokenizerToMetadata(files.tokenizer), [], new Uint8Array(0)),
	)
	const tokenizer = createTokenizer(header.metadata)
	const lines = files.readme.split(/\r\n|\n/)

	it('round-trips every line of the model card and the whole card exactly', () => {
		expect(lines.length).toBeGreaterThan(20)
		for (const line of lines) expect(tokenizer.decode(tokenizer.encode(line))).toBe(line)
		expect(tokenizer.decode(tokenizer.encode(files.readme))).toBe(files.readme)
	})

	it.each(TOKENIZER_SAMPLE)('round-trips %j exactly', (text) => {
		expect(tokenizer.decode(tokenizer.encode(text))).toBe(text)
	})

	it('encodes the chat control tokens as the ids the tokenizer configuration assigns', () => {
		expect(tokenizer.encode('<|endoftext|>')).toStrictEqual([0])
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>').slice(0, 1)).toStrictEqual([1])
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>').at(-1)).toBe(2)
	})

	it('emits ids inside the vocabulary and merges English into fewer tokens than bytes', () => {
		const ids = tokenizer.encode(files.readme)
		expect(ids.every((id) => Number.isInteger(id) && id >= 0 && id < 49_152)).toBe(true)
		expect(ids.length).toBeLessThan(new TextEncoder().encode(files.readme).length / 2)
	})
})
