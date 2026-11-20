import {
	buildGGUF,
	createTokenizer,
	readGGUFHeader,
	readMetadataStrings,
	tokenizerToMetadata,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import { WordMerge } from '../../src/core/tokenizers/WordMerge.js'
import {
	buildMergeRanks,
	buildSeededWords,
	encodeByteLevel,
	MERGE_SEEDS,
	mergeByRescan,
	TOKENIZER_SAMPLE,
} from '../setup.js'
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

	it('merges every model-card line, seeded text, and long runs exactly as the rescanning merge does', () => {
		const merges = requireValue(
			readMetadataStrings(header.metadata, 'tokenizer.ggml.merges'),
			'the SmolLM2 tokenizer holds merges',
		)
		const ranks = buildMergeRanks(merges, 1)
		const alphabet = encodeByteLevel(files.readme.slice(0, 2_000))
		const words = [
			...lines.map((line) => encodeByteLevel(line)),
			...MERGE_SEEDS.flatMap((seed) => buildSeededWords(seed, alphabet, 10, 64)),
			encodeByteLevel('a'.repeat(1_000)),
			encodeByteLevel('ab'.repeat(500)),
		]
		const differences = words.filter((word) => {
			const fast = new WordMerge(word, ranks).execute()
			return JSON.stringify(fast) !== JSON.stringify(mergeByRescan(word, ranks))
		})
		expect(differences).toStrictEqual([])
	})

	it('emits ids inside the vocabulary and merges English into fewer tokens than bytes', () => {
		const ids = tokenizer.encode(files.readme)
		expect(ids.every((id) => Number.isInteger(id) && id >= 0 && id < 49_152)).toBe(true)
		expect(ids.length).toBeLessThan(new TextEncoder().encode(files.readme).length / 2)
	})
})
