import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
	buildGGUF,
	createTokenizer,
	joinBytes,
	readGGUFHeader,
	readJSONRecord,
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
import { digestFile, MODEL_ROOT, readModelFiles } from '../setupServer.js'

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

	it('returns bytes that join, token by token, to the UTF-8 of every model-card line', () => {
		const encoder = new TextEncoder()
		const differences = lines.filter((line) => {
			const parts = tokenizer.encode(line).map((token) => tokenizer.bytes(token))
			return Buffer.compare(joinBytes(parts), encoder.encode(line)) !== 0
		})
		expect(differences).toStrictEqual([])
	})
})

// SmolLM2-135M-Instruct shares the base's tokenizer.json; its tokenizer_config.json carries the chat
// template and names <|im_start|> and <|im_end|> as its beginning and end of sequence.
describe('the SmolLM2-135M-Instruct tokenizer through a GGUF file', async () => {
	const root = join(MODEL_ROOT, '..', 'smollm2-135m-instruct')
	const definition = await readFile(join(root, 'tokenizer.json'), 'utf8')
	const settings = await readFile(join(root, 'tokenizer_config.json'), 'utf8')
	const tokenizer = createTokenizer(
		readGGUFHeader(buildGGUF(tokenizerToMetadata(definition, settings), [], new Uint8Array(0)))
			.metadata,
	)
	const template = readJSONRecord(settings, 'tokenizer_config.json')['chat_template']

	it('reads the tokenizer.json the base holds, and the pinned tokenizer_config.json', async () => {
		expect(definition).toBe((await readModelFiles()).tokenizer)
		expect(await digestFile(join(root, 'tokenizer_config.json'))).toBe(
			'4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df',
		)
	})

	it('holds the chat template, <|im_start|> as begin, and <|im_end|> as end', () => {
		expect(typeof template).toBe('string')
		expect(tokenizer.template).toBe(template)
		expect([tokenizer.begin, tokenizer.end]).toStrictEqual([1, 2])
		expect(tokenizer.decode([1])).toBe('<|im_start|>')
		expect(tokenizer.decode([2])).toBe('<|im_end|>')
	})

	it('ends a generation on <|im_end|> and <|endoftext|>, and on no other token', () => {
		expect(tokenizer.ends).toStrictEqual([0, 2])
		expect(tokenizer.ends).toContain(tokenizer.encode('<|im_end|>')[0])
	})

	it('prepends nothing, as add_bos_token is absent', () => {
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>')).toStrictEqual([
			1,
			...tokenizer.encode('user\nHi'),
			2,
		])
		expect(tokenizer.encode('')).toStrictEqual([])
	})
})
