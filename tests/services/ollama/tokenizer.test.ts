import type { GGUFHeader, TokenizerInterface } from '@src/core'
import type { ModelFiles } from '../../setupServer.js'
import { join } from 'node:path'
import {
	buildGGUF,
	createTokenizer,
	joinBytes,
	readGGUFHeader,
	readJSONRecord,
	readMetadataStrings,
	tokenizerToMetadata,
	WordMerge,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	buildMergeRanks,
	buildSeededWords,
	encodeByteLevel,
	MERGE_SEEDS,
	mergeByRescan,
	TOKENIZER_SAMPLE,
} from '../../setup.js'
import {
	digestFile,
	INSTRUCT_ROOT,
	INSTRUCT_SETTINGS_DIGEST,
	readCheckpointFiles,
	readModelFiles,
} from '../../setupServer.js'

describe('the SmolLM2-135M tokenizer through a GGUF file', () => {
	const held: {
		files?: ModelFiles
		header?: GGUFHeader
		tokenizer?: TokenizerInterface
		lines?: readonly string[]
	} = {}

	beforeAll(async () => {
		const files = await readModelFiles()
		held.files = files
		const header = readGGUFHeader(
			buildGGUF(tokenizerToMetadata(files.tokenizer), [], new Uint8Array(0)),
		)
		held.header = header
		held.tokenizer = createTokenizer(header.metadata)
		held.lines = files.readme.split(/\r\n|\n/)
	})

	it('round-trips every line of the model card and the whole card exactly', () => {
		const files = requireValue(held.files, 'the model files')
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		const lines = requireValue(held.lines, 'the model card lines')
		expect(lines.length).toBeGreaterThan(20)
		for (const line of lines) expect(tokenizer.decode(tokenizer.encode(line))).toBe(line)
		expect(tokenizer.decode(tokenizer.encode(files.readme))).toBe(files.readme)
	})

	it.each(TOKENIZER_SAMPLE)('round-trips %j exactly', (text) => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		expect(tokenizer.decode(tokenizer.encode(text))).toBe(text)
	})

	it('encodes the chat control tokens as the ids the tokenizer configuration assigns', () => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		expect(tokenizer.encode('<|endoftext|>')).toStrictEqual([0])
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>').slice(0, 1)).toStrictEqual([1])
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>').at(-1)).toBe(2)
	})

	it('merges every model-card line, seeded text, and long runs exactly as the rescanning merge does', () => {
		const files = requireValue(held.files, 'the model files')
		const header = requireValue(held.header, 'the header')
		const lines = requireValue(held.lines, 'the model card lines')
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
			const fast = new WordMerge(word, { ranks }).execute()
			return JSON.stringify(fast) !== JSON.stringify(mergeByRescan(word, ranks))
		})
		expect(differences).toStrictEqual([])
	})

	it('emits ids inside the vocabulary and merges English into fewer tokens than bytes', () => {
		const files = requireValue(held.files, 'the model files')
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		const ids = tokenizer.encode(files.readme)
		expect(ids.every((id) => Number.isInteger(id) && id >= 0 && id < 49_152)).toBe(true)
		expect(ids.length).toBeLessThan(new TextEncoder().encode(files.readme).length / 2)
	})

	it('returns bytes that join, token by token, to the UTF-8 of every model-card line', () => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		const lines = requireValue(held.lines, 'the model card lines')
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
describe('the SmolLM2-135M-Instruct tokenizer through a GGUF file', () => {
	const held: { definition?: string; tokenizer?: TokenizerInterface; template?: unknown } = {}

	beforeAll(async () => {
		const { tokenizer: definition, settings } = await readCheckpointFiles(INSTRUCT_ROOT)
		held.definition = definition
		held.tokenizer = createTokenizer(
			readGGUFHeader(buildGGUF(tokenizerToMetadata(definition, settings), [], new Uint8Array(0)))
				.metadata,
		)
		held.template = readJSONRecord(settings, 'tokenizer_config.json')['chat_template']
	})

	it('reads the tokenizer.json the base holds, and the pinned tokenizer_config.json', async () => {
		const definition = requireValue(held.definition, 'the tokenizer.json text')
		expect(definition).toBe((await readModelFiles()).tokenizer)
		expect(await digestFile(join(INSTRUCT_ROOT, 'tokenizer_config.json'))).toBe(
			INSTRUCT_SETTINGS_DIGEST,
		)
	})

	it('holds the chat template, <|im_start|> as begin, and <|im_end|> as end', () => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		const { template } = held
		expect(typeof template).toBe('string')
		expect(tokenizer.template).toBe(template)
		expect([tokenizer.begin, tokenizer.end]).toStrictEqual([1, 2])
		expect(tokenizer.decode([1])).toBe('<|im_start|>')
		expect(tokenizer.decode([2])).toBe('<|im_end|>')
	})

	it('ends a generation on <|im_end|> and <|endoftext|>, and on no other token', () => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		expect(tokenizer.ends).toStrictEqual([0, 2])
		expect(tokenizer.ends).toContain(tokenizer.encode('<|im_end|>')[0])
	})

	it('prepends nothing, as add_bos_token is absent', () => {
		const tokenizer = requireValue(held.tokenizer, 'the tokenizer')
		expect(tokenizer.encode('<|im_start|>user\nHi<|im_end|>')).toStrictEqual([
			1,
			...tokenizer.encode('user\nHi'),
			2,
		])
		expect(tokenizer.encode('')).toStrictEqual([])
	})
})
