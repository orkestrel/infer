import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
	computeElements,
	computeTensorBytes,
	configToMetadata,
	createTokenizer,
	digestBytes,
	importBase,
	importShards,
	MemorySource,
	readArchitecture,
	readGGUF,
	readGGUFTensor,
	readJSONRecord,
	readMetadataBoolean,
	readMetadataInteger,
	readMetadataString,
	readSafetensors,
	readShards,
	tokenizerToMetadata,
	widenTensor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildLlamaSources, buildShardNames, buildShards } from '../setup.js'
import { digestFile, MODEL_ROOT, readModelFiles } from '../setupServer.js'

describe('importBase on SmolLM2-135M', async () => {
	const files = await readModelFiles()
	const base = importBase(files.weights, files.tokenizer, files.config)
	const source = new MemorySource(base)
	const header = await readGGUF(source)
	const [checkpoint, start] = readSafetensors(files.weights)
	const stored = new Map(checkpoint.map((tensor) => [tensor.name, tensor]))

	it('writes the header the configuration and the tokenizer define', () => {
		expect(header.version).toBe(3)
		expect(header.metadata).toStrictEqual(
			new Map([...configToMetadata(files.config), ...tokenizerToMetadata(files.tokenizer)]),
		)
		expect(readArchitecture(header.metadata)).toStrictEqual({
			dimension: 576,
			layers: 30,
			queries: 9,
			groups: 3,
			width: 1536,
			vocabulary: 49_152,
			theta: 100_000,
			epsilon: Math.fround(1e-5),
		})
		expect(header.tensors).toHaveLength(2 + 30 * 9)
		expect(header.tensors.slice(0, 3).map((tensor) => tensor.name)).toStrictEqual([
			'token_embd.weight',
			'blk.0.attn_norm.weight',
			'blk.0.attn_q.weight',
		])
		expect(header.tensors.at(-1)?.name).toBe('output_norm.weight')
		expect(checkpoint.every((tensor) => tensor.format === 'BF16')).toBe(true)
		expect(header.tensors.filter((tensor) => tensor.format === 'F32')).toHaveLength(2 * 30 + 1)
		expect(
			header.tensors.every(
				(tensor) => tensor.format === (tensor.dimensions.length === 1 ? 'F32' : 'BF16'),
			),
		).toBe(true)
		expect(checkpoint.some((tensor) => tensor.name === 'lm_head.weight')).toBe(false)
	})

	it('keeps every tensor value, with query and key rows reordered into interleaved heads and each gain widened to F32', () => {
		const heads = new Map([
			['attn_q', 9],
			['attn_k', 3],
		])
		const sources = buildLlamaSources(30)
		const mismatched = header.tensors.filter((tensor) => {
			const original = stored.get(sources.get(tensor.name) ?? '')
			if (original === undefined) return true
			const length = computeTensorBytes(tensor)
			const written = base.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + length,
			)
			const read = files.weights.subarray(
				start + original.offset,
				start + original.offset + computeTensorBytes(original),
			)
			if (tensor.dimensions.length === 1) {
				// An F32 widened from BF16 holds the BF16 bits as its high half and zero as its low half.
				const widened = Uint8Array.from(
					{ length: computeElements(tensor.dimensions) * 4 },
					(_, byte) => (byte % 4 < 2 ? 0 : (read[2 * Math.floor(byte / 4) + (byte % 4) - 2] ?? 0)),
				)
				return (
					tensor.dimensions.join(',') !== original.dimensions.join(',') ||
					Buffer.compare(written, widened) !== 0
				)
			}
			const count = heads.get(tensor.name.split('.')[2] ?? '') ?? 1
			const row = heads.has(tensor.name.split('.')[2] ?? '')
				? (tensor.dimensions[0] ?? 0) * 2
				: length
			const size = length / row / count
			const rows = Array.from({ length: count }, (_, head) =>
				Array.from({ length: Math.max(1, size / 2) }, (_slot, pair) =>
					(size === 1 ? [0] : [0, 1]).map((half) => [
						head * size + 2 * pair + half,
						head * size + half * (size / 2) + pair,
					]),
				),
			).flat(2)
			return (
				tensor.dimensions.join(',') !== original.dimensions.join(',') ||
				rows.some(
					([target = 0, origin = 0]) =>
						Buffer.compare(
							written.subarray(target * row, (target + 1) * row),
							read.subarray(origin * row, (origin + 1) * row),
						) !== 0,
				)
			)
		})
		expect(mismatched.map((tensor) => tensor.name)).toStrictEqual([])
	})

	it('reads and widens the whole base through a memory source within twice the 437 ms P1 reading', async () => {
		const elapsed: number[] = []
		for (const _ of [0, 1, 2]) {
			const begun = performance.now()
			const widened = await Promise.all(
				header.tensors.map((tensor) => readGGUFTensor(source, header, tensor)),
			)
			elapsed.push(performance.now() - begun)
			expect(widened.reduce((total, values) => total + values.length, 0)).toBe(
				checkpoint.reduce((total, tensor) => total + computeElements(tensor.dimensions), 0),
			)
		}
		const [, norm] = header.tensors
		const original = stored.get('model.layers.0.input_layernorm.weight')
		if (norm === undefined || original === undefined)
			throw new Error('Both files hold the first block norm.')
		expect(Array.from(await readGGUFTensor(source, header, norm))).toStrictEqual(
			Array.from(
				widenTensor(
					files.weights.subarray(start + original.offset, start + original.offset + 1152),
					'BF16',
				),
			),
		)
		const reading = `read and widen of the whole base through MemorySource: fastest ${Math.min(...elapsed).toFixed(1)} ms of [${elapsed.map((value) => value.toFixed(1)).join(', ')}] ms; bar ${2 * 437} ms`
		console.info(reading)
		expect(Math.min(...elapsed)).toBeLessThan(2 * 437)
	})

	it('imports the checkpoint split into two shards at a tensor boundary, with an index, to the same bytes as the one file', () => {
		const begun = performance.now()
		const { index, shards } = buildShards(files.weights, buildShardNames(2))
		const split = performance.now()
		const sharded = importShards(index, shards, files.tokenizer, files.config)
		const imported = performance.now()
		const single = importBase(files.weights, files.tokenizer, files.config)
		const ended = performance.now()
		const sizes = [...shards.values()].map((bytes) => bytes.length)
		expect(sizes).toHaveLength(2)
		expect(sizes.every((size) => size > 0)).toBe(true)
		const names = readShards(index, shards).map((tensor) => tensor.name)
		expect(names.toSorted()).toStrictEqual(checkpoint.map((tensor) => tensor.name).toSorted())
		expect(Buffer.compare(sharded, base)).toBe(0)
		expect(Buffer.compare(single, base)).toBe(0)
		const reading = `sharded import of SmolLM2-135M: split into shards of [${sizes.join(', ')}] bytes in ${(split - begun).toFixed(1)} ms; importShards ${(imported - split).toFixed(1)} ms against importBase ${(ended - imported).toFixed(1)} ms; ${sharded.length} GGUF bytes, equal`
		console.info(reading)
	})

	it('reads its own tokenizer_config.json to the same ids config.json gives, and no template', async () => {
		const settings = await readFile(join(MODEL_ROOT, 'tokenizer_config.json'), 'utf8')
		const read = await readGGUF(
			new MemorySource(importBase(files.weights, files.tokenizer, files.config, settings)),
		)
		expect(read.metadata).toStrictEqual(header.metadata)
		expect(readMetadataInteger(read.metadata, 'tokenizer.ggml.eos_token_id')).toBe(0)
	})
})

// SmolLM2-135M-Instruct at Hugging Face revision `12fd25f7`, the checkpoint the exit criterion reads,
// sits beside the pinned base; its directory holds no model card, so its files are read here.
describe('importBase on SmolLM2-135M-Instruct, with its tokenizer_config.json', async () => {
	const root = join(MODEL_ROOT, '..', 'smollm2-135m-instruct')
	const weights = await readFile(join(root, 'model.safetensors'))
	const tokenizer = await readFile(join(root, 'tokenizer.json'), 'utf8')
	const config = await readFile(join(root, 'config.json'), 'utf8')
	const settings = await readFile(join(root, 'tokenizer_config.json'), 'utf8')
	const base = importBase(
		new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength),
		tokenizer,
		config,
		settings,
	)
	const header = await readGGUF(new MemorySource(base))
	const template = readJSONRecord(settings, 'tokenizer_config.json')['chat_template']

	it('reads the pinned checkpoint', async () => {
		expect(await digestFile(join(root, 'model.safetensors'))).toBe(
			'5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c',
		)
	})

	it('writes, without the tokenizer_config.json, the bytes of the F32-gain file Ollama 0.40.16 loads', async () => {
		// U0 widened the gains of the BF16-gain import by hand to this file, which loaded and ran on
		// Ollama's CPU path where the BF16-gain file crashed it.
		const plain = importBase(
			new Uint8Array(weights.buffer, weights.byteOffset, weights.byteLength),
			tokenizer,
			config,
		)
		expect(await digestBytes(plain)).toBe(
			'443e9ca6a0fb4abe06669865bd5e3c6429c45cd60b2b8b196c457cfafc620089',
		)
		expect(await digestBytes(base)).not.toBe(await digestBytes(plain))
	})

	it('writes the chat template, the BOS and EOS ids, and add_bos_token the file names', () => {
		expect(typeof template).toBe('string')
		expect(readMetadataString(header.metadata, 'tokenizer.chat_template')).toBe(template)
		expect(readMetadataInteger(header.metadata, 'tokenizer.ggml.bos_token_id')).toBe(1)
		expect(readMetadataInteger(header.metadata, 'tokenizer.ggml.eos_token_id')).toBe(2)
		expect(readMetadataBoolean(header.metadata, 'tokenizer.ggml.add_bos_token')).toBe(false)
		expect(header.metadata.has('tokenizer.ggml.eot_token_id')).toBe(false)
		expect(header.metadata).toStrictEqual(
			new Map([...configToMetadata(config), ...tokenizerToMetadata(tokenizer, settings)]),
		)
		expect(
			header.tensors.every(
				(tensor) => tensor.format === (tensor.dimensions.length === 1 ? 'F32' : 'BF16'),
			),
		).toBe(true)
	})

	it('loads a tokenizer holding the template, its ids, and an end-of-generation set with <|im_end|>', () => {
		const loaded = createTokenizer(header.metadata)
		expect(loaded.template).toBe(template)
		expect([loaded.begin, loaded.end]).toStrictEqual([1, 2])
		expect(loaded.encode('<|im_end|>')).toStrictEqual([2])
		expect(loaded.ends).toStrictEqual([0, 2])
		expect(loaded.encode('Hi')).not.toContain(1)
		expect(loaded.decode([loaded.begin ?? -1, loaded.end ?? -1])).toBe('<|im_start|><|im_end|>')
	})
})
