import type { GGUFHeader, SafetensorsTensor } from '@src/core'
import type { CheckpointFiles } from '../../setupServer.js'
import { requireValue } from '@orkestrel/test'
import {
	configToMetadata,
	digestBytes,
	importBase,
	importShards,
	MemorySource,
	readArchitecture,
	readGGUF,
	readSafetensors,
	tokenizerToMetadata,
} from '@src/core'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	INSTRUCT_BASE_DIGEST,
	INSTRUCT_PIN,
	INSTRUCT_ROOT,
	readCheckpointFiles,
} from '../../setupServer.js'

describe('importBase and importShards on SmolLM2-135M-Instruct', () => {
	const held: {
		files?: CheckpointFiles
		single?: Uint8Array<ArrayBuffer>
		singleDigest?: string
		header?: GGUFHeader
		tensors?: readonly SafetensorsTensor[]
	} = {}

	beforeAll(async () => {
		const files = await readCheckpointFiles(INSTRUCT_ROOT)
		held.files = files
		const single = importBase(files.weights, files.tokenizer, files.config, files.settings)
		held.single = single
		held.singleDigest = await digestBytes(single)
		held.header = await readGGUF(new MemorySource(single))
		const [tensors] = readSafetensors(files.weights)
		held.tensors = tensors
	})

	it('imports the pinned Instruct checkpoint with its tokenizer settings to INSTRUCT_BASE_DIGEST', () => {
		const files = requireValue(held.files, 'the Instruct files')
		const header = requireValue(held.header, 'the GGUF header')
		const singleDigest = requireValue(held.singleDigest, 'the imported digest')
		expect(INSTRUCT_PIN.root).toBe(INSTRUCT_ROOT)
		expect(singleDigest).toBe(INSTRUCT_BASE_DIGEST)
		expect(header.version).toBe(3)
		expect(header.metadata).toStrictEqual(
			new Map([
				...configToMetadata(files.config),
				...tokenizerToMetadata(files.tokenizer, files.settings),
			]),
		)
		expect(readArchitecture(header.metadata)).toStrictEqual({
			family: 'llama',
			dimension: 576,
			layers: 30,
			queries: 9,
			groups: 3,
			head: 64,
			rotary: 64,
			width: 1536,
			vocabulary: 49_152,
			theta: 100_000,
			epsilon: Math.fround(1e-5),
		})
		expect(header.tensors).toHaveLength(2 + 30 * 9)
	})

	it('produces the exact same GGUF digest through importShards as importBase', async () => {
		const files = requireValue(held.files, 'the Instruct files')
		const tensors = requireValue(held.tensors, 'the checkpoint tensors')
		const single = requireValue(held.single, 'the single import bytes')
		const singleDigest = requireValue(held.singleDigest, 'the single import digest')
		const shardName = 'model-00001-of-00001.safetensors'
		const index = JSON.stringify({
			metadata: { total_size: files.weights.byteLength },
			weight_map: Object.fromEntries(tensors.map((tensor) => [tensor.name, shardName])),
		})
		const sharded = importShards(
			index,
			new Map([[shardName, files.weights]]),
			files.tokenizer,
			files.config,
			files.settings,
		)
		expect(sharded.byteLength).toBe(single.byteLength)
		expect(await digestBytes(sharded)).toBe(singleDigest)
		expect(singleDigest).toBe(INSTRUCT_BASE_DIGEST)
	})
})
