import { createScratch } from '@orkestrel/test/server'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import {
	buildConfigJSON,
	buildFixtureCheckpoint,
	buildFixtureTokens,
	buildFixtureTypes,
	buildHandGGUF,
	buildLlamaSources,
	buildSafetensors,
	buildSafetensorsHeader,
	buildTokenizerJSON,
	buildTokenizerMetadata,
	createRangeFetch,
	createRecordingSource,
	encodeBF16,
	encodeFloat32,
	encodeFloat64,
	encodeHandString,
	encodeSigned,
	encodeUnsigned,
	FIXTURE_MERGED,
	GGUF_REFUSALS,
	HAND_FILE,
} from './setup.js'
import {
	digestFile,
	findMissingModelFiles,
	MODEL_DIGEST,
	MODEL_FILES,
	MODEL_ROOT,
	requireModel,
	WORKSPACE_ROOT,
} from './setupServer.js'

describe('setup byte encoders', () => {
	it('encodes integers little-endian by arithmetic', () => {
		expect(encodeUnsigned(0x0102, 4)).toStrictEqual([2, 1, 0, 0])
		expect(encodeUnsigned(2n ** 40n, 8)).toStrictEqual([0, 0, 0, 0, 0, 1, 0, 0])
		expect(encodeSigned(-1, 2)).toStrictEqual([0xff, 0xff])
		expect(encodeSigned(-300, 2)).toStrictEqual([0xd4, 0xfe])
	})

	it('encodes floats and BF16 as their IEEE bits', () => {
		expect(encodeFloat32(1)).toStrictEqual([0, 0, 0x80, 0x3f])
		expect(encodeFloat64(1)).toStrictEqual([0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
		expect(Array.from(encodeBF16([1, -2]))).toStrictEqual([0x80, 0x3f, 0x00, 0xc0])
	})

	it('encodes a GGUF string with its byte length', () => {
		expect(encodeHandString('é')).toStrictEqual([2, 0, 0, 0, 0, 0, 0, 0, 0xc3, 0xa9])
	})
})

describe('setup GGUF fixtures', () => {
	it('opens a hand-written file with the magic, version 3, and its counts, padded to 32', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		expect(Array.from(bytes.subarray(0, 8))).toStrictEqual([0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0])
		expect(Array.from(bytes.subarray(8, 24))).toStrictEqual([
			...encodeUnsigned(2, 8),
			...encodeUnsigned(16, 8),
		])
		expect(buildHandGGUF({}).length).toBe(32)
	})

	it('lists distinct refusal cases', () => {
		expect(new Set(GGUF_REFUSALS.map(([defect]) => defect)).size).toBe(GGUF_REFUSALS.length)
	})
})

describe('setup range fixture', () => {
	const bytes = Uint8Array.of(0, 1, 2, 3, 4)

	it('answers a satisfiable range with 206 and its Content-Range, and records the request', async () => {
		const fixture = createRangeFetch(bytes)
		const response = await fixture.fetch('https://models.test/a', {
			headers: { range: 'bytes=1-2' },
		})
		expect(response.status).toBe(206)
		expect(response.headers.get('content-range')).toBe('bytes 1-2/5')
		expect(Array.from(new Uint8Array(await response.arrayBuffer()))).toStrictEqual([1, 2])
		expect(fixture.recorder.calls[0]?.[0]).toBe('bytes=1-2')
	})

	it('clamps a range past the end, refuses an unsatisfiable one with 416, and answers 200 without ranges', async () => {
		const fixture = createRangeFetch(bytes)
		expect(
			(await fixture.fetch('a', { headers: { range: 'bytes=3-9' } })).headers.get('content-range'),
		).toBe('bytes 3-4/5')
		expect((await fixture.fetch('a', { headers: { range: 'bytes=5-9' } })).status).toBe(416)
		expect((await fixture.fetch('a')).status).toBe(200)
		expect(
			(
				await createRangeFetch(bytes, { ranges: false }).fetch('a', {
					headers: { range: 'bytes=0-0' },
				})
			).status,
		).toBe(200)
	})

	it('applies its faults: hidden header, truncation, skew, status, and a held request', async () => {
		const range = { headers: { range: 'bytes=0-3' } }
		expect(
			(await createRangeFetch(bytes, { expose: false }).fetch('a', range)).headers.has(
				'content-range',
			),
		).toBe(false)
		expect(
			(await (await createRangeFetch(bytes, { truncate: 1 }).fetch('a', range)).arrayBuffer())
				.byteLength,
		).toBe(3)
		expect(
			(await createRangeFetch(bytes, { skew: 1 }).fetch('a', range)).headers.get('content-range'),
		).toBe('bytes 1-4/5')
		expect((await createRangeFetch(bytes, { status: 404 }).fetch('a', range)).status).toBe(404)
		const controller = new AbortController()
		const held = createRangeFetch(bytes, { hold: true }).fetch('a', {
			...range,
			signal: controller.signal,
		})
		controller.abort(new Error('stop'))
		await expect(held).rejects.toThrow('stop')
	})

	it('records every read of a recording source', async () => {
		const { source, recorder } = createRecordingSource(bytes)
		expect(Array.from(await source.read(1, 2))).toStrictEqual([1, 2])
		expect(source.size).toBe(5)
		expect(recorder.calls).toStrictEqual([[1, 2]])
	})
})

describe('setup model fixtures', () => {
	it('builds the synthetic vocabulary: a control token, 256 byte characters, then the merged tokens', () => {
		const tokens = buildFixtureTokens()
		expect(tokens).toHaveLength(1 + 256 + FIXTURE_MERGED.length)
		expect(tokens.slice(257)).toStrictEqual(FIXTURE_MERGED)
		expect(buildFixtureTypes().filter((type) => type === 3)).toHaveLength(1)
		expect(
			buildTokenizerMetadata([['tokenizer.ggml.merges', undefined]]).has('tokenizer.ggml.merges'),
		).toBe(false)
		expect(buildTokenizerJSON()).toContain('"individual_digits":true')
		expect(buildConfigJSON({ hidden_size: 16 })).toContain('"hidden_size":16')
	})

	it('builds a safetensors file whose header length prefix matches its JSON', () => {
		const bytes = buildSafetensors([
			{ name: 'a', dtype: 'F32', shape: [1], bytes: Uint8Array.of(1, 2, 3, 4) },
		])
		const length = Number(new DataView(bytes.buffer).getBigUint64(0, true))
		expect(new TextDecoder().decode(bytes.subarray(8, 8 + length))).toContain(
			'"data_offsets":[0,4]',
		)
		expect(Array.from(bytes.subarray(8 + length))).toStrictEqual([1, 2, 3, 4])
		expect(buildSafetensorsHeader('{}').length).toBe(10)
		expect(buildFixtureCheckpoint(false).length).toBeGreaterThan(
			buildFixtureCheckpoint(true).length,
		)
	})

	it('maps every GGUF Llama tensor name to its Hugging Face name', () => {
		const sources = buildLlamaSources(2)
		expect(sources.size).toBe(3 + 2 * 9)
		expect(sources.get('blk.1.attn_q.weight')).toBe('model.layers.1.self_attn.q_proj.weight')
	})
})

describe('setup server helpers', () => {
	const scratch = createScratch()

	afterAll(() => {
		scratch.destroy()
	})

	it('digests a file as lowercase SHA-256 hexadecimal', async () => {
		const path = join(scratch.path, 'abc.txt')
		writeFileSync(path, 'abc')
		expect(await digestFile(path)).toBe(
			'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
		)
	})

	it('names the missing model files and refuses a directory that lacks them', async () => {
		expect(findMissingModelFiles(scratch.path)).toStrictEqual(MODEL_FILES)
		await expect(requireModel(scratch.path)).rejects.toThrow('93efa2f')
	})

	it('refuses model files whose weights digest differs', async () => {
		for (const name of MODEL_FILES) writeFileSync(join(scratch.path, name), 'x')
		expect(findMissingModelFiles(scratch.path)).toStrictEqual([])
		await expect(requireModel(scratch.path)).rejects.toThrow(MODEL_DIGEST)
	})

	it('anchors the model directory under the workspace', () => {
		expect(MODEL_ROOT.startsWith(WORKSPACE_ROOT)).toBe(true)
		expect(MODEL_ROOT.endsWith(join('tmp', 'ref', 'smollm2-135m'))).toBe(true)
	})
})
