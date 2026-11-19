import { describe, expect, it } from 'vitest'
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
	encodeHandFloat32,
	encodeHandFloat64,
	encodeHandString,
	encodeHandSigned,
	encodeHandUnsigned,
	FIXTURE_MERGED,
	GGUF_REFUSALS,
	HAND_FILE,
	computeRelativeError,
	createContext,
	createInertHost,
	createMemory,
	executeForward,
	fillMemory,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	SMOLLM_ARCHITECTURE,
	TEST_ARCHITECTURE,
} from './setup.js'
import type { AttendCommand, MultiplyCommand } from '@src/core'
import { createRecorder } from '@orkestrel/test'
import { computeActivationOffset, computeProjection, SerialExecutor } from '@src/core'

describe('setup byte encoders', () => {
	it('encodes integers little-endian by arithmetic', () => {
		expect(encodeHandUnsigned(0x0102, 4)).toStrictEqual([2, 1, 0, 0])
		expect(encodeHandUnsigned(2n ** 40n, 8)).toStrictEqual([0, 0, 0, 0, 0, 1, 0, 0])
		expect(encodeHandSigned(-1, 2)).toStrictEqual([0xff, 0xff])
		expect(encodeHandSigned(-300, 2)).toStrictEqual([0xd4, 0xfe])
	})

	it('encodes floats and BF16 as their IEEE bits', () => {
		expect(encodeHandFloat32(1)).toStrictEqual([0, 0, 0x80, 0x3f])
		expect(encodeHandFloat64(1)).toStrictEqual([0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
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
			...encodeHandUnsigned(2, 8),
			...encodeHandUnsigned(16, 8),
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

describe('kernel fixtures', () => {
	it('sizes a memory for the weights, the cache, and every activation row', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const rows = computeProjection(TEST_ARCHITECTURE) + 3 * 64 + 3 * 160
		const needed = (computeActivationOffset(TEST_ARCHITECTURE, 8) + 8 * rows) * 4
		expect(memory.buffer.byteLength).toBeGreaterThanOrEqual(needed)
		expect(memory.buffer.byteLength - needed).toBeLessThan(65536)
		expect(createMemory(TEST_ARCHITECTURE, 8, true).buffer).toBeInstanceOf(SharedArrayBuffer)
	})

	it('fills the same values for the same seed and other values for another', () => {
		const first = createMemory(TEST_ARCHITECTURE, 8, false)
		const second = createMemory(TEST_ARCHITECTURE, 8, false)
		const third = createMemory(TEST_ARCHITECTURE, 8, false)
		fillMemory(first, 3)
		fillMemory(second, 3)
		fillMemory(third, 4)
		const length = first.buffer.byteLength / 4
		expect(matchesBits(readRegion(first, 0, length), readRegion(second, 0, length))).toBe(true)
		expect(matchesBits(readRegion(first, 0, length), readRegion(third, 0, length))).toBe(false)
		const values = readRegion(first, 0, length)
		expect(values.every((value) => value >= -0.5 && value < 0.5)).toBe(true)
	})

	it('creates a context with a module unless told not to', () => {
		expect(createContext().module).toBeInstanceOf(WebAssembly.Module)
		expect(createContext({ compiled: false }).module).toBeUndefined()
		expect(createContext({ limit: 4, strict: false })).toMatchObject({ limit: 4, strict: false })
	})

	it('copies a region rather than viewing it', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const copy = readRegion(memory, 2, 3)
		new Float32Array(memory.buffer).set([1, 2, 3], 2)
		expect(copy).toStrictEqual(new Float32Array([0, 0, 0]))
		expect(readRegion(memory, 2, 3)).toStrictEqual(new Float32Array([1, 2, 3]))
	})

	it('measures relative L2 distance', () => {
		const expected = new Float32Array([3, 4])
		expect(computeRelativeError(expected, new Float32Array([3, 4]))).toBe(0)
		expect(computeRelativeError(expected, new Float32Array([0, 0]))).toBe(1)
		expect(computeRelativeError(expected, new Float32Array([3, 4.5]))).toBeCloseTo(0.1, 10)
		expect(computeRelativeError(expected, new Float32Array([3]))).toBeNaN()
	})

	it('compares bits, telling apart the zeros and matching a NaN', () => {
		expect(matchesBits(new Float32Array([1, 2]), new Float32Array([1, 2]))).toBe(true)
		expect(matchesBits(new Float32Array([0]), new Float32Array([-0]))).toBe(false)
		expect(matchesBits(new Float32Array([Number.NaN]), new Float32Array([Number.NaN]))).toBe(true)
		expect(matchesBits(new Float32Array([1]), new Float32Array([1, 2]))).toBe(false)
	})

	it('records the calls of an inert host', async () => {
		const fixture = createInertHost(2)
		const context = { ...createContext({ shared: true }), control: new SharedArrayBuffer(8) }
		await fixture.host.start(context)
		fixture.host.wait(new Int32Array(2), 0, 0, 10)
		await fixture.host.destroy()
		expect(fixture.host.size).toBe(2)
		expect(fixture.starts.calls).toStrictEqual([[context]])
		expect(fixture.destroys.count).toBe(1)
	})

	it('executes four multiplies and one attention pass per layer, all within the memory', async () => {
		const multiplies = createRecorder<readonly [MultiplyCommand]>()
		const passes = createRecorder<readonly [AttendCommand]>()
		executeForward(
			{
				shared: false,
				start: async () => undefined,
				multiply: multiplies.handler,
				attend: passes.handler,
				destroy: async () => undefined,
			},
			TEST_ARCHITECTURE,
			48,
			3,
			5,
		)
		expect(multiplies.count).toBe(8)
		expect(passes.calls).toStrictEqual([
			[{ layer: 0, count: 3, past: 5 }],
			[{ layer: 1, count: 3, past: 5 }],
		])
		const executor = new SerialExecutor()
		await executor.start(createContext())
		expect(() => executeForward(executor, TEST_ARCHITECTURE, 48, 48, 0)).not.toThrow()
		await executor.destroy()
	})

	it('holds shapes the layout admits', () => {
		expect(SMOLLM_ARCHITECTURE.dimension / SMOLLM_ARCHITECTURE.queries).toBe(64)
		for (const shape of MULTIPLY_SHAPES) {
			expect(shape.columns % 4).toBe(0)
			expect(shape.count).toBeLessThanOrEqual(48)
		}
	})
})
