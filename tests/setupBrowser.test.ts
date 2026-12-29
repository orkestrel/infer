import type { PassCase } from './setup.js'
import type { PassDevice } from './setupBrowser.js'
import { requireValue } from '@orkestrel/test'
import { createWGSLProgram, createWGSLSession, WGSL_MAP, WGSL_USAGE } from '@orkestrel/wgsl'
import { createPassBuffer, readArchitecture, readGGUFHeader } from '@src/core'
import { beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import { commands } from 'vitest/browser'
import {
	buildPassKernelCase,
	buildTinyBase,
	buildTinyHybridBase,
	buildTinyWeights,
	computeReferenceFeature,
	computeReferenceLogits,
	computeRelativeError,
	PASS_BLOCK_TOKENS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from './setup.js'
import {
	BROWSER_ROUTING_MATRIX_CACHES,
	BROWSER_ROUTING_MATRIX_DEVICES,
	BROWSER_ROUTING_MATRIX_SPOKEN,
	buildEmbedForwardCase,
	buildPredictForwardCase,
	collectBrowserRoutingMatrixCases,
	computeNormedSpread,
	computeResidualGap,
	createAbortingSource,
	executePassCaseSteps,
	FORWARD_CASES,
	FORWARD_PREDICT_CASES,
	measureCallMs,
	openPassDevice,
	readBrowserRoutingMatrix,
	readCaseStatement,
	readPageAdapter,
	readPageAgreement,
	readPageGeneration,
	readPageKernels,
	readServedBytes,
	readServedCount,
	recordDevice,
	runBrowserRoutingMatrixCell,
	runPassCase,
	selectCaseProgram,
} from './setupBrowser.js'

// The harness's page arms on tiny inputs in this unisolated page, so none starts Web Workers; the
// page host's own proof, on an isolated page with 15 workers, is `tests/setupOllama.test.ts`.
describe('readPageAdapter', () => {
	it('reads the page’s hardware adapter by vendor and architecture', async () => {
		const adapter = requireValue(await readPageAdapter(), 'the page’s adapter')
		expect(adapter.fallback).toBe(false)
		expect(adapter.vendor.length).toBeGreaterThan(0)
	})
})

describe('readServedBytes', () => {
	it('reads a served base whole, the second read of its key reading no byte of the file from the server', async () => {
		const served = await commands.serve()
		const first = await readServedBytes(served.url, `setup ${served.url}`)
		const counted = await readServedCount(served.origin, 'bytes')
		const requested = await readServedCount(served.origin)
		expect(await readServedBytes(served.url, `setup ${served.url}`)).toStrictEqual(first)
		expect(counted).toBeGreaterThan(0)
		expect(await readServedCount(served.origin, 'bytes')).toBe(counted)
		expect(await readServedCount(served.origin)).toBe(requested + 1)
		expect(readGGUFHeader(first).tensors.length).toBeGreaterThan(0)
	})
})

describe('readPageAgreement', () => {
	it('forces one scenario on the graphics half, one pick per position, and lists one with no ids as a harness fault', async () => {
		const served = await commands.serve()
		const reply = await readPageAgreement({
			url: served.url,
			limit: 32,
			requests: [
				{ id: 'one', tokens: [1, 2, 3], ids: [4, 5] },
				{ id: 'none', tokens: [1] },
			],
		})
		expect(reply.rows.harness).toStrictEqual(['none'])
		expect(reply.rows.readings.map(([id, reading]) => [id, reading.picks.length])).toStrictEqual([
			['one', 3],
		])
		expect(reply.adapter?.fallback).toBe(false)
	})
})

describe('readPageGeneration', () => {
	it('generates on the graphics half from a served base and times it', async () => {
		const served = await commands.serve()
		const reply = await readPageGeneration({
			url: served.url,
			limit: 32,
			prompt: [1, 2, 3],
			tokens: 4,
			workers: 1,
			graphics: true,
			strict: false,
		})
		expect(reply.tokens.length).toBeGreaterThan(0)
		expect(reply.load).toBeGreaterThan(0)
		expect(reply.adapter?.fallback).toBe(false)
	})
})

describe('readPageKernels', () => {
	it('times every format at each count on the CPU and the graphics device', async () => {
		const reply = await readPageKernels({ counts: [1], repeats: 1 })
		expect(reply.rows.map((row) => `${row.side} ${row.format}`)).toStrictEqual([
			'cpu Q8_0',
			'cpu F32',
			'cpu Q5_0',
			'cpu F32',
			'cpu Q4_K',
			'cpu F32',
			'cpu Q6_K',
			'cpu F32',
			'graphics F32',
			'graphics BF16',
			'graphics Q8_0',
			'graphics Q5_0',
			'graphics Q4_K',
			'graphics Q6_K',
		])
		expect(
			reply.rows.every((row) => row.times.length === 1 && row.times.every(Number.isFinite)),
		).toBe(true)
	})
})

describe('openPassDevice', () => {
	it("opens the page's default adapter's device with the adapter's own buffer and binding limits", async () => {
		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		expect([opened.limits.buffer, opened.limits.binding]).toStrictEqual([
			adapter.limits.maxBufferSize,
			adapter.limits.maxStorageBufferBindingSize,
		])
		expect([opened.vendor, opened.architecture]).toStrictEqual([
			adapter.info.vendor,
			adapter.info.architecture,
		])
	})
})

describe('recordDevice', () => {
	it('records each submission, scope push and pop, and buffer while each call reaches the device', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const record = recordDevice(device)
		device.pushErrorScope('validation')
		const buffer = device.createBuffer({
			size: 16,
			usage: WGSL_USAGE.read | WGSL_USAGE.destination,
		})
		device.queue.writeBuffer(buffer, 0, Uint32Array.of(7, 8, 9, 10))
		device.queue.submit([device.createCommandEncoder().finish()])
		expect(await device.popErrorScope()).toBeNull()
		await buffer.mapAsync(WGSL_MAP.read)
		expect(Array.from(new Uint32Array(buffer.getMappedRange()))).toStrictEqual([7, 8, 9, 10])
		expect([
			record.submits.count,
			record.writes.count,
			record.pushes.count,
			record.pops.count,
		]).toStrictEqual([1, 1, 1, 1])
		expect(record.pushes.calls).toStrictEqual([['validation']])
		expect(record.buffers.calls[0]?.[0]).toBe(buffer)
	})

	it('records each bind group and each compute pipeline, synchronous or not, while each call reaches the device', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const record = recordDevice(device)
		const module = device.createShaderModule({
			code: '@group(0) @binding(0) var<storage, read_write> cells: array<u32>;\n@compute @workgroup_size(1)\nfn main() {\n\tcells[0] = 1u;\n}\n',
		})
		const descriptor: GPUComputePipelineDescriptor = {
			layout: 'auto',
			compute: { module, entryPoint: 'main' },
		}
		const pipeline = device.createComputePipeline(descriptor)
		const pending = await device.createComputePipelineAsync(descriptor)
		const buffer = device.createBuffer({ size: 16, usage: WGSL_USAGE.storage })
		const group = device.createBindGroup({
			layout: pipeline.getBindGroupLayout(0),
			entries: [{ binding: 0, resource: { buffer } }],
		})
		expect(record.pipelines.count).toBe(2)
		expect(record.pipelines.calls.map(([called]) => called === descriptor)).toStrictEqual([
			true,
			true,
		])
		expect(pending).toBeInstanceOf(GPUComputePipeline)
		expect(record.groups.calls[0]?.[0]).toBe(group)
		expect(record.groups.count).toBe(1)
	})

	it("returns a scope's error through its recorded pop", async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const record = recordDevice(device)
		device.pushErrorScope('validation')
		// A buffer that maps and binds as a uniform is invalid.
		device.createBuffer({ size: 16, usage: WGSL_USAGE.read | WGSL_USAGE.uniform })
		expect(await device.popErrorScope()).toBeInstanceOf(GPUValidationError)
		expect(record.pops.count).toBe(1)
	})
})

describe('runPassCase', () => {
	const held: { opened?: PassDevice } = {}
	beforeAll(async () => {
		held.opened = await openPassDevice()
	})

	it("reads back a case's output elements after its buffers and each step's writes", async () => {
		const { device } = requireValue(held.opened, 'the pass device')
		// No pass runs: the step writes 9 over the second of four elements, and the last three are read.
		const written: PassCase = {
			name: 'written state',
			buffers: [new Uint8Array(Float32Array.of(1, 2, 3, 4).buffer)],
			steps: [{ writes: [[0, 4, new Uint8Array(Float32Array.of(9).buffer)]], passes: [] }],
			output: [1, 3],
			reference: Float64Array.of(9, 3, 4),
			bounds: Float64Array.of(0, 0, 0),
			width: 3,
		}
		expect(Array.from(await runPassCase(device, written))).toStrictEqual([9, 3, 4])
	})

	it("rejects with the case's name when the device reports a validation error", async () => {
		const { device } = requireValue(held.opened, 'the pass device')
		// The write runs 4 bytes past the 16-byte state buffer.
		const overrun: PassCase = {
			name: 'overrun state',
			buffers: [new Uint8Array(16)],
			steps: [{ writes: [[0, 12, new Uint8Array(8)]], passes: [] }],
			output: [0, 4],
			reference: new Float64Array(4),
			bounds: new Float64Array(4),
			width: 4,
		}
		await expect(runPassCase(device, overrun)).rejects.toThrow('overrun state: ')
	})

	it('compiles each program as the rewrite leaves it', async () => {
		const { device, limits } = requireValue(held.opened, 'the pass device')
		const kase = buildPassKernelCase('normalize rows', limits)
		await expect(
			runPassCase(device, kase, (program) =>
				createWGSLProgram({
					name: program.name,
					entry: { ...program.entry, source: `${program.entry.source}\nnot a declaration` },
					slots: program.slots,
					uniform: program.uniform,
					uses: program.fragments,
				}),
			),
		).rejects.toMatchObject({ code: 'DEVICE' })
	})
})

describe('FORWARD_CASES', () => {
	it('names a tiny base of each family, each with a stopped depth under its layers', () => {
		expect(
			FORWARD_CASES.map(([, base, limit, depth]) => {
				const { family, layers } = readArchitecture(readGGUFHeader(base()).metadata)
				return [family, depth < layers, PASS_BLOCK_TOKENS.length <= limit]
			}),
		).toStrictEqual([
			['llama', true, true],
			['qwen35', true, true],
		])
	})
})

describe('FORWARD_PREDICT_CASES', () => {
	it('lists a cold and a warm predict of each base, each splitting the tokens after 5 rows', () => {
		expect(
			FORWARD_PREDICT_CASES.map(([name, , , split, past]) => [name, split, past]),
		).toStrictEqual([
			['the tiny Llama base, cold', 5, 0],
			['the tiny Llama base, after 5 warm rows', 5, 5],
			['the tiny hybrid base, cold', 5, 0],
			['the tiny hybrid base, after 5 warm rows', 5, 5],
		])
		expect(PASS_BLOCK_TOKENS.length).toBeGreaterThan(5)
	})
})

describe('buildEmbedForwardCase', () => {
	it('builds the feature at the depth it names, under finite positive bounds', async () => {
		const weights = buildTinyWeights()
		const { kase } = await buildEmbedForwardCase(
			'two blocks',
			buildTinyBase(),
			12,
			PASS_BLOCK_TOKENS,
			2,
		)
		const [near, far] = [2, 3].map((depth) =>
			computeRelativeError(
				computeReferenceFeature(weights, TINY_ARCHITECTURE, PASS_BLOCK_TOKENS, depth),
				Float32Array.from(kase.reference),
			),
		)
		expect(near).toBeLessThan(1e-5)
		expect(far).toBeGreaterThan(1e-3)
		expect(kase.output).toStrictEqual([0, TINY_ARCHITECTURE.dimension])
		expect(kase.bounds).toHaveLength(TINY_ARCHITECTURE.dimension)
		expect(kase.bounds.every((bound) => bound > 0 && Number.isFinite(bound))).toBe(true)
	})
})

describe('buildPredictForwardCase', () => {
	it("builds every token's logits from the cache row it names, under finite positive bounds", async () => {
		const weights = buildTinyWeights()
		const expected = computeReferenceLogits(weights, TINY_ARCHITECTURE, PASS_BLOCK_TOKENS)
		for (const past of [0, 5]) {
			const { kase } = await buildPredictForwardCase(
				`past ${past}`,
				buildTinyBase(),
				12,
				PASS_BLOCK_TOKENS,
				5,
				past,
			)
			expect(computeRelativeError(expected, Float32Array.from(kase.reference))).toBeLessThan(1e-5)
			expect(kase.output).toStrictEqual([0, TINY_ARCHITECTURE.vocabulary])
			expect(kase.bounds.every((bound) => bound > 0 && Number.isFinite(bound))).toBe(true)
		}
	})

	it('refuses a base whose embedding is not F32', async () => {
		await expect(
			buildPredictForwardCase(
				'quantized',
				buildTinyHybridBase(),
				TINY_HYBRID_LIMIT,
				PASS_BLOCK_TOKENS,
				5,
				5,
			),
		).rejects.toThrow('quantized: the embedding is Q8_0, not F32')
	})
})

describe('readBrowserRoutingMatrix', () => {
	it('parses the browserRouting matrix fixture from its raw import and collects live IndexedDB cases', async () => {
		const matrix = readBrowserRoutingMatrix()
		expect(matrix.scope).toBe('browserRouting')
		expect(BROWSER_ROUTING_MATRIX_SPOKEN.length).toBeGreaterThan(0)
		const cases = await collectBrowserRoutingMatrixCases()
		expect(cases).toHaveLength(
			BROWSER_ROUTING_MATRIX_DEVICES.length * BROWSER_ROUTING_MATRIX_CACHES.length,
		)
	})
})

describe('computeNormedSpread', () => {
	it('normalizes each row by its own scale and gains', () => {
		const [normed] = computeNormedSpread(
			Float32Array.of(3, 4, 0, 2),
			Float32Array.of(1, 2),
			2,
			0,
			0,
		)
		const expected = [3 / Math.sqrt(12.5), 8 / Math.sqrt(12.5), 0, 4 * Math.sqrt(0.5)]
		expect(normed.length).toBe(4)
		expect(
			Math.max(...Array.from(normed, (value, index) => Math.abs(value - (expected[index] ?? 0)))),
		).toBeLessThan(1e-12)
	})

	it("holds every corner of an input gap's box within each element's spread", () => {
		const rows = Float32Array.of(0.5, -1.25, 2, 0.75, -0.25, 1.5)
		const gains = Float32Array.of(0.9, 1.1, -1.3)
		const error = 1e-3
		const [normed, spread] = computeNormedSpread(rows, gains, 3, 1e-6, error)
		const corners = Array.from({ length: 8 }, (_, mask) =>
			Array.from(Array(3).keys(), (lane) => (((mask >> lane) & 1) === 1 ? error : -error)),
		)
		const gaps = [0, 1].flatMap((row) =>
			corners.flatMap((corner) => {
				const moved = corner.map((shift, lane) => (rows[row * 3 + lane] ?? 0) + shift)
				const scale = 1 / Math.sqrt(moved.reduce((sum, value) => sum + value * value, 0) / 3 + 1e-6)
				return moved.map(
					(value, lane) =>
						Math.abs((gains[lane] ?? 0) * value * scale - (normed[row * 3 + lane] ?? 0)) /
						(spread[row * 3 + lane] ?? 0),
				)
			}),
		)
		expect(gaps.length).toBe(48)
		expect(Math.max(...gaps)).toBeLessThanOrEqual(1)
		expect(Math.max(...gaps)).toBeGreaterThan(0.25)
	})
})

describe('computeResidualGap', () => {
	it("takes the block bound's share of the rows' root mean square, plus the flush", () => {
		expect(computeResidualGap(Float32Array.of(3, 4))).toBe(2 ** -14 * Math.sqrt(12.5) + 2 ** -126)
		expect(computeResidualGap(new Float32Array(4))).toBe(2 ** -126)
	})
})

describe('selectCaseProgram, readCaseStatement, and executePassCaseSteps', () => {
	it('selects, prepares, memoizes, and executes pass case steps on a live WebGPU session', async () => {
		const { device, limits } = await openPassDevice()
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		const buffer = createPassBuffer(device, 16)
		onTestFinished(async () => {
			await session.destroy()
			buffer.destroy()
			device.destroy()
		})
		const kase = buildPassKernelCase('normalize rows', limits)
		const dispatch = requireValue(kase.steps[0]?.passes[0], 'normalize dispatch')
		const selected = selectCaseProgram(dispatch)
		expect(selected.name).toBe('normalize.main')
		const memo = new Map<string, ReturnType<typeof session.prepare>>()
		const first = readCaseStatement(session, memo, dispatch, undefined)
		const second = readCaseStatement(session, memo, dispatch, undefined)
		expect(first).toBe(second)
		await first
		const writtenCase: PassCase = {
			name: 'step helper write',
			buffers: [new Uint8Array(Float32Array.of(1, 2, 3, 4).buffer)],
			steps: [{ writes: [[0, 4, new Uint8Array(Float32Array.of(9).buffer)]], passes: [] }],
			output: [1, 3],
			reference: Float64Array.of(9, 3, 4),
			bounds: Float64Array.of(0, 0, 0),
			width: 3,
		}
		device.queue.writeBuffer(buffer, 0, requireValue(writtenCase.buffers[0]))
		const out = await executePassCaseSteps(device, session, [buffer], writtenCase, undefined)
		expect(Array.from(new Float32Array(out))).toStrictEqual([9, 3, 4])
	})
})

describe('createAbortingSource and runBrowserRoutingMatrixCell', () => {
	it('aborts past the byte cutoff and records one browser routing matrix cell', async () => {
		const stop = new AbortController()
		const source = createAbortingSource(new Uint8Array([1, 2, 3, 4, 5, 6]), 4, stop)
		expect(Array.from(await source.read(0, 2, stop.signal))).toStrictEqual([1, 2])
		expect(stop.signal.aborted).toBe(false)
		await expect(source.read(4, 2, stop.signal)).rejects.toMatchObject({ code: 'ABORT' })
		expect(stop.signal.aborted).toBe(true)
		const cell = await runBrowserRoutingMatrixCell('clear', 'cold', new Uint8Array(128))
		expect(cell.subject).toStrictEqual({ device: 'clear', cache: 'cold' })
		expect(cell.observed['refusal']).toBe('clear')
	})
})

describe('measureCallMs', () => {
	it('batches calls when a single call falls below a quantized clock step', () => {
		const state = { calls: 0 }
		const elapsed = measureCallMs(
			() => {
				state.calls += 1
			},
			() => Math.floor(state.calls / 4) * 0.005,
		)
		expect(state.calls).toBeGreaterThanOrEqual(4)
		expect(elapsed).toBeGreaterThan(0)
		expect(Number.isFinite(elapsed)).toBe(true)
	})
})
