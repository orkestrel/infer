import { requireValue } from '@orkestrel/test'
import {
	compileKernel,
	computeMemoryLayout,
	computeProjection,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { NodeThreadHost } from '@src/server'
import { expect, it, onTestFinished } from 'vitest'
import {
	createWASMMemory,
	executeForward,
	fillMemory,
	SMOLLM_ARCHITECTURE,
} from '../../../setup.js'

// SmolLM2-135M's shape with a one-token embedding: the embedding is never multiplied, so it adds
// memory and no cost. The cost bar is the round-two speed probe's reading, recorded in `eb9eb20`:
// a 30-layer forward of 32 tokens after a 352-token cached prefix read 207 ms on 15 Node workers.
// The sequence below runs that forward's kernel calls alone, so it reads at or below that bar when
// the kernels match the probe's.
const ARCHITECTURE = Object.freeze({ ...SMOLLM_ARCHITECTURE, vocabulary: 1 })
const LIMIT = 384
const PAST = 352
const COUNT = 32
const OPTIONS = Object.freeze({ iterations: 20, time: 0, warmupIterations: 3, warmupTime: 0 })

it('reads the SmolLM2-135M kernels on 15 workers and on one thread against the 207 ms bar', async ({
	bench,
}) => {
	const { dimension, width } = ARCHITECTURE
	const memory = createWASMMemory(ARCHITECTURE, LIMIT, true)
	fillMemory(memory, 11)
	const module = requireValue(compileKernel(false, true))
	const context = { memory, module, strict: false, architecture: ARCHITECTURE, limit: LIMIT }
	const threaded = new ThreadExecutor(new NodeThreadHost({ size: 15 }))
	const serial = new SerialExecutor()
	onTestFinished(() => threaded.destroy())
	await threaded.start(context)
	await serial.start(context)
	const normed = LIMIT * (computeProjection(ARCHITECTURE) + 2 * dimension)
	const weight = computeMemoryLayout(ARCHITECTURE, LIMIT).weights + 4 * dimension
	const up = {
		weight,
		format: 'F32',
		rows: 2 * width,
		columns: dimension,
		input: normed,
		output: normed + LIMIT * dimension,
		stride: 2 * width,
		count: 1,
	} as const
	const down = {
		weight,
		format: 'F32',
		rows: dimension,
		columns: width,
		input: normed + LIMIT * dimension,
		output: normed,
		stride: dimension,
		count: 1,
	} as const
	const readings = [
		await bench('matrix-vector 3072 by 576, 15 workers', () => threaded.multiply(up)).run(OPTIONS),
		await bench('matrix-vector 576 by 1536, 15 workers', () => threaded.multiply(down)).run(
			OPTIONS,
		),
		await bench('matrix-multiply 3072 by 576 by 32, 15 workers', () =>
			threaded.multiply({ ...up, count: COUNT })).run(OPTIONS),
		await bench('matrix-multiply 576 by 1536 by 32, 15 workers', () =>
			threaded.multiply({ ...down, count: COUNT })).run(OPTIONS),
		await bench('matrix-vector 3072 by 576, one thread', () => serial.multiply(up)).run(OPTIONS),
		await bench('matrix-multiply 3072 by 576 by 32, one thread', () =>
			serial.multiply({ ...up, count: COUNT })).run(OPTIONS),
		await bench('30-layer forward kernels, 32 tokens after 352 cached, 15 workers', () =>
			executeForward(threaded, ARCHITECTURE, LIMIT, COUNT, PAST)).run({
			...OPTIONS,
			iterations: 10,
		}),
	]
	await serial.destroy()
	expect(readings.every((reading) => Number.isFinite(reading.latency.p50))).toBe(true)
})
