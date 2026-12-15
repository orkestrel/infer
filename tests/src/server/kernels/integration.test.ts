import { captureError, requireValue } from '@orkestrel/test'
import {
	createEncoder,
	createSerialExecutor,
	createThreadExecutor,
	isInferError,
	MemorySource,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	ADDRESS_FORMATS,
	ADDRESS_HALF,
	buildAddressReadings,
	buildDeltaReadings,
	buildPairReadings,
	buildTinyImage,
	buildTinyProjector,
	computeEncoderReference,
	computeRelativeError,
	TINY_PROJECTORS,
	createAddressMemories,
	createContext,
	DELTA_CASES,
	matchesBits,
	buildQ4_KQ6_KBase,
	buildQ4_KQ6_KReadings,
	flipTensorBit,
	Q4_K_Q6_K_CASES,
	Q4_K_Q6_K_MATRICES,
} from '../../../setup.js'

// Two executors over two memories in one Node process: `tests/src/browser/kernels/integration.test.ts`
// runs the same reading in Chromium. An encoder and a backbone each own a thread executor, a host of
// two workers, and a memory, and their calls interleave.
describe('Encoder', { timeout: 60_000 }, () => {
	it('encodes beside a backbone on its own executor and memory to the bits each gives alone, on Node workers', async () => {
		const [embedding, logits, distinct, error] = await buildPairReadings(createNodeThreadHost)
		expect([embedding, logits, distinct]).toStrictEqual([true, true, true])
		expect(error).toBeLessThan(9e-4)
	})

	it("encodes to the serial executor's compiled bits on one, two, and three Node workers, which split each patch's heads", async () => {
		const [, wide] = TINY_PROJECTORS
		const { projector, grids, limit } = requireValue(wide, 'the wide projector')
		const bytes = buildTinyProjector(projector)
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(projector, columns, rows)
		const embeddings = await Promise.all(
			[
				createSerialExecutor(),
				...[1, 2, 3].map((size) => createThreadExecutor(createNodeThreadHost({ size }))),
			].map(async (executor) => {
				const encoder = await createEncoder(new MemorySource(bytes), {
					executor,
					strict: true,
					limit,
				})
				return encoder.encode(image).finally(async () => encoder.destroy())
			}),
		)
		const [serial, ...threaded] = embeddings
		const expected = requireValue(serial, 'the serial embedding').values
		expect(threaded.map((embedding) => matchesBits(embedding.values, expected))).toStrictEqual([
			true,
			true,
			true,
		])
		expect(
			computeRelativeError(computeEncoderReference(bytes, image, true), expected),
		).toBeLessThan(9e-4)
	})
})

// A thread executor on each context shape, a vision encoder's and a decoder's, over real workers:
// `tests/src/browser/kernels/integration.test.ts` runs the same case in Chromium.
describe('ThreadExecutor', { timeout: 60_000 }, () => {
	it("refuses a decoder's commands on a vision context and a vision pass on a decoder context with ARGUMENT, and runs each context's own attention pass, on Node workers", async () => {
		const [narrow] = TINY_PROJECTORS
		const { projector, limit } = requireValue(narrow, 'the narrow projector')
		const vision = createThreadExecutor(createNodeThreadHost({ size: 2 }))
		const encoder = await createEncoder(new MemorySource(buildTinyProjector(projector)), {
			executor: vision,
			strict: true,
			limit,
		})
		onTestFinished(() => encoder.destroy())
		const decoder = createThreadExecutor(createNodeThreadHost({ size: 2 }))
		onTestFinished(() => decoder.destroy())
		await decoder.start(createContext({ shared: true }))
		const refusals = [
			captureError(() => vision.attend({ layer: 0, count: 1, past: 0 })),
			captureError(() => vision.gate({ input: 0, output: 0, width: 1, count: 1 })),
			captureError(() => vision.convolve({ layer: 0, weight: 0, count: 1 })),
			captureError(() => vision.recur({ layer: 0, count: 1 })),
			captureError(() => decoder.attend({ patches: 4 })),
		]
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
		expect(() => vision.attend({ patches: 4 })).not.toThrow()
		expect(() => decoder.attend({ layer: 1, count: 5, past: 7 })).not.toThrow()
	})
})

// The delta kernels on Node: `tests/src/browser/kernels/integration.test.ts` runs the same cases in
// Chromium. Each case's convolution, then its delta rule, runs through the module on the serial
// executor and through KERNEL_PROGRAM on two and on three workers, which split the channels and the
// value heads two ways, each over a memory filled from one seed, and is read against the TypeScript
// references over another across everything below the quantized region: bit for bit in strict mode,
// and within 1e-5 relative error with cross-worker bit determinism in fast mode.
describe('the delta kernels serially and on Node workers', { timeout: 60_000 }, () => {
	it.for(
		[true, false].flatMap((strict) =>
			DELTA_CASES.map((delta) => [delta.name, strict, delta] as const),
		),
	)(
		'matches the references and worker determinism serially and on two and three workers, at %s, strict %s',
		async ([, strict, delta]) => {
			expect(await buildDeltaReadings(createNodeThreadHost, delta, strict)).toStrictEqual([
				[0, true],
				[2, true],
				[3, true],
			])
		},
	)
})

// The 4-bit K formats on every matrix kind of a tiny `qwen35` file, on Node:
// `tests/src/browser/kernels/integration.test.ts` runs the same cases in Chromium. The control loads
// a copy of the file with one scale's sign flipped and reads it against the base.
describe('writeWeights', { timeout: 60_000 }, () => {
	it.for(Q4_K_Q6_K_CASES)(
		"places every matrix of a %s qwen35 file for the TypeScript reference's bits serially and on two and three Node workers",
		async ([format]) => {
			expect(
				await buildQ4_KQ6_KReadings(createNodeThreadHost, buildQ4_KQ6_KBase(format)),
			).toStrictEqual(Q4_K_Q6_K_MATRICES.map((name) => [name, [format], [true, true, true]]))
		},
	)

	it.for(Q4_K_Q6_K_CASES)(
		'carries a flipped ssm_alpha scale of a %s file into other bits of that matrix alone, on Node',
		async ([format, sign]) => {
			const base = buildQ4_KQ6_KBase(format)
			const readings = await buildQ4_KQ6_KReadings(
				createNodeThreadHost,
				base,
				flipTensorBit(base, 'blk.0.ssm_alpha.weight', sign),
			)
			expect(readings.filter(([, , matched]) => matched.includes(false))).toStrictEqual([
				['blk.0.ssm_alpha.weight', [format], [false, false, false]],
			])
		},
	)
})

// The kernels' addresses, on Node: `tests/src/browser/kernels/integration.test.ts` runs the same
// commands in Chromium. The `top` arm ends each weight matrix at the memory's last byte and attends
// the last layer's cache; the `straddle` arm puts byte 2^31 inside the weights and inside the cache;
// both gate rows past 2^31, where the activations sit. Each command's output is read
// against the TypeScript reference over the same memory, and against the same command's bits over
// the same values in a 16 MiB memory. Each command then runs again with its address moved: a
// multiply one row low, an attention one position late, a gate 16 elements late. A host that refuses
// the memory skips the proof, because the claim is about addresses that host cannot hold.
describe('the kernels past byte 2^31 of a 4 GiB shared memory', { timeout: 60_000 }, () => {
	const { low, high } = createAddressMemories()

	it.for(
		[true, false].flatMap((strict) => [
			[strict, 'serially', false] as const,
			[strict, 'on four Node workers', true] as const,
		]),
	)(
		"writes the reference's results and the low memory's bits, and other bits from a moved address, strict %s, %s",
		async ([strict, , threaded], { skip }) => {
			skip(
				!high.success,
				`the host refuses a 4 GiB shared memory: ${high.success ? '' : String(high.error)}`,
			)
			if (!high.success) throw high.error
			const readings = await buildAddressReadings(
				createNodeThreadHost,
				low,
				high.value,
				strict,
				threaded,
			)
			const bits = new Map(
				readings
					.filter((reading) => reading.arm === 'low')
					.map((reading) => [reading.command, reading.actual] as const),
			)
			expect(readings).toHaveLength(3 * (ADDRESS_FORMATS.length + 2))
			expect(
				readings
					.filter(({ arm, start }) => arm === 'top' && start > ADDRESS_HALF)
					.map(({ command }) => command),
			).toStrictEqual([...ADDRESS_FORMATS.map((format) => `multiply ${format}`), 'attend', 'gate'])
			expect(
				readings
					.filter(
						({ arm, start, end }) =>
							arm === 'straddle' && start < ADDRESS_HALF && end > ADDRESS_HALF,
					)
					.map(({ command }) => command),
			).toStrictEqual([...ADDRESS_FORMATS.map((format) => `multiply ${format}`), 'attend'])
			expect(
				readings
					.filter(
						({ exact, expected, actual }) =>
							!actual.every(Number.isFinite) ||
							!(exact
								? matchesBits(expected, actual)
								: computeRelativeError(expected, actual) < 1e-4),
					)
					.map(({ arm, command }) => `${arm} ${command}`),
			).toStrictEqual([])
			expect(
				readings
					.filter(({ command, actual }) => !matchesBits(requireValue(bits.get(command)), actual))
					.map(({ arm, command }) => `${arm} ${command}`),
			).toStrictEqual([])
			expect(
				readings
					.filter(({ expected, moved }) => !(computeRelativeError(expected, moved) > 1e-4))
					.map(({ arm, command }) => `${arm} ${command}`),
			).toStrictEqual([])
		},
	)
})
