import { captureError, requireValue } from '@orkestrel/test'
import { createWebThreadHost } from '@src/browser'
import {
	createEncoder,
	createSerialExecutor,
	createThreadExecutor,
	isInferError,
	MemorySource,
} from '@src/core'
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

// Two executors over two memories in this cross-origin isolated page: the reading
// `tests/src/server/kernels/integration.test.ts` states, on Web Workers.
describe('Encoder', { timeout: 60_000 }, () => {
	it('encodes beside a backbone on its own executor and memory to the bits each gives alone, on Web Workers', async () => {
		const [embedding, logits, distinct, error] = await buildPairReadings(createWebThreadHost)
		expect([embedding, logits, distinct]).toStrictEqual([true, true, true])
		expect(error).toBeLessThan(9e-4)
	})

	it("encodes to the serial executor's compiled bits on one, two, and three Web Workers, which split each patch's heads", async () => {
		const [, wide] = TINY_PROJECTORS
		const { projector, grids, limit } = requireValue(wide, 'the wide projector')
		const bytes = buildTinyProjector(projector)
		const [[columns = 1, rows = 1] = []] = grids
		const image = buildTinyImage(projector, columns, rows)
		const embeddings = await Promise.all(
			[
				createSerialExecutor(),
				...[1, 2, 3].map((size) => createThreadExecutor(createWebThreadHost({ size }))),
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

// A thread executor on each context shape in this cross-origin isolated page: the case
// `tests/src/server/kernels/integration.test.ts` states, on Web Workers.
describe('ThreadExecutor', { timeout: 60_000 }, () => {
	it("refuses a decoder's commands on a vision context and a vision pass on a decoder context with ARGUMENT, and runs each context's own attention pass, on Web Workers", async () => {
		const [narrow] = TINY_PROJECTORS
		const { projector, limit } = requireValue(narrow, 'the narrow projector')
		const vision = createThreadExecutor(createWebThreadHost({ size: 2 }))
		const encoder = await createEncoder(new MemorySource(buildTinyProjector(projector)), {
			executor: vision,
			strict: true,
			limit,
		})
		onTestFinished(() => encoder.destroy())
		const decoder = createThreadExecutor(createWebThreadHost({ size: 2 }))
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

// The delta kernels in this cross-origin isolated page: the cases
// `tests/src/server/kernels/integration.test.ts` states, on the page's serial executor and through
// KERNEL_PROGRAM on two and on three Web Workers (bit for bit in strict mode; within 1e-5 relative
// error with cross-worker bit determinism in fast mode).
describe('the delta kernels serially and on Web Workers, in Chromium', { timeout: 60_000 }, () => {
	it.for(
		[true, false].flatMap((strict) =>
			DELTA_CASES.map((delta) => [delta.name, strict, delta] as const),
		),
	)(
		'matches the references and worker determinism serially and on two and three workers, at %s, strict %s',
		async ([, strict, delta]) => {
			expect(await buildDeltaReadings(createWebThreadHost, delta, strict)).toStrictEqual([
				[0, true],
				[2, true],
				[3, true],
			])
		},
	)
})

// The 4-bit K formats on every matrix kind of a tiny `qwen35` file, in this cross-origin isolated
// page: the cases `tests/src/server/kernels/integration.test.ts` states, on the page's serial
// executor and through KERNEL_PROGRAM on two and on three Web Workers.
describe('writeWeights', { timeout: 60_000 }, () => {
	it.for(Q4_K_Q6_K_CASES)(
		"places every matrix of a %s qwen35 file for the TypeScript reference's bits serially and on two and three Web Workers",
		async ([format]) => {
			expect(
				await buildQ4_KQ6_KReadings(createWebThreadHost, buildQ4_KQ6_KBase(format)),
			).toStrictEqual(Q4_K_Q6_K_MATRICES.map((name) => [name, [format], [true, true, true]]))
		},
	)

	it.for(Q4_K_Q6_K_CASES)(
		'carries a flipped ssm_alpha scale of a %s file into other bits of that matrix alone, in Chromium',
		async ([format, sign]) => {
			const base = buildQ4_KQ6_KBase(format)
			const readings = await buildQ4_KQ6_KReadings(
				createWebThreadHost,
				base,
				flipTensorBit(base, 'blk.0.ssm_alpha.weight', sign),
			)
			expect(readings.filter(([, , matched]) => matched.includes(false))).toStrictEqual([
				['blk.0.ssm_alpha.weight', [format], [false, false, false]],
			])
		},
	)
})

// The kernels' addresses, in this cross-origin isolated page: the commands
// `tests/src/server/kernels/integration.test.ts` states, on the page's serial executor and through
// KERNEL_PROGRAM on four Web Workers.
describe(
	'the kernels past byte 2^31 of a 4 GiB shared memory, in Chromium',
	{
		timeout: 60_000,
	},
	() => {
		const { low, high } = createAddressMemories()

		it.for(
			[true, false].flatMap((strict) => [
				[strict, 'serially', false] as const,
				[strict, 'on four Web Workers', true] as const,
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
					createWebThreadHost,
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
				).toStrictEqual([
					...ADDRESS_FORMATS.map((format) => `multiply ${format}`),
					'attend',
					'gate',
				])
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
	},
)
