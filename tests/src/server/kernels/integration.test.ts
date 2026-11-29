import { requireValue } from '@orkestrel/test'
import { createNodeThreadHost } from '@src/server'
import { describe, expect, it } from 'vitest'
import {
	ADDRESS_FORMATS,
	ADDRESS_HALF,
	buildAddressReadings,
	buildDeltaReadings,
	buildPairReadings,
	computeRelativeError,
	createAddressMemories,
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
		expect(error).toBeLessThan(1e-5)
	})
})

// The delta kernels on Node: `tests/src/browser/kernels/integration.test.ts` runs the same cases in
// Chromium. Each case's convolution, then its delta rule, runs through the module on the serial
// executor and through KERNEL_PROGRAM on two and on three workers, which split the channels and the
// value heads two ways, each over a memory filled from one seed, and is read against the TypeScript
// references over another: everything below the quantized region, bit for bit.
describe('the delta kernels serially and on Node workers', { timeout: 60_000 }, () => {
	for (const strict of [true, false]) {
		for (const delta of DELTA_CASES) {
			it(`writes the references' bits serially and on two and three workers, at ${delta.name}, strict ${strict}`, async () => {
				expect(await buildDeltaReadings(createNodeThreadHost, delta, strict)).toStrictEqual([
					[0, true],
					[2, true],
					[3, true],
				])
			})
		}
	}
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

	for (const strict of [true, false]) {
		for (const threaded of [false, true]) {
			it(`writes the reference's results and the low memory's bits, and other bits from a moved address, strict ${strict}, ${threaded ? 'on four Node workers' : 'serially'}`, async ({
				skip,
			}) => {
				if (!high.success) {
					return skip(`the host refuses a 4 GiB shared memory: ${String(high.error)}`)
				}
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
			})
		}
	}
})
