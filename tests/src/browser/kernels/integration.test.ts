import { requireValue } from '@orkestrel/test'
import { createWebThreadHost } from '@src/browser'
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

// Two executors over two memories in this cross-origin isolated page: the reading
// `tests/src/server/kernels/integration.test.ts` states, on Web Workers.
describe('Encoder', { timeout: 60_000 }, () => {
	it('encodes beside a backbone on its own executor and memory to the bits each gives alone, on Web Workers', async () => {
		const [embedding, logits, distinct, error] = await buildPairReadings(createWebThreadHost)
		expect([embedding, logits, distinct]).toStrictEqual([true, true, true])
		expect(error).toBeLessThan(1e-5)
	})
})

// The delta kernels in this cross-origin isolated page: the cases
// `tests/src/server/kernels/integration.test.ts` states, on the page's serial executor and through
// KERNEL_PROGRAM on two and on three Web Workers.
describe('the delta kernels serially and on Web Workers, in Chromium', { timeout: 60_000 }, () => {
	for (const strict of [true, false]) {
		for (const delta of DELTA_CASES) {
			it(`writes the references' bits serially and on two and three workers, at ${delta.name}, strict ${strict}`, async () => {
				expect(await buildDeltaReadings(createWebThreadHost, delta, strict)).toStrictEqual([
					[0, true],
					[2, true],
					[3, true],
				])
			})
		}
	}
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

		for (const strict of [true, false]) {
			for (const threaded of [false, true]) {
				it(`writes the reference's results and the low memory's bits, and other bits from a moved address, strict ${strict}, ${threaded ? 'on four Web Workers' : 'serially'}`, async ({
					skip,
				}) => {
					if (!high.success) {
						return skip(`the host refuses a 4 GiB shared memory: ${String(high.error)}`)
					}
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
							.filter(
								({ command, actual }) => !matchesBits(requireValue(bits.get(command)), actual),
							)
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
	},
)
