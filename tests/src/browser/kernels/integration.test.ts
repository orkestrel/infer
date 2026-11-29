import { requireValue } from '@orkestrel/test'
import { createWebThreadHost } from '@src/browser'
import { describe, expect, it } from 'vitest'
import {
	ADDRESS_FORMATS,
	ADDRESS_HALF,
	buildAddressReadings,
	buildDeltaReadings,
	computeRelativeError,
	createAddressMemories,
	DELTA_CASES,
	matchesBits,
} from '../../../setup.js'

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
