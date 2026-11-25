import type { WeightFormat } from '@src/core'
import { attempt, seededRandom } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import {
	compileKernel,
	computeMemoryLayout,
	createSerialExecutor,
	createThreadExecutor,
	GGUF_BLOCKS,
	MEMORY_PAGE,
} from '@src/core'
import { createNodeThreadHost } from '@src/server'
import { describe, expect, it } from 'vitest'
import { computeRelativeError, matchesBits, readRegion, writeRandomBlocks } from '../../../setup.js'

const SHAPE = {
	family: 'llama',
	dimension: 256,
	queries: 8,
	groups: 4,
	head: 32,
	rotary: 32,
	width: 256,
	vocabulary: 8,
	theta: 10_000,
	epsilon: 1e-5,
} as const
const SPAN = 128
const LIMIT = 1000
const FORMATS: ReadonlyArray<Exclude<WeightFormat, 'BF16'>> = [
	'F32',
	'Q8_0',
	'Q5_0',
	'Q4_K',
	'Q6_K',
]
const [ROWS, COLUMNS, COUNT] = [67, 256, 37]
const PASS = { count: 5, past: 302 }
const HALF = 2 ** 31
const WHOLE = 2 ** 32

// The kernels' addresses, on Node: `tests/src/browser/kernels/integration.test.ts` runs the same
// commands in Chromium. The `top` arm ends each weight matrix at the memory's last byte and attends
// the last layer's cache; the `straddle` arm puts byte 2^31 inside the weights and inside the cache;
// both gate rows past 2^31, where the activations sit. Each command's output is read
// against the TypeScript reference over the same memory, and against the same command's bits over
// the same values in a 16 MiB memory. Each command then runs again with its address moved: a
// multiply one row low, an attention one position late, a gate 16 elements late. A host that refuses
// the memory skips the proof, because the claim is about addresses that host cannot hold.
describe('the kernels past byte 2^31 of a 4 GiB shared memory', { timeout: 60_000 }, () => {
	const low = new WebAssembly.Memory({ initial: 256, maximum: 256, shared: true })
	const high = attempt(
		() =>
			new WebAssembly.Memory({
				initial: WHOLE / MEMORY_PAGE,
				maximum: WHOLE / MEMORY_PAGE,
				shared: true,
			}),
	)

	for (const strict of [true, false]) {
		for (const threaded of [false, true]) {
			it(`writes the reference's results and the low memory's bits, and other bits from a moved address, strict ${strict}, ${threaded ? 'on four Node workers' : 'serially'}`, async ({
				skip,
			}) => {
				if (!high.success) {
					return skip(`the host refuses a 4 GiB shared memory: ${String(high.error)}`)
				}
				const module = requireValue(compileKernel(strict, true))
				const readings: Array<{
					readonly arm: string
					readonly command: string
					readonly exact: boolean
					readonly start: number
					readonly end: number
					readonly expected: Float32Array
					readonly actual: Float32Array
					readonly moved: Float32Array
				}> = []
				for (const [arm, memory, layers, layer] of [
					['low', low, 1, 0],
					['top', high.value, 4180, 4179],
					['straddle', high.value, 4180, 2097],
				] as const) {
					const architecture = { ...SHAPE, layers }
					const layout = computeMemoryLayout(architecture, LIMIT)
					const { activations, normed, gated, attended, product } = layout
					const view = new Float32Array(memory.buffer)
					const random = seededRandom(31)
					const compiled =
						threaded && arm !== 'low'
							? createThreadExecutor(createNodeThreadHost({ size: 4 }))
							: createSerialExecutor()
					const reference = createSerialExecutor()
					try {
						await compiled.start({ memory, module, strict, architecture, limit: LIMIT })
						await reference.start({ memory, strict, architecture, limit: LIMIT })
						for (const format of FORMATS) {
							const { elements, bytes } = GGUF_BLOCKS[format]
							const pitch = (COLUMNS / elements) * bytes
							const size = ROWS * pitch
							const weight =
								arm === 'low'
									? layout.weights + 4096
									: arm === 'top'
										? WHOLE - size
										: HALF - 64 * Math.round(size / 128)
							if (format === 'F32') {
								view.set(
									Float32Array.from({ length: (ROWS + 1) * COLUMNS }, () => random() - 0.5),
									(weight - pitch) / 4,
								)
							} else {
								writeRandomBlocks(
									format,
									new Uint8Array(memory.buffer),
									weight - pitch,
									((ROWS + 1) * COLUMNS) / elements,
									0x5eed + bytes,
								)
							}
							view.set(
								Float32Array.from({ length: COUNT * COLUMNS }, () => random() - 0.5),
								activations + normed,
							)
							const command = {
								weight,
								format,
								rows: ROWS,
								columns: COLUMNS,
								input: normed,
								output: gated,
								stride: ROWS,
								count: COUNT,
							}
							compiled.multiply(command)
							const actual = readRegion(memory, activations + gated, COUNT * ROWS)
							compiled.multiply({ ...command, weight: weight - pitch })
							const moved = readRegion(memory, activations + gated, COUNT * ROWS)
							reference.multiply(command)
							const expected = readRegion(memory, activations + gated, COUNT * ROWS)
							readings.push({
								arm,
								command: `multiply ${format}`,
								exact: format !== 'F32',
								start: weight,
								end: weight + size,
								expected,
								actual,
								moved,
							})
						}
						view.set(
							Float32Array.from({ length: PASS.count * 512 }, () => random() - 0.5),
							activations,
						)
						const { keys, values } = requireValue(
							layout.blocks.filter((block) => block.mixer === 'attention')[layer],
						)
						const cached = (PASS.past + PASS.count + 1) * SPAN
						for (const cache of [keys, values]) {
							view.set(
								Float32Array.from({ length: cached }, () => random() - 0.5),
								cache,
							)
						}
						const rows = PASS.count * SHAPE.dimension
						compiled.attend({ ...PASS, layer })
						const actual = readRegion(memory, activations + attended, rows)
						compiled.attend({ ...PASS, layer, past: PASS.past + 1 })
						const moved = readRegion(memory, activations + attended, rows)
						reference.attend({ ...PASS, layer })
						const expected = readRegion(memory, activations + attended, rows)
						readings.push({
							arm,
							command: 'attend',
							exact: false,
							start: 4 * keys,
							end: 4 * (keys + (PASS.past + PASS.count) * SPAN),
							expected,
							actual,
							moved,
						})
						const gate = { input: gated, output: product, width: SHAPE.width, count: COUNT }
						const products = COUNT * SHAPE.width
						view.set(
							Float32Array.from({ length: 2 * products + 16 }, () => 8 * random() - 4),
							activations + gated,
						)
						compiled.gate(gate)
						const open = readRegion(memory, activations + product, products)
						compiled.gate({ ...gate, input: gated + 16 })
						const late = readRegion(memory, activations + product, products)
						reference.gate(gate)
						readings.push({
							arm,
							command: 'gate',
							exact: true,
							start: 4 * (activations + gated),
							end: 4 * (activations + product + products),
							expected: readRegion(memory, activations + product, products),
							actual: open,
							moved: late,
						})
					} finally {
						await compiled.destroy()
						await reference.destroy()
					}
				}
				const bits = new Map(
					readings
						.filter((reading) => reading.arm === 'low')
						.map((reading) => [reading.command, reading.actual] as const),
				)
				expect(readings).toHaveLength(3 * (FORMATS.length + 2))
				expect(
					readings
						.filter(({ arm, start }) => arm === 'top' && start > HALF)
						.map(({ command }) => command),
				).toStrictEqual([...FORMATS.map((format) => `multiply ${format}`), 'attend', 'gate'])
				expect(
					readings
						.filter(({ arm, start, end }) => arm === 'straddle' && start < HALF && end > HALF)
						.map(({ command }) => command),
				).toStrictEqual([...FORMATS.map((format) => `multiply ${format}`), 'attend'])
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
