import type { RecorderInterface } from '@orkestrel/test'
import type {
	Architecture,
	ExecutorContext,
	ExecutorInterface,
	ThreadContext,
	ThreadHostInterface,
} from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { compileKernel, computeActivationOffset, computeProjection } from '@src/core'

/**
 * Describes the executor context a kernel test runs over.
 *
 * @remarks
 * `architecture` defaults to `TEST_ARCHITECTURE`, `limit` to 48, `strict` to `true`, `shared` to
 * `false`, and `compiled` to `true`. `seed` fills the memory with the same values for the same seed.
 */
export interface ContextFixture {
	readonly architecture?: Architecture
	readonly limit?: number
	readonly strict?: boolean
	readonly shared?: boolean
	readonly compiled?: boolean
	readonly seed?: number
}

/** Describes one multiply shape: its weight rows, its weight columns, and its activation rows. */
export interface MultiplyShape {
	readonly rows: number
	readonly columns: number
	readonly count: number
}

/** Pairs an inert thread host with the recorders of its `start` and `destroy` calls. */
export interface HostFixture {
	readonly host: ThreadHostInterface
	readonly starts: RecorderInterface<readonly [ThreadContext]>
	readonly destroys: RecorderInterface<readonly []>
}

/**
 * Holds a small decoder shape whose head width, 16, the SIMD kernel steps and whose weights fit a
 * multiply of 160 rows by 64 columns.
 */
export const TEST_ARCHITECTURE: Architecture = Object.freeze({
	dimension: 64,
	layers: 2,
	queries: 4,
	groups: 2,
	width: 160,
	vocabulary: 4,
	theta: 10000,
	epsilon: 1e-5,
})

/**
 * Lists the multiply shapes the exactness proofs run on `TEST_ARCHITECTURE`: an odd row count and a
 * token count past one tile that is not a multiple of 4, a matrix-vector product, a wide reduction,
 * a smallest shape, and a token count of a tile and a half.
 */
export const MULTIPLY_SHAPES: readonly MultiplyShape[] = Object.freeze([
	{ rows: 37, columns: 64, count: 37 },
	{ rows: 160, columns: 64, count: 1 },
	{ rows: 64, columns: 160, count: 5 },
	{ rows: 3, columns: 4, count: 2 },
	{ rows: 160, columns: 64, count: 48 },
])

/** Holds SmolLM2-135M's decoder shape, as its GGUF metadata records it. */
export const SMOLLM_ARCHITECTURE: Architecture = Object.freeze({
	dimension: 576,
	layers: 30,
	queries: 9,
	groups: 3,
	width: 1536,
	vocabulary: 49152,
	theta: 100000,
	epsilon: 1e-5,
})

/**
 * Creates a fixed-size WebAssembly memory that holds a shape's weights, cache, and every activation
 * row a Llama-style forward writes, for `limit` tokens.
 */
export function createMemory(
	architecture: Architecture,
	limit: number,
	shared: boolean,
): WebAssembly.Memory {
	const { dimension, width } = architecture
	const rows = computeProjection(architecture) + 3 * dimension + 3 * width
	const bytes = (computeActivationOffset(architecture, limit) + limit * rows) * 4
	const pages = Math.ceil(bytes / 65536)
	return new WebAssembly.Memory({ initial: pages, maximum: pages, shared })
}

/** Fills every element of a memory with values in [-0.5, 0.5) from a linear congruential sequence. */
export function fillMemory(memory: WebAssembly.Memory, seed: number): void {
	const view = new Float32Array(memory.buffer)
	let state = seed >>> 0
	for (let index = 0; index < view.length; index += 1) {
		state = (Math.imul(state, 1664525) + 1013904223) >>> 0
		view[index] = state / 4294967296 - 0.5
	}
}

/** Creates an executor context over a filled memory, compiling the kernel unless told not to. */
export function createContext(fixture: ContextFixture = {}): ExecutorContext {
	const architecture = fixture.architecture ?? TEST_ARCHITECTURE
	const limit = fixture.limit ?? 48
	const strict = fixture.strict ?? true
	const shared = fixture.shared ?? false
	const memory = createMemory(architecture, limit, shared)
	fillMemory(memory, fixture.seed ?? 7)
	if (fixture.compiled === false) return { memory, strict, architecture, limit }
	const module = requireValue(
		compileKernel(strict, shared),
		'WebAssembly.validate refuses the kernel on this host',
	)
	return { memory, module, strict, architecture, limit }
}

/** Copies `length` elements of a memory from an element offset. */
export function readRegion(
	memory: WebAssembly.Memory,
	offset: number,
	length: number,
): Float32Array<ArrayBuffer> {
	return new Float32Array(memory.buffer, offset * 4, length).slice()
}

/** Computes the relative L2 distance of an actual vector from an expected one. */
export function computeRelativeError(expected: Float32Array, actual: Float32Array): number {
	let difference = 0
	let norm = 0
	for (let index = 0; index < expected.length; index += 1) {
		const reference = expected[index] ?? 0
		const gap = (actual[index] ?? Number.NaN) - reference
		difference += gap * gap
		norm += reference * reference
	}
	return Math.sqrt(difference) / Math.sqrt(norm)
}

/** Checks whether two vectors hold the same bits at every element. */
export function matchesBits(left: Float32Array, right: Float32Array): boolean {
	const first = new Uint32Array(left.slice().buffer)
	const second = new Uint32Array(right.slice().buffer)
	return first.length === second.length && first.every((bits, index) => bits === second[index])
}

/**
 * Executes the kernel calls of one forward through every layer of a shape: per layer, the fused
 * projection, the attention pass, the output projection, the gate and up projection, and the down
 * projection, over `count` tokens after `past` cached ones.
 *
 * @remarks
 * The weights sit at their canonical offsets: the embedding, then each block's norm gain, fused
 * projection, output projection, norm gain, gate and up matrices, and down matrix. The activations
 * hold the projection rows, the attention rows, the residual rows, the normed rows, the gate and up
 * rows, and the product rows, `limit` rows each. Norms, rotation, and SiLU, which run on the calling
 * thread in a forward, are left out.
 */
export function executeForward(
	executor: ExecutorInterface,
	architecture: Architecture,
	limit: number,
	count: number,
	past: number,
): void {
	const { dimension, width, layers, vocabulary } = architecture
	const projection = computeProjection(architecture)
	const block =
		2 * dimension + projection * dimension + dimension * dimension + 3 * width * dimension
	const attention = limit * projection
	const normed = attention + 2 * limit * dimension
	const gate = normed + limit * dimension
	const product = gate + 2 * limit * width
	for (const layer of Array.from({ length: layers }, (_, index) => index)) {
		const qkv = vocabulary * dimension + layer * block + dimension
		const output = qkv + projection * dimension
		const up = output + dimension * dimension + dimension
		const down = up + 2 * width * dimension
		executor.multiply({
			weight: qkv,
			rows: projection,
			columns: dimension,
			input: normed,
			output: 0,
			count,
		})
		executor.attend({ layer, count, past })
		executor.multiply({
			weight: output,
			rows: dimension,
			columns: dimension,
			input: attention,
			output: normed,
			count,
		})
		executor.multiply({
			weight: up,
			rows: 2 * width,
			columns: dimension,
			input: normed,
			output: gate,
			count,
		})
		executor.multiply({
			weight: down,
			rows: dimension,
			columns: width,
			input: product,
			output: normed,
			count,
		})
	}
}

/**
 * Creates a thread host that starts no worker, recording its `start` and `destroy` calls.
 *
 * @remarks
 * It implements `ThreadHostInterface` minimally: `start` and `destroy` resolve, and `wait` returns at
 * once. It drives a thread executor's paths that never dispatch to a worker, and the refusal of a
 * dispatch while no worker runs.
 */
export function createInertHost(size: number): HostFixture {
	const starts = createRecorder<readonly [ThreadContext]>()
	const destroys = createRecorder<readonly []>()
	return {
		host: {
			size,
			start: async (context: ThreadContext) => starts.handler(context),
			wait: () => undefined,
			destroy: async () => destroys.handler(),
		},
		starts,
		destroys,
	}
}
