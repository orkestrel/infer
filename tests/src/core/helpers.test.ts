import type { ExecutorContext } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	alignOffset,
	attendRows,
	buildAttendArguments,
	buildKernel,
	buildMultiplyArguments,
	checkContext,
	checkRange,
	checkSignal,
	computeActivationOffset,
	computeCacheOffset,
	computeHead,
	computePower,
	computeProjection,
	computeShare,
	computeWeightLength,
	emitAddress,
	emitConstant,
	emitFloat64,
	emitGet,
	emitIncrement,
	emitLane,
	emitLoad,
	emitLoop,
	emitMultiplyAdd,
	emitOffset,
	emitPower,
	emitSet,
	emitSimd,
	emitStore,
	emitZero,
	encodeFloat32,
	encodeFloat64,
	encodeName,
	encodeSection,
	encodeSigned,
	encodeUnsigned,
	encodeVector,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	LearnError,
	matchesCount,
	matchesReady,
	multiplyRows,
	readExport,
	renderThreadFault,
	resolveThreadSize,
	wrapThreadError,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	createContext,
	createMemory,
	readRegion,
	SMOLLM_ARCHITECTURE,
	TEST_ARCHITECTURE,
} from '../../setup.js'

describe('LEB128 and float encoders', () => {
	it('encodes unsigned integers low group first', () => {
		expect(encodeUnsigned(0)).toStrictEqual([0])
		expect(encodeUnsigned(127)).toStrictEqual([127])
		expect(encodeUnsigned(128)).toStrictEqual([0x80, 1])
		expect(encodeUnsigned(624485)).toStrictEqual([0xe5, 0x8e, 0x26])
		expect(encodeUnsigned(65536)).toStrictEqual([0x80, 0x80, 0x04])
		expect(encodeUnsigned(2 ** 32)).toStrictEqual([0x80, 0x80, 0x80, 0x80, 0x10])
	})

	it('encodes signed integers with the sign in the last group', () => {
		expect(encodeSigned(0)).toStrictEqual([0])
		expect(encodeSigned(63)).toStrictEqual([63])
		expect(encodeSigned(64)).toStrictEqual([0xc0, 0])
		expect(encodeSigned(-1)).toStrictEqual([0x7f])
		expect(encodeSigned(-64)).toStrictEqual([0x40])
		expect(encodeSigned(-65)).toStrictEqual([0xbf, 0x7f])
		expect(encodeSigned(-123456)).toStrictEqual([0xc0, 0xbb, 0x78])
	})

	it('encodes names, vectors, and sections with their lengths', () => {
		expect(encodeName('env')).toStrictEqual([3, 0x65, 0x6e, 0x76])
		expect(encodeName('')).toStrictEqual([0])
		expect(encodeVector([[1, 2], [3]])).toStrictEqual([2, 1, 2, 3])
		expect(encodeVector([])).toStrictEqual([0])
		expect(encodeSection(3, [1, 0])).toStrictEqual([3, 2, 1, 0])
	})

	it('encodes floats little-endian', () => {
		expect(encodeFloat32(1)).toStrictEqual([0, 0, 0x80, 0x3f])
		expect(encodeFloat32(Number.NEGATIVE_INFINITY)).toStrictEqual([0, 0, 0x80, 0xff])
		expect(encodeFloat64(1)).toStrictEqual([0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
		expect(encodeFloat64(-0)).toStrictEqual([0, 0, 0, 0, 0, 0, 0, 0x80])
	})
})

describe('instruction emitters', () => {
	it('emits locals, constants, offsets, and floats', () => {
		expect(emitGet(3)).toStrictEqual([0x20, 3])
		expect(emitSet(3)).toStrictEqual([0x21, 3])
		expect(emitConstant(-1)).toStrictEqual([0x41, 0x7f])
		expect(emitOffset(3, 0)).toStrictEqual([0x20, 3])
		expect(emitOffset(3, 16)).toStrictEqual([0x20, 3, 0x41, 16, 0x6a])
		expect(emitIncrement(3, 16)).toStrictEqual([0x20, 3, 0x41, 16, 0x6a, 0x21, 3])
		expect(emitAddress(1, 2)).toStrictEqual([0x20, 1, 0x20, 2, 0x6a])
		expect(emitFloat64(1)).toStrictEqual([0x44, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
	})

	it('emits SIMD instructions behind their prefix', () => {
		expect(emitSimd(0x105)).toStrictEqual([0xfd, 0x85, 0x02])
		expect(emitLoad()).toStrictEqual([0xfd, 0, 2, 0])
		expect(emitStore()).toStrictEqual([0xfd, 0x0b, 2, 0])
		expect(emitZero()).toStrictEqual([0xfd, 0x0c, ...Array.from({ length: 16 }, () => 0)])
		expect(emitLane(23, 2)).toStrictEqual([0x20, 23, 0xfd, 0x1f, 2])
	})

	it('emits a loop that exits once its condition holds', () => {
		expect(emitLoop([0x20, 0], [0x01])).toStrictEqual([
			0x02, 0x40, 0x03, 0x40, 0x20, 0, 0x0d, 1, 0x01, 0x0c, 0, 0x0b, 0x0b,
		])
	})

	it('emits the strict multiply-add as two roundings and the fast one as one relaxed instruction', () => {
		expect(emitMultiplyAdd(true, [1], [2], [3])).toStrictEqual([
			3, 1, 2, 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01,
		])
		expect(emitMultiplyAdd(false, [1], [2], [3])).toStrictEqual([1, 2, 3, 0xfd, 0x85, 0x02])
	})

	it('emits the power of two as an exponent shifted into the double bits', () => {
		expect(emitPower([0x41, 0])).toStrictEqual([
			0x41, 0, 0x41, 0xff, 0x07, 0x6a, 0xac, 0x42, 52, 0x86, 0xbf,
		])
	})
})

describe('exponentiate', () => {
	const grid = Array.from({ length: 4001 }, (_, index) => -740 + (index * 1445) / 4000)

	it('sits within 1e-15 relative error of Math.exp across the finite range', () => {
		const worst = grid.reduce(
			(most, value) =>
				Math.max(most, Math.abs(exponentiate(value) - Math.exp(value)) / Math.exp(value)),
			0,
		)
		expect(worst).toBeLessThan(1e-15)
	})

	it('fails the same bound when the exponential is rounded to single precision', () => {
		const worst = grid.reduce(
			(most, value) =>
				Math.max(most, Math.abs(Math.fround(Math.exp(value)) - Math.exp(value)) / Math.exp(value)),
			0,
		)
		expect(worst).toBeGreaterThan(1e-15)
	})

	it('answers the special and boundary arguments', () => {
		expect(exponentiate(Number.NaN)).toBeNaN()
		expect(exponentiate(0)).toBe(1)
		expect(exponentiate(-0)).toBe(1)
		expect(exponentiate(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)
		expect(exponentiate(Number.NEGATIVE_INFINITY)).toBe(0)
		expect(exponentiate(EXPONENTIAL_OVERFLOW + 1)).toBe(Number.POSITIVE_INFINITY)
		expect(exponentiate(EXPONENTIAL_UNDERFLOW - 1)).toBe(0)
		expect(Number.isFinite(exponentiate(EXPONENTIAL_OVERFLOW))).toBe(true)
		expect(exponentiate(-745)).toBeGreaterThan(0)
		expect(exponentiate(-745)).toBeLessThan(1e-323)
		expect(Math.abs(exponentiate(1) - Math.E)).toBeLessThan(1e-15)
	})

	it('reads exact powers of two from its table', () => {
		expect(computePower(0)).toBe(1)
		expect(computePower(-1)).toBe(0.5)
		expect(computePower(10)).toBe(1024)
		expect(computePower(1023)).toBe(Number.MAX_VALUE / (2 - 2 ** -52))
		expect(computePower(-1074)).toBe(Number.MIN_VALUE)
		expect(computePower(1024)).toBeNaN()
	})
})

describe('memory layout', () => {
	it('lays out SmolLM2-135M at its known parameter count', () => {
		expect(computeHead(SMOLLM_ARCHITECTURE)).toBe(64)
		expect(computeProjection(SMOLLM_ARCHITECTURE)).toBe(960)
		expect(computeWeightLength(SMOLLM_ARCHITECTURE)).toBe(134515008)
		expect(computeCacheOffset(SMOLLM_ARCHITECTURE)).toBe(134515008)
		expect(computeActivationOffset(SMOLLM_ARCHITECTURE, 128)).toBe(135989568)
	})

	it('aligns each region to 16 elements', () => {
		expect(alignOffset(0)).toBe(0)
		expect(alignOffset(1)).toBe(16)
		expect(alignOffset(16)).toBe(16)
		expect(alignOffset(17)).toBe(32)
		const odd = {
			...TEST_ARCHITECTURE,
			dimension: 20,
			layers: 1,
			groups: 1,
			width: 1,
			vocabulary: 1,
		}
		expect(computeWeightLength(odd)).toBe(1140)
		expect(computeCacheOffset(odd)).toBe(1152)
		expect(computeActivationOffset(odd, 3)).toBe(1152 + 32)
	})
})

describe('computeShare', () => {
	it('splits rows into whole two-row bands', () => {
		expect([0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 2))).toStrictEqual([
			0, 2, 4, 6, 10,
		])
		expect([0, 1, 2, 3].map((index) => computeShare(7, index, 3, 2))).toStrictEqual([0, 2, 4, 7])
	})

	it('splits items one at a time', () => {
		expect([0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 1))).toStrictEqual([
			0, 2, 5, 7, 10,
		])
	})

	it('leaves shares empty when the range holds fewer units than threads', () => {
		expect([0, 1, 2, 3, 4, 5].map((index) => computeShare(3, index, 5, 1))).toStrictEqual([
			0, 0, 1, 1, 2, 3,
		])
		expect([0, 1, 2, 3].map((index) => computeShare(1, index, 3, 2))).toStrictEqual([0, 0, 0, 1])
	})
})

describe('matchesCount', () => {
	it('admits safe integers at or above the floor', () => {
		expect(matchesCount(1, 1)).toBe(true)
		expect(matchesCount(0, 0)).toBe(true)
		expect(matchesCount(0, 1)).toBe(false)
		expect(matchesCount(1.5, 1)).toBe(false)
		expect(matchesCount(Number.NaN, 0)).toBe(false)
		expect(matchesCount(2 ** 53, 0)).toBe(false)
	})
})

describe('multiplyRows', () => {
	it('multiplies a share of rows into the memory and leaves the rest', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 2, 3, 4, 5, 6], 0)
		view.set([1, 0, -1, 2, 1, 0], 100)
		view.set([99, 99, 99, 99], 200)
		multiplyRows(memory, 0, 400, 800, 2, 3, 2, 3, 1, 2)
		expect(readRegion(memory, 200, 4)).toStrictEqual(new Float32Array([99, -2, 99, 13]))
		multiplyRows(memory, 0, 400, 800, 2, 3, 2, 3, 0, 1)
		expect(readRegion(memory, 200, 4)).toStrictEqual(new Float32Array([-2, -2, 4, 13]))
	})

	it('sums only the first reach columns', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 2, 3], 0)
		view.set([1, 1, 1], 100)
		multiplyRows(memory, 0, 400, 800, 1, 3, 1, 2, 0, 1)
		expect(readRegion(memory, 200, 1)).toStrictEqual(new Float32Array([3]))
	})
})

describe('attendRows', () => {
	it('returns the only value a first token attends, and a softmax mix for the second', () => {
		const memory = createMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 0, 0, 0, 0, 1, 0, 0], 0)
		view.set([1, 0, 0, 0, 0, 2, 0, 0], 100)
		view.set([10, 20, 30, 40, 50, 60, 70, 80], 200)
		attendRows(memory, true, 0, 400, 800, 1200, 0, 1, 1, 4, 4, 4, 4, 0, 2)
		expect(readRegion(memory, 300, 4)).toStrictEqual(new Float32Array([10, 20, 30, 40]))
		const first = Math.exp(0 / 2)
		const second = Math.exp(2 / 2)
		const later = [50, 60, 70, 80]
		const mixed = [10, 20, 30, 40].map(
			(value, lane) => (first * value + second * (later[lane] ?? 0)) / (first + second),
		)
		const actual = readRegion(memory, 304, 4)
		for (const [lane, value] of mixed.entries()) expect(actual[lane]).toBeCloseTo(value, 4)
	})
})

describe('checkContext', () => {
	const context: ExecutorContext = createContext({ compiled: false, limit: 8 })

	it('admits a context whose memory holds the layout', () => {
		expect(() => checkContext(context)).not.toThrow()
	})

	it('refuses counts that are not positive integers, naming each', () => {
		const error = captureError(() => checkContext({ ...context, limit: 0 }))
		expect(error).toBeInstanceOf(LearnError)
		expect(error).toMatchObject({ code: 'ARGUMENT', message: expect.stringContaining('limit') })
		expect(captureError(() => checkContext({ ...context, limit: 1.5 }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses heads that do not divide the dimension or each other', () => {
		const architecture = { ...TEST_ARCHITECTURE, queries: 5 }
		expect(captureError(() => checkContext({ ...context, architecture }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses a SIMD head width that is not a multiple of 4', () => {
		const architecture = { ...TEST_ARCHITECTURE, queries: 32, groups: 16 }
		const module = requireValue(createContext({ limit: 8 }).module)
		expect(captureError(() => checkContext({ ...context, architecture, module }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(() => checkContext({ ...context, architecture })).not.toThrow()
	})

	it('refuses a memory too small for the layout', () => {
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		expect(captureError(() => checkContext({ ...context, memory }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('checkRange and checkSignal', () => {
	it('admits whole shares within the total and refuses the rest', () => {
		expect(() => checkRange(0, 0, 4)).not.toThrow()
		expect(() => checkRange(1, 4, 4)).not.toThrow()
		expect(captureError(() => checkRange(2, 1, 4))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => checkRange(0, 5, 4))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => checkRange(-1, 2, 4))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => checkRange(0.5, 2, 4))).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses an aborted signal with its reason as the cause', () => {
		const reason = new Error('stop')
		expect(() => checkSignal(undefined, 'The work')).not.toThrow()
		expect(() => checkSignal(new AbortController().signal, 'The work')).not.toThrow()
		expect(captureError(() => checkSignal(AbortSignal.abort(reason), 'The work'))).toMatchObject({
			code: 'ABORT',
			cause: reason,
			message: 'The work was aborted.',
		})
	})
})

describe('buildMultiplyArguments', () => {
	const context = createContext({ limit: 8 })
	const activations = computeActivationOffset(TEST_ARCHITECTURE, 8)

	it('resolves byte addresses from the weights and the activations', () => {
		const command = { weight: 12, rows: 2, columns: 4, input: 8, output: 40, count: 3 }
		expect(buildMultiplyArguments(context, command)).toStrictEqual([
			48,
			(activations + 8) * 4,
			(activations + 40) * 4,
			2,
			4,
			3,
			4,
		])
	})

	it('refuses sizes and offsets that are not integers', () => {
		const command = { weight: 0, rows: 0, columns: 4, input: 0, output: 0, count: 1 }
		expect(captureError(() => buildMultiplyArguments(context, command))).toMatchObject({
			code: 'ARGUMENT',
		})
		const negative = { weight: -1, rows: 1, columns: 4, input: 0, output: 0, count: 1 }
		expect(captureError(() => buildMultiplyArguments(context, negative))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses SIMD columns that are not a multiple of 4, and admits them for the reference', () => {
		const command = { weight: 0, rows: 1, columns: 3, input: 0, output: 4, count: 1 }
		expect(captureError(() => buildMultiplyArguments(context, command))).toMatchObject({
			code: 'ARGUMENT',
		})
		const reference = createContext({ limit: 8, compiled: false })
		expect(buildMultiplyArguments(reference, command)[4]).toBe(3)
	})

	it('refuses a weight matrix past the weights and rows past the memory', () => {
		const cache = computeCacheOffset(TEST_ARCHITECTURE)
		const weights = { weight: cache - 4, rows: 2, columns: 4, input: 0, output: 0, count: 1 }
		expect(captureError(() => buildMultiplyArguments(context, weights))).toMatchObject({
			code: 'ARGUMENT',
		})
		const rows = { weight: 0, rows: 4, columns: 4, input: 2 ** 30, output: 0, count: 1 }
		expect(captureError(() => buildMultiplyArguments(context, rows))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('buildAttendArguments', () => {
	const context = createContext({ limit: 8 })

	it('resolves the layer cache and the attention rows', () => {
		const cache = computeCacheOffset(TEST_ARCHITECTURE)
		const activations = computeActivationOffset(TEST_ARCHITECTURE, 8)
		expect(buildAttendArguments(context, { layer: 1, count: 2, past: 3 })).toStrictEqual([
			activations * 4,
			(cache + 2 * 8 * 32) * 4,
			(cache + 3 * 8 * 32) * 4,
			(activations + 8 * 128) * 4,
			3,
			4,
			2,
			16,
			128,
			32,
			64,
		])
	})

	it('refuses a layer, count, or past outside the context', () => {
		for (const command of [
			{ layer: 2, count: 1, past: 0 },
			{ layer: -1, count: 1, past: 0 },
			{ layer: 0, count: 0, past: 0 },
			{ layer: 0, count: 4, past: 5 },
			{ layer: 0, count: 1, past: -1 },
		]) {
			expect(captureError(() => buildAttendArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		expect(() => buildAttendArguments(context, { layer: 0, count: 4, past: 4 })).not.toThrow()
	})
})

describe('readExport', () => {
	it('reads a function export and refuses a missing one', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(new WebAssembly.Module(buildKernel(true, false)), {
			env: { memory },
		})
		expect(readExport(instance, 'exponentiate')(0)).toBe(1)
		expect(captureError(() => readExport(instance, 'missing'))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('thread helpers', () => {
	it('resolves the default size from the processors, and keeps an explicit one', () => {
		expect(resolveThreadSize(undefined, 16)).toBe(15)
		expect(resolveThreadSize(undefined, 1)).toBe(1)
		expect(resolveThreadSize(undefined, Number.NaN)).toBe(1)
		expect(resolveThreadSize(3, 16)).toBe(3)
		for (const size of [0, -1, 1.5, Number.NaN]) {
			expect(captureError(() => resolveThreadSize(size, 16))).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('reads a ready reply and renders a failure reply', () => {
		expect(matchesReady({ ready: true })).toBe(true)
		expect(matchesReady({ ready: 'true' })).toBe(false)
		expect(matchesReady(null)).toBe(false)
		expect(renderThreadFault({ error: 'LinkError: memory import' })).toBe(
			'LinkError: memory import',
		)
		expect(renderThreadFault({ error: 'x'.repeat(600) })).toHaveLength(500)
		expect(renderThreadFault(7)).toBe('an unreadable reply')
	})

	it('wraps a start failure by whether the caller aborted', () => {
		const cause = new Error('exit 1')
		const known = new LearnError('Worker failed.', { code: 'THREAD' })
		expect(wrapThreadError(known, undefined)).toBe(known)
		expect(wrapThreadError(cause, undefined)).toMatchObject({ code: 'THREAD', cause })
		const reason = new Error('stop')
		expect(wrapThreadError(cause, AbortSignal.abort(reason))).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		expect(wrapThreadError(cause, new AbortController().signal)).toMatchObject({ code: 'THREAD' })
	})
})
