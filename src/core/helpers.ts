import type { AnyFunction } from '@orkestrel/contract'
import type { Architecture, AttendCommand, ExecutorContext, MultiplyCommand } from './types.js'
import { isFunction, isRecord } from '@orkestrel/contract'
import {
	ATTEND_LOCALS,
	EXPONENTIAL_LARGEST,
	EXPONENTIAL_LN2_HIGH,
	EXPONENTIAL_LN2_LOW,
	EXPONENTIAL_LOCALS,
	EXPONENTIAL_LOG2E,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_POWERS,
	EXPONENTIAL_RESCUE,
	EXPONENTIAL_SMALLEST,
	EXPONENTIAL_SUBNORMAL,
	EXPONENTIAL_TAYLOR,
	EXPONENTIAL_UNDERFLOW,
	KERNEL_BAND,
	KERNEL_GROUP,
	KERNEL_PAGES,
	KERNEL_TILE,
	MEMORY_ALIGNMENT,
	MULTIPLY_LOCALS,
	WASM_OPCODES,
	WASM_SIMD,
	WASM_TYPES,
} from './constants.js'
import { isLearnError, LearnError } from './errors.js'

/**
 * Encodes a non-negative integer as unsigned LEB128 bytes, the WebAssembly binary format's form of
 * an unsigned integer.
 *
 * @param value - A non-negative safe integer
 * @returns The bytes, low group first
 *
 * @example
 * ```ts
 * encodeUnsigned(624485) // [0xe5, 0x8e, 0x26]
 * ```
 */
export function encodeUnsigned(value: number): readonly number[] {
	const low = value % 128
	const rest = Math.floor(value / 128)
	return rest === 0 ? [low] : [low + 128, ...encodeUnsigned(rest)]
}

/**
 * Encodes a 32-bit integer as signed LEB128 bytes, the WebAssembly binary format's form of a signed
 * integer.
 *
 * @param value - An integer from -2^31 to 2^31 - 1
 * @returns The bytes, low group first
 *
 * @example
 * ```ts
 * encodeSigned(-123456) // [0xc0, 0xbb, 0x78]
 * ```
 */
export function encodeSigned(value: number): readonly number[] {
	const low = value & 0x7f
	const rest = value >> 7
	const final = (rest === 0 && (low & 0x40) === 0) || (rest === -1 && (low & 0x40) !== 0)
	return final ? [low] : [low | 0x80, ...encodeSigned(rest)]
}

/**
 * Encodes a name as the WebAssembly binary format's length-prefixed UTF-8 vector.
 *
 * @example
 * ```ts
 * encodeName('env') // [3, 0x65, 0x6e, 0x76]
 * ```
 */
export function encodeName(name: string): readonly number[] {
	const bytes = [...new TextEncoder().encode(name)]
	return [...encodeUnsigned(bytes.length), ...bytes]
}

/**
 * Encodes a vector of already encoded entries: their count, then each entry's bytes in order.
 *
 * @example
 * ```ts
 * encodeVector([[1, 2], [3]]) // [2, 1, 2, 3]
 * ```
 */
export function encodeVector(entries: ReadonlyArray<readonly number[]>): readonly number[] {
	return [...encodeUnsigned(entries.length), ...entries.flat()]
}

/**
 * Encodes a module section: its id, its byte length, then its content.
 *
 * @example
 * ```ts
 * encodeSection(3, [1, 0]) // [3, 2, 1, 0]
 * ```
 */
export function encodeSection(id: number, content: readonly number[]): readonly number[] {
	return [id, ...encodeUnsigned(content.length), ...content]
}

/**
 * Encodes a number as the four little-endian bytes of its nearest single-precision value.
 *
 * @example
 * ```ts
 * encodeFloat32(1) // [0, 0, 0x80, 0x3f]
 * ```
 */
export function encodeFloat32(value: number): readonly number[] {
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value, true)
	return [...new Uint8Array(view.buffer)]
}

/**
 * Encodes a number as the eight little-endian bytes of its double-precision value.
 *
 * @example
 * ```ts
 * encodeFloat64(1) // [0, 0, 0, 0, 0, 0, 0xf0, 0x3f]
 * ```
 */
export function encodeFloat64(value: number): readonly number[] {
	const view = new DataView(new ArrayBuffer(8))
	view.setFloat64(0, value, true)
	return [...new Uint8Array(view.buffer)]
}

/**
 * Emits one SIMD instruction: the prefix byte, then the opcode as an unsigned LEB128 integer.
 *
 * @example
 * ```ts
 * emitSimd(WASM_SIMD.madd) // [0xfd, 0x85, 0x02]
 * ```
 */
export function emitSimd(opcode: number): readonly number[] {
	return [WASM_OPCODES.simd, ...encodeUnsigned(opcode)]
}

/**
 * Emits `local.get` of one local.
 *
 * @example
 * ```ts
 * emitGet(3) // [0x20, 3]
 * ```
 */
export function emitGet(index: number): readonly number[] {
	return [WASM_OPCODES.localGet, ...encodeUnsigned(index)]
}

/**
 * Emits `local.set` of one local.
 *
 * @example
 * ```ts
 * emitSet(3) // [0x21, 3]
 * ```
 */
export function emitSet(index: number): readonly number[] {
	return [WASM_OPCODES.localSet, ...encodeUnsigned(index)]
}

/**
 * Emits `i32.const` of one integer.
 *
 * @example
 * ```ts
 * emitConstant(-1) // [0x41, 0x7f]
 * ```
 */
export function emitConstant(value: number): readonly number[] {
	return [WASM_OPCODES.i32Const, ...encodeSigned(value)]
}

/**
 * Emits a local plus a constant onto the stack, leaving out the add when the constant is zero.
 *
 * @example
 * ```ts
 * emitOffset(3, 0) // [0x20, 3]
 * ```
 */
export function emitOffset(index: number, value: number): readonly number[] {
	return value === 0
		? emitGet(index)
		: [...emitGet(index), ...emitConstant(value), WASM_OPCODES.i32Add]
}

/**
 * Emits a local increased in place by a constant.
 *
 * @example
 * ```ts
 * emitIncrement(3, 16) // [0x20, 3, 0x41, 16, 0x6a, 0x21, 3]
 * ```
 */
export function emitIncrement(index: number, value: number): readonly number[] {
	return [...emitOffset(index, value), ...emitSet(index)]
}

/**
 * Emits the sum of two locals onto the stack.
 *
 * @example
 * ```ts
 * emitAddress(1, 2) // [0x20, 1, 0x20, 2, 0x6a]
 * ```
 */
export function emitAddress(base: number, offset: number): readonly number[] {
	return [...emitGet(base), ...emitGet(offset), WASM_OPCODES.i32Add]
}

/**
 * Emits a loop that ends once its exit condition holds: a block around a loop whose head branches
 * out when the condition's `i32` is not zero, then runs the body and branches back.
 *
 * @param exit - Instructions that leave one `i32` on the stack, not zero to end the loop
 * @param body - Instructions that run once per pass
 *
 * @example
 * ```ts
 * emitLoop(emitGet(0), []) // [0x02, 0x40, 0x03, 0x40, 0x20, 0, 0x0d, 1, 0x0c, 0, 0x0b, 0x0b]
 * ```
 */
export function emitLoop(exit: readonly number[], body: readonly number[]): readonly number[] {
	const { block, loop, brIf, br, end } = WASM_OPCODES
	const { empty } = WASM_TYPES
	return [block, empty, loop, empty, ...exit, brIf, 1, ...body, br, 0, end, end]
}

/**
 * Emits a `v128` constant of sixteen zero bytes.
 *
 * @example
 * ```ts
 * emitZero().length // 18
 * ```
 */
export function emitZero(): readonly number[] {
	return [...emitSimd(WASM_SIMD.const), ...Array.from({ length: 16 }, () => 0)]
}

/**
 * Emits `v128.load` with a 4-byte alignment hint and no offset.
 *
 * @example
 * ```ts
 * emitLoad() // [0xfd, 0, 2, 0]
 * ```
 */
export function emitLoad(): readonly number[] {
	return [...emitSimd(WASM_SIMD.load), 2, 0]
}

/**
 * Emits `v128.store` with a 4-byte alignment hint and no offset.
 *
 * @example
 * ```ts
 * emitStore() // [0xfd, 0x0b, 2, 0]
 * ```
 */
export function emitStore(): readonly number[] {
	return [...emitSimd(WASM_SIMD.store), 2, 0]
}

/**
 * Emits one lane of an `f32x4` local as an `f32` on the stack.
 *
 * @example
 * ```ts
 * emitLane(23, 2) // [0x20, 23, 0xfd, 0x1f, 2]
 * ```
 */
export function emitLane(sum: number, lane: number): readonly number[] {
	return [...emitGet(sum), ...emitSimd(WASM_SIMD.extract), lane]
}

/**
 * Emits the horizontal sum of an `f32x4` local as one `f32`: (lane 0 + lane 1) + (lane 2 + lane 3).
 *
 * @example
 * ```ts
 * emitReduce(23).length // 23
 * ```
 */
export function emitReduce(sum: number): readonly number[] {
	const { f32Add } = WASM_OPCODES
	return [
		...emitLane(sum, 0),
		...emitLane(sum, 1),
		f32Add,
		...emitLane(sum, 2),
		...emitLane(sum, 3),
		f32Add,
		f32Add,
	]
}

/**
 * Emits one multiply-add of three `f32x4` operand sequences, `left * right + sum`, left on the
 * stack.
 *
 * @remarks
 * The strict mode multiplies, then adds, so every host rounds twice and agrees bit for bit. The fast
 * mode emits `f32x4.relaxed_madd`, which a host may fuse into one rounding.
 *
 * @param strict - If `true`, emits `f32x4.mul` then `f32x4.add`; if `false`, emits
 * `f32x4.relaxed_madd`
 *
 * @example
 * ```ts
 * emitMultiplyAdd(true, emitGet(1), emitGet(2), emitGet(3)).length // 10
 * ```
 */
export function emitMultiplyAdd(
	strict: boolean,
	left: readonly number[],
	right: readonly number[],
	sum: readonly number[],
): readonly number[] {
	return strict
		? [...sum, ...left, ...right, ...emitSimd(WASM_SIMD.mul), ...emitSimd(WASM_SIMD.add)]
		: [...left, ...right, ...sum, ...emitSimd(WASM_SIMD.madd)]
}

/**
 * Emits the load of four weight columns of one band row into that row's lane local.
 *
 * @example
 * ```ts
 * emitWeight(0).at(-2) // 0x21, the set of the band's lane
 * ```
 */
export function emitWeight(band: number): readonly number[] {
	const { band: first, column, lane } = MULTIPLY_LOCALS
	return [...emitAddress(first + band, column), ...emitLoad(), ...emitSet(lane + band)]
}

/**
 * Emits the load of four input columns of one group token into the value local.
 *
 * @example
 * ```ts
 * emitInput(0).at(-2) // 0x21, the set of the value local
 * ```
 */
export function emitInput(group: number): readonly number[] {
	const { group: first, column, value } = MULTIPLY_LOCALS
	return [...emitAddress(first + group, column), ...emitLoad(), ...emitSet(value)]
}

/**
 * Emits `sum += lane * value` for the accumulator of one band row and one group token.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitAccumulate(true, 1, 2).at(-1) // 29, the accumulator of band 1 and group 2
 * ```
 */
export function emitAccumulate(strict: boolean, band: number, group: number): readonly number[] {
	const { sum, lane, value } = MULTIPLY_LOCALS
	const local = sum + band * KERNEL_GROUP + group
	return [
		...emitMultiplyAdd(strict, emitGet(lane + band), emitGet(value), emitGet(local)),
		...emitSet(local),
	]
}

/**
 * Emits the store of one accumulator to `output[(token + group) * rows + row + band]`.
 *
 * @example
 * ```ts
 * emitResult(0, 0).at(-3) // 0x38, f32.store
 * ```
 */
export function emitResult(band: number, group: number): readonly number[] {
	const { output, token, rows, row, sum } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32Shl, f32Store } = WASM_OPCODES
	return [
		...emitGet(output),
		...emitOffset(token, group),
		...emitGet(rows),
		i32Mul,
		...emitOffset(row, band),
		i32Add,
		...emitConstant(2),
		i32Shl,
		i32Add,
		...emitReduce(sum + band * KERNEL_GROUP + group),
		f32Store,
		2,
		0,
	]
}

/**
 * Emits the reduction loop of one register tile, which walks the input bytes from 0 to `limit` in
 * steps of four columns.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 * @param height - The band rows the tile holds
 * @param width - The group tokens the tile holds
 *
 * @example
 * ```ts
 * emitReduction(true, 2, 4)[0] // 0x41, the column's reset
 * ```
 */
export function emitReduction(strict: boolean, height: number, width: number): readonly number[] {
	const { column, limit } = MULTIPLY_LOCALS
	const bands = Array.from({ length: height }, (_, band) => band)
	const groups = Array.from({ length: width }, (_, group) => group)
	const body = [
		...bands.flatMap((band) => emitWeight(band)),
		...groups.flatMap((group) => [
			...emitInput(group),
			...bands.flatMap((band) => emitAccumulate(strict, band, group)),
		]),
		...emitIncrement(column, 16),
	]
	return [
		...emitConstant(0),
		...emitSet(column),
		...emitLoop([...emitGet(column), ...emitGet(limit), WASM_OPCODES.i32GeS], body),
	]
}

/**
 * Emits the loop over the current tile's groups of `width` tokens for a band of `height` rows.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitGroups(true, 1, 1)[0] // 0x02, the loop's block
 * ```
 */
export function emitGroups(strict: boolean, height: number, width: number): readonly number[] {
	const { input, token, span, stop, group: first, sum } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32GtS } = WASM_OPCODES
	const bands = Array.from({ length: height }, (_, band) => band)
	const groups = Array.from({ length: width }, (_, group) => group)
	const pointers = groups.flatMap((group) => [
		...emitGet(input),
		...emitOffset(token, group),
		...emitGet(span),
		i32Mul,
		i32Add,
		...emitSet(first + group),
	])
	const zeros = bands.flatMap((band) =>
		groups.flatMap((group) => [...emitZero(), ...emitSet(sum + band * KERNEL_GROUP + group)]),
	)
	const stores = bands.flatMap((band) => groups.flatMap((group) => emitResult(band, group)))
	return emitLoop(
		[...emitOffset(token, width), ...emitGet(stop), i32GtS],
		[
			...pointers,
			...zeros,
			...emitReduction(strict, height, width),
			...stores,
			...emitIncrement(token, width),
		],
	)
}

/**
 * Emits the loop over the share's bands of `height` rows for the current tile.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitBands(true, 2)[0] // 0x02, the loop's block
 * ```
 */
export function emitBands(strict: boolean, height: number): readonly number[] {
	const { weights, row, stride, end, tile, token, band: first } = MULTIPLY_LOCALS
	const { i32Mul, i32Add, i32GtS } = WASM_OPCODES
	const pointers = Array.from({ length: height }, (_, band) => [
		...emitGet(weights),
		...emitOffset(row, band),
		...emitGet(stride),
		i32Mul,
		i32Add,
		...emitSet(first + band),
	]).flat()
	return emitLoop(
		[...emitOffset(row, height), ...emitGet(end), i32GtS],
		[
			...pointers,
			...emitGet(tile),
			...emitSet(token),
			...emitGroups(strict, height, KERNEL_GROUP),
			...emitGroups(strict, height, 1),
			...emitIncrement(row, height),
		],
	)
}

/**
 * Emits the whole body of the kernel's `multiply` function, length-prefixed.
 *
 * @remarks
 * The function computes `output[t * rows + r] = sum over c < reach of weight[r, c] * input[t, c]` for
 * rows `r` in `[start, end)` and every token `t` below `count`. Its loops nest tiles of
 * `KERNEL_TILE` tokens outermost, then bands of `KERNEL_BAND` rows, then groups of `KERNEL_GROUP`
 * tokens, then the reduction four columns at a time, so `reach` must be a multiple of 4. A band of
 * one row catches an odd last row, and a group of one token catches a token count that is not a
 * multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitMultiply(true).length > 0 // true
 * ```
 */
export function emitMultiply(strict: boolean): readonly number[] {
	const { columns, reach, stride, span, limit, tile, count, stop, start, row } = MULTIPLY_LOCALS
	const { i32Shl, i32GeS, i32LtS, select, end } = WASM_OPCODES
	const locals = encodeVector([
		[14, WASM_TYPES.i32],
		[11, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(columns),
		...emitConstant(2),
		i32Shl,
		...emitSet(stride),
		...emitGet(columns),
		...emitConstant(2),
		i32Shl,
		...emitSet(span),
		...emitGet(reach),
		...emitConstant(2),
		i32Shl,
		...emitSet(limit),
		...emitConstant(0),
		...emitSet(tile),
	]
	const bound = [
		...emitOffset(tile, KERNEL_TILE),
		...emitGet(count),
		...emitOffset(tile, KERNEL_TILE),
		...emitGet(count),
		i32LtS,
		select,
		...emitSet(stop),
	]
	const tiles = emitLoop(
		[...emitGet(tile), ...emitGet(count), i32GeS],
		[
			...bound,
			...emitGet(start),
			...emitSet(row),
			...emitBands(strict, KERNEL_BAND),
			...emitBands(strict, 1),
			...emitIncrement(tile, KERNEL_TILE),
		],
	)
	const body = [...locals, ...prologue, ...tiles, end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits one query-key dot product of the current item and position into the `score` local, scaled.
 *
 * @param strict - If `true`, multiplies and adds separately; if `false`, uses the relaxed fused form
 *
 * @example
 * ```ts
 * emitDot(true).at(-1) // 27, the score local
 * ```
 */
export function emitDot(strict: boolean): readonly number[] {
	const { sum, key, position, stride, address, lane, width, query, scale, score } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32GeS, f32Mul } = WASM_OPCODES
	return [
		...emitZero(),
		...emitSet(sum),
		...emitGet(key),
		...emitGet(position),
		...emitGet(stride),
		i32Mul,
		i32Add,
		...emitSet(address),
		...emitConstant(0),
		...emitSet(lane),
		...emitLoop(
			[...emitGet(lane), ...emitGet(width), i32GeS],
			[
				...emitMultiplyAdd(
					strict,
					[...emitAddress(query, lane), ...emitLoad()],
					[...emitAddress(address, lane), ...emitLoad()],
					emitGet(sum),
				),
				...emitSet(sum),
				...emitIncrement(lane, 16),
			],
		),
		...emitReduce(sum),
		...emitGet(scale),
		f32Mul,
		...emitSet(score),
	]
}

/**
 * Emits the body of one attention item: its pointers, the peak score, the weighted sum of values
 * written to the output row, and the division by the softmax mass.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitItem(true).length > 0 // true
 * ```
 */
export function emitItem(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	return [
		...emitGet(locals.item),
		...emitGet(locals.heads),
		opcodes.i32DivU,
		...emitSet(locals.token),
		...emitGet(locals.item),
		...emitGet(locals.token),
		...emitGet(locals.heads),
		opcodes.i32Mul,
		opcodes.i32Sub,
		...emitSet(locals.index),
		...emitGet(locals.index),
		...emitGet(locals.ratio),
		opcodes.i32DivU,
		...emitSet(locals.group),
		...emitPointer(locals.queries, locals.projection),
		...emitSet(locals.query),
		...emitPointer(locals.output, locals.dimension),
		...emitSet(locals.target),
		...emitGroupRow(locals.keys),
		...emitSet(locals.key),
		...emitGroupRow(locals.values),
		...emitSet(locals.value),
		...emitGet(locals.past),
		...emitGet(locals.token),
		opcodes.i32Add,
		...emitSet(locals.last),
		opcodes.f32Const,
		...encodeFloat32(Number.NEGATIVE_INFINITY),
		...emitSet(locals.peak),
		...emitConstant(0),
		...emitSet(locals.position),
		...emitLoop(
			[...emitGet(locals.position), ...emitGet(locals.last), opcodes.i32GtS],
			[
				...emitDot(strict),
				...emitGet(locals.peak),
				...emitGet(locals.score),
				opcodes.f32Max,
				...emitSet(locals.peak),
				...emitIncrement(locals.position, 1),
			],
		),
		...emitSweep([...emitAddress(locals.target, locals.lane), ...emitZero(), ...emitStore()]),
		opcodes.f64Const,
		...encodeFloat64(0),
		...emitSet(locals.mass),
		...emitConstant(0),
		...emitSet(locals.position),
		...emitLoop(
			[...emitGet(locals.position), ...emitGet(locals.last), opcodes.i32GtS],
			[...emitPosition(strict), ...emitIncrement(locals.position, 1)],
		),
		...emitGet(locals.mass),
		opcodes.f32DemoteF64,
		...emitSimd(WASM_SIMD.splat),
		...emitSet(locals.splat),
		...emitSweep([
			...emitAddress(locals.target, locals.lane),
			...emitAddress(locals.target, locals.lane),
			...emitLoad(),
			...emitGet(locals.splat),
			...emitSimd(WASM_SIMD.div),
			...emitStore(),
		]),
	]
}

/**
 * Emits the byte address of the current item's head in a row-major activation: `base + ((token *
 * width + index * head) << 2)`.
 *
 * @param base - The local that holds the activation's byte address
 * @param width - The local that holds the activation's row width, in elements
 *
 * @example
 * ```ts
 * emitPointer(ATTEND_LOCALS.queries, ATTEND_LOCALS.projection).at(-1) // 0x6a, i32.add
 * ```
 */
export function emitPointer(base: number, width: number): readonly number[] {
	const { token, index, head } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32Shl } = WASM_OPCODES
	return [
		...emitGet(base),
		...emitGet(token),
		...emitGet(width),
		i32Mul,
		...emitGet(index),
		...emitGet(head),
		i32Mul,
		i32Add,
		...emitConstant(2),
		i32Shl,
		i32Add,
	]
}

/**
 * Emits the byte address of the current item's key-value group within the first cache row: `base +
 * ((group * head) << 2)`.
 *
 * @example
 * ```ts
 * emitGroupRow(ATTEND_LOCALS.keys).at(-1) // 0x6a, i32.add
 * ```
 */
export function emitGroupRow(base: number): readonly number[] {
	const { group, head } = ATTEND_LOCALS
	const { i32Mul, i32Add, i32Shl } = WASM_OPCODES
	return [
		...emitGet(base),
		...emitGet(group),
		...emitGet(head),
		i32Mul,
		...emitConstant(2),
		i32Shl,
		i32Add,
	]
}

/**
 * Emits a loop that runs a body once per four lanes of the current head, with the `lane` local
 * holding the byte offset from 0 up to the head's width.
 *
 * @example
 * ```ts
 * emitSweep([]).slice(0, 2) // [0x41, 0], the lane's reset
 * ```
 */
export function emitSweep(body: readonly number[]): readonly number[] {
	const { lane, width } = ATTEND_LOCALS
	return [
		...emitConstant(0),
		...emitSet(lane),
		...emitLoop(
			[...emitGet(lane), ...emitGet(width), WASM_OPCODES.i32GeS],
			[...body, ...emitIncrement(lane, 16)],
		),
	]
}

/**
 * Emits one position's step of the attention sum: its score, its softmax weight, the weight added
 * to the mass, and the weighted value row added to the output row.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitPosition(true).length > 0 // true
 * ```
 */
export function emitPosition(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	return [
		...emitDot(strict),
		...emitGet(locals.score),
		opcodes.f64PromoteF32,
		...emitGet(locals.peak),
		opcodes.f64PromoteF32,
		opcodes.f64Sub,
		opcodes.call,
		strict ? 2 : 0,
		...emitSet(locals.weight),
		...emitGet(locals.mass),
		...emitGet(locals.weight),
		opcodes.f64Add,
		...emitSet(locals.mass),
		...emitGet(locals.weight),
		opcodes.f32DemoteF64,
		...emitSimd(WASM_SIMD.splat),
		...emitSet(locals.splat),
		...emitGet(locals.value),
		...emitGet(locals.position),
		...emitGet(locals.stride),
		opcodes.i32Mul,
		opcodes.i32Add,
		...emitSet(locals.address),
		...emitSweep([
			...emitAddress(locals.target, locals.lane),
			...emitMultiplyAdd(
				strict,
				emitGet(locals.splat),
				[...emitAddress(locals.address, locals.lane), ...emitLoad()],
				[...emitAddress(locals.target, locals.lane), ...emitLoad()],
			),
			...emitStore(),
		]),
	]
}

/**
 * Emits the whole body of the kernel's `attend` function, length-prefixed.
 *
 * @remarks
 * The function computes causal grouped-query attention for items `[start, end)`, where an item is
 * `token * heads + index`. Each item's query head reads its key-value group `index / ratio` at
 * positions 0 to `past + token`, takes the peak of the scaled `f32` scores, then sums the values
 * weighted by the exponential of each score less the peak, in `f64`, and divides the output row by
 * that mass. It recomputes each score rather than storing it, so it needs no scratch memory. The
 * head width must be a multiple of 4.
 *
 * @param strict - If `true`, multiplies and adds separately and calls the arithmetic exponential; if
 * `false`, uses the relaxed fused form and calls the imported `Math.exp`
 *
 * @example
 * ```ts
 * emitAttend(true).length > 0 // true
 * ```
 */
export function emitAttend(strict: boolean): readonly number[] {
	const locals = ATTEND_LOCALS
	const opcodes = WASM_OPCODES
	const declarations = encodeVector([
		[14, WASM_TYPES.i32],
		[3, WASM_TYPES.f32],
		[2, WASM_TYPES.f64],
		[2, WASM_TYPES.v128],
	])
	const prologue = [
		...emitGet(locals.head),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.width),
		...emitGet(locals.span),
		...emitConstant(2),
		opcodes.i32Shl,
		...emitSet(locals.stride),
		opcodes.f64Const,
		...encodeFloat64(1),
		...emitGet(locals.head),
		opcodes.f64ConvertI32U,
		opcodes.f64Sqrt,
		opcodes.f64Div,
		opcodes.f32DemoteF64,
		...emitSet(locals.scale),
		...emitGet(locals.start),
		...emitSet(locals.item),
	]
	const items = emitLoop(
		[...emitGet(locals.item), ...emitGet(locals.end), opcodes.i32GeS],
		[...emitItem(strict), ...emitIncrement(locals.item, 1)],
	)
	const body = [...declarations, ...prologue, ...items, opcodes.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits the exact power of two whose `i32` exponent the given instructions leave on the stack, as
 * an `f64`.
 *
 * @remarks
 * It builds the bits `(exponent + 1023) << 52`, which hold the power exactly for every exponent from
 * -1022 to 1023.
 *
 * @example
 * ```ts
 * emitPower(emitConstant(0)).at(-1) // 0xbf, f64.reinterpret_i64
 * ```
 */
export function emitPower(exponent: readonly number[]): readonly number[] {
	const { i32Add, i64ExtendI32S, i64Const, i64Shl, f64ReinterpretI64 } = WASM_OPCODES
	return [
		...exponent,
		...emitConstant(EXPONENTIAL_LARGEST),
		i32Add,
		i64ExtendI32S,
		i64Const,
		...encodeSigned(52),
		i64Shl,
		f64ReinterpretI64,
	]
}

/**
 * Emits the whole body of the kernel's `exponentiate` function, length-prefixed: the arithmetic
 * exponential `exponentiate` computes, operation for operation.
 *
 * @example
 * ```ts
 * emitExponentiate().length > 0 // true
 * ```
 */
export function emitExponentiate(): readonly number[] {
	const { value, whole, rest, polynomial, exponent } = EXPONENTIAL_LOCALS
	const opcodes = WASM_OPCODES
	const { empty } = WASM_TYPES
	const declarations = encodeVector([
		[3, WASM_TYPES.f64],
		[1, WASM_TYPES.i32],
	])
	const degree = EXPONENTIAL_TAYLOR.length - 1
	const horner = EXPONENTIAL_TAYLOR.slice(0, degree)
		.toReversed()
		.flatMap((coefficient) => [
			...emitGet(rest),
			opcodes.f64Mul,
			...emitFloat64(coefficient),
			opcodes.f64Add,
		])
	const code = [
		...emitGet(value),
		...emitGet(value),
		opcodes.f64Ne,
		opcodes.if,
		empty,
		...emitGet(value),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_OVERFLOW),
		opcodes.f64Gt,
		opcodes.if,
		empty,
		...emitFloat64(Number.POSITIVE_INFINITY),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_UNDERFLOW),
		opcodes.f64Lt,
		opcodes.if,
		empty,
		...emitFloat64(0),
		opcodes.return,
		opcodes.end,
		...emitGet(value),
		...emitFloat64(EXPONENTIAL_LOG2E),
		opcodes.f64Mul,
		...emitFloat64(0.5),
		opcodes.f64Add,
		opcodes.f64Floor,
		...emitSet(whole),
		...emitGet(value),
		...emitGet(whole),
		...emitFloat64(EXPONENTIAL_LN2_HIGH),
		opcodes.f64Mul,
		opcodes.f64Sub,
		...emitGet(whole),
		...emitFloat64(EXPONENTIAL_LN2_LOW),
		opcodes.f64Mul,
		opcodes.f64Sub,
		...emitSet(rest),
		...emitFloat64(EXPONENTIAL_TAYLOR[degree] ?? Number.NaN),
		...horner,
		...emitSet(polynomial),
		...emitGet(whole),
		opcodes.i32TruncF64S,
		...emitSet(exponent),
		...emitGet(exponent),
		...emitConstant(EXPONENTIAL_LARGEST),
		opcodes.i32GtS,
		opcodes.if,
		empty,
		...emitGet(polynomial),
		...emitFloat64(2),
		opcodes.f64Mul,
		...emitPower(emitConstant(EXPONENTIAL_LARGEST)),
		opcodes.f64Mul,
		opcodes.return,
		opcodes.end,
		...emitGet(exponent),
		...emitConstant(EXPONENTIAL_SMALLEST),
		opcodes.i32LtS,
		opcodes.if,
		empty,
		...emitGet(polynomial),
		...emitPower(emitOffset(exponent, EXPONENTIAL_RESCUE)),
		opcodes.f64Mul,
		...emitPower(emitConstant(-EXPONENTIAL_RESCUE)),
		opcodes.f64Mul,
		opcodes.return,
		opcodes.end,
		...emitGet(polynomial),
		...emitPower(emitGet(exponent)),
		opcodes.f64Mul,
	]
	const body = [...declarations, ...code, opcodes.end]
	return [...encodeUnsigned(body.length), ...body]
}

/**
 * Emits `f64.const` of one number.
 *
 * @example
 * ```ts
 * emitFloat64(1) // [0x44, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f]
 * ```
 */
export function emitFloat64(value: number): readonly number[] {
	return [WASM_OPCODES.f64Const, ...encodeFloat64(value)]
}

/**
 * Builds the bytes of the kernel module, whose `multiply`, `attend`, and `exponentiate` exports run
 * over the memory it imports as `env.memory`.
 *
 * @remarks
 * `multiply(weights, input, output, rows, columns, count, reach, start, end)` and
 * `attend(queries, keys, values, output, past, heads, ratio, head, projection, span, dimension,
 * start, end)` take byte addresses into the memory and run one share; `buildMultiplyArguments` and
 * `buildAttendArguments` resolve every argument but the share. The strict build uses no relaxed
 * operation and exports its own arithmetic `exponentiate`, which matches `exponentiate` bit for bit.
 * The fast build uses `f32x4.relaxed_madd`, imports `env.exp`, which every caller supplies as
 * `Math.exp`, and exports that import as `exponentiate`. A shared build imports a shared memory with
 * a maximum of `KERNEL_PAGES`; a private build imports an unshared memory of any size. No toolchain
 * runs: TypeScript writes every byte.
 *
 * @param strict - If `true`, builds the strict mode; if `false`, the fast mode
 * @param shared - If `true`, imports a shared memory; if `false`, an unshared one
 * @returns The module's bytes, which `WebAssembly.validate` accepts on a host with SIMD, and for the
 * fast mode relaxed SIMD
 *
 * @example
 * ```ts
 * WebAssembly.validate(buildKernel(true, false)) // true
 * ```
 */
export function buildKernel(strict: boolean, shared: boolean): Uint8Array<ArrayBuffer> {
	const { i32, f64, function: form } = WASM_TYPES
	const types = encodeVector([
		[form, ...encodeVector(Array.from({ length: 9 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector(Array.from({ length: 13 }, () => [i32])), ...encodeVector([])],
		[form, ...encodeVector([[f64]]), ...encodeVector([[f64]])],
	])
	const limits = shared
		? [0x03, ...encodeUnsigned(0), ...encodeUnsigned(KERNEL_PAGES)]
		: [0x00, ...encodeUnsigned(0)]
	const memory = [...encodeName('env'), ...encodeName('memory'), 0x02, ...limits]
	const exponential = [...encodeName('env'), ...encodeName('exp'), 0x00, ...encodeUnsigned(2)]
	const first = strict ? 0 : 1
	const exports = encodeVector([
		[...encodeName('multiply'), 0x00, ...encodeUnsigned(first)],
		[...encodeName('attend'), 0x00, ...encodeUnsigned(first + 1)],
		[...encodeName('exponentiate'), 0x00, ...encodeUnsigned(strict ? 2 : 0)],
	])
	const bodies = strict
		? [emitMultiply(true), emitAttend(true), emitExponentiate()]
		: [emitMultiply(false), emitAttend(false)]
	return new Uint8Array([
		0x00,
		0x61,
		0x73,
		0x6d,
		0x01,
		0x00,
		0x00,
		0x00,
		...encodeSection(1, types),
		...encodeSection(2, encodeVector(strict ? [memory] : [memory, exponential])),
		...encodeSection(3, encodeVector(strict ? [[0], [1], [2]] : [[0], [1]])),
		...encodeSection(7, exports),
		...encodeSection(10, encodeVector(bodies)),
	])
}

/**
 * Returns the exact power of two of an integer exponent from -1074 to 1023.
 *
 * @example
 * ```ts
 * computePower(-1) // 0.5
 * ```
 */
export function computePower(exponent: number): number {
	return EXPONENTIAL_POWERS[exponent + EXPONENTIAL_SUBNORMAL] ?? Number.NaN
}

/**
 * Computes e raised to a number from arithmetic alone, with the same bits on every host.
 *
 * @remarks
 * It splits the argument into a whole binary exponent `k`, rounded from `value / ln 2`, and a rest
 * `r = value - k ln 2` in fdlibm's two-part reduction, so `|r| <= ln 2 / 2`. It evaluates e^r by its
 * degree-13 Taylor polynomial in Horner form and scales by the exact power 2^k, carrying a
 * subnormal result through two exact steps. No host transcendental runs. The P2 probe read its error
 * against `Math.exp` at 2.2e-16 or less. NaN returns NaN, an argument above `EXPONENTIAL_OVERFLOW`
 * returns `Infinity`, and one below `EXPONENTIAL_UNDERFLOW` returns 0.
 *
 * @example
 * ```ts
 * exponentiate(0) // 1
 * Math.abs(exponentiate(1) - Math.E) < 1e-15 // true
 * ```
 */
export function exponentiate(value: number): number {
	if (Number.isNaN(value)) return value
	if (value > EXPONENTIAL_OVERFLOW) return Number.POSITIVE_INFINITY
	if (value < EXPONENTIAL_UNDERFLOW) return 0
	const whole = Math.floor(value * EXPONENTIAL_LOG2E + 0.5)
	const rest = value - whole * EXPONENTIAL_LN2_HIGH - whole * EXPONENTIAL_LN2_LOW
	const degree = EXPONENTIAL_TAYLOR.length - 1
	let polynomial = EXPONENTIAL_TAYLOR[degree] ?? Number.NaN
	for (let index = degree - 1; index >= 0; index -= 1) {
		polynomial = polynomial * rest + (EXPONENTIAL_TAYLOR[index] ?? Number.NaN)
	}
	if (whole > EXPONENTIAL_LARGEST) return polynomial * 2 * computePower(EXPONENTIAL_LARGEST)
	if (whole < EXPONENTIAL_SMALLEST) {
		return polynomial * computePower(whole + EXPONENTIAL_RESCUE) * computePower(-EXPONENTIAL_RESCUE)
	}
	return polynomial * computePower(whole)
}

/**
 * Runs the TypeScript reference matrix multiply over a share of weight rows, writing each result
 * into the WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `multiply` export, and the kernel where the host refuses
 * SIMD. It takes the export's arguments: byte addresses into the memory, then `rows`, `columns`,
 * `count`, `reach`, and the share's `[start, end)` rows. It writes `output[t * rows + r]`, the sum
 * over the first `reach` columns of `weight[r, c] * input[t, c]`, accumulated in double precision
 * and stored in single precision.
 *
 * @example
 * ```ts
 * multiplyRows(memory, ...buildMultiplyArguments(context, command), 0, command.rows)
 * ```
 */
export function multiplyRows(
	memory: WebAssembly.Memory,
	weights: number,
	input: number,
	output: number,
	rows: number,
	columns: number,
	count: number,
	reach: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const matrix = weights / 4
	const source = input / 4
	const target = output / 4
	for (let token = 0; token < count; token += 1) {
		const vector = source + token * columns
		for (let row = start; row < end; row += 1) {
			const offset = matrix + row * columns
			let sum = 0
			for (let column = 0; column < reach; column += 1) {
				sum += (view[offset + column] ?? 0) * (view[vector + column] ?? 0)
			}
			view[target + token * rows + row] = sum
		}
	}
}

/**
 * Runs the TypeScript reference causal attention over a share of items, writing each output row
 * into the WebAssembly memory.
 *
 * @remarks
 * The exactness oracle of the WebAssembly `attend` export, and the kernel where the host refuses
 * SIMD. It takes the export's arguments: byte addresses of the query rows, the layer's key and value
 * rows, and the output rows, then `past`, `heads`, `ratio`, `head`, `projection`, `span`,
 * `dimension`, and the share's `[start, end)` items, where an item is `token * heads + index`. Each
 * item's query head attends its key-value group `index / ratio` at positions 0 to `past + token`,
 * in double precision. The strict mode exponentiates through `exponentiate`, and the fast mode
 * through `Math.exp`.
 *
 * @param strict - If `true`, uses the arithmetic exponential; if `false`, `Math.exp`
 *
 * @example
 * ```ts
 * attendRows(memory, true, ...buildAttendArguments(context, command), 0, command.count * 9)
 * ```
 */
export function attendRows(
	memory: WebAssembly.Memory,
	strict: boolean,
	queries: number,
	keys: number,
	values: number,
	output: number,
	past: number,
	heads: number,
	ratio: number,
	head: number,
	projection: number,
	span: number,
	dimension: number,
	start: number,
	end: number,
): void {
	const view = new Float32Array(memory.buffer)
	const scale = 1 / Math.sqrt(head)
	for (let item = start; item < end; item += 1) {
		const token = Math.floor(item / heads)
		const index = item - token * heads
		const group = Math.floor(index / ratio)
		const query = queries / 4 + token * projection + index * head
		const key = keys / 4 + group * head
		const value = values / 4 + group * head
		const target = output / 4 + token * dimension + index * head
		const scores = new Float64Array(past + token + 1)
		for (let position = 0; position < scores.length; position += 1) {
			const row = key + position * span
			let dot = 0
			for (let lane = 0; lane < head; lane += 1) {
				dot += (view[query + lane] ?? 0) * (view[row + lane] ?? 0)
			}
			scores[position] = dot * scale
		}
		const peak = scores.reduce((most, score) => Math.max(most, score), Number.NEGATIVE_INFINITY)
		const weights = scores.map((score) =>
			strict ? exponentiate(score - peak) : Math.exp(score - peak),
		)
		const mass = weights.reduce((total, weight) => total + weight, 0)
		for (let lane = 0; lane < head; lane += 1) {
			const column = value + lane
			let sum = 0
			for (let position = 0; position < weights.length; position += 1) {
				sum += (weights[position] ?? 0) * (view[column + position * span] ?? 0)
			}
			view[target + lane] = sum / mass
		}
	}
}

/**
 * Computes the width of one attention head: the residual width over the query heads.
 *
 * @example
 * ```ts
 * computeHead({ ...architecture, dimension: 576, queries: 9 }) // 64
 * ```
 */
export function computeHead(architecture: Architecture): number {
	return architecture.dimension / architecture.queries
}

/**
 * Computes the width of one row of the fused query, key, and value projection.
 *
 * @example
 * ```ts
 * computeProjection({ ...architecture, dimension: 576, queries: 9, groups: 3 }) // 960
 * ```
 */
export function computeProjection(architecture: Architecture): number {
	return architecture.dimension + 2 * architecture.groups * computeHead(architecture)
}

/**
 * Computes the number of weight elements a Llama-style decoder holds, however a forward arranges
 * them.
 *
 * @remarks
 * The embedding holds `vocabulary * dimension`. Each block holds two norm gains, the fused
 * projection, the output projection, and the gate, up, and down matrices of its feed-forward block.
 * The final norm holds one gain.
 *
 * @example
 * ```ts
 * computeWeightLength(smollm) // 134515008, for SmolLM2-135M's shape
 * ```
 */
export function computeWeightLength(architecture: Architecture): number {
	const { dimension, layers, width, vocabulary } = architecture
	const block =
		2 * dimension +
		computeProjection(architecture) * dimension +
		dimension * dimension +
		3 * width * dimension
	return vocabulary * dimension + layers * block + dimension
}

/**
 * Rounds an element offset up to the next multiple of `MEMORY_ALIGNMENT`.
 *
 * @example
 * ```ts
 * alignOffset(17) // 32
 * ```
 */
export function alignOffset(offset: number): number {
	return Math.ceil(offset / MEMORY_ALIGNMENT) * MEMORY_ALIGNMENT
}

/**
 * Computes the element offset of the key-value cache in the kernel memory.
 *
 * @remarks
 * The kernel memory holds three regions, each aligned to `MEMORY_ALIGNMENT` elements: the weights
 * from element 0, which `MultiplyCommand.weight` offsets; then the cache; then the activations,
 * which `MultiplyCommand.input` and `MultiplyCommand.output` offset. The cache holds, for each
 * layer, `limit` key rows, then `limit` value rows, each row `groups * head` elements wide.
 *
 * @example
 * ```ts
 * computeCacheOffset(architecture) === alignOffset(computeWeightLength(architecture)) // true
 * ```
 */
export function computeCacheOffset(architecture: Architecture): number {
	return alignOffset(computeWeightLength(architecture))
}

/**
 * Computes the element offset of the activations in the kernel memory.
 *
 * @remarks
 * The activations follow the cache. The executor's `attend` reads the fused projection rows from
 * activation element 0, `limit` rows of `computeProjection` elements, and writes its output rows
 * from activation element `limit * computeProjection`, `limit` rows of `dimension` elements. A
 * forward places its other activation rows after those, and sizes the memory to hold them.
 *
 * @example
 * ```ts
 * computeActivationOffset(smollm, 128) // 135989568, for SmolLM2-135M's shape
 * ```
 */
export function computeActivationOffset(architecture: Architecture, limit: number): number {
	const span = architecture.groups * computeHead(architecture)
	return alignOffset(computeCacheOffset(architecture) + 2 * architecture.layers * limit * span)
}

/**
 * Computes where one thread's share of a range starts, in whole bands, so that each thread holds an
 * equal number of bands give or take one.
 *
 * @remarks
 * Thread `index` holds `[computeShare(total, index, size, band), computeShare(total, index + 1,
 * size, band))`. The share of `index === size` is `total`, so the shares cover the range exactly. A
 * share may be empty when the range holds fewer bands than there are threads.
 *
 * @param total - The length of the range
 * @param index - The thread, from 0 to `size`
 * @param size - The number of threads
 * @param band - The unit each share holds a whole number of, except the range's last
 *
 * @example
 * ```ts
 * [0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 2)) // [0, 2, 4, 6, 10]
 * ```
 */
export function computeShare(total: number, index: number, size: number, band: number): number {
	return Math.min(total, band * Math.floor((index * Math.ceil(total / band)) / size))
}

/**
 * Checks whether a value is a safe integer at least as large as a floor.
 *
 * @example
 * ```ts
 * matchesCount(3, 1) // true
 * matchesCount(1.5, 1) // false
 * ```
 */
export function matchesCount(value: number, floor: number): boolean {
	return Number.isSafeInteger(value) && value >= floor
}

/**
 * Refuses an executor context the kernels cannot run, with the `ARGUMENT` code.
 *
 * @remarks
 * The architecture's counts and the limit must be positive integers, the query heads must divide
 * the dimension, and the key-value heads must divide the query heads. With a compiled module, the
 * head width must be a multiple of 4. The memory must hold the weights, the cache, and the
 * activation rows the executor's `attend` reads and writes.
 *
 * @example
 * ```ts
 * checkContext({ ...context, limit: 0 }) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkContext(context: ExecutorContext): void {
	const { architecture, limit, memory, module } = context
	const { dimension, layers, queries, groups, width, vocabulary } = architecture
	const counts = { dimension, layers, queries, groups, width, vocabulary, limit }
	const invalid = Object.entries(counts).filter(([, count]) => !matchesCount(count, 1))
	if (invalid.length > 0) {
		throw new LearnError(
			`The executor context needs positive integers; ${invalid.map(([key]) => key).join(', ')} is not one.`,
			{ code: 'ARGUMENT', context: counts },
		)
	}
	if (dimension % queries !== 0 || queries % groups !== 0) {
		throw new LearnError(
			`The architecture needs its ${queries} query heads to divide its dimension of ${dimension} and its ${groups} key-value heads to divide its query heads.`,
			{ code: 'ARGUMENT', context: { dimension, queries, groups } },
		)
	}
	const head = computeHead(architecture)
	if (module !== undefined && head % 4 !== 0) {
		throw new LearnError(
			`The SIMD kernel steps four lanes at a time; a head width of ${head} is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { head } },
		)
	}
	const needed =
		(computeActivationOffset(architecture, limit) +
			limit * (computeProjection(architecture) + dimension)) *
		4
	if (memory.buffer.byteLength < needed) {
		throw new LearnError(
			`The memory holds ${memory.buffer.byteLength} bytes; the weights, the cache, and the attention rows need at least ${needed}.`,
			{ code: 'ARGUMENT', context: { bytes: memory.buffer.byteLength, needed } },
		)
	}
}

/**
 * Refuses a share that is not a range of whole units within `[0, total]`, with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * checkRange(2, 1, 4) // throws a LearnError with the ARGUMENT code
 * ```
 */
export function checkRange(start: number, end: number, total: number): void {
	if (!matchesCount(start, 0) || !matchesCount(end, start) || end > total) {
		throw new LearnError(
			`A share runs from ${start} to ${end}; it needs whole bounds with 0 <= start <= end <= ${total}.`,
			{ code: 'ARGUMENT', context: { start, end, total } },
		)
	}
}

/**
 * Refuses work whose signal has already aborted, with the `ABORT` code and the signal's reason as
 * its cause.
 *
 * @param signal - The caller's signal, or undefined when the call cannot be cancelled
 * @param subject - What the signal cancelled, named in the message
 *
 * @example
 * ```ts
 * checkSignal(AbortSignal.abort(), 'The start') // throws a LearnError with the ABORT code
 * ```
 */
export function checkSignal(signal: AbortSignal | undefined, subject: string): void {
	if (signal?.aborted === true) {
		throw new LearnError(`${subject} was aborted.`, { code: 'ABORT', cause: signal.reason })
	}
}

/**
 * Builds the `multiply` export's arguments for a command, every one but the share, refusing a
 * command the memory cannot hold with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the weight, input, and output byte addresses, then `rows`, `columns`, `count`, and a
 * `reach` of `columns`. The weight offset counts from the weights, and the input and output offsets
 * count from the activations. With a compiled module, `columns` must be a multiple of 4.
 *
 * @example
 * ```ts
 * buildMultiplyArguments(context, { weight: 0, rows: 2, columns: 4, input: 0, output: 4, count: 1 })
 * ```
 */
export function buildMultiplyArguments(
	context: ExecutorContext,
	command: MultiplyCommand,
): readonly [number, number, number, number, number, number, number] {
	const { weight, rows, columns, input, output, count } = command
	const { architecture, limit, memory, module } = context
	if (
		![rows, columns, count].every((size) => matchesCount(size, 1)) ||
		![weight, input, output].every((offset) => matchesCount(offset, 0))
	) {
		throw new LearnError(
			'A multiply needs positive integer rows, columns, and count, and non-negative integer offsets.',
			{ code: 'ARGUMENT', context: { weight, rows, columns, input, output, count } },
		)
	}
	if (module !== undefined && columns % 4 !== 0) {
		throw new LearnError(
			`The SIMD kernel reduces four columns at a time; ${columns} columns is not a multiple of 4.`,
			{ code: 'ARGUMENT', context: { columns } },
		)
	}
	const cache = computeCacheOffset(architecture)
	const activations = computeActivationOffset(architecture, limit)
	const length = memory.buffer.byteLength / 4
	if (
		weight + rows * columns > cache ||
		activations + input + count * columns > length ||
		activations + output + count * rows > length
	) {
		throw new LearnError(
			'A multiply reaches past its region: the weight matrix must end within the weights, and the input and output rows within the memory.',
			{ code: 'ARGUMENT', context: { weight, rows, columns, input, output, count, length } },
		)
	}
	return [
		weight * 4,
		(activations + input) * 4,
		(activations + output) * 4,
		rows,
		columns,
		count,
		columns,
	]
}

/**
 * Builds the `attend` export's arguments for a command, every one but the share, refusing a command
 * outside the context's layers and limit with the `ARGUMENT` code.
 *
 * @remarks
 * It returns the byte addresses of the projection rows, the layer's key rows, its value rows, and
 * the output rows, then `past`, the query heads, the query heads per key-value head, the head
 * width, the projection width, the cache row width, and the dimension. The pass covers `count *
 * architecture.queries` items.
 *
 * @example
 * ```ts
 * buildAttendArguments(context, { layer: 0, count: 2, past: 0 })[4] // 0, the past
 * ```
 */
export function buildAttendArguments(
	context: ExecutorContext,
	command: AttendCommand,
): readonly [
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
	number,
] {
	const { layer, count, past } = command
	const { architecture, limit } = context
	if (
		!matchesCount(layer, 0) ||
		layer >= architecture.layers ||
		!matchesCount(count, 1) ||
		!matchesCount(past, 0) ||
		past + count > limit
	) {
		throw new LearnError(
			`An attention pass needs a layer below ${architecture.layers}, a positive count, and a past whose sum with the count is at most the limit of ${limit}.`,
			{ code: 'ARGUMENT', context: { layer, count, past, limit } },
		)
	}
	const head = computeHead(architecture)
	const span = architecture.groups * head
	const projection = computeProjection(architecture)
	const activations = computeActivationOffset(architecture, limit)
	const keys = computeCacheOffset(architecture) + 2 * layer * limit * span
	return [
		activations * 4,
		keys * 4,
		(keys + limit * span) * 4,
		(activations + limit * projection) * 4,
		past,
		architecture.queries,
		architecture.queries / architecture.groups,
		head,
		projection,
		span,
		architecture.dimension,
	]
}

/**
 * Reads one function export of a kernel instance, refusing a missing one with the `ARGUMENT` code.
 *
 * @example
 * ```ts
 * readExport(instance, 'multiply')(...values, 0, rows)
 * ```
 */
export function readExport(instance: WebAssembly.Instance, name: string): AnyFunction {
	const value: unknown = instance.exports[name]
	if (!isFunction(value)) {
		throw new LearnError(`The kernel module exports no function named ${JSON.stringify(name)}.`, {
			code: 'ARGUMENT',
			context: { name },
		})
	}
	return value
}

/**
 * Resolves a thread host's size from its option and the host's logical processors, refusing a size
 * that is not a positive integer with the `ARGUMENT` code.
 *
 * @param size - The `ThreadHostOptions.size` option, or undefined for the default
 * @param processors - The host's logical processors; a value that is not a positive integer counts
 * as 1
 * @returns The option when given; otherwise one fewer than the processors, and at least 1
 *
 * @example
 * ```ts
 * resolveThreadSize(undefined, 16) // 15
 * ```
 */
export function resolveThreadSize(size: number | undefined, processors: number): number {
	if (size === undefined) return matchesCount(processors, 2) ? processors - 1 : 1
	if (!matchesCount(size, 1)) {
		throw new LearnError(`A thread host needs a positive integer size; ${size} is not one.`, {
			code: 'ARGUMENT',
			context: { size },
		})
	}
	return size
}

/**
 * Checks whether a worker's reply reports it ready.
 *
 * @returns True if the reply is a record whose `ready` member is `true`; false otherwise
 *
 * @example
 * ```ts
 * matchesReady({ ready: true }) // true
 * matchesReady({ error: 'LinkError' }) // false
 * ```
 */
export function matchesReady(reply: unknown): boolean {
	return isRecord(reply) && reply['ready'] === true
}

/**
 * Renders the reason a worker's reply gives for failing to start, capped at 500 characters.
 *
 * @example
 * ```ts
 * renderThreadFault({ error: 'LinkError: memory import' }) // 'LinkError: memory import'
 * renderThreadFault(7) // 'an unreadable reply'
 * ```
 */
export function renderThreadFault(reply: unknown): string {
	return isRecord(reply) && typeof reply['error'] === 'string'
		? reply['error'].slice(0, 500)
		: 'an unreadable reply'
}

/**
 * Wraps a failure of a thread host's start in a learn error: an `ABORT` when the caller's signal
 * aborted, and a `THREAD` otherwise.
 *
 * @remarks
 * A learn error passes through unchanged. Any other failure becomes the error's cause.
 *
 * @param error - The failure the start caught
 * @param signal - The caller's signal, or undefined when the start could not be cancelled
 *
 * @example
 * ```ts
 * wrapThreadError(new Error('exit 1'), undefined).code // 'THREAD'
 * ```
 */
export function wrapThreadError(error: unknown, signal: AbortSignal | undefined): LearnError {
	if (isLearnError(error)) return error
	if (signal?.aborted === true) {
		return new LearnError('The thread start was aborted.', { code: 'ABORT', cause: signal.reason })
	}
	return new LearnError('A worker thread failed to start.', { code: 'THREAD', cause: error })
}
