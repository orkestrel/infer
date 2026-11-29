// The nearest-level rule of the decoder check, and the kernel arm.
//
// The quantizer's last pass (ggml-quants.c, quantize_row_q4_K_ref and _impl, quantize_row_q6_K_ref
// and _impl) rounds each source weight to the nearest level under the scales it stored, so a correct
// decode sits within half a step of the reference. quantize_row_q8_0_ref and quantize_row_q5_0_ref
// round against the unrounded scale, which they then store in half precision, so those formats add an
// allowance for the scale's rounding. This file reads each block's steps and codes from the bytes in
// the order llama.cpp's structs and `get_scale_min_k4` give them, apart from learn's decoders, and
// judges the values learn's `widenTensor` decodes.
import type { Architecture, GGUFTensor, MultiplyCommand } from '@src/core'
import {
	ACTIVATION_FORMATS,
	GGUF_BLOCKS,
	Kernel,
	MEMORY_PAGE,
	buildQuantizeArguments,
	compileKernel,
	computeMemoryLayout,
	computeTensorBytes,
	widenTensor,
} from '@src/core'

/** Names a block format the rule reads. */
export type DecodeFormat = 'Q4_K' | 'Q5_0' | 'Q6_K' | 'Q8_0'

/** Names a format a reference tensor holds. */
export type ReferenceFormat = 'BF16' | 'F32'

/** Describes how one format's elements sit under their steps. */
export interface DecodeShape {
	/** Holds the elements of one sub-block, the run that shares one step. */
	readonly span: number
	/** Holds the least code, where the quantizer clamps, or undefined where it never clamps low. */
	readonly low: number | undefined
	/** Holds the greatest code, where the quantizer clamps, or undefined where it never clamps high. */
	readonly high: number | undefined
	/** Holds the share of a step the bound adds beyond half a step. */
	readonly allowance: number
	/** Holds the least amount the allowance takes, where the stored scale is a subnormal half. */
	readonly floor: number
}

/**
 * Holds each format's sub-block, clamped end codes, and allowance.
 *
 * The `Q8_0` allowance: that quantizer divides by the unrounded scale `d = amax / 127` and stores
 * `d` rounded to half precision as `h`, with `|h - d| <= |d| / 2048` for a normal half. So
 * `|x - q h| <= |d| / 2 + 127 |d| / 2048 <= |h| (1 / 2 + 255 / 4094)`, about 0.0623 of a step.
 *
 * The `Q5_0` allowance and end: that quantizer divides by the unrounded `d = max / -16`, rounds
 * `x / d + 16.5` down, clamps the code at 15, and stores `d` in half precision, so
 * `|x - q h| <= |d| / 2 + 16 |d| / 2048 <= |h| (1 / 2 + 33 / 4094)`; the value of largest magnitude
 * maps to code -16, so no value clamps low.
 *
 * Each floor: under `2^-14` the half is subnormal and `|h - d|` reaches `2^-25`, so the same sums give
 * `|x - q h| <= |h| / 2 + 2^-26 + qmax 2^-25`, which is `|h| / 2 + (2 qmax + 1) 2^-26`.
 */
export const DECODE_SHAPES: Readonly<Record<DecodeFormat, DecodeShape>> = Object.freeze({
	Q4_K: Object.freeze({ span: 32, low: 0, high: 15, allowance: 0, floor: 0 }),
	Q5_0: Object.freeze({
		span: 32,
		low: undefined,
		high: 15,
		allowance: 33 / 4094,
		floor: 33 * 2 ** -26,
	}),
	Q6_K: Object.freeze({ span: 16, low: -32, high: 31, allowance: 0, floor: 0 }),
	Q8_0: Object.freeze({
		span: 32,
		low: undefined,
		high: undefined,
		allowance: 255 / 4094,
		floor: 255 * 2 ** -26,
	}),
})

/** Holds the unit roundoff of single precision. */
export const SINGLE_ROUNDOFF = 2 ** -24

/** Holds the unit roundoff of double precision. */
export const DOUBLE_ROUNDOFF = 2 ** -53

/** Holds the blocks the rule decodes at a time, which bounds the memory one tensor takes. */
export const DECODE_RUN = 4096

/** Holds what a run of blocks stores: a step and a shift per sub-block, and a code per element. */
export interface DecodeLevels {
	/** Holds each sub-block's signed step, the spacing between neighbouring levels. */
	readonly steps: Float64Array
	/** Holds each sub-block's shift, subtracted from every level; 0 outside `Q4_K`. */
	readonly shifts: Float64Array
	/** Holds each element's stored code. */
	readonly codes: Int8Array
}

/** Holds what the rule read over one sub-block. */
export interface DecodeRead {
	/** Counts the failing elements. */
	readonly failed: number
	/** Counts the elements that pass by the end-level case alone. */
	readonly ends: number
	/** Holds the largest gap over its bound among the elements the end-level case does not reach. */
	readonly ratio: number
	/** Counts the elements whose decoded value is not the stored level rounded once. */
	readonly strays: number
}

/** Holds what the rule read over one run of a tensor's blocks. */
export interface DecodeTally {
	/** Counts the elements read. */
	readonly elements: number
	/** Counts the elements judged against a bound, those of every sub-block with a non-zero step. */
	readonly checked: number
	/** Counts the sub-blocks whose step is zero. */
	readonly zero: number
	/** Counts the zero-step sub-blocks that do not decode to one constant. */
	readonly uneven: number
	/** Counts the elements that pass by the end-level case alone. */
	readonly ends: number
	/** Counts the failing elements. */
	readonly failed: number
	/** Lists the failing blocks, by their index in the tensor, ascending. */
	readonly blocks: readonly number[]
	/** Holds the largest gap over its bound among the elements the end-level case does not reach. */
	readonly ratio: number
	/** Counts the elements whose decoded value is not the stored level rounded once, an observation. */
	readonly strays: number
}

/** Holds what the kernel arm read on one weight row. */
export interface DecodeProduct {
	/** Holds the strict kernel's product. */
	readonly kernel: number
	/** Holds the double-precision product over the decoded row with the kernel's activations. */
	readonly decoded: number
	/** Holds the bound the gap between the two must stay within. */
	readonly bound: number
	/** True if the kernel's product is the decoded product rounded to single precision. */
	readonly exact: boolean
	/** True if the gap is within the bound. */
	readonly passed: boolean
}

/** Checks whether a tensor format is one the rule reads. */
export function isDecodeFormat(value: unknown): value is DecodeFormat {
	return value === 'Q4_K' || value === 'Q5_0' || value === 'Q6_K' || value === 'Q8_0'
}

/** Reads a half-precision value by placing its bits in a single-precision word. */
export function readHalfBits(view: DataView, offset: number): number {
	const bits = view.getUint16(offset, true)
	const sign = bits >>> 15
	const exponent = (bits >>> 10) & 0x1f
	const fraction = bits & 0x3ff
	if (exponent === 0) return (sign === 0 ? 1 : -1) * fraction * 2 ** -24
	const word = new DataView(new ArrayBuffer(4))
	const widened = exponent === 31 ? 255 : exponent + 112
	word.setUint32(0, ((sign << 31) | (widened << 23) | (fraction << 13)) >>> 0)
	return word.getFloat32(0)
}

/**
 * Reads one sub-block's signed step: a `Q4_K` block's `d` times the sub-block's 6-bit scale as
 * `get_scale_min_k4` reads it, a `Q6_K` block's `d` times the sub-block's signed byte, or a `Q5_0`
 * or `Q8_0` block's `d`.
 */
export function readDecodeStep(format: DecodeFormat, view: DataView, sub: number): number {
	if (format === 'Q8_0') return readHalfBits(view, 34 * sub)
	if (format === 'Q5_0') return readHalfBits(view, 22 * sub)
	if (format === 'Q6_K') {
		const start = 210 * Math.floor(sub / 16)
		return readHalfBits(view, start + 208) * view.getInt8(start + 192 + (sub % 16))
	}
	// A Q4_K block: d, dmin, 12 scale bytes from byte 4, then 128 bytes of nibbles.
	const start = 144 * Math.floor(sub / 8)
	const part = sub % 8
	const scale =
		part < 4
			? view.getUint8(start + 4 + part) & 63
			: (view.getUint8(start + 8 + part) & 0xf) | ((view.getUint8(start + part) >> 6) << 4)
	return readHalfBits(view, start) * scale
}

/** Reads one `Q4_K` sub-block's shift: the block's `dmin` times the sub-block's 6-bit minimum. */
export function readDecodeShift(view: DataView, sub: number): number {
	const start = 144 * Math.floor(sub / 8)
	const part = sub % 8
	const minimum =
		part < 4
			? view.getUint8(start + 8 + part) & 63
			: (view.getUint8(start + 8 + part) >> 4) | ((view.getUint8(start + 4 + part) >> 6) << 4)
	return readHalfBits(view, start + 2) * minimum
}

/**
 * Reads one element's code. `Q4_K`: run `r` of 64 elements takes the low nibbles of nibble bytes
 * `32 r` to `32 r + 31` for its first 32 elements and the high nibbles for its last 32. `Q6_K`: in
 * each half of 128 elements, element `32 p + l` takes the low (`p` below 2) or high nibble of byte
 * `32 (p mod 2) + l` of its half's low nibbles and bit pair `p` of byte `l` of its half's high
 * pairs, less 32. `Q5_0`: element `j` of a block of `d`, a 32-bit word of fifth bits, and 16 nibble
 * bytes takes the low (`j` below 16) or high nibble of byte `j mod 16` and bit `j` of the word as its
 * fifth bit, less 16. `Q8_0`: the element's signed byte.
 */
export function readDecodeCode(format: DecodeFormat, view: DataView, index: number): number {
	if (format === 'Q8_0') return view.getInt8(34 * Math.floor(index / 32) + 2 + (index % 32))
	if (format === 'Q5_0') {
		const start = 22 * Math.floor(index / 32)
		const lane = index % 32
		const packed = view.getUint8(start + 6 + (lane % 16))
		const nibble = lane < 16 ? packed & 0xf : packed >> 4
		return (nibble | (((view.getUint32(start + 2, true) >>> lane) & 1) << 4)) - 16
	}
	const within = index % 256
	if (format === 'Q4_K') {
		const start = 144 * Math.floor(index / 256)
		const packed = view.getUint8(start + 16 + 32 * Math.floor(within / 64) + (within % 32))
		return Math.floor(within / 32) % 2 === 0 ? packed & 0xf : packed >> 4
	}
	const start = 210 * Math.floor(index / 256)
	const half = Math.floor(within / 128)
	const part = Math.floor((within % 128) / 32)
	const lane = within % 32
	const packed = view.getUint8(start + 64 * half + 32 * (part % 2) + lane)
	const nibble = part < 2 ? packed & 0xf : packed >> 4
	const pair = (view.getUint8(start + 128 + 32 * half + lane) >> (2 * part)) & 3
	return (nibble | (pair << 4)) - 32
}

/**
 * Reads the steps, shifts, and codes a run of whole blocks stores.
 *
 * @throws Thrown when the bytes hold no block or a part of one.
 */
export function readDecodeLevels(format: DecodeFormat, bytes: Uint8Array): DecodeLevels {
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const blocks = bytes.length / size
	if (!Number.isInteger(blocks) || blocks === 0)
		throw new Error(`Refused: ${bytes.length} bytes are no whole number of ${format} blocks`)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const steps = new Float64Array((blocks * elements) / DECODE_SHAPES[format].span)
	const shifts = new Float64Array(steps.length)
	const codes = new Int8Array(blocks * elements)
	for (let sub = 0; sub < steps.length; sub += 1) {
		steps[sub] = readDecodeStep(format, view, sub)
		shifts[sub] = format === 'Q4_K' ? readDecodeShift(view, sub) : 0
	}
	for (let index = 0; index < codes.length; index += 1) {
		codes[index] = readDecodeCode(format, view, index)
	}
	return { steps, shifts, codes }
}

/**
 * Lists the reference's rounding unit under each of the 256 single-precision exponent fields: the
 * spacing of the reference format at a value of that exponent, at least its subnormal spacing.
 */
export function buildReferenceUnits(precision: ReferenceFormat): Float64Array {
	const mantissa = precision === 'BF16' ? 7 : 23
	return Float64Array.from(
		{ length: 256 },
		(_, field) => 2 ** (Math.max(field - 127, -126) - mantissa),
	)
}

/**
 * Judges one sub-block by the nearest-level rule.
 *
 * An element of a sub-block with a non-zero step passes when `|reference - decoded| <= |step| / 2 +
 * max(allowance |step|, floor) + unit + 2^-23 |shift|`, where `unit` is the reference format's spacing
 * at the reference value. The last term, 0 outside `Q4_K`, covers that quantizer's single-precision
 * `(x + shift) / step`, which can round a value on a level midpoint to the farther level. An element
 * also passes by the end-level case: its code is an end code, the reference lies beyond that end
 * level, on the side away from the other levels, and the decoded value is the end level rounded to
 * single precision. A sub-block with a zero step is judged by one rule alone: all its elements
 * decode to one constant, or every one of them fails.
 *
 * @throws Thrown, refusing a verdict, when a decoded value or a reference value is not finite.
 */
export function judgeDecodeSub(
	format: DecodeFormat,
	levels: DecodeLevels,
	decoded: Float32Array,
	reference: Float32Array,
	units: Float64Array,
	sub: number,
): DecodeRead {
	const { span, low, high, allowance, floor } = DECODE_SHAPES[format]
	const step = levels.steps[sub] ?? Number.NaN
	const shift = levels.shifts[sub] ?? Number.NaN
	const reach =
		Math.abs(step) / 2 +
		Math.max(Math.abs(step) * allowance, floor) +
		2 * SINGLE_ROUNDOFF * Math.abs(shift)
	const words = new Uint32Array(reference.buffer, reference.byteOffset, reference.length)
	const start = sub * span
	{
		let failed = 0
		let passed = 0
		let ratio = 0
		let strays = 0
		let uneven = false
		for (let index = start; index < start + span; index += 1) {
			const value = decoded[index] ?? Number.NaN
			const truth = reference[index] ?? Number.NaN
			if (!Number.isFinite(value) || !Number.isFinite(truth))
				throw new Error(`Refused: element ${index} of a ${format} run is not finite`)
			const code = levels.codes[index] ?? 0
			const level = step * code - shift
			if (value !== Math.fround(level)) strays += 1
			if (step === 0) {
				if (value !== decoded[start]) uneven = true
				continue
			}
			const gap = Math.abs(truth - value)
			const bound = reach + (units[((words[index] ?? 0) >>> 23) & 255] ?? Number.NaN)
			const outward = code === low ? -Math.sign(step) : code === high ? Math.sign(step) : 0
			const beyond = (truth - level) * outward > 0 && value === Math.fround(level)
			if (!beyond && gap > bound) failed += 1
			if (beyond && gap > bound) passed += 1
			if (!beyond && gap / bound > ratio) ratio = gap / bound
		}
		return { failed: uneven ? span : failed, ends: passed, ratio, strays }
	}
}

/**
 * Judges a run of a tensor's blocks by the nearest-level rule, sub-block by sub-block, as
 * `judgeDecodeSub` states.
 *
 * @param first - The tensor's block the run starts at, which the failing blocks count from.
 * @throws Thrown, refusing a verdict, when the run is empty, the counts disagree, or a step, a shift,
 * a decoded value, or a reference value is not finite.
 */
export function judgeDecodeLevels(
	format: DecodeFormat,
	levels: DecodeLevels,
	decoded: Float32Array,
	reference: Float32Array,
	precision: ReferenceFormat,
	first: number,
): DecodeTally {
	const { span } = DECODE_SHAPES[format]
	const count = levels.codes.length
	if (count === 0 || decoded.length !== count || reference.length !== count)
		throw new Error(
			`Refused: ${count} codes, ${decoded.length} decoded values, ${reference.length} references`,
		)
	if (![levels.steps, levels.shifts].every((values) => values.every(Number.isFinite)))
		throw new Error(`Refused: a ${format} step or shift is not finite`)
	const units = buildReferenceUnits(precision)
	const subs = count / span
	const failures = new Uint16Array(subs)
	const passes = new Uint16Array(subs)
	const strayed = new Uint16Array(subs)
	const ratios = new Float64Array(subs)
	for (let sub = 0; sub < subs; sub += 1) {
		const read = judgeDecodeSub(format, levels, decoded, reference, units, sub)
		failures[sub] = read.failed
		passes[sub] = read.ends
		strayed[sub] = read.strays
		ratios[sub] = read.ratio
	}
	const per = GGUF_BLOCKS[format].elements / span
	const zero = levels.steps.reduce((total, step) => total + (step === 0 ? 1 : 0), 0)
	const failing = Array.from(failures.keys()).filter((sub) => (failures[sub] ?? 0) > 0)
	return {
		elements: count,
		checked: count - zero * span,
		zero,
		uneven: failing.filter((sub) => levels.steps[sub] === 0).length,
		ends: passes.reduce((total, value) => total + value, 0),
		failed: failures.reduce((total, value) => total + value, 0),
		blocks: [...new Set(failing.map((sub) => first + Math.floor(sub / per)))],
		ratio: ratios.reduce((peak, value) => Math.max(peak, value), 0),
		strays: strayed.reduce((total, value) => total + value, 0),
	}
}

/** Adds two tallies of one tensor, the second's blocks following the first's. */
export function mergeDecodeTallies(one: DecodeTally, two: DecodeTally): DecodeTally {
	return {
		elements: one.elements + two.elements,
		checked: one.checked + two.checked,
		zero: one.zero + two.zero,
		uneven: one.uneven + two.uneven,
		ends: one.ends + two.ends,
		failed: one.failed + two.failed,
		blocks: [...one.blocks, ...two.blocks],
		ratio: Math.max(one.ratio, two.ratio),
		strays: one.strays + two.strays,
	}
}

/**
 * Reads one tensor by the nearest-level rule, `DECODE_RUN` blocks at a time.
 *
 * @param tensor - The compressed tensor, whose format the rule reads.
 * @param data - The tensor's compressed bytes.
 * @param reference - The reference tensor's bytes, in the same element order.
 * @param precision - The reference's format.
 * @throws Thrown, refusing a verdict, when the format or the byte counts disagree, a run holds a value
 * that is not finite, or no element of the tensor is judged against a bound.
 */
export function readDecodeTensor(
	tensor: GGUFTensor,
	data: Uint8Array,
	reference: Uint8Array,
	precision: ReferenceFormat,
): DecodeTally {
	const { format } = tensor
	if (!isDecodeFormat(format))
		throw new Error(`Refused: ${tensor.name} holds ${format}, which the rule does not read`)
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const width = GGUF_BLOCKS[precision].bytes
	const blocks = data.length / size
	if (data.length !== computeTensorBytes(tensor) || reference.length !== blocks * elements * width)
		throw new Error(`Refused: ${tensor.name}'s bytes and its reference's disagree`)
	if (blocks === 0) throw new Error(`Refused: ${tensor.name} holds no block`)
	const tally = Array.from({ length: Math.ceil(blocks / DECODE_RUN) }, (_, run) => run * DECODE_RUN)
		.map((first) => {
			const last = Math.min(blocks, first + DECODE_RUN)
			const part = data.subarray(first * size, last * size)
			return judgeDecodeLevels(
				format,
				readDecodeLevels(format, part),
				widenTensor(part, format),
				widenTensor(
					reference.subarray(first * elements * width, last * elements * width),
					precision,
				),
				precision,
				first,
			)
		})
		.reduce(mergeDecodeTallies)
	if (tally.checked === 0) throw new Error(`Refused: no element of ${tensor.name} has a step`)
	return tally
}

/**
 * Computes the bound on the kernel arm's gap.
 *
 * The kernel adds, per block and lane, one single-precision term of exact integer sums times the
 * rounded product of the block's scale and the activation's, so each exact part passes through at most
 * `blocks + 4` roundings: at most three in its term, `blocks - 1` in its lane's sum, and two in the
 * reduction. Its error is at most `gamma(blocks + 4) M`, where `M` is the sum over elements of
 * `(|step code| + |shift|) |activation|`. The decoded weights round the stored ones once, within
 * `2^-24 M`, and the double-precision sum adds at most `(columns + 2) 2^-53 M`. Eight subnormal
 * spacings a block bound the underflows.
 */
export function computeDecodeBound(blocks: number, columns: number, magnitude: number): number {
	const roundings = (blocks + 4) * SINGLE_ROUNDOFF
	const relative = roundings / (1 - roundings) + SINGLE_ROUNDOFF + (columns + 2) * DOUBLE_ROUNDOFF
	return relative * magnitude + 8 * blocks * 2 ** -149
}

/**
 * Reads one weight row by the kernel arm: the strict kernel's product against the product over
 * `widenTensor`'s decode of the row, both with the activations the kernel's `quantize` wrote.
 *
 * @param architecture - The file's shape, which sizes the kernel's memory for one token.
 * @param format - The row's format.
 * @param row - The bytes the kernel multiplies, one row of whole blocks.
 * @param input - The activation values before quantizing, one per column.
 * @param decode - The bytes the decoded side reads. Default: `row`. A control passes other bytes.
 * @throws Thrown, refusing a verdict, when the host compiles no strict kernel, the row is empty, or a
 * value is not finite.
 */
export function readDecodeProduct(
	architecture: Architecture,
	format: DecodeFormat,
	row: Uint8Array,
	input: Float32Array,
	decode: Uint8Array = row,
): DecodeProduct {
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const columns = input.length
	const blocks = columns / elements
	if (columns === 0 || row.length !== blocks * size || decode.length !== row.length)
		throw new Error(`Refused: a row of ${columns} ${format} columns takes ${blocks * size} bytes`)
	const module = compileKernel(true, false)
	if (module === undefined) throw new Error('Refused: the host compiles no strict kernel')
	const layout = computeMemoryLayout(architecture, 1)
	const pages = Math.ceil((layout.weights + row.length) / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	new Uint8Array(memory.buffer).set(row, layout.weights)
	const command: MultiplyCommand = {
		weight: layout.weights,
		format,
		rows: 1,
		columns,
		input: 0,
		output: columns,
		stride: 1,
		count: 1,
	}
	const context = { memory, module, strict: true, architecture, limit: 1 }
	const [source, quantized] = buildQuantizeArguments(context, command)
	new Float32Array(memory.buffer).set(input, source / 4)
	const kernel = new Kernel(context)
	kernel.quantize(command)
	kernel.multiply(command, 0, 1)
	const product = new Float32Array(memory.buffer)[source / 4 + columns] ?? Number.NaN
	// A Q5_0 or Q8_0 row's activations are Q8_0 blocks of 32; a Q4_K or Q6_K row's are Q8_K blocks of 256.
	const chunk = ACTIVATION_FORMATS[format] === 'Q8_0' ? 32 : 256
	const view = new DataView(memory.buffer)
	const activations = Float64Array.from(
		{ length: columns },
		(_, index) =>
			view.getInt8(quantized + index) *
			view.getFloat32(quantized + columns + 4 * Math.floor(index / chunk), true),
	)
	const weights = widenTensor(decode, format)
	const levels = readDecodeLevels(format, decode)
	const { span } = DECODE_SHAPES[format]
	const decoded = activations.reduce(
		(sum, activation, index) => sum + (weights[index] ?? Number.NaN) * activation,
		0,
	)
	const magnitude = activations.reduce((sum, activation, index) => {
		const sub = Math.floor(index / span)
		const part =
			Math.abs((levels.steps[sub] ?? Number.NaN) * (levels.codes[index] ?? 0)) +
			Math.abs(levels.shifts[sub] ?? Number.NaN)
		return sum + part * Math.abs(activation)
	}, 0)
	const bound = computeDecodeBound(blocks, columns, magnitude)
	if (![product, decoded, bound].every(Number.isFinite) || magnitude === 0)
		throw new Error('Refused: the kernel arm read a value that is not finite, or an empty product')
	return {
		kernel: product,
		decoded,
		bound,
		exact: product === Math.fround(decoded),
		passed: Math.abs(product - decoded) <= bound,
	}
}
