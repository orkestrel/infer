import type {
	AdapterGroup,
	AdapterSlot,
	AdapterTarget,
	ArchitectureFamily,
	AttentionLayout,
	DeltaLayout,
	GGUFFormat,
	PassProgram,
	SHA256State,
	ThreadProgram,
	VisionPassProgram,
	VisionProgram,
	WeightFormat,
} from './types.js'
import type { WGSLFragment, WGSLProgram, WGSLStruct } from '@orkestrel/wgsl'
import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	WGSL_PLACE,
	WGSL_SUM,
} from '@orkestrel/wgsl'

/**
 * Lists the conditions an infer failure carries.
 *
 * @remarks
 * `ARGUMENT` names a call the contract refuses, such as a state above the admitted limit or a
 * depth past the last layer. `FORMAT` names bytes or source text infer cannot read: model-file
 * bytes with a wrong magic, an unsupported version, encoding, or tensor format, a truncated header,
 * or a missing architecture or tokenizer key; PNG, deflate, or JPEG bytes a decoder refuses, and an
 * image of any other signature; a chat template `@orkestrel/template` refuses; and a tool call a
 * chat format cannot read. `RECORD` names an `orkestrel.*` head record that fails its contract.
 * `BINDING` names a head or a drafter that does not fit its backbone: another base digest, a depth
 * past the last layer, another feature width, or a draft block of another shape; it also names two
 * heads that answer one question signature. `SOURCE` names a byte source that cannot answer a read.
 * `HOST` names a host capability the operation needs and the host lacks, such as
 * `crossOriginIsolated`, `SharedArrayBuffer`, or `crypto.subtle`. `THREAD` names a worker that
 * failed to start, raised, exited, or missed its deadline. `DEVICE` names a graphics device that
 * refused a request, raised a validation or an out-of-memory error, or was lost, and a pass plan the
 * device's limits cannot hold. `UNSUPPORTED`
 * names a call the backbone's forward seam does not run: a verification round, or a generation with
 * a drafter, over a forward that runs no rounds, such as the graphics half, and a generation with a
 * drafter over a forward that runs no prefill. `ABORT` names work the caller's signal cancelled.
 * `DESTROYED` names a call on a destroyed entity.
 *
 * @example
 * ```ts
 * INFER_ERROR_CODES.includes('FORMAT') // true
 * ```
 */
export const INFER_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'FORMAT',
	'RECORD',
	'BINDING',
	'SOURCE',
	'HOST',
	'THREAD',
	'DEVICE',
	'UNSUPPORTED',
	'ABORT',
	'DESTROYED',
] as const)

/**
 * Lists the programs a graphics forward's compute passes run, one per step of the CPU forward.
 *
 * @remarks
 * `PassProgram` names each member's step.
 *
 * @example
 * ```ts
 * PASS_PROGRAMS.includes('recur') // true
 * ```
 */
export const PASS_PROGRAMS = Object.freeze([
	'embed',
	'normalize',
	'multiply',
	'sigmoid',
	'rotate',
	'copy',
	'attend',
	'scale',
	'add',
	'gate',
	'convolve',
	'unit',
	'decay',
	'recur',
	'pool',
	'lora',
	'select',
	'transpose',
	'outer',
	'adamw',
	'route',
	'expert',
	'mixture',
	'factor',
] as const)

/**
 * Lists the metrics a backbone and a batch scheduler report to a `metric` listener.
 *
 * @remarks
 * `InferMetricName` names each member. A `first`, `decode`, `draft`, `restore`, `gap`, or `stall` value is a duration in milliseconds; a `prefill` value is rows per second.
 *
 * @example
 * ```ts
 * INFER_METRICS.includes('first') // true
 * ```
 */
export const INFER_METRICS = Object.freeze([
	'first',
	'prefill',
	'decode',
	'draft',
	'restore',
	'gap',
	'stall',
] as const)

/**
 * Lists the reasons the device chooser refuses a graphics run, in the order it reports them.
 *
 * @remarks
 * `DeviceRefusal` names each member's condition.
 *
 * @example
 * ```ts
 * DEVICE_REFUSALS.includes('fallback') // true
 * ```
 */
export const DEVICE_REFUSALS = Object.freeze(['absent', 'fallback', 'buffer', 'binding'] as const)

/**
 * Lists the hardware tiers a WebGPU adapter reading classifies into.
 *
 * @example
 * ```ts
 * DEVICE_TIERS.includes('discrete') // true
 * ```
 */
export const DEVICE_TIERS = Object.freeze([
	'discrete',
	'integrated',
	'software',
	'unknown',
] as const)

/**
 * Holds the invocations of one workgroup of every pass program but the multiply.
 *
 * @example
 * ```ts
 * PASS_WORKGROUP // 64
 * ```
 */
export const PASS_WORKGROUP = 64

/**
 * Holds the weight rows one workgroup of a multiply's decode entry reduces.
 *
 * @example
 * ```ts
 * PASS_DECODE // 8
 * ```
 */
export const PASS_DECODE = 8

/**
 * Holds the minimum activation row count at which forward and backward matrix multiplies dispatch
 * the 2D `32x32` `var<workgroup>` tiled WGSL GEMM instead of the row-wise `decode` entry.
 *
 * @example
 * ```ts
 * PASS_GEMM_MIN // 4
 * ```
 */
export const PASS_GEMM_MIN = 4

/**
 * Holds the output row and column tile width of the 2D `var<workgroup>` tiled WGSL GEMM kernel.
 *
 * @example
 * ```ts
 * PASS_GEMM_TILE // 32
 * ```
 */
export const PASS_GEMM_TILE = 32

/**
 * Holds the maximum `topK` candidate count served by the GPU two-pass `select` kernel (`512` bytes
 * readback at `64` candidates).
 *
 * @example
 * ```ts
 * PASS_SELECT_LIMIT // 64
 * ```
 */
export const PASS_SELECT_LIMIT = 64

/**
 * Holds the cooperative main-thread slice budget in milliseconds (`16 ms`, one 60 Hz frame) before
 * yielding through `yieldFrame`.
 *
 * @example
 * ```ts
 * FRAME_SLICE_MS // 16
 * ```
 */
export const FRAME_SLICE_MS = 16

/**
 * Holds the weight rows, and the activation rows, one workgroup of a multiply's legacy 64x64 tile
 * entry computes.
 *
 * @example
 * ```ts
 * PASS_TILE // 64
 * ```
 */
export const PASS_TILE = 64

/**
 * Holds the WGSL text the pass programs share: the workgroup index, the byte readers over a `weights`
 * binding of 32-bit words, the half widening, and the workgroup sum.
 *
 * @remarks
 * `place` reads a dispatch's workgroup index from its x and y counts. `bytes` reads a byte, a
 * little-endian 16-bit word, and a signed byte out of `weights`, since storage holds no 8- or 16-bit
 * type. `half` widens a half's bits to single precision by integer operations alone, a subnormal
 * half included, so the widening is exact on every device. `sum` adds one value from each of a
 * workgroup's 64 invocations through `partials` in a tree, behind barriers, and returns the total to
 * every invocation; a caller reaches it from uniform control flow.
 *
 * @example
 * ```ts
 * PASS_FRAGMENTS.half.includes('fn widenHalf(bits: u32) -> f32') // true
 * ```
 */
export const PASS_FRAGMENTS = Object.freeze({
	place: /* wgsl */ `
fn readPlace(place: vec3<u32>, places: vec3<u32>) -> u32 {
	return place.x + place.y * places.x;
}
`,
	bytes: /* wgsl */ `
fn readByte(address: u32) -> u32 {
	return (weights[address >> 2u] >> ((address & 3u) * 8u)) & 0xffu;
}

fn readHalf(address: u32) -> u32 {
	return readByte(address) | (readByte(address + 1u) << 8u);
}

fn signByte(value: u32) -> i32 {
	return bitcast<i32>(value << 24u) >> 24u;
}
`,
	half: /* wgsl */ `
fn widenHalf(bits: u32) -> f32 {
	let negative = (bits & 0x8000u) << 16u;
	let exponent = (bits >> 10u) & 0x1fu;
	let fraction = bits & 0x3ffu;
	if (exponent != 0u) {
		return bitcast<f32>(negative | ((exponent + 112u) << 23u) | (fraction << 13u));
	}
	if (fraction == 0u) {
		return bitcast<f32>(negative);
	}
	let top = firstLeadingBit(fraction);
	return bitcast<f32>(negative | ((top + 103u) << 23u) | ((fraction << (23u - top)) & 0x7fffffu));
}
`,
	sum: /* wgsl */ `
var<workgroup> partials: array<f32, 64>;

fn sumPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = partials[local] + partials[local + span];
		}
		workgroupBarrier();
	}
	let total = partials[0];
	workgroupBarrier();
	return total;
}
`,
	sumSubgroup: /* wgsl */ `
var<workgroup> partials: array<f32, 64>;

fn sumPartials(local: u32, sgLane: u32, value: f32) -> f32 {
	let sgSum = subgroupAdd(value);
	partials[local] = select(0.0, sgSum, sgLane == 0u);
	workgroupBarrier();
	if (local == 0u) {
		var acc = 0.0;
		for (var i = 0u; i < 64u; i += 1u) {
			acc = acc + partials[i];
		}
		partials[0] = acc;
	}
	workgroupBarrier();
	let total = partials[0];
	workgroupBarrier();
	return total;
}
`,
} as const)

/**
 * Maps each weight format to the WGSL function that reads one decoded weight of a matrix part:
 * `readWeight(row, column)`, equal to `widenTensor`'s decode of that element.
 *
 * @remarks
 * Each reader reads the part from the `weights` binding at the byte offset `shape.weights`, rows
 * `shape.columns` wide, in the bytes the kernel memory holds: `F32` as 32-bit floats, `BF16` as
 * 16-bit values, and `Q5_0`, `Q4_K`, and `Q6_K` as their file blocks. `Q8_0` reads the part as
 * `repackQ8_0Run` repacks it: its codes, one byte each, from `shape.weights`, and its half scales
 * from the `scales` binding, which the reader declares, at the byte offset `shape.scales`. Every
 * product the decode takes is exact in single precision but `Q4_K`'s one subtraction, which rounds
 * once as the CPU's decode rounds it.
 *
 * @example
 * ```ts
 * PASS_READERS.Q8_0.includes('var<storage, read> scales') // true
 * ```
 */
export const PASS_READERS: Readonly<Record<WeightFormat, string>> = Object.freeze({
	F32: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return bitcast<f32>(weights[(shape.weights >> 2u) + row * shape.columns + column]);
}
`,
	BF16: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return bitcast<f32>(readHalf(shape.weights + 2u * (row * shape.columns + column)) << 16u);
}
`,
	Q8_0: /* wgsl */ `
@group(0) @binding(2) var<storage, read> scales: array<u32>;

fn readScale(block: u32) -> f32 {
	let address = shape.scales + 2u * block;
	return widenHalf((scales[address >> 2u] >> ((address & 2u) * 8u)) & 0xffffu);
}

fn readWeight(row: u32, column: u32) -> f32 {
	let code = signByte(readByte(shape.weights + row * shape.columns + column));
	return f32(code) * readScale(row * (shape.columns / 32u) + column / 32u);
}
`,
	Q5_0: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 32u) + column / 32u) * 22u;
	let lane = column % 32u;
	let scale = widenHalf(readHalf(start));
	let fifths = readHalf(start + 2u) | (readHalf(start + 4u) << 16u);
	let packed = readByte(start + 6u + lane % 16u);
	var code: u32;
	if (lane < 16u) {
		code = (packed & 0xfu) | (((fifths >> lane) << 4u) & 0x10u);
	} else {
		code = (packed >> 4u) | ((fifths >> (lane - 4u)) & 0x10u);
	}
	return f32(i32(code) - 16) * scale;
}
`,
	Q4_K: /* wgsl */ `
fn readScaleMin(offset: u32, part: u32) -> vec2<u32> {
	if (part < 4u) {
		return vec2<u32>(readByte(offset + part) & 63u, readByte(offset + part + 4u) & 63u);
	}
	let pair = readByte(offset + part + 4u);
	return vec2<u32>(
		(pair & 0xfu) | ((readByte(offset + part - 4u) >> 6u) << 4u),
		(pair >> 4u) | ((readByte(offset + part) >> 6u) << 4u),
	);
}

fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 256u) + column / 256u) * 144u;
	let within = column % 256u;
	let run = within / 64u;
	let upper = (within % 64u) >= 32u;
	let lane = within % 32u;
	let scale = widenHalf(readHalf(start));
	let least = widenHalf(readHalf(start + 2u));
	let pairs = readScaleMin(start + 4u, 2u * run + select(0u, 1u, upper));
	let spacing = scale * f32(pairs.x);
	let shift = least * f32(pairs.y);
	let packed = readByte(start + 16u + run * 32u + lane);
	let code = select(packed & 0xfu, packed >> 4u, upper);
	return spacing * f32(code) - shift;
}
`,
	Q6_K: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	let start = shape.weights + (row * (shape.columns / 256u) + column / 256u) * 210u;
	let within = column % 256u;
	let upper = within / 128u;
	let part = (within % 128u) / 32u;
	let lane = within % 32u;
	let scale = widenHalf(readHalf(start + 208u));
	let packed = readByte(start + upper * 64u + (part % 2u) * 32u + lane);
	let nibble = select(packed & 0xfu, packed >> 4u, part >= 2u);
	let pair = (readByte(start + 128u + upper * 32u + lane) >> (2u * part)) & 3u;
	let code = i32(nibble | (pair << 4u)) - 32;
	let factor = signByte(readByte(start + 192u + upper * 8u + lane / 16u + 2u * part));
	return (scale * f32(factor)) * f32(code);
}
`,
})

/**
 * Holds the WGSL text the multiply sources join: their uniform block and bindings, the decode
 * entries and their row reduction, and the tile entry.
 *
 * @remarks
 * `head` declares the uniform block, whose members `buildMultiplyPasses` writes in order: the
 * part's weight byte offset in its binding, its `Q8_0` scale byte offset, its rows, the columns, the
 * activation rows' element offset, the output rows' element offset, the output stride, and the
 * activation rows' count. `reduce` writes one weight row's product from its 32 lanes: 8 lanes sum 4
 * each, then one lane sums those 8. `tile` is the entry for `PASS_DECODE` activation rows and more:
 * for each 32 columns, the workgroup stages 64 decoded weight rows and 64 activation rows in its
 * storage, and each invocation adds a 4 × 4 tile of products into a partial that starts from zero and
 * joins its running sum once. `decode` is the generic entry for fewer rows: 32 lanes a weight row,
 * lane `l` summing columns `l`, `l + 32`, and onward, 8 rows a workgroup. `vector` is `Q8_0`'s
 * decode entry, which `MULTIPLY_SOURCES` describes.
 *
 * @example
 * ```ts
 * MULTIPLY_PARTS.tile.includes('fn tile(') // true
 * ```
 */
export const MULTIPLY_PARTS = Object.freeze({
	head: /* wgsl */ `
struct Shape {
	weights: u32,
	scales: u32,
	rows: u32,
	columns: u32,
	source: u32,
	destination: u32,
	stride: u32,
	count: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
`,
	reduce: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;
var<workgroup> eighths: array<f32, 64>;

fn writeRow(local: u32, live: bool, sum: f32, address: u32) {
	let slot = local / 32u;
	let lane = local % 32u;
	lanes[local] = sum;
	workgroupBarrier();
	if (lane < 8u) {
		let at = slot * 32u + lane * 4u;
		eighths[slot * 8u + lane] = lanes[at] + lanes[at + 1u] + lanes[at + 2u] + lanes[at + 3u];
	}
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		for (var part = 0u; part < 8u; part += 1u) {
			total = total + eighths[slot * 8u + part];
		}
		state[address] = total;
	}
}
`,
	reduceSubgroup: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;

fn writeRow(local: u32, sgLane: u32, sgSize: u32, live: bool, sum: f32, address: u32) {
	let slot = local / 32u;
	let lane = local % 32u;
	if (sgSize <= 32u) {
		let sgSum = subgroupAdd(sum);
		lanes[local] = select(0.0, sgSum, sgLane == 0u);
	} else {
		lanes[local] = sum;
	}
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		let base = slot * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			total = total + lanes[base + i];
		}
		state[address] = total;
	}
}
`,
	decode: /* wgsl */ `
@compute @workgroup_size(256)
fn decode(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var column = lane; column < shape.columns; column += 32u) {
				sum = sum + readWeight(row, column) * state[start + column];
			}
		}
		writeRow(local, live, sum, shape.destination + activation * shape.stride + row);
	}
}
`,
	tile: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

@compute @workgroup_size(256)
fn tile(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 64u;
	let activationBase = place.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		for (var part = 0u; part < 8u; part += 1u) {
			let column = chunk * 32u + 8u * quarter + part;
			let at = (8u * quarter + part) * 64u + loader;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs[at] = value;
		}
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(tileInputs[deep], tileInputs[deep + 1u], tileInputs[deep + 2u], tileInputs[deep + 3u]);
			partial[0] = partial[0] + tileWeights[wide] * inputs;
			partial[1] = partial[1] + tileWeights[wide + 1u] * inputs;
			partial[2] = partial[2] + tileWeights[wide + 2u] * inputs;
			partial[3] = partial[3] + tileWeights[wide + 3u] * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
	tileF16: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

@compute @workgroup_size(256)
fn tile(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 64u;
	let activationBase = place.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		let col0 = chunk * 32u + kBase;
		let col1 = col0 + 4u;
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (col0 < shape.columns) { w0.x = readWeight(row, col0); }
			if (col0 + 1u < shape.columns) { w0.y = readWeight(row, col0 + 1u); }
			if (col0 + 2u < shape.columns) { w0.z = readWeight(row, col0 + 2u); }
			if (col0 + 3u < shape.columns) { w0.w = readWeight(row, col0 + 3u); }
			if (col1 < shape.columns) { w1.x = readWeight(row, col1); }
			if (col1 + 1u < shape.columns) { w1.y = readWeight(row, col1 + 1u); }
			if (col1 + 2u < shape.columns) { w1.z = readWeight(row, col1 + 2u); }
			if (col1 + 3u < shape.columns) { w1.w = readWeight(row, col1 + 3u); }
		}
		let wh0 = vec4<f16>(clamp(w0, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		let wh1 = vec4<f16>(clamp(w1, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		tileWeights[kBase * 64u + loader] = wh0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = wh0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = wh0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = wh0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = wh1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = wh1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = wh1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = wh1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src0 = shape.source + activation * shape.columns + col0;
			let src1 = src0 + 4u;
			if (col0 < shape.columns) { a0.x = state[src0]; }
			if (col0 + 1u < shape.columns) { a0.y = state[src0 + 1u]; }
			if (col0 + 2u < shape.columns) { a0.z = state[src0 + 2u]; }
			if (col0 + 3u < shape.columns) { a0.w = state[src0 + 3u]; }
			if (col1 < shape.columns) { a1.x = state[src1]; }
			if (col1 + 1u < shape.columns) { a1.y = state[src1 + 1u]; }
			if (col1 + 2u < shape.columns) { a1.z = state[src1 + 2u]; }
			if (col1 + 3u < shape.columns) { a1.w = state[src1 + 3u]; }
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(
				tileInputs[deep],
				tileInputs[deep + 1u],
				tileInputs[deep + 2u],
				tileInputs[deep + 3u],
			);
			partial[0] = partial[0] + f32(tileWeights[wide]) * inputs;
			partial[1] = partial[1] + f32(tileWeights[wide + 1u]) * inputs;
			partial[2] = partial[2] + f32(tileWeights[wide + 2u]) * inputs;
			partial[3] = partial[3] + f32(tileWeights[wide + 3u]) * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
	tile32: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 32u;
	let activationBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let column = chunk * 32u + k;
			let at = k * 32u + loaderRow;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights32[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs32[at] = value;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeights32[base + rOff];
			let w1 = tileWeights32[base + rOff + 1u];
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
	tile32F16: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 32u;
	let activationBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderVec = local % 8u;
	let kBase = loaderVec * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		let colBase = chunk * 32u + kBase;
		var wVec = vec4<f32>(0.0);
		var aVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (colBase < shape.columns) { wVec.x = readWeight(row, colBase); }
			if (colBase + 1u < shape.columns) { wVec.y = readWeight(row, colBase + 1u); }
			if (colBase + 2u < shape.columns) { wVec.z = readWeight(row, colBase + 2u); }
			if (colBase + 3u < shape.columns) { wVec.w = readWeight(row, colBase + 3u); }
		}
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + colBase;
			if (colBase < shape.columns) { aVec.x = state[src]; }
			if (colBase + 1u < shape.columns) { aVec.y = state[src + 1u]; }
			if (colBase + 2u < shape.columns) { aVec.z = state[src + 2u]; }
			if (colBase + 3u < shape.columns) { aVec.w = state[src + 3u]; }
		}
		let wh = vec4<f16>(clamp(wVec, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		tileWeights32[kBase * 32u + loaderRow] = wh.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wh.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wh.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wh.w;
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeights32[base + rOff]);
			let w1 = f32(tileWeights32[base + rOff + 1u]);
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
	vector: /* wgsl */ `
fn signBytes(word: u32) -> vec4<f32> {
	let spread = vec4<u32>(word << 24u, word << 16u, word << 8u, word);
	return vec4<f32>(bitcast<vec4<i32>>(spread) >> vec4<u32>(24u));
}

fn readInputs(address: u32) -> vec4<f32> {
	return vec4<f32>(state[address], state[address + 1u], state[address + 2u], state[address + 3u]);
}

@compute @workgroup_size(256)
fn decode(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	let pieces = shape.columns / 16u;
	let codes = (shape.weights >> 2u) + row * (shape.columns / 4u);
	let blocks = row * (shape.columns / 32u);
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var piece = lane; piece < pieces; piece += 32u) {
				let word = codes + 4u * piece;
				let column = start + 16u * piece;
				let part = dot(signBytes(weights[word]), readInputs(column)) +
					dot(signBytes(weights[word + 1u]), readInputs(column + 4u)) +
					dot(signBytes(weights[word + 2u]), readInputs(column + 8u)) +
					dot(signBytes(weights[word + 3u]), readInputs(column + 12u));
				sum = sum + part * readScale(blocks + piece / 2u);
			}
		}
		writeRow(local, live, sum, shape.destination + activation * shape.stride + row);
	}
}
`,
	tile32Q8_0: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 32u;
	let activationBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let kBase = loaderWord * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		var wVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			let scale = readScale(row * chunks + chunk);
			let word = weights[codeOrigin + row * colWords + chunk * 8u + loaderWord];
			wVec = signBytes(word) * scale;
		}
		tileWeights32[kBase * 32u + loaderRow] = wVec.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wVec.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wVec.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wVec.w;
		var aVec = vec4<f32>(0.0);
		if (activation < shape.count) {
			aVec = readInputs(shape.source + activation * shape.columns + chunk * 32u + kBase);
		}
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeights32[base + rOff];
			let w1 = tileWeights32[base + rOff + 1u];
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
	tileQ8_0: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

@compute @workgroup_size(256)
fn tile(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 64u;
	let activationBase = place.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			let scale = readScale(row * chunks + chunk);
			let word = codeOrigin + row * colWords + chunk * 8u + quarter * 2u;
			w0 = signBytes(weights[word]) * scale;
			w1 = signBytes(weights[word + 1u]) * scale;
		}
		tileWeights[kBase * 64u + loader] = w0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = w0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = w0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = w0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = w1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = w1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = w1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = w1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + chunk * 32u + kBase;
			a0 = readInputs(src);
			a1 = readInputs(src + 4u);
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(tileInputs[deep], tileInputs[deep + 1u], tileInputs[deep + 2u], tileInputs[deep + 3u]);
			partial[0] = partial[0] + tileWeights[wide] * inputs;
			partial[1] = partial[1] + tileWeights[wide + 1u] * inputs;
			partial[2] = partial[2] + tileWeights[wide + 2u] * inputs;
			partial[3] = partial[3] + tileWeights[wide + 3u] * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
	tile32Q8_0F16: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;
var<workgroup> tileScales32: array<f32, 32>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 32u;
	let activationBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let kBase = loaderWord * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		if (loaderWord == 0u) {
			var scale = 0.0;
			if (row < shape.rows) {
				scale = readScale(row * chunks + chunk);
			}
			tileScales32[loaderRow] = scale;
		}
		var wVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			let word = weights[codeOrigin + row * colWords + chunk * 8u + loaderWord];
			wVec = signBytes(word);
		}
		var aVec = vec4<f32>(0.0);
		if (activation < shape.count) {
			aVec = readInputs(shape.source + activation * shape.columns + chunk * 32u + kBase);
		}
		let wh = vec4<f16>(wVec);
		tileWeights32[kBase * 32u + loaderRow] = wh.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wh.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wh.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wh.w;
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeights32[base + rOff]);
			let w1 = f32(tileWeights32[base + rOff + 1u]);
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		let sc0 = tileScales32[rOff];
		let sc1 = tileScales32[rOff + 1u];
		s00 = s00 + sc0 * p00;
		s01 = s01 + sc0 * p01;
		s10 = s10 + sc1 * p10;
		s11 = s11 + sc1 * p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
	tileQ8_0F16: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;
var<workgroup> tileScales: array<f32, 64>;

@compute @workgroup_size(256)
fn tile(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 64u;
	let activationBase = place.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		if (quarter == 0u) {
			var scale = 0.0;
			if (row < shape.rows) {
				scale = readScale(row * chunks + chunk);
			}
			tileScales[loader] = scale;
		}
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			let word = codeOrigin + row * colWords + chunk * 8u + quarter * 2u;
			w0 = signBytes(weights[word]);
			w1 = signBytes(weights[word + 1u]);
		}
		let wh0 = vec4<f16>(w0);
		let wh1 = vec4<f16>(w1);
		tileWeights[kBase * 64u + loader] = wh0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = wh0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = wh0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = wh0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = wh1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = wh1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = wh1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = wh1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + chunk * 32u + kBase;
			a0 = readInputs(src);
			a1 = readInputs(src + 4u);
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(
				tileInputs[deep],
				tileInputs[deep + 1u],
				tileInputs[deep + 2u],
				tileInputs[deep + 3u],
			);
			partial[0] = partial[0] + f32(tileWeights[wide]) * inputs;
			partial[1] = partial[1] + f32(tileWeights[wide + 1u]) * inputs;
			partial[2] = partial[2] + f32(tileWeights[wide + 2u]) * inputs;
			partial[3] = partial[3] + f32(tileWeights[wide + 3u]) * inputs;
		}
		let rScale = rowGroup * 4u;
		sums[0] = sums[0] + tileScales[rScale] * partial[0];
		sums[1] = sums[1] + tileScales[rScale + 1u] * partial[1];
		sums[2] = sums[2] + tileScales[rScale + 2u] * partial[2];
		sums[3] = sums[3] + tileScales[rScale + 3u] * partial[3];
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
} as const)

/**
 * Maps each weight format to the WGSL source of its `multiply` pass, with a `decode` entry for fewer
 * than `PASS_DECODE` activation rows and a `tile` entry for more.
 *
 * @remarks
 * Each source joins `MULTIPLY_PARTS`, the format's `PASS_READERS` entry, and the shared byte and
 * half readers. Every format but `Q8_0` runs the generic `decode` entry. `Q8_0` runs the `vector`
 * entry over `repackQ8_0Run`'s layout: 32 lanes a weight row, each reading 16 contiguous codes as
 * four 32-bit words per load, taking four `dot` products, and scaling their sum once by its
 * block's scale, so a row's 32 lanes read 512 contiguous bytes per load and keep their codes in
 * registers. No entry depends on the `subgroups` feature. A product's longest rounding path, the
 * exact additions onto a zero start left out, is `ceil(columns / 32) + 10` on the generic `decode`
 * entry, `ceil(columns / 512) + 17` on `Q8_0`'s, and `ceil(columns / 32) + 31` on the `tile` entry.
 *
 * @example
 * ```ts
 * MULTIPLY_SOURCES.Q8_0.includes('fn decode(') // true
 * ```
 */
export const MULTIPLY_SOURCES: Readonly<Record<WeightFormat, string>> = Object.freeze({
	F32: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_READERS.F32}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.decode}${MULTIPLY_PARTS.tile32}${MULTIPLY_PARTS.tile}`,
	BF16: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_READERS.BF16}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.decode}${MULTIPLY_PARTS.tile32}${MULTIPLY_PARTS.tile}`,
	Q8_0: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q8_0}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.vector}${MULTIPLY_PARTS.tile32Q8_0}${MULTIPLY_PARTS.tileQ8_0}`,
	Q5_0: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q5_0}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.decode}${MULTIPLY_PARTS.tile32}${MULTIPLY_PARTS.tile}`,
	Q4_K: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q4_K}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.decode}${MULTIPLY_PARTS.tile32}${MULTIPLY_PARTS.tile}`,
	Q6_K: `${MULTIPLY_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q6_K}${MULTIPLY_PARTS.reduce}${MULTIPLY_PARTS.decode}${MULTIPLY_PARTS.tile32}${MULTIPLY_PARTS.tile}`,
})

/**
 * Holds the WGSL fragments shared by quantized and floating-point transpose-multiply (`dX += dY @ W`)
 * passes: the uniform block, row-wise `decode`, and 2D `32x32` `var<workgroup>` tiled `tile32` GEMM.
 *
 * @example
 * ```ts
 * TRANSPOSE_PARTS.tile32.includes('fn tile32(') // true
 * ```
 */
export const TRANSPOSE_PARTS = Object.freeze({
	head: /* wgsl */ `
struct Shape {
	weights: u32,
	scales: u32,
	rows: u32,
	columns: u32,
	source: u32,
	sourceStride: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	accumulate: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
`,
	decode: /* wgsl */ `
@compute @workgroup_size(64)
fn decode(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places) * 64u + local;
	let activation = item / shape.columns;
	if (activation >= shape.count) {
		return;
	}
	let column = item % shape.columns;
	let dyBase = shape.source + activation * shape.sourceStride;
	var sum = 0.0;
	for (var row = 0u; row < shape.rows; row += 1u) {
		sum = sum + state[dyBase + row] * readWeight(row, column);
	}
	let dst = shape.destination + activation * shape.destinationStride + column;
	if (shape.accumulate == 1u) {
		state[dst] = state[dst] + sum;
	} else {
		state[dst] = sum;
	}
}
`,
	tile32: /* wgsl */ `
var<workgroup> tileWeightsT: array<f32, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let colBase = place.x * 32u;
	let actBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let column = colBase + loaderRow;
		let activation = actBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let row = kRowBase + k;
			let at = k * 32u + loaderRow;
			var w = 0.0;
			if (row < shape.rows && column < shape.columns) {
				w = readWeight(row, column);
			}
			tileWeightsT[at] = w;
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[at] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeightsT[base + cOff];
			let w1 = tileWeightsT[base + cOff + 1u];
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
	tile32Q8_0: /* wgsl */ `
fn signBytesT(word: u32) -> vec4<f32> {
	let spread = vec4<u32>(word << 24u, word << 16u, word << 8u, word);
	return vec4<f32>(bitcast<vec4<i32>>(spread) >> vec4<u32>(24u));
}

var<workgroup> tileWeightsT: array<f32, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let colBase = place.x * 32u;
	let actBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	let colBlocks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	let blockCol = place.x;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wRow = kRowBase + loaderRow;
		var wVec = vec4<f32>(0.0);
		if (wRow < shape.rows && colBase < shape.columns) {
			let scale = readScale(wRow * colBlocks + blockCol);
			let word = weights[codeOrigin + wRow * colWords + blockCol * 8u + loaderWord];
			wVec = signBytesT(word) * scale;
		}
		let wAt = loaderRow * 32u + loaderWord * 4u;
		tileWeightsT[wAt] = wVec.x;
		tileWeightsT[wAt + 1u] = wVec.y;
		tileWeightsT[wAt + 2u] = wVec.z;
		tileWeightsT[wAt + 3u] = wVec.w;
		let activation = actBase + loaderRow;
		let kBase = loaderWord * 4u;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = kBase + part;
			let row = kRowBase + k;
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[k * 32u + loaderRow] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeightsT[base + cOff];
			let w1 = tileWeightsT[base + cOff + 1u];
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
	tile32F16: /* wgsl */ `
var<workgroup> tileWeightsT: array<f16, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let colBase = place.x * 32u;
	let actBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let column = colBase + loaderRow;
		let activation = actBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let row = kRowBase + k;
			let at = k * 32u + loaderRow;
			var w = 0.0;
			if (row < shape.rows && column < shape.columns) {
				w = readWeight(row, column);
			}
			tileWeightsT[at] = f16(clamp(w, -65504.0, 65504.0));
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[at] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeightsT[base + cOff]);
			let w1 = f32(tileWeightsT[base + cOff + 1u]);
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
	tile32Q8_0F16: /* wgsl */ `
fn signBytesT(word: u32) -> vec4<f32> {
	let spread = vec4<u32>(word << 24u, word << 16u, word << 8u, word);
	return vec4<f32>(bitcast<vec4<i32>>(spread) >> vec4<u32>(24u));
}

var<workgroup> tileWeightsT: array<f16, 1024>;
var<workgroup> tileDyT: array<f32, 1024>;
var<workgroup> tileScalesT: array<f32, 32>;

@compute @workgroup_size(256)
fn tile32(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let colBase = place.x * 32u;
	let actBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderWord = local % 8u;
	let colGroup = local / 16u;
	let actGroup = local % 16u;
	let chunks = (shape.rows + 31u) / 32u;
	let colBlocks = shape.columns / 32u;
	let colWords = shape.columns / 4u;
	let codeOrigin = shape.weights >> 2u;
	let blockCol = place.x;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let kRowBase = chunk * 32u;
		let wRow = kRowBase + loaderRow;
		if (loaderWord == 0u) {
			var scale = 0.0;
			if (wRow < shape.rows && colBase < shape.columns) {
				scale = readScale(wRow * colBlocks + blockCol);
			}
			tileScalesT[loaderRow] = scale;
		}
		var wVec = vec4<f32>(0.0);
		if (wRow < shape.rows && colBase < shape.columns) {
			let word = weights[codeOrigin + wRow * colWords + blockCol * 8u + loaderWord];
			wVec = signBytesT(word);
		}
		let wHalf = vec4<f16>(wVec);
		let wAt = loaderRow * 32u + loaderWord * 4u;
		tileWeightsT[wAt] = wHalf.x;
		tileWeightsT[wAt + 1u] = wHalf.y;
		tileWeightsT[wAt + 2u] = wHalf.z;
		tileWeightsT[wAt + 3u] = wHalf.w;
		let activation = actBase + loaderRow;
		let kBase = loaderWord * 4u;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = kBase + part;
			let row = kRowBase + k;
			var dy = 0.0;
			if (activation < shape.count && row < shape.rows) {
				dy = state[shape.source + activation * shape.sourceStride + row];
			}
			tileDyT[k * 32u + loaderRow] = dy;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let cOff = colGroup * 2u;
		let aOff = actGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let sc = tileScalesT[lane];
			let w0 = f32(tileWeightsT[base + cOff]) * sc;
			let w1 = f32(tileWeightsT[base + cOff + 1u]) * sc;
			let d0 = tileDyT[base + aOff];
			let d1 = tileDyT[base + aOff + 1u];
			p00 = p00 + w0 * d0;
			p01 = p01 + w0 * d1;
			p10 = p10 + w1 * d0;
			p11 = p11 + w1 * d1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	let a0 = actBase + actGroup * 2u;
	let a1 = a0 + 1u;
	if (c0 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c0;
		state[dst] = select(s00, state[dst] + s00, shape.accumulate == 1u);
	}
	if (c0 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c0;
		state[dst] = select(s01, state[dst] + s01, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a0 < shape.count) {
		let dst = shape.destination + a0 * shape.destinationStride + c1;
		state[dst] = select(s10, state[dst] + s10, shape.accumulate == 1u);
	}
	if (c1 < shape.columns && a1 < shape.count) {
		let dst = shape.destination + a1 * shape.destinationStride + c1;
		state[dst] = select(s11, state[dst] + s11, shape.accumulate == 1u);
	}
}
`,
} as const)

/**
 * Maps each weight format to the WGSL source of its `transpose` (`dX += dY @ W`) backward pass.
 *
 * @example
 * ```ts
 * TRANSPOSE_SOURCES.Q8_0.includes('fn tile32(') // true
 * ```
 */
export const TRANSPOSE_SOURCES: Readonly<Record<WeightFormat, string>> = Object.freeze({
	F32: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_READERS.F32}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32}`,
	BF16: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_READERS.BF16}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32}`,
	Q8_0: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q8_0}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32Q8_0}`,
	Q5_0: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q5_0}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32}`,
	Q4_K: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q4_K}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32}`,
	Q6_K: `${TRANSPOSE_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q6_K}${TRANSPOSE_PARTS.decode}${TRANSPOSE_PARTS.tile32}`,
})

/**
 * Holds the WGSL text every embed source shares: its uniform block, its bindings, and its entry,
 * which writes each token's embedding row into the residual rows.
 *
 * @remarks
 * The uniform block's members, which `buildEmbedPasses` writes in order: the part's weight byte
 * offset, its `Q8_0` scale byte offset, its rows, the token id of its first row, the columns, the
 * element offset of the token ids, the element offset of the residual rows, and the token count. The
 * state binds as 32-bit words, so a token id reads and a decoded weight stores bit for bit: an
 * invocation per element reads its token's id and writes the element only where the id falls in the
 * part's rows.
 *
 * @example
 * ```ts
 * EMBED_PART.includes('fn main(') // true
 * ```
 */
export const EMBED_PART = /* wgsl */ `
struct Shape {
	weights: u32,
	scales: u32,
	rows: u32,
	first: u32,
	columns: u32,
	ids: u32,
	destination: u32,
	count: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;

@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.columns;
	if (token >= shape.count) {
		return;
	}
	let id = state[shape.ids + token];
	if (id < shape.first || id - shape.first >= shape.rows) {
		return;
	}
	let lane = index % shape.columns;
	state[shape.destination + token * shape.columns + lane] = bitcast<u32>(readWeight(id - shape.first, lane));
}
`

/**
 * Maps each weight format to the WGSL source of its `embed` pass, whose one entry is `main`.
 *
 * @remarks
 * Each source joins `EMBED_PART`, the format's `PASS_READERS` entry, and the shared byte and half
 * readers.
 *
 * @example
 * ```ts
 * EMBED_SOURCES.Q4_K.includes('fn readScaleMin(') // true
 * ```
 */
export const EMBED_SOURCES: Readonly<Record<WeightFormat, string>> = Object.freeze({
	F32: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_READERS.F32}`,
	BF16: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_READERS.BF16}`,
	Q8_0: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q8_0}`,
	Q5_0: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q5_0}`,
	Q4_K: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q4_K}`,
	Q6_K: `${EMBED_PART}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q6_K}`,
})

/**
 * Holds the WGSL text every expert source shares: its uniform block and bindings, and its `main`
 * and `gradient` entries, which multiply each routed item by its own expert's matrix.
 *
 * @remarks
 * `head` declares the uniform block, every member a 32-bit unsigned integer: the byte offset of
 * expert 0's matrix in the weights binding, the byte offset of expert 0's `Q8_0` scales, the byte
 * span from one expert's matrix to the next, the byte pitch from one expert's scales to the next,
 * the expert count, the rows, the columns, the element offset of the routed expert indices, the
 * element offset of the source rows, the source stride, the spread (how many items share one source
 * row), the element offset of the destination rows, the destination stride, the item count, and
 * the accumulate flag. The state binds as 32-bit words, so a routed index reads as an integer and a
 * float reads through `bitcast<f32>`, which keeps a subnormal from flushing to zero. Each item reads
 * its expert index from the routes and binds the private `shape` the `PASS_READERS` entry reads to
 * that expert's matrix and scales. `main` writes item `i`'s row `r` as the product of the expert's
 * row `r` with source row `i / spread`, 32 lanes a weight row and 8 rows a workgroup. `gradient`
 * writes item `i`'s column `c` as the sum over rows of source row `i / spread` times the expert's
 * column `c`, one invocation an element. An item whose routed index is at least the expert count
 * writes zero. Where the accumulate flag is 1, each entry adds into the destination instead.
 *
 * @example
 * ```ts
 * EXPERT_PARTS.entries.includes('fn gradient(') // true
 * ```
 */
export const EXPERT_PARTS = Object.freeze({
	head: /* wgsl */ `
struct Expert {
	weights: u32,
	scales: u32,
	span: u32,
	pitch: u32,
	experts: u32,
	rows: u32,
	columns: u32,
	routes: u32,
	source: u32,
	sourceStride: u32,
	spread: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	accumulate: u32,
}

struct Shape {
	weights: u32,
	scales: u32,
	columns: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> expert: Expert;

var<private> shape: Shape;
`,
	entries: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;

fn bindExpert(item: u32) -> bool {
	let chosen = state[expert.routes + item];
	shape = Shape(expert.weights + chosen * expert.span, expert.scales + chosen * expert.pitch, expert.columns);
	return chosen < expert.experts;
}

fn writeExpert(address: u32, value: f32) {
	state[address] = bitcast<u32>(select(value, bitcast<f32>(state[address]) + value, expert.accumulate == 1u));
}

@compute @workgroup_size(256)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let blocks = (expert.rows + 7u) / 8u;
	let group = readPlace(place, places);
	let item = group / blocks;
	let row = (group % blocks) * 8u + local / 32u;
	let lane = local % 32u;
	let inside = item < expert.count && row < expert.rows;
	var sum = 0.0;
	if (inside) {
		if (bindExpert(item)) {
			let start = expert.source + (item / expert.spread) * expert.sourceStride;
			for (var column = lane; column < expert.columns; column += 32u) {
				sum = sum + readWeight(row, column) * bitcast<f32>(state[start + column]);
			}
		}
	}
	lanes[local] = sum;
	workgroupBarrier();
	if (inside && lane == 0u) {
		var total = 0.0;
		for (var at = 0u; at < 32u; at += 1u) {
			total = total + lanes[local + at];
		}
		writeExpert(expert.destination + item * expert.destinationStride + row, total);
	}
}

@compute @workgroup_size(64)
fn gradient(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let item = index / expert.columns;
	if (item >= expert.count) {
		return;
	}
	let column = index % expert.columns;
	var total = 0.0;
	if (bindExpert(item)) {
		let start = expert.source + (item / expert.spread) * expert.sourceStride;
		for (var row = 0u; row < expert.rows; row += 1u) {
			total = total + bitcast<f32>(state[start + row]) * readWeight(row, column);
		}
	}
	writeExpert(expert.destination + item * expert.destinationStride + column, total);
}
`,
} as const)

/**
 * Maps each weight format to the WGSL source of its `expert` pass, with a `main` entry for the
 * routed forward multiply and a `gradient` entry for its input gradient.
 *
 * @remarks
 * Each source joins `EXPERT_PARTS`, the format's `PASS_READERS` entry, and the shared byte and half
 * readers. `Q8_0` reads each expert's matrix as `repackQ8_0Run` repacks one run, expert by expert,
 * its codes from expert 0's weight offset plus the expert's span and its scales from expert 0's
 * scale offset plus the expert's pitch.
 *
 * @example
 * ```ts
 * EXPERT_SOURCES.Q4_K.includes('fn bindExpert(') // true
 * ```
 */
export const EXPERT_SOURCES: Readonly<Record<WeightFormat, string>> = Object.freeze({
	F32: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_READERS.F32}${EXPERT_PARTS.entries}`,
	BF16: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_READERS.BF16}${EXPERT_PARTS.entries}`,
	Q8_0: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q8_0}${EXPERT_PARTS.entries}`,
	Q5_0: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q5_0}${EXPERT_PARTS.entries}`,
	Q4_K: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q4_K}${EXPERT_PARTS.entries}`,
	Q6_K: `${EXPERT_PARTS.head}${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.bytes}${PASS_FRAGMENTS.half}${PASS_READERS.Q6_K}${EXPERT_PARTS.entries}`,
})

/**
 * Maps each pass program that decodes no weight format to its WGSL source: `main` for every program
 * except `lora`, which carries `project` and `accumulate`.
 *
 * @remarks
 * Every source binds the state, the kernel memory's region before its weights, as its first storage
 * binding, and its uniform block at group 1, binding 0, every member a 32-bit unsigned integer: a
 * float travels as its single-precision bits, as `readFloatBits` gives them. A source that reads
 * weights binds them next, from the weights' buffer, and `lora` binds device buffer 2 (the adapter
 * weights and rank scratch) as its second storage binding. Each program's builder
 * (`buildNormalizePass` and its siblings) writes the uniform members in order and states what each
 * pass computes. Every product, sum, and quotient rounds to single precision, and `exp`, `log`, and
 * `inverseSqrt` are the device's, so no pass is a bit claim against the CPU: `copy` and `embed`
 * alone move bits unchanged.
 *
 * `route` binds the state as 32-bit words, so its routed indices, prefix counts, item lists, and
 * ledger words read and write as integers and its floats through `bitcast<f32>`, which keeps a
 * subnormal from flushing to zero. Its uniform members: the router logits' element offset and row
 * stride, the routed indices' and routing weights' element offsets, the token count, the expert
 * count, the active count, the fault word's and the mask's element offsets, the prefix counts' and
 * item lists' element offsets, and the listed flag. `main` runs one invocation a token: the softmax
 * over its logits, the `active` most probable experts in descending probability with the lower index
 * first on a tie, and each selected probability divided by their sum, or `1 / active` where the sum
 * is 0. `tally` runs one workgroup: it sets the fault word where a logit is non-finite or a routed
 * index is at least the expert count, writes the mask's bit `e % 32` of word `e / 32` for each routed
 * expert `e`, and, where the listed flag is 1, writes the `experts + 1` exclusive prefix counts and
 * each expert's routed items in ascending order. `mixture` writes each token's sum over its routed
 * items of the routing weight times the item's expert output row, and `factor` writes each source row
 * times one scale; where its accumulate flag is 1, `mixture` adds into the destination instead.
 *
 * @example
 * ```ts
 * PASS_SOURCES.recur.includes('fn main(') // true
 * ```
 */
export const PASS_SOURCES: Readonly<
	Record<Exclude<PassProgram, 'multiply' | 'embed' | 'transpose' | 'expert'>, string>
> = Object.freeze({
	normalize: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	sourcePitch: u32,
	destination: u32,
	destinationStride: u32,
	destinationPitch: u32,
	count: u32,
	heads: u32,
	width: u32,
	gain: u32,
	epsilon: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.count * shape.heads;
	let token = row / shape.heads;
	let head = row % shape.heads;
	let source = shape.source + token * shape.sourceStride + head * shape.sourcePitch;
	let destination = shape.destination + token * shape.destinationStride + head * shape.destinationPitch;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[source + lane];
			squares = squares + value * value;
		}
	}
	let scale = inverseSqrt(sumPartials(local, squares) / f32(shape.width) + bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[destination + lane] = bitcast<f32>(weights[shape.gain + lane]) * state[source + lane] * scale;
		}
	}
}
`,
	sigmoid: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	span: u32,
	pitch: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	width: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let element = index % shape.width;
	let value = state[shape.source + token * shape.sourceStride + (element / shape.span) * shape.pitch + element % shape.span];
	state[shape.destination + token * shape.destinationStride + element] = 1.0 / (1.0 + exp(-value));
}
`,
	rotate: /* wgsl */ `
struct Shape {
	base: u32,
	stride: u32,
	heads: u32,
	pitch: u32,
	pairs: u32,
	interleaved: u32,
	past: u32,
	count: u32,
	angles: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine - second * sine;
	state[partner] = second * cosine + first * sine;
}

@compute @workgroup_size(64)
fn inverse(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine + second * sine;
	state[partner] = second * cosine - first * sine;
}

@compute @workgroup_size(64)
fn shift(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * (shape.past * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine + second * sine;
	state[partner] = second * cosine - first * sine;
}
`,
	copy: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	width: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	state[shape.destination + token * shape.destinationStride + lane] = state[shape.source + token * shape.sourceStride + lane];
}
`,
	attend: /* wgsl */ `
struct Shape {
	queries: u32,
	queryStride: u32,
	queryPitch: u32,
	keys: u32,
	values: u32,
	span: u32,
	destination: u32,
	destinationStride: u32,
	past: u32,
	count: u32,
	heads: u32,
	ratio: u32,
	width: u32,
	scale: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> partials: array<f32, 64>;
var<workgroup> masses: array<f32, 64>;
${PASS_FRAGMENTS.place}
fn readScore(query: u32, key: u32) -> f32 {
	var sum = 0.0;
	for (var lane = 0u; lane < shape.width; lane += 1u) {
		sum = sum + state[query + lane] * state[key + lane];
	}
	return sum * bitcast<f32>(shape.scale);
}

fn peakPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = max(partials[local], partials[local + span]);
		}
		workgroupBarrier();
	}
	let peak = partials[0];
	workgroupBarrier();
	return peak;
}

@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	let live = item < shape.count * shape.heads;
	let token = item / shape.heads;
	let index = item % shape.heads;
	let bundle = index / shape.ratio;
	let query = shape.queries + token * shape.queryStride + index * shape.queryPitch;
	let key = shape.keys + bundle * shape.width;
	let value = shape.values + bundle * shape.width;
	let positions = select(0u, shape.past + token + 1u, live);
	var highest = -3.4028234663852886e38;
	for (var at = local; at < positions; at += 64u) {
		highest = max(highest, readScore(query, key + at * shape.span));
	}
	let peak = peakPartials(local, highest);
	var sums: array<f32, 8>;
	var mass = 0.0;
	for (var start = 0u; start < positions; start += 64u) {
		var weight = 0.0;
		if (start + local < positions) {
			weight = exp(readScore(query, key + (start + local) * shape.span) - peak);
		}
		masses[local] = weight;
		workgroupBarrier();
		let reach = min(64u, positions - start);
		for (var at = 0u; at < reach; at += 1u) {
			let share = masses[at];
			mass = mass + share;
			let row = value + (start + at) * shape.span;
			for (var slot = 0u; slot < 8u; slot += 1u) {
				let lane = local + 64u * slot;
				if (lane < shape.width) {
					sums[slot] = sums[slot] + share * state[row + lane];
				}
			}
		}
		workgroupBarrier();
	}
	if (live) {
		let destination = shape.destination + token * shape.destinationStride + index * shape.width;
		for (var slot = 0u; slot < 8u; slot += 1u) {
			let lane = local + 64u * slot;
			if (lane < shape.width) {
				state[destination + lane] = sums[slot] / mass;
			}
		}
	}
}
`,
	scale: /* wgsl */ `
struct Shape {
	base: u32,
	factors: u32,
	length: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] * state[shape.factors + index];
}
`,
	add: /* wgsl */ `
struct Shape {
	base: u32,
	source: u32,
	length: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] + state[shape.source + index];
}
`,
	gate: /* wgsl */ `
struct Shape {
	source: u32,
	destination: u32,
	width: u32,
	count: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	if (index >= shape.count * shape.width) {
		return;
	}
	let row = shape.source + index + (index / shape.width) * shape.width;
	let lead = state[row];
	let up = state[row + shape.width];
	state[shape.destination + index] = lead / (1.0 + exp(-lead)) * up;
}
`,
	convolve: /* wgsl */ `
struct Shape {
	rows: u32,
	stride: u32,
	window: u32,
	count: u32,
	channels: u32,
	taps: u32,
	cold: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let channel = readPlace(place, places) * 64u + local;
	if (channel >= shape.channels) {
		return;
	}
	let tap = shape.taps + 4u * channel;
	let oldest = bitcast<f32>(weights[tap]);
	let older = bitcast<f32>(weights[tap + 1u]);
	let old = bitcast<f32>(weights[tap + 2u]);
	let own = bitcast<f32>(weights[tap + 3u]);
	let cache = shape.window + channel;
	var first = 0.0;
	var second = 0.0;
	var third = 0.0;
	if (shape.cold == 0u) {
		first = state[cache];
		second = state[cache + shape.channels];
		third = state[cache + 2u * shape.channels];
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let at = shape.rows + token * shape.stride + channel;
		let fresh = state[at];
		let sum = oldest * first + older * second + old * third + own * fresh;
		state[at] = sum / (1.0 + exp(-sum));
		first = second;
		second = third;
		third = fresh;
	}
	state[cache] = first;
	state[cache + shape.channels] = second;
	state[cache + 2u * shape.channels] = third;
}
`,
	unit: /* wgsl */ `
struct Shape {
	base: u32,
	stride: u32,
	rows: u32,
	width: u32,
	count: u32,
	epsilon: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.count * shape.rows;
	let start = shape.base + (row / shape.rows) * shape.stride + (row % shape.rows) * shape.width;
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[start + lane];
			squares = squares + value * value;
		}
	}
	let scale = inverseSqrt(sumPartials(local, squares) + bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[start + lane] = state[start + lane] * scale;
		}
	}
}
`,
	decay: /* wgsl */ `
struct Shape {
	base: u32,
	stride: u32,
	width: u32,
	count: u32,
	bias: u32,
	factor: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> biases: array<u32>;
@group(0) @binding(2) var<storage, read> factors: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
fn computeLogOnePlus(value: f32) -> f32 {
	let sum = 1.0 + value;
	if (sum == 1.0) {
		return value;
	}
	return log(sum) * (value / (sum - 1.0));
}

@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let head = index % shape.width;
	let at = shape.base + token * shape.stride + head;
	let raised = state[at] + bitcast<f32>(biases[shape.bias + head]);
	var softplus = raised;
	if (raised <= 20.0) {
		softplus = computeLogOnePlus(exp(raised));
	}
	state[at] = exp(softplus * bitcast<f32>(factors[shape.factor + head]));
}
`,
	recur: /* wgsl */ `
struct Shape {
	rows: u32,
	cells: u32,
	destination: u32,
	spacing: u32,
	count: u32,
	keys: u32,
	values: u32,
	width: u32,
	stride: u32,
	cold: u32,
	scale: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let head = index / shape.width;
	if (head >= shape.values) {
		return;
	}
	let line = index % shape.width;
	let lane = (head % shape.keys) * shape.width;
	let cell = shape.cells + (head * shape.width + line) * shape.width;
	let channels = (2u * shape.keys + shape.values) * shape.width;
	let inner = shape.values * shape.width;
	let outScale = bitcast<f32>(shape.scale);
	if (shape.count > 1u && shape.width <= 128u) {
		var rowS: array<f32, 128>;
		if (shape.cold == 1u) {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = 0.0;
			}
		} else {
			for (var column = 0u; column < shape.width; column += 1u) {
				rowS[column] = state[cell + column];
			}
		}
		for (var token = 0u; token < shape.count; token += 1u) {
			let row = shape.rows + token * shape.stride;
			let query = row + lane;
			let key = row + shape.keys * shape.width + lane;
			let value = row + 2u * shape.keys * shape.width + head * shape.width;
			let beta = state[row + channels + inner + head];
			let decay = state[row + channels + inner + shape.values + head];
			var one = 0.0;
			var two = 0.0;
			var three = 0.0;
			var four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] * decay;
				let second = rowS[column + 1u] * decay;
				let third = rowS[column + 2u] * decay;
				let fourth = rowS[column + 3u] * decay;
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[key + column];
				two = two + second * state[key + column + 1u];
				three = three + third * state[key + column + 2u];
				four = four + fourth * state[key + column + 3u];
			}
			let predicted = (one + two) + (three + four);
			let change = (state[value + line] - predicted) * beta;
			one = 0.0;
			two = 0.0;
			three = 0.0;
			four = 0.0;
			for (var column = 0u; column < shape.width; column += 4u) {
				let first = rowS[column] + change * state[key + column];
				let second = rowS[column + 1u] + change * state[key + column + 1u];
				let third = rowS[column + 2u] + change * state[key + column + 2u];
				let fourth = rowS[column + 3u] + change * state[key + column + 3u];
				rowS[column] = first;
				rowS[column + 1u] = second;
				rowS[column + 2u] = third;
				rowS[column + 3u] = fourth;
				one = one + first * state[query + column];
				two = two + second * state[query + column + 1u];
				three = three + third * state[query + column + 2u];
				four = four + fourth * state[query + column + 3u];
			}
			state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
		}
		for (var column = 0u; column < shape.width; column += 1u) {
			state[cell + column] = rowS[column];
		}
		return;
	}
	if (shape.cold == 1u) {
		for (var column = 0u; column < shape.width; column += 1u) {
			state[cell + column] = 0.0;
		}
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let row = shape.rows + token * shape.stride;
		let query = row + lane;
		let key = row + shape.keys * shape.width + lane;
		let value = row + 2u * shape.keys * shape.width + head * shape.width;
		let beta = state[row + channels + inner + head];
		let decay = state[row + channels + inner + shape.values + head];
		var one = 0.0;
		var two = 0.0;
		var three = 0.0;
		var four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = state[at] * decay;
			let second = state[at + 1u] * decay;
			let third = state[at + 2u] * decay;
			let fourth = state[at + 3u] * decay;
			state[at] = first;
			state[at + 1u] = second;
			state[at + 2u] = third;
			state[at + 3u] = fourth;
			one = one + first * state[key + column];
			two = two + second * state[key + column + 1u];
			three = three + third * state[key + column + 2u];
			four = four + fourth * state[key + column + 3u];
		}
		let predicted = (one + two) + (three + four);
		let change = (state[value + line] - predicted) * beta;
		one = 0.0;
		two = 0.0;
		three = 0.0;
		four = 0.0;
		for (var column = 0u; column < shape.width; column += 4u) {
			let at = cell + column;
			let first = state[at] + change * state[key + column];
			let second = state[at + 1u] + change * state[key + column + 1u];
			let third = state[at + 2u] + change * state[key + column + 2u];
			let fourth = state[at + 3u] + change * state[key + column + 3u];
			state[at] = first;
			state[at + 1u] = second;
			state[at + 2u] = third;
			state[at + 3u] = fourth;
			one = one + first * state[query + column];
			two = two + second * state[query + column + 1u];
			three = three + third * state[query + column + 2u];
			four = four + fourth * state[query + column + 3u];
		}
		state[shape.destination + token * shape.spacing + head * shape.width + line] = ((one + two) + (three + four)) * outScale;
	}
}
`,
	pool: /* wgsl */ `
struct Shape {
	source: u32,
	count: u32,
	width: u32,
	gain: u32,
	epsilon: u32,
	destination: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) local: u32) {
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[shape.destination + lane] = 0.0;
	}
	for (var token = 0u; token < shape.count; token += 1u) {
		let row = shape.source + token * shape.width;
		var squares = 0.0;
		for (var lane = local; lane < shape.width; lane += 64u) {
			let value = state[row + lane];
			squares = squares + value * value;
		}
		let scale = inverseSqrt(sumPartials(local, squares) / f32(shape.width) + bitcast<f32>(shape.epsilon));
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[shape.destination + lane] = state[shape.destination + lane] + bitcast<f32>(weights[shape.gain + lane]) * state[row + lane] * scale;
		}
	}
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[shape.destination + lane] = state[shape.destination + lane] / f32(shape.count);
	}
}
`,
	lora: /* wgsl */ `
struct Shape {
	mode: u32,
	matrix: u32,
	scratch: u32,
	offset: u32,
	stride: u32,
	rows: u32,
	columns: u32,
	rank: u32,
	count: u32,
	factor: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read_write> adapter: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn project(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	let live = item < shape.count * shape.rank;
	let token = item / shape.rank;
	let index = item % shape.rank;
	var sum = 0.0;
	if (live) {
		let input = shape.offset + token * shape.columns;
		let weight = shape.matrix + index * shape.columns;
		for (var column = local; column < shape.columns; column += 64u) {
			sum = sum + state[input + column] * adapter[weight + column];
		}
	}
	let total = sumPartials(local, sum);
	if (live && local == 0u) {
		adapter[shape.scratch + item] = total;
	}
}

@compute @workgroup_size(64)
fn accumulate(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places) * 64u + local;
	if (item >= shape.count * shape.rows) {
		return;
	}
	let token = item / shape.rows;
	let out = item % shape.rows;
	let hidden = shape.scratch + token * shape.rank;
	let weight = shape.matrix + out * shape.rank;
	var sum = 0.0;
	for (var index = 0u; index < shape.rank; index += 1u) {
		sum = sum + adapter[weight + index] * adapter[hidden + index];
	}
	let at = shape.offset + token * shape.stride + out;
	state[at] = state[at] + bitcast<f32>(shape.factor) * sum;
}
`,
	select: /* wgsl */ `
struct Shape {
	mode: u32,
	source: u32,
	scratch: u32,
	destination: u32,
	length: u32,
	limit: u32,
	blocks: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> bestVals: array<f32, 64>;
var<workgroup> bestIds: array<u32, 64>;
var<workgroup> candVals: array<f32, 64>;
var<workgroup> candIds: array<u32, 64>;
var<workgroup> anyBetter: atomic<u32>;

fn isBetter(valA: f32, idA: u32, valB: f32, idB: u32) -> bool {
	if (idB == 0xffffffffu) {
		return idA != 0xffffffffu;
	}
	if (idA == 0xffffffffu) {
		return false;
	}
	if (valA != valB) {
		return valA > valB;
	}
	return idA < idB;
}

@compute @workgroup_size(64)
fn argmax1(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let group = place.x;
	let step = shape.blocks * 64u;
	var bestVal = -3.4028234663852886e38;
	var bestId = 0xffffffffu;
	for (var idx = group * 64u + local; idx < shape.length; idx += step) {
		let val = bitcast<f32>(state[shape.source + idx]);
		if (isBetter(val, idx, bestVal, bestId)) {
			bestVal = val;
			bestId = idx;
		}
	}
	bestVals[local] = bestVal;
	bestIds[local] = bestId;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			let otherVal = bestVals[local + span];
			let otherId = bestIds[local + span];
			if (isBetter(otherVal, otherId, bestVals[local], bestIds[local])) {
				bestVals[local] = otherVal;
				bestIds[local] = otherId;
			}
		}
		workgroupBarrier();
	}
	if (local == 0u) {
		let out = shape.scratch + group * 2u;
		state[out] = bestIds[0];
		state[out + 1u] = bitcast<u32>(bestVals[0]);
	}
}

@compute @workgroup_size(64)
fn argmax2(@builtin(local_invocation_index) local: u32) {
	var bestVal = -3.4028234663852886e38;
	var bestId = 0xffffffffu;
	for (var idx = local; idx < shape.blocks; idx += 64u) {
		let off = shape.scratch + idx * 2u;
		let id = state[off];
		let val = bitcast<f32>(state[off + 1u]);
		if (isBetter(val, id, bestVal, bestId)) {
			bestVal = val;
			bestId = id;
		}
	}
	bestVals[local] = bestVal;
	bestIds[local] = bestId;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			let otherVal = bestVals[local + span];
			let otherId = bestIds[local + span];
			if (isBetter(otherVal, otherId, bestVals[local], bestIds[local])) {
				bestVals[local] = otherVal;
				bestIds[local] = otherId;
			}
		}
		workgroupBarrier();
	}
	if (local == 0u) {
		state[shape.destination] = bestIds[0];
		state[shape.destination + 1u] = bitcast<u32>(bestVals[0]);
	}
}

@compute @workgroup_size(64)
fn topk1(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let group = place.x;
	let k = shape.limit;
	bestVals[local] = -3.4028234663852886e38;
	bestIds[local] = 0xffffffffu;
	if (local == 0u) {
		atomicStore(&anyBetter, 0u);
	}
	workgroupBarrier();
	let chunk = (shape.length + shape.blocks - 1u) / shape.blocks;
	let start = group * chunk;
	let end = min(shape.length, start + chunk);
	let rounds = (end - min(start, end) + 63u) / 64u;
	for (var r = 0u; r < rounds; r += 1u) {
		let idx = start + r * 64u + local;
		var candId = 0xffffffffu;
		var candVal = -3.4028234663852886e38;
		if (idx < end) {
			let val = bitcast<f32>(state[shape.source + idx]);
			if (isBetter(val, idx, bestVals[k - 1u], bestIds[k - 1u])) {
				candId = idx;
				candVal = val;
				atomicStore(&anyBetter, 1u);
			}
		}
		candIds[local] = candId;
		candVals[local] = candVal;
		workgroupBarrier();
		if (local == 0u && atomicLoad(&anyBetter) != 0u) {
			for (var j = 0u; j < 64u; j += 1u) {
				let cid = candIds[j];
				if (cid == 0xffffffffu) {
					continue;
				}
				let cval = candVals[j];
				if (!isBetter(cval, cid, bestVals[k - 1u], bestIds[k - 1u])) {
					continue;
				}
				var pos = k - 1u;
				while (pos > 0u && isBetter(cval, cid, bestVals[pos - 1u], bestIds[pos - 1u])) {
					bestVals[pos] = bestVals[pos - 1u];
					bestIds[pos] = bestIds[pos - 1u];
					pos -= 1u;
				}
				bestVals[pos] = cval;
				bestIds[pos] = cid;
			}
			atomicStore(&anyBetter, 0u);
		}
		workgroupBarrier();
	}
	if (local < k) {
		let out = shape.scratch + (group * k + local) * 2u;
		state[out] = bestIds[local];
		state[out + 1u] = bitcast<u32>(bestVals[local]);
	}
}

@compute @workgroup_size(64)
fn topk2(@builtin(local_invocation_index) local: u32) {
	let k = shape.limit;
	bestVals[local] = -3.4028234663852886e38;
	bestIds[local] = 0xffffffffu;
	if (local == 0u) {
		atomicStore(&anyBetter, 0u);
	}
	workgroupBarrier();
	let total = shape.blocks * k;
	let rounds = (total + 63u) / 64u;
	for (var r = 0u; r < rounds; r += 1u) {
		let idx = r * 64u + local;
		var candId = 0xffffffffu;
		var candVal = -3.4028234663852886e38;
		if (idx < total) {
			let off = shape.scratch + idx * 2u;
			let id = state[off];
			let val = bitcast<f32>(state[off + 1u]);
			if (isBetter(val, id, bestVals[k - 1u], bestIds[k - 1u])) {
				candId = id;
				candVal = val;
				atomicStore(&anyBetter, 1u);
			}
		}
		candIds[local] = candId;
		candVals[local] = candVal;
		workgroupBarrier();
		if (local == 0u && atomicLoad(&anyBetter) != 0u) {
			for (var j = 0u; j < 64u; j += 1u) {
				let cid = candIds[j];
				if (cid == 0xffffffffu) {
					continue;
				}
				let cval = candVals[j];
				if (!isBetter(cval, cid, bestVals[k - 1u], bestIds[k - 1u])) {
					continue;
				}
				var pos = k - 1u;
				while (pos > 0u && isBetter(cval, cid, bestVals[pos - 1u], bestIds[pos - 1u])) {
					bestVals[pos] = bestVals[pos - 1u];
					bestIds[pos] = bestIds[pos - 1u];
					pos -= 1u;
				}
				bestVals[pos] = cval;
				bestIds[pos] = cid;
			}
			atomicStore(&anyBetter, 0u);
		}
		workgroupBarrier();
	}
	if (local < k) {
		let out = shape.destination + local * 2u;
		state[out] = bestIds[local];
		state[out + 1u] = bitcast<u32>(bestVals[local]);
	}
}
`,
	outer: /* wgsl */ `
struct Shape {
	leftOffset: u32,
	leftStride: u32,
	rightOffset: u32,
	rightStride: u32,
	destination: u32,
	rows: u32,
	columns: u32,
	count: u32,
	scale: u32,
	accumulate: u32,
}

@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read_write> outGrad: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> tileLeft: array<f32, 1024>;
var<workgroup> tileRight: array<f32, 1024>;

@compute @workgroup_size(256)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
) {
	let rowBase = place.x * 32u;
	let colBase = place.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let rowGroup = local / 16u;
	let colGroup = local % 16u;
	let chunks = (shape.count + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let column = colBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let tok = chunk * 32u + k;
			let at = k * 32u + loaderRow;
			var lVal = 0.0;
			if (tok < shape.count && row < shape.rows) {
				lVal = state[shape.leftOffset + tok * shape.leftStride + row];
			}
			tileLeft[at] = lVal;
			var rVal = 0.0;
			if (tok < shape.count && column < shape.columns) {
				rVal = state[shape.rightOffset + tok * shape.rightStride + column];
			}
			tileRight[at] = rVal;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let cOff = colGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let l0 = tileLeft[base + rOff];
			let l1 = tileLeft[base + rOff + 1u];
			let r0 = tileRight[base + cOff];
			let r1 = tileRight[base + cOff + 1u];
			p00 = p00 + l0 * r0;
			p01 = p01 + l0 * r1;
			p10 = p10 + l1 * r0;
			p11 = p11 + l1 * r1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let factor = bitcast<f32>(shape.scale);
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let c0 = colBase + colGroup * 2u;
	let c1 = c0 + 1u;
	if (r0 < shape.rows && c0 < shape.columns) {
		let dst = shape.destination + r0 * shape.columns + c0;
		outGrad[dst] = select(factor * s00, outGrad[dst] + factor * s00, shape.accumulate == 1u);
	}
	if (r0 < shape.rows && c1 < shape.columns) {
		let dst = shape.destination + r0 * shape.columns + c1;
		outGrad[dst] = select(factor * s01, outGrad[dst] + factor * s01, shape.accumulate == 1u);
	}
	if (r1 < shape.rows && c0 < shape.columns) {
		let dst = shape.destination + r1 * shape.columns + c0;
		outGrad[dst] = select(factor * s10, outGrad[dst] + factor * s10, shape.accumulate == 1u);
	}
	if (r1 < shape.rows && c1 < shape.columns) {
		let dst = shape.destination + r1 * shape.columns + c1;
		outGrad[dst] = select(factor * s11, outGrad[dst] + factor * s11, shape.accumulate == 1u);
	}
}
`,
	adamw: /* wgsl */ `
struct Shape {
	mode: u32,
	offset: u32,
	length: u32,
	blocks: u32,
	gradScale: u32,
	clip: u32,
	rate: u32,
	decay: u32,
	beta1: u32,
	beta2: u32,
	corr1: u32,
	corr2: u32,
	epsilon: u32,
}

@group(0) @binding(0) var<storage, read_write> params: array<f32>;
@group(0) @binding(1) var<storage, read_write> grads: array<f32>;
@group(0) @binding(2) var<storage, read_write> firsts: array<f32>;
@group(0) @binding(3) var<storage, read_write> seconds: array<f32>;
@group(0) @binding(4) var<storage, read_write> scalars: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn norm(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let group = readPlace(place, places);
	let stride = shape.blocks * 64u;
	let scale = bitcast<f32>(shape.gradScale);
	var sum = 0.0;
	for (var idx = group * 64u + local; idx < shape.length; idx += stride) {
		let val = grads[shape.offset + idx] * scale;
		sum = sum + val * val;
	}
	let total = sumPartials(local, sum);
	if (local == 0u && group < shape.blocks) {
		scalars[4u + group] = total;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + firsts[0] + seconds[0];
	}
}

@compute @workgroup_size(64)
fn reduce(@builtin(local_invocation_index) local: u32) {
	var sum = 0.0;
	for (var idx = local; idx < shape.blocks; idx += 64u) {
		sum = sum + scalars[4u + idx];
	}
	let normSq = sumPartials(local, sum);
	if (local == 0u) {
		let clip = bitcast<f32>(shape.clip);
		let l2 = sqrt(normSq);
		var clipScale = 1.0;
		if (clip > 0.0 && l2 > clip) {
			clipScale = clip / (l2 + 1e-12);
		}
		scalars[2u] = normSq;
		scalars[3u] = clipScale;
	}
	if (shape.mode == 99u) {
		params[0] = params[0] + grads[0] + firsts[0] + seconds[0];
	}
}

@compute @workgroup_size(64)
fn update(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= shape.length) {
		return;
	}
	let at = shape.offset + idx;
	let scale = bitcast<f32>(shape.gradScale) * scalars[3u];
	let g = grads[at] * scale;
	let beta1 = bitcast<f32>(shape.beta1);
	let beta2 = bitcast<f32>(shape.beta2);
	let m = beta1 * firsts[at] + (1.0 - beta1) * g;
	let v = beta2 * seconds[at] + (1.0 - beta2) * g * g;
	firsts[at] = m;
	seconds[at] = v;
	let mHat = m / bitcast<f32>(shape.corr1);
	let vHat = v / bitcast<f32>(shape.corr2);
	let rate = bitcast<f32>(shape.rate);
	let retain = 1.0 - rate * bitcast<f32>(shape.decay);
	params[at] = params[at] * retain - (rate * mHat) / (sqrt(vHat) + bitcast<f32>(shape.epsilon));
}
`,
	route: /* wgsl */ `
struct Shape {
	logits: u32,
	stride: u32,
	routes: u32,
	weights: u32,
	count: u32,
	experts: u32,
	used: u32,
	fault: u32,
	mask: u32,
	counts: u32,
	lists: u32,
	listed: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> flags: array<u32, 64>;
${PASS_FRAGMENTS.place}
fn readLogit(row: u32, expert: u32) -> f32 {
	return bitcast<f32>(state[row + expert]);
}

fn follows(probability: f32, expert: u32, bound: f32, last: u32) -> bool {
	return probability < bound || (probability == bound && expert > last);
}

fn joinFlags(local: u32, value: u32) -> u32 {
	flags[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			flags[local] = flags[local] | flags[local + span];
		}
		workgroupBarrier();
	}
	let joined = flags[0];
	workgroupBarrier();
	return joined;
}

@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let token = readPlace(place, places) * 64u + local;
	if (token >= shape.count) {
		return;
	}
	let row = shape.logits + token * shape.stride;
	var peak = -3.4028234663852886e38;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		peak = max(peak, readLogit(row, expert));
	}
	var mass = 0.0;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		mass = mass + exp(readLogit(row, expert) - peak);
	}
	let base = token * shape.used;
	var bound = 3.4028234663852886e38;
	var last = 0u;
	var selected = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		var best = shape.experts;
		var top = 0.0;
		for (var expert = 0u; expert < shape.experts; expert += 1u) {
			let probability = exp(readLogit(row, expert) - peak) / mass;
			if (follows(probability, expert, bound, last) && (best == shape.experts || probability > top)) {
				best = expert;
				top = probability;
			}
		}
		if (best == shape.experts) {
			best = slot;
			top = 0.0;
		}
		state[shape.routes + base + slot] = best;
		state[shape.weights + base + slot] = bitcast<u32>(top);
		selected = selected + top;
		bound = top;
		last = best;
	}
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let at = shape.weights + base + slot;
		let weight = select(1.0 / f32(shape.used), bitcast<f32>(state[at]) / selected, selected > 0.0);
		state[at] = bitcast<u32>(weight);
	}
}

@compute @workgroup_size(64)
fn tally(@builtin(local_invocation_index) local: u32) {
	let items = shape.count * shape.used;
	var fault = 0u;
	for (var at = local; at < shape.count * shape.experts; at += 64u) {
		let bits = state[shape.logits + (at / shape.experts) * shape.stride + at % shape.experts];
		fault = fault | select(0u, 1u, (bits & 0x7f800000u) == 0x7f800000u);
	}
	for (var item = local; item < items; item += 64u) {
		fault = fault | select(0u, 1u, state[shape.routes + item] >= shape.experts);
	}
	let faults = joinFlags(local, fault);
	if (local == 0u) {
		state[shape.fault] = state[shape.fault] | faults;
	}
	let words = (shape.experts + 31u) / 32u;
	for (var word = local; word < words; word += 64u) {
		var bits = 0u;
		for (var item = 0u; item < items; item += 1u) {
			let expert = state[shape.routes + item];
			if (expert < shape.experts && expert / 32u == word) {
				bits = bits | (1u << (expert % 32u));
			}
		}
		state[shape.mask + word] = bits;
	}
	if (shape.listed == 1u) {
		for (var expert = local; expert < shape.experts; expert += 64u) {
			var size = 0u;
			for (var item = 0u; item < items; item += 1u) {
				size = size + select(0u, 1u, state[shape.routes + item] == expert);
			}
			state[shape.counts + expert + 1u] = size;
		}
		storageBarrier();
		if (local == 0u) {
			state[shape.counts] = 0u;
			for (var expert = 0u; expert < shape.experts; expert += 1u) {
				let at = shape.counts + expert + 1u;
				state[at] = state[at] + state[at - 1u];
			}
		}
		storageBarrier();
		for (var expert = local; expert < shape.experts; expert += 64u) {
			var at = state[shape.counts + expert];
			for (var item = 0u; item < items; item += 1u) {
				if (state[shape.routes + item] == expert) {
					state[shape.lists + at] = item;
					at = at + 1u;
				}
			}
		}
	}
}
`,
	mixture: /* wgsl */ `
struct Shape {
	output: u32,
	outputStride: u32,
	weights: u32,
	used: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	width: u32,
	accumulate: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	var total = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let item = token * shape.used + slot;
		total = total + state[shape.weights + item] * state[shape.output + item * shape.outputStride + lane];
	}
	let address = shape.destination + token * shape.destinationStride + lane;
	state[address] = select(total, state[address] + total, shape.accumulate == 1u);
}
`,
	factor: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	width: u32,
	scale: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.width;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.width;
	let value = state[shape.source + token * shape.sourceStride + lane];
	state[shape.destination + token * shape.destinationStride + lane] = value * bitcast<f32>(shape.scale);
}
`,
})

/**
 * Holds the WGSL backward and loss-strip shader sources used by `GraphicsBackward` and GPU `score`
 * across `llama` and `qwen35` (including Gated DeltaNet reverse-time recurrence and `z > 20`
 * piecewise softplus derivatives).
 *
 * @remarks
 * `mixtureBwd` binds the state as 32-bit words, so its routed indices, prefix counts, and item lists
 * read as integers and its floats through `bitcast<f32>`, and binds the gradient slab second. Its
 * entries own every element they write, so none takes an atomic. `combine` runs one workgroup an
 * item: it writes the item's output gradient row as its routing weight times its token's upstream
 * row, and its routing weight gradient as the dot product of that upstream row with its expert output
 * row. `router` runs one invocation a token: it zeroes the token's logit gradient row and writes each
 * routed expert's entry as `w * (g - sum(w * g))` over the token's routing weights `w` and their
 * gradients `g`. `gather` writes each token's row as the sum of its routed items' rows. `outer` runs
 * one invocation an element of the stacked `[experts, rows, columns]` gradient: it sums, over the
 * expert's routed items in the prefix counts and item lists, the item's source row element times its
 * spread input row element, scaled by the scale, so an expert no item routed to sums to zero and
 * writes zero where the accumulate flag is 0.
 *
 * @example
 * ```ts
 * BACKWARD_PASS_SOURCES.lossStrip.includes('fn stats(') // true
 * ```
 */
export const BACKWARD_PASS_SOURCES: Readonly<
	Record<
		| 'lossStrip'
		| 'lossCache'
		| 'normBwd'
		| 'swigluBwd'
		| 'gateBwd'
		| 'attendBwd'
		| 'unitBwd'
		| 'convolveBwd'
		| 'deltaRecurBwd'
		| 'deltaDecayBwd'
		| 'scatterEmb'
		| 'scaleCopy'
		| 'mixtureBwd',
		string
	>
> = Object.freeze({
	lossStrip: /* wgsl */ `
struct Shape {
	logits: u32,
	targets: u32,
	stats: u32,
	logprobs: u32,
	scalars: u32,
	rows: u32,
	width: u32,
	v0: u32,
	firstStrip: u32,
	gradScale: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read_write> accum: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> partials: array<f32, 64>;
${PASS_FRAGMENTS.place}
fn peakPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = max(partials[local], partials[local + span]);
		}
		workgroupBarrier();
	}
	let peak = partials[0];
	workgroupBarrier();
	return peak;
}

fn sumPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = partials[local] + partials[local + span];
		}
		workgroupBarrier();
	}
	let total = partials[0];
	workgroupBarrier();
	return total;
}

@compute @workgroup_size(64)
fn stats(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.rows;
	let rowOff = shape.logits + row * shape.width;
	var stripMax = -3.4028234663852886e38;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			stripMax = max(stripMax, state[rowOff + c]);
		}
	}
	let peak = peakPartials(local, stripMax);
	let statOff = shape.stats + row * 3u;
	var prevMax = -3.4028234663852886e38;
	var prevSum = 0.0;
	if (live && shape.firstStrip == 0u) {
		prevMax = accum[statOff];
		prevSum = accum[statOff + 1u];
	}
	let newMax = max(peak, prevMax);
	var sum = 0.0;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			sum = sum + exp(state[rowOff + c] - newMax);
		}
	}
	let stripSum = sumPartials(local, sum);
	if (live && local == 0u) {
		var rescaled = prevSum;
		if (prevSum > 0.0 && newMax > prevMax) {
			rescaled = prevSum * exp(prevMax - newMax);
		}
		accum[statOff] = newMax;
		accum[statOff + 1u] = rescaled + stripSum;
		let targetId = tokens[shape.targets + row];
		if (targetId >= shape.v0 && targetId < shape.v0 + shape.width) {
			accum[statOff + 2u] = state[rowOff + (targetId - shape.v0)];
		} else if (shape.firstStrip == 1u) {
			accum[statOff + 2u] = 0.0;
		}
	}
}

@compute @workgroup_size(64)
fn grad(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let idx = readPlace(place, places) * 64u + local;
	let row = idx / shape.width;
	if (row >= shape.rows) {
		return;
	}
	let col = idx % shape.width;
	let statOff = shape.stats + row * 3u;
	let maxVal = accum[statOff];
	let sumExp = accum[statOff + 1u];
	let logZ = maxVal + log(sumExp);
	let at = shape.logits + row * shape.width + col;
	let prob = exp(state[at] - logZ);
	let targetId = tokens[shape.targets + row];
	let indicator = select(0.0, 1.0, shape.v0 + col == targetId);
	state[at] = bitcast<f32>(shape.gradScale) * (prob - indicator);
}

@compute @workgroup_size(64)
fn finalize(@builtin(local_invocation_index) local: u32) {
	var lossAcc = 0.0;
	for (var row = local; row < shape.rows; row += 64u) {
		let statOff = shape.stats + row * 3u;
		let lp = accum[statOff + 2u] - (accum[statOff] + log(accum[statOff + 1u]));
		accum[shape.logprobs + row] = lp;
		lossAcc = lossAcc - lp;
	}
	let totalLoss = sumPartials(local, lossAcc);
	if (local == 0u) {
		accum[shape.scalars] = accum[shape.scalars] + totalLoss;
	}
	if (shape.rows == 0xffffffffu) {
		accum[0] = state[0] + f32(tokens[0]);
	}
}
`,
	lossCache: /* wgsl */ `
struct Shape {
	logits: u32,
	targets: u32,
	stats: u32,
	logprobs: u32,
	scalars: u32,
	rows: u32,
	width: u32,
	v0: u32,
	firstStrip: u32,
	gradScale: u32,
	cacheStride: u32,
	peaks: u32,
	numStrips: u32,
	stripIndex: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read_write> accum: array<f32>;
@group(0) @binding(3) var<storage, read_write> cache: array<u32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> partials: array<f32, 64>;
${PASS_FRAGMENTS.place}
fn peakPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = max(partials[local], partials[local + span]);
		}
		workgroupBarrier();
	}
	let peak = partials[0];
	workgroupBarrier();
	return peak;
}

fn sumPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = partials[local] + partials[local + span];
		}
		workgroupBarrier();
	}
	let total = partials[0];
	workgroupBarrier();
	return total;
}

@compute @workgroup_size(64)
fn stats(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.rows;
	let rowOff = shape.logits + row * shape.width;
	var stripMax = -3.4028234663852886e38;
	if (live) {
		for (var c = local; c < shape.width; c += 64u) {
			stripMax = max(stripMax, state[rowOff + c]);
		}
	}
	let peak = peakPartials(local, stripMax);
	let statOff = shape.stats + row * 3u;
	var prevMax = -3.4028234663852886e38;
	var prevSum = 0.0;
	if (live && shape.firstStrip == 0u) {
		prevMax = accum[statOff];
		prevSum = accum[statOff + 1u];
	}
	let newMax = max(peak, prevMax);
	let pairs = (shape.width + 1u) >> 1u;
	let cacheBase = row * shape.cacheStride + (shape.v0 >> 1u);
	var sum = 0.0;
	if (live) {
		for (var pair = local; pair < pairs; pair += 64u) {
			let col0 = pair * 2u;
			let z0 = state[rowOff + col0];
			let e0 = exp(z0 - peak);
			sum = sum + e0;
			var e1 = 0.0;
			if (col0 + 1u < shape.width) {
				let z1 = state[rowOff + col0 + 1u];
				e1 = exp(z1 - peak);
				sum = sum + e1;
			}
			cache[cacheBase + pair] = pack2x16float(vec2<f32>(e0, e1));
		}
	}
	let stripSum = sumPartials(local, sum);
	if (live && local == 0u) {
		var rescaled = prevSum;
		if (prevSum > 0.0 && newMax > prevMax) {
			rescaled = prevSum * exp(prevMax - newMax);
		}
		var scaledStrip = stripSum;
		if (newMax > peak) {
			scaledStrip = stripSum * exp(peak - newMax);
		}
		accum[statOff] = newMax;
		accum[statOff + 1u] = rescaled + scaledStrip;
		let targetId = tokens[shape.targets + row];
		if (targetId >= shape.v0 && targetId < shape.v0 + shape.width) {
			accum[statOff + 2u] = state[rowOff + (targetId - shape.v0)];
		} else if (shape.firstStrip == 1u) {
			accum[statOff + 2u] = 0.0;
		}
		accum[shape.peaks + row * shape.numStrips + shape.stripIndex] = peak;
	}
}

@compute @workgroup_size(64)
fn grad(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let pairs = (shape.width + 1u) >> 1u;
	let idx = readPlace(place, places) * 64u + local;
	let row = idx / pairs;
	if (row >= shape.rows) {
		return;
	}
	let pair = idx % pairs;
	let col0 = pair * 2u;
	let statOff = shape.stats + row * 3u;
	let logZ = accum[statOff] + log(accum[statOff + 1u]);
	let peak = accum[shape.peaks + row * shape.numStrips + shape.stripIndex];
	let factor = exp(peak - logZ);
	let targetId = tokens[shape.targets + row];
	let gScale = bitcast<f32>(shape.gradScale);
	let rel = unpack2x16float(cache[row * shape.cacheStride + (shape.v0 >> 1u) + pair]);
	let base = shape.logits + row * shape.width + col0;
	let ind0 = select(0.0, 1.0, shape.v0 + col0 == targetId);
	state[base] = gScale * (rel.x * factor - ind0);
	if (col0 + 1u < shape.width) {
		let ind1 = select(0.0, 1.0, shape.v0 + col0 + 1u == targetId);
		state[base + 1u] = gScale * (rel.y * factor - ind1);
	}
}
`,
	normBwd: /* wgsl */ `
struct Shape {
	xOffset: u32,
	dyOffset: u32,
	dxOffset: u32,
	gainOffset: u32,
	dGainOffset: u32,
	scalesOffset: u32,
	rows: u32,
	width: u32,
	epsilon: u32,
	accumulateDx: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> gain: array<u32>;
@group(0) @binding(2) var<storage, read_write> dGain: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn dx(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.rows;
	let xBase = shape.xOffset + row * shape.width;
	let dyBase = shape.dyOffset + row * shape.width;
	let dxBase = shape.dxOffset + row * shape.width;
	var sq = 0.0;
	var dot = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let xv = state[xBase + lane];
			let dyv = state[dyBase + lane];
			let gv = bitcast<f32>(gain[shape.gainOffset + lane]);
			sq = sq + xv * xv;
			dot = dot + gv * dyv * xv;
		}
	}
	let sqSum = sumPartials(local, sq);
	let dotSum = sumPartials(local, dot);
	let scale = inverseSqrt(sqSum / f32(shape.width) + bitcast<f32>(shape.epsilon));
	let coeff = (scale * scale / f32(shape.width)) * dotSum;
	if (live) {
		if (local == 0u) {
			state[shape.scalesOffset + row] = scale;
		}
		for (var lane = local; lane < shape.width; lane += 64u) {
			let xv = state[xBase + lane];
			let dyv = state[dyBase + lane];
			let gv = bitcast<f32>(gain[shape.gainOffset + lane]);
			let val = scale * (gv * dyv - coeff * xv);
			let dst = dxBase + lane;
			state[dst] = select(val, state[dst] + val, shape.accumulateDx == 1u);
		}
	}
	if (shape.rows == 0xffffffffu) {
		dGain[0] = dGain[0];
	}
}

@compute @workgroup_size(64)
fn dgain(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let lane = readPlace(place, places) * 64u + local;
	if (lane >= shape.width) {
		return;
	}
	var acc = 0.0;
	for (var row = 0u; row < shape.rows; row += 1u) {
		let scale = state[shape.scalesOffset + row];
		let xv = state[shape.xOffset + row * shape.width + lane];
		let dyv = state[shape.dyOffset + row * shape.width + lane];
		acc = acc + dyv * xv * scale;
	}
	let dst = shape.dGainOffset + lane;
	dGain[dst] = dGain[dst] + acc;
	if (shape.rows == 0xffffffffu) {
		dGain[dst] = dGain[dst] + bitcast<f32>(gain[0]);
	}
}
`,
	swigluBwd: /* wgsl */ `
struct Shape {
	gated: u32,
	dy: u32,
	dGated: u32,
	width: u32,
	count: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= shape.count * shape.width) {
		return;
	}
	let tok = idx / shape.width;
	let lane = idx % shape.width;
	let src = shape.gated + tok * 2u * shape.width + lane;
	let g = state[src];
	let u = state[src + shape.width];
	let grad = state[shape.dy + idx];
	let sig = 1.0 / (1.0 + exp(-g));
	let dst = shape.dGated + tok * 2u * shape.width + lane;
	state[dst] = grad * u * sig * (1.0 + g * (1.0 - sig));
	state[dst + shape.width] = grad * g * sig;
}
`,
	gateBwd: /* wgsl */ `
struct Shape {
	attended: u32,
	rawGate: u32,
	rawStride: u32,
	head: u32,
	queries: u32,
	dy: u32,
	dAttended: u32,
	dGate: u32,
	count: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let width = shape.queries * shape.head;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= shape.count * width) {
		return;
	}
	let tok = idx / width;
	let rem = idx % width;
	let h = rem / shape.head;
	let lane = rem % shape.head;
	let a = state[shape.attended + idx];
	let g = state[shape.rawGate + tok * shape.rawStride + h * 2u * shape.head + shape.head + lane];
	let dyv = state[shape.dy + idx];
	let sig = 1.0 / (1.0 + exp(-g));
	state[shape.dAttended + idx] = dyv * sig;
	state[shape.dGate + idx] = dyv * a * sig * (1.0 - sig);
}
`,
	attendBwd: /* wgsl */ `
struct Shape {
	queries: u32,
	keys: u32,
	values: u32,
	attended: u32,
	statsM: u32,
	statsL: u32,
	dAttended: u32,
	dQueries: u32,
	dKeys: u32,
	dValues: u32,
	startPos: u32,
	count: u32,
	totalLen: u32,
	heads: u32,
	groups: u32,
	width: u32,
	scale: u32,
	statsD: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

var<workgroup> partials: array<f32, 64>;
var<workgroup> sharedScores: array<f32, 32>;
var<workgroup> sharedProbs: array<f32, 32>;
var<workgroup> tileP: array<f32, 1040>;
var<workgroup> vecA: array<f32, 512>;
var<workgroup> vecB: array<f32, 512>;
var<workgroup> accA: array<f32, 512>;
var<workgroup> accB: array<f32, 512>;
${PASS_FRAGMENTS.place}
fn sumPartials(local: u32, value: f32) -> f32 {
	partials[local] = value;
	workgroupBarrier();
	for (var span = 32u; span > 0u; span >>= 1u) {
		if (local < span) {
			partials[local] = partials[local] + partials[local + span];
		}
		workgroupBarrier();
	}
	let total = partials[0];
	workgroupBarrier();
	return total;
}

@compute @workgroup_size(64)
fn fwdStats(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	if (item >= shape.count * shape.heads) {
		return;
	}
	let r = item / shape.heads;
	let h = item % shape.heads;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let qOff = shape.queries + r * qWidth + h * shape.width;
	let outOff = shape.attended + r * qWidth + h * shape.width;
	let positions = shape.startPos + r + 1u;
	let scale = bitcast<f32>(shape.scale);
	for (var lane = local; lane < shape.width; lane += 64u) {
		vecA[lane] = state[qOff + lane];
		accA[lane] = 0.0;
	}
	workgroupBarrier();
	var mPrev = -3.4028234663852886e38;
	var lPrev = 0.0;
	let row = local % 16u;
	let qtr = local / 16u;
	for (var uStart = 0u; uStart < positions; uStart += 16u) {
		let reach = min(16u, positions - uStart);
		for (var t = 0u; t < reach; t += 1u) {
			let kOff = shape.keys + (uStart + t) * kvSpan + g * shape.width;
			var sPart = 0.0;
			for (var lane = local; lane < shape.width; lane += 64u) {
				sPart = sPart + vecA[lane] * state[kOff + lane];
			}
			tileP[t * 65u + local] = sPart;
		}
		workgroupBarrier();
		var qSum = 0.0;
		if (row < reach) {
			let base = row * 65u + qtr * 16u;
			for (var j = 0u; j < 16u; j += 1u) {
				qSum = qSum + tileP[base + j];
			}
		}
		partials[local] = qSum;
		workgroupBarrier();
		if (local < 16u) {
			let s = (partials[local] + partials[local + 16u] + partials[local + 32u] + partials[local + 48u]) * scale;
			sharedScores[local] = select(-3.4028234663852886e38, s, local < reach);
		}
		workgroupBarrier();
		var mTile = sharedScores[0];
		for (var t = 1u; t < reach; t += 1u) {
			mTile = max(mTile, sharedScores[t]);
		}
		let mNew = max(mPrev, mTile);
		let alpha = select(exp(mPrev - mNew), 0.0, uStart == 0u);
		if (local < 16u) {
			sharedProbs[local] = select(0.0, exp(sharedScores[local] - mNew), local < reach);
		}
		workgroupBarrier();
		var tileMass = 0.0;
		for (var t = 0u; t < reach; t += 1u) {
			tileMass = tileMass + sharedProbs[t];
		}
		lPrev = lPrev * alpha + tileMass;
		mPrev = mNew;
		for (var lane = local; lane < shape.width; lane += 64u) {
			var acc = accA[lane] * alpha;
			for (var t = 0u; t < reach; t += 1u) {
				let vOff = shape.values + (uStart + t) * kvSpan + g * shape.width;
				acc = acc + sharedProbs[t] * state[vOff + lane];
			}
			accA[lane] = acc;
		}
		workgroupBarrier();
	}
	if (local == 0u) {
		state[shape.statsM + item] = mPrev;
		state[shape.statsL + item] = lPrev;
	}
	let invL = 1.0 / lPrev;
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[outOff + lane] = accA[lane] * invL;
	}
}

@compute @workgroup_size(64)
fn prepDelta(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	let live = item < shape.count * shape.heads;
	let r = item / shape.heads;
	let h = item % shape.heads;
	let qWidth = shape.heads * shape.width;
	let aOff = shape.attended + r * qWidth + h * shape.width;
	let daOff = shape.dAttended + r * qWidth + h * shape.width;
	var dLocal = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			dLocal = dLocal + state[aOff + lane] * state[daOff + lane];
		}
	}
	let dVal = sumPartials(local, dLocal);
	if (live && local == 0u) {
		state[shape.statsD + item] = dVal;
	}
}

@compute @workgroup_size(64)
fn bwdQ(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	if (item >= shape.count * shape.heads) {
		return;
	}
	let r = item / shape.heads;
	let h = item % shape.heads;
	let ratio = shape.heads / shape.groups;
	let g = h / ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let qOff = shape.queries + r * qWidth + h * shape.width;
	let daOff = shape.dAttended + r * qWidth + h * shape.width;
	let dqOff = shape.dQueries + r * qWidth + h * shape.width;
	let m = state[shape.statsM + item];
	let invL = 1.0 / state[shape.statsL + item];
	let dVal = state[shape.statsD + item];
	let scale = bitcast<f32>(shape.scale);
	let positions = shape.startPos + r + 1u;
	for (var lane = local; lane < shape.width; lane += 64u) {
		vecA[lane] = state[qOff + lane];
		vecB[lane] = state[daOff + lane];
		accA[lane] = 0.0;
	}
	workgroupBarrier();
	let row = local % 16u;
	let qtr = local / 16u;
	for (var uStart = 0u; uStart < positions; uStart += 8u) {
		let reach = min(8u, positions - uStart);
		for (var t = 0u; t < reach; t += 1u) {
			let kOff = shape.keys + (uStart + t) * kvSpan + g * shape.width;
			let vOff = shape.values + (uStart + t) * kvSpan + g * shape.width;
			var sPart = 0.0;
			var dvPart = 0.0;
			for (var lane = local; lane < shape.width; lane += 64u) {
				sPart = sPart + vecA[lane] * state[kOff + lane];
				dvPart = dvPart + vecB[lane] * state[vOff + lane];
			}
			tileP[t * 65u + local] = sPart;
			tileP[(8u + t) * 65u + local] = dvPart;
		}
		workgroupBarrier();
		var qSum = 0.0;
		let tIdx = row % 8u;
		if (tIdx < reach) {
			let base = row * 65u + qtr * 16u;
			for (var j = 0u; j < 16u; j += 1u) {
				qSum = qSum + tileP[base + j];
			}
		}
		partials[local] = qSum;
		workgroupBarrier();
		if (local < reach) {
			let scoreDot = partials[local] + partials[local + 16u] + partials[local + 32u] + partials[local + 48u];
			let dvDot = partials[local + 8u] + partials[local + 24u] + partials[local + 40u] + partials[local + 56u];
			let prob = exp(scoreDot * scale - m) * invL;
			sharedScores[local] = prob * (dvDot - dVal) * scale;
		}
		workgroupBarrier();
		for (var lane = local; lane < shape.width; lane += 64u) {
			var acc = accA[lane];
			for (var t = 0u; t < reach; t += 1u) {
				let kOff = shape.keys + (uStart + t) * kvSpan + g * shape.width;
				acc = acc + sharedScores[t] * state[kOff + lane];
			}
			accA[lane] = acc;
		}
		workgroupBarrier();
	}
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[dqOff + lane] = accA[lane];
	}
}

@compute @workgroup_size(64)
fn bwdKV(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	if (item >= shape.totalLen * shape.groups) {
		return;
	}
	let u = item / shape.groups;
	let g = item % shape.groups;
	let segEnd = shape.startPos + shape.count;
	if (u >= segEnd) {
		return;
	}
	let rStart = select(0u, u - shape.startPos, u > shape.startPos);
	let ratio = shape.heads / shape.groups;
	let nPairs = (shape.count - rStart) * ratio;
	let qWidth = shape.heads * shape.width;
	let kvSpan = shape.groups * shape.width;
	let kOff = shape.keys + u * kvSpan + g * shape.width;
	let vOff = shape.values + u * kvSpan + g * shape.width;
	let dkOff = shape.dKeys + u * kvSpan + g * shape.width;
	let dvOff = shape.dValues + u * kvSpan + g * shape.width;
	let scale = bitcast<f32>(shape.scale);
	for (var lane = local; lane < shape.width; lane += 64u) {
		vecA[lane] = state[kOff + lane];
		vecB[lane] = state[vOff + lane];
		accA[lane] = 0.0;
		accB[lane] = 0.0;
	}
	workgroupBarrier();
	let row = local % 16u;
	let qtr = local / 16u;
	for (var pStart = 0u; pStart < nPairs; pStart += 8u) {
		let reach = min(8u, nPairs - pStart);
		for (var t = 0u; t < reach; t += 1u) {
			let p = pStart + t;
			let r = rStart + p / ratio;
			let h = g * ratio + (p % ratio);
			let qOff = shape.queries + r * qWidth + h * shape.width;
			let daOff = shape.dAttended + r * qWidth + h * shape.width;
			var sPart = 0.0;
			var dvPart = 0.0;
			for (var lane = local; lane < shape.width; lane += 64u) {
				sPart = sPart + state[qOff + lane] * vecA[lane];
				dvPart = dvPart + state[daOff + lane] * vecB[lane];
			}
			tileP[t * 65u + local] = sPart;
			tileP[(8u + t) * 65u + local] = dvPart;
		}
		workgroupBarrier();
		var qSum = 0.0;
		let tIdx = row % 8u;
		if (tIdx < reach) {
			let base = row * 65u + qtr * 16u;
			for (var j = 0u; j < 16u; j += 1u) {
				qSum = qSum + tileP[base + j];
			}
		}
		partials[local] = qSum;
		workgroupBarrier();
		if (local < reach) {
			let scoreDot = partials[local] + partials[local + 16u] + partials[local + 32u] + partials[local + 48u];
			let dvDot = partials[local + 8u] + partials[local + 24u] + partials[local + 40u] + partials[local + 56u];
			let p = pStart + local;
			let r = rStart + p / ratio;
			let h = g * ratio + (p % ratio);
			let statIdx = r * shape.heads + h;
			let m = state[shape.statsM + statIdx];
			let l = state[shape.statsL + statIdx];
			let dVal = state[shape.statsD + statIdx];
			let prob = exp(scoreDot * scale - m) / l;
			sharedProbs[local] = prob;
			sharedScores[local] = prob * (dvDot - dVal) * scale;
		}
		workgroupBarrier();
		for (var lane = local; lane < shape.width; lane += 64u) {
			var dkAcc = accA[lane];
			var dvAcc = accB[lane];
			for (var t = 0u; t < reach; t += 1u) {
				let p = pStart + t;
				let r = rStart + p / ratio;
				let h = g * ratio + (p % ratio);
				let qOff = shape.queries + r * qWidth + h * shape.width;
				let daOff = shape.dAttended + r * qWidth + h * shape.width;
				dkAcc = dkAcc + sharedScores[t] * state[qOff + lane];
				dvAcc = dvAcc + sharedProbs[t] * state[daOff + lane];
			}
			accA[lane] = dkAcc;
			accB[lane] = dvAcc;
		}
		workgroupBarrier();
	}
	for (var lane = local; lane < shape.width; lane += 64u) {
		state[dkOff + lane] = state[dkOff + lane] + accA[lane];
		state[dvOff + lane] = state[dvOff + lane] + accB[lane];
	}
}
`,
	unitBwd: /* wgsl */ `
struct Shape {
	uOffset: u32,
	uStride: u32,
	yOffset: u32,
	yStride: u32,
	dyOffset: u32,
	dyStride: u32,
	duOffset: u32,
	duStride: u32,
	heads: u32,
	width: u32,
	count: u32,
	epsilon: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let row = readPlace(place, places);
	let live = row < shape.count * shape.heads;
	let tok = row / shape.heads;
	let h = row % shape.heads;
	let uBase = shape.uOffset + tok * shape.uStride + h * shape.width;
	let yBase = shape.yOffset + tok * shape.yStride + h * shape.width;
	let dyBase = shape.dyOffset + tok * shape.dyStride + h * shape.width;
	let duBase = shape.duOffset + tok * shape.duStride + h * shape.width;
	var sq = 0.0;
	var dot = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let uv = state[uBase + lane];
			sq = sq + uv * uv;
			dot = dot + state[yBase + lane] * state[dyBase + lane];
		}
	}
	let r = inverseSqrt(sumPartials(local, sq) + bitcast<f32>(shape.epsilon));
	let yDot = sumPartials(local, dot);
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[duBase + lane] = r * (state[dyBase + lane] - state[yBase + lane] * yDot);
		}
	}
}
`,
	convolveBwd: /* wgsl */ `
struct Shape {
	preConv: u32,
	convSum: u32,
	windowIn: u32,
	dy: u32,
	dsFuture: u32,
	dx: u32,
	tapsOffset: u32,
	dTapsOffset: u32,
	count: u32,
	channels: u32,
	writeTaps: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> taps: array<u32>;
@group(0) @binding(2) var<storage, read_write> dTaps: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn fwd(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let c = readPlace(place, places) * 64u + local;
	if (c >= shape.channels) {
		return;
	}
	let tapBase = shape.tapsOffset + 4u * c;
	let w0 = bitcast<f32>(taps[tapBase]);
	let w1 = bitcast<f32>(taps[tapBase + 1u]);
	let w2 = bitcast<f32>(taps[tapBase + 2u]);
	let w3 = bitcast<f32>(taps[tapBase + 3u]);
	var x0 = state[shape.windowIn + c];
	var x1 = state[shape.windowIn + shape.channels + c];
	var x2 = state[shape.windowIn + 2u * shape.channels + c];
	for (var t = 0u; t < shape.count; t += 1u) {
		let fresh = state[shape.preConv + t * shape.channels + c];
		let s = w0 * x0 + w1 * x1 + w2 * x2 + w3 * fresh;
		state[shape.convSum + t * shape.channels + c] = s;
		state[shape.dx + t * shape.channels + c] = s / (1.0 + exp(-s));
		x0 = x1;
		x1 = x2;
		x2 = fresh;
	}
	if (shape.count == 0xffffffffu) {
		dTaps[0] = dTaps[0];
	}
}

@compute @workgroup_size(64)
fn bwd(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let c = readPlace(place, places) * 64u + local;
	if (c >= shape.channels) {
		return;
	}
	let tapBase = shape.tapsOffset + 4u * c;
	let w0 = bitcast<f32>(taps[tapBase]);
	let w1 = bitcast<f32>(taps[tapBase + 1u]);
	let w2 = bitcast<f32>(taps[tapBase + 2u]);
	let w3 = bitcast<f32>(taps[tapBase + 3u]);
	// Compute ds[0..count-1] in place into convSum buffer, keeping dsFuture[0..2] in registers.
	let f0 = state[shape.dsFuture + c];
	let f1 = state[shape.dsFuture + shape.channels + c];
	let f2 = state[shape.dsFuture + 2u * shape.channels + c];
	var dw0 = 0.0;
	var dw1 = 0.0;
	var dw2 = 0.0;
	var dw3 = 0.0;
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.channels + c;
		let s = state[shape.convSum + idx];
		let sig = 1.0 / (1.0 + exp(-s));
		let ds = state[shape.dy + idx] * sig * (1.0 + s * (1.0 - sig));
		state[shape.convSum + idx] = ds;
		if (shape.writeTaps == 1u) {
			var x0 = 0.0;
			if (t < 3u) {
				x0 = state[shape.windowIn + t * shape.channels + c];
			} else {
				x0 = state[shape.preConv + (t - 3u) * shape.channels + c];
			}
			var x1 = 0.0;
			if (t < 2u) {
				x1 = state[shape.windowIn + (t + 1u) * shape.channels + c];
			} else {
				x1 = state[shape.preConv + (t - 2u) * shape.channels + c];
			}
			var x2 = 0.0;
			if (t < 1u) {
				x2 = state[shape.windowIn + (t + 2u) * shape.channels + c];
			} else {
				x2 = state[shape.preConv + (t - 1u) * shape.channels + c];
			}
			let x3 = state[shape.preConv + idx];
			dw0 = dw0 + ds * x0;
			dw1 = dw1 + ds * x1;
			dw2 = dw2 + ds * x2;
			dw3 = dw3 + ds * x3;
		}
	}
	if (shape.writeTaps == 1u) {
		let dBase = shape.dTapsOffset + 4u * c;
		dTaps[dBase] = dTaps[dBase] + dw0;
		dTaps[dBase + 1u] = dTaps[dBase + 1u] + dw1;
		dTaps[dBase + 2u] = dTaps[dBase + 2u] + dw2;
		dTaps[dBase + 3u] = dTaps[dBase + 3u] + dw3;
	}
	for (var t = 0u; t < shape.count; t += 1u) {
		let ds0 = state[shape.convSum + t * shape.channels + c];
		var ds1 = f0;
		if (t + 1u < shape.count) {
			ds1 = state[shape.convSum + (t + 1u) * shape.channels + c];
		}
		var ds2 = f1;
		if (t + 2u < shape.count) {
			ds2 = state[shape.convSum + (t + 2u) * shape.channels + c];
		} else if (t + 2u == shape.count) {
			ds2 = f0;
		}
		var ds3 = f2;
		if (t + 3u < shape.count) {
			ds3 = state[shape.convSum + (t + 3u) * shape.channels + c];
		} else if (t + 3u == shape.count) {
			ds3 = f0;
		} else if (t + 3u == shape.count + 1u) {
			ds3 = f1;
		}
		state[shape.dx + t * shape.channels + c] = w3 * ds0 + w2 * ds1 + w1 * ds2 + w0 * ds3;
	}
	var nextF0 = f0;
	var nextF1 = f1;
	var nextF2 = f2;
	if (shape.count >= 3u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = state[shape.convSum + shape.channels + c];
		nextF2 = state[shape.convSum + 2u * shape.channels + c];
	} else if (shape.count == 2u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = state[shape.convSum + shape.channels + c];
		nextF2 = f0;
	} else if (shape.count == 1u) {
		nextF0 = state[shape.convSum + c];
		nextF1 = f0;
		nextF2 = f1;
	}
	state[shape.dsFuture + c] = nextF0;
	state[shape.dsFuture + shape.channels + c] = nextF1;
	state[shape.dsFuture + 2u * shape.channels + c] = nextF2;
}
`,
	deltaRecurBwd: /* wgsl */ `
struct Shape {
	qOffset: u32,
	kOffset: u32,
	vOffset: u32,
	betaOffset: u32,
	logOffset: u32,
	sInOffset: u32,
	sOutOffset: u32,
	outOffset: u32,
	dOutOffset: u32,
	dStateOffset: u32,
	dqHeadOffset: u32,
	dkHeadOffset: u32,
	dvOffset: u32,
	dBetaOffset: u32,
	dLogOffset: u32,
	wyScratch: u32,
	count: u32,
	keys: u32,
	values: u32,
	width: u32,
	scale: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
@compute @workgroup_size(64)
fn wyLam(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let h = readPlace(place, places) * 64u + local;
	let H = shape.values;
	if (h >= H) {
		return;
	}
	let M = shape.count;
	let lamOff = shape.wyScratch;
	var acc = 0.0;
	for (var t = 0u; t < M; t += 1u) {
		acc = acc + state[shape.logOffset + t * H + h];
		state[lamOff + h * M + t] = acc;
	}
}

@compute @workgroup_size(64)
fn wyGram(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let CC = M * M;
	let HCC = H * CC;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCC) {
		return;
	}
	let h = idx / CC;
	let r = idx % CC;
	let t = r / M;
	let s = r % M;
	let lamOff = shape.wyScratch;
	let kkOff = lamOff + H * M;
	let aaOff = kkOff + HCC;
	let ppOff = aaOff + HCC;
	if (s > t) {
		state[kkOff + idx] = 0.0;
		state[aaOff + idx] = 0.0;
		state[ppOff + idx] = 0.0;
		return;
	}
	let g = h % shape.keys;
	let qBase = shape.qOffset + (t * shape.keys + g) * D;
	let ktBase = shape.kOffset + (t * shape.keys + g) * D;
	let ksBase = shape.kOffset + (s * shape.keys + g) * D;
	var dotQK = 0.0;
	var dotKK = 0.0;
	for (var d = 0u; d < D; d += 1u) {
		let ks = state[ksBase + d];
		dotQK = dotQK + state[qBase + d] * ks;
		if (s < t) {
			dotKK = dotKK + state[ktBase + d] * ks;
		}
	}
	let a = exp(state[lamOff + h * M + t] - state[lamOff + h * M + s]);
	state[kkOff + idx] = select(0.0, dotKK, s < t);
	state[aaOff + idx] = a;
	state[ppOff + idx] = a * dotQK;
}

@compute @workgroup_size(64)
fn wySolve(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let HC = H * M;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HC) {
		return;
	}
	let h = idx / M;
	let c = idx % M;
	let CC = M * M;
	let HCC = H * CC;
	let lamOff = shape.wyScratch;
	let kkOff = lamOff + HC;
	let aaOff = kkOff + HCC;
	let ttOff = aaOff + 2u * HCC;
	for (var t = 0u; t < M; t += 1u) {
		let outIdx = ttOff + (h * M + t) * M + c;
		if (t < c) {
			state[outIdx] = 0.0;
			continue;
		}
		var acc = select(0.0, 1.0, t == c);
		let betaT = state[shape.betaOffset + t * H + h];
		for (var m = c; m < t; m += 1u) {
			let e = (h * M + t) * M + m;
			acc = acc - (betaT * state[aaOff + e] * state[kkOff + e]) * state[ttOff + (h * M + m) * M + c];
		}
		state[outIdx] = acc;
	}
}

@compute @workgroup_size(64)
fn wyProjB(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let t = rem / D;
	let line = rem % D;
	let g = h % shape.keys;
	let lamOff = shape.wyScratch;
	let uuOff = lamOff + HC + 6u * H * M * M;
	let ccOff = uuOff + HCD;
	let bbOff = ccOff + HCD;
	let sRow = shape.sInOffset + (h * D + line) * D;
	let qBase = shape.qOffset + (t * shape.keys + g) * D;
	let kBase = shape.kOffset + (t * shape.keys + g) * D;
	var uVal = 0.0;
	var cVal = 0.0;
	for (var col = 0u; col < D; col += 1u) {
		let sVal = state[sRow + col];
		uVal = uVal + sVal * state[kBase + col];
		cVal = cVal + sVal * state[qBase + col];
	}
	state[uuOff + idx] = uVal;
	state[ccOff + idx] = cVal;
	let betaT = state[shape.betaOffset + t * H + h];
	let aT = exp(state[lamOff + h * M + t]);
	let vVal = state[shape.vOffset + (t * H + h) * D + line];
	state[bbOff + idx] = betaT * (vVal - aT * uVal);
}

@compute @workgroup_size(64)
fn wySolveR(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let t = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch;
	let ttOff = lamOff + HC + 3u * H * M * M;
	let bbOff = lamOff + HC + 6u * H * M * M + 2u * HCD;
	let rrOff = bbOff + HCD;
	var acc = 0.0;
	for (var s = 0u; s <= t; s += 1u) {
		acc = acc + state[ttOff + (h * M + t) * M + s] * state[bbOff + (h * M + s) * D + d];
	}
	state[rrOff + idx] = acc;
}

@compute @workgroup_size(64)
fn wyFwdOut(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let t = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch;
	let ppOff = lamOff + HC + 2u * H * M * M;
	let ccOff = lamOff + HC + 6u * H * M * M + HCD;
	let rrOff = ccOff + 2u * HCD;
	let aT = exp(state[lamOff + h * M + t]);
	var acc = aT * state[ccOff + idx];
	for (var s = 0u; s <= t; s += 1u) {
		acc = acc + state[ppOff + (h * M + t) * M + s] * state[rrOff + (h * M + s) * D + d];
	}
	let scale = bitcast<f32>(shape.scale);
	state[shape.outOffset + (t * H + h) * D + d] = acc * scale;
}

@compute @workgroup_size(64)
fn wyFwdState(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let DD = D * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= H * DD) {
		return;
	}
	let h = idx / DD;
	let rem = idx % DD;
	let line = rem / D;
	let col = rem % D;
	let g = h % shape.keys;
	let HC = H * M;
	let lamOff = shape.wyScratch;
	let aaOff = lamOff + HC + H * M * M;
	let rrOff = lamOff + HC + 6u * H * M * M + 3u * HC * D;
	let last = M - 1u;
	let aEnd = exp(state[lamOff + h * M + last]);
	var acc = aEnd * state[shape.sInOffset + idx];
	for (var s = 0u; s < M; s += 1u) {
		let eS = state[aaOff + (h * M + last) * M + s];
		let rVal = state[rrOff + (h * M + s) * D + line];
		let kVal = state[shape.kOffset + (s * shape.keys + g) * D + col];
		acc = acc + eS * rVal * kVal;
	}
	state[shape.sOutOffset + idx] = acc;
}

@compute @workgroup_size(64)
fn wyBwdDSK(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let s = rem / D;
	let line = rem % D;
	let g = h % shape.keys;
	let lamOff = shape.wyScratch;
	let aaOff = lamOff + HC + H * M * M;
	let ppOff = aaOff + H * M * M;
	let dskOff = lamOff + HC + 6u * H * M * M + 4u * HCD;
	let drOff = dskOff + HCD;
	let dsRow = shape.dStateOffset + (h * D + line) * D;
	let kBase = shape.kOffset + (s * shape.keys + g) * D;
	var dsk = 0.0;
	for (var col = 0u; col < D; col += 1u) {
		dsk = dsk + state[dsRow + col] * state[kBase + col];
	}
	state[dskOff + idx] = dsk;
	let eS = state[aaOff + (h * M + (M - 1u)) * M + s];
	let scale = bitcast<f32>(shape.scale);
	var drAcc = eS * dsk;
	for (var t = s; t < M; t += 1u) {
		let pVal = state[ppOff + (h * M + t) * M + s];
		let oVal = scale * state[shape.dOutOffset + (t * H + h) * D + line];
		drAcc = drAcc + pVal * oVal;
	}
	state[drOff + idx] = drAcc;
}

@compute @workgroup_size(64)
fn wyBwdDB(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let s = rem / D;
	let d = rem % D;
	let lamOff = shape.wyScratch;
	let ttOff = lamOff + HC + 3u * H * M * M;
	let drOff = lamOff + HC + 6u * H * M * M + 5u * HCD;
	let dbOff = drOff + HCD;
	var acc = 0.0;
	for (var t = s; t < M; t += 1u) {
		acc = acc + state[ttOff + (h * M + t) * M + s] * state[drOff + (h * M + t) * D + d];
	}
	state[dbOff + idx] = acc;
	state[shape.dvOffset + (s * H + h) * D + d] = state[shape.betaOffset + s * H + h] * acc;
}

@compute @workgroup_size(64)
fn wyBwdPairs(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let CC = M * M;
	let HCC = H * CC;
	let HC = H * M;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCC) {
		return;
	}
	let h = idx / CC;
	let r = idx % CC;
	let t = r / M;
	let s = r % M;
	let lamOff = shape.wyScratch;
	let dpOff = lamOff + HC + 4u * HCC;
	let dlOff = dpOff + HCC;
	if (s > t) {
		state[dpOff + idx] = 0.0;
		state[dlOff + idx] = 0.0;
		return;
	}
	let rrOff = lamOff + HC + 6u * HCC + 3u * HCD;
	let dbOff = rrOff + 3u * HCD;
	let scale = bitcast<f32>(shape.scale);
	let oBase = shape.dOutOffset + (t * H + h) * D;
	let rBase = rrOff + (h * M + s) * D;
	let dbBase = dbOff + (h * M + t) * D;
	var dotOR = 0.0;
	var dotDBR = 0.0;
	for (var d = 0u; d < D; d += 1u) {
		let rVal = state[rBase + d];
		dotOR = dotOR + (scale * state[oBase + d]) * rVal;
		if (s < t) {
			dotDBR = dotDBR + state[dbBase + d] * rVal;
		}
	}
	state[dpOff + idx] = dotOR;
	state[dlOff + idx] = select(0.0, -dotDBR, s < t);
}

@compute @workgroup_size(64)
fn wyBwdQK(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HCD) {
		return;
	}
	let h = idx / (M * D);
	let rem = idx % (M * D);
	let u = rem / D;
	let col = rem % D;
	let g = h % shape.keys;
	let lamOff = shape.wyScratch;
	let aaOff = lamOff + HC + HCC;
	let dpOff = lamOff + HC + 4u * HCC;
	let dlOff = dpOff + HCC;
	let rrOff = lamOff + HC + 6u * HCC + 3u * HCD;
	let dbOff = rrOff + 3u * HCD;
	let aU = exp(state[lamOff + h * M + u]);
	let eU = exp(state[lamOff + h * M + (M - 1u)] - state[lamOff + h * M + u]);
	let betaU = state[shape.betaOffset + u * H + h];
	let scale = bitcast<f32>(shape.scale);
	var dqAcc = 0.0;
	var dkAcc = 0.0;
	let sHeadBase = shape.sInOffset + h * D * D + col;
	let dsHeadBase = shape.dStateOffset + h * D * D + col;
	let oBaseU = shape.dOutOffset + (u * H + h) * D;
	let rBaseU = rrOff + (h * M + u) * D;
	let dbBaseU = dbOff + (h * M + u) * D;
	for (var line = 0u; line < D; line += 1u) {
		let sInVal = state[sHeadBase + line * D];
		let dStateVal = state[dsHeadBase + line * D];
		let oScaled = scale * state[oBaseU + line];
		let dbVal = state[dbBaseU + line];
		dqAcc = dqAcc + aU * sInVal * oScaled;
		dkAcc = dkAcc + eU * dStateVal * state[rBaseU + line] - aU * sInVal * (betaU * dbVal);
	}
	for (var s = 0u; s <= u; s += 1u) {
		let e = (h * M + u) * M + s;
		let coeff = state[aaOff + e] * state[dpOff + e];
		dqAcc = dqAcc + coeff * state[shape.kOffset + (s * shape.keys + g) * D + col];
	}
	for (var t = u; t < M; t += 1u) {
		let e = (h * M + t) * M + u;
		let coeff = state[aaOff + e] * state[dpOff + e];
		dkAcc = dkAcc + coeff * state[shape.qOffset + (t * shape.keys + g) * D + col];
	}
	for (var s = 0u; s < u; s += 1u) {
		let e = (h * M + u) * M + s;
		let coeff = betaU * state[aaOff + e] * state[dlOff + e];
		dkAcc = dkAcc + coeff * state[shape.kOffset + (s * shape.keys + g) * D + col];
	}
	for (var t = u + 1u; t < M; t += 1u) {
		let e = (h * M + t) * M + u;
		let betaT = state[shape.betaOffset + t * H + h];
		let coeff = betaT * state[aaOff + e] * state[dlOff + e];
		dkAcc = dkAcc + coeff * state[shape.kOffset + (t * shape.keys + g) * D + col];
	}
	let outIdx = (u * H + h) * D + col;
	state[shape.dqHeadOffset + outIdx] = dqAcc;
	state[shape.dkHeadOffset + outIdx] = dkAcc;
}

@compute @workgroup_size(64)
fn wyBwdBetaLam(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= HC) {
		return;
	}
	let h = idx / M;
	let u = idx % M;
	let lamOff = shape.wyScratch;
	let kkOff = lamOff + HC;
	let aaOff = kkOff + HCC;
	let ppOff = aaOff + HCC;
	let dpOff = ppOff + 2u * HCC;
	let dlOff = dpOff + HCC;
	let uuOff = lamOff + HC + 6u * HCC;
	let ccOff = uuOff + HCD;
	let rrOff = ccOff + 2u * HCD;
	let dskOff = rrOff + HCD;
	let dbOff = dskOff + 2u * HCD;
	let dlamOff = dbOff + HCD;
	let rdskOff = dlamOff + HC;
	let aU = exp(state[lamOff + h * M + u]);
	let eU = exp(state[lamOff + h * M + (M - 1u)] - state[lamOff + h * M + u]);
	let betaU = state[shape.betaOffset + u * H + h];
	let scale = bitcast<f32>(shape.scale);
	let hdBase = (h * M + u) * D;
	let tokenBase = (u * H + h) * D;
	var dBetaAcc = 0.0;
	var dlamAcc = 0.0;
	var rdskDot = 0.0;
	for (var d = 0u; d < D; d += 1u) {
		let uVal = state[uuOff + hdBase + d];
		let dbVal = state[dbOff + hdBase + d];
		let rVal = state[rrOff + hdBase + d];
		let oScaled = scale * state[shape.dOutOffset + tokenBase + d];
		dBetaAcc = dBetaAcc + dbVal * (state[shape.vOffset + tokenBase + d] - aU * uVal);
		dlamAcc = dlamAcc + aU * (oScaled * state[ccOff + hdBase + d] - (betaU * dbVal) * uVal);
		rdskDot = rdskDot + rVal * state[dskOff + hdBase + d];
	}
	let rdsk = eU * rdskDot;
	state[rdskOff + h * M + u] = rdsk;
	dlamAcc = dlamAcc - select(0.0, rdsk, u + 1u < M);
	for (var s = 0u; s < u; s += 1u) {
		let e = (h * M + u) * M + s;
		let aaE = state[aaOff + e];
		let kkE = state[kkOff + e];
		let dlE = state[dlOff + e];
		dBetaAcc = dBetaAcc + aaE * kkE * dlE;
		dlamAcc = dlamAcc + state[ppOff + e] * state[dpOff + e] + betaU * aaE * kkE * dlE;
	}
	for (var t = u + 1u; t < M; t += 1u) {
		let e = (h * M + t) * M + u;
		let betaT = state[shape.betaOffset + t * H + h];
		dlamAcc = dlamAcc - (state[ppOff + e] * state[dpOff + e] + betaT * state[aaOff + e] * state[kkOff + e] * state[dlOff + e]);
	}
	state[shape.dBetaOffset + u * H + h] = dBetaAcc;
	state[dlamOff + h * M + u] = dlamAcc;
}

@compute @workgroup_size(64)
fn wyBwdLogSuffix(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let h = readPlace(place, places);
	let H = shape.values;
	let live = h < H;
	let M = shape.count;
	let D = shape.width;
	let DD = D * D;
	let HC = H * M;
	let CC = M * M;
	let HCC = H * CC;
	let HCD = HC * D;
	let lamOff = shape.wyScratch;
	let dlamOff = lamOff + HC + 6u * HCC + 7u * HCD;
	let rdskOff = dlamOff + HC;
	var part = 0.0;
	if (live) {
		let sBase = shape.sInOffset + h * DD;
		let dsBase = shape.dStateOffset + h * DD;
		for (var i = local; i < DD; i += 64u) {
			part = part + state[dsBase + i] * state[sBase + i];
		}
	}
	let daEndState = sumPartials(local, part);
	if (live && local == 0u && M > 0u) {
		var rdskTotal = 0.0;
		for (var s = 0u; s + 1u < M; s += 1u) {
			rdskTotal = rdskTotal + state[rdskOff + h * M + s];
		}
		let last = M - 1u;
		let aEnd = exp(state[lamOff + h * M + last]);
		state[dlamOff + h * M + last] = state[dlamOff + h * M + last] + aEnd * daEndState + rdskTotal;
		var suffix = 0.0;
		for (var rev = 0u; rev < M; rev += 1u) {
			let t = last - rev;
			suffix = suffix + state[dlamOff + h * M + t];
			state[shape.dLogOffset + t * H + h] = suffix;
		}
	}
}

@compute @workgroup_size(64)
fn wyBwdStateUpdate(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let M = shape.count;
	let H = shape.values;
	let D = shape.width;
	let DD = D * D;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= H * DD) {
		return;
	}
	let h = idx / DD;
	let rem = idx % DD;
	let line = rem / D;
	let col = rem % D;
	let g = h % shape.keys;
	let lamOff = shape.wyScratch;
	let scale = bitcast<f32>(shape.scale);
	let aEnd = exp(state[lamOff + h * M + (M - 1u)]);
	var acc = aEnd * state[shape.dStateOffset + idx];
	for (var t = 0u; t < M; t += 1u) {
		let aT = exp(state[lamOff + h * M + t]);
		let qVal = state[shape.qOffset + (t * shape.keys + g) * D + col];
		let kVal = state[shape.kOffset + (t * shape.keys + g) * D + col];
		let oScaled = scale * state[shape.dOutOffset + (t * H + h) * D + line];
		let dvVal = state[shape.dvOffset + (t * H + h) * D + line];
		acc = acc + aT * (oScaled * qVal - dvVal * kVal);
	}
	state[shape.dStateOffset + idx] = acc;
}

@compute @workgroup_size(64)
fn reduceGrouped(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let total = shape.count * shape.keys * shape.width;
	let idx = readPlace(place, places) * 64u + local;
	if (idx >= total) {
		return;
	}
	let kw = shape.keys * shape.width;
	let t = idx / kw;
	let rem = idx % kw;
	let g = rem / shape.width;
	let col = rem % shape.width;
	var dqSum = 0.0;
	var dkSum = 0.0;
	for (var h = g; h < shape.values; h += shape.keys) {
		let off = (t * shape.values + h) * shape.width + col;
		dqSum = dqSum + state[shape.dqHeadOffset + off];
		dkSum = dkSum + state[shape.dkHeadOffset + off];
	}
	state[shape.qOffset + idx] = dqSum;
	state[shape.kOffset + idx] = dkSum;
}
`,
	deltaDecayBwd: /* wgsl */ `
struct Shape {
	alphaRaw: u32,
	betaSig: u32,
	dBeta: u32,
	dDecay: u32,
	dBetaRaw: u32,
	dAlphaRaw: u32,
	biasOffset: u32,
	factorOffset: u32,
	dBiasOffset: u32,
	dFactorOffset: u32,
	count: u32,
	values: u32,
	writeBias: u32,
	writeFactor: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> biases: array<u32>;
@group(0) @binding(2) var<storage, read> factors: array<u32>;
@group(0) @binding(3) var<storage, read_write> grads: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
fn computeLogOnePlus(value: f32) -> f32 {
	let sum = 1.0 + value;
	if (sum == 1.0) {
		return value;
	}
	return log(sum) * (value / (sum - 1.0));
}

@compute @workgroup_size(64)
fn logDecayFwd(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let h = readPlace(place, places) * 64u + local;
	if (h >= shape.values) {
		return;
	}
	let bVal = bitcast<f32>(biases[shape.biasOffset + h]);
	let aVal = bitcast<f32>(factors[shape.factorOffset + h]);
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.values + h;
		let z = state[shape.alphaRaw + idx] + bVal;
		var sp = z;
		if (z <= 20.0) {
			sp = computeLogOnePlus(exp(z));
		}
		state[shape.dDecay + idx] = sp * aVal;
	}
}

@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let h = readPlace(place, places) * 64u + local;
	if (h >= shape.values) {
		return;
	}
	let bVal = bitcast<f32>(biases[shape.biasOffset + h]);
	let aVal = bitcast<f32>(factors[shape.factorOffset + h]);
	var biasAcc = 0.0;
	var factorAcc = 0.0;
	for (var t = 0u; t < shape.count; t += 1u) {
		let idx = t * shape.values + h;
		let b = state[shape.betaSig + idx];
		state[shape.dBetaRaw + idx] = state[shape.dBeta + idx] * b * (1.0 - b);
		let z = state[shape.alphaRaw + idx] + bVal;
		var sp = z;
		if (z <= 20.0) {
			sp = computeLogOnePlus(exp(z));
		}
		let dLog = state[shape.dDecay + idx];
		let ds = dLog * aVal;
		var spPrime = 1.0;
		if (z <= 20.0) {
			if (z >= 0.0) {
				spPrime = 1.0 / (1.0 + exp(-z));
			} else {
				let ez = exp(z);
				spPrime = ez / (1.0 + ez);
			}
		}
		let dAlpha = ds * spPrime;
		state[shape.dAlphaRaw + idx] = dAlpha;
		biasAcc = biasAcc + dAlpha;
		factorAcc = factorAcc + dLog * sp;
	}
	if (shape.writeBias == 1u) {
		let dst = shape.dBiasOffset + h;
		grads[dst] = grads[dst] + biasAcc;
	}
	if (shape.writeFactor == 1u) {
		let dst = shape.dFactorOffset + h;
		grads[dst] = grads[dst] + factorAcc;
	}
}
`,
	scatterEmb: /* wgsl */ `
struct Shape {
	dResidual: u32,
	destination: u32,
	count: u32,
	dimension: u32,
}

@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read_write> grads: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let lane = readPlace(place, places) * 64u + local;
	if (lane >= shape.dimension) {
		return;
	}
	for (var t = 0u; t < shape.count; t += 1u) {
		let id = tokens[t];
		let dst = shape.destination + id * shape.dimension + lane;
		grads[dst] = grads[dst] + state[shape.dResidual + t * shape.dimension + lane];
	}
}
`,
	scaleCopy: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	width: u32,
	scale: u32,
	accumulate: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}
@compute @workgroup_size(64)
fn main(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let idx = readPlace(place, places) * 64u + local;
	let tok = idx / shape.width;
	if (tok >= shape.count) {
		return;
	}
	let lane = idx % shape.width;
	let src = shape.source + tok * shape.sourceStride + lane;
	let dst = shape.destination + tok * shape.destinationStride + lane;
	let val = state[src] * bitcast<f32>(shape.scale);
	state[dst] = select(val, state[dst] + val, shape.accumulate == 1u);
}
`,
	mixtureBwd: /* wgsl */ `
struct Shape {
	source: u32,
	sourceStride: u32,
	output: u32,
	outputStride: u32,
	weights: u32,
	gradients: u32,
	routes: u32,
	counts: u32,
	lists: u32,
	destination: u32,
	destinationStride: u32,
	count: u32,
	used: u32,
	experts: u32,
	rows: u32,
	columns: u32,
	spread: u32,
	scale: u32,
	accumulate: u32,
}

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<storage, read_write> grads: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;
${PASS_FRAGMENTS.place}${PASS_FRAGMENTS.sum}
fn readFloat(address: u32) -> f32 {
	return bitcast<f32>(state[address]);
}

@compute @workgroup_size(64)
fn combine(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let item = readPlace(place, places);
	let live = item < shape.count * shape.used;
	let token = item / shape.used;
	var share = 0.0;
	if (live) {
		let weight = readFloat(shape.weights + item);
		for (var lane = local; lane < shape.columns; lane += 64u) {
			let gradient = readFloat(shape.source + token * shape.sourceStride + lane);
			share = share + gradient * readFloat(shape.output + item * shape.outputStride + lane);
			state[shape.destination + item * shape.destinationStride + lane] = bitcast<u32>(weight * gradient);
		}
	}
	let total = sumPartials(local, share);
	if (live && local == 0u) {
		state[shape.gradients + item] = bitcast<u32>(total);
	}
}

@compute @workgroup_size(64)
fn router(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let token = readPlace(place, places) * 64u + local;
	if (token >= shape.count) {
		return;
	}
	let row = shape.destination + token * shape.destinationStride;
	for (var expert = 0u; expert < shape.experts; expert += 1u) {
		state[row + expert] = 0u;
	}
	let base = token * shape.used;
	var share = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		share = share + readFloat(shape.weights + base + slot) * readFloat(shape.gradients + base + slot);
	}
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		let chosen = state[shape.routes + base + slot];
		if (chosen < shape.experts) {
			let weight = readFloat(shape.weights + base + slot);
			state[row + chosen] = bitcast<u32>(weight * (readFloat(shape.gradients + base + slot) - share));
		}
	}
}

@compute @workgroup_size(64)
fn gather(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let token = index / shape.columns;
	if (token >= shape.count) {
		return;
	}
	let lane = index % shape.columns;
	var total = 0.0;
	for (var slot = 0u; slot < shape.used; slot += 1u) {
		total = total + readFloat(shape.source + (token * shape.used + slot) * shape.sourceStride + lane);
	}
	let address = shape.destination + token * shape.destinationStride + lane;
	state[address] = bitcast<u32>(select(total, readFloat(address) + total, shape.accumulate == 1u));
}

@compute @workgroup_size(64)
fn outer(
	@builtin(local_invocation_index) local: u32,
	@builtin(workgroup_id) place: vec3<u32>,
	@builtin(num_workgroups) places: vec3<u32>,
) {
	let index = readPlace(place, places) * 64u + local;
	let size = shape.rows * shape.columns;
	let chosen = index / size;
	if (chosen >= shape.experts) {
		return;
	}
	let row = (index % size) / shape.columns;
	let column = index % shape.columns;
	var total = 0.0;
	let last = state[shape.counts + chosen + 1u];
	for (var at = state[shape.counts + chosen]; at < last; at += 1u) {
		let item = state[shape.lists + at];
		let left = readFloat(shape.source + item * shape.sourceStride + row);
		total = total + left * readFloat(shape.output + (item / shape.spread) * shape.outputStride + column);
	}
	let address = shape.destination + index;
	let value = total * bitcast<f32>(shape.scale);
	grads[address] = select(value, grads[address] + value, shape.accumulate == 1u);
}
`,
} as const)

/**
 * Keys the global brand an infer error carries, so another installed copy recognizes it.
 *
 * @remarks
 * The key follows the package-and-class form, `Symbol.for('<package>.<ClassName>')`. The brand is
 * a recognition marker and never proof that the class's constructor ran.
 *
 * @example
 * ```ts
 * INFER_ERROR_BRAND === Symbol.for('@orkestrel/infer.InferError') // true
 * ```
 */
export const INFER_ERROR_BRAND: unique symbol = Symbol.for('@orkestrel/infer.InferError')

/**
 * Lists the eight bytes that open every PNG file.
 *
 * @example
 * ```ts
 * PNG_SIGNATURE[1] // 80, the letter P
 * ```
 */
export const PNG_SIGNATURE = Object.freeze([137, 80, 78, 71, 13, 10, 26, 10] as const)

/**
 * Caps each side of a PNG image, as `stb_image`'s `STBI_MAX_DIMENSIONS` does: 2^24 pixels.
 *
 * @example
 * ```ts
 * PNG_DIMENSION_LIMIT // 16777216
 * ```
 */
export const PNG_DIMENSION_LIMIT = 2 ** 24

/**
 * Caps the samples of a PNG image's rows, as `stb_image` does: the width times the channels times
 * the height stays within 2^30, each division truncated.
 *
 * @example
 * ```ts
 * PNG_SAMPLE_LIMIT // 1073741824
 * ```
 */
export const PNG_SAMPLE_LIMIT = 2 ** 30

/**
 * Lists the channels one stored PNG pixel holds, indexed by its colour type, with 0 for a type the
 * format does not define and 1 for a palette index.
 *
 * @example
 * ```ts
 * PNG_CHANNELS[6] // 4: red, green, blue, and alpha
 * ```
 */
export const PNG_CHANNELS = Object.freeze([1, 0, 3, 1, 2, 0, 4] as const)

/**
 * Lists the factor a gray sample below 8 bits is scaled by, indexed by its bit depth, as
 * `stb_image`'s `stbi__depth_scale_table` holds it: 255, 85, and 17 for depths 1, 2, and 4.
 *
 * @example
 * ```ts
 * PNG_DEPTH_SCALES[2] // 85
 * ```
 */
export const PNG_DEPTH_SCALES = Object.freeze([0, 255, 85, 0, 17, 0, 0, 0, 1] as const)

/**
 * Lists the Adam7 interlace passes, each as its first column, its first row, its column step, and
 * its row step.
 *
 * @example
 * ```ts
 * PNG_ADAM7[1] // [4, 0, 8, 8]
 * ```
 */
export const PNG_ADAM7 = Object.freeze([
	Object.freeze([0, 0, 8, 8] as const),
	Object.freeze([4, 0, 8, 8] as const),
	Object.freeze([0, 4, 4, 8] as const),
	Object.freeze([2, 0, 4, 4] as const),
	Object.freeze([0, 2, 2, 4] as const),
	Object.freeze([1, 0, 2, 2] as const),
	Object.freeze([0, 1, 1, 2] as const),
] as const)

/**
 * Lists the order in which a dynamic deflate block stores the lengths of its code-length code, as
 * RFC 1951 § 3.2.7 fixes it.
 *
 * @remarks
 * The PNG decoder's `inflate` and `inflateRaw` read it; no other format in this package inflates.
 *
 * @example
 * ```ts
 * PNG_CODE_ORDER[0] // 16
 * ```
 */
export const PNG_CODE_ORDER = Object.freeze([
	16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
] as const)

/**
 * Lists each deflate length symbol's base length and extra bits, for symbols 257 to 285, as RFC 1951
 * § 3.2.5 fixes them.
 *
 * @remarks
 * The PNG decoder's `inflate` and `inflateRaw` read it.
 *
 * @example
 * ```ts
 * PNG_LENGTH_CODES[28] // [258, 0], symbol 285
 * ```
 */
export const PNG_LENGTH_CODES = Object.freeze(
	[
		[3, 0],
		[4, 0],
		[5, 0],
		[6, 0],
		[7, 0],
		[8, 0],
		[9, 0],
		[10, 0],
		[11, 1],
		[13, 1],
		[15, 1],
		[17, 1],
		[19, 2],
		[23, 2],
		[27, 2],
		[31, 2],
		[35, 3],
		[43, 3],
		[51, 3],
		[59, 3],
		[67, 4],
		[83, 4],
		[99, 4],
		[115, 4],
		[131, 5],
		[163, 5],
		[195, 5],
		[227, 5],
		[258, 0],
	].map((code) => Object.freeze(code)),
)

/**
 * Lists each deflate distance symbol's base distance and extra bits, for symbols 0 to 29, as RFC
 * 1951 § 3.2.5 fixes them.
 *
 * @remarks
 * The PNG decoder's `inflate` and `inflateRaw` read it.
 *
 * @example
 * ```ts
 * PNG_DISTANCE_CODES[4] // [5, 1]
 * ```
 */
export const PNG_DISTANCE_CODES = Object.freeze(
	[
		[1, 0],
		[2, 0],
		[3, 0],
		[4, 0],
		[5, 1],
		[7, 1],
		[9, 2],
		[13, 2],
		[17, 3],
		[25, 3],
		[33, 4],
		[49, 4],
		[65, 5],
		[97, 5],
		[129, 6],
		[193, 6],
		[257, 7],
		[385, 7],
		[513, 8],
		[769, 8],
		[1025, 9],
		[1537, 9],
		[2049, 10],
		[3073, 10],
		[4097, 11],
		[6145, 11],
		[8193, 12],
		[12289, 12],
		[16385, 13],
		[24577, 13],
	].map((code) => Object.freeze(code)),
)

/**
 * Holds the fewest tokens an image takes under llama.cpp's limits for a Qwen vision projector, as
 * `set_limit_image_tokens(8, 4096)` sets them.
 *
 * @example
 * ```ts
 * IMAGE_TOKEN_FLOOR // 8
 * ```
 */
export const IMAGE_TOKEN_FLOOR = 8

/**
 * Holds the most tokens an image takes under llama.cpp's limits for a Qwen vision projector.
 *
 * @example
 * ```ts
 * IMAGE_TOKEN_CEILING // 4096
 * ```
 */
export const IMAGE_TOKEN_CEILING = 4096

/**
 * Holds the fractional bits of a resampling weight, as llama.cpp's `PRECISION_BITS` does: 32 minus 8
 * for the sample minus 2 for headroom.
 *
 * @example
 * ```ts
 * RESAMPLE_PRECISION // 22
 * ```
 */
export const RESAMPLE_PRECISION = 22

/**
 * Caps each side a resize writes, as llama.cpp's resize does: 65,536 pixels.
 *
 * @example
 * ```ts
 * RESAMPLE_LIMIT // 65536
 * ```
 */
export const RESAMPLE_LIMIT = 65_536

/**
 * Holds the bits a JPEG Huffman table's fast lookup reads at once, as `stb_image`'s `FAST_BITS`
 * does.
 *
 * @example
 * ```ts
 * JPEG_FAST_BITS // 9
 * ```
 */
export const JPEG_FAST_BITS = 9

/**
 * Maps each zigzag position of a JPEG block to its natural, row-major position, with 15 more
 * entries that hold 63 so a run past the block's end reads its last position, as
 * `stbi__jpeg_dezigzag` does.
 *
 * @example
 * ```ts
 * JPEG_ZIGZAG[2] // 8
 * ```
 */
export const JPEG_ZIGZAG = Object.freeze([
	0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
	13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
	45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
	63, 63, 63, 63,
] as const)

/**
 * Holds the 12-bit fixed-point constants of `stb_image`'s integer inverse transform, each
 * `(int)(c * 4096 + 0.5f)` of its single-precision literal, truncated toward zero.
 *
 * @remarks
 * In the order `STBI__IDCT_1D` reads them (`stb_image.h` 2.32, lines 2491 to 2526): 0.5411961,
 * -1.847759065, 0.765366865, 1.175875602, 0.298631336, 2.053119869, 3.072711026, 1.501321110,
 * -0.899976223, -2.562915447, -1.961570560, and -0.390180644.
 *
 * @example
 * ```ts
 * JPEG_IDCT[1] // -7567
 * ```
 */
export const JPEG_IDCT = Object.freeze([
	2217, -7567, 3135, 4816, 1223, 8410, 12586, 6149, -3685, -10497, -8034, -1597,
] as const)

/**
 * Holds the fixed-point factors of `stb_image`'s YCbCr to RGB conversion, each
 * `(int)(c * 4096 + 0.5f) << 8` of its single-precision literal.
 *
 * @remarks
 * `red` scales Cr into red (1.402), `green` scales Cr into green (0.71414), `blue` scales Cb into
 * blue (1.772), and `mixed` scales Cb into green (0.34414), as `stbi__YCbCr_to_RGB_row` writes them
 * (`stb_image.h` 2.32, lines 3726 to 3737).
 *
 * @example
 * ```ts
 * JPEG_YCBCR.red // 1470208
 * ```
 */
export const JPEG_YCBCR = Object.freeze({
	red: 1_470_208,
	green: 748_800,
	blue: 1_858_048,
	mixed: 360_960,
})

/**
 * Maps the JPEG markers the decoder reads to their codes, the byte after `0xff`.
 *
 * @remarks
 * `baseline`, `extended`, and `progressive` are the start-of-frame markers `stb_image` admits;
 * every other start-of-frame marker, arithmetic coding's among them, is an unknown marker to it.
 * `restart` is the first of the eight restart markers.
 *
 * @example
 * ```ts
 * JPEG_MARKERS.scan // 218
 * ```
 */
export const JPEG_MARKERS = Object.freeze({
	start: 0xd8,
	end: 0xd9,
	scan: 0xda,
	quantization: 0xdb,
	lines: 0xdc,
	interval: 0xdd,
	huffman: 0xc4,
	baseline: 0xc0,
	extended: 0xc1,
	progressive: 0xc2,
	restart: 0xd0,
	comment: 0xfe,
})

/**
 * Holds the start-of-frame markers of arithmetic coding and the marker that conditions it, which
 * `stb_image` refuses as unknown markers.
 *
 * @example
 * ```ts
 * JPEG_ARITHMETIC.includes(0xc9) // true
 * ```
 */
export const JPEG_ARITHMETIC = Object.freeze([0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf] as const)

/**
 * Holds the start-of-frame markers of lossless and hierarchical Huffman coding, which `stb_image`
 * refuses as unknown markers.
 *
 * @example
 * ```ts
 * JPEG_LOSSLESS.includes(0xc3) // true
 * ```
 */
export const JPEG_LOSSLESS = Object.freeze([0xc3, 0xc5, 0xc6, 0xc7] as const)

/**
 * Holds the byte strings `stb_image` matches in a JPEG file: the `JFIF` and `Adobe` application
 * segment tags, each with its closing zero, and the component identifiers that spell `RGB`.
 *
 * @example
 * ```ts
 * JPEG_TAGS.rgb // [82, 71, 66]
 * ```
 */
export const JPEG_TAGS = Object.freeze({
	jfif: Object.freeze([0x4a, 0x46, 0x49, 0x46, 0] as const),
	adobe: Object.freeze([0x41, 0x64, 0x6f, 0x62, 0x65, 0] as const),
	rgb: Object.freeze([0x52, 0x47, 0x42] as const),
})

/**
 * Maps each GGUF metadata value encoding to the identifier the file stores.
 *
 * @remarks
 * Mirrors the `gguf_metadata_value_type` enumeration of the GGUF specification, in its lowercase
 * names.
 *
 * @example
 * ```ts
 * GGUF_ENCODINGS.string // 8
 * ```
 */
export const GGUF_ENCODINGS = Object.freeze({
	uint8: 0,
	int8: 1,
	uint16: 2,
	int16: 3,
	uint32: 4,
	int32: 5,
	float32: 6,
	bool: 7,
	string: 8,
	array: 9,
	uint64: 10,
	int64: 11,
	float64: 12,
} as const)

/**
 * Maps every ggml tensor type to the identifier a GGUF file stores.
 *
 * @remarks
 * Mirrors the `ggml_type` enumeration of `ggml/include/ggml.h` at llama.cpp commit
 * `8d60873dfb8619f2b5ed31adfbab07cccb40db5c`, in its names without the `GGML_TYPE_` prefix. The
 * enumeration retired the identifiers 4, 5, 31 to 33, and 36 to 38, so no name maps to them. The
 * reader names a format it refuses through this table, and `GGUF_FORMATS` takes each identifier it
 * reads from here.
 *
 * @example
 * ```ts
 * GGML_TYPES.Q8_K // 15
 * ```
 */
export const GGML_TYPES = Object.freeze({
	F32: 0,
	F16: 1,
	Q4_0: 2,
	Q4_1: 3,
	Q5_0: 6,
	Q5_1: 7,
	Q8_0: 8,
	Q8_1: 9,
	Q2_K: 10,
	Q3_K: 11,
	Q4_K: 12,
	Q5_K: 13,
	Q6_K: 14,
	Q8_K: 15,
	IQ2_XXS: 16,
	IQ2_XS: 17,
	IQ3_XXS: 18,
	IQ1_S: 19,
	IQ4_NL: 20,
	IQ3_S: 21,
	IQ2_S: 22,
	IQ4_XS: 23,
	I8: 24,
	I16: 25,
	I32: 26,
	I64: 27,
	F64: 28,
	IQ1_M: 29,
	BF16: 30,
	TQ1_0: 34,
	TQ2_0: 35,
	MXFP4: 39,
	NVFP4: 40,
	Q1_0: 41,
	Q2_0: 42,
	F8_E4M3: 43,
} as const)

/**
 * Maps each tensor format the runtime reads to the identifier a GGUF file stores.
 *
 * @remarks
 * Each identifier is the `GGML_TYPES` one. The reader refuses every other ggml type, `Q8_K`
 * included, with the `FORMAT` code, naming it by its `GGML_TYPES` name and its identifier. A
 * safetensors checkpoint admits only the `SAFETENSORS_FORMATS` members.
 *
 * @example
 * ```ts
 * GGUF_FORMATS.Q4_K // 12
 * ```
 */
export const GGUF_FORMATS = Object.freeze({
	F32: GGML_TYPES.F32,
	F16: GGML_TYPES.F16,
	Q5_0: GGML_TYPES.Q5_0,
	Q8_0: GGML_TYPES.Q8_0,
	Q4_K: GGML_TYPES.Q4_K,
	Q6_K: GGML_TYPES.Q6_K,
	BF16: GGML_TYPES.BF16,
} as const)

/**
 * Lists the safetensors `dtype` values the checkpoint reader reads.
 *
 * @remarks
 * Each value names the `GGUF_FORMATS` format of the same name. The reader refuses every other
 * `dtype` with the `FORMAT` code, so the compressed GGUF formats stay outside a checkpoint.
 *
 * @example
 * ```ts
 * SAFETENSORS_FORMATS.includes('BF16') // true
 * ```
 */
export const SAFETENSORS_FORMATS = Object.freeze([
	'F32',
	'F16',
	'BF16',
] as const satisfies readonly GGUFFormat[])

/**
 * Holds the four bytes that open every GGUF file, `GGUF` in ASCII, read as a little-endian
 * unsigned 32-bit integer.
 *
 * @example
 * ```ts
 * new DataView(bytes.buffer).getUint32(0, true) === GGUF_MAGIC // true for a GGUF file
 * ```
 */
export const GGUF_MAGIC = 0x46554747

/**
 * Lists the GGUF format versions the reader reads.
 *
 * @remarks
 * Versions 2 and 3 share one layout: 64-bit counts and lengths, little-endian. Version 1, with
 * 32-bit counts, and every later version refuse with the `FORMAT` code.
 *
 * @example
 * ```ts
 * GGUF_VERSIONS.includes(3) // true
 * ```
 */
export const GGUF_VERSIONS = Object.freeze([2, 3] as const)

/**
 * Holds the GGUF format version the builder writes.
 *
 * @example
 * ```ts
 * readGGUFHeader(buildGGUF(new Map(), [], new Uint8Array(0)), 32).version // 3
 * ```
 */
export const GGUF_VERSION = 3

/**
 * Holds the tensor-data alignment a GGUF file uses when its `general.alignment` key is absent.
 *
 * @example
 * ```ts
 * alignOffset(33, GGUF_ALIGNMENT) // 64
 * ```
 */
export const GGUF_ALIGNMENT = 32

/**
 * Maps each tensor format the runtime reads to its block: the elements one block holds and the
 * bytes it occupies.
 *
 * @remarks
 * A tensor stores its innermost extent as whole blocks, so the extent is a multiple of `elements`
 * and a row takes `extent / elements * bytes` bytes. `F32`, `F16`, and `BF16` hold one element a
 * block. The quantized formats mirror the block structures of llama.cpp's `ggml-common.h`:
 * `block_q5_0` and `block_q8_0` hold 32 weights, and `block_q4_K` and `block_q6_K` hold 256.
 *
 * @example
 * ```ts
 * GGUF_BLOCKS.Q4_K // { elements: 256, bytes: 144 }
 * ```
 */
export const GGUF_BLOCKS = Object.freeze({
	F32: Object.freeze({ elements: 1, bytes: 4 } as const),
	F16: Object.freeze({ elements: 1, bytes: 2 } as const),
	Q5_0: Object.freeze({ elements: 32, bytes: 22 } as const),
	Q8_0: Object.freeze({ elements: 32, bytes: 34 } as const),
	Q4_K: Object.freeze({ elements: 256, bytes: 144 } as const),
	Q6_K: Object.freeze({ elements: 256, bytes: 210 } as const),
	BF16: Object.freeze({ elements: 1, bytes: 2 } as const),
} as const satisfies Readonly<
	Record<GGUFFormat, { readonly elements: number; readonly bytes: number }>
>)

/**
 * Maps each format a weight matrix keeps in the kernel memory to the format its multiply's
 * activations take.
 *
 * @remarks
 * Mirrors the `vec_dot_type` pairing of llama.cpp's CPU type traits: `Q5_0` and `Q8_0` weights take
 * `Q8_0` activations, and `Q4_K` and `Q6_K` weights take `Q8_K`. `F32` and `BF16` weights take `F32`
 * activations. A quantized activation row equals the one llama.cpp's reference quantizer,
 * `quantize_row_q8_0_ref` or `quantize_row_q8_K_ref`, writes, and never follows a host's SIMD build.
 *
 * @example
 * ```ts
 * ACTIVATION_FORMATS.Q4_K // 'Q8_K'
 * ```
 */
export const ACTIVATION_FORMATS = Object.freeze({
	F32: 'F32',
	Q5_0: 'Q8_0',
	Q8_0: 'Q8_0',
	Q4_K: 'Q8_K',
	Q6_K: 'Q8_K',
	BF16: 'F32',
} as const satisfies Readonly<Record<WeightFormat, keyof typeof GGML_TYPES>>)

/**
 * Holds whether the host stores typed array elements little-endian.
 *
 * @remarks
 * The module reads it from the bytes of one `Uint16Array` element when it loads. `widenTensor`
 * reads 16-bit values through a `Uint16Array` view only when it is `true`, because a GGUF file
 * stores them little-endian and a typed array reads in the host's order.
 *
 * @example
 * ```ts
 * LITTLE_ENDIAN // true on x86-64 and on ARM64
 * ```
 */
export const LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1

/**
 * Maps each fixed-width GGUF metadata encoding to the bytes one value occupies.
 *
 * @remarks
 * `string` and `array` are variable-width and absent.
 *
 * @example
 * ```ts
 * GGUF_ENCODING_BYTES.uint64 // 8
 * ```
 */
export const GGUF_ENCODING_BYTES = Object.freeze({
	uint8: 1,
	int8: 1,
	uint16: 2,
	int16: 2,
	uint32: 4,
	int32: 4,
	float32: 4,
	bool: 1,
	uint64: 8,
	int64: 8,
	float64: 8,
} as const)

/**
 * Maps each GGUF integer encoding a JavaScript number holds to its inclusive lowest and highest
 * value.
 *
 * @example
 * ```ts
 * GGUF_INTEGER_BOUNDS.uint8 // [0, 255]
 * ```
 */
export const GGUF_INTEGER_BOUNDS = Object.freeze({
	uint8: Object.freeze([0, 255] as const),
	int8: Object.freeze([-128, 127] as const),
	uint16: Object.freeze([0, 65_535] as const),
	int16: Object.freeze([-32_768, 32_767] as const),
	uint32: Object.freeze([0, 4_294_967_295] as const),
	int32: Object.freeze([-2_147_483_648, 2_147_483_647] as const),
} as const)

/**
 * Maps each GGUF 64-bit integer encoding to its inclusive lowest and highest value.
 *
 * @example
 * ```ts
 * GGUF_BIGINT_BOUNDS.int64[0] // -9223372036854775808n
 * ```
 */
export const GGUF_BIGINT_BOUNDS = Object.freeze({
	uint64: Object.freeze([0n, 18_446_744_073_709_551_615n] as const),
	int64: Object.freeze([-9_223_372_036_854_775_808n, 9_223_372_036_854_775_807n] as const),
} as const)

/**
 * Holds the UTF-8 encoder the builder and the tokenizer encode text with.
 *
 * @example
 * ```ts
 * UTF8_ENCODER.encode('GG') // Uint8Array [71, 71]
 * ```
 */
export const UTF8_ENCODER = new TextEncoder()

/**
 * Caps the dimensions one GGUF tensor record declares, as the `GGML_MAX_DIMS` constant of ggml does.
 *
 * @example
 * ```ts
 * GGUF_DIMENSION_LIMIT // 4
 * ```
 */
export const GGUF_DIMENSION_LIMIT = 4

/**
 * Holds the number of bytes the reader requests first when it reads a GGUF header through a byte
 * source.
 *
 * @remarks
 * When the header runs past the bytes read, the reader requests a prefix at least twice as long, up
 * to `GGUF_HEADER_LIMIT`.
 *
 * @example
 * ```ts
 * GGUF_CHUNK // 1048576, one MiB
 * ```
 */
export const GGUF_CHUNK = 1_048_576

/**
 * Caps the bytes a GGUF header may span before its tensor data, at 256 MiB.
 *
 * @remarks
 * A header that needs more refuses with the `FORMAT` code, so a hostile count cannot make the reader
 * request an unbounded prefix.
 *
 * @example
 * ```ts
 * GGUF_HEADER_LIMIT // 268435456
 * ```
 */
export const GGUF_HEADER_LIMIT = 268_435_456

/**
 * Maps each GGUF metadata key the reader, the builder, and the importer use to its key text, but the
 * keys a decoder family prefixes, which `ARCHITECTURE_KEYS` holds.
 *
 * @remarks
 * The keys mirror the GGUF specification and the llama.cpp converter: `general.*` names the file, and
 * `tokenizer.ggml.*` a byte-level BPE tokenizer. `types` mirrors
 * `tokenizer.ggml.token_type`; `begin`, `end`, `turn`, and `message` mirror the `bos_token_id`,
 * `eos_token_id`, `eot_token_id`, and `eom_token_id` keys, the beginning-of-sequence,
 * end-of-sequence, end-of-turn, and end-of-message ids; `prepend` mirrors
 * `tokenizer.ggml.add_bos_token`; and `template` mirrors `tokenizer.chat_template`.
 *
 * @example
 * ```ts
 * GGUF_KEYS.tokens // 'tokenizer.ggml.tokens'
 * ```
 */
export const GGUF_KEYS = Object.freeze({
	architecture: 'general.architecture',
	alignment: 'general.alignment',
	model: 'tokenizer.ggml.model',
	pre: 'tokenizer.ggml.pre',
	tokens: 'tokenizer.ggml.tokens',
	types: 'tokenizer.ggml.token_type',
	merges: 'tokenizer.ggml.merges',
	begin: 'tokenizer.ggml.bos_token_id',
	end: 'tokenizer.ggml.eos_token_id',
	turn: 'tokenizer.ggml.eot_token_id',
	message: 'tokenizer.ggml.eom_token_id',
	prepend: 'tokenizer.ggml.add_bos_token',
	template: 'tokenizer.chat_template',
} as const)

/**
 * Maps each decoder family the metadata reader reads, by its `general.architecture` value, to what
 * the name alone implies.
 *
 * @remarks
 * If `interleaved` is `true`, a rotary pair is elements `2j` and `2j + 1` of a head; if `false`, it
 * is elements `j` and `j + rotary / 2`. If `normed` is `true`, each query and key head is
 * RMS-normalized before it rotates; if `false`, it isn't. If `gated` is `true`, the query rows hold a
 * gate beside each head's query, whose sigmoid multiplies what the head attends; if `false`, they
 * hold the queries alone.
 *
 * @example
 * ```ts
 * ARCHITECTURE_FAMILIES.qwen35.gated // true
 * ```
 */
export const ARCHITECTURE_FAMILIES = Object.freeze({
	llama: Object.freeze({ interleaved: true, normed: false, gated: false } as const),
	qwen35: Object.freeze({ interleaved: false, normed: true, gated: true } as const),
	granitemoe: Object.freeze({ interleaved: true, normed: false, gated: false } as const),
} as const)

/**
 * Maps each metadata key a decoder family prefixes to its key text after the prefix.
 *
 * @remarks
 * A file's key is its `general.architecture` value, a period, and this text, as
 * `renderArchitectureKey` joins them. `inner` mirrors `ssm.inner_size`, `value` mirrors
 * `attention.value_length`, `recurrent` mirrors `attention.recurrent_layers`, `predictors` mirrors
 * `nextn_predict_layers`, `experts` mirrors `expert_count`, `active` mirrors `expert_used_count`,
 * `shared` mirrors `expert_shared_feed_forward_length`, `embedding` mirrors `embedding_scale`,
 * `attention` mirrors `attention.scale`, `residual` mirrors `residual_scale`, and `logit` mirrors
 * `logit_scale`. The other members name the `Architecture` and `DeltaBlock` members they give,
 * `state` giving a delta block's `head`.
 *
 * @example
 * ```ts
 * ARCHITECTURE_KEYS.layers // 'block_count'
 * ```
 */
export const ARCHITECTURE_KEYS = Object.freeze({
	context: 'context_length',
	dimension: 'embedding_length',
	layers: 'block_count',
	predictors: 'nextn_predict_layers',
	width: 'feed_forward_length',
	queries: 'attention.head_count',
	groups: 'attention.head_count_kv',
	head: 'attention.key_length',
	value: 'attention.value_length',
	epsilon: 'attention.layer_norm_rms_epsilon',
	theta: 'rope.freq_base',
	rotary: 'rope.dimension_count',
	vocabulary: 'vocab_size',
	interval: 'full_attention_interval',
	recurrent: 'attention.recurrent_layers',
	keys: 'ssm.group_count',
	values: 'ssm.time_step_rank',
	state: 'ssm.state_size',
	inner: 'ssm.inner_size',
	taps: 'ssm.conv_kernel',
	experts: 'expert_count',
	active: 'expert_used_count',
	shared: 'expert_shared_feed_forward_length',
	embedding: 'embedding_scale',
	attention: 'attention.scale',
	residual: 'residual_scale',
	logit: 'logit_scale',
} as const)

/**
 * Holds the rotary frequency base a file implies when its `rope.freq_base` key is absent, as
 * llama.cpp reads it.
 *
 * @example
 * ```ts
 * LLAMA_THETA // 10000
 * ```
 */
export const LLAMA_THETA = 10_000

/**
 * Holds the metadata key text, after a decoder family's prefix, that holds how many rotary pairs turn
 * by each axis of a `RotaryPosition`, mirroring `rope.dimension_sections`.
 *
 * @example
 * ```ts
 * `qwen35.${ROTARY_SECTIONS}` // 'qwen35.rope.dimension_sections'
 * ```
 */
export const ROTARY_SECTIONS = 'rope.dimension_sections'

/**
 * Holds the most rows one verification round checks: the sampled token and the two tokens the
 * `qwen3.5:0.8b` draft block proposes, its `draft_num_predict`.
 *
 * @example
 * ```ts
 * ROUND_ROWS // 3
 * ```
 */
export const ROUND_ROWS = 3

/**
 * Holds the number of tokens a drafter proposes each step by default: the `qwen3.5:0.8b` tag's
 * `draft_num_predict`.
 *
 * @example
 * ```ts
 * DRAFTER_COUNT // 2
 * ```
 */
export const DRAFTER_COUNT = 2

/**
 * Holds the names a draft file's tensors take after `mapDrafterTensors` renames them: the joining
 * stage's two gains and matrix, which a decoder of one attention block holds no place for.
 *
 * @remarks
 * `token` mirrors `nextn.enorm`, `state` mirrors `nextn.hnorm`, and `projection` mirrors
 * `nextn.eh_proj`, each under block 0. `norm` and `block` are the suffixes `mapDrafterTensors`
 * reads: the shared head normalization, which takes `output_norm.weight`'s place, and the joining
 * matrix, whose block index names the draft block.
 *
 * @example
 * ```ts
 * DRAFTER_TENSORS.projection // 'blk.0.nextn.eh_proj.weight'
 * ```
 */
export const DRAFTER_TENSORS = Object.freeze({
	token: 'blk.0.nextn.enorm.weight',
	state: 'blk.0.nextn.hnorm.weight',
	projection: 'blk.0.nextn.eh_proj.weight',
	norm: 'nextn.shared_head_norm.weight',
	block: 'nextn.eh_proj.weight',
})

/**
 * Holds the context length the importer records when a Hugging Face configuration declares no
 * `max_position_embeddings`, which is the Hugging Face Llama default.
 *
 * @example
 * ```ts
 * LLAMA_CONTEXT // 2048
 * ```
 */
export const LLAMA_CONTEXT = 2048

/**
 * Maps each token type a GGUF tokenizer records to the identifier `tokenizer.ggml.token_type`
 * stores.
 *
 * @remarks
 * Mirrors the `llama_token_type` enumeration of llama.cpp. A `control` or `defined` token is split
 * out of text before byte-level encoding and decodes as its own text.
 *
 * @example
 * ```ts
 * TOKEN_TYPES.control // 3
 * ```
 */
export const TOKEN_TYPES = Object.freeze({
	normal: 1,
	unknown: 2,
	control: 3,
	defined: 4,
	unused: 5,
	byte: 6,
} as const)

/**
 * Holds the GPT-2 pre-tokenization pattern a byte-level BPE tokenizer splits words with.
 *
 * @remarks
 * Mirrors the regular expression the Hugging Face `ByteLevel` pre-tokenizer applies when its
 * `use_regex` is `true`.
 *
 * @example
 * ```ts
 * Array.from('Hello world'.matchAll(BYTE_LEVEL_PATTERN), (match) => match[0]) // ['Hello', ' world']
 * ```
 */
export const BYTE_LEVEL_PATTERN =
	/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu

/**
 * Holds the pattern that splits every numeric character into a piece of its own.
 *
 * @remarks
 * Mirrors the Hugging Face `Digits` pre-tokenizer with `individual_digits` set.
 *
 * @example
 * ```ts
 * Array.from('a12'.matchAll(DIGIT_PATTERN), (match) => match[0]) // ['1', '2']
 * ```
 */
export const DIGIT_PATTERN = /\p{N}/gu

/**
 * Holds the pattern the Qwen3.5 pre-tokenizer splits text with.
 *
 * @remarks
 * Mirrors the expression llama.cpp names `LLAMA_VOCAB_PRE_TYPE_QWEN35`, in `src/llama-vocab.cpp` at
 * tag `b12177`, which writes the case-insensitive contractions of the Hugging Face `Split`
 * pre-tokenizer letter by letter. A run of letters takes the combining marks among them, and each
 * digit stands alone.
 *
 * @example
 * ```ts
 * Array.from("We'LL pay 12".matchAll(QWEN35_PATTERN), (match) => match[0]) // ['We', "'LL", ' pay', ' ', '1', '2']
 * ```
 */
export const QWEN35_PATTERN =
	/(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu

/**
 * Maps each `tokenizer.ggml.pre` value the tokenizer reads to the patterns it splits text with, in
 * order.
 *
 * @remarks
 * `smollm` and `refact` name the SmolLM and Refact pre-tokenizers of llama.cpp: each digit alone,
 * then the GPT-2 pattern. `gpt-2` names the GPT-2 pattern alone, and `qwen35` the Qwen3.5 pattern
 * alone. Every other value refuses with the `FORMAT` code.
 *
 * @example
 * ```ts
 * TOKENIZER_PATTERNS.smollm.length // 2
 * ```
 */
export const TOKENIZER_PATTERNS = Object.freeze({
	smollm: Object.freeze([DIGIT_PATTERN, BYTE_LEVEL_PATTERN]),
	refact: Object.freeze([DIGIT_PATTERN, BYTE_LEVEL_PATTERN]),
	'gpt-2': Object.freeze([BYTE_LEVEL_PATTERN]),
	qwen35: Object.freeze([QWEN35_PATTERN]),
} as const)

/**
 * Lists the token texts that end a generation wherever a vocabulary holds them, as llama.cpp's
 * vocabulary loader reads them.
 *
 * @remarks
 * Mirrors the names `llama_vocab::impl::load` matches when it builds `special_eog_ids` in
 * `src/llama-vocab.cpp` of llama.cpp at commit `919794500475862f6768c353255469dc661cb734`. It leaves
 * out `<|user|>` and `<|observation|>`, which that loader matches only under the `flint`
 * pre-tokenizer, which the tokenizer refuses.
 *
 * @example
 * ```ts
 * END_TOKEN_NAMES.includes('<|im_end|>') // true
 * ```
 */
export const END_TOKEN_NAMES: readonly string[] = Object.freeze([
	'<|eot_id|>',
	'<|eot|>',
	'<|im_end|>',
	'<|end|>',
	'<|return|>',
	'<|call|>',
	'<|flush|>',
	'<|calls|>',
	'<end_of_turn>',
	'<|endoftext|>',
	'</s>',
	'<|eom_id|>',
	'<EOT>',
	'_<EOT>',
	'[EOT]',
	'[EOS]',
	'<|end_of_text|>',
	'<end_of_utterance>',
	'<eos>',
	'<turn|>',
	'<|tool_response>',
	'<｜end▁of▁sentence｜>',
	'[e~[',
	'<|ifm|im_end|>',
])

/**
 * Holds the prefix every key of a head file's owned record carries.
 *
 * @example
 * ```ts
 * `${HEAD_RECORD_PREFIX}depth` // 'orkestrel.depth'
 * ```
 */
export const HEAD_RECORD_PREFIX = 'orkestrel.'

/**
 * Holds the pattern a digest matches: 64 lowercase hexadecimal characters.
 *
 * @example
 * ```ts
 * SHA256_PATTERN.test('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855') // true
 * ```
 */
export const SHA256_PATTERN = /^[0-9a-f]{64}$/

/**
 * Holds the pattern a satisfied byte-range response's `Content-Range` header matches: the first and
 * last byte sent and the file's full length.
 *
 * @remarks
 * Mirrors the `bytes first-last/length` form of RFC 9110 § 14.4. The range unit matches without
 * regard to case, as the RFC reads it; a `*` length, which names no length, does not match.
 *
 * @example
 * ```ts
 * CONTENT_RANGE_PATTERN.test('bytes 0-0/269060552') // true
 * ```
 */
export const CONTENT_RANGE_PATTERN = /^bytes (\d+)-(\d+)\/(\d+)$/i

/**
 * Caps the bytes a safetensors header may span, at 100 MB, as the safetensors format does.
 *
 * @example
 * ```ts
 * SAFETENSORS_HEADER_LIMIT // 100000000
 * ```
 */
export const SAFETENSORS_HEADER_LIMIT = 100_000_000

/**
 * Maps each Hugging Face Llama tensor outside the decoder blocks to its GGUF name.
 *
 * @remarks
 * Mirrors the tensor map of the llama.cpp converter. `lm_head.weight` is present only when the
 * output projection is not tied to the embedding.
 *
 * @example
 * ```ts
 * LLAMA_TENSORS['model.embed_tokens.weight'] // 'token_embd.weight'
 * ```
 */
export const LLAMA_TENSORS = Object.freeze({
	'model.embed_tokens.weight': 'token_embd.weight',
	'model.norm.weight': 'output_norm.weight',
	'lm_head.weight': 'output.weight',
} as const)

/**
 * Maps each Hugging Face Llama decoder-block tensor suffix to its GGUF suffix, in the order the
 * importer lays a block out.
 *
 * @remarks
 * Mirrors the tensor map of the llama.cpp converter: the Hugging Face name is
 * `model.layers.<n>.<suffix>` and the GGUF name is `blk.<n>.<suffix>`.
 *
 * @example
 * ```ts
 * LLAMA_BLOCK_TENSORS['self_attn.q_proj.weight'] // 'attn_q.weight'
 * ```
 */
export const LLAMA_BLOCK_TENSORS = Object.freeze({
	'input_layernorm.weight': 'attn_norm.weight',
	'self_attn.q_proj.weight': 'attn_q.weight',
	'self_attn.k_proj.weight': 'attn_k.weight',
	'self_attn.v_proj.weight': 'attn_v.weight',
	'self_attn.o_proj.weight': 'attn_output.weight',
	'post_attention_layernorm.weight': 'ffn_norm.weight',
	'mlp.gate_proj.weight': 'ffn_gate.weight',
	'mlp.up_proj.weight': 'ffn_up.weight',
	'mlp.down_proj.weight': 'ffn_down.weight',
} as const)

/**
 * Maps each decoder family and mixer to the GGUF tensors of one block, in the order the weight layout
 * places them, each by the layout member that holds it.
 *
 * @remarks
 * A key is the part of a GGUF name after `blk.<n>.`, and its value a member of `AttentionLayout`,
 * `DeltaLayout`, or `ExpertFeedLayout`; the tensors that share a member are one fused matrix, in
 * this order. The `llama` and `granitemoe` families have no delta block.
 *
 * @example
 * ```ts
 * Object.keys(BLOCK_TENSORS.qwen35.delta).length // 14
 * ```
 */
export const BLOCK_TENSORS = Object.freeze({
	llama: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_output.weight': 'output',
			'ffn_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
		delta: Object.freeze({} as const),
	}),
	qwen35: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_q_norm.weight': 'query',
			'attn_k_norm.weight': 'key',
			'attn_output.weight': 'output',
			'post_attention_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
		delta: Object.freeze({
			'attn_norm.weight': 'delta',
			'attn_qkv.weight': 'projection',
			'attn_gate.weight': 'projection',
			'ssm_beta.weight': 'projection',
			'ssm_alpha.weight': 'projection',
			'ssm_conv1d.weight': 'taps',
			'ssm_dt.bias': 'bias',
			ssm_a: 'decay',
			'ssm_norm.weight': 'norm',
			'ssm_out.weight': 'output',
			'post_attention_norm.weight': 'feedforward',
			'ffn_gate.weight': 'gate',
			'ffn_up.weight': 'gate',
			'ffn_down.weight': 'down',
		} as const),
	}),
	granitemoe: Object.freeze({
		attention: Object.freeze({
			'attn_norm.weight': 'attention',
			'attn_q.weight': 'projection',
			'attn_k.weight': 'projection',
			'attn_v.weight': 'projection',
			'attn_output.weight': 'output',
			'ffn_norm.weight': 'feedforward',
			'ffn_gate_inp.weight': 'router',
			'ffn_gate_exps.weight': 'gate',
			'ffn_up_exps.weight': 'up',
			'ffn_down_exps.weight': 'down',
		} as const),
		delta: Object.freeze({} as const),
	}),
} as const satisfies Readonly<
	Record<
		ArchitectureFamily,
		{
			readonly attention: Readonly<
				Record<string, Exclude<keyof AttentionLayout, 'mixer'> | 'router' | 'up'>
			>
			readonly delta: Readonly<Record<string, Exclude<keyof DeltaLayout, 'mixer'>>>
		}
	>
>)

/**
 * Holds the file name a Hugging Face saver gives the index of a sharded safetensors checkpoint.
 *
 * @remarks
 * Mirrors the `SAFE_WEIGHTS_INDEX_NAME` constant of `transformers`. The index is a JSON object whose
 * `weight_map` member maps each tensor name to the shard file that stores it.
 *
 * @example
 * ```ts
 * SAFETENSORS_INDEX // 'model.safetensors.index.json'
 * ```
 */
export const SAFETENSORS_INDEX = 'model.safetensors.index.json'

/**
 * Lists the patterns of the bookkeeping tensors a Hugging Face Llama checkpoint can store and the
 * forward recomputes, which the importer drops.
 *
 * @remarks
 * One pattern: a name that ends in `.rotary_emb.inv_freq`. `transformers` releases before 4.31
 * registered `LlamaRotaryEmbedding.inv_freq` as a persistent buffer, so their checkpoints store
 * `model.layers.<n>.self_attn.rotary_emb.inv_freq`. `transformers` itself ignores the stored value
 * on load and recomputes it from `rope_theta`, as the forward does, and the llama.cpp converter's
 * `prepare_tensors` skips every name with this ending. That converter also skips
 * `.attention.masked_bias` and `.attention.bias`, which are GPT-2 and GPT-J causal-mask buffers no
 * Llama checkpoint holds, so the importer refuses them as unmapped.
 *
 * @example
 * ```ts
 * LLAMA_BOOKKEEPING.some((pattern) => pattern.test('model.layers.0.self_attn.rotary_emb.inv_freq')) // true
 * ```
 */
export const LLAMA_BOOKKEEPING: readonly RegExp[] = Object.freeze([/\.rotary_emb\.inv_freq$/])

/**
 * Holds the number of activation rows the WebAssembly multiply walks per token tile.
 *
 * @remarks
 * A tile keeps its rows' inputs in the second-level cache while each two-row band of weights stays
 * in the first-level cache. The speed probe passed its exactness gate at this tile.
 *
 * @example
 * ```ts
 * KERNEL_TILE // 32
 * ```
 */
export const KERNEL_TILE = 32

/**
 * Holds the number of weight rows one WebAssembly register tile reads at a time.
 *
 * @remarks
 * A share of a multiply's rows holds whole bands, so each thread's band loop runs without a tail
 * except at the matrix's last row.
 *
 * @example
 * ```ts
 * KERNEL_BAND // 2
 * ```
 */
export const KERNEL_BAND = 2

/**
 * Holds the number of activation rows one WebAssembly register tile reads at a time.
 *
 * @example
 * ```ts
 * KERNEL_GROUP // 4
 * ```
 */
export const KERNEL_GROUP = 4

/**
 * Holds the maximum, in 64 KiB pages, of the memory the kernel module imports.
 *
 * @remarks
 * A shared memory import must declare a maximum. This one is the whole 32-bit address space, so the
 * import admits any shared memory a forward creates.
 *
 * @example
 * ```ts
 * KERNEL_PAGES * 65536 // 4294967296
 * ```
 */
export const KERNEL_PAGES = 65536

/**
 * Holds the alignment, in 32-bit elements, of each region of the kernel memory.
 *
 * @remarks
 * Sixteen elements are 64 bytes, one cache line.
 *
 * @example
 * ```ts
 * MEMORY_ALIGNMENT * 4 // 64
 * ```
 */
export const MEMORY_ALIGNMENT = 16

/**
 * Holds the number of taps a delta block's causal convolution reads for each channel: its own input
 * and the three before it, which the convolution carries from one row to the next.
 *
 * @remarks
 * Mirrors `ssm.conv_kernel` of every Qwen3.5 file; `checkContext` refuses a delta block of another.
 *
 * @example
 * ```ts
 * CONVOLUTION_TAPS // 4
 * ```
 */
export const CONVOLUTION_TAPS = 4

/**
 * Maps each WebAssembly value and form type the kernel module declares to its binary code.
 *
 * @remarks
 * Mirrors the `valtype`, `blocktype`, and `functype` codes of the WebAssembly binary format.
 * `empty` is the empty block type, and `function` opens a function type.
 *
 * @example
 * ```ts
 * WASM_TYPES.f64 // 0x7c
 * ```
 */
export const WASM_TYPES = Object.freeze({
	i32: 0x7f,
	i64: 0x7e,
	f32: 0x7d,
	f64: 0x7c,
	v128: 0x7b,
	empty: 0x40,
	function: 0x60,
} as const)

/**
 * Maps each WebAssembly instruction the kernel module emits to its one-byte opcode.
 *
 * @remarks
 * Mirrors the instruction mnemonics of the WebAssembly specification in camel case: `localGet`
 * mirrors `local.get`, and `f64ConvertI32U` mirrors `f64.convert_i32_u`. `simd` is the prefix byte
 * every `WASM_SIMD` opcode follows.
 *
 * @example
 * ```ts
 * WASM_OPCODES.localGet // 0x20
 * ```
 */
export const WASM_OPCODES = Object.freeze({
	block: 0x02,
	loop: 0x03,
	if: 0x04,
	else: 0x05,
	end: 0x0b,
	br: 0x0c,
	brIf: 0x0d,
	return: 0x0f,
	call: 0x10,
	select: 0x1b,
	localGet: 0x20,
	localSet: 0x21,
	i32Load: 0x28,
	f32Load: 0x2a,
	f64Load: 0x2b,
	i32Load8S: 0x2c,
	i32Load8U: 0x2d,
	i32Load16U: 0x2f,
	f32Store: 0x38,
	i32Store16: 0x3b,
	i32Const: 0x41,
	i64Const: 0x42,
	f32Const: 0x43,
	f64Const: 0x44,
	i32LtS: 0x48,
	i32LtU: 0x49,
	i32GtS: 0x4a,
	i32GtU: 0x4b,
	i32GeS: 0x4e,
	i32GeU: 0x4f,
	i32Eq: 0x46,
	f32Ne: 0x5c,
	f32Lt: 0x5d,
	f32Gt: 0x5e,
	f64Eq: 0x61,
	f64Ne: 0x62,
	f64Lt: 0x63,
	f64Gt: 0x64,
	f64Le: 0x65,
	f64Ge: 0x66,
	i32Add: 0x6a,
	i32Sub: 0x6b,
	i32Mul: 0x6c,
	i32DivU: 0x6e,
	i32RemU: 0x70,
	i32And: 0x71,
	i32Or: 0x72,
	i32Shl: 0x74,
	i32ShrU: 0x76,
	i64Add: 0x7c,
	i64Sub: 0x7d,
	i64And: 0x83,
	i64Or: 0x84,
	i64Shl: 0x86,
	i64ShrU: 0x88,
	f32Abs: 0x8b,
	f32Sqrt: 0x91,
	f32Add: 0x92,
	f32Sub: 0x93,
	f32Mul: 0x94,
	f32Div: 0x95,
	f32Max: 0x97,
	f64Abs: 0x99,
	f64Neg: 0x9a,
	f64Floor: 0x9c,
	f64Sqrt: 0x9f,
	f64Add: 0xa0,
	f64Sub: 0xa1,
	f64Mul: 0xa2,
	f64Div: 0xa3,
	i32WrapI64: 0xa7,
	i32TruncF64S: 0xaa,
	i64ExtendI32S: 0xac,
	i64ExtendI32U: 0xad,
	f32ConvertI32S: 0xb2,
	f32ConvertI32U: 0xb3,
	f32DemoteF64: 0xb6,
	f64ConvertI32S: 0xb7,
	f64ConvertI32U: 0xb8,
	f64PromoteF32: 0xbb,
	i32ReinterpretF32: 0xbc,
	i64ReinterpretF64: 0xbd,
	f32ReinterpretI32: 0xbe,
	f64ReinterpretI64: 0xbf,
	simd: 0xfd,
} as const)

/**
 * Maps each SIMD instruction the kernel module emits to the opcode that follows the `simd` prefix.
 *
 * @remarks
 * Mirrors the fixed-width SIMD and relaxed SIMD proposals of the WebAssembly specification:
 * `load` and `store` mirror `v128.load` and `v128.store`, `const` mirrors `v128.const`, `and` and
 * `or` mirror `v128.and` and `v128.or`, and `swizzle` mirrors `i8x16.swizzle`. A name that opens
 * with a lane shape mirrors that shape's instruction: `i8Splat` mirrors `i8x16.splat`, `i16LowS`
 * mirrors `i16x8.extend_low_i8x16_s`, `i32LowU` mirrors `i32x4.extend_low_i16x8_u`, `i32Shl`
 * mirrors `i32x4.shl`, `load64Zero` mirrors `v128.load64_zero`, `i32Dot` mirrors
 * `i32x4.dot_i16x8_s`, `i8Narrow` and `i16Narrow` mirror the signed narrowing instructions, and
 * `i32MinS` mirrors `i32x4.min_s`. The rest mirror the `f32x4` instructions of the same name:
 * `truncate` mirrors `i32x4.trunc_sat_f32x4_s`, `convert` mirrors `f32x4.convert_i32x4_s`, and `madd` mirrors
 * `f32x4.relaxed_madd`, the one relaxed instruction. The binary format writes each opcode as an
 * unsigned LEB128 integer.
 *
 * @example
 * ```ts
 * WASM_SIMD.madd // 0x105
 * ```
 */
export const WASM_SIMD = Object.freeze({
	load: 0x00,
	store: 0x0b,
	const: 0x0c,
	swizzle: 0x0e,
	i8Splat: 0x0f,
	i16Splat: 0x10,
	i32Splat: 0x11,
	splat: 0x13,
	i32Extract: 0x1b,
	i32Replace: 0x1c,
	extract: 0x1f,
	i8Eq: 0x23,
	ge: 0x46,
	and: 0x4e,
	or: 0x50,
	load64Zero: 0x5d,
	i8Narrow: 0x65,
	trunc: 0x69,
	nearest: 0x6a,
	i8Shl: 0x6b,
	i8ShrU: 0x6d,
	i8Sub: 0x71,
	i16Narrow: 0x85,
	i16LowS: 0x87,
	i16HighS: 0x88,
	i16LowU: 0x89,
	i16HighU: 0x8a,
	i16Mul: 0x95,
	i32LowS: 0xa7,
	i32HighS: 0xa8,
	i32LowU: 0xa9,
	i32Shl: 0xab,
	i32Add: 0xae,
	i32Sub: 0xb1,
	i32Mul: 0xb5,
	i32MinS: 0xb6,
	i32Dot: 0xba,
	abs: 0xe0,
	sqrt: 0xe3,
	add: 0xe4,
	sub: 0xe5,
	mul: 0xe6,
	div: 0xe7,
	max: 0xe9,
	truncate: 0xf8,
	convert: 0xfa,
	madd: 0x105,
	i32RelaxedDotAdd: 0x113,
} as const)

/**
 * Maps each parameter and local of the kernel's `multiply` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the weight, input, and output byte addresses,
 * then `rows`, `columns`, `count`, the output row `stride` in elements, and the share's `start` and
 * `end` rows. Fourteen `i32` locals follow, from `row` to the last group pointer, then eleven `v128`
 * locals: eight accumulators, two weight lanes, and one input value. `pitch` holds the bytes from
 * one weight row to the next, `span` from one input row to the next, and `limit` the bytes one
 * reduction walks. `band`, `group`, `sum`, and `lane` index the first of their run; a band's or a
 * group's local adds its position to that first index, and an accumulator adds its band times
 * `KERNEL_GROUP` plus its group.
 *
 * `block` maps the locals of each multiply over quantized blocks, `multiplyQ5_0`, `multiplyQ8_0`,
 * `multiplyQ4_K`, and `multiplyQ6_K`, which take the same parameters. Its `i32` locals run from
 * `row` to the last group pointer, its `f32` locals from `scale` to `factor`, and its `v128` locals
 * from `sum` to `bits`; `group`, `sum`, `dot`, and `weight` index the first of a run of
 * `KERNEL_GROUP`, one per group token or weight vector. `origin` and `bound` hold the current weight
 * row's first and last byte, `pointer` the current block, and `quants`, `scales`, and `sums` the
 * byte offsets, within a quantized activation row, of the current block's quants, scale, and sums.
 *
 * `quantize` maps the locals of `quantizeQ8_0` and `quantizeQ8_K`: the input and output byte
 * addresses, `columns`, and `count` first, then their `i32`, `f32`, and `v128` locals; `lanes`
 * indexes the first of four integer vectors.
 *
 * @example
 * ```ts
 * MULTIPLY_LOCALS.sum + 1 * KERNEL_GROUP + 2 // 29, the accumulator of band 1 and group 2
 * ```
 */
export const MULTIPLY_LOCALS = Object.freeze({
	weights: 0,
	input: 1,
	output: 2,
	rows: 3,
	columns: 4,
	count: 5,
	stride: 6,
	start: 7,
	end: 8,
	row: 9,
	token: 10,
	column: 11,
	pitch: 12,
	span: 13,
	limit: 14,
	tile: 15,
	stop: 16,
	band: 17,
	group: 19,
	sum: 23,
	lane: 31,
	value: 33,
	block: Object.freeze({
		weights: 0,
		input: 1,
		output: 2,
		rows: 3,
		columns: 4,
		count: 5,
		stride: 6,
		start: 7,
		end: 8,
		row: 9,
		token: 10,
		tile: 11,
		stop: 12,
		origin: 13,
		bound: 14,
		pointer: 15,
		pitch: 16,
		span: 17,
		blocks: 18,
		scratch: 19,
		quants: 20,
		scales: 21,
		sums: 22,
		scalesLow: 23,
		scalesHigh: 24,
		minsLow: 25,
		minsHigh: 26,
		group: 27,
		scale: 31,
		shift: 32,
		factor: 33,
		sum: 34,
		dot: 38,
		weight: 42,
		multiplier: 46,
		raw: 47,
		value: 48,
		bits: 49,
	} as const),
	quantize: Object.freeze({
		input: 0,
		output: 1,
		columns: 2,
		count: 3,
		token: 4,
		blocks: 5,
		source: 6,
		target: 7,
		block: 8,
		quants: 9,
		scales: 10,
		sums: 11,
		word: 12,
		shifted: 13,
		bias: 14,
		cursor: 15,
		bound: 16,
		peak: 17,
		top: 18,
		value: 19,
		base: 20,
		step: 21,
		inverse: 22,
		vector: 23,
		whole: 24,
		lanes: 25,
		multiplier: 29,
		total: 30,
	} as const),
} as const)

/**
 * Maps each parameter and local of the kernel's `attend` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the query, key, value, and output byte
 * addresses, then `past`, `heads`, `ratio`, `head`, `projection`, `span`, `dimension`, `bits` (the
 * IEEE-754 single-precision attention scale bit pattern), and the share's `start` and `end` items.
 * Fourteen `i32` locals follow, from `item` to `address`, then three `f32` locals, two `f64`
 * locals, and two `v128` locals.
 *
 * @example
 * ```ts
 * ATTEND_LOCALS.start // 12
 * ```
 */
export const ATTEND_LOCALS = Object.freeze({
	queries: 0,
	keys: 1,
	values: 2,
	output: 3,
	past: 4,
	heads: 5,
	ratio: 6,
	head: 7,
	projection: 8,
	span: 9,
	dimension: 10,
	bits: 11,
	start: 12,
	end: 13,
	item: 14,
	token: 15,
	index: 16,
	group: 17,
	query: 18,
	last: 19,
	position: 20,
	lane: 21,
	width: 22,
	key: 23,
	value: 24,
	target: 25,
	stride: 26,
	address: 27,
	score: 28,
	peak: 29,
	scale: 30,
	mass: 31,
	weight: 32,
	sum: 33,
	splat: 34,
} as const)

/**
 * Holds the most patches one tile of a vision attention pass holds.
 *
 * @remarks
 * The kernel's `attendTile` export runs one head of a tile's patches together, so each key row and
 * value row it reads from memory serves every patch of the tile while the row sits in the cache. At
 * a head width of 64, a head's 16 query rows and 16 output rows take 8 KiB, which a 32 KiB
 * first-level data cache holds beside one key row and one value row.
 *
 * @example
 * ```ts
 * ATTEND_TILE // 16
 * ```
 */
export const ATTEND_TILE = 16

/**
 * Maps each parameter and local of the kernel's `attendTile` function that differs from `attend`'s
 * to its local index.
 *
 * @remarks
 * `attendTile` takes `attend`'s parameters in `attend`'s order, except its seventh, `count`, which
 * holds the run's patches, where `attend` holds `ratio`: a vision pass reads one key-value group per
 * head. It declares `attend`'s locals in `attend`'s order, so every other index is the one
 * `ATTEND_LOCALS` names, and the steps `emitDot` and `emitPosition` emit run in it unchanged; its
 * `token` local holds the item's tile's first patch in the run. Two `i32` locals follow: `first`,
 * the byte address of the item's head in the tile's first query row, and `row`, the same in its
 * first output row. Then `ATTEND_TILE` `f32` locals from `peaks`, each patch's peak score, and
 * `ATTEND_TILE` `f64` locals from `masses`, each patch's softmax mass; a patch's local adds its
 * position in the tile to the first index. Last, the `i32` local `size` holds the run's patches from
 * the tile's first, so a patch at a position below it belongs to the tile.
 *
 * @example
 * ```ts
 * TILE_LOCALS.masses + 3 // 56, the mass of the tile's fourth patch
 * ```
 */
export const TILE_LOCALS = Object.freeze({
	count: 6,
	first: 35,
	row: 36,
	peaks: 37,
	masses: 53,
	size: 69,
} as const)

/**
 * Maps each parameter and local of the kernel's `gate` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the input and output byte addresses, then
 * `width` and the share's `start` and `end` items, where an item is a row times `width` plus a
 * lane. Four `i32` locals follow: the item, its row, the byte address of its gate value, and the
 * byte width of one half row. One `f64` local holds the gate value.
 *
 * @example
 * ```ts
 * GATE_LOCALS.value // 9
 * ```
 */
export const GATE_LOCALS = Object.freeze({
	input: 0,
	output: 1,
	width: 2,
	start: 3,
	end: 4,
	item: 5,
	token: 6,
	address: 7,
	stride: 8,
	value: 9,
} as const)

/**
 * Maps each parameter and local of the kernel's `convolve` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the byte addresses of the projection rows, of
 * the window, and of the taps, then `count`, `channels`, the projection row `stride` in elements, and
 * the share's `start` and `end` channels. Seven `i32` locals follow: the channel, the token, the byte
 * address of the channel's input in the current row, of its taps, and of its first window element,
 * and the bytes from one projection row and from one window row to the next. Nine `f64` locals
 * follow: the four taps, oldest first, the three inputs the channel carries, oldest first, the
 * current input, and the sum.
 *
 * @example
 * ```ts
 * CONVOLVE_LOCALS.sum // 23
 * ```
 */
export const CONVOLVE_LOCALS = Object.freeze({
	rows: 0,
	window: 1,
	taps: 2,
	count: 3,
	channels: 4,
	stride: 5,
	start: 6,
	end: 7,
	channel: 8,
	token: 9,
	address: 10,
	weights: 11,
	cache: 12,
	pitch: 13,
	span: 14,
	oldest: 15,
	older: 16,
	old: 17,
	own: 18,
	first: 19,
	second: 20,
	third: 21,
	input: 22,
	sum: 23,
} as const)

/**
 * Maps each parameter and local of the kernel's `recur` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the byte addresses of the projection rows, of
 * the matrices, and of the output rows, then `count`, `keys`, `values`, the `head` width, the
 * projection row `stride`, the output row `spacing`, all in elements, and the share's `start` and
 * `end` value heads. Fifteen `i32` locals follow: the value head, the token, the byte addresses of
 * the current projection row, query head, key head, value head, and output head, of the current
 * matrix row, and of the value head's first matrix row; the byte offsets of the current matrix row's
 * element within a head and of the current column within a row; the bytes of one head, of one projection
 * row, and from a row's start to its betas; and the byte offset of the key head a value head reads
 * within the query or key heads. Four `f32` locals hold the scale, the beta, the decay factor, and
 * the correction, and three `v128` locals the four-lane sum, the splatted factor, and the current
 * four elements.
 *
 * @example
 * ```ts
 * RECUR_LOCALS.sum // 30
 * ```
 */
export const RECUR_LOCALS = Object.freeze({
	rows: 0,
	matrix: 1,
	output: 2,
	count: 3,
	keys: 4,
	values: 5,
	head: 6,
	stride: 7,
	spacing: 8,
	start: 9,
	end: 10,
	index: 11,
	token: 12,
	row: 13,
	query: 14,
	key: 15,
	value: 16,
	target: 17,
	cell: 18,
	cells: 19,
	line: 20,
	column: 21,
	width: 22,
	pitch: 23,
	extras: 24,
	lane: 25,
	scale: 26,
	beta: 27,
	decay: 28,
	change: 29,
	sum: 30,
	splat: 31,
	element: 32,
} as const)

/**
 * Maps the parameter and each local of the kernel's `exponentiate` function to its local index.
 *
 * @remarks
 * `value` is the argument. `whole`, `rest`, and `polynomial` are `f64` locals: the whole binary
 * exponent, the reduced argument, and the polynomial's value. `exponent` is the `i32` local that
 * holds the whole exponent as an integer.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LOCALS.exponent // 4
 * ```
 */
export const EXPONENTIAL_LOCALS = Object.freeze({
	value: 0,
	whole: 1,
	rest: 2,
	polynomial: 3,
	exponent: 4,
} as const)

/**
 * Holds the high part of fdlibm's two-part split of the natural logarithm of 2.
 *
 * @remarks
 * Its low 32 bits are zero, so its product with any whole number below 2^20 in magnitude is exact.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LN2_HIGH + EXPONENTIAL_LN2_LOW // Math.LN2, to double precision
 * ```
 */
export const EXPONENTIAL_LN2_HIGH = 6.9314718036912381649e-1

/**
 * Holds the low part of fdlibm's two-part split of the natural logarithm of 2.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LN2_LOW < 1e-9 // true
 * ```
 */
export const EXPONENTIAL_LN2_LOW = 1.90821492927058770002e-10

/**
 * Holds the binary logarithm of e, the factor that turns a natural exponent into a binary one.
 *
 * @example
 * ```ts
 * EXPONENTIAL_LOG2E // 1.442695040888963387
 * ```
 */
export const EXPONENTIAL_LOG2E = 1.442695040888963387

/**
 * Holds the largest argument whose exponential is finite in double precision.
 *
 * @example
 * ```ts
 * exponentiate(EXPONENTIAL_OVERFLOW + 1) // Infinity
 * ```
 */
export const EXPONENTIAL_OVERFLOW = 7.09782712893383973096e2

/**
 * Holds the smallest argument whose exponential is above zero in double precision.
 *
 * @example
 * ```ts
 * exponentiate(EXPONENTIAL_UNDERFLOW - 1) // 0
 * ```
 */
export const EXPONENTIAL_UNDERFLOW = -7.4513321910194110842e2

/**
 * Lists the Taylor coefficients 1/n! of the exponential, for n from 0 to 13.
 *
 * @remarks
 * Each coefficient is one correctly rounded division of 1 by an exact integer, so every host holds
 * the same bits. The degree-13 polynomial's truncation term stays under 5e-18 on the reduced range.
 *
 * @example
 * ```ts
 * EXPONENTIAL_TAYLOR[3] === 1 / 6 // true
 * ```
 */
export const EXPONENTIAL_TAYLOR: readonly number[] = Object.freeze([
	1,
	1,
	1 / 2,
	1 / 6,
	1 / 24,
	1 / 120,
	1 / 720,
	1 / 5040,
	1 / 40320,
	1 / 362880,
	1 / 3628800,
	1 / 39916800,
	1 / 479001600,
	1 / 6227020800,
])

/**
 * Holds the magnitude of the smallest subnormal power of two's exponent, which offsets each index of
 * `EXPONENTIAL_POWERS`.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL] // 1
 * ```
 */
export const EXPONENTIAL_SUBNORMAL = 1074

/**
 * Holds the largest exponent of a finite power of two in double precision.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL + EXPONENTIAL_LARGEST] === 2 ** 1023 // true
 * ```
 */
export const EXPONENTIAL_LARGEST = 1023

/**
 * Holds the smallest exponent of a normal power of two in double precision.
 *
 * @example
 * ```ts
 * EXPONENTIAL_SMALLEST // -1022
 * ```
 */
export const EXPONENTIAL_SMALLEST = -1022

/**
 * Holds the extra binary exponent that carries a subnormal result through the normal range in two
 * exact steps.
 *
 * @example
 * ```ts
 * EXPONENTIAL_RESCUE // 60
 * ```
 */
export const EXPONENTIAL_RESCUE = 60

/**
 * Lists every power of two from 2^-1074 to 2^1023, each exact, indexed by its exponent plus
 * `EXPONENTIAL_SUBNORMAL`.
 *
 * @remarks
 * Each entry comes from integer arithmetic and correctly rounded division by exact powers of two,
 * never from a host's `Math.pow`, so every host holds the same bits.
 *
 * @example
 * ```ts
 * EXPONENTIAL_POWERS[EXPONENTIAL_SUBNORMAL - 1] // 0.5
 * ```
 */
export const EXPONENTIAL_POWERS: readonly number[] = Object.freeze(
	Array.from({ length: EXPONENTIAL_SUBNORMAL + EXPONENTIAL_LARGEST + 1 }, (_, index) =>
		index >= EXPONENTIAL_SUBNORMAL
			? Number(2n ** BigInt(index - EXPONENTIAL_SUBNORMAL))
			: 1 /
				Number(2n ** BigInt(Math.min(EXPONENTIAL_SUBNORMAL - index, EXPONENTIAL_LARGEST))) /
				Number(2n ** BigInt(Math.max(0, EXPONENTIAL_SUBNORMAL - index - EXPONENTIAL_LARGEST))),
	),
)

/**
 * Maps each slot of the thread protocol's control buffer to its 32-bit index.
 *
 * @remarks
 * The calling thread writes a command's `arity` argument slots from `arguments`, each worker's share
 * bound from `bounds` (worker `i` reads slots `bounds + i` and `bounds + i + 1`), and the `opcode`,
 * then resets `done`, raises `generation`, and notifies it. Each worker counts itself into `ready`
 * before it reports ready and out after it stops, and adds itself to `done` when its share ends. A
 * share that throws ends its worker's program instead, which the thread host records as a failure.
 * `arguments` holds 12 slots, and a control buffer holds `bounds + size + 1` slots in all.
 *
 * @example
 * ```ts
 * new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4 + 1) * 4)) // a four-worker control
 * ```
 */
export const CONTROL_SLOTS = Object.freeze({
	generation: 0,
	done: 1,
	opcode: 2,
	arity: 3,
	ready: 4,
	arguments: 5,
	bounds: 17,
} as const)

/**
 * Maps each command of the thread protocol to the opcode the calling thread writes.
 *
 * @remarks
 * `multiply` runs the kernel's `multiply` export, which multiplies `F32` weights, over the worker's
 * share. `multiplyQ5_0`, `multiplyQ8_0`, `multiplyQ4_K`, `multiplyQ6_K`, and `multiplyBF16` each run
 * the export of the same name, which multiplies weights of the format the name ends with, so the
 * opcode alone selects the export and no argument slot carries a format. `attend` runs the `attend`
 * export, `attendTile` runs the `attendTile` export over a share of a vision run's tile heads, `gate`
 * runs the `gate` export, `convolve` runs the `convolve` export over a share of a
 * delta block's channels, `recur` runs the `recur` export over a share of its value heads, and
 * `stop` ends the worker's command loop.
 *
 * @example
 * ```ts
 * THREAD_OPCODES.stop // 3
 * ```
 */
export const THREAD_OPCODES = Object.freeze({
	multiply: 1,
	attend: 2,
	stop: 3,
	gate: 4,
	multiplyQ5_0: 5,
	multiplyQ8_0: 6,
	multiplyQ4_K: 7,
	multiplyQ6_K: 8,
	multiplyBF16: 9,
	convolve: 10,
	recur: 11,
	attendTile: 12,
	quantizeQ8_0Share: 13,
	quantizeQ8_KShare: 14,
	multiplyTranspose: 15,
	multiplyTransposeBF16: 16,
	multiplyTransposeQ5_0: 17,
	multiplyTransposeQ8_0: 18,
	multiplyTransposeQ4_K: 19,
	multiplyTransposeQ6_K: 20,
	normalize: 21,
	rotate: 22,
	unit: 23,
	decay: 24,
	add: 25,
	experts: 26,
} as const)

/**
 * Maps each weight storage format to its integer code in the WebAssembly `experts` descriptor.
 *
 * @example
 * ```ts
 * EXPERT_FORMAT_CODES.Q4_K // 4
 * ```
 */
export const EXPERT_FORMAT_CODES = Object.freeze({
	F32: 0,
	BF16: 1,
	Q5_0: 2,
	Q8_0: 3,
	Q4_K: 4,
	Q6_K: 5,
} as const)

/**
 * Maps each logical group of the WebAssembly `experts` descriptor to its starting 32-bit word slot.
 *
 * @remarks
 * `gate`, `up`, and `down` each occupy three consecutive 32-bit words (`offset`, `stride`,
 * `format`). `input` occupies four consecutive 32-bit words (gate input byte address, gate input
 * byte stride, up input byte address, up input byte stride). `routes`, `scratch`, `output`,
 * `dimension`, `width`, and `active` occupy one 32-bit word each, and `length` is the total slot
 * count.
 *
 * @example
 * ```ts
 * EXPERT_DESCRIPTOR_SLOTS.length // 19
 * ```
 */
export const EXPERT_DESCRIPTOR_SLOTS = Object.freeze({
	gate: 0,
	up: 3,
	down: 6,
	input: 9,
	routes: 13,
	scratch: 14,
	output: 15,
	dimension: 16,
	width: 17,
	active: 18,
	length: 19,
} as const)

/**
 * Maps each parameter and local of the WebAssembly `experts` function to its local index.
 *
 * @example
 * ```ts
 * EXPERT_LOCALS.work // 3
 * ```
 */
export const EXPERT_LOCALS = Object.freeze({
	descriptor: 0,
	start: 1,
	end: 2,
	work: 3,
	token: 4,
	expert: 5,
	active: 6,
	dimension: 7,
	width: 8,
	scratch: 9,
	output: 10,
	input: 11,
	weight: 12,
	format: 13,
	stride: 14,
	quantized: 15,
} as const)

/**
 * Holds the longest time, in milliseconds, a thread may take to report ready or to finish its share.
 *
 * @remarks
 * A thread host's `timeout` option sets another bound for its start; a thread executor bounds every
 * share by this one.
 *
 * @example
 * ```ts
 * THREAD_TIMEOUT // 60000
 * ```
 */
export const THREAD_TIMEOUT = 60_000

/**
 * Holds the most UTF-16 code units a thread fault keeps of each text: the reason a worker gives for
 * failing to start, and the name and the message of the error a worker raises after it started.
 *
 * @example
 * ```ts
 * THREAD_FAULT_LIMIT // 500
 * ```
 */
export const THREAD_FAULT_LIMIT = 500

/**
 * Maps each slot of a thread host's status buffer to its 32-bit index.
 *
 * @remarks
 * A host creates the buffer when it starts and sends it to every worker beside the setup. A worker
 * that raises or exits with a nonzero code after it starts records its failure, and so do the host's
 * own listeners for a failure only the calling thread observes; the first failure wins, and the
 * record never resets. A failure claims the record by writing its worker's index plus one in
 * `claim`, writes the raised error's name and message, and only then publishes the index plus one in
 * `fault`, so a thread that reads a nonzero `fault` reads the whole record. `name` and `message` hold
 * each text's length in UTF-16 code units plus one, and 0 when the failure carries no such text: an
 * exit carries neither, and a thrown value that is not an `Error` carries a message alone. The code
 * units follow from `text`: `THREAD_FAULT_LIMIT + 1` of the name, then as many of the message, each
 * text cut at that length. While a server host's `wait` blocks on a slot of the setup's control
 * buffer, it records that slot's index plus one in `watch` and the value it waits on in `value`, so
 * a failing worker can change that slot and wake it. A zero `fault`, `claim`, or `watch` records
 * nothing.
 *
 * @example
 * ```ts
 * Atomics.load(status, THREAD_STATUS_SLOTS.fault) // 0 while every worker runs
 * ```
 */
export const THREAD_STATUS_SLOTS = Object.freeze({
	fault: 0,
	watch: 1,
	value: 2,
	claim: 3,
	name: 4,
	message: 5,
	text: 6,
} as const)

/**
 * Holds the source of the function expression each thread host's bootstrap calls to record its
 * worker's failure in the host's status buffer.
 *
 * @remarks
 * A bootstrap runs in a worker, which imports nothing, so each host face interpolates this one-line
 * source into its bootstrap line. The function takes the status buffer, the setup's control buffer,
 * the worker's index, and `{ error }` holding the thrown value, or no fourth argument for a failure
 * that threw nothing, such as an exit. Unless an earlier failure holds the record, it claims the
 * record, writes an `Error`'s name and message, or another value's `String` form as the message
 * alone, each cut at `THREAD_FAULT_LIMIT + 1` code units, and publishes the worker in `fault`; a
 * value whose name or text cannot be read writes the message `an unreadable value`. It then changes
 * the control slot a server host's `wait` records in `watch` away from the value it waits on, and
 * notifies that slot, so the wait wakes.
 *
 * @example
 * ```ts
 * `const report = ${THREAD_FAULT_RECORDER}; report(status, setup.control, setup.index, { error })`
 * ```
 */
export const THREAD_FAULT_RECORDER: string = `(status, control, index, failure) => { const cells = new Int32Array(status); if (Atomics.compareExchange(cells, ${THREAD_STATUS_SLOTS.claim}, 0, index + 1) !== 0) return; if (failure !== undefined) { const texts = ((error) => { try { return error instanceof Error ? [String(error.name), String(error.message)] : [undefined, String(error)] } catch { return [undefined, 'an unreadable value'] } })(failure.error); const units = new Uint16Array(status, ${THREAD_STATUS_SLOTS.text * Int32Array.BYTES_PER_ELEMENT}, ${2 * (THREAD_FAULT_LIMIT + 1)}); for (const [half, text] of texts.entries()) { if (text === undefined) continue; const length = Math.min(text.length, ${THREAD_FAULT_LIMIT + 1}); for (let unit = 0; unit < length; unit += 1) units[half * ${THREAD_FAULT_LIMIT + 1} + unit] = text.charCodeAt(unit); Atomics.store(cells, half === 0 ? ${THREAD_STATUS_SLOTS.name} : ${THREAD_STATUS_SLOTS.message}, length + 1) } } Atomics.store(cells, ${THREAD_STATUS_SLOTS.fault}, index + 1); const watch = Atomics.load(cells, ${THREAD_STATUS_SLOTS.watch}); if (watch === 0) return; const slots = new Int32Array(control); const value = Atomics.load(cells, ${THREAD_STATUS_SLOTS.value}); Atomics.compareExchange(slots, watch - 1, value, ~value); Atomics.notify(slots, watch - 1) }`

/**
 * Holds the program of the kernel's command loop, which a thread executor runs on every worker.
 *
 * @remarks
 * A worker starts from text, because the package ships one bundle per face, and a worker file beside
 * the bundle would differ between the `.ts` source tree and the built `.js` output. Each host face
 * appends one bootstrap line that hands the first message, a `ThreadContext`, to `serveThread`. The
 * program imports nothing: it instantiates the kernel module over the shared memory, counts itself
 * into the control's `ready` slot, reports ready, and serves commands until `stop`, calling the
 * export the opcode's `THREAD_OPCODES` name names over the share bounds its slots name. It reads the
 * generation before it reports ready, so a command sent the moment every worker is ready is never
 * missed. It waits again while the generation still holds the one it last served, so a wake that
 * leaves the generation unchanged runs no share and counts nothing done: the calling thread raises
 * the generation before it notifies, so a worker that sees the raise serves the command and can
 * block again before that notify arrives and wakes it. A share that throws, such as a WebAssembly trap, ends the program with that error: the
 * worker counts itself neither done nor out of `ready`, and its host records the failure with the
 * error's name and message and refuses the waiting thread.
 *
 * @example
 * ```ts
 * KERNEL_PROGRAM.source.startsWith('function serveThread(setup, post) {') // true
 * ```
 */
export const KERNEL_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	const exports = ${JSON.stringify(Object.fromEntries(Object.entries(THREAD_OPCODES).map(([name, opcode]) => [opcode, name])))}
	let kernel
	try {
		kernel = new WebAssembly.Instance(setup.module, { env: { memory: setup.memory, exp: Math.exp } }).exports
	} catch (error) {
		post({ error: String(error) })
		return
	}
	let seen = Atomics.load(control, ${CONTROL_SLOTS.generation})
	Atomics.add(control, ${CONTROL_SLOTS.ready}, 1)
	post({ ready: true })
	for (;;) {
		while (Atomics.load(control, ${CONTROL_SLOTS.generation}) === seen) Atomics.wait(control, ${CONTROL_SLOTS.generation}, seen)
		seen = Atomics.load(control, ${CONTROL_SLOTS.generation})
		const opcode = Atomics.load(control, ${CONTROL_SLOTS.opcode})
		if (opcode === ${THREAD_OPCODES.stop}) break
		const start = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index)
		const end = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index + 1)
		if (end > start) {
			const values = []
			const arity = Atomics.load(control, ${CONTROL_SLOTS.arity})
			for (let slot = 0; slot < arity; slot += 1) values.push(Atomics.load(control, ${CONTROL_SLOTS.arguments} + slot))
			kernel[exports[opcode]](...values, start, end)
		}
		if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === setup.size) Atomics.notify(control, ${CONTROL_SLOTS.done})
	}
	Atomics.sub(control, ${CONTROL_SLOTS.ready}, 1)
	post({ stopped: true })
}
`,
})

/**
 * Holds the most state tokens one backbone `embed` admits when its options name no `limit`.
 *
 * @remarks
 * The P1 probe read a 128-token state on SmolLM2-135M within 450 ms on 15 Node workers, so this is
 * the admitted state limit.
 *
 * @example
 * ```ts
 * BACKBONE_LIMIT // 128
 * ```
 */
export const BACKBONE_LIMIT = 128

/**
 * Holds the most image tokens one encoder `encode` admits when its input names no `limit`.
 *
 * @example
 * ```ts
 * ENCODER_LIMIT // 1024
 * ```
 */
export const ENCODER_LIMIT = 1024

/**
 * Holds the `general.architecture` value of a projector file, mirroring llama.cpp's `clip` files.
 *
 * @example
 * ```ts
 * CLIP_ARCHITECTURE // 'clip'
 * ```
 */
export const CLIP_ARCHITECTURE = 'clip'

/**
 * Holds the `clip.projector_type` value of the one projector graph the encoder runs, llama.cpp's
 * `qwen3vl` graph (`tools/mtmd/models/qwen3vl.cpp`).
 *
 * @example
 * ```ts
 * CLIP_PROJECTOR // 'qwen3vl_merger'
 * ```
 */
export const CLIP_PROJECTOR = 'qwen3vl_merger'

/**
 * Maps the facts a projector file states about its graph to the `clip.*` metadata keys that hold
 * them.
 *
 * @remarks
 * `vision` mirrors `clip.has_vision_encoder`, `projector` mirrors `clip.projector_type`, `gelu`
 * mirrors `clip.use_gelu`, and `deepstack` mirrors `clip.vision.is_deepstack_layers`, one flag per
 * block.
 *
 * @example
 * ```ts
 * CLIP_KEYS.projector // 'clip.projector_type'
 * ```
 */
export const CLIP_KEYS = Object.freeze({
	vision: 'clip.has_vision_encoder',
	projector: 'clip.projector_type',
	gelu: 'clip.use_gelu',
	deepstack: 'clip.vision.is_deepstack_layers',
} as const)

/**
 * Maps each `Projector` member to the `clip.vision.*` metadata key that holds it.
 *
 * @example
 * ```ts
 * PROJECTOR_KEYS.dimension // 'clip.vision.embedding_length'
 * ```
 */
export const PROJECTOR_KEYS = Object.freeze({
	dimension: 'clip.vision.embedding_length',
	layers: 'clip.vision.block_count',
	heads: 'clip.vision.attention.head_count',
	width: 'clip.vision.feed_forward_length',
	projection: 'clip.vision.projection_dim',
	patch: 'clip.vision.patch_size',
	merge: 'clip.vision.spatial_merge_size',
	size: 'clip.vision.image_size',
	epsilon: 'clip.vision.attention.layer_norm_epsilon',
	mean: 'clip.vision.image_mean',
	scale: 'clip.vision.image_std',
} as const)

/**
 * Holds the name of the normalization before the vision blocks, which llama.cpp's `qwen3vl` graph
 * applies when a file holds it and the encoder refuses.
 *
 * @example
 * ```ts
 * VISION_PRE_NORM // 'v.pre_ln.weight'
 * ```
 */
export const VISION_PRE_NORM = 'v.pre_ln.weight'

/**
 * Holds the frequency base of the vision encoder's two-axis rotary, as llama.cpp's `qwen3vl` graph
 * passes it to `ggml_rope_multi`.
 *
 * @example
 * ```ts
 * VISION_THETA // 10000
 * ```
 */
export const VISION_THETA = 10_000

/**
 * Holds the cubic coefficient of the tanh GELU, `GELU_COEF_A` in llama.cpp's `ggml-cpu/vec.h`, in
 * single precision.
 *
 * @example
 * ```ts
 * GELU_COEFFICIENT === Math.fround(0.044715) // true
 * ```
 */
export const GELU_COEFFICIENT = Math.fround(0.044715)

/**
 * Holds √(2/π) in single precision, `SQRT_2_OVER_PI` in llama.cpp's `ggml-cpu/vec.h`.
 *
 * @example
 * ```ts
 * GELU_SCALE === Math.fround(Math.sqrt(2 / Math.PI)) // true
 * ```
 */
export const GELU_SCALE = Math.fround(0.7978845608028654)

/**
 * Holds the magnitude past which llama.cpp's table GELU returns 0 below and the input above.
 *
 * @example
 * ```ts
 * GELU_LIMIT // 10
 * ```
 */
export const GELU_LIMIT = 10

/**
 * Holds the largest seed a sampler takes, 2³² − 1.
 *
 * @remarks
 * `seededRandom` of `@orkestrel/contract` reads its seed as an unsigned 32-bit integer, so a larger
 * seed would wrap onto a smaller one.
 *
 * @example
 * ```ts
 * SEED_LIMIT // 4294967295
 * ```
 */
export const SEED_LIMIT = 4_294_967_295

/**
 * Holds the largest top-k count `computeTopK` selects in one pass over the logits; a larger count
 * sorts every token.
 *
 * @remarks
 * On 49,152 logits, SmolLM2's vocabulary, one solo Node run on 2026-11-20 read the selection at
 * 0.38 ms for this count on seeded logits, and at 12.9 ms when the logits ascend by id, its worst
 * case, against 11.6 ms for the full sort of the seeded logits. The worst case grows with the count:
 * an earlier probe of the same selection read 21.5 ms at 128 and 216 ms at 1,024.
 *
 * @example
 * ```ts
 * SAMPLER_SELECTION_LIMIT // 64
 * ```
 */
export const SAMPLER_SELECTION_LIMIT = 64

/**
 * Holds the bytes in one WebAssembly memory page.
 *
 * @remarks
 * Mirrors the page size the WebAssembly specification fixes for a 32-bit memory.
 *
 * @example
 * ```ts
 * Math.ceil(bytes / MEMORY_PAGE) // the pages a memory of `bytes` bytes needs
 * ```
 */
export const MEMORY_PAGE = 65_536

/**
 * Maps each parameter of a head to the name of the GGUF tensor a head file stores it under.
 *
 * @remarks
 * `matrix` holds the `[labels, width]` weight matrix, which GGUF records innermost first as
 * `[width, labels]`; `bias` holds `[labels]`; `mean` and `scale` hold `[width]`.
 *
 * @example
 * ```ts
 * HEAD_TENSORS.matrix // 'head.weight'
 * ```
 */
export const HEAD_TENSORS = Object.freeze({
	matrix: 'head.weight',
	bias: 'head.bias',
	mean: 'head.mean',
	scale: 'head.scale',
} as const)

/**
 * Holds the display name an infer judge takes when its options name none.
 *
 * @example
 * ```ts
 * INFER_JUDGE_NAME // 'infer'
 * ```
 */
export const INFER_JUDGE_NAME = 'infer'

/**
 * Holds the text that opens every infer judge's `model`, before the base digest and the head
 * digests.
 *
 * @example
 * ```ts
 * judge.model.startsWith(INFER_MODEL_PREFIX) // true
 * ```
 */
export const INFER_MODEL_PREFIX = 'infer:'

/**
 * Holds the display name an infer provider takes when its options name none.
 *
 * @example
 * ```ts
 * INFER_PROVIDER_NAME // 'infer'
 * ```
 */
export const INFER_PROVIDER_NAME = 'infer'

/**
 * Holds the sampler options an infer provider takes for each key its options leave out: a
 * temperature of 0.8, a top-k of 40, and a top-p of 0.9.
 *
 * @remarks
 * Each value mirrors the default Ollama gives its `temperature`, `top_k`, and `top_p` options.
 *
 * @example
 * ```ts
 * INFER_PROVIDER_SAMPLER.topK // 40
 * ```
 */
export const INFER_PROVIDER_SAMPLER = Object.freeze({ temperature: 0.8, topK: 40, topP: 0.9 })

/**
 * Holds how many of the last token ids the presence penalty reads: Ollama's default
 * `repeat_last_n`, which it passes to llama.cpp's penalty sampler as `penalty_last_n`.
 *
 * @example
 * ```ts
 * PRESENCE_WINDOW // 64
 * ```
 */
export const PRESENCE_WINDOW = 64

/**
 * Holds the text that opens a chat turn in Qwen3.5's format, Ollama's `imStartTag`.
 *
 * @example
 * ```ts
 * QWEN35_TURN_OPEN // '<|im_start|>'
 * ```
 */
export const QWEN35_TURN_OPEN = '<|im_start|>'

/**
 * Holds the text that ends a chat turn in Qwen3.5's format, Ollama's `imEndTag`.
 *
 * @example
 * ```ts
 * QWEN35_TURN_CLOSE // '<|im_end|>'
 * ```
 */
export const QWEN35_TURN_CLOSE = '<|im_end|>'

/**
 * Holds the tag that opens a tool call in a Qwen3.5 reply.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_OPEN // '<tool_call>'
 * ```
 */
export const QWEN35_TOOL_OPEN = '<tool_call>'

/**
 * Holds the tag that closes a tool call in a Qwen3.5 reply.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_CLOSE // '</tool_call>'
 * ```
 */
export const QWEN35_TOOL_CLOSE = '</tool_call>'

/**
 * Holds the tag that opens a tool result in a Qwen3.5 prompt.
 *
 * @example
 * ```ts
 * QWEN35_RESPONSE_OPEN // '<tool_response>'
 * ```
 */
export const QWEN35_RESPONSE_OPEN = '<tool_response>'

/**
 * Holds the tag that closes a tool result in a Qwen3.5 prompt.
 *
 * @example
 * ```ts
 * QWEN35_RESPONSE_CLOSE // '</tool_response>'
 * ```
 */
export const QWEN35_RESPONSE_CLOSE = '</tool_response>'

/**
 * Holds the text Ollama's `qwen3.5` renderer writes after `system` and a line break, before the
 * first tool definition, when a request advertises tools.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/renderers/qwen35.go`, line 235.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_PREAMBLE.endsWith('<tools>') // true
 * ```
 */
export const QWEN35_TOOL_PREAMBLE: string =
	'# Tools\n\nYou have access to the following functions:\n\n<tools>'

/**
 * Holds the text Ollama's `qwen3.5` renderer writes after the last tool definition: the closing
 * `</tools>` tag, the call format, and the reminder.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/renderers/qwen35.go`, lines 19 to 43, its `qwen35ToolPostamble`.
 *
 * @example
 * ```ts
 * QWEN35_TOOL_POSTAMBLE.endsWith('</IMPORTANT>') // true
 * ```
 */
export const QWEN35_TOOL_POSTAMBLE: string =
	'\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>'

/**
 * Holds the pattern of a tag Ollama's tool-call reader rewrites into an XML element with a `name`
 * attribute: `<tag=value>` becomes `<tag name="value">`, `qwenTagRegex`.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/parsers/qwen3coder.go`, line 421. Go's `\w` is the ASCII word
 * class JavaScript's `\w` matches without the `u` flag.
 *
 * @example
 * ```ts
 * '<function=refund>'.replace(QWEN35_TAG_PATTERN, '<$1 name="$2">') // '<function name="refund">'
 * ```
 */
export const QWEN35_TAG_PATTERN = /<(\w+)=([^>]+)>/g

/**
 * Holds the pattern of an element tag Ollama's tool-call reader keeps as markup, `qwenXMLTagRegex`:
 * an opening or closing `function` or `parameter` tag, with an optional `name` attribute.
 *
 * @remarks
 * Read from Ollama 0.40.19's `model/parsers/qwen3coder.go`, line 422. Go's `\s` is the class of tab,
 * line feed, form feed, carriage return, and space, written out here.
 *
 * @example
 * ```ts
 * '<parameter name="order">'.match(QWEN35_ELEMENT_PATTERN) // ['<parameter name="order">']
 * ```
 */
export const QWEN35_ELEMENT_PATTERN = /<\/?(?:function|parameter)(?:[\t\n\f\r ]+name="[^"]*")?>/g

/**
 * Holds the prefix of a tool call's id, as Ollama's `toolCallId` writes it.
 *
 * @example
 * ```ts
 * TOOL_ID_PREFIX // 'call_'
 * ```
 */
export const TOOL_ID_PREFIX = 'call_'

/**
 * Holds the characters of a tool call's id after its prefix, as Ollama's `toolCallId` draws them.
 *
 * @example
 * ```ts
 * TOOL_ID_ALPHABET.length // 36
 * ```
 */
export const TOOL_ID_ALPHABET = 'abcdefghijklmnopqrstuvwxyz0123456789'

/**
 * Holds how many characters a tool call's id draws after its prefix, as Ollama's `toolCallId` does.
 *
 * @example
 * ```ts
 * TOOL_ID_LENGTH // 8
 * ```
 */
export const TOOL_ID_LENGTH = 8

/**
 * Lists SHA-256's 64 round constants, FIPS 180-4 § 4.2.2.
 *
 * @example
 * ```ts
 * SHA256_ROUNDS[0] // 0x428a2f98
 * ```
 */
export const SHA256_ROUNDS: readonly number[] = Object.freeze([
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
])

/**
 * Holds the state a SHA-256 computation starts from: FIPS 180-4 § 5.3.3's initial hash value, no
 * buffered bytes, and no bytes absorbed.
 *
 * @example
 * ```ts
 * finishSHA256(SHA256_START) // 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
 * ```
 */
export const SHA256_START: SHA256State = Object.freeze({
	words: Object.freeze([
		0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
	]),
	tail: Object.freeze(new Uint8Array(0)),
	length: 0,
})

/**
 * Holds the length from which `digestBytes` digests through `updateSHA256` rather than
 * `crypto.subtle`, which refuses 2^31 bytes or more on Node 22 (read 2026-11-28 on Node 22.23.5).
 *
 * @example
 * ```ts
 * SHA256_LIMIT // 2147483648
 * ```
 */
export const SHA256_LIMIT = 2 ** 31

/**
 * Holds the most bytes `digestBytes` absorbs between two yields to the event loop on its
 * `updateSHA256` path.
 *
 * @example
 * ```ts
 * SHA256_PIECE // 67108864
 * ```
 */
export const SHA256_PIECE = 2 ** 26

/**
 * Holds the most 64-byte blocks `updateSHA256` hands one `compressSHA256` call, so the call's
 * message schedule stays at 256 KiB.
 *
 * @example
 * ```ts
 * SHA256_BLOCKS // 1024
 * ```
 */
export const SHA256_BLOCKS = 1024

/**
 * Holds the most bytes one host read of a byte source takes, and its default: a longer range reads
 * in pieces of this length, under the 2^31 bytes one `node:fs` read admits.
 *
 * @example
 * ```ts
 * PIECE_LIMIT // 1073741824
 * ```
 */
export const PIECE_LIMIT = 2 ** 30

/**
 * Holds the most pieces `createBackbone` reads a base file in, one `load` event after each, for a
 * file below 16 GiB.
 *
 * @remarks
 * Each piece is the smallest power of two that splits the file into at most this many, capped at
 * `PIECE_LIMIT` bytes, so a file of 16 GiB or more reads in more pieces, and every read starts on a
 * piece boundary of a cached source whose pieces are a power of two long.
 *
 * @example
 * ```ts
 * LOAD_PIECES // 16
 * ```
 */
export const LOAD_PIECES = 16

/**
 * Lists the decoder block groups a LoRA adapter pair can modify.
 *
 * @example
 * ```ts
 * ADAPTER_GROUPS.includes('delta') // true
 * ```
 */
export const ADAPTER_GROUPS = Object.freeze(['attention', 'delta', 'feedforward', 'moe'] as const)

/**
 * Lists the projection slots a LoRA adapter pair can modify within its group.
 *
 * @example
 * ```ts
 * ADAPTER_SLOTS.includes('qkv') // true
 * ```
 */
export const ADAPTER_SLOTS = Object.freeze([
	'query',
	'key',
	'value',
	'output',
	'qkv',
	'gate',
	'beta',
	'alpha',
	'up',
	'down',
	'router',
] as const)

/**
 * Lists the GGUF projection target stems a LoRA adapter can modify across Llama, Qwen3.5, and
 * Granite MoE blocks.
 *
 * @example
 * ```ts
 * ADAPTER_TARGETS.includes('attn_qkv') // true
 * ```
 */
export const ADAPTER_TARGETS = Object.freeze([
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_output',
	'attn_qkv',
	'attn_gate',
	'ssm_beta',
	'ssm_alpha',
	'ssm_out',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
	'ffn_gate_inp',
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
] as const)

/**
 * Maps each GGUF LoRA target stem to its decoder block group and projection slot.
 *
 * @example
 * ```ts
 * ADAPTER_TARGET_SPECS.ssm_out // { group: 'delta', slot: 'output' }
 * ```
 */
export const ADAPTER_TARGET_SPECS = Object.freeze({
	attn_q: Object.freeze({ group: 'attention', slot: 'query' } as const),
	attn_k: Object.freeze({ group: 'attention', slot: 'key' } as const),
	attn_v: Object.freeze({ group: 'attention', slot: 'value' } as const),
	attn_output: Object.freeze({ group: 'attention', slot: 'output' } as const),
	attn_qkv: Object.freeze({ group: 'delta', slot: 'qkv' } as const),
	attn_gate: Object.freeze({ group: 'delta', slot: 'gate' } as const),
	ssm_beta: Object.freeze({ group: 'delta', slot: 'beta' } as const),
	ssm_alpha: Object.freeze({ group: 'delta', slot: 'alpha' } as const),
	ssm_out: Object.freeze({ group: 'delta', slot: 'output' } as const),
	ffn_gate: Object.freeze({ group: 'feedforward', slot: 'gate' } as const),
	ffn_up: Object.freeze({ group: 'feedforward', slot: 'up' } as const),
	ffn_down: Object.freeze({ group: 'feedforward', slot: 'down' } as const),
	ffn_gate_inp: Object.freeze({ group: 'moe', slot: 'router' } as const),
	ffn_gate_exps: Object.freeze({ group: 'moe', slot: 'gate' } as const),
	ffn_up_exps: Object.freeze({ group: 'moe', slot: 'up' } as const),
	ffn_down_exps: Object.freeze({ group: 'moe', slot: 'down' } as const),
} as const satisfies Readonly<
	Record<AdapterTarget, { readonly group: AdapterGroup; readonly slot: AdapterSlot }>
>)

/**
 * Maps each GGUF LoRA adapter metadata entry to its key text.
 *
 * @remarks
 * Mirrors llama.cpp's GGUF adapter metadata (`general.type`, `adapter.type`, `adapter.lora.alpha`)
 * and `@orkestrel/infer`'s optional base binding digest (`orkestrel.base`).
 *
 * @example
 * ```ts
 * ADAPTER_KEYS.alpha // 'adapter.lora.alpha'
 * ```
 */
export const ADAPTER_KEYS = Object.freeze({
	role: 'general.type',
	format: 'adapter.type',
	alpha: 'adapter.lora.alpha',
	base: 'orkestrel.base',
} as const)

/**
 * Lists the tensor formats a GGUF LoRA adapter file admits, each widened to `F32` on load.
 *
 * @example
 * ```ts
 * ADAPTER_FORMATS.includes('BF16') // true
 * ```
 */
export const ADAPTER_FORMATS = Object.freeze(['F32', 'F16', 'BF16'] as const)

/**
 * Matches one GGUF LoRA adapter tensor name: `blk.<layer>.<target>.weight.lora_a` or `.lora_b`.
 *
 * @example
 * ```ts
 * ADAPTER_TENSOR_PATTERN.test('blk.0.attn_q.weight.lora_a') // true
 * ```
 */
export const ADAPTER_TENSOR_PATTERN = /^blk\.(\d+)\.([a-z0-9_]+)\.weight\.(lora_a|lora_b)$/

/**
 * Holds the vocabulary strip width used by strip-mined cross-entropy scoring and readout passes.
 *
 * @example
 * ```ts
 * VOCABULARY_STRIP // 16384
 * ```
 */
export const VOCABULARY_STRIP = 16_384

/**
 * Holds the minimum activation row count at which `ThreadExecutor` dispatches activation
 * quantization across worker threads instead of quantizing on the calling thread.
 *
 * @example
 * ```ts
 * QUANTIZE_PARALLEL_THRESHOLD // 8
 * ```
 */
export const QUANTIZE_PARALLEL_THRESHOLD = 8

/**
 * Lists the attention KV cache element formats admitted by paged batch scheduling.
 *
 * @example
 * ```ts
 * CACHE_FORMATS.includes('Q8_0') // true
 * ```
 */
export const CACHE_FORMATS = Object.freeze(['F32', 'F16', 'Q8_0'] as const)

/**
 * Lists the tensor formats admitted in a full-rank section patch GGUF file, each widened to `F32`
 * on load.
 *
 * @example
 * ```ts
 * SECTION_FORMATS.includes('Q8_0') // true
 * ```
 */
export const SECTION_FORMATS = Object.freeze(['F32', 'BF16', 'Q8_0'] as const)

/**
 * Lists the GGUF tensor target stems a full-rank `Section` patch can override across decoder
 * blocks and top-level readout weights.
 *
 * @example
 * ```ts
 * SECTION_TARGETS.includes('output') // true
 * ```
 */
export const SECTION_TARGETS = Object.freeze([
	'attn_norm',
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_q_norm',
	'attn_k_norm',
	'attn_output',
	'attn_qkv',
	'attn_gate',
	'ssm_beta',
	'ssm_alpha',
	'ssm_conv1d',
	'ssm_dt',
	'ssm_a',
	'ssm_norm',
	'ssm_out',
	'ffn_norm',
	'post_attention_norm',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
	'ffn_gate_inp',
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
	'token_embd',
	'output_norm',
	'output',
] as const)

/**
 * Lists the GGUF target stems whose tensors stack one `[rows, columns]` matrix per expert, stored
 * `[columns, rows, experts]` on disk and `[experts, rows, columns]` at run time.
 *
 * @example
 * ```ts
 * STACKED_TARGETS.includes('ffn_up_exps') // true
 * ```
 */
export const STACKED_TARGETS = Object.freeze([
	'ffn_gate_exps',
	'ffn_up_exps',
	'ffn_down_exps',
] as const)

/**
 * Maps each full-rank section target stem to its GGUF tensor suffix.
 *
 * @example
 * ```ts
 * SECTION_TARGET_SUFFIXES.ssm_dt // 'ssm_dt.bias'
 * ```
 */
export const SECTION_TARGET_SUFFIXES = Object.freeze({
	attn_norm: 'attn_norm.weight',
	attn_q: 'attn_q.weight',
	attn_k: 'attn_k.weight',
	attn_v: 'attn_v.weight',
	attn_q_norm: 'attn_q_norm.weight',
	attn_k_norm: 'attn_k_norm.weight',
	attn_output: 'attn_output.weight',
	attn_qkv: 'attn_qkv.weight',
	attn_gate: 'attn_gate.weight',
	ssm_beta: 'ssm_beta.weight',
	ssm_alpha: 'ssm_alpha.weight',
	ssm_conv1d: 'ssm_conv1d.weight',
	ssm_dt: 'ssm_dt.bias',
	ssm_a: 'ssm_a',
	ssm_norm: 'ssm_norm.weight',
	ssm_out: 'ssm_out.weight',
	ffn_norm: 'ffn_norm.weight',
	post_attention_norm: 'post_attention_norm.weight',
	ffn_gate: 'ffn_gate.weight',
	ffn_up: 'ffn_up.weight',
	ffn_down: 'ffn_down.weight',
	ffn_gate_inp: 'ffn_gate_inp.weight',
	ffn_gate_exps: 'ffn_gate_exps.weight',
	ffn_up_exps: 'ffn_up_exps.weight',
	ffn_down_exps: 'ffn_down_exps.weight',
	token_embd: 'token_embd.weight',
	output_norm: 'output_norm.weight',
	output: 'output.weight',
} as const)

/**
 * Maps each GGUF section patch metadata entry to its key text.
 *
 * @example
 * ```ts
 * SECTION_KEYS.role // 'general.type'
 * ```
 */
export const SECTION_KEYS = Object.freeze({
	role: 'general.type',
	version: 'orkestrel.patch.version',
	base: 'orkestrel.base',
} as const)

/**
 * Matches one GGUF section patch tensor name: a block tensor (`blk.<layer>.<suffix>`) or a
 * top-level tensor (`token_embd.weight`, `output_norm.weight`, or `output.weight`).
 *
 * @example
 * ```ts
 * SECTION_TENSOR_PATTERN.test('blk.0.ffn_down.weight') // true
 * ```
 */
export const SECTION_TENSOR_PATTERN =
	/^(?:blk\.(\d+)\.([a-z0-9_]+(?:\.(?:weight|bias))?)|(token_embd|output_norm|output)\.weight)$/

/**
 * Holds the default activation checkpointing segment width in tokens for segmented backward passes.
 *
 * @example
 * ```ts
 * BACKWARD_SEGMENT // 64
 * ```
 */
export const BACKWARD_SEGMENT = 64

/**
 * Holds the canonical token chunk width `C = 64` for Difference-Form Compact WY gated delta rule
 * forward and backward passes.
 *
 * @example
 * ```ts
 * DELTA_WY_CHUNK // 64
 * ```
 */
export const DELTA_WY_CHUNK = 64

/**
 * Lists the full-rank section target stems that hold 1D RMS normalization gains kept active as
 * persistent anchors during LISA block rotation.
 *
 * @example
 * ```ts
 * SECTION_NORM_TARGETS.includes('output_norm') // true
 * ```
 */
export const SECTION_NORM_TARGETS = Object.freeze([
	'attn_norm',
	'attn_q_norm',
	'attn_k_norm',
	'ssm_norm',
	'ffn_norm',
	'post_attention_norm',
	'output_norm',
] as const)

/**
 * Holds the distance from a whole `Q8_0` quantum within which a dithered `encodeCompactTensor`
 * rounds a scaled lane to nearest instead of stochastically, so a tensor decoded from `Q8_0`
 * re-encodes to the same bytes.
 *
 * @example
 * ```ts
 * DITHER_SNAP // 0.000244140625
 * ```
 */
export const DITHER_SNAP = 2 ** -12

/**
 * Holds the default maximum concurrent request slots admitted by `BatchScheduler`.
 *
 * @example
 * ```ts
 * BATCH_SLOTS // 8
 * ```
 */
export const BATCH_SLOTS = 8

/**
 * Holds the default number of token rows stored per physical paged attention KV block.
 *
 * @example
 * ```ts
 * BATCH_BLOCK // 16
 * ```
 */
export const BATCH_BLOCK = 16

/**
 * Holds the default maximum packed activation rows per coalesced CPU `BatchScheduler.step`
 * iteration (`M = B_dec + rows_prefill`).
 *
 * @example
 * ```ts
 * BATCH_CHUNK // 32
 * ```
 */
export const BATCH_CHUNK = 32

/**
 * Holds the default maximum number of hybrid `DeltaState` prefix boundary snapshots retained in the
 * LRU prefix cache.
 *
 * @example
 * ```ts
 * BATCH_PREFIXES // 4
 * ```
 */
export const BATCH_PREFIXES = 4

/**
 * Holds the maximum finite magnitude representable in an `'F16'` resting `DeltaSnapshot` before
 * `encodeDeltaSnapshot` preserves exact `'F32'` arrays instead.
 *
 * @example
 * ```ts
 * DELTA_SNAPSHOT_MAX // 65504
 * ```
 */
export const DELTA_SNAPSHOT_MAX = 65_504

/**
 * Maps each vision pass program to the uniform struct its `@orkestrel/wgsl` programs read, every
 * member a 32-bit unsigned integer that `planVisionPasses` writes in member order.
 *
 * @remarks
 * The `multiply` struct serves the `decode`, `tile32`, and `tile` programs. A float, such as the
 * `layernorm` epsilon, travels as its single-precision bits, as `readFloatBits` gives them, and the
 * program reads it back through `bitcast<f32>`.
 *
 * @example
 * ```ts
 * VISION_SHAPES.gelu.offsets // { offset: 0, length: 4 }
 * ```
 */
export const VISION_SHAPES: Readonly<Record<VisionPassProgram, WGSLStruct>> = Object.freeze({
	multiply: createWGSLStruct('Shape', {
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	}),
	add: createWGSLStruct('Shape', { base: 'u32', source: 'u32', length: 'u32' }),
	rotate: createWGSLStruct('Shape', {
		base: 'u32',
		stride: 'u32',
		heads: 'u32',
		pitch: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
	}),
	layernorm: createWGSLStruct('Shape', {
		source: 'u32',
		destination: 'u32',
		gain: 'u32',
		bias: 'u32',
		count: 'u32',
		width: 'u32',
		epsilon: 'u32',
	}),
	bias: createWGSLStruct('Shape', { destination: 'u32', bias: 'u32', width: 'u32', count: 'u32' }),
	gelu: createWGSLStruct('Shape', { offset: 'u32', length: 'u32' }),
	attend: createWGSLStruct('Shape', {
		projected: 'u32',
		attended: 'u32',
		patches: 'u32',
		heads: 'u32',
		head: 'u32',
		dimension: 'u32',
	}),
})

/**
 * Holds the WGSL fragments the vision programs link beside `WGSL_PLACE` and `WGSL_SUM` of
 * `@orkestrel/wgsl`: the `F32` weight reader, the multiply's row reduction, its two tile bodies, and
 * the attention pass's workgroup storage.
 *
 * @remarks
 * `weight` declares `readWeight(row, column)` over the `weights` slot at the byte offset
 * `shape.weights`, rows `shape.columns` wide. `row` declares `writeRow`, which sums 32 lanes of one
 * weight row: 8 lanes sum 4 each, then one lane sums those 8; its `subgroups` variant sums each
 * subgroup of at most 32 invocations through `subgroupAdd`, then one lane sums the 32 entries.
 * `tile32` and `tile` declare the multiply's 32x32 and 64x64 tile bodies, which stage decoded weight
 * rows and activation rows in workgroup storage; each `f16` variant stages the weights as halves and
 * keeps every sum in single precision. The `tile32` and `tile` programs list `weight` beside them.
 * `attention` declares the attention pass's query and score storage.
 *
 * @example
 * ```ts
 * VISION_FRAGMENTS.row.variant?.extension // 'subgroups'
 * ```
 */
export const VISION_FRAGMENTS: Readonly<
	Record<'weight' | 'row' | 'tile32' | 'tile' | 'attention', WGSLFragment>
> = Object.freeze({
	weight: createWGSLFragment({
		name: 'weight',
		source: /* wgsl */ `
fn readWeight(row: u32, column: u32) -> f32 {
	return bitcast<f32>(weights[(shape.weights >> 2u) + row * shape.columns + column]);
}
`,
	}),
	row: createWGSLFragment({
		name: 'row',
		source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;
var<workgroup> eighths: array<f32, 64>;

fn writeRow(invocation: Invocation, live: bool, sum: f32, address: u32) {
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	lanes[local] = sum;
	workgroupBarrier();
	if (lane < 8u) {
		let at = slot * 32u + lane * 4u;
		eighths[slot * 8u + lane] = lanes[at] + lanes[at + 1u] + lanes[at + 2u] + lanes[at + 3u];
	}
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		for (var part = 0u; part < 8u; part += 1u) {
			total = total + eighths[slot * 8u + part];
		}
		state[address] = total;
	}
}
`,
		variant: {
			extension: 'subgroups',
			source: /* wgsl */ `
var<workgroup> lanes: array<f32, 256>;

fn writeRow(invocation: Invocation, live: bool, sum: f32, address: u32) {
	let local = invocation.local_invocation_index;
	let slot = local / 32u;
	let lane = local % 32u;
	let sgSum = subgroupAdd(sum);
	let first = select(0.0, sgSum, invocation.subgroup_invocation_id == 0u);
	lanes[local] = select(sum, first, invocation.subgroup_size <= 32u);
	workgroupBarrier();
	if (live && lane == 0u) {
		var total = 0.0;
		let base = slot * 32u;
		for (var i = 0u; i < 32u; i += 1u) {
			total = total + lanes[base + i];
		}
		state[address] = total;
	}
}
`,
		},
	}),
	tile32: createWGSLFragment({
		name: 'tile32',
		source: /* wgsl */ `
var<workgroup> tileWeights32: array<f32, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

fn tile32(invocation: Invocation) {
	let local = invocation.local_invocation_index;
	let rowBase = invocation.workgroup_id.x * 32u;
	let activationBase = invocation.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderCol = (local % 8u) * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		for (var part = 0u; part < 4u; part += 1u) {
			let k = loaderCol + part;
			let column = chunk * 32u + k;
			let at = k * 32u + loaderRow;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights32[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs32[at] = value;
		}
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = tileWeights32[base + rOff];
			let w1 = tileWeights32[base + rOff + 1u];
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
		variant: {
			extension: 'f16',
			source: /* wgsl */ `
var<workgroup> tileWeights32: array<f16, 1024>;
var<workgroup> tileInputs32: array<f32, 1024>;

fn tile32(invocation: Invocation) {
	let local = invocation.local_invocation_index;
	let rowBase = invocation.workgroup_id.x * 32u;
	let activationBase = invocation.workgroup_id.y * 32u;
	let loaderRow = local / 8u;
	let loaderVec = local % 8u;
	let kBase = loaderVec * 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var s00 = 0.0;
	var s01 = 0.0;
	var s10 = 0.0;
	var s11 = 0.0;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loaderRow;
		let activation = activationBase + loaderRow;
		let colBase = chunk * 32u + kBase;
		var wVec = vec4<f32>(0.0);
		var aVec = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (colBase < shape.columns) { wVec.x = readWeight(row, colBase); }
			if (colBase + 1u < shape.columns) { wVec.y = readWeight(row, colBase + 1u); }
			if (colBase + 2u < shape.columns) { wVec.z = readWeight(row, colBase + 2u); }
			if (colBase + 3u < shape.columns) { wVec.w = readWeight(row, colBase + 3u); }
		}
		if (activation < shape.count) {
			let src = shape.source + activation * shape.columns + colBase;
			if (colBase < shape.columns) { aVec.x = state[src]; }
			if (colBase + 1u < shape.columns) { aVec.y = state[src + 1u]; }
			if (colBase + 2u < shape.columns) { aVec.z = state[src + 2u]; }
			if (colBase + 3u < shape.columns) { aVec.w = state[src + 3u]; }
		}
		let wh = vec4<f16>(clamp(wVec, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		tileWeights32[kBase * 32u + loaderRow] = wh.x;
		tileWeights32[(kBase + 1u) * 32u + loaderRow] = wh.y;
		tileWeights32[(kBase + 2u) * 32u + loaderRow] = wh.z;
		tileWeights32[(kBase + 3u) * 32u + loaderRow] = wh.w;
		tileInputs32[kBase * 32u + loaderRow] = aVec.x;
		tileInputs32[(kBase + 1u) * 32u + loaderRow] = aVec.y;
		tileInputs32[(kBase + 2u) * 32u + loaderRow] = aVec.z;
		tileInputs32[(kBase + 3u) * 32u + loaderRow] = aVec.w;
		workgroupBarrier();
		var p00 = 0.0;
		var p01 = 0.0;
		var p10 = 0.0;
		var p11 = 0.0;
		let rOff = rowGroup * 2u;
		let aOff = activationGroup * 2u;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let base = lane * 32u;
			let w0 = f32(tileWeights32[base + rOff]);
			let w1 = f32(tileWeights32[base + rOff + 1u]);
			let a0 = tileInputs32[base + aOff];
			let a1 = tileInputs32[base + aOff + 1u];
			p00 = p00 + w0 * a0;
			p01 = p01 + w0 * a1;
			p10 = p10 + w1 * a0;
			p11 = p11 + w1 * a1;
		}
		s00 = s00 + p00;
		s01 = s01 + p01;
		s10 = s10 + p10;
		s11 = s11 + p11;
		workgroupBarrier();
	}
	let r0 = rowBase + rowGroup * 2u;
	let r1 = r0 + 1u;
	let a0 = activationBase + activationGroup * 2u;
	let a1 = a0 + 1u;
	if (r0 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r0] = s00;
	}
	if (r0 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r0] = s01;
	}
	if (r1 < shape.rows && a0 < shape.count) {
		state[shape.destination + a0 * shape.stride + r1] = s10;
	}
	if (r1 < shape.rows && a1 < shape.count) {
		state[shape.destination + a1 * shape.stride + r1] = s11;
	}
}
`,
		},
	}),
	tile: createWGSLFragment({
		name: 'tile',
		source: /* wgsl */ `
var<workgroup> tileWeights: array<f32, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

fn tile(invocation: Invocation) {
	let local = invocation.local_invocation_index;
	let rowBase = invocation.workgroup_id.x * 64u;
	let activationBase = invocation.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		for (var part = 0u; part < 8u; part += 1u) {
			let column = chunk * 32u + 8u * quarter + part;
			let at = (8u * quarter + part) * 64u + loader;
			var weight = 0.0;
			if (row < shape.rows && column < shape.columns) {
				weight = readWeight(row, column);
			}
			tileWeights[at] = weight;
			var value = 0.0;
			if (activation < shape.count && column < shape.columns) {
				value = state[shape.source + activation * shape.columns + column];
			}
			tileInputs[at] = value;
		}
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(tileInputs[deep], tileInputs[deep + 1u], tileInputs[deep + 2u], tileInputs[deep + 3u]);
			partial[0] = partial[0] + tileWeights[wide] * inputs;
			partial[1] = partial[1] + tileWeights[wide + 1u] * inputs;
			partial[2] = partial[2] + tileWeights[wide + 2u] * inputs;
			partial[3] = partial[3] + tileWeights[wide + 3u] * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
		variant: {
			extension: 'f16',
			source: /* wgsl */ `
var<workgroup> tileWeights: array<f16, 2048>;
var<workgroup> tileInputs: array<f32, 2048>;

fn tile(invocation: Invocation) {
	let local = invocation.local_invocation_index;
	let rowBase = invocation.workgroup_id.x * 64u;
	let activationBase = invocation.workgroup_id.y * 64u;
	let loader = local / 4u;
	let quarter = local % 4u;
	let kBase = quarter * 8u;
	let rowGroup = local / 16u;
	let activationGroup = local % 16u;
	let chunks = (shape.columns + 31u) / 32u;
	var sums: array<vec4<f32>, 4>;
	for (var chunk = 0u; chunk < chunks; chunk += 1u) {
		let row = rowBase + loader;
		let activation = activationBase + loader;
		let col0 = chunk * 32u + kBase;
		let col1 = col0 + 4u;
		var w0 = vec4<f32>(0.0);
		var w1 = vec4<f32>(0.0);
		if (row < shape.rows) {
			if (col0 < shape.columns) { w0.x = readWeight(row, col0); }
			if (col0 + 1u < shape.columns) { w0.y = readWeight(row, col0 + 1u); }
			if (col0 + 2u < shape.columns) { w0.z = readWeight(row, col0 + 2u); }
			if (col0 + 3u < shape.columns) { w0.w = readWeight(row, col0 + 3u); }
			if (col1 < shape.columns) { w1.x = readWeight(row, col1); }
			if (col1 + 1u < shape.columns) { w1.y = readWeight(row, col1 + 1u); }
			if (col1 + 2u < shape.columns) { w1.z = readWeight(row, col1 + 2u); }
			if (col1 + 3u < shape.columns) { w1.w = readWeight(row, col1 + 3u); }
		}
		let wh0 = vec4<f16>(clamp(w0, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		let wh1 = vec4<f16>(clamp(w1, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
		tileWeights[kBase * 64u + loader] = wh0.x;
		tileWeights[(kBase + 1u) * 64u + loader] = wh0.y;
		tileWeights[(kBase + 2u) * 64u + loader] = wh0.z;
		tileWeights[(kBase + 3u) * 64u + loader] = wh0.w;
		tileWeights[(kBase + 4u) * 64u + loader] = wh1.x;
		tileWeights[(kBase + 5u) * 64u + loader] = wh1.y;
		tileWeights[(kBase + 6u) * 64u + loader] = wh1.z;
		tileWeights[(kBase + 7u) * 64u + loader] = wh1.w;
		var a0 = vec4<f32>(0.0);
		var a1 = vec4<f32>(0.0);
		if (activation < shape.count) {
			let src0 = shape.source + activation * shape.columns + col0;
			let src1 = src0 + 4u;
			if (col0 < shape.columns) { a0.x = state[src0]; }
			if (col0 + 1u < shape.columns) { a0.y = state[src0 + 1u]; }
			if (col0 + 2u < shape.columns) { a0.z = state[src0 + 2u]; }
			if (col0 + 3u < shape.columns) { a0.w = state[src0 + 3u]; }
			if (col1 < shape.columns) { a1.x = state[src1]; }
			if (col1 + 1u < shape.columns) { a1.y = state[src1 + 1u]; }
			if (col1 + 2u < shape.columns) { a1.z = state[src1 + 2u]; }
			if (col1 + 3u < shape.columns) { a1.w = state[src1 + 3u]; }
		}
		tileInputs[kBase * 64u + loader] = a0.x;
		tileInputs[(kBase + 1u) * 64u + loader] = a0.y;
		tileInputs[(kBase + 2u) * 64u + loader] = a0.z;
		tileInputs[(kBase + 3u) * 64u + loader] = a0.w;
		tileInputs[(kBase + 4u) * 64u + loader] = a1.x;
		tileInputs[(kBase + 5u) * 64u + loader] = a1.y;
		tileInputs[(kBase + 6u) * 64u + loader] = a1.z;
		tileInputs[(kBase + 7u) * 64u + loader] = a1.w;
		workgroupBarrier();
		var partial: array<vec4<f32>, 4>;
		for (var lane = 0u; lane < 32u; lane += 1u) {
			let wide = lane * 64u + rowGroup * 4u;
			let deep = lane * 64u + activationGroup * 4u;
			let inputs = vec4<f32>(
				tileInputs[deep],
				tileInputs[deep + 1u],
				tileInputs[deep + 2u],
				tileInputs[deep + 3u],
			);
			partial[0] = partial[0] + f32(tileWeights[wide]) * inputs;
			partial[1] = partial[1] + f32(tileWeights[wide + 1u]) * inputs;
			partial[2] = partial[2] + f32(tileWeights[wide + 2u]) * inputs;
			partial[3] = partial[3] + f32(tileWeights[wide + 3u]) * inputs;
		}
		for (var index = 0u; index < 4u; index += 1u) {
			sums[index] = sums[index] + partial[index];
		}
		workgroupBarrier();
	}
	for (var index = 0u; index < 4u; index += 1u) {
		let row = rowBase + rowGroup * 4u + index;
		for (var slot = 0u; slot < 4u; slot += 1u) {
			let activation = activationBase + activationGroup * 4u + slot;
			if (row < shape.rows && activation < shape.count) {
				state[shape.destination + activation * shape.stride + row] = sums[index][slot];
			}
		}
	}
}
`,
		},
	}),
	attention: createWGSLFragment({
		name: 'attention',
		source: /* wgsl */ `
var<workgroup> qShared: array<f32, 256>;
var<workgroup> sShared: array<f32, 64>;
`,
	}),
})

/**
 * Maps each vision program to its `@orkestrel/wgsl` declaration, which a `GraphicsEncoder`
 * prepares once on its session: fused mean and variance `layernorm`, per-channel `bias`, `tanh`
 * `gelu`, unmasked bidirectional online-softmax `attend`, the residual `add`, the rotary `rotate`,
 * and the `F32` multiply's `decode`, `tile32`, and `tile` entries.
 *
 * @remarks
 * Every program binds the state as its first slot and reads its uniform as `shape`, of the
 * `VISION_SHAPES` struct its pass program names. `layernorm` and `bias` read their gains and biases
 * from the weights' buffer as 32-bit words, `rotate` reads the angle table, and the multiply reads
 * the weights. `resolveVisionProgram` picks the program a planned pass runs. Each body keeps the
 * arithmetic of the hand-written source it replaces, in the same order, and reads its workgroup
 * index through `WGSL_PLACE` and its workgroup sums through `WGSL_SUM`.
 *
 * @example
 * ```ts
 * VISION_PROGRAMS.tile32.entry.size // [256, 1, 1]
 * ```
 */
export const VISION_PROGRAMS: Readonly<Record<VisionProgram, WGSLProgram>> = Object.freeze({
	layernorm: createWGSLProgram({
		name: 'layernorm',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = place(invocation);
	let live = row < shape.count;
	let src = shape.source + row * shape.width;
	let dst = shape.destination + row * shape.width;
	var total = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			total = total + state[src + lane];
		}
	}
	let mean = sum(invocation, total) / f32(shape.width);
	var squares = 0.0;
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			let centered = state[src + lane] - mean;
			squares = squares + centered * centered;
		}
	}
	let scale = inverseSqrt(sum(invocation, squares) / f32(shape.width) + bitcast<f32>(shape.epsilon));
	if (live) {
		for (var lane = local; lane < shape.width; lane += 64u) {
			state[dst + lane] =
				(state[src + lane] - mean) * scale * bitcast<f32>(gain[shape.gain + lane]) +
				bitcast<f32>(bias[shape.bias + lane]);
		}
	}
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			gain: { access: 'read', element: 'u32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.layernorm },
		uses: [WGSL_PLACE, WGSL_SUM],
	}),
	bias: createWGSLProgram({
		name: 'bias',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = place(invocation) * 64u + invocation.local_invocation_index;
	if (index >= shape.count * shape.width) {
		return;
	}
	state[shape.destination + index] =
		state[shape.destination + index] + bitcast<f32>(bias[shape.bias + (index % shape.width)]);
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			bias: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.bias },
		uses: [WGSL_PLACE],
	}),
	gelu: createWGSLProgram({
		name: 'gelu',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = place(invocation) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	let x = state[shape.offset + index];
	if (x <= -10.0) {
		state[shape.offset + index] = 0.0;
		return;
	}
	if (x >= 10.0) {
		return;
	}
	let inner = 0.7978845608028654 * x * (1.0 + 0.044715 * x * x);
	state[shape.offset + index] = 0.5 * x * (1.0 + tanh(inner));
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.gelu },
		uses: [WGSL_PLACE],
	}),
	attend: createWGSLProgram({
		name: 'attend',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let wg = place(invocation);
	let live = wg < shape.patches * shape.heads;
	let qPatch = wg / shape.heads;
	let headIdx = wg % shape.heads;
	if (live) {
		let qBase = shape.projected + qPatch * 3u * shape.dimension + headIdx * shape.head;
		for (var d = local; d < shape.head; d += 64u) {
			qShared[d] = state[qBase + d];
		}
	}
	workgroupBarrier();
	let invSqrtHead = inverseSqrt(f32(shape.head));
	var acc = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
	var runningMax = -3.4028234663852886e38;
	var runningSum = 0.0;
	for (var tile = 0u; tile < shape.patches; tile += 64u) {
		let kIdx = tile + local;
		var score = -3.4028234663852886e38;
		if (live && kIdx < shape.patches) {
			let kBase = shape.projected + kIdx * 3u * shape.dimension + shape.dimension + headIdx * shape.head;
			var dot = 0.0;
			for (var d = 0u; d < shape.head; d += 1u) {
				dot = dot + qShared[d] * state[kBase + d];
			}
			score = dot * invSqrtHead;
		}
		sShared[local] = score;
		workgroupBarrier();
		for (var span = 32u; span > 0u; span >>= 1u) {
			if (local < span) {
				sShared[local] = max(sShared[local], sShared[local + span]);
			}
			workgroupBarrier();
		}
		let tileMax = sShared[0];
		workgroupBarrier();
		let newMax = max(runningMax, tileMax);
		let rescale = select(0.0, exp(runningMax - newMax), tile > 0u);
		let w = select(0.0, exp(score - newMax), live && kIdx < shape.patches);
		sShared[local] = w;
		let tileSum = sum(invocation, w);
		let tileEnd = min(shape.patches - tile, 64u);
		for (var iter = 0u; iter < 4u; iter += 1u) {
			let d = local + iter * 64u;
			var a = acc[iter] * rescale;
			if (live && d < shape.head) {
				for (var j = 0u; j < tileEnd; j += 1u) {
					let vBase = shape.projected + (tile + j) * 3u * shape.dimension + 2u * shape.dimension + headIdx * shape.head;
					a = a + sShared[j] * state[vBase + d];
				}
			}
			acc[iter] = a;
		}
		runningMax = newMax;
		runningSum = runningSum * rescale + tileSum;
		workgroupBarrier();
	}
	if (live) {
		let outBase = shape.attended + qPatch * shape.dimension + headIdx * shape.head;
		for (var iter = 0u; iter < 4u; iter += 1u) {
			let d = local + iter * 64u;
			if (d < shape.head) {
				state[outBase + d] = acc[iter] / runningSum;
			}
		}
	}
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.attend },
		uses: [WGSL_PLACE, WGSL_SUM, VISION_FRAGMENTS.attention],
	}),
	add: createWGSLProgram({
		name: 'add',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = place(invocation) * 64u + invocation.local_invocation_index;
	if (index >= shape.length) {
		return;
	}
	state[shape.base + index] = state[shape.base + index] + state[shape.source + index];
`,
		},
		slots: { state: { access: 'read_write', element: 'f32' } },
		uniform: { name: 'shape', struct: VISION_SHAPES.add },
		uses: [WGSL_PLACE],
	}),
	rotate: createWGSLProgram({
		name: 'rotate',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: /* wgsl */ `
	let index = place(invocation) * 64u + invocation.local_invocation_index;
	let each = shape.heads * shape.pairs;
	let token = index / each;
	if (token >= shape.count) {
		return;
	}
	let rest = index % each;
	let head = rest / shape.pairs;
	let pair = rest % shape.pairs;
	let interleaved = shape.interleaved == 1u;
	let start = shape.base + token * shape.stride + head * shape.pitch + select(pair, 2u * pair, interleaved);
	let partner = select(start + shape.pairs, start + 1u, interleaved);
	let at = shape.angles + 2u * ((shape.past + token) * shape.pairs + pair);
	let cosine = table[at];
	let sine = table[at + 1u];
	let first = state[start];
	let second = state[partner];
	state[start] = first * cosine - second * sine;
	state[partner] = second * cosine + first * sine;
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'f32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.rotate },
		uses: [WGSL_PLACE],
	}),
	decode: createWGSLProgram({
		name: 'decode',
		entry: {
			name: 'main',
			size: [256, 1, 1],
			source: /* wgsl */ `
	let local = invocation.local_invocation_index;
	let row = place(invocation) * 8u + local / 32u;
	let lane = local % 32u;
	let live = row < shape.rows;
	for (var activation = 0u; activation < shape.count; activation += 1u) {
		var sum = 0.0;
		if (live) {
			let start = shape.source + activation * shape.columns;
			for (var column = lane; column < shape.columns; column += 32u) {
				sum = sum + readWeight(row, column) * state[start + column];
			}
		}
		writeRow(invocation, live, sum, shape.destination + activation * shape.stride + row);
	}
`,
		},
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [WGSL_PLACE, VISION_FRAGMENTS.weight, VISION_FRAGMENTS.row],
	}),
	tile32: createWGSLProgram({
		name: 'tile32',
		entry: { name: 'main', size: [256, 1, 1], source: '\ttile32(invocation);' },
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weight, VISION_FRAGMENTS.tile32],
	}),
	tile: createWGSLProgram({
		name: 'tile',
		entry: { name: 'main', size: [256, 1, 1], source: '\ttile(invocation);' },
		slots: {
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
		},
		uniform: { name: 'shape', struct: VISION_SHAPES.multiply },
		uses: [VISION_FRAGMENTS.weight, VISION_FRAGMENTS.tile],
	}),
})

/**
 * Holds the WebGPU buffer usage flags and the read map mode a graphics forward's buffers take.
 *
 * @remarks
 * Each member mirrors the value the WebGPU specification fixes: `read` mirrors
 * `GPUBufferUsage.MAP_READ`, `source` `COPY_SRC`, `destination` `COPY_DST`, `uniform` `UNIFORM`,
 * `storage` `STORAGE`, and `map` `GPUMapMode.READ`.
 *
 * @example
 * ```ts
 * device.createBuffer({ size: 4096, usage: PASS_USAGE.storage | PASS_USAGE.destination })
 * ```
 */
export const PASS_USAGE = Object.freeze({
	read: 0x0001,
	source: 0x0004,
	destination: 0x0008,
	uniform: 0x0040,
	storage: 0x0080,
	map: 0x0001,
})

/**
 * Holds the most rows one pass of a graphics forward's `predict` runs, and the most row-blocks one
 * of its submissions holds, when its options name no `chunk`: 320.
 *
 * @remarks
 * A pass from row 0 runs up to 320 rows and submits one block at a time, later passes run fewer as
 * `FORWARD_TAPER` shortens them, and a one-row step submits up to 320 blocks at once. The value is
 * fitted on Qwen3.5-0.8B's `Q8_0` file and a GeForce GTX 1660 SUPER (2026-11-30): a pass long enough
 * that the wait between passes costs under 5% of a prompt, and short enough that a pass on that card
 * stays under 1 s.
 *
 * @example
 * ```ts
 * FORWARD_CHUNK // 320
 * ```
 */
export const FORWARD_CHUNK: number = 320

/**
 * Holds the row at which a pass of a graphics forward's `predict` runs half of its `chunk` rows,
 * when its options name no `taper`: 1280.
 *
 * @remarks
 * A pass from row `start` runs `max(1, round(chunk × taper / (taper + start)))` rows, as
 * `computeRowPasses` splits them, so each pass does about the same work as the rows before it grow.
 * The value is fitted on the same file and card as `FORWARD_CHUNK` (2026-11-30): the ratio of a
 * row's fixed cost to its cost per cached row.
 *
 * @example
 * ```ts
 * FORWARD_TAPER // 1280
 * ```
 */
export const FORWARD_TAPER: number = 1280

/**
 * Holds buffer sizing and uniform slab limits used by `GraphicsBackward`.
 *
 * @example
 * ```ts
 * BACKWARD_LIMITS.scalarBytes // 12
 * ```
 */
export const BACKWARD_LIMITS = Object.freeze({
	uniformStride: 256,
	uniformWords: 64,
	uniformCapacity: 16_384,
	bindGroupCapacity: 32_768,
	headLimit: 512,
	scalarWords: 260,
	scalarBytes: 12,
	bufferLimit: 2 * 1024 * 1024 * 1024,
})
