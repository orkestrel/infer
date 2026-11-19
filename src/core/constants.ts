/**
 * Lists the conditions a learn failure carries.
 *
 * @remarks
 * `ARGUMENT` names a call the contract refuses, such as a state above the admitted limit or a
 * depth past the last layer. `FORMAT` names model-file bytes the reader cannot read: a wrong magic,
 * an unsupported version, encoding, or tensor format, a truncated header, or a missing
 * architecture or tokenizer key. `RECORD` names an `orkestrel.*` head record that fails its
 * contract. `BINDING` names a head that does not fit its backbone: another base digest, a depth past
 * the last layer, or another feature width. `SOURCE` names a byte source that cannot answer a read.
 * `HOST` names a host capability the operation needs and the host lacks, such as
 * `crossOriginIsolated`, `SharedArrayBuffer`, or `crypto.subtle`. `THREAD` names a worker that
 * failed to start, raised, or missed its deadline. `ABORT` names work the caller's signal
 * cancelled. `DESTROYED` names a call on a destroyed entity.
 *
 * @example
 * ```ts
 * LEARN_ERROR_CODES.includes('FORMAT') // true
 * ```
 */
export const LEARN_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'FORMAT',
	'RECORD',
	'BINDING',
	'SOURCE',
	'HOST',
	'THREAD',
	'ABORT',
	'DESTROYED',
] as const)

/**
 * Keys the global brand a learn error carries, so another installed copy recognizes it.
 *
 * @remarks
 * The key follows the package-and-class form, `Symbol.for('<package>.<ClassName>')`. The brand is
 * a recognition marker and never proof that the class's constructor ran.
 *
 * @example
 * ```ts
 * LEARN_ERROR_BRAND === Symbol.for('@orkestrel/learn.LearnError') // true
 * ```
 */
export const LEARN_ERROR_BRAND: unique symbol = Symbol.for('@orkestrel/learn.LearnError')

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
 * Maps each tensor format the runtime reads to the identifier a GGUF file stores.
 *
 * @remarks
 * Mirrors the `ggml_type` enumeration of the GGUF specification. The reader refuses every other
 * format with the `FORMAT` code.
 *
 * @example
 * ```ts
 * GGUF_FORMATS.BF16 // 30
 * ```
 */
export const GGUF_FORMATS = Object.freeze({
	F32: 0,
	F16: 1,
	BF16: 30,
} as const)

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
	end: 0x0b,
	br: 0x0c,
	brIf: 0x0d,
	return: 0x0f,
	call: 0x10,
	select: 0x1b,
	localGet: 0x20,
	localSet: 0x21,
	f32Store: 0x38,
	i32Const: 0x41,
	i64Const: 0x42,
	f32Const: 0x43,
	f64Const: 0x44,
	i32LtS: 0x48,
	i32GtS: 0x4a,
	i32GeS: 0x4e,
	f64Ne: 0x62,
	f64Lt: 0x63,
	f64Gt: 0x64,
	i32Add: 0x6a,
	i32Sub: 0x6b,
	i32Mul: 0x6c,
	i32DivU: 0x6e,
	i32Shl: 0x74,
	i64Shl: 0x86,
	f32Add: 0x92,
	f32Mul: 0x94,
	f32Max: 0x97,
	f64Floor: 0x9c,
	f64Sqrt: 0x9f,
	f64Add: 0xa0,
	f64Sub: 0xa1,
	f64Mul: 0xa2,
	f64Div: 0xa3,
	i32TruncF64S: 0xaa,
	i64ExtendI32S: 0xac,
	f32DemoteF64: 0xb6,
	f64ConvertI32U: 0xb8,
	f64PromoteF32: 0xbb,
	f64ReinterpretI64: 0xbf,
	simd: 0xfd,
} as const)

/**
 * Maps each SIMD instruction the kernel module emits to the opcode that follows the `simd` prefix.
 *
 * @remarks
 * Mirrors the fixed-width SIMD and relaxed SIMD proposals of the WebAssembly specification:
 * `load` and `store` mirror `v128.load` and `v128.store`, `const` mirrors `v128.const`, and the
 * rest mirror the `f32x4` instructions of the same name, with `madd` mirroring
 * `f32x4.relaxed_madd`. The binary format writes each opcode as an unsigned LEB128 integer.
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
	splat: 0x13,
	extract: 0x1f,
	add: 0xe4,
	mul: 0xe6,
	div: 0xe7,
	madd: 0x105,
} as const)

/**
 * Maps each parameter and local of the kernel's `multiply` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the weight, input, and output byte addresses,
 * then `rows`, `columns`, `count`, `reach`, and the share's `start` and `end` rows. Fourteen `i32`
 * locals follow, from `row` to the last group pointer, then eleven `v128` locals: eight
 * accumulators, two weight lanes, and one input value. `band`, `group`, `sum`, and `lane` index the
 * first of their run; a band's or a group's local adds its position to that first index, and an
 * accumulator adds its band times `KERNEL_GROUP` plus its group.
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
	reach: 6,
	start: 7,
	end: 8,
	row: 9,
	token: 10,
	column: 11,
	stride: 12,
	span: 13,
	limit: 14,
	tile: 15,
	stop: 16,
	band: 17,
	group: 19,
	sum: 23,
	lane: 31,
	value: 33,
} as const)

/**
 * Maps each parameter and local of the kernel's `attend` function to its local index.
 *
 * @remarks
 * The parameters come first, in the export's order: the query, key, value, and output byte
 * addresses, then `past`, `heads`, `ratio`, `head`, `projection`, `span`, `dimension`, and the
 * share's `start` and `end` items. Fourteen `i32` locals follow, from `item` to `address`, then
 * three `f32` locals, two `f64` locals, and two `v128` locals.
 *
 * @example
 * ```ts
 * ATTEND_LOCALS.start // 11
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
	start: 11,
	end: 12,
	item: 13,
	token: 14,
	index: 15,
	group: 16,
	query: 17,
	last: 18,
	position: 19,
	lane: 20,
	width: 21,
	key: 22,
	value: 23,
	target: 24,
	stride: 25,
	address: 26,
	score: 27,
	peak: 28,
	scale: 29,
	mass: 30,
	weight: 31,
	sum: 32,
	splat: 33,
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
 * then resets `done` and `fault`, raises `generation`, and notifies it. Each worker counts itself
 * into `ready` before it reports ready and out after it stops, adds itself to `done` when its share
 * ends, and records its index plus one in `fault` when its share throws. `arguments` holds 12
 * slots, and a control buffer holds `bounds + size + 1` slots in all.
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
	fault: 4,
	ready: 5,
	arguments: 6,
	bounds: 18,
} as const)

/**
 * Maps each command of the thread protocol to the opcode the calling thread writes.
 *
 * @remarks
 * `multiply` runs the kernel's `multiply` export over the worker's share, `attend` runs its `attend`
 * export, and `stop` ends the worker's command loop.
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
} as const)

/**
 * Holds the longest time, in milliseconds, a thread may take to report ready or to finish its share.
 *
 * @example
 * ```ts
 * THREAD_TIMEOUT // 60000
 * ```
 */
export const THREAD_TIMEOUT = 60_000

/**
 * Holds the JavaScript source of the command loop every worker thread runs.
 *
 * @remarks
 * A worker starts from text, because the package ships one bundle per face, and a worker file beside
 * the bundle would differ between the `.ts` source tree and the built `.js` output. Each host face
 * appends one bootstrap line that hands the first message to `serveThread`. The program imports
 * nothing: it instantiates the kernel module over the shared memory, counts itself into the
 * control's `ready` slot, reports ready, and serves commands until `stop`, calling the `multiply` or
 * `attend` export over the share bounds its slots name. It reads the generation before it reports
 * ready, so a command sent the moment every worker is ready is never missed.
 *
 * @example
 * ```ts
 * THREAD_PROGRAM.startsWith('function serveThread(setup, post) {') // true
 * ```
 */
export const THREAD_PROGRAM = `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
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
		Atomics.wait(control, ${CONTROL_SLOTS.generation}, seen)
		seen = Atomics.load(control, ${CONTROL_SLOTS.generation})
		const opcode = Atomics.load(control, ${CONTROL_SLOTS.opcode})
		if (opcode === ${THREAD_OPCODES.stop}) break
		const start = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index)
		const end = Atomics.load(control, ${CONTROL_SLOTS.bounds} + setup.index + 1)
		if (end > start) {
			try {
				const values = []
				const arity = Atomics.load(control, ${CONTROL_SLOTS.arity})
				for (let slot = 0; slot < arity; slot += 1) values.push(Atomics.load(control, ${CONTROL_SLOTS.arguments} + slot))
				kernel[opcode === ${THREAD_OPCODES.multiply} ? 'multiply' : 'attend'](...values, start, end)
			} catch {
				Atomics.compareExchange(control, ${CONTROL_SLOTS.fault}, 0, setup.index + 1)
			}
		}
		if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === setup.size) Atomics.notify(control, ${CONTROL_SLOTS.done})
	}
	Atomics.sub(control, ${CONTROL_SLOTS.ready}, 1)
	post({ stopped: true })
}
`
