import { captureError, requireValue } from '@orkestrel/test'
import { renderWGSLProgram, WGSL_RESERVED_WORDS } from '@orkestrel/wgsl'
import type { WGSLProgram, WGSLStruct } from '@orkestrel/wgsl'
import {
	BACKWARD_PROGRAMS,
	BACKWARD_SHAPES,
	CONTROL_SLOTS,
	buildPassBuffers,
	buildPassValues,
	DELTA_FORMATS,
	DIFFUSER_ADAPTER_TARGETS,
	DIFFUSER_ALIGNMENT,
	DIFFUSER_BAND_ROWS,
	DIFFUSER_BUFFERS,
	DIFFUSER_FRAGMENTS,
	DIFFUSER_HEAD_LIMIT,
	DIFFUSER_NOISE_KEY,
	DIFFUSER_NOISE_STREAM,
	DIFFUSER_PROGRAMS,
	DIFFUSER_SHADERS,
	DIFFUSER_SHAPES,
	DIFFUSER_STEP_STREAM,
	DIFFUSER_STRENGTH,
	DIFFUSER_STRIP_LIMIT,
	DRAFT_COUNT,
	DRAFT_SPARSE_LIMIT,
	DRAFTER_COUNT,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	GGUF_FORMATS,
	HOST_MODES,
	HOST_REFUSALS,
	HOST_SIDES,
	HOST_SIMDS,
	isInferError,
	KERNEL_PROGRAM,
	PASS_FAST_MASKS,
	PASS_PROGRAMS,
	PASS_SHAPES,
	PASS_SKINNY_RANK,
	PASS_SKINNY_SPAN,
	PASS_WORKGROUP,
	PEER_MAGIC,
	PEER_SLOTS,
	PEER_VERSION,
	resolvePassProgram,
	RING_FIELDS,
	RING_LIMIT,
	RING_SLOTS,
	RING_STRIDE,
	ROUND_ROWS,
	SAFETENSORS_BYTES,
	SHA256_ROUNDS,
	SHA256_WORDS,
	THREAD_OPCODES,
	THREAD_SPIN_MS,
	VERDICT_STATUSES,
} from '@src/core'
import type {
	BackwardPassProgram,
	DiffuserProgram,
	GGUFFormat,
	PassBinding,
	PassDispatch,
	PassFamily,
	PassProgram,
	WeightFormat,
} from '@src/core'
import { describe, expect, it } from 'vitest'

const GROUPS: readonly [number, number, number] = [1, 1, 1]

const FORMATS: readonly WeightFormat[] = ['F32', 'BF16', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K']

const QUANTIZED: ReadonlyArray<Exclude<WeightFormat, 'F32'>> = [
	'BF16',
	'Q8_0',
	'Q5_0',
	'Q4_K',
	'Q6_K',
]

const FAMILIES: readonly PassFamily[] = [
	'multiply',
	'multiplyBitset',
	'transpose',
	'embed',
	'expert',
	'expertGate',
]

const FAMILY_NAMES: readonly string[] = FAMILIES

const COUNTS: readonly number[] = [0, 3, 4, 31, 32, 100]

const WORDS: readonly number[] = Array.from({ length: 28 }, () => 0)

const EXTENSIONS = [
	{
		label: 'neither extension',
		extensions: { f16: false, subgroups: false },
	},
	{ label: 'f16 alone', extensions: { f16: true, subgroups: false } },
	{ label: 'subgroups alone', extensions: { f16: false, subgroups: true } },
	{ label: 'both extensions', extensions: { f16: true, subgroups: true } },
]

const SELECTORS: ReadonlyArray<{
	readonly program: PassProgram
	readonly word: number
	readonly modes: readonly number[]
}> = [
	{ program: 'multiply', word: 7, modes: COUNTS },
	{ program: 'transpose', word: 8, modes: COUNTS },
	{ program: 'expert', word: 15, modes: [0, 1, 2, 3] },
	{ program: 'expertGate', word: 18, modes: [0, 1, 2] },
	{ program: 'rotate', word: 9, modes: [0, 1, 2] },
	{ program: 'lora', word: 0, modes: [0, 1] },
	{ program: 'select', word: 0, modes: [0, 1, 2, 3, 4, 5] },
	{ program: 'adamw', word: 0, modes: [0, 1, 2, 3, 4, 5, 6, 7] },
	{ program: 'route', word: 12, modes: [0, 1, 2] },
	{ program: 'attend', word: 14, modes: [0, 1, 2] },
	{ program: 'multiplyLora', word: 27, modes: [0, 1, 2, 3] },
]

const BATCHED: ReadonlyArray<{
	readonly program: PassProgram
	readonly bindings: number
	readonly words: readonly number[]
	readonly entry: string
}> = [
	{ program: 'copy', bindings: 3, words: [6], entry: 'slots' },
	{ program: 'attend', bindings: 3, words: [15], entry: 'slots' },
	{ program: 'attend', bindings: 3, words: [14, 15], entry: 'slotsFast' },
	{ program: 'convolve', bindings: 4, words: [7], entry: 'slots' },
	{ program: 'recur', bindings: 3, words: [11], entry: 'slots' },
]

const DISPATCHES: readonly PassDispatch[] = FORMATS.flatMap((format) => [
	...PASS_PROGRAMS.map((program): PassDispatch => ({
		program,
		format,
		bindings: [],
		groups: GROUPS,
		parameters: WORDS,
	})),
	...SELECTORS.flatMap(({ program, word, modes }) =>
		modes.map((mode): PassDispatch => ({
			program,
			format,
			bindings: [],
			groups: GROUPS,
			parameters: WORDS.map((value, at) => (at === word ? mode : value)),
		})),
	),
])

const FREE: readonly WGSLProgram[] = Object.values<Readonly<Record<string, WGSLProgram>>>(
	FORWARD_PROGRAMS,
).flatMap((entries) => Object.values(entries))

const FAMILY_PROGRAMS: readonly WGSLProgram[] = Object.values<
	Readonly<Record<string, Readonly<Record<string, WGSLProgram>>>>
>(FORWARD_FAMILIES).flatMap((formats) =>
	Object.values(formats).flatMap((entries) => Object.values(entries)),
)

const PROGRAMS: readonly WGSLProgram[] = [...FREE, ...FAMILY_PROGRAMS]

const SHAPES: Readonly<Record<string, WGSLStruct>> = PASS_SHAPES

const NEITHER = { extensions: { f16: false, subgroups: false } }

const NATIVE_TILES: readonly WGSLProgram[] = [
	FORWARD_FAMILIES.expert.Q4_K.tile32,
	FORWARD_FAMILIES.expert.Q6_K.tile32,
	FORWARD_FAMILIES.expertGate.Q4_K.tile32,
]

const EXPERT_TWINS: readonly WeightFormat[] = ['F32', 'BF16', 'Q8_0', 'Q5_0']

const GATE_TWINS: readonly WeightFormat[] = ['F32', 'BF16', 'Q8_0', 'Q5_0', 'Q6_K']

const TWINS: ReadonlyArray<readonly [tile: WGSLProgram, fast: WGSLProgram, name: string]> = [
	...EXPERT_TWINS.map((format): readonly [WGSLProgram, WGSLProgram, string] => [
		FORWARD_FAMILIES.expert[format].tile32,
		FORWARD_FAMILIES.expert[format].fast,
		`expert.${format}.tile32`,
	]),
	...GATE_TWINS.map((format): readonly [WGSLProgram, WGSLProgram, string] => [
		FORWARD_FAMILIES.expertGate[format].tile32,
		FORWARD_FAMILIES.expertGate[format].fast,
		`expertGate.${format}.tile32`,
	]),
]

const BUFFERS: readonly GPUBuffer[] = [
	Object.create(null),
	Object.create(null),
	Object.create(null),
]

describe('FORWARD_PROGRAMS', () => {
	it('counts 77 format-free programs and 114 family programs, 191 forward programs in all', () => {
		expect(FREE).toHaveLength(77)
		expect(FAMILY_PROGRAMS).toHaveLength(114)
		expect(PROGRAMS).toHaveLength(191)
		expect(new Set(PROGRAMS.map((program) => program.name)).size).toBe(191)
	})

	it('covers each pass program the families leave out, one program per entry', () => {
		expect(
			Object.entries<Readonly<Record<string, WGSLProgram>>>(FORWARD_PROGRAMS).map(
				([program, entries]) => [program, Object.keys(entries)],
			),
		).toStrictEqual([
			['normalize', ['main']],
			['sigmoid', ['main']],
			['rotate', ['main', 'inverse', 'shift']],
			['copy', ['main', 'slot', 'slots', 'slotsF16', 'slotsQ8_0']],
			[
				'attend',
				[
					'main',
					'slot',
					'fast',
					'slotFast',
					'slots',
					'slotsFast',
					'slotsF16Fast',
					'slotsQ8_0Fast',
					'decode',
					'slotDecode',
					'slotsDecode',
					'slotsF16Decode',
					'slotsQ8_0Decode',
				],
			],
			['scale', ['main']],
			['add', ['main']],
			['gate', ['main']],
			['convolve', ['main', 'slot', 'slots']],
			['unit', ['main']],
			['decay', ['main']],
			['recur', ['main', 'slot', 'slots']],
			['pool', ['main']],
			['lora', ['project', 'projectFast', 'accumulate']],
			['select', ['argmax1', 'argmax2', 'topk1', 'topk2', 'mask', 'bitset']],
			['outer', ['main', 'tile', 'tile128', 'reduce']],
			[
				'adamw',
				[
					'norm',
					'reduce',
					'update',
					'count',
					'tally',
					'cautious',
					'updateCompensated',
					'cautiousCompensated',
				],
			],
			['route', ['main', 'tally', 'combined']],
			['mixture', ['main']],
			['factor', ['main']],
			['addNorm', ['main', 'fast']],
			['ropeCache', ['main', 'slot']],
			['deltaPrep', ['main']],
			['deltaGateNorm', ['main']],
			['routeFused', ['main']],
			['expertBucket', ['main']],
			[
				'multiplyLora',
				[
					'fast1',
					'fast',
					'gateFast1',
					'gateFast',
					'q4kFast1',
					'q4kFast',
					'q4kGateFast1',
					'q4kGateFast',
				],
			],
		])
	})

	it('names each program after its pass program and entry, reads its uniform as shape over its pass struct, and sizes it 64 invocations but outer, routeFused, expertBucket, multiplyLora, lora.projectFast, and attend decode variants at 256', () => {
		const readings = Object.entries<Readonly<Record<string, WGSLProgram>>>(
			FORWARD_PROGRAMS,
		).flatMap(([program, entries]) =>
			Object.entries(entries).map(([entry, built]) => [
				built.name === `${program}.${entry}`,
				built.entry.name,
				built.entry.size,
				built.uniform.name,
				built.uniform.struct === SHAPES[program],
			]),
		)
		expect(readings).toHaveLength(77)
		expect(
			readings.map(([, entry, size, uniform, struct]) => [entry, size, uniform, struct]),
		).toStrictEqual(
			Object.entries<Readonly<Record<string, WGSLProgram>>>(FORWARD_PROGRAMS).flatMap(
				([program, entries]) =>
					Object.keys(entries).map((entry) => [
						'main',
						['outer', 'routeFused', 'expertBucket', 'multiplyLora'].includes(program) ||
						(program === 'lora' && entry === 'projectFast') ||
						(program === 'attend' &&
							[
								'decode',
								'slotDecode',
								'slotsDecode',
								'slotsF16Decode',
								'slotsQ8_0Fast',
								'slotsQ8_0Decode',
							].includes(entry))
							? [256, 1, 1]
							: [64, 1, 1],
						'shape',
						true,
					]),
			),
		)
		expect(readings.every(([named]) => named === true)).toBe(true)
	})

	it('binds the state as words for copy, select, and route, and read-only beside outGrad for outer', () => {
		const words = { state: { access: 'read_write', element: 'u32' } }
		expect(FORWARD_PROGRAMS.copy.main.slots).toStrictEqual(words)
		expect(Object.values(FORWARD_PROGRAMS.select).map((program) => program.slots)).toStrictEqual([
			words,
			words,
			words,
			words,
			{ entries: { access: 'read', element: 'u32' }, ...words },
			{ ...words, bitset: { access: 'read', element: 'u32' } },
		])
		expect(Object.values(FORWARD_PROGRAMS.route).map((program) => program.slots)).toStrictEqual([
			words,
			words,
			words,
		])
		expect(FORWARD_PROGRAMS.outer.main.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			outGrad: { access: 'read_write', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.outer.tile.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			outGrad: { access: 'read_write', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.outer.tile128.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			outGrad: { access: 'read_write', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.outer.reduce.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			outGrad: { access: 'read_write', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.lora.project.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			adapter: { access: 'read_write', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.copy.slot.slots).toStrictEqual({
			state: { access: 'read', element: 'u32' },
			cache: { access: 'read_write', element: 'u32' },
		})
		expect(FORWARD_PROGRAMS.attend.slot.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read', element: 'f32' },
		})
		expect(FORWARD_PROGRAMS.convolve.slot.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
			cache: { access: 'read_write', element: 'f32' },
		})
		expect(Object.keys(FORWARD_PROGRAMS.convolve.slot.slots)).toStrictEqual([
			'state',
			'weights',
			'cache',
		])
		expect(FORWARD_PROGRAMS.recur.slot.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read_write', element: 'f32' },
		})
	})

	it('binds each slots program with its slot counterpart bindings plus a trailing u32 table slot', () => {
		const pairs: ReadonlyArray<readonly [WGSLProgram, WGSLProgram]> = [
			[FORWARD_PROGRAMS.copy.slots, FORWARD_PROGRAMS.copy.slot],
			[FORWARD_PROGRAMS.attend.slots, FORWARD_PROGRAMS.attend.slot],
			[FORWARD_PROGRAMS.attend.slotsFast, FORWARD_PROGRAMS.attend.slotFast],
			[FORWARD_PROGRAMS.convolve.slots, FORWARD_PROGRAMS.convolve.slot],
			[FORWARD_PROGRAMS.recur.slots, FORWARD_PROGRAMS.recur.slot],
		]
		expect(pairs.map(([batched]) => Object.keys(batched.slots))).toStrictEqual(
			pairs.map(([, single]) => [...Object.keys(single.slots), 'table']),
		)
		expect(
			pairs.map(([batched]) => [batched.uniform, batched.entry.size, batched.fragments]),
		).toStrictEqual(
			pairs.map(([, single]) => [single.uniform, single.entry.size, single.fragments]),
		)
		const allTwelve: readonly WGSLProgram[] = [
			FORWARD_PROGRAMS.copy.slots,
			FORWARD_PROGRAMS.copy.slotsF16,
			FORWARD_PROGRAMS.copy.slotsQ8_0,
			FORWARD_PROGRAMS.attend.slots,
			FORWARD_PROGRAMS.attend.slotsFast,
			FORWARD_PROGRAMS.attend.slotsF16Fast,
			FORWARD_PROGRAMS.attend.slotsQ8_0Fast,
			FORWARD_PROGRAMS.attend.slotsDecode,
			FORWARD_PROGRAMS.attend.slotsF16Decode,
			FORWARD_PROGRAMS.attend.slotsQ8_0Decode,
			FORWARD_PROGRAMS.convolve.slots,
			FORWARD_PROGRAMS.recur.slots,
		]
		for (const program of allTwelve) {
			const keys = Object.keys(program.slots)
			expect(keys[keys.length - 1]).toBe('table')
			expect(program.slots.table).toStrictEqual({
				access: 'read',
				element: 'u32',
			})
		}
		expect(FORWARD_PROGRAMS.copy.slots.slots).toStrictEqual({
			state: { access: 'read', element: 'u32' },
			cache: { access: 'read_write', element: 'u32' },
			table: { access: 'read', element: 'u32' },
		})
		expect(FORWARD_PROGRAMS.attend.slots.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read', element: 'f32' },
			table: { access: 'read', element: 'u32' },
		})
		expect(FORWARD_PROGRAMS.attend.slotsFast.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read', element: 'f32' },
			table: { access: 'read', element: 'u32' },
		})
		expect(FORWARD_PROGRAMS.convolve.slots.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			weights: { access: 'read', element: 'u32' },
			cache: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'u32' },
		})
		expect(FORWARD_PROGRAMS.recur.slots.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'u32' },
		})
	})

	it('reads the descriptor table header from table[0u..2u] with sentinel handling in all twelve slots programs', () => {
		const neither = { extensions: { f16: false, subgroups: false } }
		const allTwelve = [
			FORWARD_PROGRAMS.copy.slots,
			FORWARD_PROGRAMS.copy.slotsF16,
			FORWARD_PROGRAMS.copy.slotsQ8_0,
			FORWARD_PROGRAMS.attend.slots,
			FORWARD_PROGRAMS.attend.slotsFast,
			FORWARD_PROGRAMS.attend.slotsF16Fast,
			FORWARD_PROGRAMS.attend.slotsQ8_0Fast,
			FORWARD_PROGRAMS.attend.slotsDecode,
			FORWARD_PROGRAMS.attend.slotsF16Decode,
			FORWARD_PROGRAMS.attend.slotsQ8_0Decode,
			FORWARD_PROGRAMS.convolve.slots,
			FORWARD_PROGRAMS.recur.slots,
		].map((program) => renderWGSLProgram(program, neither))
		for (const source of allTwelve) {
			expect(source).not.toContain('arrayLength(&cache) - 4u')
			expect(source).not.toContain('bitcast<u32>(cache[')
			expect(source).toContain('table[0u]')
			expect(source).toContain('0xffffffffu')
		}
	})

	it('bounds every attend slots barrier loop by the uniform past word and each row by its table position', () => {
		const neither = { extensions: { f16: false, subgroups: false } }
		const sources = [FORWARD_PROGRAMS.attend.slots, FORWARD_PROGRAMS.attend.slotsFast].map(
			(program) => renderWGSLProgram(program, neither),
		)
		expect(
			sources.map((source) => [
				source.includes('let bound = select(0u, shape.past, inRange);'),
				source.includes('for (var start = 0u; start < bound; start += 64u)'),
				source.includes('start < rowPositions'),
				source.includes('for (var start = 0u; start < rowPositions'),
			]),
		).toStrictEqual([
			[true, true, true, false],
			[true, true, true, false],
		])
	})

	it('guards recur slots barriers by the uniform span count alone and the cold read by no barrier', () => {
		const source = renderWGSLProgram(FORWARD_PROGRAMS.recur.slots, {
			extensions: { f16: false, subgroups: false },
		})
		const guard = source.indexOf('if (span >= shape.count) {')
		const start = source.indexOf('if (cold == 1u)')
		const cold = source.slice(start, source.indexOf('workgroupBarrier();', start))
		expect(guard).toBeGreaterThanOrEqual(0)
		expect(source.indexOf('workgroupBarrier();')).toBeGreaterThan(guard)
		expect(start).toBeGreaterThan(source.indexOf('workgroupBarrier();'))
		expect(source).not.toContain('shape.cold')
		expect(cold.split('{')).toHaveLength(cold.split('}').length)
	})

	it('stages the batched Q8_0 activation tile as 256 four-wide vectors in the fast programs alone', () => {
		const sg = { extensions: { f16: false, subgroups: true } }
		const sources = [
			FORWARD_FAMILIES.multiply.Q8_0.fast,
			FORWARD_FAMILIES.multiply.Q8_0.gateFast,
			FORWARD_FAMILIES.multiply.Q8_0.decode,
			FORWARD_FAMILIES.multiply.Q8_0.gate,
		].map((program) => renderWGSLProgram(program, sg))
		expect(
			sources.map((source) => [
				source.includes('var<workgroup> actTile: array<vec4<f32>, 256>;'),
				source.includes('var<workgroup> actTile: array<f32'),
				source.includes('return actTile[act * 32u + lane];'),
			]),
		).toStrictEqual([
			[true, false, true],
			[true, false, true],
			[false, false, false],
			[false, false, false],
		])
	})

	it('links the attention program to the peak reduction alone', () => {
		const source = renderWGSLProgram(FORWARD_PROGRAMS.attend.main, {
			extensions: { f16: false, subgroups: false },
		})
		expect(source).toContain('peakRowShared')
		expect(source).not.toContain('sumShared')
		expect(source).not.toContain('sumRowShared')
		expect(source).not.toContain('partials[')
	})

	it.for(EXTENSIONS)(
		'renders all 144 forward programs under $label with no leftover legacy syntax and no duplicate workgroup variable',
		({ extensions }) => {
			const leftovers = PROGRAMS.filter((program) =>
				/place\(invocation\)|invocation\.workgroup_id|(?:^|[^.\w])partials\[/u.test(
					renderWGSLProgram(program, { extensions }),
				),
			).map((program) => program.name)
			expect(leftovers).toStrictEqual([])
			const duplicated = PROGRAMS.filter((program) => {
				const names = [
					...renderWGSLProgram(program, { extensions }).matchAll(/\bvar<workgroup>\s+(\w+)/gu),
				].map((match) => match[1])
				return new Set(names).size !== names.length
			}).map((program) => program.name)
			expect(duplicated).toStrictEqual([])
		},
	)

	it('omits enable f16 from every F32 multiply, transpose, wide GEMM, and outer.tile128 program under both extensions', () => {
		const both = { extensions: { f16: true, subgroups: true } }
		const f32 = [
			...Object.values(FORWARD_FAMILIES.multiply.F32),
			FORWARD_FAMILIES.multiplyBitset.F32.main,
			FORWARD_FAMILIES.multiplyBitset.F32.compact,
			...Object.values(FORWARD_FAMILIES.transpose.F32),
			FORWARD_PROGRAMS.outer.tile128,
			BACKWARD_PROGRAMS.wideMultiply.main,
		]
		expect(f32).toHaveLength(13)
		expect(
			f32
				.filter((program) => renderWGSLProgram(program, both).includes('enable f16;'))
				.map((program) => program.name),
		).toStrictEqual([])
	})

	it('emits enable f16 from every quantized and BF16 multiply and transpose tile under f16', () => {
		const tiles = QUANTIZED.flatMap((format) => [
			FORWARD_FAMILIES.multiply[format].tile32,
			FORWARD_FAMILIES.multiply[format].tile,
			FORWARD_FAMILIES.transpose[format].tile32,
			FORWARD_FAMILIES.transpose[format].tile,
		])
		expect(tiles).toHaveLength(20)
		const extensions = { f16: true, subgroups: false }
		expect(
			tiles
				.filter((program) => !renderWGSLProgram(program, { extensions }).includes('enable f16;'))
				.map((program) => program.name),
		).toStrictEqual([])
		expect(
			tiles
				.filter((program) =>
					renderWGSLProgram(program, {
						extensions: { f16: false, subgroups: true },
					}).includes('enable f16;'),
				)
				.map((program) => program.name),
		).toStrictEqual([])
	})

	it('emits no subgroupAdd from any strict expert or expertGate program in any format', () => {
		const experts = FORMATS.flatMap((format) => [
			FORWARD_FAMILIES.expert[format].main,
			FORWARD_FAMILIES.expert[format].gradient,
			FORWARD_FAMILIES.expertGate[format].main,
		])
		expect(experts).toHaveLength(18)
		expect(
			experts
				.filter((program) =>
					renderWGSLProgram(program, {
						extensions: { f16: true, subgroups: true },
					}).includes('subgroupAdd'),
				)
				.map((program) => program.name),
		).toStrictEqual([])
	})

	it('uses uniform 32-lane fast-path reduction and omits readInputs from u32-state shaders', () => {
		const sg = { extensions: { f16: false, subgroups: true } }
		const strictDecode = renderWGSLProgram(FORWARD_FAMILIES.multiply.F32.decode, sg)
		expect(strictDecode).toContain('dispatch.subgroup_size == 32u')
		expect(strictDecode).toContain('subgroupAdd(')
		for (const program of [
			FORWARD_FAMILIES.multiply.F32.fast,
			FORWARD_FAMILIES.multiplyBitset.F32.main,
			FORWARD_FAMILIES.multiplyBitset.F32.compact,
			FORWARD_FAMILIES.multiplyBitset.Q8_0.main,
			FORWARD_FAMILIES.multiplyBitset.Q8_0.compact,
			FORWARD_PROGRAMS.multiplyLora.fast1,
			FORWARD_PROGRAMS.multiplyLora.fast,
			FORWARD_PROGRAMS.multiplyLora.gateFast1,
			FORWARD_PROGRAMS.multiplyLora.gateFast,
			FORWARD_PROGRAMS.multiplyLora.q4kFast1,
			FORWARD_PROGRAMS.multiplyLora.q4kFast,
			FORWARD_PROGRAMS.multiplyLora.q4kGateFast1,
			FORWARD_PROGRAMS.multiplyLora.q4kGateFast,
			FORWARD_FAMILIES.expert.F32.fast,
			FORWARD_FAMILIES.expertGate.F32.fast,
			FORWARD_PROGRAMS.routeFused.main,
		]) {
			const rendered = renderWGSLProgram(program, sg)
			expect(rendered).toContain('sgSize == 32u')
			expect(rendered).toContain('subgroupAdd(')
		}
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.fast1, sg)).not.toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.gateFast1, sg)).not.toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.q4kFast1, sg)).not.toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.q4kGateFast1, sg)).not.toContain(
			'actTile',
		)
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.fast, sg)).toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.gateFast, sg)).toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.q4kFast, sg)).toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.multiplyLora.q4kGateFast, sg)).toContain('actTile')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.attend.decode, sg)).toContain('subgroupAdd(')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.attend.slotsDecode, sg)).toContain('subgroupAdd(')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.attend.slotsF16Decode, sg)).toContain('subgroupAdd(')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.attend.slotsQ8_0Decode, sg)).toContain('subgroupAdd(')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.lora.projectFast, sg)).toContain('subgroupAdd(')
		expect(renderWGSLProgram(FORWARD_PROGRAMS.addNorm.fast, sg)).toContain('subgroupAdd(')
		expect(
			FORMATS.every(
				(format) =>
					renderWGSLProgram(FORWARD_FAMILIES.multiplyBitset[format].main, sg).includes(
						'workgroupUniformLoad(&sharedMask8)',
					) &&
					renderWGSLProgram(FORWARD_FAMILIES.multiplyBitset[format].compact, sg).includes(
						'workgroupUniformLoad(&sharedMask8)',
					) &&
					renderWGSLProgram(FORWARD_FAMILIES.multiplyBitset[format].compact, sg).includes(
						'bitset[shape.groupsOffset + compactIdx]',
					),
			),
		).toBe(true)
		expect(renderWGSLProgram(FORWARD_FAMILIES.expert.Q8_0.fast, sg)).not.toContain('readInputs')
	})

	it('renders copy.slotsQ8_0, attend.slotsQ8_0Fast, and attend.slotsQ8_0Decode with table descriptors and 17-word Q8_0 packing', () => {
		const sg = { extensions: { f16: false, subgroups: true } }
		const copyQ8 = renderWGSLProgram(FORWARD_PROGRAMS.copy.slotsQ8_0, sg)
		const fastQ8 = renderWGSLProgram(FORWARD_PROGRAMS.attend.slotsQ8_0Fast, sg)
		const decQ8 = renderWGSLProgram(FORWARD_PROGRAMS.attend.slotsQ8_0Decode, sg)
		expect(copyQ8).toContain('table[0u]')
		expect(copyQ8).toContain('pair * 17u')
		expect(copyQ8).toContain('subgroupMax(')
		expect(fastQ8).toContain('table[0u]')
		expect(fastQ8).toContain('* 34u')
		expect(decQ8).toContain('table[0u]')
		expect(decQ8).toContain('* 34u')
	})
})

describe('resolvePassProgram', () => {
	it('covers every dispatch of the 33 pass programs', () => {
		const readings = DISPATCHES.map((dispatch) => {
			const selection = resolvePassProgram(dispatch)
			return [selection.program, selection.entry]
		})
		expect([...new Set(readings.map(([program]) => program))].toSorted()).toStrictEqual(
			[...PASS_PROGRAMS].toSorted(),
		)
	})

	it('carries the weight format for a family program only', () => {
		const formats = DISPATCHES.map((dispatch) => {
			const selection = resolvePassProgram(dispatch)
			return 'format' in selection ? selection.format : undefined
		})
		expect(formats).toStrictEqual(
			DISPATCHES.map((dispatch) =>
				FAMILY_NAMES.includes(dispatch.program) ? dispatch.format : undefined,
			),
		)
	})

	it('resolves every dispatch to the name of a program the forward tables hold', () => {
		const held = new Set(PROGRAMS.map((program) => program.name))
		const missing = DISPATCHES.map((dispatch) => {
			const selection = resolvePassProgram(dispatch)
			return 'format' in selection
				? `${selection.program}.${selection.format}.${selection.entry}`
				: `${selection.program}.${selection.entry}`
		}).filter((name) => !held.has(name))
		expect(missing).toStrictEqual([])
	})

	it.for([
		{ count: 0, entry: 'decode' },
		{ count: 3, entry: 'decode' },
		{ count: 4, entry: 'tile32' },
		{ count: 31, entry: 'tile32' },
		{ count: 32, entry: 'tile' },
	])('selects the $entry entry of a multiply pass over $count rows', ({ count, entry }) => {
		const selection = resolvePassProgram({
			program: 'multiply',
			format: 'Q8_0',
			bindings: [],
			groups: GROUPS,
			parameters: WORDS.map((value, at) => (at === 7 ? count : value)),
		})
		expect(selection).toStrictEqual({
			program: 'multiply',
			entry,
			format: 'Q8_0',
		})
	})

	it.for([
		{ count: 3, entry: 'decode' },
		{ count: 4, entry: 'tile32' },
		{ count: 31, entry: 'tile32' },
		{ count: 32, entry: 'tile' },
		{ count: 100, entry: 'tile' },
	])('selects the $entry entry of a transpose pass over $count rows', ({ count, entry }) => {
		const selection = resolvePassProgram({
			program: 'transpose',
			format: 'BF16',
			bindings: [],
			groups: GROUPS,
			parameters: WORDS.map((value, at) => (at === 8 ? count : value)),
		})
		expect(selection).toStrictEqual({
			program: 'transpose',
			entry,
			format: 'BF16',
		})
	})

	it('selects the entry a selector word names for expert, expertGate, rotate, lora, select, adamw, route, and attend', () => {
		const entries = SELECTORS.filter(
			({ program }) => !['multiply', 'transpose'].includes(program),
		).map(({ program, word, modes }) =>
			modes.map(
				(mode) =>
					resolvePassProgram({
						program,
						format: 'F32',
						bindings: [],
						groups: GROUPS,
						parameters: WORDS.map((value, at) => (at === word ? mode : value)),
					}).entry,
			),
		)
		expect(entries).toStrictEqual([
			['main', 'gradient', 'fast', 'tile32'],
			['main', 'fast', 'tile32'],
			['main', 'inverse', 'shift'],
			['project', 'accumulate'],
			['argmax1', 'argmax2', 'topk1', 'topk2', 'mask', 'bitset'],
			[
				'norm',
				'reduce',
				'update',
				'count',
				'tally',
				'cautious',
				'updateCompensated',
				'cautiousCompensated',
			],
			['main', 'tally', 'combined'],
			['main', 'fast', 'decode'],
			['fast1', 'fast', 'gateFast1', 'gateFast'],
		])
		expect(
			[1, 2, 3].map(
				(mode) =>
					resolvePassProgram({
						program: 'multiply',
						format: 'Q4_K',
						bindings: [],
						groups: GROUPS,
						parameters: WORDS.map((value, at) => (at === 8 ? mode : value)),
					}).entry,
			),
		).toStrictEqual(['fast', 'gate', 'gateFast'])
	})

	it('drops the weight format from every program outside the four families', () => {
		const selection = resolvePassProgram({
			program: 'add',
			format: 'Q4_K',
			bindings: [],
			groups: GROUPS,
			parameters: [0, 64, 64],
		})
		expect(selection).toStrictEqual({ program: 'add', entry: 'main' })
	})

	it('places a trailing workgroupBarrier in subgroups reduceRow and reduceRouterRow before returning', () => {
		const gateSource = renderWGSLProgram(FORWARD_FAMILIES.multiply.Q8_0.gate, {
			extensions: { f16: true, subgroups: true },
		})
		const routeSource = renderWGSLProgram(FORWARD_PROGRAMS.routeFused.main, {
			extensions: { f16: true, subgroups: true },
		})
		for (const [fnName, wgsl] of [
			['reduceRow', gateSource],
			['reduceRouterRow', routeSource],
		] as const) {
			const start = wgsl.indexOf(`fn ${fnName}(`)
			expect(start).toBeGreaterThanOrEqual(0)
			const end = wgsl.indexOf('return total;', start)
			expect(end).toBeGreaterThan(start)
			expect(wgsl.slice(start, end)).toMatch(/workgroupBarrier\(\);\s*$/)
		}
	})

	it('selects slot entries for copy, attend, convolve, and recur only when cache binding is appended', () => {
		const b: PassBinding = { buffer: 0, offset: 0, size: 64 }
		expect([
			resolvePassProgram({
				program: 'copy',
				bindings: [b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'copy',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'attend',
				bindings: [b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'attend',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'attend',
				bindings: [b],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 1 : value)),
			}),
			resolvePassProgram({
				program: 'attend',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 1 : value)),
			}),
			resolvePassProgram({
				program: 'convolve',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'convolve',
				bindings: [b, b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'recur',
				bindings: [b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'recur',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
		]).toStrictEqual([
			{ program: 'copy', entry: 'main' },
			{ program: 'copy', entry: 'slot' },
			{ program: 'attend', entry: 'main' },
			{ program: 'attend', entry: 'slot' },
			{ program: 'attend', entry: 'fast' },
			{ program: 'attend', entry: 'slotFast' },
			{ program: 'convolve', entry: 'main' },
			{ program: 'convolve', entry: 'slot' },
			{ program: 'recur', entry: 'main' },
			{ program: 'recur', entry: 'slot' },
		])
	})

	it('selects slotDecode for a decode attend that binds a cache and ropeCache.slot beyond two bindings', () => {
		const b: PassBinding = { buffer: 0, offset: 0, size: 64 }
		expect([
			resolvePassProgram({
				program: 'attend',
				bindings: [b],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 2 : value)),
			}),
			resolvePassProgram({
				program: 'attend',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 2 : value)),
			}),
			resolvePassProgram({
				program: 'ropeCache',
				bindings: [b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
			resolvePassProgram({
				program: 'ropeCache',
				bindings: [b, b, b],
				groups: GROUPS,
				parameters: WORDS,
			}),
		]).toStrictEqual([
			{ program: 'attend', entry: 'decode' },
			{ program: 'attend', entry: 'slotDecode' },
			{ program: 'ropeCache', entry: 'main' },
			{ program: 'ropeCache', entry: 'slot' },
		])
	})

	it('reads and writes the cache slot in attend.slotDecode and ropeCache.slot while their single-buffer twins keep the state', () => {
		const decode = FORWARD_PROGRAMS.attend.decode
		const slotDecode = FORWARD_PROGRAMS.attend.slotDecode
		expect(slotDecode.entry.size).toStrictEqual(decode.entry.size)
		expect(slotDecode.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			cache: { access: 'read', element: 'f32' },
		})
		expect(slotDecode.entry.source).toContain('cache[kRow + d]')
		expect(slotDecode.entry.source).toContain('cache[vRow + d]')
		expect(slotDecode.entry.source).not.toContain('state[kRow + d]')
		expect(slotDecode.entry.source).not.toContain('state[vRow + d]')
		expect(slotDecode.entry.source).toContain('qDecode[local] = state[query + local]')
		const main = FORWARD_PROGRAMS.ropeCache.main
		const slot = FORWARD_PROGRAMS.ropeCache.slot
		expect(slot.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'f32' },
			cache: { access: 'read_write', element: 'f32' },
		})
		expect(main.slots).toStrictEqual({
			state: { access: 'read_write', element: 'f32' },
			table: { access: 'read', element: 'f32' },
		})
		expect(slot.entry.source).toContain('cache[kDst + off0]')
		expect(slot.entry.source).toContain('cache[kDst + tail] = state[kSrc + tail]')
		expect(slot.entry.source).toContain('cache[shape.valCache + token * kvSpan + vRel]')
		expect(slot.entry.source).toContain('state[start] = first * cosine - second * sine')
		expect(slot.uniform.struct).toBe(main.uniform.struct)
	})

	it.for(BATCHED)(
		'selects the $entry entry of a $program pass whose selector words $words hold 1',
		({ program, bindings, words, entry }) => {
			const binding: PassBinding = { buffer: 0, offset: 0, size: 64 }
			const selection = resolvePassProgram({
				program,
				bindings: Array.from({ length: bindings }, () => binding),
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (words.includes(at) ? 1 : value)),
			})
			expect(selection).toStrictEqual({ program, entry })
			expect(PROGRAMS.map((built) => built.name)).toContain(`${program}.${entry}`)
		},
	)

	it('selects slotsF16 on copy (word 6 = 2) and slotsF16Fast on attend (word 15 = 2)', () => {
		const binding: PassBinding = { buffer: 0, offset: 0, size: 64 }
		expect(
			resolvePassProgram({
				program: 'copy',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 6 ? 2 : value)),
			}),
		).toStrictEqual({ program: 'copy', entry: 'slotsF16' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 1 : at === 15 ? 2 : value)),
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsF16Fast' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 2 : at === 15 ? 1 : value)),
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsDecode' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 2 : at === 15 ? 2 : value)),
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsF16Decode' })
		expect(
			resolvePassProgram({
				program: 'copy',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 6 ? 3 : value)),
			}),
		).toStrictEqual({ program: 'copy', entry: 'slotsQ8_0' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 1 : at === 15 ? 3 : value)),
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsQ8_0Fast' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 14 ? 2 : at === 15 ? 3 : value)),
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsQ8_0Decode' })
		expect(
			resolvePassProgram({
				program: 'lora',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 10 ? 1 : value)),
			}),
		).toStrictEqual({ program: 'lora', entry: 'projectFast' })
		expect(
			resolvePassProgram({
				program: 'lora',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 0 ? 1 : at === 10 ? 1 : value)),
			}),
		).toStrictEqual({ program: 'lora', entry: 'accumulate' })
		expect(
			resolvePassProgram({
				program: 'addNorm',
				bindings: [binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 9 ? 1 : value)),
			}),
		).toStrictEqual({ program: 'addNorm', entry: 'fast' })
		expect(
			resolvePassProgram({
				program: 'multiplyBitset',
				format: 'Q8_0',
				bindings: [binding, binding, binding, binding],
				groups: GROUPS,
				parameters: WORDS.map((value, at) => (at === 9 ? 1 : value)),
			}),
		).toStrictEqual({
			program: 'multiplyBitset',
			format: 'Q8_0',
			entry: 'compact',
		})
		expect(
			[0, 1, 2, 3].map((mode) =>
				resolvePassProgram({
					program: 'multiplyLora',
					format: 'Q4_K',
					bindings: [binding, binding, binding],
					groups: GROUPS,
					parameters: Array.from({ length: 28 }, (_, at) => (at === 27 ? mode : 0)),
				}),
			),
		).toStrictEqual([
			{ program: 'multiplyLora', entry: 'q4kFast1' },
			{ program: 'multiplyLora', entry: 'q4kFast' },
			{ program: 'multiplyLora', entry: 'q4kGateFast1' },
			{ program: 'multiplyLora', entry: 'q4kGateFast' },
		])
	})

	it.for(FAMILIES.map((program) => ({ program })))(
		'throws an ARGUMENT error when a $program pass names no weight format',
		({ program }) => {
			const fault = captureError(() =>
				resolvePassProgram({
					program,
					bindings: [],
					groups: GROUPS,
					parameters: WORDS,
				}),
			)
			expect(isInferError(fault) && fault.code).toBe('ARGUMENT')
		},
	)
})

describe('buildPassValues', () => {
	it.for([
		{ program: 'rotate', members: 9 },
		{ program: 'route', members: 12 },
		{ program: 'expert', members: 15 },
		{ program: 'expertGate', members: 18 },
		{ program: 'copy', members: 6 },
		{ program: 'convolve', members: 7 },
		{ program: 'recur', members: 11 },
		{ program: 'attend', members: 14 },
		{ program: 'multiplyLora', members: 27 },
		{ program: 'addNorm', members: 9 },
		{ program: 'multiplyBitset', members: 9 },
		{ program: 'lora', members: 10 },
	])(
		'drops the trailing selector word of a $program pass beyond its $members members',
		({ program, members }) => {
			const struct = requireValue(SHAPES[program], `the ${program} struct`)
			const parameters = Array.from({ length: members + 1 }, (_, at) => at + 1)
			const values = buildPassValues(struct, parameters)
			expect(struct.members).toHaveLength(members)
			expect(Object.keys(values)).toStrictEqual(struct.members.map((member) => member.name))
			expect(Object.values(values)).toStrictEqual(parameters.slice(0, members))
		},
	)

	it('defaults each omitted trailing parameter to 0', () => {
		expect(buildPassValues(PASS_SHAPES.add, [128])).toStrictEqual({
			base: 128,
			source: 0,
			length: 0,
		})
		expect(buildPassValues(PASS_SHAPES.scale, [])).toStrictEqual({
			base: 0,
			factors: 0,
			length: 0,
		})
	})

	it('maps each member to the parameter at its word offset', () => {
		expect(buildPassValues(PASS_SHAPES.add, [128, 256, 64])).toStrictEqual({
			base: 128,
			source: 256,
			length: 64,
		})
	})
})

describe('buildPassBuffers', () => {
	it.for([
		{ count: 1, program: FORWARD_PROGRAMS.add.main, slots: ['state'] },
		{
			count: 2,
			program: FORWARD_PROGRAMS.rotate.main,
			slots: ['state', 'table'],
		},
		{
			count: 3,
			program: FORWARD_FAMILIES.multiply.Q8_0.tile32,
			slots: ['state', 'weights', 'scales'],
		},
		{
			count: 5,
			program: FORWARD_PROGRAMS.adamw.norm,
			slots: ['params', 'grads', 'firsts', 'seconds', 'scalars'],
		},
		{
			count: 2,
			program: FORWARD_PROGRAMS.expertBucket.main,
			slots: ['state', 'buckets'],
		},
		{
			count: 3,
			program: FORWARD_FAMILIES.expert.Q4_K.tile32,
			slots: ['state', 'weights', 'buckets'],
		},
		{
			count: 4,
			program: FORWARD_FAMILIES.expertGate.Q4_K.tile32,
			slots: ['state', 'gateWeights', 'upWeights', 'buckets'],
		},
	])(
		'binds the $count slots of $program.name to the ranges its bindings name',
		({ program, slots }) => {
			const bindings: readonly PassBinding[] = slots.map((_, at): PassBinding => ({
				buffer: at % BUFFERS.length,
				offset: 256 * at,
				size: 64 + at,
			}))
			const bound = buildPassBuffers(program, bindings, BUFFERS)
			expect(Object.keys(bound)).toStrictEqual(slots)
			expect(bound).toStrictEqual(
				Object.fromEntries(
					slots.map((name, at) => [
						name,
						{
							buffer: BUFFERS[at % BUFFERS.length],
							offset: 256 * at,
							size: 64 + at,
						},
					]),
				),
			)
		},
	)

	it('throws an ARGUMENT error when a binding indexes no buffer', () => {
		const fault = captureError(() =>
			buildPassBuffers(FORWARD_PROGRAMS.add.main, [{ buffer: 3, offset: 0, size: 64 }], BUFFERS),
		)
		expect(isInferError(fault) && fault.code).toBe('ARGUMENT')
	})

	it.for([
		{ label: 'too many', bindings: 2 },
		{ label: 'too few', bindings: 0 },
	])('throws an ARGUMENT error when a pass binds $label ranges', ({ bindings }) => {
		const fault = captureError(() =>
			buildPassBuffers(
				FORWARD_PROGRAMS.add.main,
				Array.from({ length: bindings }, (): PassBinding => ({
					buffer: 0,
					offset: 0,
					size: 64,
				})),
				BUFFERS,
			),
		)
		expect(isInferError(fault) && fault.code).toBe('ARGUMENT')
	})
})

describe('expertBucket and tile32 programs', () => {
	it('declares the expertBucket shape as six words in planner order', () => {
		expect(PASS_SHAPES.expertBucket.members.map((member) => member.name)).toStrictEqual([
			'routes',
			'items',
			'experts',
			'maxTiles',
			'tileM',
			'used',
		])
		expect(PASS_SHAPES.expertBucket.size).toBe(24)
		expect(buildPassValues(PASS_SHAPES.expertBucket, [64, 128, 40, 44, 32, 8])).toStrictEqual({
			routes: 64,
			items: 128,
			experts: 40,
			maxTiles: 44,
			tileM: 32,
			used: 8,
		})
	})

	it('binds expertBucket.main to read-only state words and read-write bucket words at 256 invocations', () => {
		const program = FORWARD_PROGRAMS.expertBucket.main
		expect(program.name).toBe('expertBucket.main')
		expect(program.entry.size).toStrictEqual([256, 1, 1])
		expect(program.uniform.name).toBe('shape')
		expect(program.uniform.struct).toBe(PASS_SHAPES.expertBucket)
		expect(program.slots).toStrictEqual({
			state: { access: 'read', element: 'u32' },
			buckets: { access: 'read_write', element: 'u32' },
		})
		expect(Object.keys(program.slots)).toStrictEqual(['state', 'buckets'])
	})

	it('writes the bucket header, tile triples, and sorted items at the locked word offsets', () => {
		const source = renderWGSLProgram(FORWARD_PROGRAMS.expertBucket.main, NEITHER)
		expect(
			[
				'var<workgroup> wCounts: array<atomic<u32>, 256>;',
				'var<workgroup> wCursors: array<atomic<u32>, 256>;',
				'if (e < shape.experts && e < 256u)',
				'let itemsBase = 4u + shape.maxTiles * 3u;',
				'buckets[0u] = tIdx;',
				'buckets[1u] = itemsBase;',
				'buckets[2u] = 0u;',
				'buckets[3u] = 0u;',
				'buckets[4u + tIdx * 3u] = e;',
				'buckets[4u + tIdx * 3u + 1u] = cur;',
				'buckets[4u + tIdx * 3u + 2u] = take;',
				'buckets[4u + k * 3u + 2u] = 0u;',
				'buckets[itemsBase + pos] = i;',
			].filter((line) => !source.includes(line)),
		).toStrictEqual([])
		expect(source).not.toContain('512u')
		expect(source).not.toContain('64u + ')
		expect(source).not.toContain('active')
	})

	it('binds each native tile32 program in the locked slot order at 256 invocations', () => {
		expect(NATIVE_TILES.map((program) => [program.name, Object.keys(program.slots)])).toStrictEqual(
			[
				['expert.Q4_K.tile32', ['state', 'weights', 'buckets']],
				['expert.Q6_K.tile32', ['state', 'weights', 'buckets']],
				['expertGate.Q4_K.tile32', ['state', 'gateWeights', 'upWeights', 'buckets']],
			],
		)
		expect(NATIVE_TILES.map((program) => program.slots)).toStrictEqual([
			{
				state: { access: 'read_write', element: 'u32' },
				weights: { access: 'read', element: 'u32' },
				buckets: { access: 'read', element: 'u32' },
			},
			{
				state: { access: 'read_write', element: 'u32' },
				weights: { access: 'read', element: 'u32' },
				buckets: { access: 'read', element: 'u32' },
			},
			{
				state: { access: 'read_write', element: 'u32' },
				gateWeights: { access: 'read', element: 'u32' },
				upWeights: { access: 'read', element: 'u32' },
				buckets: { access: 'read', element: 'u32' },
			},
		])
		expect(
			NATIVE_TILES.map((program) => [
				program.entry.size,
				program.uniform.name,
				program.uniform.struct,
			]),
		).toStrictEqual([
			[[256, 1, 1], 'expert', PASS_SHAPES.expert],
			[[256, 1, 1], 'expert', PASS_SHAPES.expert],
			[[256, 1, 1], 'shape', PASS_SHAPES.expertGate],
		])
	})

	it.for(EXTENSIONS)(
		'reads the tile metadata and sorted items of each native tile32 program at the locked offsets under $label',
		({ extensions }) => {
			const sources = NATIVE_TILES.map((program) => renderWGSLProgram(program, { extensions }))
			expect(
				sources.map((source) =>
					[
						'let tileIdx = dispatch.workgroup_id.y;',
						'let rowBase = dispatch.workgroup_id.x * 32u;',
						'let tileLen = buckets[4u + tileIdx * 3u + 2u];',
						'if (tileLen == 0u) {',
						'let chosen = buckets[4u + tileIdx * 3u];',
						'let tileStart = buckets[4u + tileIdx * 3u + 1u];',
						'let itemsBase = buckets[1u];',
						'it = buckets[itemsBase + tileStart + local];',
					].filter((line) => !source.includes(line)),
				),
			).toStrictEqual([[], [], []])
			expect(sources.map((source) => source.includes('512u'))).toStrictEqual([false, false, false])
		},
	)

	it('carries each non-native tile32 program on its format fast twin under its own name', () => {
		expect(TWINS).toHaveLength(9)
		expect(TWINS.map(([tile]) => tile.name)).toStrictEqual(TWINS.map(([, , name]) => name))
		expect(
			TWINS.map(([tile]) => [tile.entry, tile.slots, Object.keys(tile.slots), tile.uniform]),
		).toStrictEqual(
			TWINS.map(([, fast]) => [fast.entry, fast.slots, Object.keys(fast.slots), fast.uniform]),
		)
		expect(TWINS.map(([tile]) => tile.fragments)).toStrictEqual(
			TWINS.map(([, fast]) => fast.fragments),
		)
	})

	it('counts four expert entries and three expertGate entries in each weight format', () => {
		expect(
			FORMATS.map((format) => [
				Object.keys(FORWARD_FAMILIES.expert[format]),
				Object.keys(FORWARD_FAMILIES.expertGate[format]),
			]),
		).toStrictEqual(
			FORMATS.map(() => [
				['main', 'gradient', 'fast', 'tile32'],
				['main', 'fast', 'tile32'],
			]),
		)
	})

	it('resolves expertBucket to main and the tile32 selector words to the tile32 programs in every format', () => {
		expect(
			FORMATS.map((format) => [
				resolvePassProgram({
					program: 'expertBucket',
					format,
					bindings: [],
					groups: GROUPS,
					parameters: WORDS,
				}),
				resolvePassProgram({
					program: 'expert',
					format,
					bindings: [],
					groups: GROUPS,
					parameters: WORDS.map((value, at) => (at === 15 ? 3 : value)),
				}),
				resolvePassProgram({
					program: 'expertGate',
					format,
					bindings: [],
					groups: GROUPS,
					parameters: WORDS.map((value, at) => (at === 18 ? 2 : value)),
				}),
			]),
		).toStrictEqual(
			FORMATS.map((format) => [
				{ program: 'expertBucket', entry: 'main' },
				{ program: 'expert', entry: 'tile32', format },
				{ program: 'expertGate', entry: 'tile32', format },
			]),
		)
	})
})

describe('round and digest constants', () => {
	it('bounds a round at 9 rows, more than the drafter default of 2 tokens plus the sampled one', () => {
		expect(ROUND_ROWS).toBe(9)
		expect(DRAFT_COUNT).toBe(2)
		expect(DRAFTER_COUNT).toBe(DRAFT_COUNT)
		expect(DRAFT_COUNT + 1).toBeLessThanOrEqual(ROUND_ROWS)
	})

	it('holds the 64 SHA-256 round constants as signed words with the bits of SHA256_ROUNDS', () => {
		expect(SHA256_WORDS).toBeInstanceOf(Int32Array)
		expect(SHA256_WORDS).toHaveLength(64)
		expect([...SHA256_WORDS].map((word) => word >>> 0)).toStrictEqual([...SHA256_ROUNDS])
		expect(SHA256_WORDS[0]).toBe(0x428a2f98)
		expect(SHA256_WORDS[63]).toBe(0xc67178f2 | 0)
	})
})

describe('peer and host constants', () => {
	it('opens a peer frame with the little-endian bytes of OKP1 at version 1, and keeps 8 peer slots and 64 sparse ids', () => {
		const header = new DataView(new ArrayBuffer(4))
		header.setUint32(0, PEER_MAGIC, true)
		expect(PEER_MAGIC).toBe(0x3150_4b4f)
		expect(new TextDecoder().decode(header.buffer)).toBe('OKP1')
		expect([PEER_VERSION, PEER_SLOTS, DRAFT_SPARSE_LIMIT]).toStrictEqual([1, 8, 64])
	})

	it('lists the host modes, sides, SIMD levels, refusals, verdict statuses, and delta formats in order, each frozen', () => {
		const lists = [
			HOST_MODES,
			HOST_SIDES,
			HOST_SIMDS,
			HOST_REFUSALS,
			VERDICT_STATUSES,
			DELTA_FORMATS,
		]
		expect(lists.map((list) => [...list])).toStrictEqual([
			['local', 'remote', 'draft', 'verify'],
			['local', 'remote'],
			['relaxed', 'fixed', 'none'],
			['binding', 'memory', 'latency', 'slope'],
			['settled', 'missing'],
			['F32', 'F16', 'Q8_0'],
		])
		expect(lists.every((list) => Object.isFrozen(list))).toBe(true)
	})
})

describe('KERNEL_PROGRAM', () => {
	it('bounds worker spinning to active subsets or pools of at most four workers within THREAD_SPIN_MS', () => {
		expect(KERNEL_PROGRAM.source).toContain(
			'busy = hasFast && end > start && (active < setup.size || setup.size <= 4)\n',
		)
		expect(KERNEL_PROGRAM.source).toContain(`>= ${THREAD_SPIN_MS}`)
	})

	it('dispatches every share through one fixed-arity call over arities 1, 2, 3, 5, 6, 7, 8, 9, and 12, with no argument array and no spread', () => {
		const { source } = KERNEL_PROGRAM
		expect(source).toContain('function call(fn, count, source, base, start, end) {')
		expect(source).toContain('switch (count) {')
		const cases = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13].filter((count) =>
			source.includes(`\t\t\tcase ${count}:\n`),
		)
		expect(cases).toStrictEqual([1, 2, 3, 5, 6, 7, 8, 9, 12])
		expect(source).toContain(
			'fn(from[at], from[at + 1], from[at + 2], from[at + 3], from[at + 4], from[at + 5], from[at + 6], from[at + 7], from[at + 8], from[at + 9], from[at + 10], from[at + 11], start, end)',
		)
		expect(source).toContain("throw new Error('Unsupported kernel arity: ' + count)")
		expect(source).toContain('arity[code] = fn.length - 2')
		expect(source).not.toContain('...values')
		expect(source).not.toContain('const values = []')
		expect(source).toContain(
			`call(fns[opcode], Atomics.load(control, ${CONTROL_SLOTS.arity}), control, ${CONTROL_SLOTS.arguments}, start, end)`,
		)
		expect(source).toContain('call(fns[op], arity[op], plan, pBase + 5, start, end)')
	})

	it('inlines the computeShare formula and serves THREAD_OPCODES.ring over the ring slots and descriptor fields', () => {
		const { source } = KERNEL_PROGRAM
		expect(source).toContain(
			'function computeShare(total, index, shares, band) {\n\t\treturn Math.min(total, band * Math.floor((index * Math.ceil(total / band)) / shares))\n\t}',
		)
		expect(source).toContain(`opcode === ${THREAD_OPCODES.ring}`)
		expect(source).toContain(`code === ${THREAD_OPCODES.stop} || code === ${THREAD_OPCODES.ring}`)
		expect(source).toContain(`new Int32Array(${RING_LIMIT * 17})`)
		expect(source).toContain(`k * ${RING_STRIDE}`)
		expect(
			[
				`const ringLengthSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.length}`,
				`const ringParticipantsSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.participants}`,
				`const ringSpinSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.spin}`,
				`const ringAbortSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.abort}`,
				`const ringSleepersSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.sleepers}`,
				`const ringProgressSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.progress}`,
				`const ringArrivedSlot = ${CONTROL_SLOTS.arguments + RING_SLOTS.arrived}`,
				`rBase + ${RING_FIELDS.shares}`,
				`rBase + ${RING_FIELDS.opcode}`,
				`rBase + ${RING_FIELDS.total}`,
				`rBase + ${RING_FIELDS.band}`,
				`rBase + ${RING_FIELDS.arguments} + slot`,
			].filter((text) => !source.includes(text)),
		).toStrictEqual([])
		// A worker counts itself done on its last planned command before it arrives at that barrier.
		const counted = source.indexOf(
			`if (p === planCount - 1) {\n\t\t\t\t\tif (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === workerCount`,
		)
		const arrived = source.indexOf(
			'if (Atomics.add(control, ringArrivedSlot, 1) + 1 === totalShares)',
		)
		expect(counted).toBeGreaterThan(0)
		expect(arrived).toBeGreaterThan(counted)
		expect(source).toContain('busy = hasFast && ringSpin === 1')
	})
})

describe('ring and skinny constants', () => {
	it('numbers the activate, bias, center, copy, and ring opcodes from 27 after experts', () => {
		expect(Object.isFrozen(THREAD_OPCODES)).toBe(true)
		expect([
			THREAD_OPCODES.experts,
			THREAD_OPCODES.activate,
			THREAD_OPCODES.bias,
			THREAD_OPCODES.center,
			THREAD_OPCODES.copy,
			THREAD_OPCODES.ring,
			THREAD_OPCODES.modulate,
			THREAD_OPCODES.scatterExperts,
		]).toStrictEqual([26, 27, 28, 29, 30, 31, 32, 33])
		expect(new Set(Object.values(THREAD_OPCODES)).size).toBe(Object.keys(THREAD_OPCODES).length)
	})

	it('lays out the ring words from the control arguments and the descriptor fields, each frozen', () => {
		expect(RING_SLOTS).toStrictEqual({
			length: 0,
			participants: 1,
			spin: 2,
			abort: 3,
			sleepers: 4,
			progress: 5,
			arrived: 6,
		})
		expect(RING_FIELDS).toStrictEqual({
			opcode: 0,
			shares: 1,
			total: 2,
			band: 3,
			arguments: 4,
		})
		expect([Object.isFrozen(RING_SLOTS), Object.isFrozen(RING_FIELDS)]).toStrictEqual([true, true])
		expect(CONTROL_SLOTS.arguments + RING_SLOTS.arrived).toBeLessThan(CONTROL_SLOTS.bounds)
	})

	it('holds 64 ring commands of 16 words, twelve of them kernel arguments, in 4096 bytes', () => {
		expect([RING_LIMIT, RING_STRIDE]).toStrictEqual([64, 16])
		expect(RING_STRIDE - RING_FIELDS.arguments).toBe(12)
		expect(RING_LIMIT * RING_STRIDE * 4).toBe(4096)
	})

	it('bounds the skinny short axis at 16 and the long axis at 256', () => {
		expect([PASS_SKINNY_RANK, PASS_SKINNY_SPAN]).toStrictEqual([16, 256])
	})
})

const BACKWARD_MODULES: ReadonlyMap<string, readonly WGSLProgram[]> = new Map(
	Object.entries<Readonly<Record<string, WGSLProgram>>>(BACKWARD_PROGRAMS).map(
		([name, entries]): [string, readonly WGSLProgram[]] => [name, Object.values(entries)],
	),
)

const BACKWARD: readonly WGSLProgram[] = [...BACKWARD_MODULES.values()].flatMap(
	(programs) => programs,
)

const BACKWARD_FIELDS: ReadonlyArray<{
	readonly module: BackwardPassProgram
	readonly fields: number
}> = [
	{ module: 'lossStrip', fields: 13 },
	{ module: 'lossCache', fields: 17 },
	{ module: 'normBwd', fields: 10 },
	{ module: 'swigluBwd', fields: 5 },
	{ module: 'gateFast', fields: 4 },
	{ module: 'gateBwd', fields: 9 },
	{ module: 'rotateBatch', fields: 11 },
	{ module: 'attendBwd', fields: 19 },
	{ module: 'unitBwd', fields: 12 },
	{ module: 'convolveBwd', fields: 11 },
	{ module: 'deltaRecurBwd', fields: 27 },
	{ module: 'deltaDecayBwd', fields: 14 },
	{ module: 'scatterEmb', fields: 9 },
	{ module: 'rows', fields: 5 },
	{ module: 'scaleCopy', fields: 8 },
	{ module: 'mixtureBwd', fields: 19 },
	{ module: 'skinnyMultiply', fields: 8 },
	{ module: 'skinnyTranspose', fields: 10 },
	{ module: 'wideMultiply', fields: 8 },
	{ module: 'wideMultiplyQ8_0', fields: 8 },
	{ module: 'tallMultiply', fields: 8 },
	{ module: 'tallTranspose', fields: 10 },
	{ module: 'tallTransposeQ8_0', fields: 10 },
	{ module: 'wideOuter', fields: 10 },
]

const BOTH = { extensions: { f16: true, subgroups: true } }
const NEITHER_EXT = { extensions: { f16: false, subgroups: false } }

describe('BACKWARD_PROGRAMS', () => {
	it('counts 60 distinct backward programs across 24 modules with expected workgroup sizes', () => {
		expect(BACKWARD_MODULES.size).toBe(24)
		expect(BACKWARD).toHaveLength(60)
		expect(new Set(BACKWARD.map((program) => program.name)).size).toBe(60)
		expect(BACKWARD.map((program) => program.entry.size)).toStrictEqual(
			BACKWARD.map((program) =>
				program.name === 'wideMultiply.main' ||
				program.name === 'wideMultiplyQ8_0.main' ||
				program.name === 'tallMultiply.main' ||
				program.name === 'tallTranspose.main' ||
				program.name === 'tallTransposeQ8_0.main' ||
				program.name === 'wideOuter.main' ||
				program.name === 'deltaRecurBwd.wyGram' ||
				program.name === 'deltaRecurBwd.wyProjB' ||
				program.name === 'deltaRecurBwd.wyFwdState' ||
				program.name === 'deltaRecurBwd.wyBwdDSK' ||
				program.name === 'deltaRecurBwd.wyBwdPairs' ||
				program.name === 'deltaRecurBwd.wyBwdQK' ||
				program.name === 'deltaRecurBwd.wyBwdStateUpdate'
					? [256, 1, 1]
					: program.name === 'attendBwd.fwdStatsFast' ||
						  program.name === 'attendBwd.fwdStatsFast64' ||
						  program.name === 'attendBwd.bwdQFast' ||
						  program.name === 'attendBwd.bwdQFast64' ||
						  program.name === 'attendBwd.bwdKVFast64'
						? [128, 1, 1]
						: [64, 1, 1],
			),
		)
	})

	it('names each program after its module and entry, and keeps every entry main', () => {
		const readings = Object.entries<Readonly<Record<string, WGSLProgram>>>(
			BACKWARD_PROGRAMS,
		).flatMap(([module, entries]) =>
			Object.entries(entries).map(([entry, built]) => [
				built.name === `${module}.${entry}`,
				built.entry.name,
				built.uniform.name,
			]),
		)
		expect(readings).toHaveLength(60)
		expect(
			readings.every(
				([named, entry, uniform]) => named === true && entry === 'main' && uniform === 'shape',
			),
		).toBe(true)
	})

	it('lists the entries of each module in declaration order', () => {
		expect(
			Object.entries<Readonly<Record<string, WGSLProgram>>>(BACKWARD_PROGRAMS).map(
				([module, entries]) => [module, Object.keys(entries)],
			),
		).toStrictEqual([
			['lossStrip', ['stats', 'grad', 'finalize']],
			['lossCache', ['stats', 'grad']],
			['normBwd', ['dx', 'dgain']],
			['swigluBwd', ['main', 'fast']],
			['gateFast', ['main']],
			['gateBwd', ['main']],
			['rotateBatch', ['main', 'inverse']],
			[
				'attendBwd',
				[
					'fwdStats',
					'fwdStatsFast',
					'fwdStatsFast64',
					'prepDelta',
					'prepDeltaFast',
					'bwdQ',
					'bwdQFast',
					'bwdQFast64',
					'bwdKV',
					'bwdKVFast',
					'bwdKVFast64',
				],
			],
			['unitBwd', ['main']],
			['convolveBwd', ['fwd', 'bwd']],
			[
				'deltaRecurBwd',
				[
					'wyLam',
					'wyGram',
					'wySolve',
					'wyProjB',
					'wySolveR',
					'wyFwdOut',
					'wyFwdState',
					'wyBwdDSK',
					'wyBwdDB',
					'wyBwdPairs',
					'wyBwdQK',
					'wyBwdBetaLam',
					'wyBwdLogSuffix',
					'wyBwdStateUpdate',
					'reduceGrouped',
				],
			],
			['deltaDecayBwd', ['logDecayFwd', 'main']],
			['scatterEmb', ['main']],
			['rows', ['gather', 'scatter']],
			['scaleCopy', ['main']],
			['mixtureBwd', ['combine', 'router', 'gather', 'outer']],
			['skinnyMultiply', ['main']],
			['skinnyTranspose', ['main']],
			['wideMultiply', ['main']],
			['wideMultiplyQ8_0', ['main']],
			['tallMultiply', ['main']],
			['tallTranspose', ['main']],
			['tallTransposeQ8_0', ['main']],
			['wideOuter', ['main']],
		])
	})

	it.for(BACKWARD_FIELDS)(
		'counts $fields u32 members in the $module struct and shares it across the module',
		({ module, fields }) => {
			const struct = BACKWARD_SHAPES[module]
			expect(struct.name).toBe('Shape')
			expect(struct.members).toHaveLength(fields)
			expect(Object.values(struct.fields).every((element) => element === 'u32')).toBe(true)
			expect(
				(BACKWARD_MODULES.get(module) ?? []).every((program) => program.uniform.struct === struct),
			).toBe(true)
		},
	)

	it('binds the slots each module reads, in the order its legacy source declared them', () => {
		const floats = { access: 'read_write', element: 'f32' }
		const words = { access: 'read', element: 'u32' }
		expect(BACKWARD_PROGRAMS.lossStrip.stats.slots).toStrictEqual({
			state: floats,
			tokens: words,
			accum: floats,
		})
		expect(BACKWARD_PROGRAMS.lossCache.grad.slots).toStrictEqual({
			state: floats,
			tokens: words,
			accum: floats,
			cache: floats,
		})
		expect(BACKWARD_PROGRAMS.normBwd.dx.slots).toStrictEqual({
			state: floats,
			gain: words,
			dGain: floats,
		})
		expect(BACKWARD_PROGRAMS.convolveBwd.bwd.slots).toStrictEqual({
			state: floats,
			taps: words,
			dTaps: floats,
		})
		expect(BACKWARD_PROGRAMS.deltaDecayBwd.main.slots).toStrictEqual({
			state: floats,
			biases: words,
			factors: words,
			grads: floats,
		})
		expect(BACKWARD_PROGRAMS.scatterEmb.main.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			tokens: words,
			grads: floats,
		})
		expect(BACKWARD_PROGRAMS.rows.gather.slots).toStrictEqual({
			source: { access: 'read', element: 'f32' },
			indices: words,
			destination: floats,
		})
		expect(BACKWARD_PROGRAMS.rows.scatter.slots).toStrictEqual({
			source: { access: 'read', element: 'f32' },
			indices: words,
			destination: floats,
		})
		expect(
			Object.values(BACKWARD_PROGRAMS.mixtureBwd).map((program) => program.slots),
		).toStrictEqual(
			Object.values(BACKWARD_PROGRAMS.mixtureBwd).map(() => ({
				state: { access: 'read_write', element: 'u32' },
				grads: floats,
			})),
		)
		expect(BACKWARD_PROGRAMS.swigluBwd.main.slots).toStrictEqual({
			state: floats,
		})
		expect(BACKWARD_PROGRAMS.swigluBwd.fast.slots).toStrictEqual({
			state: floats,
		})
		expect(BACKWARD_PROGRAMS.gateFast.main.slots).toStrictEqual({
			state: floats,
		})
		expect(BACKWARD_PROGRAMS.rotateBatch.main.slots).toStrictEqual({
			state: floats,
			table: { access: 'read', element: 'f32' },
		})
		expect(BACKWARD_PROGRAMS.rotateBatch.inverse.slots).toStrictEqual({
			state: floats,
			table: { access: 'read', element: 'f32' },
		})
		expect(BACKWARD_PROGRAMS.skinnyMultiply.main.slots).toStrictEqual({
			state: floats,
			weights: words,
		})
		expect(BACKWARD_PROGRAMS.skinnyTranspose.main.slots).toStrictEqual({
			state: floats,
			weights: words,
		})
		expect(BACKWARD_PROGRAMS.wideMultiply.main.slots).toStrictEqual({
			state: floats,
			weights: words,
		})
		expect(BACKWARD_PROGRAMS.wideMultiplyQ8_0.main.slots).toStrictEqual({
			state: floats,
			weights: words,
			scales: words,
		})
		expect(BACKWARD_PROGRAMS.tallMultiply.main.slots).toStrictEqual({
			state: floats,
			weights: words,
		})
		expect(BACKWARD_PROGRAMS.tallTranspose.main.slots).toStrictEqual({
			state: floats,
			weights: words,
		})
		expect(BACKWARD_PROGRAMS.tallTransposeQ8_0.main.slots).toStrictEqual({
			state: floats,
			weights: words,
			scales: words,
		})
		expect(BACKWARD_PROGRAMS.wideOuter.main.slots).toStrictEqual({
			state: { access: 'read', element: 'f32' },
			outGrad: floats,
		})
		const readFloats = { access: 'read', element: 'f32' }
		expect(BACKWARD_PROGRAMS.attendBwd.fwdStats.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.fwdStatsFast.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.fwdStatsFast64.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.prepDelta.slots).toStrictEqual({
			state: floats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.prepDeltaFast.slots).toStrictEqual({
			state: floats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdQ.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdQFast.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdQFast64.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdKV.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
			layerGrad: floats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdKVFast.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
			layerGrad: floats,
		})
		expect(BACKWARD_PROGRAMS.attendBwd.bwdKVFast64.slots).toStrictEqual({
			state: floats,
			layerKV: readFloats,
			layerGrad: floats,
		})
	})

	it.for(EXTENSIONS)(
		'renders all 60 backward programs under $label with no leftover legacy syntax and no duplicate workgroup variable',
		({ extensions }) => {
			const leftovers = BACKWARD.filter((program) =>
				/place\(invocation\)|invocation\.workgroup_id|(?:^|[^.\w])partials\[/u.test(
					renderWGSLProgram(program, { extensions }),
				),
			).map((program) => program.name)
			expect(leftovers).toStrictEqual([])
			const duplicated = BACKWARD.filter((program) => {
				const names = [
					...renderWGSLProgram(program, { extensions }).matchAll(/\bvar<workgroup>\s+(\w+)/gu),
				].map((match) => match[1])
				return new Set(names).size !== names.length
			}).map((program) => program.name)
			expect(duplicated).toStrictEqual([])
		},
	)

	it.for(['lossStrip', 'lossCache', 'attendBwd'])(
		'emits no subgroupAdd from any %s program and keeps its exact tree sum under both extensions',
		(module) => {
			const programs = BACKWARD_MODULES.get(module) ?? []
			expect(programs.length).toBeGreaterThan(0)
			expect(
				programs
					.filter((program) => renderWGSLProgram(program, BOTH).includes('subgroupAdd'))
					.map((program) => program.name),
			).toStrictEqual([])
			const summers = programs.filter((program) => program.entry.source.includes('sumTree('))
			expect(summers.length).toBeGreaterThan(0)
			expect(
				summers.every((program) => {
					const source = renderWGSLProgram(program, BOTH)
					return source.includes('sumTreeShared') && !source.includes('sumShared[')
				}),
			).toBe(true)
		},
	)

	it.for(['lossStrip', 'lossCache'])(
		'emits subgroupMax from the %s entry that calls peakPartials',
		(module) => {
			const programs = BACKWARD_MODULES.get(module) ?? []
			const callers = programs.filter((program) => program.entry.source.includes('peakPartials('))
			expect(callers.map((program) => program.name)).toStrictEqual([`${module}.stats`])
			expect(
				callers.every((program) => renderWGSLProgram(program, BOTH).includes('subgroupMax')),
			).toBe(true)
		},
	)

	it.for([
		{ module: 'normBwd', callers: ['normBwd.dx'] },
		{ module: 'unitBwd', callers: ['unitBwd.main'] },
		{ module: 'deltaRecurBwd', callers: ['deltaRecurBwd.wyBwdLogSuffix'] },
		{ module: 'mixtureBwd', callers: ['mixtureBwd.combine'] },
	])('emits subgroupAdd from the $module entries that call sumPartials', ({ module, callers }) => {
		const programs = BACKWARD_MODULES.get(module) ?? []
		const summers = programs.filter((program) => program.entry.source.includes('sumPartials('))
		expect(summers.map((program) => program.name)).toStrictEqual(callers)
		expect(
			summers.every((program) => renderWGSLProgram(program, BOTH).includes('subgroupAdd')),
		).toBe(true)
	})

	it('omits subgroupAdd and subgroupMax from every program under neither extension', () => {
		const off = { extensions: { f16: false, subgroups: false } }
		expect(
			BACKWARD.filter((program) => /subgroup(Add|Max)/u.test(renderWGSLProgram(program, off))).map(
				(program) => program.name,
			),
		).toStrictEqual([])
	})

	it('mirrors the multiply and transpose shapes in the skinny programs and renders them without subgroups', () => {
		expect(BACKWARD_SHAPES.skinnyMultiply.members).toStrictEqual(PASS_SHAPES.multiply.members)
		expect(BACKWARD_SHAPES.skinnyTranspose.members).toStrictEqual(PASS_SHAPES.transpose.members)
		const { skinnyMultiply, skinnyTranspose } = BACKWARD_PROGRAMS
		const programs = [skinnyMultiply.main, skinnyTranspose.main]
		const sources = programs.map((program) => renderWGSLProgram(program, BOTH))
		const features = sources.map((source) => /subgroup[A-Z]|sumPartials|\bf16\b/u.test(source))
		const barriers = sources.map((source) => source.split('workgroupBarrier()').length - 1)
		const parts = sources.map((source) => source.includes('parts: array<f32, 1024>'))
		expect(features).toStrictEqual([false, false])
		expect(barriers).toStrictEqual([1, 1])
		expect(parts).toStrictEqual([true, true])
	})

	it('omits enable f16 from pure-f32 vec4 GEMM and fast attendBwd programs', () => {
		const pureF32 = [
			FORWARD_PROGRAMS.outer.tile,
			FORWARD_PROGRAMS.outer.tile128,
			BACKWARD_PROGRAMS.wideMultiply.main,
			BACKWARD_PROGRAMS.wideMultiplyQ8_0.main,
			BACKWARD_PROGRAMS.tallMultiply.main,
			BACKWARD_PROGRAMS.tallTranspose.main,
			BACKWARD_PROGRAMS.tallTransposeQ8_0.main,
			BACKWARD_PROGRAMS.wideOuter.main,
			BACKWARD_PROGRAMS.swigluBwd.fast,
			BACKWARD_PROGRAMS.gateFast.main,
			BACKWARD_PROGRAMS.rotateBatch.main,
			BACKWARD_PROGRAMS.rotateBatch.inverse,
			BACKWARD_PROGRAMS.attendBwd.fwdStatsFast,
			BACKWARD_PROGRAMS.attendBwd.fwdStatsFast64,
			BACKWARD_PROGRAMS.attendBwd.prepDeltaFast,
			BACKWARD_PROGRAMS.attendBwd.bwdQFast,
			BACKWARD_PROGRAMS.attendBwd.bwdQFast64,
			BACKWARD_PROGRAMS.attendBwd.bwdKVFast,
			BACKWARD_PROGRAMS.attendBwd.bwdKVFast64,
		]
		expect(
			pureF32
				.filter((program) => renderWGSLProgram(program, BOTH).includes('enable f16;'))
				.map((program) => program.name),
		).toStrictEqual([])
	})

	it('bounds workgroup storage at <= 16384 bytes and emits subgroupShuffleXor + shared fallback for Fast64', () => {
		const elemBytes: Record<string, number> = {
			f32: 4,
			u32: 4,
			i32: 4,
			f16: 2,
			vec2f: 8,
			'vec2<f32>': 8,
			vec4f: 16,
			'vec4<f32>': 16,
		}
		const targetPrograms = [
			BACKWARD_PROGRAMS.attendBwd.fwdStatsFast64,
			BACKWARD_PROGRAMS.attendBwd.bwdQFast64,
			BACKWARD_PROGRAMS.attendBwd.bwdKVFast64,
			BACKWARD_PROGRAMS.wideMultiplyQ8_0.main,
			BACKWARD_PROGRAMS.tallTransposeQ8_0.main,
		]
		const totals = targetPrograms.flatMap((program) =>
			[BOTH, NEITHER_EXT].map((opts) => {
				const source = renderWGSLProgram(program, opts)
				return [
					...source.matchAll(
						/\bvar<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]+>)?)\s*,\s*(\d+)u?\s*>/gu,
					),
				].reduce((sum, match) => {
					const width = elemBytes[match[1]?.trim() ?? ''] ?? 0
					const count = Number(match[2] ?? 0)
					expect(width).toBeGreaterThan(0)
					return sum + width * count
				}, 0)
			}),
		)
		expect(totals.every((total) => total <= 16_384)).toBe(true)
		for (const program of [
			BACKWARD_PROGRAMS.attendBwd.fwdStatsFast64,
			BACKWARD_PROGRAMS.attendBwd.bwdQFast64,
			BACKWARD_PROGRAMS.attendBwd.bwdKVFast64,
		]) {
			const withSubgroups = renderWGSLProgram(program, BOTH)
			expect(withSubgroups).toContain('subgroupShuffleXor(')
			expect(withSubgroups).not.toContain('subgroupAdd(')
			const fallback = renderWGSLProgram(program, NEITHER_EXT)
			expect(fallback).toContain('reduceD4Vec4Shared')
			expect(fallback).not.toContain('subgroup')
		}
		for (const program of [
			BACKWARD_PROGRAMS.wideMultiplyQ8_0.main,
			BACKWARD_PROGRAMS.tallTransposeQ8_0.main,
		]) {
			const rendered = renderWGSLProgram(program, NEITHER_EXT)
			expect(rendered).toContain('unpackSignedBytes(')
			expect(rendered).toContain('readScale(')
			expect(rendered).toContain('fn readByte(')
		}
	})

	it('links WGSL_COMPENSATED and WGSL_EFT precision primitives into reduction and recurrence kernels', () => {
		const compensated = [
			BACKWARD_PROGRAMS.lossStrip.finalize,
			FORWARD_PROGRAMS.adamw.norm,
			FORWARD_PROGRAMS.adamw.reduce,
			FORWARD_PROGRAMS.adamw.count,
			FORWARD_PROGRAMS.adamw.tally,
			BACKWARD_PROGRAMS.deltaRecurBwd.wyProjB,
			BACKWARD_PROGRAMS.deltaRecurBwd.wyFwdState,
		]
		for (const program of compensated) {
			const rendered = renderWGSLProgram(program, BOTH)
			expect(rendered).toContain('pushCompensatedSum(')
			expect(rendered).not.toContain('enable f16;')
		}
		const prepDelta = renderWGSLProgram(BACKWARD_PROGRAMS.attendBwd.prepDeltaFast, BOTH)
		expect(prepDelta).toContain('computeExactProduct(')
		expect(prepDelta).not.toContain('enable f16;')
		expect(prepDelta).not.toContain('subgroupAdd(')
		expect(BACKWARD_PROGRAMS.attendBwd.fwdStatsFast.entry.size).toStrictEqual([128, 1, 1])
		expect(BACKWARD_PROGRAMS.attendBwd.bwdQFast.entry.size).toStrictEqual([128, 1, 1])
		const fwdFast = renderWGSLProgram(BACKWARD_PROGRAMS.attendBwd.fwdStatsFast, BOTH)
		expect(fwdFast).toContain('let rowsPerWg = 128u;')
	})

	it('links each deltaDecayBwd program to WGSL_MATH once', () => {
		const sources = Object.values(BACKWARD_PROGRAMS.deltaDecayBwd).map((program) =>
			renderWGSLProgram(program, BOTH),
		)
		expect(sources).toHaveLength(2)
		expect(sources.every((source) => source.split('fn computeLogOnePlus(').length === 2)).toBe(true)
		expect(sources.every((source) => source.split('fn computeSoftplus(').length === 2)).toBe(true)
	})
})

const DIFFUSER_FORMATS: readonly GGUFFormat[] = [
	'F32',
	'F16',
	'Q5_0',
	'Q8_0',
	'Q4_K',
	'Q6_K',
	'BF16',
]

const DIFFUSER_NON_CONV: ReadonlyArray<Exclude<DiffuserProgram, 'conv'>> = DIFFUSER_PROGRAMS.filter(
	(program): program is Exclude<DiffuserProgram, 'conv'> => program !== 'conv',
)

const DIFFUSER_ALL_SHADERS: readonly WGSLProgram[] = [
	...DIFFUSER_NON_CONV.map((name) => DIFFUSER_SHADERS[name]),
	...DIFFUSER_FORMATS.map((format) => DIFFUSER_SHADERS.conv[format]),
]

const DIFFUSER_SHAPE_FIELDS: ReadonlyArray<{
	readonly program: DiffuserProgram
	readonly fields: ReadonlyArray<readonly [string, 'u32' | 'f32']>
}> = [
	{
		program: 'groupnorm',
		fields: [
			['source', 'u32'],
			['destination', 'u32'],
			['gain', 'u32'],
			['bias', 'u32'],
			['spatial', 'u32'],
			['channels', 'u32'],
			['groups', 'u32'],
			['paramOffset', 'u32'],
			['gainFormat', 'u32'],
			['biasFormat', 'u32'],
			['affine', 'u32'],
			['epsilon', 'f32'],
		],
	},
	{
		program: 'silu',
		fields: [
			['offset', 'u32'],
			['length', 'u32'],
		],
	},
	{
		program: 'relu',
		fields: [
			['offset', 'u32'],
			['length', 'u32'],
		],
	},
	{
		program: 'geglu',
		fields: [
			['source', 'u32'],
			['destination', 'u32'],
			['count', 'u32'],
			['width', 'u32'],
		],
	},
	{
		program: 'quickgelu',
		fields: [
			['offset', 'u32'],
			['length', 'u32'],
		],
	},
	{
		program: 'gelu',
		fields: [
			['offset', 'u32'],
			['length', 'u32'],
		],
	},
	{
		program: 'layernorm',
		fields: [
			['source', 'u32'],
			['destination', 'u32'],
			['gain', 'u32'],
			['bias', 'u32'],
			['count', 'u32'],
			['width', 'u32'],
			['gainFormat', 'u32'],
			['biasFormat', 'u32'],
			['affine', 'u32'],
			['epsilon', 'f32'],
		],
	},
	{
		program: 'bias',
		fields: [
			['destination', 'u32'],
			['bias', 'u32'],
			['biasOffset', 'u32'],
			['width', 'u32'],
			['count', 'u32'],
			['format', 'u32'],
		],
	},
	{
		program: 'add',
		fields: [
			['source', 'u32'],
			['destination', 'u32'],
			['sourceStride', 'u32'],
			['destinationStride', 'u32'],
			['sourceOffset', 'u32'],
			['destinationOffset', 'u32'],
			['width', 'u32'],
			['count', 'u32'],
			['sourceScale', 'f32'],
			['destinationScale', 'f32'],
		],
	},
	{
		program: 'upsample',
		fields: [
			['source', 'u32'],
			['destination', 'u32'],
			['inHeight', 'u32'],
			['inWidth', 'u32'],
			['sourceStride', 'u32'],
			['sourceOffset', 'u32'],
			['destinationStride', 'u32'],
			['destinationOffset', 'u32'],
			['channels', 'u32'],
		],
	},
	{
		program: 'conv',
		fields: [
			['weights', 'u32'],
			['columns', 'u32'],
			['rows', 'u32'],
			['rowOffset', 'u32'],
			['source', 'u32'],
			['destination', 'u32'],
			['inHeight', 'u32'],
			['inWidth', 'u32'],
			['inChannels', 'u32'],
			['inChannelOffset', 'u32'],
			['fullInChannels', 'u32'],
			['outHeight', 'u32'],
			['outWidth', 'u32'],
			['outStride', 'u32'],
			['kernelHeight', 'u32'],
			['kernelWidth', 'u32'],
			['strideY', 'u32'],
			['strideX', 'u32'],
			['padY', 'u32'],
			['padX', 'u32'],
			['accumulate', 'u32'],
		],
	},
	{
		program: 'attend',
		fields: [
			['queries', 'u32'],
			['keys', 'u32'],
			['values', 'u32'],
			['destination', 'u32'],
			['queriesStride', 'u32'],
			['keysStride', 'u32'],
			['valuesStride', 'u32'],
			['destinationStride', 'u32'],
			['queryCount', 'u32'],
			['keyCount', 'u32'],
			['heads', 'u32'],
			['head', 'u32'],
			['causal', 'u32'],
			['scale', 'f32'],
		],
	},
	{
		program: 'step',
		fields: [
			['latent', 'u32'],
			['prediction', 'u32'],
			['length', 'u32'],
			['seed', 'u32'],
			['step', 'u32'],
			['clamp', 'u32'],
			['state', 'f32'],
			['output', 'f32'],
			['noise', 'f32'],
			['shift', 'f32'],
		],
	},
	{
		program: 'noise',
		fields: [
			['destination', 'u32'],
			['length', 'u32'],
			['seed', 'u32'],
			['step', 'u32'],
			['scale', 'f32'],
		],
	},
	{
		program: 'blend',
		fields: [
			['latent', 'u32'],
			['reference', 'u32'],
			['mask', 'u32'],
			['spatial', 'u32'],
			['channels', 'u32'],
			['seed', 'u32'],
			['step', 'u32'],
			['state', 'f32'],
			['noise', 'f32'],
		],
	},
]

describe('DIFFUSER_SHADERS', () => {
	it('fixes diffusion scalar bounds, default strength, adapter targets, attention head limit, and independent Philox noise stream constants', () => {
		expect(DIFFUSER_ALIGNMENT).toBe(32)
		expect(DIFFUSER_STRIP_LIMIT).toBe(16 * 1024 * 1024)
		expect(DIFFUSER_BAND_ROWS).toBe(64)
		expect(DIFFUSER_HEAD_LIMIT).toBe(512)
		expect(DIFFUSER_HEAD_LIMIT % PASS_WORKGROUP).toBe(0)
		expect(DIFFUSER_STRENGTH).toBe(0.8)
		expect(Object.isFrozen(DIFFUSER_ADAPTER_TARGETS)).toBe(true)
		expect([...DIFFUSER_ADAPTER_TARGETS]).toStrictEqual(['clip', 'unet'])
		expect(DIFFUSER_NOISE_KEY).toBe(0x9e37_79b9)
		expect(DIFFUSER_NOISE_STREAM).toBe(0)
		expect(DIFFUSER_STEP_STREAM).toBe(1)
		expect(DIFFUSER_NOISE_STREAM).not.toBe(DIFFUSER_STEP_STREAM)
	})

	it('freezes DIFFUSER_SHAPES, DIFFUSER_FRAGMENTS, DIFFUSER_SHADERS, and conv format map across all 15 DIFFUSER_PROGRAMS and 7 GGUF formats', () => {
		expect(Object.isFrozen(DIFFUSER_SHAPES)).toBe(true)
		expect(Object.isFrozen(DIFFUSER_FRAGMENTS)).toBe(true)
		expect(Object.isFrozen(DIFFUSER_SHADERS)).toBe(true)
		expect(Object.isFrozen(DIFFUSER_SHADERS.conv)).toBe(true)
		expect(Object.keys(GGUF_FORMATS).toSorted()).toStrictEqual([...DIFFUSER_FORMATS].toSorted())
		expect(Object.keys(DIFFUSER_SHAPES).toSorted()).toStrictEqual([...DIFFUSER_PROGRAMS].toSorted())
		expect(Object.keys(DIFFUSER_SHADERS).toSorted()).toStrictEqual(
			[...DIFFUSER_PROGRAMS].toSorted(),
		)
		expect(Object.keys(DIFFUSER_SHADERS.conv).toSorted()).toStrictEqual(
			[...DIFFUSER_FORMATS].toSorted(),
		)
		expect(DIFFUSER_ALL_SHADERS).toHaveLength(21)
		expect(new Set(DIFFUSER_ALL_SHADERS.map((program) => program.name)).size).toBe(21)
	})

	it.for(DIFFUSER_SHAPE_FIELDS)(
		'lays out $program uniform struct fields in 4-byte aligned order and binds them to matching shader programs',
		({ program, fields }) => {
			const struct = DIFFUSER_SHAPES[program]
			expect(struct.name).toBe('Shape')
			expect(struct.size).toBe(fields.length * 4)
			expect(struct.members).toStrictEqual(
				fields.map(([name, element], word) => ({
					name,
					element,
					word,
				})),
			)
			expect(Object.values(struct.offsets)).toStrictEqual(fields.map((_, word) => word * 4))
			const bound: readonly WGSLProgram[] =
				program === 'conv'
					? DIFFUSER_FORMATS.map((format) => DIFFUSER_SHADERS.conv[format])
					: [DIFFUSER_SHADERS[program]]
			expect(
				bound.every((entry) => entry.uniform.name === 'shape' && entry.uniform.struct === struct),
			).toBe(true)
		},
	)

	it.for(EXTENSIONS)(
		'renders all 21 diffusion shaders under $label with zero enable f16 directives, zero duplicate workgroup variables, and zero legacy syntax',
		({ extensions }) => {
			const sources: ReadonlyArray<readonly [name: string, source: string]> =
				DIFFUSER_ALL_SHADERS.map(
					(program) => [program.name, renderWGSLProgram(program, { extensions })] as const,
				)
			expect(
				sources.filter(([, source]) => source.includes('enable f16;')).map(([name]) => name),
			).toStrictEqual([])
			expect(
				sources
					.filter(([, source]) =>
						/place\(invocation\)|invocation\.workgroup_id|(?:^|[^.\w])partials\[/u.test(source),
					)
					.map(([name]) => name),
			).toStrictEqual([])
			expect(
				sources
					.filter(([, source]) => {
						const names = [...source.matchAll(/\bvar<workgroup>\s+(\w+)/gu)].map(
							(match) => match[1],
						)
						return new Set(names).size !== names.length
					})
					.map(([name]) => name),
			).toStrictEqual([])
		},
	)

	it('keeps exactly one read_write slot per shader so GraphicsDiffuser obeys Dawn no-aliasing rules', () => {
		const violations = DIFFUSER_ALL_SHADERS.filter((program) => {
			const writable = Object.values(program.slots).filter((slot) => slot.access === 'read_write')
			return writable.length !== 1
		}).map((program) => program.name)
		expect(violations).toStrictEqual([])
	})

	it('declares attend at PASS_WORKGROUP with DIFFUSER_HEAD_LIMIT staging and four disjoint storage slots', () => {
		const program = DIFFUSER_SHADERS.attend
		expect(program.entry.size).toStrictEqual([PASS_WORKGROUP, 1, 1])
		expect(program.slots).toStrictEqual({
			queries: { access: 'read', element: 'f32' },
			keys: { access: 'read', element: 'f32' },
			values: { access: 'read', element: 'f32' },
			destination: { access: 'read_write', element: 'f32' },
		})
		expect(program.fragments.map((fragment) => fragment.name)).toStrictEqual([
			'readPlace',
			'peakPartials',
			'sumPartials',
			'diffuserAttention',
		])
		const source = renderWGSLProgram(program, NEITHER)
		expect(source).toContain(`qShared: array<f32, ${DIFFUSER_HEAD_LIMIT}>`)
		expect(source).toContain(`acc: array<f32, ${DIFFUSER_HEAD_LIMIT / PASS_WORKGROUP}>`)
	})

	it.for([
		{ format: 'F32' as const, fragment: 'readerF32' },
		{ format: 'F16' as const, fragment: 'diffuserReaderF16' },
		{ format: 'BF16' as const, fragment: 'readerBF16' },
		{ format: 'Q8_0' as const, fragment: 'diffuserReaderQ8_0' },
		{ format: 'Q5_0' as const, fragment: 'readerQ5_0' },
		{ format: 'Q4_K' as const, fragment: 'readerQ4_K' },
		{ format: 'Q6_K' as const, fragment: 'readerQ6_K' },
	])(
		'binds conv.$format to source, destination, and weights with no scales slot and links $fragment',
		({ format, fragment }) => {
			const program = DIFFUSER_SHADERS.conv[format]
			expect(program.entry.size).toStrictEqual([256, 1, 1])
			expect(program.slots).toStrictEqual({
				source: { access: 'read', element: 'f32' },
				destination: { access: 'read_write', element: 'f32' },
				weights: { access: 'read', element: 'u32' },
			})
			expect(program.fragments.map((item) => item.name)).toContain(fragment)
			expect(program.fragments.map((item) => item.name)).toContain('diffuserConvTile')
		},
	)

	it('links groupnorm and layernorm to compensated exact butterfly reductions with zero subgroupAdd', () => {
		expect(DIFFUSER_SHADERS.groupnorm.entry.size).toStrictEqual([256, 1, 1])
		expect(DIFFUSER_SHADERS.layernorm.entry.size).toStrictEqual([64, 1, 1])
		expect(DIFFUSER_SHADERS.groupnorm.fragments.map((item) => item.name)).toContain(
			'reduceDiffuserCompensated',
		)
		expect(DIFFUSER_SHADERS.layernorm.fragments.map((item) => item.name)).toContain(
			'reduceDiffuserSum',
		)
		const gnSubgroups = renderWGSLProgram(DIFFUSER_SHADERS.groupnorm, BOTH)
		const lnSubgroups = renderWGSLProgram(DIFFUSER_SHADERS.layernorm, BOTH)
		expect(gnSubgroups).toContain('subgroupShuffleXor(')
		expect(gnSubgroups).not.toContain('subgroupAdd(')
		expect(lnSubgroups).toContain('subgroupShuffleXor(')
		expect(lnSubgroups).not.toContain('subgroupAdd(')
		expect(renderWGSLProgram(DIFFUSER_SHADERS.groupnorm, NEITHER)).not.toContain('subgroup')
		expect(renderWGSLProgram(DIFFUSER_SHADERS.layernorm, NEITHER)).not.toContain('subgroup')
	})

	it('links activation, parameter, and distinct Philox random stream fragments to their expected shaders', () => {
		expect(DIFFUSER_SHADERS.silu.fragments.map((item) => item.name)).toContain('math')
		expect(DIFFUSER_SHADERS.quickgelu.fragments.map((item) => item.name)).toContain('math')
		expect(DIFFUSER_SHADERS.gelu.fragments.map((item) => item.name)).toContain('special')
		expect(DIFFUSER_SHADERS.geglu.fragments.map((item) => item.name)).toContain('special')
		expect(DIFFUSER_SHADERS.bias.fragments.map((item) => item.name)).toContain('diffuserParam')
		expect(DIFFUSER_SHADERS.noise.fragments.map((item) => item.name)).toContain('random')
		expect(DIFFUSER_SHADERS.step.fragments.map((item) => item.name)).toContain('random')
		expect(DIFFUSER_SHADERS.blend.fragments.map((item) => item.name)).toContain('random')
		const noiseSource = renderWGSLProgram(DIFFUSER_SHADERS.noise, NEITHER)
		const stepSource = renderWGSLProgram(DIFFUSER_SHADERS.step, NEITHER)
		const blendSource = renderWGSLProgram(DIFFUSER_SHADERS.blend, NEITHER)
		expect(noiseSource).toContain(`vec4u(block, shape.step, ${DIFFUSER_NOISE_STREAM}u, 0u)`)
		expect(stepSource).toContain(`vec4u(block, shape.step, ${DIFFUSER_STEP_STREAM}u, 0u)`)
		expect(blendSource).toContain(`vec4u(block, shape.step, ${DIFFUSER_NOISE_STREAM}u, 0u)`)
		expect(noiseSource).toContain(`0x${DIFFUSER_NOISE_KEY.toString(16)}u`)
		expect(stepSource).toContain(`0x${DIFFUSER_NOISE_KEY.toString(16)}u`)
		expect(blendSource).toContain(`0x${DIFFUSER_NOISE_KEY.toString(16)}u`)
	})
})

describe('SAFETENSORS_BYTES', () => {
	it('maps every Hugging Face safetensors wire dtype to its byte width and stays frozen', () => {
		expect(Object.isFrozen(SAFETENSORS_BYTES)).toBe(true)
		expect(SAFETENSORS_BYTES).toStrictEqual({
			BOOL: 1,
			U8: 1,
			I8: 1,
			F8_E4M3: 1,
			F8_E5M2: 1,
			I16: 2,
			U16: 2,
			F16: 2,
			BF16: 2,
			I32: 4,
			U32: 4,
			F32: 4,
			F64: 8,
			I64: 8,
			U64: 8,
		})
	})
})

describe('DIFFUSER_BUFFERS', () => {
	it('matches non-parameter PyTorch diffusion buffers and leaves real model parameters unmatched', () => {
		expect(Object.isFrozen(DIFFUSER_BUFFERS)).toBe(true)
		const matched = [
			'position_ids',
			'text_model.embeddings.position_ids',
			'cond_stage_model.transformer.text_model.embeddings.position_ids',
			'text_model.embeddings.token_type_ids',
			'encoder.attn_mask',
			'bn.num_batches_tracked',
			'model.logit_scale',
			'scale_factor',
			'model_ema.decay',
			'ddim_alphas',
			'ddim_sigmas',
			'betas',
			'alphas_cumprod',
			'alphas_cumprod_prev',
			'sqrt_alphas_cumprod',
			'sqrt_one_minus_alphas_cumprod',
			'log_one_minus_alphas_cumprod',
			'sqrt_recip_alphas_cumprod',
			'sqrt_recipm1_alphas_cumprod',
			'posterior_variance',
			'posterior_log_variance_clipped',
			'posterior_mean_coef1',
			'posterior_mean_coef2',
			'logvar',
		]
		const kept = [
			'text_model.embeddings.token_embedding.weight',
			'text_model.embeddings.position_embedding.weight',
			'conv_in.weight',
			'model.diffusion_model.input_blocks.0.0.weight',
			'decoder.layers.0.weight',
		]
		expect(
			matched.every((name) => DIFFUSER_BUFFERS.some((pattern) => name.search(pattern) !== -1)),
		).toBe(true)
		expect(
			kept.every((name) => DIFFUSER_BUFFERS.every((pattern) => name.search(pattern) === -1)),
		).toBe(true)
	})

	it('freezes PASS_FAST_MASKS tuples for every weight format', () => {
		expect(Object.isFrozen(PASS_FAST_MASKS)).toBe(true)
		expect(PASS_FAST_MASKS).toStrictEqual({
			F32: [3, 0, 0],
			BF16: [3, 0, 1],
			Q8_0: [3, 1, 31],
			Q5_0: [1, 0, 31],
			Q4_K: [3, 0, 255],
			Q6_K: [1, 0, 255],
		})
		for (const tuple of Object.values(PASS_FAST_MASKS)) {
			expect(Object.isFrozen(tuple)).toBe(true)
		}
	})
})

describe('WGSL_RESERVED_WORDS', () => {
	it('never declares W3C WGSL keywords or reserved words in any rendered forward or backward program', () => {
		const legalBuiltins = new Set(['step', 'sign', 'dot'])
		const reserved = new Set(WGSL_RESERVED_WORDS.filter((word) => !legalBuiltins.has(word)))
		const pattern = /\b(?:let|var|const|fn)\s+([A-Za-z_][A-Za-z0-9_]*)\b/g
		const addressed = /\bvar\s*<[^>]+>\s+([A-Za-z_][A-Za-z0-9_]*)\b/g
		const functionList = /\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(((?:[^()]|\([^()]*\))*)\)/g
		const attribute = /@[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?/g
		const parameter = /([A-Za-z_][A-Za-z0-9_]*)\s*:/g
		const familyGroups = Object.values(FORWARD_FAMILIES).flatMap(
			(byFormat): ReadonlyArray<Record<string, WGSLProgram>> => Object.values(byFormat),
		)
		const groups: ReadonlyArray<Record<string, WGSLProgram>> = [
			...Object.values(FORWARD_PROGRAMS),
			...Object.values(BACKWARD_PROGRAMS),
			...familyGroups,
		]
		const programs = groups.flatMap((group) => Object.values(group))
		const configs = [
			{ label: 'base', extensions: { f16: false, subgroups: false } },
			{ label: 'ext', extensions: { f16: true, subgroups: true } },
		] as const
		const violations = programs.flatMap((program) =>
			configs.flatMap((config) => {
				const source = renderWGSLProgram(program, {
					extensions: config.extensions,
				})
				const declared = [...source.matchAll(pattern), ...source.matchAll(addressed)].map(
					(match) => match[1],
				)
				const parameters = [...source.matchAll(functionList)].flatMap((head) =>
					[...(head[1] ?? '').replace(attribute, '').matchAll(parameter)].map((match) => match[1]),
				)
				return [...declared, ...parameters].flatMap((identifier) =>
					identifier !== undefined && reserved.has(identifier)
						? [`${program.name}(${config.label}): ${identifier}`]
						: [],
				)
			}),
		)
		expect(violations).toStrictEqual([])
	})
})
