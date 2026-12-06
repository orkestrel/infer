import { captureError, requireValue } from '@orkestrel/test'
import { renderWGSLProgram } from '@orkestrel/wgsl'
import type { WGSLProgram, WGSLStruct } from '@orkestrel/wgsl'
import {
	BACKWARD_PROGRAMS,
	BACKWARD_SHAPES,
	buildPassBuffers,
	buildPassValues,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	isInferError,
	PASS_PROGRAMS,
	PASS_SHAPES,
	resolvePassProgram,
} from '@src/core'
import type {
	BackwardPassProgram,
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

const FAMILIES: readonly PassFamily[] = ['multiply', 'transpose', 'embed', 'expert', 'expertGate']

const FAMILY_NAMES: readonly string[] = FAMILIES

const COUNTS: readonly number[] = [0, 3, 4, 31, 32, 100]

const WORDS: readonly number[] = Array.from({ length: 19 }, () => 0)

const EXTENSIONS = [
	{ label: 'neither extension', extensions: { f16: false, subgroups: false } },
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
	{ program: 'expert', word: 15, modes: [0, 1, 2] },
	{ program: 'expertGate', word: 18, modes: [0, 1] },
	{ program: 'rotate', word: 9, modes: [0, 1, 2] },
	{ program: 'lora', word: 0, modes: [0, 1] },
	{ program: 'select', word: 0, modes: [0, 1, 2, 3] },
	{ program: 'adamw', word: 0, modes: [0, 1, 2] },
	{ program: 'route', word: 12, modes: [0, 1, 2] },
	{ program: 'attend', word: 14, modes: [0, 1] },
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

const BUFFERS: readonly GPUBuffer[] = [
	Object.create(null),
	Object.create(null),
	Object.create(null),
]

describe('FORWARD_PROGRAMS', () => {
	it('counts 41 format-free programs and 84 family programs, 125 forward programs in all', () => {
		expect(FREE).toHaveLength(41)
		expect(FAMILY_PROGRAMS).toHaveLength(84)
		expect(PROGRAMS).toHaveLength(125)
		expect(new Set(PROGRAMS.map((program) => program.name)).size).toBe(125)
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
			['copy', ['main', 'slot']],
			['attend', ['main', 'slot', 'fast', 'slotFast']],
			['scale', ['main']],
			['add', ['main']],
			['gate', ['main']],
			['convolve', ['main', 'slot']],
			['unit', ['main']],
			['decay', ['main']],
			['recur', ['main', 'slot']],
			['pool', ['main']],
			['lora', ['project', 'accumulate']],
			['select', ['argmax1', 'argmax2', 'topk1', 'topk2']],
			['outer', ['main']],
			['adamw', ['norm', 'reduce', 'update']],
			['route', ['main', 'tally', 'combined']],
			['mixture', ['main']],
			['factor', ['main']],
			['addNorm', ['main']],
			['ropeCache', ['main']],
			['deltaPrep', ['main']],
			['deltaGateNorm', ['main']],
			['routeFused', ['main']],
		])
	})

	it('names each program after its pass program and entry, reads its uniform as shape over its pass struct, and sizes it 64 invocations but outer and routeFused at 256', () => {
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
		expect(readings).toHaveLength(41)
		expect(
			readings.map(([, entry, size, uniform, struct]) => [entry, size, uniform, struct]),
		).toStrictEqual(
			Object.entries<Readonly<Record<string, WGSLProgram>>>(FORWARD_PROGRAMS).flatMap(
				([program, entries]) =>
					Object.keys(entries).map(() => [
						'main',
						program === 'outer' || program === 'routeFused' ? [256, 1, 1] : [64, 1, 1],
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
		'renders all 125 forward programs under $label with no leftover legacy syntax and no duplicate workgroup variable',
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

	it('omits enable f16 from every F32 multiply and transpose program under both extensions', () => {
		const both = { extensions: { f16: true, subgroups: true } }
		const f32 = [
			...Object.values(FORWARD_FAMILIES.multiply.F32),
			...Object.values(FORWARD_FAMILIES.transpose.F32),
		]
		expect(f32).toHaveLength(8)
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
		])
		expect(tiles).toHaveLength(15)
		const extensions = { f16: true, subgroups: false }
		expect(
			tiles
				.filter((program) => !renderWGSLProgram(program, { extensions }).includes('enable f16;'))
				.map((program) => program.name),
		).toStrictEqual([])
		expect(
			tiles
				.filter((program) =>
					renderWGSLProgram(program, { extensions: { f16: false, subgroups: true } }).includes(
						'enable f16;',
					),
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
					renderWGSLProgram(program, { extensions: { f16: true, subgroups: true } }).includes(
						'subgroupAdd',
					),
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
			FORWARD_FAMILIES.expert.F32.fast,
			FORWARD_FAMILIES.expertGate.F32.fast,
			FORWARD_PROGRAMS.routeFused.main,
		]) {
			const rendered = renderWGSLProgram(program, sg)
			expect(rendered).toContain('sgSize == 32u')
			expect(rendered).toContain('subgroupAdd(')
		}
		expect(renderWGSLProgram(FORWARD_FAMILIES.expert.Q8_0.fast, sg)).not.toContain('readInputs')
	})
})

describe('resolvePassProgram', () => {
	it('covers every dispatch of the 30 pass programs', () => {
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
		expect(selection).toStrictEqual({ program: 'multiply', entry, format: 'Q8_0' })
	})

	it.for([
		{ count: 3, entry: 'decode' },
		{ count: 4, entry: 'tile32' },
		{ count: 100, entry: 'tile32' },
	])('selects the $entry entry of a transpose pass over $count rows', ({ count, entry }) => {
		const selection = resolvePassProgram({
			program: 'transpose',
			format: 'BF16',
			bindings: [],
			groups: GROUPS,
			parameters: WORDS.map((value, at) => (at === 8 ? count : value)),
		})
		expect(selection).toStrictEqual({ program: 'transpose', entry, format: 'BF16' })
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
			['main', 'gradient', 'fast'],
			['main', 'fast'],
			['main', 'inverse', 'shift'],
			['project', 'accumulate'],
			['argmax1', 'argmax2', 'topk1', 'topk2'],
			['norm', 'reduce', 'update'],
			['main', 'tally', 'combined'],
			['main', 'fast'],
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

	it.for(FAMILIES.map((program) => ({ program })))(
		'throws an ARGUMENT error when a $program pass names no weight format',
		({ program }) => {
			const fault = captureError(() =>
				resolvePassProgram({ program, bindings: [], groups: GROUPS, parameters: WORDS }),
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
		{ count: 2, program: FORWARD_PROGRAMS.rotate.main, slots: ['state', 'table'] },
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
						{ buffer: BUFFERS[at % BUFFERS.length], offset: 256 * at, size: 64 + at },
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
				Array.from({ length: bindings }, (): PassBinding => ({ buffer: 0, offset: 0, size: 64 })),
				BUFFERS,
			),
		)
		expect(isInferError(fault) && fault.code).toBe('ARGUMENT')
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
	{ module: 'lossStrip', fields: 10 },
	{ module: 'lossCache', fields: 14 },
	{ module: 'normBwd', fields: 10 },
	{ module: 'swigluBwd', fields: 5 },
	{ module: 'gateBwd', fields: 9 },
	{ module: 'attendBwd', fields: 18 },
	{ module: 'unitBwd', fields: 12 },
	{ module: 'convolveBwd', fields: 11 },
	{ module: 'deltaRecurBwd', fields: 21 },
	{ module: 'deltaDecayBwd', fields: 14 },
	{ module: 'scatterEmb', fields: 4 },
	{ module: 'scaleCopy', fields: 8 },
	{ module: 'mixtureBwd', fields: 19 },
]

const BOTH = { extensions: { f16: true, subgroups: true } }

describe('BACKWARD_PROGRAMS', () => {
	it('counts 39 distinct backward programs across 13 modules, each a 64-invocation workgroup', () => {
		expect(BACKWARD_MODULES.size).toBe(13)
		expect(BACKWARD).toHaveLength(39)
		expect(new Set(BACKWARD.map((program) => program.name)).size).toBe(39)
		expect(BACKWARD.map((program) => program.entry.size)).toStrictEqual(
			BACKWARD.map(() => [64, 1, 1]),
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
		expect(readings).toHaveLength(39)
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
			['swigluBwd', ['main']],
			['gateBwd', ['main']],
			['attendBwd', ['fwdStats', 'prepDelta', 'bwdQ', 'bwdKV']],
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
			['scaleCopy', ['main']],
			['mixtureBwd', ['combine', 'router', 'gather', 'outer']],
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
			cache: { access: 'read_write', element: 'u32' },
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
		expect(
			Object.values(BACKWARD_PROGRAMS.mixtureBwd).map((program) => program.slots),
		).toStrictEqual(
			Object.values(BACKWARD_PROGRAMS.mixtureBwd).map(() => ({
				state: { access: 'read_write', element: 'u32' },
				grads: floats,
			})),
		)
		expect(BACKWARD_PROGRAMS.swigluBwd.main.slots).toStrictEqual({ state: floats })
	})

	it.for(EXTENSIONS)(
		'renders all 39 backward programs under $label with no leftover legacy syntax and no duplicate workgroup variable',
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

	it('links each deltaDecayBwd program to WGSL_MATH once', () => {
		const sources = Object.values(BACKWARD_PROGRAMS.deltaDecayBwd).map((program) =>
			renderWGSLProgram(program, BOTH),
		)
		expect(sources).toHaveLength(2)
		expect(sources.every((source) => source.split('fn computeLogOnePlus(').length === 2)).toBe(true)
		expect(sources.every((source) => source.split('fn computeSoftplus(').length === 2)).toBe(true)
	})
})
