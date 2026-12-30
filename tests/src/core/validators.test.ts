import {
	ADAPTER_GROUPS,
	ADAPTER_SLOTS,
	ADAPTER_TARGETS,
	buildCompletion,
	checkProviderOptions,
	compileSchemaGrammar,
	isAbsent,
	isAdapterGroup,
	isAdapterOptions,
	isAdapterPair,
	isAdapterSlot,
	isAdapterTarget,
	isAdvanceResult,
	isArchitectureScales,
	isBaseImportSource,
	isBaseQuantizeInput,
	isByteSource,
	isCacheState,
	isCLIPTokenizer,
	isCompactDither,
	isDeltaSnapshot,
	isDeltaState,
	isDiffuser,
	isDiffuserAdapter,
	isDiffuserAdapterPair,
	isDiffuserAdapterTarget,
	isDiffuserLatent,
	isDiffuserSchedule,
	isDiffuserSource,
	isDiffuserTokenizerSource,
	isDrafter,
	isEncoder,
	isExpertPager,
	isMoEBlock,
	isSectionEntry,
	isPDFEncodePageOptions,
	isPDFEncodePagesOptions,
	isPDFExtractPagesOptions,
	isPDFJobPool,
	isPDFRenderImagesOptions,
	isQuantizationFormat,
	isQuantizationRecipe,
	isUnsharedFloat32Array,
	isForwardResult,
	isIntegerList,
	isLogitBias,
	isMaskInterface,
	isMaskState,
	isMinP,
	isOptimizerStep,
	isParameterReading,
	isParameterScale,
	isParameterState,
	isPositiveInteger,
	isPositiveNumber,
	isPrefillResult,
	isProseMaskState,
	isRoundResult,
	isSchemaGrammar,
	isSchemaMaskState,
	isSeed,
	isShiftOptions,
	isThinkOptions,
	isThinkUsage,
	isTokenSpan,
	isSpanMaskState,
	isStop,
	isTemperature,
	isThinkingReplay,
	isThreadProgram,
	isTopP,
	isTrainSectionPlan,
	KERNEL_PROGRAM,
	MemorySource,
	SEED_LIMIT,
	UTF8_ENCODER,
	isExecutorContext,
	isForwardFault,
	isForwardReply,
	isForwardRequest,
	isForwardSequence,
	isForwardSetup,
	isMatrixLayout,
	isPassBank,
	isTextRange,
	isWeightLayout,
} from '@src/core'
import { holds, isRecord } from '@orkestrel/contract'
import { captureError, createHostileValues } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	buildAdapterPair,
	buildTinyBase,
	createBackboneOptions,
	INVALID_TEST_MASKS,
	MALFORMED_PROGRAMS,
	SilentPager,
	SLOT_PROGRAM,
	stageNothing,
	TINY_ARCHITECTURE,
	VALID_TEST_MASK,
	verifyNothing,
} from '../../setup.js'

describe('validators', () => {
	it('recognizes absence as undefined or null only', () => {
		expect([undefined, null].every((value) => isAbsent(value))).toBe(true)
		expect([0, '', false, Number.NaN, {}].some((value) => isAbsent(value))).toBe(false)
	})

	it('recognizes positive safe integers', () => {
		expect([1, 576, Number.MAX_SAFE_INTEGER].every((value) => isPositiveInteger(value))).toBe(true)
		expect(
			[0, -0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53, '1', 1n].some((value) =>
				isPositiveInteger(value),
			),
		).toBe(false)
	})

	it('recognizes positive finite numbers', () => {
		expect([1e-5, 0.5, 100_000].every((value) => isPositiveNumber(value))).toBe(true)
		expect(
			[0, -0, -1e-5, Number.NaN, Number.POSITIVE_INFINITY, '1'].some((value) =>
				isPositiveNumber(value),
			),
		).toBe(false)
	})

	it('recognizes lists of non-negative safe integers', () => {
		expect(isIntegerList([])).toBe(true)
		expect(isIntegerList([0, 576, 49152])).toBe(true)
		expect(
			[[-1], [1.5], [2 ** 53], ['1'], [Number.NaN], 'x', {}].some((value) => isIntegerList(value)),
		).toBe(false)
	})

	it('recognizes a thread program record whose only member is a non-empty source', () => {
		expect(
			[KERNEL_PROGRAM, SLOT_PROGRAM, { source: ' ' }].every((value) => isThreadProgram(value)),
		).toBe(true)
		expect(MALFORMED_PROGRAMS.map(([value]) => isThreadProgram(value))).toStrictEqual(
			MALFORMED_PROGRAMS.map(() => false),
		)
	})

	it('stays total over malformed values', () => {
		const guards = [isAbsent, isPositiveInteger, isPositiveNumber, isIntegerList, isThreadProgram]
		for (const value of createHostileValues()) {
			expect(() => guards.map((guard) => guard(value))).not.toThrow()
		}
	})
})

describe('validators stochastic rounding guards', () => {
	it('recognizes a compact dither with safe integer seed, step, and tensor and an optional non-negative offset', () => {
		expect(
			[
				{ seed: 7, step: 10, tensor: 3 },
				{ seed: 0, step: 0, tensor: 0, offset: 0 },
				{ seed: -1, step: Number.MAX_SAFE_INTEGER, tensor: 2, offset: 64 },
			].every((value) => isCompactDither(value)),
		).toBe(true)
		expect(
			[
				{ seed: 7, step: 10, tensor: 3, offset: -1 },
				{ seed: 7, step: 10, tensor: 3, offset: 1.5 },
				{ seed: 1.5, step: 10, tensor: 3 },
				{ seed: 7, step: 2 ** 53, tensor: 3 },
				{ seed: 7, step: 10 },
				{ seed: '7', step: 10, tensor: 3 },
				null,
				7,
			].some((value) => isCompactDither(value)),
		).toBe(false)
	})

	it('recognizes a section plan whose stochastic switch is a boolean and whose seed lies from 0 to 2³² − 1', () => {
		expect(
			[
				{ blocks: 1, interval: 5, stochastic: true, seed: 0 },
				{ blocks: 1, interval: 5, stochastic: false, seed: SEED_LIMIT },
				{ blocks: 1, interval: 5, stochastic: true },
			].every((value) => isTrainSectionPlan(value)),
		).toBe(true)
		expect(
			[
				{ blocks: 1, interval: 5, stochastic: 'yes' },
				{ blocks: 1, interval: 5, stochastic: 1 },
				{ blocks: 1, interval: 5, seed: -1 },
				{ blocks: 1, interval: 5, seed: 2 ** 32 },
				{ blocks: 1, interval: 5, seed: 1.5 },
			].some((value) => isTrainSectionPlan(value)),
		).toBe(false)
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(() => [isCompactDither(value), isTrainSectionPlan(value)]).not.toThrow()
		}
	})
})

describe('validators sampler guards', () => {
	it('recognizes seeds from 0 to 2³² − 1', () => {
		expect([0, -0, 7, SEED_LIMIT].every((value) => isSeed(value))).toBe(true)
		expect(
			[-1, 0.5, 2 ** 32, Number.NaN, Number.POSITIVE_INFINITY, '7', 7n].some((value) =>
				isSeed(value),
			),
		).toBe(false)
	})

	it('recognizes temperatures as finite numbers of at least 0', () => {
		expect([0, -0, 0.8, 100, Number.MAX_VALUE].every((value) => isTemperature(value))).toBe(true)
		expect(
			[-1e-9, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY, Number.NaN, '1'].some((value) =>
				isTemperature(value),
			),
		).toBe(false)
	})

	it('recognizes top-p thresholds above 0 and at most 1', () => {
		expect([1, 0.9, Number.MIN_VALUE].every((value) => isTopP(value))).toBe(true)
		expect(
			[0, -0, 1.0000001, -0.5, Number.NaN, Number.POSITIVE_INFINITY, '0.9'].some((value) =>
				isTopP(value),
			),
		).toBe(false)
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(() => [isSeed, isTemperature, isTopP].map((guard) => guard(value))).not.toThrow()
		}
	})
})

describe('isStop', () => {
	it('recognizes strings of at least one character in well-formed UTF-16', () => {
		expect(['\nUser:', 'a', ' ', '\n\n', '😀', 'Done 😀'].every((value) => isStop(value))).toBe(
			true,
		)
	})

	it('refuses the empty string, a lone or reversed surrogate, and non-strings', () => {
		expect(
			[
				'',
				'\uD800',
				'\uDC00x',
				'User:\uD83D',
				'\uDE00\uD83D',
				5,
				null,
				undefined,
				['a'],
				{ length: 1 },
				new String('a'),
			].some((value) => isStop(value)),
		).toBe(false)
	})

	it('refuses exactly the stop strings buildCompletion and checkProviderOptions refuse', () => {
		const stops = ['\nUser:', '', '\uD800', ' ', '\uDE00\uD83D', '😀']
		expect(stops.map((stop) => isStop(stop))).toStrictEqual([true, false, false, true, false, true])
		expect(captureError(() => checkProviderOptions({ stop: stops }))).toMatchObject({
			code: 'ARGUMENT',
			context: { stop: [1, 2, 4] },
		})
		expect(
			stops.map((stop) =>
				captureError(() => buildCompletion(UTF8_ENCODER.encode('Done.'), [stop])),
			),
		).toMatchObject([
			undefined,
			{ code: 'ARGUMENT', context: { index: 0 } },
			{ code: 'ARGUMENT', context: { index: 0 } },
			undefined,
			{ code: 'ARGUMENT', context: { index: 0 } },
			undefined,
		])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(() => isStop(value)).not.toThrow()
		}
	})
})

describe('isUnsharedFloat32Array and forward guards', () => {
	it('recognizes a Float32Array over an ArrayBuffer of its own, and refuses one over shared memory or another array', () => {
		expect(isUnsharedFloat32Array(new Float32Array(4))).toBe(true)
		expect(isUnsharedFloat32Array(new Float32Array(new ArrayBuffer(16), 4, 2))).toBe(true)
		expect(
			[
				new Float32Array(new SharedArrayBuffer(16)),
				new Float64Array(4),
				[0.5],
				new Proxy(new Float32Array(4), {}),
				undefined,
			].some((value) => isUnsharedFloat32Array(value)),
		).toBe(false)
	})

	it('recognizes the forward results a seam returns, and refuses each with a member changed or added', () => {
		const row = new Float32Array(4)
		const state = { past: 2, windows: [row], matrices: [row] }
		expect(isDeltaState(state)).toBe(true)
		expect(isForwardResult({ states: [row], logits: [row] })).toBe(true)
		expect(isRoundResult({ states: [row], logits: [row] })).toBe(true)
		expect(isRoundResult({ states: [], logits: [], state })).toBe(true)
		expect(isPrefillResult({ states: [row], logits: new Float32Array(9) })).toBe(true)
		expect(isCacheState({ rows: 2, keys: [row], values: [row] })).toBe(true)
		expect(isCacheState({ rows: 2, keys: [], values: [], delta: state })).toBe(true)
		expect(
			[
				isDeltaState({ ...state, past: -1 }),
				isDeltaState({ ...state, windows: [[0]] }),
				isDeltaState({ ...state, extra: 1 }),
				isForwardResult({ states: [row] }),
				isForwardResult({ states: [], logits: [[0.5]] }),
				isRoundResult({ states: [], logits: [], state: undefined }),
				isRoundResult({ states: [], logits: [], state: { ...state, past: 0.5 } }),
				isPrefillResult({ states: [], logits: [row] }),
				isPrefillResult({ states: [], logits: new Float32Array(new SharedArrayBuffer(16)) }),
				isCacheState({ rows: 0, keys: [], values: [] }),
				isCacheState({ rows: 2, keys: [], values: [], delta: {} }),
				isCacheState({ rows: 2, keys: [], values: [], extra: 1 }),
			].some(Boolean),
		).toBe(false)
	})

	it('reads hostile values as no forward result, without throwing', () => {
		const guards = [
			isUnsharedFloat32Array,
			isDeltaState,
			isForwardResult,
			isRoundResult,
			isPrefillResult,
			isCacheState,
		]
		expect(createHostileValues().some((value) => guards.some((guard) => guard(value)))).toBe(false)
	})
})

describe('isAdapterGroup', () => {
	it('admits every ADAPTER_GROUPS member and refuses other values', () => {
		expect(ADAPTER_GROUPS.every((group) => isAdapterGroup(group))).toBe(true)
		expect(['vision', '', null, 1, {}].some((value) => isAdapterGroup(value))).toBe(false)
	})
})

describe('isAdapterSlot', () => {
	it('admits every ADAPTER_SLOTS member and refuses other values', () => {
		expect(ADAPTER_SLOTS.every((slot) => isAdapterSlot(slot))).toBe(true)
		expect(['norm', '', null, 0, []].some((value) => isAdapterSlot(value))).toBe(false)
	})
})

describe('isAdapterTarget', () => {
	it('admits every ADAPTER_TARGETS member and refuses other values', () => {
		expect(ADAPTER_TARGETS.every((target) => isAdapterTarget(target))).toBe(true)
		expect(['token_embd', 'output', '', null, 2].some((value) => isAdapterTarget(value))).toBe(
			false,
		)
	})
})

describe('isAdapterPair', () => {
	it('admits valid adapter pairs and refuses mismatched shapes, metadata, or non-finite weights', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		expect(isAdapterPair(pair)).toBe(true)
		const nonFinite = new Float32Array(pair.down)
		nonFinite[0] = Number.NaN
		expect(
			[
				{ ...pair, name: 'blk.1.attn_q.weight' },
				{ ...pair, group: 'delta' },
				{ ...pair, slot: 'key' },
				{ ...pair, down: new Float32Array(1) },
				{ ...pair, up: new Float32Array(1) },
				{ ...pair, down: nonFinite },
				{ ...pair, alpha: 0 },
				{ ...pair, extra: true },
				...createHostileValues(),
			].some((value) => isAdapterPair(value)),
		).toBe(false)
		const reads = { down: 0, up: 0 }
		const { down, up, ...rest } = pair
		expect(
			isAdapterPair({
				...rest,
				get down() {
					reads.down += 1
					return down
				},
				get up() {
					reads.up += 1
					return up
				},
			}),
		).toBe(true)
		expect(reads).toStrictEqual({ down: 1, up: 1 })
	})
})

describe('isAdapterOptions', () => {
	it('admits valid adapter options and refuses empty, duplicate, or invalid options', () => {
		const first = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const second = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k')
		const digest = 'a'.repeat(64)
		expect(isAdapterOptions({ digest, family: 'llama', alpha: 4, pairs: [first, second] })).toBe(
			true,
		)
		expect(
			isAdapterOptions({
				digest,
				family: 'llama',
				alpha: 4,
				base: 'b'.repeat(64),
				scale: 0.5,
				pairs: [first],
			}),
		).toBe(true)
		expect(
			[
				{ digest, family: 'llama', alpha: 4, pairs: [] },
				{ digest, family: 'llama', alpha: 4, pairs: [first, first] },
				{ digest: 'short', family: 'llama', alpha: 4, pairs: [first] },
				{ digest, family: 'unknown', alpha: 4, pairs: [first] },
				{ digest, family: 'llama', alpha: 0, pairs: [first] },
				{ digest, family: 'llama', alpha: 4, base: 'bad', pairs: [first] },
				{ digest, family: 'llama', alpha: 4, scale: Number.NaN, pairs: [first] },
				...createHostileValues(),
			].some((value) => isAdapterOptions(value)),
		).toBe(false)
	})
})

describe('isSchemaGrammar', () => {
	it('admits compiled schema grammars and refuses empty, out-of-range, or hostile values', () => {
		expect(isSchemaGrammar(compileSchemaGrammar({ type: 'boolean' }))).toBe(true)
		const open = compileSchemaGrammar({ type: 'object', properties: { gone: { not: {} } } })
		expect(open.nodes[open.root]).toMatchObject({ refused: ['gone'] })
		expect(isSchemaGrammar(open)).toBe(true)
		expect(
			[
				{ ...open, nodes: open.nodes.map((node) => ({ ...node, refused: 'gone' })) },
				{ root: 0, nodes: [] },
				{ root: 2, nodes: [{ form: 'boolean' }] },
				{ root: -1, nodes: [{ form: 'boolean' }] },
				{ root: 0, nodes: [{}] },
				...createHostileValues(),
			].some((value) => isSchemaGrammar(value)),
		).toBe(false)
	})
})

describe('isMaskState', () => {
	it('admits valid mask states and refuses malformed values', () => {
		expect(isMaskState({ key: 'done', accepted: true, free: false })).toBe(true)
		expect(isMaskState({ key: 'free', accepted: false, free: true })).toBe(true)
		expect(
			[
				{ key: 'done', accepted: true },
				{ key: 'done', accepted: 'true', free: false },
				{ key: 1, accepted: true, free: false },
				{ key: 'done', accepted: true, free: 'no' },
				...createHostileValues(),
			].some((value) => isMaskState(value)),
		).toBe(false)
	})
})

describe('isProseMaskState', () => {
	it('admits valid prose mask states and refuses malformed values', () => {
		expect(
			isProseMaskState({
				key: 'owed:0:0',
				accepted: false,
				free: false,
				phase: 'owed',
				depth: 0,
				quoted: false,
				tail: '',
			}),
		).toBe(true)
		expect(
			isProseMaskState({
				key: 'spent:0:0',
				accepted: true,
				free: false,
				phase: 'spent',
				depth: 0,
				quoted: false,
				tail: '',
			}),
		).toBe(true)
		expect(
			[
				{ key: 'owed', accepted: false, free: false },
				{
					key: 'owed:0:0',
					accepted: false,
					free: false,
					phase: 'bogus',
					depth: 0,
					quoted: false,
					tail: '',
				},
				{
					key: 'open:0:0',
					accepted: true,
					free: false,
					phase: 'open',
					depth: -1,
					quoted: false,
					tail: '',
				},
				{
					key: 'open:0:0',
					accepted: true,
					free: false,
					phase: 'open',
					depth: 0,
					quoted: 'no',
					tail: '',
				},
				{
					key: 'open:0:0',
					accepted: true,
					free: false,
					phase: 'open',
					depth: 0,
					quoted: false,
					tail: 123,
				},
				...createHostileValues(),
			].some((value) => isProseMaskState(value)),
		).toBe(false)
	})
})

describe('isSchemaMaskState', () => {
	it('admits valid schema mask states and refuses malformed values', () => {
		expect(isSchemaMaskState({ key: 'done', accepted: true, free: false, threads: [] })).toBe(true)
		expect(
			isSchemaMaskState({
				key: 'v0:0',
				accepted: false,
				free: false,
				threads: [{ key: 'v0:0', frames: [{ phase: 'value', node: 0, spaces: 0 }] }],
			}),
		).toBe(true)
		expect(
			[
				{ key: 'done', accepted: true, threads: [] },
				{ key: 'done', accepted: 'true', free: false, threads: [] },
				{ key: 1, accepted: true, free: false, threads: [] },
				{ key: 'done', accepted: true, free: false, threads: [{ key: 'a', frames: ['bad'] }] },
				...createHostileValues(),
			].some((value) => isSchemaMaskState(value)),
		).toBe(false)
	})
})

describe('isSpanMaskState', () => {
	it('admits valid free and inner span mask states and refuses malformed values', () => {
		expect(
			isSpanMaskState({
				key: 'free:0:0:1',
				accepted: false,
				free: true,
				phase: 'free',
				count: 0,
				matched: 0,
			}),
		).toBe(true)
		expect(
			isSpanMaskState({
				key: 'inner:root',
				accepted: true,
				free: false,
				phase: 'inner',
				count: 0,
				matched: 2,
				inner: { key: 'root', accepted: true, free: false, threads: [] },
			}),
		).toBe(true)
		expect(
			isSpanMaskState({
				key: 'concluding:2:1',
				accepted: false,
				free: false,
				phase: 'concluding',
				count: 2,
				position: 1,
			}),
		).toBe(true)
		expect(
			[
				{
					key: 'concluding:2:1',
					accepted: false,
					free: false,
					phase: 'concluding',
					count: 2,
					position: -1,
				},
				{
					key: 'concluding:2:1',
					accepted: false,
					free: false,
					phase: 'concluding',
					count: 2,
					matched: 1,
				},
				{ key: 'free:0:0:1', accepted: false, free: true, phase: 'free', count: -1, matched: 0 },
				{ key: 'free:0:0:1', accepted: false, free: true, phase: 'free', count: 1.5, matched: 0 },
				{
					key: 'free:0:0:1',
					accepted: false,
					free: true,
					phase: 'free',
					count: 0,
					matched: 0,
					extra: true,
				},
				{ key: 'inner:root', accepted: false, free: false, phase: 'inner', count: 0, matched: 1 },
				{
					key: 'inner:root',
					accepted: false,
					free: false,
					phase: 'inner',
					count: 0,
					matched: 1,
					inner: { key: 'root', accepted: 'yes', free: false },
				},
				...createHostileValues(),
			].some((value) => isSpanMaskState(value)),
		).toBe(false)
	})
})

describe('isMaskInterface', () => {
	it('admits mask interfaces exposing clear, mask, advance, and optional force and refuses incomplete values', () => {
		expect(isMaskInterface(VALID_TEST_MASK)).toBe(true)
		expect(isMaskInterface({ ...VALID_TEST_MASK, force: () => undefined })).toBe(true)
		expect(
			[
				...INVALID_TEST_MASKS,
				{ ...VALID_TEST_MASK, force: 'not-a-function' },
				...createHostileValues(),
			].some((value) => isMaskInterface(value)),
		).toBe(false)
	})
})

describe('isMinP', () => {
	it('admits finite numbers from 0 through 1 and refuses out-of-range or non-numeric values', () => {
		expect([0, 0.05, 0.5, 1].every((value) => isMinP(value))).toBe(true)
		expect(
			[
				-0.01,
				1.01,
				Number.NaN,
				Number.POSITIVE_INFINITY,
				'0.1',
				null,
				...createHostileValues(),
			].some((value) => isMinP(value)),
		).toBe(false)
	})
})

describe('isLogitBias', () => {
	it('admits plain records mapping non-negative integer token ids to finite numbers or -Infinity', () => {
		expect(isLogitBias({})).toBe(true)
		expect(isLogitBias({ 0: 1.5, 42: Number.NEGATIVE_INFINITY, 7: -2 })).toBe(true)
		expect(
			[
				{ '-1': 1 },
				{ '01': 1 },
				{ '1.5': 1 },
				{ abc: 1 },
				{ 0: Number.NaN },
				{ 0: Number.POSITIVE_INFINITY },
				{ 0: '1' },
				[],
				null,
				...createHostileValues().filter(
					(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
				),
			].some((value) => isLogitBias(value)),
		).toBe(false)
	})
})

describe('isThinkingReplay', () => {
	it('admits none, turn, and all and refuses other values', () => {
		expect(['none', 'turn', 'all'].every((value) => isThinkingReplay(value))).toBe(true)
		expect(
			['full', '', null, 1, ...createHostileValues()].some((value) => isThinkingReplay(value)),
		).toBe(false)
	})
})

describe('isThinkOptions', () => {
	it('admits valid think option records and refuses invalid bounds or extra keys', () => {
		expect(
			[
				{},
				{ limit: 0 },
				{ limit: 128 },
				{ reserve: 0 },
				{ limit: 128, reserve: 512, cue: 'I will answer now.' },
			].every((value) => isThinkOptions(value)),
		).toBe(true)
		expect(
			[
				{ limit: -1 },
				{ reserve: -1 },
				{ reserve: 1.5 },
				{ reserve: Number.POSITIVE_INFINITY },
				{ limit: 2, cue: '' },
				{ limit: 2, cue: 'Done.</think>' },
				{ limit: 2, cue: 3 },
				{ limit: 1.5 },
				{ limit: Number.NaN },
				{ limit: Number.POSITIVE_INFINITY },
				{ limit: '2' },
				{ limit: 2, extra: true },
				{ extra: 1 },
				null,
				true,
				false,
				...createHostileValues().filter(
					(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
				),
			].some((value) => isThinkOptions(value)),
		).toBe(false)
	})
})

describe('isThinkUsage', () => {
	it('admits exact reasoning counts and refuses invalid counts, missing fields, and extra keys', () => {
		expect(
			[
				{ tokens: 0, cut: false, forced: 0 },
				{ tokens: 494, cut: true, forced: 18 },
			].every((value) => isThinkUsage(value)),
		).toBe(true)
		expect(
			[
				{ tokens: -1, cut: false, forced: 0 },
				{ tokens: 1.5, cut: false, forced: 0 },
				{ tokens: 1, cut: 'yes', forced: 0 },
				{ tokens: 1, cut: false, forced: -1 },
				{ tokens: 1, cut: false },
				{ tokens: 1, cut: false, forced: 0, extra: true },
				...createHostileValues(),
			].some((value) => isThinkUsage(value)),
		).toBe(false)
	})
})

describe('isShiftOptions', () => {
	it('admits valid shift option records and refuses invalid bounds or extra keys', () => {
		expect(
			[{}, { keep: 0 }, { keep: 4, discard: 8 }, { discard: 1 }].every((value) =>
				isShiftOptions(value),
			),
		).toBe(true)
		expect(
			[
				{ keep: -1 },
				{ keep: 1.5 },
				{ discard: 0 },
				{ discard: -2 },
				{ keep: 1, extra: true },
				null,
				...createHostileValues().filter(
					(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
				),
			].some((value) => isShiftOptions(value)),
		).toBe(false)
	})
})

describe('isDrafter', () => {
	it('admits structural DrafterInterface values and refuses incomplete or hostile values', () => {
		const valid = {
			digest: 'b'.repeat(64),
			base: 'a'.repeat(64),
			count: 2,
			propose: Promise.resolve.bind(Promise, []),
			destroy: Promise.resolve.bind(Promise, undefined),
		}
		expect(isDrafter(valid)).toBe(true)
		expect(
			[
				{ ...valid, digest: 1 },
				{ ...valid, base: 1 },
				{ ...valid, count: 0 },
				{ ...valid, propose: 'bad' },
				{ ...valid, destroy: null },
				null,
				...createHostileValues(),
			].some((value) => isDrafter(value)),
		).toBe(false)
	})
})

describe('isEncoder', () => {
	it('admits structural EncoderInterface values and refuses incomplete or hostile values', () => {
		const valid = {
			projector: { patch: 16, merge: 2 },
			digest: 'c'.repeat(64),
			strict: false,
			limit: 1024,
			encode: Promise.resolve.bind(Promise, undefined),
			destroy: Promise.resolve.bind(Promise, undefined),
		}
		expect(isEncoder(valid)).toBe(true)
		expect(
			[
				{ ...valid, projector: null },
				{ ...valid, projector: { patch: 0, merge: 2 } },
				{ ...valid, projector: { patch: 16, merge: 1.5 } },
				{ ...valid, digest: 1 },
				{ ...valid, strict: 'no' },
				{ ...valid, limit: 0 },
				{ ...valid, encode: 'bad' },
				{ ...valid, destroy: null },
				null,
				...createHostileValues(),
			].some((value) => isEncoder(value)),
		).toBe(false)
	})
})

describe('isExpertPager', () => {
	it('admits an object carrying a stage function and an absent or function verify, a class instance and a null-prototype record included', () => {
		expect(
			[
				{ stage: stageNothing },
				{ stage: stageNothing, verify: undefined },
				{ stage: stageNothing, verify: verifyNothing },
				{ stage: stageNothing, extra: 'ignored' },
				{ __proto__: null, stage: stageNothing },
				new SilentPager(),
			].every((value) => isExpertPager(value)),
		).toBe(true)
	})

	it('refuses a missing or non-function stage, a non-function verify, a non-object, and hostile values', () => {
		expect(
			[
				{},
				{ verify: verifyNothing },
				{ stage: undefined },
				{ stage: 'stage' },
				{ stage: 1 },
				{ stage: null },
				{ stage: stageNothing, verify: null },
				{ stage: stageNothing, verify: 'verify' },
				{ stage: stageNothing, verify: { hits: 0, misses: 0 } },
				undefined,
				null,
				'stage',
				1,
				[],
				...createHostileValues(),
			].some((value) => isExpertPager(value)),
		).toBe(false)
	})

	it('returns false without throwing for a pager whose stage accessor throws', () => {
		const throwing = Object.defineProperty({}, 'stage', {
			get() {
				throw new Error('stage accessor')
			},
		})
		const revocable = Proxy.revocable({ stage: stageNothing }, {})
		revocable.revoke()
		expect(() => isExpertPager(throwing)).not.toThrow()
		expect(isExpertPager(throwing)).toBe(false)
		expect(isExpertPager(revocable.proxy)).toBe(false)
	})
})

describe('isPDFRenderImagesOptions', () => {
	it('admits valid render option records and refuses invalid members or extra keys', () => {
		expect(
			[
				{},
				{ pages: [] },
				{ pages: [0, 2, 0] },
				{ preset: 'sparse' },
				{ preset: 'balanced', tokens: 300, align: 28 },
				{ preset: 'dense', limits: { extent: 10_000 } },
			].every((value) => isPDFRenderImagesOptions(value)),
		).toBe(true)
		expect(
			[
				{ pages: [-1] },
				{ pages: [1.5] },
				{ pages: [2 ** 53] },
				{ pages: 0 },
				{ preset: 'huge' },
				{ preset: 'toString' },
				{ tokens: 0 },
				{ tokens: Number.NaN },
				{ align: -32 },
				{ limits: 1 },
				{ limits: null },
				{ pages: undefined },
				{ preset: 'dense', extra: true },
				null,
				...createHostileValues().filter(
					(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
				),
			].some((value) => isPDFRenderImagesOptions(value)),
		).toBe(false)
	})
})

describe('isPDFEncodePagesOptions', () => {
	it('admits valid encode option records and refuses invalid members, an align, or extra keys', () => {
		expect(
			[
				{},
				{ pages: [1] },
				{ preset: 'dense', tokens: 64 },
				{ limits: { stream: { bytes: 1024 } } },
			].every((value) => isPDFEncodePagesOptions(value)),
		).toBe(true)
		expect(
			[
				{ pages: [-0.5] },
				{ preset: 'Balanced' },
				{ tokens: 2.5 },
				{ align: 32 },
				{ limits: 'none' },
				{ tokens: 8, extra: true },
				null,
				...createHostileValues().filter(
					(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
				),
			].some((value) => isPDFEncodePagesOptions(value)),
		).toBe(false)
	})

	it('accepts optional pool alongside pages, preset, tokens, and limits and refuses invalid pool', () => {
		expect([
			isPDFEncodePagesOptions({
				pages: [0],
				tokens: 300,
				pool: { enqueue: async () => ({ operation: 'count', count: 1, version: '1.7' }) },
			}),
			isPDFEncodePagesOptions({ pool: {} }),
			isPDFEncodePagesOptions({ align: 32 }),
		]).toStrictEqual([true, false, false])
	})
})

describe('MoE validators', () => {
	it('admits valid MoEBlock, ArchitectureScales, and ExpertLookaheadResult records and refuses malformed ones', () => {
		expect(isMoEBlock({ experts: 32, active: 8 })).toBe(true)
		expect(
			[
				{ experts: 4, active: 5 },
				{ experts: 0, active: 0 },
				{ experts: 4, active: 0 },
				{ experts: 4.5, active: 2 },
				...createHostileValues(),
			].some((value) => isMoEBlock(value)),
		).toBe(false)

		expect(
			isArchitectureScales({ embedding: 12, attention: 0.015625, residual: 0.22, logit: 6 }),
		).toBe(true)
		expect(
			[
				{ embedding: 0, attention: 0.1, residual: 0.2, logit: 1 },
				{ embedding: 1, attention: -0.1, residual: 0.2, logit: 1 },
				{ embedding: 1, attention: 0.1, residual: Number.NaN, logit: 1 },
				{ embedding: 1, attention: 0.1, residual: 0.2, logit: Number.POSITIVE_INFINITY },
				...createHostileValues(),
			].some((value) => isArchitectureScales(value)),
		).toBe(false)
	})

	it('requires experts on 3D expert AdapterPair and SectionEntry records and refuses experts on 2D targets', () => {
		const valid3DPair = {
			name: 'blk.0.ffn_gate_exps.weight',
			layer: 0,
			group: 'moe',
			target: 'ffn_gate_exps',
			slot: 'gate',
			rank: 2,
			alpha: 4,
			columns: 32,
			rows: 16,
			experts: 4,
			down: new Float32Array(4 * 2 * 32),
			up: new Float32Array(4 * 16 * 2),
		}
		expect(isAdapterPair(valid3DPair)).toBe(true)
		expect(isAdapterPair({ ...valid3DPair, experts: undefined })).toBe(false)
		expect(isAdapterPair({ ...valid3DPair, down: new Float32Array(2 * 32) })).toBe(false)
		const bad2DWithExperts = {
			...buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q'),
			experts: 4,
		}
		expect(isAdapterPair(bad2DWithExperts)).toBe(false)

		const valid3DSection = {
			name: 'blk.0.ffn_down_exps.weight',
			layer: 0,
			target: 'ffn_down_exps',
			rows: 32,
			columns: 16,
			experts: 4,
			values: new Float32Array(4 * 32 * 16),
		}
		expect(isSectionEntry(valid3DSection)).toBe(true)
		expect(isSectionEntry({ ...valid3DSection, experts: undefined })).toBe(false)
		expect(
			isSectionEntry({
				name: 'blk.0.ffn_gate_inp.weight',
				layer: 0,
				target: 'ffn_gate_inp',
				rows: 4,
				columns: 32,
				experts: 4,
				values: new Float32Array(4 * 32),
			}),
		).toBe(false)
	})
})

describe('forward wire guards', () => {
	it('admits a base weight layout, its matrices, and its executor context, and refuses broken copies', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		const { weights, context } = options
		const { memory, ...rest } = context
		expect([
			isWeightLayout(weights),
			isMatrixLayout(weights.embedding),
			isPassBank({ start: 0, end: 1024 }),
			isPassBank({ start: 1024, end: 1024 }),
			isPassBank({ start: 1024, end: 512 }),
			isPassBank({ start: -1, end: 512 }),
			isPassBank({ start: 0, end: 512, extra: 1 }),
			isPassBank(
				new Proxy(
					{},
					{
						get() {
							throw new Error('boom')
						},
					},
				),
			),
			isExecutorContext(context),
			isWeightLayout({ ...weights, length: 'long' }),
			isMatrixLayout({}),
			isExecutorContext(rest),
			isExecutorContext({ ...context, strict: 1 }),
		]).toStrictEqual([
			true,
			true,
			true,
			false,
			false,
			false,
			false,
			false,
			true,
			false,
			false,
			false,
			false,
		])
		expect(memory.buffer.byteLength).toBeGreaterThan(0)
		await options.executor.destroy()
	})

	it('admits sequences, faults, setups, requests, and replies of the wire shapes, and refuses others', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		const { weights, context } = options
		const { memory, ...rest } = context
		const image = {
			grid: { width: 2, height: 2, columns: 1, rows: 1 },
			values: new Float32Array(4),
		}
		const bytes = new Uint8Array(8)
		expect([
			isForwardSequence([1, 2, { ...image, digest: 'a'.repeat(64) }]),
			isForwardSequence([1, '2']),
			isForwardFault({ code: 'HOST', message: 'No WebGPU.' }),
			isForwardFault({ code: 'LOST', message: 'gone' }),
			isForwardSetup({ context, weights }),
			isForwardSetup({ context: rest, weights, bytes, offset: 0, runtime: 'kernel' }),
			isForwardSetup({ context, weights, cache: 'F32' }),
			isForwardSetup({ context, weights, cache: 'F16' }),
			isForwardSetup({ context, weights, cache: 'Q8_0' }),
			isForwardSetup({ context, weights, cache: 'Q4_K' }),
			isForwardSetup({ context: rest, weights }),
			isForwardSetup({ context, weights, stop: new SharedArrayBuffer(2) }),
			isForwardRequest({ id: 1, command: 'save', input: { rows: 1 } }),
			isForwardRequest({ id: 2, command: 'abort', target: 1 }),
			isForwardRequest({ id: 2, command: 'abort' }),
			isForwardRequest({ id: 0, command: 'save' }),
			isForwardRequest({ id: 3, command: 'evict', input: { digests: [] } }),
			isForwardRequest({ id: 3, command: 'drop', input: { digests: [] } }),
			isForwardReply({ id: 1, outcome: 'value', value: new Float32Array(2) }),
			isForwardReply({ id: 1, outcome: 'value' }),
			isForwardReply({ id: 1, outcome: 'fault', error: { code: 'ABORT', message: 'stopped' } }),
			isForwardReply({ id: 1, outcome: 'pass' }),
			isForwardReply({
				id: 1,
				outcome: 'value',
				value: { logits: [], pages: [bytes], deltas: [undefined], evictedDeltas: [3] },
			}),
			isForwardReply({ id: 1, outcome: 'fault', fault: { code: 'ABORT', message: 'stopped' } }),
			isForwardReply({ id: 1, outcome: 'done' }),
		]).toStrictEqual([
			true,
			false,
			true,
			false,
			true,
			true,
			true,
			true,
			true,
			false,
			false,
			false,
			true,
			true,
			false,
			false,
			true,
			false,
			true,
			true,
			true,
			true,
			true,
			false,
			false,
		])
		expect(memory.buffer.byteLength).toBeGreaterThan(0)
		await options.executor.destroy()
	})
})

describe('isDeltaSnapshot', () => {
	it('admits F16, F32, and opt-in Q8_0 records with one matrix per window', () => {
		expect([
			isDeltaSnapshot({
				past: 2,
				format: 'F16',
				windows: [new Uint16Array(4)],
				matrices: [new Uint16Array(8)],
			}),
			isDeltaSnapshot({
				past: 0,
				format: 'F32',
				windows: [new Float32Array(4)],
				matrices: [new Float32Array(8)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'Q8_0',
				windows: [new Uint8Array(6), new Uint8Array(34)],
				matrices: [new Uint8Array(10), new Uint8Array(68)],
			}),
			isDeltaSnapshot({ past: 0, format: 'Q8_0', windows: [], matrices: [] }),
		]).toStrictEqual([true, true, true, true])
	})

	it('refuses Q8_0 records with unmatched counts, wrong entry types, or shared buffers', () => {
		expect([
			isDeltaSnapshot({
				past: 3,
				format: 'Q8_0',
				windows: [new Uint8Array(6)],
				matrices: [new Uint8Array(10), new Uint8Array(10)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'Q8_0',
				windows: [new Uint16Array(3)],
				matrices: [new Uint8Array(10)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'Q8_0',
				windows: [new Uint8Array(6)],
				matrices: [new Float32Array(2)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'Q8_0',
				windows: [new Uint8Array(new SharedArrayBuffer(6))],
				matrices: [new Uint8Array(10)],
			}),
			isDeltaSnapshot({
				past: -1,
				format: 'Q8_0',
				windows: [new Uint8Array(6)],
				matrices: [new Uint8Array(10)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'Q4_0',
				windows: [new Uint8Array(6)],
				matrices: [new Uint8Array(10)],
			}),
			isDeltaSnapshot({
				past: 3,
				format: 'F16',
				windows: [new Uint8Array(6)],
				matrices: [new Uint8Array(10)],
			}),
		]).toStrictEqual([false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(() => isDeltaSnapshot(value)).not.toThrow()
		}
	})
})

describe('isByteSource', () => {
	it('recognizes byte source contracts and refuses negative, fractional, or missing members', () => {
		expect(isByteSource(new MemorySource(new Uint8Array([1, 2])))).toBe(true)
		expect(isByteSource({ size: 0, read: stageNothing, extra: true })).toBe(true)
		expect([
			isByteSource({ size: -1, read: stageNothing }),
			isByteSource({ size: 1.5, read: stageNothing }),
			isByteSource({ size: 2 ** 53, read: stageNothing }),
			isByteSource({ size: 4, read: 'not-fn' }),
			isByteSource({ size: 4 }),
			isByteSource(null),
		]).toStrictEqual([false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isByteSource(value)).toBe(false)
		}
	})
})

describe('isBaseImportSource', () => {
	it('admits single and non-empty sharded BaseImportSource values and refuses malformed variants', () => {
		const source = new MemorySource(Uint8Array.of(1, 2, 3, 4))
		const shards = new Map([['model-00001-of-00001.safetensors', source]])
		expect([
			isBaseImportSource({ layout: 'single', weights: source }),
			isBaseImportSource({ layout: 'sharded', index: '{}', shards }),
			isBaseImportSource({ layout: 'single', weights: null }),
			isBaseImportSource({ layout: 'sharded', index: 123, shards }),
			isBaseImportSource({ layout: 'sharded', index: '{}', shards: new Map() }),
			isBaseImportSource({
				layout: 'sharded',
				index: '{}',
				shards: new Map([['', source]]),
			}),
			isBaseImportSource({
				layout: 'sharded',
				index: '{}',
				shards: new Map([['a.safetensors', { size: 4 }]]),
			}),
			isBaseImportSource({ layout: 'other', weights: source }),
			isBaseImportSource(null),
		]).toStrictEqual([true, true, false, false, false, false, false, false, false])
	})

	it('stays total over untrusted values', () => {
		for (const value of createHostileValues()) {
			expect(() => isBaseImportSource(value)).not.toThrow()
		}
	})
})

describe('isDiffuserTokenizerSource', () => {
	const byteSource = new MemorySource(new Uint8Array([1, 2]))

	it('recognizes vocabulary and merges sources with optional config and refuses missing or extra keys', () => {
		expect(isDiffuserTokenizerSource({ vocabulary: byteSource, merges: byteSource })).toBe(true)
		expect(
			isDiffuserTokenizerSource({ vocabulary: byteSource, merges: byteSource, config: byteSource }),
		).toBe(true)
		expect([
			isDiffuserTokenizerSource({ vocabulary: byteSource }),
			isDiffuserTokenizerSource({ merges: byteSource }),
			isDiffuserTokenizerSource({ vocabulary: byteSource, merges: byteSource, config: null }),
			isDiffuserTokenizerSource({ vocabulary: byteSource, merges: byteSource, extra: byteSource }),
			isDiffuserTokenizerSource(byteSource),
		]).toStrictEqual([false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserTokenizerSource(value)).toBe(false)
		}
	})
})

describe('isQuantizationRecipe and isQuantizationFormat', () => {
	it('accepts supported recipes and quantization formats and rejects unknown values', () => {
		expect([
			isQuantizationRecipe('Q8_0'),
			isQuantizationRecipe('Q4_K_M'),
			isQuantizationRecipe('Q5_0'),
			isQuantizationRecipe(null),
			isQuantizationFormat('Q8_0'),
			isQuantizationFormat('Q5_0'),
			isQuantizationFormat('Q4_K'),
			isQuantizationFormat('Q6_K'),
			isQuantizationFormat('F32'),
			isQuantizationFormat('Q4_K_M'),
		]).toStrictEqual([true, true, false, false, true, true, true, true, false, false])
	})

	it('stays total over untrusted values', () => {
		for (const value of createHostileValues()) {
			expect(() => isQuantizationRecipe(value)).not.toThrow()
			expect(() => isQuantizationFormat(value)).not.toThrow()
		}
	})
})

describe('isCLIPTokenizer', () => {
	it('recognizes CLIP tokenizer contracts and refuses invalid lengths, out-of-range ids, or missing methods', () => {
		expect(
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: 1,
				pad: 1,
				encode: stageNothing,
				decode: verifyNothing,
			}),
		).toBe(true)
		expect(
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: 1,
				pad: 0,
				extra: true,
				encode: stageNothing,
				decode: verifyNothing,
			}),
		).toBe(true)
		expect([
			isCLIPTokenizer({
				vocabulary: 0,
				length: 4,
				begin: 0,
				end: 1,
				pad: 1,
				encode: stageNothing,
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 1,
				begin: 0,
				end: 1,
				pad: 1,
				encode: stageNothing,
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 4,
				end: 1,
				pad: 1,
				encode: stageNothing,
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: -1,
				pad: 1,
				encode: stageNothing,
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: 1,
				pad: 1.5,
				encode: stageNothing,
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: 1,
				pad: 1,
				encode: 'not-fn',
				decode: verifyNothing,
			}),
			isCLIPTokenizer({
				vocabulary: 4,
				length: 4,
				begin: 0,
				end: 1,
				pad: 1,
				encode: stageNothing,
				decode: undefined,
			}),
			isCLIPTokenizer(null),
		]).toStrictEqual([false, false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isCLIPTokenizer(value)).toBe(false)
		}
	})
})

describe('isBaseQuantizeInput', () => {
	it('admits valid quantize inputs and refuses malformed variants and throwing getters', () => {
		const source = new MemorySource(Uint8Array.of(1, 2, 3, 4))
		const controller = new AbortController()
		const throwing = new Proxy(
			{},
			{
				get() {
					throw new TypeError('throwing getter')
				},
			},
		)
		const nonEnumerable = Object.defineProperty({ source, recipe: 'Q8_0' }, 'hidden', {
			value: 1,
			enumerable: false,
		})
		const reads = { count: 0 }
		const singleRead = Object.defineProperty({ source, recipe: 'Q8_0' }, 'chunk', {
			enumerable: true,
			get: () => {
				reads.count += 1
				return reads.count === 1 ? 64 : 0
			},
		})
		expect([
			isBaseQuantizeInput({ source, recipe: 'Q8_0' }),
			isBaseQuantizeInput({
				source,
				recipe: 'Q4_K_M',
				chunk: 64,
				progress: () => {},
				signal: controller.signal,
			}),
			isBaseQuantizeInput({ source, recipe: 'F16' }),
			isBaseQuantizeInput({ source: null, recipe: 'Q8_0' }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', chunk: 0 }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', chunk: undefined }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', progress: undefined }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', signal: undefined }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', progress: 123 }),
			isBaseQuantizeInput({ source, recipe: 'Q8_0', signal: {} }),
			isBaseQuantizeInput(nonEnumerable),
			isBaseQuantizeInput(singleRead),
			isBaseQuantizeInput(throwing),
			isBaseQuantizeInput(null),
		]).toStrictEqual([
			true,
			true,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			true,
			false,
			false,
		])
		expect(reads.count).toBe(1)
	})

	it('stays total over untrusted values', () => {
		for (const value of createHostileValues()) {
			expect(() => isBaseQuantizeInput(value)).not.toThrow()
		}
	})
})

describe('isDiffuser', () => {
	it('recognizes diffuser contracts and refuses off-shape members', () => {
		const base = {
			architecture: { clip: {}, unet: {}, vae: {}, schedule: {} },
			digest: 'a'.repeat(64),
			strict: false,
			limit: 512,
			generate: stageNothing,
			encode: stageNothing,
			decode: stageNothing,
			destroy: verifyNothing,
		}
		expect(isDiffuser(base)).toBe(true)
		expect(isDiffuser({ ...base, warmup: stageNothing })).toBe(true)
		expect([
			isDiffuser({ ...base, architecture: { clip: {}, unet: {}, vae: {} } }),
			isDiffuser({ ...base, digest: 42 }),
			isDiffuser({ ...base, strict: 1 }),
			isDiffuser({ ...base, limit: 0 }),
			isDiffuser({ ...base, generate: null }),
			isDiffuser({ ...base, encode: undefined }),
			isDiffuser({ ...base, decode: null }),
			isDiffuser({ ...base, destroy: undefined }),
			isDiffuser('diffuser'),
		]).toStrictEqual([false, false, false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuser(value)).toBe(false)
		}
	})
})

describe('isDiffuserSource', () => {
	const byteSource = new MemorySource(new Uint8Array([1, 2, 3, 4]))
	const componentSource = { config: byteSource, weights: byteSource }
	const validSource = {
		clip: componentSource,
		unet: componentSource,
		vae: componentSource,
		tokenizer: { vocabulary: byteSource, merges: byteSource },
	}

	it('recognizes single-file and sharded diffuser sources and refuses incomplete or extra-key records', () => {
		const sharded = {
			...validSource,
			unet: {
				config: byteSource,
				weights: new Map([['diffusion_pytorch_model-00001-of-00002.safetensors', byteSource]]),
				index: byteSource,
			},
			tokenizer: { vocabulary: byteSource, merges: byteSource, config: byteSource },
			schedule: byteSource,
		}
		expect(isDiffuserSource(validSource)).toBe(true)
		expect(isDiffuserSource(sharded)).toBe(true)
		expect(isDiffuserSource({ ...validSource, tokenizer: byteSource })).toBe(true)
		expect([
			isDiffuserSource({ ...validSource, clip: { config: byteSource } }),
			isDiffuserSource({
				...validSource,
				unet: { config: byteSource, weights: new Map() },
			}),
			isDiffuserSource({
				...validSource,
				unet: { config: byteSource, weights: new Map([['', byteSource]]) },
			}),
			isDiffuserSource({ ...validSource, tokenizer: { vocabulary: byteSource } }),
			isDiffuserSource({ ...validSource, schedule: { size: -1, read: stageNothing } }),
			isDiffuserSource({ ...validSource, extra: byteSource }),
			isDiffuserSource(null),
		]).toStrictEqual([false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserSource(value)).toBe(false)
		}
	})
})

describe('isDiffuserSchedule', () => {
	it('recognizes valid diffuser schedules and refuses non-positive scales, negative noise, or bad timesteps', () => {
		const step = { timestep: 999, input: 0.068, state: 1, output: -0.5, noise: 0 }
		expect(isDiffuserSchedule({ scale: 14.6146, steps: [step] })).toBe(true)
		expect(isDiffuserSchedule({ scale: 1, steps: [] })).toBe(true)
		expect([
			isDiffuserSchedule({ scale: 0, steps: [step] }),
			isDiffuserSchedule({ scale: Number.POSITIVE_INFINITY, steps: [step] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, timestep: -1 }] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, timestep: 1.5 }] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, input: Number.NaN }] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, state: Number.POSITIVE_INFINITY }] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, output: Number.NEGATIVE_INFINITY }] }),
			isDiffuserSchedule({ scale: 1, steps: [{ ...step, noise: -0.01 }] }),
			isDiffuserSchedule({ scale: 1, steps: [step], extra: true }),
			isDiffuserSchedule(undefined),
		]).toStrictEqual([false, false, false, false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserSchedule(value)).toBe(false)
		}
	})
})

describe('isDiffuserLatent', () => {
	it('recognizes valid unshared Float32Array latents and refuses bad shapes or non-finite values', () => {
		const valid = { width: 4, height: 4, channels: 4, samples: new Float32Array(64) }
		expect(isDiffuserLatent(valid)).toBe(true)
		const badFinite = new Float32Array(64)
		badFinite[3] = Number.NaN
		expect([
			isDiffuserLatent({ ...valid, width: 0 }),
			isDiffuserLatent({ ...valid, height: -1 }),
			isDiffuserLatent({ ...valid, channels: 1.5 }),
			isDiffuserLatent({ ...valid, samples: new Float32Array(63) }),
			isDiffuserLatent({ ...valid, samples: badFinite }),
			isDiffuserLatent({ ...valid, extra: true }),
			isDiffuserLatent(null),
		]).toStrictEqual([false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserLatent(value)).toBe(false)
		}
	})
})

describe('isDiffuserAdapterTarget', () => {
	it('recognizes clip and unet and refuses every other value', () => {
		expect(isDiffuserAdapterTarget('clip')).toBe(true)
		expect(isDiffuserAdapterTarget('unet')).toBe(true)
		expect([
			isDiffuserAdapterTarget('vae'),
			isDiffuserAdapterTarget(''),
			isDiffuserAdapterTarget(0),
		]).toStrictEqual([false, false, false])
	})
})

describe('isDiffuserAdapterPair', () => {
	it('recognizes valid diffusion adapter pairs and refuses mismatched lengths or non-finite weights', () => {
		const pair = {
			target: 'unet' as const,
			name: 'conv_in.weight',
			rows: 4,
			columns: 8,
			rank: 2,
			alpha: 4,
			down: new Float32Array(16),
			up: new Float32Array(8),
		}
		expect(isDiffuserAdapterPair(pair)).toBe(true)
		const nanDown = new Float32Array(16)
		nanDown[0] = Number.POSITIVE_INFINITY
		expect([
			isDiffuserAdapterPair({ ...pair, target: 'vae' }),
			isDiffuserAdapterPair({ ...pair, name: '' }),
			isDiffuserAdapterPair({ ...pair, alpha: 0 }),
			isDiffuserAdapterPair({ ...pair, down: new Float32Array(15) }),
			isDiffuserAdapterPair({ ...pair, up: new Float32Array(7) }),
			isDiffuserAdapterPair({ ...pair, down: nanDown }),
			isDiffuserAdapterPair({ ...pair, extra: 1 }),
		]).toStrictEqual([false, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserAdapterPair(value)).toBe(false)
		}
	})
})

describe('isDiffuserAdapter', () => {
	it('recognizes structural DiffuserAdapterInterface contracts and refuses off-shape objects', () => {
		const pair = {
			target: 'unet' as const,
			name: 'conv_in.weight',
			rows: 4,
			columns: 8,
			rank: 2,
			alpha: 4,
			down: new Float32Array(16),
			up: new Float32Array(8),
		}
		const adapter = {
			digest: 'a'.repeat(64),
			scale: 0.5,
			pairs: [pair],
			scaled: stageNothing,
		}
		expect(isDiffuserAdapter(adapter)).toBe(true)
		expect([
			isDiffuserAdapter({ ...adapter, digest: 'short' }),
			isDiffuserAdapter({ ...adapter, scale: Number.NaN }),
			isDiffuserAdapter({ ...adapter, pairs: [] }),
			isDiffuserAdapter({ ...adapter, scaled: null }),
			isDiffuserAdapter(null),
		]).toStrictEqual([false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isDiffuserAdapter(value)).toBe(false)
		}
	})
})

describe('isTextRange', () => {
	it('admits non-negative safe integer half-open intervals including empty ranges and refuses off-shape records', () => {
		expect([
			isTextRange({ start: 0, end: 0 }),
			isTextRange({ start: 4, end: 12 }),
			isTextRange({ start: 5, end: 4 }),
			isTextRange({ start: -1, end: 4 }),
			isTextRange({ start: 0, end: 1.5 }),
			isTextRange({ start: 0, end: Number.MAX_SAFE_INTEGER + 1 }),
			isTextRange({ start: 0, end: 4, extra: 1 }),
			isTextRange(null),
		]).toStrictEqual([true, true, false, false, false, false, false, false])
	})

	it('stays total over malformed values', () => {
		for (const value of createHostileValues()) {
			expect(isTextRange(value)).toBe(false)
		}
	})
})

describe('isParameterScale and isOptimizerStep', () => {
	it('accepts valid ParameterScale multipliers and refuses negative, non-finite, or extra fields', () => {
		expect([
			isParameterScale({}),
			isParameterScale({ rate: 0 }),
			isParameterScale({ decay: 0 }),
			isParameterScale({ rate: 16, decay: 0.25 }),
			isParameterScale({ rate: -1e-4 }),
			isParameterScale({ decay: -0.01 }),
			isParameterScale({ rate: Number.NaN }),
			isParameterScale({ decay: Number.POSITIVE_INFINITY }),
			isParameterScale({ rate: 2, extra: 1 }),
			isParameterScale(null),
		]).toStrictEqual([true, true, true, true, false, false, false, false, false, false])
	})

	it('validates OptimizerStep records with and without per-parameter ParameterScale overrides', () => {
		const base = {
			step: 1,
			rate: 1e-4,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}
		expect([
			isOptimizerStep(base),
			isOptimizerStep({ ...base, scale: 0.5 }),
			isOptimizerStep({ ...base, cautious: true }),
			isOptimizerStep({ ...base, cautious: false }),
			isOptimizerStep({ ...base, cautious: 1 }),
			isOptimizerStep({ ...base, cautious: 'true' }),
			isOptimizerStep({ ...base, cautious: null }),
			isOptimizerStep({ ...base, compensated: true }),
			isOptimizerStep({ ...base, compensated: false }),
			isOptimizerStep({ ...base, compensated: 1 }),
			isOptimizerStep({ ...base, compensated: 'true' }),
			isOptimizerStep({ ...base, compensated: null }),
			isOptimizerStep({
				...base,
				parameters: {
					'blk.0.attn_q.weight.lora_a': { rate: 1 },
					'blk.0.attn_q.weight.lora_b': { rate: 16, decay: 0 },
				},
			}),
			isOptimizerStep({ ...base, parameters: {} }),
			isOptimizerStep({ ...base, parameters: { '': { rate: 1 } } }),
			isOptimizerStep({ ...base, parameters: { 'blk.0.attn_q.weight': { rate: -1 } } }),
			isOptimizerStep({ ...base, parameters: { 'blk.0.attn_q.weight': { decay: -0.1 } } }),
			isOptimizerStep({ ...base, parameters: null }),
		]).toStrictEqual([
			true,
			true,
			true,
			true,
			false,
			false,
			false,
			true,
			true,
			false,
			false,
			false,
			true,
			true,
			false,
			false,
			false,
			false,
		])
	})

	it('validates ParameterState records with optional F32 Knuth TwoSum compensation buffers', () => {
		const validState = {
			name: 'blk.0.attn_norm.weight',
			shape: [2],
			values: Float32Array.of(1, 1),
			first: Float32Array.of(0, 0),
			second: Float32Array.of(0, 0),
		}
		expect([
			isParameterState(validState),
			isParameterState({ ...validState, compensation: Float32Array.of(1e-8, -1e-8) }),
			isParameterState({
				...validState,
				first: new Float32Array(0),
				second: new Float32Array(0),
				compensation: new Float32Array(0),
			}),
			isParameterState({ ...validState, compensation: Float32Array.of(1e-8) }),
			isParameterState({ ...validState, compensation: Float32Array.of(Number.NaN, 0) }),
			isParameterState({
				...validState,
				first: new Float32Array(0),
				second: new Float32Array(0),
				compensation: Float32Array.of(1e-8, 0),
			}),
			isParameterState({ ...validState, compensation: new Float32Array(0) }),
			isParameterState({ ...validState, compensation: [0, 0] }),
		]).toStrictEqual([true, true, true, false, false, false, false, false])
	})

	it('validates ParameterReading records with optional [0, 1] or NaN sign alignment', () => {
		const validReading = {
			name: 'output_norm.weight',
			shape: [2],
			gradient: 0.1,
			peak: 0.05,
			weight: 1.4,
			update: 0.002,
		}
		expect([
			isParameterReading(validReading),
			isParameterReading({ ...validReading, alignment: 0 }),
			isParameterReading({ ...validReading, alignment: 0.5 }),
			isParameterReading({ ...validReading, alignment: 1 }),
			isParameterReading({ ...validReading, alignment: Number.NaN }),
			isParameterReading({ ...validReading, alignment: -0.01 }),
			isParameterReading({ ...validReading, alignment: 1.01 }),
			isParameterReading({ ...validReading, alignment: Number.POSITIVE_INFINITY }),
			isParameterReading({ ...validReading, alignment: Number.NEGATIVE_INFINITY }),
			isParameterReading({ ...validReading, alignment: '0.5' }),
		]).toStrictEqual([true, true, true, true, true, false, false, false, false, false])
		for (const value of createHostileValues()) {
			expect(isParameterReading(value)).toBe(false)
		}
	})

	it('stays total over malformed values', () => {
		const scaleHostile = createHostileValues().filter(
			(value) => !holds(() => isRecord(value) && Object.keys(value).length === 0),
		)
		for (const value of scaleHostile) {
			expect(isParameterScale(value)).toBe(false)
		}
		for (const value of createHostileValues()) {
			expect(isOptimizerStep(value)).toBe(false)
		}
	})
})

describe('isTokenSpan', () => {
	it('accepts valid optional Option-A weights and refuses invalid weight arrays', () => {
		const tokens = Uint32Array.of(1, 2, 3, 4, 5)
		expect([
			isTokenSpan({ tokens, prompt: 2 }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(0, 1, 2.5) }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(1e-40, 0, 1e37) }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(1, 2) }),
			isTokenSpan({ tokens, prompt: 2, weights: [1, 2, 3] }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(1, -0.1, 2) }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(1, Number.NaN, 2) }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(1, Number.POSITIVE_INFINITY, 2) }),
			isTokenSpan({ tokens, prompt: 2, weights: Float32Array.of(0, 0, 0) }),
		]).toStrictEqual([true, true, true, false, false, false, false, false, false])
	})
})

describe('isAdvanceResult', () => {
	it('accepts valid AdvanceResult records with or without DeltaState and refuses undefined state or malformed shapes', () => {
		const ids = Uint32Array.of(1, 2)
		const logits = Float32Array.of(3.5, 4.2)
		const state = { past: 2, windows: [new Float32Array(4)], matrices: [new Float32Array(8)] }
		const sharedIds = new Uint32Array(new SharedArrayBuffer(8))
		const sharedLogits = new Float32Array(new SharedArrayBuffer(8))
		expect([
			isAdvanceResult({ ids, logits }),
			isAdvanceResult({ ids, logits, state }),
			isAdvanceResult({ ids, logits, state: { past: 2, windows: [], matrices: [] } }),
			isAdvanceResult({ ids, logits, state: undefined }),
			isAdvanceResult({ ids: new Uint32Array(0), logits: new Float32Array(0) }),
			isAdvanceResult({ ids, logits: Float32Array.of(1) }),
			isAdvanceResult({ ids: sharedIds, logits }),
			isAdvanceResult({ ids, logits: sharedLogits }),
			isAdvanceResult({ ids, logits, extra: true }),
		]).toStrictEqual([true, true, true, false, false, false, false, false, false])
		for (const value of createHostileValues()) {
			expect(isAdvanceResult(value)).toBe(false)
		}
	})
})

describe('isPDFJobPool', () => {
	it('accepts plain and prototype-backed pool objects with enqueue and extra members, and refuses missing enqueue', () => {
		const prototypePool = Object.assign(
			Object.create({
				enqueue: async () => ({ operation: 'count', count: 1, version: '1.7' }),
			}),
			{ count: 0, active: 0 },
		)
		expect([
			isPDFJobPool({ enqueue: async () => ({ operation: 'count', count: 1, version: '1.7' }) }),
			isPDFJobPool(prototypePool),
			isPDFJobPool({}),
			isPDFJobPool({ enqueue: 'yes' }),
			isPDFJobPool(null),
		]).toStrictEqual([true, true, false, false, false])
		for (const value of createHostileValues()) {
			expect(isPDFJobPool(value)).toBe(false)
		}
	})
})

describe('isPDFEncodePageOptions', () => {
	it('accepts valid preset and positive integer tokens and refuses extra keys', () => {
		expect([
			isPDFEncodePageOptions({}),
			isPDFEncodePageOptions({ preset: 'dense' }),
			isPDFEncodePageOptions({ tokens: 128 }),
			isPDFEncodePageOptions({ preset: 'sparse', tokens: 64 }),
			isPDFEncodePageOptions({ align: 4 }),
			isPDFEncodePageOptions({ pages: [0] }),
			isPDFEncodePageOptions({ tokens: 0 }),
			isPDFEncodePageOptions({ preset: 'huge' }),
		]).toStrictEqual([true, true, true, true, false, false, false, false])
		for (const value of createHostileValues().filter(
			(entry) => !holds(() => isRecord(entry) && Object.keys(entry).length === 0),
		)) {
			expect(isPDFEncodePageOptions(value)).toBe(false)
		}
	})
})

describe('isPDFExtractPagesOptions', () => {
	it('accepts valid PDFExtractPagesOptions and refuses unknown categories or extra keys', () => {
		expect([
			isPDFExtractPagesOptions({}),
			isPDFExtractPagesOptions({
				categories: ['scanned', 'mixed'],
				preset: 'balanced',
				pool: { enqueue: async () => ({ operation: 'count', count: 1, version: '1.7' }) },
			}),
			isPDFExtractPagesOptions({ categories: [] }),
			isPDFExtractPagesOptions({ categories: ['other'] }),
			isPDFExtractPagesOptions({ extra: true }),
		]).toStrictEqual([true, true, true, false, false])
		for (const value of createHostileValues().filter(
			(entry) => !holds(() => isRecord(entry) && Object.keys(entry).length === 0),
		)) {
			expect(isPDFExtractPagesOptions(value)).toBe(false)
		}
	})
})
