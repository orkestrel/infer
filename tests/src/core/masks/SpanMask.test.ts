import { admitValue, createContract, parseJSON, schemaToShape } from '@orkestrel/contract'
import { captureError, createRecorder, invokeUnchecked } from '@orkestrel/test'
import {
	Backbone,
	compileSchemaGrammar,
	createBackbone,
	createBatchScheduler,
	createSampler,
	createSchemaMask,
	createSpanMask,
	isInferError,
	KernelForward,
	MemorySource,
	SerialExecutor,
	SpanMask,
	UTF8_ENCODER,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	collectGeneration,
	createBackboneOptions,
	createBpeSchemaTokenizer,
	createBrokenForceMask,
	createForcedTestMask,
	createImmediateAcceptMask,
	createSchemaTestTokenizer,
	createScriptedMaskForward,
	createSelectionForward,
	createThinkSchemaTokenizer,
	pickKernelForwardOptions,
	TINY_HYBRID_LIMIT,
	UNDEFINED_FORCE_MASK,
} from '../../../setup.js'

const LLAMA_BASE = buildTinyBase()
const HYBRID_BASE = buildTinyHybridBase()

const NO_BITSET_MASK = {
	clear: () => ({ key: '0', accepted: false, free: false }),
	mask: (_state: unknown, logits: Float32Array) => {
		logits.fill(0)
	},
	advance: (state: { key: string; accepted: boolean; free: boolean }) => state,
}

const THROWING_FORCE_MASK = {
	clear: () => ({ key: '0', accepted: false, free: false }),
	mask: (_state: unknown, logits: Float32Array) => {
		logits.fill(0)
	},
	advance: (state: { key: string; accepted: boolean; free: boolean }, token: number) => {
		if (token === 2) throw new Error('Bad forced continuation.')
		return { key: `${state.key}:${token}`, accepted: false, free: false }
	},
	force: () => [1, 2, 3],
}

const IMMEDIATE_THROW_FORCE_MASK = {
	...THROWING_FORCE_MASK,
	advance: () => {
		throw new Error('First forced token rejected.')
	},
}

describe('SpanMask', () => {
	it('validates constructor options and exposes readonly configuration properties', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const mask = createSpanMask({ inner, open: [10, 20], limit: 4, repeat: true })
		expect(mask.inner).toBe(inner)
		expect(mask.open).toStrictEqual([10, 20])
		expect(mask.limit).toBe(4)
		expect(mask.repeat).toBe(true)

		expect(captureError(() => new SpanMask({ inner, open: [] }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new SpanMask({ inner, open: [-1] }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new SpanMask({ inner, open: [1.5] }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new SpanMask({ inner, open: [10], limit: -1 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new SpanMask({ inner, open: [10], limit: 1.5 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		for (const options of [
			{ limit: 2, conclusion: [] },
			{ limit: 2, conclusion: [7, 8] },
			{ limit: 2, conclusion: [10, 7, 10] },
			{ limit: 2, conclusion: [7, 1.5, 10] },
			{ conclusion: [7, 10] },
			{ refused: [-1] },
			{ refused: [9, 10] },
		]) {
			expect(
				captureError(() => new SpanMask({ inner, open: [10], ...options })),
				`${JSON.stringify(options)}`,
			).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('forces the conclusion in order and then enters the inner mask', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const mask = createSpanMask({ inner, open: [10], limit: 2, conclusion: [7, 8, 10, 9] })
		const s0 = mask.clear()
		expect(mask.force(s0)).toBeUndefined()
		const s1 = mask.advance(s0, 20)
		const s2 = mask.advance(s1, 21)
		expect(s2).toMatchObject({ phase: 'concluding', count: 2, position: 0, free: false })
		expect(mask.force(s2)).toStrictEqual([7, 8, 10, 9])
		expect(captureError(() => mask.advance(s2, 8))).toMatchObject({ code: 'ARGUMENT' })
		const logits = new Float32Array(vocabulary)
		mask.mask(s2, logits)
		expect(Array.from(logits.keys()).filter((id) => logits[id] === 0)).toStrictEqual([7])
		expect(mask.bitset(s2, vocabulary)?.[0]).toBe(1 << 7)
		const s3 = mask.advance(s2, 7)
		const s4 = mask.advance(s3, 8)
		const s5 = mask.advance(s4, 10)
		expect(s5).toMatchObject({ phase: 'concluding', count: 2, position: 3 })
		expect(mask.force(s5)).toStrictEqual([9])
		expect(mask.advance(s5, 9).phase).toBe('inner')
		expect(
			captureError(() =>
				mask.force({
					key: 'concluding:2:4',
					accepted: false,
					free: false,
					phase: 'concluding',
					count: 2,
					position: 4,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		// A delimiter the model completes itself enters the inner mask without the conclusion.
		expect(mask.advance(s1, 10).phase).toBe('inner')
		expect(
			createSpanMask({ inner, open: [10], limit: 0, conclusion: [7, 10] }).clear(),
		).toMatchObject({ phase: 'concluding', count: 0, position: 0 })
		const repeating = createSpanMask({
			inner: createImmediateAcceptMask([1]),
			open: [10],
			limit: 1,
			conclusion: [7, 10],
			repeat: true,
		})
		const concluding = repeating.advance(repeating.clear(), 20)
		expect(repeating.advance(repeating.advance(concluding, 7), 10)).toMatchObject({
			phase: 'free',
			count: 0,
		})
	})

	it('finishes a partly drawn delimiter without the text before it', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const mask = createSpanMask({
			inner,
			open: [10, 11, 12],
			limit: 3,
			conclusion: [7, 8, 10, 11, 12, 9],
		})
		const drawn = mask.advance(mask.advance(mask.advance(mask.clear(), 20), 10), 11)
		expect(drawn).toMatchObject({ phase: 'concluding', count: 1, position: 4 })
		expect(mask.force(drawn)).toStrictEqual([12, 9])
		expect(mask.advance(mask.advance(drawn, 12), 9).phase).toBe('inner')
	})

	it('refuses the refused ids while free, in logits and in bitset', () => {
		const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const mask = createSpanMask({ inner, open: [10], refused: [3, endId, vocabulary + 40] })
		const state = mask.clear()
		expect(state).toMatchObject({ phase: 'free', free: false })
		const logits = new Float32Array(vocabulary)
		mask.mask(state, logits)
		expect(
			Array.from(logits.keys()).filter((id) => logits[id] === Number.NEGATIVE_INFINITY),
		).toStrictEqual([3, endId])
		const words = mask.bitset(state, vocabulary) ?? new Uint32Array()
		expect(words).toHaveLength(Math.ceil(vocabulary / 32))
		expect(
			Array.from({ length: words.length * 32 }, (_, id) => id).filter(
				(id) => (((words[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 0,
			),
		).toStrictEqual([
			3,
			endId,
			...Array.from({ length: words.length * 32 - vocabulary }, (_, index) => vocabulary + index),
		])
		expect(mask.advance(state, 10).phase).toBe('inner')
	})

	it('matches multi-token delimiters via KMP, enforces limit, and transitions into inner mask', () => {
		const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const mask = createSpanMask({ inner, open: [1, 2, 1, 3], limit: 6 })
		const s0 = mask.clear()
		expect(s0.phase).toBe('free')
		expect(s0.free).toBe(true)
		expect(mask.force(s0)).toBeUndefined()

		// Feed [9, 1, 2, 1, 2, 1]: count reaches 6 (limit) with matched=3 on overlapping KMP prefix.
		const s1 = mask.advance(s0, 9)
		const s2 = mask.advance(s1, 1)
		const s3 = mask.advance(s2, 2)
		const s4 = mask.advance(s3, 1)
		const s5 = mask.advance(s4, 2)
		expect(s5).toMatchObject({ phase: 'free', matched: 2 })
		const s6 = mask.advance(s5, 1)
		expect(s6).toMatchObject({ phase: 'concluding', count: 3, position: 3, free: false })
		expect(mask.force(s6)).toStrictEqual([3])

		const logits = new Float32Array(vocabulary)
		mask.mask(s6, logits)
		expect(logits[3]).toBe(0)
		expect(logits[4]).toBe(Number.NEGATIVE_INFINITY)
		expect(captureError(() => mask.advance(s6, 4))).toMatchObject({ code: 'ARGUMENT' })

		const innerState = mask.advance(s6, 3)
		expect(innerState.phase).toBe('inner')
		expect(innerState.accepted).toBe(false)
		expect(innerState.free).toBe(false)
		const doneInner = mask.advance(innerState, ids['true'] ?? 0)
		expect(doneInner.accepted).toBe(true)
		expect(mask.force(doneInner)).toStrictEqual([endId])
	})

	it('forces open immediately on limit 0 and resets or trims inner forces when repeat is true', () => {
		const { tokenizer, vocabulary, ids } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'ok' }),
			tokenizer,
			vocabulary,
		})
		const immediate = createSpanMask({ inner, open: [7, 8], limit: 0 })
		const start = immediate.clear()
		expect(start.free).toBe(false)
		expect(immediate.force(start)).toStrictEqual([7, 8])

		const repeating = createSpanMask({ inner, open: [9], repeat: true })
		const opened = repeating.advance(repeating.clear(), 9)
		expect(opened.phase).toBe('inner')
		const forcedRepeat = repeating.force(opened) ?? []
		expect(tokenizer.decode([...forcedRepeat])).toBe('"ok"')
		const mid = { current: opened }
		for (let index = 0; index < forcedRepeat.length; index += 1) {
			mid.current = repeating.advance(mid.current, forcedRepeat[index] ?? 0)
		}
		expect(mid.current.phase).toBe('free')
		expect(mid.current.count).toBe(0)

		const trivialInner = createImmediateAcceptMask([ids['true'] ?? 0])
		const trivialRepeat = createSpanMask({ inner: trivialInner, open: [5], repeat: true })
		const afterOpen = trivialRepeat.advance(trivialRepeat.clear(), 5)
		expect(afterOpen.phase).toBe('free')
		expect(
			trivialRepeat.force({
				key: 'inner:accepted',
				accepted: false,
				free: false,
				phase: 'inner',
				count: 0,
				matched: 1,
				inner: { key: 'accepted', accepted: true, free: false },
			}),
		).toBeUndefined()

		expect(captureError(() => repeating.force(JSON.parse('{}')))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			captureError(() =>
				repeating.mask(
					{ key: 'bad', accepted: false, free: true, phase: 'free', count: 0, matched: 1 },
					new Float32Array(vocabulary),
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('chains SpanMask and SchemaMask forcing in Backbone.generate while preserving strict 0-ULP unforced parity', async () => {
		const { tokenizer, vocabulary, thinkCloseId, endId } = createThinkSchemaTokenizer()
		const baseOptions = await createBackboneOptions(LLAMA_BASE, 48)
		const baseForward = new KernelForward(pickKernelForwardOptions(baseOptions))
		const schema = {
			type: 'object',
			properties: { verdict: { enum: ['met', 'unmet'] } },
			required: ['verdict'],
			additionalProperties: false,
		} as const
		const contract = createContract(schemaToShape(schema))
		const colonByte = 0x3a
		const metTokens = Array.from(UTF8_ENCODER.encode('"met"'))
		const thinkingTokens = Array.from(UTF8_ENCODER.encode('plan'))
		const scripted = createScriptedMaskForward(
			createSelectionForward(baseForward).forward,
			vocabulary,
			[
				[[thinkingTokens[0] ?? 0], thinkingTokens[1] ?? 0],
				[[thinkingTokens[1] ?? 0], thinkingTokens[2] ?? 0],
				[[thinkingTokens[2] ?? 0], thinkingTokens[3] ?? 0],
				[[thinkingTokens[3] ?? 0], thinkCloseId],
				[[colonByte], metTokens[0] ?? 0],
				[[metTokens[0] ?? 0], metTokens[1] ?? 0],
				[[metTokens[1] ?? 0], metTokens[2] ?? 0],
				[[metTokens[2] ?? 0], metTokens[3] ?? 0],
				[[metTokens[3] ?? 0], metTokens[4] ?? 0],
			],
			thinkingTokens[0] ?? 0,
		)
		const backbone = new Backbone({
			...baseOptions,
			context: {
				...baseOptions.context,
				architecture: { ...baseOptions.context.architecture, vocabulary },
			},
			tokenizer,
			forward: scripted.forward,
		})
		onTestFinished(() => backbone.destroy())
		const schemaMask = createSchemaMask({
			grammar: compileSchemaGrammar(schema),
			tokenizer,
			vocabulary,
		})
		const spanMask = createSpanMask({ inner: schemaMask, open: [thinkCloseId] })
		const [tokens, reason] = await collectGeneration(
			backbone.generate([1, 2], { mask: spanMask, sampler: createSampler({ temperature: 0 }) }),
		)
		expect(reason).toBe('end')
		const closeIndex = tokens.indexOf(thinkCloseId)
		expect(closeIndex).toBe(4)
		const parsed = parseJSON(tokenizer.decode(tokens.slice(closeIndex + 1)))
		expect(admitValue(contract, parsed).success).toBe(true)
		expect(scripted.calls.calls.some(([op]) => op === 'select')).toBe(true)

		// Verify limit: 0 forces open and SchemaMask prefix immediately with zero forwards for forced boilerplate.
		const immediateCallsBefore = scripted.calls.count
		const immediateMask = createSpanMask({
			inner: createSchemaMask({
				grammar: compileSchemaGrammar({ const: 'ok' }),
				tokenizer,
				vocabulary,
			}),
			open: [thinkCloseId],
			limit: 0,
		})
		const [immediateTokens, immediateReason] = await collectGeneration(
			backbone.generate([1, 2], { mask: immediateMask }),
		)
		expect(immediateReason).toBe('end')
		expect(immediateTokens[0]).toBe(thinkCloseId)
		expect(tokenizer.decode(immediateTokens.slice(1))).toBe('"ok"')
		expect(scripted.calls.count).toBe(immediateCallsBefore)

		// Strict 0-ULP parity when mask is absent vs mask with force() returning undefined.
		const strictBackbone = await createBackbone(new MemorySource(LLAMA_BASE), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 24,
		})
		onTestFinished(() => strictBackbone.destroy())
		const [unmasked] = await collectGeneration(
			strictBackbone.generate([1, 2, 3], { limit: 4, sampler: createSampler({ temperature: 0 }) }),
		)
		const [withUndefinedForce] = await collectGeneration(
			strictBackbone.generate([1, 2, 3], {
				limit: 4,
				sampler: createSampler({ temperature: 0 }),
				mask: UNDEFINED_FORCE_MASK,
			}),
		)
		expect(withUndefinedForce).toStrictEqual(unmasked)
		expect(endId).toBeGreaterThan(0)
	})

	it('drains forced tokens in BatchScheduler across prefill-to-decode, M-RoPE positions, aborts, and faults', async () => {
		const { tokenizer, vocabulary, thinkCloseId } = createThinkSchemaTokenizer()
		const baseOptions = await createBackboneOptions(HYBRID_BASE, TINY_HYBRID_LIMIT)
		const innerForward = new KernelForward(pickKernelForwardOptions(baseOptions))
		const selectable = createSelectionForward(innerForward)
		const schema = {
			type: 'object',
			properties: { flag: { type: 'boolean' } },
			required: ['flag'],
			additionalProperties: false,
		} as const
		const contract = createContract(schemaToShape(schema))
		const scripted = createScriptedMaskForward(
			selectable.forward,
			vocabulary,
			[
				[[0x3a], 0x74],
				[[0x74], 0x72],
				[[0x74, 0x72], 0x75],
				[[0x72, 0x75], 0x65],
			],
			0x74,
		)
		const scheduler = createBatchScheduler({
			forward: scripted.forward,
			tokenizer,
			architecture: { ...baseOptions.context.architecture, vocabulary },
			digest: baseOptions.digest,
			slots: 2,
			limit: TINY_HYBRID_LIMIT,
			block: 4,
			chunk: 16,
		})
		onTestFinished(() => scheduler.destroy())
		const spanMask = createSpanMask({
			inner: createSchemaMask({
				grammar: compileSchemaGrammar(schema),
				tokenizer,
				vocabulary,
			}),
			open: [thinkCloseId],
			limit: 0,
		})
		const image = {
			digest: baseOptions.digest,
			grid: { width: 4, height: 4, columns: 2, rows: 2 },
			values: new Float32Array(4 * baseOptions.context.architecture.dimension),
		}
		const [tokens, reason] = await collectGeneration(
			scheduler.generate([1, image], {
				mask: spanMask,
				sampler: createSampler({ temperature: 0 }),
				limit: 20,
			}),
		)
		expect(reason).toBe('end')
		expect(tokens[0]).toBe(thinkCloseId)
		const decoded = parseJSON(tokenizer.decode(tokens.slice(1)))
		expect(admitValue(contract, decoded).success).toBe(true)
		const decodeBatchCall = scripted.calls.calls.find(([op, past]) => op === 'batch' && past >= 5)
		expect(decodeBatchCall?.[3]?.[0]).toStrictEqual([3, 3, 3])

		// Fault in force() isolates failing slot without starving sibling request.
		const broken = new Error('Broken force.')
		const siblingPrompt = [1, 2, 3]
		const [badError, [goodTokens]] = await Promise.all([
			collectGeneration(
				scheduler.generate(siblingPrompt, { limit: 2, mask: createBrokenForceMask(broken) }),
			).catch((caught: unknown) => caught),
			collectGeneration(scheduler.generate(siblingPrompt, { limit: 2 })),
		])
		expect(badError).toBe(broken)
		expect(goodTokens).toHaveLength(2)

		// Abort triggered inside token listener stops forced drain cleanly.
		const controller = new AbortController()
		const forcedState = createForcedTestMask([10, 11, 12], 0)
		const heard = createRecorder<[slot: number, token: number, forced: boolean]>()
		scheduler.emitter.on('token', (slot, token, forced) => {
			heard.handler(slot, token, forced)
			controller.abort()
		})
		const aborted = await collectGeneration(
			scheduler.generate(siblingPrompt, { mask: forcedState.mask, limit: 6 }, controller.signal),
		).catch((caught: unknown) => caught)
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')
		expect(heard.calls).toStrictEqual([[0, 10, true]])
		expect(scheduler.stats().active).toBe(0)
	})

	it('returns undefined bitsets while free, 1-hot bitsets when forcing open, and delegates in inner phase', () => {
		const { tokenizer, vocabulary } = createSchemaTestTokenizer()
		const inner = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer,
			vocabulary,
		})
		const gated = createSpanMask({ inner, open: [10, 11], limit: 1 })
		const s0 = gated.clear()
		expect(gated.bitset(s0, vocabulary)).toBeUndefined()

		const forcedOpen = gated.advance(s0, 99)
		expect(forcedOpen.free).toBe(false)
		const hot0 = gated.bitset(forcedOpen, vocabulary)
		expect(hot0).toBeInstanceOf(Uint32Array)
		expect((hot0?.[10 >>> 5] ?? 0) & (1 << (10 & 31))).not.toBe(0)
		expect((hot0?.[11 >>> 5] ?? 0) & (1 << (11 & 31))).toBe(0)

		const afterFirst = gated.advance(forcedOpen, 10)
		const inInner = gated.advance(afterFirst, 11)
		expect(inInner.phase).toBe('inner')
		expect(gated.bitset(inInner, vocabulary)).toStrictEqual(inner.bitset(inner.clear(), vocabulary))

		const delegatedEmpty = createSpanMask({ inner: NO_BITSET_MASK, open: [10], limit: 0 })
		const innerOnly = delegatedEmpty.advance(delegatedEmpty.clear(), 10)
		expect(delegatedEmpty.bitset(innerOnly, vocabulary)).toBeUndefined()

		expect(captureError(() => gated.bitset(s0, -1))).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() => invokeUnchecked(gated, gated.bitset, [{ key: 'bad' }, vocabulary])),
		).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('propagates BPE-safe force(), forced: false opt-out, unindexed fail-closed handoff, and safe repeat trimming', () => {
		const { tokenizer: tok, vocabulary } = createBpeSchemaTokenizer([['{', '"']])
		const nlId = 0x0a
		const oneOfDoc = {
			oneOf: [
				{
					type: 'object',
					properties: { abstain: { const: true }, reason: { type: 'string' } },
					required: ['abstain', 'reason'],
					additionalProperties: false,
				},
				{
					type: 'object',
					properties: { abstain: { const: false }, count: { type: 'integer' } },
					required: ['abstain', 'count'],
					additionalProperties: false,
				},
			],
		} as const

		// Handoff into indexed and unindexed oneOf BPE SchemaMasks never forces single-byte `{`.
		for (const vocabOpt of [vocabulary, undefined]) {
			const inner = createSchemaMask({
				grammar: compileSchemaGrammar(oneOfDoc),
				tokenizer: tok,
				...(vocabOpt === undefined ? {} : { vocabulary: vocabOpt }),
			})
			const span = createSpanMask({ inner, open: [nlId], limit: 4 })
			const sInner = span.advance(span.clear(), nlId)
			expect(sInner.phase).toBe('inner')
			expect(span.force(sInner)).toBeUndefined()
		}

		// With `forced: false`, SpanMask still forces `open` at `limit`, returns `undefined` in `inner`, and supports `repeat: true`.
		const noForceInner = createSchemaMask({
			grammar: compileSchemaGrammar({ const: 'ok' }),
			tokenizer: tok,
			vocabulary,
			forced: false,
		})
		const spanNoForce = createSpanMask({
			inner: noForceInner,
			open: [nlId],
			limit: 1,
			repeat: true,
		})
		const atLimit = spanNoForce.advance(spanNoForce.clear(), 0x20)
		expect(spanNoForce.force(atLimit)).toStrictEqual([nlId])
		const insideNoForce = spanNoForce.advance(atLimit, nlId)
		expect(insideNoForce.phase).toBe('inner')
		expect(spanNoForce.force(insideNoForce)).toBeUndefined()

		// Repeat trimming stops BEFORE pushing any token on which inner.advance throws.
		const throwingSpan = createSpanMask({ inner: THROWING_FORCE_MASK, open: [nlId], repeat: true })
		const entered = throwingSpan.advance(throwingSpan.clear(), nlId)
		expect(throwingSpan.force(entered)).toStrictEqual([1])

		const immediateThrowSpan = createSpanMask({
			inner: IMMEDIATE_THROW_FORCE_MASK,
			open: [nlId],
			repeat: true,
		})
		const enteredImmediate = immediateThrowSpan.advance(immediateThrowSpan.clear(), nlId)
		expect(immediateThrowSpan.force(enteredImmediate)).toBeUndefined()
	})
})
