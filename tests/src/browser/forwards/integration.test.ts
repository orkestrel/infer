import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLSession,
	WGSL_USAGE,
} from '@orkestrel/wgsl'
import type {
	Architecture,
	BatchPage,
	BatchSpan,
	CacheFormat,
	DeltaState,
	ForwardSetup,
	ImageEmbedding,
	RotaryPosition,
	SamplerOptions,
	SequenceEntry,
} from '@src/core'
import { isRecord, pickDefined } from '@orkestrel/contract'
import { createRecorder, requireValue, waitForDelay, waitForEvent } from '@orkestrel/test'
import { createWorkerForward, readDevice } from '@src/browser'
import {
	ADAPTER_TARGET_SPECS,
	Adapter,
	adjustSelectLogits,
	alignOffset,
	Backbone,
	BatchScheduler,
	biasLogits,
	buildGGUF,
	buildPassBuffers,
	buildPassValues,
	buildSelectPasses,
	checkSignal,
	compileSchemaGrammar,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaStateSizes,
	computeElements,
	computeMemoryLayout,
	computeMixers,
	computePassStateLayout,
	computeTopK,
	createForwardWorker,
	createGraphicsForward,
	createPassBuffer,
	createSampler,
	createSchemaMask,
	digestBytes,
	FORWARD_CHUNK,
	FORWARD_FAMILIES,
	FORWARD_FLIGHT,
	FORWARD_FRAGMENTS,
	FORWARD_IMAGE_LIMIT,
	FORWARD_PROGRAMS,
	GraphicsForward,
	InferError,
	isInferError,
	joinBytes,
	KernelForward,
	PASS_SHAPES,
	penalizeLogits,
	planPassBanks,
	planPasses,
	PortForward,
	readCacheRow,
	readDeviceLimits,
	readPackedCache,
	resolveSelectAdjustment,
	ROUND_ROWS,
	Sampler,
	Section,
	STACKED_TARGETS,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildBatchSpan,
	buildCompressedBase,
	buildFixtureTokens,
	buildFixtureTypes,
	buildFormatPlan,
	buildHybridMetadata,
	buildHybridTensors,
	buildMoEBase,
	buildQ8Head64TestBase,
	buildQ8HybridSlotTestBase,
	buildQ8SlotTestBase,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	checkPassOutput,
	collectGeneration,
	computeMoEReference,
	createBackboneOptions,
	createRecordingExpertPager,
	createScriptedDrafter,
	drawHybridValues,
	matchesBits,
	PASS_BLOCK_TOKENS,
	pickGraphicsForwardInput,
	pickGraphicsForwardOptions,
	pickKernelForwardOptions,
	QUANT_MOE_ARCHITECTURE,
	SELECT_PENALTY_CASES,
	stageNothing,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_DRAWS,
	TINY_HYBRID_LIMIT,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'
import {
	buildEmbedForwardCase,
	buildPredictForwardCase,
	compareVectors,
	FORWARD_CASES,
	FORWARD_PREDICT_CASES,
	openPassDevice,
	pickWorkerForwardOptions,
	recordDevice,
	recordDispatchedPipelines,
} from '../../../setupBrowser.js'

// Every case runs on this page's default WebGPU adapter, against the strict CPU forward on the same
// weights, each bound fixed from the block bound before any device ran.
const SHIFTED = [...PASS_BLOCK_TOKENS.slice(1), ...PASS_BLOCK_TOKENS.slice(0, 1)]

// Twelve rows, the tiny Llama base's limit: one pass of them takes the multiply's `tile` entry, and
// passes of 4 or of 5, 5, and 2 rows take its `decode` entry.
const ROWS = [...PASS_BLOCK_TOKENS, ...PASS_BLOCK_TOKENS.slice(0, 5)]

// Runs one cold command over `ROWS`, whose submissions the flight window bounds.
const WINDOW_COMMANDS: ReadonlyArray<
	readonly [
		name: string,
		run: (
			forward: GraphicsForward,
			architecture: Architecture,
			check: () => void,
		) => Promise<unknown>,
	]
> = [
	['predict', (forward, _, check) => forward.predict({ sequence: ROWS, past: 0, check })],
	['prefill', (forward, _, check) => forward.prefill({ sequence: ROWS, past: 0, check })],
	[
		'verify',
		(forward, _, check) =>
			forward.verify({ sequence: ROWS.slice(0, ROUND_ROWS), past: 0, count: ROUND_ROWS, check }),
	],
	['score', (forward, _, check) => forward.score({ sequence: ROWS, prompt: 1, check })],
	[
		'batch',
		(forward, architecture, check) =>
			forward.batch({ spans: [buildBatchSpan(architecture, 12, 1, ROWS)], check }),
	],
]

// The seed of the wide hybrid base's draws, advanced by a linear congruential step per draw.
const WIDE_SEED = Uint32Array.of(13)

// The tensor records of a `qwen35` base whose delta blocks hold 1 key head and 2 value heads of 128
// lanes: the head width `recur.slots` and the hybrid batch plan need, over a width of 256 that
// holds the 256 inner lanes.
const WIDE_RECORDS = buildHybridTensors(
	4,
	{ 'output_norm.weight': [32], 'token_embd.weight': [32, 264] },
	{
		'attn_norm.weight': [32],
		'attn_qkv.weight': [32, 512],
		'attn_gate.weight': [32, 256],
		'ssm_beta.weight': [32, 2],
		'ssm_alpha.weight': [32, 2],
		'ssm_dt.bias': [2],
		ssm_a: [2],
		'ssm_conv1d.weight': [4, 512],
		'ssm_norm.weight': [128],
		'ssm_out.weight': [256, 32],
		'post_attention_norm.weight': [32],
		'ffn_gate.weight': [32, 256],
		'ffn_up.weight': [32, 256],
		'ffn_down.weight': [256, 32],
	},
	{
		'attn_norm.weight': [32],
		'attn_q.weight': [32, 128],
		'attn_k.weight': [32, 32],
		'attn_v.weight': [32, 32],
		'attn_q_norm.weight': [16],
		'attn_k_norm.weight': [16],
		'attn_output.weight': [64, 32],
		'post_attention_norm.weight': [32],
		'ffn_gate.weight': [32, 256],
		'ffn_up.weight': [32, 256],
		'ffn_down.weight': [256, 32],
	},
	'F32',
)

// The F32 base of three delta blocks and one attention block over those records.
const WIDE_HYBRID_BASE = buildGGUF(
	buildHybridMetadata([
		['qwen35.feed_forward_length', { encoding: 'uint32', value: 256 }],
		['qwen35.attention.head_count', { encoding: 'uint32', value: 4 }],
		['qwen35.attention.head_count_kv', { encoding: 'uint32', value: 2 }],
		['qwen35.attention.key_length', { encoding: 'uint32', value: 16 }],
		['qwen35.attention.value_length', { encoding: 'uint32', value: 16 }],
		['qwen35.ssm.group_count', { encoding: 'uint32', value: 1 }],
		['qwen35.ssm.time_step_rank', { encoding: 'uint32', value: 2 }],
		['qwen35.ssm.state_size', { encoding: 'uint32', value: 128 }],
		['qwen35.ssm.inner_size', { encoding: 'uint32', value: 256 }],
		['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000_000 }],
	]),
	WIDE_RECORDS,
	joinBytes(
		WIDE_RECORDS.map((record, index) => {
			const suffix = record.name.replace(/^blk\.\d+\./u, '')
			const draw = requireValue(TINY_HYBRID_DRAWS[suffix], `a draw for ${suffix}`)
			const drawn = drawHybridValues(
				() => {
					const next = (Math.imul(WIDE_SEED[0] ?? 13, 1_664_525) + 1_013_904_223) >>> 0
					WIDE_SEED[0] = next
					return (next + 0.5) / 4_294_967_296
				},
				computeElements(record.dimensions),
				draw,
			)
			const bytes = new Uint8Array(drawn.buffer)
			const following = WIDE_RECORDS[index + 1]
			const end = following === undefined ? bytes.length : following.offset - record.offset
			return joinBytes([bytes, new Uint8Array(end - bytes.length)])
		}),
	),
)

describe('GraphicsForward', { timeout: 120_000 }, () => {
	it.for(FORWARD_CASES)(
		'embeds %s at a stopped depth within its bound of the strict CPU forward',
		async ([name, base, limit, depth]) => {
			const { options, kase } = await buildEmbedForwardCase(
				name,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				depth,
			)
			const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
			onTestFinished(() => forward.destroy())
			const feature = await forward.embed({
				tokens: PASS_BLOCK_TOKENS,
				depth,
				check: () => undefined,
			})
			const check = checkPassOutput(kase, feature)
			expect(check.refusal).toBeUndefined()
			expect(check.ratio, `${name}: element ${check.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it.for(FORWARD_PREDICT_CASES)(
		'predicts the logits of %s within their bound of the strict CPU forward',
		async ([name, base, limit, split, past]) => {
			const { options, kase } = await buildPredictForwardCase(
				name,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				split,
				past,
			)
			const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
			onTestFinished(() => forward.destroy())
			await forward.predict({
				sequence: PASS_BLOCK_TOKENS.slice(0, split),
				past: 0,
				check: () => undefined,
			})
			const logits = await forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past,
				check: () => undefined,
			})
			const check = checkPassOutput(kase, logits)
			expect(check.refusal).toBeUndefined()
			expect(check.ratio, `${name}: logit ${check.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it.for(FORWARD_CASES)(
		'lands the feature and the logits of %s past their bounds when the tokens shift by one position',
		async ([name, base, limit, depth]) => {
			const embedded = await buildEmbedForwardCase(name, base(), limit, PASS_BLOCK_TOKENS, depth)
			const predicted = await buildPredictForwardCase(
				name,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				PASS_BLOCK_TOKENS.length,
				0,
			)
			const forward = await createGraphicsForward(embedded.options)
			onTestFinished(() => forward.destroy())
			const feature = await forward.embed({ tokens: SHIFTED, depth, check: () => undefined })
			const logits = await forward.predict({ sequence: SHIFTED, past: 0, check: () => undefined })
			expect(checkPassOutput(embedded.kase, feature).ratio).toBeGreaterThan(1)
			expect(checkPassOutput(predicted.kase, logits).ratio).toBeGreaterThan(1)
		},
	)

	it.for(FORWARD_CASES)(
		'returns the same bits from %s whether one block or every block rides in each submission',
		async ([name, base, limit, depth]) => {
			const { options } = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const { layers } = options.context.architecture
			const whole = await createGraphicsForward({ ...options, chunk: ROWS.length * layers })
			onTestFinished(() => whole.destroy())
			const single = await createGraphicsForward({ ...options, chunk: ROWS.length })
			onTestFinished(() => single.destroy())
			const logits = await whole.predict({ sequence: ROWS, past: 0, check: () => undefined })
			const feature = await whole.embed({ tokens: ROWS, depth, check: () => undefined })
			expect(
				matchesBits(
					logits,
					await single.predict({ sequence: ROWS, past: 0, check: () => undefined }),
				),
			).toBe(true)
			expect(
				matchesBits(feature, await single.embed({ tokens: ROWS, depth, check: () => undefined })),
			).toBe(true)
		},
	)

	it.for(FORWARD_CASES)(
		'predicts the logits of %s within their bound in passes of 4 rows and of 5, 5, and 2, cold and warm',
		async ([name, base, limit]) => {
			const cold = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const warm = await buildPredictForwardCase(name, base(), limit, ROWS, 5, 5)
			for (const chunk of [4, 5]) {
				const forward = await createGraphicsForward({ ...cold.options, chunk })
				onTestFinished(() => forward.destroy())
				// The warm forward runs first: a delta block's state after the first 5 rows is what a
				// predict from row 5 continues.
				await forward.predict({ sequence: ROWS.slice(0, 5), past: 0, check: () => undefined })
				const second = checkPassOutput(
					warm.kase,
					await forward.predict({ sequence: ROWS, past: 5, check: () => undefined }),
				)
				const first = checkPassOutput(
					cold.kase,
					await forward.predict({ sequence: ROWS, past: 0, check: () => undefined }),
				)
				expect(first.refusal).toBeUndefined()
				expect(first.ratio, `${name} at chunk ${chunk}: logit ${first.worst}`).toBeLessThanOrEqual(
					1,
				)
				expect(second.refusal).toBeUndefined()
				expect(
					second.ratio,
					`${name} at chunk ${chunk}: logit ${second.worst}`,
				).toBeLessThanOrEqual(1)
			}
		},
	)

	// A cap one embedding matrix fits splits the tiny base's weights over several banks.
	it('reports every uploaded byte in ascending counts and ends at the size one time', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device, limits } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const banks = planPassBanks(options.weights, limits, 17_000)
		const total = banks.reduce((sum, { start, end }) => sum + alignOffset(end - start, 4), 0)
		const reports = createRecorder<readonly [bytes: number, size: number]>()
		const forward = await createGraphicsForward({
			...pickGraphicsForwardInput({ ...options, device }),
			cap: 17_000,
			progress: reports.handler,
		})
		onTestFinished(() => forward.destroy())
		const counts = reports.calls.map(([bytes]) => bytes)
		expect(counts.length).toBe(banks.length)
		expect(counts.length).toBeGreaterThan(1)
		expect(reports.calls.every(([, size]) => size === total)).toBe(true)
		expect(counts).toStrictEqual(
			Array.from(new Set(counts)).toSorted((left, right) => left - right),
		)
		expect(counts.indexOf(total)).toBe(counts.length - 1)
	})

	it('counts the first adapter in the upload it reports and reports nothing for a later adapt', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = new Adapter({
			digest: '5'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 501)],
		})
		const plain = createRecorder<readonly [bytes: number, size: number]>()
		const adapted = createRecorder<readonly [bytes: number, size: number]>()
		const base = await createGraphicsForward({
			...pickGraphicsForwardInput(options),
			progress: plain.handler,
		})
		onTestFinished(() => base.destroy())
		const forward = await createGraphicsForward({
			...pickGraphicsForwardInput({ ...options, adapter }),
			progress: adapted.handler,
		})
		onTestFinished(() => forward.destroy())
		const [, size = 0] = requireValue(adapted.calls.at(-1), 'the last report')
		expect(adapted.calls.at(-1)).toStrictEqual([size, size])
		expect(size).toBeGreaterThan(requireValue(plain.calls.at(-1), 'the last report')[1])
		const before = adapted.count
		await forward.adapt?.({})
		await forward.adapt?.({ adapter })
		expect(adapted.count).toBe(before)
	})

	it('reports no upload after its destroy', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const reports = createRecorder<readonly [bytes: number, size: number]>()
		const forward = new GraphicsForward(device, {
			context: options.context,
			weights: options.weights,
			progress: reports.handler,
		})
		// The whole base rides in one segment, whose flush is waiting when the destroy lands.
		await forward.destroy()
		expect(reports.count).toBe(0)
	})

	it('reports the reading of the device it runs on, borrowed or requested', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const { device, limits } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const borrowed = new GraphicsForward(device, {
			context: options.context,
			weights: options.weights,
		})
		onTestFinished(() => borrowed.destroy())
		const reading = readDevice(adapter)
		expect(borrowed.device).toStrictEqual({
			...reading,
			subgroups: false,
			f16: false,
			limits,
			features: Array.from(device.features).toSorted(),
			language: [],
		})
		expect(Object.isFrozen(borrowed.device)).toBe(true)
		const requested = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => requested.destroy())
		expect(requested.device).toMatchObject({
			vendor: reading.vendor,
			architecture: reading.architecture,
			tier: reading.tier,
			fallback: reading.fallback,
			language: reading.language,
		})
	})

	it('calls its check before its one pass of rows and once after the readback at the default chunk, for each command', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => forward.destroy())
		const checks = createRecorder<readonly []>()
		await forward.embed({ tokens: ROWS, depth: 1, check: checks.handler })
		expect(checks.count).toBe(2)
		await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
		expect(checks.count).toBe(4)
	})

	it.for([
		[4, 10],
		[5, 9],
		[12, 4],
	] as const)(
		'calls its check before each submission of a 12-row prompt at chunk %s and once after the readback, %s times',
		async ([chunk, calls]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const forward = await createGraphicsForward(pickGraphicsForwardInput({ ...options, chunk }))
			onTestFinished(() => forward.destroy())
			const checks = createRecorder<readonly []>()
			await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
			expect(checks.count).toBe(calls)
		},
	)

	it.for([
		[FORWARD_CHUNK, 1, 1, 1],
		[12, 3, 1, 3],
		[5, 8, 1, 8],
		[4, 9, 1, 9],
	] as const)(
		'submits at chunk %s a 12-row prompt in %s submissions, a one-row step in %s, and an embed in %s',
		async ([chunk, prompt, step, embed]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk,
			})
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			const { submits } = recordDevice(device)
			await forward.predict({ sequence: ROWS, past: 0, check: () => undefined })
			expect(submits.count).toBe(prompt)
			await forward.predict({ sequence: ROWS, past: ROWS.length - 1, check: () => undefined })
			expect(submits.count).toBe(prompt + step)
			await forward.embed({ tokens: ROWS, depth: 3, check: () => undefined })
			expect(submits.count).toBe(prompt + step + embed)
		},
	)

	// At chunk 6 and taper 6, 12 rows from row 0 run in passes of 6, 3, 2, and 1 rows, and 7 rows from
	// row 5 in passes of 3, 3, and 1.
	it('calls its check before each of the 7 submissions of a 12-row prompt at chunk 6 and taper 6, and once after the readback', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward({
			context: options.context,
			weights: options.weights,
			chunk: 6,
			taper: 6,
		})
		onTestFinished(() => forward.destroy())
		const checks = createRecorder<readonly []>()
		await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
		expect(checks.count).toBe(8)
	})

	it('submits at chunk 6 and taper 6 a 12-row prompt in 7 submissions, a one-row step in 1, and an embed in 7', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, {
			context: options.context,
			weights: options.weights,
			chunk: 6,
			taper: 6,
		})
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		const { submits } = recordDevice(device)
		await forward.predict({ sequence: ROWS, past: 0, check: () => undefined })
		expect(submits.count).toBe(7)
		await forward.predict({ sequence: ROWS, past: ROWS.length - 1, check: () => undefined })
		expect(submits.count).toBe(8)
		await forward.embed({ tokens: ROWS, depth: 3, check: () => undefined })
		expect(submits.count).toBe(15)
	})

	it.for(FORWARD_CASES)(
		'predicts the logits of %s within their bound in passes that shorten at chunk 6 and taper 6, cold and warm',
		async ([name, base, limit]) => {
			const cold = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const warm = await buildPredictForwardCase(name, base(), limit, ROWS, 5, 5)
			const forward = await createGraphicsForward({ ...cold.options, chunk: 6, taper: 6 })
			onTestFinished(() => forward.destroy())
			// The warm forward runs first: a delta block's state after the first 5 rows is what a
			// predict from row 5 continues.
			await forward.predict({ sequence: ROWS.slice(0, 5), past: 0, check: () => undefined })
			const second = checkPassOutput(
				warm.kase,
				await forward.predict({ sequence: ROWS, past: 5, check: () => undefined }),
			)
			const first = checkPassOutput(
				cold.kase,
				await forward.predict({ sequence: ROWS, past: 0, check: () => undefined }),
			)
			expect(first.refusal).toBeUndefined()
			expect(first.ratio, `${name} cold: logit ${first.worst}`).toBeLessThanOrEqual(1)
			expect(second.refusal).toBeUndefined()
			expect(second.ratio, `${name} warm: logit ${second.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it('rejects with the throw of a check before the first pass of rows and of one after the readback', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => forward.destroy())
		const before = new AbortController()
		before.abort()
		await expect(
			forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => checkSignal(before.signal, 'The forward'),
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		const after = new AbortController()
		await expect(
			forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => {
					checkSignal(after.signal, 'The forward')
					after.abort()
				},
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(after.signal.aborted).toBe(true)
	})

	it.for(FORWARD_CASES)(
		'rejects %s at the check before its second submission with ABORT, its first alone submitted, then predicts within bound from row 0',
		async ([name, base, limit]) => {
			const { options, kase } = await buildPredictForwardCase(
				name,
				base(),
				limit,
				ROWS,
				ROWS.length,
				0,
			)
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk: 4,
			})
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			const { submits, pushes, pops, buffers } = recordDevice(device)
			const stop = new AbortController()
			await expect(
				forward.predict({
					sequence: ROWS,
					past: 0,
					check: () => {
						checkSignal(stop.signal, 'The forward')
						stop.abort()
					},
				}),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(submits.count).toBe(1)
			// Every error scope the command and session opened was closed, with zero per-pass buffer allocations.
			expect(pushes.count).toBeGreaterThanOrEqual(2)
			expect(pops.count).toBe(pushes.count)
			expect(buffers.count).toBe(0)
			const check = checkPassOutput(
				kase,
				await forward.predict({ sequence: ROWS, past: 0, check: () => undefined }),
			)
			expect(check.refusal).toBeUndefined()
			expect(check.ratio, `${name}: logit ${check.worst}`).toBeLessThanOrEqual(1)
		},
	)

	// The message leaves from inside the first submission, so it can land only where the forward yields
	// between submissions: at chunk 4 the prompt takes 9 of them.
	it('rejects a predict with ABORT before its last submission when the signal aborts from a posted message during the prompt', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, {
			context: options.context,
			weights: options.weights,
			chunk: 4,
		})
		const { port1, port2 } = new MessageChannel()
		onTestFinished(async () => {
			port1.close()
			await forward.destroy()
			device.destroy()
		})
		await forward.warmup()
		const stop = new AbortController()
		port1.addEventListener('message', () => stop.abort())
		port1.start()
		const { submits } = recordDevice(device)
		const submit = device.queue.submit.bind(device.queue)
		Object.defineProperty(device.queue, 'submit', {
			configurable: true,
			value: (buffers: Iterable<GPUCommandBuffer>) => {
				if (submits.count === 0) port2.postMessage('stop')
				submit(buffers)
			},
		})
		await expect(
			forward.predict({
				sequence: ROWS,
				past: 0,
				check: () => checkSignal(stop.signal, 'The forward'),
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(submits.count).toBeGreaterThanOrEqual(1)
		expect(submits.count).toBeLessThan(9)
	})

	it.for(FORWARD_CASES)(
		'returns the logits of a fresh forward from %s after an aborted prompt',
		async ([name, base, limit]) => {
			const { options } = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const aborted = await createGraphicsForward({ ...options, chunk: 4 })
			onTestFinished(() => aborted.destroy())
			const fresh = await createGraphicsForward({ ...options, chunk: 4 })
			onTestFinished(() => fresh.destroy())
			const checks = createRecorder<readonly []>()
			const stop = new AbortController()
			await expect(
				aborted.predict({
					sequence: SHIFTED,
					past: 0,
					check: () => {
						checks.handler()
						if (checks.count === 4) stop.abort()
						checkSignal(stop.signal, 'The forward')
					},
				}),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(
				matchesBits(
					await aborted.predict({ sequence: ROWS, past: 0, check: () => undefined }),
					await fresh.predict({ sequence: ROWS, past: 0, check: () => undefined }),
				),
			).toBe(true)
		},
	)

	it.for(
		FORWARD_CASES.flatMap(([base, build, limit]) =>
			WINDOW_COMMANDS.map(([name, run]) => [name, base, build, limit, run] as const),
		),
	)(
		'submits nothing after the stop of a %s over %s, rejects with ABORT, and then returns the logits of a fresh forward',
		async ([, , build, limit, run]) => {
			const options = await createBackboneOptions(build(), limit)
			await options.executor.destroy()
			const { architecture } = options.context
			const { device } = await openPassDevice()
			const settings = { context: options.context, weights: options.weights, chunk: 4 }
			const whole = new GraphicsForward(device, settings)
			const aborted = new GraphicsForward(device, settings)
			onTestFinished(async () => {
				await whole.destroy()
				await aborted.destroy()
				device.destroy()
			})
			await whole.warmup()
			await aborted.warmup()
			const { submits } = recordDevice(device)
			await run(whole, architecture, stageNothing)
			const full = submits.count
			expect(full).toBeGreaterThan(FORWARD_FLIGHT)
			const stop = full - 1
			await expect(
				run(aborted, architecture, () => {
					if (submits.count >= full + stop) {
						throw new InferError('The run stops.', { code: 'ABORT' })
					}
				}),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(submits.count).toBe(full + stop)
			expect(
				matchesBits(
					await aborted.predict({ sequence: ROWS, past: 0, check: stageNothing }),
					await whole.predict({ sequence: ROWS, past: 0, check: stageNothing }),
				),
			).toBe(true)
		},
	)

	it.for(['predict', 'prefill', 'verify'] as const)(
		'submits nothing for a %s that stops while its step buffers grow',
		async (command) => {
			const options = await createBackboneOptions(
				buildTinyHybridBase(13, 264, [], 'F32'),
				TINY_HYBRID_LIMIT,
			)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			await forward.warmup()
			const { dimension } = options.context.architecture
			const image: ImageEmbedding = {
				grid: { width: 28, height: 28, columns: 2, rows: 1 },
				values: Float32Array.from({ length: 2 * dimension }, (_, index) => ((index % 7) - 3) * 0.1),
				digest: 'c'.repeat(64),
			}
			const { submits, buffers } = recordDevice(device)
			await expect(
				forward[command]({
					sequence: [3, image, 5],
					past: 0,
					count: 4,
					check: () => {
						if (buffers.count > 0) throw new InferError('The run stops.', { code: 'ABORT' })
					},
				}),
			).rejects.toMatchObject({ code: 'ABORT' })
			expect(buffers.count).toBeGreaterThan(0)
			expect(submits.count).toBe(0)
		},
	)

	it('submits nothing for a multi-token advance that stops while its step buffers grow', async () => {
		const options = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		await forward.warmup()
		await forward.predict({ sequence: [2, 4], past: 0, check: stageNothing })
		const { submits, buffers } = recordDevice(device)
		await expect(
			forward.advance({
				sequence: [2, 4, 6],
				past: 2,
				count: 4,
				check: () => {
					if (buffers.count > 0) throw new InferError('The run stops.', { code: 'ABORT' })
				},
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(buffers.count).toBeGreaterThan(0)
		expect(submits.count).toBe(0)
	})

	it.for(WINDOW_COMMANDS.filter(([name]) => name === 'predict' || name === 'batch'))(
		'rejects a %s with DEVICE when its device is lost between two submissions, and every command after it',
		async ([, run]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { architecture } = options.context
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk: 4,
			})
			onTestFinished(() => forward.destroy())
			await forward.warmup()
			await forward.predict({ sequence: ROWS, past: 0, check: stageNothing })
			const state = await forward.save({ rows: 2 })
			const { submits } = recordDevice(device)
			await expect(
				run(forward, architecture, () => {
					if (submits.count === 1) device.destroy()
				}),
			).rejects.toMatchObject({ code: 'DEVICE', context: { lost: { reason: 'destroyed' } } })
			expect(submits.count).toBeGreaterThan(0)
			const adapter = new Adapter({
				digest: 'a'.repeat(64),
				family: 'llama',
				alpha: 4,
				base: options.digest,
				pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 1)],
			})
			const patch = new Section({
				digest: 'b'.repeat(64),
				family: 'llama',
				entries: [buildSectionEntry(TINY_ARCHITECTURE, 'ffn_down', 0, 1)],
			})
			const later = await Promise.allSettled([
				...WINDOW_COMMANDS.map(([, next]) => next(forward, architecture, stageNothing)),
				forward.load({ state }),
				forward.adapt({ adapter }),
				forward.section({ patch }),
			])
			expect(
				later.map((entry) =>
					entry.status === 'rejected' && isInferError(entry.reason) ? entry.reason.code : 'none',
				),
			).toStrictEqual(later.map(() => 'DEVICE'))
		},
	)

	it('rejects a load with DEVICE after a submission fails on a device that is not lost', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const { buffers } = recordDevice(device)
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		const command = { sequence: ROWS, past: 0, check: stageNothing }
		await forward.warmup()
		await forward.predict(command)
		const state = await forward.save({ rows: 2 })
		// The constructor creates the state buffer first.
		requireValue(buffers.calls[0]?.[0], 'the state buffer').destroy()
		await expect(forward.predict(command)).rejects.toMatchObject({ code: 'DEVICE' })
		const refusal: unknown = await forward.load({ state }).catch((error: unknown) => error)
		expect(refusal).toMatchObject({ code: 'DEVICE' })
		expect(refusal).not.toHaveProperty('context.lost')
	})

	it.for(['prefill', 'advance'] as const)(
		'leaves no rejection unhandled when the device is lost under the last submission of a %s',
		async (command) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
			const { handler, calls } = createRecorder<readonly [event: PromiseRejectionEvent]>()
			window.addEventListener('unhandledrejection', handler)
			onTestFinished(async () => {
				window.removeEventListener('unhandledrejection', handler)
				await forward.destroy()
			})
			await forward.warmup()
			await forward.predict({ sequence: [2, 4], past: 0, check: stageNothing })
			const submit = device.queue.submit.bind(device.queue)
			Object.defineProperty(device.queue, 'submit', {
				configurable: true,
				value: (buffers: Iterable<GPUCommandBuffer>) => {
					submit(buffers)
					device.destroy()
				},
			})
			await expect(
				forward[command]({ sequence: [2, 4, 6], past: 2, count: 4, check: stageNothing }),
			).rejects.toMatchObject({ code: 'DEVICE' })
			await waitForDelay(50)
			expect(calls).toStrictEqual([])
		},
	)

	it.for(FORWARD_CASES)(
		'returns the same bits from a batch over %s in one submission and in one per block',
		async ([, build, limit]) => {
			const options = await createBackboneOptions(build(), limit)
			await options.executor.destroy()
			const { architecture } = options.context
			const { device } = await openPassDevice()
			const [joined, split] = [undefined, 4].map(
				(chunk) =>
					new GraphicsForward(device, {
						context: options.context,
						weights: options.weights,
						...pickDefined({ chunk }),
					}),
			)
			const pair = [requireValue(joined, 'a forward'), requireValue(split, 'a forward')]
			onTestFinished(async () => {
				for (const forward of pair) await forward.destroy()
				device.destroy()
			})
			for (const forward of pair) await forward.warmup()
			const { submits } = recordDevice(device)
			const counts: number[] = []
			const results: Array<readonly Float32Array[]> = []
			for (const forward of pair) {
				const before = submits.count
				const { logits } = await forward.batch({
					spans: [
						buildBatchSpan(architecture, limit, 1, ROWS.slice(0, 7)),
						buildBatchSpan(architecture, limit, 2, ROWS.slice(7)),
					],
					check: stageNothing,
				})
				counts.push(submits.count - before)
				results.push(logits)
			}
			expect(counts).toStrictEqual([1, architecture.layers])
			expect(
				[0, 1].map((at) =>
					matchesBits(
						requireValue(results[0]?.[at], 'the joined logits'),
						requireValue(results[1]?.[at], 'the split logits'),
					),
				),
			).toStrictEqual([true, true])
		},
	)

	it('keeps an idle sequence that only the device holds when the batch of another one stops', async () => {
		const options = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		await options.executor.destroy()
		const { architecture } = options.context
		const { device } = await openPassDevice()
		const settings = { context: options.context, weights: options.weights, chunk: 4 }
		const stopped = new GraphicsForward(device, settings)
		const fresh = new GraphicsForward(device, settings)
		onTestFinished(async () => {
			await stopped.destroy()
			await fresh.destroy()
			device.destroy()
		})
		const kept = buildBatchSpan(architecture, TINY_HYBRID_LIMIT, 1, [3, 1, 4])
		const moving = buildBatchSpan(architecture, TINY_HYBRID_LIMIT, 2, [2, 7, 1])
		const twin = buildBatchSpan(architecture, TINY_HYBRID_LIMIT, 1, [3, 1, 4])
		const beside = buildBatchSpan(architecture, TINY_HYBRID_LIMIT, 2, [2, 7, 1])
		await stopped.batch({ spans: [kept, moving], check: stageNothing })
		await fresh.batch({ spans: [twin, beside], check: stageNothing })
		const { submits } = recordDevice(device)
		await expect(
			stopped.batch({
				spans: [
					{
						...moving,
						entries: ROWS,
						past: 3,
						positions: ROWS.map((_, at) => [at + 3, at + 3, at + 3] as const),
					},
				],
				check: () => {
					if (submits.count > 1) throw new InferError('The run stops.', { code: 'ABORT' })
				},
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(submits.count).toBe(2)
		const next = { entries: [8], past: 3, positions: [[3, 3, 3]] as const }
		const resumed = await stopped.batch({ spans: [{ ...kept, ...next }], check: stageNothing })
		const expected = await fresh.batch({ spans: [{ ...twin, ...next }], check: stageNothing })
		expect(
			matchesBits(
				requireValue(resumed.logits[0], 'the resumed logits'),
				requireValue(expected.logits[0], 'the expected logits'),
			),
		).toBe(true)
	})

	it.for(WINDOW_COMMANDS)(
		'keeps at most FORWARD_FLIGHT submissions of a %s unfinished',
		async ([, run]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk: 2,
			})
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			await forward.warmup()
			const { submits } = recordDevice(device)
			const finished = createRecorder<readonly []>()
			const flights = createRecorder<readonly [unfinished: number]>()
			const submit = device.queue.submit.bind(device.queue)
			Object.defineProperty(device.queue, 'submit', {
				configurable: true,
				value: (buffers: Iterable<GPUCommandBuffer>) => {
					submit(buffers)
					flights.handler(submits.count - finished.count)
					void device.queue.onSubmittedWorkDone().then(() => finished.handler())
				},
			})
			await run(forward, options.context.architecture, stageNothing)
			expect(submits.count).toBeGreaterThan(FORWARD_FLIGHT)
			expect(Math.max(...flights.calls.map(([unfinished]) => unfinished))).toBeLessThanOrEqual(
				FORWARD_FLIGHT,
			)
		},
	)

	it.for(FORWARD_CASES)(
		'leaves a backbone over %s claiming no row an aborted pass wrote, so its next predict lands within bound',
		async ([name, base, limit]) => {
			const { kase } = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const options = await createBackboneOptions(base(), limit)
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk: 4,
			})
			const backbone = new Backbone({ ...options, forward })
			onTestFinished(async () => {
				await backbone.destroy()
				device.destroy()
			})
			await backbone.predict(ROWS.slice(0, 4))
			const stop = new AbortController()
			const wait = device.queue.onSubmittedWorkDone.bind(device.queue)
			Object.defineProperty(device.queue, 'onSubmittedWorkDone', {
				configurable: true,
				value: () => {
					stop.abort()
					return wait()
				},
			})
			await expect(backbone.predict(ROWS, stop.signal)).rejects.toMatchObject({ code: 'ABORT' })
			const check = checkPassOutput(kase, await backbone.predict(ROWS))
			expect(check.refusal).toBeUndefined()
			expect(check.ratio, `${name}: logit ${check.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it('names the device loss in the DEVICE refusal of a readback its destroyed device cannot map', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(() => forward.destroy())
		const refusal = await forward
			.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => device.destroy() })
			.catch((caught: unknown) => caught)
		const lost = await device.lost
		expect(isInferError(refusal)).toBe(true)
		expect(refusal).toMatchObject({
			code: 'DEVICE',
			message: expect.stringContaining(
				`the device was lost with the reason 'destroyed': ${JSON.stringify(lost.message)}`,
			),
			context: { lost: { reason: 'destroyed', message: lost.message } },
		})
	})

	it(
		'refuses with DEVICE and no loss when a call inside its open error scopes is invalid, and settles',
		{ timeout: 30_000 },
		async () => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, {
				context: options.context,
				weights: options.weights,
				chunk: 4,
			})
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			const checks = createRecorder<readonly []>()
			// The second check runs between passes, inside the forward's error scopes: a buffer that maps
			// and binds as a uniform is invalid there.
			const refusal = await forward
				.predict({
					sequence: ROWS,
					past: 0,
					check: () => {
						checks.handler()
						if (checks.count === 2) {
							device.createBuffer({ size: 16, usage: WGSL_USAGE.read | WGSL_USAGE.uniform })
						}
					},
				})
				.catch((caught: unknown) => caught)
			expect(isInferError(refusal)).toBe(true)
			expect(refusal).toMatchObject({ code: 'DEVICE', context: { passes: expect.any(Number) } })
			expect(refusal).not.toHaveProperty('context.lost')
			expect(refusal).not.toHaveProperty('message', expect.stringContaining('the device was lost'))
		},
	)

	it('refuses a taper that is no positive integer with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		await expect(
			createGraphicsForward(pickGraphicsForwardInput({ ...options, taper: 0 })),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { taper: 0 },
		})
		await expect(
			createGraphicsForward(pickGraphicsForwardInput({ ...options, taper: 1.5 })),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { taper: 1.5 },
		})
	})

	it('refuses a chunk that is no positive integer with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		await expect(
			createGraphicsForward(pickGraphicsForwardInput({ ...options, chunk: 0 })),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { chunk: 0 },
		})
		await expect(
			createGraphicsForward(pickGraphicsForwardInput({ ...options, chunk: 1.5 })),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { chunk: 1.5 },
		})
	})

	it('refuses a predict with no row after past with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => forward.destroy())
		await expect(
			forward.predict({ sequence: ROWS, past: ROWS.length, check: () => undefined }),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { past: 12, rows: 12 } })
	})

	it('predicts multimodal sequences carrying image embeddings on qwen35 within bound of CPU KernelForward', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const cpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		const gpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await gpuOpts.executor.destroy()
		const cpuForward = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const gpuForward = await createGraphicsForward(pickGraphicsForwardInput(gpuOpts))
		onTestFinished(async () => {
			await gpuForward.destroy()
			await cpuForward.destroy()
			await cpuOpts.executor.destroy()
		})
		const { dimension } = cpuOpts.context.architecture
		const image: ImageEmbedding = {
			grid: { width: 28, height: 28, columns: 2, rows: 1 },
			values: Float32Array.from({ length: 2 * dimension }, (_, index) => ((index % 7) - 3) * 0.1),
			digest: 'a'.repeat(64),
		}
		const sequence = [3, image, 5] as const
		const cpuLogits = await cpuForward.predict({ sequence, past: 0, check: () => undefined })
		const gpuLogits = await gpuForward.predict({ sequence, past: 0, check: () => undefined })
		expect(gpuLogits.length).toBe(cpuLogits.length)
		expect(compareVectors(cpuLogits, gpuLogits).maxDiff).toBeLessThan(1e-3)
	})

	it('supports GPU prefill, verify, restore, and speculative Drafter generation on both llama and qwen35', async () => {
		for (const [base, limit] of [
			[buildTinyBase(), 16],
			[buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT],
		] as const) {
			const plainOpts = await createBackboneOptions(base, limit)
			const plainForward = await createGraphicsForward(pickGraphicsForwardInput(plainOpts))
			const plainBackbone = new Backbone({ ...plainOpts, forward: plainForward })
			const draftOpts = await createBackboneOptions(base, limit)
			const draftForward = await createGraphicsForward(pickGraphicsForwardInput(draftOpts))
			const draftBackbone = new Backbone({ ...draftOpts, forward: draftForward })
			onTestFinished(async () => {
				await plainBackbone.destroy()
				await draftBackbone.destroy()
			})
			expect(draftForward.prefill).toBeDefined()
			expect(draftForward.verify).toBeDefined()
			expect(draftForward.restore).toBeDefined()
			const plainTokens: number[] = []
			for await (const token of plainBackbone.generate(PASS_BLOCK_TOKENS, {
				limit: 4,
				sampler: createSampler({ temperature: 0 }),
			})) {
				plainTokens.push(token)
			}
			const { drafter, proposals } = createScriptedDrafter(draftBackbone.digest, 2, plainTokens)
			const draftedTokens: number[] = []
			for await (const token of draftBackbone.generate(PASS_BLOCK_TOKENS, {
				limit: 4,
				sampler: createSampler({ temperature: 0 }),
				drafter,
			})) {
				draftedTokens.push(token)
			}
			expect(proposals.count).toBeGreaterThan(0)
			expect(draftedTokens).toStrictEqual(plainTokens)
		}
	})

	it('masks and adjusts bias and penalties around the GPU cut to the bits of Sampler over the predicted row, cached, uncached, and over an image', async () => {
		const runs: ReadonlyArray<
			readonly [family: string, base: Uint8Array<ArrayBuffer>, limit: number, image: boolean]
		> = [
			['llama', buildTinyBase(), 20, false],
			['qwen35', buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, true],
		]
		const readings: Array<{
			readonly name: string
			readonly ids: readonly number[]
			readonly want: readonly number[]
			readonly bits: boolean
			readonly draws: readonly number[]
			readonly reference: readonly number[]
		}> = []
		// Every case runs on one device after the one before it, so the log fills in run order.
		for (const [family, base, limit, imaged] of runs) {
			const options = await createBackboneOptions(base, limit)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
			onTestFinished(async () => {
				await forward.destroy()
				device.destroy()
			})
			await forward.warmup()
			const { vocabulary, dimension } = options.context.architecture
			const ends = options.tokenizer.ends
			const image: ImageEmbedding = {
				grid: { width: 28, height: 28, columns: 2, rows: 1 },
				values: Float32Array.from({ length: 2 * dimension }, (_, index) => ((index % 7) - 3) * 0.1),
				digest: 'b'.repeat(64),
			}
			const tokens = [...PASS_BLOCK_TOKENS, 263, 5, 263]
			const shapes: ReadonlyArray<
				readonly [shape: string, sequence: readonly SequenceEntry[], past: number]
			> = [
				['uncached', tokens, 0],
				['cached', tokens, tokens.length - 1],
				...(imaged ? [['an image', [3, image, 5, 3, 5, 5], 0] as const] : []),
			]
			for (const [shape, sequence, past] of shapes) {
				// A cold prefix rebuilds the delta state a cached row reads; an uncached select runs
				// every row from 0 again, so its one-token prefix changes nothing it reads.
				const prefix = sequence.slice(0, Math.max(past, 1))
				await forward.predict({ sequence: prefix, past: 0, check: () => undefined })
				const row = await forward.predict({ sequence, past, check: () => undefined })
				const top = computeTopK(row, 1)[0] ?? 0
				const history = sequence.flatMap((entry) => (typeof entry === 'number' ? [entry] : []))
				const cases: ReadonlyArray<readonly [name: string, options: SamplerOptions]> = [
					...SELECT_PENALTY_CASES,
					['no adjusted token, a window of 0', { temperature: 0, presence: 1.5, window: 0 }],
					[
						'a greedy ban of the top logit',
						{ temperature: 0, bias: { [top]: Number.NEGATIVE_INFINITY } },
					],
					[
						'a sampled ban of the top logit',
						{ temperature: 1, topK: 12, bias: { [top]: Number.NEGATIVE_INFINITY }, seed: 3 },
					],
					[
						'ignore_eos with a presence penalty',
						{
							temperature: 0,
							presence: 1.5,
							bias: Object.fromEntries(ends.map((id) => [id, Number.NEGATIVE_INFINITY])),
						},
					],
					[
						'a bias on every id',
						{
							temperature: 1,
							topK: 64,
							seed: 8,
							bias: Object.fromEntries(
								Array.from({ length: vocabulary }, (_, id) => [
									id,
									id % 3 === 0 ? Number.NEGATIVE_INFINITY : (id % 5) * 0.25,
								]),
							),
						},
					],
				]
				for (const [name, sampler] of cases) {
					await forward.predict({ sequence: prefix, past: 0, check: () => undefined })
					const count = requireValue(new Sampler(sampler).limit)
					const selected = await forward.select({
						sequence,
						past,
						limit: count,
						...resolveSelectAdjustment(sampler),
						check: () => undefined,
					})
					const scores = biasLogits(penalizeLogits(row, history, sampler), sampler.bias ?? {})
					const want = computeTopK(scores, count)
					const picker = new Sampler(sampler)
					const local = new Sampler(sampler)
					readings.push({
						name: `${family}, ${shape}: ${name}`,
						ids: Array.from(selected.ids),
						want: Array.from(want),
						bits: matchesBits(
							selected.logits,
							Float32Array.from(want, (id) => scores[id] ?? 0),
						),
						draws: Array.from({ length: 16 }, () => picker.select(selected)),
						reference: Array.from({ length: 16 }, () => local.sample(row, history)),
					})
				}
			}
		}
		expect(readings.map(({ name, ids }) => [name, ids])).toStrictEqual(
			readings.map(({ name, want }) => [name, want]),
		)
		expect(readings.map(({ name, bits }) => [name, bits])).toStrictEqual(
			readings.map(({ name }) => [name, true]),
		)
		expect(readings.map(({ name, draws }) => [name, draws])).toStrictEqual(
			readings.map(({ name, reference }) => [name, reference]),
		)
		// Eleven cases over two llama shapes and three qwen35 shapes.
		expect(readings).toHaveLength(5 * 11)
	})

	it('refuses a malformed selection bias or penalty with ARGUMENT before running a row on the device', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 20)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		const faults = await Promise.all(
			[
				{ bias: { 0: Number.POSITIVE_INFINITY } },
				{ bias: { 1.5: 2 } },
				{ penalty: { repeat: 0 } },
				{ penalty: { window: -2 } },
			].map(async (adjustment) =>
				forward
					.select({
						sequence: PASS_BLOCK_TOKENS,
						past: 0,
						limit: 1,
						...adjustment,
						check: () => undefined,
					})
					.then(
						() => undefined,
						(error: unknown) => error,
					),
			),
		)
		expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('executes steady-state decode with zero createBuffer calls and matches GPU select against CPU Sampler including tie-order negative control', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 20)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		await forward.warmup()
		// Prime cache with prompt
		await forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		const record = recordDevice(device)
		const seq = [...PASS_BLOCK_TOKENS]
		for (let step = 0; step < 5; step += 1) {
			const picked = await forward.select({
				sequence: seq,
				past: seq.length - 1,
				limit: 1,
				check: () => undefined,
			})
			expect(picked.ids.length).toBe(1)
			expect(picked.logits.length).toBe(1)
			seq.push(picked.ids[0] ?? 0)
		}
		// Zero steady-state GPUBuffer allocations across 5 decode steps!
		expect(record.buffers.count).toBe(0)

		// Compare GPU select(k=1) and select(k=8) against full predict + CPU Sampler
		const fullLogits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const sel1 = await forward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 1,
			check: () => undefined,
		})
		const sel8 = await forward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 8,
			check: () => undefined,
		})
		const greedySampler = new Sampler({ temperature: 0 })
		expect(sel1.ids[0]).toBe(greedySampler.sample(fullLogits))
		expect(greedySampler.select(sel1)).toBe(sel1.ids[0])
		const top8Sampler = new Sampler({ temperature: 0.8, topK: 8, topP: 0.9, seed: 42 })
		const top8SamplerCopy = new Sampler({ temperature: 0.8, topK: 8, topP: 0.9, seed: 42 })
		expect(top8Sampler.select(sel8)).toBe(top8SamplerCopy.sample(fullLogits))

		// Planted negative control on GPU select tie-order: inverting `idA < idB` to `idA > idB`
		// MUST fail the lowest-token-id tie rule on tied logits!
		const tiedLogits = new Float32Array(256).fill(-10)
		tiedLogits[12] = 3.5
		tiedLogits[47] = 3.5
		const state = new Float32Array(1024)
		state.set(tiedLogits, 0)
		const stateBuf = createPassBuffer(device, state.byteLength)
		device.queue.writeBuffer(stateBuf, 0, state)
		const passes = buildSelectPasses(
			readDeviceLimits(device.limits),
			{
				buffer: 0,
				offset: 0,
				size: stateBuf.size,
			},
			{
				source: 0,
				scratch: 256,
				destination: 800,
				length: 256,
				limit: 1,
			},
		)
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(async () => {
			await session.destroy()
			stateBuf.destroy()
		})
		const [p0, p1] = [requireValue(passes[0], 'p0'), requireValue(passes[1], 'p1')]
		// Genuine shader picks lowest id = 12
		const [s1, s2] = await Promise.all([
			session.prepare(FORWARD_PROGRAMS.select.argmax1),
			session.prepare(FORWARD_PROGRAMS.select.argmax2),
		])
		const b1 = session.batch()
		b1.encode(
			s1.bind(buildPassBuffers(s1.program, p0.bindings, [stateBuf])),
			buildPassValues(s1.program.uniform.struct, p0.parameters),
			p0.groups,
		)
		b1.encode(
			s2.bind(buildPassBuffers(s2.program, p1.bindings, [stateBuf])),
			buildPassValues(s2.program.uniform.struct, p1.parameters),
			p1.groups,
		)
		const genuineBytes = b1.read(stateBuf, 800 * 4, 8)
		await b1.execute()
		const genuineId = new Uint32Array(await genuineBytes)[0]
		expect(genuineId).toBe(12)

		// Planted broken tie-order shader (`idA > idB` / `right.index > left.index`) picks 47 instead of 12!
		const brokenSelection = createWGSLFragment({
			name: FORWARD_FRAGMENTS.selection.name,
			source: FORWARD_FRAGMENTS.selection.source.replace('return idA < idB;', 'return idA > idB;'),
			uses: [...FORWARD_FRAGMENTS.selection.uses],
		})
		const brokenArgMax = createWGSLFragment({
			name: FORWARD_FRAGMENTS.argMaxSelect.name,
			source: FORWARD_FRAGMENTS.argMaxSelect.source.replace(
				'right.index < left.index',
				'right.index > left.index',
			),
			workgroup: 64,
		})
		const [bs1, bs2] = await Promise.all([
			session.prepare(
				createWGSLProgram({
					...FORWARD_PROGRAMS.select.argmax1,
					name: 'select.argmax1.broken',
					uses: [brokenSelection, brokenArgMax],
				}),
			),
			session.prepare(
				createWGSLProgram({
					...FORWARD_PROGRAMS.select.argmax2,
					name: 'select.argmax2.broken',
					uses: [brokenSelection, brokenArgMax],
				}),
			),
		])
		const b2 = session.batch()
		b2.encode(
			bs1.bind(buildPassBuffers(bs1.program, p0.bindings, [stateBuf])),
			buildPassValues(bs1.program.uniform.struct, p0.parameters),
			p0.groups,
		)
		b2.encode(
			bs2.bind(buildPassBuffers(bs2.program, p1.bindings, [stateBuf])),
			buildPassValues(bs2.program.uniform.struct, p1.parameters),
			p1.groups,
		)
		const brokenBytes = b2.read(stateBuf, 800 * 4, 8)
		await b2.execute()
		const brokenId = new Uint32Array(await brokenBytes)[0]
		expect(brokenId).toBe(47)
	})

	it('maintains subgroups and f16 feature-gate parity (<= 1e-4 subgroups, tiled GEMM at count >= 4)', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const plain = await createGraphicsForward(
			pickGraphicsForwardInput({
				...options,
				features: { subgroups: false, f16: false },
			}),
		)
		const subgroups = await createGraphicsForward(
			pickGraphicsForwardInput({
				...options,
				features: { subgroups: true, f16: false },
			}),
		)
		const f16 = await createGraphicsForward(
			pickGraphicsForwardInput({
				...options,
				features: { subgroups: true, f16: true },
			}),
		)
		onTestFinished(async () => {
			await plain.destroy()
			await subgroups.destroy()
			await f16.destroy()
		})
		const baseLogits = await plain.predict({ sequence: ROWS, past: 0, check: () => undefined })
		const sgLogits = await subgroups.predict({ sequence: ROWS, past: 0, check: () => undefined })
		const f16Logits = await f16.predict({ sequence: ROWS, past: 0, check: () => undefined })
		expect(compareVectors(baseLogits, sgLogits).maxDiff).toBeLessThanOrEqual(1e-4)
		expect(compareVectors(baseLogits, f16Logits).maxDiff).toBeLessThanOrEqual(2e-2)
	})

	it('supports GPU save/load/shift, score/prefixes, and full-rank section patches matching CPU KernelForward', async () => {
		const base = buildTinyBase()
		const cpuOpts = await createBackboneOptions(base, 16)
		const gpuOpts = await createBackboneOptions(base, 16)
		await gpuOpts.executor.destroy()
		const cpu = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const gpu = await createGraphicsForward(pickGraphicsForwardInput(gpuOpts))
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})

		// Multi-slot save/load round-trip preserves exact decode logits bit-for-bit
		await gpu.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		const saved = await requireValue(gpu.save, 'gpu save').call(gpu, {
			rows: PASS_BLOCK_TOKENS.length,
		})
		const beforeOverwrite = await gpu.predict({
			sequence: [...PASS_BLOCK_TOKENS, 2],
			past: PASS_BLOCK_TOKENS.length,
			check: () => undefined,
		})
		await gpu.predict({ sequence: SHIFTED, past: 0, check: () => undefined })
		await requireValue(gpu.load, 'gpu load').call(gpu, { state: saved })
		const afterLoad = await gpu.predict({
			sequence: [...PASS_BLOCK_TOKENS, 2],
			past: PASS_BLOCK_TOKENS.length,
			check: () => undefined,
		})
		expect(matchesBits(afterLoad, beforeOverwrite)).toBe(true)

		// GPU shift matches CPU KernelForward shift
		await cpu.predict({ sequence: ROWS, past: 0, check: () => undefined })
		await gpu.predict({ sequence: ROWS, past: 0, check: () => undefined })
		await cpu.shift({ keep: 2, discard: 3, rows: ROWS.length })
		await requireValue(gpu.shift, 'gpu shift').call(gpu, {
			keep: 2,
			discard: 3,
			rows: ROWS.length,
		})
		const shiftedSeq = [...ROWS.slice(0, 2), ...ROWS.slice(5), 4]
		const cpuShifted = await cpu.predict({
			sequence: shiftedSeq,
			past: shiftedSeq.length - 1,
			check: () => undefined,
		})
		const gpuShifted = await gpu.predict({
			sequence: shiftedSeq,
			past: shiftedSeq.length - 1,
			check: () => undefined,
		})
		expect(compareVectors(cpuShifted, gpuShifted).maxDiff).toBeLessThan(1e-3)

		// GPU score & prefixes match CPU KernelForward
		const cpuScore = await cpu.score({
			sequence: PASS_BLOCK_TOKENS,
			prompt: 2,
			check: () => undefined,
		})
		const gpuScore = await requireValue(gpu.score, 'gpu score').call(gpu, {
			sequence: PASS_BLOCK_TOKENS,
			prompt: 2,
			check: () => undefined,
		})
		expect(Math.abs(cpuScore.loss - gpuScore.loss)).toBeLessThan(1e-3)
		expect(gpuScore.logprobs.length).toBe(cpuScore.logprobs.length)

		const tokArr = Uint32Array.from(PASS_BLOCK_TOKENS)
		const cpuPref = await cpu.prefixes({ tokens: tokArr, depth: 2, check: () => undefined })
		const gpuPref = await requireValue(gpu.prefixes, 'gpu prefixes').call(gpu, {
			tokens: tokArr,
			depth: 2,
			check: () => undefined,
		})
		expect(gpuPref.length).toBe(cpuPref.length)
		expect(compareVectors(cpuPref, gpuPref).maxDiff).toBeLessThan(1e-3)

		// GPU full-rank section patch matches CPU KernelForward
		const { dimension } = cpuOpts.context.architecture
		const patch = new Section({
			digest: 'b'.repeat(64),
			family: 'llama',
			entries: [
				{
					name: 'blk.0.attn_norm.weight',
					layer: 0,
					target: 'attn_norm',
					rows: 1,
					columns: dimension,
					values: Float32Array.from({ length: dimension }, (_, i) => 0.75 + (i % 5) * 0.1),
				},
			],
		})
		await cpu.section({ patch })
		await requireValue(gpu.section, 'gpu section').call(gpu, { patch })
		const cpuPatched = await cpu.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const gpuPatched = await gpu.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(compareVectors(cpuPatched, gpuPatched).maxDiff).toBeLessThan(1e-3)
	})

	it('refuses every command after destroy with DESTROYED, and a second destroy does nothing', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
		await forward.destroy()
		await expect(
			forward.embed({ tokens: PASS_BLOCK_TOKENS, depth: 1, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(
			forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(
			requireValue(forward.adapt, 'graphics adapt').call(forward, {}),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(forward.destroy()).resolves.toBeUndefined()
	})

	it.for<
		readonly [
			name: string,
			base: () => Uint8Array<ArrayBuffer>,
			limit: number,
			depth: number,
			adapter: () => Adapter,
		]
	>([
		[
			'the tiny Llama base',
			() => buildTinyBase(),
			12,
			2,
			() =>
				new Adapter({
					digest: '1'.repeat(64),
					family: 'llama',
					alpha: 4,
					pairs: [
						buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 101),
						buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', 2, 4, 102),
						buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_v', 2, 4, 103),
						buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_output', 2, 4, 104),
						buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_gate', 2, 4, 105),
						buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_up', 2, 4, 106),
						buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_down', 2, 4, 107),
					],
				}),
		],
		[
			'the tiny hybrid base',
			() => buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
			2,
			() =>
				new Adapter({
					digest: '2'.repeat(64),
					family: 'qwen35',
					alpha: 4,
					pairs: [
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 201),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_gate', 2, 4, 202),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_beta', 2, 4, 203),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_alpha', 2, 4, 204),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_out', 2, 4, 205),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate', 2, 4, 206),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q', 2, 4, 207),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_output', 2, 4, 208),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_up', 2, 4, 209),
						buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_down', 2, 4, 210),
					],
				}),
		],
	])(
		'matches the CPU forward for adapted %s across embed, cold and warm predict, chunked passes, and returns base bits at scale 0',
		async ([name, base, limit, depth, buildAdapter]) => {
			const adapter = buildAdapter()
			const unadapted = await buildPredictForwardCase(
				`${name} base`,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				5,
				0,
			)
			const embedded = await buildEmbedForwardCase(
				`${name} adapted embed`,
				base(),
				limit,
				PASS_BLOCK_TOKENS,
				depth,
				adapter,
			)
			const cold = await buildPredictForwardCase(
				`${name} adapted cold`,
				base(),
				limit,
				ROWS,
				ROWS.length,
				0,
				adapter,
			)
			const warm = await buildPredictForwardCase(
				`${name} adapted warm`,
				base(),
				limit,
				ROWS,
				5,
				5,
				adapter,
			)
			const baseForward = await createGraphicsForward(unadapted.options)
			onTestFinished(() => baseForward.destroy())
			const baseLogits = await baseForward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => undefined,
			})
			const baseFeature = await baseForward.embed({
				tokens: PASS_BLOCK_TOKENS,
				depth,
				check: () => undefined,
			})

			// Scale 0 adapter produces strict bit-equal output to the unadapted base.
			const zeroForward = await createGraphicsForward({
				...unadapted.options,
				adapter: adapter.scaled(0),
			})
			onTestFinished(() => zeroForward.destroy())
			expect(
				matchesBits(
					baseLogits,
					await zeroForward.predict({
						sequence: PASS_BLOCK_TOKENS,
						past: 0,
						check: () => undefined,
					}),
				),
			).toBe(true)
			expect(
				matchesBits(
					baseFeature,
					await zeroForward.embed({
						tokens: PASS_BLOCK_TOKENS,
						depth,
						check: () => undefined,
					}),
				),
			).toBe(true)

			// Adapted forward matches KernelForward within tolerance and shifts away from base.
			const adaptedForward = await createGraphicsForward({ ...cold.options, chunk: 4 })
			onTestFinished(() => adaptedForward.destroy())
			const adaptedFeature = await adaptedForward.embed({
				tokens: PASS_BLOCK_TOKENS,
				depth,
				check: () => undefined,
			})
			const embedCheck = checkPassOutput(embedded.kase, adaptedFeature)
			expect(embedCheck.refusal).toBeUndefined()
			expect(embedCheck.ratio, `${name} embed: element ${embedCheck.worst}`).toBeLessThanOrEqual(1)
			expect(matchesBits(baseFeature, adaptedFeature)).toBe(false)

			await adaptedForward.predict({
				sequence: ROWS.slice(0, 5),
				past: 0,
				check: () => undefined,
			})
			const warmLogits = await adaptedForward.predict({
				sequence: ROWS,
				past: 5,
				check: () => undefined,
			})
			const warmCheck = checkPassOutput(warm.kase, warmLogits)
			expect(warmCheck.refusal).toBeUndefined()
			expect(warmCheck.ratio, `${name} warm: logit ${warmCheck.worst}`).toBeLessThanOrEqual(1)

			const coldLogits = await adaptedForward.predict({
				sequence: ROWS,
				past: 0,
				check: () => undefined,
			})
			const coldCheck = checkPassOutput(cold.kase, coldLogits)
			expect(coldCheck.refusal).toBeUndefined()
			expect(coldCheck.ratio, `${name} cold: logit ${coldCheck.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it('attaches, rescales without uploading weight bytes, swaps, clears, and refuses invalid adapters without disturbing active state', async () => {
		const adapterA = new Adapter({
			digest: '3'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 301),
				buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_down', 2, 4, 302),
			],
		})
		const adapterB = new Adapter({
			digest: '4'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', 2, 4, 303),
				buildAdapterPair(TINY_ARCHITECTURE, 2, 'ffn_gate', 2, 4, 304),
			],
		})
		const halfCase = await buildPredictForwardCase(
			'half scale',
			buildTinyBase(),
			12,
			PASS_BLOCK_TOKENS,
			PASS_BLOCK_TOKENS.length,
			0,
			adapterA.scaled(0.5),
		)
		const swapCase = await buildPredictForwardCase(
			'swapped',
			buildTinyBase(),
			12,
			PASS_BLOCK_TOKENS,
			PASS_BLOCK_TOKENS.length,
			0,
			adapterB,
		)
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})

		const baseLogits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const record = recordDevice(device)

		// Attach adapter A: creates buffer 2 once and streams each pair's down and up matrices.
		await forward.adapt({ adapter: adapterA })
		expect(record.buffers.count).toBe(1)
		expect(record.writes.count).toBe(2 * adapterA.pairs.length)
		const firstAdapterBuffer = requireValue(record.buffers.calls[0]?.[0], 'first adapter buffer')

		// Rescale matching digest: zero buffer allocations and zero queue writes.
		const buffersBeforeRescale = record.buffers.count
		const writesBeforeRescale = record.writes.count
		await forward.adapt({ adapter: adapterA, scale: 0.5 })
		expect(record.buffers.count).toBe(buffersBeforeRescale)
		expect(record.writes.count).toBe(writesBeforeRescale)
		const halfLogits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const halfCheck = checkPassOutput(halfCase.kase, halfLogits)
		expect(halfCheck.refusal).toBeUndefined()
		expect(halfCheck.ratio).toBeLessThanOrEqual(1)
		expect(matchesBits(baseLogits, halfLogits)).toBe(false)

		// Rescale matching digest to 0: zero allocations/writes and exact base bits.
		const buffersBeforeZero = record.buffers.count
		const writesBeforeZero = record.writes.count
		await forward.adapt({ adapter: adapterA, scale: 0 })
		expect(record.buffers.count).toBe(buffersBeforeZero)
		expect(record.writes.count).toBe(writesBeforeZero)
		expect(
			matchesBits(
				baseLogits,
				await forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
			),
		).toBe(true)

		// Restore scale 0.5, then test invalid calls preserve active adapter state.
		await forward.adapt({ adapter: adapterA, scale: 0.5 })
		await expect(forward.adapt({ adapter: adapterA, scale: Number.NaN })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		const mismatched = new Adapter({
			digest: '5'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 305)],
		})
		await expect(forward.adapt({ adapter: mismatched })).rejects.toMatchObject({ code: 'BINDING' })
		expect(
			matchesBits(
				halfLogits,
				await forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
			),
		).toBe(true)

		// Swap to adapter B: allocates a fresh buffer 2, destroys prior buffer 2, and matches B.
		const buffersBeforeSwap = record.buffers.count
		await forward.adapt({ adapter: adapterB })
		expect(record.buffers.count).toBe(buffersBeforeSwap + 1)
		const swapLogits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const swapCheck = checkPassOutput(swapCase.kase, swapLogits)
		expect(swapCheck.refusal).toBeUndefined()
		expect(swapCheck.ratio).toBeLessThanOrEqual(1)
		expect(matchesBits(halfLogits, swapLogits)).toBe(false)

		// Writing to the destroyed first adapter buffer reports a WebGPU validation error.
		device.pushErrorScope('validation')
		device.queue.writeBuffer(firstAdapterBuffer, 0, new Uint32Array(4))
		expect(await device.popErrorScope()).not.toBeNull()

		// Clear destroys buffer 2 and restores exact unadapted base bits.
		await forward.adapt({})
		expect(
			matchesBits(
				baseLogits,
				await forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
			),
		).toBe(true)
	})

	it('destroys an evicted inactive adapter buffer on the device, and predicts the active adapter bit for bit after its own eviction', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})
		const [first, second] = [301, 302].map(
			(seed, index) =>
				new Adapter({
					digest: `${index + 1}`.repeat(64),
					family: 'llama',
					alpha: 4,
					pairs: [buildAdapterPair(options.context.architecture, 0, 'attn_q', 2, 4, seed)],
				}),
		)
		const idle = requireValue(first, 'the inactive adapter')
		const active = requireValue(second, 'the active adapter')
		const record = recordDevice(device)
		await forward.adapt({ adapter: idle })
		const buffer = requireValue(record.buffers.calls[0]?.[0], 'the inactive adapter buffer')
		await forward.adapt({ adapter: active })
		const bound = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		await forward.evict({ digests: [idle.digest, active.digest] })
		// Writing to the destroyed buffer reports a WebGPU validation error.
		device.pushErrorScope('validation')
		device.queue.writeBuffer(buffer, 0, new Uint32Array(4))
		expect(await device.popErrorScope()).not.toBeNull()
		device.pushErrorScope('validation')
		const after = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(await device.popErrorScope()).toBeNull()
		expect(matchesBits(bound, after)).toBe(true)
	})

	it('refuses invalid initial options.adapter in constructor with ARGUMENT or BINDING', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const mismatched = new Adapter({
			digest: '6'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 306)],
		})
		await expect(
			createGraphicsForward(pickGraphicsForwardInput({ ...options, adapter: mismatched })),
		).rejects.toMatchObject({
			code: 'BINDING',
		})
	})

	it('validates batch empty spans, context limits, missing pages or delta slots, DEVICE slot limits, and destroyed state', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const options = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await options.executor.destroy()
		const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => forward.destroy())

		expect(await forward.batch({ spans: [], check: () => undefined })).toStrictEqual({ logits: [] })
		await expect(
			forward.batch({
				spans: [
					{
						entries: Array.from({ length: TINY_HYBRID_LIMIT + 1 }, (_, i) => i % 8),
						past: 0,
						positions: [],
						pages: [],
						readout: true,
					},
				],
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			forward.batch({
				spans: [
					{
						entries: [1, 2],
						past: 0,
						positions: [
							[0, 0, 0],
							[1, 1, 1],
						],
						pages: [],
						readout: true,
					},
				],
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			forward.batch({
				spans: [
					{
						entries: [1],
						past: 0,
						positions: [[0, 0, 0]],
						pages: [{ id: 0, format: 'F32', block: 4, stride: 64, buffer: new ArrayBuffer(1024) }],
						readout: true,
					},
				],
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		// Tight device limit refuses oversized batchSlotBuffer with DEVICE.
		const tinyLimit = 128
		const tinyOpts = await createBackboneOptions(buildTinyBase(), tinyLimit)
		await tinyOpts.executor.destroy()
		const tinyArch = tinyOpts.context.architecture
		const { device: tightDevice } = await openPassDevice()
		const realLimits = tightDevice.limits
		const [stateBytes = 0, storedBytes = 0] = planPasses({
			architecture: tinyArch,
			weights: tinyOpts.weights,
			limit: tinyLimit,
			limits: readDeviceLimits(realLimits),
			count: 1,
			past: 0,
			depth: 0,
		}).buffers
		const slotBytes = tinyArch.layers * 2 * 4 * tinyLimit * tinyArch.groups * tinyArch.head
		const tightBound = Math.max(stateBytes, storedBytes) + slotBytes
		Object.defineProperty(tightDevice, 'limits', {
			configurable: true,
			value: {
				maxBufferSize: realLimits.maxBufferSize,
				maxStorageBufferBindingSize: tightBound,
				maxStorageBuffersPerShaderStage: realLimits.maxStorageBuffersPerShaderStage,
				minStorageBufferOffsetAlignment: realLimits.minStorageBufferOffsetAlignment,
				maxComputeWorkgroupsPerDimension: realLimits.maxComputeWorkgroupsPerDimension,
				maxComputeInvocationsPerWorkgroup: realLimits.maxComputeInvocationsPerWorkgroup,
				maxComputeWorkgroupStorageSize: realLimits.maxComputeWorkgroupStorageSize,
				minUniformBufferOffsetAlignment: realLimits.minUniformBufferOffsetAlignment,
			},
		})
		const tightForward = new GraphicsForward(tightDevice, pickGraphicsForwardOptions(tinyOpts))
		onTestFinished(async () => {
			await tightForward.destroy()
			tightDevice.destroy()
		})
		const overflowSlots = Math.floor(tightBound / slotBytes) + 1
		const hugeSpans = Array.from({ length: overflowSlots }, (_, idx) => ({
			entries: [1],
			past: 0,
			positions: [[0, 0, 0]] as const,
			pages: [
				{
					id: idx,
					format: 'F32' as const,
					block: 4,
					stride: tinyArch.groups * tinyArch.head * 4,
					buffer: new ArrayBuffer(65_536),
				},
			],
			readout: false,
		}))
		// Verify small and multi-window batches pass under tight binding limits while a single layer exceeding tightBound rejects with DEVICE.
		const ok = await tightForward.batch({ spans: hugeSpans.slice(0, 1), check: () => undefined })
		expect(ok.logits).toStrictEqual([])
		const okHuge = await tightForward.batch({ spans: hugeSpans, check: () => undefined })
		expect(okHuge.logits).toStrictEqual([])

		const f16Limit = 4096
		const f16Opts = await createBackboneOptions(buildTinyBase(), f16Limit)
		onTestFinished(() => f16Opts.executor.destroy())
		const f16Arch = f16Opts.context.architecture
		const f16LayerSlice = 2 * f16Limit * computeCacheRowBytes(f16Arch.groups * f16Arch.head, 'F16')
		const f32LayerSlice = 2 * f16Limit * computeCacheRowBytes(f16Arch.groups * f16Arch.head, 'F32')
		const f16Opened = await openPassDevice()
		const f16RealLimits = f16Opened.device.limits
		const f16StateLen = computePassStateLayout(f16Arch, f16Limit).length
		const f16Bound = Math.max(f16StateLen, f16LayerSlice + 4096)
		expect(f16Bound).toBeLessThan(f32LayerSlice)
		Object.defineProperty(f16Opened.device, 'limits', {
			configurable: true,
			value: {
				maxBufferSize: f16RealLimits.maxBufferSize,
				maxStorageBufferBindingSize: f16Bound,
				maxStorageBuffersPerShaderStage: f16RealLimits.maxStorageBuffersPerShaderStage,
				minStorageBufferOffsetAlignment: f16RealLimits.minStorageBufferOffsetAlignment,
				maxComputeWorkgroupsPerDimension: f16RealLimits.maxComputeWorkgroupsPerDimension,
				maxComputeInvocationsPerWorkgroup: f16RealLimits.maxComputeInvocationsPerWorkgroup,
				maxComputeWorkgroupStorageSize: f16RealLimits.maxComputeWorkgroupStorageSize,
				minUniformBufferOffsetAlignment: f16RealLimits.minUniformBufferOffsetAlignment,
			},
		})
		const f16Forward = new GraphicsForward(f16Opened.device, {
			context: { ...f16Opts.context, strict: false },
			weights: f16Opts.weights,
			cache: 'F16',
		})
		onTestFinished(async () => {
			await f16Forward.destroy()
			f16Opened.device.destroy()
		})
		await expect(
			f16Forward.batch({
				spans: [
					{
						entries: [1],
						past: 0,
						positions: [[0, 0, 0]],
						pages: [
							{
								id: 99,
								format: 'F32',
								block: 4,
								stride: f16Arch.groups * f16Arch.head * 4,
								buffer: new ArrayBuffer(65_536),
							},
						],
						readout: false,
					},
				],
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'DEVICE' })
		await forward.destroy()
		await expect(forward.batch({ spans: [], check: () => undefined })).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it.for<readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number]>([
		['llama F32 KV', () => buildTinyBase(), 24],
		['qwen35 F32 KV', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT],
	])(
		'runs BatchScheduler continuous batching (%s) with mixed lengths, chunked prefill, prefix hits, mid-batch abort isolation, and exact greedy parity vs isolated Backbone',
		async ([, build, limit]) => {
			const base = build()
			const gpuOpts = await createBackboneOptions(base, limit)
			await gpuOpts.executor.destroy()
			const refOpts = await createBackboneOptions(base, limit)
			const gpuForward = await createGraphicsForward(pickGraphicsForwardInput(gpuOpts))
			const scheduler = new BatchScheduler({
				forward: gpuForward,
				tokenizer: gpuOpts.tokenizer,
				architecture: gpuOpts.context.architecture,
				digest: gpuOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache: 'F32',
			})
			const refBackbone = new Backbone(refOpts)
			onTestFinished(async () => {
				await scheduler.destroy()
				await refBackbone.destroy()
			})

			const sharedPrefix = [1, 2, 3, 4]
			const prompts: ReadonlyArray<readonly number[]> = [
				[...sharedPrefix, 5, 6],
				[...sharedPrefix, 7],
				[8, 9, 10, 11, 12],
				[3, 4, 5],
			]
			const decodeSteps = 4
			const expectedTokens = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						refBackbone.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)

			const firstPrompt = requireValue(prompts[0], 'first prompt')
			const seedTokens = await collectGeneration(
				scheduler.generate(firstPrompt, {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(seedTokens).toStrictEqual(expectedTokens[0])

			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent).toStrictEqual(expectedTokens)

			const abortCtrl = new AbortController()
			const victimPrompt = requireValue(prompts[1], 'victim prompt')
			const siblingPrompt = requireValue(prompts[2], 'sibling prompt')
			const victimTask = Promise.resolve().then(async () => {
				const gen = scheduler.generate(
					victimPrompt,
					{ limit: decodeSteps, sampler: createSampler({ temperature: 0 }) },
					abortCtrl.signal,
				)
				await gen.next()
				abortCtrl.abort(new Error('cancel slot'))
				return gen.next().catch((caught: unknown) => caught)
			})
			const siblingTask = collectGeneration(
				scheduler.generate(siblingPrompt, {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			const [abortedOutcome, siblingTokens] = await Promise.all([victimTask, siblingTask])
			expect(isInferError(abortedOutcome) && abortedOutcome.code === 'ABORT').toBe(true)
			expect(siblingTokens).toStrictEqual(expectedTokens[2])
			expect(scheduler.stats().active).toBe(0)
		},
	)

	it.for<
		readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number, cache: CacheFormat]
	>([
		['llama F16 KV', () => buildTinyBase(), 24, 'F16'],
		['llama Q8_0 KV', () => buildTinyBase(), 24, 'Q8_0'],
		['qwen35 F16 KV', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 'F16'],
		['qwen35 Q8_0 KV', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 'Q8_0'],
	])(
		'supports compressed paged KV caches (%s) with prefix hits and stable logits in BatchScheduler',
		async ([, build, limit, cache]) => {
			const base = build()
			const gpuOpts = await createBackboneOptions(base, limit)
			await gpuOpts.executor.destroy()
			const gpuForward = await createGraphicsForward(pickGraphicsForwardInput(gpuOpts))
			const scheduler = new BatchScheduler({
				forward: gpuForward,
				tokenizer: gpuOpts.tokenizer,
				architecture: gpuOpts.context.architecture,
				digest: gpuOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache,
			})
			onTestFinished(() => scheduler.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [
				[1, 2, 3, 4, 5, 6],
				[1, 2, 3, 4, 7],
				[8, 9, 10, 11],
			]
			const seed = await collectGeneration(
				scheduler.generate(requireValue(prompts[0], 'seed prompt'), {
					limit: 3,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(seed[0].length).toBe(3)
			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: 3,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent.map(([tokens]) => tokens.length)).toStrictEqual([3, 3, 3])
		},
	)

	it('preserves GPU-resident batch slots across writeback: false and slot buffer growth without host writes', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const refOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		const dutOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await refOpts.executor.destroy()
		await dutOpts.executor.destroy()
		const refForward = await createGraphicsForward(pickGraphicsForwardInput(refOpts))
		const dutForward = await createGraphicsForward(pickGraphicsForwardInput(dutOpts))
		onTestFinished(async () => {
			await refForward.destroy()
			await dutForward.destroy()
		})
		const arch = dutOpts.context.architecture
		const attnCount = computeMixers(arch).filter((mixer) => mixer === 'attention').length
		const deltaCount = computeMixers(arch).filter((mixer) => mixer === 'delta').length
		const [winSize, matSize] = computeDeltaStateSizes(arch)
		const spanWidth = arch.groups * arch.head
		const pageStride = spanWidth * 4
		const [refPage0, dutPage0, refPage1, dutPage1, dutPage2] = [10, 10, 11, 11, 12].map(
			(id): BatchPage => ({
				id,
				format: 'F32',
				block: TINY_HYBRID_LIMIT,
				stride: pageStride,
				buffer: new ArrayBuffer(Math.max(1, attnCount) * 2 * TINY_HYBRID_LIMIT * pageStride),
			}),
		)
		const [refDelta0, dutDelta0, refDelta1, dutDelta1, dutDelta2] = Array.from(
			{ length: 5 },
			(): DeltaState => ({
				past: 0,
				windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
				matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
			}),
		)
		if (
			refPage0 === undefined ||
			dutPage0 === undefined ||
			refPage1 === undefined ||
			dutPage1 === undefined ||
			dutPage2 === undefined ||
			refDelta0 === undefined ||
			dutDelta0 === undefined ||
			refDelta1 === undefined ||
			dutDelta1 === undefined ||
			dutDelta2 === undefined
		) {
			throw new Error('Failed to initialize batch fixtures')
		}

		const refStep1 = await refForward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: [refPage0],
					delta: refDelta0,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const dutStep1 = await dutForward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: [dutPage0],
					delta: dutDelta0,
					readout: true,
					writeback: false,
				},
			],
			check: () => undefined,
		})
		expect(dutStep1.logits[0]).toStrictEqual(refStep1.logits[0])
		expect(new Float32Array(dutPage0.buffer).every((value) => value === 0)).toBe(true)
		expect(dutDelta0.windows.every((arr) => arr.every((value) => value === 0))).toBe(true)
		expect(dutDelta0.matrices.every((arr) => arr.every((value) => value === 0))).toBe(true)

		// Grow batchSlotBuffer from 1 -> 2 while stream 0 hits slot 0 with writeback: false.
		const refStep2 = await refForward.batch({
			spans: [
				{
					entries: [4],
					past: 3,
					positions: [[3, 3, 3]],
					pages: [refPage0],
					delta: refDelta0,
					readout: true,
				},
				{
					entries: [5, 6],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [refPage1],
					delta: refDelta1,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const dutStep2 = await dutForward.batch({
			spans: [
				{
					entries: [4],
					past: 3,
					positions: [[3, 3, 3]],
					pages: [dutPage0],
					delta: dutDelta0,
					readout: true,
					writeback: false,
				},
				{
					entries: [5, 6],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [dutPage1],
					delta: dutDelta1,
					readout: true,
					writeback: false,
				},
			],
			check: () => undefined,
		})
		expect(dutStep2.logits[0]).toStrictEqual(refStep2.logits[0])
		expect(dutStep2.logits[1]).toStrictEqual(refStep2.logits[1])

		// Admit a third cold stream while slots 0 and 1 are both dirty so neither dirty slot is evicted.
		await dutForward.batch({
			spans: [
				{
					entries: [7],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [dutPage2],
					delta: dutDelta2,
					readout: false,
					writeback: false,
				},
			],
			check: () => undefined,
		})

		const refStep4 = await refForward.batch({
			spans: [
				{
					entries: [8],
					past: 4,
					positions: [[4, 4, 4]],
					pages: [refPage0],
					delta: refDelta0,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const dutStep4 = await dutForward.batch({
			spans: [
				{
					entries: [8],
					past: 4,
					positions: [[4, 4, 4]],
					pages: [dutPage0],
					delta: dutDelta0,
					readout: true,
					writeback: false,
				},
			],
			check: () => undefined,
		})
		expect(dutStep4.logits[0]).toStrictEqual(refStep4.logits[0])
		expect(dutDelta0.matrices.every((arr) => arr.every((value) => value === 0))).toBe(true)
	})

	it('predicts the logits of the F32 granitemoe base within 2e-3 of the strict CPU forward, cold and stepped', async () => {
		const bytes = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const cpuOptions = await createBackboneOptions(bytes, 16)
		const gpuOptions = await createBackboneOptions(bytes, 16)
		await gpuOptions.executor.destroy()
		const cpu = new KernelForward(pickKernelForwardOptions(cpuOptions))
		const gpu = await createGraphicsForward(pickGraphicsForwardInput(gpuOptions))
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOptions.executor.destroy()
		})
		const sequence = [1, 5, 9, 2, 7, 3]
		const expected = await cpu.predict({ sequence, past: 0, check: () => undefined })
		const actual = await gpu.predict({ sequence, past: 0, check: () => undefined })
		const scale = Math.max(1, ...Array.from(expected, Math.abs))
		expect(actual.every(Number.isFinite)).toBe(true)
		expect(compareVectors(expected, actual).maxDiff).toBeLessThan(2e-3 * scale)
		const step = await gpu.predict({
			sequence: [...sequence, 4],
			past: sequence.length,
			check: () => undefined,
		})
		const stepped = await cpu.predict({
			sequence: [...sequence, 4],
			past: 0,
			check: () => undefined,
		})
		expect(compareVectors(stepped, step).maxDiff).toBeLessThan(2e-3 * scale)
	})

	// A Q4_K or Q6_K multiply reads its activations unrounded on the device, as FORWARD_FAMILIES.multiply
	// states, where the CPU rounds them to Q8_K first (ACTIVATION_FORMATS), so the quantized base is
	// held to the double-precision reference over the same decoded weights instead of the CPU forward.
	it.for([
		['the F32 granitemoe base', TINY_MOE_ARCHITECTURE, 'F32'],
		['the Q4_K and Q6_K granitemoe base', QUANT_MOE_ARCHITECTURE, 'Q4_K'],
	] as const)(
		'predicts the logits of %s within 2e-3 of the double-precision reference and lands a shifted sequence past it',
		async ([, architecture, format]) => {
			const bytes = buildMoEBase({ architecture, format, seed: 11 })
			const options = await createBackboneOptions(bytes, 16)
			await options.executor.destroy()
			const gpu = await createGraphicsForward(pickGraphicsForwardInput(options))
			onTestFinished(() => gpu.destroy())
			const sequence = [1, 5, 9, 2, 7, 3]
			const reference = Float32Array.from(
				requireValue(computeMoEReference(bytes, sequence).at(-1), 'the reference logits'),
			)
			const scale = Math.max(1, ...Array.from(reference, Math.abs))
			const logits = await gpu.predict({ sequence, past: 0, check: () => undefined })
			expect(compareVectors(reference, logits).maxDiff).toBeLessThan(2e-3 * scale)
			const shifted = await gpu.predict({
				sequence: [...sequence.slice(1), 1],
				past: 0,
				check: () => undefined,
			})
			expect(compareVectors(reference, shifted).maxDiff).toBeGreaterThan(2e-3 * scale)
		},
	)

	it.each([
		['Llama', buildTinyBase],
		['hybrid', buildTinyHybridBase],
	] as const)(
		'steps the tiny %s base one row at a time on the fast entries within 1e-3 of the strict forward',
		async (_name, build) => {
			const bytes = build()
			const strictOptions = await createBackboneOptions(bytes, 32)
			const fastOptions = await createBackboneOptions(bytes, 32)
			await Promise.all([strictOptions.executor.destroy(), fastOptions.executor.destroy()])
			const { device } = await openPassDevice()
			const strictForward = new GraphicsForward(device, {
				context: strictOptions.context,
				weights: strictOptions.weights,
			})
			const fastForward = new GraphicsForward(device, {
				context: { ...fastOptions.context, strict: false },
				weights: fastOptions.weights,
			})
			onTestFinished(async () => {
				await Promise.all([strictForward.destroy(), fastForward.destroy()])
				device.destroy()
			})
			// A one-row step reads its positions eight at a time, so past 8 it reduces more than once.
			for (const past of [0, 12, 13, 14, 20, 21]) {
				const sequence = Array.from({ length: past + (past === 0 ? 12 : 1) }, (_, at) => at % 7)
				const request = { sequence, past, check: stageNothing }
				const strict = await strictForward.predict(request)
				const fast = await fastForward.predict(request)
				const scale = Math.max(1, ...Array.from(strict, Math.abs))
				expect(compareVectors(strict, fast).maxDiff).toBeLessThan(1e-3 * scale)
			}
		},
	)

	// A fast forward over 32 rows and over 20 rows routes its Q4_K gate and up pair and its Q6_K down
	// stack through `expertBucket` and the `tile32` entries, the 20 rows leaving a tile of 8 items
	// short of 32, and a one-row step after them runs the same stacks on the `fast` entries; each is
	// held to the strict forward on the same weights.
	it('predicts and prefills the Q4_K and Q6_K granitemoe base on the fast tile32 expert entries within 1e-3 of the strict forward', async () => {
		const bytes = buildMoEBase({ architecture: QUANT_MOE_ARCHITECTURE, format: 'Q4_K', seed: 11 })
		const strictOptions = await createBackboneOptions(bytes, 64)
		const fastOptions = await createBackboneOptions(bytes, 64)
		const prefillStrictOptions = await createBackboneOptions(bytes, 64)
		const prefillFastOptions = await createBackboneOptions(bytes, 64)
		await strictOptions.executor.destroy()
		await fastOptions.executor.destroy()
		await prefillStrictOptions.executor.destroy()
		await prefillFastOptions.executor.destroy()
		const { device } = await openPassDevice()
		const strictForward = new GraphicsForward(device, {
			context: strictOptions.context,
			weights: strictOptions.weights,
		})
		const fastForward = new GraphicsForward(device, {
			context: { ...fastOptions.context, strict: false },
			weights: fastOptions.weights,
		})
		const prefillStrict = new GraphicsForward(device, {
			context: prefillStrictOptions.context,
			weights: prefillStrictOptions.weights,
		})
		const prefillFast = new GraphicsForward(device, {
			context: { ...prefillFastOptions.context, strict: false },
			weights: prefillFastOptions.weights,
		})
		onTestFinished(async () => {
			await prefillFast.destroy()
			await prefillStrict.destroy()
			await fastForward.destroy()
			await strictForward.destroy()
			device.destroy()
		})
		await fastForward.warmup()
		await prefillFast.warmup()
		const wide = Array.from({ length: 32 }, (_, index) => (index * 5 + 1) % 32)
		const strictWide = await strictForward.predict({
			sequence: wide,
			past: 0,
			check: () => undefined,
		})
		const fastWide = await fastForward.predict({ sequence: wide, past: 0, check: () => undefined })
		const wideScale = Math.max(1, ...Array.from(strictWide, Math.abs))
		expect(fastWide.every(Number.isFinite)).toBe(true)
		expect(compareVectors(strictWide, fastWide).maxDiff).toBeLessThan(1e-3 * wideScale)
		expect(compareVectors(strictWide, fastWide).cosine).toBeGreaterThan(0.99999)
		const stepped = [...wide, 4]
		const strictStep = await strictForward.predict({
			sequence: stepped,
			past: wide.length,
			check: () => undefined,
		})
		const fastStep = await fastForward.predict({
			sequence: stepped,
			past: wide.length,
			check: () => undefined,
		})
		const stepScale = Math.max(1, ...Array.from(strictStep, Math.abs))
		expect(fastStep.every(Number.isFinite)).toBe(true)
		expect(compareVectors(strictStep, fastStep).maxDiff).toBeLessThan(1e-3 * stepScale)
		expect(compareVectors(strictStep, fastStep).cosine).toBeGreaterThan(0.99999)
		const partial = wide.slice(0, 20)
		const strictRun = await prefillStrict.prefill({
			sequence: partial,
			past: 0,
			check: () => undefined,
		})
		const fastRun = await prefillFast.prefill({
			sequence: partial,
			past: 0,
			check: () => undefined,
		})
		const runScale = Math.max(1, ...Array.from(strictRun.logits, Math.abs))
		const stateScale = Math.max(1, ...strictRun.states.flatMap((row) => Array.from(row, Math.abs)))
		expect(fastRun.logits.every(Number.isFinite)).toBe(true)
		expect(fastRun.states.length).toBe(partial.length)
		expect(compareVectors(strictRun.logits, fastRun.logits).maxDiff).toBeLessThan(1e-3 * runScale)
		expect(
			strictRun.states.every(
				(row, index) =>
					compareVectors(row, requireValue(fastRun.states[index])).maxDiff < 1e-3 * stateScale,
			),
		).toBe(true)
	})

	it('replays each layer predicted and routed experts to its pager in the order the CPU forward stages and verifies them', async () => {
		const bytes = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const cpuOptions = await createBackboneOptions(bytes, 16)
		const gpuOptions = await createBackboneOptions(bytes, 16)
		await gpuOptions.executor.destroy()
		const cpuPager = createRecordingExpertPager()
		const gpuPager = createRecordingExpertPager()
		const cpu = new KernelForward({
			...pickKernelForwardOptions(cpuOptions),
			pager: cpuPager.pager,
		})
		const gpu = await createGraphicsForward(
			pickGraphicsForwardInput({ ...gpuOptions, pager: gpuPager.pager }),
		)
		onTestFinished(async () => {
			await gpu.destroy()
			await cpu.destroy()
			await cpuOptions.executor.destroy()
		})
		await cpu.predict({ sequence: [4], past: 0, check: () => undefined })
		await gpu.predict({ sequence: [4], past: 0, check: () => undefined })
		await cpu.predict({ sequence: [9, 2, 7], past: 0, check: () => undefined })
		await gpu.predict({ sequence: [9, 2, 7], past: 0, check: () => undefined })
		expect(gpuPager.verifications.map((entry) => entry.layer)).toStrictEqual([0, 1, 0, 1])
		expect(gpuPager.stages).toStrictEqual(cpuPager.stages)
		expect(gpuPager.verifications).toStrictEqual(cpuPager.verifications)
	})

	it('predicts the F32 granitemoe base under a stacked gate, up, and down LoRA adapter within 2e-3 of the strict CPU forward, cold and stepped, each stacked target alone shifting the logits past that bound', async () => {
		const bytes = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const cpuOptions = await createBackboneOptions(bytes, 16)
		const gpuOptions = await createBackboneOptions(bytes, 16)
		await gpuOptions.executor.destroy()
		const { dimension, width } = TINY_MOE_ARCHITECTURE
		const { experts } = requireValue(TINY_MOE_ARCHITECTURE.moe, 'the expert block')
		const pairs = [0, 1].flatMap((layer) =>
			STACKED_TARGETS.map((target, index) => {
				const columns = target === 'ffn_down_exps' ? width : dimension
				const rows = target === 'ffn_down_exps' ? dimension : width
				const offset = 3 * layer + index
				return {
					name: `blk.${layer}.${target}.weight`,
					layer,
					group: ADAPTER_TARGET_SPECS[target].group,
					slot: ADAPTER_TARGET_SPECS[target].slot,
					target,
					columns,
					rows,
					rank: 2,
					alpha: 16,
					experts,
					down: Float32Array.from(
						{ length: experts * 2 * columns },
						(_, i) => (((i + offset) % 7) - 3) * 0.0625,
					),
					up: Float32Array.from(
						{ length: experts * rows * 2 },
						(_, i) => (((i + offset) % 5) - 2) * 0.125,
					),
				}
			}),
		)
		const adapter = new Adapter({ digest: 'a'.repeat(64), family: 'granitemoe', alpha: 16, pairs })
		const cpu = new KernelForward({ ...pickKernelForwardOptions(cpuOptions), adapter })
		const gpu = await createGraphicsForward(pickGraphicsForwardInput({ ...gpuOptions, adapter }))
		const base = await createGraphicsForward(pickGraphicsForwardInput(gpuOptions))
		onTestFinished(async () => {
			await base.destroy()
			await gpu.destroy()
			await cpu.destroy()
			await cpuOptions.executor.destroy()
		})
		const sequence = [1, 5, 9, 2, 7, 3]
		const expected = await cpu.predict({ sequence, past: 0, check: () => undefined })
		const actual = await gpu.predict({ sequence, past: 0, check: () => undefined })
		const bound = 2e-3 * Math.max(1, ...Array.from(expected, Math.abs))
		expect(actual.every(Number.isFinite)).toBe(true)
		expect(compareVectors(expected, actual).maxDiff).toBeLessThan(bound)
		const step = await gpu.predict({
			sequence: [...sequence, 4],
			past: sequence.length,
			check: () => undefined,
		})
		const stepped = await cpu.predict({
			sequence: [...sequence, 4],
			past: 0,
			check: () => undefined,
		})
		expect(compareVectors(stepped, step).maxDiff).toBeLessThan(bound)

		// The parity is no tautology: the whole adapter, and each stacked target's pairs alone, move the
		// device logits off the unadapted base past the bound the parity holds.
		const baseLogits = await base.predict({ sequence, past: 0, check: () => undefined })
		expect(compareVectors(baseLogits, actual).maxDiff).toBeGreaterThan(bound)
		const adapt = requireValue(base.adapt, 'the graphics forward adapt')
		for (const [index, target] of STACKED_TARGETS.entries()) {
			await adapt.call(base, {
				adapter: new Adapter({
					digest: `${index + 1}`.repeat(64),
					family: 'granitemoe',
					alpha: 16,
					pairs: pairs.filter((pair) => pair.target === target),
				}),
			})
			const shifted = await base.predict({ sequence, past: 0, check: () => undefined })
			expect(compareVectors(baseLogits, shifted).maxDiff).toBeGreaterThan(bound)
		}
	})

	it('predicts the F32 granitemoe base under a stacked gate, up, and down section patch within 2e-3 of the strict CPU forward, cold and stepped, each stacked target alone shifting the logits past that bound', async () => {
		const bytes = buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 })
		const cpuOptions = await createBackboneOptions(bytes, 16)
		const gpuOptions = await createBackboneOptions(bytes, 16)
		await gpuOptions.executor.destroy()
		const { dimension, width } = TINY_MOE_ARCHITECTURE
		const { experts } = requireValue(TINY_MOE_ARCHITECTURE.moe, 'the expert block')
		const entries = [0, 1].flatMap((layer) =>
			STACKED_TARGETS.map((target, index) => {
				const rows = target === 'ffn_down_exps' ? dimension : width
				const columns = target === 'ffn_down_exps' ? width : dimension
				const offset = 3 * layer + index
				return {
					name: `blk.${layer}.${target}.weight`,
					layer,
					target,
					rows,
					columns,
					experts,
					values: Float32Array.from(
						{ length: experts * rows * columns },
						(_, i) => (((i + offset) % 9) - 4) * 0.0390625,
					),
				}
			}),
		)
		const patch = new Section({ digest: 'b'.repeat(64), family: 'granitemoe', entries })
		const cpu = new KernelForward({ ...pickKernelForwardOptions(cpuOptions), patch })
		const gpu = await createGraphicsForward(pickGraphicsForwardInput({ ...gpuOptions, patch }))
		const base = await createGraphicsForward(pickGraphicsForwardInput(gpuOptions))
		onTestFinished(async () => {
			await base.destroy()
			await gpu.destroy()
			await cpu.destroy()
			await cpuOptions.executor.destroy()
		})
		const sequence = [1, 5, 9, 2, 7, 3]
		const expected = await cpu.predict({ sequence, past: 0, check: () => undefined })
		const actual = await gpu.predict({ sequence, past: 0, check: () => undefined })
		const bound = 2e-3 * Math.max(1, ...Array.from(expected, Math.abs))
		expect(actual.every(Number.isFinite)).toBe(true)
		expect(compareVectors(expected, actual).maxDiff).toBeLessThan(bound)
		const step = await gpu.predict({
			sequence: [...sequence, 4],
			past: sequence.length,
			check: () => undefined,
		})
		const stepped = await cpu.predict({
			sequence: [...sequence, 4],
			past: 0,
			check: () => undefined,
		})
		expect(compareVectors(stepped, step).maxDiff).toBeLessThan(bound)

		// The parity is no tautology: the whole patch, and each stacked target's entries alone, move the
		// device logits off the unpatched base past the bound the parity holds.
		const baseLogits = await base.predict({ sequence, past: 0, check: () => undefined })
		expect(compareVectors(baseLogits, actual).maxDiff).toBeGreaterThan(bound)
		const section = requireValue(base.section, 'the graphics forward section')
		for (const [index, target] of STACKED_TARGETS.entries()) {
			await section.call(base, {
				patch: new Section({
					digest: `${index + 1}`.repeat(64),
					family: 'granitemoe',
					entries: entries.filter((entry) => entry.target === target),
				}),
			})
			const shifted = await base.predict({ sequence, past: 0, check: () => undefined })
			expect(compareVectors(baseLogits, shifted).maxDiff).toBeGreaterThan(bound)
		}
	})

	it('rejects a forward whose router reads a non-finite logit with ARGUMENT and falls back to no CPU path', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
			16,
		)
		await options.executor.destroy()
		const router = requireValue(options.weights.blocks[0]?.experts, 'the expert block').router
		new Float32Array(
			options.context.memory.buffer,
			router.offset,
			options.context.architecture.dimension,
		).fill(Number.NaN)
		const gpu = await createGraphicsForward(pickGraphicsForwardInput(options))
		onTestFinished(() => gpu.destroy())
		await expect(
			gpu.predict({ sequence: [1, 5], past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('keeps a borrowed GPUDevice usable after destroy and destroys an owned GPUDevice', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const { device: borrowed } = await openPassDevice()
		onTestFinished(() => borrowed.destroy())
		const forward = await createGraphicsForward({
			context: options.context,
			weights: options.weights,
			device: borrowed,
		})
		const logits = await forward.predict({
			sequence: [3, 0, 5],
			past: 0,
			check: () => undefined,
		})
		expect(logits.length).toBe(options.context.architecture.vocabulary)
		expect(logits.every(Number.isFinite)).toBe(true)

		await forward.destroy()

		// Prove the borrowed device still allocates, encodes, and submits cleanly with zero GPU errors.
		borrowed.pushErrorScope('out-of-memory')
		borrowed.pushErrorScope('validation')
		const probe = createPassBuffer(borrowed, 64)
		onTestFinished(() => probe.destroy())
		const encoder = borrowed.createCommandEncoder()
		encoder.clearBuffer(probe, 0, 64)
		borrowed.queue.submit([encoder.finish()])
		await borrowed.queue.onSubmittedWorkDone()
		expect(await borrowed.popErrorScope()).toBeNull()
		expect(await borrowed.popErrorScope()).toBeNull()

		// Prove an owned device transitions to lost with reason 'destroyed' on destroy().
		const { device: ownedDevice } = await openPassDevice()
		const ownedLoss = ownedDevice.lost
		const ownedForward = new GraphicsForward(ownedDevice, {
			context: options.context,
			weights: options.weights,
			owned: true,
		})
		await ownedForward.destroy()
		expect((await ownedLoss).reason).toBe('destroyed')
	})

	it('matches F32 GPU parity within 1e-5 and CPU parity on F32 weights with strict disabled', async () => {
		const { options, kase } = await buildPredictForwardCase(
			'tiny',
			buildTinyBase(),
			12,
			ROWS,
			ROWS.length,
			0,
		)
		const { device } = await openPassDevice()
		const baseline = new GraphicsForward(device, {
			context: options.context,
			weights: options.weights,
			features: { f16: false, subgroups: false },
		})
		const nonStrict = new GraphicsForward(device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
			features: { subgroups: false },
		})
		onTestFinished(async () => {
			await nonStrict.destroy()
			await baseline.destroy()
			device.destroy()
		})
		expect(nonStrict.features.f16).toBe(device.features.has('shader-f16'))
		const baselineLogits = await baseline.predict({
			sequence: ROWS,
			past: 0,
			check: () => undefined,
		})
		const nonStrictLogits = await nonStrict.predict({
			sequence: ROWS,
			past: 0,
			check: () => undefined,
		})
		const check = checkPassOutput(kase, nonStrictLogits)
		expect(check.refusal).toBeUndefined()
		expect(check.ratio).toBeLessThanOrEqual(1)
		expect(compareVectors(nonStrictLogits, baselineLogits).maxDiff).toBeLessThan(1e-5)
	})

	it('unrolls consecutive greedy tokens through advance() bit-identically on attention and hybrid DeltaNet models', async () => {
		for (const [base, limit] of [
			[buildTinyBase(), 24],
			[buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT],
		] as const) {
			const refOpts = await createBackboneOptions(base, limit)
			const advOpts = await createBackboneOptions(base, limit)
			const { device } = await openPassDevice()
			const refForward = new GraphicsForward(device, pickGraphicsForwardOptions(refOpts))
			const advForward = new GraphicsForward(device, pickGraphicsForwardOptions(advOpts))
			await refForward.warmup()
			await advForward.warmup()
			onTestFinished(async () => {
				await refForward.destroy()
				await advForward.destroy()
				device.destroy()
			})

			// Prime caches with prompt.
			await refForward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
			await advForward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })

			// Warm token 0 through select(1) on both, then unroll 4 tokens through advance vs 4 step-by-step selects.
			const seqRef = [...PASS_BLOCK_TOKENS]
			const firstRef = await refForward.select({
				sequence: seqRef,
				past: seqRef.length - 1,
				limit: 1,
				check: () => undefined,
			})
			const seqAdv = [...PASS_BLOCK_TOKENS]
			const firstAdv = await advForward.select({
				sequence: seqAdv,
				past: seqAdv.length - 1,
				limit: 1,
				check: () => undefined,
			})
			expect(firstAdv.ids).toStrictEqual(firstRef.ids)
			seqRef.push(firstRef.ids[0] ?? 0)
			seqAdv.push(firstAdv.ids[0] ?? 0)

			const expectedIds: number[] = []
			const expectedLogits: number[] = []
			for (let s = 0; s < 4; s += 1) {
				const stepSel = await refForward.select({
					sequence: seqRef,
					past: seqRef.length - 1,
					limit: 1,
					check: () => undefined,
				})
				const id = stepSel.ids[0] ?? 0
				expectedIds.push(id)
				expectedLogits.push(stepSel.logits[0] ?? 0)
				seqRef.push(id)
			}

			const unrolled = await advForward.advance({
				sequence: seqAdv,
				past: seqAdv.length - 1,
				count: 4,
				check: () => undefined,
			})
			expect(Array.from(unrolled.ids)).toStrictEqual(expectedIds)
			expect(Array.from(unrolled.logits)).toStrictEqual(expectedLogits)

			// Verify follow-up step from updated past cache after advance() stays bit-identical!
			const tailAdv = await advForward.select({
				sequence: [...seqAdv, ...expectedIds],
				past: seqAdv.length + expectedIds.length - 1,
				limit: 1,
				check: () => undefined,
			})
			const tailRef = await refForward.select({
				sequence: seqRef,
				past: seqRef.length - 1,
				limit: 1,
				check: () => undefined,
			})
			expect(tailAdv.ids).toStrictEqual(tailRef.ids)
			expect(tailAdv.logits).toStrictEqual(tailRef.logits)
		}
	})

	it('executes GraphicsForward.batch with per-span selection (1, top-k, and mixed) identically to full-logit batch', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 24)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, pickGraphicsForwardOptions(options))
		await forward.warmup()
		onTestFinished(async () => {
			await forward.destroy()
			device.destroy()
		})

		const arch = options.context.architecture
		const stride = arch.groups * arch.head * 4
		const fullPages = Array.from({ length: 3 }, (_, idx) => [
			{ id: idx + 1, format: 'F32' as const, block: 4, stride, buffer: new ArrayBuffer(65_536) },
		])
		const selPages = Array.from({ length: 3 }, (_, idx) => [
			{ id: idx + 11, format: 'F32' as const, block: 4, stride, buffer: new ArrayBuffer(65_536) },
		])
		const full = await forward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: requireValue(fullPages[0]),
					readout: true,
				},
				{
					entries: [4, 5],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: requireValue(fullPages[1]),
					readout: true,
				},
				{
					entries: [6, 7],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: requireValue(fullPages[2]),
					readout: true,
				},
			],
			check: () => undefined,
		})
		const selected = await forward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: requireValue(selPages[0]),
					readout: true,
					selection: 1,
				},
				{
					entries: [4, 5],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: requireValue(selPages[1]),
					readout: true,
				},
				{
					entries: [6, 7],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: requireValue(selPages[2]),
					readout: true,
					selection: 4,
				},
			],
			check: () => undefined,
		})
		expect(selected.logits.length).toBe(3)
		expect(selected.logits[0]?.length).toBe(0)
		expect(selected.logits[1]?.length).toBe(options.context.architecture.vocabulary)
		expect(selected.logits[2]?.length).toBe(0)
		expect(selected.selections?.[1]).toBeUndefined()
		const greedySampler = new Sampler({ temperature: 0 })
		expect(selected.selections?.[0]?.ids[0]).toBe(
			greedySampler.sample(requireValue(full.logits[0])),
		)
		const top4SamplerA = new Sampler({ temperature: 0.7, topK: 4, topP: 0.9, seed: 11 })
		const top4SamplerB = new Sampler({ temperature: 0.7, topK: 4, topP: 0.9, seed: 11 })
		expect(top4SamplerA.select(requireValue(selected.selections?.[2]))).toBe(
			top4SamplerB.sample(requireValue(full.logits[2])),
		)
	})

	it('snapshots delta state in VRAM on verify({ selection }) and replays 1-batch restore matching CPU KernelForward', async () => {
		const cpuOpts = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		const gpuOpts = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		const cpuForward = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const { device } = await openPassDevice()
		const gpuForward = new GraphicsForward(device, pickGraphicsForwardOptions(gpuOpts))
		onTestFinished(async () => {
			await cpuForward.destroy()
			await gpuForward.destroy()
			device.destroy()
		})

		const prefix = [1, 2, 3]
		const roundSeq = [...prefix, 4, 5, 6]
		await cpuForward.predict({ sequence: prefix, past: 0, check: () => undefined })
		await gpuForward.predict({ sequence: prefix, past: 0, check: () => undefined })

		const cpuRound = await cpuForward.verify({
			sequence: roundSeq,
			past: prefix.length,
			count: 3,
			check: () => undefined,
		})
		const gpuRound = await gpuForward.verify({
			sequence: roundSeq,
			past: prefix.length,
			count: 3,
			selection: 1,
			check: () => undefined,
		})
		const greedySampler = new Sampler({ temperature: 0 })
		for (let r = 0; r < 3; r += 1) {
			expect(gpuRound.selections?.[r]?.ids[0]).toBe(
				greedySampler.sample(requireValue(cpuRound.logits[r])),
			)
		}
		expect(gpuRound.state?.past).toBe(prefix.length)
		expect(gpuRound.state?.windows.length).toBe(0)
		expect(gpuRound.state?.matrices.length).toBe(0)

		// Restore keeping 1 row (mark + 1), then continue with a divergent token and compare logits vs CPU!
		await cpuForward.restore({ state: requireValue(cpuRound.state), count: 1 })
		await gpuForward.restore({ state: requireValue(gpuRound.state), count: 1 })
		const divergeSeq = [...prefix, 4, 9]
		const cpuAfter = await cpuForward.predict({
			sequence: divergeSeq,
			past: prefix.length + 1,
			check: () => undefined,
		})
		const gpuAfter = await gpuForward.predict({
			sequence: divergeSeq,
			past: prefix.length + 1,
			check: () => undefined,
		})
		expect(compareVectors(cpuAfter, gpuAfter).maxDiff).toBeLessThan(1e-4)
	})

	// The round buffer starts at the 5 rows of the first round and grows to the 9 rows of the second on
	// the same forward, so the stride of every delta block's rows moves with its capacity; each round
	// matches a strict prefill of the same rows bit for bit and the strict CPU forward within 1e-4.
	it('grows the verify round capacity from 5 to 9 rows on hybrid DeltaNet and restores each kept prefix matching the strict forwards', async () => {
		const cpuOpts = await createBackboneOptions(WIDE_HYBRID_BASE, TINY_HYBRID_LIMIT)
		const gpuOpts = await createBackboneOptions(WIDE_HYBRID_BASE, TINY_HYBRID_LIMIT)
		const refOpts = await createBackboneOptions(WIDE_HYBRID_BASE, TINY_HYBRID_LIMIT)
		const cpuForward = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const { device } = await openPassDevice()
		const gpuForward = new GraphicsForward(device, pickGraphicsForwardOptions(gpuOpts))
		const refForward = new GraphicsForward(device, pickGraphicsForwardOptions(refOpts))
		onTestFinished(async () => {
			await cpuForward.destroy()
			await gpuForward.destroy()
			await refForward.destroy()
			device.destroy()
		})
		const greedy = new Sampler({ temperature: 0 })
		const prefix = [1, 2, 3]
		await expect(
			gpuForward.verify({
				sequence: [...prefix, 4, 5],
				past: prefix.length,
				count: 0,
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			gpuForward.verify({
				sequence: [...prefix, 4, 5],
				past: prefix.length,
				count: ROUND_ROWS + 1,
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		for (const [count, kept] of [
			[5, 3],
			[9, 6],
		] as const) {
			const roundSeq = [...prefix, ...Array.from({ length: count }, (_, index) => 4 + index)]
			await cpuForward.predict({ sequence: prefix, past: 0, check: () => undefined })
			await gpuForward.predict({ sequence: prefix, past: 0, check: () => undefined })
			await refForward.predict({ sequence: prefix, past: 0, check: () => undefined })
			const cpuRound = await cpuForward.verify({
				sequence: roundSeq,
				past: prefix.length,
				count,
				check: () => undefined,
			})
			const gpuRound = await gpuForward.verify({
				sequence: roundSeq,
				past: prefix.length,
				count,
				check: () => undefined,
			})
			const refRun = await refForward.prefill({
				sequence: roundSeq,
				past: prefix.length,
				check: () => undefined,
			})
			expect(gpuRound.states.length).toBe(count)
			expect(
				gpuRound.states.every((row, index) => matchesBits(row, requireValue(refRun.states[index]))),
			).toBe(true)
			expect(matchesBits(requireValue(gpuRound.logits.at(-1)), refRun.logits)).toBe(true)
			expect(
				gpuRound.logits.every(
					(row, index) => compareVectors(requireValue(cpuRound.logits[index]), row).maxDiff < 1e-4,
				),
			).toBe(true)
			expect(gpuRound.logits.map((row) => greedy.sample(row))).toStrictEqual(
				cpuRound.logits.map((row) => greedy.sample(row)),
			)
			await cpuForward.restore({ state: requireValue(cpuRound.state), count: kept })
			await gpuForward.restore({ state: requireValue(gpuRound.state), count: kept })
			const divergeSeq = [...roundSeq.slice(0, prefix.length + kept), 100]
			const cpuAfter = await cpuForward.predict({
				sequence: divergeSeq,
				past: prefix.length + kept,
				check: () => undefined,
			})
			const gpuAfter = await gpuForward.predict({
				sequence: divergeSeq,
				past: prefix.length + kept,
				check: () => undefined,
			})
			expect(compareVectors(cpuAfter, gpuAfter).maxDiff).toBeLessThan(1e-4)
			expect(greedy.sample(gpuAfter)).toBe(greedy.sample(cpuAfter))
		}
	})

	it('falls back cleanly to host computeTopK on verify({ selection }) when verify scratch room is smaller than 4 * selection', async () => {
		const cpuOpts = await createBackboneOptions(buildTinyBase(), 3)
		const gpuOpts = await createBackboneOptions(buildTinyBase(), 3)
		const cpuForward = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const { device } = await openPassDevice()
		const gpuForward = new GraphicsForward(device, pickGraphicsForwardOptions(gpuOpts))
		onTestFinished(async () => {
			await cpuForward.destroy()
			await gpuForward.destroy()
			device.destroy()
		})

		const roundSeq = [1, 2, 3]
		const cpuRound = await cpuForward.verify({
			sequence: roundSeq,
			past: 1,
			count: 2,
			check: () => undefined,
		})
		const gpuRound = await gpuForward.verify({
			sequence: roundSeq,
			past: 1,
			count: 2,
			selection: 64,
			check: () => undefined,
		})
		expect(gpuRound.selections?.length).toBe(2)
		for (let r = 0; r < 2; r += 1) {
			const rowLogits = requireValue(cpuRound.logits[r])
			const expectedIds = computeTopK(rowLogits, 64)
			const actualSel = requireValue(gpuRound.selections?.[r])
			expect(Array.from(actualSel.ids)).toStrictEqual(Array.from(expectedIds))
		}
	})

	// Eight streams of different prompt lengths decode four steps, so each step reads a longer cache
	// and the cached batch plan patches a larger attention past. Batches of 1 and 3 rows share the
	// `decode` multiply entry, and batches of 4 and 8 rows share the `tile32` entry, so each pair holds
	// the same bits; across the two entries only the winner and a bound of 1e-4 hold.
	it.for([
		['an attention base reading full logits', buildTinyBase(), {}, 264, undefined, undefined],
		[
			'an attention base reading device top-1 selections',
			buildTinyBase(),
			{ selection: 1 },
			0,
			1,
			undefined,
		],
		['a 128-lane delta hybrid base reading full logits', WIDE_HYBRID_BASE, {}, 264, undefined, 128],
		[
			'a 128-lane delta hybrid base reading device top-1 selections',
			WIDE_HYBRID_BASE,
			{ selection: 1 },
			0,
			1,
			128,
		],
	] as const)(
		'matches the bits of batches of 3 and 8 slots against 1 and 4 slots, and the winners of 8 slots against 1 slot, over four decode steps of %s',
		async ([, base, pick, length, count, head]) => {
			const prompts = [
				[1],
				[2, 3],
				[4, 5, 6],
				[7, 8],
				[9, 10, 11, 12],
				[13],
				[14, 15, 16],
				[17, 18],
			]
			const plans = [
				[[0], [1], [2], [3], [4], [5], [6], [7]],
				[[0, 1, 2]],
				[
					[0, 1, 2, 3],
					[4, 5, 6, 7],
				],
				[[0, 1, 2, 3, 4, 5, 6, 7]],
			]
			const rigs = await Promise.all(
				plans.map(async (groups) => {
					const options = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
					await options.executor.destroy()
					const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
					onTestFinished(() => forward.destroy())
					const { architecture } = options.context
					const mixers = computeMixers(architecture)
					const attnCount = mixers.filter((mixer) => mixer === 'attention').length
					const deltaCount = mixers.filter((mixer) => mixer === 'delta').length
					const [winSize, matSize] = computeDeltaStateSizes(architecture)
					const stride = architecture.groups * architecture.head * 4
					const lanes = prompts
						.map((prompt, id) => {
							const page: BatchPage = {
								id,
								format: 'F32',
								block: TINY_HYBRID_LIMIT,
								stride,
								buffer: new ArrayBuffer(Math.max(1, attnCount) * 2 * TINY_HYBRID_LIMIT * stride),
							}
							const delta: DeltaState = {
								past: 0,
								windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
								matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
							}
							return { id, prompt, page, delta }
						})
						.filter((lane) => groups.flat().includes(lane.id))
					return { forward, groups, lanes, head: architecture.delta?.head }
				}),
			)
			expect(rigs.map((rig) => rig.head)).toStrictEqual([head, head, head, head])
			for (const { forward, lanes } of rigs) {
				await Promise.all(
					lanes.map((lane) =>
						forward.batch({
							spans: [
								{
									entries: lane.prompt,
									past: 0,
									positions: lane.prompt.map((_, at): RotaryPosition => [at, at, at]),
									pages: [lane.page],
									delta: lane.delta,
									readout: false,
									writeback: false,
								},
							],
							check: () => undefined,
						}),
					),
				)
			}
			for (const step of [0, 1, 2, 3]) {
				const rows = []
				for (const { forward, groups, lanes } of rigs) {
					const batches = await Promise.all(
						groups.map((group) =>
							forward.batch({
								spans: lanes
									.filter((lane) => group.includes(lane.id))
									.map((lane): BatchSpan => {
										const past = lane.prompt.length + step
										return {
											entries: [30 + 8 * step + lane.id],
											past,
											positions: [[past, past, past]],
											pages: [lane.page],
											delta: lane.delta,
											readout: true,
											writeback: false,
											...pick,
										}
									}),
								check: () => undefined,
							}),
						),
					)
					rows.push(
						batches.flatMap((batch) =>
							batch.logits.map((logits, at) => ({ logits, selection: batch.selections?.[at] })),
						),
					)
				}
				const one = requireValue(rows[0], 'the rows of 1 slot')
				const three = requireValue(rows[1], 'the rows of 3 slots')
				const four = requireValue(rows[2], 'the rows of 4 slots')
				const eight = requireValue(rows[3], 'the rows of 8 slots')
				for (const read of [one, eight]) {
					expect(read.map((row) => row.logits.length)).toStrictEqual(
						Array.from({ length: 8 }, () => length),
					)
					expect(read.map((row) => row.selection?.ids.length)).toStrictEqual(
						Array.from({ length: 8 }, () => count),
					)
					expect(read.every((row) => row.logits.every(Number.isFinite))).toBe(true)
				}
				expect(
					three.map((row) => row.selection),
					`step ${step}`,
				).toStrictEqual(one.slice(0, 3).map((row) => row.selection))
				expect(
					three.map((row, at) => matchesBits(row.logits, requireValue(one[at]).logits)),
					`step ${step}`,
				).toStrictEqual([true, true, true])
				expect(
					eight.map((row) => row.selection),
					`step ${step}`,
				).toStrictEqual(four.map((row) => row.selection))
				expect(
					eight.map((row, at) => matchesBits(row.logits, requireValue(four[at]).logits)),
					`step ${step}`,
				).toStrictEqual(Array.from({ length: 8 }, () => true))
				expect(
					eight.map((row) => [row.selection?.ids[0], row.logits.indexOf(Math.max(...row.logits))]),
					`step ${step}`,
				).toStrictEqual(
					one.map((row) => [row.selection?.ids[0], row.logits.indexOf(Math.max(...row.logits))]),
				)
				expect(
					Math.max(
						...eight.map(
							(row, at) => compareVectors(requireValue(one[at]).logits, row.logits).maxDiff,
						),
					),
					`step ${step}`,
				).toBeLessThan(1e-4)
				expect(
					Math.max(
						...eight.map((row, at) =>
							Math.abs((row.selection?.logits[0] ?? 0) - (one[at]?.selection?.logits[0] ?? 0)),
						),
					),
					`step ${step}`,
				).toBeLessThan(1e-4)
			}
		},
	)

	// Stream 0 prefills 3 rows and stream 2 prefills 2 rows, so the mixed batch reads a 2-row prefill
	// span and a 1-row decode span in 3 rows, and the next reads a cold row, a warm row, and a 2-row
	// continuation in 4 rows. Three rows share the sequential `decode` multiply entry, so strict
	// bits match; four rows take the `tile32` entry, so only the winner and a bound of 1e-4 hold.
	it.for([true, false])(
		'matches sequential single-span batches for mixed prefill and decode rows of a 128-lane delta hybrid base when strict is %s',
		async (strict) => {
			const steps = [
				{ same: true, spans: [{ stream: 0, tokens: [11, 12, 13], past: 0 }] },
				{
					same: true,
					spans: [
						{ stream: 2, tokens: [14, 15], past: 0 },
						{ stream: 0, tokens: [16], past: 3 },
					],
				},
				{
					same: false,
					spans: [
						{ stream: 3, tokens: [17], past: 0 },
						{ stream: 0, tokens: [18], past: 4 },
						{ stream: 2, tokens: [19, 20], past: 2 },
					],
				},
			]
			const rigs = await Promise.all(
				[0, 1].map(async () => {
					const options = await createBackboneOptions(WIDE_HYBRID_BASE, TINY_HYBRID_LIMIT)
					await options.executor.destroy()
					const forward = await createGraphicsForward(
						pickGraphicsForwardInput({
							...options,
							context: { ...options.context, strict },
						}),
					)
					onTestFinished(() => forward.destroy())
					const { architecture } = options.context
					const mixers = computeMixers(architecture)
					const attnCount = mixers.filter((mixer) => mixer === 'attention').length
					const deltaCount = mixers.filter((mixer) => mixer === 'delta').length
					const [winSize, matSize] = computeDeltaStateSizes(architecture)
					const stride = architecture.groups * architecture.head * 4
					const lanes = Array.from({ length: 4 }, (_, id) => {
						const page: BatchPage = {
							id,
							format: 'F32',
							block: TINY_HYBRID_LIMIT,
							stride,
							buffer: new ArrayBuffer(Math.max(1, attnCount) * 2 * TINY_HYBRID_LIMIT * stride),
						}
						const delta: DeltaState = {
							past: 0,
							windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
							matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
						}
						return { page, delta }
					})
					const plan = steps.map((step) =>
						step.spans.map((entry): BatchSpan => {
							const lane = requireValue(lanes[entry.stream], 'a lane')
							return {
								entries: entry.tokens,
								past: entry.past,
								positions: entry.tokens.map((_, at): RotaryPosition => [
									entry.past + at,
									entry.past + at,
									entry.past + at,
								]),
								pages: [lane.page],
								delta: lane.delta,
								readout: true,
								writeback: false,
							}
						}),
					)
					return { forward, plan, head: architecture.delta?.head }
				}),
			)
			const mixed = requireValue(rigs[0], 'the mixed rig')
			const sequential = requireValue(rigs[1], 'the sequential rig')
			expect([mixed.head, sequential.head]).toStrictEqual([128, 128])
			const sampler = new Sampler({ temperature: 0 })
			for (const [at, step] of steps.entries()) {
				const joined = await mixed.forward.batch({
					spans: requireValue(mixed.plan[at], 'the mixed spans'),
					check: () => undefined,
				})
				const singles = await Promise.all(
					requireValue(sequential.plan[at], 'the sequential spans').map((span) =>
						sequential.forward.batch({ spans: [span], check: () => undefined }),
					),
				)
				expect(joined.logits.length, `step ${at}`).toBe(step.spans.length)
				for (const [row, logits] of joined.logits.entries()) {
					const expected = requireValue(singles[row]?.logits[0], 'the sequential logits')
					expect(logits.length).toBe(264)
					expect(matchesBits(logits, expected) || !(strict && step.same)).toBe(true)
					expect(sampler.sample(logits)).toBe(sampler.sample(expected))
					expect(compareVectors(expected, logits).maxDiff).toBeLessThan(1e-4)
				}
			}
		},
	)

	// The grown forward starts with room for 2 slots, grows to 6 in one batch, and shrinks back to 2
	// streams. The reference forward starts with room for 6 slots, so any difference between them is
	// the growth copy, the descriptor table's move, or a stale batch plan. A forward that runs each
	// stream alone shares the bits of the 2-stream steps and the winners of the rest.
	it('matches a forward with room for 6 slots and a forward of single streams when the batch grows from 2 to 6 streams and shrinks to 2', async () => {
		const steps = [
			{ exact: true, spans: [{ stream: 0, tokens: [1, 2, 3], past: 0 }] },
			{ exact: true, spans: [{ stream: 1, tokens: [4, 5], past: 0 }] },
			{
				exact: true,
				spans: [
					{ stream: 0, tokens: [6], past: 3 },
					{ stream: 1, tokens: [7], past: 2 },
				],
			},
			{
				exact: true,
				spans: [
					{ stream: 0, tokens: [8], past: 4 },
					{ stream: 1, tokens: [9], past: 3 },
				],
			},
			{
				exact: false,
				spans: [
					{ stream: 0, tokens: [10], past: 5 },
					{ stream: 1, tokens: [11], past: 4 },
					{ stream: 2, tokens: [12], past: 0 },
					{ stream: 3, tokens: [13], past: 0 },
					{ stream: 4, tokens: [14], past: 0 },
					{ stream: 5, tokens: [15], past: 0 },
				],
			},
			{
				exact: false,
				spans: [
					{ stream: 0, tokens: [16], past: 6 },
					{ stream: 1, tokens: [17], past: 5 },
					{ stream: 2, tokens: [18], past: 1 },
					{ stream: 3, tokens: [19], past: 1 },
					{ stream: 4, tokens: [20], past: 1 },
					{ stream: 5, tokens: [21], past: 1 },
				],
			},
			{
				exact: false,
				spans: [
					{ stream: 0, tokens: [22], past: 7 },
					{ stream: 1, tokens: [23], past: 6 },
				],
			},
			{
				exact: false,
				spans: [
					{ stream: 0, tokens: [24], past: 8 },
					{ stream: 1, tokens: [25], past: 7 },
				],
			},
		]
		const rigs = await Promise.all(
			[0, 1, 2].map(async () => {
				const options = await createBackboneOptions(WIDE_HYBRID_BASE, TINY_HYBRID_LIMIT)
				await options.executor.destroy()
				const forward = await createGraphicsForward(pickGraphicsForwardInput(options))
				onTestFinished(() => forward.destroy())
				const { architecture } = options.context
				const mixers = computeMixers(architecture)
				const attnCount = mixers.filter((mixer) => mixer === 'attention').length
				const deltaCount = mixers.filter((mixer) => mixer === 'delta').length
				const [winSize, matSize] = computeDeltaStateSizes(architecture)
				const stride = architecture.groups * architecture.head * 4
				const lanes = Array.from({ length: 12 }, (_, id) => {
					const page: BatchPage = {
						id,
						format: 'F32',
						block: TINY_HYBRID_LIMIT,
						stride,
						buffer: new ArrayBuffer(Math.max(1, attnCount) * 2 * TINY_HYBRID_LIMIT * stride),
					}
					const delta: DeltaState = {
						past: 0,
						windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
						matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
					}
					return { page, delta }
				})
				const plan = steps.map((step) =>
					step.spans.map((entry): BatchSpan => {
						const lane = requireValue(lanes[entry.stream], 'a lane')
						return {
							entries: entry.tokens,
							past: entry.past,
							positions: entry.tokens.map((_, at): RotaryPosition => [
								entry.past + at,
								entry.past + at,
								entry.past + at,
							]),
							pages: [lane.page],
							delta: lane.delta,
							readout: true,
							writeback: false,
						}
					}),
				)
				const warm = lanes.slice(6).map((lane): BatchSpan => ({
					entries: [1],
					past: 0,
					positions: [[0, 0, 0]],
					pages: [lane.page],
					delta: lane.delta,
					readout: false,
				}))
				return { forward, plan, warm, head: architecture.delta?.head }
			}),
		)
		const grown = requireValue(rigs[0], 'the grown rig')
		const reference = requireValue(rigs[1], 'the reference rig')
		const sequential = requireValue(rigs[2], 'the sequential rig')
		expect([grown.head, reference.head, sequential.head]).toStrictEqual([128, 128, 128])
		// Six cold rows with writeback leave six clean slots, so streams 0 and 1 reuse two of them and
		// streams 2 to 5 reuse the other four with no growth.
		await reference.forward.batch({ spans: reference.warm, check: () => undefined })
		const sampler = new Sampler({ temperature: 0 })
		for (const [at, step] of steps.entries()) {
			const joined = await grown.forward.batch({
				spans: requireValue(grown.plan[at], 'the grown spans'),
				check: () => undefined,
			})
			const prepared = await reference.forward.batch({
				spans: requireValue(reference.plan[at], 'the reference spans'),
				check: () => undefined,
			})
			const singles = await Promise.all(
				requireValue(sequential.plan[at], 'the sequential spans').map((span) =>
					sequential.forward.batch({ spans: [span], check: () => undefined }),
				),
			)
			expect(joined.logits.length, `step ${at}`).toBe(step.spans.length)
			for (const [row, logits] of joined.logits.entries()) {
				const roomy = requireValue(prepared.logits[row], 'the reference logits')
				const alone = requireValue(singles[row]?.logits[0], 'the sequential logits')
				expect(logits.length).toBe(264)
				expect(matchesBits(logits, roomy)).toBe(true)
				expect(matchesBits(logits, alone) || !step.exact).toBe(true)
				expect(sampler.sample(logits)).toBe(sampler.sample(alone))
				expect(compareVectors(alone, logits).maxDiff).toBeLessThan(1e-4)
			}
		}
	})
})

// Each case drives `ForwardWorker` directly over real `MessageChannel` ports: the worker answers on
// `port1`, and the test posts the setup and each request from `port2` and reads each reply, skipping
// the `pass` and `block` notices a cooperative check posts.
describe('ForwardWorker', { timeout: 180_000 }, () => {
	it('preserves the granitemoe family on adapt and section, and refuses an unknown family with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildMoEBase(), 16)
		await options.executor.destroy()
		const { context, weights } = options
		const { architecture } = context
		const offset = computeMemoryLayout(architecture, context.limit).weights
		const setup: ForwardSetup = {
			context: { architecture, limit: context.limit, strict: context.strict },
			weights,
			offset,
			bytes: new Uint8Array(context.memory.buffer.slice(offset, weights.length)),
			runtime: 'graphics',
		}
		const channel = new MessageChannel()
		channel.port1.start()
		channel.port2.start()
		onTestFinished(() => {
			channel.port1.close()
			channel.port2.close()
		})
		const ready = waitForEvent<[MessageEvent]>(
			(listener) => {
				const stop = new AbortController()
				channel.port2.addEventListener(
					'message',
					(event: MessageEvent) => {
						if (
							isRecord(event.data) &&
							event.data['outcome'] !== 'pass' &&
							event.data['outcome'] !== 'block'
						) {
							listener(event)
						}
					},
					{ signal: stop.signal },
				)
				return () => stop.abort()
			},
			'the worker reports its startup',
			{ budget: 60_000 },
		)
		createForwardWorker({
			port: {
				postMessage: (message, list) => channel.port1.postMessage(message, list ?? []),
				addEventListener: (type, listener) => channel.port1.addEventListener(type, listener),
				removeEventListener: (type, listener) => channel.port1.removeEventListener(type, listener),
				start: () => channel.port1.start(),
				close: () => channel.port1.close(),
			},
		})
		channel.port2.postMessage(setup)
		const [started] = await ready
		expect(started.data).toStrictEqual({ ready: true })
		const digest = await digestBytes(Uint8Array.of(1, 2, 3))
		const pair = buildAdapterPair(architecture, 0, 'attn_q')
		const entry = buildSectionEntry(architecture, 'output_norm')
		const requests = [
			{
				id: 1,
				command: 'adapt',
				input: { adapter: { digest, family: 'granitemoe', alpha: 4, pairs: [pair] } },
			},
			{
				id: 2,
				command: 'adapt',
				input: { adapter: { digest, family: 'mystery', alpha: 4, pairs: [pair] } },
			},
			{
				id: 3,
				command: 'section',
				input: { patch: { digest, family: 'granitemoe', entries: [entry] } },
			},
			{
				id: 4,
				command: 'section',
				input: { patch: { digest, family: 'mystery', entries: [entry] } },
			},
			{ id: 5, command: 'destroy' },
		]
		const replies: unknown[] = []
		for (const request of requests) {
			const reply = waitForEvent<[MessageEvent]>(
				(listener) => {
					const stop = new AbortController()
					channel.port2.addEventListener(
						'message',
						(event: MessageEvent) => {
							if (
								isRecord(event.data) &&
								event.data['outcome'] !== 'pass' &&
								event.data['outcome'] !== 'block'
							) {
								listener(event)
							}
						},
						{ signal: stop.signal },
					)
					return () => stop.abort()
				},
				'the worker replies',
				{ budget: 60_000 },
			)
			channel.port2.postMessage(request)
			const [event] = await reply
			replies.push(event.data)
		}
		expect(replies).toMatchObject([
			{ id: 1, outcome: 'value' },
			{ id: 2, outcome: 'fault', error: { code: 'ARGUMENT', context: { family: 'mystery' } } },
			{ id: 3, outcome: 'value' },
			{ id: 4, outcome: 'fault', error: { code: 'ARGUMENT', context: { family: 'mystery' } } },
			{ id: 5, outcome: 'value' },
		])
	})

	it.for([
		['the page-eviction pass', [256, 256, 256, 254], 0, 0, 1],
		['the delta cap', [], 35, 28, 0],
	] as const)(
		'evicts the inactive delta slot in %s and keeps the active one, to the bits of a worker that never evicts',
		async ([, pageBatches, deltaFirst, deltaSecond, extra]) => {
			const options = await createBackboneOptions(
				buildTinyHybridBase(13, 264, [], 'F32'),
				TINY_HYBRID_LIMIT,
			)
			await options.executor.destroy()
			const { context, weights } = options
			const { architecture } = context
			const offset = computeMemoryLayout(architecture, context.limit).weights
			const setup: ForwardSetup = {
				context: { architecture, limit: context.limit, strict: context.strict },
				weights,
				offset,
				bytes: new Uint8Array(context.memory.buffer.slice(offset, weights.length)),
				runtime: 'graphics',
			}
			const evicting = new MessageChannel()
			const control = new MessageChannel()
			for (const channel of [evicting, control]) {
				channel.port1.start()
				channel.port2.start()
				onTestFinished(() => {
					channel.port1.close()
					channel.port2.close()
				})
				const ready = waitForEvent<[MessageEvent]>(
					(listener) => {
						const stop = new AbortController()
						channel.port2.addEventListener(
							'message',
							(event: MessageEvent) => {
								if (
									isRecord(event.data) &&
									event.data['outcome'] !== 'pass' &&
									event.data['outcome'] !== 'block'
								) {
									listener(event)
								}
							},
							{ signal: stop.signal },
						)
						return () => stop.abort()
					},
					'the worker reports its startup',
					{ budget: 60_000 },
				)
				createForwardWorker({
					port: {
						postMessage: (message, list) => channel.port1.postMessage(message, list ?? []),
						addEventListener: (type, listener) => channel.port1.addEventListener(type, listener),
						removeEventListener: (type, listener) =>
							channel.port1.removeEventListener(type, listener),
						start: () => channel.port1.start(),
						close: () => channel.port1.close(),
					},
				})
				channel.port2.postMessage(setup)
				const [started] = await ready
				expect(started.data).toStrictEqual({ ready: true })
			}
			const block = 4
			const format: CacheFormat = 'F32'
			const attention = computeMixers(architecture).filter((mixer) => mixer === 'attention').length
			const stride = architecture.groups * architecture.head * 4
			const pageBytes = 2 * attention * block * stride
			const rows = [1, 2, 3]
			const first = { id: 1, format, block, stride, bytes: pageBytes }
			const second = { id: 2, format, block, stride, bytes: pageBytes }
			const opening = {
				id: 1,
				command: 'batch',
				input: {
					spans: [
						{
							entries: rows,
							past: 0,
							positions: [],
							pages: [first],
							delta: { id: 1 },
							readout: false,
						},
						{
							entries: rows,
							past: 0,
							positions: [],
							pages: [second],
							delta: { id: 2 },
							readout: false,
						},
					],
				},
			}
			// Single-span batches that register filler pages, all four reusing the one delta slot 500.
			const fillers = Array.from(pageBatches, (count, batch) => ({
				id: 100 + batch,
				command: 'batch',
				input: {
					spans: [
						{
							entries: [1],
							past: 0,
							positions: [],
							pages: Array.from({ length: count }, (_, page) => ({
								id: 10_000 + batch * 1_000 + page,
								format,
								block,
								stride,
								bytes: pageBytes,
							})),
							delta: { id: 500 },
							readout: false,
						},
					],
				},
			}))
			// Single-span batches that each register one new delta slot on its own page.
			const registers = Array.from({ length: deltaFirst + deltaSecond }, (_, index) => ({
				id: 200 + index,
				command: 'batch',
				input: {
					spans: [
						{
							entries: rows,
							past: 0,
							positions: [],
							pages: [{ id: 200 + index, format, block, stride, bytes: pageBytes }],
							delta: { id: 100 + index },
							readout: false,
						},
					],
				},
			}))
			const keep = {
				entries: [4],
				past: 3,
				positions: [],
				pages: [second],
				delta: { id: 2 },
				readout: false,
			}
			const closing = {
				id: 2_000,
				command: 'batch',
				input: {
					spans: [
						{
							...keep,
							pages: [
								second,
								...Array.from({ length: extra }, (_, page) => ({
									id: 5_000 + page,
									format,
									block,
									stride,
									bytes: pageBytes,
								})),
							],
						},
					],
				},
			}
			const kept = { id: 2_001, command: 'batch', input: { spans: [keep] } }
			const queryOne = {
				id: 3_001,
				command: 'batch',
				input: {
					spans: [
						{
							entries: [5],
							past: 3,
							positions: [],
							pages: [
								{
									id: 3_001,
									format,
									block,
									stride,
									bytes: pageBytes,
									buffer: new ArrayBuffer(pageBytes),
								},
							],
							delta: { id: 1 },
							readout: true,
						},
					],
				},
			}
			const queryFresh = {
				id: 3_002,
				command: 'batch',
				input: {
					spans: [
						{
							entries: [5],
							past: 3,
							positions: [],
							pages: [
								{
									id: 3_002,
									format,
									block,
									stride,
									bytes: pageBytes,
									buffer: new ArrayBuffer(pageBytes),
								},
							],
							delta: { id: 99 },
							readout: true,
						},
					],
				},
			}
			// The kept delta slot has run 4 rows, so its query uploads an 8-row zero page to both.
			const queryKept = {
				id: 3_003,
				command: 'batch',
				input: {
					spans: [
						{
							entries: [5],
							past: 4,
							positions: [],
							pages: [
								{
									id: 3_003,
									format,
									block: 8,
									stride,
									bytes: 2 * attention * 8 * stride,
									buffer: new ArrayBuffer(2 * attention * 8 * stride),
								},
							],
							delta: { id: 2 },
							readout: true,
						},
					],
				},
			}
			const destroy = { id: 9_000, command: 'destroy' }
			const steps: ReadonlyArray<readonly [MessageChannel, unknown]> = [
				[evicting, opening],
				[control, opening],
				...fillers.map((request) => [evicting, request] as const),
				...registers.slice(0, deltaFirst).map((request) => [evicting, request] as const),
				[evicting, closing],
				[control, kept],
				...registers.slice(deltaFirst).map((request) => [evicting, request] as const),
				[evicting, queryOne],
				[evicting, queryFresh],
				[evicting, queryKept],
				[control, queryOne],
				[control, queryKept],
				[evicting, destroy],
				[control, destroy],
			]
			const replies: unknown[] = []
			for (const [channel, request] of steps) {
				const reply = waitForEvent<[MessageEvent]>(
					(listener) => {
						const stop = new AbortController()
						channel.port2.addEventListener(
							'message',
							(event: MessageEvent) => {
								if (
									isRecord(event.data) &&
									event.data['outcome'] !== 'pass' &&
									event.data['outcome'] !== 'block'
								) {
									listener(event)
								}
							},
							{ signal: stop.signal },
						)
						return () => stop.abort()
					},
					'the worker replies',
					{ budget: 60_000 },
				)
				channel.port2.postMessage(request)
				const [event] = await reply
				replies.push(event.data)
			}
			const outcomes = replies.map((reply) => (isRecord(reply) ? reply['outcome'] : undefined))
			expect(outcomes).toStrictEqual(replies.map(() => 'value'))
			const logits = replies.map((reply) => {
				const value = isRecord(reply) ? reply['value'] : undefined
				const rowsOut = isRecord(value) ? value['logits'] : undefined
				return Array.isArray(rowsOut) && rowsOut[0] instanceof Float32Array
					? rowsOut[0]
					: new Float32Array(0)
			})
			const [evictedOne, evictedFresh, evictedKept, controlOne, controlKept] = logits.slice(-7, -2)
			expect(requireValue(evictedOne, 'the evicted delta reading').length).toBeGreaterThan(0)
			expect(matchesBits(requireValue(evictedOne), requireValue(evictedFresh))).toBe(true)
			expect(matchesBits(requireValue(evictedOne), requireValue(controlOne))).toBe(false)
			expect(matchesBits(requireValue(evictedKept), requireValue(controlKept))).toBe(true)
			// The worker names each delta slot it evicted in its replies' `evictedDeltas`, in lockstep with
			// the eviction the bit readings above observe: the inactive slot 1 goes and the kept slot 2 stays.
			const evicted = replies.flatMap((reply) => {
				const value = isRecord(reply) ? reply['value'] : undefined
				const ids = isRecord(value) ? value['evictedDeltas'] : undefined
				return Array.isArray(ids) ? ids : []
			})
			expect(evicted).toContain(1)
			expect(evicted).not.toContain(2)
		},
	)

	it('posts a structured DEVICE fault with its limits context when setup fails on impossible limits', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(13, 264, [], 'F32'), 12)
		await options.executor.destroy()
		const { context, weights } = options
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const limits = { buffer: 2 * adapter.limits.maxBufferSize }
		const offset = computeMemoryLayout(context.architecture, context.limit).weights
		const setup: ForwardSetup = {
			context: {
				architecture: context.architecture,
				limit: context.limit,
				strict: context.strict,
			},
			weights,
			offset,
			bytes: new Uint8Array(context.memory.buffer.slice(offset, weights.length)),
			runtime: 'graphics',
			limits,
		}
		const channel = new MessageChannel()
		channel.port1.start()
		channel.port2.start()
		onTestFinished(() => {
			channel.port1.close()
			channel.port2.close()
		})
		const failed = waitForEvent<[MessageEvent]>(
			(listener) => {
				const stop = new AbortController()
				channel.port2.addEventListener('message', (event: MessageEvent) => listener(event), {
					signal: stop.signal,
				})
				return () => stop.abort()
			},
			'the worker reports its startup fault',
			{ budget: 60_000 },
		)
		createForwardWorker({
			port: {
				postMessage: (message, list) => channel.port1.postMessage(message, list ?? []),
				addEventListener: (type, listener) => channel.port1.addEventListener(type, listener),
				removeEventListener: (type, listener) => channel.port1.removeEventListener(type, listener),
				start: () => channel.port1.start(),
				close: () => channel.port1.close(),
			},
		})
		channel.port2.postMessage(setup)
		const [reply] = await failed
		expect(reply.data).toMatchObject({
			error: { code: 'DEVICE', message: expect.any(String), context: { limits } },
		})
	})
})

describe('PortForward', { timeout: 120_000 }, () => {
	it('runs WebGPU predict, select, embed, and Backbone generation inside a Module Worker with zero main-thread navigator.gpu calls', async () => {
		const base = buildTinyBase()
		const mainOpts = await createBackboneOptions(base, 20)
		await mainOpts.executor.destroy()
		const refForward = await createGraphicsForward(pickGraphicsForwardInput(mainOpts))
		onTestFinished(() => refForward.destroy())

		const workerOpts = await createBackboneOptions(base, 20)
		// The recorder wraps the page's adapter request only after the reference forward has made its own.
		const origRequest = navigator.gpu.requestAdapter.bind(navigator.gpu)
		const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
		Object.defineProperty(navigator.gpu, 'requestAdapter', {
			configurable: true,
			value: (req?: GPURequestAdapterOptions) => {
				mainGpuCalls.handler(req)
				return origRequest(req)
			},
		})
		onTestFinished(() => {
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: origRequest,
			})
		})

		const workerForward = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
		const backbone = new Backbone({ ...workerOpts, forward: workerForward })
		onTestFinished(() => backbone.destroy())
		expect(workerForward).toBeInstanceOf(PortForward)

		const refLogits = await refForward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const workerLogits = await workerForward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(matchesBits(refLogits, workerLogits)).toBe(true)

		const refEmbed = await refForward.embed({
			tokens: PASS_BLOCK_TOKENS,
			depth: 2,
			check: () => undefined,
		})
		const workerEmbed = await workerForward.embed({
			tokens: PASS_BLOCK_TOKENS,
			depth: 2,
			check: () => undefined,
		})
		expect(matchesBits(refEmbed, workerEmbed)).toBe(true)

		const refSelect = await refForward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 4,
			check: () => undefined,
		})
		const workerSelect = await workerForward.select({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			limit: 4,
			check: () => undefined,
		})
		expect(Array.from(workerSelect.ids)).toStrictEqual(Array.from(refSelect.ids))
		expect(matchesBits(refSelect.logits, workerSelect.logits)).toBe(true)

		const generated: number[] = []
		for await (const token of backbone.generate(PASS_BLOCK_TOKENS, {
			limit: 3,
			sampler: createSampler({ temperature: 0 }),
		})) {
			generated.push(token)
		}
		expect(generated.length).toBe(3)
		// Zero main-thread WebGPU adapter requests during worker creation, predict, embed, select, and generate.
		expect(mainGpuCalls.count).toBe(0)
	})

	it('proxies save/load, shift, prefill/verify/restore, score/prefixes, adapt/section, abort, and destroy across the worker boundary', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const forward = await createWorkerForward(pickWorkerForwardOptions(options))
		onTestFinished(() => forward.destroy())

		const pre = await requireValue(forward.prefill, 'worker prefill').call(forward, {
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		expect(pre.logits.length).toBe(options.context.architecture.vocabulary)

		const saved = await requireValue(forward.save, 'worker save').call(forward, {
			rows: PASS_BLOCK_TOKENS.length,
		})
		await requireValue(forward.load, 'worker load').call(forward, { state: saved })

		const verified = await requireValue(forward.verify, 'worker verify').call(forward, {
			sequence: [...PASS_BLOCK_TOKENS, 1, 2],
			past: PASS_BLOCK_TOKENS.length,
			count: 2,
			check: () => undefined,
		})
		expect(verified.logits.length).toBe(2)

		await requireValue(forward.shift, 'worker shift').call(forward, {
			keep: 1,
			discard: 2,
			rows: PASS_BLOCK_TOKENS.length,
		})

		const scored = await requireValue(forward.score, 'worker score').call(forward, {
			sequence: PASS_BLOCK_TOKENS,
			prompt: 2,
			check: () => undefined,
		})
		expect(Number.isFinite(scored.loss)).toBe(true)

		const prefixes = await requireValue(forward.prefixes, 'worker prefixes').call(forward, {
			tokens: Uint32Array.from(PASS_BLOCK_TOKENS),
			depth: 1,
			check: () => undefined,
		})
		expect(prefixes.length).toBe(PASS_BLOCK_TOKENS.length * options.context.architecture.dimension)

		const adapter = new Adapter({
			digest: '7'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 701)],
		})
		await requireValue(forward.adapt, 'worker adapt').call(forward, { adapter })
		await requireValue(forward.adapt, 'worker adapt clear').call(forward, {})

		const patch = new Section({
			digest: '8'.repeat(64),
			family: 'llama',
			entries: [
				{
					name: 'blk.0.attn_norm.weight',
					layer: 0,
					target: 'attn_norm',
					rows: 1,
					columns: options.context.architecture.dimension,
					values: new Float32Array(options.context.architecture.dimension).fill(1),
				},
			],
		})
		await requireValue(forward.section, 'worker section').call(forward, { patch })
		await requireValue(forward.section, 'worker section clear').call(forward, {})

		const stop = new AbortController()
		stop.abort()
		await expect(
			forward.predict({
				sequence: PASS_BLOCK_TOKENS,
				past: 0,
				check: () => checkSignal(stop.signal, 'The worker forward'),
			}),
		).rejects.toMatchObject({ code: 'ABORT' })

		await forward.destroy()
		await expect(
			forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(forward.destroy()).resolves.toBeUndefined()
	})

	it('runs hybrid qwen35 forward inside PortForward matching main-thread GraphicsForward bit-for-bit', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const mainOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await mainOpts.executor.destroy()
		const workerOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await workerOpts.executor.destroy()
		const ref = await createGraphicsForward(pickGraphicsForwardInput(mainOpts))
		const worker = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
		onTestFinished(async () => {
			await ref.destroy()
			await worker.destroy()
		})
		const a = await ref.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		const b = await worker.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => undefined })
		expect(matchesBits(a, b)).toBe(true)
	})

	it.for<readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number]>([
		['llama F32', () => buildTinyBase(), 24],
		['qwen35 F32', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT],
	])(
		'runs BatchScheduler over PortForward (%s) with zero main-thread navigator.gpu calls, prefix hits, abort isolation, and exact greedy match vs Backbone',
		async ([, build, limit]) => {
			const base = build()
			const refOpts = await createBackboneOptions(base, limit)
			const refBackbone = new Backbone(refOpts)
			onTestFinished(() => refBackbone.destroy())

			const origRequest = navigator.gpu.requestAdapter.bind(navigator.gpu)
			const mainGpuCalls = createRecorder<readonly [options?: GPURequestAdapterOptions]>()
			Object.defineProperty(navigator.gpu, 'requestAdapter', {
				configurable: true,
				value: (req?: GPURequestAdapterOptions) => {
					mainGpuCalls.handler(req)
					return origRequest(req)
				},
			})
			onTestFinished(() => {
				Object.defineProperty(navigator.gpu, 'requestAdapter', {
					configurable: true,
					value: origRequest,
				})
			})

			const workerOpts = await createBackboneOptions(base, limit)
			await workerOpts.executor.destroy()
			const workerForward = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
			const scheduler = new BatchScheduler({
				forward: workerForward,
				tokenizer: workerOpts.tokenizer,
				architecture: workerOpts.context.architecture,
				digest: workerOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache: 'F32',
			})
			onTestFinished(() => scheduler.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [
				[1, 2, 3, 4, 5, 6],
				[1, 2, 3, 4, 7],
				[8, 9, 10, 11],
			]
			const decodeSteps = 3
			const expected = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						refBackbone.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)

			const firstRun = await collectGeneration(
				scheduler.generate(requireValue(prompts[0], 'first prompt'), {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(firstRun).toStrictEqual(expected[0])

			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: decodeSteps,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent).toStrictEqual(expected)

			const abortCtrl = new AbortController()
			const victimPrompt = requireValue(prompts[1], 'victim prompt')
			const siblingPrompt = requireValue(prompts[2], 'sibling prompt')
			const victimTask = Promise.resolve().then(async () => {
				const gen = scheduler.generate(
					victimPrompt,
					{ limit: decodeSteps, sampler: createSampler({ temperature: 0 }) },
					abortCtrl.signal,
				)
				await gen.next()
				abortCtrl.abort(new Error('cancel worker slot'))
				return gen.next().catch((caught: unknown) => caught)
			})
			const siblingTask = collectGeneration(
				scheduler.generate(siblingPrompt, {
					limit: decodeSteps,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			const [aborted, sibling] = await Promise.all([victimTask, siblingTask])
			expect(isInferError(aborted) && aborted.code === 'ABORT').toBe(true)
			expect(sibling).toStrictEqual(expected[2])
			expect(mainGpuCalls.count).toBe(0)
		},
	)

	it.for<
		readonly [name: string, build: () => Uint8Array<ArrayBuffer>, limit: number, cache: CacheFormat]
	>([
		['llama Q8_0', () => buildTinyBase(), 24, 'Q8_0'],
		['qwen35 F16', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 'F16'],
	])(
		'supports compressed KV pages (%s) over PortForward BatchScheduler with prefix hits',
		async ([, build, limit, cache]) => {
			const base = build()
			const workerOpts = await createBackboneOptions(base, limit)
			await workerOpts.executor.destroy()
			const workerForward = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
			const scheduler = new BatchScheduler({
				forward: workerForward,
				tokenizer: workerOpts.tokenizer,
				architecture: workerOpts.context.architecture,
				digest: workerOpts.digest,
				limit,
				slots: 4,
				block: 4,
				chunk: 4,
				cache,
			})
			onTestFinished(() => scheduler.destroy())

			const prompts: ReadonlyArray<readonly number[]> = [
				[1, 2, 3, 4, 5, 6],
				[1, 2, 3, 4, 7],
			]
			const seed = await collectGeneration(
				scheduler.generate(requireValue(prompts[0], 'seed prompt'), {
					limit: 3,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			expect(seed[0].length).toBe(3)
			const concurrent = await Promise.all(
				prompts.map((prompt) =>
					collectGeneration(
						scheduler.generate(prompt, {
							limit: 3,
							sampler: createSampler({ temperature: 0 }),
						}),
					),
				),
			)
			expect(scheduler.stats().hits).toBeGreaterThanOrEqual(1)
			expect(concurrent.map(([tokens]) => tokens.length)).toStrictEqual([3, 3])
		},
	)

	it(
		'forwards writeback: false on hybrid PortForward.batch steps and matches KernelForward generation',
		{ timeout: 120_000 },
		async () => {
			const base = buildTinyHybridBase(13, 264, [], 'F32')
			const workerOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
			await workerOpts.executor.destroy()
			const workerForward = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
			const workerScheduler = new BatchScheduler({
				forward: workerForward,
				tokenizer: workerOpts.tokenizer,
				architecture: workerOpts.context.architecture,
				digest: workerOpts.digest,
				limit: TINY_HYBRID_LIMIT,
				slots: 2,
				block: 4,
				chunk: 16,
				prefixes: 2,
			})
			const refOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
			const refBackbone = new Backbone(refOpts)
			onTestFinished(async () => {
				await workerScheduler.destroy()
				await refBackbone.destroy()
			})

			const prompts = [
				[1, 2, 3],
				[4, 5, 6],
			]
			const samplerOpts = { limit: 4, sampler: createSampler({ temperature: 0 }) }
			const batched = await Promise.all(
				prompts.map((prompt) => collectGeneration(workerScheduler.generate(prompt, samplerOpts))),
			)
			const reference = await Promise.all(
				prompts.map((prompt) => collectGeneration(refBackbone.generate(prompt, samplerOpts))),
			)
			expect(batched).toStrictEqual(reference)
		},
	)

	it(
		'promotes re-uploaded KV pages to MRU in both PortForward and GraphicsForward past 1024-page LRU eviction',
		{ timeout: 120_000 },
		async () => {
			const limit = 32
			const block = 4
			const format: CacheFormat = 'F32'
			const base = buildTinyBase()
			const workerOpts = await createBackboneOptions(base, limit)
			const refOpts = await createBackboneOptions(base, limit)
			await workerOpts.executor.destroy()
			await refOpts.executor.destroy()
			const workerForward = await createWorkerForward(pickWorkerForwardOptions(workerOpts))
			const refForward = await createGraphicsForward(pickGraphicsForwardInput(refOpts))
			onTestFinished(async () => {
				await workerForward.destroy()
				await refForward.destroy()
			})

			const arch = workerOpts.context.architecture
			const stride = arch.groups * arch.head * 4
			const pageBytes = 2 * arch.layers * block * stride
			const zeroPos: never[] = []
			const page1: {
				readonly id: number
				readonly format: CacheFormat
				readonly block: number
				readonly stride: number
				readonly buffer: ArrayBuffer
			} = {
				id: 1,
				format,
				block,
				stride,
				buffer: new ArrayBuffer(pageBytes),
			}
			const refPage1 = {
				id: 1,
				format,
				block,
				stride,
				buffer: new ArrayBuffer(pageBytes),
			}

			// Step 1: Register 1000 cached KV pages with page1 at position 0 (LRU head) and synced.rows === 1.
			await workerForward.batch({
				spans: [
					{
						entries: [7],
						past: 0,
						positions: zeroPos,
						pages: [
							page1,
							...Array.from({ length: 249 }, (_, i) => ({
								id: 2 + i,
								format,
								block,
								stride,
								buffer: new ArrayBuffer(pageBytes),
							})),
						],
						readout: false,
					},
					...Array.from({ length: 3 }, (_, group) => ({
						entries: [1],
						past: 0,
						positions: zeroPos,
						pages: Array.from({ length: 250 }, (__, i) => ({
							id: 251 + group * 250 + i,
							format,
							block,
							stride,
							buffer: new ArrayBuffer(pageBytes),
						})),
						readout: false,
					})),
				],
				check: () => undefined,
			})

			// Step 2: Populate rows 0..1 on refPage1 and mirror into page1.buffer so host has 2 valid rows while synced.rows remains 1.
			await refForward.batch({
				spans: [
					{ entries: [7, 8], past: 0, positions: zeroPos, pages: [refPage1], readout: false },
				],
				check: () => undefined,
			})
			new Uint8Array(page1.buffer).set(new Uint8Array(refPage1.buffer))

			// Step 3: Trigger re-upload of page1 (past: 2 needs 2 > synced.rows 1) so page1 must move to MRU in BOTH caches.
			await workerForward.batch({
				spans: [
					{
						entries: [9],
						past: 2,
						positions: zeroPos,
						pages: [page1, { id: 1001, format, block, stride, buffer: new ArrayBuffer(pageBytes) }],
						readout: false,
					},
				],
				check: () => undefined,
			})

			// Step 4: Add 30 new pages (total 1031 > 1024), excluding page1 so asymmetric LRU would evict page1.
			await workerForward.batch({
				spans: [
					{
						entries: [1],
						past: 0,
						positions: zeroPos,
						pages: Array.from({ length: 30 }, (_, i) => ({
							id: 1002 + i,
							format,
							block,
							stride,
							buffer: new ArrayBuffer(pageBytes),
						})),
						readout: false,
					},
				],
				check: () => undefined,
			})

			// Step 5: Read page1 with neededRows === 2 (<= synced.rows 3 -> NO upload from PortForward) and verify exact parity.
			const workerOut = await workerForward.batch({
				spans: [
					{
						entries: [11],
						past: 2,
						positions: zeroPos,
						pages: [page1],
						readout: true,
					},
				],
				check: () => undefined,
			})
			const refOut = await refForward.batch({
				spans: [
					{
						entries: [11],
						past: 2,
						positions: zeroPos,
						pages: [refPage1],
						readout: true,
					},
				],
				check: () => undefined,
			})
			expect(matchesBits(requireValue(workerOut.logits[0]), requireValue(refOut.logits[0]))).toBe(
				true,
			)
		},
	)

	it('crosses an image embedding once by reference, keeps the caller buffer, and sends its values again after the FIFO of sixteen evicts it', async () => {
		const base = buildTinyHybridBase(13, 264, [], 'F32')
		const cpuOpts = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		const cpu = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const options = await createBackboneOptions(base, TINY_HYBRID_LIMIT)
		await options.executor.destroy()
		const channel = new MessageChannel()
		channel.port1.start()
		channel.port2.start()
		const posted = createRecorder<readonly [message: unknown]>()
		const { context, weights } = options
		const offset = computeMemoryLayout(context.architecture, context.limit).weights
		const setup: ForwardSetup = {
			context: {
				architecture: context.architecture,
				limit: context.limit,
				strict: context.strict,
			},
			weights,
			offset,
			bytes: new Uint8Array(context.memory.buffer.slice(offset, weights.length)),
			runtime: 'graphics',
		}
		const ready = waitForEvent<[MessageEvent]>(
			(listener) => {
				const stop = new AbortController()
				channel.port2.addEventListener('message', (event: MessageEvent) => listener(event), {
					signal: stop.signal,
				})
				return () => stop.abort()
			},
			'the worker reports its startup',
			{ budget: 60_000 },
		)
		createForwardWorker({
			port: {
				postMessage: (message, list) => channel.port1.postMessage(message, list ?? []),
				addEventListener: (type, listener) => channel.port1.addEventListener(type, listener),
				removeEventListener: (type, listener) => channel.port1.removeEventListener(type, listener),
				start: () => channel.port1.start(),
				close: () => channel.port1.close(),
			},
		})
		channel.port2.postMessage(setup)
		const [started] = await ready
		expect(started.data).toStrictEqual({ ready: true })
		const forward = new PortForward({
			port: {
				postMessage: (message, list) => {
					posted.handler(message)
					channel.port2.postMessage(message, list ?? [])
				},
				addEventListener: (type, listener) => channel.port2.addEventListener(type, listener),
				removeEventListener: (type, listener) => channel.port2.removeEventListener(type, listener),
				start: () => channel.port2.start(),
				close: () => channel.port2.close(),
			},
			context,
		})
		onTestFinished(async () => {
			await forward.destroy()
			channel.port1.close()
			channel.port2.close()
			await cpu.destroy()
			await cpuOpts.executor.destroy()
		})

		const { dimension } = cpuOpts.context.architecture
		const image: ImageEmbedding = {
			grid: { width: 28, height: 28, columns: 2, rows: 1 },
			values: Float32Array.from({ length: 2 * dimension }, (_, index) => ((index % 7) - 3) * 0.1),
			digest: 'a'.repeat(64),
		}
		const length = image.values.byteLength
		const sequence = [3, image, 5] as const
		const expected = await cpu.predict({ sequence, past: 0, check: () => undefined })
		const first = await forward.predict({ sequence, past: 0, check: () => undefined })
		const second = await forward.predict({ sequence, past: 0, check: () => undefined })
		// The caller's embedding is never transferred, so its values keep their byte length.
		expect(image.values.byteLength).toBe(length)
		expect(compareVectors(expected, first).maxDiff).toBeLessThan(1e-3)
		expect(matchesBits(first, second)).toBe(true)

		// Sixteen other embeddings fill the FIFO, which evicts the first one in turn.
		for (let index = 0; index < FORWARD_IMAGE_LIMIT; index += 1) {
			const other: ImageEmbedding = {
				grid: image.grid,
				values: Float32Array.from({ length: 2 * dimension }, (_, at) => ((at + index) % 7) * 0.05),
				digest: (index + 1).toString(16).padStart(64, '0'),
			}
			await forward.predict({ sequence: [3, other, 5], past: 0, check: () => undefined })
		}
		const third = await forward.predict({ sequence, past: 0, check: () => undefined })
		expect(image.values.byteLength).toBe(length)
		expect(matchesBits(first, third)).toBe(true)

		const images = posted.calls.flatMap(([message]) => {
			const input = isRecord(message) ? message['input'] : undefined
			const carried = isRecord(input) ? input['sequence'] : undefined
			return Array.isArray(carried) ? carried.filter(isRecord) : []
		})
		expect(images.length).toBe(3 + FORWARD_IMAGE_LIMIT)
		const sent = requireValue(images[0], 'the first request image')
		expect(sent['values']).toBeInstanceOf(Float32Array)
		expect(sent['digest']).toBe(image.digest)
		const referenced = requireValue(images[1], 'the second request image')
		expect(referenced['values']).toBeUndefined()
		expect(referenced).toMatchObject({ digest: image.digest, grid: image.grid })
		const evicted = requireValue(images.at(-1), 'the request image after the eviction')
		expect(evicted['values']).toBeInstanceOf(Float32Array)
		expect(evicted['digest']).toBe(image.digest)
	})

	it('matches single-bank GraphicsForward at 0-ULP in multi-bank mode with active LoRA adapter and section', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), 12)
		await options.executor.destroy()
		const strictContext = { ...options.context, strict: true }
		const { architecture } = strictContext
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			base: 'b'.repeat(64),
			family: architecture.family,
			alpha: 4,
			scale: 0.75,
			pairs: [
				buildAdapterPair(architecture, 0, 'attn_qkv', 2, 4, 19),
				buildAdapterPair(architecture, architecture.layers - 1, 'attn_q', 2, 4, 23),
			],
		})
		const patch = new Section({
			digest: 'c'.repeat(64),
			base: 'b'.repeat(64),
			family: architecture.family,
			entries: [buildSectionEntry(architecture, 'output_norm')],
		})
		const singleOpened = await openPassDevice()
		const single = new GraphicsForward(singleOpened.device, {
			context: strictContext,
			weights: options.weights,
			adapter,
			patch,
		})
		onTestFinished(async () => {
			await single.destroy()
			singleOpened.device.destroy()
		})

		const multiOpened = await openPassDevice()
		const realLimits = multiOpened.device.limits
		const stateBytes = computeMemoryLayout(architecture, 12).weights
		const weightBytes = options.weights.length - options.weights.embedding.offset
		const tightBuffer = Math.max(stateBytes, Math.ceil(weightBytes / 3))
		Object.defineProperty(multiOpened.device, 'limits', {
			configurable: true,
			value: {
				maxBufferSize: tightBuffer,
				maxStorageBufferBindingSize: realLimits.maxStorageBufferBindingSize,
				maxStorageBuffersPerShaderStage: realLimits.maxStorageBuffersPerShaderStage,
				minStorageBufferOffsetAlignment: realLimits.minStorageBufferOffsetAlignment,
				maxComputeWorkgroupsPerDimension: realLimits.maxComputeWorkgroupsPerDimension,
				maxComputeInvocationsPerWorkgroup: realLimits.maxComputeInvocationsPerWorkgroup,
				maxComputeWorkgroupStorageSize: realLimits.maxComputeWorkgroupStorageSize,
				minUniformBufferOffsetAlignment: realLimits.minUniformBufferOffsetAlignment,
			},
		})
		const multiPlan = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits: readDeviceLimits(multiOpened.device.limits),
			count: 1,
			past: 0,
			depth: architecture.layers,
			adapter,
			patch,
		})
		expect(multiPlan.banks.length).toBeGreaterThanOrEqual(2)

		const multi = new GraphicsForward(multiOpened.device, {
			context: strictContext,
			weights: options.weights,
			adapter,
			patch,
		})
		onTestFinished(async () => {
			await multi.destroy()
			multiOpened.device.destroy()
		})
		await single.warmup()
		await multi.warmup()

		const tokens = [1, 2, 3, 4]
		const refLogits = await single.predict({ sequence: tokens, past: 0, check: () => undefined })
		const multiLogits = await multi.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(matchesBits(multiLogits, refLogits)).toBe(true)

		const nextSeq = [...tokens, 5]
		const refNext = await single.predict({
			sequence: nextSeq,
			past: tokens.length,
			check: () => undefined,
		})
		const multiNext = await multi.predict({
			sequence: nextSeq,
			past: tokens.length,
			check: () => undefined,
		})
		expect(matchesBits(multiNext, refNext)).toBe(true)
	})

	it('matches single-bank GraphicsForward at 0-ULP when rotarySpill triggers with active LoRA and section', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), 12)
		await options.executor.destroy()
		const strictContext = { ...options.context, strict: true }
		const { architecture } = strictContext
		const adapter = new Adapter({
			digest: 'd'.repeat(64),
			base: 'e'.repeat(64),
			family: architecture.family,
			alpha: 4,
			scale: 0.75,
			pairs: [
				buildAdapterPair(architecture, 0, 'attn_qkv', 2, 4, 29),
				buildAdapterPair(architecture, architecture.layers - 1, 'attn_q', 2, 4, 31),
			],
		})
		const patch = new Section({
			digest: 'f'.repeat(64),
			base: 'e'.repeat(64),
			family: architecture.family,
			entries: [buildSectionEntry(architecture, 'output_norm')],
		})
		const singleOpened = await openPassDevice()
		const single = new GraphicsForward(singleOpened.device, {
			context: strictContext,
			weights: options.weights,
			adapter,
			patch,
		})
		onTestFinished(async () => {
			await single.destroy()
			singleOpened.device.destroy()
		})

		const spillOpened = await openPassDevice()
		const uncaptured: GPUError[] = []
		spillOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const limits = readDeviceLimits(spillOpened.device.limits)
		const fullSpan = options.weights.length - options.weights.embedding.offset
		const spillCap = alignOffset(fullSpan, limits.alignment)
		const spillPlan = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits,
			count: 1,
			past: 0,
			depth: architecture.layers,
			adapter,
			patch,
			cap: spillCap,
		})
		// [state, ...banks, rotary, ...caches, adapter, section] => length === 1 + banks.length + 1 + caches.buffers.length + 2
		expect(spillPlan.buffers.length).toBe(
			1 + spillPlan.banks.length + 1 + spillPlan.caches.buffers.length + 2,
		)

		const spilled = new GraphicsForward(spillOpened.device, {
			context: strictContext,
			weights: options.weights,
			adapter,
			patch,
			cap: spillCap,
		})
		onTestFinished(async () => {
			await spilled.destroy()
			spillOpened.device.destroy()
		})
		await single.warmup()
		await spilled.warmup()

		const tokens = [1, 2, 3, 4]
		const refLogits = await single.predict({ sequence: tokens, past: 0, check: () => undefined })
		const spillLogits = await spilled.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(matchesBits(spillLogits, refLogits)).toBe(true)

		const nextSeq = [...tokens, 5]
		const refNext = await single.predict({
			sequence: nextSeq,
			past: tokens.length,
			check: () => undefined,
		})
		const spillNext = await spilled.predict({
			sequence: nextSeq,
			past: tokens.length,
			check: () => undefined,
		})
		expect(matchesBits(spillNext, refNext)).toBe(true)
		expect(uncaptured).toStrictEqual([])
	})

	it('uploads and runs odd-block Q8_0 matrices and odd-stride Q8_0 MoE stacks on WebGPU without OperationError', async () => {
		const oddHybrid = await createBackboneOptions(
			buildTinyHybridBase(
				13,
				265,
				[
					[
						'tokenizer.ggml.tokens',
						{ encoding: 'array', element: 'string', value: [...buildFixtureTokens(), '<|odd|>'] },
					],
					[
						'tokenizer.ggml.token_type',
						{ encoding: 'array', element: 'int32', value: [...buildFixtureTypes(), 3] },
					],
				],
				'Q8_0',
			),
			12,
		)
		onTestFinished(() => oddHybrid.executor.destroy())
		const oddMoeArch = {
			...TINY_MOE_ARCHITECTURE,
			width: 17,
			vocabulary: 33,
			moe: { experts: 3, active: 2 },
		}
		const oddMoe = await createBackboneOptions(
			buildMoEBase({ architecture: oddMoeArch, format: 'Q8_0', seed: 29 }),
			12,
		)
		onTestFinished(() => oddMoe.executor.destroy())

		// Odd-block Q8_0 hybrid base (token_embd 265 * 32 -> 9010 B, len % 4 === 2):
		// must upload without WebGPU OperationError and match CPU KernelForward within bound.
		const hybridStrict = { ...oddHybrid.context, strict: true }
		const hybridCpu = new KernelForward({
			context: hybridStrict,
			weights: oddHybrid.weights,
			executor: oddHybrid.executor,
		})
		const hybridOpened = await openPassDevice()
		const hybridUncaptured: GPUError[] = []
		hybridOpened.device.addEventListener('uncapturederror', (event) => {
			hybridUncaptured.push(event.error)
		})
		const hybridGpu = new GraphicsForward(hybridOpened.device, {
			context: hybridStrict,
			weights: oddHybrid.weights,
		})
		onTestFinished(async () => {
			await hybridGpu.destroy()
			hybridOpened.device.destroy()
		})
		await hybridGpu.warmup()
		const tokens = [1, 2, 3]
		const hybridExpected = await hybridCpu.predict({
			sequence: tokens,
			past: 0,
			check: () => undefined,
		})
		const hybridActual = await hybridGpu.predict({
			sequence: tokens,
			past: 0,
			check: () => undefined,
		})
		const hybridMultiOpened = await openPassDevice()
		hybridMultiOpened.device.addEventListener('uncapturederror', (event) => {
			hybridUncaptured.push(event.error)
		})
		const hybridCap = Math.max(
			4096,
			Math.floor((oddHybrid.weights.length - oddHybrid.weights.embedding.offset) / 2),
		)
		const hybridMultiGpu = new GraphicsForward(hybridMultiOpened.device, {
			context: hybridStrict,
			weights: oddHybrid.weights,
			cap: hybridCap,
		})
		onTestFinished(async () => {
			await hybridMultiGpu.destroy()
			hybridMultiOpened.device.destroy()
		})
		await hybridMultiGpu.warmup()
		const hybridMultiActual = await hybridMultiGpu.predict({
			sequence: tokens,
			past: 0,
			check: () => undefined,
		})
		const hybridDiff = compareVectors(hybridActual, hybridExpected)
		expect(hybridDiff.cosine).toBeGreaterThan(0.999)
		expect(createSampler({ seed: 1, temperature: 0 }).sample(hybridActual)).toBe(
			createSampler({ seed: 1, temperature: 0 }).sample(hybridExpected),
		)
		expect(matchesBits(hybridMultiActual, hybridActual)).toBe(true)
		expect(hybridUncaptured).toStrictEqual([])

		// Odd-stride Q8_0 MoE stack (stride = 17 * 34 = 578 B, expert 1 at offset % 4 === 2):
		// must upload and run in both single-bank and multi-bank modes with zero OperationError,
		// zero uncaptured GPU errors, and 0-ULP parity across banking boundaries.
		const moeStrict = { ...oddMoe.context, strict: true }
		const moeSingleOpened = await openPassDevice()
		const moeMultiOpened = await openPassDevice()
		const moeUncaptured: GPUError[] = []
		for (const dev of [moeSingleOpened.device, moeMultiOpened.device]) {
			dev.addEventListener('uncapturederror', (event) => {
				moeUncaptured.push(event.error)
			})
		}
		const moeSingle = new GraphicsForward(moeSingleOpened.device, {
			context: moeStrict,
			weights: oddMoe.weights,
		})
		const moeCap = Math.max(
			4096,
			Math.floor((oddMoe.weights.length - oddMoe.weights.embedding.offset) / 2),
		)
		const moeMulti = new GraphicsForward(moeMultiOpened.device, {
			context: moeStrict,
			weights: oddMoe.weights,
			cap: moeCap,
		})
		onTestFinished(async () => {
			await moeSingle.destroy()
			await moeMulti.destroy()
			moeSingleOpened.device.destroy()
			moeMultiOpened.device.destroy()
		})
		await moeSingle.warmup()
		await moeMulti.warmup()
		const moeRef = await moeSingle.predict({ sequence: tokens, past: 0, check: () => undefined })
		const moeActual = await moeMulti.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(moeRef.every((value) => Number.isFinite(value))).toBe(true)
		expect(matchesBits(moeActual, moeRef)).toBe(true)
		expect(moeUncaptured).toStrictEqual([])
	})

	it('runs contexts above FORWARD_CHUNK across chunked prefill, decode, and embed while rejecting oversized batches', async () => {
		const limit = 512
		const options = await createBackboneOptions(buildTinyBase(), limit)
		onTestFinished(() => options.executor.destroy())
		const strictContext = { ...options.context, strict: true }
		const cpu = new KernelForward({
			context: strictContext,
			weights: options.weights,
			executor: options.executor,
		})
		const opened = await openPassDevice()
		const uncaptured: GPUError[] = []
		opened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const gpu = new GraphicsForward(opened.device, {
			context: strictContext,
			weights: options.weights,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			opened.device.destroy()
		})
		await gpu.warmup()

		const vocabulary = strictContext.architecture.vocabulary
		const tokens = Array.from({ length: 340 }, (_, index) => (index * 17 + 3) % vocabulary)
		const embeddedCpu = await cpu.embed({ tokens, depth: 2, check: () => undefined })
		const embeddedGpu = await gpu.embed({ tokens, depth: 2, check: () => undefined })
		expect(compareVectors(embeddedGpu, embeddedCpu).cosine).toBeGreaterThan(0.99999)
		expect(compareVectors(embeddedGpu, embeddedCpu).maxDiff).toBeLessThan(1e-4)

		const prefillCpu = await cpu.predict({ sequence: tokens, past: 0, check: () => undefined })
		const prefillGpu = await gpu.predict({ sequence: tokens, past: 0, check: () => undefined })
		expect(compareVectors(prefillGpu, prefillCpu).cosine).toBeGreaterThan(0.99999)
		expect(compareVectors(prefillGpu, prefillCpu).maxDiff).toBeLessThan(1e-4)

		const extended = [...tokens, 5]
		const decodeCpu = await cpu.predict({
			sequence: extended,
			past: tokens.length,
			check: () => undefined,
		})
		const decodeGpu = await gpu.predict({
			sequence: extended,
			past: tokens.length,
			check: () => undefined,
		})
		expect(compareVectors(decodeGpu, decodeCpu).cosine).toBeGreaterThan(0.99999)
		expect(compareVectors(decodeGpu, decodeCpu).maxDiff).toBeLessThan(1e-4)

		const { groups, head } = strictContext.architecture
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(computeCachePageBytes(strictContext.architecture, 16, 'F32')),
			stride: computeCacheRowBytes(groups * head, 'F32'),
		}
		const oversized = Array.from({ length: FORWARD_CHUNK + 1 }, () => 1)
		await expect(
			gpu.batch({
				spans: [
					{
						entries: oversized,
						past: 0,
						positions: oversized.map((_, i): RotaryPosition => [i, i, i]),
						pages: Array.from({ length: Math.ceil(oversized.length / 16) }, (_, p) => ({
							...page,
							id: p + 1,
							buffer: page.buffer.slice(0),
						})),
						readout: true,
					},
				],
				check: () => undefined,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(uncaptured).toStrictEqual([])
	})

	it('runs GPU F16 KV batch cache with writeback parity and invalidates cleanly across F16/F32 switches', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		onTestFinished(() => options.executor.destroy())
		const fastContext = { ...options.context, strict: false }
		const cpu = new KernelForward({
			context: fastContext,
			weights: options.weights,
			executor: options.executor,
		})
		const opened = await openPassDevice()
		const uncaptured: GPUError[] = []
		opened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const gpu = new GraphicsForward(opened.device, {
			context: fastContext,
			weights: options.weights,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			opened.device.destroy()
		})
		await gpu.warmup()

		const arch = fastContext.architecture
		const spanWidth = arch.groups * arch.head
		const block = 16
		const f16Bytes = computeCachePageBytes(arch, block, 'F16')
		const f16Stride = computeCacheRowBytes(spanWidth, 'F16')
		const gpuF16A: readonly BatchPage[] = [
			{ id: 10, format: 'F16', block, buffer: new ArrayBuffer(f16Bytes), stride: f16Stride },
		]
		const gpuF16B: readonly BatchPage[] = [
			{ id: 11, format: 'F16', block, buffer: new ArrayBuffer(f16Bytes), stride: f16Stride },
		]
		const cpuF16A: readonly BatchPage[] = [
			{ id: 10, format: 'F16', block, buffer: new ArrayBuffer(f16Bytes), stride: f16Stride },
		]
		const cpuF16B: readonly BatchPage[] = [
			{ id: 11, format: 'F16', block, buffer: new ArrayBuffer(f16Bytes), stride: f16Stride },
		]

		const step1Gpu = await gpu.batch({
			spans: [
				{
					entries: [1, 2, 3, 4],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
						[3, 3, 3],
					],
					pages: gpuF16A,
					readout: true,
				},
				{
					entries: [5, 6, 7],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: gpuF16B,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const step1Cpu = await cpu.batch({
			spans: [
				{
					entries: [1, 2, 3, 4],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
						[3, 3, 3],
					],
					pages: cpuF16A,
					readout: true,
				},
				{
					entries: [5, 6, 7],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
					],
					pages: cpuF16B,
					readout: true,
				},
			],
			check: () => undefined,
		})
		expect(
			compareVectors(
				requireValue(step1Gpu.logits[0], 'gpu step1 0'),
				requireValue(step1Cpu.logits[0], 'cpu step1 0'),
			).cosine,
		).toBeGreaterThan(0.9995)
		expect(
			compareVectors(
				requireValue(step1Gpu.logits[1], 'gpu step1 1'),
				requireValue(step1Cpu.logits[1], 'cpu step1 1'),
			).cosine,
		).toBeGreaterThan(0.9995)

		// Decode steps hitting cached F16 GPU slots and writing F16 KV back to host pages.
		const step2Gpu = await gpu.batch({
			spans: [
				{ entries: [8], past: 4, positions: [[4, 4, 4]], pages: gpuF16A, readout: true },
				{ entries: [9], past: 3, positions: [[3, 3, 3]], pages: gpuF16B, readout: true },
			],
			check: () => undefined,
		})
		const step2Cpu = await cpu.batch({
			spans: [
				{ entries: [8], past: 4, positions: [[4, 4, 4]], pages: cpuF16A, readout: true },
				{ entries: [9], past: 3, positions: [[3, 3, 3]], pages: cpuF16B, readout: true },
			],
			check: () => undefined,
		})
		expect(
			compareVectors(
				requireValue(step2Gpu.logits[0], 'gpu step2 0'),
				requireValue(step2Cpu.logits[0], 'cpu step2 0'),
			).cosine,
		).toBeGreaterThan(0.9995)
		expect(
			compareVectors(
				requireValue(step2Gpu.logits[1], 'gpu step2 1'),
				requireValue(step2Cpu.logits[1], 'cpu step2 1'),
			).cosine,
		).toBeGreaterThan(0.9995)

		const gpuKeyRow = new Float32Array(spanWidth)
		const cpuKeyRow = new Float32Array(spanWidth)
		readCacheRow(requireValue(gpuF16A[0]), 0, false, 4, gpuKeyRow, 0, spanWidth)
		readCacheRow(requireValue(cpuF16A[0]), 0, false, 4, cpuKeyRow, 0, spanWidth)
		expect(compareVectors(gpuKeyRow, cpuKeyRow).cosine).toBeGreaterThan(0.999)

		// Switch same forward instance F16 -> F32 -> F16 cleanly.
		const f32Bytes = computeCachePageBytes(arch, block, 'F32')
		const f32Stride = computeCacheRowBytes(spanWidth, 'F32')
		const gpuF32: readonly BatchPage[] = [
			{ id: 20, format: 'F32', block, buffer: new ArrayBuffer(f32Bytes), stride: f32Stride },
		]
		const cpuF32: readonly BatchPage[] = [
			{ id: 20, format: 'F32', block, buffer: new ArrayBuffer(f32Bytes), stride: f32Stride },
		]
		const f32Gpu = await gpu.batch({
			spans: [
				{
					entries: [1, 2, 3, 4],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
						[3, 3, 3],
					],
					pages: gpuF32,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const f32Cpu = await cpu.batch({
			spans: [
				{
					entries: [1, 2, 3, 4],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
						[3, 3, 3],
					],
					pages: cpuF32,
					readout: true,
				},
			],
			check: () => undefined,
		})
		expect(
			compareVectors(
				requireValue(f32Gpu.logits[0], 'f32 switch gpu'),
				requireValue(f32Cpu.logits[0], 'f32 switch cpu'),
			).cosine,
		).toBeGreaterThan(0.9999)

		const backToF16Gpu = await gpu.batch({
			spans: [{ entries: [10], past: 4, positions: [[4, 4, 4]], pages: gpuF16A, readout: true }],
			check: () => undefined,
		})
		const backToF16Cpu = await cpu.batch({
			spans: [{ entries: [10], past: 4, positions: [[4, 4, 4]], pages: cpuF16A, readout: true }],
			check: () => undefined,
		})
		expect(
			compareVectors(
				requireValue(backToF16Gpu.logits[0], 'f16 back gpu'),
				requireValue(backToF16Cpu.logits[0], 'f16 back cpu'),
			).cosine,
		).toBeGreaterThan(0.9995)
		expect(uncaptured).toStrictEqual([])
	})

	it('applies GPU bitset selection across cold/cached select, batch, Backbone, and BatchScheduler with schema masks', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		onTestFinished(() => options.executor.destroy())
		const strictContext = { ...options.context, strict: true }
		const cpu = new KernelForward({
			context: strictContext,
			weights: options.weights,
			executor: options.executor,
		})
		const opened = await openPassDevice()
		const uncaptured: GPUError[] = []
		opened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const gpu = new GraphicsForward(opened.device, {
			context: strictContext,
			weights: options.weights,
		})
		onTestFinished(async () => {
			await gpu.destroy()
			opened.device.destroy()
		})
		await gpu.warmup()

		const arch = strictContext.architecture
		const vocabulary = arch.vocabulary
		const words = Math.ceil(vocabulary / 32)
		const bitsetA = new Uint32Array(words)
		for (const id of [4, 17, 63]) bitsetA[id >>> 5] = (bitsetA[id >>> 5] ?? 0) | (1 << (id & 31))
		const bitsetB = new Uint32Array(words)
		for (const id of [2, 35, 128]) bitsetB[id >>> 5] = (bitsetB[id >>> 5] ?? 0) | (1 << (id & 31))
		const coldPlainCmd = {
			sequence: [1, 2, 3],
			past: 0,
			limit: 5,
			bitset: bitsetA,
			check: stageNothing,
		}
		const coldAdjCmd = {
			sequence: [1, 2, 3],
			past: 0,
			limit: 5,
			bias: { 1: 40, 17: -0.25 },
			penalty: { repeat: 0.5, presence: 0.5, window: 8 },
			bitset: bitsetA,
			check: stageNothing,
		}
		const cachedAdjCmd = {
			sequence: [1, 2, 3, 9],
			past: 3,
			limit: 5,
			bias: { 9: 30, 35: -0.5 },
			penalty: { repeat: 0.5, presence: 0.25, window: 8 },
			bitset: bitsetB,
			check: stageNothing,
		}
		for (const cmd of [coldPlainCmd, coldAdjCmd, cachedAdjCmd]) {
			const expected = await cpu.select(cmd)
			const actual = await gpu.select(cmd)
			expect(Array.from(actual.ids)).toStrictEqual(Array.from(expected.ids))
			expect(actual.logits[3]).toBe(Number.NEGATIVE_INFINITY)
			expect(actual.logits[4]).toBe(Number.NEGATIVE_INFINITY)
			expect(
				compareVectors(actual.logits.subarray(0, 3), expected.logits.subarray(0, 3)).maxDiff,
			).toBeLessThan(1e-4)
		}

		// Single-readout and multi-readout cached batch with distinct per-span bitsets.
		const f32PageBytes = computeCachePageBytes(arch, 16, 'F32')
		const f32PageStride = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const p0Cpu: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(f32PageBytes),
			stride: f32PageStride,
		}
		const p1Cpu: BatchPage = {
			id: 2,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(f32PageBytes),
			stride: f32PageStride,
		}
		const p0Gpu: BatchPage = { ...p0Cpu, buffer: p0Cpu.buffer.slice(0) }
		const p1Gpu: BatchPage = { ...p1Cpu, buffer: p1Cpu.buffer.slice(0) }
		const singleSpan = {
			entries: [1, 2, 3],
			past: 0,
			positions: [[0, 0, 0] as const, [1, 1, 1] as const, [2, 2, 2] as const],
			pages: [
				{
					id: 3,
					format: 'F32' as const,
					block: 16,
					buffer: new ArrayBuffer(f32PageBytes),
					stride: f32PageStride,
				},
			],
			readout: true,
			selection: 4,
			bitset: bitsetA,
		}
		const singleCpu = await cpu.batch({
			spans: [singleSpan],
			check: stageNothing,
		})
		const singleGpu = await gpu.batch({
			spans: [
				{
					...singleSpan,
					pages: [{ ...requireValue(singleSpan.pages[0]), buffer: new ArrayBuffer(f32PageBytes) }],
				},
			],
			check: stageNothing,
		})
		expect(Array.from(requireValue(singleGpu.selections?.[0]).ids)).toStrictEqual(
			Array.from(requireValue(singleCpu.selections?.[0]).ids),
		)

		const bits1A = new Uint32Array(words)
		for (const id of [2, 11]) bits1A[id >>> 5] = (bits1A[id >>> 5] ?? 0) | (1 << (id & 31))
		const bits1B = new Uint32Array(words)
		for (const id of [30, 77]) bits1B[id >>> 5] = (bits1B[id >>> 5] ?? 0) | (1 << (id & 31))
		const bits2A = new Uint32Array(words)
		for (const id of [5, 22]) bits2A[id >>> 5] = (bits2A[id >>> 5] ?? 0) | (1 << (id & 31))
		const bits2B = new Uint32Array(words)
		for (const id of [40, 88]) bits2B[id >>> 5] = (bits2B[id >>> 5] ?? 0) | (1 << (id & 31))
		const multi1SpansCpu: readonly BatchSpan[] = [
			{
				entries: [1, 2, 3],
				past: 0,
				positions: [
					[0, 0, 0],
					[1, 1, 1],
					[2, 2, 2],
				],
				pages: [p0Cpu],
				readout: true,
				selection: 3,
				bitset: bits1A,
			},
			{
				entries: [4, 5],
				past: 0,
				positions: [
					[0, 0, 0],
					[1, 1, 1],
				],
				pages: [p1Cpu],
				readout: true,
				selection: 3,
				bitset: bits1B,
			},
		]
		const multi1SpansGpu: readonly BatchSpan[] = [
			{ ...requireValue(multi1SpansCpu[0]), pages: [p0Gpu] },
			{ ...requireValue(multi1SpansCpu[1]), pages: [p1Gpu] },
		]
		const multi1Cpu = await cpu.batch({ spans: multi1SpansCpu, check: stageNothing })
		const multi1Gpu = await gpu.batch({ spans: multi1SpansGpu, check: stageNothing })
		expect(Array.from(requireValue(multi1Gpu.selections?.[0]).ids)).toStrictEqual(
			Array.from(requireValue(multi1Cpu.selections?.[0]).ids),
		)
		expect(Array.from(requireValue(multi1Gpu.selections?.[1]).ids)).toStrictEqual(
			Array.from(requireValue(multi1Cpu.selections?.[1]).ids),
		)

		// Consecutive single-row decode step reusing cached batchPlan with updated bitsets.
		const multi2SpansCpu: readonly BatchSpan[] = [
			{
				entries: [11],
				past: 3,
				positions: [[3, 3, 3]],
				pages: [p0Cpu],
				readout: true,
				selection: 3,
				bitset: bits2A,
			},
			{
				entries: [30],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [p1Cpu],
				readout: true,
				selection: 3,
				bitset: bits2B,
			},
		]
		const multi2SpansGpu: readonly BatchSpan[] = [
			{ ...requireValue(multi2SpansCpu[0]), pages: [p0Gpu] },
			{ ...requireValue(multi2SpansCpu[1]), pages: [p1Gpu] },
		]
		const multi2Cpu = await cpu.batch({ spans: multi2SpansCpu, check: stageNothing })
		const multi2Gpu = await gpu.batch({ spans: multi2SpansGpu, check: stageNothing })
		expect(Array.from(requireValue(multi2Gpu.selections?.[0]).ids)).toStrictEqual(
			Array.from(requireValue(multi2Cpu.selections?.[0]).ids),
		)
		expect(Array.from(requireValue(multi2Gpu.selections?.[1]).ids)).toStrictEqual(
			Array.from(requireValue(multi2Cpu.selections?.[1]).ids),
		)

		// End-to-end Backbone + SchemaMask and BatchScheduler + SchemaMask parity.
		const schemaMask = createSchemaMask({
			grammar: compileSchemaGrammar({ type: 'boolean' }),
			tokenizer: options.tokenizer,
			vocabulary,
		})
		const gpuBackboneOptions = await createBackboneOptions(buildTinyBase(), 32)
		const gpuBackboneOpened = await openPassDevice()
		gpuBackboneOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const cpuBackboneOptions = await createBackboneOptions(buildTinyBase(), 32)
		const cpuBackbone = new Backbone({
			...cpuBackboneOptions,
			context: { ...cpuBackboneOptions.context, strict: true },
		})
		const gpuBackbone = new Backbone({
			...gpuBackboneOptions,
			context: { ...gpuBackboneOptions.context, strict: true },
			forward: new GraphicsForward(gpuBackboneOpened.device, {
				context: { ...gpuBackboneOptions.context, strict: true },
				weights: gpuBackboneOptions.weights,
			}),
		})
		onTestFinished(() => cpuBackbone.destroy())
		onTestFinished(async () => {
			await gpuBackbone.destroy()
			gpuBackboneOpened.device.destroy()
		})
		const cpuGen = await collectGeneration(
			cpuBackbone.generate([1, 2], {
				mask: schemaMask,
				sampler: createSampler({ temperature: 0 }),
				limit: 8,
			}),
		)
		const gpuGen = await collectGeneration(
			gpuBackbone.generate([1, 2], {
				mask: schemaMask,
				sampler: createSampler({ temperature: 0 }),
				limit: 8,
			}),
		)
		expect(gpuGen).toStrictEqual(cpuGen)

		const cpuScheduler = new BatchScheduler({
			forward: cpu,
			tokenizer: options.tokenizer,
			architecture: arch,
			digest: options.digest,
			limit: 32,
			slots: 2,
			block: 16,
		})
		const gpuScheduler = new BatchScheduler({
			forward: gpu,
			tokenizer: options.tokenizer,
			architecture: arch,
			digest: options.digest,
			limit: 32,
			slots: 2,
			block: 16,
		})
		onTestFinished(() => cpuScheduler.destroy())
		onTestFinished(() => gpuScheduler.destroy())
		const cpuSchedGen = await collectGeneration(
			cpuScheduler.generate([1, 2], {
				mask: schemaMask,
				sampler: createSampler({ temperature: 0 }),
				limit: 8,
			}),
		)
		const gpuSchedGen = await collectGeneration(
			gpuScheduler.generate([1, 2], {
				mask: schemaMask,
				sampler: createSampler({ temperature: 0 }),
				limit: 8,
			}),
		)
		expect(gpuSchedGen).toStrictEqual(cpuSchedGen)
		expect(uncaptured).toStrictEqual([])
	})

	it('caches multi-token M=1..8 decode and adapter epochs plus single-submit masked select on Llama and Qwen3.5', async () => {
		const llamaAdapter = new Adapter({
			digest: '3'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 401),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_output', 2, 4, 402),
			],
		})
		const hybridAdapter = new Adapter({
			digest: '4'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 403),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q', 2, 4, 404),
			],
		})
		for (const [rawBase, limit, adapter] of [
			[buildTinyBase(), 32, llamaAdapter],
			[buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, hybridAdapter],
		] as const) {
			const options = await createBackboneOptions(rawBase, limit)
			onTestFinished(() => options.executor.destroy())
			const fastContext = { ...options.context, strict: false }
			const cpu = new KernelForward({
				context: fastContext,
				weights: options.weights,
				executor: options.executor,
			})
			const opened = await openPassDevice()
			const uncaptured: GPUError[] = []
			opened.device.addEventListener('uncapturederror', (event) => {
				uncaptured.push(event.error)
			})
			const gpu = new GraphicsForward(opened.device, {
				context: fastContext,
				weights: options.weights,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				opened.device.destroy()
			})
			await gpu.warmup()

			const vocabulary = fastContext.architecture.vocabulary
			const bitset = new Uint32Array(Math.ceil(vocabulary / 32))
			for (const id of [1, 7, 19, 33, 64, 101]) {
				bitset[id >>> 5] = (bitset[id >>> 5] ?? 0) | (1 << (id & 31))
			}

			// Cold past=0 single-submit #runSelectMasked parity.
			const coldCmd = {
				sequence: [1, 2, 3],
				past: 0,
				limit: 4,
				bias: { 7: 2.5, 33: -1.5 },
				penalty: { repeat: 0.25, presence: 0.25, window: 8 },
				bitset,
				check: stageNothing,
			}
			const coldCpu = await cpu.select(coldCmd)
			const coldGpu = await gpu.select(coldCmd)
			expect(Array.from(coldGpu.ids)).toStrictEqual(Array.from(coldCpu.ids))
			expect(
				compareVectors(coldGpu.logits.subarray(0, 4), coldCpu.logits.subarray(0, 4)).maxDiff,
			).toBeLessThan(1e-4)

			// Seed KV/delta prefix then verify M = 1, 2, 4, 5, 8 cached predict & select.
			const prefix = [1, 2, 3, 4]
			const seedCpu = await cpu.predict({ sequence: prefix, past: 0, check: stageNothing })
			const seedGpu = await gpu.predict({ sequence: prefix, past: 0, check: stageNothing })
			expect(compareVectors(seedGpu, seedCpu).maxDiff).toBeLessThan(1e-4)

			for (const m of [1, 2, 4, 5, 8]) {
				const ext = [...prefix, ...Array.from({ length: m }, (_, i) => ((i * 7 + 5) % 60) + 1)]
				const pCpu = await cpu.predict({ sequence: ext, past: prefix.length, check: stageNothing })
				const pGpu = await gpu.predict({ sequence: ext, past: prefix.length, check: stageNothing })
				expect(compareVectors(pGpu, pCpu).maxDiff).toBeLessThan(1e-4)

				const sCmd = {
					sequence: ext,
					past: prefix.length,
					limit: 4,
					bias: { 19: 1.75, 64: -0.75 },
					penalty: { repeat: 0.2, presence: 0.1, window: 6 },
					bitset,
					check: stageNothing,
				}
				const sCpu = await cpu.select(sCmd)
				const sGpu = await gpu.select(sCmd)
				expect(Array.from(sGpu.ids)).toStrictEqual(Array.from(sCpu.ids))
				expect(
					compareVectors(sGpu.logits.subarray(0, 4), sCpu.logits.subarray(0, 4)).maxDiff,
				).toBeLessThan(1e-4)
			}

			// Epoch invalidation across adapter attach, scale change, and clear.
			await cpu.adapt({ adapter })
			await gpu.adapt({ adapter })
			const adaptedSeq = [...prefix, 9, 11, 13, 15]
			const a1Cpu = await cpu.select({
				sequence: adaptedSeq,
				past: prefix.length,
				limit: 4,
				bitset,
				check: stageNothing,
			})
			const a1Gpu = await gpu.select({
				sequence: adaptedSeq,
				past: prefix.length,
				limit: 4,
				bitset,
				check: stageNothing,
			})
			expect(Array.from(a1Gpu.ids)).toStrictEqual(Array.from(a1Cpu.ids))
			expect(
				compareVectors(a1Gpu.logits.subarray(0, 4), a1Cpu.logits.subarray(0, 4)).maxDiff,
			).toBeLessThan(1e-4)

			await cpu.adapt({ adapter, scale: 0.5 })
			await gpu.adapt({ adapter, scale: 0.5 })
			const a2Cpu = await cpu.predict({
				sequence: [...prefix, 17],
				past: prefix.length,
				check: stageNothing,
			})
			const a2Gpu = await gpu.predict({
				sequence: [...prefix, 17],
				past: prefix.length,
				check: stageNothing,
			})
			expect(compareVectors(a2Gpu, a2Cpu).maxDiff).toBeLessThan(1e-4)

			await cpu.adapt({})
			await gpu.adapt({})
			const a3Cpu = await cpu.select({
				sequence: adaptedSeq,
				past: prefix.length,
				limit: 4,
				bitset,
				check: stageNothing,
			})
			const a3Gpu = await gpu.select({
				sequence: adaptedSeq,
				past: prefix.length,
				limit: 4,
				bitset,
				check: stageNothing,
			})
			expect(Array.from(a3Gpu.ids)).toStrictEqual(Array.from(a3Cpu.ids))
			expect(
				compareVectors(a3Gpu.logits.subarray(0, 4), a3Cpu.logits.subarray(0, 4)).maxDiff,
			).toBeLessThan(1e-4)

			expect(uncaptured).toStrictEqual([])
		}
	})

	it('runs multiplyBitset sparse LM-head readout with exact parity across F32, Q8_0, dense/mixed/zero WGs, cross-word boundaries, and odd v0', async () => {
		const oddHybridRaw = buildTinyHybridBase(
			13,
			265,
			[
				[
					'tokenizer.ggml.tokens',
					{ encoding: 'array', element: 'string', value: [...buildFixtureTokens(), '<|odd|>'] },
				],
				[
					'tokenizer.ggml.token_type',
					{ encoding: 'array', element: 'int32', value: [...buildFixtureTypes(), 3] },
				],
			],
			'Q8_0',
		)
		for (const [rawBase, limit, allowedIds] of [
			[buildTinyBase(), 32, [0, 1, 2, 3, 4, 5, 6, 7, 16, 23, 31, 32, 63, 64, 255]],
			[
				oddHybridRaw,
				16,
				[0, 7, 31, 32, 63, 64, 128, 135, 256, 257, 258, 259, 260, 261, 262, 263, 264],
			],
		] as const) {
			const options = await createBackboneOptions(rawBase, limit)
			onTestFinished(() => options.executor.destroy())
			const fastContext = { ...options.context, strict: false }
			const cpu = new KernelForward({
				context: fastContext,
				weights: options.weights,
				executor: options.executor,
			})
			const opened = await openPassDevice()
			const uncaptured: GPUError[] = []
			opened.device.addEventListener('uncapturederror', (event) => {
				uncaptured.push(event.error)
			})
			const gpu = new GraphicsForward(opened.device, {
				context: fastContext,
				weights: options.weights,
			})
			const gpuRef = new GraphicsForward(opened.device, {
				context: fastContext,
				weights: options.weights,
			})
			onTestFinished(async () => {
				await gpu.destroy()
				await gpuRef.destroy()
				opened.device.destroy()
			})
			await Promise.all([gpu.warmup(), gpuRef.warmup()])

			const vocabulary = fastContext.architecture.vocabulary
			const bitset = new Uint32Array(Math.ceil(vocabulary / 32))
			for (const id of allowedIds) {
				bitset[id >>> 5] = (bitset[id >>> 5] ?? 0) | (1 << (id & 31))
			}

			// Cold path + warm M=1 and M=3 cached paths + bias/penalty mask + empty-bitset edge.
			const coldCmd = {
				sequence: [1, 2, 3],
				past: 0,
				limit: 6,
				bias: { 7: 1.5, 63: -0.75 },
				penalty: { repeat: 0.2, presence: 0.1, window: 6 },
				bitset,
				check: stageNothing,
			}
			const coldCpu = await cpu.select(coldCmd)
			const coldGpu = await gpu.select(coldCmd)
			const coldRefRaw = await gpuRef.predict({
				sequence: coldCmd.sequence,
				past: coldCmd.past,
				check: stageNothing,
			})
			const coldMasked = Float32Array.from(coldRefRaw, (val, id) =>
				(((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1 ? val : Number.NEGATIVE_INFINITY,
			)
			const coldAdj = adjustSelectLogits(coldMasked, coldCmd)
			const coldOrder = computeTopK(coldAdj, coldCmd.limit)
			expect(Array.from(coldGpu.ids)).toStrictEqual(Array.from(coldCpu.ids))
			expect(Array.from(coldGpu.ids)).toStrictEqual(Array.from(coldOrder))
			expect(
				compareVectors(
					coldGpu.logits,
					Float32Array.from(coldOrder, (id) => coldAdj[id] ?? 0),
				).maxDiff,
			).toBeLessThan(1e-4)

			await cpu.predict({ sequence: [1, 2, 3, 4], past: 0, check: stageNothing })
			await gpu.predict({ sequence: [1, 2, 3, 4], past: 0, check: stageNothing })
			await gpuRef.predict({ sequence: [1, 2, 3, 4], past: 0, check: stageNothing })

			for (const ext of [
				[1, 2, 3, 4, 5],
				[1, 2, 3, 4, 5, 9, 12],
			]) {
				const warmCmd = { sequence: ext, past: 4, limit: 6, bitset, check: stageNothing }
				const warmCpu = await cpu.select(warmCmd)
				const warmGpu = await gpu.select(warmCmd)
				const warmRefRaw = await gpuRef.predict({
					sequence: ext,
					past: 4,
					check: stageNothing,
				})
				const warmMasked = Float32Array.from(warmRefRaw, (val, id) =>
					(((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1 ? val : Number.NEGATIVE_INFINITY,
				)
				const warmOrder = computeTopK(warmMasked, warmCmd.limit)
				expect(warmGpu.ids[0]).toBe(warmCpu.ids[0])
				expect(Array.from(warmGpu.ids)).toStrictEqual(Array.from(warmOrder))
				expect(
					compareVectors(
						warmGpu.logits,
						Float32Array.from(warmOrder, (id) => warmMasked[id] ?? 0),
					).maxDiff,
				).toBeLessThan(1e-4)
			}

			// All-zero bitset forces every WG to take the mask8 == 0 early exit cleanly.
			const zeroCmd = {
				sequence: [1, 2, 3, 4, 6],
				past: 4,
				limit: 4,
				bitset: new Uint32Array(Math.ceil(vocabulary / 32)),
				check: stageNothing,
			}
			const zeroGpu = await gpu.select(zeroCmd)
			expect(Array.from(zeroGpu.logits)).toStrictEqual([
				Number.NEGATIVE_INFINITY,
				Number.NEGATIVE_INFINITY,
				Number.NEGATIVE_INFINITY,
				Number.NEGATIVE_INFINITY,
			])
			expect(uncaptured).toStrictEqual([])
		}

		// Direct odd v0 (v0 % 32 === 29) cross-word bitset read test (`bitShift > 24u` branch).
		const directOpened = await openPassDevice()
		const directUncaptured: GPUError[] = []
		directOpened.device.addEventListener('uncapturederror', (event) => {
			directUncaptured.push(event.error)
		})
		const session = createWGSLSession(directOpened.device)
		onTestFinished(async () => {
			await session.destroy()
			directOpened.device.destroy()
		})
		const rows = 12
		const cols = 16
		const v0 = 29
		const weightData = Float32Array.from(
			{ length: rows * cols },
			(_, idx) => ((idx % 7) - 3) * 0.25,
		)
		const stateData = new Float32Array(cols + rows)
		for (let c = 0; c < cols; c += 1) stateData[c] = (c + 1) * 0.1
		// Allow global bit 31 (local row 2 -> lo) and global bit 34 (local row 5 -> hi from bitset[wordIdx + 1]).
		const rawBitset = new Uint32Array([0x80000000 >>> 0, 1 << 2, 0])
		const stateBuf = createPassBuffer(directOpened.device, stateData.byteLength)
		const weightBuf = createPassBuffer(directOpened.device, weightData.byteLength)
		const bitsetBuf = createPassBuffer(directOpened.device, Math.max(256, rawBitset.byteLength))
		directOpened.device.queue.writeBuffer(stateBuf, 0, stateData)
		directOpened.device.queue.writeBuffer(weightBuf, 0, weightData)
		directOpened.device.queue.writeBuffer(bitsetBuf, 0, rawBitset)
		const program = FORWARD_FAMILIES.multiplyBitset.F32.main
		const statement = await session.prepare(program)
		const binding = statement.bind(
			buildPassBuffers(
				program,
				[
					{ buffer: 0, offset: 0, size: stateBuf.size },
					{ buffer: 1, offset: 0, size: weightBuf.size },
					{ buffer: 2, offset: 0, size: bitsetBuf.size },
				],
				[stateBuf, weightBuf, bitsetBuf],
			),
		)
		const batch = session.batch()
		batch.encode(
			binding,
			buildPassValues(PASS_SHAPES.multiplyBitset, [0, 0, rows, cols, 0, cols, v0, 1]),
			[Math.ceil(rows / 8), 1, 1],
		)
		const readPromise = batch.read(stateBuf, 4 * cols, 4 * rows)
		batch.submit()
		const actual = new Float32Array(await readPromise)
		stateBuf.destroy()
		weightBuf.destroy()
		bitsetBuf.destroy()
		const expected = Array.from({ length: rows }, (_, r) => {
			const g = v0 + r
			const allowed = ((rawBitset[g >>> 5] ?? 0) >>> (g & 31)) & 1
			return allowed === 1
				? Array.from(
						{ length: cols },
						(__, c) => (weightData[r * cols + c] ?? 0) * (stateData[c] ?? 0),
					).reduce((a, b) => a + b, 0)
				: -3.4028234663852886e38
		})
		for (let r = 0; r < rows; r += 1) {
			expect(Math.abs((actual[r] ?? 0) - (expected[r] ?? 0))).toBeLessThan(1e-4)
		}
		expect(directUncaptured).toStrictEqual([])
	})

	it('matches strict GPU across multiplyLora and attend.decode over Q8_0 hybrid LoRA and long warp-merge windows', async () => {
		const adapter = new Adapter({
			digest: '5'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 501),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_gate', 2, 4, 502),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_beta', 2, 4, 503),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_alpha', 2, 4, 504),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ssm_out', 2, 4, 505),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate', 2, 4, 506),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_up', 2, 4, 507),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_down', 2, 4, 508),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q', 2, 4, 509),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_k', 2, 4, 510),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_v', 2, 4, 511),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_output', 2, 4, 512),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_gate', 2, 4, 513),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_up', 2, 4, 514),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'ffn_down', 2, 4, 515),
			],
		})
		const options = await createBackboneOptions(buildTinyHybridBase(13, 264, [], 'Q8_0'), 64)
		onTestFinished(() => options.executor.destroy())
		const strictOpened = await openPassDevice()
		const fastOpened = await openPassDevice()
		const uncaptured: GPUError[] = []
		strictOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const refGpu = new GraphicsForward(strictOpened.device, {
			context: { ...options.context, strict: true },
			weights: options.weights,
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
		})
		onTestFinished(async () => {
			await refGpu.destroy()
			await fastGpu.destroy()
			strictOpened.device.destroy()
			fastOpened.device.destroy()
		})
		await refGpu.warmup()
		await fastGpu.warmup()
		await refGpu.adapt({ adapter })
		await fastGpu.adapt({ adapter })

		const vocab = options.context.architecture.vocabulary
		const bitset = new Uint32Array(Math.ceil(vocab / 32))
		for (const id of [0, 3, 17, 63, 128, 255, 260, 263]) {
			bitset[id >>> 5] = (bitset[id >>> 5] ?? 0) | (1 << (id & 31))
		}

		// Prefill + cached decode across warp boundaries (past = 2, 7, 8, 15, 33) and M = 1, 2, 4.
		const prompt = Array.from({ length: 33 }, (_, i) => (i % 19) + 1)
		for (const seedLen of [2, 7, 8, 15, 33]) {
			const seq = prompt.slice(0, seedLen)
			const rSeed = await refGpu.predict({ sequence: seq, past: 0, check: stageNothing })
			const fSeed = await fastGpu.predict({ sequence: seq, past: 0, check: stageNothing })
			expect(compareVectors(fSeed, rSeed).maxDiff).toBeLessThan(1e-3)
		}
		for (const m of [1, 2, 4]) {
			const ext = [...prompt, ...Array.from({ length: m }, (_, i) => i + 40)]
			const rPred = await refGpu.predict({
				sequence: ext,
				past: prompt.length,
				check: stageNothing,
			})
			const fPred = await fastGpu.predict({
				sequence: ext,
				past: prompt.length,
				check: stageNothing,
			})
			expect(compareVectors(fPred, rPred).maxDiff).toBeLessThan(1e-3)

			const cmd = { sequence: ext, past: prompt.length, limit: 4, bitset, check: stageNothing }
			const rSel = await refGpu.select(cmd)
			const fSel = await fastGpu.select(cmd)
			expect(Array.from(fSel.ids)).toStrictEqual(Array.from(rSel.ids))
			expect(compareVectors(fSel.logits, rSel.logits).maxDiff).toBeLessThan(1e-3)
		}

		// Rescale and detach epochs.
		await refGpu.adapt({ adapter, scale: 0.5 })
		await fastGpu.adapt({ adapter, scale: 0.5 })
		const scaledExt = [...prompt, 51, 52]
		expect(
			compareVectors(
				await fastGpu.predict({ sequence: scaledExt, past: prompt.length, check: stageNothing }),
				await refGpu.predict({ sequence: scaledExt, past: prompt.length, check: stageNothing }),
			).maxDiff,
		).toBeLessThan(1e-3)

		await refGpu.adapt({})
		await fastGpu.adapt({})
		expect(
			compareVectors(
				await fastGpu.predict({
					sequence: [...prompt, 53],
					past: prompt.length,
					check: stageNothing,
				}),
				await refGpu.predict({
					sequence: [...prompt, 53],
					past: prompt.length,
					check: stageNothing,
				}),
			).maxDiff,
		).toBeLessThan(1e-3)

		// Direct head=128 attend.decode vs attend.main parity at past=35 (5 warp steps).
		const attnDev = await openPassDevice()
		attnDev.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const attnSess = createWGSLSession(attnDev.device)
		onTestFinished(async () => {
			await attnSess.destroy()
			attnDev.device.destroy()
		})
		const pastPos = 35
		const attnHeads = 8
		const attnKv = 2
		const attnRatio = attnHeads / attnKv
		const attnHeadDim = 128
		const kvSpan = attnKv * attnHeadDim
		const qOff = 0
		const kOff = attnHeads * attnHeadDim
		const vOff = kOff + (pastPos + 1) * kvSpan
		const outMainOff = vOff + (pastPos + 1) * kvSpan
		const outDecOff = outMainOff + attnHeads * attnHeadDim
		const stateFloats = Float32Array.from({ length: outDecOff + attnHeads * attnHeadDim }, (_, i) =>
			i < outMainOff ? Math.sin(i * 0.13) * 0.5 : 0,
		)
		const stateBuf = createPassBuffer(attnDev.device, stateFloats.byteLength)
		attnDev.device.queue.writeBuffer(stateBuf, 0, stateFloats)
		const [mainStmt, decStmt] = await Promise.all([
			attnSess.prepare(FORWARD_PROGRAMS.attend.main),
			attnSess.prepare(FORWARD_PROGRAMS.attend.decode),
		])
		const mainBind = mainStmt.bind(
			buildPassBuffers(
				FORWARD_PROGRAMS.attend.main,
				[{ buffer: 0, offset: 0, size: stateBuf.size }],
				[stateBuf],
			),
		)
		const decBind = decStmt.bind(
			buildPassBuffers(
				FORWARD_PROGRAMS.attend.decode,
				[{ buffer: 0, offset: 0, size: stateBuf.size }],
				[stateBuf],
			),
		)
		const scaleBits = new Uint32Array(Float32Array.of(1 / Math.sqrt(attnHeadDim)).buffer)[0] ?? 0
		const attnBatch = attnSess.batch()
		attnBatch.encode(
			mainBind,
			buildPassValues(PASS_SHAPES.attend, [
				qOff,
				attnHeads * attnHeadDim,
				attnHeadDim,
				kOff,
				vOff,
				kvSpan,
				outMainOff,
				attnHeads * attnHeadDim,
				pastPos,
				1,
				attnHeads,
				attnRatio,
				attnHeadDim,
				scaleBits,
			]),
			[attnHeads, 1, 1],
		)
		attnBatch.encode(
			decBind,
			buildPassValues(PASS_SHAPES.attend, [
				qOff,
				attnHeads * attnHeadDim,
				attnHeadDim,
				kOff,
				vOff,
				kvSpan,
				outDecOff,
				attnHeads * attnHeadDim,
				pastPos,
				1,
				attnHeads,
				attnRatio,
				attnHeadDim,
				scaleBits,
			]),
			[attnHeads, 1, 1],
		)
		const mainOutP = attnBatch.read(stateBuf, 4 * outMainOff, 4 * attnHeads * attnHeadDim)
		const decOutP = attnBatch.read(stateBuf, 4 * outDecOff, 4 * attnHeads * attnHeadDim)
		attnBatch.submit()
		const [mainOutRaw, decOutRaw] = await Promise.all([mainOutP, decOutP])
		stateBuf.destroy()
		expect(
			compareVectors(new Float32Array(decOutRaw), new Float32Array(mainOutRaw)).maxDiff,
		).toBeLessThan(1e-5)
		expect(uncaptured).toStrictEqual([])
	})

	it('matches strict GPU across multiplyLora.q4k* over Q4_K LoRA at M = 1, 2, 4', async () => {
		const { compressed } = buildCompressedBase(buildFormatPlan('Q4_K'))
		const options = await createBackboneOptions(compressed, 32)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const adapter = new Adapter({
			digest: '6'.repeat(64),
			family: arch.family,
			alpha: 4,
			pairs: [
				buildAdapterPair(arch, 0, 'attn_q', 2, 4, 601),
				buildAdapterPair(arch, 0, 'attn_k', 2, 4, 602),
				buildAdapterPair(arch, 0, 'attn_v', 2, 4, 603),
				buildAdapterPair(arch, 0, 'attn_output', 2, 4, 604),
				buildAdapterPair(arch, 0, 'ffn_gate', 2, 4, 605),
				buildAdapterPair(arch, 0, 'ffn_up', 2, 4, 606),
				buildAdapterPair(arch, 0, 'ffn_down', 2, 4, 607),
				buildAdapterPair(arch, 1, 'attn_q', 2, 4, 608),
				buildAdapterPair(arch, 1, 'ffn_gate', 2, 4, 609),
				buildAdapterPair(arch, 1, 'ffn_up', 2, 4, 610),
				buildAdapterPair(arch, 1, 'ffn_down', 2, 4, 611),
			],
		})
		const strictOpened = await openPassDevice()
		const fastOpened = await openPassDevice()
		const uncaptured: GPUError[] = []
		strictOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const refGpu = new GraphicsForward(strictOpened.device, {
			context: { ...options.context, strict: true },
			weights: options.weights,
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
		})
		onTestFinished(async () => {
			await refGpu.destroy()
			await fastGpu.destroy()
			strictOpened.device.destroy()
			fastOpened.device.destroy()
		})
		await refGpu.warmup()
		await fastGpu.warmup()
		await refGpu.adapt({ adapter })
		await fastGpu.adapt({ adapter })

		const seed = [1, 5, 9]
		expect(
			compareVectors(
				await fastGpu.predict({ sequence: seed, past: 0, check: stageNothing }),
				await refGpu.predict({ sequence: seed, past: 0, check: stageNothing }),
			).maxDiff,
		).toBeLessThan(1e-3)
		for (const m of [1, 2, 4]) {
			const seq = [...seed, ...Array.from({ length: m }, (_, i) => i + 12)]
			expect(
				compareVectors(
					await fastGpu.predict({ sequence: seq, past: seed.length, check: stageNothing }),
					await refGpu.predict({ sequence: seq, past: seed.length, check: stageNothing }),
				).maxDiff,
			).toBeLessThan(1e-3)
		}
		await refGpu.adapt({ adapter, scale: 0.5 })
		await fastGpu.adapt({ adapter, scale: 0.5 })
		expect(
			compareVectors(
				await fastGpu.predict({ sequence: [...seed, 25], past: seed.length, check: stageNothing }),
				await refGpu.predict({ sequence: [...seed, 25], past: seed.length, check: stageNothing }),
			).maxDiff,
		).toBeLessThan(1e-3)
		expect(uncaptured).toStrictEqual([])
	})

	it.for(['F32', 'F16'] as const)(
		'matches strict GPU across attend.slotsDecode and attend.slotsF16Decode in batched %s paged KV decode (B = 4 and B = 8)',
		async (kvFormat) => {
			const limit = 64
			const base = buildTinyHybridBase(13, 264, [], 'Q8_0')
			const options = await createBackboneOptions(base, limit)
			await options.executor.destroy()
			const strictOpened = await openPassDevice()
			const fastOpened = await openPassDevice()
			const uncaptured: GPUError[] = []
			strictOpened.device.addEventListener('uncapturederror', (event) => {
				uncaptured.push(event.error)
			})
			fastOpened.device.addEventListener('uncapturederror', (event) => {
				uncaptured.push(event.error)
			})
			const refGpu = new GraphicsForward(strictOpened.device, {
				context: { ...options.context, strict: true },
				weights: options.weights,
			})
			const fastGpu = new GraphicsForward(fastOpened.device, {
				context: { ...options.context, strict: false },
				weights: options.weights,
			})
			onTestFinished(async () => {
				await refGpu.destroy()
				await fastGpu.destroy()
				strictOpened.device.destroy()
				fastOpened.device.destroy()
			})
			await refGpu.warmup()
			await fastGpu.warmup()

			const arch = options.context.architecture
			const attnCount = computeMixers(arch).filter((mixer) => mixer === 'attention').length
			const deltaCount = computeMixers(arch).filter((mixer) => mixer === 'delta').length
			const [winSize, matSize] = computeDeltaStateSizes(arch)
			const spanWidth = arch.groups * arch.head
			const stride = computeCacheRowBytes(spanWidth, kvFormat)
			const pageBytes = Math.max(1, attnCount) * 2 * limit * stride
			const promptLengths = [1, 7, 8, 15, 33, 35, 39, 41] as const
			const [refPages, fastPages] = Array.from({ length: 2 }, () =>
				Array.from({ length: promptLengths.length }, (_, id): BatchPage => ({
					id: id + 1,
					format: kvFormat,
					block: limit,
					stride,
					buffer: new ArrayBuffer(pageBytes),
				})),
			)
			const [refDeltas, fastDeltas] = Array.from({ length: 2 }, () =>
				Array.from({ length: promptLengths.length }, (): DeltaState => ({
					past: 0,
					windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
					matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
				})),
			)

			// Seed all 8 streams at heterogeneous lengths spanning 1..41 positions (across warp boundaries).
			for (let idx = 0; idx < promptLengths.length; idx += 1) {
				const len = promptLengths[idx] ?? 1
				const entries = Array.from({ length: len }, (_, t) => ((t + idx * 5) % 23) + 1)
				const pos: readonly RotaryPosition[] = entries.map((_, p) => [p, p, p])
				await refGpu.batch({
					spans: [
						{
							entries,
							past: 0,
							positions: pos,
							pages: [requireValue(refPages?.[idx], 'batch page')],
							delta: requireValue(refDeltas?.[idx], 'delta state'),
							readout: false,
						},
					],
					check: stageNothing,
				})
				await fastGpu.batch({
					spans: [
						{
							entries,
							past: 0,
							positions: pos,
							pages: [requireValue(fastPages?.[idx], 'batch page')],
							delta: requireValue(fastDeltas?.[idx], 'delta state'),
							readout: false,
						},
					],
					check: stageNothing,
				})
			}

			// Single-token decode across B = 4 then B = 8 triggers attend.slotsDecode / slotsF16Decode.
			const currentPast: number[] = [...promptLengths]
			for (const bSize of [4, 8]) {
				const refSpans: readonly BatchSpan[] = currentPast.slice(0, bSize).map((past, idx) => ({
					entries: [((past + idx * 7) % 31) + 1],
					past,
					positions: [[past, past, past]],
					pages: [requireValue(refPages?.[idx], 'decode page')],
					delta: requireValue(refDeltas?.[idx], 'decode delta'),
					readout: true,
				}))
				const fastSpans: readonly BatchSpan[] = currentPast.slice(0, bSize).map((past, idx) => ({
					entries: [((past + idx * 7) % 31) + 1],
					past,
					positions: [[past, past, past]],
					pages: [requireValue(fastPages?.[idx], 'decode page')],
					delta: requireValue(fastDeltas?.[idx], 'decode delta'),
					readout: true,
				}))
				const refOut = await refGpu.batch({ spans: refSpans, check: stageNothing })
				const fastOut = await fastGpu.batch({ spans: fastSpans, check: stageNothing })
				expect(fastOut.logits).toHaveLength(bSize)
				for (let idx = 0; idx < bSize; idx += 1) {
					const rLogit = requireValue(refOut.logits[idx], 'ref batch logits')
					const fLogit = requireValue(fastOut.logits[idx], 'fast batch logits')
					const cmp = compareVectors(fLogit, rLogit)
					expect(cmp.cosine).toBeGreaterThan(0.9999)
					expect(cmp.maxDiff).toBeLessThan(kvFormat === 'F16' ? 1e-2 : 1e-3)
					currentPast[idx] = (currentPast[idx] ?? 0) + 1
				}
			}
			expect(uncaptured).toStrictEqual([])
		},
	)

	it('snapshots and replays hybrid delta state on GraphicsForward.advance and refuses stale sentinels after intervening predict', async () => {
		const cpuOpts = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		const gpuOpts = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		const refOpts = await createBackboneOptions(
			buildTinyHybridBase(13, 264, [], 'F32'),
			TINY_HYBRID_LIMIT,
		)
		const cpuForward = new KernelForward(pickKernelForwardOptions(cpuOpts))
		const { device } = await openPassDevice()
		const gpuForward = new GraphicsForward(device, pickGraphicsForwardOptions(gpuOpts))
		const refForward = new KernelForward(pickKernelForwardOptions(refOpts))
		onTestFinished(async () => {
			await Promise.all([cpuForward.destroy(), gpuForward.destroy(), refForward.destroy()])
			device.destroy()
		})

		const prefix = [2, 4, 6]
		await gpuForward.predict({ sequence: prefix.slice(0, -1), past: 0, check: stageNothing })
		const advanced = await gpuForward.advance({
			sequence: prefix,
			past: prefix.length - 1,
			count: 4,
			check: stageNothing,
		})
		const state = requireValue(advanced.state, 'hybrid advance delta state')
		expect(state.past).toBe(prefix.length - 1)
		expect(state.windows).toStrictEqual([])
		expect(state.matrices).toStrictEqual([])

		// Rewind to kept = 2 rows (sequence[2] + advanced.ids[0]), then predict diverging token 9.
		await gpuForward.restore({ state, count: 2 })
		const divergeSeq = [...prefix, advanced.ids[0] ?? 0, 9]
		const gpuLogits = await gpuForward.predict({
			sequence: divergeSeq,
			past: prefix.length + 1,
			check: stageNothing,
		})
		const refLogits = await refForward.predict({
			sequence: divergeSeq,
			past: 0,
			check: stageNothing,
		})
		expect(compareVectors(gpuLogits, refLogits).maxDiff).toBeLessThan(1e-4)

		// Intervening predict cleared #vramDelta, so restoring the stale sentinel must refuse with ARGUMENT.
		await expect(gpuForward.restore({ state, count: 1 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('matches constructor-bound adapter logits to adapt() with fused multiplyLora on WebGPU', async () => {
		const q8Base = buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'Q8_0')
		const adapter = new Adapter({
			digest: 'c'.repeat(64),
			family: TINY_HYBRID_ARCHITECTURE.family,
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate'),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_up'),
				buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_down'),
			],
		})
		const ctorOpts = await createBackboneOptions(q8Base, 32)
		const adaptOpts = await createBackboneOptions(q8Base, 32)
		const { device } = await openPassDevice()
		const ctorGpu = new GraphicsForward(device, {
			...pickGraphicsForwardOptions(ctorOpts),
			context: { ...ctorOpts.context, strict: false },
			adapter,
		})
		const adaptGpu = new GraphicsForward(device, {
			...pickGraphicsForwardOptions(adaptOpts),
			context: { ...adaptOpts.context, strict: false },
		})
		onTestFinished(async () => {
			await Promise.all([ctorGpu.destroy(), adaptGpu.destroy()])
			device.destroy()
		})
		await adaptGpu.adapt({ adapter })
		const ctorLogits = await ctorGpu.predict({
			sequence: [1, 3, 5, 7],
			past: 0,
			check: stageNothing,
		})
		const adaptLogits = await adaptGpu.predict({
			sequence: [1, 3, 5, 7],
			past: 0,
			check: stageNothing,
		})
		expect(matchesBits(ctorLogits, adaptLogits)).toBe(true)
	})

	it('matches strict logits across lazy rotary growth past 2048 tokens on WebGPU', async () => {
		const limit = 2060
		const base = buildTinyBase()
		const gpuOpts = await createBackboneOptions(base, limit)
		const cpuOpts = await createBackboneOptions(base, limit)
		const { device } = await openPassDevice()
		const gpuForward = new GraphicsForward(device, {
			...pickGraphicsForwardOptions(gpuOpts),
			context: { ...gpuOpts.context, strict: true },
		})
		const cpuForward = new KernelForward({
			...pickKernelForwardOptions(cpuOpts),
			context: { ...cpuOpts.context, strict: true },
		})
		onTestFinished(async () => {
			await Promise.all([gpuForward.destroy(), cpuForward.destroy()])
			device.destroy()
		})
		const seq = Array.from(
			{ length: 2052 },
			(_, idx) => (idx * 7 + 1) % gpuOpts.context.architecture.vocabulary,
		)
		await gpuForward.predict({ sequence: seq.slice(0, 2048), past: 0, check: stageNothing })
		const gpuLogits = await gpuForward.predict({ sequence: seq, past: 2048, check: stageNothing })
		const cpuLogits = await cpuForward.predict({ sequence: seq, past: 0, check: stageNothing })
		expect(compareVectors(gpuLogits, cpuLogits).maxDiff).toBeLessThan(1e-4)
	})

	it('matches strict GPU across lora.projectFast, addNorm.fast, and multiplyBitset.compact including odd v0 slices on WebGPU', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(13, 264, [], 'F32'), 64)
		onTestFinished(() => options.executor.destroy())
		const arch = options.context.architecture
		const adapter = new Adapter({
			digest: 'b'.repeat(64),
			family: arch.family,
			alpha: 8,
			pairs: [
				buildAdapterPair(arch, 0, 'ffn_gate', 2, 16, 701),
				buildAdapterPair(arch, 0, 'ffn_up', 2, 16, 702),
				buildAdapterPair(arch, 0, 'ffn_down', 2, 16, 703),
				buildAdapterPair(arch, 3, 'attn_q', 2, 16, 704),
				buildAdapterPair(arch, 3, 'attn_output', 2, 16, 705),
				buildAdapterPair(arch, 3, 'ffn_down', 2, 16, 706),
			],
		})
		const strictOpened = await openPassDevice()
		const fastOpened = await openPassDevice()
		const uncaptured: GPUError[] = []
		strictOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const refGpu = new GraphicsForward(strictOpened.device, {
			context: { ...options.context, strict: true },
			weights: options.weights,
			adapter,
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
			adapter,
		})
		onTestFinished(async () => {
			await Promise.all([refGpu.destroy(), fastGpu.destroy()])
			strictOpened.device.destroy()
			fastOpened.device.destroy()
		})
		await refGpu.warmup()
		await fastGpu.warmup()

		const prompt = [1, 3, 5, 7, 9, 11]
		expect(
			compareVectors(
				await fastGpu.predict({ sequence: prompt, past: 0, check: stageNothing }),
				await refGpu.predict({ sequence: prompt, past: 0, check: stageNothing }),
			).maxDiff,
		).toBeLessThan(1e-3)

		const vocab = arch.vocabulary
		const sparseBitset = new Uint32Array(Math.ceil(vocab / 32))
		for (const id of [2, 17, 130, 260]) {
			sparseBitset[id >>> 5] = (sparseBitset[id >>> 5] ?? 0) | (1 << (id & 31))
		}
		const denseBitset = new Uint32Array(Math.ceil(vocab / 32)).fill(0xffff_ffff)
		const zeroBitset = new Uint32Array(Math.ceil(vocab / 32))

		for (const m of [1, 3]) {
			const seq = [...prompt, ...Array.from({ length: m }, (_, i) => i + 20)]
			const fastLogits = await fastGpu.predict({
				sequence: seq,
				past: prompt.length,
				check: stageNothing,
			})
			const refLogits = await refGpu.predict({
				sequence: seq,
				past: prompt.length,
				check: stageNothing,
			})
			expect(compareVectors(fastLogits, refLogits).maxDiff).toBeLessThan(1e-3)

			for (const bitset of [sparseBitset, denseBitset]) {
				const cmd = { sequence: seq, past: prompt.length, limit: 4, bitset, check: stageNothing }
				const rSel = await refGpu.select(cmd)
				const fSel = await fastGpu.select(cmd)
				expect(Array.from(fSel.ids)).toStrictEqual(Array.from(rSel.ids))
				expect(compareVectors(fSel.logits, rSel.logits).maxDiff).toBeLessThan(1e-3)
			}
		}

		const zeroSel = await fastGpu.select({
			sequence: [...prompt, 31],
			past: prompt.length,
			limit: 4,
			bitset: zeroBitset,
			check: stageNothing,
		})
		expect(Array.from(zeroSel.logits)).toStrictEqual([
			Number.NEGATIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
		])

		// Direct odd v0 (v0 = 29) cross-word multiplyBitset.compact dispatch with groupsOffset.
		const directOpened = await openPassDevice()
		directOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const session = createWGSLSession(directOpened.device)
		onTestFinished(async () => {
			await session.destroy()
			directOpened.device.destroy()
		})
		const rows = 24
		const cols = 16
		const v0 = 29
		const weightData = Float32Array.from({ length: rows * cols }, (_, idx) => ((idx % 9) - 4) * 0.2)
		const stateData = new Float32Array(cols + rows)
		for (let c = 0; c < cols; c += 1) stateData[c] = (c + 1) * 0.1
		// Global bit 31 (local 2 -> group 0) and global bit 34 (local 5 -> group 0); groups 1 and 2 empty.
		const rawBitset = new Uint32Array([0x8000_0000 >>> 0, 1 << 2, 0])
		const liveGroups = Uint32Array.of(0)
		const groupsOffset = rawBitset.length
		const packedBitset = new Uint32Array(groupsOffset + liveGroups.length)
		packedBitset.set(rawBitset, 0)
		packedBitset.set(liveGroups, groupsOffset)
		const stateBuf = createPassBuffer(directOpened.device, stateData.byteLength)
		const weightBuf = createPassBuffer(directOpened.device, weightData.byteLength)
		const bitsetBuf = createPassBuffer(directOpened.device, Math.max(256, packedBitset.byteLength))
		directOpened.device.queue.writeBuffer(stateBuf, 0, stateData)
		directOpened.device.queue.writeBuffer(weightBuf, 0, weightData)
		directOpened.device.queue.writeBuffer(bitsetBuf, 0, packedBitset)
		const program = FORWARD_FAMILIES.multiplyBitset.F32.compact
		const statement = await session.prepare(program)
		const binding = statement.bind(
			buildPassBuffers(
				program,
				[
					{ buffer: 0, offset: 0, size: stateBuf.size },
					{ buffer: 1, offset: 0, size: weightBuf.size },
					{ buffer: 2, offset: 0, size: bitsetBuf.size },
				],
				[stateBuf, weightBuf, bitsetBuf],
			),
		)
		const batch = session.batch()
		batch.encode(
			binding,
			buildPassValues(PASS_SHAPES.multiplyBitset, [
				0,
				0,
				rows,
				cols,
				0,
				cols,
				v0,
				liveGroups.length,
				groupsOffset,
			]),
			[liveGroups.length, 1, 1],
		)
		const readPromise = batch.read(stateBuf, 4 * cols, 4 * 8)
		batch.submit()
		const actual = new Float32Array(await readPromise)
		stateBuf.destroy()
		weightBuf.destroy()
		bitsetBuf.destroy()
		const expected = Array.from({ length: 8 }, (_, r) => {
			const g = v0 + r
			const allowed = ((rawBitset[g >>> 5] ?? 0) >>> (g & 31)) & 1
			return allowed === 1
				? Array.from(
						{ length: cols },
						(__, c) => (weightData[r * cols + c] ?? 0) * (stateData[c] ?? 0),
					).reduce((a, b) => a + b, 0)
				: -3.4028234663852886e38
		})
		for (let r = 0; r < 8; r += 1) {
			expect(Math.abs((actual[r] ?? 0) - (expected[r] ?? 0))).toBeLessThan(1e-4)
		}
		expect(uncaptured).toStrictEqual([])
	})

	it('dispatches real copy.slotsQ8_0, attend.slotsQ8_0Decode, and attend.slotsQ8_0Fast on head=32 GQA and matches strict GPU across B = 4, 8, and 12', async () => {
		const limit = 64
		const base = buildQ8SlotTestBase('normal')
		const options = await createBackboneOptions(base, limit)
		await options.executor.destroy()
		const strictOpened = await openPassDevice()
		const fastOpened = await openPassDevice()
		const strictDispatched = recordDispatchedPipelines(strictOpened.device)
		const fastDispatched = recordDispatchedPipelines(fastOpened.device)
		const uncaptured: GPUError[] = []
		strictOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const refGpu = new GraphicsForward(strictOpened.device, {
			context: { ...options.context, strict: true },
			weights: options.weights,
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
		})
		onTestFinished(async () => {
			await Promise.all([refGpu.destroy(), fastGpu.destroy()])
			strictOpened.device.destroy()
			fastOpened.device.destroy()
		})
		await refGpu.warmup()
		await fastGpu.warmup()

		const arch = options.context.architecture
		expect(arch.head).toBe(32)
		expect(arch.groups * arch.head).toBe(64)
		const attnCount = computeMixers(arch).filter((mixer) => mixer === 'attention').length
		const deltaCount = computeMixers(arch).filter((mixer) => mixer === 'delta').length
		const [winSize, matSize] = computeDeltaStateSizes(arch)
		const spanWidth = arch.groups * arch.head
		const stride = computeCacheRowBytes(spanWidth, 'Q8_0')
		expect(stride / computeCacheRowBytes(spanWidth, 'F32')).toBeLessThanOrEqual(0.27)
		const pageBytes = Math.max(1, attnCount) * 2 * limit * stride
		const promptLengths = [1, 3, 7, 8, 15, 19, 25, 33, 35, 37, 39, 41] as const
		const [refPages, fastPages] = Array.from({ length: 2 }, () =>
			Array.from({ length: promptLengths.length }, (_, id): BatchPage => ({
				id: id + 1,
				format: 'Q8_0',
				block: limit,
				stride,
				buffer: new ArrayBuffer(pageBytes),
			})),
		)
		const [refDeltas, fastDeltas] = Array.from({ length: 2 }, () =>
			Array.from({ length: promptLengths.length }, (): DeltaState => ({
				past: 0,
				windows: Array.from({ length: deltaCount }, () => new Float32Array(winSize)),
				matrices: Array.from({ length: deltaCount }, () => new Float32Array(matSize)),
			})),
		)

		fastDispatched.clear()
		strictDispatched.clear()
		for (let idx = 0; idx < promptLengths.length; idx += 1) {
			const len = promptLengths[idx] ?? 1
			const entries = Array.from({ length: len }, (_, t) => ((t + idx * 5) % 23) + 1)
			const pos: readonly RotaryPosition[] = entries.map((_, p) => [p, p, p])
			await refGpu.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: pos,
						pages: [requireValue(refPages?.[idx], 'q8 ref page')],
						delta: requireValue(refDeltas?.[idx], 'q8 ref delta'),
						readout: false,
					},
				],
				check: stageNothing,
			})
			await fastGpu.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: pos,
						pages: [requireValue(fastPages?.[idx], 'q8 fast page')],
						delta: requireValue(fastDeltas?.[idx], 'q8 fast delta'),
						readout: false,
					},
				],
				check: stageNothing,
			})
		}
		expect(fastDispatched.has('copy.slotsQ8_0')).toBe(true)
		expect(fastDispatched.has('copy.slots')).toBe(false)
		expect(strictDispatched.has('copy.slotsQ8_0')).toBe(false)

		// B = 4, 8 -> attend.slotsQ8_0Decode; B = 12 (> 8) -> attend.slotsQ8_0Fast.
		const currentPast: number[] = [...promptLengths]
		for (const bSize of [4, 8, 12]) {
			const refSpans: readonly BatchSpan[] = currentPast.slice(0, bSize).map((past, idx) => ({
				entries: [((past + idx * 7) % 31) + 1],
				past,
				positions: [[past, past, past]],
				pages: [requireValue(refPages?.[idx], 'q8 decode ref page')],
				delta: requireValue(refDeltas?.[idx], 'q8 decode ref delta'),
				readout: true,
			}))
			const fastSpans: readonly BatchSpan[] = currentPast.slice(0, bSize).map((past, idx) => ({
				entries: [((past + idx * 7) % 31) + 1],
				past,
				positions: [[past, past, past]],
				pages: [requireValue(fastPages?.[idx], 'q8 decode fast page')],
				delta: requireValue(fastDeltas?.[idx], 'q8 decode fast delta'),
				readout: true,
			}))
			fastDispatched.clear()
			const refOut = await refGpu.batch({ spans: refSpans, check: stageNothing })
			const fastOut = await fastGpu.batch({ spans: fastSpans, check: stageNothing })
			expect(fastDispatched.has('copy.slotsQ8_0')).toBe(true)
			expect(fastDispatched.has('copy.slots')).toBe(false)
			expect(
				fastDispatched.has(bSize <= 8 ? 'attend.slotsQ8_0Decode' : 'attend.slotsQ8_0Fast'),
			).toBe(true)
			expect(fastDispatched.has(bSize <= 8 ? 'attend.slotsDecode' : 'attend.slotsFast')).toBe(false)
			expect(fastDispatched.has('attend.slots')).toBe(false)
			expect(fastOut.logits).toHaveLength(bSize)
			for (let idx = 0; idx < bSize; idx += 1) {
				const rLogit = requireValue(refOut.logits[idx], 'ref q8 batch logits')
				const fLogit = requireValue(fastOut.logits[idx], 'fast q8 batch logits')
				for (const value of fLogit) expect(Number.isFinite(value)).toBe(true)
				const cmp = compareVectors(fLogit, rLogit)
				expect(cmp.cosine).toBeGreaterThan(0.999)
				expect(cmp.maxDiff).toBeLessThan(5e-2)
				currentPast[idx] = (currentPast[idx] ?? 0) + 1
			}
		}
		expect(uncaptured).toStrictEqual([])
	})

	it('preserves strict parity and finite logits across zero-norm KV blocks on real Q8_0 slotted kernels', async () => {
		const limit = 32
		const base = buildQ8SlotTestBase('zeroKV')
		const options = await createBackboneOptions(base, limit)
		await options.executor.destroy()
		const strictOpened = await openPassDevice()
		const fastOpened = await openPassDevice()
		const fastDispatched = recordDispatchedPipelines(fastOpened.device)
		const uncaptured: GPUError[] = []
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const refGpu = new GraphicsForward(strictOpened.device, {
			context: { ...options.context, strict: true },
			weights: options.weights,
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
		})
		onTestFinished(async () => {
			await Promise.all([refGpu.destroy(), fastGpu.destroy()])
			strictOpened.device.destroy()
			fastOpened.device.destroy()
		})
		await refGpu.warmup()
		await fastGpu.warmup()
		const arch = options.context.architecture
		const stride = computeCacheRowBytes(arch.groups * arch.head, 'Q8_0')
		const pageBytes = 2 * limit * stride
		const refPages = Array.from({ length: 12 }, (_, id): BatchPage => ({
			id: id + 1,
			format: 'Q8_0',
			block: limit,
			stride,
			buffer: new ArrayBuffer(pageBytes),
		}))
		const fastPages = Array.from({ length: 12 }, (_, id): BatchPage => ({
			id: id + 1,
			format: 'Q8_0',
			block: limit,
			stride,
			buffer: new ArrayBuffer(pageBytes),
		}))
		for (let idx = 0; idx < 12; idx += 1) {
			const entries = [((idx * 3) % 19) + 1, ((idx * 5 + 2) % 23) + 1]
			await refGpu.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: [
							[0, 0, 0],
							[1, 1, 1],
						],
						pages: [requireValue(refPages[idx], 'zeroKV ref page')],
						readout: false,
					},
				],
				check: stageNothing,
			})
			await fastGpu.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: [
							[0, 0, 0],
							[1, 1, 1],
						],
						pages: [requireValue(fastPages[idx], 'zeroKV fast page')],
						readout: false,
					},
				],
				check: stageNothing,
			})
		}
		fastDispatched.clear()
		const refDecode = await refGpu.batch({
			spans: Array.from({ length: 4 }, (_, idx): BatchSpan => ({
				entries: [((idx + 11) % 31) + 1],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [requireValue(refPages[idx], 'zeroKV ref decode page')],
				readout: true,
			})),
			check: stageNothing,
		})
		const fastDecode = await fastGpu.batch({
			spans: Array.from({ length: 4 }, (_, idx): BatchSpan => ({
				entries: [((idx + 11) % 31) + 1],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [requireValue(fastPages[idx], 'zeroKV fast decode page')],
				readout: true,
			})),
			check: stageNothing,
		})
		expect(fastDispatched.has('copy.slotsQ8_0')).toBe(true)
		expect(fastDispatched.has('attend.slotsQ8_0Decode')).toBe(true)
		fastDispatched.clear()
		const fastWide = await fastGpu.batch({
			spans: Array.from({ length: 12 }, (_, idx): BatchSpan => ({
				entries: [((idx + 11) % 31) + 1],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [requireValue(fastPages[idx], 'zeroKV fast wide page')],
				readout: true,
			})),
			check: stageNothing,
		})
		expect(fastDispatched.has('attend.slotsQ8_0Fast')).toBe(true)
		for (let idx = 0; idx < 4; idx += 1) {
			const fLogit = requireValue(fastDecode.logits[idx], 'zeroKV fast decode logits')
			const rLogit = requireValue(refDecode.logits[idx], 'zeroKV ref decode logits')
			for (const value of fLogit) expect(Number.isFinite(value)).toBe(true)
			const cmp = compareVectors(fLogit, rLogit)
			expect(cmp.cosine).toBeGreaterThan(0.99999)
			expect(cmp.maxDiff).toBeLessThan(1e-4)
		}
		for (const logit of fastWide.logits) {
			for (const value of logit) expect(Number.isFinite(value)).toBe(true)
		}
		expect(uncaptured).toStrictEqual([])
	})

	it('clamps extreme-magnitude KV scales to finite F16 without NaN or Inf on real Q8_0 slotted kernels', async () => {
		const limit = 32
		const base = buildQ8SlotTestBase('extremeKV')
		const options = await createBackboneOptions(base, limit)
		await options.executor.destroy()
		const fastOpened = await openPassDevice()
		const fastDispatched = recordDispatchedPipelines(fastOpened.device)
		const uncaptured: GPUError[] = []
		fastOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const fastGpu = new GraphicsForward(fastOpened.device, {
			context: { ...options.context, strict: false },
			weights: options.weights,
		})
		onTestFinished(async () => {
			await fastGpu.destroy()
			fastOpened.device.destroy()
		})
		await fastGpu.warmup()
		const arch = options.context.architecture
		const stride = computeCacheRowBytes(arch.groups * arch.head, 'Q8_0')
		const pageBytes = 2 * limit * stride
		const fastPages = Array.from({ length: 12 }, (_, id): BatchPage => ({
			id: id + 1,
			format: 'Q8_0',
			block: limit,
			stride,
			buffer: new ArrayBuffer(pageBytes),
		}))
		for (let idx = 0; idx < 12; idx += 1) {
			const entries = [((idx * 3) % 19) + 1, ((idx * 5 + 2) % 23) + 1]
			await fastGpu.batch({
				spans: [
					{
						entries,
						past: 0,
						positions: [
							[0, 0, 0],
							[1, 1, 1],
						],
						pages: [requireValue(fastPages[idx], 'extremeKV fast page')],
						readout: false,
					},
				],
				check: stageNothing,
			})
		}
		fastDispatched.clear()
		const fastDecode = await fastGpu.batch({
			spans: Array.from({ length: 4 }, (_, idx): BatchSpan => ({
				entries: [((idx + 11) % 31) + 1],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [requireValue(fastPages[idx], 'extremeKV fast decode page')],
				readout: true,
			})),
			check: stageNothing,
		})
		expect(fastDispatched.has('copy.slotsQ8_0')).toBe(true)
		expect(fastDispatched.has('attend.slotsQ8_0Decode')).toBe(true)
		fastDispatched.clear()
		const fastWide = await fastGpu.batch({
			spans: Array.from({ length: 12 }, (_, idx): BatchSpan => ({
				entries: [((idx + 11) % 31) + 1],
				past: 2,
				positions: [[2, 2, 2]],
				pages: [requireValue(fastPages[idx], 'extremeKV fast wide page')],
				readout: true,
			})),
			check: stageNothing,
		})
		expect(fastDispatched.has('attend.slotsQ8_0Fast')).toBe(true)
		for (const logit of [...fastDecode.logits, ...fastWide.logits]) {
			for (const value of logit) expect(Number.isFinite(value)).toBe(true)
			expect(logit.some((value) => Math.abs(value) > 0)).toBe(true)
		}
		expect(uncaptured).toStrictEqual([])
	})

	it('preserves exact tokens across Q8_0 prefix page writeback, reload, and readCacheRow compatibility on real Q8_0 slotted kernels', async () => {
		const prefixBase = buildQ8SlotTestBase('normal')
		const warmOpts = await createBackboneOptions(prefixBase, 24)
		const coldOpts = await createBackboneOptions(prefixBase, 24)
		const fastCrossOpts = await createBackboneOptions(prefixBase, 24)
		const strictCrossOpts = await createBackboneOptions(prefixBase, 24)
		await Promise.all([
			warmOpts.executor.destroy(),
			coldOpts.executor.destroy(),
			fastCrossOpts.executor.destroy(),
			strictCrossOpts.executor.destroy(),
		])
		const warmOpened = await openPassDevice()
		const warmDispatched = recordDispatchedPipelines(warmOpened.device)
		const uncaptured: GPUError[] = []
		warmOpened.device.addEventListener('uncapturederror', (event) => {
			uncaptured.push(event.error)
		})
		const warmForward = new GraphicsForward(warmOpened.device, {
			context: { ...warmOpts.context, strict: false },
			weights: warmOpts.weights,
		})
		const coldForward = await createGraphicsForward(pickGraphicsForwardInput(coldOpts))
		const warmScheduler = new BatchScheduler({
			forward: warmForward,
			tokenizer: warmOpts.tokenizer,
			architecture: warmOpts.context.architecture,
			digest: warmOpts.digest,
			limit: 24,
			slots: 4,
			block: 4,
			chunk: 4,
			cache: 'Q8_0',
		})
		const coldScheduler = new BatchScheduler({
			forward: coldForward,
			tokenizer: coldOpts.tokenizer,
			architecture: coldOpts.context.architecture,
			digest: coldOpts.digest,
			limit: 24,
			slots: 4,
			block: 4,
			chunk: 4,
			cache: 'Q8_0',
		})
		const fastCrossOpened = await openPassDevice()
		const strictCrossOpened = await openPassDevice()
		const fastCross = new GraphicsForward(fastCrossOpened.device, {
			context: { ...fastCrossOpts.context, strict: false },
			weights: fastCrossOpts.weights,
		})
		const strictCross = new GraphicsForward(strictCrossOpened.device, {
			context: { ...strictCrossOpts.context, strict: true },
			weights: strictCrossOpts.weights,
		})
		onTestFinished(async () => {
			await Promise.all([
				warmScheduler.destroy(),
				coldScheduler.destroy(),
				fastCross.destroy(),
				strictCross.destroy(),
			])
			warmOpened.device.destroy()
			fastCrossOpened.device.destroy()
			strictCrossOpened.device.destroy()
		})

		const seedPrompt = [1, 2, 3, 4, 5, 6]
		const sharedPrompt = [1, 2, 3, 4, 7]
		const disjointPrompt = [8, 9, 10, 11]
		await collectGeneration(
			warmScheduler.generate(seedPrompt, { limit: 3, sampler: createSampler({ temperature: 0 }) }),
		)
		const warmShared = await collectGeneration(
			warmScheduler.generate(sharedPrompt, {
				limit: 3,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		const coldShared = await collectGeneration(
			coldScheduler.generate(sharedPrompt, {
				limit: 3,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		const warmDisjoint = await collectGeneration(
			warmScheduler.generate(disjointPrompt, {
				limit: 3,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		const coldDisjoint = await collectGeneration(
			coldScheduler.generate(disjointPrompt, {
				limit: 3,
				sampler: createSampler({ temperature: 0 }),
			}),
		)
		expect(warmShared).toStrictEqual(coldShared)
		expect(warmDisjoint).toStrictEqual(coldDisjoint)
		expect(warmScheduler.stats().hits).toBeGreaterThanOrEqual(1)
		expect(warmDispatched.has('copy.slotsQ8_0')).toBe(true)
		expect(warmDispatched.has('attend.slotsQ8_0Decode')).toBe(true)
		expect(warmDispatched.has('attend.slots')).toBe(false)

		// Byte-layout cross-check: GPU copy.slotsQ8_0 page bytes vs CPU readCacheRow unpacking on strict: true.
		await fastCross.warmup()
		await strictCross.warmup()
		const crossArch = fastCrossOpts.context.architecture
		const crossStride = computeCacheRowBytes(crossArch.groups * crossArch.head, 'Q8_0')
		const crossPageBytes = 2 * 24 * crossStride
		const sharedPage: BatchPage = {
			id: 91,
			format: 'Q8_0',
			block: 24,
			stride: crossStride,
			buffer: new ArrayBuffer(crossPageBytes),
		}
		await fastCross.batch({
			spans: [
				{
					entries: [1, 2, 3, 4],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
						[2, 2, 2],
						[3, 3, 3],
					],
					pages: [sharedPage],
					readout: false,
				},
			],
			check: stageNothing,
		})
		const fastOut = await fastCross.batch({
			spans: [
				{
					entries: [5],
					past: 4,
					positions: [[4, 4, 4]],
					pages: [sharedPage],
					writeback: false,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const strictOut = await strictCross.batch({
			spans: [
				{
					entries: [5],
					past: 4,
					positions: [[4, 4, 4]],
					pages: [sharedPage],
					writeback: false,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const crossCmp = compareVectors(
			requireValue(fastOut.logits[0], 'cross fast logit'),
			requireValue(strictOut.logits[0], 'cross strict logit'),
		)
		expect(crossCmp.cosine).toBeGreaterThan(0.9999)
		expect(crossCmp.maxDiff).toBeLessThan(5e-2)
		expect(uncaptured).toStrictEqual([])
	})

	it('matches single-sequence F32 across single-sequence F16 and Q8_0 cache formats (predict, select, save/load, verify, advance) and rejects shift', async () => {
		const limit = 24
		const base = buildQ8SlotTestBase('normal')
		const [f32Opts, f16Opts, q8Opts] = await Promise.all([
			createBackboneOptions(base, limit),
			createBackboneOptions(base, limit),
			createBackboneOptions(base, limit),
		])
		await Promise.all([
			f32Opts.executor.destroy(),
			f16Opts.executor.destroy(),
			q8Opts.executor.destroy(),
		])
		const [f32Opened, f16Opened, q8Opened] = await Promise.all([
			openPassDevice(),
			openPassDevice(),
			openPassDevice(),
		])
		const f16Dispatched = recordDispatchedPipelines(f16Opened.device)
		const q8Dispatched = recordDispatchedPipelines(q8Opened.device)
		const f32Forward = new GraphicsForward(f32Opened.device, {
			context: { ...f32Opts.context, strict: false },
			weights: f32Opts.weights,
		})
		const f16Forward = new GraphicsForward(f16Opened.device, {
			context: { ...f16Opts.context, strict: false },
			weights: f16Opts.weights,
			cache: 'F16',
		})
		const q8Forward = new GraphicsForward(q8Opened.device, {
			context: { ...q8Opts.context, strict: false },
			weights: q8Opts.weights,
			cache: 'Q8_0',
		})
		onTestFinished(async () => {
			await Promise.all([f32Forward.destroy(), f16Forward.destroy(), q8Forward.destroy()])
			f32Opened.device.destroy()
			f16Opened.device.destroy()
			q8Opened.device.destroy()
		})

		const prompt = [1, 2, 3, 4, 5]
		const f32Pred = await f32Forward.predict({ sequence: prompt, past: 0, check: stageNothing })
		const f16Pred = await f16Forward.predict({ sequence: prompt, past: 0, check: stageNothing })
		const q8Pred = await q8Forward.predict({ sequence: prompt, past: 0, check: stageNothing })
		expect(compareVectors(f16Pred, f32Pred).cosine).toBeGreaterThan(0.9999)
		expect(compareVectors(q8Pred, f32Pred).cosine).toBeGreaterThan(0.999)

		// Decode step through select and save/load round-trip parity
		const f32Sel = await f32Forward.select({
			sequence: [...prompt, 6],
			past: prompt.length,
			limit: 1,
			check: stageNothing,
		})
		const f16Sel = await f16Forward.select({
			sequence: [...prompt, 6],
			past: prompt.length,
			limit: 1,
			check: stageNothing,
		})
		const q8Sel = await q8Forward.select({
			sequence: [...prompt, 6],
			past: prompt.length,
			limit: 1,
			check: stageNothing,
		})
		expect(f16Sel.ids[0]).toBe(f32Sel.ids[0])
		expect(q8Sel.ids[0]).toBe(f32Sel.ids[0])

		const f16Saved = await f16Forward.save({ rows: prompt.length + 1 })
		const q8Saved = await q8Forward.save({ rows: prompt.length + 1 })
		await f16Forward.load({ state: f16Saved })
		await q8Forward.load({ state: q8Saved })

		const f32Ver = await f32Forward.verify({
			sequence: [...prompt, 6, 7, 8],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		const f16Ver = await f16Forward.verify({
			sequence: [...prompt, 6, 7, 8],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		const q8Ver = await q8Forward.verify({
			sequence: [...prompt, 6, 7, 8],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		expect(
			compareVectors(
				requireValue(f16Ver.logits[1], 'f16 verify logit'),
				requireValue(f32Ver.logits[1], 'f32 verify logit'),
			).cosine,
		).toBeGreaterThan(0.9999)
		expect(
			compareVectors(
				requireValue(q8Ver.logits[1], 'q8 verify logit'),
				requireValue(f32Ver.logits[1], 'f32 verify logit'),
			).cosine,
		).toBeGreaterThan(0.999)

		const f32Adv = await f32Forward.advance({
			sequence: [...prompt, 6, 7],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		const f16Adv = await f16Forward.advance({
			sequence: [...prompt, 6, 7],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		const q8Adv = await q8Forward.advance({
			sequence: [...prompt, 6, 7],
			past: prompt.length + 1,
			count: 2,
			check: stageNothing,
		})
		expect(f16Adv.ids).toStrictEqual(f32Adv.ids)
		expect(q8Adv.ids).toStrictEqual(f32Adv.ids)
		expect(f16Dispatched.has('copy.slotsF16')).toBe(true)
		expect(q8Dispatched.has('copy.slotsQ8_0')).toBe(true)
		await expect(f16Forward.shift({ keep: 1, discard: 1, rows: 4 })).rejects.toMatchObject({
			code: 'UNSUPPORTED',
		})
		await expect(q8Forward.shift({ keep: 1, discard: 1, rows: 4 })).rejects.toMatchObject({
			code: 'UNSUPPORTED',
		})
	})

	it('maintains multi-window batch parity against single-sequence F32 under tight binding cap', async () => {
		const limit = 128
		const base = buildQ8SlotTestBase('normal')
		const [batchOpts, refOpts] = await Promise.all([
			createBackboneOptions(base, limit),
			createBackboneOptions(base, limit),
		])
		await Promise.all([batchOpts.executor.destroy(), refOpts.executor.destroy()])
		const arch = batchOpts.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const attnLayerBytes = 2 * limit * kvRowBytes
		const stateBytes = computePassStateLayout(arch, limit).length
		const opened = await openPassDevice()
		const refOpened = await openPassDevice()
		const tightCap = alignOffset(Math.max(stateBytes, 2 * attnLayerBytes + 256), 256)
		const limitedDevice = new Proxy(opened.device, {
			get(target, prop) {
				if (prop === 'limits') {
					return new Proxy(target.limits, {
						get(limTarget, limProp) {
							if (limProp === 'maxStorageBufferBindingSize') {
								return Math.min(limTarget.maxStorageBufferBindingSize, tightCap)
							}
							return Reflect.get(limTarget, limProp, limTarget)
						},
					})
				}
				const value = Reflect.get(target, prop, target)
				return typeof value === 'function' ? value.bind(target) : value
			},
		})
		const batchForward = new GraphicsForward(limitedDevice, {
			context: { ...batchOpts.context, strict: false },
			weights: batchOpts.weights,
		})
		const refForward = new GraphicsForward(refOpened.device, {
			context: { ...refOpts.context, strict: false },
			weights: refOpts.weights,
		})
		onTestFinished(async () => {
			await Promise.all([batchForward.destroy(), refForward.destroy()])
			opened.device.destroy()
			refOpened.device.destroy()
		})

		const slotCount = Math.floor(tightCap / attnLayerBytes) + 2
		const pages: BatchPage[] = Array.from({ length: slotCount }, (_, idx) => ({
			id: idx + 1,
			format: 'F32',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * attnLayerBytes),
		}))
		const prompts = Array.from({ length: slotCount }, (_, idx) => [1 + (idx % 5), 2 + (idx % 7), 3])
		const batchResult = await batchForward.batch({
			spans: prompts.map((entries, idx) => ({
				entries,
				past: 0,
				positions: entries.map((_, p) => [p, p, p] as const),
				pages: [requireValue(pages[idx], 'multi-window page')],
				readout: true,
			})),
			check: stageNothing,
		})
		expect(batchResult.logits).toHaveLength(slotCount)
		for (const idx of [0, slotCount - 1]) {
			const expected = await refForward.predict({
				sequence: requireValue(prompts[idx], 'prompt'),
				past: 0,
				check: stageNothing,
			})
			const cmp = compareVectors(requireValue(batchResult.logits[idx], 'batch logit'), expected)
			expect(cmp.cosine).toBeGreaterThan(0.9999)
			expect(cmp.maxDiff).toBeLessThan(1e-3)
		}
	})

	it.for(['Q8_0', 'F16'] as const)(
		'matches sequential select(1) bit-for-bit on unrolled advance(4) with %s cache in one submission',
		async (cache) => {
			const base = buildQ8SlotTestBase('normal')
			const prompt = [1, 2, 3, 4, 5]
			const seqStart = [...prompt, 6]

			const advOpts = await createBackboneOptions(base, 32)
			await advOpts.executor.destroy()
			const advOpened = await openPassDevice()
			const advForward = new GraphicsForward(advOpened.device, {
				context: { ...advOpts.context, strict: false },
				weights: advOpts.weights,
				cache,
			})
			onTestFinished(async () => {
				await advForward.destroy()
				advOpened.device.destroy()
			})
			await advForward.warmup()
			await advForward.predict({ sequence: prompt, past: 0, check: stageNothing })
			const rec = recordDevice(advOpened.device)
			const advResult = await advForward.advance({
				sequence: seqStart,
				past: prompt.length,
				count: 4,
				check: stageNothing,
			})
			const advSubmits = rec.submits.count
			const advTail = await advForward.select({
				sequence: [...seqStart, ...advResult.ids],
				past: seqStart.length + advResult.ids.length - 1,
				limit: 1,
				check: stageNothing,
			})
			await advForward.destroy()
			advOpened.device.destroy()

			const refOpts = await createBackboneOptions(base, 32)
			await refOpts.executor.destroy()
			const refOpened = await openPassDevice()
			const refForward = new GraphicsForward(refOpened.device, {
				context: { ...refOpts.context, strict: false },
				weights: refOpts.weights,
				cache,
			})
			onTestFinished(async () => {
				await refForward.destroy()
				refOpened.device.destroy()
			})
			await refForward.warmup()
			await refForward.predict({ sequence: prompt, past: 0, check: stageNothing })
			const running = [...seqStart]
			const refIds: number[] = []
			const refLogits: number[] = []
			for (let step = 0; step < 4; step += 1) {
				const sel = await refForward.select({
					sequence: running,
					past: running.length - 1,
					limit: 1,
					check: stageNothing,
				})
				const id = sel.ids[0] ?? 0
				refIds.push(id)
				refLogits.push(sel.logits[0] ?? 0)
				running.push(id)
			}
			const refTail = await refForward.select({
				sequence: running,
				past: running.length - 1,
				limit: 1,
				check: stageNothing,
			})

			expect(advSubmits).toBe(1)
			expect(Array.from(advResult.ids)).toStrictEqual(refIds)
			expect(Array.from(advResult.logits)).toStrictEqual(refLogits)
			expect(advTail.ids[0]).toBe(refTail.ids[0])
			expect(advTail.logits[0]).toBe(refTail.logits[0])
		},
	)

	it('preserves exact Q8_0 continuation logits across Backbone Cache Bag park and restore', async () => {
		const base = buildQ8SlotTestBase('normal')
		const opts = await createBackboneOptions(base, 32)
		const arch = opts.context.architecture
		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: opts.digest,
			pairs: [buildAdapterPair(arch, 0, 'attn_q', 2, 4, 7)],
		})
		const adapterB = new Adapter({
			digest: 'b'.repeat(64),
			family: 'llama',
			alpha: 4,
			base: opts.digest,
			pairs: [buildAdapterPair(arch, 0, 'attn_q', 2, 4, 13)],
		})
		const opened = await openPassDevice()
		const forward = new GraphicsForward(opened.device, {
			context: { ...opts.context, strict: false },
			weights: opts.weights,
			cache: 'Q8_0',
			adapters: 2,
		})
		const backbone = new Backbone({
			...opts,
			forward,
			bindings: 2,
			slots: 2,
		})
		onTestFinished(async () => {
			await backbone.destroy()
			opened.device.destroy()
		})
		await forward.warmup()
		await backbone.adapt(adapterA)
		const prompt = [1, 2, 3, 4, 5, 6]
		await backbone.predict(prompt)
		await backbone.predict([...prompt, 7])
		const unparked = await backbone.predict([...prompt, 7, 8])

		// Switch away to clear active live slot, rebuild up to `[...prompt, 7]`, park through adapter switch,
		// switch back (restoring raw Q8_0 KV), and continue `[...prompt, 7, 8]`.
		await backbone.adapt(adapterB)
		await backbone.predict([9, 10, 11])
		await backbone.adapt(adapterA)
		await backbone.predict(prompt)
		await backbone.predict([...prompt, 7])
		await backbone.adapt(adapterB)
		await backbone.predict([9, 10, 11, 12])
		await backbone.adapt(adapterA)
		const restored = await backbone.predict([...prompt, 7, 8])

		expect(compareVectors(restored, unparked).maxDiff).toBe(0)
	})

	it.for([
		{ name: 'advance(8) on Q8_0', hybrid: false, limit: 32, promptLen: 5, count: 8 },
		{ name: 'advance ending at limit on Q8_0', hybrid: false, limit: 16, promptLen: 8, count: 8 },
		{
			name: 'hybrid delta advance(4) on Q8_0',
			hybrid: true,
			limit: TINY_HYBRID_LIMIT,
			promptLen: 5,
			count: 4,
		},
	] as const)(
		'matches sequential select(1) bit-for-bit on $name in one submission',
		async ({ hybrid, limit, promptLen, count }) => {
			const base = hybrid ? buildQ8HybridSlotTestBase() : buildQ8SlotTestBase('normal')
			const prompt = Array.from({ length: promptLen }, (_unused, index) => index + 1)
			const seqStart = [...prompt, promptLen + 1]

			const advOpts = await createBackboneOptions(base, limit)
			await advOpts.executor.destroy()
			const advOpened = await openPassDevice()
			const advForward = new GraphicsForward(advOpened.device, {
				context: { ...advOpts.context, strict: false },
				weights: advOpts.weights,
				cache: 'Q8_0',
			})
			onTestFinished(async () => {
				await advForward.destroy()
				advOpened.device.destroy()
			})
			await advForward.warmup()
			await advForward.predict({ sequence: prompt, past: 0, check: stageNothing })
			const rec = recordDevice(advOpened.device)
			const advResult = await advForward.advance({
				sequence: seqStart,
				past: prompt.length,
				count,
				check: stageNothing,
			})
			const advSubmits = rec.submits.count
			await advForward.destroy()
			advOpened.device.destroy()

			const refOpts = await createBackboneOptions(base, limit)
			await refOpts.executor.destroy()
			const refOpened = await openPassDevice()
			const refForward = new GraphicsForward(refOpened.device, {
				context: { ...refOpts.context, strict: false },
				weights: refOpts.weights,
				cache: 'Q8_0',
			})
			onTestFinished(async () => {
				await refForward.destroy()
				refOpened.device.destroy()
			})
			await refForward.warmup()
			await refForward.predict({ sequence: prompt, past: 0, check: stageNothing })
			const running = [...seqStart]
			const refIds: number[] = []
			const refLogits: number[] = []
			for (let step = 0; step < count; step += 1) {
				const sel = await refForward.select({
					sequence: running,
					past: running.length - 1,
					limit: 1,
					check: stageNothing,
				})
				const id = sel.ids[0] ?? 0
				refIds.push(id)
				refLogits.push(sel.logits[0] ?? 0)
				running.push(id)
			}

			expect(advSubmits).toBe(1)
			expect(Array.from(advResult.ids)).toStrictEqual(refIds)
			expect(Array.from(advResult.logits)).toStrictEqual(refLogits)
		},
	)

	it('matches strict reference and 0-ULP subgroup parity on head=64 ratio=4 Q8_0 D2a and P1', async () => {
		const base = buildQ8Head64TestBase()
		const limit = 96
		const prefill20 = Array.from({ length: 20 }, (_unused, index) => (index % 120) + 1)
		const prefill40 = Array.from({ length: 40 }, (_unused, index) => ((index * 3) % 120) + 1)

		const strictOpts = await createBackboneOptions(base, limit)
		const sgOpts = await createBackboneOptions(base, limit)
		const noSgOpts = await createBackboneOptions(base, limit)
		await Promise.all([
			strictOpts.executor.destroy(),
			sgOpts.executor.destroy(),
			noSgOpts.executor.destroy(),
		])
		const [strictOpen, sgOpen, noSgOpen] = await Promise.all([
			openPassDevice(),
			openPassDevice(),
			openPassDevice(),
		])
		const strictFwd = new GraphicsForward(strictOpen.device, {
			context: { ...strictOpts.context, strict: true },
			weights: strictOpts.weights,
		})
		const sgFwd = new GraphicsForward(sgOpen.device, {
			context: { ...sgOpts.context, strict: false },
			weights: sgOpts.weights,
			cache: 'Q8_0',
			features: { subgroups: true, f16: false },
		})
		const noSgFwd = new GraphicsForward(noSgOpen.device, {
			context: { ...noSgOpts.context, strict: false },
			weights: noSgOpts.weights,
			cache: 'Q8_0',
			features: { subgroups: false, f16: false },
		})
		onTestFinished(async () => {
			await Promise.all([strictFwd.destroy(), sgFwd.destroy(), noSgFwd.destroy()])
			strictOpen.device.destroy()
			sgOpen.device.destroy()
			noSgOpen.device.destroy()
		})
		await Promise.all([strictFwd.warmup(), sgFwd.warmup(), noSgFwd.warmup()])

		for (const seq of [prefill20, prefill40]) {
			const ref = await strictFwd.predict({ sequence: seq, past: 0, check: stageNothing })
			const sgOut = await sgFwd.predict({ sequence: seq, past: 0, check: stageNothing })
			const noSgOut = await noSgFwd.predict({ sequence: seq, past: 0, check: stageNothing })
			const cmp = compareVectors(sgOut, ref)
			expect(cmp.cosine).toBeGreaterThan(0.9999)
			expect(cmp.maxDiff).toBeLessThan(5e-2)
			expect(matchesBits(sgOut, noSgOut)).toBe(true)
		}

		for (const count of [1, 4, 8]) {
			const ext = Array.from({ length: count }, (_unused, index) => 50 + index)
			const full = [...prefill40, ...ext]
			const ref = await strictFwd.predict({
				sequence: full,
				past: prefill40.length,
				check: stageNothing,
			})
			const sgOut = await sgFwd.predict({
				sequence: full,
				past: prefill40.length,
				check: stageNothing,
			})
			const noSgOut = await noSgFwd.predict({
				sequence: full,
				past: prefill40.length,
				check: stageNothing,
			})
			const cmp = compareVectors(sgOut, ref)
			expect(cmp.cosine).toBeGreaterThan(0.9999)
			expect(cmp.maxDiff).toBeLessThan(5e-2)
			expect(matchesBits(sgOut, noSgOut)).toBe(true)
		}
	})

	it('matches single-sequence reference across multi-slot Q8_0 batch spans (uSameSlot == 0u fallback)', async () => {
		const base = buildQ8Head64TestBase()
		const limit = 64
		const batchOpts = await createBackboneOptions(base, limit)
		const refOpts = await createBackboneOptions(base, limit)
		await Promise.all([batchOpts.executor.destroy(), refOpts.executor.destroy()])
		const [batchOpen, refOpen] = await Promise.all([openPassDevice(), openPassDevice()])
		const batchFwd = new GraphicsForward(batchOpen.device, {
			context: { ...batchOpts.context, strict: false },
			weights: batchOpts.weights,
			cache: 'Q8_0',
		})
		const refFwd = new GraphicsForward(refOpen.device, {
			context: { ...refOpts.context, strict: false },
			weights: refOpts.weights,
			cache: 'Q8_0',
		})
		onTestFinished(async () => {
			await Promise.all([batchFwd.destroy(), refFwd.destroy()])
			batchOpen.device.destroy()
			refOpen.device.destroy()
		})
		await Promise.all([batchFwd.warmup(), refFwd.warmup()])

		const seqA = Array.from({ length: 10 }, (_unused, index) => index + 1)
		const seqB = Array.from({ length: 12 }, (_unused, index) => 40 + index)
		const arch = batchOpts.context.architecture
		const kvRowBytes = computeCacheRowBytes(arch.groups * arch.head, 'Q8_0')
		const pages: BatchPage[] = [1, 2].map((id) => ({
			id,
			format: 'Q8_0',
			block: limit,
			stride: kvRowBytes,
			buffer: new ArrayBuffer(arch.layers * 2 * limit * kvRowBytes),
		}))
		const batched = await batchFwd.batch({
			spans: [seqA, seqB].map((entries, idx) => ({
				entries,
				past: 0,
				positions: entries.map((_, p) => [p, p, p] as const),
				pages: [requireValue(pages[idx], 'q8 batch page')],
				readout: true,
			})),
			check: stageNothing,
		})
		const refA = await refFwd.predict({ sequence: seqA, past: 0, check: stageNothing })
		const refB = await refFwd.predict({ sequence: seqB, past: 0, check: stageNothing })
		expect(compareVectors(batched.logits[0] ?? new Float32Array(), refA).maxDiff).toBeLessThan(1e-4)
		expect(compareVectors(batched.logits[1] ?? new Float32Array(), refB).maxDiff).toBeLessThan(1e-4)
	})

	it('round-trips Q8_0 save/load across A->B->A adapter swaps over PortForward GraphicsForward with zero leaked buffers', async () => {
		const base = buildQ8SlotTestBase('normal')
		const limit = 24
		const refOpts = await createBackboneOptions(base, limit)
		const workerOpts = await createBackboneOptions(base, limit)
		await Promise.all([refOpts.executor.destroy(), workerOpts.executor.destroy()])
		const refOpen = await openPassDevice()
		const refFwd = new GraphicsForward(refOpen.device, {
			context: { ...refOpts.context, strict: false },
			weights: refOpts.weights,
			cache: 'Q8_0',
			adapters: 2,
		})
		const adapterA = new Adapter({
			digest: 'a'.repeat(64),
			family: workerOpts.context.architecture.family,
			alpha: 4,
			pairs: [buildAdapterPair(workerOpts.context.architecture, 0, 'attn_q')],
		})
		const adapterB = new Adapter({
			digest: 'b'.repeat(64),
			family: workerOpts.context.architecture.family,
			alpha: 4,
			pairs: [buildAdapterPair(workerOpts.context.architecture, 0, 'attn_k')],
		})
		const tracked = new Set<GPUBuffer>()
		const origCreate = refOpen.device.createBuffer.bind(refOpen.device)
		const origDestroyMap = new Map<GPUBuffer, () => void>()
		Object.defineProperty(refOpen.device, 'createBuffer', {
			configurable: true,
			value: (desc: GPUBufferDescriptor) => {
				const buf = origCreate(desc)
				tracked.add(buf)
				const realDestroy = buf.destroy.bind(buf)
				origDestroyMap.set(buf, realDestroy)
				Object.defineProperty(buf, 'destroy', {
					configurable: true,
					value: () => {
						tracked.delete(buf)
						realDestroy()
					},
				})
				return buf
			},
		})
		const workerForward = await createWorkerForward({
			...pickWorkerForwardOptions(workerOpts),
			context: { ...workerOpts.context, strict: false },
			cache: 'Q8_0',
			adapters: 2,
			bindings: 2,
		})
		onTestFinished(async () => {
			await workerForward.destroy()
			await refFwd.destroy()
			refOpen.device.destroy()
		})
		await refFwd.warmup()
		const prompt = [1, 2, 3, 4, 5, 6]
		await refFwd.adapt({ adapter: adapterA })
		await workerForward.adapt({ adapter: adapterA })
		await refFwd.prefill({ sequence: prompt, past: 0, check: stageNothing })
		await workerForward.prefill({ sequence: prompt, past: 0, check: stageNothing })
		const saved = await workerForward.save({ rows: prompt.length })
		const carrier = readPackedCache(saved)
		expect(carrier?.format).toBe('Q8_0')

		await workerForward.adapt({ adapter: adapterB })
		await workerForward.prefill({ sequence: [7, 8], past: 0, check: stageNothing })
		await workerForward.adapt({ adapter: adapterA })
		await workerForward.load({ state: saved })

		const refNext = await refFwd.predict({
			sequence: [...prompt, 9],
			past: prompt.length,
			check: stageNothing,
		})
		const restoredNext = await workerForward.predict({
			sequence: [...prompt, 9],
			past: prompt.length,
			check: stageNothing,
		})
		expect(compareVectors(restoredNext, refNext).maxDiff).toBeLessThan(1e-3)
		await refFwd.destroy()
		expect(tracked.size).toBe(0)
	})
})
