import type { ImageEmbedding } from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { Adapter, Backbone, checkSignal, isLearnError } from '@src/core'
import { createGraphicsForward, FORWARD_CHUNK, GraphicsForward, PASS_USAGE } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildTinyBase,
	buildTinyHybridBase,
	checkPassOutput,
	createBackboneOptions,
	createScriptedDrafter,
	matchesBits,
	PASS_BLOCK_TOKENS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'
import {
	buildEmbedForwardCase,
	buildPredictForwardCase,
	FORWARD_CASES,
	FORWARD_PREDICT_CASES,
	openPassDevice,
	recordDevice,
} from '../../../setupBrowser.js'

// Every case runs on this page's default WebGPU adapter, against the strict CPU forward on the same
// weights, each bound fixed from the block bound before any device ran.
const SHIFTED = [...PASS_BLOCK_TOKENS.slice(1), ...PASS_BLOCK_TOKENS.slice(0, 1)]

// Twelve rows, the tiny Llama base's limit: one pass of them takes the multiply's `tile` entry, and
// passes of 4 or of 5, 5, and 2 rows take its `decode` entry.
const ROWS = [...PASS_BLOCK_TOKENS, ...PASS_BLOCK_TOKENS.slice(0, 5)]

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
			const forward = await createGraphicsForward(options)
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
			const forward = await createGraphicsForward(options)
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

	it('calls its check before its one pass of rows and once after the readback at the default chunk, for each command', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(options)
		onTestFinished(() => forward.destroy())
		const checks = createRecorder<readonly []>()
		await forward.embed({ tokens: ROWS, depth: 1, check: checks.handler })
		expect(checks.count).toBe(2)
		await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
		expect(checks.count).toBe(4)
	})

	it.for([
		[4, 4],
		[5, 4],
		[12, 2],
	] as const)(
		'calls its check before each pass of a 12-row prompt at chunk %s and once after the readback, %s times',
		async ([chunk, calls]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const forward = await createGraphicsForward({ ...options, chunk })
			onTestFinished(() => forward.destroy())
			const checks = createRecorder<readonly []>()
			await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
			expect(checks.count).toBe(calls)
		},
	)

	it.for([
		[FORWARD_CHUNK, 1, 1, 1],
		[12, 3, 1, 3],
		[5, 8, 1, 3],
		[4, 9, 1, 3],
	] as const)(
		'submits at chunk %s a 12-row prompt in %s submissions, a one-row step in %s, and an embed in %s',
		async ([chunk, prompt, step, embed]) => {
			const options = await createBackboneOptions(buildTinyBase(), 12)
			await options.executor.destroy()
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, { ...options, chunk })
			onTestFinished(() => forward.destroy())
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
	it('calls its check before each of the four passes of a 12-row prompt at chunk 6 and taper 6, and once after the readback', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward({ ...options, chunk: 6, taper: 6 })
		onTestFinished(() => forward.destroy())
		const checks = createRecorder<readonly []>()
		await forward.predict({ sequence: ROWS, past: 0, check: checks.handler })
		expect(checks.count).toBe(5)
	})

	it('submits at chunk 6 and taper 6 a 12-row prompt in 7 submissions, a one-row step in 1, and an embed in 3', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { device } = await openPassDevice()
		const forward = new GraphicsForward(device, { ...options, chunk: 6, taper: 6 })
		onTestFinished(() => forward.destroy())
		const { submits } = recordDevice(device)
		await forward.predict({ sequence: ROWS, past: 0, check: () => undefined })
		expect(submits.count).toBe(7)
		await forward.predict({ sequence: ROWS, past: ROWS.length - 1, check: () => undefined })
		expect(submits.count).toBe(8)
		await forward.embed({ tokens: ROWS, depth: 3, check: () => undefined })
		expect(submits.count).toBe(11)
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
		const forward = await createGraphicsForward(options)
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
		'rejects %s at the check before its second pass of rows with ABORT, its first pass alone submitted, then predicts within bound from row 0',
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
			const forward = new GraphicsForward(device, { ...options, chunk: 4 })
			onTestFinished(() => forward.destroy())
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
			expect(submits.count).toBe(options.context.architecture.layers)
			// The command opened two error scopes and closed both, and created a uniform buffer for each
			// of its three passes of rows and one staging buffer.
			expect([pushes.count, pops.count]).toStrictEqual([2, 2])
			const created = buffers.calls.map(([buffer]) => buffer)
			expect(created).toHaveLength(4)
			// A write to a destroyed buffer is a validation error, and to a live one is none.
			const live = device.createBuffer({ size: 16, usage: PASS_USAGE.destination })
			onTestFinished(() => live.destroy())
			const writes = await Promise.all(
				[...created, live].map(async (buffer) => {
					device.pushErrorScope('validation')
					device.queue.writeBuffer(buffer, 0, new Uint32Array(4))
					return device.popErrorScope()
				}),
			)
			expect(writes.map((error) => error === null)).toStrictEqual([
				false,
				false,
				false,
				false,
				true,
			])
			const check = checkPassOutput(
				kase,
				await forward.predict({ sequence: ROWS, past: 0, check: () => undefined }),
			)
			expect(check.refusal).toBeUndefined()
			expect(check.ratio, `${name}: logit ${check.worst}`).toBeLessThanOrEqual(1)
		},
	)

	it.for(FORWARD_CASES)(
		'leaves a backbone over %s claiming no row an aborted pass wrote, so its next predict lands within bound',
		async ([name, base, limit]) => {
			const { kase } = await buildPredictForwardCase(name, base(), limit, ROWS, ROWS.length, 0)
			const options = await createBackboneOptions(base(), limit)
			const { device } = await openPassDevice()
			const forward = new GraphicsForward(device, { ...options, chunk: 4 })
			const backbone = new Backbone({ ...options, forward })
			onTestFinished(() => backbone.destroy())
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
		const forward = new GraphicsForward(device, options)
		onTestFinished(() => forward.destroy())
		const refusal = await forward
			.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: () => device.destroy() })
			.catch((caught: unknown) => caught)
		const lost = await device.lost
		expect(isLearnError(refusal)).toBe(true)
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
			const forward = new GraphicsForward(device, { ...options, chunk: 4 })
			onTestFinished(() => forward.destroy())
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
							device.createBuffer({ size: 16, usage: PASS_USAGE.read | PASS_USAGE.uniform })
						}
					},
				})
				.catch((caught: unknown) => caught)
			expect(isLearnError(refusal)).toBe(true)
			expect(refusal).toMatchObject({ code: 'DEVICE', context: { passes: expect.any(Number) } })
			expect(refusal).not.toHaveProperty('context.lost')
			expect(refusal).not.toHaveProperty('message', expect.stringContaining('the device was lost'))
		},
	)

	it('refuses a taper that is no positive integer with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		await expect(createGraphicsForward({ ...options, taper: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { taper: 0 },
		})
		await expect(createGraphicsForward({ ...options, taper: 1.5 })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { taper: 1.5 },
		})
	})

	it('refuses a chunk that is no positive integer with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		await expect(createGraphicsForward({ ...options, chunk: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { chunk: 0 },
		})
		await expect(createGraphicsForward({ ...options, chunk: 1.5 })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { chunk: 1.5 },
		})
	})

	it('refuses a predict with no row after past with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(options)
		onTestFinished(() => forward.destroy())
		await expect(
			forward.predict({ sequence: ROWS, past: ROWS.length, check: () => undefined }),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { past: 12, rows: 12 } })
	})

	it('refuses a sequence that holds an image embedding with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(options)
		onTestFinished(() => forward.destroy())
		const { dimension } = options.context.architecture
		const image: ImageEmbedding = {
			grid: { width: 28, height: 28, columns: 1, rows: 1 },
			values: new Float32Array(dimension),
			digest: '0'.repeat(64),
		}
		const refusal = await forward
			.predict({ sequence: [3, image, 5], past: 0, check: () => undefined })
			.catch((caught: unknown) => caught)
		expect(isLearnError(refusal)).toBe(true)
		expect(refusal).toMatchObject({ code: 'ARGUMENT', context: { images: 1 } })
	})

	it('runs no rounds, so a backbone over it refuses verify and a drafted generation with UNSUPPORTED', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		const forward = await createGraphicsForward(options)
		expect(forward).toBeInstanceOf(GraphicsForward)
		expect([forward.verify, forward.prefill, forward.restore]).toStrictEqual([
			undefined,
			undefined,
			undefined,
		])
		const backbone = new Backbone({ ...options, forward })
		onTestFinished(() => backbone.destroy())
		await expect(backbone.verify(PASS_BLOCK_TOKENS, 1)).rejects.toMatchObject({
			code: 'UNSUPPORTED',
			message: expect.stringContaining('verify'),
		})
		const { drafter, proposals } = createScriptedDrafter(backbone.digest, 2, [])
		await expect(backbone.generate(PASS_BLOCK_TOKENS, { drafter }).next()).rejects.toMatchObject({
			code: 'UNSUPPORTED',
		})
		expect(proposals.count).toBe(0)
		const logits = await backbone.predict(PASS_BLOCK_TOKENS)
		expect(logits.length).toBe(options.context.architecture.vocabulary)
	})

	it('refuses every command after destroy with DESTROYED, and a second destroy does nothing', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(options)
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
		const forward = new GraphicsForward(device, options)
		onTestFinished(() => forward.destroy())

		const baseLogits = await forward.predict({
			sequence: PASS_BLOCK_TOKENS,
			past: 0,
			check: () => undefined,
		})
		const record = recordDevice(device)

		// Attach adapter A: creates and writes buffer 2 once.
		await forward.adapt({ adapter: adapterA })
		expect(record.buffers.count).toBe(1)
		expect(record.writes.count).toBe(1)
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

	it('refuses invalid initial options.adapter in constructor with ARGUMENT or BINDING', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const mismatched = new Adapter({
			digest: '6'.repeat(64),
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 306)],
		})
		await expect(createGraphicsForward({ ...options, adapter: mismatched })).rejects.toMatchObject({
			code: 'BINDING',
		})
	})
})
