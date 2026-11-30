import type { ImageEmbedding } from '@src/core'
import { createRecorder } from '@orkestrel/test'
import { Backbone, checkSignal, isLearnError } from '@src/core'
import { createGraphicsForward, FORWARD_CHUNK, GraphicsForward, PASS_USAGE } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	checkPassOutput,
	createBackboneOptions,
	createScriptedDrafter,
	matchesBits,
	PASS_BLOCK_TOKENS,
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
		await expect(forward.destroy()).resolves.toBeUndefined()
	})
})
