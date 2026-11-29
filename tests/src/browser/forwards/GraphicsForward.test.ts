import type { ImageEmbedding } from '@src/core'
import { createRecorder } from '@orkestrel/test'
import { Backbone, checkSignal, isLearnError } from '@src/core'
import { createGraphicsForward, GraphicsForward } from '@src/browser'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	checkPassOutput,
	createBackboneOptions,
	createScriptedDrafter,
	PASS_BLOCK_TOKENS,
} from '../../../setup.js'
import {
	buildEmbedForwardCase,
	buildPredictForwardCase,
	FORWARD_CASES,
	FORWARD_PREDICT_CASES,
} from '../../../setupBrowser.js'

// Every case runs on this page's default WebGPU adapter, against the strict CPU forward on the same
// weights, each bound fixed from the block bound before any device ran.
const SHIFTED = [...PASS_BLOCK_TOKENS.slice(1), ...PASS_BLOCK_TOKENS.slice(0, 1)]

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

	it('calls its check once before the submission and once after the readback, for each command', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const forward = await createGraphicsForward(options)
		onTestFinished(() => forward.destroy())
		const checks = createRecorder<readonly []>()
		await forward.embed({ tokens: PASS_BLOCK_TOKENS, depth: 1, check: checks.handler })
		expect(checks.count).toBe(2)
		await forward.predict({ sequence: PASS_BLOCK_TOKENS, past: 0, check: checks.handler })
		expect(checks.count).toBe(4)
	})

	it('rejects with the throw of a check before the submission and of one after the readback', async () => {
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
