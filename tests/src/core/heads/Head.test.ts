import { CompactHead, createCompactHead } from '@orkestrel/reason'
import { captureError } from '@orkestrel/test'
import { Head, InferError } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildHeadFixture,
	computeReferenceDistribution,
	JUDGE_QUESTIONS,
	TINY_ARCHITECTURE,
} from '../../../setup.js'

const DIGEST = 'e'.repeat(64)
const FEATURE = Float32Array.from({ length: TINY_ARCHITECTURE.dimension }, (_, lane) =>
	Math.sin(lane + 1),
)

describe('Head', () => {
	it('predicts the calibrated softmax of an independent formulation within 1e-12, in both modes', async () => {
		for (const question of Object.values(JUDGE_QUESTIONS)) {
			const fixture = await buildHeadFixture(question, 'a'.repeat(64), 2, 5)
			const reference = computeReferenceDistribution(
				fixture.weights,
				fixture.record.calibration,
				FEATURE,
			)
			for (const strict of [true, false]) {
				const probabilities = new Head({
					digest: DIGEST,
					record: fixture.record,
					weights: fixture.weights,
					strict,
				}).predict(FEATURE)
				expect(probabilities).toHaveLength(fixture.record.labels.length)
				expect(
					probabilities.every((value, index) => Math.abs(value - (reference[index] ?? 0)) < 1e-12),
				).toBe(true)
				expect(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1)).toBeLessThan(
					1e-12,
				)
			}
		}
	})

	it('divides by the temperature and adds the calibration bias, and an identity calibration differs', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.choice, 'a'.repeat(64), 2, 5)
		const options = {
			digest: DIGEST,
			record: fixture.record,
			weights: fixture.weights,
			strict: false,
		}
		const calibrated = new Head(options).predict(FEATURE)
		const identity = { temperature: 1, bias: [0, 0, 0] }
		const plain = new Head({
			...options,
			record: { ...fixture.record, calibration: identity },
		}).predict(FEATURE)
		const hot = new Head({
			...options,
			record: {
				...fixture.record,
				calibration: { temperature: 1e9, bias: [0, Math.log(2), Math.log(3)] },
			},
		}).predict(FEATURE)
		const expected = computeReferenceDistribution(fixture.weights, identity, FEATURE)
		expect(plain.every((value, index) => Math.abs(value - (expected[index] ?? 0)) < 1e-12)).toBe(
			true,
		)
		expect(calibrated.some((value, index) => Math.abs(value - (plain[index] ?? 0)) > 1e-3)).toBe(
			true,
		)
		expect(hot.every((value, index) => Math.abs(value - (index + 1) / 6) < 1e-6)).toBe(true)
	})

	it('owns copies of its weights, so a later change to the caller arrays changes nothing', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.noul, 'a'.repeat(64), 1, 9)
		const matrix = fixture.weights.matrix.slice()
		const head = new Head({
			digest: DIGEST,
			record: fixture.record,
			weights: { ...fixture.weights, matrix },
			strict: true,
		})
		const before = head.predict(FEATURE)
		matrix.fill(0)
		expect(head.predict(FEATURE)).toStrictEqual(before)
		expect(head.digest).toBe(DIGEST)
		expect(head.record).toEqual(fixture.record)
	})

	it('refuses a feature of another width or with a value that is not finite with ARGUMENT', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.score, 'a'.repeat(64), 1, 3)
		const head = new Head({
			digest: DIGEST,
			record: fixture.record,
			weights: fixture.weights,
			strict: false,
		})
		for (const feature of [
			new Float32Array(15),
			new Float32Array(17),
			Float32Array.from(FEATURE, (value, lane) => (lane === 3 ? Number.NaN : value)),
			Float32Array.from(FEATURE, (value, lane) => (lane === 0 ? Infinity : value)),
		]) {
			expect(captureError(() => head.predict(feature))).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('refuses a malformed digest, a record that fails its contract, and weights that do not fit', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.choice, 'a'.repeat(64), 1, 3)
		const { record, weights } = fixture
		const options = { digest: DIGEST, record, weights, strict: false }
		expect(captureError(() => new Head({ ...options, digest: 'E'.repeat(64) }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			captureError(() => new Head({ ...options, record: { ...record, depth: 0 } })),
		).toMatchObject({ code: 'RECORD' })
		for (const changed of [
			{ ...weights, bias: weights.bias.subarray(1) },
			{ ...weights, matrix: weights.matrix.subarray(1) },
			{
				...weights,
				scale: Float32Array.from(weights.scale, (value, lane) => (lane === 2 ? 0 : value)),
			},
			{
				...weights,
				mean: Float32Array.from(weights.mean, (value, lane) => (lane === 2 ? Number.NaN : value)),
			},
		]) {
			const error = captureError(() => new Head({ ...options, weights: changed }))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('consumes CompactHead and createCompactHead from @orkestrel/reason cleanly', () => {
		const matrix = Float64Array.of(-1, 0, 1, 0)
		const created = createCompactHead({ labels: ['neg', 'pos'], width: 2, matrix })
		const constructed = new CompactHead({ labels: ['neg', 'pos'], width: 2, matrix })
		expect(Array.from(created.score([3, 0]))).toEqual([-3, 3])
		expect(created.classify([3, 0])).toBe('pos')
		expect(constructed.classify([-2, 0])).toBe('neg')
	})
})
