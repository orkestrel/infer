import { isRecord } from '@orkestrel/contract'
import { describe, expect, it } from 'vitest'
import { REGRESSION_NONLINEAR_SAMPLES } from './setup.js'
import {
	REGRESSION_STUDY_QUERIES,
	REGRESSION_STUDY_RUBRIC,
	REGRESSION_STUDY_SCENARIOS,
	buildRegressionStudyTarget,
	gradeRegressionStudy,
} from './setupStudy.js'

describe('regression study fixtures', () => {
	it('separates training, development, and reserved confirmation inputs', () => {
		const training = REGRESSION_NONLINEAR_SAMPLES.flatMap((sample) => sample.input)
		expect(REGRESSION_STUDY_QUERIES.every((input) => !training.includes(input))).toBe(true)
		const populations = REGRESSION_STUDY_RUBRIC.criteria.filter(
			(criterion) => criterion.goal === 'predict',
		)
		expect(populations.map((criterion) => criterion.id)).toEqual(['development', 'confirmation'])
		expect(populations.map((criterion) => criterion.assertion)).toEqual([
			expect.objectContaining({ input: [-1.75, -0.75, 0.25, 1.25], tolerance: 0.15 }),
			expect.objectContaining({ input: [-1.25, -0.25, 0.75, 1.75], tolerance: 0.15 }),
		])
		expect(REGRESSION_STUDY_SCENARIOS[0]?.goals.slice(1).map((goal) => goal.input)).toEqual([
			REGRESSION_STUDY_QUERIES,
			REGRESSION_STUDY_QUERIES,
		])
	})

	it('accepts declared numerical truth and rejects wrong predictions under the same rubric', () => {
		const target = buildRegressionStudyTarget('confirmation')
		expect(gradeRegressionStudy(target).verdict).toBe('achieved')
		const evidence = target.evidence.map((row) =>
			row.event === 'predict'
				? {
						...row,
						value: {
							input: REGRESSION_STUDY_QUERIES,
							output: REGRESSION_STUDY_QUERIES.map(() => 100),
						},
					}
				: row,
		)
		expect(gradeRegressionStudy({ ...target, evidence }).verdict).toBe('unsuccessful')
	})

	it('leaves unavailable evidence unknown instead of awarding a passing verdict', () => {
		for (const criterion of REGRESSION_STUDY_RUBRIC.criteria) {
			const target = buildRegressionStudyTarget(criterion.id)
			expect(gradeRegressionStudy({ ...target, attempt: undefined }).verdict).toBe('unknown')
			expect(gradeRegressionStudy({ ...target, evidence: [] }).verdict).toBe('unknown')
		}
	})

	it('requires exact restoration and complete retained observations independently of accuracy', () => {
		const target = buildRegressionStudyTarget('restoration')
		expect(gradeRegressionStudy(target).verdict).toBe('achieved')
		const evidence = target.evidence.map((row) =>
			row.event === 'restore' && isRecord(row.value)
				? { ...row, value: { ...row.value, serialized: '{}' } }
				: row,
		)
		expect(gradeRegressionStudy({ ...target, evidence }).verdict).toBe('unsuccessful')
		const complete = buildRegressionStudyTarget('complete')
		expect(gradeRegressionStudy(complete).verdict).toBe('achieved')
		if (complete.attempt === undefined) throw new Error('Expected a retained fixture attempt.')
		expect(
			gradeRegressionStudy({
				...complete,
				attempt: { ...complete.attempt, observations: complete.attempt.observations.slice(1) },
			}).verdict,
		).toBe('unsuccessful')
	})
})
