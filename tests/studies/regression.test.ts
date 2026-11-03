import { computeStudyScores } from '@orkestrel/study'
import { collectStudyEvidence } from '@orkestrel/study/server'
import { createScratch, destroyScratch } from '@orkestrel/test/server'
import { describe, expect, it } from 'vitest'
import { join } from 'node:path'
import {
	REGRESSION_STUDY_PROFILE,
	REGRESSION_STUDY_RUBRIC,
	assessRegressionStudy,
	executeRegressionStudy,
} from '../setupStudy.js'

describe('declared regression mechanism study', () => {
	it('retains the short-fit failure and confirms the bounded longer fit after JSON restoration', async () => {
		const scratch = createScratch({ prefix: 'regression-study-' })
		try {
			const result = await executeRegressionStudy(
				join(scratch.path, 'result'),
				new AbortController().signal,
			)
			const assessment = await assessRegressionStudy(result)
			expect(result.manifest.schedule.map((trial) => trial.arm)).toEqual([
				'initial',
				'baseline',
				'trained',
			])
			expect(
				result.attempts.every((attempt) => attempt.executed && attempt.failure === undefined),
			).toBe(true)
			for (const attempt of result.attempts) {
				const judgments = assessment.judgments.filter(
					(judgment) => judgment.trial === attempt.trial.id,
				)
				expect(judgments.map((judgment) => [judgment.criterion, judgment.verdict])).toEqual([
					['development', attempt.trial.arm === 'trained' ? 'achieved' : 'unsuccessful'],
					['confirmation', attempt.trial.arm === 'trained' ? 'achieved' : 'unsuccessful'],
					['restoration', 'achieved'],
					['complete', 'achieved'],
				])
				expect(judgments.every((judgment) => judgment.references.length > 0)).toBe(true)
				expect(attempt.observations.map((observation) => observation.goal)).toEqual([
					'fit',
					'predict',
					'restore',
				])
			}
			const evidence = await collectStudyEvidence(result)
			for (const trial of result.manifest.schedule) {
				const fit = evidence[trial.id]?.find((row) => row.event === 'fit')
				if (trial.arm !== 'initial' && trial.arm !== 'baseline' && trial.arm !== 'trained')
					throw new Error('Expected a declared arm.')
				expect(fit?.value).toMatchObject({
					steps: expect.arrayContaining([
						expect.objectContaining({ epoch: REGRESSION_STUDY_PROFILE.epochs[trial.arm] }),
					]),
				})
			}
			expect(computeStudyScores(result.manifest, REGRESSION_STUDY_RUBRIC, assessment)).toEqual([
				expect.objectContaining({
					arm: 'initial',
					achieved: 2,
					unsuccessful: 2,
					unknown: 0,
					total: 4,
				}),
				expect.objectContaining({
					arm: 'baseline',
					achieved: 2,
					unsuccessful: 2,
					unknown: 0,
					total: 4,
				}),
				expect.objectContaining({
					arm: 'trained',
					achieved: 4,
					unsuccessful: 0,
					unknown: 0,
					total: 4,
				}),
			])
		} finally {
			await destroyScratch(scratch)
		}
	}, 30_000)
})
