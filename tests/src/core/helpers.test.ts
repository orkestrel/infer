import {
	buildDecisionModelQuestions,
	buildDecisionModelReasons,
	compileDecisionModelRecipe,
	computeRegressionAffine,
	computeRegressionGradient,
	computeRegressionLoss,
	evaluateRegression,
	fitRegressionScale,
	RegressionError,
	resolveRegressionOptions,
	yieldRegressionTurn,
} from '@src/core'
import { waitForDelay } from '@orkestrel/test'
import { buildProgramDefinition, createProgram } from '@orkestrel/program'
import { describe, expect, it } from 'vitest'
import {
	REGRESSION_GRADIENT_ARTIFACT,
	REGRESSION_GRADIENT_SAMPLES,
	createRegressionOptions,
	createLoanRecipe,
	flattenRegressionParameters,
	shiftRegressionParameter,
	yieldAtOnce,
} from '../../setup.js'

describe('model questions', () => {
	it('describes a real program finding and an unnamed authority limit without its trace', () => {
		const recipe = createLoanRecipe()
		const program = createProgram(
			buildProgramDefinition(recipe.id, recipe.name, recipe.qualification, recipe.rating, {
				shape: recipe.shape,
				authority: recipe.authority,
			}),
		)
		try {
			const denied = program.execute({ amount: 50000, income: 120000, years: 1 })
			expect(buildDecisionModelReasons(denied)).toEqual(['Two years in business are required.'])
			const limited = program.execute({
				amount: 5000000,
				income: 120000,
				years: 3,
				collateral: 50000,
			})
			expect(buildDecisionModelReasons(limited)).toEqual(['The authority limit "cap" applies.'])
		} finally {
			program.destroy()
		}
	})
	it('uses a field description and retains the reached fault', () => {
		const recipe = compileDecisionModelRecipe(createLoanRecipe())
		expect(
			buildDecisionModelQuestions(recipe, [
				{ reason: 'missing', path: ['years'], expected: 'number' },
			]),
		).toEqual([
			{
				field: 'years',
				question: 'How many years has the business operated?',
				candidates: [],
				required: true,
				fault: { reason: 'missing', path: ['years'], expected: 'number' },
			},
		])
	})

	it('uses the narrator when no description exists and preserves an empty fault list', () => {
		const recipe = compileDecisionModelRecipe(createLoanRecipe())
		expect(
			buildDecisionModelQuestions(recipe, [
				{ reason: 'missing', path: ['collateral'], expected: 'number' },
			])[0]?.question,
		).toBe('What is your collateral?')
		expect(buildDecisionModelQuestions(recipe, [])).toEqual([])
	})
})

describe('regression arithmetic', () => {
	it('computes an independently specified affine result', () => {
		expect(computeRegressionAffine({ weights: [2, -1], bias: 3 }, [4, 5])).toBe(6)
		expect(() => computeRegressionAffine({ weights: [2], bias: 3 }, [4, 5])).toThrow(
			RegressionError,
		)
	})

	it('preserves constant dimensions and refuses unrepresentable scales', () => {
		expect(fitRegressionScale([2, 2])).toEqual({ mean: 2, deviation: 1 })
		expect(fitRegressionScale([-1, 1])).toEqual({ mean: 0, deviation: 1 })
		expect(() => fitRegressionScale([])).toThrow(RegressionError)
		expect(() => fitRegressionScale([Number.NaN])).toThrow(RegressionError)
		expect(() => fitRegressionScale([-1e308, 1e308])).toThrow(RegressionError)
	})

	it('checks every hidden and output derivative against finite differences', () => {
		const artifact = REGRESSION_GRADIENT_ARTIFACT
		const analytic = flattenRegressionParameters(
			computeRegressionGradient(artifact, REGRESSION_GRADIENT_SAMPLES),
		)
		const epsilon = 1e-6
		for (const [index, derivative] of analytic.entries()) {
			const high = computeRegressionLoss(
				shiftRegressionParameter(artifact, index, epsilon),
				REGRESSION_GRADIENT_SAMPLES,
			)
			const low = computeRegressionLoss(
				shiftRegressionParameter(artifact, index, -epsilon),
				REGRESSION_GRADIENT_SAMPLES,
			)
			expect(derivative).toBeCloseTo((high - low) / (2 * epsilon), 7)
		}
		expect(analytic.length).toBe(9)
	})

	it('rejects the inverted-gradient negative control', () => {
		const artifact = REGRESSION_GRADIENT_ARTIFACT
		const gradient = flattenRegressionParameters(
			computeRegressionGradient(artifact, REGRESSION_GRADIENT_SAMPLES),
		)
		const ascent = gradient.reduce(
			(value, derivative, index) => shiftRegressionParameter(value, index, derivative * 0.001),
			artifact,
		)
		const descent = gradient.reduce(
			(value, derivative, index) => shiftRegressionParameter(value, index, -derivative * 0.001),
			artifact,
		)
		const original = computeRegressionLoss(artifact, REGRESSION_GRADIENT_SAMPLES)
		expect(computeRegressionLoss(ascent, REGRESSION_GRADIENT_SAMPLES)).toBeGreaterThan(original)
		expect(computeRegressionLoss(descent, REGRESSION_GRADIENT_SAMPLES)).toBeLessThan(original)
	})

	it('refuses empty loss populations and mismatched prediction inputs', () => {
		expect(() => computeRegressionLoss(REGRESSION_GRADIENT_ARTIFACT, [])).toThrow(RegressionError)
		expect(() => computeRegressionGradient(REGRESSION_GRADIENT_ARTIFACT, [])).toThrow(
			RegressionError,
		)
		expect(() => evaluateRegression(REGRESSION_GRADIENT_ARTIFACT, [1])).toThrow(RegressionError)
		expect(() => evaluateRegression(REGRESSION_GRADIENT_ARTIFACT, [1, Infinity])).toThrow(
			RegressionError,
		)
	})

	it('validates fitting bounds before allocating a fit', () => {
		expect(resolveRegressionOptions(createRegressionOptions()).hidden).toBe(0)
		expect(() => resolveRegressionOptions(createRegressionOptions({ hidden: -1 }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ epochs: 0 }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ rate: Number.NaN }))).toThrow(
			RegressionError,
		)
		expect(() => resolveRegressionOptions(createRegressionOptions({ seed: 0.5 }))).toThrow(
			RegressionError,
		)
	})

	it('resolves every control with no options, and keeps a supplied yield', () => {
		const settings = resolveRegressionOptions()
		expect({ ...settings, yield: undefined }).toEqual({
			hidden: 8,
			epochs: 2000,
			rate: 0.1,
			seed: 20261102,
			decay: 0.0001,
			yield: undefined,
		})
		expect(settings.yield).toBe(yieldRegressionTurn)
		expect(resolveRegressionOptions({ yield: yieldAtOnce }).yield).toBe(yieldAtOnce)
	})

	it('refuses options that are not a record, instead of fitting on the defaults', () => {
		for (const options of [5, 'later', true, [], yieldAtOnce, null]) {
			expect(() => Reflect.apply(resolveRegressionOptions, undefined, [options])).toThrow(
				RegressionError,
			)
		}
	})

	it('refuses a yield that is not a function', () => {
		expect(() => Reflect.apply(resolveRegressionOptions, undefined, [{ yield: null }])).toThrow(
			RegressionError,
		)
		expect(() => Reflect.apply(resolveRegressionOptions, undefined, [{ yield: 'later' }])).toThrow(
			RegressionError,
		)
	})
})

describe('event-loop turn', () => {
	it('yields past every pending microtask, unlike a resolved promise', async () => {
		const order: string[] = []
		const microtasks = Array.from({ length: 64 })
			.reduce<Promise<void>>((chain) => chain.then(() => undefined), Promise.resolve())
			.then(() => order.push('microtasks'))
		await yieldRegressionTurn()
		order.push('turn')
		await microtasks
		expect(order).toEqual(['microtasks', 'turn'])
	})

	it('lets a pending host timer fire between turns', async () => {
		const order: string[] = []
		const timer = waitForDelay(1).then(() => order.push('timer'))
		await Array.from({ length: 5000 }).reduce<Promise<void>>(
			(chain) => chain.then(yieldRegressionTurn),
			Promise.resolve(),
		)
		order.push('turns')
		await timer
		expect(order).toEqual(['timer', 'turns'])
	})
})
