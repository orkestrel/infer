import {
	computeDraw,
	computeResidual,
	computeTotalVariation,
	coupleProposal,
	createSampler,
	isInferError,
	isSeed,
	PRESENCE_WINDOW,
	Sampler,
} from '@src/core'
import { seededRandom } from '@orkestrel/contract'
import { captureError, invokeUnchecked } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	SAMPLE_DISTRIBUTION,
	SAMPLER_CHAIN_CASES,
	SAMPLER_GREEDY_CASES,
	SAMPLER_REFUSALS,
	SAMPLER_SEEDS,
} from '../../../setup.js'

/**
 * Holds the 0.999 quantile of the chi-square distribution with 3 degrees of freedom, one fewer than
 * the 4 ids of `SAMPLE_DISTRIBUTION`. A correct sampler exceeds it on about 1 seed in 1,000; the
 * seed is fixed, so the case reads the same on every run, and the seed is the types' example seed,
 * not one chosen to pass.
 */
const CHI_SQUARE_BOUND = 16.266
/**
 * Holds the draws of the chi-square case. At this count the control, a sampler at temperature 2
 * whose probabilities are about 0.16, 0.23, 0.28, and 0.33, expects a statistic near 590, far past
 * the bound, so the instrument can fail.
 */
const CHI_SQUARE_DRAWS = 10_000

describe('Sampler', () => {
	it('takes the presence penalty off each recent token before the greedy pick and before top-k', () => {
		const logits = Float32Array.of(2, 1.95, 0.5, 3.4)
		// By hand: ids 0 and 3 sit in the window, so 2 − 1.5 = 0.5 and float32(3.4) − 1.5 =
		// 1.9000000953674316, both below 1.95, and id 1 wins where id 3 wins unpenalized.
		expect(new Sampler({ temperature: 0 }).sample(logits, [3, 0, 3])).toBe(3)
		expect(new Sampler({ temperature: 0, presence: 1.5 }).sample(logits, [3, 0, 3])).toBe(1)
		expect(
			new Sampler({ temperature: 0.8, topK: 1, presence: 1.5, seed: 7 }).sample(logits, [3, 0]),
		).toBe(1)
		expect(new Sampler({ temperature: 0, presence: 1.5 }).sample(logits)).toBe(3)
		expect(Array.from(logits)).toStrictEqual(Array.from(Float32Array.of(2, 1.95, 0.5, 3.4)))
	})

	it('penalizes only the last 64 token ids', () => {
		const logits = Float32Array.of(1, 0, 1.2)
		const sampler = new Sampler({ temperature: 0, presence: 1.5 })
		expect(sampler.sample(logits, [2])).toBe(0)
		expect(sampler.sample(logits, [2, ...Array.from({ length: 64 }, () => 0)])).toBe(2)
		expect(sampler.sample(logits, [2, ...Array.from({ length: 63 }, () => 0)])).toBe(1)
	})

	it('refuses a presence penalty that is not a finite number with ARGUMENT', () => {
		const error = captureError(() => new Sampler({ presence: Number.POSITIVE_INFINITY }))
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ presence: Number.POSITIVE_INFINITY },
		])
	})

	it('reads the first draw each fixture seed names', () => {
		for (const [seed, draw] of SAMPLER_SEEDS) expect(seededRandom(seed)()).toBe(draw)
	})

	it.each(SAMPLER_GREEDY_CASES)(
		'returns $name at temperature 0',
		({ logits, options, expected }) => {
			expect(new Sampler(options).sample(Float32Array.from(logits))).toBe(expected)
		},
	)

	it.each(SAMPLER_CHAIN_CASES)('draws by the chain: $name', ({ logits, options, expected }) => {
		expect(new Sampler(options).sample(Float32Array.from(logits))).toBe(expected)
	})

	it.each(SAMPLER_REFUSALS)('refuses %s with ARGUMENT', (_name, options, keys) => {
		const refusal = captureError(() => invokeUnchecked(undefined, createSampler, [options]))
		expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		expect(isInferError(refusal) && Object.keys(refusal.context ?? {})).toStrictEqual(keys)
		for (const key of keys) expect(isInferError(refusal) && refusal.message).toContain(`${key} is`)
	})

	it('refuses empty logits and a NaN logit with ARGUMENT, greedy or not', () => {
		for (const sampler of [new Sampler(), new Sampler({ temperature: 1, seed: 7 })]) {
			const empty = captureError(() => sampler.sample(new Float32Array(0)))
			const nan = captureError(() => sampler.sample(Float32Array.from([0, Number.NaN, 1])))
			expect(isInferError(empty) && [empty.code, empty.context]).toStrictEqual([
				'ARGUMENT',
				{ length: 0 },
			])
			expect(isInferError(nan) && [nan.code, nan.context]).toStrictEqual(['ARGUMENT', { id: 1 }])
		}
	})

	it('gives one sequence per seed, draw for draw across two samplers, and another for another seed', () => {
		const logits = Float32Array.from([0.5, 2, 1, -1, 2, 0])
		const options = { temperature: 0.8, topK: 4, topP: 0.95, seed: 7 }
		const first = new Sampler(options)
		const second = new Sampler(options)
		const other = new Sampler({ ...options, seed: 8 })
		const pairs = Array.from({ length: 64 }, () => [first.sample(logits), second.sample(logits)])
		const run = Array.from({ length: 64 }, () => other.sample(logits))
		expect(pairs.map(([left]) => left)).toStrictEqual(pairs.map(([, right]) => right))
		expect(run).not.toStrictEqual(pairs.map(([left]) => left))
		expect(new Set(run).size).toBeGreaterThan(1)
	})

	it('draws the position floor(4 × draw) of seededRandom for 4 equal logits', () => {
		const sampler = new Sampler({ temperature: 1, seed: 7 })
		const random = seededRandom(7)
		const logits = new Float32Array(4)
		const drawn = Array.from({ length: 256 }, () => sampler.sample(logits))
		expect(drawn).toStrictEqual(Array.from({ length: 256 }, () => Math.floor(random() * 4)))
	})

	it('passes the chi-square bound over a fixed distribution, which a flatter control fails', () => {
		const logits = Float32Array.from(SAMPLE_DISTRIBUTION, (probability) => Math.log(probability))
		const [statistic, control] = [1, 2].map((temperature) => {
			const sampler = new Sampler({ temperature, seed: 7 })
			const draws = Array.from({ length: CHI_SQUARE_DRAWS }, () => sampler.sample(logits))
			return SAMPLE_DISTRIBUTION.reduce((sum, probability, id) => {
				const expected = CHI_SQUARE_DRAWS * probability
				return sum + (draws.filter((draw) => draw === id).length - expected) ** 2 / expected
			}, 0)
		})
		expect(statistic).toBeLessThan(CHI_SQUARE_BOUND)
		expect(control).toBeGreaterThan(CHI_SQUARE_BOUND)
	})

	it('reports a seed from crypto.getRandomValues when none is given, and that seed repeats its draws', () => {
		const logits = Float32Array.from([0.5, 2, 1, -1])
		const drawn = new Sampler({ temperature: 1 })
		const again = new Sampler({ temperature: 1, seed: drawn.seed })
		const pairs = Array.from({ length: 64 }, () => [drawn.sample(logits), again.sample(logits)])
		expect(isSeed(drawn.seed)).toBe(true)
		expect(pairs.map(([left]) => left)).toStrictEqual(pairs.map(([, right]) => right))
	})

	it('never changes the logits it reads', () => {
		const logits = Float32Array.from([
			1,
			-0,
			Number.POSITIVE_INFINITY,
			3,
			Number.NEGATIVE_INFINITY,
			2,
		])
		const copy = logits.slice()
		new Sampler({ temperature: 0.7, topK: 3, topP: 0.9, seed: 7 }).sample(logits)
		new Sampler({ temperature: 0.7, seed: 7 }).sample(logits)
		new Sampler().sample(logits)
		expect(Array.from(logits, (value, index) => Object.is(value, copy[index]))).not.toContain(false)
	})

	it('draws one of the top-k ids over a vocabulary of 49,152 logits', () => {
		const random = seededRandom(11)
		const logits = Float32Array.from({ length: 49_152 }, () => random() * 30 - 15)
		const floor = Float32Array.from(logits).sort()[49_152 - 40] ?? Number.NaN
		const sampler = new Sampler({ temperature: 0.8, topK: 40, topP: 0.9, seed: 7 })
		const drawn = Array.from({ length: 32 }, () => sampler.sample(logits))
		expect(drawn.every((id) => (logits[id] ?? Number.NaN) >= floor)).toBe(true)
		expect(new Sampler().sample(logits)).toBe(logits.indexOf(Math.max(...logits)))
	})

	it('filters low-probability tails with minP while always keeping the top token and clearing limit', () => {
		const logits = Float32Array.of(10, 2, 0, -5)
		const sampler = new Sampler({ temperature: 1, minP: 0.5, seed: 7 })
		expect(sampler.limit).toBeUndefined()
		expect(Array.from({ length: 32 }, () => sampler.sample(logits)).every((id) => id === 0)).toBe(
			true,
		)
		const wide = new Sampler({ temperature: 1, topK: 4, minP: 0, seed: 7 })
		expect(wide.limit).toBe(4)
	})

	it('applies frequency, repeat, and custom window penalties and disables penalties when window is 0', () => {
		const logits = Float32Array.of(3, 2.5, -1)
		expect(new Sampler({ temperature: 0, frequency: 0.4 }).sample(logits, [0, 0])).toBe(1)
		expect(new Sampler({ temperature: 0, repeat: 1.5 }).sample(logits, [0])).toBe(1)
		expect(new Sampler({ temperature: 0, repeat: 2 }).sample(Float32Array.of(-1, -1.5), [0])).toBe(
			1,
		)
		expect(new Sampler({ temperature: 0, frequency: 2, window: 1 }).sample(logits, [0, 2])).toBe(0)
		const disabled = new Sampler({
			temperature: 0,
			presence: 5,
			frequency: 5,
			repeat: 2,
			window: 0,
		})
		expect(disabled.limit).toBe(1)
		expect(disabled.sample(logits, [0, 0])).toBe(0)
	})

	it('applies additive and -Infinity token bias before sampling and keeps limit with a bias', () => {
		const logits = Float32Array.of(2, 1, 0)
		const banned = new Sampler({ temperature: 0, bias: { 0: Number.NEGATIVE_INFINITY } })
		expect(banned.limit).toBe(1)
		expect(banned.sample(logits)).toBe(1)
		const boosted = new Sampler({ temperature: 0, bias: { 2: 5 } })
		expect(boosted.sample(logits)).toBe(2)
		const empty = new Sampler({ temperature: 0, bias: {} })
		expect(empty.limit).toBe(1)
	})

	it('keeps the device limit under penalties and bias, and clears it for min-p and wide top-k', () => {
		const qwen = { presence: 1.5, temperature: 1, topK: 20, topP: 0.95, seed: 7 }
		expect(new Sampler(qwen).limit).toBe(20)
		expect(new Sampler({ temperature: 0, presence: 1.5 }).limit).toBe(1)
		expect(new Sampler({ temperature: 0, frequency: 0.5, repeat: 1.2 }).limit).toBe(1)
		expect(new Sampler({ temperature: 1, topK: 64, bias: { 3: -2 }, seed: 7 }).limit).toBe(64)
		expect(new Sampler({ ...qwen, minP: 0.05 }).limit).toBeUndefined()
		expect(new Sampler({ temperature: 0, presence: 1.5, minP: 0.05 }).limit).toBeUndefined()
		expect(new Sampler({ ...qwen, topK: 65 }).limit).toBeUndefined()
		expect(new Sampler({ temperature: 1, presence: 1.5, seed: 7 }).limit).toBeUndefined()
	})

	it('honors a -Infinity bias at temperature 0 with and without history, in sample and distribute', () => {
		const logits = Float32Array.of(2, 1, 0)
		const banned = new Sampler({ temperature: 0, bias: { 0: Number.NEGATIVE_INFINITY } })
		expect(banned.sample(logits, [])).toBe(1)
		expect(banned.sample(logits, [0, 2])).toBe(1)
		expect(Array.from(banned.distribute(logits).ids)).toStrictEqual([1])
		const penalized = new Sampler({
			temperature: 0,
			presence: 0.5,
			bias: { 1: Number.NEGATIVE_INFINITY },
		})
		// By hand: id 0 drops to 1.5 in the window, id 1 is banned, and id 2 stays 0.
		expect(penalized.sample(logits, [0])).toBe(0)
		expect(penalized.sample(Float32Array.of(0.25, 1, 0.5), [0])).toBe(2)
	})

	it('exposes its normalized options as a frozen snapshot that keeps every set key and omits absent optional ones', () => {
		const full = new Sampler({
			seed: 9,
			temperature: 0.7,
			topK: 80,
			topP: 0.9,
			minP: 0.05,
			presence: 0.5,
			frequency: 0.25,
			repeat: 1.1,
			window: 32,
			bias: { 3: -2 },
		})
		const bare = new Sampler({ seed: 4 })
		const emptied = new Sampler({ seed: 4, bias: {} })
		expect(full.options).toStrictEqual({
			seed: 9,
			temperature: 0.7,
			topK: 80,
			topP: 0.9,
			minP: 0.05,
			presence: 0.5,
			frequency: 0.25,
			repeat: 1.1,
			window: 32,
			bias: { 3: -2 },
		})
		expect(bare.options).toStrictEqual({
			seed: 4,
			temperature: 0,
			topP: 1,
			minP: 0,
			presence: 0,
			frequency: 0,
			repeat: 1,
			window: PRESENCE_WINDOW,
		})
		expect(Object.keys(bare.options)).not.toContain('topK')
		expect(Object.keys(bare.options)).not.toContain('bias')
		expect(Object.keys(bare.options)).not.toContain('mask')
		expect(Object.keys(emptied.options)).not.toContain('bias')
		expect(Object.isFrozen(full.options)).toBe(true)
		expect(full.options).toBe(full.options)
		expect(createSampler({ seed: 4 }).options).toStrictEqual(bare.options)
		expect(captureError(() => new Sampler(bare.options))).toBeUndefined()
		expect(new Sampler(bare.options).options).toStrictEqual(bare.options)
	})

	it('refuses invalid minP, frequency, repeat, window, and bias options with ARGUMENT', () => {
		for (const [bad, key] of [
			[{ minP: -0.1 }, 'minP'],
			[{ minP: 1.5 }, 'minP'],
			[{ frequency: Number.NaN }, 'frequency'],
			[{ repeat: 0 }, 'repeat'],
			[{ repeat: -1 }, 'repeat'],
			[{ window: -1 }, 'window'],
			[{ window: 1.5 }, 'window'],
			[{ bias: { 0: Number.POSITIVE_INFINITY } }, 'bias'],
		] as const) {
			const error = captureError(() => new Sampler(bad))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
			expect(isInferError(error) && Object.keys(error.context ?? {})).toContain(key)
		}
	})

	it('exposes temperature, distribute, and draw matching sample bit-for-bit without advancing rng on distribute', () => {
		const greedy = new Sampler()
		expect(greedy.temperature).toBe(0)
		const logits = Float32Array.of(0.5, 2.2, 1.4, -0.3)
		const greedyDist = greedy.distribute(logits)
		expect(Array.from(greedyDist.ids)).toStrictEqual([1])
		expect(Array.from(greedyDist.probabilities)).toStrictEqual([1])
		expect(greedy.draw(greedyDist)).toBe(1)

		const sampler = new Sampler({ temperature: 0.8, topK: 3, topP: 0.95, seed: 42 })
		const replica = new Sampler({ temperature: 0.8, topK: 3, topP: 0.95, seed: 42 })
		expect(sampler.temperature).toBe(0.8)
		const dist = sampler.distribute(logits)
		// Calling distribute must not consume RNG draws before sample().
		expect(sampler.sample(logits)).toBe(replica.sample(logits))
		expect(dist.probabilities.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 12)
		const emptyDist = captureError(() =>
			sampler.draw({ ids: new Uint32Array(0), probabilities: new Float64Array(0) }),
		)
		expect(isInferError(emptyDist) && emptyDist.code).toBe('ARGUMENT')
	})

	it('computes maximal-coupling residuals and total variation with exact Monte Carlo marginals over 50,000 draws and broken-residual control', () => {
		const target = {
			ids: Uint32Array.of(10, 20, 30, 40, 50),
			probabilities: Float64Array.of(0.45, 0.3, 0.15, 0.06, 0.04),
		}
		const proposal = {
			ids: Uint32Array.of(10, 20, 30, 40, 50),
			probabilities: Float64Array.of(0.5, 0.25, 0.12, 0.08, 0.05),
		}
		const tvExact = computeTotalVariation(target, proposal)
		expect(tvExact).toBeCloseTo(0.08, 12)
		const residual = computeResidual(target, proposal)
		expect(Array.from(residual.ids)).toStrictEqual([20, 30])
		expect(residual.probabilities.reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 12)

		const draws = 50_000
		const proposalRand = seededRandom(2026_06_31)
		const coupleRand = seededRandom(9001)
		const coupledCounts = new Float64Array(target.ids.length)
		const controlCounts = new Float64Array(target.ids.length)
		const idToSlot = new Map<number, number>(
			Array.from(target.ids, (id, index) => [id, index] as const),
		)
		const acceptedCount = { value: 0 }
		for (let i = 0; i < draws; i += 1) {
			const qIdx = computeDraw(proposal.probabilities, proposalRand())
			const qToken = proposal.ids[qIdx] ?? 10
			const [tok, accepted] = coupleProposal(
				target,
				{ token: qToken, distribution: proposal },
				coupleRand,
			)
			acceptedCount.value += accepted ? 1 : 0
			const slot = idToSlot.get(tok) ?? 0
			coupledCounts[slot] = (coupledCounts[slot] ?? 0) + 1
			// Broken negative control: draws from raw target instead of residual when rejected.
			const controlTok = accepted
				? qToken
				: (target.ids[computeDraw(target.probabilities, proposalRand())] ?? 10)
			const cSlot = idToSlot.get(controlTok) ?? 0
			controlCounts[cSlot] = (controlCounts[cSlot] ?? 0) + 1
		}
		const empirical = {
			ids: target.ids,
			probabilities: Float64Array.from(coupledCounts, (c) => c / draws),
		}
		const control = {
			ids: target.ids,
			probabilities: Float64Array.from(controlCounts, (c) => c / draws),
		}
		expect(computeTotalVariation(empirical, target)).toBeLessThanOrEqual(0.01)
		expect(Math.abs(acceptedCount.value / draws - (1 - tvExact))).toBeLessThanOrEqual(0.015)
		expect(computeTotalVariation(control, target)).toBeGreaterThan(0.01)

		// Disjoint-support fallback and mismatched-length refusals.
		const disjointTarget = {
			ids: Uint32Array.of(5, 6),
			probabilities: Float64Array.of(0.7, 0.3),
		}
		const disjointProposal = {
			token: 99,
			distribution: { ids: Uint32Array.of(99), probabilities: Float64Array.of(1) },
		}
		const [drawnDisjoint, disjointAccepted] = new Sampler({
			temperature: 0.8,
			seed: 7,
		}).couple(disjointTarget, disjointProposal)
		expect(disjointAccepted).toBe(false)
		expect([5, 6]).toContain(drawnDisjoint)
		// Duplicate target token IDs aggregate before subtracting proposal mass.
		const duplicateResidual = computeResidual(
			{ ids: Uint32Array.of(7, 7, 9), probabilities: Float64Array.of(0.3, 0.3, 0.4) },
			{ ids: Uint32Array.of(7, 8), probabilities: Float64Array.of(0.5, 0.5) },
		)
		expect(Array.from(duplicateResidual.ids)).toStrictEqual([7, 9])
		expect(duplicateResidual.probabilities[0]).toBeCloseTo(0.2, 12)
		expect(duplicateResidual.probabilities[1]).toBeCloseTo(0.8, 12)

		const badPair = captureError(() =>
			computeResidual(
				{ ids: Uint32Array.of(1, 2), probabilities: Float64Array.of(1) },
				disjointTarget,
			),
		)
		expect(isInferError(badPair) && badPair.code).toBe('ARGUMENT')
	})
})
