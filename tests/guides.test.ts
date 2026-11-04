import { GuideCommand } from '@orkestrel/guide/server'
import { readInventory } from '@orkestrel/test/server'
import { createVitest } from 'vitest/node'

const INTERNAL = Object.freeze(['class RegressionFit'])

await new GuideCommand({
	root: new URL('../', import.meta.url),
	patterns: ['src/**/*', 'app/**/*', 'tests/**/*.ts', 'configs/**/*.ts', 'guides/*.md', '*.md'],
	modules: { '@orkestrel/learn': 'src/core' },
	languages: ['sh', 'text', 'ts'],
	language: 'ts',
	reader: readInventory,
	runner: createVitest,
}).execute(async ({ files, report, root, rows }) => {
	const { createGuide } = await import('@orkestrel/guide')
	const { requireValue } = await import('@orkestrel/test')
	const { Regressor, RegressionTrainer, decisionModelResultContract } = await import('@src/core')
	const { executeLoanExample } = await import('./setup.js')
	const { describe, expect, it } = await import('vitest')

	describe('guides', () => {
		it('indexes the public module and its full documented contract', () => {
			expect(root.length).toBeGreaterThan(0)
			expect(rows).toHaveLength(1)
			expect(report.input).toEqual([])
			expect(report.sections).toEqual([])
			expect(report.methods).toEqual([])
			expect(report.declarations).toEqual([])
			expect(report.links).toEqual([])
			expect(report.tests).toEqual([])
			expect(report.fences).toEqual([])
			expect(report.examples.fences).toEqual([])
			expect(report.examples.functions).toEqual([])
			expect(report.examples.methods).toEqual([])
			expect(report.examples.titles).toEqual([])
			expect(report.imports).toEqual([])
			expect(report.drift).toEqual([])
			expect(report.pitch).toEqual([])
		})

		it('keeps the fit state private and every reusable export documented', () => {
			expect(report.surface).toEqual(
				INTERNAL.map((name) => ({
					spec: 'guides/learn.md',
					text: `guides/learn.md does not re-export ${name}.`,
				})),
			)
			const source = requireValue(rows[0]).source
			expect(source.surface().some((symbol) => symbol.name === 'RegressionFit')).toBe(false)
			expect(
				source
					.exports()
					.filter((symbol) => !source.surface().some((public_) => public_.name === symbol.name))
					.map((symbol) => `${symbol.keyword} ${symbol.name}`),
			).toEqual(INTERNAL)
		})

		it('matches the README pitch to the learner tagline', () => {
			const readme = createGuide(requireValue(files['README.md']))
			expect(readme.tagline()).toBe(requireValue(rows[0]).guide.tagline())
		})

		it('executes the Decide an equipment loan example', async () => {
			const results = await executeLoanExample()
			expect(results.map((result) => result.status)).toEqual([
				'decided',
				'asked',
				'decided',
				'undecided',
			])
			expect(results[0]?.decision).toBe('approved')
			expect(results[1]?.questions[0]?.field).toBe('years')
			expect(results[2]?.decision).toBe('approved')
			expect(results.every((result) => decisionModelResultContract.is(result))).toBe(true)
		})

		it('executes the Fit a line example and restores its JSON artifact', async () => {
			const trainer = new RegressionTrainer({ hidden: 0, epochs: 1, rate: 1, decay: 0 })
			const samples = [
				{ input: [-1], output: -1 },
				{ input: [1], output: 1 },
			]
			const steps = await Array.fromAsync(trainer.fit(samples))
			const final = requireValue(steps.at(-1))
			expect(steps.map((step) => step.loss)).toEqual([0.5, 0])
			expect(new Regressor(final.artifact).predict([2])).toBe(2)
			const restored: unknown = JSON.parse(JSON.stringify(final.artifact))
			expect(new Regressor(restored).predict([2])).toBe(2)
		})

		it('executes the artifact restoration example', () => {
			const artifact = {
				version: 1,
				features: [{ mean: 0, deviation: 1 }],
				target: { mean: 0, deviation: 1 },
				hidden: [],
				output: { weights: [2], bias: 1 },
			}
			const parsed: unknown = JSON.parse(JSON.stringify(artifact))
			expect(new Regressor(parsed).predict([3])).toBe(7)
		})
	})
})
