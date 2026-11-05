import { GuideCommand } from '@orkestrel/guide/server'
import { readInventory } from '@orkestrel/test/server'
import { createVitest } from 'vitest/node'

await new GuideCommand({
	root: new URL('../', import.meta.url),
	patterns: ['src/**/*', 'tests/**/*.ts', 'configs/**/*.ts', 'guides/*.md', '*.md'],
	modules: { '@orkestrel/learn': 'src/core' },
	languages: ['sh', 'text', 'ts'],
	language: 'ts',
	reader: readInventory,
	runner: createVitest,
}).execute(async ({ files, report, root, rows }) => {
	const { createGuide } = await import('@orkestrel/guide')
	const { requireValue } = await import('@orkestrel/test')
	const { decisionModelResultContract, createRecipe, createDecisionModel } =
		await import('@src/core')
	const { executeLoanExample, createAuthoredLoanInput } = await import('./setup.js')
	const { describe, expect, it } = await import('vitest')

	describe('guides', () => {
		it('executes the Supply a reader example', async () => {
			const recipe = createRecipe(createAuthoredLoanInput())
			const model = createDecisionModel({
				recipes: [recipe],
				reader: async () => '{"amount":50000,"income":120000,"years":3,"collateral":null}',
			})
			try {
				const result = await model.decide('loan: amount 50000, income 120000, years 3', {
					recipe: 'loan',
				})
				expect(result.decision).toBe('approved')
				expect(result.reader?.status).toBe('read')
				expect(result.basis.find((entity) => entity.name === 'amount')?.provenance.category).toBe(
					'proposed',
				)
			} finally {
				model.destroy()
			}
		})
		it('executes the Declare an equipment loan example', async () => {
			const recipe = createRecipe(createAuthoredLoanInput())
			const model = createDecisionModel({ recipes: [recipe] })
			try {
				expect((await model.decide('loan: amount 50000, income 120000, years 1')).reasons).toEqual([
					'Two years in business are required.',
				])
				expect((await model.decide('loan: amount 50000, income 5000, years 3')).decision).toBe(
					'submitted',
				)
				expect(
					(await model.decide('loan: amount 500000, income 120000, years 3, collateral 100'))
						.decision,
				).toBe('denied')
				expect(
					(await model.decide('loan: amount 5000000, income 120000, years 3, collateral 50000'))
						.status,
				).toBe('undecided')
			} finally {
				model.destroy()
			}
		})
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

		it('documents every reusable export', () => {
			expect(report.surface).toEqual([])
			const source = requireValue(rows[0]).source
			expect(
				source
					.exports()
					.filter((symbol) => !source.surface().some((public_) => public_.name === symbol.name))
					.map((symbol) => `${symbol.keyword} ${symbol.name}`),
			).toEqual([])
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
	})
})
