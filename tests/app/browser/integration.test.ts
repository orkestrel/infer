import { waitForCondition } from '@orkestrel/test'
import {
	clickAccessible,
	createPortfolio,
	expandCaptures,
	isRendered,
	pressKeys,
	readPage,
	readPixels,
	readRefusal,
	readStyle,
	resolveAccessible,
	traverseAccessible,
	typeAccessible,
} from '@orkestrel/test/browser'
import { page } from 'vitest/browser'
import { describe, expect, inject, it } from 'vitest'
import { createCostFixture } from '../../setupBrowser.js'

const VARIANT = inject('variant')
const VARIANTS = inject('variants')
const CAPTURE = inject('capture')

describe('browser execution study journey', () => {
	it('collects real evidence, validates inspection, and remains usable across the declared viewports', async () => {
		const fixture = createCostFixture()
		const states = [
			'study-ready',
			'study-aborted',
			'study-complete',
			'study-validation',
			'study-inspection',
		]
		const placed: string[] = []
		const portfolio = createPortfolio({
			states,
			variants: VARIANTS,
			variant: VARIANT,
			directory: '../../../tmp/captures/states',
			enabled: CAPTURE,
		})
		try {
			const heading = page
				.getByRole('heading', { name: 'Execution cost study', exact: true, level: 1 })
				.element()
			const charts = page.getByRole('img').elements()
			const heights = charts.map((chart) => readPixels(chart, 'height'))
			expect(isRendered(heading)).toBe(true)
			expect(charts).toHaveLength(2)
			expect(heights.every((height) => height > 0)).toBe(true)
			expect(readPage()).toContain('No study collected')
			expect(readPage()).toContain('No observations collected.')
			expect(readRefusal('button', 'Abort')).toBe(
				'Interactive target "Abort" is not visible and focus-reachable',
			)
			expect(readRefusal('button', 'Export result')).toBe(
				'Interactive target "Export result" is not visible and focus-reachable',
			)
			expect(readRefusal('button', 'Predict cost')).toBe(
				'Interactive target "Predict cost" is not visible and focus-reachable',
			)
			expect(readRefusal('Publish model')).toBe(
				'No interactive element has the accessible name "Publish model"',
			)
			await traverseAccessible('Start study')
			expect(document.activeElement).toBe(resolveAccessible('button', 'Start study'))
			await portfolio.place('study-ready')
			placed.push('study-ready')
			await pressKeys('{Enter}')
			await waitForCondition(
				'study exposes its abort control',
				() => readRefusal('button', 'Abort') === undefined,
			)
			expect(charts.map((chart) => readPixels(chart, 'height'))).toEqual(heights)
			expect(readRefusal('button', 'Start study')).toBe(
				'Interactive target "Start study" is not visible and focus-reachable',
			)
			await clickAccessible('button', 'Abort')
			await waitForCondition(
				'aborted study releases its controls',
				() =>
					readPage().includes('Study aborted.') &&
					readRefusal('button', 'Start study') === undefined,
			)
			expect(readPage()).not.toContain('Study complete.')
			expect(readRefusal('button', 'Abort')).toBe(
				'Interactive target "Abort" is not visible and focus-reachable',
			)
			await portfolio.place('study-aborted')
			placed.push('study-aborted')

			await clickAccessible('button', 'Start study')
			await waitForCondition(
				'real measurements and both fits complete',
				() => readPage().includes('Study complete.') && readPage().includes('15 rows'),
				{ budget: 30000 },
			)
			expect(charts.map((chart) => readPixels(chart, 'height'))).toEqual(heights)
			expect(readPage()).toContain('6 held-out workloads')
			expect(readPage()).toContain('Always inline')
			expect(readPage()).toContain('Always workers')
			expect(readPage()).toContain('Linear model')
			expect(readPage()).toContain('Small dense')
			expect(readPage()).toContain('Fitted threshold')
			expect(readPage()).not.toContain('Cost formula')
			expect(readPage()).toContain('than the fitted threshold')
			expect(readPage()).toContain('fastest route')
			expect(readPage()).toContain('route regret')
			expect(readPage()).toContain('No confidence or calibrated acceptance rate is claimed.')
			expect(readPage()).not.toContain('No observations collected.')
			expect(readPage()).not.toContain('No study collected')
			expect(readRefusal('button', 'Export result')).toBeUndefined()
			expect(readRefusal('button', 'Predict cost')).toBeUndefined()
			await portfolio.place('study-complete')
			placed.push('study-complete')
			await clickAccessible('button', 'Next observations')
			await waitForCondition('observation page advances', () =>
				readPage().includes('10–15 of 15 observations'),
			)
			expect(readRefusal('button', 'Next observations')).toBe(
				'Interactive target "Next observations" is not visible and focus-reachable',
			)
			await clickAccessible('button', 'Previous observations')
			await waitForCondition('observation page returns', () =>
				readPage().includes('1–9 of 15 observations'),
			)

			await traverseAccessible('Subjects')
			await typeAccessible('Subjects', '9')
			await clickAccessible('button', 'Predict cost')
			await waitForCondition('inspector explains its measured input boundary', () =>
				readPage().includes('Enter one measured subject count: 8, 32, 64, 128, 256.'),
			)
			expect(resolveAccessible('spinbutton', 'Subjects').getAttribute('aria-invalid')).toBe('true')
			expect(document.activeElement).toBe(resolveAccessible('spinbutton', 'Subjects'))
			await portfolio.place('study-validation')
			placed.push('study-validation')
			await typeAccessible('Subjects', '64')
			await clickAccessible('button', 'Predict cost')
			await waitForCondition(
				'the fitted model provides a route estimate',
				() =>
					readPage().includes('Small dense model selects') &&
					readPage().includes('Observed medians:'),
			)
			expect(resolveAccessible('spinbutton', 'Subjects').getAttribute('aria-invalid')).toBeNull()
			expect(readPage()).not.toContain('Enter one measured subject count:')
			expect(readPage()).toContain('held-out row was recorded before this prediction.')
			expect(readPage()).toContain('linear and small dense models')
			await portfolio.place('study-inspection')
			placed.push('study-inspection')

			const measured: string[] = []
			for (const variant of VARIANTS) {
				await page.viewport(variant.width, variant.height)
				expect(readStyle(heading, 'display')).toBe('block')
				expect(window.innerWidth).toBe(variant.width)
				expect(document.documentElement.scrollWidth).toBeLessThanOrEqual(window.innerWidth)
				expect(isRendered(resolveAccessible('button', 'Predict cost'))).toBe(true)
				measured.push(variant.name)
			}
			expect(measured).toEqual(VARIANTS.map(({ name }) => name))
			expect(placed).toEqual(states)
			expect(portfolio.files).toEqual(expandCaptures(states, VARIANTS))
			const expected = CAPTURE
				? expandCaptures(
						states,
						VARIANTS.filter(({ name }) => name === VARIANT),
					)
				: []
			expect(portfolio.paths.map((path) => path.replaceAll('\\', '/').split('/').at(-1))).toEqual(
				expected,
			)
		} finally {
			fixture.application.destroy()
			fixture.host.remove()
			const variant = VARIANTS.find(({ name }) => name === VARIANT)
			if (variant !== undefined) await page.viewport(variant.width, variant.height)
		}
	})
})
