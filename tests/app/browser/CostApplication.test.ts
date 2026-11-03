import { createCostFixture } from '../../setupBrowser.js'
import { waitForCondition } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'

describe('browser study lifecycle', () => {
	it('retains working controls after a persisted pagehide and pageshow', async () => {
		const fixture = createCostFixture()
		try {
			const first = fixture.application.start()
			window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }))
			await first
			expect(fixture.host.querySelector('#phase')?.textContent).toBe('Aborted')
			window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))
			const start = fixture.host.querySelector('button#start')
			const abort = fixture.host.querySelector('button#abort')
			if (!(start instanceof HTMLButtonElement) || !(abort instanceof HTMLButtonElement))
				throw new Error('The shipped study controls are absent.')
			expect(start.disabled).toBe(false)
			start.click()
			expect(fixture.host.querySelector('#phase')?.textContent).toBe('Measuring')
			expect(start.disabled).toBe(true)
			expect(abort.disabled).toBe(false)
			abort.click()
			await waitForCondition(
				'restored study releases its restarted workers',
				() => fixture.host.querySelector('#phase')?.textContent === 'Aborted',
			)
			expect(start.disabled).toBe(false)
			expect(abort.disabled).toBe(true)
		} finally {
			fixture.application.destroy()
			fixture.host.remove()
		}
	})

	it('aborts real initialization, preserves the refusal state, and permits a subsequent complete study', async () => {
		const fixture = createCostFixture()
		try {
			const first = fixture.application.start()
			const abort = fixture.host.querySelector('button#abort')
			if (!(abort instanceof HTMLButtonElement))
				throw new Error('The shipped abort control is absent.')
			expect(abort.disabled).toBe(false)
			abort.click()
			await first
			expect(fixture.host.querySelector('#phase')?.textContent).toBe('Aborted')
			expect(fixture.host.querySelector('#status')?.textContent).toContain('no final comparison')
			expect(fixture.host.querySelector('#comparison-results')?.hasAttribute('hidden')).toBe(true)
			await fixture.application.start()
			expect(fixture.host.querySelector('#phase')?.textContent).toBe('Complete')
			expect(fixture.host.querySelector('#observation-count')?.textContent).toBe('15 rows')
			expect(fixture.host.querySelector('#parity-value')?.textContent).toBe('45')
			expect(fixture.host.querySelector('#evaluation-count')?.textContent).toBe(
				'6 held-out workloads',
			)
			expect(fixture.host.querySelectorAll('#comparison-bars .comparison-row')).toHaveLength(5)
			expect(fixture.host.querySelectorAll('#loss-chart path')).toHaveLength(2)
			expect(fixture.host.querySelector('#comparison-verdict')?.textContent).toContain(
				'fitted threshold',
			)
			expect(fixture.host.querySelector('#comparison-agreement')?.textContent).toContain(
				'fastest route',
			)
			fixture.application.inspect()
			expect(fixture.host.querySelector('#predict-choice')?.textContent).toContain(
				'Small dense model selects',
			)
			expect(fixture.host.querySelector('#predict-agreement')?.textContent).toContain(
				'linear and small dense models',
			)
			expect(fixture.host.querySelector('#predict-evidence')?.textContent).toContain('held-out row')
			expect(fixture.host.querySelector('#predict-inline')?.textContent).toMatch(/\d.* ms$/)
		} finally {
			fixture.application.destroy()
			fixture.host.remove()
		}
	})
})
