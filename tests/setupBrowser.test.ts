import { createCostFixture } from './setupBrowser.js'
import { describe, expect, it } from 'vitest'

describe('cost browser fixture', () => {
	it('mounts the shipped page and permits explicit teardown', () => {
		const fixture = createCostFixture()
		try {
			expect(fixture.host.querySelector('h1')?.textContent).toBe('Execution cost study')
			expect(fixture.host.querySelectorAll('script')).toHaveLength(0)
			expect(fixture.host.querySelectorAll('#subject-counts option')).toHaveLength(5)
			expect(fixture.host.querySelectorAll('#complexity option')).toHaveLength(3)
		} finally {
			fixture.application.destroy()
			fixture.host.remove()
		}
		expect(fixture.host.isConnected).toBe(false)
	})
})
