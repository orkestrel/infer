import { waitForDelay } from '@orkestrel/test'
import { yieldRegressionTurn } from '@src/core'
import { createCostFixture } from './setupBrowser.js'
import { describe, expect, it } from 'vitest'

describe('event-loop turn in Chromium', () => {
	it('yields past pending microtasks and lets a pending host timer fire', async () => {
		const order: string[] = []
		const microtasks = Array.from({ length: 64 })
			.reduce<Promise<void>>((chain) => chain.then(() => undefined), Promise.resolve())
			.then(() => order.push('microtasks'))
		await yieldRegressionTurn()
		order.push('turn')
		const timer = waitForDelay(1).then(() => order.push('timer'))
		await Array.from({ length: 5000 }).reduce<Promise<void>>(
			(chain) => chain.then(yieldRegressionTurn),
			Promise.resolve(),
		)
		order.push('turns')
		await Promise.all([microtasks, timer])
		expect(order).toEqual(['microtasks', 'turn', 'timer', 'turns'])
	})
})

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
