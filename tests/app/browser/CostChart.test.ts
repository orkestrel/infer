import { CostChart } from '@app/browser'
import { describe, expect, it } from 'vitest'

describe('cost chart', () => {
	it('keeps exact observations available and uses separate shapes for each execution path', () => {
		const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
		const title = document.createElementNS('http://www.w3.org/2000/svg', 'title')
		title.textContent = 'Measured cost'
		svg.append(title)
		document.body.append(svg)
		try {
			const chart = new CostChart(svg)
			chart.render(
				[
					{
						name: 'Calling thread',
						tone: 'inline',
						connected: false,
						points: [{ x: 8, y: 2, label: '8 subjects, 2 ms inline' }],
					},
					{
						name: 'Worker pool',
						tone: 'worker',
						connected: false,
						points: [{ x: 8, y: 3, label: '8 subjects, 3 ms in workers' }],
					},
				],
				'Subjects',
			)
			expect(svg.querySelectorAll('circle.inline')).toHaveLength(1)
			expect(svg.querySelectorAll('rect.worker')).toHaveLength(1)
			expect(svg.querySelector('circle title')?.textContent).toBe('8 subjects, 2 ms inline')
			expect(svg.querySelector('rect title')?.textContent).toBe('8 subjects, 3 ms in workers')
			expect(svg.firstChild).toBe(title)
			chart.render(
				[
					{
						name: 'Loss',
						tone: 'learned',
						connected: true,
						points: [
							{ x: 0, y: 1, label: 'Initial' },
							{ x: 1, y: 0.5, label: 'Epoch 1' },
						],
					},
				],
				'Epoch',
			)
			expect(svg.querySelectorAll('circle, rect')).toHaveLength(0)
			expect(svg.querySelector('path')?.getAttribute('d')).toMatch(/^M .+ L /)
			expect(svg.textContent).toContain('Epoch')
		} finally {
			svg.remove()
		}
	})
})
