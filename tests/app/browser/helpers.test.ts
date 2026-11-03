import {
	computeCostExtent,
	formatCostDuration,
	formatCostTick,
	projectCostPoint,
	readCostElement,
} from '@app/browser'
import { describe, expect, it } from 'vitest'

describe('browser evidence helpers', () => {
	it('keeps small measurements visible and names the duration unit', () => {
		expect(formatCostDuration(0.125)).toBe('0.125 ms')
		expect(formatCostDuration(15.25)).toBe('15.3 ms')
		expect(formatCostTick(0.001)).toBe('1.0e-3')
		expect(formatCostTick(4.25)).toBe('4.25')
	})

	it('derives chart bounds from every series and projects a shared origin', () => {
		expect(computeCostExtent([])).toEqual({ x: 1, y: 1 })
		const extent = computeCostExtent([
			{
				name: 'inline',
				tone: 'inline',
				connected: false,
				points: [{ x: 8, y: 2, label: 'First' }],
			},
			{
				name: 'workers',
				tone: 'worker',
				connected: false,
				points: [{ x: 16, y: 4, label: 'Second' }],
			},
		])
		expect(extent).toEqual({ x: 16, y: 4 })
		expect(projectCostPoint({ x: 0, y: 0, label: 'Origin' }, extent)).toEqual({
			x: 62,
			y: 250,
			label: 'Origin',
		})
		expect(projectCostPoint({ x: 16, y: 4, label: 'Maximum' }, extent)).toEqual({
			x: 776,
			y: 22,
			label: 'Maximum',
		})
		expect(
			projectCostPoint({ x: 8, y: 2, label: 'Center' }, extent, {
				width: 300,
				height: 200,
				left: 40,
				right: 20,
				top: 20,
				bottom: 40,
			}),
		).toEqual({ x: 160, y: 90, label: 'Center' })
	})

	it('refuses missing required markup rather than silently dropping an update', () => {
		const host = document.createElement('section')
		expect(() => readCostElement(host, '#absent')).toThrow('The study page is missing #absent.')
		const button = document.createElement('button')
		host.append(button)
		expect(readCostElement(host, 'button')).toBe(button)
	})
})
