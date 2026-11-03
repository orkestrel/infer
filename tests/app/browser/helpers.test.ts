import {
	computeCostExtent,
	formatCostAgreement,
	formatCostDuration,
	formatCostRecord,
	formatCostTick,
	formatCostVerdict,
	projectCostPoint,
	readCostElement,
} from '@app/browser'
import { describe, expect, it } from 'vitest'

describe('browser evidence helpers', () => {
	it('names the winner of the replay and tells a reader what to do about it', () => {
		expect(formatCostVerdict(10, 12)).toBe(
			'The small dense model selected 2.000 ms less total replay time than the fitted threshold in this run. Confirm on independent sessions before deployment.',
		)
		expect(formatCostVerdict(12, 10)).toBe(
			'The fitted threshold used 2.000 ms less total replay time than the small dense model in this run. Keep the threshold.',
		)
	})

	it('reports the dense record by agreement, and says so when the models never disagreed', () => {
		expect(
			formatCostRecord({ agreed: { correct: 4, count: 5 }, disputed: { correct: 0, count: 1 } }),
		).toBe(
			'The small dense model chose the fastest route on 4 of 5 workloads where the linear model agreed, and 0 of 1 where it disagreed.',
		)
		expect(
			formatCostRecord({ agreed: { correct: 5, count: 6 }, disputed: { correct: 0, count: 0 } }),
		).toBe(
			'The linear and small dense models agreed on every held-out workload, and the small dense model chose the fastest route on 5 of 6.',
		)
	})

	it('marks a choice as less certain only where the fitted models disagree', () => {
		expect(formatCostAgreement('inline', 'inline')).toContain('agree on this route')
		expect(formatCostAgreement('worker', 'worker')).toContain('agree on this route')
		expect(formatCostAgreement('inline', 'worker')).toContain('less certain')
		expect(formatCostAgreement('worker', 'inline')).toContain('less certain')
	})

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
