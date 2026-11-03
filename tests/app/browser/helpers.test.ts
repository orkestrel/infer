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
import { buildCostRow, buildCostSelection, summarizeCostSelections } from '@app/core'
import { describe, expect, it } from 'vitest'

describe('browser evidence helpers', () => {
	it('names the winner when routes differ, and asks for independent sessions either way', () => {
		const row = buildCostRow({ id: 'case', family: 'f', split: 'test', count: 64, factors: 4 }, [
			{ inline: 2, worker: 5, order: ['inline', 'worker'] },
		])
		const inline = buildCostSelection(row, 'inline', 0)
		const worker = buildCostSelection(row, 'worker', 0)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [inline]),
				summarizeCostSelections('threshold', [worker]),
			),
		).toBe(
			'The small dense model used 3.000 ms less total replay time than the fitted threshold in this run. Confirm on independent sessions before deployment.',
		)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [worker]),
				summarizeCostSelections('threshold', [inline]),
			),
		).toBe(
			'The fitted threshold used 3.000 ms less total replay time than the small dense model in this run. Confirm on independent sessions before deployment.',
		)
	})

	it('says overhead alone decided the replay when both chose the same routes', () => {
		const row = buildCostRow({ id: 'case', family: 'f', split: 'test', count: 64, factors: 4 }, [
			{ inline: 2, worker: 5, order: ['inline', 'worker'] },
		])
		const cheap = buildCostSelection(row, 'inline', 0.1)
		const costly = buildCostSelection(row, 'inline', 0.2)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [costly]),
				summarizeCostSelections('threshold', [cheap]),
			),
		).toBe(
			'The small dense model and the fitted threshold chose the same route on every held-out workload, so decision overhead alone separates them: the fitted threshold used 0.100 ms less in this run.',
		)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [cheap]),
				summarizeCostSelections('threshold', [costly]),
			),
		).toContain('the small dense model used 0.100 ms less')
	})

	it('names no winner when the totals match at the displayed precision', () => {
		const row = buildCostRow({ id: 'case', family: 'f', split: 'test', count: 64, factors: 4 }, [
			{ inline: 2, worker: 2, order: ['inline', 'worker'] },
		])
		const inline = buildCostSelection(row, 'inline', 0)
		const worker = buildCostSelection(row, 'worker', 0)
		const below = buildCostSelection(row, 'inline', 0.0001)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [inline]),
				summarizeCostSelections('threshold', [inline]),
			),
		).toBe(
			"The small dense model and the fitted threshold chose the same route on every held-out workload, and their total replay times match at this page's precision in this run.",
		)
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [below]),
				summarizeCostSelections('threshold', [inline]),
			),
		).toContain('match at this page')
		expect(
			formatCostVerdict(
				summarizeCostSelections('dense', [inline]),
				summarizeCostSelections('threshold', [worker]),
			),
		).toBe(
			"The small dense model and the fitted threshold chose different routes, and their total replay times match at this page's precision in this run.",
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

	it('states whether the fitted models chose the same route, with no claim about which is right', () => {
		expect(formatCostAgreement('inline', 'inline')).toContain('the same route')
		expect(formatCostAgreement('worker', 'worker')).toContain('the same route')
		expect(formatCostAgreement('inline', 'worker')).toContain('different routes')
		expect(formatCostAgreement('worker', 'inline')).toContain('different routes')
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
