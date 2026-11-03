import type { CostAgreement, CostMetric, CostVenue } from '@app/core'
import type { CostExtent, CostFrame, CostPoint, CostSeries } from './types.js'
import { CostError, findCostDisputes } from '@app/core'
import { COST_PLOT } from './constants.js'

/** Reads one required native element from the shipped document.
 * @example
 * const form = readCostElement<HTMLFormElement>(document, 'form#study-form')
 */
export function readCostElement<T extends Element>(root: ParentNode, selector: string): T {
	const element = root.querySelector<T>(selector)
	if (element === null) throw new CostError(`The study page is missing ${selector}.`, 'STATE')
	return element
}

/** Formats an elapsed duration without hiding submillisecond measurements.
 * @example
 * formatCostDuration(1.25) // '1.250 ms'
 */
export function formatCostDuration(value: number): string {
	return `${value.toLocaleString('en-US', {
		minimumFractionDigits: value < 10 ? 3 : 1,
		maximumFractionDigits: value < 10 ? 3 : 1,
	})} ms`
}

/** States which of the small dense model and its control used less replay time, and whether routes or overhead decided it.
 * @example
 * formatCostVerdict(dense, threshold) // 'The fitted threshold used 2.000 ms less total replay time ...'
 */
export function formatCostVerdict(dense: CostMetric, threshold: CostMetric): string {
	const won = dense.duration < threshold.duration
	const winner = won ? 'small dense model' : 'fitted threshold'
	const loser = won ? 'fitted threshold' : 'small dense model'
	const gap = formatCostDuration(Math.abs(threshold.duration - dense.duration))
	const same = findCostDisputes(dense, threshold).length === 0
	if (gap === formatCostDuration(0))
		return `The small dense model and the fitted threshold chose ${same ? 'the same route on every held-out workload' : 'different routes'}, and their total replay times match at this page's precision in this run.`
	return same
		? `The small dense model and the fitted threshold chose the same route on every held-out workload, so decision overhead alone separates them: the ${winner} used ${gap} less in this run.`
		: `The ${winner} used ${gap} less total replay time than the ${loser} in this run. Confirm on independent sessions before deployment.`
}

/** States the small dense model's record where the linear model agreed and where it disagreed.
 * @example
 * formatCostRecord({ agreed: { correct: 4, count: 5 }, disputed: { correct: 0, count: 1 } })
 */
export function formatCostRecord(agreement: CostAgreement): string {
	const { agreed, disputed } = agreement
	return disputed.count === 0
		? `The linear and small dense models agreed on every held-out workload, and the small dense model chose the fastest route on ${agreed.correct} of ${agreed.count}.`
		: `The small dense model chose the fastest route on ${agreed.correct} of ${agreed.count} workloads where the linear model agreed, and ${disputed.correct} of ${disputed.count} where it disagreed.`
}

/** States whether the fitted models chose the same route, and claims nothing about which is right.
 * @example
 * formatCostAgreement('inline', 'inline') // 'The linear and small dense models chose the same route.'
 */
export function formatCostAgreement(linear: CostVenue, dense: CostVenue): string {
	return linear === dense
		? 'The linear and small dense models chose the same route.'
		: 'The linear and small dense models chose different routes.'
}

/** Formats a chart tick while preserving small positive values.
 * @example
 * formatCostTick(0.001) // '1.0e-3'
 */
export function formatCostTick(value: number): string {
	if (value > 0 && value < 0.01) return value.toExponential(1)
	return value.toLocaleString('en-US', { maximumFractionDigits: value < 10 ? 2 : 0 })
}

/** Derives a zero-based chart extent from the supplied observations.
 * @example
 * computeCostExtent([]) // { x: 1, y: 1 }
 */
export function computeCostExtent(series: readonly CostSeries[]): CostExtent {
	const points = series.flatMap((entry) => entry.points)
	return {
		x: Math.max(1, ...points.map((point) => point.x)),
		y: points.length === 0 ? 1 : Math.max(Number.EPSILON, ...points.map((point) => point.y)),
	}
}

/** Projects an observation into the chart's fixed coordinate space.
 * @example
 * projectCostPoint({ x: 0, y: 0, label: 'origin' }, { x: 10, y: 10 }).x // 62
 */
export function projectCostPoint(
	point: CostPoint,
	extent: CostExtent,
	frame: CostFrame = COST_PLOT,
): CostPoint {
	return {
		x: frame.left + (point.x / extent.x) * (frame.width - frame.left - frame.right),
		y:
			frame.height -
			frame.bottom -
			(point.y / extent.y) * (frame.height - frame.top - frame.bottom),
		label: point.label,
	}
}
