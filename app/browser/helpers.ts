import type { CostAgreement, CostVenue } from '@app/core'
import type { CostExtent, CostFrame, CostPoint, CostSeries } from './types.js'
import { CostError } from '@app/core'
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

/** States which of the small dense model and its control used less total replay time.
 * @example
 * formatCostVerdict(10, 12) // 'The small dense model selected 2.000 ms less ...'
 */
export function formatCostVerdict(dense: number, threshold: number): string {
	return dense < threshold
		? `The small dense model selected ${formatCostDuration(threshold - dense)} less total replay time than the fitted threshold in this run. Confirm on independent sessions before deployment.`
		: `The fitted threshold used ${formatCostDuration(dense - threshold)} less total replay time than the small dense model in this run. Keep the threshold.`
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

/** States whether the fitted models chose the same route, because a dispute lowers trust in a choice.
 * @example
 * formatCostAgreement('inline', 'inline') // 'The linear and small dense models agree on this route.'
 */
export function formatCostAgreement(linear: CostVenue, dense: CostVenue): string {
	return linear === dense
		? 'The linear and small dense models agree on this route.'
		: 'The linear and small dense models disagree here, so treat this choice as less certain.'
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
