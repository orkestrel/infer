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
