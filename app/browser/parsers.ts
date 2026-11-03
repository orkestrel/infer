import type { CostInspection } from './types.js'
import { COST_COUNTS, COST_FACTORS } from '@app/core'

/** Reads an inspector request only when both values belong to the measured grid.
 * @example
 * parseCostInspection('64', '12') // { count: 64, factors: 12 }
 */
export function parseCostInspection(count: string, factors: string): CostInspection | undefined {
	const subjects = Number(count)
	const terms = Number(factors)
	if (!COST_COUNTS.includes(subjects) || !COST_FACTORS.includes(terms)) return undefined
	return { count: subjects, factors: terms }
}
