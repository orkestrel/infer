/** Bounds the number of observations shown on one table page.
 * @example
 * const first = rows.slice(0, COST_PAGE_SIZE)
 */
export const COST_PAGE_SIZE = 9

/** Defines the chart's stable drawing geometry.
 * @example
 * const width = COST_PLOT.width
 */
export const COST_PLOT = Object.freeze({
	width: 800,
	height: 300,
	left: 62,
	right: 24,
	top: 22,
	bottom: 50,
})

/** Identifies the browser's native SVG element namespace.
 * @example
 * const group = document.createElementNS(COST_SVG_NAMESPACE, 'g')
 */
export const COST_SVG_NAMESPACE = 'http://www.w3.org/2000/svg'

/** Names the fixed, fitted-rule, formula, and model controls in the measured comparison.
 * @example
 * COST_POLICY_LABELS.dense // 'Small dense'
 */
export const COST_POLICY_LABELS = Object.freeze({
	inline: 'Always inline',
	worker: 'Always workers',
	threshold: 'Fitted threshold',
	formula: 'Cost formula',
	linear: 'Linear model',
	dense: 'Small dense',
})
