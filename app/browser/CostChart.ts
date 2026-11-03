import type { CostSeries } from './types.js'
import { COST_PLOT, COST_SVG_NAMESPACE } from './constants.js'
import { computeCostExtent, formatCostTick, projectCostPoint } from './helpers.js'

/** Renders recorded values as an accessible native SVG chart.
 * @example
 * const chart = new CostChart(svg)
 * chart.render(series, 'Subjects × factors')
 */
export class CostChart {
	readonly #element: SVGSVGElement
	readonly #group: SVGGElement

	constructor(element: SVGSVGElement) {
		this.#element = element
		this.#group = document.createElementNS(COST_SVG_NAMESPACE, 'g')
		this.#element.append(this.#group)
	}

	/** Draws the supplied series without generating additional observations. */
	render(series: readonly CostSeries[], label: string): void {
		const frame = { ...COST_PLOT, width: Math.max(250, this.#element.clientWidth) }
		const extent = computeCostExtent(series)
		this.#element.setAttribute('viewBox', `0 0 ${frame.width} ${frame.height}`)
		this.#group.replaceChildren()
		for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
			const point = projectCostPoint(
				{ x: fraction * extent.x, y: fraction * extent.y, label: '' },
				extent,
				frame,
			)
			const grid = document.createElementNS(COST_SVG_NAMESPACE, 'line')
			grid.setAttribute('x1', String(frame.left))
			grid.setAttribute('x2', String(frame.width - frame.right))
			grid.setAttribute('y1', String(point.y))
			grid.setAttribute('y2', String(point.y))
			grid.setAttribute('class', 'grid')
			const vertical = document.createElementNS(COST_SVG_NAMESPACE, 'text')
			vertical.setAttribute('x', String(frame.left - 10))
			vertical.setAttribute('y', String(point.y + 4))
			vertical.setAttribute('text-anchor', 'end')
			vertical.textContent = formatCostTick(fraction * extent.y)
			const horizontal = document.createElementNS(COST_SVG_NAMESPACE, 'text')
			horizontal.setAttribute('x', String(point.x))
			horizontal.setAttribute('y', String(frame.height - frame.bottom + 22))
			horizontal.setAttribute('text-anchor', 'middle')
			horizontal.textContent = formatCostTick(fraction * extent.x)
			this.#group.append(grid, vertical, horizontal)
		}
		const caption = document.createElementNS(COST_SVG_NAMESPACE, 'text')
		caption.setAttribute('x', String((frame.width + frame.left - frame.right) / 2))
		caption.setAttribute('y', String(frame.height - 6))
		caption.setAttribute('text-anchor', 'middle')
		caption.textContent = label
		this.#group.append(caption)
		for (const entry of series) {
			const points = entry.points.map((point) => projectCostPoint(point, extent, frame))
			if (entry.connected && points.length > 1) {
				const path = document.createElementNS(COST_SVG_NAMESPACE, 'path')
				path.setAttribute('class', entry.tone)
				path.setAttribute(
					'd',
					points
						.map((point, index) => `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`)
						.join(' '),
				)
				path.setAttribute('aria-label', entry.name)
				this.#group.append(path)
			}
			for (const point of points) {
				if (entry.connected && points.length > 1) continue
				const dot = document.createElementNS(
					COST_SVG_NAMESPACE,
					entry.tone === 'worker' ? 'rect' : 'circle',
				)
				if (dot instanceof SVGRectElement) {
					dot.setAttribute('x', String(point.x - 3.5))
					dot.setAttribute('y', String(point.y - 3.5))
					dot.setAttribute('width', '7')
					dot.setAttribute('height', '7')
				} else {
					dot.setAttribute('cx', String(point.x))
					dot.setAttribute('cy', String(point.y))
					dot.setAttribute('r', '3.5')
				}
				dot.setAttribute('class', entry.tone)
				const title = document.createElementNS(COST_SVG_NAMESPACE, 'title')
				title.textContent = point.label
				dot.append(title)
				this.#group.append(dot)
			}
		}
	}
}
