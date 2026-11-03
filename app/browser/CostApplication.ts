import type { CostResult, CostRow } from '@app/core'
import type { CostSnapshot } from './types.js'
import {
	COST_COUNTS,
	COST_FACTORS,
	COST_REPETITIONS,
	predictCosts,
	tallyCostAgreement,
} from '@app/core'
import { Regressor } from '@src/core'
import { CostChart } from './CostChart.js'
import { CostSession } from './CostSession.js'
import { COST_PAGE_SIZE, COST_POLICY_LABELS } from './constants.js'
import {
	formatCostAgreement,
	formatCostDuration,
	formatCostRecord,
	formatCostVerdict,
	readCostElement,
} from './helpers.js'
import { parseCostInspection } from './parsers.js'

/** Connects the shipped browser controls to a real local execution study.
 * @example
 * const application = new CostApplication(document)
 * application.mount()
 * await application.start()
 * application.destroy()
 */
export class CostApplication {
	readonly #root: ParentNode
	readonly #listeners = new AbortController()
	readonly #measure: CostChart
	readonly #loss: CostChart
	readonly #profile = navigator.userAgent
	#session: CostSession | undefined
	#mounted = false

	constructor(root: ParentNode) {
		this.#root = root
		this.#measure = new CostChart(readCostElement<SVGSVGElement>(root, '#measure-chart'))
		this.#loss = new CostChart(readCostElement<SVGSVGElement>(root, '#loss-chart'))
	}

	/** Mounts the control listeners once and releases them when the development module reloads. */
	mount(): void {
		if (this.#mounted || this.#listeners.signal.aborted) return
		this.#mounted = true
		const root = this.#root
		import.meta.hot?.dispose(() => this.destroy())
		readCostElement<HTMLFormElement>(root, 'form#study-form').addEventListener(
			'submit',
			(event) => {
				event.preventDefault()
				void this.start()
			},
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLButtonElement>(root, 'button#abort').addEventListener(
			'click',
			() => {
				this.#session?.abort()
				readCostElement<HTMLButtonElement>(root, 'button#abort').disabled = true
				this.#text(
					'status',
					'Aborting the study and releasing its workers. Completed observations will remain visible.',
				)
			},
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLButtonElement>(root, 'button#export').addEventListener(
			'click',
			() => this.download(),
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLFormElement>(root, 'form#predict-form').addEventListener(
			'submit',
			(event) => {
				event.preventDefault()
				this.inspect()
			},
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLFormElement>(root, 'form#predict-form').addEventListener(
			'input',
			() => this.#clearPrediction(),
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLButtonElement>(root, 'button#previous').addEventListener(
			'click',
			() => this.#select(-1),
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLButtonElement>(root, 'button#next').addEventListener(
			'click',
			() => this.#select(1),
			{ signal: this.#listeners.signal },
		)
		window.addEventListener(
			'resize',
			() => {
				if (this.#session !== undefined) this.#render(this.#session.snapshot)
			},
			{ signal: this.#listeners.signal },
		)
		window.addEventListener(
			'pagehide',
			(event) => {
				if (event.persisted) this.#session?.abort()
				else this.destroy()
			},
			{ signal: this.#listeners.signal },
		)
		readCostElement<HTMLDataListElement>(root, 'datalist#subject-counts').replaceChildren(
			...COST_COUNTS.map((count) => {
				const option = document.createElement('option')
				option.value = String(count)
				return option
			}),
		)
		readCostElement<HTMLSelectElement>(root, 'select#complexity').replaceChildren(
			...COST_FACTORS.map((factors) => {
				const option = document.createElement('option')
				option.value = String(factors)
				option.textContent = `${factors} factors`
				option.selected = factors === 12
				return option
			}),
		)
		this.#text('profile-host', `${navigator.hardwareConcurrency} logical processors`)
		this.#text(
			'predict-help',
			`Train first, then use ${COST_COUNTS.join(', ')} subjects. Predictions estimate this measured grid; they do not execute work.`,
		)
		this.#text(
			'measure-caption',
			`Each point is the median of ${COST_REPETITIONS} complete executions. Worker time includes dispatch and result delivery. The horizontal axis is subjects × factors.`,
		)
	}

	/** Starts a fresh local session and retains it for later inspection. */
	async start(): Promise<void> {
		if (!this.#mounted || this.#listeners.signal.aborted) return
		this.#session?.abort()
		const session = new CostSession({ profile: this.#profile, change: this.#receive.bind(this) })
		this.#session = session
		this.#clearPrediction()
		this.#render(session.snapshot)
		await session.execute()
	}

	/** Estimates both execution paths for a validated inspector request. */
	inspect(): void {
		const result = this.#session?.snapshot.result
		if (result === undefined) return
		const count = readCostElement<HTMLInputElement>(this.#root, 'input#count')
		const factors = readCostElement<HTMLSelectElement>(this.#root, 'select#complexity')
		const request = parseCostInspection(count.value, factors.value)
		if (request === undefined) {
			count.setAttribute('aria-invalid', 'true')
			this.#text('predict-error', `Enter one measured subject count: ${COST_COUNTS.join(', ')}.`)
			count.focus()
			return
		}
		count.removeAttribute('aria-invalid')
		this.#text('predict-error', '')
		const model = readCostElement<HTMLSelectElement>(this.#root, 'select#model').value
		const linear = predictCosts(
			new Regressor(result.artifacts.linear),
			request.count,
			request.factors,
		)
		const dense = predictCosts(
			new Regressor(result.artifacts.dense),
			request.count,
			request.factors,
		)
		const prediction = model === 'linear' ? linear : dense
		const maximum = Math.max(prediction.inline, prediction.worker, Number.EPSILON)
		this.#text('predict-inline', formatCostDuration(prediction.inline))
		this.#text('predict-worker', formatCostDuration(prediction.worker))
		readCostElement<HTMLElement>(this.#root, '#predict-inline-bar').style.width =
			`${(prediction.inline / maximum) * 100}%`
		readCostElement<HTMLElement>(this.#root, '#predict-worker-bar').style.width =
			`${(prediction.worker / maximum) * 100}%`
		this.#text(
			'predict-choice',
			`${model === 'linear' ? 'Linear' : 'Small dense'} model selects ${prediction.choice === 'inline' ? 'the calling thread' : 'the worker pool'}.`,
		)
		this.#text('predict-agreement', formatCostAgreement(linear.choice, dense.choice))
		const observed = result.rows.find(
			(row) => row.count === request.count && row.factors === request.factors,
		)
		this.#text(
			'predict-evidence',
			observed === undefined
				? 'No matching observation was recorded.'
				: `Observed medians: inline ${formatCostDuration(observed.inline)}, workers ${formatCostDuration(observed.worker)}. This ${observed.split === 'test' ? 'held-out' : 'training'} row was recorded before this prediction.`,
		)
	}

	/** Downloads the completed result or the explicitly incomplete evidence as JSON. */
	download(): void {
		const snapshot = this.#session?.snapshot
		if (snapshot === undefined || snapshot.rows.length === 0) return
		const payload = snapshot.result ?? {
			version: 3,
			method: 'incomplete',
			phase: snapshot.phase,
			profile: this.#profile,
			date: new Date().toISOString(),
			rows: snapshot.rows,
			losses: snapshot.losses,
		}
		const url = URL.createObjectURL(
			new Blob([JSON.stringify(payload, undefined, 2)], { type: 'application/json' }),
		)
		const anchor = document.createElement('a')
		anchor.href = url
		anchor.download =
			snapshot.result === undefined ? 'orkestrel-cost-partial.json' : 'orkestrel-cost-result.json'
		document.body.append(anchor)
		try {
			anchor.click()
			this.#text(
				'status',
				snapshot.result === undefined
					? 'Partial evidence exported as JSON. No completed evaluation is included.'
					: 'Complete result exported as JSON, including observations, losses, policy metrics, and both fitted artifacts.',
			)
		} finally {
			anchor.remove()
			URL.revokeObjectURL(url)
		}
	}

	/** Aborts local work and releases the application's native listeners. */
	destroy(): void {
		this.#session?.abort()
		this.#session = undefined
		this.#listeners.abort()
	}

	#receive(snapshot: CostSnapshot): void {
		if (snapshot !== this.#session?.snapshot || this.#listeners.signal.aborted) return
		this.#render(snapshot)
	}

	#render(snapshot: CostSnapshot): void {
		const active = snapshot.phase === 'measure' || snapshot.phase === 'train'
		readCostElement<HTMLButtonElement>(this.#root, 'button#start').disabled = active
		readCostElement<HTMLButtonElement>(this.#root, 'button#abort').disabled = !active
		readCostElement<HTMLButtonElement>(this.#root, 'button#export').disabled =
			active || snapshot.rows.length === 0
		readCostElement<HTMLButtonElement>(this.#root, 'button#predict').disabled =
			snapshot.result === undefined
		readCostElement<HTMLFormElement>(this.#root, 'form#study-form').setAttribute(
			'aria-busy',
			String(active),
		)
		readCostElement<HTMLElement>(this.#root, '#status').classList.toggle(
			'error',
			snapshot.phase === 'failed',
		)
		readCostElement<HTMLProgressElement>(this.#root, 'progress#progress').max = snapshot.total
		readCostElement<HTMLProgressElement>(this.#root, 'progress#progress').value = snapshot.completed
		this.#text(
			'phase',
			snapshot.phase === 'measure'
				? 'Measuring'
				: snapshot.phase === 'train'
					? 'Training'
					: snapshot.phase === 'complete'
						? 'Complete'
						: snapshot.phase === 'aborted'
							? 'Aborted'
							: 'Failed',
		)
		this.#text(
			'progress-value',
			snapshot.phase === 'complete' ? 'done' : `${snapshot.completed}/${snapshot.total}`,
		)
		this.#text('status', snapshot.message)
		this.#text(
			'profile-status',
			snapshot.phase === 'complete'
				? 'Completed local study'
				: snapshot.phase === 'aborted' || snapshot.phase === 'failed'
					? 'Partial local evidence'
					: 'Collecting local evidence',
		)
		this.#text(
			'inline-value',
			snapshot.rows.length === 0
				? '—'
				: formatCostDuration(snapshot.rows.reduce((sum, row) => sum + row.inline, 0)),
		)
		this.#text(
			'worker-value',
			snapshot.rows.length === 0
				? '—'
				: formatCostDuration(snapshot.rows.reduce((sum, row) => sum + row.worker, 0)),
		)
		this.#text('parity-state', snapshot.rows.length === 0 ? 'pending' : 'verified')
		this.#text(
			'parity-value',
			snapshot.rows.length === 0
				? '—'
				: String(snapshot.rows.reduce((sum, row) => sum + row.pairs.length, 0)),
		)
		this.#text(
			'parity-caption',
			snapshot.rows.length === 0
				? 'Both paths must return the same complete result.'
				: `${snapshot.rows.length} recorded workloads passed exact output equality.`,
		)
		readCostElement<HTMLElement>(this.#root, '#measure-empty').hidden = snapshot.rows.length > 0
		this.#measure.render(
			[
				{
					name: 'Calling thread',
					tone: 'inline',
					connected: false,
					points: snapshot.rows.map((row) => ({
						x: row.count * row.factors,
						y: row.inline,
						label: `${row.count} subjects × ${row.factors} factors: ${formatCostDuration(row.inline)} inline`,
					})),
				},
				{
					name: 'Worker pool',
					tone: 'worker',
					connected: false,
					points: snapshot.rows.map((row) => ({
						x: row.count * row.factors,
						y: row.worker,
						label: `${row.count} subjects × ${row.factors} factors: ${formatCostDuration(row.worker)} in workers`,
					})),
				},
			],
			'Subjects × factors',
		)
		readCostElement<HTMLElement>(this.#root, '#loss-empty').hidden = snapshot.losses.length > 0
		const latest = snapshot.losses.at(-1)
		this.#text('loss-value', latest === undefined ? '—' : latest.loss.toExponential(3))
		this.#text(
			'epoch-value',
			latest === undefined ? 'not trained' : `${latest.model} · epoch ${latest.epoch}`,
		)
		this.#loss.render(
			[
				{
					name: 'Linear model',
					tone: 'baseline',
					connected: true,
					points: snapshot.losses
						.filter((step) => step.model === 'linear')
						.map((step) => ({
							x: step.epoch,
							y: step.loss,
							label: `Linear epoch ${step.epoch}: ${step.loss}`,
						})),
				},
				{
					name: 'Small dense model',
					tone: 'learned',
					connected: true,
					points: snapshot.losses
						.filter((step) => step.model === 'dense')
						.map((step) => ({
							x: step.epoch,
							y: step.loss,
							label: `Dense epoch ${step.epoch}: ${step.loss}`,
						})),
				},
			],
			'Epoch',
		)
		this.#renderRows(snapshot.rows)
		this.#renderComparison(snapshot.result)
	}

	#renderRows(rows: readonly CostRow[]): void {
		const page = Math.min(
			this.#session?.page ?? 0,
			Math.max(0, Math.ceil(rows.length / COST_PAGE_SIZE) - 1),
		)
		const start = page * COST_PAGE_SIZE
		const selected = rows.slice(start, start + COST_PAGE_SIZE)
		const body = readCostElement<HTMLTableSectionElement>(this.#root, 'tbody#observation-body')
		body.replaceChildren(
			...selected.map((row) => {
				const tr = document.createElement('tr')
				for (const value of [
					String(row.count),
					String(row.factors),
					row.inline.toFixed(3),
					row.worker.toFixed(3),
					row.split === 'train' ? 'Train' : 'Held out',
				]) {
					const td = document.createElement('td')
					td.textContent = value
					tr.append(td)
				}
				return tr
			}),
		)
		if (rows.length === 0) {
			const tr = document.createElement('tr')
			const td = document.createElement('td')
			td.colSpan = 5
			td.className = 'table-empty'
			td.textContent = 'No observations collected.'
			tr.append(td)
			body.append(tr)
		}
		this.#text('observation-count', `${rows.length} rows`)
		this.#text(
			'page-range',
			rows.length === 0
				? 'The study records actual executions.'
				: `${start + 1}–${start + selected.length} of ${rows.length} observations`,
		)
		readCostElement<HTMLButtonElement>(this.#root, 'button#previous').disabled = page === 0
		readCostElement<HTMLButtonElement>(this.#root, 'button#next').disabled =
			start + COST_PAGE_SIZE >= rows.length
	}

	#renderComparison(result: CostResult | undefined): void {
		readCostElement<HTMLElement>(this.#root, '#comparison-empty').hidden = result !== undefined
		readCostElement<HTMLElement>(this.#root, '#comparison-results').hidden = result === undefined
		if (result === undefined) {
			this.#text('evaluation-count', 'awaiting evaluation')
			return
		}
		this.#text(
			'evaluation-count',
			`${result.rows.filter((row) => row.split === 'test').length} held-out workloads`,
		)
		const maximum = Math.max(Number.EPSILON, ...result.metrics.map((metric) => metric.regret))
		readCostElement<HTMLElement>(this.#root, '#comparison-bars').replaceChildren(
			...result.metrics.map((metric) => {
				const row = document.createElement('div')
				row.className = 'comparison-row'
				const label = document.createElement('span')
				label.textContent = COST_POLICY_LABELS[metric.policy]
				const detail = document.createElement('span')
				detail.className = 'policy-details'
				detail.textContent = `${metric.correct}/${metric.count} fastest routes · total ${formatCostDuration(metric.duration)} · route regret ${formatCostDuration(metric.route)} · overhead ${formatCostDuration(metric.overhead)}`
				label.append(detail)
				const track = document.createElement('div')
				track.className = 'bar-track'
				track.setAttribute('aria-hidden', 'true')
				const bar = document.createElement('div')
				bar.className = `bar ${metric.policy === 'worker' ? 'worker' : metric.policy === 'dense' ? 'learned' : 'baseline'}`
				bar.style.width = `${(metric.regret / maximum) * 100}%`
				track.append(bar)
				const value = document.createElement('strong')
				value.className = 'mono'
				value.textContent = formatCostDuration(metric.regret)
				value.title = `Mean regret: ${formatCostDuration(metric.mean)}. Median: ${formatCostDuration(metric.median)}. Nearest-rank p95: ${formatCostDuration(metric.p95)}. Maximum: ${formatCostDuration(metric.maximum)}.`
				row.append(label, track, value)
				return row
			}),
		)
		const dense = result.metrics.find((metric) => metric.policy === 'dense')
		const threshold = result.metrics.find((metric) => metric.policy === 'threshold')
		if (dense === undefined || threshold === undefined) {
			this.#text('comparison-verdict', 'The completed result lacks a dense or threshold metric.')
			this.#text('comparison-agreement', '')
			return
		}
		this.#text('comparison-verdict', formatCostVerdict(dense.duration, threshold.duration))
		this.#text('comparison-agreement', formatCostRecord(tallyCostAgreement(dense, result.disputed)))
	}

	#select(change: number): void {
		const session = this.#session
		if (session === undefined) return
		const maximum = Math.max(0, Math.ceil(session.snapshot.rows.length / COST_PAGE_SIZE) - 1)
		session.select(Math.min(maximum, session.page + change))
		this.#renderRows(session.snapshot.rows)
	}

	#clearPrediction(): void {
		readCostElement<HTMLInputElement>(this.#root, 'input#count').removeAttribute('aria-invalid')
		this.#text('predict-error', '')
		this.#text('predict-inline', '—')
		this.#text('predict-worker', '—')
		readCostElement<HTMLElement>(this.#root, '#predict-inline-bar').style.width = '0%'
		readCostElement<HTMLElement>(this.#root, '#predict-worker-bar').style.width = '0%'
		this.#text(
			'predict-choice',
			this.#session?.snapshot.result === undefined
				? 'No fitted model'
				: 'Choose Predict cost to update the estimate.',
		)
		this.#text('predict-agreement', '')
		this.#text('predict-evidence', 'Predictions will be shown separately from recorded timings.')
	}

	#text(id: string, value: string): void {
		readCostElement<HTMLElement>(this.#root, `#${id}`).textContent = value
	}
}
