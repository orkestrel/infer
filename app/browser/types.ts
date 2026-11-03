import type { CostLoss, CostResult, CostRow } from '@app/core'

/** Names a browser study's visible lifecycle.
 * @example
 * const phase: CostSessionPhase = 'measure'
 */
export type CostSessionPhase = 'measure' | 'train' | 'complete' | 'aborted' | 'failed'

/** Carries a browser study's recorded evidence and lifecycle.
 * @example
 * const rows = snapshot.rows
 */
export interface CostSnapshot {
	readonly phase: CostSessionPhase
	readonly rows: readonly CostRow[]
	readonly losses: readonly CostLoss[]
	readonly result?: CostResult
	readonly message: string
	readonly completed: number
	readonly total: number
}

/** Receives a browser study's observable state after each step.
 * @example
 * const change: CostChangeHandler = (snapshot) => console.log(snapshot.phase)
 */
export type CostChangeHandler = (snapshot: CostSnapshot) => void

/** Configures a browser study's local evidence session.
 * @example
 * const options: CostSessionOptions = { profile: 'Browser', change: console.log }
 */
export interface CostSessionOptions {
	readonly profile: string
	readonly change: CostChangeHandler
}

/** Carries one exact chart coordinate and its accessible label.
 * @example
 * const point: CostPoint = { x: 8, y: 2, label: '8 subjects: 2 ms' }
 */
export interface CostPoint {
	readonly x: number
	readonly y: number
	readonly label: string
}

/** Describes a chart series using one token-backed visual identity.
 * @example
 * const series: CostSeries = { name: 'Calling thread', tone: 'inline', points: [], connected: false }
 */
export interface CostSeries {
	readonly name: string
	readonly tone: 'inline' | 'worker' | 'baseline' | 'learned'
	readonly points: readonly CostPoint[]
	readonly connected: boolean
}

/** Carries the numeric chart extent without changing the recorded values.
 * @example
 * const extent: CostExtent = { x: 256, y: 10 }
 */
export interface CostExtent {
	readonly x: number
	readonly y: number
}

/** Carries the responsive chart frame and its label margins.
 * @example
 * const width = frame.width
 */
export interface CostFrame {
	readonly width: number
	readonly height: number
	readonly left: number
	readonly right: number
	readonly top: number
	readonly bottom: number
}

/** Carries an inspector request admitted by the measured workload grid.
 * @example
 * const request: CostInspection = { count: 64, factors: 12 }
 */
export interface CostInspection {
	readonly count: number
	readonly factors: number
}
