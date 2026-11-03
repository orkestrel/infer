import type { QuantitativeDefinition, ReasonResult, Subject } from '@orkestrel/reason'
import type { Regression } from '@src/core'
import type {
	COST_ERRORS,
	COST_MODELS,
	COST_POLICIES,
	COST_PROTOCOL,
	COST_VENUES,
} from './constants.js'

/** Names an eligible execution location. */
export type CostVenue = (typeof COST_VENUES)[number]

/** Names a fitted regression architecture. */
export type CostModel = (typeof COST_MODELS)[number]

/** Names a measured selection policy. */
export type CostPolicy = (typeof COST_POLICIES)[number]

/** Names an application failure condition. */
export type CostErrorCode = (typeof COST_ERRORS)[number]

/** Carries the exact inputs shared by each execution location. */
export interface CostWork {
	readonly subjects: readonly Subject[]
	readonly definition: QuantitativeDefinition
}

/** Carries a declared workload and its split before measurement. */
export interface CostCase {
	readonly id: string
	readonly family: string
	readonly split: 'train' | 'test'
	readonly count: number
	readonly factors: number
}

/** Carries paired elapsed times after complete result equality passes. */
export interface CostPair {
	readonly inline: number
	readonly worker: number
	readonly order: readonly CostVenue[]
}

/** Carries an aggregated observation and its raw paired durations. */
export interface CostRow extends CostCase {
	readonly inline: number
	readonly worker: number
	readonly samples: {
		readonly inline: readonly number[]
		readonly worker: readonly number[]
	}
	readonly pairs: readonly CostPair[]
	readonly parity: true
}

/** Carries a complete result from one timed execution. */
export interface CostTrial {
	readonly venue: CostVenue
	readonly duration: number
	readonly results: readonly ReasonResult[]
}

/** Declares the borrowed execution boundary a study owns until completion. */
export interface CostExecutorInterface {
	execute(work: CostWork, signal: AbortSignal): Promise<readonly ReasonResult[]>
	destroy(): Promise<void>
}

/** Configures a single-use execution study. */
export interface CostStudyOptions {
	readonly executor: CostExecutorInterface
	readonly profile: string
}

/** Carries a fitted model's training loss at an epoch. */
export interface CostLoss {
	readonly model: CostModel
	readonly epoch: number
	readonly loss: number
}

/** Carries predicted elapsed milliseconds for each measured location. */
export interface CostPrediction {
	readonly inline: number
	readonly worker: number
	readonly choice: CostVenue
}

/** Carries a fixed route or a training-fitted boundary over subjects times factors. */
export type CostRule =
	| { readonly strategy: 'fixed'; readonly choice: CostVenue }
	| {
			readonly strategy: 'threshold'
			readonly limit: number
			readonly lower: CostVenue
			readonly upper: CostVenue
	  }

/** Carries a fitted elapsed-cost line in untransformed milliseconds. */
export interface CostLine {
	readonly offset: number
	readonly rate: number
}

/** Carries independent training-fitted affine cost formulas for the legal routes. */
export interface CostFormula {
	readonly inline: CostLine
	readonly worker: CostLine
}

/** Carries one policy's choice over an already measured held-out workload. */
export interface CostSelection {
	readonly id: string
	readonly choice: CostVenue
	readonly duration: number
	readonly regret: number
	readonly overhead: number
	readonly correct: boolean
}

/** Carries paired-replay totals including measured prediction overhead. */
export interface CostMetric {
	readonly policy: CostPolicy
	readonly duration: number
	readonly regret: number
	readonly overhead: number
	readonly correct: number
	readonly count: number
	readonly route: number
	readonly mean: number
	readonly median: number
	readonly p95: number
	readonly maximum: number
	readonly selections: readonly CostSelection[]
}

/** Carries the frozen output of a completed study. */
export interface CostResult {
	readonly version: 2
	readonly protocol: typeof COST_PROTOCOL
	readonly method: 'paired-replay'
	readonly profile: string
	readonly date: string
	readonly duration: number
	readonly features: readonly string[]
	readonly rows: readonly CostRow[]
	readonly losses: readonly CostLoss[]
	readonly metrics: readonly CostMetric[]
	readonly artifacts: {
		readonly linear: Regression
		readonly dense: Regression
	}
	readonly baselines: {
		readonly threshold: CostRule
		readonly formula: CostFormula
	}
	readonly parity: true
}

/** Carries a completed model fit and its loss history. */
export interface CostTraining {
	readonly artifact: Regression
	readonly losses: readonly CostLoss[]
}

/** Reports live measured observations, training steps, and final results. */
export type CostEvent =
	| {
			readonly phase: 'measure'
			readonly row: CostRow
			readonly completed: number
			readonly total: number
	  }
	| {
			readonly phase: 'train'
			readonly model: CostModel
			readonly epoch: number
			readonly loss: number
			readonly artifact: Regression
	  }
	| { readonly phase: 'complete'; readonly result: CostResult }

/** Carries a correlated browser worker request. */
export interface CostRequest {
	readonly id: string
	readonly work: CostWork
}

/** Carries a correlated browser worker outcome. */
export type CostReply =
	| { readonly id: string; readonly success: true; readonly results: readonly ReasonResult[] }
	| { readonly id: string; readonly success: false; readonly message: string }
