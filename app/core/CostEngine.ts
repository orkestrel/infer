import type { ReasonInterface, ReasonResult } from '@orkestrel/reason'
import type { CostWork } from './types.js'
import { createQuantitativeReasoner, createReason } from '@orkestrel/reason'
import { CostError } from './errors.js'
import { isCostWork } from './validators.js'

/** Evaluates the same validated quantitative workload in each execution environment. */
export class CostEngine {
	readonly #reason: ReasonInterface

	constructor() {
		this.#reason = createReason({ reasoners: [createQuantitativeReasoner()] })
	}

	execute(work: CostWork): readonly ReasonResult[] {
		if (!isCostWork(work))
			throw new CostError('The workload does not match the study contract.', 'INPUT')
		const validation = this.#reason.validate(work.definition)
		if (!validation.valid)
			throw new CostError(`Definition refused: ${validation.errors.join(', ')}`, 'INPUT')
		return this.#reason.reason(work.subjects, work.definition)
	}

	destroy(): void {
		this.#reason.destroy()
	}
}
