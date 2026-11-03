import { serveWorker } from '@orkestrel/worker/server'
import { CostEngine, CostError, isCostWork } from '@app/core'

/** Serves the same quantitative engine through Orkestrel's worker protocol. */
export class CostNodeWorker {
	readonly #engine = new CostEngine()
	#started = false

	start(): void {
		if (this.#started) throw new CostError('The Node worker listener is already active.', 'STATE')
		this.#started = true
		serveWorker({ input: isCostWork, handler: (work) => this.#engine.execute(work) })
	}
}
