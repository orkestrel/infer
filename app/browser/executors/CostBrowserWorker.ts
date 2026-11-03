import { CostEngine, CostError, isCostRequest } from '@app/core'

/** Serves exact reasoning results inside a dedicated browser worker. */
export class CostBrowserWorker {
	readonly #engine = new CostEngine()
	#started = false

	start(): void {
		if (this.#started) throw new CostError('The worker listener is already active.', 'STATE')
		this.#started = true
		globalThis.addEventListener('message', (event: MessageEvent<unknown>) =>
			this.#receive(event.data),
		)
	}

	#receive(value: unknown): void {
		if (!isCostRequest(value))
			throw new CostError('The browser worker request does not match the study contract.', 'INPUT')
		try {
			globalThis.postMessage({
				id: value.id,
				success: true,
				results: this.#engine.execute(value.work),
			})
		} catch (error) {
			globalThis.postMessage({
				id: value.id,
				success: false,
				message: error instanceof Error ? error.message : String(error),
			})
		}
	}
}
