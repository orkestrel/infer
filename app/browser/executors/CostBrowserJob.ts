import type { ReasonResult } from '@orkestrel/reason'
import type { CostWork } from '@app/core'
import { CostError, isCostReply } from '@app/core'

/** Owns one worker request, its listeners, and its abort outcome. */
export class CostBrowserJob {
	readonly #worker: Worker
	readonly #signal: AbortSignal
	readonly #events = new AbortController()
	readonly #id = crypto.randomUUID()
	readonly #result = Promise.withResolvers<readonly ReasonResult[]>()
	#settled = false

	constructor(worker: Worker, work: CostWork, signal: AbortSignal) {
		this.#worker = worker
		this.#signal = signal
		worker.addEventListener(
			'message',
			(event: MessageEvent<unknown>) => this.#receive(event.data),
			{ signal: this.#events.signal },
		)
		worker.addEventListener(
			'error',
			(event) =>
				this.#fail(
					new CostError(event.message || 'The browser worker failed to execute.', 'WORKER'),
				),
			{ signal: this.#events.signal },
		)
		worker.addEventListener(
			'messageerror',
			() => this.#fail(new CostError('The browser worker reply could not be decoded.', 'WORKER')),
			{ signal: this.#events.signal },
		)
		signal.addEventListener('abort', () => this.abort(), {
			once: true,
			signal: this.#events.signal,
		})
		if (signal.aborted) this.abort()
		else {
			try {
				worker.postMessage({ id: this.#id, work })
			} catch (error) {
				this.#fail(error)
			}
		}
	}

	get promise(): Promise<readonly ReasonResult[]> {
		return this.#result.promise
	}

	abort(): void {
		if (this.#settled) return
		this.#worker.terminate()
		this.#fail(
			this.#signal.aborted
				? this.#signal.reason
				: new CostError('The worker was destroyed before its result arrived.', 'WORKER'),
		)
	}

	#receive(value: unknown): void {
		if (!isCostReply(value)) {
			this.#fail(new CostError('The browser worker returned an invalid reply.', 'WORKER'))
			return
		}
		if (value.id !== this.#id || this.#settled) return
		if (!value.success) {
			this.#fail(new CostError(value.message, 'WORKER'))
			return
		}
		this.#settled = true
		this.#events.abort()
		this.#result.resolve(value.results)
	}

	#fail(reason: unknown): void {
		if (this.#settled) return
		this.#settled = true
		this.#events.abort()
		this.#result.reject(reason)
	}
}
