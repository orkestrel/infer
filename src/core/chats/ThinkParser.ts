import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ProviderDelta } from '@orkestrel/agent'
import type {
	ChatParserInterface,
	ChatParserReadOptions,
	ChatParserResult,
	ThinkParserOptions,
} from '../types.js'
import { defaultOption, isBoolean, optionFaultToError, resolveOptions } from '@orkestrel/contract'
import { THINK_CLOSE, THINK_OPEN } from '@orkestrel/agent'
import { InferError } from '../errors.js'

/**
 * Separates one template-mode reply's `<think>…</think>` reasoning from its content strictly by
 * special token provenance, keeping non-special text-spelled tags in their active channel.
 *
 * @remarks
 * Only pieces passed with `options.special === true` whose text matches `<think>` or `</think>`
 * trigger channel transitions. When `open` is `false` and a special `</think>` arrives before any
 * special `<think>`, accumulated content is reclassified as reasoning (matching implicit-open
 * templates that emit `<think>` in the prompt). A `read` or `stop` after `stop` throws with the
 * `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const parser = new ThinkParser({ open: true })
 * parser.read('</think>', { special: false }) // [{ channel: 'thinking', text: '</think>' }]
 * parser.read('</think>', { special: true }) // []
 * parser.read('Answer', { special: false }) // [{ channel: 'content', text: 'Answer' }]
 * ```
 */
export class ThinkParser implements ChatParserInterface {
	readonly #thinking: string[] = []
	readonly #content: string[] = []
	#inside: boolean
	#opened: boolean
	#stopped = false

	/**
	 * Creates a token-id-driven reasoning parser for one reply.
	 *
	 * @param options - Whether the reply starts inside an open `<think>` span
	 */
	constructor(options: ThinkParserOptions = {}) {
		const resolved = resolveOptions(
			options,
			{
				open: defaultOption(isBoolean, false),
			} satisfies OptionFieldsFor<ThinkParserOptions>,
			{
				door: 'ThinkParser',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'ThinkParser')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		this.#inside = resolved.open
		this.#opened = resolved.open
	}

	get result(): ChatParserResult {
		return {
			thinking: this.#thinking.join(''),
			content: this.#content.join(''),
			calls: [],
		}
	}

	/**
	 * Reads one decoded piece and returns the delta it settles on `thinking` or `content`.
	 *
	 * @param text - The decoded piece text
	 * @param options - Optional provenance flag stating whether the piece arrived as a special token id
	 * @returns The settled delta, or an empty array when a structural `<think>` or `</think>` tag was consumed
	 *
	 * @example
	 * ```ts
	 * parser.read('plan', { special: false }) // [{ channel: 'thinking', text: 'plan' }]
	 * ```
	 */
	read(text: string, options?: ChatParserReadOptions): readonly ProviderDelta[] {
		this.#check()
		if (text.length === 0) return []
		if (options?.special === true) {
			if (text === THINK_OPEN) {
				this.#inside = true
				this.#opened = true
				return []
			}
			if (text === THINK_CLOSE) {
				if (this.#inside) {
					this.#inside = false
					return []
				}
				if (!this.#opened) {
					for (const piece of this.#content) this.#thinking.push(piece)
					this.#content.length = 0
					this.#opened = true
					return []
				}
			}
		}
		if (this.#inside) {
			this.#thinking.push(text)
			return [{ channel: 'thinking', text }]
		}
		this.#content.push(text)
		return [{ channel: 'content', text }]
	}

	/**
	 * Ends the reply and refuses any subsequent `read` or `stop` call.
	 *
	 * @returns An empty array because pieces settle immediately on `read`
	 *
	 * @example
	 * ```ts
	 * parser.stop() // []
	 * ```
	 */
	stop(): readonly ProviderDelta[] {
		this.#check()
		this.#stopped = true
		return []
	}

	// Refuses a read or stop after the reply ended.
	#check(): void {
		if (!this.#stopped) return
		throw new InferError('A think parser reads one reply; this one has stopped.', {
			code: 'ARGUMENT',
			context: { stopped: true },
		})
	}
}
