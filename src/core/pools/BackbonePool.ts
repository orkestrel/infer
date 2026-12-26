import type { OptionFieldsFor } from '@orkestrel/contract'
import type { PoolInterface, PoolToken } from '@orkestrel/pool'
import type {
	AdapterInterface,
	Architecture,
	BackboneFunction,
	BackboneInterface,
	BackbonePoolOptions,
	Digest,
	ForwardResult,
	GenerationOptions,
	GenerationResult,
	PrefixInput,
	ScoreInput,
	ScoreResult,
	SectionInterface,
	SequenceEntry,
	TokenizerInterface,
} from '../types.js'
import {
	isFunction,
	isNumber,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { createPool, isPoolError } from '@orkestrel/pool'
import { isInferError, InferError } from '../errors.js'
import { checkCount, checkDestroyed, checkSignal, quoteFaultText } from '../helpers.js'

/**
 * Leases the backbones of one base to concurrent calls, each backbone to one call at a time, in the
 * order the calls arrive.
 *
 * @remarks
 * A pool is a `BackboneInterface` over `@orkestrel/pool`, so `InferProvider` and `InferJudge` take
 * one as their `backbone`. It holds the backbone it was created with and at most `size` in all,
 * creating each later one through the options' `create` when a call finds none idle. Every call
 * leases one backbone, queued first in, first out: `embed`, `predict`, and `verify` for their
 * forward, and `generate` from its first `next()` until it returns, throws, or its caller calls
 * `return()`, so the steps of one generation run on one backbone and two generations never share
 * one. A call that ends with the `THREAD` code destroys its backbone rather than releasing it, and
 * the pool creates another in its place for a later call. Each backbone keeps its own cache slots,
 * so a conversation's next turn that lands on another backbone starts its slot there cold.
 *
 * A call on a destroyed pool, and a call waiting for a lease when the pool is destroyed, rejects
 * with the `DESTROYED` code; a call whose signal aborts while it waits rejects with the `ABORT`
 * code and leaves the queue. A backbone `create` loads with another digest, mode, or limit than the
 * first one is destroyed, and the call that waited for it rejects with the `BINDING` code; any other
 * failure of `create` rejects that call with the failure itself. `destroy` destroys every backbone
 * the pool holds. The constructor refuses a `size` that is no positive integer with the `ARGUMENT`
 * code.
 *
 * @example
 * ```ts
 * const create = () => createBackbone(source, { executor: createSerialExecutor(), strict: true })
 * const pool = new BackbonePool(await create(), { create, size: 2 })
 * const answers = await Promise.all([provider.generate(one, signal), provider.generate(two, signal)])
 * await pool.destroy()
 * ```
 */
export class BackbonePool implements BackboneInterface {
	readonly #pool: PoolInterface<BackboneInterface>
	readonly #create: BackboneFunction
	readonly #architecture: Architecture
	readonly #digest: Digest
	readonly #tokenizer: TokenizerInterface
	readonly #strict: boolean
	readonly #limit: number
	readonly #adapter: AdapterInterface | undefined
	readonly #patch: SectionInterface | undefined
	readonly #slots: number[]
	readonly #assigned = new Map<BackboneInterface, number>()
	#first: BackboneInterface | undefined
	#destroyed = false

	/**
	 * Creates a pool over the backbone it holds first.
	 *
	 * @param backbone - The first backbone, loaded, whose base, mode, limit, adapter, and section
	 * patch binding every later one shares; the pool then owns it
	 * @param options - The function that creates each later backbone, and the most backbones the pool
	 * holds
	 */
	constructor(backbone: BackboneInterface, options: BackbonePoolOptions) {
		const resolved = resolveOptions(
			options,
			{
				create: requiredOption((value): value is BackboneFunction => isFunction(value)),
				size: requiredOption(isNumber),
			} satisfies OptionFieldsFor<BackbonePoolOptions>,
			{
				door: 'BackbonePool',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'BackbonePool')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					checkCount(candidate.size, 'A backbone pool', 'size')
				},
			},
		)
		this.#create = resolved.create
		this.#first = backbone
		this.#architecture = backbone.architecture
		this.#digest = backbone.digest
		this.#tokenizer = backbone.tokenizer
		this.#strict = backbone.strict
		this.#limit = backbone.limit
		this.#adapter = backbone.adapter
		this.#patch = backbone.patch
		this.#slots = Array.from({ length: resolved.size - 1 }, (_, index) => index + 1)
		this.#assigned.set(backbone, 0)
		this.#pool = createPool<BackboneInterface>({
			create: () => this.#make(),
			destroy: (member) => this.#destroyMember(member),
			max: resolved.size,
		})
	}

	get architecture(): Architecture {
		return this.#architecture
	}

	get digest(): Digest {
		return this.#digest
	}

	get tokenizer(): TokenizerInterface {
		return this.#tokenizer
	}

	get strict(): boolean {
		return this.#strict
	}

	get limit(): number {
		return this.#limit
	}

	get adapter(): AdapterInterface | undefined {
		return this.#adapter
	}

	get patch(): SectionInterface | undefined {
		return this.#patch
	}

	/**
	 * Embeds one state at a feature depth on a leased backbone.
	 *
	 * @param tokens - The state's token ids, at most `limit`
	 * @param depth - The number of decoder blocks to run, from 1 to `architecture.layers`
	 * @param signal - Cancels the lease's wait and the forward; it then rejects with the `ABORT` code
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	async embed(
		tokens: readonly number[],
		depth: number,
		signal?: AbortSignal,
	): Promise<Float32Array> {
		return this.#lease(signal, 'The forward', async (backbone) =>
			backbone.embed(tokens, depth, signal),
		)
	}

	/**
	 * Predicts the next-token logits for a sequence on a leased backbone.
	 *
	 * @param sequence - The sequence's token ids and image embeddings, as a backbone's `predict` takes
	 * them
	 * @param signal - Cancels the lease's wait and the forward; it then rejects with the `ABORT` code
	 * @returns A fresh array of `architecture.vocabulary` logits
	 */
	async predict(sequence: readonly SequenceEntry[], signal?: AbortSignal): Promise<Float32Array> {
		return this.#lease(signal, 'The forward', async (backbone) =>
			backbone.predict(sequence, signal),
		)
	}

	/**
	 * Runs a verification round over a sequence's last `count` rows on a leased backbone.
	 *
	 * @remarks
	 * Rejects with the `UNSUPPORTED` code when the leased backbone runs no rounds.
	 *
	 * @param sequence - The sequence's token ids and image embeddings, as a backbone's `verify` takes
	 * them
	 * @param count - The number of rows at the end of the sequence to check
	 * @param signal - Cancels the lease's wait and the forward; it then rejects with the `ABORT` code
	 * @returns Each checked row's final state and logits, in order
	 */
	async verify(
		sequence: readonly SequenceEntry[],
		count: number,
		signal?: AbortSignal,
	): Promise<ForwardResult> {
		return this.#lease(signal, 'The forward', async (backbone) => {
			if (backbone.verify === undefined) {
				throw new InferError(
					'The backbone pool leased a backbone that runs no verification rounds, so it refuses verify; pool backbones whose forward runs rounds, such as the default KernelForward.',
					{ code: 'UNSUPPORTED' },
				)
			}
			return backbone.verify(sequence, count, signal)
		})
	}

	/**
	 * Evaluates teacher-forced cross-entropy loss and log-probabilities on a leased backbone.
	 *
	 * @param sequence - The token ids and optional prompt image embeddings
	 * @param options - Optional prompt boundary and abort signal
	 * @returns The loss, scored count, and per-position log-probabilities
	 */
	async score(sequence: readonly SequenceEntry[], options?: ScoreInput): Promise<ScoreResult> {
		return this.#lease(options?.signal, 'The forward', async (backbone) => {
			if (backbone.score === undefined) {
				throw new InferError(
					'The backbone pool leased a backbone that does not support score; pool backbones whose forward implements score, such as the default KernelForward.',
					{ code: 'UNSUPPORTED' },
				)
			}
			return backbone.score(sequence, options)
		})
	}

	/**
	 * Computes mean-pooled prefix embeddings on a leased backbone.
	 *
	 * @param tokens - The token ids, from 1 to `limit`
	 * @param options - Optional layer depth and abort signal
	 * @returns Packed `[tokens.length, architecture.dimension]` prefix embeddings
	 */
	async prefixes(
		tokens: Uint32Array | readonly number[],
		options?: PrefixInput,
	): Promise<Float32Array> {
		return this.#lease(options?.signal, 'The forward', async (backbone) => {
			if (backbone.prefixes === undefined) {
				throw new InferError(
					'The backbone pool leased a backbone that does not support prefixes; pool backbones whose forward implements prefixes, such as the default KernelForward.',
					{ code: 'UNSUPPORTED' },
				)
			}
			return backbone.prefixes(tokens, options)
		})
	}

	/**
	 * Generates token ids after a prompt on one leased backbone, which the generation holds until it
	 * ends.
	 *
	 * @param prompt - The prompt's token ids and image embeddings, as a backbone's `generate` takes
	 * them
	 * @param options - The sampler, the cap on new tokens, the drafter, the conversation's slot key,
	 * and the counts of prompt rows the leased backbone keeps as prefix snapshots
	 * @param signal - Cancels the lease's wait and the generation; the pending `next()` then rejects
	 * with the `ABORT` code
	 * @returns A generator of each drawn token id, returning why the generation ended
	 */
	async *generate(
		prompt: readonly SequenceEntry[],
		options: GenerationOptions = {},
		signal?: AbortSignal,
	): AsyncGenerator<number, GenerationResult> {
		const token = await this.#acquire(signal, 'The generation')
		try {
			return yield* token.value.generate(prompt, options, signal)
		} catch (error) {
			await this.#fault(token, error)
			throw error
		} finally {
			token.release()
		}
	}

	/**
	 * Destroys every backbone the pool holds, leased ones included, each after its forward in flight;
	 * a second call does nothing.
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		const first = this.#first
		this.#first = undefined
		try {
			await this.#pool.destroy()
		} finally {
			await first?.destroy()
		}
	}

	// Leases a backbone for one call, in arrival order, and releases it once the call settles.
	async #lease<T>(
		signal: AbortSignal | undefined,
		subject: string,
		call: (backbone: BackboneInterface) => Promise<T>,
	): Promise<T> {
		const token = await this.#acquire(signal, subject)
		try {
			return await call(token.value)
		} catch (error) {
			await this.#fault(token, error)
			throw error
		} finally {
			token.release()
		}
	}

	// Waits for a lease, turning an abort during the wait into the `ABORT` code, the pool's teardown
	// into the `DESTROYED` code, and a failed creation into the creation's own failure.
	async #acquire(
		signal: AbortSignal | undefined,
		subject: string,
	): Promise<PoolToken<BackboneInterface>> {
		checkDestroyed(this.#destroyed, 'The backbone pool')
		checkSignal(signal, subject)
		try {
			return await this.#pool.acquire(signal)
		} catch (error) {
			checkSignal(signal, subject)
			checkDestroyed(this.#destroyed, 'The backbone pool')
			throw isPoolError(error) && error.code === 'create' ? error.cause : error
		}
	}

	// Destroys a leased backbone whose call failed with the THREAD code, so the pool never leases it
	// again. A failed cleanup stays retained in the pool, whose `destroy` rejects with it.
	async #fault(token: PoolToken<BackboneInterface>, error: unknown): Promise<void> {
		if (!isInferError(error) || error.code !== 'THREAD') return
		await token.destroy().catch(() => undefined)
	}

	// Destroys a pooled member and returns its assigned slot index to the free slot list so a
	// replacement member on shared weights reuses that workspace without allocating new weight memory.
	async #destroyMember(member: BackboneInterface): Promise<void> {
		const slot = this.#assigned.get(member)
		this.#assigned.delete(member)
		try {
			await member.destroy()
		} finally {
			if (slot !== undefined && !this.#destroyed) {
				this.#slots.push(slot)
			}
		}
	}

	// Hands the pool the backbone it was created with, then creates each later one with the next
	// free slot index, destroying and refusing one of another base, mode, limit, or adapter binding.
	async #make(): Promise<BackboneInterface> {
		const first = this.#first
		this.#first = undefined
		if (first !== undefined) return first
		const slot = this.#slots.shift() ?? 0
		const outcome = await this.#create(slot)
			.then((backbone) => ({ ok: true as const, backbone }))
			.catch((error: unknown) => ({ ok: false as const, error }))
		if (!outcome.ok) {
			if (!this.#destroyed) this.#slots.push(slot)
			throw outcome.error
		}
		const { backbone } = outcome
		const { digest, strict, limit, adapter, patch } = backbone
		if (
			digest === this.#digest &&
			strict === this.#strict &&
			limit === this.#limit &&
			adapter?.digest === this.#adapter?.digest &&
			adapter?.scale === this.#adapter?.scale &&
			patch?.digest === this.#patch?.digest
		) {
			this.#assigned.set(backbone, slot)
			return backbone
		}
		await backbone.destroy()
		if (!this.#destroyed) this.#slots.push(slot)
		throw new InferError(
			`A backbone pool holds backbones of the base ${quoteFaultText(this.#digest)} in the ${this.#strict ? 'strict' : 'fast'} mode at a limit of ${this.#limit} with adapter ${quoteFaultText(this.#adapter?.digest ?? 'none')} (scale ${String(this.#adapter?.scale ?? 'none')}) and patch ${quoteFaultText(this.#patch?.digest ?? 'none')}, and its create function loaded the base ${quoteFaultText(digest)} in the ${strict ? 'strict' : 'fast'} mode at a limit of ${limit} with adapter ${quoteFaultText(adapter?.digest ?? 'none')} (scale ${String(adapter?.scale ?? 'none')}) and patch ${quoteFaultText(patch?.digest ?? 'none')}; create every backbone of a pool with one base, mode, limit, adapter, and section patch binding.`,
			{
				code: 'BINDING',
				context: {
					digest,
					strict,
					limit,
					adapter: adapter?.digest,
					scale: adapter?.scale,
					patch: patch?.digest,
				},
			},
		)
	}
}
