import type { OptionFieldsFor } from '@orkestrel/contract'
import type {
	CacheSnapshot,
	DraftRound,
	DraftVerdict,
	PeerHandler,
	PeerInterface,
	PeerOptions,
	PeerProbe,
	SaveInput,
} from '../types.js'
import {
	isFunction,
	isNumber,
	isUint8Array,
	literalOf,
	optionalOption,
	optionFaultToError,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import { isTimeoutDuration, isTimeoutSignal, Timeout } from '@orkestrel/timeout'
import { DELTA_FORMATS, INFER_ERROR_CODES, PEER_MAGIC, PEER_VERSION } from '../constants.js'
import { InferError, isInferError } from '../errors.js'
import {
	checkDestroyed,
	checkSignal,
	decodeCacheSnapshot,
	decodeDraftVerdict,
	decodeHostReading,
	encodeDraftRound,
	rejectOnAbort,
} from '../helpers.js'
import { isCacheFormat } from '../validators.js'

/**
 * Drives a remote backbone through a `PeerHandler`: probes its host, prefills a prompt on it, and
 * verifies drafted rounds on it.
 *
 * @remarks
 * A peer holds no transport. Every call builds one frame, hands it to the handler with a signal, and
 * reads one reply frame, so any carrier of bytes serves: a function in the same process, a worker
 * port, or a socket another package owns. Each frame opens with a 16-byte little-endian header: the
 * `PEER_MAGIC` word, the `PEER_VERSION` byte, a command byte, a 16-bit flags word, and the 8-byte
 * binding key. A reply whose header is wrong, whose command is the wrong one, or whose binding key
 * differs rejects with the `FORMAT` or the `BINDING` code. A `0xff` reply carries the remote fault's
 * code and message, and the peer rejects with an `InferError` of that code. `couple` sends the round
 * without its prefix tokens first, and resends it once with them where the verdict is `'missing'`;
 * a second `'missing'` rejects with the `SOURCE` code.
 *
 * With a `timeout`, each call rejects with the `ABORT` code when the handler takes longer. A caller's
 * signal rejects the call with the `ABORT` code. `destroy` aborts the calls in flight, which reject
 * with the `DESTROYED` code, and waits for them.
 *
 * @example
 * ```ts
 * const peer = new Peer({ handler: createPeerHandler({ backbone }), binding: await computeBindingKey(backbone) })
 * const { reading, link } = await peer.probe()
 * await peer.destroy()
 * ```
 */
export class Peer implements PeerInterface {
	readonly #handler: PeerHandler
	readonly #binding: Uint8Array<ArrayBuffer>
	readonly #timeout: number | undefined
	readonly #scope = new AbortController()
	readonly #calls = new Set<Promise<unknown>>()
	#destroyed = false

	/**
	 * Creates a peer over a handler and a binding key.
	 *
	 * @remarks
	 * Thrown with the `ARGUMENT` code when the handler is no function, the binding key is no 8-byte
	 * `Uint8Array`, or the timeout is no duration `@orkestrel/timeout` accepts. The peer copies the
	 * binding key.
	 *
	 * @param options - The handler that carries each frame, the binding key every frame carries, and
	 * the milliseconds one call may take
	 */
	constructor(options: PeerOptions) {
		const resolved = resolveOptions(
			options,
			{
				handler: requiredOption((value): value is PeerHandler => isFunction(value)),
				binding: requiredOption(
					(value): value is Uint8Array<ArrayBuffer> => isUint8Array(value) && value.length === 8,
				),
				timeout: optionalOption(isNumber),
			} satisfies OptionFieldsFor<PeerOptions>,
			{
				door: 'Peer',
				refuse: (fault) => {
					if (fault.key === 'handler') {
						return new InferError('A peer needs a handler function that answers each frame.', {
							code: 'ARGUMENT',
						})
					}
					if (fault.key === 'binding') {
						return new InferError('A peer needs an 8-byte binding key.', {
							code: 'ARGUMENT',
							context: { length: isUint8Array(fault.received) ? fault.received.length : -1 },
						})
					}
					if (fault.key === 'timeout') {
						return new InferError(
							`A peer needs a timeout of whole milliseconds the timeout package accepts; it received ${String(fault.received)}.`,
							{ code: 'ARGUMENT', context: { timeout: String(fault.received) } },
						)
					}
					const cause = optionFaultToError(fault, 'Peer')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
				check: (candidate) => {
					if (candidate.timeout !== undefined && !isTimeoutDuration(candidate.timeout)) {
						throw new InferError(
							`A peer needs a timeout of whole milliseconds the timeout package accepts; it received ${String(candidate.timeout)}.`,
							{ code: 'ARGUMENT', context: { timeout: String(candidate.timeout) } },
						)
					}
				},
			},
		)
		this.#handler = resolved.handler
		this.#binding = Uint8Array.from(resolved.binding)
		this.#timeout = resolved.timeout
	}

	/**
	 * Reads the remote host and measures the link.
	 *
	 * @param signal - Cancels the probe; it then rejects with the `ABORT` code
	 * @returns The remote host's reading and the link the probe measured
	 */
	async probe(signal?: AbortSignal): Promise<PeerProbe> {
		const request = this.#frame(0x01, 16)
		const begun = performance.now()
		const reply = await this.#call(request, signal)
		const elapsed = Math.max(0.001, performance.now() - begun)
		this.#expect(reply, 0x81, false)
		return {
			reading: decodeHostReading(reply),
			link: {
				latency: elapsed,
				up: (request.byteLength * 1000) / elapsed,
				down: (reply.byteLength * 1000) / elapsed,
			},
		}
	}

	/**
	 * Prefills a prompt on the remote backbone and returns its cache snapshot.
	 *
	 * @remarks
	 * Rejects with the `ARGUMENT` code for an empty prompt or a format outside the declared formats.
	 *
	 * @param tokens - The prompt token ids
	 * @param input - The optional cache page format and delta snapshot format
	 * @param signal - Cancels the prefill; it then rejects with the `ABORT` code
	 * @returns The remote backbone's snapshot of the prefilled prompt
	 */
	async prefill(
		tokens: Uint32Array | readonly number[],
		input?: SaveInput,
		signal?: AbortSignal,
	): Promise<CacheSnapshot> {
		if (tokens.length === 0) {
			throw new InferError('A peer prefill needs at least one token id.', {
				code: 'ARGUMENT',
				context: { tokens: 0 },
			})
		}
		if (input?.format !== undefined && !isCacheFormat(input.format)) {
			throw new InferError(
				`A peer prefill reads an F32, F16, or Q8_0 format; it received ${String(input.format)}.`,
				{ code: 'ARGUMENT', context: { format: String(input.format) } },
			)
		}
		if (input?.delta !== undefined && !literalOf(DELTA_FORMATS)(input.delta)) {
			throw new InferError(
				`A peer prefill reads an F32, F16, or Q8_0 delta format; it received ${String(input.delta)}.`,
				{ code: 'ARGUMENT', context: { delta: String(input.delta) } },
			)
		}
		const tags = [undefined, 'F32', 'F16', 'Q8_0'] as const
		const request = this.#frame(0x02, 24 + tokens.length * 4)
		const view = new DataView(request.buffer)
		request[16] = tags.indexOf(input?.format)
		request[17] = tags.indexOf(input?.delta)
		view.setUint32(20, tokens.length, true)
		for (const [index, token] of Array.from(tokens).entries()) {
			view.setUint32(24 + index * 4, token, true)
		}
		const reply = await this.#call(request, signal)
		this.#expect(reply, 0x82, true)
		return decodeCacheSnapshot(reply)
	}

	/**
	 * Verifies a drafted round on the remote backbone and settles its accepted prefix and the token
	 * after it.
	 *
	 * @remarks
	 * Rejects with the `BINDING` code for a round whose binding key differs from the peer's, with the
	 * `FORMAT` code where a verdict, first or resent, names another `past` or keeps more proposals
	 * than the round holds, and with the `SOURCE` code where the remote backbone answers `'missing'`
	 * to a round that carries no prefix tokens, or to the resend that carries them.
	 *
	 * @param round - The drafted round to verify
	 * @param signal - Cancels the verification; it then rejects with the `ABORT` code
	 * @returns The settled verdict
	 */
	async couple(round: DraftRound, signal?: AbortSignal): Promise<DraftVerdict> {
		if (
			round.binding.length !== this.#binding.length ||
			!this.#binding.every((byte, index) => byte === round.binding[index])
		) {
			throw new InferError(
				'A drafted round names a binding key other than this peer, so its weights or vocabulary differ.',
				{ code: 'BINDING' },
			)
		}
		const first = await this.#verdict(encodeDraftRound(round, false), round, signal)
		if (first.status === 'settled') return first
		if (round.tokens.length === 0) {
			throw new InferError(
				`The remote backbone holds no prefix of ${round.past} tokens, and the round carries none to resend.`,
				{ code: 'SOURCE', context: { past: round.past } },
			)
		}
		const second = await this.#verdict(encodeDraftRound(round, true), round, signal)
		if (second.status === 'missing') {
			throw new InferError(
				`The remote backbone holds no prefix of ${round.past} tokens, even after the round carried them.`,
				{ code: 'SOURCE', context: { past: round.past } },
			)
		}
		return second
	}

	/**
	 * Aborts the calls in flight, which reject with the `DESTROYED` code, and waits for them; a
	 * second call does nothing.
	 *
	 * @returns A promise that settles when the calls in flight have settled
	 */
	async destroy(): Promise<void> {
		if (this.#destroyed) return
		this.#destroyed = true
		this.#scope.abort()
		await Promise.allSettled(Array.from(this.#calls))
	}

	// Builds a zeroed frame of a length with the header every frame opens with: the magic, the
	// version, the command, empty flags, and the peer's binding key.
	#frame(command: number, length: number): Uint8Array<ArrayBuffer> {
		const frame = new Uint8Array(length)
		new DataView(frame.buffer).setUint32(0, PEER_MAGIC, true)
		frame[4] = PEER_VERSION
		frame[5] = command
		frame.set(this.#binding, 8)
		return frame
	}

	// Checks a reply's command byte and, where the reply is addressed, its binding key.
	#expect(reply: Uint8Array, command: number, addressed: boolean): void {
		if (reply[5] !== command) {
			throw new InferError(
				`A peer reply holds the command ${String(reply[5])}; the call expects ${command}.`,
				{ code: 'FORMAT', context: { command: reply[5] ?? -1, expected: command } },
			)
		}
		if (addressed && !this.#binding.every((byte, index) => byte === reply[8 + index])) {
			throw new InferError(
				'A peer reply names a binding key other than this peer, so its weights or vocabulary differ.',
				{ code: 'BINDING' },
			)
		}
	}

	// Sends a round frame, reads its verdict reply, and refuses a verdict that answers another prefix
	// length or keeps more proposals than the round holds.
	async #verdict(
		frame: Uint8Array,
		round: DraftRound,
		signal: AbortSignal | undefined,
	): Promise<DraftVerdict> {
		const reply = await this.#call(frame, signal)
		this.#expect(reply, 0x83, true)
		const verdict = decodeDraftVerdict(reply)
		if (
			verdict.past !== round.past ||
			!Number.isInteger(verdict.accepted) ||
			verdict.accepted < 0 ||
			verdict.accepted > round.proposals.length
		) {
			throw new InferError(
				`A peer verdict answers a round of ${round.past} tokens and ${round.proposals.length} proposals with ${verdict.past} tokens that keep ${verdict.accepted}.`,
				{
					code: 'FORMAT',
					context: {
						past: verdict.past,
						expected: round.past,
						accepted: verdict.accepted,
						proposals: round.proposals.length,
					},
				},
			)
		}
		return verdict
	}

	// Carries one frame through the handler, tracks the call until it settles, and reads its reply.
	async #call(frame: Uint8Array, signal: AbortSignal | undefined): Promise<Uint8Array> {
		checkDestroyed(this.#destroyed, 'The peer')
		if (signal !== undefined && !isTimeoutSignal(signal)) {
			throw new InferError('A peer call needs a native AbortSignal.', { code: 'ARGUMENT' })
		}
		checkSignal(signal, 'The peer call')
		const call = this.#run(frame, signal)
		this.#calls.add(call)
		try {
			return this.#read(await call)
		} finally {
			this.#calls.delete(call)
		}
	}

	// Races the handler against the caller's signal, the timeout, and `destroy`, and names how the
	// call ended when one of them wins.
	async #run(frame: Uint8Array, signal: AbortSignal | undefined): Promise<Uint8Array> {
		const deadline =
			this.#timeout === undefined
				? undefined
				: new Timeout(signal === undefined ? { ms: this.#timeout } : { ms: this.#timeout, signal })
		deadline?.start()
		const active = AbortSignal.any([
			this.#scope.signal,
			...(signal === undefined ? [] : [signal]),
			...(deadline === undefined ? [] : [deadline.signal]),
		])
		const scope = new AbortController()
		try {
			return await Promise.race([this.#handler(frame, active), rejectOnAbort(active, scope.signal)])
		} catch (error) {
			if (this.#destroyed) {
				throw new InferError('The peer was destroyed during the call.', {
					code: 'DESTROYED',
					cause: error,
				})
			}
			if (isInferError(error)) throw error
			if (signal?.aborted === true) {
				throw new InferError('The peer call was aborted.', { code: 'ABORT', cause: signal.reason })
			}
			if (deadline?.signal.aborted === true) {
				throw new InferError(`The peer call took longer than its ${this.#timeout} ms bound.`, {
					code: 'ABORT',
					context: { timeout: this.#timeout },
					cause: error,
				})
			}
			throw new InferError(
				`The peer handler failed: ${error instanceof Error ? error.message : String(error)}`,
				{ code: 'SOURCE', cause: error },
			)
		} finally {
			scope.abort()
			deadline?.clear()
		}
	}

	// Checks a reply's header and rebuilds the remote fault a `0xff` reply carries.
	#read(reply: Uint8Array): Uint8Array {
		const view = new DataView(reply.buffer, reply.byteOffset, reply.byteLength)
		if (
			reply.byteLength < 16 ||
			view.getUint32(0, true) !== PEER_MAGIC ||
			reply[4] !== PEER_VERSION
		) {
			throw new InferError(
				`A peer reply opens with the peer magic and version ${PEER_VERSION} in a 16-byte header; this reply holds ${reply.byteLength} bytes.`,
				{ code: 'FORMAT', context: { bytes: reply.byteLength } },
			)
		}
		if (reply[5] !== 0xff) return reply
		const faulty = new InferError('A peer fault reply holds no readable code and message.', {
			code: 'FORMAT',
			context: { bytes: reply.byteLength },
		})
		if (reply.byteLength < 22) throw faulty
		const codeLength = view.getUint16(16, true)
		if (reply.byteLength < 22 + codeLength) throw faulty
		const messageLength = view.getUint32(18 + codeLength, true)
		if (reply.byteLength !== 22 + codeLength + messageLength) throw faulty
		const decoder = new TextDecoder()
		const text = decoder.decode(reply.subarray(18, 18 + codeLength))
		const message = decoder.decode(reply.subarray(22 + codeLength))
		throw new InferError(message, {
			code: literalOf(INFER_ERROR_CODES)(text) ? text : 'SOURCE',
		})
	}
}
