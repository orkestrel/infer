import type { PeerHandlerOptions } from './types.js'
import { PEER_MAGIC, PEER_VERSION, UTF8_ENCODER } from './constants.js'
import { InferError, isInferError } from './errors.js'
import {
	computeBindingKey,
	decodeDraftRound,
	encodeCacheSnapshot,
	encodeDraftVerdict,
	encodeHostReading,
	readHostSimd,
	resolveThreadSize,
} from './helpers.js'

/**
 * Answers one peer frame with its reply frame, over the backbone the options hold.
 *
 * @remarks
 * Every frame opens with a 16-byte little-endian header: the `PEER_MAGIC` word, the `PEER_VERSION`
 * byte, the command byte, a 16-bit flags word, and the 8-byte binding key. Command `0x01` probes the
 * host and answers a `0x81` host reading. Command `0x02` prefills a prompt and answers a `0x82`
 * cache snapshot; after the header it carries a `u8` cache format tag at byte 16 and a `u8` delta
 * format tag at byte 17 (`0` default, `1` `'F32'`, `2` `'F16'`, `3` `'Q8_0'`), two reserved bytes, a
 * `u32` token count at byte 20, and the `u32` token ids. Command `0x03` couples a drafted round and
 * answers a `0x83` verdict. A fault never rejects: a malformed
 * frame, an unknown command, a binding mismatch, or a backbone refusal answers a `0xff` frame that
 * carries the error's code and message, which a peer rebuilds as an `InferError`. Holds no transport:
 * a frame is bytes in and bytes out, and the caller carries them.
 *
 * @param frame - The request frame
 * @param options - The backbone that answers and its prefix slots
 * @param signal - Cancels the work; the cancellation answers a `0xff` frame with the `ABORT` code
 * @returns The reply frame
 *
 * @example
 * ```ts
 * const reply = await servePeer(probeFrame, { backbone })
 * reply[5] // 0x81
 * ```
 */
export async function servePeer(
	frame: Uint8Array,
	options: PeerHandlerOptions,
	signal?: AbortSignal,
): Promise<Uint8Array> {
	try {
		const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength)
		if (
			frame.byteLength < 16 ||
			view.getUint32(0, true) !== PEER_MAGIC ||
			frame[4] !== PEER_VERSION
		) {
			throw new InferError(
				`A peer frame opens with the peer magic and version ${PEER_VERSION} in a 16-byte header; this frame holds ${frame.byteLength} bytes.`,
				{ code: 'FORMAT', context: { bytes: frame.byteLength } },
			)
		}
		const { backbone } = options
		const command = frame[5]
		if (command === 0x01) {
			if (frame.byteLength !== 16) {
				throw new InferError(`A probe frame is 16 bytes; this one holds ${frame.byteLength}.`, {
					code: 'FORMAT',
					context: { bytes: frame.byteLength },
				})
			}
			const simd = readHostSimd()
			return encodeHostReading({
				threads: resolveThreadSize(
					undefined,
					typeof navigator === 'object' ? navigator.hardwareConcurrency : 1,
				),
				isolated: typeof SharedArrayBuffer === 'function',
				simd,
				base: backbone.digest,
			})
		}
		if (command === 0x02) {
			if (frame.byteLength < 24) {
				throw new InferError(
					`A prefill frame holds at least 24 bytes; this one holds ${frame.byteLength}.`,
					{ code: 'FORMAT', context: { bytes: frame.byteLength } },
				)
			}
			const binding = await computeBindingKey(backbone)
			if (!binding.every((byte, index) => byte === frame[8 + index])) {
				throw new InferError(
					'A prefill frame names a binding key other than the answering backbone, so its weights or vocabulary differ.',
					{ code: 'BINDING' },
				)
			}
			const tags = [undefined, 'F32', 'F16', 'Q8_0'] as const
			const formatTag = frame[16] ?? 0
			const deltaTag = frame[17] ?? 0
			if (formatTag >= tags.length || deltaTag >= tags.length) {
				throw new InferError(
					`A prefill frame names a cache format tag and a delta format tag from 0 to ${tags.length - 1}; it names ${formatTag} and ${deltaTag}.`,
					{ code: 'FORMAT', context: { format: formatTag, delta: deltaTag } },
				)
			}
			const count = view.getUint32(20, true)
			if (count < 1) {
				throw new InferError('A prefill frame carries at least one token id.', {
					code: 'ARGUMENT',
					context: { count },
				})
			}
			if (frame.byteLength !== 24 + count * 4) {
				throw new InferError(
					`A prefill frame of ${count} token ids holds ${24 + count * 4} bytes; this one holds ${frame.byteLength}.`,
					{ code: 'FORMAT', context: { count, bytes: frame.byteLength } },
				)
			}
			const tokens = Array.from({ length: count }, (_, index) =>
				view.getUint32(24 + index * 4, true),
			)
			const save = backbone.save
			if (save === undefined) {
				throw new InferError(
					'The answering backbone runs over a forward that leaves save out, so it cannot prefill for a peer.',
					{ code: 'UNSUPPORTED' },
				)
			}
			await backbone.predict(tokens, signal)
			const format = tags[formatTag]
			const delta = tags[deltaTag]
			const snapshot = await save.call(
				backbone,
				{
					...(format === undefined ? {} : { format }),
					...(delta === undefined ? {} : { delta }),
				},
				signal,
			)
			return encodeCacheSnapshot(snapshot)
		}
		if (command === 0x03) {
			const round = decodeDraftRound(frame)
			const couple = backbone.couple
			if (couple === undefined) {
				throw new InferError(
					'The answering backbone runs over a forward that leaves rounds out, so it cannot verify for a peer.',
					{ code: 'UNSUPPORTED' },
				)
			}
			const verdict = await couple.call(backbone, round, signal)
			return encodeDraftVerdict(verdict, await computeBindingKey(backbone))
		}
		throw new InferError(
			`A peer frame names the command ${String(command)}, which no peer serves.`,
			{ code: 'FORMAT', context: { command: command ?? -1 } },
		)
	} catch (error) {
		const codeBytes = UTF8_ENCODER.encode(isInferError(error) ? error.code : 'SOURCE')
		const text = error instanceof Error ? error.message : String(error)
		const messageBytes = UTF8_ENCODER.encode(text)
		const reply = new Uint8Array(22 + codeBytes.length + messageBytes.length)
		const view = new DataView(reply.buffer)
		view.setUint32(0, PEER_MAGIC, true)
		reply[4] = PEER_VERSION
		reply[5] = 0xff
		reply.set(frame.byteLength >= 16 ? frame.subarray(8, 16) : new Uint8Array(8), 8)
		view.setUint16(16, codeBytes.length, true)
		reply.set(codeBytes, 18)
		view.setUint32(18 + codeBytes.length, messageBytes.length, true)
		reply.set(messageBytes, 22 + codeBytes.length)
		return reply
	}
}
