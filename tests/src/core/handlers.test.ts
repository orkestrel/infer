import {
	Backbone,
	computeBindingKey,
	createBackbone,
	createPeer,
	createPeerHandler,
	decodeCacheSnapshot,
	decodeDraftVerdict,
	decodeHostReading,
	encodeDraftRound,
	KernelForward,
	MemorySource,
	PEER_MAGIC,
	PEER_VERSION,
	SerialExecutor,
	servePeer,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	collectGeneration,
	createBackboneOptions,
	createRecordingForward,
	createRoundOptions,
	pickKernelForwardOptions,
	TINY_HYBRID_LIMIT,
} from '../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const PROMPT = [72, 101, 108, 108, 111]
const REVIVE_CASES = [
	{ name: 'a base of attention blocks', base: BASE, accepted: 0 },
	{ name: 'a base of attention blocks', base: BASE, accepted: 1 },
	{ name: 'a base of attention blocks', base: BASE, accepted: 2 },
	{ name: 'a base with delta blocks', base: HYBRID, accepted: 0 },
	{ name: 'a base with delta blocks', base: HYBRID, accepted: 1 },
	{ name: 'a base with delta blocks', base: HYBRID, accepted: 2 },
]
const FIRST = [72, 101, 108]
const SECOND = [263, 0, 5, 200]
const THIRD = [33, 17, 90, 5, 7]
// A 16-byte frame header: the magic, the version, a zero command, zero flags, and a zero binding key.
const HEADER = Uint8Array.from([
	PEER_MAGIC & 0xff,
	(PEER_MAGIC >>> 8) & 0xff,
	(PEER_MAGIC >>> 16) & 0xff,
	PEER_MAGIC >>> 24,
	PEER_VERSION,
	0,
	0,
	0,
	...Array.from({ length: 8 }, () => 0),
])

describe('servePeer', () => {
	it('answers a probe frame with a host reading frame that names the base', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const reply = await servePeer(HEADER.with(5, 0x01), { backbone })
		const reading = decodeHostReading(reply)
		expect(reply[5]).toBe(0x81)
		expect(reading.base).toBe(backbone.digest)
		expect(reading.threads).toBeGreaterThanOrEqual(1)
		expect(['relaxed', 'fixed', 'none']).toContain(reading.simd)
	})

	it('answers a prefill frame with the prompt snapshot, in F32 on a strict backbone by default', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const handler = createPeerHandler({ backbone })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		const snapshot = await peer.prefill(FIRST)
		expect(snapshot.format).toBe('F32')
		expect(Array.from(snapshot.tokens)).toStrictEqual(FIRST)
		expect(snapshot.binding).toStrictEqual(await computeBindingKey(backbone))
	})

	it('answers a prefill frame in each cache format on a backbone that is not strict', async () => {
		const backbone = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const binding = await computeBindingKey(backbone)
		const formats: string[] = []
		for (const tag of [0, 1, 2, 3]) {
			const frame = new Uint8Array(24 + FIRST.length * 4)
			const view = new DataView(frame.buffer)
			frame.set(HEADER.with(5, 0x02), 0)
			frame.set(binding, 8)
			frame[16] = tag
			view.setUint32(20, FIRST.length, true)
			for (const [index, id] of FIRST.entries()) {
				view.setUint32(24 + index * 4, id, true)
			}
			const reply = await servePeer(frame, { backbone })
			expect(reply[5]).toBe(0x82)
			formats.push(decodeCacheSnapshot(reply).format)
		}
		expect(formats).toStrictEqual(['Q8_0', 'F32', 'F16', 'Q8_0'])
	})

	it('answers a non-F32 prefill format on a strict backbone with a BINDING fault', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const frame = new Uint8Array(24 + FIRST.length * 4)
		frame.set(HEADER.with(5, 0x02), 0)
		frame.set(await computeBindingKey(backbone), 8)
		frame[16] = 2
		new DataView(frame.buffer).setUint32(20, FIRST.length, true)
		const reply = await servePeer(frame, { backbone })
		const length = new DataView(reply.buffer, reply.byteOffset).getUint16(16, true)
		expect(reply[5]).toBe(0xff)
		expect(new TextDecoder().decode(reply.subarray(18, 18 + length))).toBe('BINDING')
	})

	it('couples a drafted round with the verdict the backbone itself settles', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => direct.destroy())
		const round = await drafter.draft({ tokens: FIRST, count: 3 })
		const reply = await servePeer(encodeDraftRound(round, true), { backbone: verifier })
		const verdict = decodeDraftVerdict(reply)
		const expected = await direct.couple(round)
		expect(reply[5]).toBe(0x83)
		expect([verdict.status, verdict.accepted, verdict.token]).toStrictEqual([
			'settled',
			expected.accepted,
			expected.token,
		])
		expect(verdict.past).toBe(FIRST.length)
	})

	it('answers a round without prefix tokens with a missing verdict where the backbone holds none', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		const round = await drafter.draft({ tokens: FIRST, count: 2 })
		const reply = await servePeer(encodeDraftRound(round, false), { backbone: verifier })
		expect(decodeDraftVerdict(reply).status).toBe('missing')
	})

	it('answers a malformed frame, a wrong header, and an unknown command with FORMAT faults', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const frames = [
			new Uint8Array(0),
			HEADER.slice(0, 8),
			HEADER.with(0, 0x00).with(5, 0x01),
			HEADER.with(4, PEER_VERSION + 1).with(5, 0x01),
			HEADER.with(5, 0x42),
			Uint8Array.from([...HEADER.with(5, 0x01), 0]),
			HEADER.with(5, 0x02),
			HEADER.with(5, 0x03),
		]
		const codes: string[] = []
		for (const frame of frames) {
			const reply = await servePeer(frame, { backbone })
			const length = new DataView(reply.buffer, reply.byteOffset).getUint16(16, true)
			expect(reply[5]).toBe(0xff)
			codes.push(new TextDecoder().decode(reply.subarray(18, 18 + length)))
		}
		expect(codes).toStrictEqual(frames.map(() => 'FORMAT'))
	})

	it('answers a prefill frame that names another binding key with a BINDING fault', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const frame = new Uint8Array(24 + 4)
		frame.set(HEADER.with(5, 0x02), 0)
		frame.set(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8), 8)
		new DataView(frame.buffer).setUint32(20, 1, true)
		const reply = await servePeer(frame, { backbone })
		const length = new DataView(reply.buffer, reply.byteOffset).getUint16(16, true)
		expect(reply[5]).toBe(0xff)
		expect(new TextDecoder().decode(reply.subarray(18, 18 + length))).toBe('BINDING')
		expect(Array.from(reply.subarray(8, 16))).toStrictEqual([1, 2, 3, 4, 5, 6, 7, 8])
	})

	it('answers an empty prefill with an ARGUMENT fault and a prefill of the wrong length with FORMAT', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const binding = await computeBindingKey(backbone)
		const empty = new Uint8Array(24)
		empty.set(HEADER.with(5, 0x02), 0)
		empty.set(binding, 8)
		const short = new Uint8Array(24 + 4)
		short.set(HEADER.with(5, 0x02), 0)
		short.set(binding, 8)
		new DataView(short.buffer).setUint32(20, 2, true)
		const faults: string[] = []
		for (const frame of [empty, short]) {
			const reply = await servePeer(frame, { backbone })
			const length = new DataView(reply.buffer, reply.byteOffset).getUint16(16, true)
			faults.push(new TextDecoder().decode(reply.subarray(18, 18 + length)))
		}
		expect(faults).toStrictEqual(['ARGUMENT', 'FORMAT'])
	})

	it('answers a backbone refusal with a fault frame instead of rejecting', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const frame = new Uint8Array(24 + 4)
		frame.set(HEADER.with(5, 0x02), 0)
		frame.set(await computeBindingKey(backbone), 8)
		new DataView(frame.buffer).setUint32(20, 1, true)
		new DataView(frame.buffer).setUint32(24, 999_999, true)
		const reply = await servePeer(frame, { backbone })
		const length = new DataView(reply.buffer, reply.byteOffset).getUint16(16, true)
		expect(reply[5]).toBe(0xff)
		expect(new TextDecoder().decode(reply.subarray(18, 18 + length))).toBe('ARGUMENT')
	})
})

describe('createPeerHandler slots', () => {
	it('restores a parked prefix when a round without prefix tokens names its length', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => direct.destroy())
		const handler = createPeerHandler({ backbone, slots: 2 })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		await peer.prefill(FIRST)
		await peer.prefill(SECOND)
		const round = await drafter.draft({ tokens: FIRST, count: 2 })
		const verdict = decodeDraftVerdict(await handler(encodeDraftRound(round, false)))
		const expected = await direct.couple(round)
		expect([verdict.status, verdict.accepted, verdict.token]).toStrictEqual([
			'settled',
			expected.accepted,
			expected.token,
		])
	})

	it('evicts the prefix parked longest when every slot is held', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => drafter.destroy())
		const handler = createPeerHandler({ backbone, slots: 2 })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		await peer.prefill(FIRST)
		await peer.prefill(SECOND)
		await peer.prefill(THIRD)
		const round = await drafter.draft({ tokens: FIRST, count: 2 })
		const reply = await handler(encodeDraftRound(round, false))
		expect(decodeDraftVerdict(reply).status).toBe('missing')
	})

	it('keeps each prefix its slots hold', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => drafter.destroy())
		const handler = createPeerHandler({ backbone, slots: 3 })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		await peer.prefill(FIRST)
		await peer.prefill(SECOND)
		await peer.prefill(THIRD)
		const round = await drafter.draft({ tokens: FIRST, count: 2 })
		const reply = await handler(encodeDraftRound(round, false))
		expect(decodeDraftVerdict(reply).status).toBe('settled')
	})

	it('serves a round that continues the live prefix with no save or load', async () => {
		const options = await createBackboneOptions(BASE, 16)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => drafter.destroy())
		const handler = createPeerHandler({ backbone, slots: 4 })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		await peer.prefill(FIRST)
		const round = await drafter.draft({ tokens: FIRST, count: 2 })
		const verdict = decodeDraftVerdict(await handler(encodeDraftRound(round, false)))
		const operations = recording.commands.calls.map(([operation]) => operation)
		expect(verdict.status).toBe('settled')
		expect(operations.filter((operation) => operation === 'save')).toHaveLength(1)
		expect(operations.filter((operation) => operation === 'load')).toHaveLength(0)
	})

	it('serves one frame at a time in the order frames arrive', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const handler = createPeerHandler({ backbone })
		const replies = await Promise.all([
			handler(HEADER.with(5, 0x01)),
			handler(HEADER.with(5, 0x42)),
			handler(HEADER.with(5, 0x01)),
		])
		expect(replies.map((reply) => reply[5])).toStrictEqual([0x81, 0xff, 0x81])
	})

	it.each(REVIVE_CASES)(
		'revives a conversation whose round kept $accepted of 2 proposals after another took its place, settling the tokens a continuous generation draws, over $name',
		async ({ base, accepted }) => {
			const options = await createRoundOptions(base, TINY_HYBRID_LIMIT)
			const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
			const backbone = new Backbone({ ...options, forward: recording.forward })
			const drafter = new Backbone(await createRoundOptions(base, TINY_HYBRID_LIMIT))
			const direct = new Backbone(await createRoundOptions(base, TINY_HYBRID_LIMIT))
			onTestFinished(() => backbone.destroy())
			onTestFinished(() => drafter.destroy())
			onTestFinished(() => direct.destroy())
			const handler = createPeerHandler({ backbone, slots: 2 })
			const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
			onTestFinished(() => peer.destroy())
			const { vocabulary } = backbone.architecture
			const drafted = await drafter.draft({ tokens: PROMPT, count: 2 })
			const proposals = [
				...drafted.proposals.slice(0, accepted),
				...drafted.proposals.slice(accepted).map((item) => ({
					token: (item.token + 1) % vocabulary,
					distribution: {
						ids: Uint32Array.of((item.token + 1) % vocabulary),
						probabilities: Float64Array.of(1),
					},
				})),
			]
			const first = decodeDraftVerdict(
				await handler(encodeDraftRound({ ...drafted, proposals }, true)),
			)
			const settled = [
				...PROMPT,
				...proposals.slice(0, first.accepted).map((item) => item.token),
				first.token,
			]
			await peer.prefill(SECOND)
			const next = await drafter.draft({ tokens: settled, count: 2 })
			const second = decodeDraftVerdict(await handler(encodeDraftRound(next, false)))
			const tokens = [
				...settled.slice(PROMPT.length),
				...next.proposals.slice(0, second.accepted).map((item) => item.token),
				second.token,
			]
			const [expected] = await collectGeneration(direct.generate(PROMPT, { limit: 8 }))
			expect(first.accepted).toBe(accepted)
			expect(second.status).toBe('settled')
			expect(tokens).toStrictEqual(expected.slice(0, tokens.length))
			expect(recording.commands.calls).toContainEqual(['save', PROMPT.length + accepted])
			expect(recording.commands.calls).toContainEqual(['load', PROMPT.length + accepted])
		},
	)

	it('revives one of two prefixes of equal length by its stamp, and answers missing for an unknown prefix of that length', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		onTestFinished(() => drafter.destroy())
		onTestFinished(() => direct.destroy())
		const handler = createPeerHandler({ backbone, slots: 2 })
		const peer = createPeer({ handler, binding: await computeBindingKey(backbone) })
		onTestFinished(() => peer.destroy())
		const other = [263, 0, 5, 200, 33]
		await peer.prefill(PROMPT)
		await peer.prefill(other)
		const stranger = await drafter.draft({ tokens: THIRD, count: 2 })
		const held = await drafter.draft({ tokens: other, count: 2 })
		const parked = await drafter.draft({ tokens: PROMPT, count: 2 })
		const missing = decodeDraftVerdict(await handler(encodeDraftRound(stranger, false)))
		const live = decodeDraftVerdict(await handler(encodeDraftRound(held, false)))
		const revived = decodeDraftVerdict(await handler(encodeDraftRound(parked, false)))
		const expectedLive = await direct.couple(held)
		const expectedRevived = await direct.couple(parked)
		expect([THIRD.length, other.length]).toStrictEqual([PROMPT.length, PROMPT.length])
		expect(missing).toStrictEqual({
			past: PROMPT.length,
			accepted: 0,
			token: 0,
			status: 'missing',
			elapsed: 0,
		})
		expect([live.status, live.accepted, live.token]).toStrictEqual([
			'settled',
			expectedLive.accepted,
			expectedLive.token,
		])
		expect([revived.status, revived.accepted, revived.token]).toStrictEqual([
			'settled',
			expectedRevived.accepted,
			expectedRevived.token,
		])
	})
})
