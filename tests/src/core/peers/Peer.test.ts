import {
	Backbone,
	computeBindingKey,
	createBackbone,
	createPeer,
	createPeerHandler,
	encodeDraftVerdict,
	encodeHostReading,
	isInferError,
	MemorySource,
	Peer,
	PEER_MAGIC,
	PEER_VERSION,
	SerialExecutor,
} from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildTinyBase,
	buildTinyHybridBase,
	createBackboneOptions,
	createRoundOptions,
	matchesBits,
	predictCold,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const PROMPT = [72, 101, 108, 108, 111]

describe('Peer', () => {
	it('probes the remote host, reading its base and a link with positive rates', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone }),
			binding: await computeBindingKey(backbone),
		})
		onTestFinished(() => peer.destroy())
		const { reading, link } = await peer.probe()
		expect(peer).toBeInstanceOf(Peer)
		expect(reading.base).toBe(backbone.digest)
		expect(reading.threads).toBeGreaterThanOrEqual(1)
		expect(link.latency).toBeGreaterThan(0)
		expect(link.up).toBeGreaterThan(0)
		expect(link.down).toBeGreaterThan(0)
	})

	it('hands a prefilled prompt to a strict backbone bit for bit', async () => {
		const source = new Backbone(await createBackboneOptions(BASE, 16))
		const target = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => source.destroy())
		onTestFinished(() => target.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: source }),
			binding: await computeBindingKey(source),
		})
		onTestFinished(() => peer.destroy())
		const snapshot = await peer.prefill(PROMPT)
		await target.load(snapshot)
		const next = [...PROMPT, 9]
		expect(snapshot.format).toBe('F32')
		expect(matchesBits(await target.predict(next), await predictCold(BASE, next, 16))).toBe(true)
	})

	it('hands a prefilled prompt to a strict backbone with delta blocks bit for bit', async () => {
		const source = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		const target = new Backbone(await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT))
		onTestFinished(() => source.destroy())
		onTestFinished(() => target.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: source }),
			binding: await computeBindingKey(source),
		})
		onTestFinished(() => peer.destroy())
		const snapshot = await peer.prefill(PROMPT)
		await target.load(snapshot)
		const next = [...PROMPT, 9]
		expect(snapshot.delta?.format).toBe('F32')
		expect(
			matchesBits(await target.predict(next), await predictCold(HYBRID, next, TINY_HYBRID_LIMIT)),
		).toBe(true)
	})

	it('prefills in each cache format on a backbone that is not strict, each loading into a peer backbone', async () => {
		const source = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		const target = await createBackbone(new MemorySource(BASE), {
			executor: new SerialExecutor(),
			limit: 16,
		})
		onTestFinished(() => source.destroy())
		onTestFinished(() => target.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: source }),
			binding: await computeBindingKey(source),
		})
		onTestFinished(() => peer.destroy())
		const formats: string[] = []
		for (const format of ['F32', 'F16', 'Q8_0'] as const) {
			const snapshot = await peer.prefill(PROMPT, { format })
			await target.load?.(snapshot)
			formats.push(snapshot.format)
			expect(await target.predict([...PROMPT, 9])).toHaveLength(source.architecture.vocabulary)
		}
		expect(formats).toStrictEqual(['F32', 'F16', 'Q8_0'])
	})

	it('couples a greedy round with the verdict the verifier itself settles', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const direct = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => direct.destroy())
		onTestFinished(() => drafter.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: verifier }),
			binding: await computeBindingKey(verifier),
		})
		onTestFinished(() => peer.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 3 })
		const verdict = await peer.couple(round)
		const expected = await direct.couple(round)
		expect(verdict.status).toBe('settled')
		expect([verdict.accepted, verdict.token]).toStrictEqual([expected.accepted, expected.token])
	})

	it('couples a sampled round whose proposals each carry a capped sparse distribution', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone: verifier }),
			binding: await computeBindingKey(verifier),
		})
		onTestFinished(() => peer.destroy())
		const round = await drafter.draft({
			tokens: PROMPT,
			count: 3,
			sampler: { temperature: 0.8, seed: 7 },
		})
		const verdict = await peer.couple(round)
		expect(round.greedy).toBe(false)
		expect(round.proposals.every((item) => item.distribution.ids.length <= 64)).toBe(true)
		expect(verdict.status).toBe('settled')
		expect(verdict.accepted).toBeLessThanOrEqual(round.proposals.length)
	})

	it('resends a round once with its prefix where the verifier answers missing', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		const inner = createPeerHandler({ backbone: verifier })
		const frames = createRecorder<readonly [frame: Uint8Array]>()
		const peer = createPeer({
			handler: async (frame, signal) => {
				frames.handler(frame)
				return inner(frame, signal)
			},
			binding: await computeBindingKey(verifier),
		})
		onTestFinished(() => peer.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 2 })
		const verdict = await peer.couple(round)
		expect(verdict.status).toBe('settled')
		expect(frames.calls.map(([frame]) => (frame[6] ?? 0) & 0x02)).toStrictEqual([0, 0x02])
	})

	it('sends a continuing round without its prefix once the verifier holds it', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		const inner = createPeerHandler({ backbone: verifier })
		const frames = createRecorder<readonly [frame: Uint8Array]>()
		const peer = createPeer({
			handler: async (frame, signal) => {
				frames.handler(frame)
				return inner(frame, signal)
			},
			binding: await computeBindingKey(verifier),
		})
		onTestFinished(() => peer.destroy())
		const first = await drafter.draft({ tokens: PROMPT, count: 2 })
		const one = await peer.couple(first)
		const kept = first.proposals.slice(0, one.accepted).map((item) => item.token)
		const next = [...PROMPT, ...kept, one.token]
		const second = await drafter.draft({ tokens: next, count: 2 })
		const two = await peer.couple({ ...second, tokens: new Uint32Array(0) })
		expect(two.status).toBe('settled')
		expect(frames.calls.map(([frame]) => (frame[6] ?? 0) & 0x02)).toStrictEqual([0, 0x02, 0])
	})

	it('rejects with SOURCE when the verifier answers missing again after the resend', async () => {
		const binding = Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8)
		const frames = createRecorder<readonly [frame: Uint8Array]>()
		const peer = createPeer({
			handler: async (frame) => {
				frames.handler(frame)
				return encodeDraftVerdict(
					{ past: 5, accepted: 0, token: 0, status: 'missing', elapsed: 0 },
					binding,
				)
			},
			binding,
		})
		onTestFinished(() => peer.destroy())
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 2 })
		await expect(peer.couple({ ...round, binding })).rejects.toMatchObject({ code: 'SOURCE' })
		expect(frames.calls).toHaveLength(2)
	})

	it('rejects with SOURCE without a resend for a missing verdict on a round that carries no prefix', async () => {
		const binding = Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8)
		const frames = createRecorder<readonly [frame: Uint8Array]>()
		const peer = createPeer({
			handler: async (frame) => {
				frames.handler(frame)
				return encodeDraftVerdict(
					{ past: 5, accepted: 0, token: 0, status: 'missing', elapsed: 0 },
					binding,
				)
			},
			binding,
		})
		onTestFinished(() => peer.destroy())
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 2 })
		await expect(
			peer.couple({ ...round, binding, tokens: new Uint32Array(0) }),
		).rejects.toMatchObject({ code: 'SOURCE' })
		expect(frames.calls).toHaveLength(1)
	})

	it('rejects a round that names another binding key with BINDING before it sends', async () => {
		const verifier = new Backbone(await createBackboneOptions(BASE, 16))
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => verifier.destroy())
		onTestFinished(() => drafter.destroy())
		const frames = createRecorder<readonly [frame: Uint8Array]>()
		const peer = createPeer({
			handler: async (frame) => {
				frames.handler(frame)
				return frame
			},
			binding: await computeBindingKey(verifier),
		})
		onTestFinished(() => peer.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 2 })
		await expect(peer.couple({ ...round, binding: new Uint8Array(8) })).rejects.toMatchObject({
			code: 'BINDING',
		})
		expect(frames.calls).toHaveLength(0)
	})

	it('rejects corrupt reply frames with FORMAT', async () => {
		const binding = new Uint8Array(8)
		const replies = [
			new Uint8Array(4),
			new Uint8Array(16),
			Uint8Array.from([
				PEER_MAGIC & 0xff,
				(PEER_MAGIC >>> 8) & 0xff,
				(PEER_MAGIC >>> 16) & 0xff,
				PEER_MAGIC >>> 24,
				PEER_VERSION + 1,
				0x81,
				0,
				0,
				...binding,
			]),
			encodeHostReading({ threads: 1, isolated: false, simd: 'none' }),
		]
		for (const reply of replies) {
			const peer = createPeer({ handler: async () => reply, binding })
			await expect(peer.prefill(PROMPT)).rejects.toMatchObject({ code: 'FORMAT' })
			await peer.destroy()
		}
	})

	it('rejects a reply that names another binding key with BINDING', async () => {
		const peer = createPeer({
			handler: async () =>
				encodeDraftVerdict(
					{ past: 5, accepted: 0, token: 0, status: 'settled', elapsed: 0 },
					Uint8Array.of(9, 9, 9, 9, 9, 9, 9, 9),
				),
			binding: new Uint8Array(8),
		})
		onTestFinished(() => peer.destroy())
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const round = await drafter.draft({ tokens: PROMPT, count: 2 })
		await expect(peer.couple({ ...round, binding: new Uint8Array(8) })).rejects.toMatchObject({
			code: 'BINDING',
		})
	})

	it('rejects with FORMAT a verdict, first or resent, that names another past or keeps more proposals than the round holds', async () => {
		const binding = Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8)
		const drafter = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => drafter.destroy())
		const round = { ...(await drafter.draft({ tokens: PROMPT, count: 2 })), binding }
		const past = PROMPT.length
		const missing = encodeDraftVerdict(
			{ past, accepted: 0, token: 0, status: 'missing', elapsed: 0 },
			binding,
		)
		const shifted = encodeDraftVerdict(
			{ past: past + 1, accepted: 0, token: 1, status: 'settled', elapsed: 0 },
			binding,
		)
		const inflated = encodeDraftVerdict(
			{ past, accepted: round.proposals.length + 1, token: 1, status: 'settled', elapsed: 0 },
			binding,
		)
		const scripts = [[shifted], [inflated], [missing, shifted], [missing, inflated]]
		const outcomes: unknown[] = []
		const counts: number[] = []
		for (const script of scripts) {
			const replies = Array.from(script)
			const frames = createRecorder<readonly [frame: Uint8Array]>()
			const peer = createPeer({
				handler: async (frame) => {
					frames.handler(frame)
					return requireValue(replies.shift(), 'a scripted reply')
				},
				binding,
			})
			outcomes.push(await peer.couple(round).catch((caught: unknown) => caught))
			counts.push(frames.calls.length)
			await peer.destroy()
		}
		expect(outcomes.every(isInferError)).toBe(true)
		expect(outcomes).toMatchObject([
			{ code: 'FORMAT', context: { past: past + 1, expected: past } },
			{ code: 'FORMAT', context: { accepted: round.proposals.length + 1 } },
			{ code: 'FORMAT', context: { past: past + 1, expected: past } },
			{ code: 'FORMAT', context: { accepted: round.proposals.length + 1 } },
		])
		expect(counts).toStrictEqual([1, 1, 2, 2])
	})

	it('rebuilds a remote fault as an InferError of the same code', async () => {
		const backbone = new Backbone(await createBackboneOptions(BASE, 16))
		onTestFinished(() => backbone.destroy())
		const peer = createPeer({
			handler: createPeerHandler({ backbone }),
			binding: await computeBindingKey(backbone),
		})
		onTestFinished(() => peer.destroy())
		await expect(peer.prefill([999_999])).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(peer.prefill([])).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('wraps a handler failure that is no InferError as SOURCE', async () => {
		const peer = createPeer({
			handler: async () => {
				throw new Error('the carrier dropped the frame')
			},
			binding: new Uint8Array(8),
		})
		onTestFinished(() => peer.destroy())
		await expect(peer.probe()).rejects.toMatchObject({ code: 'SOURCE' })
	})

	it('rejects a call whose signal aborts with ABORT', async () => {
		const peer = createPeer({
			handler: () => new Promise<Uint8Array>(() => undefined),
			binding: new Uint8Array(8),
		})
		onTestFinished(() => peer.destroy())
		const controller = new AbortController()
		const call = peer.probe(controller.signal)
		controller.abort()
		await expect(call).rejects.toMatchObject({ code: 'ABORT' })
		await expect(peer.probe(AbortSignal.abort())).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('rejects a call that outlasts its timeout with ABORT', async () => {
		const received = createRecorder<readonly [aborted: boolean]>()
		const peer = createPeer({
			handler: (_frame, signal) =>
				new Promise<Uint8Array>(() => {
					signal?.addEventListener('abort', () => received.handler(true), { once: true })
				}),
			binding: new Uint8Array(8),
			timeout: 20,
		})
		onTestFinished(() => peer.destroy())
		await expect(peer.probe()).rejects.toMatchObject({ code: 'ABORT' })
		expect(received.calls).toStrictEqual([[true]])
	})

	it('rejects the calls in flight and later calls with DESTROYED after destroy', async () => {
		const peer = createPeer({
			handler: () => new Promise<Uint8Array>(() => undefined),
			binding: new Uint8Array(8),
		})
		const caught = peer.probe().catch((error: unknown) => error)
		await peer.destroy()
		expect(await caught).toMatchObject({ code: 'DESTROYED' })
		await expect(peer.probe()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(peer.prefill(PROMPT)).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(peer.destroy()).resolves.toBeUndefined()
	})
})
