import type { BatchPage, DeltaState, RotaryPosition, SamplerOptions, SelectResult } from '@src/core'
import { invokeUnchecked, requireValue } from '@orkestrel/test'
import {
	Adapter,
	biasLogits,
	compileKernel,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaStateSizes,
	computeMixers,
	computeTopK,
	createForwardWorker,
	createSerialExecutor,
	FORWARD_IMAGE_LIMIT,
	InferError,
	isForwardRequest,
	isInferError,
	KernelForward,
	penalizeLogits,
	PortForward,
	resolveSelectAdjustment,
	Sampler,
	Section,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildSectionEntry,
	buildTinyBase,
	buildTinyHybridBase,
	createRoundOptions,
	SELECT_PENALTY_CASES,
	stageNothing,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_LIMIT,
} from '../../../setup.js'

const BASE = buildTinyBase()
const HYBRID = buildTinyHybridBase()
const TOKENS: readonly number[] = [263, 0, 5, 200, 33, 17, 90]

describe('PortForward', () => {
	it('answers every forward command over a message channel bit for bit as a kernel forward over the same weights, sent as unshared bytes', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		port2.postMessage(
			{ context: { strict, architecture, limit }, weights: options.weights, bytes },
			[bytes.buffer],
		)
		expect(await ready).toStrictEqual({ ready: true })
		const terminated: string[] = []
		const forward = new PortForward({
			port: port2,
			context,
			terminate: () => {
				terminated.push('terminate')
			},
		})
		const check = stageNothing
		const adapter = new Adapter({
			digest: 'e'.repeat(64),
			family: 'granitemoe',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate')],
		})
		const patch = new Section({
			digest: 'f'.repeat(64),
			family: 'granitemoe',
			entries: [buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'output_norm')],
		})
		const runs = await Promise.all(
			[forward, reference].map(async (target) => {
				const embedded = await target.embed({ tokens: TOKENS, depth: 2, check })
				const predicted = await target.predict({ sequence: TOKENS, past: 0, check })
				const saved = await target.save({ rows: TOKENS.length })
				const round = await target.verify({
					sequence: [...TOKENS, 7, 8],
					past: TOKENS.length,
					count: 2,
					check,
				})
				await target.restore({ state: requireValue(round.state), count: 1 })
				await target.load({ state: saved })
				const prefilled = await target.prefill({ sequence: TOKENS, past: 0, check })
				const shifted = await target.shift({ keep: 2, discard: 2, rows: TOKENS.length }).then(
					() => 'shifted',
					(error: unknown) => (isInferError(error) ? error.code : 'unknown'),
				)
				const scored = await target.score({ sequence: TOKENS, prompt: 1, check })
				const prefixes = await target.prefixes({
					tokens: Uint32Array.from(TOKENS),
					depth: 2,
					check,
				})
				const adapted = await target.adapt({ adapter }).then(
					() => 'adapted',
					(error: unknown) => (isInferError(error) ? error.code : 'unknown'),
				)
				const sectioned = await target.section({ patch }).then(
					() => 'sectioned',
					(error: unknown) => (isInferError(error) ? error.code : 'unknown'),
				)
				await target.adapt({})
				await target.section({})
				return [
					embedded,
					predicted,
					saved,
					round,
					prefilled,
					shifted,
					scored,
					prefixes,
					adapted,
					sectioned,
				]
			}),
		)
		expect(runs[0]).toStrictEqual(runs[1])
		expect(runs[0]?.slice(8)).not.toContain('ARGUMENT')
		await forward.destroy()
		expect(terminated).toStrictEqual(['terminate'])
		await expect(forward.save({ rows: 1 })).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('posts the HOST and ARGUMENT faults a worker setup meets as structured startup replies', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const replies = await Promise.all(
			[
				{
					context: { strict, architecture, limit },
					weights: options.weights,
					bytes,
					runtime: 'graphics',
				},
				{ context: { strict, architecture, limit }, weights: options.weights },
				{
					context: { strict: true, architecture, limit },
					weights: options.weights,
					bytes,
					cache: 'F16',
				},
				{
					context: { strict: false, architecture, limit },
					weights: options.weights,
					bytes,
					cache: 'Q8_0',
				},
			].map((setup) => {
				const { port1, port2 } = new MessageChannel()
				const worker = createForwardWorker({ port: port1 })
				onTestFinished(() => worker.destroy())
				const reply = new Promise<unknown>((resolve) => {
					port2.addEventListener('message', (event) => resolve(event.data), { once: true })
				})
				port2.start()
				port2.postMessage(setup)
				onTestFinished(() => port2.close())
				return reply
			}),
		)
		expect(replies).toMatchObject([
			{ error: { code: 'HOST' } },
			{ error: { code: 'ARGUMENT' } },
			{ error: { code: 'ARGUMENT' } },
			{ error: { code: 'ARGUMENT' } },
		])
	})

	it('rejects the calls in flight and every later call with the reason its failure signal aborts with, and offers no fail method', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port1.close())
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const crash = new AbortController()
		const forward = new PortForward({ port: port2, context: options.context, signal: crash.signal })
		const pending = forward.save({ rows: 1 })
		const reason = new InferError('The worker crashed.', { code: 'THREAD' })
		crash.abort(reason)
		await expect(pending).rejects.toBe(reason)
		await expect(forward.save({ rows: 1 })).rejects.toBe(reason)
		expect('fail' in forward).toBe(false)
		await forward.destroy()
	})

	it('sends an image embedding in full a single time, keeps the caller values, and names it by digest on a repeat', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port1.close())
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const posted: unknown[] = []
		port1.addEventListener('message', (event) => {
			posted.push(event.data)
			port1.postMessage({ id: posted.length, outcome: 'value', value: new Float32Array(1) })
		})
		port1.start()
		const forward = new PortForward({ port: port2, context: options.context })
		const image = {
			grid: { width: 2, height: 2, columns: 1, rows: 1 },
			values: new Float32Array(16),
			digest: 'a'.repeat(64),
		}
		await forward.predict({ sequence: [1, image], past: 0, check: stageNothing })
		await forward.predict({ sequence: [1, image], past: 0, check: stageNothing })
		expect(image.values.buffer.byteLength).toBe(64)
		expect(FORWARD_IMAGE_LIMIT).toBe(16)
		expect(posted).toMatchObject([
			{ command: 'predict', input: { sequence: [1, { digest: 'a'.repeat(64) }] } },
			{ command: 'predict', input: { sequence: [1, { digest: 'a'.repeat(64) }] } },
		])
		expect(posted.map((message) => JSON.stringify(message).includes('values'))).toStrictEqual([
			true,
			false,
		])
	})

	it('stops a request through the shared stop slot, and through an abort request where no stop slot exists', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const stop = new SharedArrayBuffer(4)
		const slot = new Int32Array(stop)
		const outcomes = await Promise.all(
			[stop, undefined].map(async (shared) => {
				const { port1, port2 } = new MessageChannel()
				onTestFinished(() => port1.close())
				const posted: unknown[] = []
				port1.addEventListener('message', (event) => {
					posted.push(event.data)
					const value = { id: 1, outcome: 'value', value: new Float32Array(1) }
					if (isForwardRequest(event.data) && event.data.command === 'abort') {
						port1.postMessage(value)
						return
					}
					port1.postMessage({ id: 1, outcome: 'block' })
					if (shared !== undefined) port1.postMessage(value)
				})
				port1.start()
				const forward = new PortForward({
					port: port2,
					context: options.context,
					...(shared === undefined ? {} : { stop: shared }),
				})
				const failure = new InferError('Stopped.', { code: 'ABORT' })
				const calls: string[] = []
				const result = await forward
					.predict({
						sequence: [1],
						past: 0,
						check: () => {
							calls.push('check')
							if (calls.length > 1) throw failure
						},
					})
					.catch((error: unknown) => error)
				return [result === failure, posted.filter((message) => isForwardRequest(message)).length]
			}),
		)
		expect(outcomes).toStrictEqual([
			[true, 1],
			[true, 2],
		])
		expect(Atomics.load(slot, 0)).toBe(1)
	})

	it('forgets the delta slots a batch reply evicts and transfers no buffer the caller owns', async () => {
		const posted: unknown[] = []
		const listeners: Array<(event: MessageEvent) => void> = []
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const value = {
			logits: [],
			pages: [new Uint8Array(0)],
			deltas: [undefined],
			evictedDeltas: [1],
		}
		const forward = new PortForward({
			port: {
				postMessage: (message, transfer) => {
					posted.push([message, transfer?.length ?? 0])
					const data = { id: posted.length, outcome: 'value', value }
					queueMicrotask(() =>
						listeners.forEach((listener) => listener(new MessageEvent('message', { data }))),
					)
				},
				addEventListener: (_type, listener) => {
					listeners.push(listener)
				},
			},
			context: options.context,
		})
		const delta = { past: 1, windows: [new Float32Array(4)], matrices: [new Float32Array(4)] }
		const span = {
			entries: [1],
			past: 1,
			positions: [[1, 1, 1] as const],
			pages: [],
			delta,
			readout: false,
		}
		await forward.batch({ spans: [span], check: stageNothing })
		await forward.batch({ spans: [span], check: stageNothing })
		expect(delta.windows[0]?.buffer.byteLength).toBe(16)
		expect(posted).toMatchObject([
			[{ command: 'batch', input: { spans: [{ delta: { id: 1, state: {} } }] } }, 2],
			[{ command: 'batch', input: { spans: [{ delta: { id: 2, state: {} } }] } }, 2],
		])
	})

	it('runs select, advance, and a selected verify on the kernel rung as a top-k cut of the logits a kernel forward predicts', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context })
		const check = stageNothing
		const predicted = await reference.predict({ sequence: TOKENS, past: 0, check })
		const picked = computeTopK(predicted, 3)
		const selected = await forward.select({ sequence: TOKENS, past: 0, limit: 3, check })
		expect(selected.ids).toStrictEqual(picked)
		expect(selected.logits).toStrictEqual(Float32Array.from(picked, (id) => predicted[id] ?? 0))
		await expect(
			forward.select({ sequence: TOKENS, past: 0, limit: 0, check }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		const first = computeTopK(predicted, 1)[0] ?? 0
		const next = await reference.predict({ sequence: [...TOKENS, first], past: 0, check })
		const advanced = await forward.advance({ sequence: TOKENS, past: 0, count: 2, check })
		expect(advanced.ids).toStrictEqual(Uint32Array.of(first, computeTopK(next, 1)[0] ?? 0))
		expect(advanced.logits[0]).toBe(predicted[first])
		await forward.predict({ sequence: TOKENS, past: 0, check })
		const command = { sequence: [...TOKENS, 7, 8], past: TOKENS.length, count: 2, check }
		const plain = await reference.verify(command)
		const round = await forward.verify({ ...command, selection: 2 })
		expect(round.logits).toStrictEqual(plain.logits.map(() => new Float32Array(0)))
		expect(round.selections).toStrictEqual(
			plain.logits.map((row) => {
				const ids = computeTopK(row, 2)
				return { ids, logits: Float32Array.from(ids, (id) => row[id] ?? 0) }
			}),
		)
	})

	it('relays a selection bias and penalties to the kernel rung, which cuts the logits Sampler scores to the bits and draw for draw', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		port2.postMessage(
			{
				context: { strict, architecture, limit },
				weights: options.weights,
				bytes,
				runtime: 'kernel',
			},
			[bytes.buffer],
		)
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context })
		const check = stageNothing
		const row = await reference.predict({ sequence: TOKENS, past: 0, check })
		const top = computeTopK(row, 1)[0] ?? 0
		const cases: ReadonlyArray<readonly [name: string, options: SamplerOptions]> = [
			...SELECT_PENALTY_CASES,
			[
				'a greedy ban of the top logit',
				{ temperature: 0, bias: { [top]: Number.NEGATIVE_INFINITY } },
			],
			[
				'a sampled ban of the top logit',
				{ temperature: 1, topK: 6, bias: { [top]: Number.NEGATIVE_INFINITY }, seed: 4 },
			],
		]
		const readings = []
		// The port serves one request at a time, so the log fills in case order.
		for (const [name, sampler] of cases) {
			const count = requireValue(new Sampler(sampler).limit)
			const selected = await forward.select({
				sequence: TOKENS,
				past: 0,
				limit: count,
				...resolveSelectAdjustment(sampler),
				check,
			})
			const scores = biasLogits(penalizeLogits(row, TOKENS, sampler), sampler.bias ?? {})
			const ids = computeTopK(scores, count)
			const device = new Sampler(sampler)
			const local = new Sampler(sampler)
			readings.push({
				name,
				ids: Array.from(selected.ids),
				want: Array.from(ids),
				logits: Array.from(selected.logits),
				scores: Array.from(ids, (id) => scores[id] ?? 0),
				draws: Array.from({ length: 16 }, () => device.select(selected)),
				reference: Array.from({ length: 16 }, () => local.sample(row, TOKENS)),
			})
		}
		expect(
			readings.map(({ name, ids, logits, draws }) => [name, ids, logits, draws]),
		).toStrictEqual(
			readings.map(({ name, want, scores, reference: drawn }) => [name, want, scores, drawn]),
		)
		expect(
			readings.filter(({ name }) => name.includes('ban')).map(({ ids }) => ids.includes(top)),
		).toStrictEqual([false, false])
		const faults = await Promise.all(
			[
				{ bias: { 0: Number.POSITIVE_INFINITY } },
				{ penalty: { window: 1.5 } },
				{ penalty: { repeat: -1 } },
				{ penalty: 'none' },
			].map(async (adjustment) =>
				invokeUnchecked<Promise<SelectResult>>(forward, forward.select, [
					{ sequence: TOKENS, past: 0, limit: 1, check, ...adjustment },
				]).then(
					() => undefined,
					(error: unknown) => error,
				),
			),
		)
		expect(faults.map((fault) => isInferError(fault) && fault.code)).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('refuses an adapter and a patch of an unknown family with the family it names', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const requests = [
			{ id: 1, command: 'adapt', input: { adapter: { family: 'mystery' } } },
			{ id: 2, command: 'section', input: { patch: { family: 'mystery' } } },
		]
		const replies: unknown[] = []
		for (const request of requests) {
			const reply = new Promise<unknown>((resolve) => {
				port2.addEventListener('message', (event) => resolve(event.data), { once: true })
			})
			port2.postMessage(request)
			replies.push(await reply)
		}
		expect(replies).toMatchObject([
			{ id: 1, outcome: 'fault', error: { code: 'ARGUMENT', context: { family: 'mystery' } } },
			{ id: 2, outcome: 'fault', error: { code: 'ARGUMENT', context: { family: 'mystery' } } },
		])
	})

	it('sends an evict request with its digests, and resolves over a kernel worker that keeps no inactive adapter', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		const requests: unknown[] = []
		port1.addEventListener('message', (event) => requests.push(event.data))
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context: options.context })
		const adapter = new Adapter({
			digest: 'e'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(architecture, 0, 'attn_q', 2, 4, 7)],
		})
		await forward.adapt({ adapter })
		const bound = await forward.predict({ sequence: TOKENS, past: 0, check: stageNothing })
		await expect(forward.evict({ digests: [adapter.digest] })).resolves.toBeUndefined()
		expect(requests).toContainEqual(
			expect.objectContaining({ command: 'evict', input: { digests: [adapter.digest] } }),
		)
		expect(await forward.predict({ sequence: TOKENS, past: 0, check: stageNothing })).toStrictEqual(
			bound,
		)
		await forward.destroy()
		await expect(forward.evict({ digests: [adapter.digest] })).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('answers an evict request without digests with an ARGUMENT fault', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const reply = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.postMessage({ id: 1, command: 'evict', input: { digests: [7] } })
		expect(await reply).toMatchObject({ id: 1, outcome: 'fault', error: { code: 'ARGUMENT' } })
	})

	it('starts a recycled delta slot from zeros when a cold span reopens it, bit for bit as a fresh kernel forward', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context })
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const blocks = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
		const stride = computeCacheRowBytes(architecture.groups * architecture.head, 'F32')
		const pageBytes = computeCachePageBytes(architecture, 16, 'F32')
		const slot: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const fresh = structuredClone(slot)
		const warm: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			stride,
			buffer: new ArrayBuffer(pageBytes),
		}
		const cold: BatchPage = { ...warm, id: 2, buffer: new ArrayBuffer(pageBytes) }
		const own: BatchPage = { ...warm, id: 2, buffer: new ArrayBuffer(pageBytes) }
		const opening: readonly RotaryPosition[] = [
			[0, 0, 0],
			[1, 1, 1],
			[2, 2, 2],
		]
		const next: readonly RotaryPosition[] = [
			[3, 3, 3],
			[4, 4, 4],
		]
		await forward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: opening,
					pages: [warm],
					delta: slot,
					readout: true,
				},
			],
			check: stageNothing,
		})
		await forward.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: next,
					pages: [warm],
					delta: slot,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(slot.matrices.some((matrix) => matrix.some((value) => value !== 0))).toBe(true)
		slot.windows.forEach((array) => array.fill(0))
		slot.matrices.forEach((array) => array.fill(0))
		const recycled = await forward.batch({
			spans: [
				{
					entries: [7, 8, 9],
					past: 0,
					positions: opening,
					pages: [cold],
					delta: slot,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const expected = await reference.batch({
			spans: [
				{
					entries: [7, 8, 9],
					past: 0,
					positions: opening,
					pages: [own],
					delta: fresh,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(recycled.logits).toStrictEqual(expected.logits)
		expect(slot).toStrictEqual(fresh)
	})

	it('forgets the delta slots of a batch that rejects on both sides of the port, so a retry from the caller state matches a kernel forward bit for bit', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context })
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const blocks = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
		const stride = computeCacheRowBytes(architecture.groups * architecture.head, 'F32')
		const pageBytes = computeCachePageBytes(architecture, 16, 'F32')
		const slot: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const own = structuredClone(slot)
		const page: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			stride,
			buffer: new ArrayBuffer(pageBytes),
		}
		const mine: BatchPage = { ...page, buffer: new ArrayBuffer(pageBytes) }
		const opening: readonly RotaryPosition[] = [
			[0, 0, 0],
			[1, 1, 1],
			[2, 2, 2],
		]
		const next: readonly RotaryPosition[] = [
			[3, 3, 3],
			[4, 4, 4],
		]
		await forward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: opening,
					pages: [page],
					delta: slot,
					readout: true,
				},
			],
			check: stageNothing,
		})
		await reference.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: opening,
					pages: [mine],
					delta: own,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(slot).toStrictEqual(own)
		const before = structuredClone(slot)
		const failure = new InferError('Stopped.', { code: 'ABORT' })
		const stop = new AbortController()
		const aborted = forward.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: next,
					pages: [page],
					delta: slot,
					readout: true,
				},
			],
			check: () => stop.signal.throwIfAborted(),
		})
		stop.abort(failure)
		await expect(aborted).rejects.toBe(failure)
		expect(slot).toStrictEqual(before)
		const retried = await forward.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: next,
					pages: [page],
					delta: slot,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const expected = await reference.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: next,
					pages: [mine],
					delta: own,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(retried.logits).toStrictEqual(expected.logits)
		expect(slot).toStrictEqual(own)
	})

	it('records an image digest on neither side of the port when its request faults, so the next request sends the values in full and succeeds', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		const setup = {
			context: { strict, architecture, limit },
			weights: options.weights,
			bytes,
			runtime: 'kernel',
		}
		port2.postMessage(setup, [bytes.buffer])
		expect(await ready).toStrictEqual({ ready: true })
		const sent: boolean[] = []
		const forward = new PortForward({
			port: {
				postMessage: (message, transfer) => {
					sent.push(JSON.stringify(message).includes('"values"'))
					port2.postMessage(message, transfer ?? [])
				},
				addEventListener: (type, listener) => port2.addEventListener(type, listener),
			},
			context,
		})
		const grid = { width: 2, height: 2, columns: 1, rows: 1 }
		const image = {
			grid,
			values: Float32Array.from({ length: architecture.dimension }, (_, index) => index / 64),
			digest: 'b'.repeat(64),
		}
		await expect(
			forward.score({ sequence: [1, image, 2, 3], prompt: 99, check: stageNothing }),
		).rejects.toMatchObject({ code: 'THREAD' })
		const probe = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.postMessage({
			id: 1000,
			command: 'predict',
			input: { sequence: [1, { grid, digest: image.digest }], past: 0 },
		})
		expect(await probe).toMatchObject({
			id: 1000,
			outcome: 'fault',
			error: { code: 'ARGUMENT', context: { command: 'predict' } },
		})
		const sequence = [1, image, 2]
		const expected = await reference.predict({ sequence, past: 0, check: stageNothing })
		const first = await forward.predict({ sequence, past: 0, check: stageNothing })
		const second = await forward.predict({ sequence, past: 0, check: stageNothing })
		expect(first).toStrictEqual(expected)
		expect(second).toStrictEqual(expected)
		expect(sent).toStrictEqual([true, true, false])
	})

	it('clones and transfers candidate bitsets across PortForward.select and PortForward.batch without detaching the caller bitset', async () => {
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({
			context,
			weights: options.weights,
			executor,
		})
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		port2.postMessage(
			{
				context: { strict, architecture, limit },
				weights: options.weights,
				bytes,
				runtime: 'kernel',
			},
			[bytes.buffer],
		)
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context: options.context })

		const words = Math.ceil(architecture.vocabulary / 32)
		const bitset = new Uint32Array(words)
		for (const id of [2, 11, 29]) bitset[id >>> 5] = (bitset[id >>> 5] ?? 0) | (1 << (id & 31))
		const bitsetCopy = new Uint32Array(bitset)

		const selectExpected = await reference.select({
			sequence: [263, 0, 5],
			past: 0,
			limit: 4,
			bias: { 263: 25, 11: -1 },
			penalty: { repeat: 0.5, window: 8 },
			bitset,
			check: stageNothing,
		})
		const selectActual = await forward.select({
			sequence: [263, 0, 5],
			past: 0,
			limit: 4,
			bias: { 263: 25, 11: -1 },
			penalty: { repeat: 0.5, window: 8 },
			bitset,
			check: stageNothing,
		})
		expect(selectActual).toStrictEqual(selectExpected)
		expect(bitset).toStrictEqual(bitsetCopy)

		const pageA: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(computeCachePageBytes(architecture, 16, 'F32')),
			stride: computeCacheRowBytes(architecture.groups * architecture.head, 'F32'),
		}
		const pageB: BatchPage = {
			...pageA,
			buffer: pageA.buffer.slice(0),
		}
		const batchExpected = await reference.batch({
			spans: [
				{
					entries: [263, 0],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [pageA],
					readout: true,
					selection: 2,
					bitset,
				},
			],
			check: stageNothing,
		})
		const batchActual = await forward.batch({
			spans: [
				{
					entries: [263, 0],
					past: 0,
					positions: [
						[0, 0, 0],
						[1, 1, 1],
					],
					pages: [pageB],
					readout: true,
					selection: 2,
					bitset,
				},
			],
			check: stageNothing,
		})
		expect(batchActual).toStrictEqual(batchExpected)
		expect(bitset).toStrictEqual(bitsetCopy)
	})

	it('forwards AdvanceResult including optional DeltaState intact across the port boundary', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => {
			port1.close()
			port2.close()
		})
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const expectedState: DeltaState = {
			past: 2,
			windows: [new Float32Array([1, 2])],
			matrices: [new Float32Array([3, 4])],
		}
		port1.addEventListener('message', (event) => {
			if (!isForwardRequest(event.data)) return
			if (event.data.command === 'advance') {
				port1.postMessage({
					id: event.data.id,
					outcome: 'value',
					value: {
						ids: Uint32Array.of(5, 6),
						logits: Float32Array.of(2.5, 1.5),
						state: expectedState,
					},
				})
				return
			}
			if (event.data.command === 'destroy') {
				port1.postMessage({ id: event.data.id, outcome: 'value', value: undefined })
			}
		})
		port1.start()
		const forward = new PortForward({ port: port2, context: options.context })
		const result = await forward.advance({
			sequence: [1, 2, 3],
			past: 2,
			count: 2,
			check: stageNothing,
		})
		expect(result.ids).toStrictEqual(Uint32Array.of(5, 6))
		expect(result.logits).toStrictEqual(Float32Array.of(2.5, 1.5))
		expect(result.state).toStrictEqual(expectedState)
		await forward.destroy()
	})

	it('preserves worker batch caches when an adapt call fails and keeps delta maps aligned across concurrent adapt and batch', async () => {
		const options = await createRoundOptions(HYBRID, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { architecture, limit, strict } = options.context
		const bytes = new Uint8Array(options.context.memory.buffer.slice(0, options.weights.length))
		const module = requireValue(compileKernel(strict, false))
		const context = { ...options.context, module }
		const executor = createSerialExecutor()
		await executor.start(context)
		onTestFinished(() => executor.destroy())
		const reference = new KernelForward({ context, weights: options.weights, executor })
		const { port1, port2 } = new MessageChannel()
		const worker = createForwardWorker({ port: port1 })
		onTestFinished(() => worker.destroy())
		onTestFinished(() => port2.close())
		const ready = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.start()
		port2.postMessage(
			{
				context: { strict, architecture, limit },
				weights: options.weights,
				bytes,
				runtime: 'kernel',
			},
			[bytes.buffer],
		)
		expect(await ready).toStrictEqual({ ready: true })
		const forward = new PortForward({ port: port2, context })
		const pageBytes = computeCachePageBytes(architecture, 16, 'F32')
		const stride = computeCacheRowBytes(architecture.groups * architecture.head, 'F32')
		const pagePort: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(pageBytes),
			stride,
		}
		const pageRef: BatchPage = { ...pagePort, buffer: new ArrayBuffer(pageBytes) }
		const [windowSize, matrixSize] = computeDeltaStateSizes(architecture)
		const blocks = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
		const deltaPort: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const deltaRef: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const firstPositions: readonly RotaryPosition[] = [
			[0, 0, 0],
			[1, 1, 1],
			[2, 2, 2],
		]
		await forward.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: firstPositions,
					pages: [pagePort],
					delta: deltaPort,
					readout: true,
				},
			],
			check: stageNothing,
		})
		await reference.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: firstPositions,
					pages: [pageRef],
					delta: deltaRef,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const badAdapter = new Adapter({
			digest: 'c'.repeat(64),
			family: 'granitemoe',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'ffn_gate')],
		})
		// A rescale request sent directly over the port fails with BINDING after #adapt clears caches.
		const badAdaptReply = new Promise<unknown>((resolve) => {
			port2.addEventListener('message', (event) => resolve(event.data), { once: true })
		})
		port2.postMessage({
			id: 99,
			command: 'adapt',
			input: { digest: badAdapter.digest, scale: 1 },
		})
		expect(await badAdaptReply).toMatchObject({
			id: 99,
			outcome: 'fault',
			error: { code: 'BINDING' },
		})
		const nextPositions: readonly RotaryPosition[] = [
			[3, 3, 3],
			[4, 4, 4],
		]
		const afterFailPort = await forward.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: nextPositions,
					pages: [pagePort],
					delta: deltaPort,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const afterFailRef = await reference.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: nextPositions,
					pages: [pageRef],
					delta: deltaRef,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(afterFailPort.logits).toStrictEqual(afterFailRef.logits)
		expect(deltaPort).toStrictEqual(deltaRef)

		// Concurrent adapt({}) + batch() followed by batch() reusing the delta slot must match reference.
		const pageTwoPort: BatchPage = {
			id: 2,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(pageBytes),
			stride,
		}
		const pageTwoRef: BatchPage = { ...pageTwoPort, buffer: new ArrayBuffer(pageBytes) }
		const deltaTwoPort: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const deltaTwoRef: DeltaState = {
			past: 0,
			windows: Array.from({ length: blocks }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: blocks }, () => new Float32Array(matrixSize)),
		}
		const [overlapPort] = await Promise.all([
			forward.batch({
				spans: [
					{
						entries: [1, 2, 3],
						past: 0,
						positions: firstPositions,
						pages: [pageTwoPort],
						delta: deltaTwoPort,
						readout: true,
					},
				],
				check: stageNothing,
			}),
			forward.adapt({}),
		])
		const overlapRef = await reference.batch({
			spans: [
				{
					entries: [1, 2, 3],
					past: 0,
					positions: firstPositions,
					pages: [pageTwoRef],
					delta: deltaTwoRef,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(overlapPort.logits).toStrictEqual(overlapRef.logits)
		const followPort = await forward.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: nextPositions,
					pages: [pageTwoPort],
					delta: deltaTwoPort,
					readout: true,
				},
			],
			check: stageNothing,
		})
		const followRef = await reference.batch({
			spans: [
				{
					entries: [4, 5],
					past: 3,
					positions: nextPositions,
					pages: [pageTwoRef],
					delta: deltaTwoRef,
					readout: true,
				},
			],
			check: stageNothing,
		})
		expect(followPort.logits).toStrictEqual(followRef.logits)
		expect(deltaTwoPort).toStrictEqual(deltaTwoRef)
	})

	it('rejects in-flight calls immediately with DESTROYED when destroy starts before the worker replies', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port1.close())
		const options = await createRoundOptions(BASE, 16)
		onTestFinished(() => options.executor.destroy())
		const pendingIds: number[] = []
		const events: string[] = []
		const predictArrived = Promise.withResolvers<void>()
		port1.addEventListener('message', (event) => {
			if (!isForwardRequest(event.data)) return
			if (event.data.command === 'predict') {
				pendingIds.push(event.data.id)
				predictArrived.resolve()
				return
			}
			if (event.data.command === 'destroy') {
				events.push('workerDestroy')
				const destroyId = event.data.id
				for (const targetId of pendingIds) {
					port1.postMessage({ id: targetId, outcome: 'value', value: new Float32Array(1) })
				}
				queueMicrotask(() =>
					port1.postMessage({ id: destroyId, outcome: 'value', value: undefined }),
				)
			}
		})
		port1.start()
		const forward = new PortForward({ port: port2, context: options.context })
		const pending = forward.predict({ sequence: [1], past: 0, check: stageNothing })
		await predictArrived.promise
		const settled = pending.then(
			() => {
				events.push('settled')
				return 'resolved'
			},
			(error: unknown) => {
				events.push('settled')
				return isInferError(error) ? error.code : 'other'
			},
		)
		const closing = forward.destroy()
		expect(await settled).toBe('DESTROYED')
		await closing
		expect(events).toStrictEqual(['settled', 'workerDestroy'])
	})
})
