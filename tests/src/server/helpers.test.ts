import { collectBackwardBuffers, readNodeHost } from '@src/server'
import { availableParallelism, totalmem } from 'node:os'
import { describe, expect, it } from 'vitest'
import { buildAdapterPair, TINY_ARCHITECTURE } from '../../setup.js'

describe('collectBackwardBuffers', () => {
	it('lists no buffer for an absent value, a finite number, and a step reading', () => {
		expect(collectBackwardBuffers(undefined)).toStrictEqual([])
		expect(collectBackwardBuffers(0.25)).toStrictEqual([])
		expect(collectBackwardBuffers({ loss: 1.5, count: 4 })).toStrictEqual([])
	})

	it('lists the buffers of a parameter state list in values, first, second order for each state', () => {
		const one = {
			name: 'a',
			shape: [2],
			values: new Float32Array(2),
			first: new Float32Array(2),
			second: new Float32Array(2),
		}
		const two = {
			name: 'b',
			shape: [3],
			values: new Float32Array(3),
			first: new Float32Array(3),
			second: new Float32Array(3),
			compensation: new Float32Array(3),
		}
		expect(collectBackwardBuffers([one, two])).toStrictEqual([
			one.values.buffer,
			one.first.buffer,
			one.second.buffer,
			two.values.buffer,
			two.first.buffer,
			two.second.buffer,
			two.compensation.buffer,
		])
		expect(collectBackwardBuffers([])).toStrictEqual([])
	})

	it("lists each pair's down and up buffers of an adapter options record", () => {
		const first = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const second = buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_gate', 2, 4, 11)
		expect(
			collectBackwardBuffers({
				digest: 'a'.repeat(64),
				family: 'llama',
				alpha: 4,
				pairs: [first, second],
			}),
		).toStrictEqual([first.down.buffer, first.up.buffer, second.down.buffer, second.up.buffer])
	})

	it("lists each entry's values buffer of a section options record", () => {
		const head = new Float32Array(16)
		const tail = new Float32Array(16)
		expect(
			collectBackwardBuffers({
				digest: 'b'.repeat(64),
				family: 'llama',
				entries: [
					{
						name: 'blk.0.attn_q.weight',
						layer: 0,
						target: 'attn_q',
						rows: 4,
						columns: 4,
						values: head,
					},
					{
						name: 'blk.1.attn_k.weight',
						layer: 1,
						target: 'attn_k',
						rows: 4,
						columns: 4,
						values: tail,
					},
				],
			}),
		).toStrictEqual([head.buffer, tail.buffer])
	})

	it('lists a buffer two arrays share once, in first-seen order', () => {
		const buffer = new ArrayBuffer(32)
		const state = {
			name: 'shared',
			shape: [4],
			values: new Float32Array(buffer, 0, 4),
			first: new Float32Array(buffer, 16, 4),
			second: new Float32Array(4),
		}
		expect(collectBackwardBuffers([state])).toStrictEqual([buffer, state.second.buffer])
	})

	it('leaves a SharedArrayBuffer out, because a transfer cannot move it', () => {
		const shared = new Float32Array(new SharedArrayBuffer(16))
		const state = {
			name: 'mixed',
			shape: [4],
			values: shared,
			first: new Float32Array(4),
			second: shared,
		}
		expect(collectBackwardBuffers([state])).toStrictEqual([state.first.buffer])
	})

	it('returns an empty list for StepReading and StepReading[] batch replies', () => {
		expect(collectBackwardBuffers({ loss: 1.25, count: 4 })).toStrictEqual([])
		expect(
			collectBackwardBuffers([
				{ loss: 1.25, count: 4 },
				{ loss: 0.75, count: 2 },
			]),
		).toStrictEqual([])
	})
})

describe('readNodeHost', () => {
	it('returns the reading itself, not a promise', () => {
		const reading = readNodeHost()
		expect(reading).not.toBeInstanceOf(Promise)
		expect(Object.keys(reading).toSorted()).toStrictEqual(['isolated', 'memory', 'simd', 'threads'])
	})

	it('reads the threads from the logical processors, leaving one for the caller', () => {
		const processors = availableParallelism()
		expect(readNodeHost().threads).toBe(processors >= 2 ? processors - 1 : 1)
	})

	it('reads the memory as the total bytes the host holds', () => {
		expect(readNodeHost().memory).toBe(totalmem())
	})

	it('reads isolation from the shared buffer and SIMD from the kernel modules', () => {
		const reading = readNodeHost({})
		expect(reading.isolated).toBe(typeof SharedArrayBuffer === 'function')
		expect(['relaxed', 'fixed', 'none']).toContain(reading.simd)
	})
})
