import { Adapter, isAdapterOptions } from '@src/core'
import { adapterToOptions, collectForwardBuffers } from '@src/server'
import { describe, expect, it } from 'vitest'
import { buildAdapterPair, TINY_ARCHITECTURE } from '../../setup.js'

describe('adapterToOptions', () => {
	it('projects a live Adapter into a plain structured-cloneable AdapterOptions record', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const base = 'b'.repeat(64)
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			base,
			scale: 0.5,
			pairs: [pair],
		})
		const projected = adapterToOptions(adapter)
		expect(isAdapterOptions(projected)).toBe(true)
		expect(projected).toStrictEqual({
			digest: adapter.digest,
			family: 'llama',
			alpha: 4,
			base,
			scale: 0.5,
			pairs: [
				{
					name: pair.name,
					layer: pair.layer,
					group: pair.group,
					slot: pair.slot,
					target: pair.target,
					columns: pair.columns,
					rows: pair.rows,
					rank: pair.rank,
					alpha: pair.alpha,
					down: pair.down,
					up: pair.up,
				},
			],
		})
		expect(structuredClone(projected)).toStrictEqual(projected)
		const unbound = new Adapter({
			digest: 'c'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [pair],
		})
		expect('base' in adapterToOptions(unbound)).toBe(false)
	})
})

describe('collectForwardBuffers', () => {
	it("lists a logits array's buffer, and none for an absent value", () => {
		const logits = new Float32Array(9)
		expect(collectForwardBuffers(logits)).toStrictEqual([logits.buffer])
		expect(collectForwardBuffers(undefined)).toStrictEqual([])
	})

	it("lists every array's buffer of a round, a prefill, and a cache copy, in order", () => {
		const state = new Float32Array(4)
		const logits = new Float32Array(9)
		const window = new Float32Array(3)
		const matrix = new Float32Array(16)
		const key = new Float32Array(8)
		const value = new Float32Array(8)
		const delta = { past: 1, windows: [window], matrices: [matrix] }
		expect(
			collectForwardBuffers({ states: [state], logits: [logits], state: delta }),
		).toStrictEqual([state.buffer, logits.buffer, window.buffer, matrix.buffer])
		expect(collectForwardBuffers({ states: [state], logits })).toStrictEqual([
			state.buffer,
			logits.buffer,
		])
		expect(collectForwardBuffers({ rows: 1, keys: [key], values: [value], delta })).toStrictEqual([
			key.buffer,
			value.buffer,
			window.buffer,
			matrix.buffer,
		])
	})

	it('lists a buffer two arrays share once, and leaves a shared buffer out', () => {
		const buffer = new ArrayBuffer(32)
		const shared = new Float32Array(new SharedArrayBuffer(16))
		expect(
			collectForwardBuffers({
				states: [new Float32Array(buffer, 0, 4), new Float32Array(buffer, 16, 4), shared],
				logits: [],
			}),
		).toStrictEqual([buffer])
	})
})
