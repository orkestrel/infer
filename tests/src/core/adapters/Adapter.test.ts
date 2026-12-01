import { Adapter, LearnError } from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildAdapterPair, TINY_ARCHITECTURE } from '../../../setup.js'

const DIGEST = 'a'.repeat(64)
const BASE = 'b'.repeat(64)

describe('Adapter', () => {
	it('constructs an immutable adapter with default scale 1 and normalizes negative zero', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
		})
		expect(adapter.digest).toBe(DIGEST)
		expect(adapter.family).toBe('llama')
		expect(adapter.alpha).toBe(4)
		expect(adapter.base).toBe(BASE)
		expect(adapter.scale).toBe(1)
		expect(adapter.pairs).toHaveLength(1)
		expect(Object.isFrozen(adapter.pairs)).toBe(true)
		expect(Object.isFrozen(adapter.pairs[0])).toBe(true)
		const zero = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			scale: -0,
			pairs: [pair],
		})
		expect(Object.is(zero.scale, 0)).toBe(true)
	})

	it('returns a scaled immutable view sharing exact down and up weight arrays with zero copy', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_gate')
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
		})
		const scaled = adapter.scaled(0.25)
		expect(scaled).not.toBe(adapter)
		expect(scaled.scale).toBe(0.25)
		expect(adapter.scale).toBe(1)
		expect(scaled.digest).toBe(adapter.digest)
		expect(scaled.base).toBe(adapter.base)
		expect(scaled.pairs).toBe(adapter.pairs)
		expect(scaled.pairs[0]?.down).toBe(adapter.pairs[0]?.down)
		expect(scaled.pairs[0]?.up).toBe(adapter.pairs[0]?.up)
		expect(Object.is(adapter.scaled(-0).scale, 0)).toBe(true)
	})

	it('refuses invalid constructor options with ARGUMENT', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		expect(
			() => new Adapter({ digest: 'short', family: 'llama', alpha: 4, pairs: [pair] }),
		).toThrow(LearnError)
		expect(() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 0, pairs: [pair] })).toThrow(
			LearnError,
		)
		expect(() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [] })).toThrow(
			LearnError,
		)
		expect(
			() =>
				new Adapter({
					digest: DIGEST,
					family: 'llama',
					alpha: 4,
					scale: Number.POSITIVE_INFINITY,
					pairs: [pair],
				}),
		).toThrow(LearnError)
		expect(
			() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [pair, pair] }),
		).toThrow(LearnError)
	})

	it('refuses non-finite scale values passed to scaled with ARGUMENT', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const adapter = new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [pair] })
		expect(() => adapter.scaled(Number.NaN)).toThrow(LearnError)
		expect(() => adapter.scaled(Number.POSITIVE_INFINITY)).toThrow(LearnError)
		expect(() => adapter.scaled(Number.NEGATIVE_INFINITY)).toThrow(LearnError)
	})
})
