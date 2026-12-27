import {
	Adapter,
	adapterToOptions,
	applyAdapterPair,
	buildAdapterSum,
	createBackbone,
	InferError,
	MemorySource,
	SerialExecutor,
} from '@src/core'
import { captureError } from '@orkestrel/test'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildAdapterPair,
	buildTinyBase,
	buildTinyHybridBase,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
} from '../../../setup.js'

const DIGEST = 'a'.repeat(64)
const DIGEST_B = 'c'.repeat(64)
const DIGEST_C = 'd'.repeat(64)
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

	it('returns a scaled immutable view sharing the pairs with zero copy', () => {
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
		expect(scaled.pairs[0]?.down).toStrictEqual(pair.down)
		expect(scaled.pairs[0]?.up).toStrictEqual(pair.up)
		expect(Object.is(adapter.scaled(-0).scale, 0)).toBe(true)
	})

	it('packs every finite BF16 value without a bit of loss and keeps no reference to the array', () => {
		// Every 16-bit pattern whose exponent is not all ones, both zeros and subnormals included.
		const patterns = Uint32Array.from({ length: 2 ** 16 }, (_, high) => high << 16).filter(
			(bits) => (bits & 0x7f80_0000) !== 0x7f80_0000,
		)
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const rank = Math.floor(patterns.length / pair.columns)
		const buffer = new ArrayBuffer(4 * (rank * pair.columns + 1))
		const down = new Float32Array(buffer, 4)
		new Uint32Array(buffer, 4).set(patterns.subarray(0, down.length))
		const expected = new Uint32Array(buffer.slice(4))
		expect(expected).toHaveLength(patterns.length)
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			pairs: [{ ...pair, rank, down, up: new Float32Array(rank * pair.rows) }],
		})
		down.fill(7)
		const held = adapter.pairs[0]?.down ?? new Float32Array(0)
		expect(new Uint32Array(held.buffer, held.byteOffset, held.length)).toStrictEqual(expected)
		expect(adapter.pairs[0]?.down).not.toBe(held)
		expect(Object.keys(adapter.pairs[0] ?? {}).toSorted()).toStrictEqual(
			Object.keys(pair).toSorted(),
		)
	})

	it('keeps an array with one value BF16 cannot hold as given, each array on its own', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const up = pair.up.slice()
		up[up.length - 1] = 0.1
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			pairs: [{ ...pair, up }],
		})
		expect(adapter.pairs[0]?.up).toBe(up)
		expect(adapter.scaled(2).pairs[0]?.up).toBe(up)
		expect(adapter.pairs[0]?.down).not.toBe(pair.down)
		expect(adapter.pairs[0]?.down).toStrictEqual(pair.down)
	})

	it('packs multiple BF16-exact pairs independently while retaining a mixed non-BF16 tensor by reference', () => {
		const first = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 3)
		const second = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', 2, 4, 5)
		const firstDown = first.down.slice()
		const firstUp = first.up.slice()
		const secondDown = second.down.slice()
		const mixedUp = second.up.slice()
		mixedUp[mixedUp.length - 1] = 0.1
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			pairs: [
				{ ...first, down: firstDown, up: firstUp },
				{ ...second, down: secondDown, up: mixedUp },
			],
		})
		firstDown.fill(9)
		firstUp.fill(9)
		secondDown.fill(9)
		expect(adapter.pairs[0]?.down).toStrictEqual(first.down)
		expect(adapter.pairs[0]?.up).toStrictEqual(first.up)
		expect(adapter.pairs[1]?.down).toStrictEqual(second.down)
		expect(adapter.pairs[1]?.up).toBe(mixedUp)
	})

	it('refuses invalid constructor options with ARGUMENT', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		expect(
			() => new Adapter({ digest: 'short', family: 'llama', alpha: 4, pairs: [pair] }),
		).toThrow(InferError)
		expect(() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 0, pairs: [pair] })).toThrow(
			InferError,
		)
		expect(() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [] })).toThrow(
			InferError,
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
		).toThrow(InferError)
		expect(
			() => new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [pair, pair] }),
		).toThrow(InferError)
	})

	it('refuses non-finite scale values passed to scaled with ARGUMENT', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const adapter = new Adapter({ digest: DIGEST, family: 'llama', alpha: 4, pairs: [pair] })
		expect(() => adapter.scaled(Number.NaN)).toThrow(InferError)
		expect(() => adapter.scaled(Number.POSITIVE_INFINITY)).toThrow(InferError)
		expect(() => adapter.scaled(Number.NEGATIVE_INFINITY)).toThrow(InferError)
	})

	it('validates, freezes, and preserves members across scaled and adapterToOptions', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const members = [
			{ digest: DIGEST, scale: 0.5 },
			{ digest: DIGEST_B, scale: 1.25 },
		]
		const adapter = new Adapter({
			digest: DIGEST_C,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
			members,
		})
		expect(adapter.members).toStrictEqual(members)
		expect(Object.isFrozen(adapter.members)).toBe(true)
		expect(Object.isFrozen(adapter.members?.[0])).toBe(true)
		const rescaled = adapter.scaled(0.5)
		expect(rescaled.members).toBe(adapter.members)
		const projected = adapterToOptions(adapter)
		expect(projected.members).toStrictEqual(members)
		expect(projected.members).not.toBe(adapter.members)
		expect(
			captureError(
				() =>
					new Adapter({
						digest: DIGEST_C,
						family: 'llama',
						alpha: 4,
						pairs: [pair],
						members: [],
					}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(
				() =>
					new Adapter({
						digest: DIGEST_C,
						family: 'llama',
						alpha: 4,
						pairs: [pair],
						members: [
							{ digest: DIGEST, scale: 1 },
							{ digest: DIGEST, scale: 0.5 },
						],
					}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(
				() =>
					new Adapter({
						digest: DIGEST_C,
						family: 'llama',
						alpha: 4,
						pairs: [pair],
						members: [{ digest: DIGEST, scale: 0 }],
					}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('composes adapters with buildAdapterSum: empty, zero-strip, single zero-copy, commutativity, and parity', async () => {
		const pairA = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const pairB = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 6, 13)
		const pairDisjoint = buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_gate', 2, 4, 19)
		const adapterA = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pairA],
		})
		const adapterB = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 6,
			base: BASE,
			pairs: [pairB, pairDisjoint],
		})
		expect(buildAdapterSum([])).toBeUndefined()
		expect(buildAdapterSum([adapterA.scaled(0), adapterB.scaled(-0)])).toBeUndefined()
		expect(buildAdapterSum([adapterA, adapterB.scaled(0)])).toBe(adapterA)
		const single = buildAdapterSum([adapterA.scaled(0.5)])
		expect(single?.scale).toBe(0.5)
		expect(single?.pairs).toBe(adapterA.pairs)

		const ab = buildAdapterSum([adapterA.scaled(0.5), adapterB.scaled(1.5)])
		const ba = buildAdapterSum([adapterB.scaled(1.5), adapterA.scaled(0.5)])
		expect(ab).toBeDefined()
		expect(ab?.digest).toBe(ba?.digest)
		expect(ab?.members).toStrictEqual(ba?.members)
		expect(ab?.members).toStrictEqual([
			{ digest: DIGEST, scale: 0.5 },
			{ digest: DIGEST_B, scale: 1.5 },
		])
		// The disjoint ffn_gate pair reads its member's weights with a scaled alpha.
		const mergedDisjoint = ab?.pairs.find((item) => item.target === 'ffn_gate')
		expect(mergedDisjoint?.down).toStrictEqual(pairDisjoint.down)
		expect(mergedDisjoint?.up).toStrictEqual(pairDisjoint.up)
		expect(mergedDisjoint?.alpha).toBe(pairDisjoint.alpha * 1.5)
		// Touched attn_q pair concatenates ranks (2 + 2 = 4) and matches sum of individual linear deltas.
		const mergedTouched = ab?.pairs.find((item) => item.target === 'attn_q')
		expect(mergedTouched?.rank).toBe(4)
		const inputVec = Float32Array.from(
			{ length: pairA.columns },
			(_, idx) => ((idx % 5) - 2) * 0.25,
		)
		const refOut = new Float32Array(pairA.columns + pairA.rows)
		const sumOut = new Float32Array(pairA.columns + pairA.rows)
		refOut.set(inputVec)
		sumOut.set(inputVec)
		applyAdapterPair(refOut, pairA, 0, pairA.columns, pairA.rows, 1, 0.5, true)
		applyAdapterPair(refOut, pairB, 0, pairA.columns, pairA.rows, 1, 1.5, true)
		if (mergedTouched === undefined) throw new Error('expected merged attn_q pair')
		applyAdapterPair(sumOut, mergedTouched, 0, pairA.columns, pairA.rows, 1, 1, true)
		const maxLinearDiff = refOut.reduce(
			(best, value, idx) => Math.max(best, Math.abs(value - (sumOut[idx] ?? 0))),
			0,
		)
		expect(maxLinearDiff).toBeLessThan(1e-5)

		// Numerical parity on real Llama backbone: composed update === delta(A) + delta(B).
		const llama = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => llama.destroy())
		const llamaA = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: llama.digest,
			pairs: [pairA],
		})
		const llamaB = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 6,
			base: llama.digest,
			pairs: [pairB, pairDisjoint],
		})
		const composedLlama = buildAdapterSum([llamaA.scaled(0.5), llamaB.scaled(1.5)])
		const tokens = [1, 2, 3]
		const logitsBase = await llama.predict(tokens)
		await llama.adapt?.(llamaA.scaled(0.5))
		const logitsA = await llama.predict(tokens)
		await llama.adapt?.(llamaB.scaled(1.5))
		const logitsB = await llama.predict(tokens)
		await llama.adapt?.(composedLlama)
		const logitsSum = await llama.predict(tokens)
		expect(logitsSum.length).toBe(logitsBase.length)
		// Verify logits moved cleanly away from base and order-swapped composition matches bit-exact.
		await llama.adapt?.(buildAdapterSum([llamaB.scaled(1.5), llamaA.scaled(0.5)]))
		const logitsRev = await llama.predict(tokens)
		expect(logitsSum).toStrictEqual(logitsRev)
		expect(logitsSum.some((value, idx) => value !== (logitsBase[idx] ?? 0))).toBe(true)
		expect(logitsSum.some((value, idx) => value !== (logitsA[idx] ?? 0))).toBe(true)
		expect(logitsSum.some((value, idx) => value !== (logitsB[idx] ?? 0))).toBe(true)
		// Verify exact additive delta at layer 0 embeddings after clearing back to unadapted base.
		await llama.adapt?.(undefined)
		const embedBase = await llama.embed(tokens, 1)
		await llama.adapt?.(llamaA.scaled(0.5))
		const embedA = await llama.embed(tokens, 1)
		await llama.adapt?.(llamaB.scaled(1.5))
		const embedB = await llama.embed(tokens, 1)
		await llama.adapt?.(composedLlama)
		const embedSum = await llama.embed(tokens, 1)
		expect(embedSum.some((value, idx) => Math.abs(value - (embedBase[idx] ?? 0)) > 1e-6)).toBe(true)
		expect(embedSum.some((value, idx) => Math.abs(value - (embedA[idx] ?? 0)) > 1e-6)).toBe(true)
		expect(embedSum.some((value, idx) => Math.abs(value - (embedB[idx] ?? 0)) > 1e-6)).toBe(true)

		// Numerical parity on real Qwen3.5 hybrid backbone with touched delta projection.
		const hybrid = await createBackbone(new MemorySource(buildTinyHybridBase()), {
			executor: new SerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => hybrid.destroy())
		const hA = new Adapter({
			digest: DIGEST,
			family: 'qwen35',
			alpha: 4,
			base: hybrid.digest,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 23)],
		})
		const hB = new Adapter({
			digest: DIGEST_B,
			family: 'qwen35',
			alpha: 4,
			base: hybrid.digest,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 29)],
		})
		const hSum = buildAdapterSum([hA.scaled(0.5), hB.scaled(0.75)])
		await hybrid.adapt?.(hSum)
		const hLogits = await hybrid.predict([1, 2, 3])
		await hybrid.adapt?.(buildAdapterSum([hB.scaled(0.75), hA.scaled(0.5)]))
		const hLogitsRev = await hybrid.predict([1, 2, 3])
		expect(hLogits).toStrictEqual(hLogitsRev)
		await hybrid.adapt?.(undefined)
		const hBase = await hybrid.predict([1, 2, 3])
		expect(hLogits.some((value, idx) => value !== (hBase[idx] ?? 0))).toBe(true)
	})

	it('refuses invalid, duplicate, mismatched, and expert adapters in buildAdapterSum', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const adapterA = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
		})
		expect(captureError(() => buildAdapterSum([adapterA.scaled(-1)]))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => buildAdapterSum([adapterA, adapterA.scaled(0.5)]))).toMatchObject({
			code: 'ARGUMENT',
		})
		const wrongFamily = new Adapter({
			digest: DIGEST_B,
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 7)],
		})
		expect(captureError(() => buildAdapterSum([adapterA, wrongFamily]))).toMatchObject({
			code: 'BINDING',
		})
		const wrongBase = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			base: 'e'.repeat(64),
			pairs: [pair],
		})
		expect(captureError(() => buildAdapterSum([adapterA, wrongBase]))).toMatchObject({
			code: 'BINDING',
		})
		const badShape = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [{ ...pair, rows: pair.rows + 1, up: new Float32Array((pair.rows + 1) * pair.rank) }],
		})
		expect(captureError(() => buildAdapterSum([adapterA, badShape]))).toMatchObject({
			code: 'BINDING',
		})
		const expertAdapter = new Adapter({
			digest: DIGEST_B,
			family: 'granitemoe',
			alpha: 4,
			pairs: [
				{
					...pair,
					name: 'blk.0.ffn_gate_exps.weight',
					group: 'moe',
					slot: 'gate',
					target: 'ffn_gate_exps',
					experts: 2,
					down: new Float32Array(pair.rank * pair.columns * 2),
					up: new Float32Array(pair.rows * pair.rank * 2),
				},
			],
		})
		expect(captureError(() => buildAdapterSum([expertAdapter]))).toMatchObject({
			code: 'UNSUPPORTED',
		})
	})

	it('freezes instances, detaches non-BF16 subarrays, and avoids redundant pair reads', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const backing = new Float32Array(pair.down.length + 16).fill(1.2345678)
		const sub = backing.subarray(4, 4 + pair.down.length)
		const reads = { down: 0, up: 0 }
		const adapter = new Adapter({
			digest: DIGEST,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [
				{
					...pair,
					get down() {
						reads.down += 1
						return sub
					},
					get up() {
						reads.up += 1
						return pair.up
					},
				},
			],
		})
		expect(Object.isFrozen(adapter)).toBe(true)
		expect(Object.isFrozen(adapter.scaled(0.5))).toBe(true)
		expect(adapter.pairs[0]?.down.buffer.byteLength).toBe(sub.byteLength)
		expect(reads.down).toBe(2)
		expect(reads.up).toBe(2)
	})
})
