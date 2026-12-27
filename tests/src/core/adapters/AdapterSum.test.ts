import type { AdapterInterface } from '@src/core'
import {
	Adapter,
	ADAPTER_RANK_LIMIT,
	AdapterSum,
	buildAdapterSum,
	buildPassAdapter,
	checkAdapterBinding,
} from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	buildAdapterPair,
	createRecordingAdapter,
	PASS_LIMITS,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
} from '../../../setup.js'

const DIGEST_A = 'a'.repeat(64)
const DIGEST_B = 'c'.repeat(64)
const DIGEST_C = 'd'.repeat(64)
const BASE = 'b'.repeat(64)

describe('AdapterSum', () => {
	it('concatenates a shared target across ranks and reads a lone target through its member', () => {
		const pairA = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const pairB = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 3, 6, 13)
		const lone = buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_gate', 2, 4, 19)
		const a = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pairA],
		})
		const b = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 6,
			base: BASE,
			pairs: [lone, pairB],
		})
		const sum = new AdapterSum([b.scaled(1.5), a.scaled(0.5)])
		expect(sum.members).toStrictEqual([
			{ digest: DIGEST_A, scale: 0.5 },
			{ digest: DIGEST_B, scale: 1.5 },
		])
		expect([sum.family, sum.alpha, sum.scale, sum.base]).toStrictEqual(['llama', 1, 1, BASE])
		expect(sum.digest).toBe(new AdapterSum([a.scaled(0.5), b.scaled(1.5)]).digest)
		expect(sum.digest).not.toBe(new AdapterSum([a, b.scaled(1.5)]).digest)
		expect(sum.pairs.map(({ name, rank, alpha }) => [name, rank, alpha])).toStrictEqual([
			['blk.0.attn_q.weight', 5, 5],
			['blk.1.ffn_gate.weight', 2, 6],
		])
		const [shared, single] = sum.pairs
		expect(shared?.down).toStrictEqual(Float32Array.from([...pairA.down, ...pairB.down]))
		// Each row holds a's two columns times 0.5 * 4 / 2, then b's three times 1.5 * 6 / 3.
		expect(shared?.up).toStrictEqual(
			Float32Array.from({ length: pairA.rows * 5 }, (_, at) => {
				const row = Math.floor(at / 5)
				const column = at % 5
				return column < 2
					? (pairA.up[row * 2 + column] ?? 0)
					: 3 * (pairB.up[row * 3 + column - 2] ?? 0)
			}),
		)
		expect(single?.down).toStrictEqual(lone.down)
		expect(single?.up).toStrictEqual(lone.up)
		expect(() => checkAdapterBinding(sum, TINY_ARCHITECTURE, BASE)).not.toThrow()
	})

	it('holds no weight copy: every read goes to the members, and a scaled view shares the pairs', () => {
		const first = createRecordingAdapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7),
				buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_up', 2, 4, 9),
			],
		})
		const second = createRecordingAdapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 13)],
		})
		const sum = new AdapterSum([first.adapter, second.adapter])
		first.reads.clear()
		second.reads.clear()
		const halved = sum.scaled(0.5)
		expect(halved.pairs).toBe(sum.pairs)
		expect([halved.scale, halved.digest, halved.members]).toStrictEqual([
			0.5,
			sum.digest,
			sum.members,
		])
		expect(Object.is(sum.scaled(-0).scale, 0)).toBe(true)
		expect(first.reads.count + second.reads.count).toBe(0)

		const shared = requireValue(sum.pairs[0], 'the shared pair')
		expect(shared.down).not.toBe(shared.down)
		expect(first.reads.calls).toStrictEqual([['attn_q.down'], ['attn_q.down']])
		expect(second.reads.calls).toStrictEqual([['attn_q.down'], ['attn_q.down']])
		const lone = requireValue(sum.pairs[1], 'the lone pair')
		expect(lone.up).toBe(lone.up)

		// An upload reads each weight array of each member a single time.
		first.reads.clear()
		second.reads.clear()
		buildPassAdapter(sum, 8, PASS_LIMITS)
		expect(first.reads.calls.flat().toSorted()).toStrictEqual([
			'attn_q.down',
			'attn_q.up',
			'ffn_up.down',
			'ffn_up.up',
		])
		expect(second.reads.calls.flat().toSorted()).toStrictEqual(['attn_q.down', 'attn_q.up'])
		for (const scale of [Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(captureError(() => sum.scaled(scale))).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('refuses active adapters whose highest pair ranks total more than ADAPTER_RANK_LIMIT and leaves a lone adapter uncapped', () => {
		const [half, over, wide] = [
			ADAPTER_RANK_LIMIT / 2,
			ADAPTER_RANK_LIMIT / 2 + 1,
			2 * ADAPTER_RANK_LIMIT,
		].map(
			(rank, index) =>
				new Adapter({
					digest: `${index + 1}`.repeat(64),
					family: 'llama',
					alpha: 4,
					pairs: [
						buildAdapterPair(TINY_ARCHITECTURE, index, 'attn_q', 1, 4, 5),
						buildAdapterPair(TINY_ARCHITECTURE, index, 'ffn_down', rank, 4, 7),
					],
				}),
		)
		const small = requireValue(half, 'the rank 8 adapter')
		const large = requireValue(over, 'the rank 9 adapter')
		const lone = requireValue(wide, 'the rank 32 adapter')
		const twin = new Adapter({
			digest: DIGEST_C,
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_down', ADAPTER_RANK_LIMIT / 2, 4, 11)],
		})
		expect(new AdapterSum([small, twin]).pairs.at(-1)?.rank).toBe(ADAPTER_RANK_LIMIT)
		// The two adapters share no target, so the total counts each adapter's own highest rank.
		for (const [list, rank] of [
			[[small, large], ADAPTER_RANK_LIMIT + 1],
			[[lone, small], 2 * ADAPTER_RANK_LIMIT + ADAPTER_RANK_LIMIT / 2],
		] as const) {
			const refusal = { code: 'ARGUMENT', context: { rank, limit: ADAPTER_RANK_LIMIT } }
			expect(captureError(() => buildAdapterSum(list))).toMatchObject(refusal)
			expect(captureError(() => new AdapterSum(list))).toMatchObject(refusal)
		}
		expect(buildAdapterSum([lone])).toBe(lone)
		expect(buildAdapterSum([lone, small.scaled(0)])).toBe(lone)
		expect(new AdapterSum([lone]).pairs.at(-1)?.rank).toBe(2 * ADAPTER_RANK_LIMIT)
	})

	it('carries a base only when every active member declares it', () => {
		const [declared, silent, matching] = [BASE, undefined, BASE].map(
			(base, index) =>
				new Adapter({
					digest: `${index + 1}`.repeat(64),
					family: 'llama',
					alpha: 4,
					...(base === undefined ? {} : { base }),
					pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 3 + index)],
				}),
		)
		const first = requireValue(declared, 'the declaring adapter')
		const second = requireValue(silent, 'the silent adapter')
		const third = requireValue(matching, 'the matching adapter')
		expect(buildAdapterSum([first, third])?.base).toBe(BASE)
		expect(buildAdapterSum([first, second])?.base).toBeUndefined()
		expect(buildAdapterSum([second, first])?.base).toBeUndefined()
		expect(buildAdapterSum([first, second.scaled(0), third])?.base).toBe(BASE)
		expect(buildAdapterSum([first, second.scaled(0), third])?.digest).toBe(
			buildAdapterSum([first, third])?.digest,
		)
	})

	it('refuses every malformed or mismatched list and makes an empty sum of zero-scale adapters', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const adapter = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
		})
		const others: ReadonlyArray<readonly [code: string, other: AdapterInterface]> = [
			['ARGUMENT', adapter.scaled(0.5)],
			[
				'BINDING',
				new Adapter({
					digest: DIGEST_B,
					family: 'qwen35',
					alpha: 4,
					pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 7)],
				}),
			],
			[
				'BINDING',
				new Adapter({
					digest: DIGEST_B,
					family: 'llama',
					alpha: 4,
					base: 'e'.repeat(64),
					pairs: [pair],
				}),
			],
			[
				'BINDING',
				new Adapter({
					digest: DIGEST_B,
					family: 'llama',
					alpha: 4,
					pairs: [{ ...pair, columns: 2 * pair.columns, down: new Float32Array(4 * pair.columns) }],
				}),
			],
			[
				'ARGUMENT',
				new Adapter({
					digest: DIGEST_B,
					family: 'llama',
					alpha: 4,
					pairs: [{ ...pair, up: new Float32Array(pair.up.length).fill(3e38) }],
				}),
			],
		]
		for (const [code, other] of others) {
			expect(captureError(() => new AdapterSum([adapter, other]))).toMatchObject({ code })
		}
		for (const list of [[], [undefined], undefined, [adapter.scaled(-1)]]) {
			expect(captureError(() => Reflect.construct(AdapterSum, [list]))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		// A zero-scale adapter still validates, though the sum leaves it out.
		expect(
			captureError(() => new AdapterSum([adapter, requireValue(others[1])[1].scaled(0)])),
		).toMatchObject({ code: 'BINDING' })
		const empty = new AdapterSum([adapter.scaled(0)])
		expect([empty.pairs, empty.members, empty.base]).toStrictEqual([[], [], undefined])
	})

	it('skips redundant member widening on trusted Adapters with multiplier <= 1 while still catching overflow', () => {
		const pairA = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 2, 7)
		const pairB = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 2, 13)
		const adapterA = new Adapter({ digest: DIGEST_A, family: 'llama', alpha: 2, pairs: [pairA] })
		const adapterB = new Adapter({ digest: DIGEST_B, family: 'llama', alpha: 2, pairs: [pairB] })
		const sum = new AdapterSum([adapterA, adapterB])
		expect(sum.pairs[0]?.rank).toBe(4)
		expect(sum.pairs[0]?.down).toStrictEqual(Float32Array.from([...pairA.down, ...pairB.down]))
		const huge = new Adapter({
			digest: DIGEST_C,
			family: 'llama',
			alpha: 2,
			pairs: [{ ...pairB, up: new Float32Array(pairB.up.length).fill(3e38) }],
		})
		expect(captureError(() => new AdapterSum([adapterA, huge.scaled(2)]))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('freezes sum instances and refuses prototype-spoofed Adapter records', () => {
		const pairA = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const pairB = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 11)
		const adapterA = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			pairs: [pairA],
		})
		const adapterB = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			pairs: [pairB],
		})
		const sum = new AdapterSum([adapterA, adapterB])
		expect(Object.isFrozen(adapterA)).toBe(true)
		expect(Object.isFrozen(sum)).toBe(true)
		expect(Object.isFrozen(sum.scaled(0.5))).toBe(true)
		const spoof: unknown = Object.create(Adapter.prototype, {
			digest: { value: DIGEST_C },
			family: { value: 'llama' },
			alpha: { value: 4 },
			base: { value: undefined },
			scale: { value: 1 },
			pairs: { value: [null] },
			members: { value: undefined },
			scaled: { value: () => adapterA },
		})
		expect(captureError(() => Reflect.construct(AdapterSum, [[spoof]]))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})
