import type { AdapterInterface } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import { Adapter, AdapterManager, buildAdapterSum } from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildAdapterPair, TINY_ARCHITECTURE, TINY_HYBRID_ARCHITECTURE } from '../../../setup.js'

const BASE = 'b'.repeat(64)
const DIGEST_A = 'a'.repeat(64)
const DIGEST_B = 'c'.repeat(64)
const DIGEST_C = 'd'.repeat(64)

describe('AdapterManager', () => {
	it('adds, reads, checks, sorts, replaces, removes, and clears labeled adapters with change hooks', () => {
		const events: Array<{
			readonly removed: readonly string[]
			readonly replacement: string | undefined
		}> = []
		const pairA = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const pairB = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 13)
		const pairC = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 19)
		const adapterA = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pairA],
		})
		const adapterB = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pairB],
		})
		const adapterC = new Adapter({
			digest: DIGEST_C,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pairC],
		})
		const manager = new AdapterManager({
			architecture: TINY_ARCHITECTURE,
			base: BASE,
			adapters: { zebra: adapterB },
			change: (removed: readonly AdapterInterface[], replacement?: AdapterInterface) => {
				events.push({
					removed: removed.map((entry) => entry.digest),
					replacement: replacement?.digest,
				})
			},
		})
		expect(manager.list()).toStrictEqual(['zebra'])
		expect(manager.has('zebra')).toBe(true)
		expect(manager.get('zebra')).toBe(adapterB)
		expect(manager.get('missing')).toBeUndefined()
		expect(manager.has('missing')).toBe(false)

		manager.add('alpha', adapterA)
		expect(manager.list()).toStrictEqual(['alpha', 'zebra'])
		expect(events).toStrictEqual([])

		manager.replace('alpha', adapterC)
		expect(manager.get('alpha')).toBe(adapterC)
		expect(events).toStrictEqual([{ removed: [DIGEST_A], replacement: DIGEST_C }])

		expect(manager.remove('missing')).toBe(false)
		expect(manager.remove('zebra')).toBe(true)
		expect(manager.list()).toStrictEqual(['alpha'])
		expect(events.at(-1)).toStrictEqual({ removed: [DIGEST_B], replacement: undefined })

		manager.clear()
		expect(manager.list()).toStrictEqual([])
		expect(events.at(-1)).toStrictEqual({ removed: [DIGEST_C], replacement: undefined })

		const countAfterClear = events.length
		manager.clear()
		expect(events).toHaveLength(countAfterClear)
	})

	it('refuses invalid labels, duplicates, missing replacements, malformed base, and binding mismatches', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)
		const adapterA = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			base: BASE,
			pairs: [pair],
		})
		const manager = new AdapterManager({ architecture: TINY_ARCHITECTURE, base: BASE })
		for (const badLabel of ['', ' lead', 'trail ', 'a>b', 'a#b', 'a@b']) {
			expect(captureError(() => manager.add(badLabel, adapterA))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		expect(captureError(() => manager.replace('absent', adapterA))).toMatchObject({
			code: 'ARGUMENT',
		})
		manager.add('alpha', adapterA)
		expect(captureError(() => manager.add('alpha', adapterA))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => new AdapterManager({ base: 'not-a-digest' }))).toMatchObject({
			code: 'ARGUMENT',
		})
		const wrongBase = new Adapter({
			digest: DIGEST_B,
			family: 'llama',
			alpha: 4,
			base: 'f'.repeat(64),
			pairs: [pair],
		})
		expect(captureError(() => manager.add('wrong-base', wrongBase))).toMatchObject({
			code: 'BINDING',
		})
		const wrongFamily = new Adapter({
			digest: DIGEST_C,
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 11)],
		})
		expect(captureError(() => manager.add('wrong-family', wrongFamily))).toMatchObject({
			code: 'BINDING',
		})
		const boundFamily = new Adapter({
			digest: DIGEST_C,
			family: 'qwen35',
			alpha: 4,
			base: BASE,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv', 2, 4, 11)],
		})
		expect(captureError(() => manager.add('wrong-family', boundFamily))).toMatchObject({
			code: 'BINDING',
		})
	})

	it.each([
		['with an architecture', { architecture: TINY_ARCHITECTURE, base: BASE }],
		['without an architecture', { base: BASE }],
	])(
		'refuses a missing base, another base, and a composition over a missing base with BINDING %s',
		(_name, options) => {
			const [bound, silent, foreign] = [BASE, undefined, 'f'.repeat(64)].map(
				(base, index) =>
					new Adapter({
						digest: `${index + 1}`.repeat(64),
						family: 'llama',
						alpha: 4,
						...(base === undefined ? {} : { base }),
						pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 5 + index)],
					}),
			)
			const first = requireValue(bound, 'the bound adapter')
			const second = requireValue(silent, 'the adapter without a base')
			const third = requireValue(foreign, 'the adapter of another base')
			const manager = new AdapterManager(options)
			manager.add('bound', first)
			const partial = requireValue(buildAdapterSum([first, second]), 'the partial composition')
			for (const adapter of [second, partial]) {
				expect(captureError(() => manager.add('silent', adapter))).toMatchObject({
					code: 'BINDING',
					message: expect.stringContaining('declares no base digest'),
					context: { adapter: 'silent', expected: BASE },
				})
				expect(captureError(() => manager.replace('bound', adapter))).toMatchObject({
					code: 'BINDING',
				})
			}
			expect(captureError(() => manager.add('foreign', third))).toMatchObject({
				code: 'BINDING',
				context: { adapter: 'foreign', expected: BASE, base: third.base },
			})
			expect(
				captureError(() => new AdapterManager({ ...options, adapters: { silent: second } })),
			).toMatchObject({ code: 'BINDING' })
			expect(manager.list()).toStrictEqual(['bound'])
			expect(manager.get('bound')).toBe(first)

			const twin = new Adapter({
				digest: DIGEST_A,
				family: 'llama',
				alpha: 4,
				base: BASE,
				pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 11)],
			})
			const whole = requireValue(buildAdapterSum([first, twin]), 'the whole composition')
			manager.add('whole', whole)
			expect(manager.get('whole')).toBe(whole)
		},
	)

	it('admits an adapter without a base where the manager holds none', () => {
		const adapter = new Adapter({
			digest: DIGEST_A,
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 7)],
		})
		const manager = new AdapterManager({ architecture: TINY_ARCHITECTURE })
		manager.add('open', adapter)
		expect(manager.get('open')).toBe(adapter)
	})
})
