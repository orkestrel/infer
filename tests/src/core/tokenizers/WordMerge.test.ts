import { WordMerge } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildMergeRanks,
	buildSeededMerges,
	buildSeededWords,
	encodeByteLevel,
	FIXTURE_MERGES,
	MERGE_ALPHABETS,
	MERGE_SEEDS,
	mergeByRescan,
	TOKENIZER_SAMPLE,
} from '../../../setup.js'

describe('WordMerge', () => {
	it('merges the pair ranked first, the leftmost among equal ranks, until no pair has a rank', () => {
		const ranks = new Map([
			['h e', 0],
			['l l', 1],
			['he ll', 2],
		])
		const chain = new Map([
			['a b', 0],
			['ab c', 1],
		])
		const tied = new Map([
			['b c', 0],
			['c a', 0],
		])
		expect(new WordMerge(['a', 'b', 'c'], { ranks: chain }).execute()).toStrictEqual(['abc'])
		expect(new WordMerge(['h', 'e', 'l', 'l', 'o'], { ranks }).execute()).toStrictEqual([
			'hell',
			'o',
		])
		expect(new WordMerge(['l', 'l', 'l', 'l'], { ranks }).execute()).toStrictEqual(['ll', 'll'])
		expect(new WordMerge(['l', 'l', 'l'], { ranks }).execute()).toStrictEqual(['ll', 'l'])
		expect(new WordMerge(['b', 'c', 'a'], { ranks: tied }).execute()).toStrictEqual(['bc', 'a'])
		expect(new WordMerge(['x', 'y'], { ranks }).execute()).toStrictEqual(['x', 'y'])
		expect(new WordMerge([], { ranks }).execute()).toStrictEqual([])
		expect(new WordMerge(['a'], { ranks: new Map([['a a', 0]]) }).execute()).toStrictEqual(['a'])
	})

	it('merges a pair the merge before it formed, on either side', () => {
		const ranks = new Map([
			['a a', 0],
			['aa aa', 1],
			['b aa', 2],
			['baa aa', 3],
		])
		const word = ['b', 'a', 'a', 'c', 'a', 'a']
		expect(new WordMerge(['a', 'a', 'a', 'a'], { ranks }).execute()).toStrictEqual(['aaaa'])
		expect(new WordMerge(['b', 'a', 'a', 'a', 'a'], { ranks }).execute()).toStrictEqual([
			'b',
			'aaaa',
		])
		expect(new WordMerge(word, { ranks }).execute()).toStrictEqual(['baa', 'c', 'aa'])
	})

	it('returns the same symbols when executed again', () => {
		const merge = new WordMerge(['a', 'b', 'a', 'b'], { ranks: new Map([['a b', 0]]) })
		expect(merge.execute()).toStrictEqual(['ab', 'ab'])
		expect(merge.execute()).toStrictEqual(['ab', 'ab'])
	})

	it('equals the rescanning merge on seeded words and merge lists, with unique and with shared ranks', () => {
		const cases = MERGE_ALPHABETS.flatMap((alphabet) =>
			MERGE_SEEDS.flatMap((seed) => {
				const merges = buildSeededMerges(seed, alphabet, 24)
				const words = buildSeededWords(seed + 1000, alphabet, 25, 48)
				return [1, 3].flatMap((share) => {
					const ranks = buildMergeRanks(merges, share)
					return words.map((word) => [word, ranks] as const)
				})
			}),
		)
		expect(cases).toHaveLength(MERGE_ALPHABETS.length * MERGE_SEEDS.length * 2 * 25)
		const differences = cases.filter(([word, ranks]) => {
			const fast = new WordMerge(word, { ranks }).execute()
			return JSON.stringify(fast) !== JSON.stringify(mergeByRescan(word, ranks))
		})
		expect(differences).toStrictEqual([])
	})

	it('reads a corpus whose results depend on the merge order: reversed ranks change some of them', () => {
		const cases = MERGE_ALPHABETS.flatMap((alphabet) =>
			MERGE_SEEDS.flatMap((seed) => {
				const merges = buildSeededMerges(seed, alphabet, 24)
				const ranks = buildMergeRanks(merges, 1)
				const reversed = buildMergeRanks(merges.toReversed(), 1)
				const words = buildSeededWords(seed + 1000, alphabet, 25, 48)
				return words.map((word) => [word, ranks, reversed] as const)
			}),
		)
		const moved = cases.filter(([word, ranks, reversed]) => {
			const forward = JSON.stringify(mergeByRescan(word, ranks))
			return forward !== JSON.stringify(mergeByRescan(word, reversed))
		})
		expect(moved.length).toBeGreaterThan(0)
	})

	it('equals the rescanning merge on the fixture vocabulary over the sample and seeded byte-level text', () => {
		const ranks = buildMergeRanks(FIXTURE_MERGES, 1)
		const alphabet = encodeByteLevel('helo wr12 é😀')
		const words = [
			...TOKENIZER_SAMPLE.map((text) => encodeByteLevel(text)),
			...MERGE_SEEDS.flatMap((seed) => buildSeededWords(seed, alphabet, 25, 64)),
		]
		const differences = words.filter((word) => {
			const fast = new WordMerge(word, { ranks }).execute()
			return JSON.stringify(fast) !== JSON.stringify(mergeByRescan(word, ranks))
		})
		expect(differences).toStrictEqual([])
	})
})
