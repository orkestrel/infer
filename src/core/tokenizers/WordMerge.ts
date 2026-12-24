import type { OptionFieldsFor } from '@orkestrel/contract'
import type { WordMergeInterface, WordMergeOptions } from '../types.js'
import { isMap, optionFaultToError, requiredOption, resolveOptionFields } from '@orkestrel/contract'
import { InferError } from '../errors.js'

/**
 * Merges one word's symbols by a BPE merge list's ranks: the adjacent pair ranked first, the leftmost
 * among equal ranks, until no adjacent pair has a rank.
 *
 * @remarks
 * It merges in the order a rescan of every adjacent pair after each merge gives, without the rescan.
 * Each symbol is keyed by the position of its first character, so a merge keeps the left symbol's
 * key, drops the right symbol's, and leaves every other pair as it stood. A queue ordered by rank,
 * then by position, holds each ranked pair as it forms, and an entry whose symbols have since merged
 * into others is skipped when it reaches the front. `CLIPTokenizer.encode` runs one per piece over
 * its merge list's ranks.
 *
 * @example
 * ```ts
 * const merge = new WordMerge(['a', 'b', 'c'], { ranks: new Map([['a b', 0], ['ab c', 1]]) })
 * merge.execute() // ['abc']
 * ```
 */
export class WordMerge implements WordMergeInterface {
	readonly #ranks: ReadonlyMap<string, number>
	readonly #symbols: Map<number, readonly [text: string, end: number, prior: number | undefined]>
	readonly #queue: Array<readonly [rank: number, start: number, middle: number, end: number]>

	/**
	 * Creates the merge of one word and queues every ranked pair of its symbols.
	 *
	 * @param symbols - The word's symbols, in order
	 * @param options - The ranks of the merge list, each merge as `"a b"`
	 */
	constructor(symbols: readonly string[], options: WordMergeOptions) {
		const { ranks } = resolveOptionFields(
			options,
			{
				ranks: requiredOption((value): value is ReadonlyMap<string, number> => isMap(value)),
			} satisfies OptionFieldsFor<WordMergeOptions>,
			{
				door: 'WordMerge',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'WordMerge')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		this.#ranks = ranks
		this.#symbols = new Map(
			symbols.map(
				(text, start): readonly [number, readonly [string, number, number | undefined]] => [
					start,
					[text, start + 1, start === 0 ? undefined : start - 1],
				],
			),
		)
		this.#queue = []
		for (const start of this.#symbols.keys()) this.#offer(start)
	}

	/**
	 * Merges the word until no adjacent pair has a rank.
	 *
	 * @returns The merged symbols, in order
	 *
	 * @example
	 * ```ts
	 * new WordMerge(['h', 'e', 'y'], { ranks: new Map([['e y', 0]]) }).execute() // ['h', 'ey']
	 * ```
	 */
	execute(): readonly string[] {
		while (this.#queue.length > 0) this.#merge()
		return Array.from(this.#symbols.values(), ([text]) => text)
	}

	// Takes the queue's first entry and merges its pair when both symbols still stand as queued.
	#merge(): void {
		const entry = this.#take()
		if (entry === undefined) return
		const [, start, middle, end] = entry
		const left = this.#symbols.get(start)
		const right = this.#symbols.get(middle)
		if (left === undefined || right === undefined || left[1] !== middle || right[1] !== end) return
		this.#symbols.set(start, [`${left[0]}${right[0]}`, end, left[2]])
		this.#symbols.delete(middle)
		const next = this.#symbols.get(end)
		if (next !== undefined) this.#symbols.set(end, [next[0], next[1], start])
		if (left[2] !== undefined) this.#offer(left[2])
		this.#offer(start)
	}

	// Queues the pair the symbol at a position forms with the symbol after it, when the ranks rank it.
	#offer(start: number): void {
		const left = this.#symbols.get(start)
		if (left === undefined) return
		const right = this.#symbols.get(left[1])
		if (right === undefined) return
		const rank = this.#ranks.get(`${left[0]} ${right[0]}`)
		if (rank === undefined) return
		this.#queue.push([rank, start, left[1], right[1]])
		this.#rise(this.#queue.length - 1)
	}

	// Removes and returns the queue's first entry, and restores the order of the rest.
	#take(): readonly [number, number, number, number] | undefined {
		const first = this.#queue[0]
		const last = this.#queue.pop()
		if (first === undefined || last === undefined || this.#queue.length === 0) return first
		this.#queue[0] = last
		this.#sink(0)
		return first
	}

	// Moves the entry at an index toward the front while it comes before its parent.
	#rise(index: number): void {
		const parent = Math.floor((index - 1) / 2)
		if (index === 0 || !this.#precedes(index, parent)) return
		this.#swap(index, parent)
		this.#rise(parent)
	}

	// Moves the entry at an index toward the back while a child comes before it.
	#sink(index: number): void {
		const left = 2 * index + 1
		const child = this.#precedes(left + 1, left) ? left + 1 : left
		if (!this.#precedes(child, index)) return
		this.#swap(index, child)
		this.#sink(child)
	}

	// Reports whether the entry at one index comes before the entry at another: the lower rank first,
	// then the leftmost pair. An index past the queue comes before nothing.
	#precedes(one: number, two: number): boolean {
		const first = this.#queue[one]
		const second = this.#queue[two]
		if (first === undefined || second === undefined) return false
		return first[0] < second[0] || (first[0] === second[0] && first[1] < second[1])
	}

	// Exchanges the entries at two indexes of the queue.
	#swap(one: number, two: number): void {
		const first = this.#queue[one]
		const second = this.#queue[two]
		if (first === undefined || second === undefined) return
		this.#queue[one] = second
		this.#queue[two] = first
	}
}
