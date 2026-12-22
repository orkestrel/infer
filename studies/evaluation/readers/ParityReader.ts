import type { BackboneInterface } from '@orkestrel/infer'
import type { ParityWindow } from '../types.ts'
import { ROUND_ROWS } from '@orkestrel/infer'
import { planRounds } from '../helpers.ts'

/**
 * Reads a backbone's logits at a window's exported positions, a round of rows at a time.
 *
 * @remarks
 * Each round is one `verify` over the window's tokens up to the round's last checked row, and each
 * round extends the sequence of the one before it, so the cache keeps every earlier row and the
 * window's prompt runs once. Position `p` gives the logits that predict token `p + 1`.
 *
 * @example
 * ```ts
 * const rows = await new ParityReader(backbone).read(window)
 * rows.length === window.positions.length // true
 * ```
 */
export class ParityReader {
	readonly #backbone: BackboneInterface

	/**
	 * Creates a reader over a backbone that runs rounds.
	 *
	 * @param backbone - The backbone, whose `verify` checks each round
	 */
	constructor(backbone: BackboneInterface) {
		this.#backbone = backbone
	}

	/** Returns the logits at each of a window's positions, in order. */
	async read(window: Pick<ParityWindow, 'tokens' | 'positions'>): Promise<readonly Float32Array[]> {
		const verify = this.#backbone.verify
		if (verify === undefined) throw new Error('The backbone runs no verification rounds.')
		const rows: Float32Array[] = []
		for (const round of planRounds(window.positions, ROUND_ROWS)) {
			const result = await verify.call(
				this.#backbone,
				window.tokens.slice(0, round.end),
				round.count,
			)
			for (const offset of round.offsets) {
				const logits = result.logits[offset]
				if (logits === undefined) throw new Error(`The round ending at ${round.end} lost a row.`)
				rows.push(Float32Array.from(logits))
			}
		}
		return rows
	}
}
