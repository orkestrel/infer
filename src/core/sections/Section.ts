import type {
	ArchitectureFamily,
	Digest,
	SectionEntry,
	SectionInterface,
	SectionOptions,
	SectionTarget,
} from '../types.js'
import { checkSectionOptions } from '../helpers.js'

/**
 * Holds an immutable full-rank weight patch whose entries override named decoder tensors without
 * mutating base weights.
 *
 * @remarks
 * Construction validates `options` through `checkSectionOptions`, freezes each entry descriptor
 * while retaining its `values` typed array, and builds an internal lookup map so `entry(target,
 * layer)` resolves in O(1) time. `createSection` reads one from a GGUF section patch file.
 *
 * @example
 * ```ts
 * const patch = new Section({ digest, family: 'llama', entries })
 * const found = patch.entry('output_norm')
 * found?.columns // 64
 * ```
 */
export class Section implements SectionInterface {
	readonly #digest: Digest
	readonly #family: ArchitectureFamily
	readonly #base: Digest | undefined
	readonly #entries: readonly SectionEntry[]
	readonly #index: ReadonlyMap<string, SectionEntry>

	/**
	 * Creates an immutable full-rank section patch from validated options.
	 *
	 * @param options - The digest, target family, optional base digest, and full-rank entries
	 */
	constructor(options: SectionOptions) {
		checkSectionOptions(options)
		const entries = Object.freeze(options.entries.map((entry) => Object.freeze({ ...entry })))
		const index = new Map<string, SectionEntry>()
		for (const entry of entries) {
			index.set(`${entry.layer ?? 'top'}:${entry.target}`, entry)
		}
		this.#digest = options.digest
		this.#family = options.family
		this.#base = options.base
		this.#entries = entries
		this.#index = index
	}

	get digest(): Digest {
		return this.#digest
	}

	get family(): ArchitectureFamily {
		return this.#family
	}

	get base(): Digest | undefined {
		return this.#base
	}

	get entries(): readonly SectionEntry[] {
		return this.#entries
	}

	/**
	 * Looks up the replacement entry for a target stem and optional block layer index in O(1) time.
	 *
	 * @param target - The weight target stem to look up
	 * @param layer - The 0-based block layer index for block targets; omitted for top-level tensors
	 * @returns The matching section entry, or undefined if the patch does not override it
	 *
	 * @example
	 * ```ts
	 * patch.entry('ffn_down', 0)?.rows // 576
	 * ```
	 */
	entry(target: SectionTarget, layer?: number): SectionEntry | undefined {
		return this.#index.get(`${layer ?? 'top'}:${target}`)
	}
}
