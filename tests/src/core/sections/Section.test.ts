import {
	checkSectionBinding,
	checkSectionOptions,
	createSection,
	isSectionEntry,
	isSectionFormat,
	isSectionOptions,
	isSectionTarget,
	InferError,
	MemorySource,
	readSection,
	Section,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildSectionEntry,
	buildFixtureSectionGGUF,
	TINY_ARCHITECTURE,
	TINY_HYBRID_ARCHITECTURE,
} from '../../../setup.js'

const DIGEST = 'c'.repeat(64)
const BASE = 'd'.repeat(64)

describe('Section', () => {
	it('constructs an immutable section patch with O(1) entry lookup by target and optional layer', () => {
		const norm = buildSectionEntry(TINY_ARCHITECTURE, 'output_norm')
		const down = buildSectionEntry(TINY_ARCHITECTURE, 'ffn_down', 0)
		const patch = new Section({
			digest: DIGEST,
			family: 'llama',
			base: BASE,
			entries: [norm, down],
		})
		expect(patch.digest).toBe(DIGEST)
		expect(patch.family).toBe('llama')
		expect(patch.base).toBe(BASE)
		expect(patch.entries).toHaveLength(2)
		expect(Object.isFrozen(patch.entries)).toBe(true)
		expect(Object.isFrozen(patch.entries[0])).toBe(true)
		expect(patch.entry('output_norm')?.values).toBe(norm.values)
		expect(patch.entry('ffn_down', 0)?.values).toBe(down.values)
		expect(patch.entry('ffn_down', 1)).toBeUndefined()
		expect(patch.entry('output')).toBeUndefined()
	})

	it('validates section formats, targets, entries, and options through exported guards', () => {
		const entry = buildSectionEntry(TINY_ARCHITECTURE, 'output_norm')
		expect(isSectionFormat('F32')).toBe(true)
		expect(isSectionFormat('BF16')).toBe(true)
		expect(isSectionFormat('Q8_0')).toBe(true)
		expect(isSectionFormat('Q4_K')).toBe(false)
		expect(isSectionTarget('ffn_down')).toBe(true)
		expect(isSectionTarget('output')).toBe(true)
		expect(isSectionTarget('unknown')).toBe(false)
		expect(isSectionEntry(entry)).toBe(true)
		expect(isSectionEntry({ ...entry, layer: 0 })).toBe(false)
		expect(isSectionOptions({ digest: DIGEST, family: 'llama', entries: [entry] })).toBe(true)
		expect(isSectionOptions({ digest: DIGEST, family: 'llama', entries: [] })).toBe(false)
		expect(isSectionOptions({ digest: DIGEST, family: 'llama', entries: [entry, entry] })).toBe(
			false,
		)
	})

	it('reads F32, BF16, and Q8_0 section patch GGUF files through readSection and createSection', async () => {
		const norm = buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'output_norm')
		const down = buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'ffn_down', 0)
		for (const format of ['F32', 'BF16', 'Q8_0'] as const) {
			const bytes = buildFixtureSectionGGUF({
				family: 'qwen35',
				base: BASE,
				format,
				entries: [norm, down],
			})
			const options = await readSection(new MemorySource(bytes))
			expect(options.family).toBe('qwen35')
			expect(options.base).toBe(BASE)
			expect(options.entries).toHaveLength(2)
			const patch = await createSection(new MemorySource(bytes))
			expect(patch.entry('output_norm')?.columns).toBe(TINY_HYBRID_ARCHITECTURE.dimension)
			expect(patch.entry('ffn_down', 0)?.rows).toBe(TINY_HYBRID_ARCHITECTURE.dimension)
		}
	})

	it('refuses invalid section options with ARGUMENT and mismatched bindings with BINDING', () => {
		const entry = buildSectionEntry(TINY_ARCHITECTURE, 'ffn_down', 0)
		expect(() => checkSectionOptions({ digest: 'bad', family: 'llama', entries: [entry] })).toThrow(
			InferError,
		)
		expect(() => checkSectionOptions({ digest: DIGEST, family: 'llama', entries: [] })).toThrow(
			InferError,
		)
		const patch = new Section({
			digest: DIGEST,
			family: 'llama',
			base: BASE,
			entries: [entry],
		})
		expect(() => checkSectionBinding(patch, TINY_ARCHITECTURE, BASE)).not.toThrow()
		expect(() => checkSectionBinding(patch, TINY_ARCHITECTURE, 'e'.repeat(64))).toThrow(InferError)
		expect(() => checkSectionBinding(patch, TINY_HYBRID_ARCHITECTURE, BASE)).toThrow(InferError)
		const wrongMixer = new Section({
			digest: DIGEST,
			family: 'qwen35',
			entries: [buildSectionEntry(TINY_HYBRID_ARCHITECTURE, 'ssm_out', 3)],
		})
		expect(() => checkSectionBinding(wrongMixer, TINY_HYBRID_ARCHITECTURE)).toThrow(InferError)
	})
})
