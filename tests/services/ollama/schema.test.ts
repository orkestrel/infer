import { describe, expect, it } from 'vitest'
import { readSchemaProof } from '../../setupOllama.js'

describe('InferProvider schema constraints', () => {
	it.for<readonly [name: string, target: 'smollm2' | 'qwen35']>([
		['SmolLM2-135M', 'smollm2'],
		['Qwen3.5-0.8B (248K vocab)', 'qwen35'],
	])(
		'enforces InferProvider options.schema on live %s across nested objects, enums, numbers, escapes, UTF-8, and unmasked invalid-JSON control',
		{ timeout: 300_000 },
		async ([, target]) => {
			const proof = await readSchemaProof(target)
			console.info(
				`schema InferProvider (${proof.model}, vocab ${proof.vocabulary}, utf8Tokens ${proof.utf8TokenCount}): compile ${proof.compileMs.toFixed(1)} ms, structuredValid ${String(proof.maskedStructuredValid)}, escapeUtf8Valid ${String(proof.maskedEscapeUtf8Valid)}, controlMaskedValid ${String(proof.maskedControlValid)}, unmaskedJson ${String(proof.unmaskedControlParsesAsJson)}`,
			)
			expect(proof.utf8TokenCount).toBeGreaterThan(0)
			expect(proof.compileMs).toBeLessThan(15_000)
			expect(proof.maskedStructuredValid).toBe(true)
			expect(proof.maskedEscapeUtf8Valid).toBe(true)
			expect(proof.maskedControlValid).toBe(true)
			expect(proof.unmaskedControlParsesAsJson).toBe(false)
		},
	)
})
