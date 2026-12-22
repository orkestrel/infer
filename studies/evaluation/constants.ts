import type { QuantizationRecipe } from '@orkestrel/infer'
import type { EvaluationProfile, EvaluationRate, ParityCeiling } from './types.ts'

/** Names the documents the evaluation reads and writes. */
export const EVALUATION_SCHEMAS = Object.freeze({
	manifest: 'orkestrel.evaluation-manifest/v1',
	opening: 'orkestrel.evaluation-opening/v1',
	record: 'orkestrel.evaluation-record/v1',
	verdict: 'orkestrel.evaluation-verdict/v1',
	reference: 'orkestrel.reference-logits/v1',
	line: 'orkestrel.parity-line/v1',
	parity: 'orkestrel.parity-report/v1',
})

/** Holds the locked Browser-1B 8K runtime: a 96 MiB adapter pool, one binding, and a Q8_0 cache. */
export const EVALUATION_PROFILE: EvaluationProfile = Object.freeze({
	context: 8192,
	cache: 'Q8_0',
	budget: 96 * 2 ** 20,
	adapters: 8,
	bindings: 1,
	browser: 'chromium-1260',
})

/** Lists the context classes a row or a window falls in, ascending. */
export const EVALUATION_CONTEXTS: readonly number[] = Object.freeze([4096, 8192])

/** Holds the number of highest logits a record keeps. */
export const EVALUATION_LOGITS = 64

/**
 * Matches a path segment that names sealed material: a vault, a sealed suite, a look counter, a key,
 * or an exclusion store.
 */
export const EVALUATION_SEALED =
	/^(?:seals?(?:[-_.].*)?|sealed.*|.*[-_.]sealed(?:[-_.].*)?|looks\.json)$/iu

/**
 * Holds the rates a run starts from, before it measures its own: each past the 9.3 ms prompt row,
 * 40 ms token, and 1,010 ms switch the 1.06B synthetic base read at 8K on a GTX 1660 SUPER.
 */
export const EVALUATION_RATE: EvaluationRate = Object.freeze({
	prefill: 11,
	decode: 60,
	bind: 2000,
})

/** Holds the flags Chromium launches with. */
export const EVALUATION_ARGUMENTS: readonly string[] = Object.freeze([
	'--force_high_performance_gpu',
])

/** Holds the headers that isolate the page, so it can read shared memory. */
export const EVALUATION_ISOLATION: Readonly<Record<string, string>> = Object.freeze({
	'Cross-Origin-Opener-Policy': 'same-origin',
	'Cross-Origin-Embedder-Policy': 'require-corp',
})

/** Holds the headers every served model byte carries to the isolated page. */
export const EVALUATION_HEADERS: Readonly<Record<string, string>> = Object.freeze({
	'access-control-allow-origin': '*',
	'access-control-allow-headers': 'range',
	'access-control-expose-headers': 'content-range, content-length, accept-ranges',
	'cross-origin-resource-policy': 'cross-origin',
})

/**
 * Holds each recipe's starting ceilings, never shared between recipes. Controls confirm them, and
 * `Q4_K_M` has no logit ceiling until controls set one.
 */
export const PARITY_CEILINGS: Readonly<Record<QuantizationRecipe, ParityCeiling>> = Object.freeze({
	Q8_0: Object.freeze({
		divergence: 0.008,
		loss: Object.freeze({ floor: 0.005, scale: 0.005, cap: 0.025 }),
		match: 0.985,
		logit: 0.45,
	}),
	Q4_K_M: Object.freeze({
		divergence: 0.035,
		loss: Object.freeze({ floor: 0.025, scale: 0.02, cap: 0.06 }),
		match: 0.95,
	}),
})

/** Holds the output-projection format each recipe stores a tied head in. */
export const PARITY_HEADS: Readonly<Record<QuantizationRecipe, string>> = Object.freeze({
	Q8_0: 'Q8_0',
	Q4_K_M: 'Q6_K',
})

/** States what a parity verdict leaves out. */
export const PARITY_NOTES: readonly string[] = Object.freeze([
	'This report covers WebGPU at 4K and 8K alone. The F32 wasm32 check over windows of at most 128 tokens runs in kiln, and neither replaces the other.',
	'SFT_FORGETTING_BREACH is a separate flag. It plays no part in this verdict.',
	'The ceilings are starting ceilings until known-good and damaged controls confirm them.',
])

/** Holds the scaled fixture's shape: a tied Llama whose extents every quantized block divides. */
export const FIXTURE_SHAPE = Object.freeze({
	dimension: 256,
	layers: 2,
	queries: 4,
	groups: 2,
	width: 512,
	vocabulary: 768,
	context: 8192,
	controls: 3,
})

/** Lists the projections of each block, by the GGUF names a pack targets. */
export const FIXTURE_TARGETS: readonly string[] = Object.freeze([
	'attn_q',
	'attn_k',
	'attn_v',
	'attn_output',
	'ffn_gate',
	'ffn_up',
	'ffn_down',
])

/** Holds the standard deviation of the fixture's weights. */
export const FIXTURE_DEVIATION = 0.1

/** Holds the schema the benchmark's masked arms enforce. */
export const FIXTURE_SCHEMA = Object.freeze({
	type: 'object',
	properties: Object.freeze({
		answer: Object.freeze({ type: 'string' }),
		row: Object.freeze({ type: 'integer' }),
	}),
	required: Object.freeze(['answer', 'row']),
	additionalProperties: false,
})
