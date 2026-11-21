/** Holds the least margin, in nats, between Ollama's top-1 and top-2 log-probabilities that makes a position decisive. */
export const STUDY_AGREEMENT_MARGIN = 1

/** Holds the least share of a stratum's decisive positions where learn must agree with Ollama. */
export const STUDY_AGREEMENT_BAR = 0.995

/** Holds the least count of decisive positions a stratum must read before its bar is read. */
export const STUDY_AGREEMENT_FLOOR = 384

/** Holds how many alternatives Ollama reports at each position; mirrors `top_logprobs`. */
export const STUDY_AGREEMENT_ALTERNATIVES = 5

/** Names the agreement arms: learn on the base as the file holds it, and learn on the base with the planted fault. */
export const STUDY_AGREEMENT_ARMS: readonly string[] = Object.freeze(['learn', 'flipped'])

/** Names an agreement scenario's ordered goals: Ollama's continuation, then learn's forced read. */
export const STUDY_AGREEMENT_GOALS: readonly string[] = Object.freeze(['ollama', 'learn'])

/** Names the consumer arm: learn's provider driven by an agent with its default options. */
export const STUDY_CONSUMER_ARM = 'agent'

/** Names the driver bundle a generation declaration selects. */
export const STUDY_GENERATION_DRIVER = 'generation'

/**
 * Holds the Ollama options every generation request sends besides its `num_predict` and `num_ctx`: greedy
 * decoding with no penalty and a pinned seed.
 * @remarks Each key mirrors the Ollama `options` member of the same name.
 */
export const STUDY_GENERATION_OPTIONS: Readonly<Record<string, number>> = Object.freeze({
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 0,
	seed: 0,
})
