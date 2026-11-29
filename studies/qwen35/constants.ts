/** Names the driver bundle the Qwen3.5 declarations run. */
export const STUDY_QWEN35_DRIVER = 'qwen35'

/** Names the one arm each declaration runs. */
export const STUDY_QWEN35_ARM = 'ollama'

/** Names the one goal each scenario declares. */
export const STUDY_QWEN35_GOAL = 'ollama'

/** Names the criterion rule that judges whether a trial retained Ollama's reply. */
export const STUDY_QWEN35_RETAINED = 'recorded'

/** Holds how long, in milliseconds, a drafted request's acceptance line may take to reach the daemon log after its reply. */
export const STUDY_QWEN35_WAIT = 30_000

/** Matches the line `llama-server` logs for a drafted request, naming its accepted and generated draft tokens. */
export const STUDY_QWEN35_ACCEPTANCE =
	/draft acceptance\s*=\s*[\d.]+\s*\(\s*(\d+)\s+accepted\s*\/\s*(\d+)\s+generated\s*\)/
