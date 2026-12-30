// Readiness check for the Ollama-free `service:models` project: verifies only the four active
// model artifact sets (`INSTRUCT_PIN`, `SMOLLM2_Q8_PIN`, `SMOLLM2_Q4KM_PIN`, and `QWEN35_PIN`
// alongside its projector and draft files). Requires no `STUDY_OLLAMA` binary.
import {
	INSTRUCT_PIN,
	QWEN35_DRAFT_PIN,
	QWEN35_PIN,
	QWEN35_PROJECTOR_PIN,
	requireModel,
	SMOLLM2_Q4KM_PIN,
	SMOLLM2_Q8_PIN,
} from './setupServer.js'

await Promise.all([
	requireModel(INSTRUCT_PIN),
	requireModel(SMOLLM2_Q8_PIN),
	requireModel(SMOLLM2_Q4KM_PIN),
	requireModel(QWEN35_PIN),
	requireModel(QWEN35_PROJECTOR_PIN),
	requireModel(QWEN35_DRAFT_PIN),
])
