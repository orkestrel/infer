// The service project's readiness: the pinned SmolLM2-135M, SmolLM2-135M-Instruct, and
// SmolLM2-360M-Instruct files, Ollama's three SmolLM2-135M-Instruct files, and Ollama's
// Qwen3.5-0.8B file must be present, each pinned file with its pinned digest, and `STUDY_OLLAMA`
// must name the Ollama binary the live preparation runs, before any proof runs. A missing or changed
// input fails the project loudly.
import {
	INSTRUCT_360M_PIN,
	INSTRUCT_PIN,
	MODEL_PIN,
	OLLAMA_MODELS,
	QWEN35_PIN,
	requireModel,
} from './setupServer.js'
import { readStudyOllamaExecutable } from './setupStudy.js'

readStudyOllamaExecutable()

await Promise.all([
	requireModel(MODEL_PIN),
	requireModel(INSTRUCT_PIN),
	requireModel(INSTRUCT_360M_PIN),
	requireModel(QWEN35_PIN),
	...OLLAMA_MODELS.map((model) => requireModel(model.pin)),
])
