// The service project's readiness: the pinned SmolLM2-135M, SmolLM2-135M-Instruct, and
// SmolLM2-360M-Instruct files must be present, each pinned file with its pinned digest, before any
// proof runs. A missing or changed file fails the project loudly. The proofs that also read
// machine-local probe outputs and E1 rows run on demand from the `tmp/probes/learn-parity/` probe,
// outside every gate.
import { INSTRUCT_360M_PIN, INSTRUCT_PIN, MODEL_PIN, requireModel } from './setupServer.js'

await Promise.all([
	requireModel(MODEL_PIN),
	requireModel(INSTRUCT_PIN),
	requireModel(INSTRUCT_360M_PIN),
])
