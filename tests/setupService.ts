// The service project's readiness: the pinned SmolLM2-135M files must be present, with the pinned
// weights digest, before any proof runs. A missing or changed file fails the project loudly. The
// proofs that also read machine-local probe outputs and E1 rows run on demand from the
// `tmp/probes/learn-parity/` probe, outside every gate.
import { requireModel } from './setupServer.js'

await requireModel()
