// The service project's readiness: the pinned SmolLM2-135M files must be present, with the pinned
// weights digest, and so must the probe outputs and the E1 rows the forward and judge proofs compare
// against, before any proof runs. A missing or changed input fails the project loudly.
import { requireModel, requireProbes } from './setupServer.js'

await requireModel()
await requireProbes()
