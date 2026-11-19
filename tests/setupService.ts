// The service project's readiness: the pinned SmolLM2-135M files must be present, with the pinned
// weights digest, before any proof runs. A missing or changed model fails the project loudly.
import { requireModel } from './setupServer.js'

await requireModel()
