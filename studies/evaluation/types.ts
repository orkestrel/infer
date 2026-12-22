import type { QuantizationRecipe, SchemaDocument } from '@orkestrel/infer'

/** Names a file an evaluation reads: its path, and the digest its bytes must have. */
export interface EvaluationFile {
	/** Holds the path, relative to the directory of the document that names it. */
	readonly path: string
	/** Holds the lowercase hexadecimal SHA-256 digest of the file's bytes. */
	readonly sha256: string
}

/** Names the base file an evaluation loads and the formats its header must show. */
export interface EvaluationModel extends EvaluationFile {
	/** Names the model in each output. */
	readonly name: string
	/** Holds the most rows the backbone's cache holds, at most the locked profile's `context`. */
	readonly context: number
	/** Names the shipped quantization recipe. */
	readonly format: QuantizationRecipe
	/** Names the format the header must store the output projection in, `Q6_K` for `Q4_K_M`. */
	readonly head: string
}

/** Names one adapter pack and the base file it was trained against. */
export interface EvaluationPack extends EvaluationFile {
	/** Names the pack; an arm binds it by this label. */
	readonly label: string
	/** Holds the SHA-256 digest of the base file, which must equal the model's. */
	readonly base: string
}

/** Describes one way every row is run: which pack is bound, and whether the row's schema masks. */
export interface EvaluationArm {
	/** Names the arm in each output. */
	readonly name: string
	/** Names the bound pack; absent for the base alone. */
	readonly pack?: string
	/** If `true`, the row's schema masks each draw; if `false`, the draws are raw. */
	readonly masked: boolean
}

/** Names the part a suite plays; a sealed suite has no role here. */
export type EvaluationRole = 'dev' | 'anchor' | 'smoke'

/** Names one JSONL file of rows. */
export interface EvaluationSuite extends EvaluationFile {
	/** Names the suite in each output. */
	readonly name: string
	/** Names the part the suite plays. */
	readonly role: EvaluationRole
}

/** Declares one scoring run: the model, the packs, the arms, and the suites. */
export interface EvaluationManifest {
	/** Holds `EVALUATION_SCHEMAS.manifest`. */
	readonly schema: string
	/** Names the base file. */
	readonly model: EvaluationModel
	/** Lists the packs the arms bind. */
	readonly packs: readonly EvaluationPack[]
	/** Lists the arms every row runs under. */
	readonly arms: readonly EvaluationArm[]
	/** Lists the suites, none sealed. */
	readonly suites: readonly EvaluationSuite[]
	/** Holds the most tokens a row generates when it names no limit of its own. */
	readonly limit: number
}

/** Holds one row of a suite: a rendered prompt or its token ids, never both. */
export interface EvaluationRow {
	/** Names the row, unique inside its suite. */
	readonly id: string
	/** Holds the prompt, already rendered through the chat template. */
	readonly prompt?: string
	/** Holds the prompt's token ids. */
	readonly tokens?: readonly number[]
	/** Holds the JSON Schema a masked arm enforces. */
	readonly schema?: SchemaDocument
	/** Holds the most tokens the row generates. */
	readonly limit?: number
}

/** Holds a row whose prompt is token ids, with the suite it came from. */
export interface EvaluationPrompt {
	/** Names the row's suite. */
	readonly suite: string
	/** Names the row. */
	readonly id: string
	/** Holds the prompt's token ids. */
	readonly tokens: readonly number[]
	/** Holds the JSON Schema a masked arm enforces. */
	readonly schema?: SchemaDocument
	/** Holds the most tokens the row generates. */
	readonly limit: number
}

/**
 * Names how a step's prompt reaches the cache: `shared` keeps the rows the step before it left, and
 * `cold` drops them first.
 */
export type EvaluationReuse = 'shared' | 'cold'

/** Holds one generation to run: a prompt under an arm. */
export interface EvaluationStep {
	/** Names the step across a whole run, as `renderStepKey` builds it. */
	readonly key: string
	/** Holds the prompt. */
	readonly prompt: EvaluationPrompt
	/** Holds the arm. */
	readonly arm: EvaluationArm
	/** Names how the prompt reaches the cache. */
	readonly reuse: EvaluationReuse
	/** Holds the leading rows the step before it leaves in the cache, 0 when the binding changes. */
	readonly shared: number
	/** If `true`, the step after it runs the same prompt under the same binding. */
	readonly repeated: boolean
}

/** Holds the logits a step read after its prompt: the highest ones, and a digest of them all. */
export interface EvaluationLogits {
	/** Holds the ids of the highest logits, highest first. */
	readonly ids: readonly number[]
	/** Holds the logit of each id. */
	readonly values: readonly number[]
	/** Holds the SHA-256 digest of every logit's bytes. */
	readonly sha256: string
}

/** Holds what the page measured over one step. */
export interface EvaluationReading {
	/** Holds the generated token ids. */
	readonly tokens: readonly number[]
	/** Holds the generated text. */
	readonly text: string
	/** Names why the generation ended. */
	readonly reason: string
	/** Holds the prompt rows the forward computed. */
	readonly computed: number
	/** Holds the milliseconds the adapter switch took, 0 when the binding stood. */
	readonly bind: number
	/** Holds the milliseconds the prompt took. */
	readonly prefill: number
	/** Holds the milliseconds the generated tokens took. */
	readonly decode: number
	/** Holds the logits after the prompt; absent on a base with delta blocks. */
	readonly logits?: EvaluationLogits
}

/** Holds one line of a run's output: a step's identity beside its reading. */
export interface EvaluationRecord extends EvaluationReading {
	/** Holds `EVALUATION_SCHEMAS.record`. */
	readonly schema: string
	/** Names the step. */
	readonly key: string
	/** Names the suite. */
	readonly suite: string
	/** Names the row. */
	readonly id: string
	/** Names the arm. */
	readonly arm: string
	/** Names how the prompt reached the cache. */
	readonly reuse: EvaluationReuse
	/** Holds the prompt's rows. */
	readonly rows: number
	/** Holds the context class the row falls in, 4096 or 8192. */
	readonly context: number
}

/** Opens a run's output and binds every later line to one manifest. */
export interface EvaluationOpening {
	/** Holds `EVALUATION_SCHEMAS.opening`. */
	readonly schema: string
	/** Holds the SHA-256 digest of the manifest file. */
	readonly manifest: string
	/** Holds the steps the whole run holds. */
	readonly steps: number
	/** Holds the SHA-256 digest of the base file. */
	readonly model: string
	/** Holds the locked runtime profile. */
	readonly profile: EvaluationProfile
}

/** Fixes the runtime every evaluation loads the model under. */
export interface EvaluationProfile {
	/** Holds the most cache rows. */
	readonly context: number
	/** Names the cache's format. */
	readonly cache: 'Q8_0'
	/** Holds the adapter pool's bytes. */
	readonly budget: number
	/** Holds the adapters the pool admits. */
	readonly adapters: number
	/** Holds the bindings the backbone keeps parked. */
	readonly bindings: number
	/** Names the pinned Chromium build's directory. */
	readonly browser: string
}

/** Holds the rates a run has measured, which decide whether another step fits its slice. */
export interface EvaluationRate {
	/** Holds the milliseconds one prompt row takes. */
	readonly prefill: number
	/** Holds the milliseconds one generated token takes. */
	readonly decode: number
	/** Holds the milliseconds one adapter switch takes. */
	readonly bind: number
}

/** Compares one step's shared and cold records. */
export interface EvaluationPair {
	/** Names the suite, the row, and the arm. */
	readonly key: string
	/** Holds the context class. */
	readonly context: number
	/** True if both generated the same token ids and ended for the same reason; false otherwise. */
	readonly equal: boolean
	/** Holds the index of the first token that differs; absent when none does. */
	readonly divergence?: number
	/** True if the prompt's highest logit names the same token; absent without logits. */
	readonly match?: boolean
	/** True if every logit has the same bits; absent without logits. */
	readonly identical?: boolean
	/** Holds the largest logit difference over the ids both sides kept; absent without logits. */
	readonly logit?: number
}

/** Sums one side of a comparison. */
export interface EvaluationTotal {
	/** Holds the prompt rows computed. */
	readonly computed: number
	/** Holds the milliseconds the adapter switches took. */
	readonly bind: number
	/** Holds the milliseconds the prompts took. */
	readonly prefill: number
	/** Holds the milliseconds the generated tokens took. */
	readonly decode: number
	/** Holds the sum of the three. */
	readonly total: number
}

/** Sums a comparison over one context class, or over all of them. */
export interface EvaluationSpeed {
	/** Names the context class, 4096 or 8192; absent over all of them. */
	readonly context?: number
	/** Holds the pairs summed. */
	readonly pairs: number
	/** Holds the shared side. */
	readonly shared: EvaluationTotal
	/** Holds the cold side. */
	readonly cold: EvaluationTotal
	/** Holds the cold prefill time over the shared one. */
	readonly prefill: number
	/** Holds the cold total time over the shared one. */
	readonly total: number
}

/** Holds a comparison's verdict. */
export interface EvaluationVerdict {
	/** Holds `EVALUATION_SCHEMAS.verdict`. */
	readonly schema: string
	/** Holds the digest of the manifest the records belong to. */
	readonly manifest: string
	/** True if every step has both sides; false otherwise. */
	readonly complete: boolean
	/** True if the run is complete and every pair is equal; false otherwise. */
	readonly equal: boolean
	/** Holds the pairs whose highest logit names the same token, over the pairs with logits. */
	readonly match?: number
	/** Holds the largest logit difference over every pair; absent without logits. */
	readonly logit?: number
	/** Lists the pairs whose tokens differ. */
	readonly mismatches: readonly EvaluationPair[]
	/** Holds the sums over all pairs, then over each context class. */
	readonly speeds: readonly EvaluationSpeed[]
}

/** Names the half of the parity corpus a window belongs to. */
export type ParityStratum = 'target' | 'general'

/** Holds one reference window: its tokens, and the positions whose logits the export kept. */
export interface ParityWindow {
	/** Names the window. */
	readonly id: string
	/** Names its half of the corpus. */
	readonly stratum: ParityStratum
	/** Holds its context class, 4096 or 8192. */
	readonly context: number
	/** Holds the token ids. */
	readonly tokens: readonly number[]
	/** Lists the exported positions, ascending. Position `p` holds the logits that predict token `p + 1`. */
	readonly positions: readonly number[]
	/** Marks, for each exported position, whether the token it predicts bears loss. */
	readonly bearing: readonly boolean[]
}

/** Names one shipped file the reference judges. */
export interface ParityCandidate {
	/** Names the recipe. */
	readonly format: QuantizationRecipe
	/** Names the format the header stores the output projection in. */
	readonly head: string
	/** Holds the shipped file's SHA-256 digest. */
	readonly sha256: string
}

/** Declares a reference export: the windows, and the binary file that holds their logits. */
export interface ParityReference {
	/** Holds `EVALUATION_SCHEMAS.reference`. */
	readonly schema: string
	/** States where the logits came from, such as `colab-pytorch` or `scaled-fixture`. */
	readonly origin: string
	/** Names the precision the reference ran in. */
	readonly precision: 'F32'
	/** Holds the SHA-256 digest of the reference weights. */
	readonly weights: string
	/** Holds the vocabulary size, the width of one row of logits. */
	readonly vocabulary: number
	/** Lists the shipped files these logits judge. */
	readonly candidates: readonly ParityCandidate[]
	/** Lists the windows, in the order the logits file holds them. */
	readonly windows: readonly ParityWindow[]
	/** Names the little-endian F32 file, one row of `vocabulary` logits per exported position. */
	readonly logits: EvaluationFile
}

/** Names one round of a window: the rows one `verify` checks. */
export interface ParityRound {
	/** Holds the tokens the round's sequence keeps. */
	readonly end: number
	/** Holds the rows the round checks, the last ones of its sequence. */
	readonly count: number
	/** Lists the checked rows an exported position names, by index inside the round. */
	readonly offsets: readonly number[]
}

/** Compares one position's two rows of logits. */
export interface ParityPoint {
	/** True if the token the position predicts bears loss; false otherwise. */
	readonly bearing: boolean
	/** Holds the forward divergence from the reference to the shipped distribution, in nats. */
	readonly divergence: number
	/** Holds the reference's negative log-likelihood of the next token, in nats. */
	readonly reference: number
	/** Holds the shipped file's negative log-likelihood of the next token, in nats. */
	readonly shipped: number
	/** True if both name the same highest token; false otherwise. */
	readonly match: boolean
	/** Holds the largest absolute logit difference. */
	readonly logit: number
}

/** Sums a set of points over the loss-bearing ones alone. */
export interface ParityMetrics {
	/** Holds the loss-bearing positions. */
	readonly positions: number
	/** Holds the mean forward divergence, in nats. */
	readonly divergence: number
	/** Holds the reference's mean negative log-likelihood, in nats. */
	readonly reference: number
	/** Holds the shipped file's mean negative log-likelihood, in nats. */
	readonly shipped: number
	/** Holds the absolute difference of the two means, in nats. */
	readonly loss: number
	/** Holds the share of positions whose highest token matches. */
	readonly match: number
	/** Holds the largest absolute logit difference. */
	readonly logit: number
}

/** Fixes how one recipe's loss ceiling grows with the reference loss. */
export interface ParityLoss {
	/** Holds the ceiling at a low reference loss. */
	readonly floor: number
	/** Holds the share of the reference loss the ceiling follows between its bounds. */
	readonly scale: number
	/** Holds the highest ceiling. */
	readonly cap: number
}

/** Fixes one recipe's starting ceilings. */
export interface ParityCeiling {
	/** Holds the highest mean forward divergence, in nats. */
	readonly divergence: number
	/** Holds the loss ceiling's shape. */
	readonly loss: ParityLoss
	/** Holds the lowest highest-token agreement. */
	readonly match: number
	/** Holds the highest absolute logit difference; absent until controls calibrate it. */
	readonly logit?: number
}

/** Names a metric that crossed its ceiling. */
export type ParityBreach = 'divergence' | 'loss' | 'match' | 'logit'

/** Judges one recipe at one context class. */
export interface ParityJudgment {
	/** Holds the context class, 4096 or 8192. */
	readonly context: number
	/** Holds the metrics. */
	readonly metrics: ParityMetrics
	/** Holds the ceilings the metrics were judged by, with the loss ceiling resolved. */
	readonly ceilings: {
		readonly divergence: number
		readonly loss: number
		readonly match: number
		readonly logit?: number
	}
	/** Lists the metrics that crossed their ceiling. */
	readonly breaches: readonly ParityBreach[]
	/** True if no metric crossed its ceiling; false otherwise. */
	readonly passed: boolean
}

/** Reports one shipped file against a reference. */
export interface ParityReport {
	/** Holds `EVALUATION_SCHEMAS.parity`. */
	readonly schema: string
	/** States where the reference logits came from. */
	readonly origin: string
	/** Holds the SHA-256 digest of the reference document. */
	readonly reference: string
	/** Names the shipped file. */
	readonly candidate: ParityCandidate
	/** Holds one judgment per context class, ascending. */
	readonly judgments: readonly ParityJudgment[]
	/** Holds the metrics of each window. */
	readonly windows: ReadonlyArray<{
		readonly id: string
		readonly stratum: ParityStratum
		readonly context: number
		readonly metrics: ParityMetrics
	}>
	/** True if both context classes were judged and passed; false otherwise. */
	readonly passed: boolean
	/** States what the verdict leaves out. */
	readonly notes: readonly string[]
}

/** Holds one window's compared positions, so a later slice skips the window. */
export interface ParityLine {
	/** Holds `EVALUATION_SCHEMAS.line`. */
	readonly schema: string
	/** Holds the SHA-256 digest of the reference document. */
	readonly reference: string
	/** Holds the SHA-256 digest of the shipped file. */
	readonly model: string
	/** Names the window. */
	readonly window: string
	/** Holds one point per exported position, in order. */
	readonly points: readonly ParityPoint[]
}

/** Holds a suite row beside the suite it came from. */
export interface EvaluationEntry {
	/** Names the suite. */
	readonly suite: string
	/** Holds the row. */
	readonly row: EvaluationRow
}

/** Holds an NDJSON text's values, and the bytes its complete lines fill. */
export interface EvaluationLines {
	/** Holds each complete line's value, in order. */
	readonly values: readonly unknown[]
	/** Holds the bytes up to the end of the last complete line. */
	readonly length: number
}

/** Names one file a session serves, by the path the page asks for. */
export interface SessionFile extends EvaluationFile {
	/** Holds the served name. */
	readonly name: string
}

/** Configures a page's load. */
export interface PageInput {
	/** Holds the base file's address. */
	readonly url: string
	/** Holds the digest the loaded base must have. */
	readonly sha256: string
	/** Holds the most cache rows. */
	readonly context: number
	/** Holds the prefix snapshots the backbone keeps, which only a base with delta blocks needs. */
	readonly prefixes: number
	/** Lists the packs, by address. */
	readonly packs: ReadonlyArray<{
		readonly label: string
		readonly url: string
		readonly sha256: string
	}>
}
