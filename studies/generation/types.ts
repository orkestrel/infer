import type { JSONValue, RandomFunction } from '@orkestrel/contract'
import type {
	BackboneInterface,
	ChatTemplateInterface,
	computeTopK,
	createBackbone,
	createChatTemplate,
	createInferProvider,
	createSerialExecutor,
	GenerationReason,
	MemorySource,
	readGGUFHeader,
	TokenizerInterface,
} from '@orkestrel/infer'
import type { extractMetrics } from '@orkestrel/ollama'
import type { OllamaModel } from '@orkestrel/ollama/server'
import type { StudyProfile } from '@orkestrel/study'
import type {
	StudyDriverOptions,
	StudyExchangeSinkInterface,
	StudyGradeVerdict,
	StudyOllamaMetadata,
	StudyOllamaReplayInterface,
} from '@orkestrel/study/server'

/** Holds an agreement goal's public input: the raw text Ollama continues and learn then reads.
 * @example const input: StudyAgreementInput = { prompt: 'The capital of France is' }
 */
export interface StudyAgreementInput {
	readonly prompt: string
}

/** Holds one token Ollama reports at a generated position: its UTF-8 bytes and log-probability.
 * @example const choice: StudyAgreementChoice = { bytes: [32, 80, 97, 114, 105, 115], logprob: -0.758 }
 */
export interface StudyAgreementChoice {
	readonly bytes: readonly number[]
	readonly logprob: number
}

/** Holds one position Ollama generated: the chosen token and its top alternatives, best first.
 * @example const entry: StudyAgreementEntry = { bytes: [33], logprob: -0.1, top: [{ bytes: [33], logprob: -0.1 }] }
 */
export interface StudyAgreementEntry extends StudyAgreementChoice {
	readonly top: readonly StudyAgreementChoice[]
}

/**
 * Holds Ollama's raw greedy continuation of one prompt.
 * @remarks
 * `prompt` mirrors `prompt_eval_count`, `completion` mirrors `eval_count`, and `reason` mirrors
 * `done_reason`, and an unreported `completion` is absent. `entries` holds the `logprobs` list, one
 * entry per emitted token; an end token Ollama counts in `completion` has no entry.
 * @example const continuation: StudyAgreementContinuation = { prompt: 5, completion: 1, reason: 'length', entries: [] }
 */
export interface StudyAgreementContinuation {
	readonly prompt: number
	readonly completion?: number
	readonly reason: string
	readonly entries: readonly StudyAgreementEntry[]
}

/**
 * Holds learn's forced read of one Ollama continuation.
 * @remarks
 * `prompt` counts learn's tokens of the prompt. `tokens` holds Ollama's emitted tokens before its
 * first merged entry as learn's ids, mapped by their bytes. `picks` holds learn's greedy pick at each position from the prompt
 * alone through the prompt and every emitted token, one more than `tokens`.
 * @example const reading: StudyAgreementReading = { prompt: 5, tokens: [7], picks: [7, 9] }
 */
export interface StudyAgreementReading {
	readonly prompt: number
	readonly tokens: readonly number[]
	readonly picks: readonly number[]
}

/**
 * Holds the planted weight fault the `flipped` arm loads: one bit of one element of one tensor.
 * @remarks
 * `tensor` names an F32 tensor of the base file, `element` indexes its values, and `bit` counts from
 * the least significant bit of that value's IEEE 754 word.
 * @example const flip: StudyAgreementFlip = { tensor: 'output_norm.weight', element: 0, bit: 26 }
 */
export interface StudyAgreementFlip {
	readonly tensor: string
	readonly element: number
	readonly bit: number
}

/** Holds a flipped element's value before and after the planted fault.
 * @example const fault: StudyAgreementFault = { tensor: 'output_norm.weight', element: 0, bit: 26, before: 2.5, after: 640 }
 */
export interface StudyAgreementFault extends StudyAgreementFlip {
	readonly before: number
	readonly after: number
}

/**
 * Holds one stratum's grader-owned membership and the position shift a criterion reads at.
 * @remarks
 * `main` lists the stratum's scenarios and `reserve` its sealed reserve, each in draw order. The
 * reserve joins the reading in order only while the main scenarios hold fewer decisive positions
 * than `STUDY_AGREEMENT_FLOOR`. `shift` compares learn's pick that many positions later with each
 * Ollama token: 0 reads the agreement, and 1 is the planted shifted-position control.
 * @example const assertion: StudyAgreementAssertion = { stratum: 'prose', main: ['agreement-001'], reserve: [], shift: 0 }
 */
export interface StudyAgreementAssertion {
	readonly stratum: string
	readonly main: readonly string[]
	readonly reserve: readonly string[]
	readonly shift: number
}

/**
 * Holds one prompt's grader-owned stratum, for the criteria that judge that prompt alone.
 * @remarks
 * On the `ollama` goal the criterion reads whether Ollama's continuation was retained; on the
 * `learn` goal, whether every decisive position of that prompt agrees.
 * @example const assertion: StudyAgreementPromptAssertion = { stratum: 'prose' }
 */
export interface StudyAgreementPromptAssertion {
	readonly stratum: string
}

/**
 * Holds one stratum's agreement reading over the scenarios it reads.
 * @remarks
 * `positions` counts every compared position and `agreed` those where learn's pick equals Ollama's
 * token. `decisive` counts the positions whose Ollama margin reaches `STUDY_AGREEMENT_MARGIN`, and
 * `settled` those of them that agree. `scenarios` lists the scenarios the reserve rule selects,
 * `missing` those the result holds no rows for, and `harness` those whose read retained a harness
 * fault, which stay apart from every count.
 * @example const reading: StudyAgreementStratum = { stratum: 'prose', scenarios: [], missing: [], harness: [], positions: 0, agreed: 0, decisive: 0, settled: 0 }
 */
export interface StudyAgreementStratum {
	readonly stratum: string
	readonly scenarios: readonly string[]
	readonly missing: readonly string[]
	readonly harness: readonly string[]
	readonly positions: number
	readonly agreed: number
	readonly decisive: number
	readonly settled: number
}

/**
 * Holds one arm's retained rows, keyed by scenario: Ollama's continuations, learn's forced reads, and the scenarios whose read retained a harness fault.
 * @example const rows: StudyAgreementRows = { continuations: new Map(), readings: new Map(), harness: new Set() }
 */
export interface StudyAgreementRows {
	readonly continuations: ReadonlyMap<string, StudyAgreementContinuation>
	readonly readings: ReadonlyMap<string, StudyAgreementReading>
	readonly harness: ReadonlySet<string>
}

/**
 * Holds one stratum criterion a recording is judged by: its id, its goal, and the stratum's membership.
 * @remarks
 * On the `ollama` goal the criterion reads the stratum's decisive floor; on the `learn` goal, its bar
 * at the assertion's shift.
 * @example const criterion: StudyAgreementCriterion = { id: 'prose-bar', goal: 'learn', assertion }
 */
export interface StudyAgreementCriterion {
	readonly id: string
	readonly goal: string
	readonly assertion: StudyAgreementAssertion
}

/**
 * Holds what a forced read needs from sealed recordings: Ollama's continuation and the prompt of each scenario, and the stratum criteria with each supplement drawn into its stratum's reserve.
 * @example const recording: StudyAgreementRecording = { continuations: new Map(), prompts: new Map(), criteria: [] }
 */
export interface StudyAgreementRecording {
	readonly continuations: ReadonlyMap<string, StudyAgreementContinuation>
	readonly prompts: ReadonlyMap<string, string>
	readonly criteria: readonly StudyAgreementCriterion[]
}

/**
 * Holds one sealed recording a replay was distilled from: its result id, its seal digest, and the date its manifest was created.
 * @example const source: StudyAgreementSource = { result: 'a'.repeat(64), seal: 'b'.repeat(64), date: '2026-11-20T12:00:00.000Z' }
 */
export interface StudyAgreementSource {
	readonly result: string
	readonly seal: string
	readonly date: string
}

/**
 * Holds a replay of sealed recordings: what the forced read reads from them, and each recording it came from.
 * @example const replay: StudyAgreementReplay = { sources: [], recording }
 */
export interface StudyAgreementReplay {
	readonly sources: readonly StudyAgreementSource[]
	readonly recording: StudyAgreementRecording
}

/**
 * Holds one sealed supplement: the stratum its rubric assigns, and its scenarios in draw order.
 * @example const supplement: StudyAgreementSupplement = { stratum: 'unicode', scenarios: ['agreement-169'] }
 */
export interface StudyAgreementSupplement {
	readonly stratum: string
	readonly scenarios: readonly string[]
}

/**
 * Holds a verdict on one stratum criterion and the sentence that explains it.
 * @example const judgment: StudyAgreementJudgment = { verdict: 'achieved', reason: 'prose: 392 of 392 decisive positions agree' }
 */
export interface StudyAgreementJudgment {
	readonly verdict: StudyGradeVerdict['verdict']
	readonly reason: string
}

/**
 * Holds one fleet guide a set draws its passages from: its file name and its text.
 * @example const guide: StudyGuide = { name: 'contract.md', text: '# Contract\n' }
 */
export interface StudyGuide {
	readonly name: string
	readonly text: string
}

/**
 * Holds one block of a guide: a fenced code block's inner lines, or the lines of a run of text between blank lines.
 * @example const block: StudyGuideBlock = { fence: true, lines: ['const a = 1'] }
 */
export interface StudyGuideBlock {
	/** If `true`, the block is a fence's inner lines; if `false`, a run of text. */
	readonly fence: boolean
	readonly lines: readonly string[]
}

/**
 * Holds the blocks a guide's lines have closed so far, the block still open, and whether a fence is open.
 * @example const state: StudyGuideScan = { blocks: [], current: undefined, fenced: false }
 */
export interface StudyGuideScan {
	readonly blocks: readonly StudyGuideBlock[]
	readonly current: StudyGuideBlock | undefined
	readonly fenced: boolean
}

/**
 * Holds how many prompts each stratum of a set draws: its main scenarios and its sealed reserve.
 * @example const size: StudyAgreementSize = { main: 16, reserve: 8 }
 */
export interface StudyAgreementSize {
	readonly main: number
	readonly reserve: number
}

/**
 * Holds the authored lists a set's non-ASCII and rendered-chat strata draw from.
 * @example const authored: StudyAgreementAuthored = { unicode: ['Le café ouvre à'], questions: ['What is a comet?'] }
 */
export interface StudyAgreementAuthored {
	readonly unicode: readonly string[]
	readonly questions: readonly string[]
}

/**
 * Names a set's scenarios and where its rubric lives: scenario ids run `<prefix>-001` on, and the rubric is `studies/<directory>/rubric.json`.
 * @example const naming: StudyAgreementNaming = { prefix: 'sealed', directory: 'sealed' }
 */
export interface StudyAgreementNaming {
	readonly prefix: string
	readonly directory: string
}

/**
 * Configures a set's draw: the seeded generator every draw reads in a fixed order, the guides, the tokenizer that counts tokens, the chat template, and each stratum's size.
 * @remarks
 * `random` is read in the order `collectStudyAgreementPools` and then `buildStudyAgreementSet`
 * read it, so one seed fixes the whole set. Every other member is optional, and a draw that omits
 * them is item 2's: `sizes` overrides `size` for the strata it names; `authored` replaces the
 * non-ASCII and chat lists; `exclude` lists prompts no pool may hold; `naming` replaces the
 * `agreement` prefix and directory; `consumer` set to `false` leaves out the consumer
 * conversations and their rubric; `subset` adds, per stratum, a clean and a shifted criterion over
 * that many of its first main scenarios, the control subset.
 * @example const options: StudyAgreementDraw = { random: seededRandom(20_261_120), guides, tokenizer, template, size }
 */
export interface StudyAgreementDraw {
	readonly random: RandomFunction
	readonly guides: readonly StudyGuide[]
	readonly tokenizer: Pick<TokenizerInterface, 'encode'>
	readonly template: Pick<ChatTemplateInterface, 'render'>
	readonly size: StudyAgreementSize
	readonly sizes?: Readonly<Partial<Record<StudyAgreementStratumName, StudyAgreementSize>>>
	readonly authored?: StudyAgreementAuthored
	readonly exclude?: readonly string[]
	readonly naming?: StudyAgreementNaming
	readonly consumer?: boolean
	readonly subset?: number
}

/** Names the agreement set's strata. */
export type StudyAgreementStratumName =
	| 'prose'
	| 'code'
	| 'digits'
	| 'unicode'
	| 'chat'
	| 'whitespace'
	| 'long'

/**
 * Holds each stratum's candidate prompts in draw order; a stratum reads the first `main` plus `reserve` of its pool.
 * @example const pools: StudyAgreementPools = { prose: [], code: [], digits: [], unicode: [], chat: [], whitespace: [], long: [] }
 */
export type StudyAgreementPools = Readonly<Record<StudyAgreementStratumName, readonly string[]>>

/**
 * Holds one authored consumer conversation: its stratum, its configuration, and its user turns.
 * @example const conversation: StudyConsumerConversation = { stratum: 'plain', turns: ['Hello'] }
 */
export interface StudyConsumerConversation {
	readonly stratum: string
	readonly system?: string
	readonly stop?: readonly string[]
	readonly turns: readonly string[]
}

/**
 * Holds one file a set writes: its path from the workspace root, slash-separated, and its JSON value.
 * @example const file: StudySetFile = { path: 'studies/agreement/rubric.json', value: { version: '1', criteria: [] } }
 */
export interface StudySetFile {
	readonly path: string
	readonly value: JSONValue
}

/**
 * Configures one sealed supplement to a stratum: its declaration's name and question, its stratum, the number of its first scenario, and its prompts in draw order.
 * @example const options: StudyAgreementSupplementOptions = { name: 'supplement', question: 'What does Ollama emit?', stratum: 'unicode', first: 169, prompts: ['Le café'] }
 */
export interface StudyAgreementSupplementOptions {
	readonly name: string
	readonly question: string
	readonly stratum: string
	readonly first: number
	readonly prompts: readonly string[]
}

/**
 * Configures a declaration that runs the `learn` arm alone over a set's scenarios: its name, its question, and its scenario ids in order.
 * @example const options: StudyAgreementDeclarationOptions = { name: 'sealed', question: 'What does Ollama emit?', scenarios: ['sealed-001'] }
 */
export interface StudyAgreementDeclarationOptions {
	readonly name: string
	readonly question: string
	readonly scenarios: readonly string[]
}

/**
 * Names one GGUF file a dedicated store creates a model from: a learn import, or a library file Ollama's registry serves.
 * @example const source: StudyGenerationSource = { name: 'learn-smollm2:135m-instruct', file: 'tmp/studies/imports/smollm2-135m-instruct.gguf' }
 */
export interface StudyGenerationSource {
	readonly name: string
	readonly file: string
}

/**
 * Names what a dedicated store creates a model from: its GGUF file, and optionally its projector, its draft, and the renderer and parser Ollama runs it with.
 * @remarks
 * `projector` and `draft` are GGUF files; the create request names the projector in Ollama's `files` member beside `file`, and the draft in its `draft_files` member. `renderer` and `parser` mirror the Ollama create request's members of those names. A member left out is left out of the request.
 * @example const assembly: StudyGenerationAssembly = { name: 'learn-qwen3.5:0.8b', file: 'tmp/ref/qwen35/model.gguf', projector: 'tmp/ref/qwen35/projector.gguf', draft: 'tmp/ref/qwen35/draft.gguf', renderer: 'qwen3.5', parser: 'qwen3.5' }
 */
export interface StudyGenerationAssembly extends StudyGenerationSource {
	readonly projector?: string
	readonly draft?: string
	readonly renderer?: string
	readonly parser?: string
}

/**
 * Holds one model a dedicated store holds: its name, its inventory digest, and the SHA-256 of the GGUF file it loads, which names that file's blob.
 * @example const model: StudyGenerationModel = { name: 'learn-smollm2:135m-instruct', digest: 'a'.repeat(64), blob: 'b'.repeat(64) }
 */
export interface StudyGenerationModel extends OllamaModel {
	readonly blob: string
}

/**
 * Holds where a daemon holds one model: its name and its `size_vram`, which mirrors the Ollama `/api/ps` member.
 * @example const placement: StudyGenerationPlacement = { name: 'learn-smollm2:135m-instruct', vram: 0 }
 */
export interface StudyGenerationPlacement {
	readonly name: unknown
	readonly vram: unknown
}

/**
 * Configures a dedicated CPU-only Ollama daemon over a store it creates.
 * @remarks
 * `executable` is the Ollama binary's path. `arguments` is the complete argument vector it runs
 * with, which mirrors the installed `OllamaExecutable` member of that name; a protocol fixture
 * passes a Node binary as `executable` and its entry here. Default: `['serve']`. `url` is a
 * dedicated loopback origin on a port other than 11434. `store` is the model directory and
 * `workspace` the daemon's working directory, each resolved against the working directory.
 * `signal` aborts startup and use.
 * @example const options: StudyGenerationDaemonOptions = { executable: 'C:/Tools/ollama.exe', url: 'http://127.0.0.1:11436', store: 'tmp/studies/store', workspace: '.' }
 */
export interface StudyGenerationDaemonOptions {
	readonly executable: string
	readonly arguments?: readonly string[]
	readonly url: string
	readonly store: string
	readonly workspace: string
	readonly signal?: AbortSignal
}

/** Holds one consumer turn's public input: the user's message and the conversation's configuration.
 * @example const input: StudyConsumerInput = { content: 'Hello', system: 'Be brief.', stop: ['.'] }
 */
export interface StudyConsumerInput {
	readonly content: string
	readonly system?: string
	readonly stop?: readonly string[]
}

/**
 * Holds learn's reply to one consumer turn, as the agent streamed it and the backbone generated it.
 * @remarks
 * `prompt` holds the tokens the provider generated from, `tokens` the ids the backbone yielded, and
 * `reason` the generation's own reason, undefined when the provider ended it at a stop string.
 * `deltas` holds the agent's token chunks, `content` the result's text, and `truncated` and `usage`
 * mirror the provider result's members.
 * @example const reply: StudyConsumerReply = { prompt: [1], tokens: [], reason: 'end', deltas: [], content: '', truncated: false, usage: { prompt: 1, completion: 1, total: 2 } }
 */
export interface StudyConsumerReply {
	readonly prompt: readonly number[]
	readonly tokens: readonly number[]
	readonly reason: GenerationReason | undefined
	readonly deltas: readonly string[]
	readonly content: string
	readonly truncated: boolean
	readonly usage: StudyConsumerUsage
}

/**
 * Holds one consumer turn's retained evidence: Ollama's raw greedy turn, the tokens of its entries
 * before the first merged one as learn's ids, and learn's reply.
 * @remarks
 * `harness` names the fault that keeps the turn apart from the comparison: a prompt count that
 * differs from Ollama's, a token that maps to no single id, or a provider prompt that differs from
 * the rendered one; `tokens` is then empty.
 * @example const turn: StudyConsumerTurn = { ollama: continuation, tokens: [], reply }
 */
export interface StudyConsumerTurn {
	readonly ollama: StudyAgreementContinuation
	readonly tokens: readonly number[]
	readonly reply: StudyConsumerReply
	readonly harness?: string
}

/**
 * Holds one generation a recording backbone ran: its prompt, the ids it yielded, and its reason.
 * @remarks `reason` is undefined when the consumer ended the generation before it returned.
 * @example const generation: StudyConsumerGeneration = { prompt: [1, 2], tokens: [3], reason: 'end' }
 */
export interface StudyConsumerGeneration {
	readonly prompt: readonly number[]
	readonly tokens: readonly number[]
	readonly reason: GenerationReason | undefined
}

/** Configures an agreement reader: the loaded backbone and learn's greedy pick.
 * @example const options: StudyAgreementReaderOptions = { backbone, computeTopK }
 */
export interface StudyAgreementReaderOptions {
	readonly backbone: BackboneInterface
	readonly computeTopK: typeof computeTopK
}

/** Configures one generation's record: the prompt it generates from.
 * @example const options: StudyConsumerRecordOptions = { prompt: [1, 2] }
 */
export interface StudyConsumerRecordOptions {
	readonly prompt: readonly number[]
}

/** Configures a recording backbone: the backbone it delegates to.
 * @example const options: StudyConsumerBackboneOptions = { backbone }
 */
export interface StudyConsumerBackboneOptions {
	readonly backbone: BackboneInterface
}

/** Holds a base file's bytes with one planted fault and the fault's reading.
 * @example const base: StudyAgreementBase = flipStudyAgreementBit(bytes, header, flip)
 */
export interface StudyAgreementBase {
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly fault: StudyAgreementFault
}

/** Holds a provider result's token usage.
 * @example const usage: StudyConsumerUsage = { prompt: 21, completion: 4, total: 25 }
 */
export interface StudyConsumerUsage {
	readonly prompt: number
	readonly completion: number
	readonly total: number
}

/**
 * Holds where learn's reply first leaves Ollama's raw greedy turn.
 * @remarks
 * `index` is the first position whose tokens differ, undefined when every compared position agrees.
 * `margin` is Ollama's top-1 log-probability minus its top-2 there, undefined when Ollama reports no
 * entry at that position.
 * @example const divergence: StudyConsumerDivergence = { compared: 12, index: undefined, margin: undefined }
 */
export interface StudyConsumerDivergence {
	readonly compared: number
	readonly index: number | undefined
	readonly margin: number | undefined
}

/** Holds a consumer criterion's grader-owned stratum and the property it judges.
 * @example const assertion: StudyConsumerAssertion = { stratum: 'plain', property: 'divergence' }
 */
export interface StudyConsumerAssertion {
	readonly stratum: string
	readonly property: StudyConsumerProperty
}

/** Names the property a consumer criterion judges: the first divergence, or the provider's invariants. */
export type StudyConsumerProperty = 'divergence' | 'invariants'

/**
 * Holds the driver's settings a profile carries.
 * @remarks
 * `store` is the Ollama model directory, relative to the consumer root; learn reads its blob named
 * by `digest`, the base file's SHA-256, which is the file Ollama loads. `limit` is the backbone's
 * state limit. `predict` is the agreement's `num_predict`, and `reply` the consumer turn's cap, sent
 * as `num_predict` and as the provider's `limit`. `flip` is the `flipped` arm's planted fault, and
 * `metadata` bounds the transport's verification passes.
 * @example const settings: StudyGenerationSettings = { store: 'store', digest: 'a'.repeat(64), limit: 2048, predict: 32, reply: 64, flip, metadata }
 */
export interface StudyGenerationSettings {
	readonly store: string
	readonly digest: string
	readonly limit: number
	readonly predict: number
	readonly reply: number
	readonly flip: StudyAgreementFlip
	readonly metadata: StudyOllamaMetadata
}

/** Requires the admitted learn entry to expose what the sessions load and drive.
 * @example const runtime: StudyGenerationRuntime = admittedLearn
 */
export interface StudyGenerationRuntime {
	readonly computeTopK: typeof computeTopK
	readonly createBackbone: typeof createBackbone
	readonly createSerialExecutor: typeof createSerialExecutor
	readonly createChatTemplate: typeof createChatTemplate
	readonly createInferProvider: typeof createInferProvider
	readonly readGGUFHeader: typeof readGGUFHeader
	readonly MemorySource: typeof MemorySource
}

/** Requires the admitted Ollama entry to expose its timing reader.
 * @example const provider: StudyGenerationProvider = admittedOllama
 */
export interface StudyGenerationProvider {
	readonly extractMetrics: typeof extractMetrics
}

/**
 * Configures a generation transport: the profile and settings it runs under, the cap its requests send, and what the trial supplies.
 * @remarks
 * `predict` is the `num_predict` every request sends. `exchanges` and `replay` are the trial's
 * recording sink and replay, when the execution declares them.
 * @example const options: StudyGenerationTransportOptions = { profile, settings, provider, predict: 32, signal }
 */
export interface StudyGenerationTransportOptions {
	readonly profile: StudyProfile
	readonly settings: StudyGenerationSettings
	readonly provider: StudyGenerationProvider
	readonly predict: number
	readonly signal: AbortSignal
	readonly exchanges?: StudyExchangeSinkInterface | undefined
	readonly replay?: StudyOllamaReplayInterface | undefined
}

/** Adds the narrowed learn and Ollama entries, the settings, and cancellation to the driver options.
 * @example const options: StudyAgreementSessionOptions = { ...driverOptions, subject, provider, settings, flipped: false, signal }
 */
export interface StudyAgreementSessionOptions extends StudyDriverOptions {
	readonly subject: StudyGenerationRuntime
	readonly provider: StudyGenerationProvider
	readonly settings: StudyGenerationSettings
	/** If `true`, loads the base with `settings.flip` planted; if `false`, loads it unchanged. */
	readonly flipped: boolean
	readonly signal: AbortSignal
}

/** Adds the narrowed learn and Ollama entries, the settings, and cancellation to the driver options.
 * @example const options: StudyConsumerSessionOptions = { ...driverOptions, subject, provider, settings, signal }
 */
export interface StudyConsumerSessionOptions extends StudyDriverOptions {
	readonly subject: StudyGenerationRuntime
	readonly provider: StudyGenerationProvider
	readonly settings: StudyGenerationSettings
	readonly signal: AbortSignal
}
