import type {
	AdapterOptions,
	AdvanceResult,
	Architecture,
	BatchResult,
	CacheFormat,
	CacheState,
	DeltaState,
	DeviceLimits,
	Digest,
	GraphicsForwardOptions,
	InferErrorCode,
	InferErrorContext,
	PrefillResult,
	ProjectorLayout,
	RotaryPosition,
	RoundResult,
	ScoreResult,
	SectionOptions,
	SelectResult,
	SequenceEntry,
	ShaderFeatures,
	VisionContext,
	VisionProgram,
	WeightLayout,
} from '@src/core'
import type { WGSLFieldMap, WGSLSlotMap, WGSLStatementInterface } from '@orkestrel/wgsl'

/**
 * Configures an off-main-thread WebGPU forward proxy (`WorkerForward`) hosting `GraphicsForward`
 * inside a dedicated Module Worker with zero main-thread WebGPU API calls.
 *
 * @example
 * ```ts
 * const options: WorkerForwardOptions = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface WorkerForwardOptions extends Omit<GraphicsForwardOptions, 'device'> {
	/** Holds the module URL imported by the worker to invoke `createGraphicsWorker`. Default: `import.meta.url`. */
	readonly address?: string | URL
	/** Holds the worker startup and destroy timeout in milliseconds. Default: `THREAD_TIMEOUT`. */
	readonly timeout?: number
}

/**
 * Carries the initial setup message sent from `WorkerForward` to `GraphicsWorker`.
 *
 * @example
 * ```ts
 * const setup: GraphicsWorkerSetup = { architecture, limit: 128, strict: true, weights, offset: 0, bytes: new Uint8Array(0) }
 * ```
 */
export interface GraphicsWorkerSetup {
	/** Holds the decoder architecture. */
	readonly architecture: Architecture
	/** Holds the context state row limit. */
	readonly limit: number
	/** Holds whether strict precision mode is active. */
	readonly strict: boolean
	/** Holds the base weight layout offsets in kernel memory. */
	readonly weights: WeightLayout
	/** Holds the byte offset where base weights begin in kernel memory. */
	readonly offset: number
	/** Holds the base weight bytes slice transferred to the worker. */
	readonly bytes: Uint8Array<ArrayBuffer>
	/** Holds the WebGPU adapter request options. */
	readonly request?: GPURequestAdapterOptions
	/** Holds requested device limits. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds the row chunk bound. */
	readonly chunk?: number
	/** Holds the row taper bound. */
	readonly taper?: number
	/** Holds optional shader feature overrides. */
	readonly features?: Partial<ShaderFeatures>
	/** Holds optional WGSL language extensions serialized for the worker session. */
	readonly languages?: readonly string[]
	/** Holds an optional initial serialized LoRA adapter. */
	readonly adapter?: AdapterOptions
	/** Holds an optional initial serialized full-rank section patch. */
	readonly patch?: SectionOptions
}

/**
 * Carries one worker-hosted `batch` iteration's transferred logits, packed attention KV page row
 * bytes, and updated hybrid delta states back to `WorkerForward`.
 *
 * @example
 * ```ts
 * const result: GraphicsWorkerBatchResult = { logits: [], pages: [], deltas: [] }
 * ```
 */
export interface GraphicsWorkerBatchResult extends BatchResult {
	/** Holds packed appended KV row bytes per span (empty when no attention block exists). */
	readonly pages: ReadonlyArray<Uint8Array<ArrayBuffer>>
	/** Holds updated delta window and matrix slices per span (`undefined` for non-hybrid spans). */
	readonly deltas: ReadonlyArray<DeltaState | undefined>
}

/**
 * Names every result payload a `GraphicsWorker` sends back to `WorkerForward` with zero-copy
 * `Transferable` buffers.
 *
 * @example
 * ```ts
 * const value: GraphicsWorkerValue = Float32Array.of(1, 2)
 * ```
 */
export type GraphicsWorkerValue =
	| Float32Array<ArrayBuffer>
	| SelectResult
	| AdvanceResult
	| RoundResult
	| PrefillResult
	| CacheState
	| ScoreResult
	| GraphicsWorkerBatchResult

/**
 * Carries one serialized infer error crossing the `GraphicsWorker` boundary.
 *
 * @example
 * ```ts
 * const fault: GraphicsWorkerFault = { code: 'DEVICE', message: 'Device lost' }
 * ```
 */
export interface GraphicsWorkerFault {
	/** Holds the infer error code. */
	readonly code: InferErrorCode
	/** Holds the human-readable fault message. */
	readonly message: string
	/** Holds optional structured fault context. */
	readonly context?: InferErrorContext
}

/**
 * Describes one command request posted from `WorkerForward` to `GraphicsWorker`.
 *
 * @example
 * ```ts
 * const req: GraphicsWorkerRequest = { id: 1, command: 'destroy' }
 * ```
 */
export type GraphicsWorkerRequest =
	| {
			readonly id: number
			readonly command: 'embed'
			readonly tokens: readonly number[]
			readonly depth: number
	  }
	| {
			readonly id: number
			readonly command: 'predict'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
	  }
	| {
			readonly id: number
			readonly command: 'select'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
			readonly limit: number
	  }
	| {
			readonly id: number
			readonly command: 'advance'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
			readonly count: number
	  }
	| {
			readonly id: number
			readonly command: 'verify'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
			readonly count: number
			readonly selection?: number
	  }
	| {
			readonly id: number
			readonly command: 'prefill'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
	  }
	| {
			readonly id: number
			readonly command: 'restore'
			readonly state: DeltaState
			readonly count: number
	  }
	| {
			readonly id: number
			readonly command: 'save'
			readonly rows: number
	  }
	| {
			readonly id: number
			readonly command: 'load'
			readonly state: CacheState
	  }
	| {
			readonly id: number
			readonly command: 'shift'
			readonly keep: number
			readonly discard: number
			readonly rows: number
	  }
	| {
			readonly id: number
			readonly command: 'adapt'
			readonly adapter?: AdapterOptions
			readonly digest?: Digest
			readonly scale?: number
	  }
	| {
			readonly id: number
			readonly command: 'section'
			readonly patch?: SectionOptions
	  }
	| {
			readonly id: number
			readonly command: 'score'
			readonly sequence: readonly SequenceEntry[]
			readonly prompt: number
	  }
	| {
			readonly id: number
			readonly command: 'prefixes'
			readonly tokens: Uint32Array<ArrayBuffer>
			readonly depth: number
	  }
	| {
			readonly id: number
			readonly command: 'batch'
			readonly spans: ReadonlyArray<{
				readonly entries: readonly SequenceEntry[]
				readonly past: number
				readonly positions: readonly RotaryPosition[]
				readonly pages: ReadonlyArray<{
					readonly id: number
					readonly format: CacheFormat
					readonly block: number
					readonly stride: number
					readonly bytes: number
					readonly buffer?: ArrayBuffer
				}>
				readonly delta?: { readonly id: number; readonly state?: DeltaState }
				readonly readout: boolean
				readonly writeback?: boolean
				readonly selection?: number
			}>
	  }
	| {
			readonly id: number
			readonly command: 'abort'
			readonly target: number
	  }
	| {
			readonly id: number
			readonly command: 'destroy'
	  }

/**
 * Describes one reply message posted from `GraphicsWorker` to `WorkerForward`.
 *
 * @example
 * ```ts
 * const reply: GraphicsWorkerReply = { id: 1, outcome: 'value' }
 * ```
 */
export type GraphicsWorkerReply =
	| { readonly id: number; readonly outcome: 'pass' }
	| { readonly id: number; readonly outcome: 'value'; readonly value?: GraphicsWorkerValue }
	| { readonly id: number; readonly outcome: 'fault'; readonly fault: GraphicsWorkerFault }

/**
 * Tracks one pending command call in `WorkerForward`.
 *
 * @example
 * ```ts
 * const pending: GraphicsWorkerCall = { check: () => undefined, reply: Promise.withResolvers() }
 * ```
 */
export interface GraphicsWorkerCall {
	/** Runs the caller's cooperative stop check before and during worker passes. */
	readonly check: () => void
	/** Resolves or rejects when the worker settles the command. */
	readonly reply: PromiseWithResolvers<unknown>
}

/**
 * Abstracts the message port used by `GraphicsWorker` (either a dedicated worker global scope or a
 * `MessagePort`).
 *
 * @example
 * ```ts
 * const port: GraphicsWorkerPort = new MessageChannel().port1
 * ```
 */
export interface GraphicsWorkerPort {
	/** Posts a message with optional transferable buffers back to the main thread. */
	postMessage(message: unknown, transfer?: Transferable[]): void
	/** Registers a message listener for incoming commands. */
	addEventListener(type: 'message', listener: (event: MessageEvent) => void): void
}

/**
 * Configures a byte source that keeps a model file in the page's IndexedDB and reads it from there
 * after the first load.
 *
 * @remarks
 * The cached source reads through an upstream byte source, such as an HTTP source, on a miss, and
 * stores the file's bytes under `key` through `@orkestrel/indexeddb`. `key` names the file's entry,
 * such as its URL. `name` is the database's name, passed to `createIndexedDBDatabase`. Default:
 * `'infer'`. `piece` is the most bytes one stored record holds and one upstream read asks for, an
 * integer from 1 to `PIECE_LIMIT`. Default: `CACHE_PIECE`. An entry is readable only once every
 * piece of it is stored, so a store aborted partway leaves no entry a later load reads, and an
 * entry whose bytes no longer match its digest is refused with the `SOURCE` code.
 *
 * @example
 * ```ts
 * const options: CachedSourceOptions = { key: 'https://example.com/qwen3.5-0.8b-q8_0.gguf' }
 * ```
 */
export interface CachedSourceOptions {
	/** Holds the name the file's entry is stored under. */
	readonly key: string
	/** Holds the name of the database the entries are stored in. */
	readonly name?: string
	/** Holds the most bytes one stored record holds. */
	readonly piece?: number
}

/**
 * Configures a WebGPU vision `GraphicsEncoder` constructed directly over an existing `GPUDevice`
 * and `VisionContext`.
 *
 * @example
 * ```ts
 * const options: GraphicsEncoderOptions = { context, weights, digest }
 * ```
 */
export interface GraphicsEncoderOptions {
	/** Holds the vision context whose memory holds the projector's weights. */
	readonly context: VisionContext
	/** Holds where the projector's weights sit in the context's memory. */
	readonly weights: ProjectorLayout
	/** Holds the 64-character lowercase SHA-256 digest of the bound projector file. */
	readonly digest: Digest
	/** Holds optional shader feature overrides (`subgroups`, `f16`). */
	readonly features?: Partial<ShaderFeatures>
	/** Holds optional WGSL language extensions (such as `navigator.gpu.wgslLanguageFeatures`). */
	readonly languages?: ReadonlySet<string> | readonly string[]
}

/**
 * Maps each vision program to the statement a `GraphicsEncoder`'s `@orkestrel/wgsl` session
 * prepared from `VISION_PROGRAMS`.
 *
 * @example
 * ```ts
 * const statements: VisionStatementMap = { layernorm, bias, gelu, attend, add, rotate, decode, tile32, tile }
 * ```
 */
export type VisionStatementMap = Readonly<
	Record<VisionProgram, WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap>>
>

/**
 * Configures what `createGraphicsEncoder` loads a projector file and acquires a WebGPU device
 * with.
 *
 * @example
 * ```ts
 * const input: GraphicsEncoderInput = { limit: 512, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface GraphicsEncoderInput {
	/** If `true`, disables optional `f16` staging unless explicitly requested. Default: `false`. */
	readonly strict?: boolean
	/** Holds the most image tokens one `encode` reads. Default: `ENCODER_LIMIT`. */
	readonly limit?: number
	/** Holds the WebGPU adapter request passed to `navigator.gpu.requestAdapter`. */
	readonly request?: GPURequestAdapterOptions
	/** Holds the device limits requested from the WebGPU adapter. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds optional shader feature overrides (`subgroups`, `f16`). */
	readonly features?: Partial<ShaderFeatures>
	/** Holds optional WGSL language extensions (such as `navigator.gpu.wgslLanguageFeatures`). */
	readonly languages?: ReadonlySet<string> | readonly string[]
	/** Cancels loading and device setup; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}
