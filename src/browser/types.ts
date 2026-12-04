import type {
	AdapterOptions,
	AdapterTarget,
	Architecture,
	CacheFormat,
	CacheState,
	DeltaState,
	DeviceLimits,
	Digest,
	ForwardOptions,
	InferErrorCode,
	InferErrorContext,
	PrefillResult,
	ProjectorLayout,
	RotaryPosition,
	RoundResult,
	ScoreResult,
	SectionOptions,
	SectionTarget,
	SelectResult,
	SequenceEntry,
	ShaderFeatures,
	VisionContext,
	WeightLayout,
} from '@src/core'

/**
 * Configures the graphics half of the forward seam: the context and weights it runs over, the
 * WebGPU adapter request and the device limits it asks for, and how many rows each pass runs.
 *
 * @remarks
 * `context`, `weights`, and optional LoRA `adapter` are as `ForwardOptions` holds them; the
 * graphics half uploads the weights' bytes from the context's memory to the device. `request` is
 * the request passed to `navigator.gpu.requestAdapter`, such as
 * `{ powerPreference: 'high-performance' }`; which WebGPU adapter it returns can also depend on how
 * the browser was launched. Default: `{}`. `limits` holds the device limits the graphics half
 * requests by their `DeviceLimits` names, each at most the adapter's value of it, whichever adapter
 * the request returns. Default: the adapter's value of each member. `createGraphicsForward` reads
 * `request` and `limits`.
 *
 * `chunk` is the most rows one pass of a `predict` runs, reached by a pass from row 0, and the most
 * row-blocks one submission of a `predict` holds, a positive integer. `taper` is the row at which a
 * pass runs half of `chunk`, a positive integer. A `predict` runs its rows in passes, each through
 * every block before the next starts; a pass from row `start` runs
 * `max(1, round(chunk × taper / (taper + start)))` rows, as `computeRowPasses` splits them, so
 * passes shorten as the cache grows. A pass of `count` rows submits `max(1, floor(chunk / count))`
 * blocks at a time, as `computePassSubmissions` groups them. An `embed` runs its rows in one pass
 * under the same grouping, so an `embed` of more than `chunk` rows submits one block at a time and
 * each of its submissions holds more than `chunk` row-blocks. Default: `FORWARD_CHUNK` and
 * `FORWARD_TAPER`. Thrown with the `ARGUMENT` code at construction for a `chunk` or a `taper` that
 * is no positive integer.
 *
 * @example
 * ```ts
 * const options: GraphicsForwardOptions = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface GraphicsForwardOptions extends ForwardOptions {
	/** Holds the WebGPU adapter request passed to `navigator.gpu.requestAdapter`. */
	readonly request?: GPURequestAdapterOptions
	/** Holds the device limits the graphics half requests. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds the most rows one pass of a `predict` runs and the most row-blocks one of its submissions holds. */
	readonly chunk?: number
	/** Holds the row at which a pass runs half of `chunk` rows. */
	readonly taper?: number
	/** Holds optional shader feature overrides (`subgroups`, `f16`) requested from the adapter and passed to WGSL compilation. */
	readonly features?: Partial<ShaderFeatures>
}

/**
 * Configures an off-main-thread WebGPU forward proxy (`WorkerForward`) hosting `GraphicsForward`
 * inside a dedicated Module Worker with zero main-thread WebGPU API calls.
 *
 * @example
 * ```ts
 * const options: WorkerForwardOptions = { context, weights, request: { powerPreference: 'high-performance' } }
 * ```
 */
export interface WorkerForwardOptions extends GraphicsForwardOptions {
	/** Holds the module URL imported by the worker to invoke `createGraphicsWorker`. Default: `import.meta.url`. */
	readonly address?: string | URL
	/** Holds the worker startup and destroy timeout in milliseconds. Default: `THREAD_TIMEOUT`. */
	readonly timeout?: number
}

/**
 * Configures the browser WebGPU backward training engine (`GraphicsBackward`).
 *
 * @example
 * ```ts
 * const options: GraphicsBackwardOptions = { context, weights, base }
 * ```
 */
export interface GraphicsBackwardOptions {
	/** Holds the started executor's context whose memory holds immutable base weights. */
	readonly context: ForwardOptions['context']
	/** Holds where the base's weights sit in the context's memory. */
	readonly weights: WeightLayout
	/** Holds the optional 64-character lowercase SHA-256 digest of the bound base file. */
	readonly base?: Digest
	/** Holds the WebGPU adapter request passed to `navigator.gpu.requestAdapter`. */
	readonly request?: GPURequestAdapterOptions
	/** Holds the device limits the backward engine requests. */
	readonly limits?: Partial<DeviceLimits>
	/** Holds optional shader feature overrides (`subgroups`, `f16`). */
	readonly features?: Partial<ShaderFeatures>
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
export interface GraphicsWorkerBatchResult {
	/** Holds fresh `[vocabulary]` logits for each readout span, in span order. */
	readonly logits: ReadonlyArray<Float32Array<ArrayBuffer>>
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
			readonly command: 'verify'
			readonly sequence: readonly SequenceEntry[]
			readonly past: number
			readonly count: number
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
 * Describes one active trainable parameter slice inside `GraphicsBackward`'s contiguous GPU slabs.
 *
 * @example
 * ```ts
 * const slot: GraphicsTrainSlot = { key: '0:attn_q', name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 4, columns: 4, shape: [4, 4], offset: 0, length: 16, anchor: false }
 * ```
 */
export interface GraphicsTrainSlot {
	/** Holds the canonical slot key. */
	readonly key: string
	/** Holds the GGUF parameter tensor name. */
	readonly name: string
	/** Holds the optional block layer index. */
	readonly layer?: number
	/** Holds the target identifier. */
	readonly target: string
	/** Holds the row count. */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** Holds the tensor shape dimensions. */
	readonly shape: readonly number[]
	/** Holds the element offset in the contiguous parameter, gradient, and moment GPU buffers. */
	readonly offset: number
	/** Holds the element count. */
	readonly length: number
	/** Holds whether this slot stays anchored across LISA rotations. */
	readonly anchor: boolean
}

/**
 * Describes one trainable LoRA adapter pair (`down` and `up`) inside `GraphicsBackward`.
 *
 * @example
 * ```ts
 * const pair: GraphicsAdapterSlot = { name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 8, columns: 8, rank: 2, alpha: 4, down, up }
 * ```
 */
export interface GraphicsAdapterSlot {
	/** Holds the adapted base tensor name. */
	readonly name: string
	/** Holds the target block layer index. */
	readonly layer: number
	/** Holds the adapted projection target. */
	readonly target: AdapterTarget
	/** Holds the projection output rows. */
	readonly rows: number
	/** Holds the projection input columns. */
	readonly columns: number
	/** Holds the LoRA rank. */
	readonly rank: number
	/** Holds the LoRA alpha scale. */
	readonly alpha: number
	/** Holds the `lora_a` down-projection slot. */
	readonly down: GraphicsTrainSlot
	/** Holds the `lora_b` up-projection slot. */
	readonly up: GraphicsTrainSlot
}

/**
 * Describes one inactive LISA overlay slice uploaded into `GraphicsBackward`'s GPU overlay buffer.
 *
 * @example
 * ```ts
 * const overlay: GraphicsOverlaySlot = { name: 'blk.0.attn_q.weight', layer: 0, target: 'attn_q', rows: 8, columns: 8, offset: 0 }
 * ```
 */
export interface GraphicsOverlaySlot {
	/** Holds the GGUF tensor name. */
	readonly name: string
	/** Holds the optional block layer index. */
	readonly layer?: number
	/** Holds the section target identifier. */
	readonly target: SectionTarget
	/** Holds the row count. */
	readonly rows: number
	/** Holds the column count. */
	readonly columns: number
	/** Holds the element offset in the GPU overlay buffer. */
	readonly offset: number
}

/**
 * Describes one sub-target slice inside a fused projection or gate matrix group.
 *
 * @example
 * ```ts
 * const slice: GraphicsLinearSlice = { target: 'ffn_gate', start: 0, rows: 16, offset: 0 }
 * ```
 */
export interface GraphicsLinearSlice {
	/** Holds the section/adapter target identifier. */
	readonly target: SectionTarget
	/** Holds the starting row index in the fused matrix. */
	readonly start: number
	/** Holds the row count of this sub-target. */
	readonly rows: number
	/** Holds the element offset within each output row. */
	readonly offset: number
}

/**
 * Holds element offsets for every segment scratch region inside `GraphicsBackward`'s unified GPU
 * workspace buffer.
 *
 * @example
 * ```ts
 * const layout: GraphicsWorkLayout = workspaceLayout
 * ```
 */
export interface GraphicsWorkLayout {
	/** Holds the total number of single-precision floats in the workspace buffer. */
	readonly floats: number
	/** Holds the token sequence capacity this workspace covers. */
	readonly sequence: number
	/** Holds the maximum segment width this workspace covers. */
	readonly segment: number
	/** Holds the temporary token ids offset. */
	readonly tokens: number
	/** Holds readout strip sizing and logits offsets. */
	readonly readout: {
		/** Holds the readout strip width in vocabulary rows. */
		readonly strip: number
		/** Holds the readout batch size in rows. */
		readonly batch: number
		/** Holds the readout strip logits offset. */
		readonly logits: number
	}
	/** Holds active attention layer cached key/value offsets and gradients. */
	readonly layer: {
		/** Holds the active attention layer's cached keys offset. */
		readonly keys: number
		/** Holds the active attention layer's cached values offset. */
		readonly values: number
		/** Holds the active attention layer's key and value gradient offsets. */
		readonly gradients: {
			/** Holds the active attention layer's key gradients offset. */
			readonly keys: number
			/** Holds the active attention layer's value gradients offset. */
			readonly values: number
		}
	}
	/** Holds segment residual, norm, projection, gate, and product offsets. */
	readonly residual: {
		/** Holds the segment input residual offset. */
		readonly input: number
		/** Holds the segment normalized input offset. */
		readonly normed: number
		/** Holds the segment post-mixer residual offset. */
		readonly middle: number
		/** Holds the RMSNorm reciprocal-RMS scales offset. */
		readonly scales: number
		/** Holds the segment projection output offset. */
		readonly projected: number
		/** Holds the segment gated buffer offset. */
		readonly gated: number
		/** Holds the segment SwiGLU/gate product offset. */
		readonly product: number
		/** Holds gradient scratch offsets matching each residual buffer. */
		readonly gradients: {
			/** Holds the segment upstream gradient offset. */
			readonly output: number
			/** Holds the segment post-mixer gradient offset. */
			readonly middle: number
			/** Holds the segment normalized gradient offset. */
			readonly normed: number
			/** Holds the segment temporary gradient offset. */
			readonly scratch: number
			/** Holds the segment projection gradient offset. */
			readonly projected: number
			/** Holds the segment gated gradient offset. */
			readonly gated: number
			/** Holds the segment SwiGLU/gate product gradient offset. */
			readonly product: number
		}
	}
	/** Holds attention query, key, value, gate, and online softmax offsets. */
	readonly attention: {
		/** Holds query pre-norm, rotated, and gradient offsets. */
		readonly queries: {
			/** Holds the pre-norm queries offset. */
			readonly raw: number
			/** Holds the post-norm/rotated queries offset. */
			readonly rotated: number
			/** Holds rotated and pre-norm query gradient offsets. */
			readonly gradients: {
				/** Holds the pre-norm query gradients offset. */
				readonly raw: number
				/** Holds the query gradients offset. */
				readonly rotated: number
			}
		}
		/** Holds key pre-norm and gradient offsets. */
		readonly keys: {
			/** Holds the pre-norm keys offset. */
			readonly raw: number
			/** Holds pre-norm and segment key gradient offsets. */
			readonly gradients: {
				/** Holds the pre-norm key gradients offset. */
				readonly raw: number
				/** Holds the segment key gradients offset. */
				readonly segment: number
			}
		}
		/** Holds segment value and gradient offsets. */
		readonly values: {
			/** Holds the segment values offset. */
			readonly segment: number
			/** Holds the segment value gradients offset. */
			readonly gradient: number
		}
		/** Holds the attention output offset. */
		readonly output: number
		/** Holds attention output and post-attention gate gradient offsets. */
		readonly gradients: {
			/** Holds the attention output gradient offset. */
			readonly output: number
			/** Holds the post-attention gate gradient offset. */
			readonly gate: number
		}
		/** Holds the online attention row maxima offset. */
		readonly maxima: number
		/** Holds the online attention row denominators offset. */
		readonly denominators: number
		/** Holds the attention backward output-gradient dot product offset. */
		readonly deltas: number
	}
	/** Holds DeltaNet convolution, recurrence, gate, and norm offsets. */
	readonly delta: {
		/** Holds causal depthwise convolution forward and backward offsets. */
		readonly convolution: {
			/** Holds the DeltaNet convolution window offset. */
			readonly window: number
			/** Holds the DeltaNet pre-SiLU convolution sum offset. */
			readonly sum: number
			/** Holds the DeltaNet pre-convolution inputs offset. */
			readonly input: number
			/** Holds the DeltaNet reverse convolution carry offset. */
			readonly carry: number
			/** Holds the DeltaNet post-convolution outputs offset. */
			readonly output: number
			/** Holds the DeltaNet post-convolution gradients offset. */
			readonly gradient: number
		}
		/** Holds unit-normalized query/key forward and gradient offsets. */
		readonly unit: {
			/** Holds the DeltaNet unit-normalized Q/K offset. */
			readonly values: number
			/** Holds the DeltaNet unit-normalized Q/K gradient offset. */
			readonly gradient: number
		}
		/** Holds beta, decay, alpha, and output gate offsets. */
		readonly gates: {
			/** Holds the DeltaNet sigmoid beta offset. */
			readonly beta: number
			/** Holds the DeltaNet exponential decay offset. */
			readonly decay: number
			/** Holds the DeltaNet raw alpha offset. */
			readonly alpha: number
			/** Holds the DeltaNet output gate offset. */
			readonly output: number
			/** Holds gate gradient offsets. */
			readonly gradients: {
				/** Holds the DeltaNet sigmoid dBeta offset. */
				readonly beta: number
				/** Holds the DeltaNet exponential dDecay offset. */
				readonly decay: number
				/** Holds the DeltaNet pre-sigmoid dBeta offset. */
				readonly raw: number
				/** Holds the DeltaNet pre-softplus dAlpha offset. */
				readonly alpha: number
				/** Holds the DeltaNet output gate gradient offset. */
				readonly output: number
			}
		}
		/** Holds recurrence trajectory, state, output, and gradient offsets. */
		readonly recurrence: {
			/** Holds the DeltaNet forward recurrence trajectory offset. */
			readonly trajectory: number
			/** Holds the DeltaNet reverse recurrence state gradient offset. */
			readonly state: number
			/** Holds the DeltaNet recurrence output offset. */
			readonly output: number
			/** Holds recurrence output, query, key, and value gradient offsets. */
			readonly gradients: {
				/** Holds the DeltaNet recurrence output gradient offset. */
				readonly output: number
				/** Holds the DeltaNet per-value-head dQ offset. */
				readonly queries: number
				/** Holds the DeltaNet per-value-head dK offset. */
				readonly keys: number
				/** Holds the DeltaNet recurrence dV offset. */
				readonly values: number
			}
		}
		/** Holds DeltaNet normed output and gradient offsets. */
		readonly normed: {
			/** Holds the DeltaNet normed output offset. */
			readonly output: number
			/** Holds the DeltaNet normed output gradient offset. */
			readonly gradient: number
		}
	}
	/** Holds LoRA adapter forward/backward rank hidden and scratch offsets. */
	readonly adapter: {
		/** Holds the forward LoRA rank hidden offset. */
		readonly forward: number
		/** Holds the backward LoRA rank hidden offset. */
		readonly backward: number
		/** Holds the temporary LoRA projection offset. */
		readonly scratch: number
	}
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
}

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
	/** Cancels loading and device setup; rejects with the `ABORT` code. */
	readonly signal?: AbortSignal
}
