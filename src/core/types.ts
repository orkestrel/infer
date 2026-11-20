import type { GGUF_ENCODINGS, GGUF_FORMATS, LEARN_ERROR_CODES } from './constants.js'

/**
 * Names the condition a learn failure carries, one of the `LEARN_ERROR_CODES` members.
 *
 * @example
 * ```ts
 * const code: LearnErrorCode = 'FORMAT'
 * ```
 */
export type LearnErrorCode = (typeof LEARN_ERROR_CODES)[number]

/**
 * Carries structured facts about a learn failure beside its message.
 *
 * @example
 * ```ts
 * const context: LearnErrorContext = { offset: 8, length: 4 }
 * ```
 */
export type LearnErrorContext = Readonly<Record<string, unknown>>

/**
 * Configures one learn failure's condition, optional context, and optional cause.
 *
 * @example
 * ```ts
 * const options: LearnErrorOptions = { code: 'SOURCE', context: { offset: 0 } }
 * ```
 */
export interface LearnErrorOptions {
	/** Names the failure's condition. */
	readonly code: LearnErrorCode
	/** Holds the values that locate the failure. */
	readonly context?: LearnErrorContext
	/** Holds the failure this one wraps, kept without coercion. */
	readonly cause?: unknown
}

/**
 * Names a lowercase hexadecimal SHA-256 digest: of a model file, of a training dataset, or of a
 * question's content.
 *
 * @remarks
 * Every digest is computed through `crypto.subtle.digest('SHA-256', bytes)`, which Node and every
 * secure-context page expose as a global, so `src/core` computes it with no host import. A question's
 * signature is the digest of its canonical content, so a head binds to what a question asks and never
 * to the id a caller keys it by.
 *
 * @example
 * ```ts
 * const digest: Digest = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
 * ```
 */
export type Digest = string

/**
 * Reads bytes of one model file by offset and length.
 *
 * @remarks
 * The seam the runtime reads a file through. `src/core` ships an in-memory source, `src/server` a
 * file source, and `src/browser` a source over HTTP range requests. A read returns a fresh array the
 * caller owns, and refuses a range past `size` with the `SOURCE` code.
 *
 * @example
 * ```ts
 * const magic = await source.read(0, 4, signal) // the GGUF magic bytes
 * ```
 */
export interface ByteSourceInterface {
	/** Holds the file's length in bytes. */
	readonly size: number
	/**
	 * Reads `length` bytes starting at `offset`.
	 *
	 * @param offset - The first byte to read
	 * @param length - The number of bytes to read
	 * @param signal - Cancels the read; it then rejects with the `ABORT` code
	 * @returns A fresh array of exactly `length` bytes
	 */
	read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>>
}

/**
 * Names a GGUF metadata value encoding, one of the `GGUF_ENCODINGS` keys.
 *
 * @example
 * ```ts
 * const encoding: GGUFEncoding = 'uint32'
 * ```
 */
export type GGUFEncoding = keyof typeof GGUF_ENCODINGS

/**
 * Names the GGUF encodings a JavaScript number holds exactly.
 *
 * @example
 * ```ts
 * const encoding: GGUFNumberEncoding = 'float32'
 * ```
 */
export type GGUFNumberEncoding = Exclude<
	GGUFEncoding,
	'bool' | 'string' | 'array' | 'uint64' | 'int64'
>

/**
 * Names the GGUF 64-bit integer encodings, which a value holds as a `bigint`.
 *
 * @example
 * ```ts
 * const encoding: GGUFBigIntEncoding = 'uint64'
 * ```
 */
export type GGUFBigIntEncoding = Extract<GGUFEncoding, 'uint64' | 'int64'>

/**
 * Carries one GGUF metadata value with the encoding the file stores it in.
 *
 * @remarks
 * An array carries its element encoding under `element`. The reader refuses an array of arrays
 * with the `FORMAT` code, because a Llama-style file holds none.
 *
 * @example
 * ```ts
 * const value: GGUFValue = { encoding: 'uint32', value: 30 }
 * const tokens: GGUFValue = { encoding: 'array', element: 'string', value: ['<|endoftext|>'] }
 * ```
 */
export type GGUFValue =
	| { readonly encoding: GGUFNumberEncoding; readonly value: number }
	| { readonly encoding: GGUFBigIntEncoding; readonly value: bigint }
	| { readonly encoding: 'bool'; readonly value: boolean }
	| { readonly encoding: 'string'; readonly value: string }
	| {
			readonly encoding: 'array'
			readonly element: GGUFNumberEncoding
			readonly value: readonly number[]
	  }
	| {
			readonly encoding: 'array'
			readonly element: GGUFBigIntEncoding
			readonly value: readonly bigint[]
	  }
	| { readonly encoding: 'array'; readonly element: 'bool'; readonly value: readonly boolean[] }
	| { readonly encoding: 'array'; readonly element: 'string'; readonly value: readonly string[] }

/**
 * Names a tensor format the runtime reads, one of the `GGUF_FORMATS` keys.
 *
 * @example
 * ```ts
 * const format: GGUFFormat = 'BF16'
 * ```
 */
export type GGUFFormat = keyof typeof GGUF_FORMATS

/**
 * Describes one tensor a GGUF file holds.
 *
 * @example
 * ```ts
 * const tensor: GGUFTensor = {
 * 	name: 'token_embd.weight',
 * 	dimensions: [576, 49152],
 * 	format: 'BF16',
 * 	offset: 0,
 * }
 * ```
 */
export interface GGUFTensor {
	/** Holds the tensor's name, such as `blk.0.attn_q.weight`. */
	readonly name: string
	/** Holds the extent of each dimension, innermost first, as GGUF stores them. */
	readonly dimensions: readonly number[]
	/** Holds the tensor's element format; mirrors the GGUF `ggml_type` field. */
	readonly format: GGUFFormat
	/** Holds the tensor's byte offset from the start of the tensor data, as GGUF stores it. */
	readonly offset: number
}

/**
 * Describes the header of a GGUF file: its version, its metadata, and its tensor records.
 *
 * @remarks
 * Base metadata is foreign, so a reader validates only the keys it reads. `offset` is where the
 * tensor data begins, aligned to the file's `general.alignment`.
 *
 * @example
 * ```ts
 * header.metadata.get('general.architecture') // { encoding: 'string', value: 'llama' }
 * header.tensors.length // 272
 * ```
 */
export interface GGUFHeader {
	/** Holds the GGUF format version. */
	readonly version: number
	/** Holds each metadata value by key, in file order. */
	readonly metadata: ReadonlyMap<string, GGUFValue>
	/** Holds each tensor record, in file order. */
	readonly tensors: readonly GGUFTensor[]
	/** Holds the byte offset in the file where the tensor data begins. */
	readonly offset: number
}

/**
 * Describes one tensor a Hugging Face checkpoint stores, under its checkpoint name, with its data.
 *
 * @remarks
 * A checkpoint reader returns these for one safetensors file or for every shard an index names,
 * whatever architecture the checkpoint holds. `bytes` views the caller's file without a copy.
 *
 * @example
 * ```ts
 * const tensor: CheckpointTensor = {
 * 	name: 'model.norm.weight',
 * 	dimensions: [576],
 * 	format: 'BF16',
 * 	bytes: new Uint8Array(1152),
 * }
 * ```
 */
export interface CheckpointTensor {
	/** Holds the tensor's checkpoint name, such as `model.layers.0.self_attn.q_proj.weight`. */
	readonly name: string
	/** Holds the extent of each dimension, innermost first, as GGUF orders them. */
	readonly dimensions: readonly number[]
	/** Holds the tensor's element format; mirrors the safetensors `dtype` field. */
	readonly format: GGUFFormat
	/** Holds the tensor's little-endian data. */
	readonly bytes: Uint8Array
}

/**
 * Describes a Llama-style decoder, as the `llama.*` metadata keys record it.
 *
 * @remarks
 * `dimension` mirrors `llama.embedding_length`, `layers` mirrors `llama.block_count`, `queries`
 * mirrors `llama.attention.head_count`, `groups` mirrors `llama.attention.head_count_kv`, `width`
 * mirrors `llama.feed_forward_length`, `vocabulary` mirrors `llama.vocab_size` or the tokenizer's
 * token count, `theta` mirrors `llama.rope.freq_base`, and `epsilon` mirrors
 * `llama.attention.layer_norm_rms_epsilon`.
 *
 * @example
 * ```ts
 * const architecture: Architecture = {
 * 	dimension: 576,
 * 	layers: 30,
 * 	queries: 9,
 * 	groups: 3,
 * 	width: 1536,
 * 	vocabulary: 49152,
 * 	theta: 100000,
 * 	epsilon: 1e-5,
 * }
 * ```
 */
export interface Architecture {
	/** Holds the width of the residual stream. */
	readonly dimension: number
	/** Holds the number of decoder blocks. */
	readonly layers: number
	/** Holds the number of query heads in each attention block. */
	readonly queries: number
	/** Holds the number of key-value heads each attention block shares among its query heads. */
	readonly groups: number
	/** Holds the inner width of each feed-forward block. */
	readonly width: number
	/** Holds the number of tokens the embedding holds. */
	readonly vocabulary: number
	/** Holds the rotary position embedding's frequency base. */
	readonly theta: number
	/** Holds the epsilon of each RMS normalization. */
	readonly epsilon: number
}

/**
 * Names how a head pools the per-token features into one feature.
 *
 * @remarks
 * `mean` averages the final-normed feature over the state's tokens. A head record carrying any other
 * value fails its contract with the `RECORD` code.
 *
 * @example
 * ```ts
 * const pooling: HeadPooling = 'mean'
 * ```
 */
export type HeadPooling = 'mean'

/**
 * Carries the calibration a head applies to its logits before the softmax.
 *
 * @example
 * ```ts
 * const calibration: Calibration = { temperature: 1.4, bias: [0, -0.2, 0.1] }
 * ```
 */
export interface Calibration {
	/** Holds the positive temperature each logit is divided by. */
	readonly temperature: number
	/** Holds the bias added to each label's calibrated logit, in label order. */
	readonly bias: readonly number[]
}

/**
 * Describes a head file's owned `orkestrel.*` record, which a reader admits whole.
 *
 * @remarks
 * `base` binds the head to the digest of the base file it was fitted on, and `depth` names the layer
 * whose pooled feature it reads. `signature` is the digest of the question content the head answers.
 * `dataset` is the digest of the rows it was fitted on, and `seed` the seed of that fit. `metrics`
 * holds the fit's named readings, such as a cross-validated AUC.
 *
 * @example
 * ```ts
 * const record: HeadRecord = {
 * 	base: baseDigest,
 * 	depth: 18,
 * 	pooling: 'mean',
 * 	signature: questionDigest,
 * 	labels: ['billing', 'bug', 'other'],
 * 	calibration: { temperature: 1.4, bias: [0, -0.2, 0.1] },
 * 	dataset: datasetDigest,
 * 	seed: 7,
 * 	metrics: { auc: 0.93 },
 * }
 * ```
 */
export interface HeadRecord {
	/** Holds the digest of the base file the head was fitted on. */
	readonly base: Digest
	/** Holds the number of decoder blocks the feature runs through. */
	readonly depth: number
	/** Holds how the feature pools the state's tokens. */
	readonly pooling: HeadPooling
	/** Holds the digest of the question content the head answers. */
	readonly signature: Digest
	/** Holds the labels the head distributes over, in output order. */
	readonly labels: readonly string[]
	/** Holds the temperature and per-label bias of the readout. */
	readonly calibration: Calibration
	/** Holds the digest of the rows the head was fitted on. */
	readonly dataset: Digest
	/** Holds the seed of the fit. */
	readonly seed: number
	/** Holds each named reading the fit recorded. */
	readonly metrics: Readonly<Record<string, number>>
}

/**
 * Encodes text into token ids and decodes token ids into text, as the base file's tokenizer
 * metadata defines.
 *
 * @example
 * ```ts
 * const tokens = tokenizer.encode('Refund my order')
 * tokenizer.decode(tokens) // 'Refund my order'
 * ```
 */
export interface TokenizerInterface {
	/**
	 * Holds the most UTF-8 bytes of text one token stands for, so a text of more than `limit * span`
	 * bytes encodes to more than `limit` tokens.
	 */
	readonly span: number
	/**
	 * Encodes text into token ids.
	 *
	 * @param text - The text to encode
	 * @returns The token ids, in order
	 */
	encode(text: string): readonly number[]
	/**
	 * Decodes token ids into text.
	 *
	 * @param tokens - The token ids to decode
	 * @returns The decoded text
	 */
	decode(tokens: readonly number[]): string
}

/**
 * Carries what an executor needs to run the forward's kernels: the memory, the compiled kernel, the
 * kernel mode, and the shape the memory is laid out for.
 *
 * @remarks
 * The forward owns `memory` and creates it at a fixed size, shared when the executor's `shared` is
 * `true` and private otherwise. The kernel module imports it as `env.memory`, so every thread's
 * instance reads and writes the same bytes. `module` is absent where `WebAssembly.validate` refuses
 * the SIMD build; the executor then runs the TypeScript kernel. The memory's layout derives from
 * `architecture` and `limit`, so a worker computes it rather than receiving it.
 *
 * @example
 * ```ts
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export interface ExecutorContext {
	/** Holds the memory every thread's kernel instance imports. */
	readonly memory: WebAssembly.Memory
	/** Holds the compiled SIMD kernel, or undefined where the host refuses SIMD. */
	readonly module?: WebAssembly.Module
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict: boolean
	/** Holds the shape the memory is laid out for. */
	readonly architecture: Architecture
	/** Holds the most state tokens one forward admits. */
	readonly limit: number
}

/**
 * Locates one decoder block's weights and cache rows in the kernel memory, each as an element offset
 * from element 0.
 *
 * @remarks
 * `attention` and `feedforward` hold the gains of the block's two RMS normalizations, `dimension`
 * elements each. `projection` holds the fused `[projection, dimension]` matrix whose rows are the
 * query rows, then the key rows, then the value rows. `output` holds the `[dimension, dimension]`
 * attention output matrix. `gate` holds the fused `[2 * width, dimension]` matrix whose rows are the
 * gate rows, then the up rows. `down` holds the `[dimension, width]` matrix. `keys` and `values` hold
 * the block's cached key rows and value rows, `limit` rows of `groups * head` elements each, where
 * the executor's `attend` reads them.
 *
 * @example
 * ```ts
 * // The first block of an 8-wide decoder with 264 tokens, 2 query heads, 1 key-value head, and a
 * // width of 12, laid out for a limit of 128
 * const block: BlockLayout = {
 * 	attention: 2112,
 * 	projection: 2120,
 * 	output: 2248,
 * 	feedforward: 2312,
 * 	gate: 2320,
 * 	down: 2512,
 * 	keys: 2624,
 * 	values: 3136,
 * }
 * ```
 */
export interface BlockLayout {
	/** Holds the offset of the attention normalization's gain. */
	readonly attention: number
	/** Holds the offset of the fused query, key, and value matrix. */
	readonly projection: number
	/** Holds the offset of the attention output matrix. */
	readonly output: number
	/** Holds the offset of the feed-forward normalization's gain. */
	readonly feedforward: number
	/** Holds the offset of the fused gate and up matrix. */
	readonly gate: number
	/** Holds the offset of the down matrix. */
	readonly down: number
	/** Holds the offset of the cached key rows. */
	readonly keys: number
	/** Holds the offset of the cached value rows. */
	readonly values: number
}

/**
 * Locates every region of the kernel memory a forward reads and writes, for one shape and limit.
 *
 * @remarks
 * The weights sit from element 0: the `[vocabulary, dimension]` embedding, each block as `blocks`
 * locates it, then the final normalization's gain at `norm`. The key-value cache sits at `cache`, and
 * the activations at `activations`. The activation members count from `activations`, `limit` rows
 * each: `projected` holds the fused projection rows the executor's `attend` reads, `attended` the
 * rows it writes, `residual` the residual stream, `normed` the normalized rows and each projection's
 * output, `gated` the gate and up rows, and `product` the gated product rows. `length` is the number
 * of 32-bit elements the memory holds.
 *
 * @example
 * ```ts
 * const layout = computeMemoryLayout(architecture, 128)
 * layout.blocks.length === architecture.layers // true
 * ```
 */
export interface MemoryLayout {
	/** Holds the weights of each decoder block, in layer order. */
	readonly blocks: readonly BlockLayout[]
	/** Holds the element offset of the final normalization's gain. */
	readonly norm: number
	/** Holds the element offset of the key-value cache. */
	readonly cache: number
	/** Holds the element offset of the activations. */
	readonly activations: number
	/** Holds the offset, from the activations, of the fused projection rows. */
	readonly projected: number
	/** Holds the offset, from the activations, of the attention output rows. */
	readonly attended: number
	/** Holds the offset, from the activations, of the residual rows. */
	readonly residual: number
	/** Holds the offset, from the activations, of the normalized rows. */
	readonly normed: number
	/** Holds the offset, from the activations, of the gate and up rows. */
	readonly gated: number
	/** Holds the offset, from the activations, of the gated product rows. */
	readonly product: number
	/** Holds the number of 32-bit elements the memory holds. */
	readonly length: number
}

/**
 * Describes one matrix multiply the executor splits across its threads by weight rows.
 *
 * @remarks
 * `weight` is an element offset into the memory's weights, and `input` and `output` are element
 * offsets into its activations. The multiply reads `count` activation rows of `columns` elements and
 * writes `count` rows of `rows` elements.
 *
 * @example
 * ```ts
 * executor.multiply({ weight: 0, rows: 1536, columns: 576, input: 0, output: 9216, count: 16 })
 * ```
 */
export interface MultiplyCommand {
	/** Holds the element offset of the `[rows, columns]` weight matrix. */
	readonly weight: number
	/** Holds the number of weight rows, which is the output width. */
	readonly rows: number
	/** Holds the number of weight columns, which is the input width. */
	readonly columns: number
	/** Holds the element offset of the input activation rows. */
	readonly input: number
	/** Holds the element offset of the output activation rows. */
	readonly output: number
	/** Holds the number of activation rows. */
	readonly count: number
}

/**
 * Describes one causal attention pass the executor splits across its threads by query head and
 * token.
 *
 * @example
 * ```ts
 * executor.attend({ layer: 0, count: 16, past: 0 })
 * ```
 */
export interface AttendCommand {
	/** Holds the decoder block whose cache the pass reads. */
	readonly layer: number
	/** Holds the number of tokens the pass attends from. */
	readonly count: number
	/** Holds the number of cached tokens before them. */
	readonly past: number
}

/**
 * Describes one SwiGLU gate the executor splits across its threads by element.
 *
 * @remarks
 * `input` and `output` are element offsets into the memory's activations. The gate reads `count`
 * rows of `2 * width` elements, each row's gate values and then its up values, and writes `count`
 * rows of `width` elements: `gate / (1 + exp(-gate)) * up`, in double precision, stored in single
 * precision.
 *
 * @example
 * ```ts
 * executor.gate({ input: 3072, output: 9216, width: 1536, count: 16 })
 * ```
 */
export interface GateCommand {
	/** Holds the element offset of the gate and up activation rows. */
	readonly input: number
	/** Holds the element offset of the gated product rows. */
	readonly output: number
	/** Holds the number of gate values in one row, which is the output width. */
	readonly width: number
	/** Holds the number of activation rows. */
	readonly count: number
}

/**
 * Runs the forward's kernels over one WebAssembly memory, on one thread or across several.
 *
 * @remarks
 * The thread seam. `src/core` ships a one-thread executor and an executor that runs the shared-memory
 * protocol over a `ThreadHostInterface`, which each host face implements. `multiply`, `attend`, and
 * `gate` return once every share has finished, so the forward runs its steps in order. `destroy` releases
 * every thread; a later call rejects or throws with the `DESTROYED` code.
 *
 * @example
 * ```ts
 * await executor.start(context)
 * executor.multiply(command)
 * await executor.destroy()
 * ```
 */
export interface ExecutorInterface {
	/** True if the executor's threads need a shared memory; false otherwise. */
	readonly shared: boolean
	/**
	 * Starts the executor's threads over a context's memory and kernel.
	 *
	 * @param context - The memory, kernel, mode, and shape to run
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	start(context: ExecutorContext, signal?: AbortSignal): Promise<void>
	/**
	 * Runs a matrix multiply, one share of weight rows per thread, and returns when every share is done.
	 *
	 * @param command - The multiply to run
	 */
	multiply(command: MultiplyCommand): void
	/**
	 * Runs a causal attention pass, one share of query heads and tokens per thread, and returns when
	 * every share is done.
	 *
	 * @param command - The attention pass to run
	 */
	attend(command: AttendCommand): void
	/**
	 * Runs a SwiGLU gate, one share of elements per thread, and returns when every share is done.
	 *
	 * @param command - The gate to run
	 */
	gate(command: GateCommand): void
	/** Stops every thread and releases it. */
	destroy(): Promise<void>
}

/**
 * Carries the JavaScript a thread host runs on each of its workers.
 *
 * @remarks
 * `source` is the text of a classic script that imports nothing and declares a top-level
 * `serveThread(setup, post)` function. Each host appends one bootstrap line that calls
 * `serveThread` with the worker's first message, the setup with the worker's `index` and the host's
 * `size` added, and a `post` function that sends a message to the calling thread. The program
 * reports ready by posting `{ ready: true }` and refuses to start by posting
 * `{ error: 'reason' }`; the host reads only that first message. The host runs the text with the
 * caller's own authority: never build a program from untrusted text.
 *
 * @example
 * ```ts
 * const program: ThreadProgram = {
 * 	source: 'function serveThread(setup, post) { post({ ready: true }) }',
 * }
 * ```
 */
export interface ThreadProgram {
	/** Holds the script that declares `serveThread(setup, post)`. */
	readonly source: string
}

/**
 * Carries the structured-cloneable record a thread host sends each worker of a program, whose
 * `control` buffer the threads synchronize through.
 *
 * @remarks
 * The host posts each worker its own copy of the record's own enumerable members with the worker's
 * `index` and the host's `size` added, so every worker can compute its share. A program declares
 * any other member it reads, such as a shared memory or a module, beside `control`.
 *
 * @example
 * ```ts
 * await host.start(program, { control: new SharedArrayBuffer(64) })
 * ```
 */
export interface ThreadSetup {
	/** Holds the control slots the calling thread and the workers synchronize through. */
	readonly control: SharedArrayBuffer
}

/**
 * Carries what a thread executor sends each worker of `KERNEL_PROGRAM`: the executor's context and
 * the control buffer of the shared-memory protocol.
 *
 * @example
 * ```ts
 * await host.start(KERNEL_PROGRAM, { ...context, control: new SharedArrayBuffer(64) })
 * ```
 */
export type ThreadContext = ExecutorContext & ThreadSetup

/**
 * Starts, waits on, and destroys the worker threads of one host.
 *
 * @remarks
 * The host adapter of the thread seam: `src/server` implements it over `node:worker_threads`, and
 * `src/browser` over Web Workers, refusing with the `HOST` code unless `crossOriginIsolated` holds.
 * `start` runs the program its caller names, learn's `KERNEL_PROGRAM` or another package's own, and
 * refuses a malformed program record with the `ARGUMENT` code. `wait` mirrors `Atomics.wait`, and
 * belongs to the host because a page's main thread may not call `Atomics.wait`: the browser host
 * spins on `Atomics.load` instead. A worker that fails after a successful start never crashes the
 * calling thread's process: the host records the first such failure, a wait it interrupts returns
 * early, and that wait and every later one throw with the `THREAD` code, naming the worker in
 * `context.worker`. Destroy the host then.
 *
 * @example
 * ```ts
 * await host.start(program, setup, signal)
 * host.wait(control, 1, 0, 60_000)
 * await host.destroy()
 * ```
 */
export interface ThreadHostInterface {
	/** Holds the number of worker threads the host starts. */
	readonly size: number
	/**
	 * Starts every worker on a program and its setup, and resolves once each reports ready.
	 *
	 * @param program - The program each worker runs
	 * @param setup - The record each worker receives, with its index and the host's size added
	 * @param signal - Cancels the start; it then rejects with the `ABORT` code
	 */
	start(program: ThreadProgram, setup: ThreadSetup, signal?: AbortSignal): Promise<void>
	/**
	 * Blocks the calling thread while `control[index]` holds `value`, for at most `timeout`
	 * milliseconds.
	 *
	 * @remarks
	 * Thrown with the `THREAD` code, naming the worker in `context.worker`, when a worker has failed
	 * after the host started.
	 *
	 * @param control - The control slots
	 * @param index - The slot to watch
	 * @param value - The value the slot holds while the wait continues
	 * @param timeout - The longest wait, in milliseconds
	 */
	wait(control: Int32Array, index: number, value: number, timeout: number): void
	/** Terminates every worker. */
	destroy(): Promise<void>
}

/**
 * Configures a thread host.
 *
 * @remarks
 * `size` is the number of worker threads. Default: one fewer than the host's logical processors,
 * and at least 1. `timeout` is the longest time, in milliseconds, a start waits for every worker to
 * report ready, a positive integer no larger than `MAX_TIMEOUT_MS` of `@orkestrel/timeout`.
 * Default: `THREAD_TIMEOUT`.
 *
 * @example
 * ```ts
 * const options: ThreadHostOptions = { size: 15, timeout: 10_000 }
 * ```
 */
export interface ThreadHostOptions {
	/** Holds the number of worker threads. */
	readonly size?: number
	/** Holds the longest time, in milliseconds, a start waits for every worker to report ready. */
	readonly timeout?: number
}

/**
 * Configures a backbone.
 *
 * @remarks
 * `strict` selects the kernel mode. If `true`, the kernel runs non-relaxed SIMD with an arithmetic
 * exponential, whose bits agree across hosts; if `false`, it runs relaxed SIMD with the host's
 * `Math.exp`. The P2 probe read the strict mode at 1.23 to 1.35 times the fast mode's time on Node
 * 22 and Chromium. Default: `false`. `limit` is
 * the most state tokens one `embed` admits, and it sizes the memory. Default: 128. `signal` cancels
 * the load.
 *
 * @example
 * ```ts
 * const options: BackboneOptions = { strict: true, limit: 128 }
 * ```
 */
export interface BackboneOptions {
	/** If `true`, the kernel runs the strict mode; if `false`, the fast mode. */
	readonly strict?: boolean
	/** Holds the most state tokens one `embed` admits. */
	readonly limit?: number
	/** Cancels the load. */
	readonly signal?: AbortSignal
}

/**
 * Embeds token states with a loaded base file, frozen.
 *
 * @remarks
 * A backbone is created loaded: its creation reads the base through a byte source, digests it, lays
 * its weights into memory, builds its tokenizer, and starts its executor, so a caller never holds an
 * unloaded one. `embed` runs a cold forward over the state's tokens alone, stops after `depth`
 * decoder blocks, applies the final normalization, and mean-pools the tokens into one feature of
 * `architecture.dimension` elements. It refuses a state above `limit` or a depth past
 * `architecture.layers` with the `ARGUMENT` code. `destroy` releases the executor's threads.
 *
 * @example
 * ```ts
 * const feature = await backbone.embed(backbone.tokenizer.encode('Refund my order'), 18)
 * feature.length // 576
 * await backbone.destroy()
 * ```
 */
export interface BackboneInterface {
	/** Holds the decoder's shape. */
	readonly architecture: Architecture
	/** Holds the digest of the base file. */
	readonly digest: Digest
	/** Holds the tokenizer the base file defines. */
	readonly tokenizer: TokenizerInterface
	/** True if the kernel runs the strict mode; false otherwise. */
	readonly strict: boolean
	/** Holds the most state tokens one `embed` admits. */
	readonly limit: number
	/**
	 * Embeds one state at a feature depth.
	 *
	 * @param tokens - The state's token ids, at most `limit`
	 * @param depth - The number of decoder blocks to run, from 1 to `architecture.layers`
	 * @param signal - Cancels the forward; it then rejects with the `ABORT` code
	 * @returns A fresh feature of `architecture.dimension` elements
	 */
	embed(tokens: readonly number[], depth: number, signal?: AbortSignal): Promise<Float32Array>
	/** Releases the executor's threads and the memory. */
	destroy(): Promise<void>
}

/**
 * Carries the parameters of a linear head over standardized features.
 *
 * @remarks
 * `matrix` holds one row of `width` weights per label, in label order, and `bias` one value per
 * label. `mean` and `scale` hold one value per feature element: the head reads element `c` of a
 * feature as `(feature[c] - mean[c]) / scale[c]`. A head file stores them as the `HEAD_TENSORS`
 * tensors, in F32.
 *
 * @example
 * ```ts
 * const weights: HeadWeights = {
 * 	matrix: Float32Array.of(1, 0, 0, 1),
 * 	bias: Float32Array.of(0, 0),
 * 	mean: Float32Array.of(0, 0),
 * 	scale: Float32Array.of(1, 1),
 * }
 * ```
 */
export interface HeadWeights {
	/** Holds the `[labels, width]` weight matrix, row-major. */
	readonly matrix: Float32Array
	/** Holds the bias of each label. */
	readonly bias: Float32Array
	/** Holds the mean subtracted from each feature element. */
	readonly mean: Float32Array
	/** Holds the positive scale each centered feature element is divided by. */
	readonly scale: Float32Array
}

/**
 * Turns a backbone feature into a calibrated distribution over its labels.
 *
 * @remarks
 * A head is read from a head file whose record binds it to its base by digest. Its creation refuses a
 * head whose base digest, depth, or feature width does not fit the backbone with the `BINDING` code.
 *
 * @example
 * ```ts
 * const probabilities = head.predict(await backbone.embed(tokens, head.record.depth))
 * probabilities.length === head.record.labels.length // true
 * ```
 */
export interface HeadInterface {
	/** Holds the digest of the head file. */
	readonly digest: Digest
	/** Holds the head file's `orkestrel.*` record. */
	readonly record: HeadRecord
	/**
	 * Predicts the calibrated distribution over the head's labels.
	 *
	 * @param feature - A feature the backbone pooled at the record's depth
	 * @returns The probability of each label, in label order, summing to 1
	 */
	predict(feature: Float32Array): readonly number[]
}

/**
 * Configures a learn judge: its identity, the backbone it embeds states with, and the heads that
 * answer its questions.
 *
 * @remarks
 * The judge binds each question to the head whose record's `signature` is the digest of the
 * question's content, never to the id the request keys it by. `id` defaults to a random UUID, and
 * `name` defaults to `'learn'`.
 *
 * @example
 * ```ts
 * const options: LearnJudgeOptions = { backbone, heads: [category, correction] }
 * ```
 */
export interface LearnJudgeOptions {
	/** Holds the judge's trace id. */
	readonly id?: string
	/** Holds the judge's display name. */
	readonly name?: string
	/** Holds the backbone that embeds each state. */
	readonly backbone: BackboneInterface
	/** Holds the heads that answer the judge's questions. */
	readonly heads: readonly HeadInterface[]
}
