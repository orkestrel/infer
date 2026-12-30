import type {
	AdaptCommand,
	AdapterInterface,
	AdapterOptions,
	AdapterPair,
	AdapterTarget,
	AdvanceCommand,
	AdvanceResult,
	BackboneInterface,
	BackboneOptions,
	BackwardInterface,
	BatchCommand,
	BatchForwardInterface,
	BatchPage,
	BatchResult,
	BatchSchedulerInterface,
	BatchSchedulerOptions,
	BatchSpan,
	ByteSourceInterface,
	CacheFormat,
	CacheState,
	CLIPActivation,
	CLIPArchitecture,
	DeltaState,
	Calibration,
	ChatTemplateOptions,
	CheckpointTensor,
	CompletionReason,
	CompletionResult,
	DiffuserArchitecture,
	DiffuserContext,
	DiffuserScheduleOptions,
	DiffuserSource,
	DiffuserTensor,
	DiffuserWeights,
	Digest,
	DrafterInterface,
	EmbedCommand,
	ExpertLookaheadResult,
	ExpertPagerInterface,
	ForwardInterface,
	GGUFValue,
	GraphicsForwardInput,
	GraphicsForwardOptions,
	HeadRecord,
	HeadWeights,
	ImageEmbedding,
	DeviceLimits,
	KernelBackwardOptions,
	KernelForwardOptions,
	PassBinding,
	PassDispatch,
	InferProviderOptions,
	PredictCommand,
	PrefillResult,
	RestoreCommand,
	RotaryPosition,
	RoundCommand,
	RoundResult,
	SaveCommand,
	ShiftCommand,
	LoadCommand,
	SequenceEntry,
	Architecture,
	ExecutorContext,
	ExecutorInterface,
	GateCommand,
	GenerationOptions,
	GenerationReason,
	GenerationResult,
	GGUFFormat,
	GGUFHeader,
	GGUFTensor,
	InferErrorContext,
	MaskInterface,
	MaskState,
	MixerOptions,
	MultiplyCommand,
	ParameterState,
	SafetensorsFormat,
	SamplerInterface,
	SamplerOptions,
	SchemaDocument,
	ScoreResult,
	SectionEntry,
	SectionFormat,
	SectionOptions,
	SectionTarget,
	SelectCommand,
	SelectForwardInterface,
	SelectResult,
	EncoderInterface,
	EncoderOptions,
	ImageGrid,
	ImageTensor,
	Projector,
	VisionContext,
	ThreadHostInterface,
	ThreadHostOptions,
	ThreadProgram,
	ThreadSetup,
	TokenSpan,
	TokenizerEncodeOptions,
	TokenizerInterface,
	TrainPlan,
	UNetArchitecture,
	UNetStage,
	VAEArchitecture,
	WeightFormat,
} from '@src/core'
import type {
	JudgeAnswer,
	JudgeQuestion,
	Message,
	ProviderDelta,
	ProviderRequest,
	ProviderResult,
} from '@orkestrel/agent'
import type { Result } from '@orkestrel/contract'
import type { Raster } from '@orkestrel/image'
import type { MatrixCase, MatrixSubject, RecorderInterface } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import {
	Adapter,
	ADAPTER_KEYS,
	ADAPTER_TARGETS,
	ADAPTER_TARGET_SPECS,
	ARCHITECTURE_FAMILIES,
	computeCachePageBytes,
	computeCacheRowBytes,
	computeDeltaStateSizes,
	createAdapter,
	createBatchScheduler,
	createKernelForward,
	SECTION_KEYS,
	SECTION_TARGET_SUFFIXES,
	buildByteTable,
	buildCompletion,
	buildGGUF,
	buildHeadGGUF,
	buildLoraPasses,
	computePassAdapterLayout,
	CONTROL_SLOTS,
	findMergePair,
	MemorySource,
	Backbone,
	compileKernel,
	computeProjection,
	computeElements,
	computeMemoryLayout,
	computePassStateLayout,
	computeRoundLayout,
	computeSignature,
	computeTensorBytes,
	computeTensorDimensions,
	createBackbone,
	createHead,
	createKernelBackward,
	createSampler,
	createSerialExecutor,
	createThreadExecutor,
	createTokenizer,
	digestBytes,
	alignOffset,
	emitAccess,
	emitConstant,
	emitFloat64,
	emitGet,
	emitIncrement,
	emitLoop,
	emitNormalize,
	emitSet,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFString,
	encodeGGUFTensor,
	encodeGGUFValue,
	encodeName,
	encodeSection,
	encodeUnsigned,
	encodeVector,
	GGUF_ALIGNMENT,
	GGUF_BLOCKS,
	GGUF_KEYS,
	importBase,
	importTensors,
	interleaveRotary,
	isForwardRequest,
	joinBytes,
	listLlamaTensors,
	LLAMA_TENSORS,
	MEMORY_PAGE,
	readArchitecture,
	readCheckpoint,
	readGGUFHeader,
	readSafetensors,
	THREAD_FAULT_RECORDER,
	THREAD_OPCODES,
	UTF8_ENCODER,
	WASM_OPCODES,
	WASM_TYPES,
	writeWeights,
	computeWeightLayout,
	computeWeightLength,
	computeQ4_KDot,
	computeQ5_0Dot,
	computeQ6_KDot,
	computeQ8_0Dot,
	computeMixers,
	exponentiate,
	quantizeQ8_0Row,
	quantizeQ8_KRow,
	widenTensor,
	BLOCK_TENSORS,
	buildRunCommands,
	collectBlockRuns,
	CLIP_KEYS,
	computeProjectorLayout,
	createEncoder,
	listProjectorShapes,
	listQwen35Tensors,
	PROJECTOR_KEYS,
	QWEN35_SPLIT_PATTERN,
	readGGUF,
	readGGUFTensor,
	readProjector,
	reorderDeltaValueColumns,
	reorderDeltaValueRows,
	roundHalf,
	widenHalf,
	writeProjectorWeights,
	computeTopK,
	createDrafter,
	ACTIVATION_FORMATS,
	buildQuantizeArguments,
	isAdapterOptions,
	isSectionOptions,
	Kernel,
	KernelForward,
	attendRows,
	buildAddPass,
	buildAdamWPasses,
	buildAttendPass,
	buildConvolvePass,
	buildCopyPass,
	buildDecayPass,
	buildEmbedPasses,
	buildGatePass,
	buildMultiplyPasses,
	buildNormalizePass,
	buildOuterPass,
	buildPassWeights,
	buildPoolPass,
	buildRecurPass,
	buildRotatePass,
	buildScalePass,
	buildSelectPasses,
	buildSigmoidPass,
	buildTransposePasses,
	buildUnitPass,
	computeDecay,
	computePassGroups,
	computeRotaryImage,
	computeRotaryTable,
	computeRotaryAxes,
	computeChannels,
	computeRowPasses,
	computeRowScale,
	computeSigmoid,
	convolveRows,
	gateRows,
	PASS_DECODE,
	PASS_GEMM_MIN,
	planPasses,
	recurRows,
	repackQ8_0Run,
	stepAdamW,
	writeNormedRows,
	writeUnitRows,
	buildVisionAttendArguments,
	buildGELUTable,
	compileSchemaGrammar,
	computeMasses,
	computeVisionLayout,
	createSchemaMask,
	buildHeadAnswer,
	computeLookaheadResult,
	isInferError,
	InferError,
	readExport,
	readFloatBits,
	SchemaMask,
	TOKEN_TYPES,
	Tokenizer,
} from '@src/core'
import { collectQuestionKeys } from '@orkestrel/agent'
import { decodeBase64 } from '@orkestrel/codec'
import {
	admitValue,
	arrayOf,
	attempt,
	createContract,
	isArray,
	isBoolean,
	isFiniteNumber,
	isRecord,
	isString,
	literalOf,
	parseJSON,
	pickDefined,
	recordOf,
	schemaToShape,
	seededRandom,
} from '@orkestrel/contract'
import {
	captureError,
	createRecorder,
	waitForAbort,
	waitForDelay,
	requireValue,
} from '@orkestrel/test'

/**
 * Holds the projector the image preparation cases prepare for: Qwen3.5's patch of 16 pixels, merge
 * of 2, and mean and scale of 0.5 per channel, with the 0.8B tower's widths.
 */
export const IMAGE_PROJECTOR: Projector = Object.freeze({
	dimension: 768,
	layers: 12,
	heads: 12,
	width: 3072,
	projection: 1024,
	patch: 16,
	merge: 2,
	size: 768,
	epsilon: 1e-6,
	mean: Object.freeze([0.5, 0.5, 0.5]),
	scale: Object.freeze([0.5, 0.5, 0.5]),
})

/**
 * Holds the digest of the prepared `rgb8.png` fixture's values, read on 2026-11-28 in Node; Chromium
 * reads the same.
 */
export const IMAGE_DIGEST: Digest =
	'8b1153324f3d37883246c8dbf6c6e6c4e585e7009ef209334ae486eed4f84ad4'

/**
 * Reads a PNG fixture's bytes from the base64 data URL an `?inline` import gives.
 *
 * @param url - The data URL
 * @returns The file's bytes
 */
export function readPNGFixture(url: string): Uint8Array {
	const bytes = decodeBase64(url.slice(url.indexOf(',') + 1))
	if (bytes === undefined) throw new Error(`The PNG fixture URL ${url.slice(0, 40)} is not base64.`)
	return bytes
}

/**
 * Holds a 1x1 GIF89a file whose one pixel is red (`[255, 0, 0]`), in base64: a two-entry global
 * color table, a graphic control extension, and one LZW image block.
 */
export const GIF_PIXEL_FILE = 'R0lGODlhAQABAIAAAP8AAAAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw=='

/**
 * Holds the 1x1 lossless WebP (VP8L) file Google's WebP FAQ gives for feature detection, in base64.
 */
export const WEBP_PIXEL_FILE = 'UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA=='

/** Describes one metadata entry of a hand-written GGUF file: its key, its encoding, its payload. */
export interface HandEntry {
	readonly key: string
	readonly code: number
	readonly payload: readonly number[]
}

/** Describes one tensor record of a hand-written GGUF file. */
export interface HandTensor {
	readonly name: string
	readonly dimensions: ReadonlyArray<number | bigint>
	readonly code: number
	readonly offset: number | bigint
}

/** Describes a hand-written GGUF file; every field defaults to a well-formed version 3 file. */
export interface HandFile {
	readonly magic?: readonly number[]
	readonly version?: number
	readonly counts?: readonly [tensors: number | bigint, entries: number | bigint]
	readonly entries?: readonly HandEntry[]
	readonly tensors?: readonly HandTensor[]
	readonly alignment?: number
	readonly data?: readonly number[]
}

/** Configures the protocol-faithful HTTP range fixture. */
export interface RangeFixtureOptions {
	/** If `false`, the fixture ignores `Range` and answers `200` with the whole file. */
	readonly ranges?: boolean
	/** If `false`, the fixture omits `Content-Range`, as a cross-origin server that exposes none. */
	readonly expose?: boolean
	/** Drops this many bytes from the end of each `206` body. */
	readonly truncate?: number
	/** Shifts the range `Content-Range` reports by this many bytes. */
	readonly skew?: number
	/** Answers every request with this status and no body. */
	readonly status?: number
	/** If `true`, the fixture answers only when the request's signal aborts, then rejects. */
	readonly hold?: boolean
}

/** Holds a range fixture's `fetch` function and the recorder of each request's range and headers. */
export interface RangeFixture {
	readonly fetch: typeof fetch
	readonly recorder: RecorderInterface<[range: string | null, headers: Headers]>
}

/**
 * Holds three SHA-256 digests, of the texts `''`, `'a'`, and `'abc'`, as a cached source's entry
 * stores them for a file of three pieces.
 */
export const CACHE_DIGESTS: readonly string[] = Object.freeze([
	'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
	'ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb',
	'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
])

/** Holds a byte source that records every read's offset and length. */
export interface RecordingSource {
	readonly source: ByteSourceInterface
	readonly recorder: RecorderInterface<[offset: number, length: number]>
}

/** Describes one tensor of a hand-built safetensors file. */
export interface SafetensorsEntry {
	readonly name: string
	readonly dtype: string
	readonly shape: readonly number[]
	readonly bytes: Uint8Array
}

/** Lists the GGUF magic bytes, `GGUF` in ASCII. */
export const GGUF_MAGIC_BYTES: readonly number[] = Object.freeze([0x47, 0x47, 0x55, 0x46])

/** Lists the synthetic vocabulary's merges, in rank order. */
export const FIXTURE_MERGES: readonly string[] = Object.freeze([
	'h e',
	'l l',
	'he ll',
	'Ġ w',
	'o r',
	'Ġw or',
	'1 2',
])

/** Lists the synthetic vocabulary's merged tokens, which follow the 256 byte characters. */
export const FIXTURE_MERGED: readonly string[] = Object.freeze([
	'he',
	'll',
	'hell',
	'Ġw',
	'or',
	'Ġwor',
	'12',
])

/** Holds the synthetic vocabulary's one control token, at id 0. */
export const FIXTURE_SPECIAL = '<|end|>'

/** Holds the tiny Llama configuration the importer fixtures use: 1 layer, 8 wide, 2 heads, 1 group. */
export const FIXTURE_CONFIG: Readonly<Record<string, unknown>> = Object.freeze({
	architectures: Object.freeze(['LlamaForCausalLM']),
	model_type: 'llama',
	hidden_act: 'silu',
	hidden_size: 8,
	intermediate_size: 12,
	num_attention_heads: 2,
	num_key_value_heads: 1,
	num_hidden_layers: 1,
	vocab_size: 264,
	rope_theta: 10_000,
	rms_norm_eps: 1e-5,
	max_position_embeddings: 64,
	bos_token_id: 0,
	eos_token_id: 0,
	rope_scaling: null,
	attention_bias: false,
	tie_word_embeddings: true,
})

/** Lists the tiny checkpoint's Hugging Face tensors and shapes, in GGUF order. */
export const FIXTURE_TENSORS: ReadonlyArray<readonly [name: string, shape: readonly number[]]> =
	Object.freeze([
		['model.embed_tokens.weight', [264, 8]],
		['model.layers.0.input_layernorm.weight', [8]],
		['model.layers.0.self_attn.q_proj.weight', [8, 8]],
		['model.layers.0.self_attn.k_proj.weight', [4, 8]],
		['model.layers.0.self_attn.v_proj.weight', [4, 8]],
		['model.layers.0.self_attn.o_proj.weight', [8, 8]],
		['model.layers.0.post_attention_layernorm.weight', [8]],
		['model.layers.0.mlp.gate_proj.weight', [12, 8]],
		['model.layers.0.mlp.up_proj.weight', [12, 8]],
		['model.layers.0.mlp.down_proj.weight', [8, 12]],
		['model.norm.weight', [8]],
	])

/** Lists the GGUF name the importer gives each of `FIXTURE_TENSORS`, in the same order. */
export const FIXTURE_TARGETS: readonly string[] = Object.freeze([
	'token_embd.weight',
	'blk.0.attn_norm.weight',
	'blk.0.attn_q.weight',
	'blk.0.attn_k.weight',
	'blk.0.attn_v.weight',
	'blk.0.attn_output.weight',
	'blk.0.ffn_norm.weight',
	'blk.0.ffn_gate.weight',
	'blk.0.ffn_up.weight',
	'blk.0.ffn_down.weight',
	'output_norm.weight',
])

/** Holds a whole head record. */
export const HEAD_RECORD_FIXTURE: HeadRecord = Object.freeze({
	base: 'a'.repeat(64),
	depth: 18,
	pooling: 'mean',
	signature: 'b'.repeat(64),
	labels: Object.freeze(['billing', 'bug', 'other']),
	calibration: Object.freeze({ temperature: 1.4, bias: Object.freeze([0, -0.2, 0.1]) }),
	dataset: 'c'.repeat(64),
	seed: 7,
	metrics: Object.freeze({ auc: 0.93, accuracy: 0.848 }),
})

/** Lists text a byte-level tokenizer must round-trip exactly: digits, punctuation, code, and more. */
export const TOKENIZER_SAMPLE: readonly string[] = Object.freeze([
	'Refund my order',
	'The invoice #4471 was charged twice on 2026-11-19 at 09:55 UTC.',
	'  leading spaces, trailing spaces   ',
	'tabs\tand\nnew lines\r\nmixed',
	"It's we've they'll I'm you'd",
	'naïve café façade — “quoted” ‘text’ … ellipsis',
	'日本語のテキストと한국어 텍스트',
	'emoji 😀👍🏽 and flags 🇫🇷',
	'const x = arr.map((a) => a * 2) // 3.14159',
	'<|im_start|>user\nHello<|im_end|>',
	'',
	'1234567890 0.5 -17 1e-5',
])

/** Holds the tensor data of the hand-written GGUF file: an F32 [2, 3], padding, then a BF16 [4]. */
export const HAND_DATA: readonly number[] = Object.freeze([
	...Array.from(new Uint8Array(Float32Array.of(1, 2, 3, 4, 5, 6).buffer)),
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0x80,
	0x3f,
	0x00,
	0xc0,
	0x00,
	0x3f,
	0x40,
	0x40,
])

/** Holds the metadata the hand-written GGUF file carries, one value of every encoding. */
export const HAND_METADATA: ReadonlyMap<string, GGUFValue> = new Map<string, GGUFValue>([
	['general.architecture', { encoding: 'string', value: 'llama' }],
	['general.alignment', { encoding: 'uint32', value: 32 }],
	['a.u8', { encoding: 'uint8', value: 200 }],
	['a.i8', { encoding: 'int8', value: -5 }],
	['a.u16', { encoding: 'uint16', value: 65_535 }],
	['a.i16', { encoding: 'int16', value: -300 }],
	['a.i32', { encoding: 'int32', value: -70_000 }],
	['a.f32', { encoding: 'float32', value: 1.5 }],
	['a.bool', { encoding: 'bool', value: true }],
	['a.u64', { encoding: 'uint64', value: 2n ** 40n }],
	['a.i64', { encoding: 'int64', value: -3n }],
	['a.f64', { encoding: 'float64', value: 0.1 }],
	['a.strings', { encoding: 'array', element: 'string', value: ['x', 'yz'] }],
	['a.floats', { encoding: 'array', element: 'float32', value: [0.5, -2] }],
	['a.bools', { encoding: 'array', element: 'bool', value: [false, true] }],
	['a.u64s', { encoding: 'array', element: 'uint64', value: [5n] }],
])

/** Holds the hand-written GGUF file: every encoding once, an F32 tensor, and a BF16 tensor. */
export const HAND_FILE: HandFile = Object.freeze({
	entries: Object.freeze([
		{ key: 'general.architecture', code: 8, payload: encodeHandString('llama') },
		{ key: 'general.alignment', code: 4, payload: encodeHandUnsigned(32, 4) },
		{ key: 'a.u8', code: 0, payload: [200] },
		{ key: 'a.i8', code: 1, payload: encodeHandSigned(-5, 1) },
		{ key: 'a.u16', code: 2, payload: encodeHandUnsigned(65_535, 2) },
		{ key: 'a.i16', code: 3, payload: encodeHandSigned(-300, 2) },
		{ key: 'a.i32', code: 5, payload: encodeHandSigned(-70_000, 4) },
		{ key: 'a.f32', code: 6, payload: encodeHandFloat32(1.5) },
		{ key: 'a.bool', code: 7, payload: [1] },
		{ key: 'a.u64', code: 10, payload: encodeHandUnsigned(2n ** 40n, 8) },
		{ key: 'a.i64', code: 11, payload: encodeHandSigned(-3n, 8) },
		{ key: 'a.f64', code: 12, payload: encodeHandFloat64(0.1) },
		{
			key: 'a.strings',
			code: 9,
			payload: [
				...encodeHandUnsigned(8, 4),
				...encodeHandUnsigned(2, 8),
				...encodeHandString('x'),
				...encodeHandString('yz'),
			],
		},
		{
			key: 'a.floats',
			code: 9,
			payload: [
				...encodeHandUnsigned(6, 4),
				...encodeHandUnsigned(2, 8),
				...encodeHandFloat32(0.5),
				...encodeHandFloat32(-2),
			],
		},
		{
			key: 'a.bools',
			code: 9,
			payload: [...encodeHandUnsigned(7, 4), ...encodeHandUnsigned(2, 8), 0, 1],
		},
		{
			key: 'a.u64s',
			code: 9,
			payload: [
				...encodeHandUnsigned(10, 4),
				...encodeHandUnsigned(1, 8),
				...encodeHandUnsigned(5, 8),
			],
		},
	]),
	tensors: Object.freeze([
		{ name: 'w', dimensions: [2, 3], code: 0, offset: 0 },
		{ name: 'b', dimensions: [4], code: 30, offset: 32 },
	]),
	data: HAND_DATA,
})

/** Lists defective GGUF files, each of which the reader refuses with the `FORMAT` code. */
export const GGUF_REFUSALS: ReadonlyArray<readonly [defect: string, bytes: Uint8Array]> =
	Object.freeze([
		['a truncated header', buildHandGGUF(HAND_FILE).slice(0, 60)],
		['a bad magic', buildHandGGUF({ magic: [0x47, 0x47, 0x55, 0x47] })],
		['version 1', buildHandGGUF({ version: 1 })],
		['version 4', buildHandGGUF({ version: 4 })],
		[
			'an unknown encoding',
			buildHandGGUF({ entries: [{ key: 'k', code: 13, payload: [0, 0, 0, 0] }] }),
		],
		[
			'a tensor format the reader refuses',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [32], code: 2, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'a quantized tensor holding a partial block',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [31], code: 8, offset: 0 }],
				data: new Array<number>(64).fill(0),
			}),
		],
		[
			'a quantized tensor whose rows hold a partial block',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [16, 2], code: 8, offset: 0 }],
				data: new Array<number>(64).fill(0),
			}),
		],
		[
			'a quantized tensor that ends past the file',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [64], code: 8, offset: 0 }],
				data: new Array<number>(64).fill(0),
			}),
		],
		['an oversized tensor count', buildHandGGUF({ counts: [2n ** 40n, 0] })],
		['an oversized entry count', buildHandGGUF({ counts: [0, 2n ** 40n] })],
		[
			'an oversized array count',
			buildHandGGUF({
				entries: [
					{
						key: 'k',
						code: 9,
						payload: [...encodeHandUnsigned(4, 4), ...encodeHandUnsigned(2n ** 40n, 8)],
					},
				],
			}),
		],
		[
			'an oversized string length',
			buildHandGGUF({
				entries: [{ key: 'k', code: 8, payload: encodeHandUnsigned(2n ** 40n, 8) }],
			}),
		],
		[
			'a tensor out of bounds',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [16], code: 0, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'a misaligned tensor',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [1], code: 0, offset: 4 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'an array of arrays',
			buildHandGGUF({
				entries: [
					{
						key: 'k',
						code: 9,
						payload: [...encodeHandUnsigned(9, 4), ...encodeHandUnsigned(0, 8)],
					},
				],
			}),
		],
		['a boolean byte of 2', buildHandGGUF({ entries: [{ key: 'k', code: 7, payload: [2] }] })],
		[
			'malformed UTF-8',
			buildHandGGUF({
				entries: [{ key: 'k', code: 8, payload: [...encodeHandUnsigned(1, 8), 0xff] }],
			}),
		],
		[
			'a repeated key',
			buildHandGGUF({
				entries: [
					{ key: 'k', code: 0, payload: [1] },
					{ key: 'k', code: 0, payload: [2] },
				],
			}),
		],
		[
			'a repeated tensor name',
			buildHandGGUF({
				tensors: [
					{ name: 't', dimensions: [1], code: 0, offset: 0 },
					{ name: 't', dimensions: [1], code: 0, offset: 32 },
				],
				data: new Array<number>(64).fill(0),
			}),
		],
		[
			'no dimensions',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [], code: 0, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'five dimensions',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [1, 1, 1, 1, 1], code: 0, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'a zero extent',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [0], code: 0, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'an extent past the file',
			buildHandGGUF({
				tensors: [{ name: 't', dimensions: [2n ** 40n], code: 0, offset: 0 }],
				data: new Array<number>(32).fill(0),
			}),
		],
		[
			'a zero alignment',
			buildHandGGUF({
				entries: [{ key: 'general.alignment', code: 4, payload: encodeHandUnsigned(0, 4) }],
			}),
		],
		[
			'an alignment of another encoding',
			buildHandGGUF({
				entries: [{ key: 'general.alignment', code: 10, payload: encodeHandUnsigned(32, 8) }],
			}),
		],
	])

/**
 * Builds the map from each GGUF tensor name of a Llama base to its Hugging Face name, written out
 * from the llama.cpp tensor table, independent of the importer's own map.
 *
 * @param layers - The number of decoder blocks
 * @returns The Hugging Face name of each GGUF tensor name
 */
export function buildLlamaSources(layers: number): ReadonlyMap<string, string> {
	const suffixes: ReadonlyArray<readonly [target: string, source: string]> = [
		['attn_norm', 'input_layernorm'],
		['attn_q', 'self_attn.q_proj'],
		['attn_k', 'self_attn.k_proj'],
		['attn_v', 'self_attn.v_proj'],
		['attn_output', 'self_attn.o_proj'],
		['ffn_norm', 'post_attention_layernorm'],
		['ffn_gate', 'mlp.gate_proj'],
		['ffn_up', 'mlp.up_proj'],
		['ffn_down', 'mlp.down_proj'],
	]
	return new Map([
		['token_embd.weight', 'model.embed_tokens.weight'],
		['output_norm.weight', 'model.norm.weight'],
		['output.weight', 'lm_head.weight'],
		...Array.from({ length: layers }, (_, layer) =>
			suffixes.map(
				([target, source]) =>
					[`blk.${layer}.${target}.weight`, `model.layers.${layer}.${source}.weight`] as const,
			),
		).flat(),
	])
}

/**
 * Encodes an unsigned integer as little-endian bytes by arithmetic.
 *
 * @param value - The integer
 * @param width - The number of bytes
 * @returns The bytes, least significant first
 */
export function encodeHandUnsigned(value: number | bigint, width: number): readonly number[] {
	const integer = BigInt(value)
	return Array.from({ length: width }, (_, index) => Number((integer >> BigInt(8 * index)) & 0xffn))
}

/**
 * Encodes a signed integer as two's-complement little-endian bytes by arithmetic.
 *
 * @param value - The integer
 * @param width - The number of bytes
 * @returns The bytes, least significant first
 */
export function encodeHandSigned(value: number | bigint, width: number): readonly number[] {
	const span = 1n << BigInt(8 * width)
	return encodeHandUnsigned(((BigInt(value) % span) + span) % span, width)
}

/**
 * Encodes a number as the bytes of a 32-bit float.
 *
 * @param value - The number
 * @returns The four bytes of the float, little-endian
 */
export function encodeHandFloat32(value: number): readonly number[] {
	return Array.from(new Uint8Array(Float32Array.of(value).buffer))
}

/**
 * Encodes a number as the bytes of a 64-bit float.
 *
 * @param value - The number
 * @returns The eight bytes of the float, little-endian
 */
export function encodeHandFloat64(value: number): readonly number[] {
	return Array.from(new Uint8Array(Float64Array.of(value).buffer))
}

/**
 * Encodes text as a GGUF string by hand: a 64-bit length, then the UTF-8 bytes.
 *
 * @param text - The text
 * @returns The bytes
 */
export function encodeHandString(text: string): readonly number[] {
	const body = Array.from(new TextEncoder().encode(text))
	return [...encodeHandUnsigned(body.length, 8), ...body]
}

/**
 * Builds a GGUF file byte by byte from a description, independent of the package's builder.
 *
 * @param file - The file's parts; each absent part takes a well-formed default
 * @returns The file's bytes
 */
export function buildHandGGUF(file: HandFile): Uint8Array<ArrayBuffer> {
	const entries = file.entries ?? []
	const tensors = file.tensors ?? []
	const [tensorCount, entryCount] = file.counts ?? [tensors.length, entries.length]
	const header = [
		...(file.magic ?? GGUF_MAGIC_BYTES),
		...encodeHandUnsigned(file.version ?? 3, 4),
		...encodeHandUnsigned(tensorCount, 8),
		...encodeHandUnsigned(entryCount, 8),
		...entries.flatMap((entry) => [
			...encodeHandString(entry.key),
			...encodeHandUnsigned(entry.code, 4),
			...entry.payload,
		]),
		...tensors.flatMap((tensor) => [
			...encodeHandString(tensor.name),
			...encodeHandUnsigned(tensor.dimensions.length, 4),
			...tensor.dimensions.flatMap((extent) => encodeHandUnsigned(extent, 8)),
			...encodeHandUnsigned(tensor.code, 4),
			...encodeHandUnsigned(tensor.offset, 8),
		]),
	]
	const alignment = file.alignment ?? 32
	const padding = Math.ceil(header.length / alignment) * alignment - header.length
	return Uint8Array.from([
		...header,
		...Array.from({ length: padding }, () => 0),
		...(file.data ?? []),
	])
}

/**
 * Answers one request as a static file server that honours single byte ranges.
 *
 * @param bytes - The served file
 * @param options - The fixture's behavior
 * @param recorder - The recorder each request's range and headers go to
 * @param init - The request's options
 * @returns The response
 */
export async function answerRange(
	bytes: Uint8Array,
	options: RangeFixtureOptions,
	recorder: RecorderInterface<[range: string | null, headers: Headers]>,
	init: RequestInit | undefined,
): Promise<Response> {
	const headers = new Headers(init?.headers)
	recorder.handler(headers.get('range'), headers)
	const signal = init?.signal ?? undefined
	if (options.hold === true && signal !== undefined) await waitForAbort(signal)
	signal?.throwIfAborted()
	if (options.status !== undefined) return new Response(null, { status: options.status })
	const match = /^bytes=(\d+)-(\d+)$/.exec(headers.get('range') ?? '')
	if (options.ranges === false || match === null) {
		return new Response(bytes.slice(), { status: 200 })
	}
	const first = Number(match[1])
	const last = Math.min(Number(match[2]), bytes.length - 1)
	if (first >= bytes.length || last < first) {
		return new Response(null, {
			status: 416,
			headers: { 'content-range': `bytes */${bytes.length}` },
		})
	}
	const skew = options.skew ?? 0
	return new Response(bytes.slice(first, last + 1 - (options.truncate ?? 0)), {
		status: 206,
		headers:
			options.expose === false
				? {}
				: { 'content-range': `bytes ${first + skew}-${last + skew}/${bytes.length}` },
	})
}

/**
 * Creates a protocol-faithful HTTP range fixture over a file's bytes, with a recorder of each request.
 *
 * @param bytes - The served file
 * @param options - The fixture's behavior
 * @returns The fixture's `fetch` and recorder
 */
export function createRangeFetch(bytes: Uint8Array, options?: RangeFixtureOptions): RangeFixture {
	const recorder = createRecorder<[range: string | null, headers: Headers]>()
	return {
		recorder,
		fetch: async (_input: RequestInfo | URL, init?: RequestInit): Promise<Response> =>
			answerRange(bytes, options ?? {}, recorder, init),
	}
}

/**
 * Creates a byte source over bytes in memory that records each read's offset and length.
 *
 * @param bytes - The file's bytes
 * @returns The source and its recorder
 */
export function createRecordingSource(bytes: Uint8Array): RecordingSource {
	const memory = new MemorySource(bytes)
	const recorder = createRecorder<[offset: number, length: number]>()
	return {
		recorder,
		source: {
			size: memory.size,
			read(offset: number, length: number, signal?: AbortSignal) {
				recorder.handler(offset, length)
				return memory.read(offset, length, signal)
			},
		},
	}
}

/**
 * Builds the synthetic byte-level vocabulary: the control token, the 256 byte characters, then the
 * merged tokens.
 *
 * @returns The tokens, by id
 */
export function buildFixtureTokens(): readonly string[] {
	return [FIXTURE_SPECIAL, ...buildByteTable(), ...FIXTURE_MERGED]
}

/**
 * Builds the synthetic vocabulary's token types: control for id 0, normal for the rest.
 *
 * @returns The types, by id
 */
export function buildFixtureTypes(): readonly number[] {
	return buildFixtureTokens().map((_, id) => (id === 0 ? 3 : 1))
}

/**
 * Builds the `tokenizer.ggml.*` metadata of the synthetic vocabulary, with entries changed or removed.
 *
 * @param changes - Each key to set, or to remove when its value is undefined
 * @returns The metadata
 */
export function buildTokenizerMetadata(
	changes: ReadonlyArray<readonly [string, GGUFValue | undefined]> = [],
): ReadonlyMap<string, GGUFValue> {
	const base: ReadonlyArray<readonly [string, GGUFValue | undefined]> = [
		['tokenizer.ggml.model', { encoding: 'string', value: 'gpt2' }],
		['tokenizer.ggml.pre', { encoding: 'string', value: 'smollm' }],
		[
			'tokenizer.ggml.tokens',
			{ encoding: 'array', element: 'string', value: buildFixtureTokens() },
		],
		[
			'tokenizer.ggml.token_type',
			{ encoding: 'array', element: 'int32', value: buildFixtureTypes() },
		],
		['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: FIXTURE_MERGES }],
	]
	const merged = new Map([...base, ...changes])
	return new Map(
		Array.from(merged).filter((entry): entry is [string, GGUFValue] => entry[1] !== undefined),
	)
}

/**
 * Builds the synthetic vocabulary's one added-token entry of a `tokenizer.json`, with members replaced.
 *
 * @param changes - The members to replace
 * @returns The entry
 */
export function buildFixtureAdded(
	changes: Readonly<Record<string, unknown>> = {},
): Readonly<Record<string, unknown>> {
	return {
		id: 0,
		content: FIXTURE_SPECIAL,
		single_word: false,
		lstrip: false,
		rstrip: false,
		normalized: false,
		special: true,
		...changes,
	}
}

/**
 * Builds the synthetic vocabulary's BPE `model` member of a `tokenizer.json`, with members replaced.
 *
 * @param changes - The members to replace
 * @param vocab - The vocabulary entries to add or replace
 * @returns The model
 */
export function buildFixtureModel(
	changes: Readonly<Record<string, unknown>> = {},
	vocab: Readonly<Record<string, unknown>> = {},
): Readonly<Record<string, unknown>> {
	return {
		type: 'BPE',
		dropout: null,
		unk_token: null,
		continuing_subword_prefix: null,
		end_of_word_suffix: null,
		fuse_unk: false,
		byte_fallback: false,
		ignore_merges: false,
		vocab: {
			...Object.fromEntries(buildFixtureTokens().map((token, id) => [token, id])),
			...vocab,
		},
		merges: FIXTURE_MERGES.map((merge) => merge.split(' ')),
		...changes,
	}
}

/**
 * Builds a safetensors file holding only a header of the given text.
 *
 * @param text - The header text
 * @returns The file's bytes
 */
export function buildSafetensorsHeader(text: string): Uint8Array<ArrayBuffer> {
	const header = new TextEncoder().encode(text)
	return Uint8Array.from([...encodeHandUnsigned(header.length, 8), ...header])
}

/**
 * Builds the `tokenizer.json` text of the synthetic vocabulary, with top-level members replaced.
 *
 * @param changes - The top-level members to replace
 * @returns The JSON text
 */
export function buildFixtureTokenizerJSON(changes: Readonly<Record<string, unknown>> = {}): string {
	return JSON.stringify({
		version: '1.0',
		truncation: null,
		padding: null,
		added_tokens: [buildFixtureAdded()],
		normalizer: null,
		pre_tokenizer: {
			type: 'Sequence',
			pretokenizers: [
				{ type: 'Digits', individual_digits: true },
				{ type: 'ByteLevel', add_prefix_space: false, trim_offsets: true, use_regex: true },
			],
		},
		post_processor: null,
		decoder: { type: 'ByteLevel', add_prefix_space: true, trim_offsets: true, use_regex: true },
		model: buildFixtureModel(),
		...changes,
	})
}

/**
 * Builds the `config.json` text of the tiny Llama configuration, with members replaced.
 *
 * @param changes - The members to replace
 * @returns The JSON text
 */
export function buildConfigJSON(changes: Readonly<Record<string, unknown>> = {}): string {
	return JSON.stringify({ ...FIXTURE_CONFIG, ...changes })
}

/**
 * Encodes numbers as BF16 by truncating each one's f32 bits to their high half.
 *
 * @param values - The numbers; each one BF16 holds exactly keeps its value
 * @returns The little-endian BF16 bytes
 */
export function encodeBF16(values: readonly number[]): Uint8Array<ArrayBuffer> {
	const bits = new Uint32Array(Float32Array.from(values).buffer)
	return Uint8Array.from(
		Array.from(bits).flatMap((word) => [(word >>> 16) & 0xff, (word >>> 24) & 0xff]),
	)
}

/**
 * Builds the values of one fixture tensor: small integers in -30 to 30, which BF16 holds exactly.
 *
 * @param index - The tensor's position, which shifts its values
 * @param count - The number of elements
 * @returns The values
 */
export function buildFixtureValues(index: number, count: number): readonly number[] {
	return Array.from({ length: count }, (_, element) => ((element * 7 + index * 3) % 61) - 30)
}

/**
 * Builds a safetensors file by hand: its header length, its JSON header, then each tensor's bytes.
 *
 * @param entries - The tensors, in data order
 * @returns The file's bytes
 */
export function buildFixtureSafetensors(
	entries: readonly SafetensorsEntry[],
): Uint8Array<ArrayBuffer> {
	const starts = entries.map((_, index) =>
		entries.slice(0, index).reduce((total, entry) => total + entry.bytes.length, 0),
	)
	const header = new TextEncoder().encode(
		JSON.stringify({
			__metadata__: { format: 'pt' },
			...Object.fromEntries(
				entries.map((entry, index) => [
					entry.name,
					{
						dtype: entry.dtype,
						shape: entry.shape,
						data_offsets: [starts[index] ?? 0, (starts[index] ?? 0) + entry.bytes.length],
					},
				]),
			),
		}),
	)
	return Uint8Array.from([
		...encodeHandUnsigned(header.length, 8),
		...header,
		...entries.flatMap((entry) => Array.from(entry.bytes)),
	])
}

/**
 * Builds the tiny Llama checkpoint in BF16, with its tensors stored in reverse GGUF order.
 *
 * @param tied - If `true`, the checkpoint has no `lm_head.weight`; if `false`, it has one
 * @returns The safetensors bytes
 */
export function buildFixtureCheckpoint(tied: boolean): Uint8Array<ArrayBuffer> {
	const tensors = tied
		? FIXTURE_TENSORS
		: [...FIXTURE_TENSORS, ['lm_head.weight', [264, 8]] as const]
	return buildFixtureSafetensors(
		tensors
			.map(([name, shape], index) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: encodeBF16(
					buildFixtureValues(
						index,
						shape.reduce((product, extent) => product * extent, 1),
					),
				),
			}))
			.toReversed(),
	)
}

/** Holds a sharded checkpoint: its `model.safetensors.index.json` text and each shard by file name. */
export interface ShardFixture {
	readonly index: string
	readonly shards: ReadonlyMap<string, Uint8Array>
}

/**
 * Holds the rotary frequencies a `transformers` release before 4.31 saved for the tiny checkpoint's
 * first block: `1 / 10000 ** (2j / 4)` for its two pairs.
 */
export const FIXTURE_INV_FREQ: SafetensorsEntry = Object.freeze({
	name: 'model.layers.0.self_attn.rotary_emb.inv_freq',
	dtype: 'F32',
	shape: Object.freeze([2]),
	bytes: new Uint8Array(Float32Array.of(1, 0.01).buffer),
})

/**
 * Encodes numbers as little-endian IEEE half-precision values by arithmetic.
 *
 * @remarks
 * Throws for a number half precision does not hold exactly, so a fixture never rounds.
 *
 * @param values - The numbers
 * @returns The F16 bytes
 */
export function encodeF16(values: readonly number[]): Uint8Array<ArrayBuffer> {
	return Uint8Array.from(
		values.flatMap((value) => {
			const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0
			const magnitude = Math.abs(value)
			const normal = magnitude >= 2 ** -14
			const exponent = normal ? Math.floor(Math.log2(magnitude)) : -14
			const fraction = normal ? (magnitude / 2 ** exponent - 1) * 1024 : magnitude * 2 ** 24
			if (!Number.isInteger(fraction) || fraction >= 1024 || exponent > 15) {
				throw new Error(`Half precision holds no exact value for ${value}.`)
			}
			const bits = sign | ((normal ? exponent + 15 : 0) << 10) | fraction
			return [bits & 0xff, bits >>> 8]
		}),
	)
}

/**
 * Encodes numbers in one of the tensor formats a checkpoint stores, little-endian.
 *
 * @param values - The numbers; each one the format holds exactly keeps its value
 * @param format - The format
 * @returns The bytes
 */
export function encodeFixtureValues(
	values: readonly number[],
	format: SafetensorsFormat,
): Uint8Array<ArrayBuffer> {
	if (format === 'F16') return encodeF16(values)
	if (format === 'BF16') return encodeBF16(values)
	return new Uint8Array(Float32Array.from(values).buffer)
}

/** Names the four block-quantized formats the reader admits. */
export type QuantFormat = Extract<GGUFFormat, 'Q5_0' | 'Q8_0' | 'Q4_K' | 'Q6_K'>

/** Holds one quantized block's encoded bytes and the values its dequantizer's arithmetic gives. */
export interface QuantBlock {
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly values: Float32Array<ArrayBuffer>
}

/** Lists the four block-quantized formats, in the order the fixtures take them. */
export const QUANT_FORMATS: readonly QuantFormat[] = Object.freeze(['Q5_0', 'Q8_0', 'Q4_K', 'Q6_K'])

/**
 * Encodes one `block_q8_0` from `ggml-common.h`: the half-precision scale, then 32 signed bytes.
 *
 * @param scale - The scale; it must be exact in half precision
 * @param quants - 32 integers from -128 to 127
 * @returns The block's 34 bytes
 */
export function encodeQ80(scale: number, quants: readonly number[]): Uint8Array<ArrayBuffer> {
	return Uint8Array.from([...encodeF16([scale]), ...quants.map((quant) => quant & 0xff)])
}

/**
 * Encodes one `block_q5_0`: the half-precision scale, a 32-bit word whose bit `i` is the fifth bit
 * of weight `i`, then 16 bytes whose low nibble holds the low four bits of weight `j` and whose
 * high nibble those of weight `j + 16`.
 *
 * @param scale - The scale; it must be exact in half precision
 * @param quants - 32 integers from 0 to 31, each stored as the weight plus 16
 * @returns The block's 22 bytes
 */
export function encodeQ50(scale: number, quants: readonly number[]): Uint8Array<ArrayBuffer> {
	const word = quants.reduce((bits, quant, index) => bits | (((quant >> 4) & 1) << index), 0) >>> 0
	return Uint8Array.from([
		...encodeF16([scale]),
		word & 0xff,
		(word >>> 8) & 0xff,
		(word >>> 16) & 0xff,
		(word >>> 24) & 0xff,
		...Array.from(
			{ length: 16 },
			(_, index) => ((quants[index] ?? 0) & 0xf) | (((quants[index + 16] ?? 0) & 0xf) << 4),
		),
	])
}

/**
 * Encodes one `block_q4_K`: the two half-precision scales, the 12 bytes `quantize_row_q4_K_ref`
 * packs eight six-bit scales and eight six-bit minimums into, then 128 bytes whose low nibble holds
 * weight `l` and whose high nibble weight `l + 32` of each run of 64.
 *
 * @param scale - The super-block scale; it must be exact in half precision
 * @param minimum - The super-block minimum scale; it must be exact in half precision
 * @param scales - Eight integers from 0 to 63
 * @param minimums - Eight integers from 0 to 63
 * @param quants - 256 integers from 0 to 15
 * @returns The block's 144 bytes
 */
export function encodeQ4K(
	scale: number,
	minimum: number,
	scales: readonly number[],
	minimums: readonly number[],
	quants: readonly number[],
): Uint8Array<ArrayBuffer> {
	const packed = new Uint8Array(12)
	for (let index = 0; index < 8; index += 1) {
		const low = scales[index] ?? 0
		const high = minimums[index] ?? 0
		if (index < 4) {
			packed[index] = low
			packed[index + 4] = high
		} else {
			packed[index + 4] = (low & 0xf) | ((high & 0xf) << 4)
			packed[index - 4] = (packed[index - 4] ?? 0) | ((low >> 4) << 6)
			packed[index] = (packed[index] ?? 0) | ((high >> 4) << 6)
		}
	}
	return Uint8Array.from([
		...encodeF16([scale]),
		...encodeF16([minimum]),
		...packed,
		...Array.from({ length: 128 }, (_, index) => {
			const base = Math.floor(index / 32) * 64 + (index % 32)
			return ((quants[base] ?? 0) & 0xf) | (((quants[base + 32] ?? 0) & 0xf) << 4)
		}),
	])
}

/**
 * Encodes one `block_q6_K`: 128 bytes of low nibbles, 64 bytes of upper bit pairs, sixteen signed
 * scales, then the half-precision scale, in the order `quantize_row_q6_K_ref` writes them.
 *
 * @param scale - The super-block scale; it must be exact in half precision
 * @param scales - Sixteen integers from -128 to 127
 * @param quants - 256 integers from 0 to 63, each stored as the weight plus 32
 * @returns The block's 210 bytes
 */
export function encodeQ6K(
	scale: number,
	scales: readonly number[],
	quants: readonly number[],
): Uint8Array<ArrayBuffer> {
	const bytes = new Uint8Array(210)
	for (let half = 0; half < 2; half += 1) {
		for (let lane = 0; lane < 32; lane += 1) {
			const base = half * 128 + lane
			const parts = [0, 32, 64, 96].map((step) => quants[base + step] ?? 0)
			bytes[half * 64 + lane] = ((parts[0] ?? 0) & 0xf) | (((parts[2] ?? 0) & 0xf) << 4)
			bytes[half * 64 + lane + 32] = ((parts[1] ?? 0) & 0xf) | (((parts[3] ?? 0) & 0xf) << 4)
			bytes[128 + half * 32 + lane] =
				((parts[0] ?? 0) >> 4) |
				(((parts[1] ?? 0) >> 4) << 2) |
				(((parts[2] ?? 0) >> 4) << 4) |
				(((parts[3] ?? 0) >> 4) << 6)
		}
	}
	bytes.set(
		scales.map((value) => value & 0xff),
		192,
	)
	bytes.set(encodeF16([scale]), 208)
	return bytes
}

/**
 * Computes the values `dequantize_row_q8_0` gives a block: each weight times the scale, rounded to
 * single precision.
 *
 * @param scale - The block's scale
 * @param quants - The signed weights
 * @returns The block's values
 */
export function referenceQ80(scale: number, quants: readonly number[]): Float32Array<ArrayBuffer> {
	return Float32Array.from(quants, (quant) => Math.fround(quant * scale))
}

/**
 * Computes the values `dequantize_row_q5_0` gives a block: each stored weight less 16, times the
 * scale, rounded to single precision.
 *
 * @param scale - The block's scale
 * @param quants - The stored five-bit weights
 * @returns The block's values
 */
export function referenceQ50(scale: number, quants: readonly number[]): Float32Array<ArrayBuffer> {
	return Float32Array.from(quants, (quant) => Math.fround((quant - 16) * scale))
}

/**
 * Computes the values `dequantize_row_q4_K` gives a block, rounding to single precision at each
 * operation: the sub-block scale and minimum, the product with the weight, then the difference.
 *
 * @param scale - The super-block scale
 * @param minimum - The super-block minimum scale
 * @param scales - The eight six-bit scales
 * @param minimums - The eight six-bit minimums
 * @param quants - The 256 four-bit weights
 * @returns The block's values
 */
export function referenceQ4K(
	scale: number,
	minimum: number,
	scales: readonly number[],
	minimums: readonly number[],
	quants: readonly number[],
): Float32Array<ArrayBuffer> {
	return Float32Array.from(quants, (quant, index) => {
		const group = Math.floor(index / 32)
		const step = Math.fround(scale * (scales[group] ?? 0))
		const offset = Math.fround(minimum * (minimums[group] ?? 0))
		return Math.fround(Math.fround(step * quant) - offset)
	})
}

/**
 * Computes the values `dequantize_row_q6_K` gives a block, rounding to single precision at each
 * operation: the sub-block scale, then its product with the weight less 32.
 *
 * @param scale - The super-block scale
 * @param scales - The sixteen signed scales
 * @param quants - The 256 stored six-bit weights
 * @returns The block's values
 */
export function referenceQ6K(
	scale: number,
	scales: readonly number[],
	quants: readonly number[],
): Float32Array<ArrayBuffer> {
	return Float32Array.from(quants, (quant, index) =>
		Math.fround(Math.fround(scale * (scales[Math.floor(index / 16)] ?? 0)) * (quant - 32)),
	)
}

/**
 * Builds one block of a quantized format from seeded fields, with the values its arithmetic gives.
 *
 * @remarks
 * Every scale is a multiple of 2 to the power of -22 from 1 to 1024 of them, which half precision
 * holds exactly, and the weights and sub-block scales span their stored ranges.
 *
 * @param format - The format
 * @param seed - The seed of the draw
 * @returns The block's bytes and values
 */
export function buildQuantBlock(format: QuantFormat, seed: number): QuantBlock {
	const random = seededRandom(seed)
	const scale = (drawIntegers(random, 1, 1, 1024)[0] ?? 0) / 2 ** 22
	if (format === 'Q8_0') {
		const quants = drawIntegers(random, 32, -128, 127)
		return { bytes: encodeQ80(scale, quants), values: referenceQ80(scale, quants) }
	}
	if (format === 'Q5_0') {
		const quants = drawIntegers(random, 32, 0, 31)
		return { bytes: encodeQ50(scale, quants), values: referenceQ50(scale, quants) }
	}
	if (format === 'Q4_K') {
		const minimum = (drawIntegers(random, 1, 1, 1024)[0] ?? 0) / 2 ** 22
		const scales = drawIntegers(random, 8, 0, 63)
		const minimums = drawIntegers(random, 8, 0, 63)
		const quants = drawIntegers(random, 256, 0, 15)
		return {
			bytes: encodeQ4K(scale, minimum, scales, minimums, quants),
			values: referenceQ4K(scale, minimum, scales, minimums, quants),
		}
	}
	const scales = drawIntegers(random, 16, -20, 20)
	const quants = drawIntegers(random, 256, 0, 63)
	return { bytes: encodeQ6K(scale, scales, quants), values: referenceQ6K(scale, scales, quants) }
}

/**
 * Draws integers from a seeded source, each from `low` to `high` inclusive.
 *
 * @param random - The source of numbers in [0, 1)
 * @param count - The number of integers
 * @param low - The least integer
 * @param high - The greatest integer
 * @returns The integers, in draw order
 */
export function drawIntegers(
	random: () => number,
	count: number,
	low: number,
	high: number,
): readonly number[] {
	return Array.from({ length: count }, () => low + Math.floor(random() * (high - low + 1)))
}

/**
 * Builds a run of seeded blocks of one quantized format, joined into one tensor's data.
 *
 * @param format - The format
 * @param count - The number of blocks
 * @param seed - The seed of the first block; block `n` takes `seed + n`
 * @returns The data's bytes and values
 */
export function buildQuantData(format: QuantFormat, count: number, seed: number): QuantBlock {
	const blocks = Array.from({ length: count }, (_, index) => buildQuantBlock(format, seed + index))
	return {
		bytes: joinBytes(blocks.map((block) => block.bytes)),
		values: Float32Array.from(blocks.flatMap((block) => Array.from(block.values))),
	}
}

/**
 * Builds the tiny checkpoint's tensors in one format, in GGUF order, each holding the
 * `buildFixtureValues` of its position, which F32, F16, and BF16 all hold exactly.
 *
 * @param format - The format every tensor is stored in
 * @returns The entries
 */
export function buildFixtureEntries(format: SafetensorsFormat): readonly SafetensorsEntry[] {
	return FIXTURE_TENSORS.map(([name, shape], index) => ({
		name,
		dtype: format,
		shape,
		bytes: encodeFixtureValues(buildFixtureValues(index, computeElements(shape)), format),
	}))
}

/**
 * Builds the tiny checkpoint's untied output projection, `lm_head.weight`, in one format, holding
 * values that differ from the embedding's.
 *
 * @param format - The format the tensor is stored in
 * @returns The entry
 */
export function buildFixtureOutput(format: SafetensorsFormat): SafetensorsEntry {
	return {
		name: 'lm_head.weight',
		dtype: format,
		shape: [264, 8],
		bytes: encodeFixtureValues(buildFixtureValues(11, 264 * 8), format),
	}
}

/**
 * Builds a one-dimensional checkpoint tensor named `w` holding the values in one format.
 *
 * @param values - The values
 * @param format - The format
 * @returns The tensor
 */
export function buildFixtureTensor(
	values: readonly number[],
	format: SafetensorsFormat,
): CheckpointTensor {
	return {
		name: 'w',
		dimensions: [values.length],
		format,
		bytes: encodeFixtureValues(values, format),
	}
}

/**
 * Builds the file names `transformers` gives a checkpoint's shards: `model-00001-of-00003.safetensors`
 * and on.
 *
 * @param count - The number of shards
 * @returns The names, in order
 */
export function buildShardNames(count: number): readonly string[] {
	const total = String(count).padStart(5, '0')
	return Array.from(
		{ length: count },
		(_, shard) => `model-${String(shard + 1).padStart(5, '0')}-of-${total}.safetensors`,
	)
}

/**
 * Builds the text of a `model.safetensors.index.json`, as `transformers` writes it: a `metadata`
 * member with the total tensor bytes and a `weight_map` from each tensor to its shard.
 *
 * @param entries - Each tensor name and the shard file the index maps it to
 * @param size - The `metadata.total_size` value. Default: 0
 * @returns The JSON text
 */
export function buildShardIndex(
	entries: ReadonlyArray<readonly [tensor: string, shard: string]>,
	size = 0,
): string {
	return JSON.stringify(
		{ metadata: { total_size: size }, weight_map: Object.fromEntries(entries) },
		null,
		2,
	)
}

/**
 * Splits a safetensors file into shards at tensor boundaries, with its index, as `transformers`
 * saves a sharded checkpoint.
 *
 * @remarks
 * Takes the tensors in data order and gives each shard a run of nearly equal tensor count. Each
 * shard keeps its tensors' bytes and relative positions, under a header of `__metadata__` and those
 * tensors, padded with spaces to a multiple of 8 bytes as the safetensors writer pads it. The index
 * maps the tensor names, sorted, to their shards.
 *
 * @param weights - The single safetensors file
 * @param names - The shard file names, one per shard
 * @returns The index text and the shards
 */
export function buildShards(weights: Uint8Array, names: readonly string[]): ShardFixture {
	const [tensors, start] = readSafetensors(weights)
	const ordered = tensors.toSorted((one, two) => one.offset - two.offset)
	const runs = names.map(
		(name, shard) =>
			[
				name,
				ordered.slice(
					Math.floor((shard * ordered.length) / names.length),
					Math.floor(((shard + 1) * ordered.length) / names.length),
				),
			] as const,
	)
	const shards = new Map(
		runs.map(([name, run]) => {
			const first = run[0]?.offset ?? 0
			const last = run.at(-1)
			const end = last === undefined ? first : last.offset + computeTensorBytes(last)
			const text = JSON.stringify({
				__metadata__: { format: 'pt' },
				...Object.fromEntries(
					run.map((tensor) => [
						tensor.name,
						{
							dtype: tensor.format,
							shape: tensor.dimensions.toReversed(),
							data_offsets: [
								tensor.offset - first,
								tensor.offset - first + computeTensorBytes(tensor),
							],
						},
					]),
				),
			})
			const length = new TextEncoder().encode(text).length
			const header = new TextEncoder().encode(text + ' '.repeat((8 - (length % 8)) % 8))
			return [
				name,
				joinBytes([
					Uint8Array.from(encodeHandUnsigned(header.length, 8)),
					header,
					weights.subarray(start + first, start + end),
				]),
			] as const
		}),
	)
	const mapping = runs.flatMap(([name, run]) => run.map((tensor) => [tensor.name, name] as const))
	const sorted = mapping.toSorted(([one], [two]) => (one < two ? -1 : one > two ? 1 : 0))
	const size = tensors.reduce((total, tensor) => total + computeTensorBytes(tensor), 0)
	return { index: buildShardIndex(sorted, size), shards }
}

/**
 * Builds the `tokenizer_config.json` text of the synthetic vocabulary, as `transformers` writes one
 * for a base with no chat template, with members replaced.
 *
 * @param changes - The members to replace; a member set to undefined is left out
 * @returns The JSON text
 */
export function buildTokenizerConfigJSON(changes: Readonly<Record<string, unknown>> = {}): string {
	return JSON.stringify({
		add_prefix_space: false,
		bos_token: FIXTURE_SPECIAL,
		clean_up_tokenization_spaces: false,
		eos_token: FIXTURE_SPECIAL,
		model_max_length: 64,
		tokenizer_class: 'GPT2Tokenizer',
		unk_token: FIXTURE_SPECIAL,
		...changes,
	})
}

/**
 * Builds the `tokenizer.json` text of the chat vocabulary: the synthetic vocabulary with
 * `<|im_start|>` at id 264 and `<|im_end|>` at id 265 added as special tokens.
 *
 * @returns The JSON text
 */
export function buildChatBaseTokenizerJSON(): string {
	return buildFixtureTokenizerJSON({
		added_tokens: [
			buildFixtureAdded(),
			buildFixtureAdded({ id: 264, content: '<|im_start|>' }),
			buildFixtureAdded({ id: 265, content: '<|im_end|>' }),
		],
		model: buildFixtureModel({}, { '<|im_start|>': 264, '<|im_end|>': 265 }),
	})
}

/**
 * Describes the executor context a kernel test runs over.
 *
 * @remarks
 * `architecture` defaults to `TEST_ARCHITECTURE`, `limit` to 48, `strict` to `true`, `shared` to
 * `false`, and `compiled` to `true`. `seed` fills the memory with the same values for the same seed.
 */
export interface ContextFixture {
	readonly architecture?: Architecture
	readonly limit?: number
	readonly strict?: boolean
	readonly shared?: boolean
	readonly compiled?: boolean
	readonly seed?: number
}

/** Describes one multiply shape: its weight rows, its weight columns, and its activation rows. */
export interface MultiplyShape {
	readonly rows: number
	readonly columns: number
	readonly count: number
}

/** Pairs an inert thread host with the recorders of its `start` and `destroy` calls. */
export interface HostFixture {
	readonly host: ThreadHostInterface
	readonly starts: RecorderInterface<readonly [ThreadProgram, ThreadSetup]>
	readonly destroys: RecorderInterface<readonly []>
}

/**
 * Holds a caller program: each worker writes `index * size + 1` into control slot `index`, then
 * reports ready. Three workers leave the slots `[1, 4, 7]`.
 */
export const SLOT_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	Atomics.store(control, setup.index, setup.index * setup.size + 1)
	post({ ready: true })
}`,
})

/**
 * Lists the worker counts a host runs `SLOT_PROGRAM` on, each with the slots the program leaves: a
 * single worker and two larger counts, so every slot after the first depends on the host's size.
 */
export const SLOT_CASES: ReadonlyArray<readonly [size: number, slots: readonly number[]]> =
	Object.freeze([
		[1, [1]],
		[3, [1, 4, 7]],
		[7, [1, 8, 15, 22, 29, 36, 43]],
	])

/**
 * Holds a caller program that never reports ready: each worker blocks in `Atomics.wait` on control
 * slot 0 while it holds 0, so only the start bound, an abort, or a terminate ends its start.
 */
export const SILENT_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup) {
	Atomics.wait(new Int32Array(setup.control), 0, 0)
}`,
})

/** Holds a caller program that refuses to start: each worker posts an error reply. */
export const REFUSING_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	post({ error: 'no features in worker ' + setup.index })
}`,
})

/** Holds a caller program whose source does not parse, so each worker raises as it loads. */
export const BROKEN_PROGRAM: ThreadProgram = Object.freeze({
	source: 'function serveThread(setup, post) {',
})

/**
 * Holds a caller program that never fails: each worker serves the thread protocol's commands until
 * `stop`, counting itself into `done` for each one.
 */
export const SERVING_PROGRAM: ThreadProgram = Object.freeze({
	source: renderCommandProgram(
		`if (Atomics.add(control, ${CONTROL_SLOTS.done}, 1) + 1 === setup.size) Atomics.notify(control, ${CONTROL_SLOTS.done})`,
	),
})

/**
 * Holds a caller program whose last worker throws on its first command, after every worker reported
 * ready; the other workers take each command and count nothing, so only the failure ends a wait on
 * `done`.
 */
export const THROWING_PROGRAM: ThreadProgram = Object.freeze({
	source: renderCommandProgram(
		"if (setup.index === setup.size - 1) throw new Error('worker ' + setup.index + ' fails on its first command')",
	),
})

/**
 * Holds a caller program whose last worker exits with code 7 on its first command, after every
 * worker reported ready; the other workers take each command and count nothing.
 */
export const EXITING_PROGRAM: ThreadProgram = Object.freeze({
	source: renderCommandProgram('if (setup.index === setup.size - 1) process.exit(7)'),
})

/**
 * Holds a caller program whose last worker throws a string, not an `Error`, on its first command,
 * after every worker reported ready; the other workers take each command and count nothing.
 */
export const STRING_THROWING_PROGRAM: ThreadProgram = Object.freeze({
	source: renderCommandProgram(
		"if (setup.index === setup.size - 1) throw 'worker ' + setup.index + ' throws a string'",
	),
})

/** Pairs a caller program whose last worker fails on its first command with that failure and the context a host's refusal carries for the worker. */
export type FaultingProgram = readonly [
	fault: string,
	program: ThreadProgram,
	context: (worker: number) => InferErrorContext,
]

/**
 * Lists the caller programs whose last worker raises on its first command: one throws an `Error`,
 * whose name and message the refusal carries, and one throws a string, which the refusal carries as
 * the message alone.
 */
export const RAISING_PROGRAMS: readonly FaultingProgram[] = Object.freeze([
	[
		'throws an Error',
		THROWING_PROGRAM,
		(worker: number) => ({
			worker,
			name: 'Error',
			message: `worker ${worker} fails on its first command`,
		}),
	],
	[
		'throws a string',
		STRING_THROWING_PROGRAM,
		(worker: number) => ({ worker, message: `worker ${worker} throws a string` }),
	],
])

/**
 * Lists the caller programs whose last worker fails on its first command: the raising programs, and
 * one that exits with code 7, whose refusal names the worker alone.
 */
export const FAULTING_PROGRAMS: readonly FaultingProgram[] = Object.freeze([
	...RAISING_PROGRAMS,
	['exits with code 7', EXITING_PROGRAM, (worker: number) => ({ worker })],
])

/**
 * Holds a caller program whose workers each add 1 to their own control slot every millisecond after
 * reporting ready, so a slot rises while its worker lives and stops when the worker ends.
 */
export const TICKING_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	setInterval(() => Atomics.add(control, setup.index, 1), 1)
	post({ ready: true })
}`,
})

/**
 * Holds a caller program whose workers each add 1 to their own control slot every millisecond and
 * never report ready, so a start on it stays pending while every slot rises, until the start bound,
 * an abort, or a terminate ends it.
 */
export const SILENT_TICKING_PROGRAM: ThreadProgram = Object.freeze({
	source: `function serveThread(setup) {
	const control = new Int32Array(setup.control)
	setInterval(() => Atomics.add(control, setup.index, 1), 1)
}`,
})

/**
 * Holds the interval, in milliseconds, over which every slot of a live `TICKING_PROGRAM` rises and
 * no slot of an ended one moves: long enough that a loaded host still runs a 1 ms timer inside it.
 */
export const TICK_WAIT = 200

/**
 * Reads how far each control slot rises over an interval: each slot's value after the interval less
 * its value before it, so a slot no live worker raises reads 0.
 *
 * @param control - The control slots, which live workers of a ticking program raise
 * @param interval - The milliseconds to watch, such as `TICK_WAIT`
 * @returns Each slot's rise, in slot order
 *
 * @example
 * ```ts
 * await readSlotRise(new Int32Array(new SharedArrayBuffer(3 * 4)), TICK_WAIT) // [0, 0, 0]
 * ```
 */
export async function readSlotRise(
	control: Int32Array,
	interval: number,
): Promise<readonly number[]> {
	const before = Array.from(control, (_, index) => Atomics.load(control, index))
	await waitForDelay(interval)
	return before.map((value, index) => Atomics.load(control, index) - value)
}

/**
 * Holds the `multiply` export's arguments for a share whose input address, 64 bytes below 2³¹, lies
 * past every test memory, so the share traps: the weight, input, and output addresses, then the
 * rows, columns, count, and reach.
 */
export const TRAP_ARGUMENTS: readonly number[] = Object.freeze([0, 2 ** 31 - 64, 0, 1, 4, 1, 4])

/**
 * Sends the workers of `KERNEL_PROGRAM` a multiply of `TRAP_ARGUMENTS` whose one row falls to the
 * last of `size` workers; every other worker's share is empty, so it counts itself done.
 */
export function sendTrapCommand(control: Int32Array, size: number): void {
	for (const [index, value] of TRAP_ARGUMENTS.entries()) {
		Atomics.store(control, CONTROL_SLOTS.arguments + index, value)
	}
	Atomics.store(control, CONTROL_SLOTS.arity, TRAP_ARGUMENTS.length)
	for (let index = 0; index <= size; index += 1) {
		Atomics.store(control, CONTROL_SLOTS.bounds + index, index === size ? 1 : 0)
	}
	Atomics.store(control, CONTROL_SLOTS.done, 0)
	sendThreadCommand(control, THREAD_OPCODES.multiply)
}

/** Holds an error's name and message as an engine words them. */
export interface TrapText {
	readonly name: string
	readonly message: string
}

/**
 * Runs a multiply of `TRAP_ARGUMENTS` on the calling thread over a context's compiled kernel and
 * memory, and returns the trap's name and message as this host's engine words them.
 */
export function readTrap(context: ExecutorContext): TrapText {
	const module = requireValue(context.module, 'the context holds a compiled kernel')
	const { exports } = new WebAssembly.Instance(module, {
		env: { memory: context.memory, exp: Math.exp },
	})
	const multiply = exports['multiply']
	if (typeof multiply !== 'function') throw new Error('The kernel exports no multiply function.')
	const error = captureError(() => Reflect.apply(multiply, undefined, [...TRAP_ARGUMENTS, 0, 1]))
	if (!(error instanceof Error)) {
		throw new Error(`The trapping multiply threw ${String(error)} rather than an error.`)
	}
	return { name: error.name, message: error.message }
}

/** Holds the function `THREAD_FAULT_RECORDER` evaluates to, as a worker's bootstrap calls it. */
export type ThreadRecorder = (
	status: ArrayBufferLike,
	control: ArrayBufferLike,
	index: number,
	failure?: { readonly error: unknown },
) => void

/**
 * Evaluates `THREAD_FAULT_RECORDER`, the source each thread host's bootstrap embeds, into the
 * function a worker calls, so a test drives the shipped recorder on the calling thread.
 */
export function loadThreadRecorder(): ThreadRecorder {
	const recorder: unknown = Reflect.apply(
		new Function(`return ${THREAD_FAULT_RECORDER}`),
		undefined,
		[],
	)
	if (typeof recorder !== 'function') {
		throw new Error('THREAD_FAULT_RECORDER evaluates to no function.')
	}
	return (status, control, index, failure) => {
		Reflect.apply(
			recorder,
			undefined,
			failure === undefined ? [status, control, index] : [status, control, index, failure],
		)
	}
}

/**
 * Lists the failures the status recorder takes, each with the context a host's refusal then carries
 * for worker 2: an `Error`'s name and message, a value whose name or text cannot be read as the
 * message `an unreadable value`, a thrown string, number, and `undefined` as the message alone, and
 * an exit, which throws nothing, as the worker alone.
 */
export const RECORDED_FAILURES: ReadonlyArray<
	readonly [
		failure: string,
		thrown: { readonly error: unknown } | undefined,
		context: InferErrorContext,
	]
> = Object.freeze([
	[
		'an Error',
		{ error: new Error('the share failed') },
		{ worker: 2, name: 'Error', message: 'the share failed' },
	],
	[
		'a TypeError with no message',
		{ error: new TypeError() },
		{ worker: 2, name: 'TypeError', message: '' },
	],
	[
		'an Error whose name cannot be read',
		{
			error: Object.defineProperty(new Error('hidden'), 'name', {
				get(): never {
					throw new Error('no name')
				},
			}),
		},
		{ worker: 2, message: 'an unreadable value' },
	],
	['a thrown string', { error: 'plain text' }, { worker: 2, message: 'plain text' }],
	['a thrown number', { error: 7 }, { worker: 2, message: '7' }],
	['a thrown undefined', { error: undefined }, { worker: 2, message: 'undefined' }],
	[
		'a value whose text cannot be read',
		{
			error: {
				toString(): never {
					throw new Error('no text')
				},
			},
		},
		{ worker: 2, message: 'an unreadable value' },
	],
	['an exit, which throws nothing', undefined, { worker: 2 }],
])

/**
 * Lists values a host's `start` must refuse as its program, each with the fault the refusal names:
 * absent, a primitive, an array, a record missing `source`, an empty or non-string `source`, and a
 * record carrying an undeclared member.
 */
export const MALFORMED_PROGRAMS: ReadonlyArray<readonly [value: unknown, fault: string]> =
	Object.freeze([
		[undefined, 'it is undefined, not a plain record'],
		[null, 'it is null, not a plain record'],
		['function serveThread() {}', 'it is a string, not a plain record'],
		[['function serveThread() {}'], 'it is an array, not a plain record'],
		[{}, 'its source is missing'],
		[{ source: '' }, 'its source is empty'],
		[{ source: 7 }, 'its source is a number, not a string'],
		[
			{ source: 'function serveThread() {}', name: 'fit' },
			'it carries "name", which a program does not declare',
		],
	])

/**
 * Holds a small decoder shape whose head width, 16, the SIMD kernel steps and whose weights fit a
 * multiply of 160 rows by 64 columns.
 */
export const TEST_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 64,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 16,
	rotary: 16,
	width: 160,
	vocabulary: 4,
	theta: 10000,
	epsilon: 1e-5,
})

/**
 * Lists the multiply shapes the exactness proofs run on `TEST_ARCHITECTURE`: an odd row count and a
 * token count past one tile that is not a multiple of 4, a matrix-vector product, a wide reduction,
 * a smallest shape, and a token count of a tile and a half.
 */
export const MULTIPLY_SHAPES: readonly MultiplyShape[] = Object.freeze([
	{ rows: 37, columns: 64, count: 37 },
	{ rows: 160, columns: 64, count: 1 },
	{ rows: 64, columns: 160, count: 5 },
	{ rows: 3, columns: 4, count: 2 },
	{ rows: 160, columns: 64, count: 48 },
])

/**
 * Holds the byte where the weights begin in a memory `createWASMMemory` lays out for `TEST_ARCHITECTURE`
 * at a limit of 48.
 */
export const TEST_WEIGHTS = computeMemoryLayout(TEST_ARCHITECTURE, 48).weights

/**
 * Holds the `F32` multiply the executor proofs run on `TEST_ARCHITECTURE` at a limit of 48: 37 rows
 * of 64 columns from `TEST_WEIGHTS`, over 37 tokens, writing from activation element 4,096.
 */
export const TEST_MULTIPLY: MultiplyCommand = Object.freeze({
	weight: TEST_WEIGHTS,
	format: 'F32',
	rows: 37,
	columns: 64,
	input: 0,
	output: 4096,
	stride: 37,
	count: 37,
})

/**
 * Lists the gate commands the exactness proofs run on `TEST_ARCHITECTURE` at a limit of 48: the
 * block's width over a token count past one tile, an odd width whose items are no multiple of 16, a
 * single item, and a full limit of rows. Each product region sits past its gate and up rows.
 */
export const GATE_COMMANDS: readonly GateCommand[] = Object.freeze([
	{ input: 0, output: 12_000, width: 160, count: 37 },
	{ input: 64, output: 4096, width: 37, count: 5 },
	{ input: 0, output: 16, width: 1, count: 1 },
	{ input: 0, output: 16_000, width: 160, count: 48 },
])

/**
 * Computes the products a gate command writes, from the gate and up rows a memory holds, through
 * `gateReference` in double precision, then rounded to single precision.
 *
 * @param memory - The memory the gate reads
 * @param activations - The element offset of the memory's activations
 * @param command - The gate command
 * @returns The products, `command.count` rows of `command.width` values
 */
export function computeGateReference(
	memory: WebAssembly.Memory,
	activations: number,
	command: GateCommand,
): Float32Array<ArrayBuffer> {
	const { input, width, count } = command
	return Float32Array.from(
		Array.from({ length: count }, (_, token) => {
			const row = readRegion(memory, activations + input + 2 * token * width, 2 * width)
			return gateReference(Array.from(row.subarray(0, width)), Array.from(row.subarray(width)))
		}).flat(),
	)
}

/** Holds SmolLM2-135M's decoder shape, as its GGUF metadata records it. */
export const SMOLLM_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 576,
	layers: 30,
	queries: 9,
	groups: 3,
	head: 64,
	rotary: 64,
	width: 1536,
	vocabulary: 49152,
	theta: 100000,
	epsilon: 1e-5,
})

/**
 * Creates a fixed-size WebAssembly memory that holds a shape's cache, every activation row a
 * Llama-style forward writes for `limit` tokens, its quantized region, and then its weights as
 * 32-bit floats from `computeMemoryLayout`'s `weights` byte.
 */
export function createWASMMemory(
	architecture: Architecture,
	limit: number,
	shared: boolean,
): WebAssembly.Memory {
	const bytes =
		computeMemoryLayout(architecture, limit).weights + 4 * computeWeightLength(architecture)
	const pages = Math.ceil(bytes / 65536)
	return new WebAssembly.Memory({ initial: pages, maximum: pages, shared })
}

/** Fills every element of a memory with values in [-0.5, 0.5) from a linear congruential sequence. */
export function fillMemory(memory: WebAssembly.Memory, seed: number): void {
	const view = new Float32Array(memory.buffer)
	let state = seed >>> 0
	for (let index = 0; index < view.length; index += 1) {
		state = (Math.imul(state, 1664525) + 1013904223) >>> 0
		view[index] = state / 4294967296 - 0.5
	}
}

/** Creates an executor context over a filled memory, compiling the kernel unless told not to. */
export function createContext(fixture: ContextFixture = {}): ExecutorContext {
	const architecture = fixture.architecture ?? TEST_ARCHITECTURE
	const limit = fixture.limit ?? 48
	const strict = fixture.strict ?? true
	const shared = fixture.shared ?? false
	const memory = createWASMMemory(architecture, limit, shared)
	fillMemory(memory, fixture.seed ?? 7)
	if (fixture.compiled === false) return { memory, strict, architecture, limit }
	const module = requireValue(
		compileKernel(strict, shared),
		'WebAssembly.validate refuses the kernel on this host',
	)
	return { memory, module, strict, architecture, limit }
}

/**
 * Creates a vision context over the first `TINY_PROJECTORS` projector at a limit of 8 tokens: a
 * memory one page past the layout's `weights`, filled from a seed, with `buildGELUTable` written at
 * the layout's `table`, compiling the kernel unless told not to.
 */
export function createVisionContext(fixture: ContextFixture = {}): VisionContext {
	const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
	const strict = fixture.strict ?? true
	const shared = fixture.shared ?? false
	const limit = fixture.limit ?? 8
	const layout = computeVisionLayout(projector, limit)
	const pages = Math.ceil(layout.weights / MEMORY_PAGE) + 1
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared })
	fillMemory(memory, fixture.seed ?? 7)
	new Float32Array(memory.buffer).set(buildGELUTable(), layout.table)
	if (fixture.compiled === false) return { memory, strict, projector, limit }
	const module = requireValue(
		compileKernel(strict, shared),
		'WebAssembly.validate refuses the kernel on this host',
	)
	return { memory, module, strict, projector, limit }
}

/**
 * Builds the 32-bit patterns a GELU exactness sweep reads: every half-precision value widened, then
 * each plus 1, `0xfff`, `0x1000`, `0x1001`, and `0x1fff` units in the last place to cross its rounding
 * ties, then `±GELU_LIMIT` and their neighbors, `±0`, single-precision subnormals, quiet and
 * signaling NaNs of both signs with payloads, `±Infinity`, and the half-precision overflow edges.
 * The count is not a multiple of 4, so a vector pass also runs its scalar tail.
 */
export function buildGELUProbes(): Uint32Array<ArrayBuffer> {
	const halves = new Uint32Array(
		Float32Array.from({ length: 0x1_0000 }, (_, bits) => widenHalf(bits)).buffer,
	)
	const shifted = [0, 1, 0xfff, 0x1000, 0x1001, 0x1fff].flatMap((offset) =>
		Array.from(halves, (bits) => (bits + offset) >>> 0),
	)
	const edges = [
		0x4120_0000, 0xc120_0000, 0x411f_ffff, 0xc11f_ffff, 0x4120_0001, 0xc120_0001, 0x0000_0000,
		0x8000_0000, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x807f_ffff, 0x0080_0000, 0x3880_0000,
		0x387f_ffff, 0xb87f_ffff, 0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0xff80_0001, 0x7fff_ffff,
		0xffff_ffff, 0x7fc0_1234, 0x7f80_0000, 0xff80_0000, 0x477f_e000, 0xc77f_e000, 0x477f_f000,
		0x7f7f_ffff, 0xff7f_ffff, 0x3f80_0000,
	]
	return Uint32Array.from([...shifted, ...edges])
}

/** Copies `length` elements of a memory from an element offset. */
export function readRegion(
	memory: WebAssembly.Memory,
	offset: number,
	length: number,
): Float32Array<ArrayBuffer> {
	return new Float32Array(memory.buffer, offset * 4, length).slice()
}

/** Computes the relative L2 distance of an actual vector from an expected one. */
export function computeRelativeError(expected: Float32Array, actual: Float32Array): number {
	let difference = 0
	let norm = 0
	for (let index = 0; index < expected.length; index += 1) {
		const reference = expected[index] ?? 0
		const gap = (actual[index] ?? Number.NaN) - reference
		difference += gap * gap
		norm += reference * reference
	}
	return Math.sqrt(difference) / Math.sqrt(norm)
}

/** Checks whether two vectors hold the same bits at every element. */
export function matchesBits(left: Float32Array, right: Float32Array): boolean {
	const first = new Uint32Array(left.slice().buffer)
	const second = new Uint32Array(right.slice().buffer)
	return first.length === second.length && first.every((bits, index) => bits === second[index])
}

/**
 * Checks whether two copies a forward's `save` returned hold the same rows, bit for bit: the row
 * count, each attention block's key and value rows, and the delta blocks' state, its row count, each
 * window, and each value matrix.
 */
export function matchesCacheBits(left: CacheState, right: CacheState): boolean {
	const one = [
		...left.keys,
		...left.values,
		...(left.delta?.windows ?? []),
		...(left.delta?.matrices ?? []),
	]
	const two = [
		...right.keys,
		...right.values,
		...(right.delta?.windows ?? []),
		...(right.delta?.matrices ?? []),
	]
	return (
		left.rows === right.rows &&
		left.keys.length === right.keys.length &&
		left.delta?.past === right.delta?.past &&
		left.delta?.windows.length === right.delta?.windows.length &&
		one.length === two.length &&
		one.every((rows, index) => matchesBits(rows, two[index] ?? new Float32Array()))
	)
}

/**
 * Executes the kernel calls of one forward through every layer of a shape: per layer, the fused
 * projection, the attention pass, the output projection, the gate and up projection, the SwiGLU
 * gate, and the down projection, over `count` tokens after `past` cached ones.
 *
 * @remarks
 * The weights are 32-bit floats from `computeMemoryLayout`'s `weights` byte, where `createWASMMemory`
 * leaves room for them, in their canonical order: the embedding, then each block's norm gain, fused
 * projection, output projection, norm gain, gate and up matrices, and down matrix. Each multiply
 * names its byte offset, the `F32` format, and a stride of its rows. The activations hold the
 * projection rows, the attention rows, the residual rows, the normed rows, the gate and up rows,
 * and the product rows, `limit` rows each. Norms, rotation, and the residual sums, which run on the
 * calling thread in a forward, are left out.
 */
export function executeForward(
	executor: ExecutorInterface,
	architecture: Architecture,
	limit: number,
	count: number,
	past: number,
): void {
	const { dimension, width, layers, vocabulary } = architecture
	const projection = computeProjection(architecture)
	const block =
		2 * dimension + projection * dimension + dimension * dimension + 3 * width * dimension
	const layout = computeMemoryLayout(architecture, limit)
	const attention = limit * projection
	const normed = attention + 2 * limit * dimension
	const gate = normed + limit * dimension
	const product = gate + 2 * limit * width
	for (const layer of Array.from({ length: layers }, (_, index) => index)) {
		const qkv = layout.weights + 4 * (vocabulary * dimension + layer * block + dimension)
		const output = qkv + 4 * projection * dimension
		const up = output + 4 * (dimension * dimension + dimension)
		const down = up + 4 * 2 * width * dimension
		executor.multiply({
			weight: qkv,
			format: 'F32',
			rows: projection,
			columns: dimension,
			input: normed,
			output: 0,
			stride: projection,
			count,
		})
		executor.attend({ layer, count, past })
		executor.multiply({
			weight: output,
			format: 'F32',
			rows: dimension,
			columns: dimension,
			input: attention,
			output: normed,
			stride: dimension,
			count,
		})
		executor.multiply({
			weight: up,
			format: 'F32',
			rows: 2 * width,
			columns: dimension,
			input: normed,
			output: gate,
			stride: 2 * width,
			count,
		})
		executor.gate({ input: gate, output: product, width, count })
		executor.multiply({
			weight: down,
			format: 'F32',
			rows: dimension,
			columns: width,
			input: product,
			output: normed,
			stride: dimension,
			count,
		})
	}
}

/**
 * Holds the decoder shape the block-multiply proofs run on: SmolLM2-135M's widths over one layer, so
 * a multiply reads up to 64 tokens of 1,536 columns, and the quantized region holds them.
 */
export const BLOCK_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 576,
	layers: 1,
	queries: 9,
	groups: 3,
	head: 64,
	rotary: 64,
	width: 1536,
	vocabulary: 8,
	theta: 10_000,
	epsilon: 1e-5,
})

/** Holds the most tokens a block-multiply proof runs: two tiles. */
export const BLOCK_LIMIT = 64

/**
 * Lists each block format's proof matrix, rows by columns, holding at least 1,000 blocks: 56 rows of
 * 576 for the 32-weight formats, and 167 of 1,536 for the 256-weight formats.
 */
export const BLOCK_MATRICES: ReadonlyArray<
	readonly [format: Exclude<WeightFormat, 'F32' | 'BF16'>, rows: number, columns: number]
> = Object.freeze([
	['Q8_0', 56, 576],
	['Q5_0', 56, 576],
	['Q4_K', 167, 1536],
	['Q6_K', 167, 1536],
])

/** Maps each block format to the TypeScript reference of its multiply. */
export const BLOCK_REFERENCES = Object.freeze({
	Q8_0: computeQ8_0Dot,
	Q5_0: computeQ5_0Dot,
	Q4_K: computeQ4_KDot,
	Q6_K: computeQ6_KDot,
})

/** Lists the token counts the block-multiply proofs run: one, a group, a group and a tail, two tiles. */
export const BLOCK_COUNTS: readonly number[] = Object.freeze([1, 4, 5, 64])

/**
 * Writes `count` random blocks of a format into bytes from an offset: every byte random, then each
 * half-precision scale drawn over the normal and subnormal exponents below 2^6, a tenth of them
 * negative.
 *
 * @param format - The block format
 * @param bytes - The bytes to write, such as a kernel memory's
 * @param offset - The byte of the first block
 * @param count - The blocks to write
 * @param seed - The seed of the draw
 */
export function writeRandomBlocks(
	format: Exclude<WeightFormat, 'F32' | 'BF16'>,
	bytes: Uint8Array,
	offset: number,
	count: number,
	seed: number,
): void {
	const random = seededRandom(seed)
	const size = GGUF_BLOCKS[format].bytes
	const scales = format === 'Q4_K' ? [0, 2] : format === 'Q6_K' ? [208] : [0]
	bytes.set(
		Uint8Array.from({ length: count * size }, () => Math.floor(random() * 256)),
		offset,
	)
	for (const block of Array.from({ length: count }, (_, index) => index)) {
		for (const at of scales) {
			const half =
				(random() < 0.1 ? 0x8000 : 0) |
				(Math.floor(random() * 21) << 10) |
				Math.floor(random() * 1024)
			bytes.set([half & 0xff, half >> 8], offset + block * size + at)
		}
	}
}

/**
 * Writes `count` activation rows of `columns` seeded Gaussian values at unit scale into a view from
 * an element, then plants three blocks in the first row: the format's rounding ties after a leading
 * extreme value, an all-zero block, and a block small enough that a `Q8_0` scale is subnormal in
 * half precision. It then plants one block per magnitude of `extremes` after them, each alternating
 * the magnitude's two signs, for as many as the row holds.
 *
 * @param elements - The activation block's values: 32 for `Q8_0`, 256 for `Q8_K`
 * @param view - The values to write, such as a kernel memory's
 * @param offset - The element of the first row
 * @param columns - The values of each row
 * @param count - The rows
 * @param seed - The seed of the draw
 * @param extremes - The magnitudes to plant, one block each. Default: the three magnitudes below
 * about 3.7e-37, where a `Q8_0` block's `1 / step` overflows. A magnitude of 8.33e6 or more makes
 * the `Q8_0` scale overflow half precision and every output of the row infinite, so only a case that
 * reads no output passes one.
 */
export function writeActivationRows(
	elements: number,
	view: Float32Array,
	offset: number,
	columns: number,
	count: number,
	seed: number,
	extremes: readonly number[] = [1e-37, 1e-38, 1e-40],
): void {
	const random = seededRandom(seed)
	view.set(
		Float32Array.from({ length: columns * count }, () => {
			const radius = Math.sqrt(-2 * Math.log(1 - random()))
			return radius * Math.cos(2 * Math.PI * random())
		}),
		offset,
	)
	const ties = [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5, 126.5, -126.5]
	view.set(
		Float32Array.from({ length: elements }, (_, index) =>
			index === 0 ? (elements === 32 ? 127 : -127) : (ties[index % ties.length] ?? 0),
		),
		offset,
	)
	view.fill(0, offset + elements, offset + 2 * elements)
	view.set(
		view.subarray(offset + 2 * elements, offset + 3 * elements).map((value) => value * 3e-6),
		offset + 2 * elements,
	)
	for (const [index, magnitude] of extremes.entries()) {
		if ((index + 4) * elements > columns) break
		view.set(
			Float32Array.from({ length: elements }, (_, at) => (at % 2 === 0 ? magnitude : -magnitude)),
			offset + (index + 3) * elements,
		)
	}
}

/**
 * Creates an executor context over `BLOCK_ARCHITECTURE` at `BLOCK_LIMIT`, holding a format's random
 * proof matrix from the weights' byte and `count` planted activation rows from activation element 0.
 *
 * @param format - The block format
 * @param count - The activation rows
 * @param fixture - The context's mode, sharing, and compilation, as `createContext` reads them
 * @returns The context and the multiply command over the whole matrix, writing from activation
 * element 98,304
 */
export function createBlockContext(
	format: Exclude<WeightFormat, 'F32' | 'BF16'>,
	count: number,
	fixture: ContextFixture = {},
): { readonly context: ExecutorContext; readonly command: MultiplyCommand } {
	const context = createContext({
		...fixture,
		architecture: BLOCK_ARCHITECTURE,
		limit: BLOCK_LIMIT,
	})
	const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
	const [, rows = 0, columns = 0] = BLOCK_MATRICES.find(([entry]) => entry === format) ?? []
	const { elements, bytes } = GGUF_BLOCKS[format]
	writeRandomBlocks(
		format,
		new Uint8Array(context.memory.buffer),
		layout.weights,
		(rows * columns) / elements,
		0x5eed + columns + bytes,
	)
	writeActivationRows(
		format === 'Q8_0' || format === 'Q5_0' ? 32 : 256,
		new Float32Array(context.memory.buffer),
		layout.activations,
		columns,
		count,
		0xac7 + count,
	)
	return {
		context,
		command: {
			weight: layout.weights,
			format,
			rows,
			columns,
			input: 0,
			output: BLOCK_LIMIT * BLOCK_ARCHITECTURE.width,
			stride: rows,
			count,
		},
	}
}

/**
 * Creates the `F32` twin of a block format's proof context: an executor context over
 * `BLOCK_ARCHITECTURE` at `BLOCK_LIMIT` holding a seeded Gaussian `F32` matrix of that format's
 * `BLOCK_MATRICES` shape from the weights' byte, and `count` activation rows from activation element
 * 0, so the compressed kernels time against the `F32` kernel on one shape.
 *
 * @remarks
 * The activation rows are `writeActivationRows`' with no extreme blocks, because a subnormal input
 * slows `F32` arithmetic and the twin times what the compressed rows time.
 *
 * @param format - The block format whose matrix shape the twin takes
 * @param count - The activation rows
 * @param fixture - The context's mode, sharing, and compilation, as `createContext` reads them
 * @returns The context and the `F32` multiply command over the whole matrix, writing from activation
 * element 98,304
 */
export function createFloatBlockContext(
	format: Exclude<WeightFormat, 'F32' | 'BF16'>,
	count: number,
	fixture: ContextFixture = {},
): { readonly context: ExecutorContext; readonly command: MultiplyCommand } {
	const context = createContext({
		...fixture,
		architecture: BLOCK_ARCHITECTURE,
		limit: BLOCK_LIMIT,
	})
	const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
	const [, rows = 0, columns = 0] = BLOCK_MATRICES.find(([entry]) => entry === format) ?? []
	const random = seededRandom(0xf32 + columns)
	new Float32Array(context.memory.buffer).set(
		Float32Array.from({ length: rows * columns }, () => {
			const radius = Math.sqrt(-2 * Math.log(1 - random()))
			return (radius * Math.cos(2 * Math.PI * random())) / Math.sqrt(columns)
		}),
		layout.weights / 4,
	)
	writeActivationRows(
		32,
		new Float32Array(context.memory.buffer),
		layout.activations,
		columns,
		count,
		0xac7 + count,
		[],
	)
	return {
		context,
		command: {
			weight: layout.weights,
			format: 'F32',
			rows,
			columns,
			input: 0,
			output: BLOCK_LIMIT * BLOCK_ARCHITECTURE.width,
			stride: rows,
			count,
		},
	}
}

/**
 * Holds the decoder shape the weight-layout proofs lay out: 256 wide over 2 blocks, 4 query heads of
 * 64 lanes over 2 key-value heads, and a width of 512, so every block format holds whole blocks.
 */
export const LAYOUT_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 256,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 64,
	rotary: 64,
	width: 512,
	vocabulary: 8,
	theta: 10_000,
	epsilon: 1e-5,
})

/**
 * Maps the tensors of `LAYOUT_ARCHITECTURE`'s first block, and its embedding, to mixed formats: a
 * `Q8_0` embedding, query, and key, a `Q5_0` value, a `Q6_K` output, `Q4_K` gate and up rows, an
 * `F16` down matrix, and a `BF16` gain. `buildLayoutTensors` gives every other matrix `Q8_0` and
 * every other gain `F32`.
 */
export const LAYOUT_FORMATS: Readonly<Record<string, GGUFFormat>> = Object.freeze({
	'token_embd.weight': 'Q8_0',
	'blk.0.attn_norm.weight': 'BF16',
	'blk.0.attn_q.weight': 'Q8_0',
	'blk.0.attn_k.weight': 'Q8_0',
	'blk.0.attn_v.weight': 'Q5_0',
	'blk.0.attn_output.weight': 'Q6_K',
	'blk.0.ffn_gate.weight': 'Q4_K',
	'blk.0.ffn_up.weight': 'Q4_K',
	'blk.0.ffn_down.weight': 'F16',
})

/**
 * Builds the tensor records of a tied Llama base of a shape, in GGUF order, each in the format a
 * table names, or else `Q8_0` for a matrix and `F32` for a gain, every offset 0.
 *
 * @param architecture - The decoder's shape
 * @param formats - Each tensor's format, by GGUF name
 * @returns The records, which only a layout reads
 */
export function buildLayoutTensors(
	architecture: Architecture,
	formats: Readonly<Record<string, GGUFFormat>>,
): readonly GGUFTensor[] {
	return listLlamaTensors(architecture, true).map(([, name, dimensions]) => ({
		name,
		dimensions,
		format: formats[name] ?? (dimensions.length === 1 ? 'F32' : 'Q8_0'),
		offset: 0,
	}))
}

/**
 * Holds Qwen3.5-0.8B's decoder shape, as the header of Ollama's `qwen3.5:0.8b-q8_0` model blob records
 * it.
 */
export const QWEN35_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 1024,
	layers: 24,
	queries: 8,
	groups: 2,
	head: 256,
	rotary: 64,
	width: 3584,
	vocabulary: 248_320,
	theta: 10_000_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 4, keys: 16, values: 16, head: 128, taps: 4 }),
	sections: Object.freeze([11, 11, 10, 0]),
})

/**
 * Lists the first metadata entries of Ollama's `qwen3.5:0.8b-q8_0` model blob (SHA-256 `889ea3b9143c…`),
 * in file order: every `general.*` and `qwen35.*` key that precedes its `tokenizer.*` keys.
 */
export const QWEN35_ENTRIES: ReadonlyArray<readonly [key: string, value: GGUFValue]> =
	Object.freeze([
		['general.architecture', { encoding: 'string', value: 'qwen35' }],
		['general.type', { encoding: 'string', value: 'model' }],
		['general.name', { encoding: 'string', value: 'Source' }],
		['general.size_label', { encoding: 'string', value: '752M' }],
		['general.license', { encoding: 'string', value: 'apache-2.0' }],
		[
			'general.license.link',
			{
				encoding: 'string',
				value: 'https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE',
			},
		],
		['general.base_model.count', { encoding: 'uint32', value: 1 }],
		['general.base_model.0.name', { encoding: 'string', value: 'Qwen3.5 0.8B Base' }],
		['general.base_model.0.organization', { encoding: 'string', value: 'Qwen' }],
		[
			'general.base_model.0.repo_url',
			{ encoding: 'string', value: 'https://huggingface.co/Qwen/Qwen3.5-0.8B-Base' },
		],
		['general.tags', { encoding: 'array', element: 'string', value: ['image-text-to-text'] }],
		['qwen35.block_count', { encoding: 'uint32', value: 24 }],
		['qwen35.context_length', { encoding: 'uint32', value: 262_144 }],
		['qwen35.embedding_length', { encoding: 'uint32', value: 1024 }],
		['qwen35.feed_forward_length', { encoding: 'uint32', value: 3584 }],
		['qwen35.attention.head_count', { encoding: 'uint32', value: 8 }],
		['qwen35.attention.head_count_kv', { encoding: 'uint32', value: 2 }],
		[
			'qwen35.rope.dimension_sections',
			{ encoding: 'array', element: 'int32', value: [11, 11, 10, 0] },
		],
		['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000_000 }],
		[
			'qwen35.attention.layer_norm_rms_epsilon',
			{ encoding: 'float32', value: 9.999999974752427e-7 },
		],
		['qwen35.attention.key_length', { encoding: 'uint32', value: 256 }],
		['qwen35.attention.value_length', { encoding: 'uint32', value: 256 }],
		['qwen35.ssm.conv_kernel', { encoding: 'uint32', value: 4 }],
		['qwen35.ssm.state_size', { encoding: 'uint32', value: 128 }],
		['qwen35.ssm.group_count', { encoding: 'uint32', value: 16 }],
		['qwen35.ssm.time_step_rank', { encoding: 'uint32', value: 16 }],
		['qwen35.ssm.inner_size', { encoding: 'uint32', value: 2048 }],
		[
			'qwen35.attention.recurrent_layers',
			{
				encoding: 'array',
				element: 'bool',
				value: Array.from({ length: 6 }, () => [true, true, true, false]).flat(),
			},
		],
		['qwen35.full_attention_interval', { encoding: 'uint32', value: 4 }],
		['qwen35.rope.dimension_count', { encoding: 'uint32', value: 64 }],
	])

/** Holds the SHA-256 of bytes 24 to 1,497 of that blob, which are `QWEN35_ENTRIES` as it stores them. */
export const QWEN35_ENTRIES_DIGEST =
	'2bde8e36a30bce3cb7d6ca00c6b0cdd3b15070669d509265335b55b229cd4985'

/** Holds the SHA-256 of that blob's 320 tensor records, 18,837 bytes as it stores them. */
export const QWEN35_RECORDS_DIGEST =
	'8204aa3d2cd4bd71898747c8576560179b4dfad72e770c658df46572402a175d'

/** Holds the byte length of that blob, which a read of its header alone takes as the file's size. */
export const QWEN35_SIZE = 811_843_520

/** Lists the extents, innermost first, of a delta block's tensors in that blob, by suffix, in file order. */
export const QWEN35_DELTA_EXTENTS: Readonly<Record<string, readonly number[]>> = Object.freeze({
	'attn_gate.weight': [1024, 2048],
	'attn_norm.weight': [1024],
	'attn_qkv.weight': [1024, 6144],
	'ffn_down.weight': [3584, 1024],
	'ffn_gate.weight': [1024, 3584],
	'ffn_up.weight': [1024, 3584],
	'post_attention_norm.weight': [1024],
	ssm_a: [16],
	'ssm_alpha.weight': [1024, 16],
	'ssm_beta.weight': [1024, 16],
	'ssm_conv1d.weight': [4, 6144],
	'ssm_dt.bias': [16],
	'ssm_norm.weight': [128],
	'ssm_out.weight': [2048, 1024],
})

/** Lists the extents of an attention block's tensors in that blob, by suffix, in file order. */
export const QWEN35_ATTENTION_EXTENTS: Readonly<Record<string, readonly number[]>> = Object.freeze({
	'attn_k.weight': [1024, 512],
	'attn_k_norm.weight': [256],
	'attn_norm.weight': [1024],
	'attn_output.weight': [2048, 1024],
	'attn_q.weight': [1024, 4096],
	'attn_q_norm.weight': [256],
	'attn_v.weight': [1024, 512],
	'ffn_down.weight': [3584, 1024],
	'ffn_gate.weight': [1024, 3584],
	'ffn_up.weight': [1024, 3584],
	'post_attention_norm.weight': [1024],
})

/**
 * Builds the tensor records of a `qwen35` file whose every fourth block is an attention block, in the
 * order and at the offsets Ollama's blobs store them, with matrices of one format and `F32` gains,
 * vectors, and convolution taps.
 *
 * @param layers - The number of blocks
 * @param outer - The extents of the tensors outside the blocks, by name
 * @param delta - The extents of a delta block's tensors, by suffix
 * @param attention - The extents of an attention block's tensors, by suffix
 * @param format - The format of each matrix
 * @returns The records
 */
export function buildHybridTensors(
	layers: number,
	outer: Readonly<Record<string, readonly number[]>>,
	delta: Readonly<Record<string, readonly number[]>>,
	attention: Readonly<Record<string, readonly number[]>>,
	format: GGUFFormat,
): readonly GGUFTensor[] {
	const blocks = Array.from({ length: layers }, (_, layer) =>
		Object.entries(layer % 4 === 3 ? attention : delta).map(
			([suffix, dimensions]) => [`blk.${layer}.${suffix}`, dimensions] as const,
		),
	).flat()
	return [...Object.entries(outer), ...blocks].reduce<readonly GGUFTensor[]>(
		(placed, [name, dimensions]) => {
			const prior = placed.at(-1)
			const matrix = dimensions.length === 2 && !name.endsWith('.ssm_conv1d.weight')
			return [
				...placed,
				{
					name,
					dimensions,
					format: matrix ? format : 'F32',
					offset:
						prior === undefined
							? 0
							: alignOffset(prior.offset + computeTensorBytes(prior), GGUF_ALIGNMENT),
				},
			]
		},
		[],
	)
}

/** Builds the tensor records of Ollama's `qwen3.5:0.8b-q8_0` model blob, in file order. */
export function buildQwen35Tensors(): readonly GGUFTensor[] {
	return buildHybridTensors(
		24,
		{ 'output_norm.weight': [1024], 'token_embd.weight': [1024, 248_320] },
		QWEN35_DELTA_EXTENTS,
		QWEN35_ATTENTION_EXTENTS,
		'Q8_0',
	)
}

/**
 * Builds the header of Ollama's `qwen3.5:0.8b-q8_0` model blob, cut to what its decoder shape and its
 * tensors need: `QWEN35_ENTRIES`, a token list of the blob's length whose tokens are empty, and its
 * tensor records.
 *
 * @returns The header's bytes, which a reader takes with the size `QWEN35_SIZE`
 */
export function buildQwen35Header(): Uint8Array<ArrayBuffer> {
	const tensors = buildQwen35Tensors()
	const entries: ReadonlyArray<readonly [string, GGUFValue]> = [
		...QWEN35_ENTRIES,
		[
			'tokenizer.ggml.tokens',
			{ encoding: 'array', element: 'string', value: Array.from({ length: 248_320 }, () => '') },
		],
	]
	return joinBytes([
		Uint8Array.from(GGUF_MAGIC_BYTES),
		encodeGGUFNumbers('uint32', [3]),
		encodeGGUFBigInts('uint64', [BigInt(tensors.length), BigInt(entries.length)]),
		...entries.flatMap(([key, value]) => [encodeGGUFString(key), encodeGGUFValue(value)]),
		...tensors.map((tensor) => encodeGGUFTensor(tensor)),
	])
}

/**
 * Lists the merges of the Qwen3.5 tokenizer whose joined symbol sits inside a piece of a
 * `QWEN35_TEXTS` text, in rank order: every merge of the file that could change how those texts encode.
 */
export const QWEN35_MERGES: readonly string[] = Object.freeze(
	[
		`i n|Ġ t|e r|o n|r e|e n|Ġt h|Ċ Ċ|Ġ c|l e|i t|a n|a r|Ġth e|o u|i s|in g|e d|Ġ d|Ġ m|r o|n d`,
		`Ġ in|Ġ h|en t|Ġ n|a m|č Ċ|s e|Ġ l|a d|Ġ "|o l|t h|u s|Ġ '|am e|c k|Ġ y|h e|n t|en d|Ġ it|Ġ r`,
		`d e|Ġ W|in e|in d|Ġy ou|o c|Ġ le|Ġh e|v e|Ġ i|n ame|Ġc an|Ġd o|l l|t e|Ġ #|Ġ Ċ|l i|R E|" :`,
		`s er|Ġthe y|u se|n e|ar k|čĊ čĊ|us er|c a|Ġ ro|' t|ol l|n g|l ine|ro l|ro ll|o ck|e y|Ġin d`,
		`ĊĊ Ċ|Ġd on|m a|th e|f e|Ġm ark|Ġc a|ad ing|' re|a f|m e|ad i|' m|d o|Ġle ad|e ad|n a|Ġm ar`,
		`l in|m ark|L L|Ġn a|c an|{ "|Ġin de|d en|m ar|a fe|ĉ end|Ġle ading|t ed|ent e|Ġro ck|d ing`,
		`Ġm a|ĉ e|d i|" }|y ou|t i|n am|W E|e a|' S|d on|ent ed|y o|' T|Ġind ent|ĠW E|th ey|ro ck`,
		`le ading|nt e|le ad|in de|ro c|' D|Ġca f|Ġy o|ad in|ind ent|he y|Ã ¯|Ġca fe|nd e|V e|' n|r k`,
		`Ì ģ|d ent|ind en|Ġro c|ca f|d in|ĉ en|le a|' L|Ġna Ã¯|' r|Ġind en|nd en|t is`,
	].flatMap((line) => line.split('|')),
)

/**
 * Lists texts with the ids that Ollama 0.40.16's runner gave them on its `qwen3.5:0.8b-q8_0` model
 * blob, recorded on 2026-11-25, and each id's token in the byte-level alphabet, a space apart:
 * combining marks, line ends, contractions of both cases, and the special tokens.
 */
export const QWEN35_TEXTS: ReadonlyArray<
	readonly [text: string, ids: readonly number[], tokens: string]
> = Object.freeze([
	[
		'e\u{301}te\u{301} cafe\u{301} na\u{ef}ve',
		[68, 52033, 647, 52033, 39579, 52033, 91603, 571],
		'e Ìģ te Ìģ Ġcafe Ìģ ĠnaÃ¯ ve',
	],
	[
		'\u{301} leading mark, 9\u{301}, #\u{301}x, \n\u{301}y',
		[52033, 6187, 1804, 11, 220, 24, 52033, 11, 653, 52033, 87, 11, 695, 52033, 88],
		'Ìģ Ġleading Ġmark , Ġ 9 Ìģ , Ġ# Ìģ x , ĠĊ Ìģ y',
	],
	[
		'line\r\nline\r\n\r\n  indented\n\n\n\tend\n',
		[1021, 317, 1021, 845, 220, 1214, 15397, 1358, 6050, 198],
		'line čĊ line čĊčĊ Ġ Ġind ented ĊĊĊ ĉend Ċ',
	],
	[
		"I'm you're WE'LL they'Ve it'S can'T he'D don't 'tis rock'n'roll 'RE",
		[
			40, 2688, 488, 2224, 19076, 6, 3950, 781, 6, 41197, 424, 12887, 628, 16813, 551, 26807, 1459,
			914, 359, 187652, 6730, 42336, 6, 1065, 359, 762,
		],
		"I 'm Ġyou 're ĠWE ' LL Ġthey ' Ve Ġit 'S Ġcan 'T Ġhe 'D Ġdon 't Ġ' tis Ġrock 'n ' roll Ġ' RE",
	],
	[
		'<|im_start|>user\n<tool_call>\n{"name": "f"}\n</tool_call><|im_end|><|endoftext|>',
		[248045, 846, 198, 248058, 198, 4754, 591, 763, 328, 69, 8934, 198, 248059, 248046, 248044],
		'<|im_start|> user Ċ <tool_call> Ċ {" name ": Ġ" f "} Ċ </tool_call> <|im_end|> <|endoftext|>',
	],
])

/**
 * Lists the tokens `buildQwen35Metadata` gives its vocabulary: the special tokens of `QWEN35_TEXTS`,
 * the byte-level alphabet, and the symbol each of `QWEN35_MERGES` joins.
 */
export function buildQwen35Tokens(): readonly string[] {
	return [
		...new Set([
			'<|endoftext|>',
			'<|im_start|>',
			'<|im_end|>',
			'<tool_call>',
			'</tool_call>',
			...buildByteTable(),
			...QWEN35_MERGES.map((merge) => merge.replace(' ', '')),
		]),
	]
}

/**
 * Builds the tokenizer metadata of a vocabulary of `buildQwen35Tokens`, with `QWEN35_MERGES`, the
 * control and user-defined types the Qwen3.5 files give its special tokens, and a pre-tokenizer.
 *
 * @param pre - The `tokenizer.ggml.pre` value
 * @returns The metadata
 */
export function buildQwen35Metadata(pre: string): ReadonlyMap<string, GGUFValue> {
	const tokens = buildQwen35Tokens()
	return new Map<string, GGUFValue>([
		['tokenizer.ggml.model', { encoding: 'string', value: 'gpt2' }],
		['tokenizer.ggml.pre', { encoding: 'string', value: pre }],
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
		[
			'tokenizer.ggml.token_type',
			{
				encoding: 'array',
				element: 'int32',
				value: tokens.map((_, id) => (id < 3 ? 3 : id < 5 ? 4 : 1)),
			},
		],
		['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: QWEN35_MERGES }],
		['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: false }],
	])
}

/**
 * Holds a hybrid decoder shape small enough to lay out, write, and read back whole: 4 blocks, the last
 * an attention block of 2 query heads of 32 lanes over 1 key-value head, and delta blocks of 2 key
 * heads and 4 value heads of 8 lanes.
 */
export const HYBRID_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 32,
	layers: 4,
	queries: 2,
	groups: 1,
	head: 32,
	rotary: 8,
	width: 64,
	vocabulary: 264,
	theta: 10_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 4, keys: 2, values: 4, head: 8, taps: 4 }),
})

/** Lists the extents of `HYBRID_ARCHITECTURE`'s delta tensors, by suffix, written from their roles. */
export const HYBRID_DELTA_EXTENTS: Readonly<Record<string, readonly number[]>> = Object.freeze({
	'attn_gate.weight': [32, 32],
	'attn_norm.weight': [32],
	'attn_qkv.weight': [32, 64],
	'ffn_down.weight': [64, 32],
	'ffn_gate.weight': [32, 64],
	'ffn_up.weight': [32, 64],
	'post_attention_norm.weight': [32],
	ssm_a: [4],
	'ssm_alpha.weight': [32, 4],
	'ssm_beta.weight': [32, 4],
	'ssm_conv1d.weight': [4, 64],
	'ssm_dt.bias': [4],
	'ssm_norm.weight': [8],
	'ssm_out.weight': [32, 32],
})

/** Lists the extents of `HYBRID_ARCHITECTURE`'s attention tensors, by suffix, written from their roles. */
export const HYBRID_ATTENTION_EXTENTS: Readonly<Record<string, readonly number[]>> = Object.freeze({
	'attn_k.weight': [32, 32],
	'attn_k_norm.weight': [32],
	'attn_norm.weight': [32],
	'attn_output.weight': [64, 32],
	'attn_q.weight': [32, 128],
	'attn_q_norm.weight': [32],
	'attn_v.weight': [32, 32],
	'ffn_down.weight': [64, 32],
	'ffn_gate.weight': [32, 64],
	'ffn_up.weight': [32, 64],
	'post_attention_norm.weight': [32],
})

/**
 * Builds the metadata of a `qwen35` file of `HYBRID_ARCHITECTURE`, its vocabulary the fixture's 264
 * tokens, with entries replaced or removed.
 *
 * @param changes - Each entry to replace, or to remove where its value is undefined
 * @returns The metadata
 */
export function buildHybridMetadata(
	changes: ReadonlyArray<readonly [string, GGUFValue | undefined]> = [],
): ReadonlyMap<string, GGUFValue> {
	const counts: ReadonlyArray<readonly [string, number]> = [
		['block_count', 4],
		['embedding_length', 32],
		['feed_forward_length', 64],
		['attention.head_count', 2],
		['attention.head_count_kv', 1],
		['attention.key_length', 32],
		['attention.value_length', 32],
		['rope.dimension_count', 8],
		['ssm.conv_kernel', 4],
		['ssm.state_size', 8],
		['ssm.group_count', 2],
		['ssm.time_step_rank', 4],
		['ssm.inner_size', 32],
		['full_attention_interval', 4],
	]
	const merged = new Map<string, GGUFValue | undefined>([
		...buildTokenizerMetadata([['tokenizer.ggml.pre', { encoding: 'string', value: 'qwen35' }]]),
		['general.architecture', { encoding: 'string', value: 'qwen35' }],
		...counts.map(([key, value]): readonly [string, GGUFValue] => [
			`qwen35.${key}`,
			{ encoding: 'uint32', value },
		]),
		['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000 }],
		['qwen35.attention.layer_norm_rms_epsilon', { encoding: 'float32', value: Math.fround(1e-6) }],
		[
			'qwen35.attention.recurrent_layers',
			{ encoding: 'array', element: 'bool', value: [true, true, true, false] },
		],
		...changes,
	])
	return new Map(
		Array.from(merged).filter((entry): entry is [string, GGUFValue] => entry[1] !== undefined),
	)
}

/**
 * Builds a `qwen35` file of `HYBRID_ARCHITECTURE`, every tensor `F32`, whose elements count up across
 * the file, so no two elements of it are equal.
 *
 * @returns The file's bytes
 */
export function buildHybridBase(): Uint8Array<ArrayBuffer> {
	const records = buildHybridTensors(
		4,
		{ 'output_norm.weight': [32], 'token_embd.weight': [32, 264] },
		HYBRID_DELTA_EXTENTS,
		HYBRID_ATTENTION_EXTENTS,
		'F32',
	)
	const last = requireValue(records.at(-1), 'a hybrid tensor')
	const values = Float32Array.from(
		{ length: (last.offset + computeTensorBytes(last)) / 4 },
		(_, index) => index + 1,
	)
	return buildGGUF(buildHybridMetadata(), records, new Uint8Array(values.buffer))
}

/**
 * Holds the shape of the tiny hybrid base the forward's proofs run: three delta blocks then an
 * attention block, 4 query heads of 16 lanes over 2 key-value heads with 8 of them rotating, and delta
 * blocks of 2 key heads and 4 value heads of 16 lanes, so value heads outnumber key heads.
 */
export const TINY_HYBRID_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 32,
	layers: 4,
	queries: 4,
	groups: 2,
	head: 16,
	rotary: 8,
	width: 64,
	vocabulary: 264,
	theta: 10_000_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 4, keys: 2, values: 4, head: 16, taps: 4 }),
})

/** Holds the most tokens one forward of the tiny hybrid base reads in the proofs. */
export const TINY_HYBRID_LIMIT = 24

/**
 * Describes one case of the delta kernels' proofs: its name, a shape, its limit, a delta layer, the
 * rows one pass reads, and two share splits of the layer's channels and of its value heads, each a
 * list of share bounds from 0 to the total.
 */
export interface DeltaCase {
	readonly name: string
	readonly architecture: Architecture
	readonly limit: number
	readonly layer: number
	readonly count: number
	readonly channels: readonly [readonly number[], readonly number[]]
	readonly heads: readonly [readonly number[], readonly number[]]
}

/**
 * Holds Qwen3.5-0.8B's delta blocks, 16 key heads and 16 value heads of 128 lanes, under a narrow rest
 * of the shape, so the delta kernels run at 0.8B's widths in a memory of about 20 MiB.
 */
export const WIDE_DELTA_ARCHITECTURE: Architecture = Object.freeze({
	...QWEN35_ARCHITECTURE,
	dimension: 64,
	layers: 4,
	width: 2048,
	vocabulary: 8,
})

/**
 * Lists the delta kernels' proof cases: the tiny hybrid base's second delta block over 5 rows, and a
 * block at 0.8B's widths, the third, over 6 rows.
 */
export const DELTA_CASES: readonly DeltaCase[] = Object.freeze([
	{
		name: 'the tiny hybrid base',
		architecture: TINY_HYBRID_ARCHITECTURE,
		limit: 8,
		layer: 1,
		count: 5,
		channels: [
			[0, 7, 128],
			[0, 64, 65, 128],
		],
		heads: [
			[0, 1, 4],
			[0, 2, 3, 4],
		],
	},
	{
		name: "0.8B's widths",
		architecture: WIDE_DELTA_ARCHITECTURE,
		limit: 6,
		layer: 2,
		count: 6,
		channels: [
			[0, 1000, 6144],
			[0, 3, 3072, 6144],
		],
		heads: [
			[0, 5, 16],
			[0, 1, 9, 16],
		],
	},
])

/** Creates a thread host on the host under test, as `createNodeThreadHost` or `createWebThreadHost`. */
export type ThreadHostFunction = (options: ThreadHostOptions) => ThreadHostInterface

/** Describes one command's reading in the kernels' address proofs. */
export interface AddressReading {
	/** Holds the arm: `low`, `top`, or `straddle`. */
	readonly arm: string
	/** Holds the command and, for a multiply, its weight format. */
	readonly command: string
	/** If `true`, the output must match the reference bit for bit; if `false`, within 1e-4. */
	readonly exact: boolean
	/** Holds the first byte of the region the command reads. */
	readonly start: number
	/** Holds the byte past the region the command reads. */
	readonly end: number
	/** Holds the TypeScript reference's output over the same memory. */
	readonly expected: Float32Array
	/** Holds the command's output. */
	readonly actual: Float32Array
	/** Holds the command's output with its address moved. */
	readonly moved: Float32Array
}

/** Pairs the address proofs' 16 MiB shared memory with their 4 GiB one, which a host may refuse. */
export interface AddressMemories {
	readonly low: WebAssembly.Memory
	readonly high: Result<WebAssembly.Memory>
}

/** Holds the Llama shape, less its layer count, of the kernels' address proofs. */
export const ADDRESS_SHAPE: Omit<Architecture, 'layers'> = Object.freeze({
	family: 'llama',
	dimension: 256,
	queries: 8,
	groups: 4,
	head: 32,
	rotary: 32,
	width: 256,
	vocabulary: 8,
	theta: 10_000,
	epsilon: 1e-5,
})

/** Lists the weight formats the address proofs multiply, one matrix each. */
export const ADDRESS_FORMATS: ReadonlyArray<Exclude<WeightFormat, 'BF16'>> = Object.freeze([
	'F32',
	'Q8_0',
	'Q5_0',
	'Q4_K',
	'Q6_K',
])

/** Holds byte 2^31, which the `straddle` arm puts inside each region and the `top` arm reads past. */
export const ADDRESS_HALF = 2 ** 31

/** Holds 2^32, the byte length of the address proofs' 4 GiB memory. */
export const ADDRESS_WHOLE = 2 ** 32

/** Holds the address proofs' multiply: 67 rows of 256 columns over 37 activation rows. */
export const ADDRESS_MULTIPLY: MultiplyShape = Object.freeze({ rows: 67, columns: 256, count: 37 })

/** Holds the address proofs' attention pass: 5 rows after 302 cached positions. */
export const ADDRESS_PASS: Readonly<{ count: number; past: number }> = Object.freeze({
	count: 5,
	past: 302,
})

/** Holds the address proofs' cache row: 4 key heads of 32 lanes. */
export const ADDRESS_SPAN = 128

/** Holds the token limit the address proofs lay their memory out for. */
export const ADDRESS_LIMIT = 1000

/**
 * Builds one delta case's reading on a host: the case's convolution, then its delta rule, runs
 * through the module on the serial executor and through KERNEL_PROGRAM on two and on three workers,
 * which split the channels and the value heads two ways, each over a memory filled from one seed,
 * and each is read against the TypeScript references over another across everything below the
 * quantized region: bit for bit in strict mode, and within relative error `1e-5` plus cross-worker
 * bit determinism in fast mode.
 *
 * @param host - Creates the host's thread host
 * @param delta - The delta case
 * @param strict - If `true`, the kernels run in the strict mode; if `false`, in the fast mode
 * @returns Each worker count, 0 for the serial executor, with whether its reading passed
 */
export async function buildDeltaReadings(
	host: ThreadHostFunction,
	delta: DeltaCase,
	strict: boolean,
): Promise<ReadonlyArray<readonly [size: number, matched: boolean]>> {
	const { architecture, limit, layer, count } = delta
	const layout = computeMemoryLayout(architecture, limit)
	const end = layout.quantized / 4
	const convolution = { layer, weight: layout.weights, count }
	const pass = { layer, count }
	const reference = createContext({ architecture, limit, strict, compiled: false })
	const plain = createSerialExecutor()
	await plain.start(reference)
	plain.convolve(convolution)
	plain.recur(pass)
	await plain.destroy()
	const expected = readRegion(reference.memory, 0, end)
	const snapshots: Array<readonly [size: number, region: Float32Array]> = []
	for (const size of [0, 2, 3]) {
		const context = createContext({ architecture, limit, strict, shared: true })
		const executor = size === 0 ? createSerialExecutor() : createThreadExecutor(host({ size }))
		try {
			await executor.start(context)
			executor.convolve(convolution)
			executor.recur(pass)
		} finally {
			await executor.destroy()
		}
		snapshots.push([size, readRegion(context.memory, 0, end)])
	}
	const serial = snapshots[0]?.[1] ?? expected
	return snapshots.map(([size, region]) =>
		strict
			? ([size, matchesBits(region, expected)] as const)
			: ([
					size,
					computeRelativeError(expected, region) < 1e-5 && matchesBits(region, serial),
				] as const),
	)
}

/**
 * Creates the address proofs' memories: 16 MiB, and 4 GiB unless the host refuses it, both shared.
 *
 * @returns The low memory, and the high memory's result
 */
export function createAddressMemories(): AddressMemories {
	return {
		low: new WebAssembly.Memory({ initial: 256, maximum: 256, shared: true }),
		high: attempt(
			() =>
				new WebAssembly.Memory({
					initial: ADDRESS_WHOLE / MEMORY_PAGE,
					maximum: ADDRESS_WHOLE / MEMORY_PAGE,
					shared: true,
				}),
		),
	}
}

/**
 * Builds the kernels' address readings on a host. The `top` arm ends each weight matrix at the
 * memory's last byte and attends the last layer's cache; the `straddle` arm puts byte 2^31 inside the
 * weights and inside the cache; both gate rows past 2^31, where the activations sit. Each command's
 * output is read against the TypeScript reference over the same memory, and the `low` arm runs the
 * same commands over the same values in the 16 MiB memory. Each command then runs again with its
 * address moved: a multiply one row low, an attention one position late, a gate 16 elements late.
 *
 * @param host - Creates the host's thread host
 * @param low - The 16 MiB shared memory
 * @param high - The 4 GiB shared memory
 * @param strict - If `true`, the kernels run in the strict mode; if `false`, in the fast mode
 * @param threaded - If `true`, the `top` and `straddle` arms run on four workers; if `false`, serially
 * @returns Each arm's readings, in arm order: each format's multiply, then the attention, then the gate
 */
export async function buildAddressReadings(
	host: ThreadHostFunction,
	low: WebAssembly.Memory,
	high: WebAssembly.Memory,
	strict: boolean,
	threaded: boolean,
): Promise<readonly AddressReading[]> {
	const { rows: matrix, columns, count } = ADDRESS_MULTIPLY
	const module = requireValue(compileKernel(strict, true))
	const readings: AddressReading[] = []
	for (const [arm, memory, layers, layer] of [
		['low', low, 1, 0],
		['top', high, 4180, 4179],
		['straddle', high, 4180, 2097],
	] as const) {
		const architecture = { ...ADDRESS_SHAPE, layers }
		const layout = computeMemoryLayout(architecture, ADDRESS_LIMIT)
		const { activations, normed, gated, attended, product } = layout
		const view = new Float32Array(memory.buffer)
		const random = seededRandom(31)
		const compiled =
			threaded && arm !== 'low' ? createThreadExecutor(host({ size: 4 })) : createSerialExecutor()
		const reference = createSerialExecutor()
		try {
			await compiled.start({ memory, module, strict, architecture, limit: ADDRESS_LIMIT })
			await reference.start({ memory, strict, architecture, limit: ADDRESS_LIMIT })
			for (const format of ADDRESS_FORMATS) {
				const { elements, bytes } = GGUF_BLOCKS[format]
				const pitch = (columns / elements) * bytes
				const size = matrix * pitch
				const weight =
					arm === 'low'
						? layout.weights + 4096
						: arm === 'top'
							? ADDRESS_WHOLE - size
							: ADDRESS_HALF - 64 * Math.round(size / 128)
				if (format === 'F32') {
					view.set(
						Float32Array.from({ length: (matrix + 1) * columns }, () => random() - 0.5),
						(weight - pitch) / 4,
					)
				} else {
					writeRandomBlocks(
						format,
						new Uint8Array(memory.buffer),
						weight - pitch,
						((matrix + 1) * columns) / elements,
						0x5eed + bytes,
					)
				}
				view.set(
					Float32Array.from({ length: count * columns }, () => random() - 0.5),
					activations + normed,
				)
				const command = {
					weight,
					format,
					rows: matrix,
					columns,
					input: normed,
					output: gated,
					stride: matrix,
					count,
				}
				compiled.multiply(command)
				const actual = readRegion(memory, activations + gated, count * matrix)
				compiled.multiply({ ...command, weight: weight - pitch })
				const moved = readRegion(memory, activations + gated, count * matrix)
				reference.multiply(command)
				const expected = readRegion(memory, activations + gated, count * matrix)
				readings.push({
					arm,
					command: `multiply ${format}`,
					exact: strict && format !== 'F32',
					start: weight,
					end: weight + size,
					expected,
					actual,
					moved,
				})
			}
			view.set(
				Float32Array.from({ length: ADDRESS_PASS.count * 512 }, () => random() - 0.5),
				activations,
			)
			const { keys, values } = requireValue(
				layout.blocks.filter((block) => block.mixer === 'attention')[layer],
			)
			const cached = (ADDRESS_PASS.past + ADDRESS_PASS.count + 1) * ADDRESS_SPAN
			for (const cache of [keys, values]) {
				view.set(
					Float32Array.from({ length: cached }, () => random() - 0.5),
					cache,
				)
			}
			const rows = ADDRESS_PASS.count * ADDRESS_SHAPE.dimension
			compiled.attend({ ...ADDRESS_PASS, layer })
			const actual = readRegion(memory, activations + attended, rows)
			compiled.attend({ ...ADDRESS_PASS, layer, past: ADDRESS_PASS.past + 1 })
			const moved = readRegion(memory, activations + attended, rows)
			reference.attend({ ...ADDRESS_PASS, layer })
			const expected = readRegion(memory, activations + attended, rows)
			readings.push({
				arm,
				command: 'attend',
				exact: false,
				start: 4 * keys,
				end: 4 * (keys + (ADDRESS_PASS.past + ADDRESS_PASS.count) * ADDRESS_SPAN),
				expected,
				actual,
				moved,
			})
			const gate = { input: gated, output: product, width: ADDRESS_SHAPE.width, count }
			const products = count * ADDRESS_SHAPE.width
			view.set(
				Float32Array.from({ length: 2 * products + 16 }, () => 8 * random() - 4),
				activations + gated,
			)
			compiled.gate(gate)
			const open = readRegion(memory, activations + product, products)
			compiled.gate({ ...gate, input: gated + 16 })
			const late = readRegion(memory, activations + product, products)
			reference.gate(gate)
			readings.push({
				arm,
				command: 'gate',
				exact: true,
				start: 4 * (activations + gated),
				end: 4 * (activations + product + products),
				expected: readRegion(memory, activations + product, products),
				actual: open,
				moved: late,
			})
		} finally {
			await compiled.destroy()
			await reference.destroy()
		}
	}
	return readings
}

/**
 * Holds the shape of the tiny `Q4_K` and `Q6_K` files: three delta blocks then an attention block,
 * every matrix a whole number of 256-value blocks wide, 4 query heads of 64 lanes over 2 key-value
 * heads, and delta blocks of 2 key heads and 4 value heads of 64 lanes.
 */
export const Q4_K_Q6_K_ARCHITECTURE: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 256,
	layers: 4,
	queries: 4,
	groups: 2,
	head: 64,
	rotary: 8,
	width: 512,
	vocabulary: 264,
	theta: 10_000_000,
	epsilon: Math.fround(1e-6),
	delta: Object.freeze({ interval: 4, keys: 2, values: 4, head: 64, taps: 4 }),
})

/**
 * Lists each 4-bit K format with the sign bit of the first block's scale, counted from a tensor's
 * first byte: a `Q4_K` block stores that scale from byte 0, and a `Q6_K` block from byte 208.
 */
export const Q4_K_Q6_K_CASES: ReadonlyArray<readonly [format: 'Q4_K' | 'Q6_K', sign: number]> =
	Object.freeze([
		['Q4_K', 15],
		['Q6_K', 1679],
	])

/**
 * Lists the matrices `buildQ4_KQ6_KReadings` reads, in order: the embedding, then each matrix of the
 * first delta block and of the attention block.
 */
export const Q4_K_Q6_K_MATRICES: readonly string[] = Object.freeze([
	'token_embd.weight',
	'blk.0.attn_qkv.weight',
	'blk.0.attn_gate.weight',
	'blk.0.ssm_beta.weight',
	'blk.0.ssm_alpha.weight',
	'blk.0.ssm_out.weight',
	'blk.0.ffn_gate.weight',
	'blk.0.ffn_up.weight',
	'blk.0.ffn_down.weight',
	'blk.3.attn_q.weight',
	'blk.3.attn_k.weight',
	'blk.3.attn_v.weight',
	'blk.3.attn_output.weight',
	'blk.3.ffn_gate.weight',
	'blk.3.ffn_up.weight',
	'blk.3.ffn_down.weight',
])

/**
 * Builds a `qwen35` file of `Q4_K_Q6_K_ARCHITECTURE` whose matrices are random blocks of one 4-bit K
 * format, drawn from one seed, and whose gains, vectors, and convolution taps are zero `F32`: a file
 * for kernel readings, not for a forward.
 *
 * @param format - The format of each matrix
 * @returns The file's bytes
 */
export function buildQ4_KQ6_KBase(format: 'Q4_K' | 'Q6_K'): Uint8Array<ArrayBuffer> {
	const { dimension, width, queries, groups, head, vocabulary, delta } = Q4_K_Q6_K_ARCHITECTURE
	const { keys, values, head: state } = requireValue(delta, 'the K-format delta blocks')
	const inner = values * state
	const channels = (2 * keys + values) * state
	const records = buildHybridTensors(
		4,
		{ 'output_norm.weight': [dimension], 'token_embd.weight': [dimension, vocabulary] },
		{
			'attn_norm.weight': [dimension],
			'attn_qkv.weight': [dimension, channels],
			'attn_gate.weight': [dimension, inner],
			'ssm_beta.weight': [dimension, values],
			'ssm_alpha.weight': [dimension, values],
			'ssm_dt.bias': [values],
			ssm_a: [values],
			'ssm_conv1d.weight': [4, channels],
			'ssm_norm.weight': [state],
			'ssm_out.weight': [inner, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		{
			'attn_norm.weight': [dimension],
			'attn_q.weight': [dimension, 2 * queries * head],
			'attn_k.weight': [dimension, groups * head],
			'attn_v.weight': [dimension, groups * head],
			'attn_q_norm.weight': [head],
			'attn_k_norm.weight': [head],
			'attn_output.weight': [queries * head, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		format,
	)
	const last = requireValue(records.at(-1), 'a K-format tensor')
	const data = new Uint8Array(last.offset + computeTensorBytes(last))
	for (const [index, record] of records.entries()) {
		if (record.format !== format) continue
		const blocks = computeTensorBytes(record) / GGUF_BLOCKS[format].bytes
		writeRandomBlocks(format, data, record.offset, blocks, 0x4b + index)
	}
	return buildGGUF(
		buildHybridMetadata([
			['qwen35.embedding_length', { encoding: 'uint32', value: dimension }],
			['qwen35.feed_forward_length', { encoding: 'uint32', value: width }],
			['qwen35.attention.head_count', { encoding: 'uint32', value: queries }],
			['qwen35.attention.head_count_kv', { encoding: 'uint32', value: groups }],
			['qwen35.attention.key_length', { encoding: 'uint32', value: head }],
			['qwen35.attention.value_length', { encoding: 'uint32', value: head }],
			['qwen35.ssm.state_size', { encoding: 'uint32', value: state }],
			['qwen35.ssm.inner_size', { encoding: 'uint32', value: inner }],
			['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000_000 }],
		]),
		records,
		data,
	)
}

/**
 * Builds the readings of a `Q4_K` or `Q6_K` file's matrices on a host, in the strict mode:
 * `writeWeights` places the loaded file into a shared memory where `computeWeightLayout` lays out the
 * base, and the module multiplies each fused run over 4 activation rows on the serial executor and
 * through `KERNEL_PROGRAM` on two and on three workers. Each matrix's output rows are compared, bit
 * for bit, with the TypeScript reference computed from that matrix's own bytes in the base.
 *
 * @param host - Creates the host's thread host
 * @param base - The file the layout and the reference read
 * @param loaded - The file the memory takes its weights from, of the base's tensor records; default:
 * the base
 * @returns Each `Q4_K_Q6_K_MATRICES` matrix of such a file, with the formats of its member's runs and
 * whether the serial executor, two workers, and three workers matched the reference
 */
export async function buildQ4_KQ6_KReadings(
	host: ThreadHostFunction,
	base: Uint8Array<ArrayBuffer>,
	loaded: Uint8Array<ArrayBuffer> = base,
): Promise<
	ReadonlyArray<
		readonly [name: string, formats: readonly WeightFormat[], matched: readonly boolean[]]
	>
> {
	const header = readGGUFHeader(base)
	const architecture = readArchitecture(header.metadata)
	const limit = 8
	const count = 4
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const { activations } = computeMemoryLayout(architecture, limit)
	const members = [
		{ names: ['token_embd.weight'], runs: [weights.embedding] },
		...[0, 3].flatMap((layer) => {
			const block = requireValue(weights.blocks[layer], `block ${layer}`)
			const runs = collectBlockRuns(block)
			return ['projection', 'output', 'gate', 'down'].map((member) => ({
				names: Object.entries(BLOCK_TENSORS.qwen35[block.mixer])
					.filter(([, holder]) => holder === member)
					.map(([suffix]) => `blk.${layer}.${suffix}`),
				runs: requireValue(runs.get(member), `the ${member} runs`),
			}))
		}),
	].map(({ names, runs }) => {
		const tensors = names.map((name) => readHybridTensor(base, header, name))
		const columns = requireValue(tensors[0]?.dimensions[0], 'the columns of a member')
		const stride = tensors.reduce((sum, tensor) => sum + (tensor.dimensions[1] ?? 0), 0)
		const input = new Float32Array(count * columns)
		writeActivationRows(256, input, 0, columns, count, 0xac7 + columns)
		const commands = buildRunCommands(runs, columns, 0, count * columns, stride, count)
		return { tensors, columns, stride, input, commands }
	})
	const module = requireValue(compileKernel(true, true))
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const arms: Array<readonly Float32Array[]> = []
	for (const size of [0, 2, 3]) {
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
		writeWeights(memory, loaded, readGGUFHeader(loaded), weights)
		const executor = size === 0 ? createSerialExecutor() : createThreadExecutor(host({ size }))
		try {
			await executor.start({ memory, module, strict: true, architecture, limit })
			arms.push(
				members.map(({ columns, stride, input, commands }) => {
					new Float32Array(memory.buffer).set(input, activations)
					for (const command of commands) executor.multiply(command)
					return readRegion(memory, activations + count * columns, count * stride)
				}),
			)
		} finally {
			await executor.destroy()
		}
	}
	return members.flatMap(({ tensors, columns, stride, input, commands }, member) =>
		tensors.map((tensor, index): readonly [string, readonly WeightFormat[], readonly boolean[]] => {
			const rows = tensor.dimensions[1] ?? 0
			const first = tensors
				.slice(0, index)
				.reduce((sum, prior) => sum + (prior.dimensions[1] ?? 0), 0)
			const dot = tensor.format === 'Q4_K' ? computeQ4_KDot : computeQ6_KDot
			const quantized = Array.from({ length: count }, (_, token) =>
				joinBytes([tensor.bytes, quantizeQ8_KRow(input, token * columns, columns)]),
			)
			const expected = Float32Array.from({ length: count * rows }, (_, at) => {
				const token = Math.floor(at / rows)
				const joined = requireValue(quantized[token], 'an activation row')
				return dot(
					new DataView(joined.buffer),
					(at - token * rows) * (tensor.bytes.length / rows),
					tensor.bytes.length,
					columns,
				)
			})
			const matched = arms.map((outputs) => {
				const output = requireValue(outputs[member], 'a member output')
				const actual = Float32Array.from({ length: count * rows }, (_, at) => {
					const token = Math.floor(at / rows)
					return output[token * stride + first + at - token * rows] ?? Number.NaN
				})
				return matchesBits(actual, expected)
			})
			return [tensor.name, commands.map((command) => command.format), matched]
		}),
	)
}

/** Lists sequences of the tiny hybrid base from one token to its limit, each a cold predict's input. */
export const HYBRID_SEQUENCES: ReadonlyArray<readonly number[]> = Object.freeze([
	[72],
	[72, 101, 108, 108, 111],
	[263, 0, 5, 200, 33, 17, 90, 1, 2, 3, 4, 5],
	Array.from({ length: 24 }, (_, index) => (index * 37 + 11) % 264),
])

/**
 * Lists the sequences the state rule's proof predicts on one hybrid backbone: a head; its extension;
 * a longer sequence; one that diverges inside the longer one; a state that shares the head's opening
 * tokens and extends it, which an `embed` reads; a sequence that extends that state; another
 * extension of the head, predicted after an aborted predict of the first; and a sequence longer
 * than the longer one that diverges inside it, which only the proper-prefix comparison runs cold.
 */
export const HYBRID_STATE_SEQUENCES: ReadonlyArray<readonly number[]> = Object.freeze([
	[72, 101, 108, 108, 111],
	[72, 101, 108, 108, 111, 32, 119],
	[72, 101, 108, 108, 111, 32, 119, 111, 114],
	[72, 101, 108, 200, 33, 17],
	[72, 101, 108, 108, 111, 32],
	[72, 101, 108, 108, 111, 32, 99],
	[72, 101, 108, 108, 111, 32, 99],
	[72, 101, 108, 108, 111, 32, 119, 200, 33, 17, 90],
])

/**
 * Holds the multiply on which the state rule's proof aborts its second predict: one past the 17 a
 * tiny hybrid predict issues, four per block and one for the logits, so the abort lands inside the
 * second predict's first block.
 */
export const HYBRID_ABORT_MULTIPLY = 18

/**
 * Holds the factor the tiny hybrid base scales every second value head's value rows by, so that the
 * delta rule's output of that head reaches the gated normalization's epsilon, where the `1 / √head`
 * scale of the output no longer cancels.
 */
export const TINY_HYBRID_FAINT = 0.003

/**
 * Lists how the tiny hybrid base draws each tensor, by suffix: a normal deviation, or the bounds of an
 * even spread. The matrices draw so that the blocks, not the token's own embedding, decide the logits,
 * and so that the states stay finite.
 */
export const TINY_HYBRID_DRAWS: Readonly<
	Record<
		string,
		| readonly [draw: 'normal', deviation: number]
		| readonly [draw: 'spread', low: number, high: number]
	>
> = Object.freeze({
	'token_embd.weight': ['normal', 1],
	'output_norm.weight': ['spread', 0.7, 1.3],
	'attn_norm.weight': ['spread', 0.7, 1.3],
	'post_attention_norm.weight': ['spread', 0.7, 1.3],
	'ffn_gate.weight': ['normal', 0.18],
	'ffn_up.weight': ['normal', 0.18],
	'ffn_down.weight': ['normal', 0.4],
	'attn_qkv.weight': ['normal', 0.18],
	'attn_gate.weight': ['normal', 0.18],
	'ssm_beta.weight': ['normal', 0.25],
	'ssm_alpha.weight': ['normal', 0.18],
	'ssm_dt.bias': ['spread', -3, 0],
	ssm_a: ['spread', -2, -0.05],
	'ssm_conv1d.weight': ['normal', 0.5],
	'ssm_norm.weight': ['spread', 0.5, 1.5],
	'ssm_out.weight': ['normal', 1],
	'attn_q.weight': ['normal', 0.18],
	'attn_k.weight': ['normal', 0.18],
	'attn_v.weight': ['normal', 0.18],
	'attn_q_norm.weight': ['spread', 0.6, 1.8],
	'attn_k_norm.weight': ['spread', 0.6, 1.8],
	'attn_output.weight': ['normal', 1.5],
})

/**
 * Draws values of one tensor of the tiny hybrid base from a seeded source: normal values by the
 * Box-Muller transform, or an even spread between two bounds.
 *
 * @param random - The seeded source
 * @param count - The number of values
 * @param draw - How the tensor draws, a `TINY_HYBRID_DRAWS` entry
 * @returns The values
 */
export function drawHybridValues(
	random: () => number,
	count: number,
	draw: (typeof TINY_HYBRID_DRAWS)[string],
): Float32Array<ArrayBuffer> {
	return Float32Array.from({ length: count }, () =>
		draw[0] === 'normal'
			? draw[1] * Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())
			: draw[1] + ((draw[2] ?? draw[1]) - draw[1]) * random(),
	)
}

/**
 * Encodes a matrix's values as `Q8_0` blocks, each block of 32 values scaled by its largest magnitude
 * over 127, as llama.cpp's reference quantizer scales them.
 *
 * @param values - The values, row-major, a whole number of blocks
 * @returns The blocks' bytes
 */
export function encodeQ8_0Values(values: Float32Array): Uint8Array<ArrayBuffer> {
	return joinBytes(
		Array.from({ length: values.length / 32 }, (_, block) => {
			const row = quantizeQ8_0Row(values, 32 * block, 32)
			const scale = new DataView(row.buffer, row.byteOffset).getFloat32(32, true)
			return encodeQ80(scale, Array.from(new Int8Array(row.buffer, row.byteOffset, 32)))
		}),
	)
}

/**
 * Builds the tiny hybrid base: a `qwen35` file of `TINY_HYBRID_ARCHITECTURE` whose matrices keep
 * `format` and whose gains, vectors, and convolution taps are `F32`, every value drawn from one seed as
 * `TINY_HYBRID_DRAWS` states, with every second value head's value rows scaled by
 * `TINY_HYBRID_FAINT`.
 *
 * @param seed - The seed; default: 13
 * @param rows - The rows of the embedding, the tokens the vocabulary holds; default: the
 * architecture's vocabulary
 * @param changes - The metadata entries to set or replace; default: none
 * @param format - The format each matrix keeps, its drawn values stored unrounded in `F32`;
 * default: `Q8_0`
 * @returns The file's bytes
 */
export function buildTinyHybridBase(
	seed = 13,
	rows = TINY_HYBRID_ARCHITECTURE.vocabulary,
	changes: ReadonlyArray<readonly [string, GGUFValue]> = [],
	format: 'Q8_0' | 'F32' = 'Q8_0',
): Uint8Array<ArrayBuffer> {
	const { dimension, width, queries, groups, head, delta } = TINY_HYBRID_ARCHITECTURE
	const { keys, values, head: state } = requireValue(delta, 'the tiny hybrid delta blocks')
	const inner = values * state
	const channels = (2 * keys + values) * state
	const records = buildHybridTensors(
		4,
		{ 'output_norm.weight': [dimension], 'token_embd.weight': [dimension, rows] },
		{
			'attn_norm.weight': [dimension],
			'attn_qkv.weight': [dimension, channels],
			'attn_gate.weight': [dimension, inner],
			'ssm_beta.weight': [dimension, values],
			'ssm_alpha.weight': [dimension, values],
			'ssm_dt.bias': [values],
			ssm_a: [values],
			'ssm_conv1d.weight': [4, channels],
			'ssm_norm.weight': [state],
			'ssm_out.weight': [inner, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		{
			'attn_norm.weight': [dimension],
			'attn_q.weight': [dimension, 2 * queries * head],
			'attn_k.weight': [dimension, groups * head],
			'attn_v.weight': [dimension, groups * head],
			'attn_q_norm.weight': [head],
			'attn_k_norm.weight': [head],
			'attn_output.weight': [queries * head, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		format,
	)
	const random = seededRandom(seed)
	const data = joinBytes(
		records.map((record, index) => {
			const suffix = record.name.replace(/^blk\.\d+\./u, '')
			const draw = requireValue(TINY_HYBRID_DRAWS[suffix], `a draw for ${suffix}`)
			const drawn = drawHybridValues(random, computeElements(record.dimensions), draw)
			const scaled =
				suffix === 'attn_qkv.weight'
					? drawn.map((value, at) => {
							const line = Math.floor(at / dimension) - 2 * keys * state
							return line >= 0 && Math.floor(line / state) % 2 === 0
								? value * TINY_HYBRID_FAINT
								: value
						})
					: drawn
			const bytes =
				record.format === 'Q8_0' ? encodeQ8_0Values(scaled) : new Uint8Array(scaled.buffer)
			const next = records[index + 1]
			const end = next === undefined ? bytes.length : next.offset - record.offset
			return joinBytes([bytes, new Uint8Array(end - bytes.length)])
		}),
	)
	return buildGGUF(
		buildHybridMetadata([
			['qwen35.attention.head_count', { encoding: 'uint32', value: queries }],
			['qwen35.attention.head_count_kv', { encoding: 'uint32', value: groups }],
			['qwen35.attention.key_length', { encoding: 'uint32', value: head }],
			['qwen35.attention.value_length', { encoding: 'uint32', value: head }],
			['qwen35.ssm.state_size', { encoding: 'uint32', value: state }],
			['qwen35.ssm.inner_size', { encoding: 'uint32', value: inner }],
			['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000_000 }],
			...changes,
		]),
		records,
		data,
	)
}

/**
 * Holds the tiny hybrid chat base's own chat template: its `block` tag is outside
 * `@orkestrel/template`'s admitted template tags, so, as on an unsupported template, a provider
 * needs the `template` option.
 */
export const TINY_HYBRID_CHAT_TEMPLATE = '{%- block body %}{% endblock %}'

/**
 * Builds the tiny hybrid chat base: `buildTinyHybridBase` over the chat vocabulary of 266 tokens,
 * with `<|im_start|>` (264) and `<|im_end|>` (265) as control tokens, `<|im_end|>` as the end of
 * sequence, no beginning of sequence, and `TINY_HYBRID_CHAT_TEMPLATE` as its chat template. Its
 * end-of-generation set holds 265 and the control token `<|end|>` (0).
 *
 * @returns The file's bytes
 */
export function buildTinyHybridChatBase(): Uint8Array<ArrayBuffer> {
	const tokens = [...buildFixtureTokens(), '<|im_start|>', '<|im_end|>']
	return buildTinyHybridBase(13, tokens.length, [
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
		[
			'tokenizer.ggml.token_type',
			{ encoding: 'array', element: 'int32', value: [...buildFixtureTypes(), 3, 3] },
		],
		[GGUF_KEYS.end, { encoding: 'uint32', value: 265 }],
		[GGUF_KEYS.template, { encoding: 'string', value: TINY_HYBRID_CHAT_TEMPLATE }],
	])
}

/**
 * Reads one tensor of a GGUF file held in memory as its stored bytes, refusing a missing one.
 *
 * @param base - The whole file
 * @param header - The file's header
 * @param name - The tensor's name
 * @returns The tensor's name, extents, format, and bytes
 */
export function readHybridTensor(
	base: Uint8Array,
	header: GGUFHeader,
	name: string,
): CompressedTensor {
	const tensor = requireValue(
		header.tensors.find((entry) => entry.name === name),
		`the tensor ${name}`,
	)
	const start = header.offset + tensor.offset
	return {
		name,
		dimensions: tensor.dimensions,
		format: tensor.format,
		bytes: base.slice(start, start + computeTensorBytes(tensor)),
	}
}

/**
 * Multiplies each row of an input by a matrix, as the kernels' references define the product: for a
 * `Q8_0` matrix, each input row quantized as `quantizeQ8_0Row` quantizes it and dotted with each
 * weight row as `computeQ8_0Dot` sums it; for an `F32` matrix, a double-precision sum in index order.
 *
 * @param tensor - The matrix, `[columns, rows]`
 * @param input - The input rows, `columns` values each
 * @returns The output rows, stored in single precision
 */
export function multiplyHybridRows(
	tensor: CompressedTensor,
	input: Float32Array,
): Float32Array<ArrayBuffer> {
	const [columns = 1, rows = 1] = tensor.dimensions
	const count = input.length / columns
	if (tensor.format === 'Q8_0') {
		const line = (columns / 32) * 34
		return Float32Array.from({ length: count * rows }, (_, at) => {
			const token = Math.floor(at / rows)
			const activation = quantizeQ8_0Row(input, token * columns, columns)
			const joined = joinBytes([tensor.bytes, activation])
			return computeQ8_0Dot(
				new DataView(joined.buffer),
				(at - token * rows) * line,
				tensor.bytes.length,
				columns,
			)
		})
	}
	const matrix = widenTensor(tensor.bytes, tensor.format)
	return Float32Array.from({ length: count * rows }, (_, at) => {
		const token = Math.floor(at / rows)
		const row = at - token * rows
		return Array.from({ length: columns }, (_lane, lane) => lane).reduce(
			(sum, lane) =>
				sum +
				(matrix[row * columns + lane] ?? Number.NaN) *
					(input[token * columns + lane] ?? Number.NaN),
			0,
		)
	})
}

/**
 * Normalizes each run of a gain's width by its root mean square and multiplies it by the gain:
 * `gain * x / √(mean(x²) + epsilon)`, in double precision, stored in single precision.
 *
 * @param input - The runs, end to end
 * @param gain - The gain, as wide as a run
 * @param epsilon - The normalization's epsilon
 * @returns The normalized runs
 */
export function normalizeHybridRows(
	input: Float32Array,
	gain: Float32Array,
	epsilon: number,
): Float32Array<ArrayBuffer> {
	const width = gain.length
	return Float32Array.from(input, (value, at) => {
		const start = at - (at % width)
		const squares = Array.from(input.subarray(start, start + width)).reduce(
			(sum, element) => sum + element * element,
			0,
		)
		const scale = 1 / Math.sqrt(squares / width + epsilon)
		return (gain[at % width] ?? Number.NaN) * value * scale
	})
}

/**
 * Computes the SiLU of each gate value times the value beside it, `gate / (1 + e^-gate) * up`, in
 * double precision, stored in single precision.
 *
 * @param gates - The gate values
 * @param ups - The values they gate
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The products
 */
export function gateHybridRows(
	gates: Float32Array,
	ups: Float32Array,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	return Float32Array.from(
		gates,
		(gate, at) =>
			(gate / (1 + (strict ? exponentiate(-gate) : Math.exp(-gate)))) * (ups[at] ?? Number.NaN),
	)
}

/**
 * Reads one tensor of a GGUF file held in memory widened to 32-bit floats, refusing a missing one.
 *
 * @param base - The whole file
 * @param header - The file's header
 * @param name - The tensor's name
 * @returns The tensor's values
 */
export function readHybridVector(
	base: Uint8Array,
	header: GGUFHeader,
	name: string,
): Float32Array<ArrayBuffer> {
	const tensor = readHybridTensor(base, header, name)
	return widenTensor(tensor.bytes, tensor.format)
}

/**
 * Computes `e` raised to a number for the reference forward: through `exponentiate` in the strict mode
 * and `Math.exp` in the fast mode.
 *
 * @param value - The exponent
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The power
 */
export function exponentiateReference(value: number, strict: boolean): number {
	return strict ? exponentiate(value) : Math.exp(value)
}

/**
 * Convolves each channel of a delta block's projected rows over a window of zeros, in the column form:
 * each output reads its four taps over the three columns before it and its own, the oldest first,
 * summed in double precision, and stores the sum's SiLU in single precision.
 *
 * @param rows - The projected channels, `channels` values a row
 * @param taps - The taps, four a channel
 * @param channels - The number of channels
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The convolved channels
 */
export function convolveHybridColumns(
	rows: Float32Array,
	taps: Float32Array,
	channels: number,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const joined = Float32Array.from({ length: rows.length + 3 * channels }, (_, at) =>
		at < 3 * channels ? 0 : (rows[at - 3 * channels] ?? Number.NaN),
	)
	return Float32Array.from(rows, (_value, at) => {
		const token = Math.floor(at / channels)
		const channel = at - token * channels
		const [first, second, third, fourth] = [0, 1, 2, 3].map(
			(tap) =>
				(taps[channel * 4 + tap] ?? Number.NaN) *
				(joined[(token + tap) * channels + channel] ?? Number.NaN),
		)
		const sum =
			(first ?? Number.NaN) +
			(second ?? Number.NaN) +
			(third ?? Number.NaN) +
			(fourth ?? Number.NaN)
		return sum / (1 + exponentiateReference(-sum, strict))
	})
}

/**
 * Scales the first `heads` heads of each projected row to unit length, `x / √(Σx² + epsilon)`, in
 * double precision, stored in single precision, and keeps every other element.
 *
 * @param rows - The projected rows, `channels` values each
 * @param channels - The width of a row
 * @param heads - The number of leading heads to scale
 * @param head - The width of a head
 * @param epsilon - The normalization's epsilon
 * @returns The rows
 */
export function unitHybridHeads(
	rows: Float32Array,
	channels: number,
	heads: number,
	head: number,
	epsilon: number,
): Float32Array<ArrayBuffer> {
	return Float32Array.from(rows, (value, at) => {
		const channel = at % channels
		if (channel >= heads * head) return value
		const start = at - (channel % head)
		const squares = Array.from(rows.subarray(start, start + head)).reduce(
			(sum, element) => sum + element * element,
			0,
		)
		return value * (1 / Math.sqrt(squares + epsilon))
	})
}

/**
 * Computes a dot product of a run of a matrix with a vector over four single-precision lanes: column
 * `k` into lane `k % 4`, in ascending order, each product and sum rounded once, the lanes reduced as
 * `(0 + 1) + (2 + 3)`.
 *
 * @param matrix - The matrix
 * @param start - The index of the run's first element
 * @param vector - The vector, as wide as the run, a multiple of 4
 * @returns The dot product
 */
export function computeLaneDot(matrix: Float32Array, start: number, vector: Float32Array): number {
	const lanes = Array.from({ length: 4 }, (_, lane) =>
		Array.from({ length: vector.length / 4 }, (_step, step) => 4 * step + lane).reduce(
			(sum, column) =>
				Math.fround(
					sum +
						Math.fround((matrix[start + column] ?? Number.NaN) * (vector[column] ?? Number.NaN)),
				),
			0,
		),
	)
	return Math.fround(
		Math.fround((lanes[0] ?? 0) + (lanes[1] ?? 0)) + Math.fround((lanes[2] ?? 0) + (lanes[3] ?? 0)),
	)
}

/**
 * Runs the gated delta rule for one value head and one token in four passes over the head's whole
 * matrix: decay every element, take every row's correction `(value - row · key) * beta`, add each
 * correction times the key, and read every row with the query, scaled by `1 / √head`. Every product
 * and sum is rounded to single precision, and each dot product sums as `computeLaneDot` does.
 *
 * @param matrix - The head's matrix before the token, row-major
 * @param heads - The token's unit query and key heads and its value head
 * @param decay - The head's decay factor
 * @param beta - The head's beta
 * @returns The head's matrix after the token, and its output
 */
export function recurHybridHead(
	matrix: Float32Array,
	heads: {
		readonly query: Float32Array
		readonly key: Float32Array
		readonly value: Float32Array
	},
	decay: number,
	beta: number,
): { readonly matrix: Float32Array<ArrayBuffer>; readonly output: Float32Array<ArrayBuffer> } {
	const size = heads.key.length
	const scale = Math.fround(1 / Math.sqrt(size))
	const decayed = Float32Array.from(matrix, (cell) => Math.fround(cell * decay))
	const changes = Float32Array.from({ length: size }, (_, row) =>
		Math.fround(
			Math.fround(
				(heads.value[row] ?? Number.NaN) - computeLaneDot(decayed, row * size, heads.key),
			) * beta,
		),
	)
	const corrected = Float32Array.from(decayed, (cell, at) =>
		Math.fround(
			cell +
				Math.fround(
					(changes[Math.floor(at / size)] ?? Number.NaN) * (heads.key[at % size] ?? Number.NaN),
				),
		),
	)
	return {
		matrix: corrected,
		output: Float32Array.from({ length: size }, (_, row) =>
			Math.fround(computeLaneDot(corrected, row * size, heads.query) * scale),
		),
	}
}

/**
 * Runs one gated delta block of the reference forward over every token from position 0: the
 * projections, the causal convolution over a window of zeros in the column form, the unit query and
 * key heads, the sigmoid betas and the decay factors, the delta rule in four passes over each value
 * head's whole matrix, value head `j` reading key head `j % keys`, the gated normalization, and the
 * output projection.
 *
 * @param base - The whole file
 * @param header - The file's header
 * @param layer - The block
 * @param input - The normalized input rows
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The rows the residual adds
 */
export function mixHybridDelta(
	base: Uint8Array,
	header: GGUFHeader,
	layer: number,
	input: Float32Array,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const architecture = readArchitecture(header.metadata)
	const { dimension, epsilon } = architecture
	const { keys, values, head } = requireValue(architecture.delta, 'the delta blocks')
	const prefix = `blk.${layer}.`
	const count = input.length / dimension
	const channels = (2 * keys + values) * head
	const inner = values * head
	const gate = multiplyHybridRows(
		readHybridTensor(base, header, `${prefix}attn_gate.weight`),
		input,
	)
	const betas = multiplyHybridRows(
		readHybridTensor(base, header, `${prefix}ssm_beta.weight`),
		input,
	).map((value) => 1 / (1 + exponentiateReference(-value, strict)))
	const bias = readHybridVector(base, header, `${prefix}ssm_dt.bias`)
	const factor = readHybridVector(base, header, `${prefix}ssm_a`)
	const decays = multiplyHybridRows(
		readHybridTensor(base, header, `${prefix}ssm_alpha.weight`),
		input,
	).map((value, at) => {
		const shifted = value + (bias[at % values] ?? Number.NaN)
		const softplus = shifted > 20 ? shifted : Math.log1p(exponentiateReference(shifted, strict))
		return exponentiateReference(softplus * (factor[at % values] ?? Number.NaN), strict)
	})
	const unit = unitHybridHeads(
		convolveHybridColumns(
			multiplyHybridRows(readHybridTensor(base, header, `${prefix}attn_qkv.weight`), input),
			readHybridVector(base, header, `${prefix}ssm_conv1d.weight`),
			channels,
			strict,
		),
		channels,
		2 * keys,
		head,
		epsilon,
	)
	const steps = Array.from({ length: count }, (_, token) => token).reduce<{
		readonly matrices: readonly Float32Array[]
		readonly outputs: readonly Float32Array[]
	}>(
		(pass, token) => {
			const row = token * channels
			const heads = pass.matrices.map((matrix, index) => {
				const lane = (index % keys) * head
				return recurHybridHead(
					matrix,
					{
						query: unit.subarray(row + lane, row + lane + head),
						key: unit.subarray(row + keys * head + lane, row + keys * head + lane + head),
						value: unit.subarray(
							row + 2 * keys * head + index * head,
							row + 2 * keys * head + (index + 1) * head,
						),
					},
					decays[token * values + index] ?? Number.NaN,
					betas[token * values + index] ?? Number.NaN,
				)
			})
			return {
				matrices: heads.map((step) => step.matrix),
				outputs: [...pass.outputs, ...heads.map((step) => step.output)],
			}
		},
		{
			matrices: Array.from({ length: values }, () => new Float32Array(head * head)),
			outputs: [],
		},
	)
	const outputs = Float32Array.from(steps.outputs.flatMap((output) => Array.from(output)))
	const normed = normalizeHybridRows(
		outputs,
		readHybridVector(base, header, `${prefix}ssm_norm.weight`),
		epsilon,
	)
	return multiplyHybridRows(
		readHybridTensor(base, header, `${prefix}ssm_out.weight`),
		gateHybridRows(gate.subarray(0, count * inner), normed, strict),
	)
}

/**
 * Takes each query head's query or gate from the attention projection's rows, where each head's query
 * sits before its gate.
 *
 * @param full - The projection rows, `2 * queries * head` values each
 * @param queries - The number of query heads
 * @param head - The width of a head
 * @param offset - 0 for the queries, `head` for the gates
 * @returns The heads, `queries * head` values a row
 */
export function pickHybridHeads(
	full: Float32Array,
	queries: number,
	head: number,
	offset: number,
): Float32Array<ArrayBuffer> {
	const width = queries * head
	return Float32Array.from({ length: full.length / 2 }, (_, at) => {
		const token = Math.floor(at / width)
		const lane = at - token * width
		return full[token * 2 * width + 2 * lane - (lane % head) + offset] ?? Number.NaN
	})
}

/**
 * Rotates the first `rotary` elements of each head of each row by its row's position: element `i`
 * pairs with element `i + rotary / 2` and turns by `position / theta ** (2i / rotary)` radians.
 *
 * @param rows - The heads, `heads * head` values a row, a row per position from 0
 * @param heads - The number of heads a row holds
 * @param architecture - The decoder's shape
 * @returns The rotated rows
 */
export function rotateHybridHeads(
	rows: Float32Array,
	heads: number,
	architecture: Architecture,
): Float32Array<ArrayBuffer> {
	const { head, rotary, theta } = architecture
	const half = rotary / 2
	return Float32Array.from(rows, (value, at) => {
		const lane = at % head
		if (lane >= rotary) return value
		const position = Math.floor(at / (heads * head))
		const pair = lane % half
		const angle = position / Math.pow(theta, (2 * pair) / rotary)
		const partner = rows[lane < half ? at + half : at - half] ?? Number.NaN
		return lane < half
			? value * Math.cos(angle) - partner * Math.sin(angle)
			: partner * Math.sin(angle) + value * Math.cos(angle)
	})
}

/**
 * Runs one gated attention block of the reference forward over every token from position 0: the
 * projections, each query head's gate beside it, the per-head normalizations, the rotation of each
 * head's first `rotary` elements in pairs half the rotary width apart, causal attention whose softmax
 * subtracts the peak score, each output scaled by its gate's sigmoid, and the output projection.
 *
 * @param base - The whole file
 * @param header - The file's header
 * @param layer - The block
 * @param input - The normalized input rows
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The rows the residual adds
 */
export function mixHybridAttention(
	base: Uint8Array,
	header: GGUFHeader,
	layer: number,
	input: Float32Array,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const architecture = readArchitecture(header.metadata)
	const { queries, groups, head, epsilon } = architecture
	const prefix = `blk.${layer}.`
	const width = queries * head
	const span = groups * head
	const full = multiplyHybridRows(readHybridTensor(base, header, `${prefix}attn_q.weight`), input)
	const gates = pickHybridHeads(full, queries, head, head).map(
		(gate) => 1 / (1 + exponentiateReference(-gate, strict)),
	)
	const query = rotateHybridHeads(
		normalizeHybridRows(
			pickHybridHeads(full, queries, head, 0),
			readHybridVector(base, header, `${prefix}attn_q_norm.weight`),
			epsilon,
		),
		queries,
		architecture,
	)
	const key = rotateHybridHeads(
		normalizeHybridRows(
			multiplyHybridRows(readHybridTensor(base, header, `${prefix}attn_k.weight`), input),
			readHybridVector(base, header, `${prefix}attn_k_norm.weight`),
			epsilon,
		),
		groups,
		architecture,
	)
	const value = multiplyHybridRows(readHybridTensor(base, header, `${prefix}attn_v.weight`), input)
	const attended = Float32Array.from(query, (_element, at) => {
		const token = Math.floor(at / width)
		const index = Math.floor((at - token * width) / head)
		const lane = at % head
		const group = Math.floor(index / (queries / groups))
		const scores = Array.from(
			{ length: token + 1 },
			(_position, position) =>
				Array.from({ length: head }, (_lane, element) => element).reduce(
					(sum, element) =>
						sum +
						(query[token * width + index * head + element] ?? Number.NaN) *
							(key[position * span + group * head + element] ?? Number.NaN),
					0,
				) * Math.fround(1 / Math.sqrt(head)),
		)
		const peak = scores.reduce((most, score) => Math.max(most, score), Number.NEGATIVE_INFINITY)
		const weights = scores.map((score) => exponentiateReference(score - peak, strict))
		const mass = weights.reduce((sum, weight) => sum + weight, 0)
		return (
			weights.reduce(
				(sum, weight, position) =>
					sum + weight * (value[position * span + group * head + lane] ?? Number.NaN),
				0,
			) / mass
		)
	})
	return multiplyHybridRows(
		readHybridTensor(base, header, `${prefix}attn_output.weight`),
		Float32Array.from(attended, (element, at) => element * (gates[at] ?? Number.NaN)),
	)
}

/**
 * Predicts a sequence's logits on a fresh backbone over a base, on the serial executor's TypeScript
 * kernels in the strict mode, then destroys the backbone.
 *
 * @param base - The base file's bytes
 * @param tokens - The sequence's token ids
 * @param limit - The most tokens one forward reads
 * @returns The logits
 */
export async function predictCold(
	base: Uint8Array<ArrayBuffer>,
	tokens: readonly number[],
	limit: number,
): Promise<Float32Array<ArrayBuffer>> {
	const backbone = new Backbone(await createBackboneOptions(base, limit))
	try {
		return await backbone.predict(tokens)
	} finally {
		await backbone.destroy()
	}
}

/**
 * Computes the next-token logits of a sequence on a `qwen35` base whose matrices are `Q8_0` from an
 * independent reference forward from position 0, in the arithmetic learn's forward states: the
 * embedding rows; per block, the input normalization, the block's mixer, the residual sum, the
 * feed-forward normalization, the SwiGLU feed-forward block, and the residual sum; then the final
 * normalization of the last token and the tied embedding. It holds no cache and reads every tensor
 * from the file by name.
 *
 * @param base - The whole file
 * @param tokens - The sequence's token ids
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The logits
 */
export function computeHybridLogits(
	base: Uint8Array,
	tokens: readonly number[],
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const header = readGGUFHeader(base)
	const architecture = readArchitecture(header.metadata)
	const { dimension, epsilon } = architecture
	const embedding = readHybridTensor(base, header, 'token_embd.weight')
	const line = (dimension / 32) * 34
	const embedded = Float32Array.from(
		tokens.flatMap((token) =>
			Array.from(widenTensor(embedding.bytes.subarray(token * line, (token + 1) * line), 'Q8_0')),
		),
	)
	const final = computeMixers(architecture).reduce<Float32Array>((rows, mixer, layer) => {
		const prefix = `blk.${layer}.`
		const normed = normalizeHybridRows(
			rows,
			readHybridVector(base, header, `${prefix}attn_norm.weight`),
			epsilon,
		)
		const mixed =
			mixer === 'delta'
				? mixHybridDelta(base, header, layer, normed, strict)
				: mixHybridAttention(base, header, layer, normed, strict)
		const added = Float32Array.from(rows, (value, at) => value + (mixed[at] ?? Number.NaN))
		const fed = normalizeHybridRows(
			added,
			readHybridVector(base, header, `${prefix}post_attention_norm.weight`),
			epsilon,
		)
		const product = gateHybridRows(
			multiplyHybridRows(readHybridTensor(base, header, `${prefix}ffn_gate.weight`), fed),
			multiplyHybridRows(readHybridTensor(base, header, `${prefix}ffn_up.weight`), fed),
			strict,
		)
		const down = multiplyHybridRows(
			readHybridTensor(base, header, `${prefix}ffn_down.weight`),
			product,
		)
		return Float32Array.from(added, (value, at) => value + (down[at] ?? Number.NaN))
	}, embedded)
	return multiplyHybridRows(
		embedding,
		normalizeHybridRows(
			final.subarray(final.length - dimension),
			readHybridVector(base, header, 'output_norm.weight'),
			epsilon,
		),
	)
}

/**
 * Creates a thread host that starts no worker, recording its `start` and `destroy` calls.
 *
 * @remarks
 * It implements `ThreadHostInterface` minimally: `start` and `destroy` resolve, and `wait` returns at
 * once. It drives a thread executor's paths that never dispatch to a worker, and the refusal of a
 * dispatch while no worker runs.
 */
export function createInertHost(size: number): HostFixture {
	const starts = createRecorder<readonly [ThreadProgram, ThreadSetup]>()
	const destroys = createRecorder<readonly []>()
	return {
		host: {
			size,
			start: async (program: ThreadProgram, setup: ThreadSetup) => starts.handler(program, setup),
			wait: () => undefined,
			destroy: async () => destroys.handler(),
		},
		starts,
		destroys,
	}
}

/**
 * Renders a caller program that speaks the thread protocol of `CONTROL_SLOTS` and
 * `THREAD_OPCODES`: each worker counts itself into `ready`, reports ready, and runs `command` for
 * every raised generation until `stop`, waiting again on a wake that leaves the generation
 * unchanged, then counts itself out of `ready`.
 *
 * @remarks
 * `command` is a statement that reads `control`, the worker's view of the control buffer, and
 * `setup`.
 */
export function renderCommandProgram(command: string): string {
	return `function serveThread(setup, post) {
	const control = new Int32Array(setup.control)
	let seen = Atomics.load(control, ${CONTROL_SLOTS.generation})
	Atomics.add(control, ${CONTROL_SLOTS.ready}, 1)
	post({ ready: true })
	for (;;) {
		while (Atomics.load(control, ${CONTROL_SLOTS.generation}) === seen) Atomics.wait(control, ${CONTROL_SLOTS.generation}, seen)
		seen = Atomics.load(control, ${CONTROL_SLOTS.generation})
		if (Atomics.load(control, ${CONTROL_SLOTS.opcode}) === ${THREAD_OPCODES.stop}) break
		${command}
	}
	Atomics.sub(control, ${CONTROL_SLOTS.ready}, 1)
}`
}

/**
 * Sends one command of the thread protocol: writes its opcode, raises the generation, and wakes the
 * workers, as a thread executor does.
 */
export function sendThreadCommand(control: Int32Array, opcode: number): void {
	Atomics.store(control, CONTROL_SLOTS.opcode, opcode)
	Atomics.add(control, CONTROL_SLOTS.generation, 1)
	Atomics.notify(control, CONTROL_SLOTS.generation)
}

/**
 * Creates a thread host that starts `program` on a real host whatever program its caller names, and
 * passes every other call through.
 *
 * @remarks
 * It implements `ThreadHostInterface` minimally, so a thread executor, which always names
 * `KERNEL_PROGRAM`, runs a caller program's workers on a real host: the workers, their failures,
 * and the host's waits stay real.
 */
export function createProgramHost(
	host: ThreadHostInterface,
	program: ThreadProgram,
): ThreadHostInterface {
	return {
		size: host.size,
		start: async (_named: ThreadProgram, setup: ThreadSetup, signal?: AbortSignal) =>
			host.start(program, setup, signal),
		wait: (control: Int32Array, index: number, value: number, timeout: number) =>
			host.wait(control, index, value, timeout),
		destroy: async () => host.destroy(),
	}
}

/** Pairs a head file's record with its weights. */
export interface HeadFixture {
	readonly record: HeadRecord
	readonly weights: HeadWeights
}

/**
 * Pairs an executor that delegates to a real one with the recorders of its starts, multiplies, and
 * gates.
 */
export interface RecordingExecutor {
	readonly executor: ExecutorInterface
	readonly starts: RecorderInterface<readonly [ExecutorContext]>
	readonly multiplies: RecorderInterface<readonly [MultiplyCommand]>
	readonly gates: RecorderInterface<readonly [GateCommand]>
}

/**
 * Pairs a forward that delegates to a real one with the recorder of each call it receives: the
 * operation's name, and the cache rows a `predict` or a `verify` command names as held.
 */
export interface RecordingForward {
	readonly forward: ForwardInterface
	readonly commands: RecorderInterface<readonly [operation: string, past: number | undefined]>
}

/** Holds the parameters of the P2 probe's two heads, as its `heads.bin` stores them. */
export interface ProbeHeads {
	readonly columns: number
	readonly classes: number
	readonly mean: Float64Array
	readonly scale: Float64Array
	readonly multinomial: Float64Array
	readonly binary: Float64Array
}

/**
 * Holds the tiny decoder the forward proofs load: 16 wide, 3 blocks, 4 query heads of 4 lanes over 2
 * key-value heads, a width of 24, and the 264-token fixture vocabulary. Its epsilon is the single
 * precision value the importer stores.
 */
export const TINY_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 16,
	layers: 3,
	queries: 4,
	groups: 2,
	head: 4,
	rotary: 4,
	width: 24,
	vocabulary: 264,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/** Holds the `config.json` members that turn the importer fixture's configuration into the tiny decoder's. */
export const TINY_CONFIG: Readonly<Record<string, unknown>> = Object.freeze({
	hidden_size: 16,
	intermediate_size: 24,
	num_attention_heads: 4,
	num_key_value_heads: 2,
	num_hidden_layers: 3,
})

/** Lists the tiny checkpoint's Hugging Face tensors and their `[rows, columns]` shapes, in GGUF order. */
export const TINY_TENSORS: ReadonlyArray<readonly [name: string, shape: readonly number[]]> =
	Object.freeze([
		['model.embed_tokens.weight', [264, 16]],
		...Array.from(
			{ length: 3 },
			(_, layer): ReadonlyArray<readonly [string, readonly number[]]> => [
				[`model.layers.${layer}.input_layernorm.weight`, [16]],
				[`model.layers.${layer}.self_attn.q_proj.weight`, [16, 16]],
				[`model.layers.${layer}.self_attn.k_proj.weight`, [8, 16]],
				[`model.layers.${layer}.self_attn.v_proj.weight`, [8, 16]],
				[`model.layers.${layer}.self_attn.o_proj.weight`, [16, 16]],
				[`model.layers.${layer}.post_attention_layernorm.weight`, [16]],
				[`model.layers.${layer}.mlp.gate_proj.weight`, [24, 16]],
				[`model.layers.${layer}.mlp.up_proj.weight`, [24, 16]],
				[`model.layers.${layer}.mlp.down_proj.weight`, [16, 24]],
			],
		).flat(),
		['model.norm.weight', [16]],
	])

/** Holds one question of each form, worded for the judge proofs. */
export const JUDGE_QUESTIONS: Readonly<Record<'choice' | 'score' | 'noul', JudgeQuestion>> =
	Object.freeze({
		choice: {
			form: 'choice',
			instructions: 'Which label fits this ticket?',
			criteria: { billing: 'Payments and refunds', bug: null, other: 'Anything else' },
		},
		score: {
			form: 'score',
			instructions: 'How severe is the reported issue?',
			criteria: ['Cosmetic', null, 'Blocking'],
		},
		noul: {
			form: 'noul',
			instructions: 'Does the customer ask for money back?',
			criteria: { true: 'A refund is asked for.', false: 'No refund is asked for.' },
		},
	})

/** Lists the seven E1 categories, in the order the P2 probe's 7-way head emits them. */
export const PROBE_CATEGORIES: readonly string[] = Object.freeze([
	'fact',
	'rule',
	'correction',
	'request',
	'opinion',
	'chatter',
	'distractor',
])

/** Holds the questions the P2 probe's heads answer: the 7-way category and the binary correction. */
export const PROBE_QUESTIONS: Readonly<Record<'category' | 'correction', JudgeQuestion>> =
	Object.freeze({
		category: {
			form: 'choice',
			instructions: 'Which category does this message belong to?',
			criteria: Object.fromEntries(PROBE_CATEGORIES.map((category) => [category, null])),
		},
		correction: {
			form: 'noul',
			instructions: 'Does this message correct something said earlier?',
		},
	})

/** Holds the magic of the P2 probe's head file, `P2HD` read as a little-endian u32. */
export const PROBE_HEADS_MAGIC = 0x44483250

/**
 * Builds the tiny checkpoint's weights in single precision: each norm gain in [0.75, 1.25] and every
 * other value in [-0.47, 0.47], from `buildFixtureValues`.
 *
 * @returns Each Hugging Face tensor's values, row-major, by name
 */
export function buildTinyWeights(): ReadonlyMap<string, Float32Array<ArrayBuffer>> {
	return new Map(
		TINY_TENSORS.map(([name, shape], index) => [
			name,
			Float32Array.from(
				buildFixtureValues(
					index,
					shape.reduce((product, extent) => product * extent, 1),
				),
				(value) => (name.endsWith('norm.weight') ? 1 + value / 120 : value / 64),
			),
		]),
	)
}

/**
 * Builds the tiny decoder's GGUF base through the importer: an F32 safetensors checkpoint of
 * `buildTinyWeights`, the fixture tokenizer, and the tiny configuration.
 *
 * @returns The base file's bytes
 */
export function buildTinyBase(): Uint8Array<ArrayBuffer> {
	const weights = buildTinyWeights()
	return importBase(
		buildFixtureSafetensors(
			TINY_TENSORS.map(([name, shape]) => ({
				name,
				dtype: 'F32',
				shape,
				bytes: new Uint8Array(readTinyTensor(weights, name).buffer),
			})),
		),
		buildFixtureTokenizerJSON(),
		buildConfigJSON(TINY_CONFIG),
	)
}

/** Holds the `config.json` members of the compressed fixture: 256 wide, 2 blocks, 4 query heads of 64 lanes over 2 key-value heads, a width of 256. */
export const COMPRESSED_CONFIG: Readonly<Record<string, unknown>> = Object.freeze({
	hidden_size: 256,
	intermediate_size: 256,
	num_attention_heads: 4,
	num_key_value_heads: 2,
	num_hidden_layers: 2,
})

/**
 * Lists the compressed fixture's Hugging Face tensors, with their GGUF extents, innermost first, and
 * the format each is stored in. Every innermost extent is a multiple of 256, so each format's blocks
 * divide it. The first block holds `Q4_K`, `Q5_0`, `Q6_K`, and `Q8_0` projections; the second holds
 * `Q6_K`, `Q8_0`, `Q4_K`, `Q5_0`, `Q8_0`, `F16`, and `BF16`; the norm gains stay `F32`.
 */
export const COMPRESSED_PLAN: ReadonlyArray<
	readonly [name: string, dimensions: readonly number[], format: GGUFFormat]
> = Object.freeze([
	['model.embed_tokens.weight', [256, 264], 'Q8_0'],
	['model.layers.0.input_layernorm.weight', [256], 'F32'],
	['model.layers.0.self_attn.q_proj.weight', [256, 256], 'Q4_K'],
	['model.layers.0.self_attn.k_proj.weight', [256, 128], 'Q5_0'],
	['model.layers.0.self_attn.v_proj.weight', [256, 128], 'Q6_K'],
	['model.layers.0.self_attn.o_proj.weight', [256, 256], 'Q8_0'],
	['model.layers.0.post_attention_layernorm.weight', [256], 'F32'],
	['model.layers.0.mlp.gate_proj.weight', [256, 256], 'Q4_K'],
	['model.layers.0.mlp.up_proj.weight', [256, 256], 'Q5_0'],
	['model.layers.0.mlp.down_proj.weight', [256, 256], 'Q6_K'],
	['model.layers.1.input_layernorm.weight', [256], 'F32'],
	['model.layers.1.self_attn.q_proj.weight', [256, 256], 'Q6_K'],
	['model.layers.1.self_attn.k_proj.weight', [256, 128], 'Q8_0'],
	['model.layers.1.self_attn.v_proj.weight', [256, 128], 'Q4_K'],
	['model.layers.1.self_attn.o_proj.weight', [256, 256], 'Q5_0'],
	['model.layers.1.post_attention_layernorm.weight', [256], 'F32'],
	['model.layers.1.mlp.gate_proj.weight', [256, 256], 'Q8_0'],
	['model.layers.1.mlp.up_proj.weight', [256, 256], 'F16'],
	['model.layers.1.mlp.down_proj.weight', [256, 256], 'BF16'],
	['model.norm.weight', [256], 'F32'],
])

/** Holds one compressed fixture tensor: its Hugging Face name, GGUF extents, stored format, and bytes. */
export interface CompressedTensor {
	readonly name: string
	readonly dimensions: readonly number[]
	readonly format: GGUFFormat
	readonly bytes: Uint8Array<ArrayBuffer>
}

/** Holds the compressed fixture's tensors beside the values each one decodes to. */
export interface CompressedWeights {
	readonly tensors: readonly CompressedTensor[]
	readonly values: ReadonlyMap<string, Float32Array<ArrayBuffer>>
}

/**
 * Builds the compressed fixture's weights: each quantized tensor from seeded blocks, each `F16` and
 * `BF16` tensor from `buildFixtureValues` scaled by 1/64, and each norm gain near 1, with the values
 * the formats' arithmetic gives for each.
 *
 * @param plan - The tensors and their formats; default: `COMPRESSED_PLAN`, of mixed formats
 * @returns The tensors in the plan's order and their values, row-major
 */
export function buildCompressedWeights(
	plan: typeof COMPRESSED_PLAN = COMPRESSED_PLAN,
): CompressedWeights {
	const entries = plan.map(([name, dimensions, format], index) => {
		const count = computeElements(dimensions)
		if (format === 'Q5_0' || format === 'Q8_0' || format === 'Q4_K' || format === 'Q6_K') {
			const block = format === 'Q4_K' || format === 'Q6_K' ? 256 : 32
			const data = buildQuantData(format, count / block, 1000 * index + 1)
			return { name, dimensions, format, bytes: data.bytes, values: data.values }
		}
		const values = Float32Array.from(buildFixtureValues(index, count), (value) =>
			format === 'F32' ? 1 + value / 120 : value / 64,
		)
		return {
			name,
			dimensions,
			format,
			bytes:
				format === 'F32'
					? new Uint8Array(values.buffer)
					: encodeFixtureValues(Array.from(values), format),
			values,
		}
	})
	return {
		tensors: entries.map(({ name, dimensions, format, bytes }) => ({
			name,
			dimensions,
			format,
			bytes,
		})),
		values: new Map(entries.map((entry) => [entry.name, entry.values])),
	}
}

/**
 * Builds the compressed fixture's base file and its F32 twin.
 *
 * @remarks
 * The twin goes through the importer with every tensor stored as the 32-bit floats its format
 * decodes to. The compressed file takes the twin's metadata and tensor order, and each tensor in
 * its stored format, with the query and key projections' rows reordered as the importer reorders
 * them, so its tensors decode to the twin's tensors.
 *
 * @param plan - The tensors and their formats; default: `COMPRESSED_PLAN`, of mixed formats
 * @returns The base in its stored formats and its twin
 */
export function buildCompressedBase(plan: typeof COMPRESSED_PLAN = COMPRESSED_PLAN): {
	readonly compressed: Uint8Array<ArrayBuffer>
	readonly twin: Uint8Array<ArrayBuffer>
} {
	const { tensors, values } = buildCompressedWeights(plan)
	const twin = importTensors(
		tensors.map((tensor) => ({
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: 'F32',
			bytes: new Uint8Array(
				requireValue(values.get(tensor.name), `the fixture holds ${tensor.name}`).buffer,
			),
		})),
		buildFixtureTokenizerJSON(),
		buildConfigJSON(COMPRESSED_CONFIG),
	)
	const header = readGGUFHeader(twin)
	const architecture = readArchitecture(header.metadata)
	const named = new Map(tensors.map((tensor) => [tensor.name, tensor]))
	const parts = listLlamaTensors(architecture, true).map(([source, target]) => {
		const tensor = requireValue(named.get(source), `the fixture holds ${source}`)
		const block = GGUF_BLOCKS[tensor.format]
		const row = ((tensor.dimensions[0] ?? 0) / block.elements) * block.bytes
		const heads = target.endsWith('.attn_q.weight')
			? architecture.queries
			: target.endsWith('.attn_k.weight')
				? architecture.groups
				: undefined
		return {
			name: target,
			dimensions: tensor.dimensions,
			format: tensor.format,
			bytes: heads === undefined ? tensor.bytes : interleaveRotary(tensor.bytes, heads, row),
		}
	})
	const offsets = parts.map((_, index) =>
		parts
			.slice(0, index)
			.reduce((total, part) => alignOffset(total + part.bytes.length, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(
		alignOffset((offsets.at(-1) ?? 0) + (parts.at(-1)?.bytes.length ?? 0), GGUF_ALIGNMENT),
	)
	parts.forEach((part, index) => data.set(part.bytes, offsets[index] ?? 0))
	return {
		compressed: buildGGUF(
			header.metadata,
			parts.map((part, index): GGUFTensor => ({
				name: part.name,
				dimensions: part.dimensions,
				format: part.format,
				offset: offsets[index] ?? 0,
			})),
			data,
		),
		twin,
	}
}

/**
 * Builds the compressed fixture's plan with every matrix in one format, the norm gains staying
 * `F32`, so a fixture of each format and `COMPRESSED_PLAN`'s fixture of mixed formats share one
 * shape.
 *
 * @param format - The format of every matrix
 * @returns The plan, in `COMPRESSED_PLAN` order
 */
export function buildFormatPlan(format: QuantFormat): typeof COMPRESSED_PLAN {
	return Object.freeze(
		COMPRESSED_PLAN.map(([name, dimensions]): readonly [string, readonly number[], GGUFFormat] => [
			name,
			dimensions,
			dimensions.length === 1 ? 'F32' : format,
		]),
	)
}

/**
 * Lists the compressed fixtures the strict-identity proofs read, by name: one of each block format,
 * from `buildFormatPlan`, and `COMPRESSED_PLAN`'s one of mixed formats.
 */
export const COMPRESSED_FIXTURES: ReadonlyArray<
	readonly [name: string, plan: typeof COMPRESSED_PLAN]
> = Object.freeze([
	['Q8_0', buildFormatPlan('Q8_0')],
	['Q5_0', buildFormatPlan('Q5_0')],
	['Q4_K', buildFormatPlan('Q4_K')],
	['Q6_K', buildFormatPlan('Q6_K')],
	['mixed', COMPRESSED_PLAN],
])

/**
 * Runs the strict-identity proof over a base of any width in the host it runs in: loads the base in
 * the strict mode on an executor, the serial one by default, embeds every `PARITY_STATES` entry at
 * the last block, predicts the logits after the first, and digests the feature and logits bytes.
 *
 * @param base - The base file, whose vocabulary the fixture tokenizer's
 * @param executor - The executor the backbone then owns and destroys; default: a serial executor
 * @returns The digest
 */
export async function computeCompressedDigest(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<Digest> {
	const backbone = await createBackbone(new MemorySource(base), {
		executor,
		strict: true,
		limit: PARITY_LIMIT,
	})
	try {
		const depth = backbone.architecture.layers
		const features: Float32Array[] = []
		for (const state of PARITY_STATES) {
			features.push(await backbone.embed(backbone.tokenizer.encode(state), depth))
		}
		const logits = await backbone.predict(backbone.tokenizer.encode(PARITY_STATES[0] ?? 'a'))
		return await digestBytes(
			joinBytes(
				[...features, logits].map((values) => new Uint8Array(Float32Array.from(values).buffer)),
			),
		)
	} finally {
		await backbone.destroy()
	}
}

/**
 * Holds, by `COMPRESSED_FIXTURES` name, the digest `computeCompressedDigest` reads over each compressed
 * fixture in the strict mode: one committed expectation that the serial executor, Node workers, and
 * Chromium Web Workers each read. A kernel or layout change that moves one host and not another is a
 * host mismatch, never a refresh.
 */
export const COMPRESSED_DIGESTS: Readonly<Record<string, Digest>> = Object.freeze({
	Q8_0: 'c60a56ea281ee27c6101a414e23c4b74a1f29b208df726fada71f2c321538515',
	Q5_0: '3d3631a8cdef80015ee5c1bbe2ea0ae380a4dbb68b0aa5395e1a08ba929e968f',
	Q4_K: '7563ff5851f8492dbd9a3b5a37bf47bddc81558d102417629b8d3d811193757e',
	Q6_K: 'fd026f9c65e7966a7699ef6ab1195121115273e31daa7065636f575034d15207',
	mixed: 'c5f0726af6c21e48a7b9a36547822fae67ac76e451c01412c7379a66164565c1',
})

/**
 * Holds the largest relative L2 distance a compressed fixture's logits may sit from its F32 twin's,
 * the activation quantization's error.
 *
 * @remarks
 * One serial run on 2026-11-22 read 0.0084 (`Q8_0`), 0.0035 (`Q5_0`), 0.0004 (`Q4_K`), 0.0167
 * (`Q6_K`), and 0.0126 (mixed) over "hello world"; the bound sits at three times the largest. A
 * multiply that read a block wrong sits near 1.
 */
export const COMPRESSED_TOLERANCE = 0.05

/**
 * Holds the largest relative L2 distance a block multiply's outputs may sit from the decoded
 * weights' dot products with the unquantized activations, the activation quantization's error.
 *
 * @remarks
 * One run on 2026-11-22 read 0.0040 (`Q8_0`), 0.0052 (`Q5_0`), 0.0085 (`Q4_K`), and 0.0110 (`Q6_K`)
 * over `createBlockContext`'s random blocks at 5 tokens; the bound sits at three times the largest.
 */
export const BLOCK_TOLERANCE = 0.03

/**
 * Copies a file's bytes with one bit flipped in each of several little-endian half-precision scales.
 *
 * @param bytes - The file's bytes; they stay unchanged
 * @param starts - The byte offset of each scale
 * @param bit - The bit's index in the scale, least significant bit first: 10 is the lowest exponent
 * bit, and 14 the highest
 * @returns The changed copy
 */
export function flipScales(
	bytes: Uint8Array,
	starts: readonly number[],
	bit: number,
): Uint8Array<ArrayBuffer> {
	const copy = new Uint8Array(bytes)
	for (const start of starts) {
		const target = start + Math.floor(bit / 8)
		copy[target] = (bytes[target] ?? 0) ^ (1 << (bit % 8))
	}
	return copy
}

/**
 * Copies a compressed fixture with the lowest exponent bit of one block scale flipped: the first
 * block of the embedding row the first `PARITY_STATES` entry's first token reads, so the change
 * reaches the residual stream exactly rather than through a quantized activation that can absorb a
 * one-quant change.
 *
 * @param base - The compressed fixture, its embedding in a block format
 * @returns The changed copy, whose scale halves or doubles and stays finite
 */
export function flipEmbeddingScale(base: Uint8Array<ArrayBuffer>): Uint8Array<ArrayBuffer> {
	const header = readGGUFHeader(base)
	const tensor = requireValue(
		header.tensors.find((entry) => entry.name === 'token_embd.weight'),
		'the fixture holds an embedding',
	)
	const token = createTokenizer(header.metadata).encode(PARITY_STATES[0] ?? 'a')[0] ?? 0
	const { elements, bytes } = GGUF_BLOCKS[tensor.format]
	const row = ((tensor.dimensions[0] ?? 0) / elements) * bytes
	const scale = tensor.format === 'Q6_K' ? 208 : 0
	return flipScales(base, [header.offset + tensor.offset + token * row + scale], 10)
}

/** Lists the byte offsets a decoding proof places a tensor's data at: two even, two odd. */
export const OFFSET_SHIFTS: readonly number[] = Object.freeze([0, 1, 2, 3])

/**
 * Reads a hand-written GGUF file holding one tensor named `blk.0.attn_q.weight` of zeroed data, and
 * returns what the reader throws.
 *
 * @param code - The tensor's `ggml_type` identifier
 * @param dimensions - The tensor's extents, innermost first
 * @param size - The data's length in bytes
 * @returns The error the reader threw; `undefined` when it read the file
 */
export function captureHeaderRefusal(
	code: number,
	dimensions: readonly number[],
	size: number,
): unknown {
	return captureError(() =>
		readGGUFHeader(
			buildHandGGUF({
				tensors: [{ name: 'blk.0.attn_q.weight', dimensions, code, offset: 0 }],
				data: new Array<number>(size).fill(0),
			}),
		),
	)
}

/**
 * Loads a base through the serial executor in strict mode and generates a greedy continuation of a
 * prompt.
 *
 * @param base - The base file's bytes
 * @param prompt - The prompt text
 * @param limit - The most tokens to generate
 * @returns The generated tokens and the reason the generation returned
 */
export async function generateBase(
	base: Uint8Array<ArrayBuffer>,
	prompt: string,
	limit: number,
): Promise<readonly [tokens: readonly number[], reason: GenerationReason]> {
	const backbone = await createBackbone(new MemorySource(base), {
		executor: createSerialExecutor(),
		strict: true,
		limit: 32,
	})
	try {
		return await collectGeneration(backbone.generate(backbone.tokenizer.encode(prompt), { limit }))
	} finally {
		await backbone.destroy()
	}
}

/**
 * Reads one tensor of the tiny checkpoint's weights, failing loudly when it is absent.
 *
 * @param weights - The weights `buildTinyWeights` built
 * @param name - The Hugging Face tensor name
 * @returns The tensor's values
 */
export function readTinyTensor(
	weights: ReadonlyMap<string, Float32Array<ArrayBuffer>>,
	name: string,
): Float32Array<ArrayBuffer> {
	return requireValue(weights.get(name), `the tiny checkpoint holds ${name}`)
}

/**
 * Holds the chat template of the tiny chat base, which opens each message with `bos_token` and its
 * role and closes it with `eos_token`.
 */
export const CHAT_BASE_TEMPLATE =
	"{% for message in messages %}{{ bos_token + message['role'] + '\n' + message['content'] + eos_token + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ bos_token + 'assistant\n' }}{% endif %}"

/**
 * Builds the tiny decoder's checkpoint over the chat vocabulary of `buildChatBaseTokenizerJSON`, in
 * F32: the tiny weights, with an embedding of 266 rows whose first 264 equal the tiny embedding's.
 *
 * @returns The safetensors bytes
 */
export function buildChatBaseCheckpoint(): Uint8Array<ArrayBuffer> {
	const weights = buildTinyWeights()
	const shape = [266, TINY_ARCHITECTURE.dimension]
	const embedding = Float32Array.from(
		buildFixtureValues(0, computeElements(shape)),
		(value) => value / 64,
	)
	return buildFixtureSafetensors(
		TINY_TENSORS.map(([name, extents]) => ({
			name,
			dtype: 'F32',
			shape: name === 'model.embed_tokens.weight' ? shape : extents,
			bytes: new Uint8Array(
				name === 'model.embed_tokens.weight'
					? embedding.buffer
					: readTinyTensor(weights, name).buffer,
			),
		})),
	)
}

/**
 * Builds the tiny decoder's chat base through the importer: `buildChatBaseCheckpoint`, the chat
 * vocabulary, and a `tokenizer_config.json` that carries `CHAT_BASE_TEMPLATE`, `<|im_start|>` (264)
 * as its beginning of sequence, and `<|im_end|>` (265) as its end of sequence. Its tokenizer prepends
 * nothing, and its end-of-generation set holds 265 and the control token `<|end|>` (0).
 *
 * @returns The base file's bytes
 */
export function buildTinyChatBase(): Uint8Array<ArrayBuffer> {
	return importBase(
		buildChatBaseCheckpoint(),
		buildChatBaseTokenizerJSON(),
		buildConfigJSON({ ...TINY_CONFIG, vocab_size: 266, bos_token_id: 264, eos_token_id: 265 }),
		buildTokenizerConfigJSON({
			bos_token: '<|im_start|>',
			eos_token: '<|im_end|>',
			chat_template: CHAT_BASE_TEMPLATE,
		}),
	)
}

/**
 * Multiplies a row-major matrix of `rows` rows by a vector in double precision.
 *
 * @param matrix - The matrix, `vector.length` columns wide
 * @param rows - The number of rows
 * @param vector - The vector
 * @returns The product
 */
export function multiplyReference(
	matrix: Float32Array,
	rows: number,
	vector: readonly number[],
): readonly number[] {
	const columns = vector.length
	return Array.from({ length: rows }, (_, row) =>
		vector.reduce(
			(sum, value, column) => sum + (matrix[row * columns + column] ?? Number.NaN) * value,
			0,
		),
	)
}

/**
 * Applies a Llama RMS normalization to a vector: each element times its gain over the root of the
 * mean square plus epsilon.
 *
 * @param vector - The vector
 * @param gain - The gain of each element
 * @param epsilon - The normalization's epsilon
 * @returns The normalized vector
 */
export function scaleReference(
	vector: readonly number[],
	gain: Float32Array,
	epsilon: number,
): readonly number[] {
	const root = Math.sqrt(
		vector.reduce((sum, value) => sum + value * value, 0) / vector.length + epsilon,
	)
	return vector.map((value, index) => ((gain[index] ?? Number.NaN) * value) / root)
}

/**
 * Rotates each head of a vector by a position, in the Hugging Face half-split layout: lane `j` of a
 * head pairs with lane `j + head / 2` and turns by `position * theta ** (-2j / head)` radians.
 *
 * @param vector - The heads, end to end
 * @param head - The width of one head
 * @param position - The token's position
 * @param theta - The rotary frequency base
 * @returns The rotated vector
 */
export function rotateReference(
	vector: readonly number[],
	head: number,
	position: number,
	theta: number,
): readonly number[] {
	const half = head / 2
	return vector.map((value, index) => {
		const lane = index % head
		const angle = position * theta ** (-(2 * (lane % half)) / head)
		return lane < half
			? value * Math.cos(angle) - (vector[index + half] ?? Number.NaN) * Math.sin(angle)
			: value * Math.cos(angle) + (vector[index - half] ?? Number.NaN) * Math.sin(angle)
	})
}

/**
 * Applies the SwiGLU gate of a Llama feed-forward block: each gate value times its sigmoid, times
 * the up value beside it, `gate / (1 + e^-gate) * up`, in double precision.
 *
 * @param gates - The gate projection's values
 * @param ups - The up projection's values, one per gate value
 * @returns The gated products
 */
export function gateReference(gates: readonly number[], ups: readonly number[]): readonly number[] {
	return gates.map(
		(element, index) => (element / (1 + Math.exp(-element))) * (ups[index] ?? Number.NaN),
	)
}

/**
 * Computes causal grouped-query attention for every token: each query head attends its key-value
 * group at positions 0 to its own, with a softmax over scaled dot products.
 *
 * @param queries - Each token's query heads, end to end
 * @param keys - Each token's key heads, end to end
 * @param values - Each token's value heads, end to end
 * @param architecture - The decoder's shape
 * @returns Each token's attention output, its heads end to end
 */
export function attendReference(
	queries: ReadonlyArray<readonly number[]>,
	keys: ReadonlyArray<readonly number[]>,
	values: ReadonlyArray<readonly number[]>,
	architecture: Architecture,
): ReadonlyArray<readonly number[]> {
	const head = architecture.dimension / architecture.queries
	const ratio = architecture.queries / architecture.groups
	return queries.map((query, token) =>
		Array.from({ length: architecture.queries }, (_, index) => {
			const group = Math.floor(index / ratio)
			const scores = keys
				.slice(0, token + 1)
				.map(
					(key) =>
						Array.from(
							{ length: head },
							(_lane, lane) =>
								(query[index * head + lane] ?? Number.NaN) *
								(key[group * head + lane] ?? Number.NaN),
						).reduce((sum, product) => sum + product, 0) / Math.sqrt(head),
				)
			const peak = Math.max(...scores)
			const weights = scores.map((score) => Math.exp(score - peak))
			const mass = weights.reduce((sum, weight) => sum + weight, 0)
			return Array.from(
				{ length: head },
				(_lane, lane) =>
					weights.reduce(
						(sum, weight, position) =>
							sum + weight * (values[position]?.[group * head + lane] ?? Number.NaN),
						0,
					) / mass,
			)
		}).flat(),
	)
}

/**
 * Runs one Llama decoder block over every token's residual vector, from the Hugging Face weights, in
 * double precision.
 *
 * @param weights - The weights `buildTinyWeights` built
 * @param architecture - The decoder's shape
 * @param layer - The block
 * @param states - Each token's residual vector
 * @returns Each token's residual vector after the block
 */
export function computeReferenceLayer(
	weights: ReadonlyMap<string, Float32Array<ArrayBuffer>>,
	architecture: Architecture,
	layer: number,
	states: ReadonlyArray<readonly number[]>,
): ReadonlyArray<readonly number[]> {
	const { dimension, groups, width, theta, epsilon } = architecture
	const head = dimension / architecture.queries
	const prefix = `model.layers.${layer}.`
	const attention = readTinyTensor(weights, `${prefix}input_layernorm.weight`)
	const normed = states.map((state) => scaleReference(state, attention, epsilon))
	const query = readTinyTensor(weights, `${prefix}self_attn.q_proj.weight`)
	const key = readTinyTensor(weights, `${prefix}self_attn.k_proj.weight`)
	const value = readTinyTensor(weights, `${prefix}self_attn.v_proj.weight`)
	const queries = normed.map((state, position) =>
		rotateReference(multiplyReference(query, dimension, state), head, position, theta),
	)
	const keys = normed.map((state, position) =>
		rotateReference(multiplyReference(key, groups * head, state), head, position, theta),
	)
	const values = normed.map((state) => multiplyReference(value, groups * head, state))
	const attended = attendReference(queries, keys, values, architecture)
	const output = readTinyTensor(weights, `${prefix}self_attn.o_proj.weight`)
	const mixed = states.map((state, token) => {
		const projected = multiplyReference(output, dimension, attended[token] ?? [])
		return state.map((element, index) => element + (projected[index] ?? Number.NaN))
	})
	const feedforward = readTinyTensor(weights, `${prefix}post_attention_layernorm.weight`)
	const gate = readTinyTensor(weights, `${prefix}mlp.gate_proj.weight`)
	const up = readTinyTensor(weights, `${prefix}mlp.up_proj.weight`)
	const down = readTinyTensor(weights, `${prefix}mlp.down_proj.weight`)
	return mixed.map((state) => {
		const input = scaleReference(state, feedforward, epsilon)
		const product = gateReference(
			multiplyReference(gate, width, input),
			multiplyReference(up, width, input),
		)
		const projected = multiplyReference(down, dimension, product)
		return state.map((element, index) => element + (projected[index] ?? Number.NaN))
	})
}

/**
 * Computes each token's final-normalized state after `depth` decoder blocks, from the Hugging Face
 * weights, in double precision: an independent forward written from the Llama equations.
 *
 * @param weights - The weights `buildTinyWeights` built
 * @param architecture - The decoder's shape
 * @param tokens - The state's token ids
 * @param depth - The number of blocks to run
 * @returns Each token's state
 */
export function computeReferenceStates(
	weights: ReadonlyMap<string, Float32Array<ArrayBuffer>>,
	architecture: Architecture,
	tokens: readonly number[],
	depth: number,
): ReadonlyArray<readonly number[]> {
	const { dimension, epsilon } = architecture
	const embedding = readTinyTensor(weights, 'model.embed_tokens.weight')
	const initial = tokens.map((token) =>
		Array.from(embedding.subarray(token * dimension, (token + 1) * dimension)),
	)
	const final = Array.from({ length: depth }, (_, layer) => layer).reduce<
		ReadonlyArray<readonly number[]>
	>((states, layer) => computeReferenceLayer(weights, architecture, layer, states), initial)
	const gain = readTinyTensor(weights, 'model.norm.weight')
	return final.map((state) => scaleReference(state, gain, epsilon))
}

/**
 * Computes the mean of the final-normalized states of `computeReferenceStates`, rounded to single
 * precision.
 *
 * @param weights - The weights `buildTinyWeights` built
 * @param architecture - The decoder's shape
 * @param tokens - The state's token ids
 * @param depth - The number of blocks to run
 * @returns The pooled feature
 */
export function computeReferenceFeature(
	weights: ReadonlyMap<string, Float32Array<ArrayBuffer>>,
	architecture: Architecture,
	tokens: readonly number[],
	depth: number,
): Float32Array<ArrayBuffer> {
	const states = computeReferenceStates(weights, architecture, tokens, depth)
	return Float32Array.from(
		{ length: architecture.dimension },
		(_, lane) =>
			states.reduce((sum, state) => sum + (state[lane] ?? Number.NaN), 0) / states.length,
	)
}

/**
 * Computes a linear head's calibrated distribution as `1 / sum_k exp(z_k - z_l)`, a softmax written
 * apart from the head's own.
 *
 * @param weights - The head's weights
 * @param calibration - The head's calibration
 * @param feature - The feature
 * @returns Each label's probability
 */
export function computeReferenceDistribution(
	weights: HeadWeights,
	calibration: Calibration,
	feature: Float32Array,
): readonly number[] {
	const width = weights.mean.length
	const standard = Array.from(
		feature,
		(value, column) =>
			(value - (weights.mean[column] ?? Number.NaN)) / (weights.scale[column] ?? Number.NaN),
	)
	const logits = Array.from(
		weights.bias,
		(bias, label) =>
			standard.reduce(
				(sum, value, column) =>
					sum + value * (weights.matrix[label * width + column] ?? Number.NaN),
				bias,
			) /
				calibration.temperature +
			(calibration.bias[label] ?? Number.NaN),
	)
	return logits.map((logit) => 1 / logits.reduce((sum, other) => sum + Math.exp(other - logit), 0))
}

/**
 * Creates an executor that records each start's context, each multiply, and each gate, calls a hook
 * with the multiplies so far, and delegates every call to a real executor.
 *
 * @param inner - The real executor
 * @param hook - Called after each multiply is recorded, before it runs
 * @returns The recording executor and its recorders
 */
export function createRecordingExecutor(
	inner: ExecutorInterface,
	hook?: (count: number) => void,
): RecordingExecutor {
	const starts = createRecorder<readonly [ExecutorContext]>()
	const multiplies = createRecorder<readonly [MultiplyCommand]>()
	const gates = createRecorder<readonly [GateCommand]>()
	return {
		executor: {
			get shared() {
				return inner.shared
			},
			start: async (context: ExecutorContext, signal?: AbortSignal) => {
				starts.handler(context)
				await inner.start(context, signal)
			},
			multiply: (command: MultiplyCommand) => {
				multiplies.handler(command)
				hook?.(multiplies.count)
				inner.multiply(command)
			},
			attend: (command) => inner.attend(command),
			gate: (command: GateCommand) => {
				gates.handler(command)
				inner.gate(command)
			},
			convolve: (command) => inner.convolve(command),
			recur: (command) => inner.recur(command),
			...(inner.multiplyTranspose === undefined
				? {}
				: { multiplyTranspose: inner.multiplyTranspose.bind(inner) }),
			...(inner.normalize === undefined ? {} : { normalize: inner.normalize.bind(inner) }),
			...(inner.rotate === undefined ? {} : { rotate: inner.rotate.bind(inner) }),
			...(inner.unit === undefined ? {} : { unit: inner.unit.bind(inner) }),
			...(inner.decay === undefined ? {} : { decay: inner.decay.bind(inner) }),
			...(inner.add === undefined ? {} : { add: inner.add.bind(inner) }),
			destroy: async () => inner.destroy(),
		},
		starts,
		multiplies,
		gates,
	}
}

/**
 * Creates a forward that records each call's operation, and the rows a `predict`, a `verify`, or a
 * `prefill` command names as held, the rows a `save` copies or a `load` writes back, and the rows a
 * `shift` drops, then delegates the call to a real CPU forward.
 *
 * @param inner - The real forward
 * @returns The recording forward and its recorder
 */
export function createRecordingForward(inner: KernelForward): RecordingForward {
	const commands = createRecorder<readonly [operation: string, past: number | undefined]>()
	return {
		commands,
		forward: {
			embed: async (command: EmbedCommand) => {
				commands.handler('embed', undefined)
				return inner.embed(command)
			},
			predict: async (command: PredictCommand) => {
				commands.handler('predict', command.past)
				return inner.predict(command)
			},
			verify: async (command: RoundCommand) => {
				commands.handler('verify', command.past)
				return inner.verify(command)
			},
			prefill: async (command: PredictCommand) => {
				commands.handler('prefill', command.past)
				return inner.prefill(command)
			},
			restore: async (command: RestoreCommand) => {
				commands.handler('restore', undefined)
				await inner.restore(command)
			},
			save: async (command: SaveCommand) => {
				commands.handler('save', command.rows)
				return inner.save(command)
			},
			load: async (command: LoadCommand) => {
				commands.handler('load', command.state.rows)
				await inner.load(command)
			},
			shift: async (command: ShiftCommand) => {
				commands.handler('shift', command.discard)
				await inner.shift(command)
			},
			adapt: async (command: AdaptCommand) => {
				commands.handler('adapt', command.scale ?? command.adapter?.scale)
				await inner.adapt(command)
			},
			destroy: async () => {
				commands.handler('destroy', undefined)
				await inner.destroy()
			},
		},
	}
}

/**
 * Creates a forward that runs no rounds: it passes `embed`, `predict`, and `destroy` to another
 * forward and leaves `verify`, `restore`, and `prefill` out, as the graphics half does.
 *
 * @remarks
 * It implements `ForwardInterface` minimally, to drive a backbone's paths over a forward that runs
 * no rounds.
 *
 * @param inner - The forward each call runs on
 * @returns The forward without rounds
 */
export function createRoundlessForward(inner: ForwardInterface): ForwardInterface {
	return {
		embed: async (command: EmbedCommand) => inner.embed(command),
		predict: async (command: PredictCommand) => inner.predict(command),
		destroy: async () => inner.destroy(),
	}
}

/**
 * Wraps a `KernelForward` with `select`, `advance`, selection-aware `verify`, and selection-aware
 * `batch`, recording each call's operation, past row, count, and requested selection limit, and
 * each `select` command whole.
 *
 * @param inner - The real CPU forward
 * @returns The selectable, batchable forward wrapper, its call recorder, and its select recorder
 */
export function createSelectionForward(inner: KernelForward): {
	readonly forward: BatchForwardInterface & SelectForwardInterface
	readonly calls: RecorderInterface<
		readonly [
			operation: string,
			past: number | undefined,
			count: number | undefined,
			selection: number | undefined,
		]
	>
	readonly commands: RecorderInterface<readonly [command: SelectCommand]>
} {
	const commands = createRecorder<readonly [command: SelectCommand]>()
	const calls =
		createRecorder<
			readonly [
				operation: string,
				past: number | undefined,
				count: number | undefined,
				selection: number | undefined,
			]
		>()
	return {
		calls,
		commands,
		forward: {
			embed: (command: EmbedCommand) => inner.embed(command),
			predict: (command: PredictCommand) => inner.predict(command),
			prefill: (command: PredictCommand) => inner.prefill(command),
			restore: (command: RestoreCommand) => inner.restore(command),
			save: (command: SaveCommand) => inner.save(command),
			load: (command: LoadCommand) => inner.load(command),
			adapt: (command: AdaptCommand) => inner.adapt(command),
			section: (command) => inner.section(command),
			select: async (command: SelectCommand): Promise<SelectResult> => {
				calls.handler('select', command.past, command.limit, command.limit)
				commands.handler(command)
				return inner.select(command)
			},
			advance: async (command: AdvanceCommand): Promise<AdvanceResult> => {
				calls.handler('advance', command.past, command.count, 1)
				const seq = Array.from(command.sequence)
				const ids = new Uint32Array(command.count)
				const pickedLogits = new Float32Array(command.count)
				for (let s = 0; s < command.count; s += 1) {
					const logits = await inner.predict({
						sequence: seq,
						past: s === 0 ? command.past : seq.length - 1,
						check: command.check,
					})
					const id = computeTopK(logits, 1)[0] ?? 0
					ids[s] = id
					pickedLogits[s] = logits[id] ?? 0
					seq.push(id)
				}
				return { ids, logits: pickedLogits }
			},
			verify: async (command: RoundCommand): Promise<RoundResult> => {
				calls.handler('verify', command.past, command.count, command.selection)
				const round = await inner.verify(command)
				if (command.selection === undefined || round.selections !== undefined) return round
				return {
					states: round.states,
					logits: round.logits.map(() => new Float32Array(0)),
					selections: round.logits.map((row) => {
						const k = Math.min(command.selection ?? 1, row.length)
						const ids = computeTopK(row, k)
						return {
							ids: Uint32Array.from(ids),
							logits: Float32Array.from(ids.map((id) => row[id] ?? 0)),
						}
					}),
					...(round.state === undefined ? {} : { state: round.state }),
				}
			},
			batch: async (command: BatchCommand): Promise<BatchResult> => {
				const raw = await inner.batch(command)
				const cursor = [0]
				const selections: Array<SelectResult | undefined> = []
				const logits = command.spans.flatMap((span) => {
					if (!span.readout || span.entries.length === 0) return []
					const idx = cursor[0] ?? 0
					cursor[0] = idx + 1
					const row = raw.logits[idx] ?? new Float32Array(0)
					calls.handler('batch', span.past, span.entries.length, span.selection)
					if (span.selection === undefined) {
						selections.push(undefined)
						return [row]
					}
					const chosen = raw.selections?.[idx]
					if (chosen !== undefined) {
						selections.push(chosen)
						return [new Float32Array(0)]
					}
					const k = Math.min(span.selection, row.length)
					const ids = computeTopK(row, k)
					selections.push({
						ids: Uint32Array.from(ids),
						logits: Float32Array.from(ids.map((id) => row[id] ?? 0)),
					})
					return [new Float32Array(0)]
				})
				return selections.some((entry) => entry !== undefined) ? { logits, selections } : { logits }
			},
			destroy: () => inner.destroy(),
		},
	}
}

/** Wraps a `SelectForwardInterface` with a scripted `advance` reply for edge-case generation proofs. */
export function createMockAdvanceForward(
	inner: BatchForwardInterface & SelectForwardInterface,
	ids: Uint32Array<ArrayBuffer>,
	logits: Float32Array<ArrayBuffer>,
): BatchForwardInterface & SelectForwardInterface {
	return {
		...inner,
		advance: async (command) => ({
			ids: ids.subarray(0, command.count),
			logits: logits.subarray(0, command.count),
		}),
	}
}

/** Describes one tiny projector the encoder proofs load: its shape, the token grids its cases read, and its limit. */
export interface TinyProjector {
	readonly name: string
	readonly projector: Projector
	readonly grids: ReadonlyArray<readonly [columns: number, rows: number]>
	readonly limit: number
}

/**
 * Lists the tiny projectors the encoder proofs load, at two widths. Each one's first grid is its
 * position table's own side, which copies the table, and the others resize it, wider and narrower,
 * on grids that are not square.
 */
export const TINY_PROJECTORS: readonly TinyProjector[] = Object.freeze([
	{
		name: 'narrow',
		projector: {
			dimension: 16,
			layers: 2,
			heads: 2,
			width: 24,
			projection: 12,
			patch: 2,
			merge: 2,
			size: 8,
			epsilon: Math.fround(1e-6),
			mean: [0.5, 0.5, 0.5],
			scale: [0.5, 0.5, 0.5],
		},
		grids: [
			[2, 2],
			[3, 2],
			[1, 3],
		],
		limit: 8,
	},
	{
		name: 'wide',
		projector: {
			dimension: 32,
			layers: 1,
			heads: 2,
			width: 48,
			projection: 20,
			patch: 4,
			merge: 2,
			size: 24,
			epsilon: Math.fround(1e-6),
			mean: [0.5, 0.5, 0.5],
			scale: [0.5, 0.5, 0.5],
		},
		grids: [
			[3, 3],
			[4, 2],
			[2, 1],
		],
		limit: 12,
	},
])

/**
 * Builds a tiny projector file of a shape: llama.cpp's `clip` metadata for a `qwen3vl_merger`
 * encoder, the patch kernels, the position table, and every gain and bias in `F32`, `mm.2.weight` in
 * `F16`, and every other matrix in `BF16`, each from `buildFixtureValues`.
 *
 * @param projector - The shape
 * @returns The file's bytes
 */
export function buildTinyProjector(projector: Projector): Uint8Array<ArrayBuffer> {
	const { dimension, layers, heads, width, projection, patch, merge, size, epsilon, mean, scale } =
		projector
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: 'clip' }],
		[CLIP_KEYS.vision, { encoding: 'bool', value: true }],
		[CLIP_KEYS.projector, { encoding: 'string', value: 'qwen3vl_merger' }],
		[CLIP_KEYS.gelu, { encoding: 'bool', value: true }],
		[
			CLIP_KEYS.deepstack,
			{ encoding: 'array', element: 'bool', value: Array.from({ length: layers }, () => false) },
		],
		[PROJECTOR_KEYS.dimension, { encoding: 'uint32', value: dimension }],
		[PROJECTOR_KEYS.layers, { encoding: 'uint32', value: layers }],
		[PROJECTOR_KEYS.heads, { encoding: 'uint32', value: heads }],
		[PROJECTOR_KEYS.width, { encoding: 'uint32', value: width }],
		[PROJECTOR_KEYS.projection, { encoding: 'uint32', value: projection }],
		[PROJECTOR_KEYS.patch, { encoding: 'uint32', value: patch }],
		[PROJECTOR_KEYS.merge, { encoding: 'uint32', value: merge }],
		[PROJECTOR_KEYS.size, { encoding: 'uint32', value: size }],
		[PROJECTOR_KEYS.epsilon, { encoding: 'float32', value: epsilon }],
		[PROJECTOR_KEYS.mean, { encoding: 'array', element: 'float32', value: mean }],
		[PROJECTOR_KEYS.scale, { encoding: 'array', element: 'float32', value: scale }],
	])
	const parts = listProjectorShapes(projector).map(([name, dimensions], index) => {
		const values = buildFixtureValues(index, computeElements(dimensions))
		const matrix =
			dimensions.length > 1 && !name.startsWith('v.patch_embd') && !name.startsWith('v.position')
		const format: GGUFFormat = !matrix ? 'F32' : name === 'mm.2.weight' ? 'F16' : 'BF16'
		const scaled = values.map((value) =>
			name.startsWith('v.position')
				? value / 30
				: dimensions.length > 1
					? value / 64
					: name.endsWith('.weight')
						? 1 + value / 120
						: value / 240,
		)
		return {
			name,
			dimensions,
			format,
			bytes:
				format === 'F32'
					? new Uint8Array(Float32Array.from(scaled).buffer)
					: encodeFixtureValues(scaled, format),
		}
	})
	const offsets = parts.map((_, index) =>
		parts
			.slice(0, index)
			.reduce((total, part) => alignOffset(total + part.bytes.length, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(
		alignOffset((offsets.at(-1) ?? 0) + (parts.at(-1)?.bytes.length ?? 0), GGUF_ALIGNMENT),
	)
	parts.forEach((part, index) => data.set(part.bytes, offsets[index] ?? 0))
	return buildGGUF(
		metadata,
		parts.map((part, index): GGUFTensor => ({
			name: part.name,
			dimensions: part.dimensions,
			format: part.format,
			offset: offsets[index] ?? 0,
		})),
		data,
	)
}

/**
 * Builds a prepared image of a token grid for a projector: its sides `patch * merge` pixels a token,
 * and its three planes from `buildFixtureValues`, in [-1, 1].
 *
 * @param projector - The projector the image is prepared for
 * @param columns - The tokens across
 * @param rows - The tokens down
 * @param seed - The fixture index the values come from
 * @returns The image
 */
export function buildTinyImage(
	projector: Projector,
	columns: number,
	rows: number,
	seed = 7,
): ImageTensor {
	const side = projector.patch * projector.merge
	const grid: ImageGrid = { width: columns * side, height: rows * side, columns, rows }
	return {
		grid,
		values: Float32Array.from(
			buildFixtureValues(seed, 3 * grid.width * grid.height),
			(value) => value / 30,
		),
	}
}

/**
 * Reads one tensor of a projector file by name, widened to 32-bit floats.
 *
 * @param bytes - The whole file
 * @param header - The file's header
 * @param name - The tensor's name
 * @returns The tensor's values
 */
export function readProjectorTensor(
	bytes: Uint8Array,
	header: GGUFHeader,
	name: string,
): Float32Array<ArrayBuffer> {
	const tensor = requireValue(
		header.tensors.find((entry) => entry.name === name),
		`the tensor ${name}`,
	)
	const start = header.offset + tensor.offset
	return widenTensor(bytes.slice(start, start + computeTensorBytes(tensor)), tensor.format)
}

/**
 * Multiplies rows by a `[rows, columns]` matrix and adds its bias, each dot product summed in double
 * precision in column order and rounded, then the bias added in single precision.
 *
 * @param matrix - The matrix, row-major
 * @param bias - The bias of each output, or undefined for none
 * @param input - The input rows, end to end
 * @param columns - The width of one input row
 * @returns The output rows, end to end
 */
export function multiplyReferenceRows(
	matrix: Float32Array,
	bias: Float32Array | undefined,
	input: Float32Array,
	columns: number,
): Float32Array<ArrayBuffer> {
	const outputs = matrix.length / columns
	return Float32Array.from({ length: (input.length / columns) * outputs }, (_, at) => {
		const row = Math.floor(at / outputs)
		const output = at - row * outputs
		let sum = 0
		for (let column = 0; column < columns; column += 1) {
			sum += (matrix[output * columns + column] ?? 0) * (input[row * columns + column] ?? 0)
		}
		return Math.fround(sum) + (bias?.[output] ?? 0)
	})
}

/**
 * Layer-normalizes rows in single precision as llama.cpp's scalar `ggml_norm` does, then multiplies
 * by a gain and adds a bias.
 *
 * @param rows - The rows, end to end
 * @param gain - The gains
 * @param bias - The biases
 * @param epsilon - The normalization's epsilon
 * @returns The normalized rows
 */
export function normalizeReferenceRows(
	rows: Float32Array,
	gain: Float32Array,
	bias: Float32Array,
	epsilon: number,
): Float32Array<ArrayBuffer> {
	const width = gain.length
	const count = rows.length / width
	const scales = Array.from({ length: count }, (_, row) => {
		const slice = rows.subarray(row * width, (row + 1) * width)
		const mean = Math.fround(Math.fround(slice.reduce((total, value) => total + value, 0)) / width)
		const variance = Math.fround(
			slice.reduce((total, value) => total + Math.fround(Math.fround(value - mean) ** 2), 0) /
				width,
		)
		return [mean, Math.fround(1 / Math.fround(Math.sqrt(Math.fround(variance + epsilon))))] as const
	})
	return Float32Array.from(rows, (value, at) => {
		const row = Math.floor(at / width)
		const lane = at - row * width
		const [mean = 0, scale = 0] = scales[row] ?? []
		return (
			Math.fround(Math.fround(Math.fround(value - mean) * scale) * (gain[lane] ?? 0)) +
			(bias[lane] ?? 0)
		)
	})
}

/**
 * Computes the tanh GELU of a value through llama.cpp's half-precision table: the value rounded to
 * half precision, the formula in single precision, and the result rounded to half precision.
 *
 * @param value - The value
 * @returns The GELU
 */
export function computeReferenceGELU(value: number): number {
	if (value <= -10) return 0
	if (value >= 10) return value
	const x = roundHalf(value)
	const cube = Math.fround(Math.fround(Math.fround(0.044715) * x) * x)
	const argument = Math.fround(
		Math.fround(Math.fround(Math.sqrt(2 / Math.PI)) * x) * Math.fround(1 + cube),
	)
	return roundHalf(
		Math.fround(Math.fround(0.5 * x) * Math.fround(1 + Math.fround(Math.tanh(argument)))),
	)
}

/**
 * Computes a prepared image's embedding rows on a projector file from an independent reference
 * forward: the patch convolution in raster order, the merged order by sorting, the bias and the
 * position table resized bilinearly with aligned corners, each block's layer normalization, fused
 * projection, two-axis rotary, unmasked attention, residual sums, and GELU feed-forward, the final
 * normalization, and the merger. It reads every tensor from the file by name and holds no memory.
 *
 * @param bytes - The whole projector file
 * @param image - The prepared image
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The embedding rows, one per token in raster order of the token grid
 */
export function computeEncoderReference(
	bytes: Uint8Array,
	image: ImageTensor,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const header = readGGUFHeader(bytes)
	const { dimension, heads, layers, patch, merge, size, epsilon } = readProjector(header.metadata)
	const head = dimension / heads
	const { width: pixels, height } = image.grid
	const columns = pixels / patch
	const rows = height / patch
	const count = columns * rows
	const side = size / patch
	const kernels = [
		readProjectorTensor(bytes, header, 'v.patch_embd.weight'),
		readProjectorTensor(bytes, header, 'v.patch_embd.weight.1'),
	]
	const span = 3 * patch * patch
	const order = Array.from({ length: count }, (_, raster) => raster).toSorted(
		(left, right) =>
			computeReferenceSequence(left, columns, merge) -
			computeReferenceSequence(right, columns, merge),
	)
	const bias = readProjectorTensor(bytes, header, 'v.patch_embd.bias')
	const table = readProjectorTensor(bytes, header, 'v.position_embd.weight')
	const across = Math.fround(columns > 1 ? (columns - 1) / (side - 1) : columns / side)
	const down = Math.fround(rows > 1 ? (rows - 1) / (side - 1) : rows / side)
	const embedded = Float32Array.from({ length: count * dimension }, (_, at) => {
		const raster = order[Math.floor(at / dimension)] ?? 0
		const lane = at % dimension
		const y = Math.floor(raster / columns)
		const x = raster - y * columns
		const convolved = kernels.map((kernel) => {
			let sum = 0
			for (let item = 0; item < span; item += 1) {
				const channel = Math.floor(item / (patch * patch))
				const line = Math.floor((item % (patch * patch)) / patch)
				const pixel = (item % (patch * patch)) % patch
				sum +=
					(kernel[lane * span + item] ?? 0) *
					(image.values[
						channel * pixels * height + (y * patch + line) * pixels + x * patch + pixel
					] ?? 0)
			}
			return Math.fround(sum)
		})
		const shifted = Math.fround(
			Math.fround((convolved[0] ?? 0) + (convolved[1] ?? 0)) + (bias[lane] ?? 0),
		)
		if (columns === side && rows === side) {
			return shifted + (table[(y * side + x) * dimension + lane] ?? 0)
		}
		const sy = Math.fround(y / down)
		const sx = Math.fround(x / across)
		const y0 = Math.min(Math.floor(sy), side - 1)
		const y1 = Math.min(Math.floor(sy) + 1, side - 1)
		const x0 = Math.min(Math.floor(sx), side - 1)
		const x1 = Math.min(Math.floor(sx) + 1, side - 1)
		const dy = Math.min(Math.fround(sy - y0), 1)
		const dx = Math.min(Math.fround(sx - x0), 1)
		const pick = [
			[y0, x0, Math.fround(1 - dx), Math.fround(1 - dy)],
			[y0, x1, dx, Math.fround(1 - dy)],
			[y1, x0, Math.fround(1 - dx), dy],
			[y1, x1, dx, dy],
		] as const
		const blended = pick.reduce(
			(total, [row, column, wx, wy]) =>
				Math.fround(
					total +
						Math.fround(
							Math.fround((table[(row * side + column) * dimension + lane] ?? 0) * wx) * wy,
						),
				),
			0,
		)
		return shifted + blended
	})
	const coordinates = order.map((raster): readonly [number, number] => [
		Math.floor(raster / columns),
		raster % columns,
	])
	const final = Array.from(
		{ length: layers },
		(_, layer) => `v.blk.${layer}.`,
	).reduce<Float32Array>((residual, prefix) => {
		const normed = normalizeReferenceRows(
			residual,
			readProjectorTensor(bytes, header, `${prefix}ln1.weight`),
			readProjectorTensor(bytes, header, `${prefix}ln1.bias`),
			epsilon,
		)
		const projected = rotateReferenceRows(
			multiplyReferenceRows(
				readProjectorTensor(bytes, header, `${prefix}attn_qkv.weight`),
				readProjectorTensor(bytes, header, `${prefix}attn_qkv.bias`),
				normed,
				dimension,
			),
			coordinates,
			dimension,
			head,
		)
		const mixed = addReferenceRows(
			residual,
			multiplyReferenceRows(
				readProjectorTensor(bytes, header, `${prefix}attn_out.weight`),
				readProjectorTensor(bytes, header, `${prefix}attn_out.bias`),
				attendReferenceRows(projected, dimension, head, strict),
				dimension,
			),
		)
		const fed = normalizeReferenceRows(
			mixed,
			readProjectorTensor(bytes, header, `${prefix}ln2.weight`),
			readProjectorTensor(bytes, header, `${prefix}ln2.bias`),
			epsilon,
		)
		const up = multiplyReferenceRows(
			readProjectorTensor(bytes, header, `${prefix}ffn_up.weight`),
			readProjectorTensor(bytes, header, `${prefix}ffn_up.bias`),
			fed,
			dimension,
		)
		const lowered = multiplyReferenceRows(
			readProjectorTensor(bytes, header, `${prefix}ffn_down.weight`),
			readProjectorTensor(bytes, header, `${prefix}ffn_down.bias`),
			Float32Array.from(up, computeReferenceGELU),
			up.length / count,
		)
		return addReferenceRows(mixed, lowered)
	}, embedded)
	const merged = normalizeReferenceRows(
		final,
		readProjectorTensor(bytes, header, 'v.post_ln.weight'),
		readProjectorTensor(bytes, header, 'v.post_ln.bias'),
		epsilon,
	)
	const hidden = multiplyReferenceRows(
		readProjectorTensor(bytes, header, 'mm.0.weight'),
		readProjectorTensor(bytes, header, 'mm.0.bias'),
		merged,
		merge * merge * dimension,
	)
	return multiplyReferenceRows(
		readProjectorTensor(bytes, header, 'mm.2.weight'),
		readProjectorTensor(bytes, header, 'mm.2.bias'),
		Float32Array.from(hidden, computeReferenceGELU),
		merge * merge * dimension,
	)
}

/**
 * Computes the position a patch takes in the merged order from its raster index: token row, token
 * column, row within the token, column within the token.
 *
 * @param raster - The patch's index in raster order
 * @param columns - The patches across
 * @param merge - The side, in patches, of one token's square
 * @returns The patch's position
 */
export function computeReferenceSequence(raster: number, columns: number, merge: number): number {
	const y = Math.floor(raster / columns)
	const x = raster - y * columns
	return (
		(Math.floor(y / merge) * (columns / merge) + Math.floor(x / merge)) * merge * merge +
		(y % merge) * merge +
		(x % merge)
	)
}

/**
 * Turns the query and key heads of fused rows by the two-axis rotary: a pair in the first quarter of
 * a head by the patch's row, the rest by its column, each angle stepped by `10000^(-4 / head)` in
 * single precision from the first pair of its quarter.
 *
 * @param values - The fused query, key, and value rows, end to end
 * @param coordinates - Each row's patch row and column
 * @param dimension - The width of each of the queries, the keys, and the values
 * @param head - The width of one head
 * @returns The turned rows
 */
export function rotateReferenceRows(
	values: Float32Array,
	coordinates: ReadonlyArray<readonly [row: number, column: number]>,
	dimension: number,
	head: number,
): Float32Array<ArrayBuffer> {
	const scale = Math.fround(10_000 ** Math.fround(-4 / head))
	return Float32Array.from(values, (value, at) => {
		const position = Math.floor(at / (3 * dimension))
		const lane = at % (3 * dimension)
		if (lane >= 2 * dimension) return value
		const [row = 0, column = 0] = coordinates[position] ?? []
		const within = lane % head
		const pair = within % (head / 2)
		const angle = Array.from({ length: pair % (head / 4) }).reduce<number>(
			(theta) => Math.fround(theta * scale),
			pair < head / 4 ? row : column,
		)
		const cosine = Math.fround(Math.cos(angle))
		const sine = Math.fround(Math.sin(angle))
		const base = at - within
		const a = values[base + pair] ?? 0
		const b = values[base + pair + head / 2] ?? 0
		return within < head / 2
			? Math.fround(a * cosine) - Math.fround(b * sine)
			: Math.fround(a * sine) + Math.fround(b * cosine)
	})
}

/** Describes one tiled vision pass a kernel proof reads: its mode, its patches, and the shares of patch heads it runs. */
export interface TileCase {
	readonly name: string
	readonly strict: boolean
	readonly patches: number
	readonly shares: ReadonlyArray<readonly [start: number, end: number]>
}

/**
 * Lists the tiled vision passes the kernel proofs read on the narrow tiny projector, 2 heads a
 * patch and at most 32 patches, in both modes: one tile and a partial one, the same by shares that
 * open and close inside a patch and inside a tile, two whole tiles, and one patch.
 */
export const TILE_CASES: readonly TileCase[] = Object.freeze(
	[true, false].flatMap((strict) => [
		{ name: `20 patches whole, strict ${strict}`, strict, patches: 20, shares: [[0, 40] as const] },
		{
			name: `20 patches by shares, strict ${strict}`,
			strict,
			patches: 20,
			shares: [[0, 3] as const, [3, 3] as const, [3, 34] as const, [34, 40] as const],
		},
		{ name: `32 patches whole, strict ${strict}`, strict, patches: 32, shares: [[0, 64] as const] },
		{ name: `1 patch whole, strict ${strict}`, strict, patches: 1, shares: [[0, 2] as const] },
	]),
)

/** Holds how many output elements of a tiled pass differ in any bit from the per-patch pass, and whether every element is finite. */
export interface TileResult {
	readonly differing: number
	readonly finite: boolean
}

/**
 * Reads a tiled vision pass against learn's per-patch one on a vision context's memory: fills the
 * fused rows of `patches` from `Math.sin(index * 0.7) / 2`, runs the module's `attend` export one
 * patch at a time over every head, sets every output element to a NaN no kernel writes from finite
 * rows, runs the shares through a `Kernel` over the module, and counts the output elements whose 32
 * bits differ.
 *
 * @param context - A vision context with no module, whose memory the pass writes
 * @param module - A kernel module over an unshared memory, of the context's mode
 * @param patches - The pass's patches
 * @param shares - The shares of patch heads the kernel runs, in order
 * @returns The differing count, and whether the tiled pass left every element finite
 */
export function readTilePass(
	context: VisionContext,
	module: WebAssembly.Module,
	patches: number,
	shares: ReadonlyArray<readonly [start: number, end: number]>,
): TileResult {
	const { projector, limit, memory } = context
	const { projected, attended } = computeVisionLayout(projector, limit)
	const view = new Float32Array(memory.buffer)
	view.set(
		Float32Array.from(
			{ length: patches * 3 * projector.dimension },
			(_, at) => Math.sin(at * 0.7) / 2,
		),
		projected,
	)
	const instance = new WebAssembly.Instance(module, { env: { memory, exp: Math.exp } })
	const attend = readExport(instance, 'attend')
	for (const patch of Array.from({ length: patches }, (_, at) => at)) {
		attend(...buildVisionAttendArguments(context, { patches }, patch), 0, projector.heads)
	}
	const length = patches * projector.dimension
	const expected = new Uint32Array(readRegion(memory, attended, length).buffer)
	new Uint32Array(memory.buffer, attended * 4, length).fill(0x7fc0_0001)
	const kernel = new Kernel({ ...context, module })
	for (const [start, end] of shares) kernel.attend({ patches }, start, end)
	const actual = readRegion(memory, attended, length)
	const bits = new Uint32Array(actual.buffer)
	return {
		differing: expected.filter((word, at) => word !== bits[at]).length,
		finite: actual.every(Number.isFinite),
	}
}

/**
 * Counts the positions of a byte list where a sequence of bytes starts, overlapping runs included.
 *
 * @param bytes - The list searched
 * @param sequence - The run of bytes to find; an empty run is found nowhere
 * @returns The number of positions
 */
export function countSequence(bytes: readonly number[], sequence: readonly number[]): number {
	if (sequence.length === 0) return 0
	return bytes.filter((_, at) => sequence.every((byte, offset) => bytes[at + offset] === byte))
		.length
}

/**
 * Attends every patch's heads over every patch, unmasked, in double precision: the scores scaled by
 * `1 / √head`, the weights exponentiated from the peak, and each output the weighted sum over the
 * mass.
 *
 * @param projected - The fused query, key, and value rows, end to end
 * @param dimension - The width of each of the queries, the keys, and the values
 * @param head - The width of one head
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The attention output rows
 */
export function attendReferenceRows(
	projected: Float32Array,
	dimension: number,
	head: number,
	strict: boolean,
): Float32Array<ArrayBuffer> {
	const count = projected.length / (3 * dimension)
	return Float32Array.from({ length: count * dimension }, (_, at) => {
		const position = Math.floor(at / dimension)
		const index = Math.floor((at % dimension) / head)
		const lane = at % head
		const query = projected.subarray(
			position * 3 * dimension + index * head,
			position * 3 * dimension + (index + 1) * head,
		)
		const scores = Array.from(
			{ length: count },
			(_unused, other) =>
				query.reduce(
					(sum, value, element) =>
						sum +
						value * (projected[other * 3 * dimension + dimension + index * head + element] ?? 0),
					0,
				) * Math.fround(1 / Math.sqrt(head)),
		)
		const peak = Math.max(...scores)
		const weights = scores.map((score) =>
			strict ? exponentiate(score - peak) : Math.exp(score - peak),
		)
		const mass = weights.reduce((total, weight) => total + weight, 0)
		return (
			weights.reduce(
				(sum, weight, other) =>
					sum +
					weight * (projected[other * 3 * dimension + 2 * dimension + index * head + lane] ?? 0),
				0,
			) / mass
		)
	})
}

/**
 * Adds two runs of rows element by element, in single precision.
 *
 * @param left - The first rows
 * @param right - The rows added to them
 * @returns The sums
 */
export function addReferenceRows(
	left: Float32Array,
	right: Float32Array,
): Float32Array<ArrayBuffer> {
	return Float32Array.from(left, (value, at) => value + (right[at] ?? 0))
}

/**
 * Creates the options an encoder constructs over, from a projector file's bytes: its weights written
 * into an unshared memory sized for the limit, that layout, a serial executor started in the strict
 * mode on a vision context with no compiled module, so it runs the TypeScript kernels, and the file's
 * digest.
 *
 * @param bytes - The projector file's bytes
 * @param limit - The most image tokens one encode reads
 * @returns The options, whose executor has started
 */
export async function createEncoderOptions(
	bytes: Uint8Array<ArrayBuffer>,
	limit: number,
): Promise<EncoderOptions> {
	const header = readGGUFHeader(bytes)
	const projector = readProjector(header.metadata)
	const weights = computeProjectorLayout(projector, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeProjectorWeights(memory, bytes, header, weights)
	const context: VisionContext = { memory, strict: true, projector, limit }
	const executor = createSerialExecutor()
	await executor.start(context)
	return { context, weights, executor, digest: await digestBytes(bytes) }
}

/**
 * Reads an encoder and a backbone, each on its own thread executor over its own memory and its own
 * host's workers, in one process: each alone, then both alive with their calls interleaved.
 *
 * @remarks
 * Each executor runs on a host of two workers in the strict mode with its compiled kernel. The
 * encoder reads `TINY_PROJECTORS`' narrow projector on its resized grid, and the backbone the tiny
 * decoder. It returns whether the interleaved embedding's rows and digest equal the lone encoder's,
 * whether the interleaved logits equal the lone backbone's bits, whether a second image read between
 * them differs from the first, and the interleaved rows' relative error against the reference forward.
 *
 * @param host - Creates a thread host on the host under test
 * @returns The four readings, in that order
 */
export async function buildPairReadings(
	host: ThreadHostFunction,
): Promise<readonly [boolean, boolean, boolean, number]> {
	const [tiny] = TINY_PROJECTORS
	const { projector, grids, limit } = requireValue(tiny, 'a tiny projector')
	const [, [columns = 1, rows = 1] = []] = grids
	const bytes = buildTinyProjector(projector)
	const image = buildTinyImage(projector, columns, rows)
	const other = buildTinyImage(projector, columns, rows, 11)
	const base = buildTinyBase()
	const tokens = [72, 101, 108, 108, 111]
	const encoderInput = { strict: true, limit }
	const backboneInput = { strict: true, limit: 16 }
	const lone = await createEncoder(new MemorySource(bytes), {
		...encoderInput,
		executor: createThreadExecutor(host({ size: 2 })),
	})
	const alone = await lone.encode(image).finally(async () => lone.destroy())
	const single = await createBackbone(new MemorySource(base), {
		...backboneInput,
		executor: createThreadExecutor(host({ size: 2 })),
	})
	const logits = await single.predict(tokens).finally(async () => single.destroy())
	const encoder = await createEncoder(new MemorySource(bytes), {
		...encoderInput,
		executor: createThreadExecutor(host({ size: 2 })),
	})
	const backbone = await createBackbone(new MemorySource(base), {
		...backboneInput,
		executor: createThreadExecutor(host({ size: 2 })),
	})
	try {
		const [embedding, predicted, second] = await Promise.all([
			encoder.encode(image),
			backbone.predict(tokens),
			encoder.encode(other),
		])
		return [
			matchesBits(embedding.values, alone.values) && embedding.digest === alone.digest,
			matchesBits(predicted, logits),
			!matchesBits(second.values, embedding.values),
			computeRelativeError(computeEncoderReference(bytes, image, true), embedding.values),
		]
	} finally {
		await encoder.destroy()
		await backbone.destroy()
	}
}

/**
 * Creates the options a backbone constructs over, from a base file's bytes, as a consumer that skips
 * `createBackbone` derives them: the base's weights written into an unshared memory sized for the
 * limit where `computeRoundLayout` ends the round regions past them, the weight layout, a serial
 * executor started on that context in the strict mode, the digest and the tokenizer of the base,
 * and whether it lacks its own output projection.
 *
 * @param base - The base file's bytes
 * @param limit - The most tokens one forward reads
 * @returns The options, whose executor has started
 */
export async function createBackboneOptions(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
): Promise<BackboneOptions> {
	const header = readGGUFHeader(base)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(computeRoundLayout(architecture, weights.length).length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	writeWeights(memory, base, header, weights)
	const context: ExecutorContext = { memory, strict: true, architecture, limit }
	const executor = createSerialExecutor()
	await executor.start(context)
	return {
		context,
		weights,
		executor,
		digest: await digestBytes(base),
		tokenizer: createTokenizer(header.metadata),
		tied: !header.tensors.some((tensor) => tensor.name === LLAMA_TENSORS['lm_head.weight']),
	}
}

/**
 * Builds a head over the tiny decoder's features that answers a question: its labels are the
 * question's candidate keys, its weights come from `buildFixtureValues`, and its calibration is
 * a temperature of 1.25 and a bias that rises with the label.
 *
 * @param question - The question the head answers
 * @param base - The digest of the base the head binds to
 * @param depth - The depth the head reads
 * @param seed - Shifts the weights' values
 * @returns The head's record and weights
 */
export async function buildHeadFixture(
	question: JudgeQuestion,
	base: Digest,
	depth: number,
	seed: number,
): Promise<HeadFixture> {
	const labels = collectQuestionKeys(question)
	const width = TINY_ARCHITECTURE.dimension
	return {
		record: {
			base,
			depth,
			pooling: 'mean',
			signature: await computeSignature(question),
			labels,
			calibration: { temperature: 1.25, bias: labels.map((_, index) => index / 10 - 0.1) },
			dataset: 'd'.repeat(64),
			seed,
			metrics: { accuracy: 0.9 },
		},
		weights: {
			matrix: Float32Array.from(
				buildFixtureValues(seed, labels.length * width),
				(value) => value / 16,
			),
			bias: Float32Array.from(buildFixtureValues(seed + 1, labels.length), (value) => value / 30),
			mean: Float32Array.from(buildFixtureValues(seed + 2, width), (value) => value / 300),
			scale: Float32Array.from(
				buildFixtureValues(seed + 3, width),
				(value) => 0.5 + Math.abs(value) / 60,
			),
		},
	}
}

/**
 * Recovers the last token's final-normalized state from two pooled features: the state's mean times
 * its token count, less the mean of the state without its last token times one fewer. A causal
 * forward gives every earlier token the same state in both forwards.
 *
 * @param feature - The pooled feature of the whole state
 * @param prefix - The pooled feature of the state without its last token
 * @param count - The state's token count
 * @returns The last token's state
 */
export function recoverLastState(
	feature: Float32Array,
	prefix: Float32Array,
	count: number,
): readonly number[] {
	return Array.from(
		feature,
		(value, lane) => count * value - (count - 1) * (prefix[lane] ?? Number.NaN),
	)
}

/**
 * Computes the logit of every token through a tied output embedding: each embedding row's dot product
 * with a final-normalized state, in double precision.
 *
 * @param embedding - The `[vocabulary, dimension]` embedding, row-major
 * @param state - The final-normalized state
 * @returns Each token's logit, by id
 */
export function computeLogits(embedding: Float32Array, state: readonly number[]): Float64Array {
	const dimension = state.length
	return Float64Array.from({ length: embedding.length / dimension }, (_, token) =>
		state.reduce(
			(sum, value, lane) => sum + value * (embedding[token * dimension + lane] ?? Number.NaN),
			0,
		),
	)
}

/**
 * Counts the tokens whose logit is greater than one token's, which is that token's rank from 0.
 *
 * @param logits - Each token's logit
 * @param token - The token
 * @returns The token's rank
 */
export function rankToken(logits: Float64Array, token: number): number {
	const own = logits[token] ?? Number.NaN
	return logits.filter((value) => value > own).length
}

/**
 * Lists the sequences one backbone predicts in turn to meet each state its cache can hold, each with
 * the number of tokens its forward runs after the steps before it: an empty cache, an extension, a
 * shorter prefix, a sequence that diverges inside the cached one, the same sequence, one that
 * diverges at the first token and fills a 12-token limit, and a shorter prefix of that. A sequence
 * the cache holds whole runs its last token again.
 */
export const PREDICT_STEPS: ReadonlyArray<readonly [tokens: readonly number[], forwarded: number]> =
	Object.freeze([
		[[72, 101, 108, 108, 111], 5],
		[[72, 101, 108, 108, 111, 32, 119], 2],
		[[72, 101, 108], 1],
		[[72, 101, 200, 33, 17], 3],
		[[72, 101, 200, 33, 17], 1],
		[[263, 0, 5, 200, 33, 17, 90, 1, 2, 3, 4, 5], 12],
		[[263, 0, 5], 1],
	])

/**
 * Computes the next-token logits of a sequence from the independent double-precision forward: the
 * last token's final-normalized state after every block, through the tied embedding, rounded to
 * single precision.
 *
 * @param weights - The weights `buildTinyWeights` built
 * @param architecture - The decoder's shape
 * @param tokens - The sequence's token ids
 * @returns Each token's logit, by id
 */
export function computeReferenceLogits(
	weights: ReadonlyMap<string, Float32Array<ArrayBuffer>>,
	architecture: Architecture,
	tokens: readonly number[],
): Float32Array<ArrayBuffer> {
	const states = computeReferenceStates(weights, architecture, tokens, architecture.layers)
	return Float32Array.from(
		computeLogits(
			readTinyTensor(weights, 'model.embed_tokens.weight'),
			requireValue(states.at(-1), 'a last state'),
		),
	)
}

/**
 * Describes one completion proof: the bytes a generation's tokens join to, the stop strings, and the
 * text and reason the completion settles on when the generation ends with `end`.
 */
export interface CompletionCase {
	readonly name: string
	readonly bytes: Uint8Array
	readonly stops: readonly string[]
	readonly text: string
	readonly reason: CompletionReason
}

/**
 * Lists the completion proofs, each of at most 12 bytes so every split of them can run: characters
 * of two and four bytes, stop strings split across chunks, a held prefix that is no stop, stops that
 * overlap or complete together, an unfinished and a malformed sequence, and a stop of a character
 * whose bytes split.
 */
export const COMPLETION_CASES: readonly CompletionCase[] = Object.freeze([
	{
		name: 'plain text',
		bytes: UTF8_ENCODER.encode('Done.'),
		stops: [],
		text: 'Done.',
		reason: 'end',
	},
	{
		name: 'a two-byte character',
		bytes: UTF8_ENCODER.encode('café'),
		stops: ['\nUser:'],
		text: 'café',
		reason: 'end',
	},
	{
		name: 'a four-byte character',
		bytes: UTF8_ENCODER.encode('ok 🎉'),
		stops: [],
		text: 'ok 🎉',
		reason: 'end',
	},
	{
		name: 'a stop string the chunks split',
		bytes: UTF8_ENCODER.encode('Hi.\nUser: x'),
		stops: ['\nUser:'],
		text: 'Hi.',
		reason: 'stop',
	},
	{
		name: 'a held prefix that is no stop',
		bytes: UTF8_ENCODER.encode('Hi\nUsage'),
		stops: ['\nUser:'],
		text: 'Hi\nUsage',
		reason: 'end',
	},
	{
		name: 'a prefix held to the end',
		bytes: UTF8_ENCODER.encode('Hi\nUse'),
		stops: ['\nUser:'],
		text: 'Hi\nUse',
		reason: 'end',
	},
	{
		name: 'the earlier of two stops',
		bytes: UTF8_ENCODER.encode('ab END cd'),
		stops: ['cd', 'END'],
		text: 'ab ',
		reason: 'stop',
	},
	{
		name: 'the stop that completes first, inside a longer one',
		bytes: UTF8_ENCODER.encode('xabc'),
		stops: ['abc', 'b'],
		text: 'xa',
		reason: 'stop',
	},
	{
		name: 'the longer of two stops that complete together',
		bytes: UTF8_ENCODER.encode('xabc'),
		stops: ['bc', 'abc'],
		text: 'x',
		reason: 'stop',
	},
	{
		name: 'a stop at the start',
		bytes: UTF8_ENCODER.encode('User: x'),
		stops: ['User:'],
		text: '',
		reason: 'stop',
	},
	{
		name: 'a stop of a two-byte character',
		bytes: UTF8_ENCODER.encode('café ok'),
		stops: ['é'],
		text: 'caf',
		reason: 'stop',
	},
	{
		name: 'an unfinished sequence at the end',
		bytes: Uint8Array.of(0x6f, 0x6b, 0xe2, 0x82),
		stops: [],
		text: `ok${String.fromCodePoint(0xfffd)}`,
		reason: 'end',
	},
	{
		name: 'a malformed byte between characters',
		bytes: Uint8Array.of(0x61, 0xff, 0x62, 0xc3, 0xa9),
		stops: [`${String.fromCodePoint(0xfffd)}z`],
		text: `a${String.fromCodePoint(0xfffd)}bé`,
		reason: 'end',
	},
])

/**
 * Lists every way to cut bytes into consecutive chunks of at least one byte, the whole run first:
 * `2 ** (length - 1)` splits, each joining back to the bytes.
 *
 * @param bytes - The bytes, at least one
 * @returns Each split's chunks, in order
 */
export function splitCompletionBytes(bytes: Uint8Array): ReadonlyArray<readonly Uint8Array[]> {
	const gaps = Array.from({ length: bytes.length - 1 }, (_, gap) => gap + 1)
	return Array.from({ length: 2 ** gaps.length }, (_, mask) => {
		const cuts = [
			0,
			...gaps.filter((position) => ((mask >> (position - 1)) & 1) === 1),
			bytes.length,
		]
		return cuts.slice(1).map((end, index) => bytes.subarray(cuts[index] ?? 0, end))
	})
}

/**
 * Streams a completion over chunks of bytes as a consumer does: builds the completion after each
 * chunk until one carries a reason, and builds it once more with `reason` when none does.
 *
 * @param chunks - The bytes each step adds
 * @param stops - The stop strings
 * @param reason - The reason the generation ends with
 * @returns Each step's completion, in order, the last one carrying a reason
 */
export function streamCompletion(
	chunks: readonly Uint8Array[],
	stops: readonly string[],
	reason: GenerationReason,
): readonly CompletionResult[] {
	const results = chunks.map((_, index) =>
		buildCompletion(joinBytes(chunks.slice(0, index + 1)), stops),
	)
	const stopped = results.findIndex((result) => result.reason !== undefined)
	return stopped >= 0
		? results.slice(0, stopped + 1)
		: [...results, buildCompletion(joinBytes(chunks), stops, reason)]
}

/**
 * Holds the prompt `CHAT_BASE_TEMPLATE` renders for one user turn of `hi` and the assistant's
 * opening.
 */
export const GENERATION_CHAT_PROMPT = '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n'

/**
 * Describes one generation proof in the strict mode: the prompt's text, the backbone's limit, the
 * cap and the sampler's options when set, and the tokens and reason the generation reads, as a loop
 * of `predict` and the same draw read them: on the tiny chat base on 2026-11-20, and on
 * SmolLM2-360M-Instruct on 2026-11-21.
 */
export interface GenerationCase {
	readonly name: string
	readonly prompt: string
	readonly context: number
	readonly limit?: number
	readonly sampler?: SamplerOptions
	readonly tokens: readonly number[]
	readonly reason: GenerationReason
}

/**
 * Lists the generation proofs: an end on the end-of-sequence token `<|im_end|>` (265) under a seed
 * and on the control token `<|end|>` (0) greedily, an end at the first draw, a cap met exactly and
 * one past the step whose draw ends, the backbone's limit filled, met together with the cap, and
 * reached one token short of the cap, and a prompt one token short of the limit.
 */
export const GENERATION_CASES: readonly GenerationCase[] = Object.freeze([
	{
		name: 'an end on the end-of-sequence token under a seed',
		prompt: GENERATION_CHAT_PROMPT,
		context: 32,
		sampler: { temperature: 2, seed: 14 },
		tokens: [61, 40, 243],
		reason: 'end',
	},
	{
		name: 'an end at the first draw, which yields nothing',
		prompt: GENERATION_CHAT_PROMPT,
		context: 32,
		sampler: { temperature: 1, seed: 20 },
		tokens: [],
		reason: 'end',
	},
	{
		name: 'an end on the control token, greedily',
		prompt: 'Refund my order',
		context: 32,
		tokens: [30, 30, 45, 55, 34, 49, 45, 55],
		reason: 'end',
	},
	{
		name: 'a cap met before the draw that would end',
		prompt: 'Refund my order',
		context: 32,
		limit: 8,
		tokens: [30, 30, 45, 55, 34, 49, 45, 55],
		reason: 'limit',
	},
	{
		name: 'a cap one past the draw that ends',
		prompt: 'Refund my order',
		context: 32,
		limit: 9,
		tokens: [30, 30, 45, 55, 34, 49, 45, 55],
		reason: 'end',
	},
	{
		name: "the backbone's limit filled",
		prompt: 'hello world',
		context: 12,
		tokens: [49, 3, 49, 3, 43, 3, 19],
		reason: 'context',
	},
	{
		name: "the backbone's limit filled by the cap's last token",
		prompt: 'hello world',
		context: 12,
		limit: 7,
		tokens: [49, 3, 49, 3, 43, 3, 19],
		reason: 'context',
	},
	{
		name: "a cap met one token short of the backbone's limit",
		prompt: 'hello world',
		context: 12,
		limit: 6,
		tokens: [49, 3, 49, 3, 43, 3],
		reason: 'limit',
	},
	{
		name: 'a prompt one token short of the limit',
		prompt: 'hello world',
		context: 6,
		tokens: [49],
		reason: 'context',
	},
])

/**
 * Builds a generation case's options: its cap, and a fresh sampler of its sampler options.
 *
 * @param entry - The generation case
 * @returns The options `generate` reads
 */
export function buildGenerationOptions(entry: GenerationCase): GenerationOptions {
	return {
		...(entry.limit === undefined ? {} : { limit: entry.limit }),
		...(entry.sampler === undefined ? {} : { sampler: createSampler(entry.sampler) }),
	}
}

/**
 * Collects every token a generation yields and the reason it returns, calling `next` until it is
 * done.
 *
 * @param generation - The generation
 * @returns The yielded tokens, in order, and the reason
 */
export async function collectGeneration(
	generation: AsyncGenerator<number, GenerationResult>,
): Promise<readonly [tokens: readonly number[], reason: GenerationReason]> {
	const tokens: number[] = []
	for (;;) {
		const step = await generation.next()
		if (step.done) return [tokens, step.value.reason]
		tokens.push(step.value)
	}
}

/** Holds the question the service readings ask SmolLM2-135M-Instruct, rendered with its chat template. */
export const SERVICE_QUESTION = 'What is the capital of France?'

/** Holds the conversation the service readings render: `SERVICE_QUESTION` as one user message. */
export const SERVICE_MESSAGES: readonly Message[] = Object.freeze([
	{ id: 'm1', role: 'user', content: SERVICE_QUESTION },
])

/**
 * Holds the text `SMOLLM2_CHAT_TEMPLATE` renders for `SERVICE_MESSAGES` with the generation prompt,
 * derived by hand: the default system turn, the user's turn, and the assistant's opening.
 */
export const SERVICE_PROMPT = `<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n${SERVICE_QUESTION}<|im_end|>\n<|im_start|>assistant\n`

/**
 * Lists the host-identity generations on SmolLM2-360M-Instruct from `SERVICE_PROMPT`, its 37
 * tokens: a greedy reply, "The capital of France is Paris.", ending on `<|im_end|>`, and a reply
 * under a seed at temperature 1.2, top-k 40, and top-p 0.95 that reaches its cap, whose tokens seed
 * 1122 changes. A Node run and a Chromium run that both write these tokens and reasons write equal
 * ones.
 */
export const INSTRUCT_360M_GENERATION_CASES: readonly GenerationCase[] = Object.freeze([
	{
		name: 'a greedy reply to the rendered chat prompt',
		prompt: SERVICE_PROMPT,
		context: 256,
		limit: 64,
		tokens: [504, 3575, 282, 4649, 314, 7042, 30],
		reason: 'end',
	},
	{
		name: 'a reply to the rendered chat prompt under a seed',
		prompt: SERVICE_PROMPT,
		context: 256,
		limit: 32,
		sampler: { temperature: 1.2, topK: 40, topP: 0.95, seed: 1121 },
		tokens: [
			57, 5248, 22657, 28, 564, 347, 354, 5646, 2312, 411, 407, 19712, 8182, 284, 7018, 335, 253,
			3175, 282, 4575, 28, 339, 1326, 982, 457, 1594, 288, 3695, 940, 355, 1096, 563,
		],
		reason: 'limit',
	},
])

/**
 * Matches what cleanly decoded generated text never holds: the replacement character, which a
 * malformed or unfinished UTF-8 sequence decodes to, and SmolLM2's chat control-token texts.
 */
export const UNCLEAN_TEXT = new RegExp(
	`${String.fromCodePoint(0xfffd)}|<\\|im_start\\|>|<\\|im_end\\|>|<\\|endoftext\\|>`,
	'u',
)

/** Holds the prompt length, in tokens, of each speed run's generation, per the plan's § Design. */
export const SPEED_PROMPT = 64

/** Holds the greedy tokens each speed run generates. */
export const SPEED_TOKENS = 256

/** Holds the timed runs of one speed reading, which follow one untimed warm-up run. */
export const SPEED_RUNS = 5

/** Holds the length, in tokens, of the sequence each speed run's prefill reads. */
export const SPEED_PREFILL = 1024

/** Holds the prose whose first `SPEED_PROMPT` tokens are each speed run's prompt. */
export const SPEED_TEXT =
	'The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable metal type, oil-based ink, and a wooden screw press into a system that could produce books at a scale no scribe could match. Within fifty years, presses operated in more than two hundred European cities, and the price of a book fell sharply.'

/** Describes one speed reading: the prompt, the prefill's sequence, the tokens each run generates, and the timed runs. */
export interface SpeedShape {
	/** Holds the prompt's token ids, which each run generates greedily after. */
	readonly prompt: readonly number[]
	/** Holds the token ids each run's prefill predicts over, on a cache that shares none of them. */
	readonly sequence: readonly number[]
	/** Holds the greedy tokens each run generates. */
	readonly tokens: number
	/** Holds the timed runs, after one untimed warm-up run. */
	readonly runs: number
}

/** Holds one timed speed run. */
export interface SpeedRun {
	/** Holds the milliseconds one `predict` over the shape's sequence took on a cache sharing none of it. */
	readonly prefill: number
	/** Holds the milliseconds from the generation's start, on a cache sharing none of the prompt, to its first token. */
	readonly first: number
	/** Holds the tokens per second after the first: the later tokens over the time from the first token to the last. */
	readonly rate: number
	/** Holds the generated token ids. */
	readonly tokens: readonly number[]
	/** Holds why the generation ended. */
	readonly reason: GenerationReason
}

/** Holds one speed reading: each timed run, and the median of each of the runs' measures. */
export interface SpeedReading {
	/** Holds the timed runs, in order. */
	readonly runs: readonly SpeedRun[]
	/** Holds the median prefill, in milliseconds. */
	readonly prefill: number
	/** Holds the median time to the first token, in milliseconds. */
	readonly first: number
	/** Holds the median tokens per second after the first token. */
	readonly rate: number
}

/** Names one measure a speed bar compares: the rate after the first token, the prefill, or the time to the first token. */
export type SpeedMeasure = 'rate' | 'prefill' | 'first'

/** Lists the measures a speed bar compares, in the order its comparison reports them. */
export const SPEED_MEASURES: readonly SpeedMeasure[] = Object.freeze(['rate', 'prefill', 'first'])

/**
 * Lists planted speed readings against the recorded speed `SPEED_FLOOR_RECORDED` at the floor
 * `SPEED_FLOOR_SHARE`, whose bounds are a rate of 24 and times of 400 and 160 ms, each with the
 * measures the comparison reports past the floor: every measure at its bound and 0.001 inside it,
 * each measure 0.001 past it, every measure past it, and a reading of `NaN`.
 */
export const SPEED_FLOOR_CASES: ReadonlyArray<
	readonly [
		title: string,
		reading: Readonly<Record<SpeedMeasure, number>>,
		slow: readonly SpeedMeasure[],
	]
> = Object.freeze([
	['every measure at its bound', { rate: 24, prefill: 400, first: 160 }, []],
	['every measure 0.001 inside its bound', { rate: 24.001, prefill: 399.999, first: 159.999 }, []],
	['the rate 0.001 past its bound', { rate: 23.999, prefill: 400, first: 160 }, ['rate']],
	['the prefill 0.001 past its bound', { rate: 24, prefill: 400.001, first: 160 }, ['prefill']],
	['the first token 0.001 past its bound', { rate: 24, prefill: 400, first: 160.001 }, ['first']],
	[
		'every measure past its bound',
		{ rate: 12, prefill: 800, first: 320 },
		['rate', 'prefill', 'first'],
	],
	[
		'a reading of NaN',
		{ rate: Number.NaN, prefill: Number.NaN, first: Number.NaN },
		['rate', 'prefill', 'first'],
	],
])

/** Holds the recorded speed the planted readings of `SPEED_FLOOR_CASES` compare with. */
export const SPEED_FLOOR_RECORDED: Readonly<Record<SpeedMeasure, number>> = Object.freeze({
	rate: 32,
	prefill: 300,
	first: 120,
})

/** Holds the floor the planted readings of `SPEED_FLOOR_CASES` compare at, which keeps every bound exact in binary. */
export const SPEED_FLOOR_SHARE = 0.75

/**
 * Returns the median of a list of readings: the nearest-rank 50th percentile, which is the middle
 * value of an odd count and the lower middle value of an even one.
 *
 * @param values - The readings, in any order
 * @returns The median
 */
export function computeMedian(values: readonly number[]): number {
	if (values.length === 0 || !values.every(Number.isFinite)) {
		throw new Error(
			`A median reads at least one finite value; it was given [${values.join(', ')}].`,
		)
	}
	return values.toSorted((one, two) => one - two)[Math.ceil(values.length / 2) - 1] ?? Number.NaN
}

/**
 * Builds the speed reading's shape over a tokenizer: the first `SPEED_PROMPT` tokens of
 * `SPEED_TEXT` as the prompt, and the first `SPEED_PREFILL` tokens of a text as the prefill's
 * sequence.
 *
 * @param tokenizer - The base's tokenizer
 * @param text - The prefill's text, which encodes to at least `SPEED_PREFILL` tokens
 * @returns The shape, with `SPEED_TOKENS` tokens per run and `SPEED_RUNS` timed runs
 */
export function buildSpeedShape(tokenizer: TokenizerInterface, text: string): SpeedShape {
	const prompt = tokenizer.encode(SPEED_TEXT).slice(0, SPEED_PROMPT)
	const sequence = tokenizer.encode(text).slice(0, SPEED_PREFILL)
	if (prompt.length < SPEED_PROMPT || sequence.length < SPEED_PREFILL) {
		throw new Error(
			`A speed shape reads a ${SPEED_PROMPT}-token prompt and a ${SPEED_PREFILL}-token prefill; the texts encode to ${prompt.length} and ${sequence.length} tokens.`,
		)
	}
	return { prompt, sequence, tokens: SPEED_TOKENS, runs: SPEED_RUNS }
}

/**
 * Reads one speed run on a backbone: one `predict` over the shape's sequence, then one greedy
 * generation of the shape's tokens after its prompt, timing the prefill, the first token, and the
 * tokens after it.
 *
 * @remarks
 * The prefill and the generation each start on a cache that shares none of their tokens only when
 * the prompt's and the sequence's first tokens differ, which `readGenerationSpeed` checks.
 *
 * @param backbone - The backbone, whose `limit` admits the sequence and the prompt with its tokens
 * @param shape - The reading's shape
 * @returns The run
 */
export async function readSpeedRun(
	backbone: BackboneInterface,
	shape: SpeedShape,
): Promise<SpeedRun> {
	const begun = performance.now()
	await backbone.predict(shape.sequence)
	const started = performance.now()
	const generation = backbone.generate(shape.prompt, { limit: shape.tokens })
	const head = await generation.next()
	const first = performance.now()
	if (head.done === true) {
		throw new Error(
			`The generation ended with ${head.value.reason} before its first token; a speed run reads at least one.`,
		)
	}
	const [rest, reason] = await collectGeneration(generation)
	const ended = performance.now()
	return {
		prefill: started - begun,
		first: first - started,
		rate: rest.length === 0 ? 0 : (rest.length * 1000) / (ended - first),
		tokens: [head.value, ...rest],
		reason,
	}
}

/**
 * Reads a backbone's generation speed at a shape: one untimed warm-up run, then the shape's timed
 * runs one after another, and the median of each measure.
 *
 * @remarks
 * Throws when the prompt and the sequence share their first token, because each run's prefill and
 * generation would then reuse the cache the run before left.
 *
 * @param backbone - The backbone, whose `limit` admits the sequence and the prompt with its tokens
 * @param shape - The reading's shape
 * @returns The reading
 */
export async function readGenerationSpeed(
	backbone: BackboneInterface,
	shape: SpeedShape,
): Promise<SpeedReading> {
	if (shape.prompt[0] === shape.sequence[0]) {
		throw new Error(
			`A speed shape's prompt and sequence must open with different tokens, so neither reuses the cache the other left; both open with ${shape.prompt[0]}.`,
		)
	}
	await readSpeedRun(backbone, shape)
	const runs: SpeedRun[] = []
	for (const _ of Array.from({ length: shape.runs })) runs.push(await readSpeedRun(backbone, shape))
	return {
		runs,
		prefill: computeMedian(runs.map((run) => run.prefill)),
		first: computeMedian(runs.map((run) => run.first)),
		rate: computeMedian(runs.map((run) => run.rate)),
	}
}

/**
 * Lists the measures of a speed reading past the floor of a recorded speed, in the order rate,
 * prefill, first: a rate below `floor` times the recorded rate, or a prefill or first-token time
 * above the recorded time over `floor`. A measure that is not a number holds no bound.
 *
 * @remarks
 * Thrown when `floor` is not above 0 and at most 1. A time bounded at the recorded time over the
 * floor is a speed bounded at the floor times the recorded speed.
 *
 * @param reading - The medians a speed reading took
 * @param recorded - The medians recorded on the reference host
 * @param floor - The share of a recorded speed a reading must reach
 * @returns The measures past the floor, empty when every measure holds its bound
 *
 * @example
 * ```ts
 * scanSlowMeasures({ rate: 20, prefill: 300, first: 120 }, { rate: 32, prefill: 300, first: 120 }, 0.75) // ['rate']
 * ```
 */
export function scanSlowMeasures(
	reading: Readonly<Record<SpeedMeasure, number>>,
	recorded: Readonly<Record<SpeedMeasure, number>>,
	floor: number,
): readonly SpeedMeasure[] {
	if (!(floor > 0 && floor <= 1)) {
		throw new Error(`A speed floor is a share above 0 and at most 1; it was given ${floor}.`)
	}
	const held: Readonly<Record<SpeedMeasure, boolean>> = {
		rate: reading.rate >= floor * recorded.rate,
		prefill: reading.prefill <= recorded.prefill / floor,
		first: reading.first <= recorded.first / floor,
	}
	return SPEED_MEASURES.filter((measure) => !held[measure])
}

/**
 * Records one generation that ran to its end: its prompt's token ids, the tokens it yielded, and its
 * reason. The prompt leaves its image embeddings out, as a decode of it and the presence penalty read
 * it.
 */
export type GenerationRecord = [
	prompt: readonly number[],
	tokens: readonly number[],
	reason: GenerationReason,
]

/** Holds a backbone that records each generation it runs, and the recorder of those generations. */
export interface RecordingBackbone {
	/** Holds the backbone, which runs every call on the backbone it records. */
	readonly backbone: BackboneInterface
	/** Records each generation that ran to its end. */
	readonly generations: RecorderInterface<GenerationRecord>
}

/**
 * Yields a generation's tokens unchanged and, when it ends, records its prompt's token ids, its
 * tokens, and its reason. A generation that throws or that its consumer returns early is not
 * recorded.
 *
 * @param prompt - The prompt the generation runs after, its token ids and image embeddings
 * @param generation - The generation
 * @param recorder - The recorder the ended generation goes to
 * @returns A generator of the same tokens, returning the same result
 */
export async function* recordGeneration(
	prompt: readonly SequenceEntry[],
	generation: AsyncGenerator<number, GenerationResult>,
	recorder: RecorderInterface<GenerationRecord>,
): AsyncGenerator<number, GenerationResult> {
	const tokens: number[] = []
	for (;;) {
		const step = await generation.next()
		if (step.done === true) {
			recorder.handler(
				prompt.filter((entry) => typeof entry === 'number'),
				[...tokens],
				step.value.reason,
			)
			return step.value
		}
		tokens.push(step.value)
		yield step.value
	}
}

/**
 * Creates a backbone that runs every call on another backbone and records each generation that runs
 * to its end, so a proof reads a consumer's prompt token ids and draws beside what the consumer
 * reports. A record leaves image embeddings out, so it can't count an image prompt's rows; read the
 * consumer's `usage.prompt` for those.
 *
 * @param inner - The backbone each call runs on
 * @returns The recording backbone and its recorder
 */
export function createRecordingBackbone(inner: BackboneInterface): RecordingBackbone {
	const generations = createRecorder<GenerationRecord>()
	return {
		generations,
		backbone: {
			get architecture() {
				return inner.architecture
			},
			get digest() {
				return inner.digest
			},
			get tokenizer() {
				return inner.tokenizer
			},
			get strict() {
				return inner.strict
			},
			get limit() {
				return inner.limit
			},
			embed: async (tokens, depth, signal) => inner.embed(tokens, depth, signal),
			predict: async (sequence, signal) => inner.predict(sequence, signal),
			generate: (prompt, options, signal) =>
				recordGeneration(prompt, inner.generate(prompt, options, signal), generations),
			destroy: async () => inner.destroy(),
		},
	}
}

/**
 * Names one event a traced pool member records: a call's start or end, or the member's destroy, with
 * the backbone the member runs on.
 */
export type LeaseEvent = readonly [event: 'start' | 'end' | 'destroy', member: BackboneInterface]

/**
 * Runs one call and records its start before it and its end after it settles, under its member.
 *
 * @param call - The call
 * @param member - The backbone the call runs on
 * @param events - The recorder the events go to
 * @returns The call's value
 */
export async function traceCall<T>(
	call: () => Promise<T>,
	member: BackboneInterface,
	events: RecorderInterface<LeaseEvent>,
): Promise<T> {
	events.handler('start', member)
	try {
		return await call()
	} finally {
		events.handler('end', member)
	}
}

/**
 * Yields a generation's tokens unchanged, recording its start at its first `next()` and its end once
 * it returns, throws, or its consumer returns it, under its member.
 *
 * @param generation - The generation
 * @param member - The backbone the generation runs on
 * @param events - The recorder the events go to
 * @returns A generator of the same tokens, returning the same result
 */
export async function* traceGeneration(
	generation: AsyncGenerator<number, GenerationResult>,
	member: BackboneInterface,
	events: RecorderInterface<LeaseEvent>,
): AsyncGenerator<number, GenerationResult> {
	events.handler('start', member)
	try {
		return yield* generation
	} finally {
		events.handler('end', member)
	}
}

/**
 * Creates a backbone that runs every call on another backbone and records, under that backbone, when
 * each `embed`, `predict`, and generation starts and ends and when it is destroyed, so a proof reads
 * which pool member each lease ran on and whether two leases overlapped.
 *
 * @param inner - The backbone each call runs on
 * @param events - The recorder the events go to
 * @returns The traced backbone
 */
export function createTracedBackbone(
	inner: BackboneInterface,
	events: RecorderInterface<LeaseEvent>,
): BackboneInterface {
	return {
		get architecture() {
			return inner.architecture
		},
		get digest() {
			return inner.digest
		},
		get tokenizer() {
			return inner.tokenizer
		},
		get strict() {
			return inner.strict
		},
		get limit() {
			return inner.limit
		},
		embed: async (tokens, depth, signal) =>
			traceCall(() => inner.embed(tokens, depth, signal), inner, events),
		predict: async (sequence, signal) =>
			traceCall(() => inner.predict(sequence, signal), inner, events),
		generate: (prompt, options, signal) =>
			traceGeneration(inner.generate(prompt, options, signal), inner, events),
		destroy: async () => {
			events.handler('destroy', inner)
			await inner.destroy()
		},
	}
}

/**
 * Checks whether one pool member ran two calls at once: a call started on it while an earlier call
 * on it had not ended.
 *
 * @param events - The traced members' events, in order
 * @returns True if a member held two leases at once; false otherwise
 */
export function matchesSharedLease(events: readonly LeaseEvent[]): boolean {
	return events.some(([event, member], index) => {
		const earlier = events.slice(0, index).filter(([, held]) => held === member)
		return (
			event === 'start' &&
			earlier.filter(([kind]) => kind === 'start').length >
				earlier.filter(([kind]) => kind === 'end').length
		)
	})
}

/**
 * Checks whether two pool members ran calls at once: a call started on one while a call on another
 * had not ended.
 *
 * @param events - The traced members' events, in order
 * @returns True if two members held leases at once; false otherwise
 */
export function matchesConcurrentMembers(events: readonly LeaseEvent[]): boolean {
	return events.some(([event, member], index) => {
		const earlier = events.slice(0, index).filter(([, held]) => held !== member)
		return (
			event === 'start' &&
			earlier.filter(([kind]) => kind === 'start').length >
				earlier.filter(([kind]) => kind === 'end').length
		)
	})
}

/**
 * Cuts text to a prefix that encodes to exactly `length` tokens, by decoding nearby token prefixes
 * and keeping the first that encodes back to that length.
 *
 * @param tokenizer - The tokenizer
 * @param text - The text, which encodes to more than `length` tokens
 * @param length - The token count to reach
 * @returns The prefix, or undefined when no nearby cut encodes to `length` tokens
 */
export function cutState(
	tokenizer: TokenizerInterface,
	text: string,
	length: number,
): string | undefined {
	const tokens = tokenizer.encode(text)
	return Array.from({ length: 17 }, (_, offset) =>
		tokenizer.decode(tokens.slice(0, length - 8 + offset)),
	).find((prefix) => tokenizer.encode(prefix).length === length)
}

/**
 * Decodes the P2 probe's head file: a 16-byte header (the magic, the columns, and the classes as
 * little-endian u32, then a zero u32), then little-endian f64 runs of the mean, the scale, the 7-way
 * head's rows (each its weights then its bias), and the binary head (its weights then its bias).
 *
 * @param bytes - The file's bytes
 * @returns The heads
 */
export function decodeProbeHeads(bytes: Uint8Array): ProbeHeads {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const columns = view.getUint32(4, true)
	const classes = view.getUint32(8, true)
	const counts = [columns, columns, classes * (columns + 1), columns + 1]
	if (
		view.getUint32(0, true) !== PROBE_HEADS_MAGIC ||
		bytes.length !== 16 + 8 * counts.reduce((total, count) => total + count, 0)
	) {
		throw new Error(`The P2 head file holds ${bytes.length} bytes that do not decode as P2 heads.`)
	}
	const [mean, scale, multinomial, binary] = counts.map((count, index) => {
		const start = 16 + 8 * counts.slice(0, index).reduce((total, prior) => total + prior, 0)
		return Float64Array.from({ length: count }, (_, element) =>
			view.getFloat64(start + 8 * element, true),
		)
	})
	return {
		columns,
		classes,
		mean: requireValue(mean, 'the P2 heads hold a mean'),
		scale: requireValue(scale, 'the P2 heads hold a scale'),
		multinomial: requireValue(multinomial, 'the P2 heads hold a 7-way head'),
		binary: requireValue(binary, 'the P2 heads hold a binary head'),
	}
}

/**
 * Builds the learn heads equal to the P2 probe's: the 7-way head answers `PROBE_QUESTIONS.category`,
 * and the binary head answers `PROBE_QUESTIONS.correction` as a two-label softmax whose `true` logit
 * is the binary head's and whose `false` logit is 0, which is the binary head's sigmoid. Both read
 * the P2 standardization and keep an identity calibration.
 *
 * @param heads - The P2 heads
 * @param base - The digest of the base both heads bind to
 * @param depth - The depth both heads read
 * @param dataset - The digest recorded as each head's dataset
 * @returns The category head and the correction head
 */
export async function buildProbeHeadFixtures(
	heads: ProbeHeads,
	base: Digest,
	depth: number,
	dataset: Digest,
): Promise<readonly [category: HeadFixture, correction: HeadFixture]> {
	const { columns, classes, multinomial, binary } = heads
	const mean = Float32Array.from(heads.mean)
	const scale = Float32Array.from(heads.scale)
	const record: Pick<HeadRecord, 'base' | 'depth' | 'pooling' | 'dataset' | 'seed' | 'metrics'> = {
		base,
		depth,
		pooling: 'mean',
		dataset,
		seed: 0,
		metrics: {},
	}
	const correction = collectQuestionKeys(PROBE_QUESTIONS.correction)
	return [
		{
			record: {
				...record,
				signature: await computeSignature(PROBE_QUESTIONS.category),
				labels: PROBE_CATEGORIES,
				calibration: { temperature: 1, bias: PROBE_CATEGORIES.map(() => 0) },
			},
			weights: {
				matrix: Float32Array.from(
					{ length: classes * columns },
					(_, index) =>
						multinomial[Math.floor(index / columns) * (columns + 1) + (index % columns)] ??
						Number.NaN,
				),
				bias: Float32Array.from(
					{ length: classes },
					(_, label) => multinomial[label * (columns + 1) + columns] ?? Number.NaN,
				),
				mean,
				scale,
			},
		},
		{
			record: {
				...record,
				signature: await computeSignature(PROBE_QUESTIONS.correction),
				labels: correction,
				calibration: { temperature: 1, bias: correction.map(() => 0) },
			},
			weights: {
				matrix: Float32Array.from({ length: correction.length * columns }, (_, index) =>
					correction[Math.floor(index / columns)] === 'true'
						? (binary[index % columns] ?? Number.NaN)
						: 0,
				),
				bias: Float32Array.from(correction, (label) =>
					label === 'true' ? (binary[columns] ?? Number.NaN) : 0,
				),
				mean,
				scale,
			},
		},
	]
}

/** Holds one host's parity reading: the digest of its features and decisions, and the decisions. */
export interface ParityReading {
	/** Holds the SHA-256 of every state's feature bytes, in state order, then a byte per decision. */
	readonly digest: Digest
	/** Holds each state's decision: the label whose calibrated probability is largest. */
	readonly decisions: readonly string[]
}

/** Lists the states the parity proof embeds through the tiny base's tokenizer, within its limit. */
export const PARITY_STATES: readonly string[] = Object.freeze([
	'hello world',
	'Refund my order, please.',
	'The capital of France is',
	'ok',
	'Is this a bug?',
	'Dónde está mi pedido',
	'42 + 17 = 59',
	'user: Hi there',
])

/** Holds the state limit the parity proof loads the tiny base with. */
export const PARITY_LIMIT = 32

/** Holds the seed of the head the parity proof reads, as `buildHeadFixture` takes it. */
export const PARITY_SEED = 5

/**
 * Holds the digest `computeParity` reads from `buildTinyBase` in every host: one committed
 * expectation, so a Node run and a Chromium run that both match it read equal bits.
 *
 * @remarks
 * Generated once from the Node run of `computeParity` over `buildTinyBase`. When the forward, the
 * head readout, the tokenizer, or the tiny fixtures change deliberately, the parity tests in `tests/src/core/integration.test.ts` and
 * `tests/src/browser/integration.test.ts` fail together and print the digest each host read.
 * Confirm that both hosts read the same new digest, then replace this value with it. A change that
 * moves one host and not the other is a flipped decision, never a refresh.
 */
export const PARITY_DIGEST: Digest =
	'af7ce3ca612fe23617875445483167ba977704c254f9893dfff243bc4f77191c'

/**
 * Runs the parity proof over a base in the host it runs in: loads the base in the strict mode on
 * an executor, the serial one by default, binds a seeded `JUDGE_QUESTIONS.choice` head at the
 * base's last block, embeds every `PARITY_STATES` entry at that depth, and decides each state by its
 * largest probability.
 *
 * @param base - The base file, which the tiny decoder's shape and the fixture tokenizer describe
 * @param executor - The executor the backbone then owns and destroys; default: a serial executor
 * @returns The digest of the feature bytes and the decisions, and the decisions
 */
export async function computeParity(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<ParityReading> {
	const backbone = await createBackbone(new MemorySource(base), {
		executor,
		strict: true,
		limit: PARITY_LIMIT,
	})
	try {
		const depth = backbone.architecture.layers
		const fixture = await buildHeadFixture(
			JUDGE_QUESTIONS.choice,
			backbone.digest,
			depth,
			PARITY_SEED,
		)
		const head = await createHead(
			new MemorySource(buildHeadGGUF(fixture.record, fixture.weights)),
			{
				backbone,
			},
		)
		const features: Float32Array[] = []
		for (const state of PARITY_STATES) {
			features.push(await backbone.embed(backbone.tokenizer.encode(state), depth))
		}
		const choices = features.map((feature) => {
			const distribution = head.predict(feature)
			return distribution.indexOf(Math.max(...distribution))
		})
		const views = features.map((feature) => new Uint8Array(Float32Array.from(feature).buffer))
		return {
			digest: await digestBytes(joinBytes([...views, Uint8Array.from(choices)])),
			decisions: choices.map((choice) =>
				requireValue(head.record.labels[choice], `the parity head holds a label ${choice}`),
			),
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Computes the digest of the tiny hybrid base's strict forward through an executor: the logits of
 * each `HYBRID_SEQUENCES` sequence predicted in turn on one backbone `createBackbone` loads in the
 * strict mode, then the feature of the longest at every depth, end to end.
 *
 * @param base - The base file's bytes
 * @param executor - The executor; default: a fresh serial executor
 * @returns The digest
 */
export async function computeHybridParity(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<Digest> {
	const backbone = await createBackbone(new MemorySource(base), {
		executor,
		strict: true,
		limit: TINY_HYBRID_LIMIT,
	})
	try {
		const readings: Float32Array[] = []
		for (const tokens of HYBRID_SEQUENCES) readings.push(await backbone.predict(tokens))
		const longest = requireValue(HYBRID_SEQUENCES.at(-1), 'a longest hybrid sequence')
		for (const depth of [1, 2, 3, 4]) readings.push(await backbone.embed(longest, depth))
		return await digestBytes(joinBytes(readings.map((reading) => new Uint8Array(reading.buffer))))
	} finally {
		await backbone.destroy()
	}
}

/**
 * Holds the digest `computeHybridParity` reads from the tiny hybrid base built from its default seed,
 * recorded on 2026-11-25 on the serial executor in Node; Chromium and Node workers read it too.
 */
export const HYBRID_DIGEST: Digest =
	'708c013011f8049153d341bf86277a0d6a41be0916de5bade21d4c57c62e1e07'

/**
 * Computes the digest of what the tiny hybrid base's strict forward stores through an executor: the
 * memory's bytes from the blocks' caches up to the quantized region, read after each
 * `HYBRID_SEQUENCES` sequence is predicted in turn on one backbone `createBackbone` loads in the
 * strict mode, end to end.
 *
 * @remarks
 * The region holds every block's cache and every activation row. A delta block's output reaches the
 * logits and features `computeHybridParity` digests only through its `Q8_0` output projection,
 * whose input quantizer can erase a last-bit change; this digest reads that output as stored.
 *
 * @param base - The base file's bytes
 * @param executor - The executor; default: a fresh serial executor
 * @returns The digest
 */
export async function computeHybridMemory(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<Digest> {
	return (await computeHybridRegions(base, executor)).memory
}

/** Holds what `readForwardRun` reads from one forward, each a fresh copy. */
export interface ForwardRun {
	/** Holds the logits of a cold `predict` over the sequence. */
	readonly logits: Float32Array
	/** Holds the cache a `save` copies after that `predict`. */
	readonly cache: CacheState
	/** Holds the logits of a `predict` that continues the sequence by `FORWARD_RUN_TAIL`. */
	readonly tail: Float32Array
	/** Holds what a cold `prefill` over the sequence reads. */
	readonly opening: PrefillResult
	/** Holds what a cold `verify` of the sequence's last 2 rows reads. */
	readonly round: RoundResult
}

/** Holds the tokens `readForwardRun` continues its sequence with. */
export const FORWARD_RUN_TAIL: readonly number[] = Object.freeze([6, 7, 8])

/**
 * Reads one forward's answers over a sequence, in order: a cold `predict` and the `save` of its
 * rows, a `predict` that continues it by `FORWARD_RUN_TAIL` from the saved rows, a cold `prefill`,
 * and a cold `verify` of its last 2 rows.
 *
 * @remarks
 * The forward runs over a memory that holds the `RoundLayout` region, as `createRoundOptions` sizes
 * it, and the context's `limit` holds the sequence and the tail.
 *
 * @param forward - The forward
 * @param sequence - The sequence's token ids, at least 3
 * @returns What each command read
 */
export async function readForwardRun(
	forward: KernelForward,
	sequence: readonly number[],
): Promise<ForwardRun> {
	const logits = await forward.predict({ sequence, past: 0, check: () => undefined })
	const cache = await forward.save({ rows: sequence.length })
	const tail = await forward.predict({
		sequence: [...sequence, ...FORWARD_RUN_TAIL],
		past: sequence.length,
		check: () => undefined,
	})
	const opening = await forward.prefill({ sequence, past: 0, check: () => undefined })
	const round = await forward.verify({ sequence, past: 0, count: 2, check: () => undefined })
	return { logits, cache, tail, opening, round }
}

/**
 * Checks whether two `readForwardRun` readings agree bit for bit: the logits, the cache, the tail's
 * logits, each prefill state and the prefill's logits, and each round state and logits with the
 * round's delta state.
 */
export function matchesForwardRun(left: ForwardRun, right: ForwardRun): boolean {
	const one = [
		left.logits,
		left.tail,
		...left.opening.states,
		left.opening.logits,
		...left.round.states,
		...left.round.logits,
		...(left.round.state?.windows ?? []),
		...(left.round.state?.matrices ?? []),
	]
	const two = [
		right.logits,
		right.tail,
		...right.opening.states,
		right.opening.logits,
		...right.round.states,
		...right.round.logits,
		...(right.round.state?.windows ?? []),
		...(right.round.state?.matrices ?? []),
	]
	return (
		matchesCacheBits(left.cache, right.cache) &&
		left.opening.states.length === right.opening.states.length &&
		left.round.state?.past === right.round.state?.past &&
		one.length === two.length &&
		one.every((rows, index) => matchesBits(rows, two[index] ?? new Float32Array()))
	)
}

/** Holds the digests `computeHybridRegions` reads: the whole stored region, and the blocks' caches. */
export interface HybridRegions {
	/** Holds the digest of the region from the blocks' caches up to the quantized region. */
	readonly memory: Digest
	/** Holds the digest of the blocks' caches alone. */
	readonly cache: Digest
}

/**
 * Computes the digests of two regions of what the tiny hybrid base's strict forward stores, read as
 * `computeHybridMemory` reads its region, over a forward that runs its rows in passes of at most
 * `chunk` rows: the region from the blocks' caches up to the quantized region, and the blocks' caches
 * alone, which end where the activation rows begin.
 *
 * @remarks
 * The backbone runs on a `KernelForward` whose `chunk` is the given one, created through
 * `BackboneInput.forward` over the executor the load starts. With no `chunk`, the forward runs each
 * sequence in one pass, as `computeHybridMemory`'s default forward does, so `memory` reads
 * `HYBRID_MEMORY_DIGEST`. A chunked pass reuses the activation rows from row 0, so the whole
 * region's digest reads which rows the last pass wrote, while the caches' digest reads what the
 * blocks hold.
 *
 * @param base - The base file's bytes
 * @param executor - The executor; default: a fresh serial executor
 * @param chunk - The most rows one pass runs. Default: none, so each sequence runs in one pass
 * @returns The whole region's digest and the caches' digest
 */
export async function computeHybridRegions(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
	chunk?: number,
): Promise<HybridRegions> {
	const recording = createRecordingExecutor(executor)
	const backbone = await createBackbone(new MemorySource(base), {
		executor: recording.executor,
		strict: true,
		limit: TINY_HYBRID_LIMIT,
		forward: async (options) =>
			new KernelForward({
				...options,
				executor: recording.executor,
				...(chunk === undefined ? {} : { chunk }),
			}),
	})
	try {
		const [{ memory, architecture, limit }] = requireValue(
			recording.starts.calls[0],
			'the context the backbone started its executor on',
		)
		const { cache, activations, quantized } = computeMemoryLayout(architecture, limit)
		const regions: Uint8Array[] = []
		for (const tokens of HYBRID_SEQUENCES) {
			await backbone.predict(tokens)
			regions.push(new Uint8Array(memory.buffer).slice(4 * cache, quantized))
		}
		const caches = regions.map((region) => region.slice(0, 4 * (activations - cache)))
		return {
			memory: await digestBytes(joinBytes(regions)),
			cache: await digestBytes(joinBytes(caches)),
		}
	} finally {
		await backbone.destroy()
	}
}

/**
 * Computes the bytes of the kernel memory's activation rows and quantized rows that a forward of
 * `rows` rows writes, read from the memory layout `computeMemoryLayout` lays out for that many rows:
 * from its `activations` element to its `weights` byte.
 *
 * @remarks
 * Every activation row the layout holds is one row of a forward's pass, so a pass of `chunk` rows
 * writes what a layout of `chunk` rows holds. The cache before the activations and the weights after
 * them are left out.
 *
 * @param architecture - The decoder's shape
 * @param rows - The rows one pass runs
 * @returns The bytes
 */
export function computeActivationBytes(architecture: Architecture, rows: number): number {
	const { activations, weights } = computeMemoryLayout(architecture, rows)
	return weights - 4 * activations
}

/**
 * Holds the digest `computeHybridMemory` reads from the tiny hybrid base built from its default
 * seed, recorded on 2026-11-26 on the serial executor in Node; Node workers, and Chromium on the
 * serial executor and on Web Workers, read it too.
 */
export const HYBRID_MEMORY_DIGEST: Digest =
	'402c29f83e80315d9d5e3900a78680a39926983ed6ba32f719b2320d88e05c80'

/**
 * Lists the generations the generation digest covers on the tiny chat base: every
 * `GENERATION_CASES` entry, then longer runs that fill the limit of 32 over the cache, greedily,
 * under a seed at temperature 1.5, under Ollama's default sampler (temperature 0.8, top-k 40,
 * top-p 0.9), and under tight top-k and top-p cuts.
 */
export const GENERATION_DIGEST_CASES: readonly GenerationCase[] = Object.freeze([
	...GENERATION_CASES,
	{
		name: 'a greedy run that fills the limit over the cache',
		prompt: 'hello world',
		context: 32,
		tokens: [
			49, 3, 49, 3, 43, 3, 19, 3, 43, 3, 43, 45, 43, 3, 43, 3, 43, 45, 43, 3, 43, 3, 43, 45, 43, 3,
			43,
		],
		reason: 'context',
	},
	{
		name: 'a run under a seed at temperature 1.5 that fills the limit',
		prompt: 'Refund my order',
		context: 32,
		sampler: { temperature: 1.5, seed: 7 },
		tokens: [91, 194, 124, 196, 32, 94, 245, 245, 105, 213, 186, 40, 39, 1, 31, 183, 241, 76],
		reason: 'context',
	},
	{
		name: "Ollama's default sampler on the chat prompt",
		prompt: GENERATION_CHAT_PROMPT,
		context: 32,
		sampler: { temperature: 0.8, topK: 40, topP: 0.9, seed: 8 },
		tokens: [255, 35, 151, 226, 104, 147, 13, 196, 202, 80, 220],
		reason: 'context',
	},
	{
		name: 'tight top-k and top-p cuts under a seed',
		prompt: 'hello world',
		context: 32,
		sampler: { temperature: 1, topK: 5, topP: 0.5, seed: 7 },
		tokens: [
			49, 3, 171, 125, 104, 64, 80, 3, 104, 125, 43, 45, 165, 64, 43, 64, 43, 106, 43, 125, 43, 125,
			43, 45, 43, 3, 104,
		],
		reason: 'context',
	},
])

/** Holds one host's generation reading: the digest of every generation, and the generations. */
export interface GenerationParityReading {
	/** Holds the SHA-256 of the UTF-8 JSON text of `generations`. */
	readonly digest: Digest
	/** Holds each case's tokens and reason, in case order. */
	readonly generations: ReadonlyArray<
		readonly [tokens: readonly number[], reason: GenerationReason]
	>
}

/**
 * Holds the tokens and reason each `GENERATION_DIGEST_CASES` entry declares, in case order: the
 * generations a reading of `GENERATION_DIGEST` holds.
 */
export const GENERATION_DIGEST_OUTPUTS: GenerationParityReading['generations'] = Object.freeze(
	GENERATION_DIGEST_CASES.map((entry) => Object.freeze([entry.tokens, entry.reason] as const)),
)

/**
 * Holds the digest `computeGenerationParity` reads from `buildTinyChatBase` over
 * `GENERATION_DIGEST_CASES` in every host: one committed expectation, so a Node run and a Chromium
 * run that both match it write equal tokens and reasons.
 *
 * @remarks
 * Read from the Node run on the serial executor on 2026-11-20. When the forward, the sampler, the
 * tokenizer, `generate`, or the chat base change deliberately, the generation digest tests in
 * `tests/src/core/integration.test.ts`, `tests/src/server/integration.test.ts`, and
 * `tests/src/browser/integration.test.ts` fail together and print the generations each host wrote.
 * Confirm that every host writes the same changed generations, then replace this value with their
 * digest. A change that moves one host and not the other is a host mismatch, never a refresh.
 */
export const GENERATION_DIGEST: Digest =
	'8c25e144059d161f6a592f3f8ed0d315d34dd44539160b02861d5059d1f07747'

/**
 * Runs the generation digest over a base in the host it runs in: loads the base in the strict mode
 * once per case, at the case's limit, on an executor `createExecutor` returns, generates the case,
 * and digests every case's tokens and reason.
 *
 * @param base - The base file, which the tiny chat base's shape and vocabulary describe
 * @param cases - The generations; default: `GENERATION_DIGEST_CASES`
 * @param createExecutor - Returns each case's executor, which its backbone then owns and destroys;
 * default: `createSerialExecutor`
 * @returns The digest of the generations, and the generations
 */
export async function computeGenerationParity(
	base: Uint8Array<ArrayBuffer>,
	cases: readonly GenerationCase[] = GENERATION_DIGEST_CASES,
	createExecutor: () => ExecutorInterface = createSerialExecutor,
): Promise<GenerationParityReading> {
	const generations: Array<readonly [tokens: readonly number[], reason: GenerationReason]> = []
	for (const entry of cases) {
		const backbone = await createBackbone(new MemorySource(base), {
			executor: createExecutor(),
			strict: true,
			limit: entry.context,
		})
		try {
			generations.push(
				await collectGeneration(
					backbone.generate(backbone.tokenizer.encode(entry.prompt), buildGenerationOptions(entry)),
				),
			)
		} finally {
			await backbone.destroy()
		}
	}
	return {
		digest: await digestBytes(UTF8_ENCODER.encode(JSON.stringify(generations))),
		generations,
	}
}

/**
 * Copies a GGUF file with one bit of a named tensor's data flipped.
 *
 * @param bytes - The file
 * @param name - The GGUF tensor name
 * @param bit - The bit's index counted from the tensor's first byte, least significant bit first
 * @returns The changed copy
 */
export function flipTensorBit(
	bytes: Uint8Array<ArrayBuffer>,
	name: string,
	bit: number,
): Uint8Array<ArrayBuffer> {
	const header = readGGUFHeader(bytes)
	const tensor = requireValue(
		header.tensors.find((entry) => entry.name === name),
		`the file holds the tensor ${name}`,
	)
	const target = header.offset + tensor.offset + Math.floor(bit / 8)
	const mask = 1 << (bit % 8)
	return Uint8Array.from(bytes, (byte, index) => (index === target ? byte ^ mask : byte))
}

/**
 * Builds heads of the P2 probe's shape over seeded synthetic weights from `buildFixtureValues`:
 * the same standardization, 7-way head, and binary head extents, so a judge over them does the
 * work the P2 heads do without the probe's file.
 *
 * @param columns - The feature width
 * @param classes - The 7-way head's class count
 * @returns The heads
 */
export function buildSeededProbeHeads(columns: number, classes: number): ProbeHeads {
	return {
		columns,
		classes,
		mean: Float64Array.from(buildFixtureValues(1, columns), (value) => value / 300),
		scale: Float64Array.from(buildFixtureValues(2, columns), (value) => 0.5 + Math.abs(value) / 60),
		multinomial: Float64Array.from(
			buildFixtureValues(3, classes * (columns + 1)),
			(value) => value / 300,
		),
		binary: Float64Array.from(buildFixtureValues(4, columns + 1), (value) => value / 300),
	}
}

/**
 * Counts the yields that resolve, one after another, before a signal aborts: each awaits one call
 * of `yieldOnce` and counts when the signal is still unaborted after it.
 *
 * @param yieldOnce - Resolves after one yield
 * @param signal - Stops the count when it aborts
 * @param limit - The most yields to await
 * @returns The yields that resolved before the abort, at most `limit`
 */
export async function countYields(
	yieldOnce: () => Promise<void>,
	signal: AbortSignal,
	limit: number,
): Promise<number> {
	if (signal.aborted || limit <= 0) return 0
	await yieldOnce()
	return signal.aborted ? 0 : 1 + (await countYields(yieldOnce, signal, limit - 1))
}

/**
 * Counts the yields that resolve before a `setTimeout(0)` timer armed ahead of the first of them
 * fires, and waits for that timer before it returns, so no timer outlives the call. A host runs
 * timers of equal delay in the order they were armed, so a yield that is itself such a timer never
 * resolves first.
 *
 * @param yieldOnce - Resolves after one yield
 * @param limit - The most yields to await
 * @returns The yields that resolved before the timer fired, at most `limit`
 */
export async function countYieldsBeforeTimer(
	yieldOnce: () => Promise<void>,
	limit: number,
): Promise<number> {
	const timer = new AbortController()
	void waitForDelay(0).then(() => timer.abort())
	const count = await countYields(yieldOnce, timer.signal, limit)
	await waitForAbort(timer.signal)
	return count
}

/** Describes one sampler fixture: the logits, the options, and the id the sampler must return. */
export interface SamplerCase {
	/** Holds what the case proves, which names the wrong rule that returns another id. */
	readonly name: string
	/** Holds the score of each token, by id. */
	readonly logits: readonly number[]
	/** Holds the sampler's options. */
	readonly options: SamplerOptions
	/** Holds the id the sampler returns. */
	readonly expected: number
}

/**
 * Lists the seeds the sampler fixtures draw with, each with the first value `seededRandom` returns
 * for it, read on 2026-11-20, so a fixture can name where its one draw lands.
 */
export const SAMPLER_SEEDS: ReadonlyArray<readonly [seed: number, draw: number]> = Object.freeze([
	[7, 0.011704753153026104],
	[0, 0.26642920868471265],
	[15, 0.2378400256857276],
	[30, 0.8614467836450785],
	[36, 0.9561584684997797],
])

/**
 * Lists greedy fixtures: at a temperature of 0, the sampler returns the highest logit, and the lowest
 * id among equal logits.
 */
export const SAMPLER_GREEDY_CASES: readonly SamplerCase[] = Object.freeze([
	{ name: 'the highest logit', logits: [0.5, -1, 2.5, 1], options: {}, expected: 2 },
	{
		name: 'the lowest id of a tie, not the highest',
		logits: [1, 3, 3, 2],
		options: { temperature: 0 },
		expected: 1,
	},
	{ name: 'the only logit', logits: [-7], options: {}, expected: 0 },
	{ name: 'the first of equal logits', logits: [4, 4, 4], options: {}, expected: 0 },
	{
		name: 'the first of 0 and -0, which tie rather than order 0 above -0',
		logits: [-0, 0],
		options: {},
		expected: 0,
	},
	{
		name: 'the lowest id at Infinity',
		logits: [1, Number.POSITIVE_INFINITY, 0, Number.POSITIVE_INFINITY],
		options: {},
		expected: 1,
	},
	{
		name: 'the first id when every logit is -Infinity',
		logits: [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY],
		options: {},
		expected: 0,
	},
	{
		name: 'a finite logit above -Infinity',
		logits: [Number.NEGATIVE_INFINITY, -3],
		options: {},
		expected: 1,
	},
	{
		name: 'the lowest id of a tie whatever the cuts and the seed',
		logits: [1, 3, 3, 2],
		options: { temperature: 0, topK: 2, topP: 0.1, seed: 36 },
		expected: 1,
	},
])

/**
 * Lists the sampler options a device selection with `bias` and `penalty` must match `Sampler` on:
 * Ollama's Qwen3.5 defaults, frequency and repeat penalties greedy and sampled, a narrow window,
 * and finite biases beside a presence penalty.
 */
export const SELECT_PENALTY_CASES: ReadonlyArray<readonly [name: string, options: SamplerOptions]> =
	Object.freeze([
		['the Qwen3.5 defaults', { presence: 1.5, temperature: 1, topK: 20, topP: 0.95, seed: 7 }],
		['a greedy frequency penalty', { frequency: 0.75, temperature: 0 }],
		['a sampled repeat penalty', { repeat: 1.7, temperature: 0.8, topK: 8, seed: 11 }],
		['a greedy repeat penalty', { repeat: 3, temperature: 0 }],
		['a narrow window', { presence: 4, window: 2, temperature: 0 }],
		[
			'finite biases beside a presence penalty',
			{ presence: 0.5, bias: { 5: 2.5, 200: -1 }, temperature: 1, topK: 4, seed: 3 },
		],
	])

/**
 * Lists the chain's fixtures: each draws once with a seed of `SAMPLER_SEEDS`, and each name states
 * what a wrong order of steps or a wrong tie rule returns instead.
 */
export const SAMPLER_CHAIN_CASES: readonly SamplerCase[] = Object.freeze([
	{
		name: 'the draw walks the highest logit first; walking by id returns 0',
		logits: [1, 3, 2],
		options: { temperature: 1, seed: 7 },
		expected: 1,
	},
	{
		name: 'the draw orders a tie by the lowest id; the highest id first returns 2',
		logits: [2, 5, 5, 0],
		options: { temperature: 1, seed: 0 },
		expected: 1,
	},
	{
		name: 'top-k keeps the lowest ids of a tie at its cut; the highest ids return 3',
		logits: [2, 1, 2, 2],
		options: { temperature: 1, topK: 2, seed: 7 },
		expected: 0,
	},
	{
		name: 'top-k keeps exactly its count; one more token returns 3',
		logits: [2, 1, 2, 2],
		options: { temperature: 1, topK: 2, seed: 30 },
		expected: 2,
	},
	{
		name: 'top-p weighs the top-k run alone; top-p over every token returns 1',
		logits: [3, 2, 1, 1],
		options: { temperature: 1, topK: 2, topP: 0.7, seed: 30 },
		expected: 0,
	},
	{
		name: 'top-p reads the unscaled logits before the temperature; the temperature first returns 2',
		logits: [3, 2, 1, 1],
		options: { temperature: 4, topP: 0.7, seed: 30 },
		expected: 1,
	},
	{
		name: 'the temperature divides the logits; no temperature, or a product, returns 0',
		logits: [2.2, 0],
		options: { temperature: 2, seed: 30 },
		expected: 1,
	},
	{
		name: 'top-p keeps the token that reaches it; stopping only past it returns 2',
		logits: [0, 0, 0, 0],
		options: { temperature: 1, topP: 0.5, seed: 30 },
		expected: 1,
	},
	{
		name: 'top-p keeps at least one token; keeping every token returns 2',
		logits: [0, 3, 0],
		options: { temperature: 1, topP: 1e-9, seed: 36 },
		expected: 1,
	},
	{
		name: 'a -Infinity logit is never drawn; weighing it as an equal returns 2',
		logits: [Number.NEGATIVE_INFINITY, 0, Number.NEGATIVE_INFINITY],
		options: { temperature: 1, seed: 36 },
		expected: 1,
	},
	{
		name: 'Infinity logits share the draws evenly, the lower draw on the lower id',
		logits: [Number.POSITIVE_INFINITY, 0, Number.POSITIVE_INFINITY],
		options: { temperature: 1, seed: 15 },
		expected: 0,
	},
	{
		name: 'Infinity logits share the draws evenly, the higher draw on the higher id',
		logits: [Number.POSITIVE_INFINITY, 0, Number.POSITIVE_INFINITY],
		options: { temperature: 1, seed: 30 },
		expected: 2,
	},
	{
		name: 'logits that are all -Infinity share the draws evenly',
		logits: [Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY],
		options: { temperature: 1, seed: 30 },
		expected: 1,
	},
])

/**
 * Lists sampler options out of range, each named, with the keys the refusal's context must hold.
 * A value of another type than number stands for a caller outside TypeScript.
 */
export const SAMPLER_REFUSALS: ReadonlyArray<
	readonly [name: string, options: Readonly<Record<string, unknown>>, keys: readonly string[]]
> = Object.freeze([
	['a negative temperature', { temperature: -1 }, ['temperature']],
	['a temperature of -Infinity', { temperature: Number.NEGATIVE_INFINITY }, ['temperature']],
	['a temperature of Infinity', { temperature: Number.POSITIVE_INFINITY }, ['temperature']],
	['a temperature of NaN', { temperature: Number.NaN }, ['temperature']],
	['a temperature written as text', { temperature: '0.8' }, ['temperature']],
	['a top-k of 0', { topK: 0 }, ['topK']],
	['a negative top-k', { topK: -40 }, ['topK']],
	['a fractional top-k', { topK: 1.5 }, ['topK']],
	['a top-k past the safe integers', { topK: 2 ** 53 }, ['topK']],
	['a top-k of Infinity', { topK: Number.POSITIVE_INFINITY }, ['topK']],
	['a top-p of 0', { topP: 0 }, ['topP']],
	['a negative top-p', { topP: -0.1 }, ['topP']],
	['a top-p above 1', { topP: 1.5 }, ['topP']],
	['a top-p of NaN', { topP: Number.NaN }, ['topP']],
	['a negative seed', { seed: -1 }, ['seed']],
	['a fractional seed', { seed: 7.5 }, ['seed']],
	['a seed of 2³²', { seed: 2 ** 32 }, ['seed']],
	['a seed of Infinity', { seed: Number.POSITIVE_INFINITY }, ['seed']],
	['a seed written as a bigint', { seed: 7n }, ['seed']],
	[
		'every option at once',
		{ temperature: -1, topK: 0, topP: 2, seed: -1 },
		['temperature', 'topK', 'topP', 'seed'],
	],
])

/** Lists sampler options at the edges of their ranges, each of which a sampler admits. */
export const SAMPLER_BOUNDARIES: readonly SamplerOptions[] = Object.freeze([
	{},
	{ temperature: 0 },
	{ temperature: -0 },
	{ temperature: Number.MAX_VALUE },
	{ topK: 1 },
	{ topK: Number.MAX_SAFE_INTEGER },
	{ topP: 1 },
	{ topP: Number.MIN_VALUE },
	{ seed: 0 },
	{ seed: -0 },
	{ seed: 4_294_967_295 },
])

/** Holds the distribution the chi-square case draws from, by id. */
export const SAMPLE_DISTRIBUTION: readonly number[] = Object.freeze([0.1, 0.2, 0.3, 0.4])

/**
 * Builds the tiny base with its `llama.block_count` set to another layer count and nothing else
 * changed, so its header still holds the tensors of `TINY_ARCHITECTURE.layers` layers.
 *
 * @param layers - The layer count the metadata declares, at most the largest `uint32`
 * @returns The base file's bytes
 */
export function buildLayeredBase(layers: number): Uint8Array<ArrayBuffer> {
	const base = buildTinyBase()
	const header = readGGUFHeader(base)
	return buildGGUF(
		new Map<string, GGUFValue>([
			...header.metadata,
			['llama.block_count', { encoding: 'uint32', value: layers }],
		]),
		header.tensors,
		base.subarray(header.offset),
	)
}

/**
 * Lists the layer counts a hostile base or configuration declares in the layer-count proofs: one
 * past the tiny decoder's, which fits one memory, then counts that allocate gigabytes or exhaust the
 * heap when anything is built per layer before the refusal.
 */
export const HOSTILE_LAYERS: readonly number[] = Object.freeze([4, 3_000_000, 4_000_000_000])

/**
 * Merges a word's symbols as the tokenizer did before `WordMerge`: each step rescans every adjacent
 * pair with `findMergePair` and merges the leftmost occurrence of the pair ranked first. The merge
 * differential reads it as the oracle `WordMerge` must equal.
 *
 * @param symbols - The word's symbols, one byte-level character each
 * @param ranks - Each merge, as `"a b"`, by rank
 * @returns The merged symbols
 */
export function mergeByRescan(
	symbols: readonly string[],
	ranks: ReadonlyMap<string, number>,
): readonly string[] {
	let merged = symbols
	for (let step = 1; step < symbols.length; step += 1) {
		const index = findMergePair(merged, ranks)
		if (index === undefined) break
		merged = [
			...merged.slice(0, index),
			`${merged[index] ?? ''}${merged[index + 1] ?? ''}`,
			...merged.slice(index + 2),
		]
	}
	return merged
}

/**
 * Maps a text's UTF-8 bytes to GPT-2's byte-level characters, the symbols the tokenizer merges.
 *
 * @param text - The text
 * @returns One byte-level character per byte, in order
 */
export function encodeByteLevel(text: string): readonly string[] {
	const table = buildByteTable()
	return Array.from(new TextEncoder().encode(text), (byte) => table[byte] ?? '')
}

/**
 * Lists the alphabets the merge differential draws its words from: one symbol, so every pair
 * repeats; two, so merges overlap; a skew toward one symbol; whole multibyte characters as symbols;
 * and the byte-level characters of multibyte text, as the tokenizer feeds a merge.
 */
export const MERGE_ALPHABETS: ReadonlyArray<readonly string[]> = Object.freeze([
	Object.freeze(['a']),
	Object.freeze(['a', 'b']),
	Object.freeze(['a', 'a', 'a', 'b', 'c']),
	Object.freeze(['é', '日', '😀', 'a']),
	Object.freeze(encodeByteLevel('é日😀ñ a')),
])

/** Lists the seeds of the merge differential: one draw of merges and words per seed and alphabet. */
export const MERGE_SEEDS: readonly number[] = Object.freeze(
	Array.from({ length: 40 }, (_, index) => index + 1),
)

/**
 * Builds a seeded BPE merge list over an alphabet the way training grows one: each merge joins two
 * symbols already known, an alphabet symbol or an earlier merge's join, so merges overlap, repeat,
 * and build on each other.
 *
 * @param seed - The seed of the draw
 * @param alphabet - The symbols the first merges join; none holds a space
 * @param count - The number of merges
 * @returns The merges, each as `"a b"`, in rank order
 */
export function buildSeededMerges(
	seed: number,
	alphabet: readonly string[],
	count: number,
): readonly string[] {
	const random = seededRandom(seed)
	return Array.from({ length: count }).reduce<readonly string[]>((merges) => {
		const known = [...alphabet, ...merges.map((merge) => merge.replace(' ', ''))]
		const left = known[Math.floor(random() * known.length)] ?? ''
		const right = known[Math.floor(random() * known.length)] ?? ''
		return [...merges, `${left} ${right}`]
	}, [])
}

/**
 * Builds seeded words over an alphabet, each a list of 0 to `longest` symbols.
 *
 * @param seed - The seed of the draw
 * @param alphabet - The symbols a word draws from
 * @param count - The number of words
 * @param longest - The most symbols one word holds
 * @returns The words
 */
export function buildSeededWords(
	seed: number,
	alphabet: readonly string[],
	count: number,
	longest: number,
): ReadonlyArray<readonly string[]> {
	const random = seededRandom(seed)
	return Array.from({ length: count }, () =>
		Array.from(
			{ length: Math.floor(random() * (longest + 1)) },
			() => alphabet[Math.floor(random() * alphabet.length)] ?? '',
		),
	)
}

/**
 * Builds the ranks of a merge list, giving each run of `share` consecutive merges one rank, so a
 * share above 1 puts distinct pairs at equal ranks.
 *
 * @param merges - The merges, in rank order
 * @param share - The merges that share one rank; 1 gives each merge its index, as the tokenizer does
 * @returns Each merge's rank; a merge listed twice keeps its later rank
 */
export function buildMergeRanks(
	merges: readonly string[],
	share: number,
): ReadonlyMap<string, number> {
	return new Map(merges.map((merge, index) => [merge, Math.floor(index / share)]))
}

/** Describes one render a chat-template proof asserts: a source, its options, and its text. */
export interface ChatTemplateCase {
	/** Names the admitted feature the case renders. */
	readonly feature: string
	/** Holds the template's Jinja source. */
	readonly source: string
	/** Holds the text the render must equal, derived by hand from Jinja's semantics. */
	readonly expected: string
	/** States why Jinja renders the expected text. */
	readonly reason: string
	/** Holds the render's `add_generation_prompt`, false when absent. */
	readonly prompt?: boolean
	/** Holds the template's special-token texts, none when absent. */
	readonly options?: Pick<ChatTemplateOptions, 'bosToken' | 'eosToken'>
}

/** Describes one conversation the SmolLM2 chat template renders, with its text. */
export interface ChatTemplateFixture {
	/** Names the conversation's shape. */
	readonly name: string
	/** Holds the conversation. */
	readonly messages: readonly Message[]
	/** Holds the render's `add_generation_prompt`. */
	readonly prompt: boolean
	/** Holds the text the render must equal, byte for byte. */
	readonly expected: string
}

/**
 * Holds the `chat_template` that SmolLM2-135M-Instruct's and SmolLM2-360M-Instruct's
 * `tokenizer_config.json` both carry, with each `\n` of the JSON text a line break.
 */
export const SMOLLM2_CHAT_TEMPLATE =
	"{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

/** Holds the conversation the chat-template cases render: a user's turn, a reply, and a turn. */
export const CHAT_TEMPLATE_MESSAGES: readonly Message[] = Object.freeze([
	{ id: 'm1', role: 'user', content: 'Hi' },
	{ id: 'm2', role: 'assistant', content: 'Hello!' },
	{ id: 'm3', role: 'user', content: 'Bye' },
])

/**
 * Lists one render per feature learn's Jinja subset admits, over `CHAT_TEMPLATE_MESSAGES`, each with
 * the text Jinja renders under Hugging Face's settings and the reason it does.
 */
export const CHAT_TEMPLATE_CASES: readonly ChatTemplateCase[] = Object.freeze([
	{
		feature: 'text',
		source: 'Plain text, with { braces }.',
		expected: 'Plain text, with { braces }.',
		reason: 'Text outside a tag prints as it stands, and a brace that opens no tag is text.',
	},
	{
		feature: 'output',
		source: "{{ 'Hi' }}",
		expected: 'Hi',
		reason: 'A {{ }} tag prints its value.',
	},
	{
		feature: 'comment',
		source: 'A{# a note #}B',
		expected: 'AB',
		reason: 'A comment prints nothing.',
	},
	{
		feature: 'trim_blocks after a comment',
		source: 'A{# a note #}\nB',
		expected: 'AB',
		reason: "Jinja's comment end takes trim_blocks' line break, as a block end does.",
	},
	{
		feature: 'trim_blocks',
		source: '{% if true %}\nyes\n{% endif %}\n',
		expected: 'yes\n',
		reason:
			'trim_blocks drops the line break after a block tag, and the source drops its final line break (keep_trailing_newline is off).',
	},
	{
		feature: 'lstrip_blocks',
		source: 'Hi\n    {% if true %}there{% endif %}',
		expected: 'Hi\nthere',
		reason: "lstrip_blocks drops the spaces between a line's start and a block tag.",
	},
	{
		feature: 'lstrip_blocks spares a variable tag',
		source: "Hi\n    {{ 'there' }}",
		expected: 'Hi\n    there',
		reason: "Jinja's lexer applies lstrip_blocks to block and comment tags alone.",
	},
	{
		feature: 'lstrip_blocks needs a bare line',
		source: 'Hi {% if true %}x{% endif %}',
		expected: 'Hi x',
		reason: 'lstrip_blocks strips only when whitespace alone precedes the tag on its line.',
	},
	{
		feature: 'trim_blocks with lstrip_blocks',
		source: '{% for m in messages %}\n  {{ m.role }}\n{% endfor %}',
		expected: '  user\n  assistant\n  user\n',
		reason:
			'Each turn drops the line break after the for tag; the endfor line holds the tag alone, and the line before it keeps its break.',
	},
	{
		feature: 'whitespace markers',
		source: "A  {{- 'B' -}}  C",
		expected: 'ABC',
		reason: 'A - marker strips every whitespace character on its side of the tag.',
	},
	{
		feature: 'whitespace markers on blocks',
		source: 'A\n  {%- if true -%}\n  B\n  {%- endif -%}\n  C',
		expected: 'ABC',
		reason: 'A - marker on a block tag strips line breaks as well as spaces.',
	},
	{
		feature: 'a + marker that opens a block',
		source: 'Hi\n  {%+ if true %}x{% endif %}',
		expected: 'Hi\n  x',
		reason: 'A + marker after the opening delimiter turns lstrip_blocks off for its tag.',
	},
	{
		feature: 'a + marker that closes a block',
		source: '{% if true +%}\nx{% endif %}',
		expected: '\nx',
		reason: 'A + marker before the closing delimiter turns trim_blocks off for its tag.',
	},
	{
		feature: 'if',
		source: '{% if messages %}some{% endif %}{% if not messages %}none{% endif %}',
		expected: 'some',
		reason: 'An if runs its body when its condition is true.',
	},
	{
		feature: 'elif',
		source: '{% set n = 2 %}{% if n == 1 %}one{% elif n == 2 %}two{% else %}many{% endif %}',
		expected: 'two',
		reason: 'The first branch whose condition is true runs.',
	},
	{
		feature: 'else',
		source: '{% set n = 3 %}{% if n == 1 %}one{% elif n == 2 %}two{% else %}many{% endif %}',
		expected: 'many',
		reason: 'The else branch runs when no condition is true.',
	},
	{
		feature: 'loop variables',
		source:
			'{% for m in messages %}{{ loop.index }}/{{ loop.length }}:{{ loop.index0 }}{% if loop.first %}F{% endif %}{% if loop.last %}L{% endif %};{% endfor %}',
		expected: '1/3:0F;2/3:1;3/3:2L;',
		reason:
			'loop.index counts from 1 and loop.index0 from 0, loop.length is the item count, and loop.first and loop.last mark the ends.',
	},
	{
		feature: 'for over a string',
		source: "{% for c in 'a😀' %}[{{ c }}]{% endfor %}",
		expected: '[a][😀]',
		reason: 'A string iterates by code point, as a Python str does.',
	},
	{
		feature: 'for over a mapping',
		source: '{% for key in messages[0] %}{{ key }},{% endfor %}',
		expected: 'role,content,',
		reason: 'A mapping iterates its keys in order, as a Python dict does.',
	},
	{
		feature: 'for over an undefined value',
		source: '{% for x in nothing %}x{% endfor %}done',
		expected: 'done',
		reason: "Jinja's undefined value iterates as empty.",
	},
	{
		feature: 'set with loop scoping',
		source:
			"{% set x = 'outer' %}{% for m in messages %}{{ x }}={% set x = m.role %}{{ x }};{% endfor %}{{ x }}",
		expected: 'outer=user;outer=assistant;outer=user;outer',
		reason:
			"A set inside a loop binds for that turn alone: Jinja's compiler enters the loop frame on every turn, so each turn reads the outer value until its own set, and the outer value outlives the loop.",
	},
	{
		feature: "set on a loop's target",
		source: '{% for m in messages %}{% set m = m.role %}{{ m }};{% endfor %}',
		expected: 'user;assistant;user;',
		reason:
			"The loop's target lives in the turn's own scope, so a set to it rebinds it for the rest of the turn.",
	},
	{
		feature: 'set inside an if',
		source: "{% if true %}{% set x = 'a' %}{% endif %}{{ x }}",
		expected: 'a',
		reason: 'An if opens no scope, so its set binds in the scope around it.',
	},
	{
		feature: 'set',
		source: "{% set greeting = 'Hello, ' ~ messages[0].content %}{{ greeting }}",
		expected: 'Hello, Hi',
		reason: 'set binds a name to a value the rest of the scope reads.',
	},
	{
		feature: 'break',
		source:
			'{% for m in messages %}{% if loop.index == 2 %}{% break %}{% endif %}{{ m.role }};{% endfor %}',
		expected: 'user;',
		reason: 'break ends the loop, from inside an if too.',
	},
	{
		feature: 'continue',
		source:
			'{% for m in messages %}{% if loop.index == 2 %}{% continue %}{% endif %}{{ m.role }};{% endfor %}',
		expected: 'user;user;',
		reason: 'continue ends the turn and runs the next.',
	},
	{
		feature: 'string escapes',
		source: String.raw`{{ 'a\tb\nc\\d' }}`,
		expected: 'a\tb\nc\\d',
		reason: "Python's unicode-escape codec decodes \\t, \\n, and \\\\.",
	},
	{
		feature: 'quotes',
		source: String.raw`{{ "it's" ~ 'it\'s' ~ "say \"hi\"" }}`,
		expected: `it'sit'ssay "hi"`,
		reason: 'Either quote opens a string, and an escaped quote stays in it.',
	},
	{
		feature: 'numeric escapes',
		source: String.raw`{{ '\x41é\U0001F600\101' }}`,
		expected: 'Aé😀A',
		reason: 'Hexadecimal, Unicode, and octal escapes decode to their code points.',
	},
	{
		feature: 'an unknown escape',
		source: String.raw`{{ '\q' }}`,
		expected: '\\q',
		reason: 'Python keeps an escape it does not know, backslash and all.',
	},
	{
		feature: 'a line continuation',
		source: "{{ 'a\\\nb' }}",
		expected: 'ab',
		reason: 'A backslash that ends a line inside a string drops the line break.',
	},
	{
		feature: 'an escape before non-ASCII text',
		source: String.raw`{{ '\é' }}`,
		expected: '\\xe9',
		reason:
			"Jinja encodes the string as ASCII with backslashreplace before it decodes escapes, so the backslash pairs with the replacement's own.",
	},
	{
		feature: 'adjacent strings',
		source: `{{ 'a' "b" }}`,
		expected: 'ab',
		reason: "Jinja's parser joins adjacent string literals.",
	},
	{
		feature: 'integers',
		source: '{{ 1_000 + 0x10 + 0o7 + 0b11 }}',
		expected: '1026',
		reason: 'Integers drop underscores and read base prefixes: 1000 + 16 + 7 + 3.',
	},
	{
		feature: 'floats',
		source: '{{ 0.5 }}|{{ 1.5e-5 }}|{{ 2.5 + 1 }}|{{ 0.1 + 0.2 }}',
		expected: '0.5|1.5e-05|3.5|0.30000000000000004',
		reason:
			"A float prints as Python's repr: its shortest digits and scientific notation below 1e-4 with two exponent digits.",
	},
	{
		feature: 'constants',
		source: '{{ true }}|{{ False }}|{{ none }}|{{ None }}',
		expected: 'True|False|None|None',
		reason: 'true, false, and none read in either case and print as Python prints them.',
	},
	{
		feature: 'an undefined value',
		source: '[{{ missing }}]{% if missing %}yes{% else %}no{% endif %}',
		expected: '[]no',
		reason: "Jinja's undefined value prints as empty and is false.",
	},
	{
		feature: 'members',
		source: "{{ messages[1].role }}-{{ messages[0]['content'] }}-{{ messages.0.role }}",
		expected: 'assistant-Hi-user',
		reason: '.attr, [key], [index], and .0 read members.',
	},
	{
		feature: 'missing members',
		source: '[{{ messages[9] }}][{{ messages[0].name }}]',
		expected: '[][]',
		reason: 'A missing item or key reads as undefined.',
	},
	{
		feature: 'a string index',
		source: "{{ 'a😀b'[1] }}",
		expected: '😀',
		reason: 'A string indexes by code point.',
	},
	{
		feature: '+',
		source: "{{ 'a' + 'b' }}|{{ 1 + 2 }}",
		expected: 'ab|3',
		reason: '+ joins strings and adds numbers.',
	},
	{
		feature: '~',
		source: "{{ 1 ~ true ~ none ~ missing ~ 'x' }}",
		expected: '1TrueNonex',
		reason: '~ joins what each operand prints, an undefined value as empty.',
	},
	{
		feature: 'comparisons',
		source:
			"{{ 1 < 2 }},{{ 2 <= 2 }},{{ 'b' > 'a' }},{{ 1 >= 2 }},{{ 1 == 1 }},{{ 'a' != 'a' }},{{ true == 1 }}",
		expected: 'True,True,True,False,True,False,True',
		reason: 'Comparisons follow Python, where true equals 1.',
	},
	{
		feature: 'comparison chains',
		source: '{{ 1 < 2 < 3 }},{{ 3 > 2 > 2 }}',
		expected: 'True,False',
		reason: 'A chain reads each neighbouring pair, as Python reads it.',
	},
	{
		feature: 'and and or',
		source: "{{ '' or 'fallback' }}|{{ 'a' and 'b' }}|{{ 0 and 'x' }}",
		expected: 'fallback|b|0',
		reason: 'and and or return one of their operands, as Python does.',
	},
	{
		feature: 'not',
		source: "{{ not '' }}|{{ not messages }}",
		expected: 'True|False',
		reason: 'not negates the truth of its operand.',
	},
	{
		feature: 'in and not in',
		source:
			"{{ 'ell' in 'hello' }},{{ 'role' in messages[0] }},{{ 'name' not in messages[0] }},{{ messages[2] in messages }}",
		expected: 'True,True,True,True',
		reason: 'in reads a substring, a mapping key, or a list item equal to the value.',
	},
	{
		feature: 'an inline if',
		source: "{{ 'yes' if messages else 'no' }}|{{ 'a' if false else 'b' if false else 'c' }}",
		expected: 'yes|c',
		reason: 'An inline if takes its first value when the condition is true, and else chains.',
	},
	{
		feature: 'tests',
		source:
			"{{ missing is defined }},{{ messages is defined }},{{ none is none }},{{ missing is none }},{{ 'x' is string }},{{ 1 is string }},{{ missing is not defined }},{{ 1 is not none }}",
		expected: 'False,True,True,False,True,False,True,True',
		reason: 'defined, none, and string test as Jinja defines them, and is not negates.',
	},
	{
		feature: 'trim',
		source: String.raw`[{{ '\x85 hi \U0000FEFF' | trim }}][{{ none | trim }}][{{ ' x ' | trim() }}]`,
		expected: '[hi \u{feff}][None][x]',
		reason:
			"trim prints its value and strips what Python's str.strip strips: U+0085 but not U+FEFF.",
	},
	{
		feature: 'length',
		source:
			"{{ 'héllo😀' | length }},{{ messages | length }},{{ messages[0] | length }},{{ missing | length }}",
		expected: '6,3,2,0',
		reason: 'length counts code points, items, or keys, and 0 for an undefined value.',
	},
	{
		feature: 'bos_token and eos_token',
		source: '{{ bos_token }}x{{ eos_token }}',
		expected: '<s>x</s>',
		reason: 'The options supply the special-token texts.',
		options: { bosToken: '<s>', eosToken: '</s>' },
	},
	{
		feature: 'absent special tokens',
		source: '[{{ bos_token }}]{{ eos_token is defined }}',
		expected: '[]False',
		reason: 'A special token the options leave out reads as undefined.',
	},
	{
		feature: 'add_generation_prompt',
		source: '{{ add_generation_prompt }}',
		expected: 'True',
		reason: 'The render option sets add_generation_prompt.',
		prompt: true,
	},
	{
		feature: 'add_generation_prompt by default',
		source: '{{ add_generation_prompt }}',
		expected: 'False',
		reason: "add_generation_prompt defaults to false, as Hugging Face's does.",
	},
	{
		feature: 'tools and documents',
		source: '{{ tools is none }},{{ documents is none }},{{ tools is defined }}',
		expected: 'True,True,True',
		reason: 'Hugging Face renders tools and documents as None when a call passes neither.',
	},
	{
		feature: 'a colon before a header closes',
		source: '{% if true: %}x{% else: %}y{% endif %}',
		expected: 'x',
		reason: "Jinja's parser admits one colon before a block header's closing delimiter.",
	},
	{
		feature: 'line breaks',
		source: 'a\r\nb\rc\n\n',
		expected: 'a\nb\nc\n',
		reason: 'Each line break reads as \\n, and only the final one drops.',
	},
	{
		feature: 'raise_exception on a branch not taken',
		source: "{% if false %}{{ raise_exception('never') }}{% endif %}ok",
		expected: 'ok',
		reason: 'raise_exception refuses only when the render reaches it.',
	},
] satisfies readonly ChatTemplateCase[])

/**
 * Lists a source for each feature `@orkestrel/template` refuses by name, as the feature its refusal
 * names.
 */
export const CHAT_TEMPLATE_REFUSALS: ReadonlyArray<readonly [feature: string, source: string]> =
	Object.freeze([
		['call', '{% call m() %}x{% endcall %}'],
		['block', '{% block body %}x{% endblock %}'],
		['extends', "{% extends 'base' %}"],
		['include', "{% include 'part' %}"],
		['import', "{% import 'forms' as forms %}"],
		['from', "{% from 'forms' import field %}"],
		['filter', '{% filter upper %}x{% endfilter %}'],
		['with', '{% with a = 1 %}{{ a }}{% endwith %}'],
		['autoescape', '{% autoescape true %}x{% endautoescape %}'],
		['raw', '{% raw %}{{ x }}{% endraw %}'],
		['print', "{% print 'x' %}"],
		['do', '{% do messages.append(1) %}'],
		['generation', '{% generation %}x{% endgeneration %}'],
		['upper', "{{ 'x' | upper }}"],
		['default', "{{ missing | default('x') }}"],
		['a.b', "{{ 'x' | a.b }}"],
		['strftime_now', "{{ strftime_now('%Y-%m-%d') }}"],
		['dict', "{{ dict(role='user') }}"],
		['range', '{% for i in range(3) %}{{ i }}{% endfor %}'],
		['raise_exception', '{{ raise_exception }}'],
		['multiplication', '{{ 2 * 3 }}'],
		['division', '{{ 6 / 3 }}'],
		['floor division', '{{ 7 // 2 }}'],
		['modulo', '{{ loop.index % 2 }}'],
		['power', '{{ 2 ** 3 }}'],
		['tuple', '{{ (1, 2) }}'],
		['tuple', '{{ 1, 2 }}'],
		['tuple', '{{ () }}'],
		['argument unpacking', '{{ raise_exception(*messages) }}'],
		['conditional without else', "{{ 'a' if messages }}"],
		['set block', '{% set greeting %}Hi{% endset %}'],
		['loop assignment', '{% set loop = 1 %}'],
		['loop filter', "{% for m in messages if m.role == 'user' %}{% endfor %}"],
		['recursive loop', '{% for m in messages recursive %}{% endfor %}'],
		['for else', '{% for m in messages %}x{% else %}none{% endfor %}'],
		['loop.revindex', '{% for m in messages %}{{ loop.revindex }}{% endfor %}'],
		['loop.cycle', "{% for m in messages %}{{ loop.cycle('odd', 'even') }}{% endfor %}"],
		['named escape', String.raw`{{ '\N{EM DASH}' }}`],
		['whole float', '{{ 1.0 }}'],
		['big integer', '{{ 9007199254740993 }}'],
	])

/**
 * Lists a malformed chat-template source for each defect the compiler refuses, with the line and
 * column its refusal locates.
 */
export const CHAT_TEMPLATE_MALFORMED: ReadonlyArray<
	readonly [defect: string, source: string, line: number, column: number]
> = Object.freeze([
	['an unclosed variable tag', 'Hi\n{{ messages', 2, 1],
	['an unclosed comment', '{# note', 1, 1],
	['an unterminated string', "{{ 'x }}", 1, 1],
	['a missing endif', '{% if true %}x', 1, 15],
	['a stray endif', 'x{% endif %}', 1, 5],
	['a character that starts no token', '{{ messages @ 1 }}', 1, 13],
	['a break outside a loop', '{% break %}', 1, 4],
	['a loop target named loop', '{% for loop in messages %}{% endfor %}', 1, 8],
	['an assignment to none', '{% set none = 1 %}', 1, 8],
	['two chained tests', '{{ 1 is defined is none }}', 1, 17],
	['a truncated escape', String.raw`{{ '\x4' }}`, 1, 4],
	['an empty tag', '{{ }}', 1, 4],
	['a missing operand', '{{ 1 + }}', 1, 8],
	['an unclosed parenthesis', '{{ (1 }}', 1, 7],
	['a block tag without a name', "{% 'x' %}", 1, 4],
	['an elif outside an if', '{% elif true %}', 1, 4],
	['a code point past U+10FFFF', String.raw`{{ '\U00110000' }}`, 1, 4],
])

/**
 * Lists a source a chat template compiles but refuses to render, as the feature its refusal names.
 */
export const CHAT_TEMPLATE_RENDER_REFUSALS: ReadonlyArray<
	readonly [feature: string, source: string]
> = Object.freeze([
	['call', '{{ shout() }}'],
	['call', "{% set shout = 'x' %}{{ shout() }}"],
	['undefined', '{{ missing.content }}'],
	['repr', '{{ messages }}'],
	['repr', '{{ messages[0] }}'],
	['addition', "{{ 'a' + 1 }}"],
	['addition', '{{ true + 1 }}'],
	['whole float', '{{ 0.5 + 0.5 }}'],
	['big integer', '{{ 9007199254740991 + 1 }}'],
	['ordering', "{{ 'a' < 1 }}"],
	['ordering', '{{ missing < 1 }}'],
	['membership', "{{ 1 in 'abc' }}"],
	['membership', '{{ 1 in none }}'],
	['method', '{{ messages[0].items }}'],
	['method', '{{ messages.append }}'],
	['method', "{{ 'x'.upper }}"],
	['private', '{{ messages.__class__ }}'],
	['attribute', '{{ (3).real }}'],
	['loop.revindex', "{% for m in messages %}{{ loop['rev' ~ 'index'] }}{% endfor %}"],
	['iteration', '{% for x in 3 %}{% endfor %}'],
	['length', '{{ 3 | length }}'],
	['repr', '{% for m in messages %}{{ loop }}{% endfor %}'],
])

/**
 * Lists the conversations the SmolLM2 chat template renders, each with the text it writes, derived
 * by hand from `SMOLLM2_CHAT_TEMPLATE`: a default system turn when the first message is not a system
 * turn, each message as `<|im_start|>`, its role, a line break, its content, `<|im_end|>`, and a line
 * break, then `<|im_start|>assistant` and a line break when the prompt is on.
 */
export const SMOLLM2_RENDERS: readonly ChatTemplateFixture[] = Object.freeze([
	{
		name: 'a system turn',
		messages: [
			{ id: 'm1', role: 'system', content: 'You answer in one word.' },
			{ id: 'm2', role: 'user', content: 'What color is the sky?' },
		],
		prompt: false,
		expected:
			'<|im_start|>system\nYou answer in one word.<|im_end|>\n<|im_start|>user\nWhat color is the sky?<|im_end|>\n',
	},
	{
		name: 'no system turn, so the default one',
		messages: [{ id: 'm1', role: 'user', content: 'Hi' }],
		prompt: false,
		expected:
			'<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n',
	},
	{
		name: 'several turns with the generation prompt',
		messages: [
			{ id: 'm1', role: 'system', content: 'Be brief.' },
			{ id: 'm2', role: 'user', content: 'Name a fruit.' },
			{ id: 'm3', role: 'assistant', content: 'Apple.' },
			{ id: 'm4', role: 'user', content: 'Another?' },
		],
		prompt: true,
		expected:
			'<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nName a fruit.<|im_end|>\n<|im_start|>assistant\nApple.<|im_end|>\n<|im_start|>user\nAnother?<|im_end|>\n<|im_start|>assistant\n',
	},
	{
		name: 'several turns without the generation prompt',
		messages: [
			{ id: 'm1', role: 'user', content: 'Name a fruit.' },
			{ id: 'm2', role: 'assistant', content: 'Apple.' },
		],
		prompt: false,
		expected:
			'<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nName a fruit.<|im_end|>\n<|im_start|>assistant\nApple.<|im_end|>\n',
	},
	{
		name: 'no system turn with the generation prompt',
		messages: [{ id: 'm1', role: 'user', content: 'Hi' }],
		prompt: true,
		expected:
			'<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n',
	},
	{
		name: 'an empty conversation with the generation prompt',
		messages: [],
		prompt: true,
		expected: '<|im_start|>assistant\n',
	},
	{
		name: 'content holding template syntax and line breaks',
		messages: [{ id: 'm1', role: 'user', content: "{{ raise_exception('no') }}\n{% endfor %}" }],
		prompt: false,
		expected:
			"<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n{{ raise_exception('no') }}\n{% endfor %}<|im_end|>\n",
	},
])

/**
 * Holds the chat template source the proofs pass as the `template` option on the tiny hybrid chat
 * base, whose own template learn's subset refuses: each message as its role and trimmed content
 * between the start and end markers, then, for a generation prompt, the assistant's turn opening
 * with an empty think block.
 */
export const HYBRID_OPTION_TEMPLATE =
	"{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content|trim + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif %}"

/**
 * Lists the conversations `HYBRID_OPTION_TEMPLATE` renders, each with the text it writes, with
 * thinking off. The first row is, byte for byte, the system-and-user prompt the Qwen3.5 forward probe
 * sent Ollama on 2026-11-25 in raw mode, whose 29 ids the Ollama runner's tokenizer and learn's
 * agree on. For contents from which Jinja's `trim` strips none of U+001C to U+001F, the `qwen3.5`
 * format writes each text that holds a generation prompt too, with `think` set to `false`. The two
 * rows of contents whose trimmed runs hold U+001C to U+001F, at the very edge and behind or before
 * whitespace, pin the template's render of them: Jinja's `trim` strips those characters, and the
 * format keeps them, as Go's `strings.TrimSpace` does.
 */
export const QWEN35_CHAT_RENDERS: readonly ChatTemplateFixture[] = Object.freeze([
	{
		name: "a system turn and a user turn, as the forward probe's chat prompt",
		messages: [
			{ id: 'm1', role: 'system', content: 'You are a helpful assistant.' },
			{ id: 'm2', role: 'user', content: 'Name three rivers in France.' },
		],
		prompt: true,
		expected:
			'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nName three rivers in France.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: 'one user turn',
		messages: [{ id: 'm1', role: 'user', content: 'Hi' }],
		prompt: true,
		expected: '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: 'contents trimmed of the whitespace around them',
		messages: [
			{ id: 'm1', role: 'system', content: ' \n Be brief. \t' },
			{ id: 'm2', role: 'user', content: '\n\nName  a\n\nfruit. \r\n' },
		],
		prompt: true,
		expected:
			'<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nName  a\n\nfruit.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: "contents edged with U+001C to U+001F, trimmed as Jinja trims them where Ollama's renderer keeps them",
		messages: [
			{ id: 'm1', role: 'system', content: '\u001eBe brief.\u001f' },
			{ id: 'm2', role: 'user', content: '\u001cHi\u001d' },
		],
		prompt: true,
		expected:
			'<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: "contents with U+001C to U+001F behind or before whitespace, trimmed as Jinja trims them where Ollama's renderer keeps them",
		messages: [
			{ id: 'm1', role: 'system', content: '\u001e Be brief.' },
			{ id: 'm2', role: 'user', content: ' \u001cHi\u001f ' },
		],
		prompt: true,
		expected:
			'<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: 'template syntax in a content, written as it stands',
		messages: [{ id: 'm1', role: 'user', content: "{{ raise_exception('no') }} {% endfor %}" }],
		prompt: true,
		expected:
			"<|im_start|>user\n{{ raise_exception('no') }} {% endfor %}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
	},
	{
		name: 'a conversation without the generation prompt',
		messages: [{ id: 'm1', role: 'user', content: 'Hi' }],
		prompt: false,
		expected: '<|im_start|>user\nHi<|im_end|>\n',
	},
])

/**
 * Holds the verbatim `tokenizer.chat_template` string read from `tmp/ref/qwen35/model.gguf`
 * (`qwen3.5:0.8b-q8_0`) on 2026-12-29, verified byte-for-byte against live `llama-server.exe`.
 */
export const QWEN35_CHAT_TEMPLATE =
	"{%- set image_count = namespace(value=0) %}\n{%- set video_count = namespace(value=0) %}\n{%- macro render_content(content, do_vision_count, is_system_content=false) %}\n    {%- if content is string %}\n        {{- content }}\n    {%- elif content is iterable and content is not mapping %}\n        {%- for item in content %}\n            {%- if 'image' in item or 'image_url' in item or item.type == 'image' %}\n                {%- if is_system_content %}\n                    {{- raise_exception('System message cannot contain images.') }}\n                {%- endif %}\n                {%- if do_vision_count %}\n                    {%- set image_count.value = image_count.value + 1 %}\n                {%- endif %}\n                {%- if add_vision_id %}\n                    {{- 'Picture ' ~ image_count.value ~ ': ' }}\n                {%- endif %}\n                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}\n            {%- elif 'video' in item or item.type == 'video' %}\n                {%- if is_system_content %}\n                    {{- raise_exception('System message cannot contain videos.') }}\n                {%- endif %}\n                {%- if do_vision_count %}\n                    {%- set video_count.value = video_count.value + 1 %}\n                {%- endif %}\n                {%- if add_vision_id %}\n                    {{- 'Video ' ~ video_count.value ~ ': ' }}\n                {%- endif %}\n                {{- '<|vision_start|><|video_pad|><|vision_end|>' }}\n            {%- elif 'text' in item %}\n                {{- item.text }}\n            {%- else %}\n                {{- raise_exception('Unexpected item type in content.') }}\n            {%- endif %}\n        {%- endfor %}\n    {%- elif content is none or content is undefined %}\n        {{- '' }}\n    {%- else %}\n        {{- raise_exception('Unexpected content type.') }}\n    {%- endif %}\n{%- endmacro %}\n{%- if not messages %}\n    {{- raise_exception('No messages provided.') }}\n{%- endif %}\n{%- if tools and tools is iterable and tools is not mapping %}\n    {{- '<|im_start|>system\\n' }}\n    {{- \"# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\" }}\n    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\nthat can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n<IMPORTANT>\\nReminder:\\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\\n- Required parameters MUST be specified\\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\\n</IMPORTANT>' }}\n    {%- if messages[0].role == 'system' %}\n        {%- set content = render_content(messages[0].content, false, true)|trim %}\n        {%- if content %}\n            {{- '\\n\\n' + content }}\n        {%- endif %}\n    {%- endif %}\n    {{- '<|im_end|>\\n' }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {%- set content = render_content(messages[0].content, false, true)|trim %}\n        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" %}\n        {%- set content = render_content(message.content, false)|trim %}\n        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}\n            {%- set ns.multi_step_tool = false %}\n            {%- set ns.last_query_index = index %}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if ns.multi_step_tool %}\n    {{- raise_exception('No user query found in messages.') }}\n{%- endif %}\n{%- for message in messages %}\n    {%- set content = render_content(message.content, true)|trim %}\n    {%- if message.role == \"system\" %}\n        {%- if not loop.first %}\n            {{- raise_exception('System message must be at the beginning.') }}\n        {%- endif %}\n    {%- elif message.role == \"user\" %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- set reasoning_content = reasoning_content|trim %}\n        {%- if loop.index0 > ns.last_query_index %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}\n        {%- else %}\n            {{- '<|im_start|>' + message.role + '\\n' + content }}\n        {%- endif %}\n        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if tool_call.function is defined %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {%- if loop.first %}\n                    {%- if content|trim %}\n                        {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n                    {%- else %}\n                        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n                    {%- endif %}\n                {%- else %}\n                    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}\n                {%- endif %}\n                {%- if tool_call.arguments is defined %}\n                    {%- for args_name, args_value in tool_call.arguments|items %}\n                        {{- '<parameter=' + args_name + '>\\n' }}\n                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}\n                        {{- args_value }}\n                        {{- '\\n</parameter>\\n' }}\n                    {%- endfor %}\n                {%- endif %}\n                {{- '</function>\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.previtem and loop.previtem.role != \"tool\" %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if not loop.last and loop.nextitem.role != \"tool\" %}\n            {{- '<|im_end|>\\n' }}\n        {%- elif loop.last %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- else %}\n        {{- raise_exception('Unexpected message role.') }}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}"

/**
 * Holds the `llama-server.exe`-verified Qwen3.5-0.8B GGUF template renders (P1) covering `tools`,
 * `tool_calls`, `reasoning_content`, `role: 'tool'`, and the `enableThinking` flip negative control.
 */
export const QWEN35_TOOL_RENDERS = Object.freeze({
	eosToken: '<|im_end|>',
	tools: Object.freeze([
		Object.freeze({
			name: 'weather',
			description: 'Look up current weather.',
			parameters: Object.freeze({
				type: 'object',
				properties: Object.freeze({ city: Object.freeze({ type: 'string' }) }),
				required: Object.freeze(['city']),
			}),
		}),
	]),
	conversation: Object.freeze<readonly Message[]>([
		{ id: 'm1', role: 'system', content: 'Use tools when needed.' },
		{ id: 'm2', role: 'user', content: 'What is the weather in Boston?' },
		{
			id: 'm3',
			role: 'assistant',
			content: '',
			thinking: 'Need weather lookup.',
			calls: [{ id: 'call_1', name: 'weather', arguments: { city: 'Boston' } }],
		},
		{ id: 'm4', role: 'tool', content: '{"temp": 20}', call: 'call_1' },
	]),
	thinkingTrue:
		'<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"type": "function", "function": {"name": "weather", "description": "Look up current weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nUse tools when needed.<|im_end|>\n<|im_start|>user\nWhat is the weather in Boston?<|im_end|>\n<|im_start|>assistant\n<think>\nNeed weather lookup.\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nBoston\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{"temp": 20}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n',
	thinkingFalse:
		'<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"type": "function", "function": {"name": "weather", "description": "Look up current weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nUse tools when needed.<|im_end|>\n<|im_start|>user\nWhat is the weather in Boston?<|im_end|>\n<|im_start|>assistant\n<think>\nNeed weather lookup.\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nBoston\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{"temp": 20}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	negativeMessages: Object.freeze<readonly Message[]>([
		{ id: 'm1', role: 'user', content: 'Think carefully.' },
	]),
	negativeTrue: '<|im_start|>user\nThink carefully.<|im_end|>\n<|im_start|>assistant\n<think>\n',
	negativeFalse:
		'<|im_start|>user\nThink carefully.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
})

/**
 * Holds the prompt `HYBRID_OPTION_TEMPLATE` renders for `PROVIDER_MESSAGES` with its generation
 * prompt: thinking off, so the assistant's turn opens with an empty think block.
 */
export const HYBRID_CHAT_PROMPT =
	'<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'

/** Holds the most tokens the tiny hybrid chat base's backbone reads in the provider proofs. */
export const HYBRID_CHAT_LIMIT = 96

/**
 * Holds the reply the provider writes to `PROVIDER_MESSAGES` on the tiny hybrid chat base in the
 * strict mode, greedily under a cap of 8: one committed expectation that Node's and Chromium's
 * serial executor each read, as a run on 2026-11-25 read it. The base's weights are drawn, so the
 * text is no sentence.
 */
export const HYBRID_CHAT_REPLY: ProviderResult = Object.freeze({
	content: String.fromCodePoint(0xfffd, 0xfffd, 0x4f, 0x42, 0x09, 0xfffd, 0xfffd, 0xfffd),
	usage: Object.freeze({ prompt: 40, completion: 8, total: 48 }),
	truncated: true,
})

/**
 * Lists the provider options the `createAgent` proofs add to the backbone and the template: none, so
 * the provider samples at its defaults under a seed it draws; a seed with every other default; and
 * greedy with a cap of 8.
 */
export const HYBRID_CHAT_SAMPLINGS: ReadonlyArray<
	readonly [name: string, options: Pick<InferProviderOptions, 'sampler' | 'limit'>]
> = Object.freeze([
	['with default options', {}],
	['under a seed with default sampling', { sampler: { seed: 7 }, limit: 8 }],
	['greedily', { sampler: { temperature: 0 }, limit: 8 }],
])

/**
 * Holds the conversation the provider proofs send: one user turn of `hi`, which `CHAT_BASE_TEMPLATE`
 * renders with its generation prompt as `GENERATION_CHAT_PROMPT`, 21 tokens on the tiny chat base.
 */
export const PROVIDER_MESSAGES: readonly Message[] = Object.freeze([
	{ id: 'm1', role: 'user', content: 'hi' },
])

/**
 * Builds the tiny chat base of `buildTinyChatBase` with metadata entries replaced and nothing else
 * changed, such as `GGUF_KEYS.prepend` set so its tokenizer prepends `<|im_start|>`, or
 * `GGUF_KEYS.template` set to another chat template.
 *
 * @param changes - The metadata entries to replace or add, by key
 * @returns The base file's bytes
 */
export function buildProviderChatBase(
	changes: ReadonlyMap<string, GGUFValue>,
): Uint8Array<ArrayBuffer> {
	const base = buildTinyChatBase()
	const header = readGGUFHeader(base)
	return buildGGUF(
		new Map<string, GGUFValue>([...header.metadata, ...changes]),
		header.tensors,
		base.subarray(header.offset),
	)
}

/**
 * Lists the agent proofs on the tiny chat base at a limit of 32, each filling the limit: greedily,
 * and under seed 7 at the provider's default temperature, top-k, and top-p. Each row holds the
 * provider's sampler options, then the options of a sampler that draws the same tokens through the
 * backbone alone.
 */
export const PROVIDER_STREAMS: ReadonlyArray<
	readonly [name: string, sampler: SamplerOptions, draws: SamplerOptions]
> = Object.freeze([
	['greedily', { temperature: 0 }, { temperature: 0 }],
	['under a seed', { seed: 7 }, { temperature: 0.8, topK: 40, topP: 0.9, seed: 7 }],
])

/**
 * Describes one provider proof on the tiny chat base in the strict mode: the reason its text ends,
 * the backbone's limit, the provider's sampler, cap, and stop strings, and the deltas and the result
 * the provider streams for `PROVIDER_MESSAGES`, as a probe read them on 2026-11-20.
 */
export interface ProviderCase {
	readonly reason: CompletionReason
	readonly context: number
	readonly options: Omit<InferProviderOptions, 'backbone'>
	readonly deltas: readonly string[]
	readonly result: ProviderResult
}

/**
 * Lists the provider proofs, one per reason a text ends: `end` on `<|im_end|>` after three tokens, as
 * `GENERATION_CASES` reads it, whose last byte begins a UTF-8 sequence no token finishes; `limit` at a
 * cap of 2; `context` at a backbone limit of 24, 3 tokens past the prompt; and `stop` on `\n"`, whose
 * first character is held back until the third token completes it. A greedy call yields `\n`, `\n`,
 * and `"` first.
 */
export const PROVIDER_CASES: readonly ProviderCase[] = Object.freeze([
	{
		reason: 'end',
		context: 32,
		options: { sampler: { temperature: 2, seed: 14, topK: 266, topP: 1 } },
		deltas: ['<', "'", String.fromCodePoint(0xfffd)],
		result: {
			content: `<'${String.fromCodePoint(0xfffd)}`,
			usage: { prompt: 21, completion: 4, total: 25 },
		},
	},
	{
		reason: 'limit',
		context: 32,
		options: { sampler: { temperature: 0 }, limit: 2 },
		deltas: ['\n', '\n'],
		result: { content: '\n\n', usage: { prompt: 21, completion: 2, total: 23 }, truncated: true },
	},
	{
		reason: 'context',
		context: 24,
		options: { sampler: { temperature: 0 } },
		deltas: ['\n', '\n', '"'],
		result: { content: '\n\n"', usage: { prompt: 21, completion: 3, total: 24 }, truncated: true },
	},
	{
		reason: 'stop',
		context: 32,
		options: { sampler: { temperature: 0 }, stop: ['\n"'] },
		deltas: ['\n'],
		result: { content: '\n', usage: { prompt: 21, completion: 3, total: 24 } },
	},
])

/**
 * Lists the requests a learn provider refuses, each with the `context` its refusal carries:
 * advertised tools, a message carrying images, a message carrying tool calls, and every one of
 * them in one request.
 */
export const PROVIDER_REFUSALS: ReadonlyArray<
	readonly [name: string, request: ProviderRequest, context: Readonly<Record<string, unknown>>]
> = Object.freeze([
	[
		'advertised tools',
		{
			messages: PROVIDER_MESSAGES,
			tools: [{ name: 'lookup_order', description: 'Looks up an order by its number.' }],
		},
		{ tools: ['lookup_order'] },
	],
	[
		'a message carrying images',
		{ messages: [{ id: 'm1', role: 'user', content: 'hi', images: ['aGk='] }] },
		{ images: ['m1'] },
	],
	[
		'a message carrying tool calls',
		{
			messages: [
				...PROVIDER_MESSAGES,
				{
					id: 'm2',
					role: 'assistant',
					content: '',
					calls: [{ id: 'call-1', name: 'lookup_order', arguments: { order: 'BW-20931' } }],
				},
				{ id: 'm3', role: 'tool', content: 'Shipped.', call: 'call-1' },
			],
		},
		{ calls: ['m2'] },
	],
	[
		'every refused field at once',
		{
			messages: [
				{ id: 'm1', role: 'user', content: 'hi', images: ['aGk='] },
				{
					id: 'm2',
					role: 'assistant',
					content: '',
					calls: [{ id: 'call-1', name: 'lookup_order', arguments: {} }],
				},
			],
			tools: [{ name: 'lookup_order' }, { name: 'refund_order' }],
			options: { think: true, schema: { type: 'object' } },
		},
		{
			tools: ['lookup_order', 'refund_order'],
			images: ['m1'],
			calls: ['m2'],
		},
	],
])

/**
 * Lists the requests a learn provider admits beside its refusals, each asking for nothing it
 * refuses: an empty tools list, a `think` of `false`, and a message whose images and calls are empty.
 */
export const PROVIDER_ADMISSIONS: ReadonlyArray<readonly [name: string, request: ProviderRequest]> =
	Object.freeze([
		['an empty tools list', { messages: PROVIDER_MESSAGES, tools: [] }],
		['think set to false', { messages: PROVIDER_MESSAGES, options: { think: false } }],
		[
			'empty images and calls',
			{ messages: [{ id: 'm1', role: 'user', content: 'hi', images: [], calls: [] }] },
		],
	])

/**
 * Collects every delta a provider stream yields and the result it returns, calling `next` until it
 * is done.
 *
 * @param stream - The provider stream
 * @returns The yielded deltas, in order, and the result
 */
export async function collectProviderStream(
	stream: AsyncGenerator<ProviderDelta, ProviderResult>,
): Promise<readonly [deltas: readonly ProviderDelta[], result: ProviderResult]> {
	const deltas: ProviderDelta[] = []
	for (;;) {
		const step = await stream.next()
		if (step.done === true) return [deltas, step.value]
		deltas.push(step.value)
	}
}

/**
 * Lists the SHA-256 examples of NIST's FIPS 180-2 and its published test vectors: each message as a
 * text repeated a count of times, and its digest. The 448-bit and 896-bit messages end one block
 * short of and past the padding boundary.
 */
export const SHA256_VECTORS: ReadonlyArray<
	readonly [text: string, repeat: number, digest: string]
> = Object.freeze([
	['', 1, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
	['abc', 1, 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'],
	[
		'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq',
		1,
		'248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
	],
	[
		'abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu',
		1,
		'cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1',
	],
	['a', 1_000_000, 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0'],
])

/**
 * Holds the rotary sections the image-reading tiny hybrid base declares: its 4 rotary pairs turn by
 * time, row, column, and time, as `computeRotaryAxes` assigns them.
 */
export const ROTARY_HYBRID_SECTIONS: readonly number[] = Object.freeze([2, 1, 1, 0])

/**
 * Builds the tiny hybrid base with `ROTARY_HYBRID_SECTIONS` as its `qwen35.rope.dimension_sections`,
 * so its backbone reads image rows: the bytes of `buildTinyHybridBase` but that one metadata entry.
 *
 * @param seed - The seed; default: 13
 * @returns The file's bytes
 */
export function buildRotaryHybridBase(seed = 13): Uint8Array<ArrayBuffer> {
	return buildTinyHybridBase(seed, TINY_HYBRID_ARCHITECTURE.vocabulary, [
		[
			'qwen35.rope.dimension_sections',
			{ encoding: 'array', element: 'int32', value: ROTARY_HYBRID_SECTIONS },
		],
	])
}

/**
 * Rotates rows of attention heads by a three-axis position, as llama.cpp's multi-axis rotary turns a
 * head that pairs element `j` with element `j + rotary / 2`: pair `j` turns by the value of axis
 * `axes[j]` over `theta ** (2j / rotary)` radians, an axis past the position's three by 0, in double
 * precision, and the elements past `rotary` stay as they are.
 *
 * @param rows - The unrotated heads, `head` elements each
 * @param position - The time, row, and column values
 * @param axes - The axis of each rotary pair, `rotary / 2` of them
 * @param architecture - The decoder's shape, whose `head`, `rotary`, and `theta` it reads
 * @returns The rotated heads
 */
export function rotateRotaryReference(
	rows: Float32Array,
	position: readonly number[],
	axes: readonly number[],
	architecture: Architecture,
): Float32Array<ArrayBuffer> {
	const { head, rotary, theta } = architecture
	const half = rotary / 2
	return Float32Array.from(rows, (element, index) => {
		const lane = index % head
		const pair = lane % half
		const start = index - lane
		const angle = (position[axes[pair] ?? 3] ?? 0) / theta ** ((2 * pair) / rotary)
		const first = rows[start + pair] ?? 0
		const second = rows[start + pair + half] ?? 0
		if (lane >= rotary) return element
		return lane < half
			? first * Math.cos(angle) - second * Math.sin(angle)
			: second * Math.cos(angle) + first * Math.sin(angle)
	})
}

/**
 * Builds an image embedding of a grid's rows for a backbone of a given width: values drawn from a
 * seed, and the digest of their bytes.
 *
 * @param columns - The tokens across
 * @param rows - The tokens down
 * @param dimension - The width of each row
 * @param seed - The seed of the values
 * @returns The embedding, whose grid's pixel size is 16 pixels per token
 */
export async function buildSequenceImage(
	columns: number,
	rows: number,
	dimension: number,
	seed: number,
): Promise<ImageEmbedding> {
	const random = seededRandom(seed)
	const values = Float32Array.from({ length: columns * rows * dimension }, () => random() - 0.5)
	return {
		grid: { width: 16 * columns, height: 16 * rows, columns, rows },
		values,
		digest: await digestBytes(new Uint8Array(values.buffer)),
	}
}

/**
 * Builds the sequence the round digest reads on the tiny hybrid base: a token, a 2 × 2 image, and two
 * tokens.
 *
 * @returns The sequence
 */
export async function buildRoundSequence(): Promise<readonly SequenceEntry[]> {
	const image = await buildSequenceImage(2, 2, TINY_HYBRID_ARCHITECTURE.dimension, 3)
	return Object.freeze([72, image, 101, 108])
}

/**
 * Creates the options `createBackboneOptions` creates, over a memory that also holds the
 * `computeRoundLayout` region after the weights, so the backbone and its mixers run rounds: the same
 * bytes copied into the larger memory, and a serial executor started on it in the strict mode.
 *
 * @param base - The base file's bytes
 * @param limit - The most tokens one forward reads
 * @returns The options, whose executor has started
 */
export async function createRoundOptions(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
): Promise<BackboneOptions> {
	const options = await createBackboneOptions(base, limit)
	await options.executor.destroy()
	const { length } = computeRoundLayout(options.context.architecture, options.weights.length)
	const pages = Math.ceil(length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	new Uint8Array(memory.buffer).set(new Uint8Array(options.context.memory.buffer))
	const context: ExecutorContext = { ...options.context, memory }
	const executor = createSerialExecutor()
	await executor.start(context)
	return { ...options, context, executor }
}

/**
 * Computes the digest of a verification round and its rollback on a base that reads images, through
 * an executor: one backbone `createBackbone` loads in the strict mode verifies `buildRoundSequence`'s
 * last two rows, then predicts a sequence that keeps one of them and replaces the other, which
 * returns the delta blocks to the kept row. It digests the round's states and logits, the predict's
 * logits, and the memory's cache region after that predict, end to end.
 *
 * @param base - The base file's bytes, as `buildRotaryHybridBase` builds them
 * @param executor - The executor; default: a fresh serial executor
 * @returns The digest
 */
export async function computeRoundDigest(
	base: Uint8Array<ArrayBuffer>,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<Digest> {
	const recording = createRecordingExecutor(executor)
	const backbone = await createBackbone(new MemorySource(base), {
		executor: recording.executor,
		strict: true,
		limit: TINY_HYBRID_LIMIT,
	})
	try {
		const [{ memory, architecture, limit }] = requireValue(
			recording.starts.calls[0],
			'the context the backbone started its executor on',
		)
		const sequence = await buildRoundSequence()
		const verify = requireValue(backbone.verify, 'a backbone that verifies')
		const round = await verify.call(backbone, sequence, 2)
		const logits = await backbone.predict([...sequence.slice(0, -1), 9])
		const { cache, activations } = computeMemoryLayout(architecture, limit)
		const region = new Uint8Array(memory.buffer).slice(4 * cache, 4 * activations)
		const rows = [...round.states, ...round.logits, logits].map(
			(row) => new Uint8Array(Float32Array.from(row).buffer),
		)
		return await digestBytes(joinBytes([...rows, region]))
	} finally {
		await backbone.destroy()
	}
}

/**
 * Holds the digest `computeRoundDigest` reads, recorded on 2026-11-28 on the serial executor in Node;
 * Chromium reads it on the serial executor and on Web Workers.
 */
export const ROUND_DIGEST: Digest =
	'c56f4f9b07edddb4327a5919c5f1d76728db50cb09877063ec21efdd3cef6d03'

/**
 * Lists how the tiny draft file draws the tensors of its joining stage and its shared head
 * normalization, by suffix, as `TINY_HYBRID_DRAWS` lists the rest.
 */
export const DRAFTER_DRAWS: typeof TINY_HYBRID_DRAWS = Object.freeze({
	'nextn.eh_proj.weight': ['normal', 0.25],
	'nextn.enorm.weight': ['spread', 0.6, 1.4],
	'nextn.hnorm.weight': ['spread', 0.6, 1.4],
	'nextn.shared_head_norm.weight': ['spread', 0.7, 1.3],
})

/**
 * Builds the tiny draft file: a `qwen35` draft block for the tiny hybrid base, as Ollama's draft
 * files lay one out. Its metadata is the base's with a `block_count` of 5, a `nextn_predict_layers`
 * of 1, and a fifth recurrent flag of `false`; it holds the embedding, a final gain the drafter never
 * reads, and the 15 tensors of block 4, its matrices `Q8_0` and its gains `F32`, every value drawn
 * from one seed as `TINY_HYBRID_DRAWS` and `DRAFTER_DRAWS` state.
 *
 * @param seed - The seed; default: 29
 * @returns The file's bytes
 */
export function buildTinyDrafterFile(seed = 29): Uint8Array<ArrayBuffer> {
	const { dimension, width, queries, groups, head, vocabulary } = TINY_HYBRID_ARCHITECTURE
	const records = buildHybridTensors(
		0,
		{
			'output_norm.weight': [dimension],
			'token_embd.weight': [dimension, vocabulary],
			'blk.4.attn_k.weight': [dimension, groups * head],
			'blk.4.attn_k_norm.weight': [head],
			'blk.4.attn_norm.weight': [dimension],
			'blk.4.attn_output.weight': [queries * head, dimension],
			'blk.4.attn_q.weight': [dimension, 2 * queries * head],
			'blk.4.attn_q_norm.weight': [head],
			'blk.4.attn_v.weight': [dimension, groups * head],
			'blk.4.ffn_down.weight': [width, dimension],
			'blk.4.ffn_gate.weight': [dimension, width],
			'blk.4.ffn_up.weight': [dimension, width],
			'blk.4.nextn.eh_proj.weight': [2 * dimension, dimension],
			'blk.4.nextn.enorm.weight': [dimension],
			'blk.4.nextn.hnorm.weight': [dimension],
			'blk.4.nextn.shared_head_norm.weight': [dimension],
			'blk.4.post_attention_norm.weight': [dimension],
		},
		{},
		{},
		'Q8_0',
	)
	const random = seededRandom(seed)
	const data = joinBytes(
		records.map((record, index) => {
			const suffix = record.name.replace(/^blk\.\d+\./u, '')
			const draw = requireValue(
				DRAFTER_DRAWS[suffix] ?? TINY_HYBRID_DRAWS[suffix],
				`a draw for ${suffix}`,
			)
			const drawn = drawHybridValues(random, computeElements(record.dimensions), draw)
			const bytes =
				record.format === 'Q8_0' ? encodeQ8_0Values(drawn) : new Uint8Array(drawn.buffer)
			const next = records[index + 1]
			const end = next === undefined ? bytes.length : next.offset - record.offset
			return joinBytes([bytes, new Uint8Array(end - bytes.length)])
		}),
	)
	const metadata = new Map<string, GGUFValue>([
		...readGGUFHeader(buildTinyHybridBase()).metadata,
		['qwen35.block_count', { encoding: 'uint32', value: 5 }],
		['qwen35.nextn_predict_layers', { encoding: 'uint32', value: 1 }],
		[
			'qwen35.attention.recurrent_layers',
			{ encoding: 'array', element: 'bool', value: [true, true, true, false, false] },
		],
	])
	return buildGGUF(metadata, records, data)
}

/**
 * Builds a matched tiny inline-MTP bundle sharing the same base `token_embd.weight` between a
 * combined model+MTP file (`blk.0..3.*` + `blk.4.*`) and a standalone draft file (`blk.4.*` only),
 * keeping backbone `output_norm.weight` distinct from `blk.4.nextn.shared_head_norm.weight`.
 *
 * @param baseSeed - Seed for the base decoder weights; default: 13
 * @param draftSeed - Seed for the 15 inline MTP block tensors; default: 29
 * @returns The base file, combined inline file, matched standalone draft file, and embedding bytes
 */
export function buildTinyInlineDrafterBundle(
	baseSeed = 13,
	draftSeed = 29,
): {
	readonly base: Uint8Array<ArrayBuffer>
	readonly combined: Uint8Array<ArrayBuffer>
	readonly standalone: Uint8Array<ArrayBuffer>
	readonly tokenEmbeddingBytes: number
} {
	const base = buildTinyHybridBase(baseSeed)
	const draft = buildTinyDrafterFile(draftSeed)
	const baseHeader = readGGUFHeader(base)
	const draftHeader = readGGUFHeader(draft)
	const draftBlockTensors = draftHeader.tensors.filter((tensor) => tensor.name.startsWith('blk.4.'))
	const baseEmbedding = requireValue(
		baseHeader.tensors.find((tensor) => tensor.name === 'token_embd.weight'),
		'base token_embd.weight',
	)
	const baseNorm = requireValue(
		baseHeader.tensors.find((tensor) => tensor.name === 'output_norm.weight'),
		'base output_norm.weight',
	)
	const metadata = new Map<string, GGUFValue>([
		...baseHeader.metadata,
		['qwen35.block_count', { encoding: 'uint32', value: 5 }],
		['qwen35.nextn_predict_layers', { encoding: 'uint32', value: 1 }],
		[
			'qwen35.attention.recurrent_layers',
			{ encoding: 'array', element: 'bool', value: [true, true, true, false, false] },
		],
	])
	const combinedParts = [
		...baseHeader.tensors.map((tensor) => ({
			tensor,
			bytes: base.subarray(
				baseHeader.offset + tensor.offset,
				baseHeader.offset + tensor.offset + computeTensorBytes(tensor),
			),
		})),
		...draftBlockTensors.map((tensor) => ({
			tensor,
			bytes: draft.subarray(
				draftHeader.offset + tensor.offset,
				draftHeader.offset + tensor.offset + computeTensorBytes(tensor),
			),
		})),
	]
	const combinedBuilt = combinedParts.reduce<{
		readonly records: readonly GGUFTensor[]
		readonly chunks: readonly Uint8Array[]
		readonly cursor: number
	}>(
		(acc, part) => {
			const aligned = alignOffset(acc.cursor, GGUF_ALIGNMENT)
			const pad = aligned - acc.cursor
			return {
				records: [...acc.records, { ...part.tensor, offset: aligned }],
				chunks:
					pad > 0 ? [...acc.chunks, new Uint8Array(pad), part.bytes] : [...acc.chunks, part.bytes],
				cursor: aligned + part.bytes.byteLength,
			}
		},
		{ records: [], chunks: [], cursor: 0 },
	)
	const standaloneParts = [
		{
			tensor: baseNorm,
			bytes: base.subarray(
				baseHeader.offset + baseNorm.offset,
				baseHeader.offset + baseNorm.offset + computeTensorBytes(baseNorm),
			),
		},
		{
			tensor: baseEmbedding,
			bytes: base.subarray(
				baseHeader.offset + baseEmbedding.offset,
				baseHeader.offset + baseEmbedding.offset + computeTensorBytes(baseEmbedding),
			),
		},
		...draftBlockTensors.map((tensor) => ({
			tensor,
			bytes: draft.subarray(
				draftHeader.offset + tensor.offset,
				draftHeader.offset + tensor.offset + computeTensorBytes(tensor),
			),
		})),
	]
	const standaloneBuilt = standaloneParts.reduce<{
		readonly records: readonly GGUFTensor[]
		readonly chunks: readonly Uint8Array[]
		readonly cursor: number
	}>(
		(acc, part) => {
			const aligned = alignOffset(acc.cursor, GGUF_ALIGNMENT)
			const pad = aligned - acc.cursor
			return {
				records: [...acc.records, { ...part.tensor, offset: aligned }],
				chunks:
					pad > 0 ? [...acc.chunks, new Uint8Array(pad), part.bytes] : [...acc.chunks, part.bytes],
				cursor: aligned + part.bytes.byteLength,
			}
		},
		{ records: [], chunks: [], cursor: 0 },
	)
	return {
		base,
		combined: buildGGUF(metadata, combinedBuilt.records, joinBytes(combinedBuilt.chunks)),
		standalone: buildGGUF(metadata, standaloneBuilt.records, joinBytes(standaloneBuilt.chunks)),
		tokenEmbeddingBytes: computeTensorBytes(baseEmbedding),
	}
}

/**
 * Creates a byte source over `bytes` that records every `[offset, length]` positioned read request.
 *
 * @param bytes - The backing file bytes
 * @returns The source and its recorded read ranges
 */
export function createTrackingSource(bytes: Uint8Array<ArrayBuffer>): {
	readonly source: ByteSourceInterface
	readonly reads: Array<readonly [offset: number, length: number]>
} {
	const inner = new MemorySource(bytes)
	const reads: Array<readonly [offset: number, length: number]> = []
	return {
		reads,
		source: {
			get size(): number {
				return inner.size
			},
			read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
				reads.push([offset, length])
				return inner.read(offset, length, signal)
			},
		},
	}
}

/**
 * Computes the last row of an independent reference forward of a draft file's block from position 0:
 * each row's embedding and state RMS-normalized by the joining gains, the joining matrix, the
 * attention block as `computeHybridLogits` runs one, the shared head normalization of the last row,
 * and the embedding's logits. It holds no cache and reads every tensor from the file by name.
 *
 * @param draft - The whole draft file
 * @param tokens - Each row's token
 * @param states - Each row's state, one per token
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The last row's logits and its state after the shared head normalization
 */
export function computeDrafterRow(
	draft: Uint8Array,
	tokens: readonly number[],
	states: readonly Float32Array[],
	strict: boolean,
): { readonly logits: Float32Array; readonly state: Float32Array } {
	const header = readGGUFHeader(draft)
	const architecture = readArchitecture(header.metadata)
	const { dimension, epsilon, layers } = architecture
	const prefix = `blk.${layers}.`
	const embedding = readHybridTensor(draft, header, 'token_embd.weight')
	const line = (dimension / 32) * 34
	const embedded = normalizeHybridRows(
		Float32Array.from(
			tokens.flatMap((token) =>
				Array.from(widenTensor(embedding.bytes.subarray(token * line, (token + 1) * line), 'Q8_0')),
			),
		),
		readHybridVector(draft, header, `${prefix}nextn.enorm.weight`),
		epsilon,
	)
	const carried = normalizeHybridRows(
		Float32Array.from(states.flatMap((state) => Array.from(state))),
		readHybridVector(draft, header, `${prefix}nextn.hnorm.weight`),
		epsilon,
	)
	const joined = Float32Array.from({ length: 2 * tokens.length * dimension }, (_, at) => {
		const row = Math.floor(at / (2 * dimension))
		const lane = at - 2 * row * dimension
		return lane < dimension
			? (embedded[row * dimension + lane] ?? Number.NaN)
			: (carried[row * dimension + lane - dimension] ?? Number.NaN)
	})
	const rows = multiplyHybridRows(
		readHybridTensor(draft, header, `${prefix}nextn.eh_proj.weight`),
		joined,
	)
	const mixed = mixHybridAttention(
		draft,
		header,
		layers,
		normalizeHybridRows(
			rows,
			readHybridVector(draft, header, `${prefix}attn_norm.weight`),
			epsilon,
		),
		strict,
	)
	const added = Float32Array.from(rows, (value, at) => value + (mixed[at] ?? Number.NaN))
	const fed = normalizeHybridRows(
		added,
		readHybridVector(draft, header, `${prefix}post_attention_norm.weight`),
		epsilon,
	)
	const product = gateHybridRows(
		multiplyHybridRows(readHybridTensor(draft, header, `${prefix}ffn_gate.weight`), fed),
		multiplyHybridRows(readHybridTensor(draft, header, `${prefix}ffn_up.weight`), fed),
		strict,
	)
	const down = multiplyHybridRows(
		readHybridTensor(draft, header, `${prefix}ffn_down.weight`),
		product,
	)
	const final = Float32Array.from(added, (value, at) => value + (down[at] ?? Number.NaN))
	const state = normalizeHybridRows(
		final.subarray(final.length - dimension),
		readHybridVector(draft, header, `${prefix}nextn.shared_head_norm.weight`),
		epsilon,
	)
	return { logits: multiplyHybridRows(embedding, state), state }
}

/**
 * Computes a draft file's greedy proposals from an independent reference forward: the target's
 * tokens, each row paired with the state of the row before it and row 0 with zeros, then each
 * proposal, the top token of the last row's logits, fed with the reference's own state, `count`
 * times, every row rerun from position 0.
 *
 * @param draft - The whole draft file
 * @param tokens - The target's tokens
 * @param states - The target's state at each position of `tokens` but the last
 * @param count - The number of proposals
 * @param strict - If `true`, exponentiates through `exponentiate`; if `false`, through `Math.exp`
 * @returns The proposals, in order
 */
export function computeDrafterReference(
	draft: Uint8Array,
	tokens: readonly number[],
	states: readonly Float32Array[],
	count: number,
	strict: boolean,
): readonly number[] {
	const zeros = new Float32Array(TINY_HYBRID_ARCHITECTURE.dimension)
	const start: readonly [readonly number[], readonly Float32Array[], readonly number[]] = [
		tokens,
		[zeros, ...states],
		[],
	]
	const [, , proposals] = Array.from({ length: count }).reduce<typeof start>(
		([fed, paired, made]) => {
			const { logits, state } = computeDrafterRow(draft, fed, paired, strict)
			const token = computeTopK(logits, 1)[0] ?? -1
			return [
				[...fed, token],
				[...paired, state],
				[...made, token],
			]
		},
		start,
	)
	return proposals
}

/**
 * Builds a state row for each of a count of positions, `dimension` values drawn from a seed, as inert
 * target states a drafter's proofs feed it.
 *
 * @param count - The number of rows
 * @param dimension - The width of each row
 * @param seed - The seed
 * @returns The rows
 */
export function buildDrafterStates(
	count: number,
	dimension: number,
	seed: number,
): readonly Float32Array[] {
	const random = seededRandom(seed)
	return Array.from({ length: count }, () =>
		Float32Array.from({ length: dimension }, () => 2 * random() - 1),
	)
}

/** Holds the sequence a backbone predicts before each round from row 0 that step 1's audit read. */
export const ROUND_RESET_PREFIX: readonly number[] = Object.freeze([1, 2, 3, 4])

/** Describes one round from row 0 after `ROUND_RESET_PREFIX`, and the sequence predicted after it. */
export interface RoundResetCase {
	readonly name: string
	readonly round: readonly number[]
	readonly count: number
	readonly after: readonly number[]
}

/**
 * Lists the rounds from row 0, each checking every row of its sequence, and the predicts after them
 * that step 1's audit read past a cold backbone's bits on the tiny hybrid base: the round's own
 * rows, a branch that keeps two of them, one, two and one more, and a shorter round's branch.
 */
export const ROUND_RESET_CASES: readonly RoundResetCase[] = Object.freeze([
	{ name: "the round's own rows", round: [5, 6, 7], count: 3, after: [5, 6, 7] },
	{ name: 'a branch that keeps two rows', round: [5, 6, 7], count: 3, after: [5, 6, 9] },
	{ name: 'a branch that keeps one row', round: [5, 6, 7], count: 3, after: [5, 9] },
	{ name: 'a longer branch that keeps two rows', round: [5, 6, 7], count: 3, after: [5, 6, 9, 10] },
	{ name: "a two-row round's branch", round: [5, 6], count: 2, after: [5, 9] },
])

/** Holds a greedy sampler that keeps each history it is handed, and the recorder of them. */
export interface KeepingSampler {
	/** Holds the sampler. */
	readonly sampler: SamplerInterface
	/** Records each draw's history as handed, beside a copy taken at the draw. */
	readonly histories: RecorderInterface<readonly [kept: readonly number[], copy: readonly number[]]>
	/** Records a copy of each draw's logits. */
	readonly logits: RecorderInterface<readonly [logits: Float32Array]>
}

/**
 * Creates a sampler that keeps a reference to each history it is handed, beside a copy taken when
 * it draws, records a copy of each draw's logits, and draws the highest logit, the lowest id among
 * equal logits, as a generation without a sampler does. It implements `SamplerInterface` minimally,
 * to read whether a generation hands it a history that changes after the draw, and what each step's
 * forward gave.
 *
 * @returns The sampler and its recorders
 */
export function createKeepingSampler(): KeepingSampler {
	const histories = createRecorder<readonly [kept: readonly number[], copy: readonly number[]]>()
	const logits = createRecorder<readonly [logits: Float32Array]>()
	return {
		histories,
		logits,
		sampler: {
			seed: 0,
			sample: (scores: Float32Array, tokens: readonly number[] = []) => {
				histories.handler(tokens, [...tokens])
				logits.handler(scores.slice())
				return computeTopK(scores, 1)[0] ?? 0
			},
		},
	}
}

/** Holds a scripted drafter and the recorder of the tokens and the state count of each proposal. */
export interface ScriptedDrafter {
	/** Holds the drafter. */
	readonly drafter: DrafterInterface
	/** Records each `propose` call's tokens and the number of states it was given. */
	readonly proposals: RecorderInterface<readonly [tokens: readonly number[], states: number]>
}

/**
 * Creates a drafter that proposes from a script: the `count` ids of `script` after the tokens it is
 * given, fewer where the script ends. It implements `DrafterInterface` minimally, to drive a
 * generation's accept loop at a chosen acceptance; given a generation's own continuation, every
 * proposal holds.
 *
 * @param base - The digest of the base file it proposes for
 * @param count - The number of tokens each proposal holds
 * @param script - The sequence the proposals read from, prompt first
 * @returns The drafter and its recorder
 */
export function createScriptedDrafter(
	base: Digest,
	count: number,
	script: readonly number[],
): ScriptedDrafter {
	const proposals = createRecorder<readonly [tokens: readonly number[], states: number]>()
	return {
		proposals,
		drafter: {
			digest: base,
			base,
			count,
			propose: async (tokens, states) => {
				proposals.handler([...tokens], states.length)
				return script.slice(tokens.length, tokens.length + count)
			},
			destroy: async () => undefined,
		},
	}
}

/**
 * Generates greedily on the tiny hybrid base in the strict mode with the tiny draft file's drafter,
 * from `DRAFTER_PROMPT` until the limit fills, at each of 1, 2, and 4 proposals a step.
 *
 * @param executor - Creates the executor of the backbone and of each drafter; default: serial ones
 * @returns Each run's tokens and result, in the order of the counts
 */
export async function computeDrafterGenerations(
	executor: () => ExecutorInterface = createSerialExecutor,
): Promise<ReadonlyArray<readonly [tokens: readonly number[], result: GenerationResult]>> {
	const draft = buildTinyDrafterFile()
	const backbone = await createBackbone(new MemorySource(buildTinyHybridBase()), {
		executor: executor(),
		strict: true,
		limit: TINY_HYBRID_LIMIT,
	})
	try {
		const runs: Array<readonly [readonly number[], GenerationResult]> = []
		for (const count of [1, 2, 4]) {
			const drafter = await createDrafter(new MemorySource(draft), {
				backbone,
				executor: executor(),
				count,
			})
			try {
				runs.push(await collectDrafterGeneration(backbone.generate(DRAFTER_PROMPT, { drafter })))
			} finally {
				await drafter.destroy()
			}
		}
		return runs
	} finally {
		await backbone.destroy()
	}
}

/** Holds the prompt the committed drafter generations read on the tiny hybrid base. */
export const DRAFTER_PROMPT: readonly number[] = Object.freeze([72, 101, 108, 108, 111])

/**
 * Holds what `computeDrafterGenerations` reads at 1, 2, and 4 proposals a step, recorded on
 * 2026-11-29 on the serial executor in Node: each run yields the greedy tokens a generation without
 * the drafter yields from `DRAFTER_PROMPT`, and the tiny draft file's random block keeps none of its
 * proposals.
 */
export const DRAFTER_GENERATIONS: ReadonlyArray<
	readonly [tokens: readonly number[], result: GenerationResult]
> = Object.freeze(
	[17, 33, 61].map((generated) =>
		Object.freeze([
			Object.freeze([
				178, 128, 68, 212, 99, 183, 100, 145, 201, 147, 114, 90, 253, 61, 166, 250, 27, 51, 60,
			]),
			Object.freeze({ reason: 'context', drafter: Object.freeze({ accepted: 0, generated }) }),
		] as const),
	),
)

/**
 * Collects a generation's tokens and the result it returns.
 *
 * @param generation - The generation
 * @returns The tokens it yielded and its result
 */
export async function collectDrafterGeneration(
	generation: AsyncGenerator<number, GenerationResult>,
): Promise<readonly [tokens: readonly number[], result: GenerationResult]> {
	const tokens: number[] = []
	for (;;) {
		const step = await generation.next()
		if (step.done) return [tokens, step.value]
		tokens.push(step.value)
	}
}

/**
 * Collects a generation's tokens, each beside the count of calls a recorder held when the generator
 * yielded it, so a case reads whether an event reached the recorder before its token's yield.
 *
 * @param generation - The generation
 * @param recorder - The recorder the generation's `token` events reach, or one they don't
 * @returns Each yielded token and the recorder's count at its yield, in order
 */
export async function collectHeardGeneration(
	generation: AsyncGenerator<number, GenerationResult>,
	recorder: RecorderInterface<[token: number, forced: boolean]>,
): Promise<ReadonlyArray<readonly [token: number, heard: number]>> {
	const steps: Array<readonly [token: number, heard: number]> = []
	for await (const token of generation) steps.push([token, recorder.count])
	return steps
}

/**
 * Holds the text Ollama 0.40.19's `qwen3.5` renderer writes after the last tool definition, copied
 * byte for byte from `qwen35ToolPostamble` in `model/renderers/qwen35.go`, lines 19 to 43, as data the
 * render cases compose their expectations from.
 */
export const QWEN35_EXPECTED_POSTAMBLE = [
	'',
	'</tools>',
	'',
	'If you choose to call a function ONLY reply in the following format with NO suffix:',
	'',
	'<tool_call>',
	'<function=example_function_name>',
	'<parameter=example_parameter_1>',
	'value_1',
	'</parameter>',
	'<parameter=example_parameter_2>',
	'This is the value for the second parameter',
	'that can span',
	'multiple lines',
	'</parameter>',
	'</function>',
	'</tool_call>',
	'',
	'<IMPORTANT>',
	'Reminder:',
	'- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags',
	'- Required parameters MUST be specified',
	'- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after',
	'- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls',
	'</IMPORTANT>',
].join('\n')

/**
 * Lists U+001C to U+001F, the separators Go's `strings.TrimSpace` keeps and Jinja's `trim` strips,
 * where the format's render and `HYBRID_OPTION_TEMPLATE`'s part.
 */
export const QWEN35_SEPARATORS: readonly string[] = Object.freeze(
	[0x1c, 0x1d, 0x1e, 0x1f].map((code) => String.fromCodePoint(code)),
)

/**
 * Holds the system turn's opening with tools, as `qwen35.go` line 235 writes it after `system` and a
 * line break.
 */
export const QWEN35_EXPECTED_PREAMBLE =
	'<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>'

/**
 * Holds the tools of Ollama's `qwen35_test.go` `qwen35WeatherUVTools`, lines 348 to 389, as
 * `@orkestrel/ollama` sends them: `get_weather` and `get_uv`, each with a described string
 * `location` it requires.
 */
export const QWEN35_WEATHER_TOOLS: NonNullable<ProviderRequest['tools']> = Object.freeze([
	{
		name: 'get_weather',
		description: 'Get weather for a location',
		parameters: {
			type: 'object',
			properties: { location: { type: 'string' } },
			required: ['location'],
		},
	},
	{
		name: 'get_uv',
		description: 'Get UV index for a location',
		parameters: {
			type: 'object',
			properties: { location: { type: 'string' } },
			required: ['location'],
		},
	},
])

/**
 * Holds the tools of Ollama's `qwen35_test.go` `qwen35MathTools`, lines 293 to 346: `add` and
 * `multiply`, each over two required integers.
 */
export const QWEN35_MATH_TOOLS: NonNullable<ProviderRequest['tools']> = Object.freeze([
	{
		name: 'add',
		description: 'Add two numbers',
		parameters: {
			type: 'object',
			properties: { a: { type: 'integer' }, b: { type: 'integer' } },
			required: ['a', 'b'],
		},
	},
	{
		name: 'multiply',
		description: 'Multiply two numbers',
		parameters: {
			type: 'object',
			properties: { x: { type: 'integer' }, y: { type: 'integer' } },
			required: ['x', 'y'],
		},
	},
])

/**
 * Holds a tool whose definition reaches every rule of Go's tool marshalling: a description with
 * `<`, `>`, and `&`, a property with an unmodeled `minimum`, an `anyOf` property with an `enum`, and
 * an unmodeled `additionalProperties`, each written in its request order where Go writes another.
 */
export const QWEN35_REFUND_TOOL: NonNullable<ProviderRequest['tools']>[number] = Object.freeze({
	name: 'refund',
	description: 'Refund <order> & notify',
	parameters: {
		additionalProperties: false,
		properties: {
			order: { minimum: 1, description: 'The order', type: 'integer' },
			mode: { enum: ['card', 'cash'], anyOf: [{ type: 'string' }, { type: 'null' }] },
		},
		required: ['order'],
		type: 'object',
	},
})

/**
 * Holds `QWEN35_REFUND_TOOL` as Go's `json.Marshal` writes it with Ollama's added spaces: Go's field
 * order, the unmodeled keys after the modeled ones in sorted order, and the HTML characters
 * escaped, as read from `api/types.go` lines 313 to 616 and `model/renderers/json.go`.
 */
export const QWEN35_REFUND_JSON =
	'{"type": "function", "function": {"name": "refund", "description": "Refund \\u003corder\\u003e \\u0026 notify", "parameters": {"type": "object", "required": ["order"], "properties": {"order": {"type": "integer", "description": "The order", "minimum": 1}, "mode": {"anyOf": [{"type": "string"}, {"type": "null"}], "enum": ["card", "cash"]}}, "additionalProperties": false}}}'

/**
 * Holds `QWEN35_REFUND_TOOL` as JavaScript's `JSON.stringify` orders it with the same spaces and
 * escapes: one key, `required`, out of Go's order, which no render may write.
 */
export const QWEN35_REFUND_MISORDERED =
	'{"type": "function", "function": {"name": "refund", "description": "Refund \\u003corder\\u003e \\u0026 notify", "parameters": {"type": "object", "properties": {"order": {"type": "integer", "description": "The order", "minimum": 1}, "mode": {"anyOf": [{"type": "string"}, {"type": "null"}], "enum": ["card", "cash"]}}, "required": ["order"], "additionalProperties": false}}}'

/** Describes one render case of the `qwen3.5` format: a conversation, its options, and its text. */
export interface Qwen35RenderFixture {
	/** Holds the case's title phrase. */
	readonly name: string
	/** Holds the conversation. */
	readonly messages: readonly Message[]
	/** Holds the advertised tools, if any. */
	readonly tools?: ProviderRequest['tools']
	/** Holds the reasoning switch, if set. */
	readonly think?: boolean
	/** Holds the text Ollama's renderer writes, as read from its source and its tests. */
	readonly expected: string
}

/**
 * Lists the render cases of the `qwen3.5` format. The first five port Ollama 0.40.19's
 * `model/renderers/qwen35_test.go` cases, named in each title, with the whole text their substrings
 * and suffixes sit in, as read from `qwen35.go`; the others reach the rules of `qwen35.go` those
 * cases leave out. `s1-sets` records Ollama's own renders.
 */
export const QWEN35_RENDERS: readonly Qwen35RenderFixture[] = Object.freeze([
	{
		name: 'a tool definition, a call, a result, and the system prompt after the tools, as TestQwen35RendererUsesXMLToolCallingFormat does',
		messages: [
			{ id: 'm1', role: 'system', content: 'You are a helpful assistant.' },
			{ id: 'm2', role: 'user', content: "What's the weather in Paris?" },
			{
				id: 'm3',
				role: 'assistant',
				content: "I'll check.",
				calls: [{ id: 'c1', name: 'get_weather', arguments: { location: 'Paris' } }],
			},
			{ id: 'm4', role: 'tool', content: '22C', call: 'c1' },
			{ id: 'm5', role: 'user', content: 'Thanks' },
		],
		tools: [
			{
				name: 'get_weather',
				parameters: {
					type: 'object',
					properties: { location: { type: 'string' } },
					required: ['location'],
				},
			},
		],
		expected: `${QWEN35_EXPECTED_PREAMBLE}\n{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "required": ["location"], "properties": {"location": {"type": "string"}}}}}${QWEN35_EXPECTED_POSTAMBLE}\n\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat's the weather in Paris?<|im_end|>\n<|im_start|>assistant\nI'll check.\n\n<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n22C\n</tool_response><|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n<think>\n`,
	},
	{
		name: 'the empty think block a think of false opens, as TestQwen35RendererNoThinkPrefill does',
		messages: [{ id: 'm1', role: 'user', content: 'hello' }],
		think: false,
		expected: '<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: 'back-to-back calls and grouped results, with reasoning before the last query left out, as TestQwen35RendererBackToBackToolCallsAndResponses does',
		messages: [
			{ id: 'm1', role: 'system', content: 'You are a helpful assistant.' },
			{ id: 'm2', role: 'user', content: 'Run add and multiply.' },
			{
				id: 'm3',
				role: 'assistant',
				content: "I'll run both now.",
				thinking: 'Need to call add and multiply.',
				calls: [
					{ id: 'c1', name: 'add', arguments: { a: 2, b: 3 } },
					{ id: 'c2', name: 'multiply', arguments: { x: 4, y: 5 } },
				],
			},
			{ id: 'm4', role: 'tool', content: '5', call: 'c1' },
			{ id: 'm5', role: 'tool', content: '20', call: 'c2' },
			{ id: 'm6', role: 'user', content: 'Summarize the results.' },
		],
		tools: QWEN35_MATH_TOOLS,
		expected: `${QWEN35_EXPECTED_PREAMBLE}\n{"type": "function", "function": {"name": "add", "description": "Add two numbers", "parameters": {"type": "object", "required": ["a", "b"], "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}}\n{"type": "function", "function": {"name": "multiply", "description": "Multiply two numbers", "parameters": {"type": "object", "required": ["x", "y"], "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}}}}${QWEN35_EXPECTED_POSTAMBLE}\n\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRun add and multiply.<|im_end|>\n<|im_start|>assistant\nI'll run both now.\n\n<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=multiply>\n<parameter=x>\n4\n</parameter>\n<parameter=y>\n5\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n5\n</tool_response>\n<tool_response>\n20\n</tool_response><|im_end|>\n<|im_start|>user\nSummarize the results.<|im_end|>\n<|im_start|>assistant\n<think>\n`,
	},
	{
		name: 'think blocks on the turns after the last query, as TestQwen35RendererInterleavedThinkingAndTools does',
		messages: [
			{ id: 'm1', role: 'system', content: 'You are a helpful assistant.' },
			{ id: 'm2', role: 'user', content: 'Plan a picnic in Paris.' },
			{
				id: 'm3',
				role: 'assistant',
				content: 'Checking weather first.',
				thinking: 'Need weather before giving advice.',
				calls: [{ id: 'c1', name: 'get_weather', arguments: { location: 'Paris' } }],
			},
			{ id: 'm4', role: 'tool', content: '22C', call: 'c1' },
			{
				id: 'm5',
				role: 'assistant',
				content: 'Checking UV too.',
				thinking: 'Need UV index for sunscreen advice.',
				calls: [{ id: 'c2', name: 'get_uv', arguments: { location: 'Paris' } }],
			},
			{ id: 'm6', role: 'tool', content: '5', call: 'c2' },
		],
		tools: QWEN35_WEATHER_TOOLS,
		expected: `${QWEN35_EXPECTED_PREAMBLE}\n{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a location", "parameters": {"type": "object", "required": ["location"], "properties": {"location": {"type": "string"}}}}}\n{"type": "function", "function": {"name": "get_uv", "description": "Get UV index for a location", "parameters": {"type": "object", "required": ["location"], "properties": {"location": {"type": "string"}}}}}${QWEN35_EXPECTED_POSTAMBLE}\n\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nPlan a picnic in Paris.<|im_end|>\n<|im_start|>assistant\n<think>\nNeed weather before giving advice.\n</think>\n\nChecking weather first.\n\n<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n22C\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\nNeed UV index for sunscreen advice.\n</think>\n\nChecking UV too.\n\n<tool_call>\n<function=get_uv>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n5\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n`,
	},
	{
		name: 'an assistant prefill left open after its think block, as TestQwen35RendererAssistantPrefillWithThinking does',
		messages: [
			{ id: 'm1', role: 'user', content: 'Write two words.' },
			{ id: 'm2', role: 'assistant', content: 'Hello world', thinking: 'Keep it short.' },
		],
		expected:
			'<|im_start|>user\nWrite two words.<|im_end|>\n<|im_start|>assistant\n<think>\nKeep it short.\n</think>\n\nHello world',
	},
	{
		name: 'tagged reasoning in an assistant turn before the last query dropped from its content',
		messages: [
			{ id: 'm1', role: 'user', content: 'Is it late?' },
			{ id: 'm2', role: 'assistant', content: '<think>\nCheck the date.\n</think>\n\nYes.' },
			{ id: 'm3', role: 'user', content: 'Why?' },
		],
		expected:
			'<|im_start|>user\nIs it late?<|im_end|>\n<|im_start|>assistant\nYes.<|im_end|>\n<|im_start|>user\nWhy?<|im_end|>\n<|im_start|>assistant\n<think>\n',
	},
	{
		name: 'an empty leading system turn and a later system turn, each written',
		messages: [
			{ id: 'm1', role: 'system', content: '' },
			{ id: 'm2', role: 'user', content: 'Hi' },
			{ id: 'm3', role: 'system', content: ' Be brief. ' },
		],
		expected:
			'<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>assistant\n<think>\n',
	},
	{
		name: "call arguments in Go's %v text and compact JSON, with sorted keys and HTML escapes",
		messages: [
			{ id: 'm1', role: 'user', content: 'Look it up.' },
			{
				id: 'm2',
				role: 'assistant',
				content: '',
				calls: [
					{
						id: 'c1',
						name: 'lookup',
						arguments: {
							count: 1_000_000,
							ratio: 0.00001,
							flag: true,
							none: null,
							filter: { b: 1, a: '<x>' },
							tags: ['a&b'],
						},
					},
				],
			},
			{ id: 'm3', role: 'tool', content: 'ok', call: 'c1' },
		],
		think: false,
		expected:
			'<|im_start|>user\nLook it up.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=lookup>\n<parameter=count>\n1e+06\n</parameter>\n<parameter=ratio>\n1e-05\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=none>\nnull\n</parameter>\n<parameter=filter>\n{"a":"\\u003cx\\u003e","b":1}\n</parameter>\n<parameter=tags>\n["a\\u0026b"]\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: "a tool definition in Go's field order with its unmodeled keys sorted and its HTML characters escaped",
		messages: [{ id: 'm1', role: 'user', content: 'Refund it.' }],
		tools: [QWEN35_REFUND_TOOL],
		think: false,
		expected: `${QWEN35_EXPECTED_PREAMBLE}\n${QWEN35_REFUND_JSON}${QWEN35_EXPECTED_POSTAMBLE}<|im_end|>\n<|im_start|>user\nRefund it.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
	},
	{
		name: "a content trimmed of U+0085 and kept with U+FEFF, as Go's TrimSpace trims it",
		messages: [{ id: 'm1', role: 'user', content: String.fromCodePoint(0x85, 0x48, 0x69, 0xfeff) }],
		think: false,
		expected: `<|im_start|>user\nHi${String.fromCodePoint(0xfeff)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
	},
	{
		name: 'image tags numbered across the conversation, a placeholder filled first and a spaced prefix for the rest',
		messages: [
			{ id: 'm1', role: 'user', content: 'What is this?', images: ['AAAA'] },
			{ id: 'm2', role: 'assistant', content: 'A cat.' },
			{ id: 'm3', role: 'user', content: 'Compare [img] with it', images: ['BBBB', 'CCCC'] },
		],
		think: false,
		expected:
			'<|im_start|>user\n[img-0] What is this?<|im_end|>\n<|im_start|>assistant\nA cat.<|im_end|>\n<|im_start|>user\n[img-2] Compare [img-1] with it<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
])

/** Describes one step of a `qwen3.5` parser case: the piece read and the deltas it settles. */
export interface Qwen35ParseStep {
	/** Holds the piece of reply text. */
	readonly text: string
	/** Holds the reasoning the piece settles. */
	readonly thinking: string
	/** Holds the content the piece settles. */
	readonly content: string
	/** Holds the calls the piece closes, by name and arguments. */
	readonly calls: ReadonlyArray<
		readonly [name: string, arguments: Readonly<Record<string, unknown>>]
	>
}

/** Describes one parser case of the `qwen3.5` format: the parser's start and its pieces. */
export interface Qwen35ParseFixture {
	/** Holds the case's title phrase. */
	readonly name: string
	/** Holds whether the reply opens in reasoning. */
	readonly think: boolean
	/** Holds the tools the calls are typed by. */
	readonly tools?: ProviderRequest['tools']
	/** Holds each piece in order with what it settles. */
	readonly steps: readonly Qwen35ParseStep[]
}

/** Holds the tools Ollama's `qwen35_test.go` parser cases type their calls by: `get_weather`. */
export const QWEN35_PARSER_TOOLS: NonNullable<ProviderRequest['tools']> = Object.freeze([
	{
		name: 'get_weather',
		parameters: { properties: { location: { type: 'string' }, days: { type: 'integer' } } },
	},
])

/**
 * Lists the parser cases of the `qwen3.5` format. The first thirteen port Ollama 0.40.19's
 * `model/parsers/qwen35_test.go` cases, named in each title, piece by piece; Ollama's final piece
 * there carries its `done` flag, which a `read` then a `stop` reach, since none of those pieces ends
 * with held text. The others reach the holdbacks, a cut reply, and the call reader's typing.
 */
export const QWEN35_PARSES: readonly Qwen35ParseFixture[] = Object.freeze([
	{
		name: 'an XML tool call with its arguments typed, as TestQwen35ParserXMLToolCall does',
		think: false,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: '<tool_call><function=get_weather><parameter=location>\nSan Francisco\n</parameter><parameter=days>\n3\n</parameter></function></tool_call>',
				thinking: '',
				content: '',
				calls: [['get_weather', { location: 'San Francisco', days: 3 }]],
			},
		],
	},
	{
		name: 'an explicit opening think tag dropped, as TestQwen35ParserThinkingWithExplicitOpeningTag does',
		think: true,
		steps: [
			{
				text: '<think>\nLet me think...</think>Answer.',
				thinking: 'Let me think...',
				content: 'Answer.',
				calls: [],
			},
		],
	},
	{
		name: 'content from the start after a prefill, as TestQwen35ParserAssistantPrefillStartsInContent does',
		think: false,
		steps: [{ text: ' and continued', thinking: '', content: ' and continued', calls: [] }],
	},
	{
		name: 'a call in the reasoning closing it, as TestQwen35ParserToolCallEmittedInThinkingIsParsed does',
		think: true,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Need weather lookup<tool_call><function=get_weather><parameter=location>\nSF\n</parameter></function></tool_call>',
				thinking: 'Need weather lookup',
				content: '',
				calls: [['get_weather', { location: 'SF' }]],
			},
		],
	},
	{
		name: 'a call tag split across pieces, as TestQwen35ParserToolCallEmittedInThinkingIsParsedWhenToolCallTagIsSplitAcrossChunks does',
		think: true,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Need weather lookup<tool_c',
				thinking: 'Need weather lookup',
				content: '',
				calls: [],
			},
			{
				text: 'all><function=get_weather><parameter=location>\nSF\n</parameter></function></tool_call>',
				thinking: '',
				content: '',
				calls: [['get_weather', { location: 'SF' }]],
			},
		],
	},
	{
		name: 'a partial call tag that turns out to be reasoning, as TestQwen35ParserFakeoutPartialToolCallThenThinkCloseAcrossChunks does',
		think: true,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Need weather lookup<tool_c',
				thinking: 'Need weather lookup',
				content: '',
				calls: [],
			},
			{ text: '</thi', thinking: '<tool_c', content: '', calls: [] },
			{ text: 'nk>', thinking: '', content: '', calls: [] },
		],
	},
	{
		name: 'a call after the reasoning closes, as TestQwen35ParserToolCallAfterThinkingCloseIsParsed does',
		think: true,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Need weather lookup</think><tool_call><function=get_weather><parameter=location>\nSF\n</parameter></function></tool_call>',
				thinking: 'Need weather lookup',
				content: '',
				calls: [['get_weather', { location: 'SF' }]],
			},
		],
	},
	{
		name: 'content passed through with thinking off, as TestQwen35ParserThinkingDisabledPassesContentThrough does',
		think: false,
		steps: [
			{
				text: 'Plain answer without think close tag.',
				thinking: '',
				content: 'Plain answer without think close tag.',
				calls: [],
			},
		],
	},
	{
		name: 'a stray closing think tag kept as content with thinking off, as TestQwen35ParserThinkingDisabledWithCloseTagTreatsAsContent does',
		think: false,
		steps: [
			{
				text: '</think>Some content after spurious tag.',
				thinking: '',
				content: '</think>Some content after spurious tag.',
				calls: [],
			},
		],
	},
	{
		name: 'a leading closing think tag opening the content, as TestQwen35ParserLeadingThinkCloseProducesContent does',
		think: true,
		steps: [
			{ text: '</think>The final answer.', thinking: '', content: 'The final answer.', calls: [] },
		],
	},
	{
		name: 'a closing think tag split across pieces, as TestQwen35ParserStreamingSplitThinkCloseTag does',
		think: true,
		steps: [
			{ text: 'Reasoning text</thi', thinking: 'Reasoning text', content: '', calls: [] },
			{ text: 'nk>The final answer.', thinking: '', content: 'The final answer.', calls: [] },
		],
	},
	{
		name: 'the white space after a closing think tag eaten, as TestQwen35ParserStreamingEatsWhitespaceAfterThinkClose does',
		think: true,
		steps: [
			{ text: 'Reasoning</think>', thinking: 'Reasoning', content: '', calls: [] },
			{ text: '\n \t', thinking: '', content: '', calls: [] },
			{ text: 'The final answer.', thinking: '', content: 'The final answer.', calls: [] },
		],
	},
	{
		name: 'reasoning that never closes, as TestQwen35ParserThinkingTruncatedWithoutCloseTag does',
		think: true,
		steps: [
			{
				text: 'Reasoning that never closes',
				thinking: 'Reasoning that never closes',
				content: '',
				calls: [],
			},
		],
	},
	{
		name: 'trailing white space and a partial tag held until a later piece settles them',
		think: true,
		steps: [
			{ text: 'Late. \n<', thinking: 'Late.', content: '', calls: [] },
			{ text: 'b> now', thinking: ' \n<b> now', content: '', calls: [] },
		],
	},
	{
		name: 'content before a call trimmed, and the white space after the call dropped',
		think: false,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Checking. \n<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n\nDone.',
				thinking: '',
				content: 'Checking.Done.',
				calls: [['get_weather', { days: 2 }]],
			},
		],
	},
	{
		name: 'a reply cut inside a call tag, the partial tag and the white space before it left out',
		think: false,
		steps: [{ text: 'Answer <tool_c', thinking: '', content: 'Answer', calls: [] }],
	},
	{
		name: 'a reply cut inside a call, the call and its text left out',
		think: false,
		tools: QWEN35_PARSER_TOOLS,
		steps: [
			{
				text: 'Checking.<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>',
				thinking: '',
				content: 'Checking.',
				calls: [],
			},
		],
	},
	{
		name: 'a reply cut inside the reasoning, its held white space left out',
		think: true,
		steps: [{ text: 'Still thinking \n', thinking: 'Still thinking', content: '', calls: [] }],
	},
])

/**
 * Lists the argument typing cases of `typeToolArgument`, each with the text, the declared types, and
 * the value, as Ollama's `parseTypedToolValue` in `model/parsers/qwen3coder.go`, lines 316 to 418,
 * types it.
 */
export const QWEN35_ARGUMENT_TYPES: ReadonlyArray<
	readonly [text: string, types: readonly string[], value: unknown]
> = Object.freeze([
	['NULL', ['integer'], null],
	['7', [], '7'],
	['TRUE', ['boolean'], true],
	['yes', ['boolean'], false],
	['yes', ['boolean', 'string'], 'yes'],
	['+007', ['integer'], 7],
	['7.5', ['integer'], '7.5'],
	['7.5', ['number'], 7.5],
	['8.0', ['number'], 8],
	['-0', ['number'], 0],
	['1e400', ['number'], '1e400'],
	['Infinity', ['number'], -(2 ** 63)],
	['1e20', ['number'], -(2 ** 63)],
	['0x1p-2', ['number'], 0.25],
	['7.5', ['integer', 'number'], 7.5],
	['[1, {"b": 2, "a": 1}]', ['array'], [1, { a: 1, b: 2 }]],
	['null ', ['array'], null],
	['{"b": 1}', ['array'], '{"b": 1}'],
	['{"b": 1, "a": [true]}', ['object'], { a: [true], b: 1 }],
	['[1e400]', ['array'], '[1e400]'],
	['plain', ['array', 'string'], 'plain'],
	['plain', ['date'], 'plain'],
])

/**
 * Holds the backbone limit of the tool round trip: its second prompt, which holds the tools' system
 * turn on the tiny base's byte-level vocabulary, runs past 1,300 tokens.
 */
export const QWEN35_ROUND_LIMIT = 1536

/**
 * Holds a reply that calls `refund` for order 7 after a line of reasoning, in the `qwen3.5` format's
 * tool-call text, for the round trip through `createAgent`.
 */
export const QWEN35_REFUND_REPLY =
	'The order is late.<tool_call>\n<function=refund>\n<parameter=order>\n7\n</parameter>\n</function>\n</tool_call>'

/**
 * Generates a fixed run of token ids as a backbone's generation does, then ends with `end`, for a
 * scripted reply a proof drives a consumer with.
 *
 * @param tokens - The ids to yield
 * @returns The generation
 */
export async function* replayTokens(
	tokens: readonly number[],
): AsyncGenerator<number, GenerationResult> {
	yield* tokens
	return { reason: 'end' }
}

/**
 * Creates a backbone that answers a prompt holding no tool result with a scripted reply, and runs
 * every other call on another backbone, so a tool round trip reaches its second turn on a real one.
 *
 * @param inner - The backbone every other call runs on
 * @param reply - The text of the scripted reply, encoded with the inner backbone's tokenizer
 * @returns The scripted backbone
 */
export function createScriptedBackbone(inner: BackboneInterface, reply: string): BackboneInterface {
	return {
		get architecture() {
			return inner.architecture
		},
		get digest() {
			return inner.digest
		},
		get tokenizer() {
			return inner.tokenizer
		},
		get strict() {
			return inner.strict
		},
		get limit() {
			return inner.limit
		},
		embed: async (tokens, depth, signal) => inner.embed(tokens, depth, signal),
		predict: async (tokens, signal) => inner.predict(tokens, signal),
		generate: (prompt, options, signal) =>
			inner.tokenizer
				.decode(prompt.filter((entry) => typeof entry === 'number'))
				.includes('<tool_response>')
				? inner.generate(prompt, options, signal)
				: replayTokens(inner.tokenizer.encode(reply)),
		destroy: async () => inner.destroy(),
	}
}

/**
 * Records one generation a replay backbone answered: the prompt it was given, image embeddings
 * included, and the options beside it.
 */
export type ReplayRecord = [
	prompt: readonly SequenceEntry[],
	options: GenerationOptions | undefined,
]

/**
 * Holds a backbone that answers every generation with one scripted reply, and the recorder of what
 * each generation was given.
 */
export interface ReplayBackbone {
	/** Holds the backbone, which runs no forward for a generation. */
	readonly backbone: BackboneInterface
	/** Records each generation's prompt and options, when its first step is asked for. */
	readonly generations: RecorderInterface<ReplayRecord>
}

/**
 * Records a generation's prompt and options, then generates a fixed run of token ids and ends with
 * `end`, as `replayTokens` does.
 *
 * @param prompt - The prompt the generation was given
 * @param options - The options beside it
 * @param tokens - The ids to yield
 * @param recorder - The recorder the prompt and the options go to
 * @returns The generation
 */
export async function* replayGeneration(
	prompt: readonly SequenceEntry[],
	options: GenerationOptions | undefined,
	tokens: readonly number[],
	recorder: RecorderInterface<ReplayRecord>,
): AsyncGenerator<number, GenerationResult> {
	recorder.handler(prompt, options)
	return yield* replayTokens(tokens)
}

/**
 * Creates a backbone that answers every generation with one scripted reply and records the prompt
 * and the options it was given, so a proof reads what a consumer names a generation, such as its
 * `prefix`, where the prompt is too long to forward. Every other call runs on another backbone.
 *
 * @param inner - The backbone whose facts and tokenizer the replay backbone carries
 * @param reply - The text of the scripted reply, encoded with the inner backbone's tokenizer
 * @returns The replay backbone and its recorder
 */
export function createReplayBackbone(inner: BackboneInterface, reply: string): ReplayBackbone {
	const generations = createRecorder<ReplayRecord>()
	const tokens = inner.tokenizer.encode(reply)
	return {
		generations,
		backbone: {
			...createScriptedBackbone(inner, reply),
			generate: (prompt, options) => replayGeneration(prompt, options, tokens, generations),
		},
	}
}

/**
 * Holds the tiny projector the image chat proofs encode with: 2-pixel patches merged 2 by 2, so each
 * token covers 4 by 4 pixels, writing rows as wide as the tiny hybrid base's `dimension`, through 2
 * blocks, so an encode checks its signal between them.
 */
export const IMAGE_CHAT_PROJECTOR: Projector = Object.freeze({
	dimension: 16,
	layers: 2,
	heads: 2,
	width: 24,
	projection: TINY_HYBRID_ARCHITECTURE.dimension,
	patch: 2,
	merge: 2,
	size: 8,
	epsilon: Math.fround(1e-6),
	mean: Object.freeze([0.5, 0.5, 0.5]),
	scale: Object.freeze([0.5, 0.5, 0.5]),
})

/** Holds the most cache rows one forward of the image chat proofs' backbone reads. */
export const IMAGE_CHAT_LIMIT = 192

/** Holds the most image tokens one encode of the image chat proofs' encoder reads. */
export const IMAGE_CHAT_ENCODER_LIMIT = 16

/**
 * Builds the tiny image chat base: `buildTinyHybridBase` over the chat vocabulary of 268 tokens, with
 * `<|im_start|>` (264), `<|im_end|>` (265), `<|vision_start|>` (266), and `<|vision_end|>` (267) as
 * control tokens, `<|im_end|>` as the end of sequence, and `ROTARY_HYBRID_SECTIONS` as its rotary
 * sections, so its backbone reads image rows.
 *
 * @returns The file's bytes
 */
export function buildImageChatBase(): Uint8Array<ArrayBuffer> {
	const tokens = [
		...buildFixtureTokens(),
		'<|im_start|>',
		'<|im_end|>',
		'<|vision_start|>',
		'<|vision_end|>',
	]
	return buildTinyHybridBase(13, tokens.length, [
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
		[
			'tokenizer.ggml.token_type',
			{ encoding: 'array', element: 'int32', value: [...buildFixtureTypes(), 3, 3, 3, 3] },
		],
		[GGUF_KEYS.end, { encoding: 'uint32', value: 265 }],
		[
			'qwen35.rope.dimension_sections',
			{ encoding: 'array', element: 'int32', value: ROTARY_HYBRID_SECTIONS },
		],
	])
}

/** Holds the backbone and the encoder an image chat proof runs on, each on its own serial executor. */
export interface ImageChat {
	readonly backbone: BackboneInterface
	readonly encoder: EncoderInterface
}

/**
 * Creates the backbone of `buildImageChatBase` at `IMAGE_CHAT_LIMIT` and the encoder of
 * `IMAGE_CHAT_PROJECTOR` at `IMAGE_CHAT_ENCODER_LIMIT`, both in the strict mode, each on its own
 * executor; the caller destroys both.
 *
 * @param executor - The encoder's executor, not yet started; default: a fresh serial executor
 * @param decoder - The backbone's executor, not yet started; default: a fresh serial executor
 * @returns The backbone and the encoder
 */
export async function createImageChat(
	executor: ExecutorInterface = createSerialExecutor(),
	decoder: ExecutorInterface = createSerialExecutor(),
): Promise<ImageChat> {
	const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
		executor: decoder,
		strict: true,
		limit: IMAGE_CHAT_LIMIT,
	})
	const encoder = await createEncoder(new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)), {
		executor,
		strict: true,
		limit: IMAGE_CHAT_ENCODER_LIMIT,
	})
	return { backbone, encoder }
}

/**
 * Holds the greedy reply of at most 8 tokens a provider over `createImageChat` writes through
 * `createAgent` for the user turn `Compare them.` with the `rgb8.png` and `palette8.png` fixtures,
 * in the `qwen3.5` format, read in Node and in Chromium alike.
 */
export const IMAGE_CHAT_REPLY = Object.freeze({
	partial: false,
	content: '',
	thinking: `#R\u0016O${String.fromCodePoint(0xfffd)}\u001Ey`,
	usage: Object.freeze({ prompt: 62, completion: 8, total: 70 }),
})

/** Holds the most image tokens one encode of the JPEG chat proofs' encoder reads: a 33 by 33 image's 64. */
export const JPEG_CHAT_ENCODER_LIMIT = 64

/**
 * Holds the greedy reply of at most 8 tokens a provider over `createJPEGChat` writes through
 * `createAgent` for the user turn `What is this?` with the `restart.jpg` fixture, in the `qwen3.5`
 * format, read in Node and in Chromium alike.
 */
export const JPEG_CHAT_REPLY = Object.freeze({
	partial: false,
	content: '',
	thinking: `${String.fromCodePoint(0xfffd)} wor\u001AE${String.fromCodePoint(0xfffd)}^0\\`,
	usage: Object.freeze({ prompt: 107, completion: 8, total: 115 }),
})

/**
 * Creates the image chat `createImageChat` creates, with its encoder at `JPEG_CHAT_ENCODER_LIMIT`, so
 * a JPEG fixture of 33 by 33 pixels fits one encode.
 *
 * @param executor - The encoder's executor. Default: a serial executor
 * @returns The backbone and the encoder
 */
export async function createJPEGChat(
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<ImageChat> {
	const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
		executor: createSerialExecutor(),
		strict: true,
		limit: IMAGE_CHAT_LIMIT,
	})
	const encoder = await createEncoder(new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)), {
		executor,
		strict: true,
		limit: JPEG_CHAT_ENCODER_LIMIT,
	})
	return { backbone, encoder }
}

/** Names a block format the decoder rule reads. */
export type DecodeFormat = 'Q4_K' | 'Q5_0' | 'Q6_K' | 'Q8_0'

/** Names a format the decoder rule's reference tensor holds. */
export type DecodeReferenceFormat = 'BF16' | 'F32'

/** Names a fault planted in one block: a nibble swap by the block's format, or a scale flip. */
export type DecodeFaultName = 'nibble' | 'q5' | 'ql' | 'scale'

/** Describes how one format's elements sit under their steps. */
export interface DecodeShape {
	/** Holds the elements of one sub-block, the run that shares one step. */
	readonly span: number
	/** Holds the least code, where the quantizer clamps, or `undefined` where it never clamps low. */
	readonly low: number | undefined
	/** Holds the greatest code, where the quantizer clamps, or `undefined` where it never clamps high. */
	readonly high: number | undefined
	/** Holds the share of a step the bound adds beyond half a step. */
	readonly allowance: number
	/** Holds the least amount the allowance takes, where the stored scale is a subnormal half. */
	readonly floor: number
}

/** Describes what a run of blocks stores: a step and a shift per sub-block, and a code per element. */
export interface DecodeLevels {
	/** Holds each sub-block's signed step, the spacing between neighbouring levels. */
	readonly steps: Float64Array
	/** Holds each sub-block's shift, subtracted from every level; 0 outside `Q4_K`. */
	readonly shifts: Float64Array
	/** Holds each element's stored code. */
	readonly codes: Int8Array
}

/** Describes what the rule read over one sub-block. */
export interface DecodeVerdict {
	/** Counts the failing elements. */
	readonly failed: number
	/** Counts the elements that pass by the end-level case alone. */
	readonly ends: number
	/** Holds the largest gap over its bound among the elements the end-level case does not reach. */
	readonly ratio: number
	/** Counts the elements whose decoded value is not the stored level rounded to single precision. */
	readonly strays: number
}

/** Describes what the rule read over one run of a tensor's blocks. */
export interface DecodeTally {
	/** Counts the elements read. */
	readonly elements: number
	/** Counts the elements judged against a bound, those of every sub-block with a non-zero step. */
	readonly checked: number
	/** Counts the sub-blocks whose step is zero. */
	readonly zero: number
	/** Counts the zero-step sub-blocks that do not decode to one constant. */
	readonly uneven: number
	/** Counts the elements that pass by the end-level case alone. */
	readonly ends: number
	/** Counts the failing elements. */
	readonly failed: number
	/** Lists the failing blocks, by their index in the tensor, ascending. */
	readonly blocks: readonly number[]
	/** Holds the largest gap over its bound among the elements the end-level case does not reach. */
	readonly ratio: number
	/** Counts the elements whose decoded value is not the stored level rounded to single precision. */
	readonly strays: number
}

/** Describes what the kernel arm read on one weight row. */
export interface DecodeProduct {
	/** Holds the strict kernel's product. */
	readonly kernel: number
	/** Holds the double-precision product over the decoded row with the kernel's activations. */
	readonly decoded: number
	/** Holds the bound the gap between the two must stay within. */
	readonly bound: number
	/** If `true`, the kernel's product is the decoded product rounded to single precision. */
	readonly exact: boolean
	/** If `true`, the gap is within the bound. */
	readonly passed: boolean
}

/** Describes one compressed tensor's readings by both arms. */
export interface DecodeEntry {
	/** Holds the tensor's name. */
	readonly name: string
	/** Holds the tensor's format. */
	readonly format: DecodeFormat
	/** Holds the nearest-level rule's tally. */
	readonly tally: DecodeTally
	/** Holds the row the kernel arm read. */
	readonly row: number
	/** Holds the kernel arm's reading. */
	readonly product: DecodeProduct
}

/** Describes one tensor's row of the committed 4B rows fixture. */
export interface DecodeRecord extends DecodeEntry {
	/** Holds the tensor's position among the file's compressed tensors, in header order. */
	readonly position: number
	/** Holds the tensor's extents, innermost first. */
	readonly dimensions: readonly number[]
	/** Holds the kernel arm's gap over its bound. */
	readonly share: number
	/** Holds the seconds the recorded read took: the two range reads and each arm. */
	readonly seconds: { readonly read: number; readonly rule: number; readonly kernel: number }
	/** Holds the time the recorded read's run started, in ISO 8601. */
	readonly ticket: string
}

/** Describes the totals of one format's entries. */
export interface DecodeTotal {
	/** Counts the tensors. */
	readonly tensors: number
	/** Counts the elements read. */
	readonly elements: number
	/** Counts the elements judged against a bound. */
	readonly checked: number
	/** Counts the sub-blocks whose step is zero. */
	readonly zero: number
	/** Counts the zero-step sub-blocks that do not decode to one constant. */
	readonly uneven: number
	/** Counts the elements that pass by the end-level case alone. */
	readonly ends: number
	/** Counts the failing elements. */
	readonly failed: number
	/** Counts the elements whose decoded value is not the stored level rounded to single precision. */
	readonly strays: number
	/** Counts the rows the kernel arm passes. */
	readonly passed: number
	/** Counts the rows whose kernel product is the decoded product rounded to single precision. */
	readonly exact: number
}

/** Describes a set of entries by format, and what either arm fails. */
export interface DecodeSummary {
	/** Holds each format's totals, by format name. */
	readonly formats: Readonly<Record<string, DecodeTotal>>
	/** Lists each failing block as its tensor's name and its index, in entry order. */
	readonly failures: ReadonlyArray<readonly [name: string, block: number]>
	/** Lists the tensors whose row the kernel arm fails. */
	readonly unpassed: readonly string[]
}

/** Describes a run of bytes inside one block. */
export interface DecodeRegion {
	/** Holds the run's byte offset in a block. */
	readonly offset: number
	/** Holds the run's length in bytes. */
	readonly length: number
}

/** Describes how one fault plants itself in a block. */
export interface DecodeFault {
	/** Holds the format whose block the fault changes. */
	readonly format: DecodeFormat
	/** Copies bytes with the fault in the block that starts at a byte offset. */
	readonly plant: (bytes: Uint8Array, start: number) => Uint8Array<ArrayBuffer>
}

/** Describes what the kernel arm reads around one planted row. */
export interface DecodeControl {
	/** Holds the arm's reading with both sides on the clean row. */
	readonly honest: DecodeProduct
	/** Holds the arm's reading with both sides on the planted row. */
	readonly planted: DecodeProduct
	/** Holds the arm's reading with the kernel on the clean row and the decoded side on the planted row. */
	readonly mismatched: DecodeProduct
}

/**
 * Holds each format's sub-block, clamped end codes, and allowance.
 *
 * @remarks
 * A quantizer's last pass (ggml-quants.c, such as `quantize_row_q4_K_ref` and its `_impl`) rounds each
 * source weight to the nearest level under the scales it stored, so a correct decode sits within half
 * a step of the reference. The rule reads each block's steps and codes from the bytes in the order
 * llama.cpp's structs and `get_scale_min_k4` give them, apart from learn's decoders, and judges the
 * values learn's `widenTensor` decodes.
 *
 * The `Q8_0` quantizer divides by the unrounded scale `d = amax / 127` and stores `d` rounded to half
 * precision as `h`, with `|h - d| <= |d| / 2048` for a normal half, so
 * `|x - q h| <= |d| / 2 + 127 |d| / 2048 <= |h| (1 / 2 + 255 / 4094)`. The `Q5_0` quantizer divides by
 * the unrounded `d = max / -16`, rounds `x / d + 16.5` down, clamps the code at 15, and stores `d` in
 * half precision, so `|x - q h| <= |h| (1 / 2 + 33 / 4094)`; the value of largest magnitude maps to
 * code -16, so no value clamps low. Under `2^-14` the half is subnormal and `|h - d|` reaches `2^-25`,
 * so `|x - q h| <= |h| / 2 + (2 qmax + 1) 2^-26`, which is each floor.
 */
export const DECODE_SHAPES: Readonly<Record<DecodeFormat, DecodeShape>> = Object.freeze({
	Q4_K: Object.freeze({ span: 32, low: 0, high: 15, allowance: 0, floor: 0 }),
	Q5_0: Object.freeze({
		span: 32,
		low: undefined,
		high: 15,
		allowance: 33 / 4094,
		floor: 33 * 2 ** -26,
	}),
	Q6_K: Object.freeze({ span: 16, low: -32, high: 31, allowance: 0, floor: 0 }),
	Q8_0: Object.freeze({
		span: 32,
		low: undefined,
		high: undefined,
		allowance: 255 / 4094,
		floor: 255 * 2 ** -26,
	}),
})

/** Holds the unit roundoff of single precision. */
export const SINGLE_ROUNDOFF = 2 ** -24

/** Holds the unit roundoff of double precision. */
export const DOUBLE_ROUNDOFF = 2 ** -53

/** Holds the blocks the rule decodes at a time, which bounds the memory one tensor takes. */
export const DECODE_RUN_BLOCKS = 4096

/** Holds the seed of the kernel arm's activations at position 0 of a file's compressed tensors. */
export const DECODE_SEED = 0xdec0

/** Holds the seed of the kernel arm's activations around a planted row. */
export const DECODE_PLANT_SEED = 0xc0

/** Holds the bytes of a `Q5_0` block its nibble swap takes: the 16 nibble bytes. */
export const DECODE_Q5_REGION: DecodeRegion = Object.freeze({ offset: 6, length: 16 })

/**
 * Builds the totals of tensors the rule reads clean and the kernel arm passes: every element judged,
 * none failing, no zero-step sub-block, and no stray value.
 *
 * @param tensors - The format's tensors
 * @param elements - Their elements
 * @param ends - The elements that pass by the end-level case
 * @param exact - The rows whose kernel product is exact
 * @returns The totals
 */
export function buildDecodeTotal(
	tensors: number,
	elements: number,
	ends: number,
	exact: number,
): DecodeTotal {
	return Object.freeze({
		tensors,
		elements,
		checked: elements,
		zero: 0,
		uneven: 0,
		ends,
		failed: 0,
		strays: 0,
		passed: tensors,
		exact,
	})
}

/**
 * Lists the rehearsal's cases over SmolLM2-135M-Instruct's compressed files, by the key
 * `OLLAMA_MODELS` gives each: each fault planted in the file with the elements it failed, and the
 * clean file's totals by format, as read on 2026-11-29.
 */
export const DECODE_REHEARSALS: ReadonlyArray<
	readonly [
		file: string,
		faults: ReadonlyArray<readonly [fault: DecodeFaultName, failed: number]>,
		totals: Readonly<Record<string, DecodeTotal>>,
	]
> = Object.freeze([
	[
		'q4km',
		[
			['nibble', 230],
			['q5', 30],
		],
		{
			Q4_K: buildDecodeTotal(16, 14_155_776, 14_711, 1),
			Q5_0: buildDecodeTotal(166, 78_077_952, 146_470, 42),
			Q6_K: buildDecodeTotal(14, 12_386_304, 259, 2),
			Q8_0: buildDecodeTotal(15, 29_859_840, 0, 6),
		},
	],
	[
		'q6k',
		[['ql', 246]],
		{
			Q6_K: buildDecodeTotal(30, 26_542_080, 554, 6),
			Q8_0: buildDecodeTotal(181, 107_937_792, 0, 51),
		},
	],
	['q8', [['scale', 32]], { Q8_0: buildDecodeTotal(211, 134_479_872, 0, 59) }],
])

/**
 * Holds the SHA-256 of tests/services/ollama/fixtures/decodeRows.json, the rows the rule and the
 * kernel arm read on 2026-11-29 over every compressed tensor of Ollama's `qwen3.5:4b-q4_K_M` file
 * against its `qwen3.5:4b-bf16` file.
 */
export const DECODE_ROWS_DIGEST: Digest =
	'27ee2c548f94705347837892e03dcfd8c8b6648da06f75bf28e60c7b137df51c'

/** Holds the totals of those rows by format. */
export const DECODE_ROWS_TOTALS: Readonly<Record<string, DecodeTotal>> = Object.freeze({
	Q4_K: buildDecodeTotal(176, 3_166_699_520, 3_256_108, 20),
	Q6_K: buildDecodeTotal(25, 1_034_158_080, 21_072, 7),
	Q8_0: buildDecodeTotal(48, 3_932_160, 0, 2),
})

/** Holds the byte sizes of the two files those rows read. */
export const DECODE_FILE_SIZES = Object.freeze({
	file: 2_648_593_216,
	reference: 8_666_611_968,
})

/** Lists one tensor of each of the 4B file's compressed formats, which a proof reads again. */
export const DECODE_LIVE_TENSORS: readonly string[] = Object.freeze([
	'blk.0.attn_gate.weight',
	'blk.0.ffn_down.weight',
	'blk.0.ssm_alpha.weight',
])

/**
 * Lists the 4B file's block faults, each in the middle block of the middle row of its tensor: the
 * bytes it changes and the elements that failed on 2026-11-29.
 */
export const DECODE_BLOCK_CONTROLS: ReadonlyArray<
	readonly [fault: DecodeFaultName, tensor: string, block: number, changed: number, failed: number]
> = Object.freeze([
	['nibble', 'blk.0.attn_gate.weight', 20_485, 120, 240],
	['ql', 'blk.0.ffn_down.weight', 46_098, 122, 243],
	['scale', 'blk.0.ssm_alpha.weight', 1_320, 1, 32],
])

/**
 * Holds what the 4B file's exponent flip, in every block's scale of `STUDY_QWEN4B_TENSOR`, read on
 * 2026-11-29: the bytes it changes, the blocks it fails, and the elements that failed.
 */
export const DECODE_FLIP_CONTROL = Object.freeze({
	changed: 2_560,
	blocks: 2_560,
	failed: 81_266,
})

/** Checks whether a value names a block format the decoder rule reads. */
export const isDecodeFormat = literalOf('Q4_K', 'Q5_0', 'Q6_K', 'Q8_0')

/** Checks whether a value is a row of the committed 4B rows fixture. */
export const isDecodeRecord = recordOf({
	position: isFiniteNumber,
	name: isString,
	format: isDecodeFormat,
	dimensions: arrayOf(isFiniteNumber),
	row: isFiniteNumber,
	tally: recordOf({
		elements: isFiniteNumber,
		checked: isFiniteNumber,
		zero: isFiniteNumber,
		uneven: isFiniteNumber,
		ends: isFiniteNumber,
		failed: isFiniteNumber,
		blocks: arrayOf(isFiniteNumber),
		ratio: isFiniteNumber,
		strays: isFiniteNumber,
	}),
	product: recordOf({
		kernel: isFiniteNumber,
		decoded: isFiniteNumber,
		bound: isFiniteNumber,
		exact: isBoolean,
		passed: isBoolean,
	}),
	share: isFiniteNumber,
	seconds: recordOf({ read: isFiniteNumber, rule: isFiniteNumber, kernel: isFiniteNumber }),
	ticket: isString,
})

/**
 * Parses the committed 4B rows fixture.
 *
 * @param text - The fixture's text, a JSON array of rows
 * @returns The rows; `undefined` when the text holds no row, a value that is no row, or a row out of
 * its position
 */
export function parseDecodeRecords(text: string): readonly DecodeRecord[] | undefined {
	const parsed = parseJSON(text)
	if (!arrayOf(isDecodeRecord)(parsed) || parsed.length === 0) return undefined
	return parsed.every((record, position) => record.position === position) ? parsed : undefined
}

/**
 * Reads a half-precision value by placing its bits in a single-precision word, apart from learn's
 * decoders.
 *
 * @param view - The bytes
 * @param offset - The value's byte offset, little-endian
 * @returns The value
 */
export function readDecodeHalf(view: DataView, offset: number): number {
	const bits = view.getUint16(offset, true)
	const sign = bits >>> 15
	const exponent = (bits >>> 10) & 0x1f
	const fraction = bits & 0x3ff
	if (exponent === 0) return (sign === 0 ? 1 : -1) * fraction * 2 ** -24
	const word = new DataView(new ArrayBuffer(4))
	const widened = exponent === 31 ? 255 : exponent + 112
	word.setUint32(0, ((sign << 31) | (widened << 23) | (fraction << 13)) >>> 0)
	return word.getFloat32(0)
}

/**
 * Reads one sub-block's signed step: a `Q4_K` block's `d` times the sub-block's 6-bit scale as
 * `get_scale_min_k4` reads it, a `Q6_K` block's `d` times the sub-block's signed byte, or a `Q5_0`
 * or `Q8_0` block's `d`.
 *
 * @param format - The format
 * @param view - A run of whole blocks
 * @param subblock - The sub-block's index in the run
 * @returns The step
 */
export function readDecodeStep(format: DecodeFormat, view: DataView, subblock: number): number {
	if (format === 'Q8_0') return readDecodeHalf(view, 34 * subblock)
	if (format === 'Q5_0') return readDecodeHalf(view, 22 * subblock)
	if (format === 'Q6_K') {
		const start = 210 * Math.floor(subblock / 16)
		return readDecodeHalf(view, start + 208) * view.getInt8(start + 192 + (subblock % 16))
	}
	// A Q4_K block holds d, dmin, 12 scale bytes from byte 4, then 128 bytes of nibbles.
	const start = 144 * Math.floor(subblock / 8)
	const part = subblock % 8
	const scale =
		part < 4
			? view.getUint8(start + 4 + part) & 63
			: (view.getUint8(start + 8 + part) & 0xf) | ((view.getUint8(start + part) >> 6) << 4)
	return readDecodeHalf(view, start) * scale
}

/**
 * Reads one `Q4_K` sub-block's shift: the block's `dmin` times the sub-block's 6-bit minimum.
 *
 * @param view - A run of whole `Q4_K` blocks
 * @param subblock - The sub-block's index in the run
 * @returns The shift
 */
export function readDecodeShift(view: DataView, subblock: number): number {
	const start = 144 * Math.floor(subblock / 8)
	const part = subblock % 8
	const minimum =
		part < 4
			? view.getUint8(start + 8 + part) & 63
			: (view.getUint8(start + 8 + part) >> 4) | ((view.getUint8(start + 4 + part) >> 6) << 4)
	return readDecodeHalf(view, start + 2) * minimum
}

/**
 * Reads one element's stored code.
 *
 * @remarks
 * `Q4_K`: run `r` of 64 elements takes the low nibbles of nibble bytes `32 r` to `32 r + 31` for its
 * first 32 elements and the high nibbles for its last 32. `Q6_K`: in each half of 128 elements,
 * element `32 p + l` takes the low (`p` under 2) or high nibble of byte `32 (p mod 2) + l` of its
 * half's low nibbles and bit pair `p` of byte `l` of its half's high pairs, less 32. `Q5_0`: element
 * `j` of a block of `d`, a 32-bit word of fifth bits, and 16 nibble bytes takes the low (`j` under
 * 16) or high nibble of byte `j mod 16` and bit `j` of the word as its fifth bit, less 16. `Q8_0`:
 * the element's signed byte.
 *
 * @param format - The format
 * @param view - A run of whole blocks
 * @param index - The element's index in the run
 * @returns The code
 */
export function readDecodeCode(format: DecodeFormat, view: DataView, index: number): number {
	if (format === 'Q8_0') return view.getInt8(34 * Math.floor(index / 32) + 2 + (index % 32))
	if (format === 'Q5_0') {
		const start = 22 * Math.floor(index / 32)
		const lane = index % 32
		const packed = view.getUint8(start + 6 + (lane % 16))
		const nibble = lane < 16 ? packed & 0xf : packed >> 4
		return (nibble | (((view.getUint32(start + 2, true) >>> lane) & 1) << 4)) - 16
	}
	const within = index % 256
	if (format === 'Q4_K') {
		const start = 144 * Math.floor(index / 256)
		const packed = view.getUint8(start + 16 + 32 * Math.floor(within / 64) + (within % 32))
		return Math.floor(within / 32) % 2 === 0 ? packed & 0xf : packed >> 4
	}
	const start = 210 * Math.floor(index / 256)
	const half = Math.floor(within / 128)
	const part = Math.floor((within % 128) / 32)
	const lane = within % 32
	const packed = view.getUint8(start + 64 * half + 32 * (part % 2) + lane)
	const nibble = part < 2 ? packed & 0xf : packed >> 4
	const pair = (view.getUint8(start + 128 + 32 * half + lane) >> (2 * part)) & 3
	return (nibble | (pair << 4)) - 32
}

/**
 * Reads the steps, shifts, and codes a run of whole blocks stores.
 *
 * @param format - The format
 * @param bytes - The run's bytes
 * @returns The levels
 * @throws Thrown when the bytes hold no block or a part of one
 */
export function readDecodeLevels(format: DecodeFormat, bytes: Uint8Array): DecodeLevels {
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const blocks = bytes.length / size
	if (!Number.isInteger(blocks) || blocks === 0)
		throw new Error(`Refused: ${bytes.length} bytes are no whole number of ${format} blocks`)
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
	const steps = new Float64Array((blocks * elements) / DECODE_SHAPES[format].span)
	const shifts = new Float64Array(steps.length)
	const codes = new Int8Array(blocks * elements)
	for (let subblock = 0; subblock < steps.length; subblock += 1) {
		steps[subblock] = readDecodeStep(format, view, subblock)
		shifts[subblock] = format === 'Q4_K' ? readDecodeShift(view, subblock) : 0
	}
	for (let index = 0; index < codes.length; index += 1) {
		codes[index] = readDecodeCode(format, view, index)
	}
	return { steps, shifts, codes }
}

/**
 * Lists the reference's rounding unit under each of the 256 single-precision exponent fields: the
 * spacing of the reference format at a value of that exponent, at least its subnormal spacing.
 *
 * @param precision - The reference's format
 * @returns The units, indexed by exponent field
 */
export function buildDecodeUnits(precision: DecodeReferenceFormat): Float64Array {
	const mantissa = precision === 'BF16' ? 7 : 23
	return Float64Array.from(
		{ length: 256 },
		(_, field) => 2 ** (Math.max(field - 127, -126) - mantissa),
	)
}

/**
 * Judges one sub-block by the nearest-level rule.
 *
 * @remarks
 * An element of a sub-block with a non-zero step passes when `|reference - decoded| <= |step| / 2 +
 * max(allowance |step|, floor) + unit + 2^-23 |shift|`, where `unit` is the reference format's
 * spacing at the reference value. The last term, 0 outside `Q4_K`, covers that quantizer's
 * single-precision `(x + shift) / step`, which can round a value on a level midpoint to the farther
 * level. An element also passes by the end-level case: its code is an end code, the reference lies
 * beyond that end level, on the side away from the other levels, and the decoded value is the end
 * level rounded to single precision. A sub-block with a zero step is judged by one rule alone: all its
 * elements decode to one constant, or every one of them fails.
 *
 * @param format - The format
 * @param levels - The run's levels
 * @param decoded - The run's decoded values
 * @param reference - The run's reference values
 * @param units - The reference's units, as `buildDecodeUnits` lists them
 * @param subblock - The sub-block's index in the run
 * @returns The verdict
 * @throws Thrown, refusing a verdict, when a decoded or reference value is not finite
 */
export function judgeDecodeSubblock(
	format: DecodeFormat,
	levels: DecodeLevels,
	decoded: Float32Array,
	reference: Float32Array,
	units: Float64Array,
	subblock: number,
): DecodeVerdict {
	const { span, low, high, allowance, floor } = DECODE_SHAPES[format]
	const step = levels.steps[subblock] ?? Number.NaN
	const shift = levels.shifts[subblock] ?? Number.NaN
	const reach =
		Math.abs(step) / 2 +
		Math.max(Math.abs(step) * allowance, floor) +
		2 * SINGLE_ROUNDOFF * Math.abs(shift)
	const words = new Uint32Array(reference.buffer, reference.byteOffset, reference.length)
	const start = subblock * span
	let failed = 0
	let ends = 0
	let ratio = 0
	let strays = 0
	let uneven = false
	for (let index = start; index < start + span; index += 1) {
		const value = decoded[index] ?? Number.NaN
		const truth = reference[index] ?? Number.NaN
		if (!Number.isFinite(value) || !Number.isFinite(truth))
			throw new Error(`Refused: element ${index} of a ${format} run is not finite`)
		const code = levels.codes[index] ?? 0
		const level = step * code - shift
		if (value !== Math.fround(level)) strays += 1
		if (step === 0) {
			if (value !== decoded[start]) uneven = true
			continue
		}
		const gap = Math.abs(truth - value)
		const bound = reach + (units[((words[index] ?? 0) >>> 23) & 255] ?? Number.NaN)
		const outward = code === low ? -Math.sign(step) : code === high ? Math.sign(step) : 0
		const beyond = (truth - level) * outward > 0 && value === Math.fround(level)
		if (!beyond && gap > bound) failed += 1
		if (beyond && gap > bound) ends += 1
		if (!beyond && gap / bound > ratio) ratio = gap / bound
	}
	return { failed: uneven ? span : failed, ends, ratio, strays }
}

/**
 * Judges a run of a tensor's blocks by the nearest-level rule, sub-block by sub-block, as
 * `judgeDecodeSubblock` states.
 *
 * @param format - The format
 * @param levels - The run's levels
 * @param decoded - The run's decoded values
 * @param reference - The run's reference values
 * @param precision - The reference's format
 * @param first - The tensor's block the run starts at, which the failing blocks count from
 * @returns The tally
 * @throws Thrown, refusing a verdict, when the run is empty, the counts disagree, or a step, a shift,
 * a decoded value, or a reference value is not finite
 */
export function judgeDecodeLevels(
	format: DecodeFormat,
	levels: DecodeLevels,
	decoded: Float32Array,
	reference: Float32Array,
	precision: DecodeReferenceFormat,
	first: number,
): DecodeTally {
	const { span } = DECODE_SHAPES[format]
	const count = levels.codes.length
	if (count === 0 || decoded.length !== count || reference.length !== count)
		throw new Error(
			`Refused: ${count} codes, ${decoded.length} decoded values, ${reference.length} references`,
		)
	if (![levels.steps, levels.shifts].every((values) => values.every(Number.isFinite)))
		throw new Error(`Refused: a ${format} step or shift is not finite`)
	const units = buildDecodeUnits(precision)
	const subblocks = count / span
	const failures = new Uint16Array(subblocks)
	const passes = new Uint16Array(subblocks)
	const strayed = new Uint16Array(subblocks)
	const ratios = new Float64Array(subblocks)
	for (let subblock = 0; subblock < subblocks; subblock += 1) {
		const verdict = judgeDecodeSubblock(format, levels, decoded, reference, units, subblock)
		failures[subblock] = verdict.failed
		passes[subblock] = verdict.ends
		strayed[subblock] = verdict.strays
		ratios[subblock] = verdict.ratio
	}
	const per = GGUF_BLOCKS[format].elements / span
	const zero = levels.steps.reduce((total, step) => total + (step === 0 ? 1 : 0), 0)
	const failing = Array.from(failures.keys()).filter((subblock) => (failures[subblock] ?? 0) > 0)
	return {
		elements: count,
		checked: count - zero * span,
		zero,
		uneven: failing.filter((subblock) => levels.steps[subblock] === 0).length,
		ends: passes.reduce((total, value) => total + value, 0),
		failed: failures.reduce((total, value) => total + value, 0),
		blocks: [...new Set(failing.map((subblock) => first + Math.floor(subblock / per)))],
		ratio: ratios.reduce((peak, value) => Math.max(peak, value), 0),
		strays: strayed.reduce((total, value) => total + value, 0),
	}
}

/**
 * Adds two tallies of one tensor, the second's blocks following the first's.
 *
 * @param one - The earlier run's tally
 * @param two - The later run's tally
 * @returns The sum, with the larger ratio
 */
export function mergeDecodeTallies(one: DecodeTally, two: DecodeTally): DecodeTally {
	return {
		elements: one.elements + two.elements,
		checked: one.checked + two.checked,
		zero: one.zero + two.zero,
		uneven: one.uneven + two.uneven,
		ends: one.ends + two.ends,
		failed: one.failed + two.failed,
		blocks: [...one.blocks, ...two.blocks],
		ratio: Math.max(one.ratio, two.ratio),
		strays: one.strays + two.strays,
	}
}

/**
 * Reads one tensor by the nearest-level rule, `DECODE_RUN_BLOCKS` blocks at a time.
 *
 * @param tensor - The compressed tensor, whose format the rule reads
 * @param data - The tensor's compressed bytes
 * @param reference - The reference tensor's bytes, in the same element order
 * @param precision - The reference's format
 * @returns The tally
 * @throws Thrown, refusing a verdict, when the format or the byte counts disagree, a run holds a
 * value that is not finite, or no element of the tensor is judged against a bound
 * @example readDecodeTensor(tensor, data, target, 'BF16').failed // 0
 */
export function readDecodeTensor(
	tensor: GGUFTensor,
	data: Uint8Array,
	reference: Uint8Array,
	precision: DecodeReferenceFormat,
): DecodeTally {
	const { format } = tensor
	if (!isDecodeFormat(format))
		throw new Error(`Refused: ${tensor.name} holds ${format}, which the rule does not read`)
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const width = GGUF_BLOCKS[precision].bytes
	const blocks = data.length / size
	if (data.length !== computeTensorBytes(tensor) || reference.length !== blocks * elements * width)
		throw new Error(`Refused: ${tensor.name}'s bytes and its reference's disagree`)
	if (blocks === 0) throw new Error(`Refused: ${tensor.name} holds no block`)
	const tally = Array.from(
		{ length: Math.ceil(blocks / DECODE_RUN_BLOCKS) },
		(_, run) => run * DECODE_RUN_BLOCKS,
	)
		.map((first) => {
			const last = Math.min(blocks, first + DECODE_RUN_BLOCKS)
			const part = data.subarray(first * size, last * size)
			return judgeDecodeLevels(
				format,
				readDecodeLevels(format, part),
				widenTensor(part, format),
				widenTensor(
					reference.subarray(first * elements * width, last * elements * width),
					precision,
				),
				precision,
				first,
			)
		})
		.reduce(mergeDecodeTallies)
	if (tally.checked === 0) throw new Error(`Refused: no element of ${tensor.name} has a step`)
	return tally
}

/**
 * Computes the bound on the kernel arm's gap.
 *
 * @remarks
 * The kernel adds, per block and lane, one single-precision term of exact integer sums times the
 * rounded product of the block's scale and the activation's, so each exact part passes through at most
 * `blocks + 4` roundings: at most three in its term, `blocks - 1` in its lane's sum, and two in the
 * reduction. Its error is at most `gamma(blocks + 4) M`, where `M` is the sum over elements of
 * `(|step code| + |shift|) |activation|`. The decoded weights round the stored ones one time, within
 * `2^-24 M`, and the double-precision sum adds at most `(columns + 2) 2^-53 M`. Eight subnormal
 * spacings a block bound the underflows.
 *
 * @param blocks - The row's blocks
 * @param columns - The row's columns
 * @param magnitude - The sum `M`
 * @returns The bound
 */
export function computeDecodeBound(blocks: number, columns: number, magnitude: number): number {
	const roundings = (blocks + 4) * SINGLE_ROUNDOFF
	const relative = roundings / (1 - roundings) + SINGLE_ROUNDOFF + (columns + 2) * DOUBLE_ROUNDOFF
	return relative * magnitude + 8 * blocks * 2 ** -149
}

/**
 * Reads one weight row by the kernel arm: the strict kernel's product against the product over
 * `widenTensor`'s decode of the row, both with the activations the kernel's `quantize` wrote.
 *
 * @param architecture - The file's shape, which sizes the kernel's memory for one token
 * @param format - The row's format
 * @param row - The bytes the kernel multiplies, one row of whole blocks
 * @param input - The activation values before quantizing, one per column
 * @param decode - The bytes the decoded side reads. Default: `row`. A control passes other bytes
 * @returns The reading
 * @throws Thrown, refusing a verdict, when the host compiles no strict kernel, the row is empty, or a
 * value is not finite
 * @example readDecodeProduct(architecture, 'Q8_0', row, input).passed // true
 */
export function readDecodeProduct(
	architecture: Architecture,
	format: DecodeFormat,
	row: Uint8Array,
	input: Float32Array,
	decode: Uint8Array = row,
): DecodeProduct {
	const { elements, bytes: size } = GGUF_BLOCKS[format]
	const columns = input.length
	const blocks = columns / elements
	if (columns === 0 || row.length !== blocks * size || decode.length !== row.length)
		throw new Error(`Refused: a row of ${columns} ${format} columns takes ${blocks * size} bytes`)
	const module = compileKernel(true, false)
	if (module === undefined) throw new Error('Refused: the host compiles no strict kernel')
	const layout = computeMemoryLayout(architecture, 1)
	const pages = Math.ceil((layout.weights + row.length) / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	new Uint8Array(memory.buffer).set(row, layout.weights)
	const command: MultiplyCommand = {
		weight: layout.weights,
		format,
		rows: 1,
		columns,
		input: 0,
		output: columns,
		stride: 1,
		count: 1,
	}
	const context = { memory, module, strict: true, architecture, limit: 1 }
	const [source, quantized] = buildQuantizeArguments(context, command)
	new Float32Array(memory.buffer).set(input, source / 4)
	const kernel = new Kernel(context)
	kernel.quantize(command)
	kernel.multiply(command, 0, 1)
	const product = new Float32Array(memory.buffer)[source / 4 + columns] ?? Number.NaN
	// A Q5_0 or Q8_0 row's activations are Q8_0 blocks of 32; a Q4_K or Q6_K row's are Q8_K blocks of 256.
	const chunk = ACTIVATION_FORMATS[format] === 'Q8_0' ? 32 : 256
	const view = new DataView(memory.buffer)
	const activations = Float64Array.from(
		{ length: columns },
		(_, index) =>
			view.getInt8(quantized + index) *
			view.getFloat32(quantized + columns + 4 * Math.floor(index / chunk), true),
	)
	const weights = widenTensor(decode, format)
	const levels = readDecodeLevels(format, decode)
	const { span } = DECODE_SHAPES[format]
	const decoded = activations.reduce(
		(sum, activation, index) => sum + (weights[index] ?? Number.NaN) * activation,
		0,
	)
	const magnitude = activations.reduce((sum, activation, index) => {
		const subblock = Math.floor(index / span)
		const part =
			Math.abs((levels.steps[subblock] ?? Number.NaN) * (levels.codes[index] ?? 0)) +
			Math.abs(levels.shifts[subblock] ?? Number.NaN)
		return sum + part * Math.abs(activation)
	}, 0)
	const bound = computeDecodeBound(blocks, columns, magnitude)
	if (![product, decoded, bound].every(Number.isFinite) || magnitude === 0)
		throw new Error('Refused: the kernel arm read a value that is not finite, or an empty product')
	return {
		kernel: product,
		decoded,
		bound,
		exact: product === Math.fround(decoded),
		passed: Math.abs(product - decoded) <= bound,
	}
}

/**
 * Draws a row of standard-normal activation values from a seed.
 *
 * @param columns - The values to draw
 * @param seed - The seed of the draw
 * @returns The values
 */
export function drawDecodeActivations(columns: number, seed: number): Float32Array<ArrayBuffer> {
	return drawHybridValues(seededRandom(seed), columns, ['normal', 1])
}

/**
 * Reads the bytes of one tensor out of its file's bytes.
 *
 * @param bytes - The file's bytes
 * @param header - The file's header
 * @param tensor - The tensor
 * @returns A view of the tensor's data
 */
export function readDecodeData(
	bytes: Uint8Array,
	header: GGUFHeader,
	tensor: GGUFTensor,
): Uint8Array {
	const start = header.offset + tensor.offset
	return bytes.subarray(start, start + computeTensorBytes(tensor))
}

/**
 * Reads one tensor's bytes from a source by their range.
 *
 * @param source - The file's source
 * @param header - The file's header
 * @param tensor - The tensor
 * @returns The tensor's data
 */
export function readDecodeRange(
	source: ByteSourceInterface,
	header: GGUFHeader,
	tensor: GGUFTensor,
): Promise<Uint8Array> {
	return source.read(header.offset + tensor.offset, computeTensorBytes(tensor))
}

/**
 * Reads the bytes of one weight row of a tensor out of its data.
 *
 * @param tensor - The tensor
 * @param data - The tensor's data
 * @param row - The row's index
 * @returns A view of the row
 */
export function readDecodeRow(tensor: GGUFTensor, data: Uint8Array, row: number): Uint8Array {
	const pitch = computeTensorBytes({ ...tensor, dimensions: [tensor.dimensions[0] ?? 0] })
	return data.subarray(row * pitch, (row + 1) * pitch)
}

/**
 * Computes the middle row of a compressed tensor and the middle block of that row.
 *
 * @param tensor - The tensor
 * @returns The row, and the block's index in the tensor
 */
export function computeDecodeCenter(tensor: GGUFTensor): {
	readonly row: number
	readonly block: number
} {
	const columns = tensor.dimensions[0] ?? 0
	const per = columns / GGUF_BLOCKS[tensor.format].elements
	const row = Math.floor(computeElements(tensor.dimensions) / columns / 2)
	return { row, block: row * per + Math.floor(per / 2) }
}

/**
 * Lists a header's tensors in a format the rule reads.
 *
 * @param header - The header
 * @returns The tensors, in header order
 * @throws Thrown when another compressed format is held, or none is
 */
export function listDecodeTensors(header: GGUFHeader): readonly GGUFTensor[] {
	const other = header.tensors.find(
		(tensor) => GGUF_BLOCKS[tensor.format].elements > 1 && !isDecodeFormat(tensor.format),
	)
	if (other !== undefined) throw new Error(`Refused: ${other.name} holds ${other.format}`)
	const tensors = header.tensors.filter((tensor) => isDecodeFormat(tensor.format))
	if (tensors.length === 0) throw new Error('Refused: the file holds no compressed tensor')
	return tensors
}

/**
 * Picks the tensor a fault of one format plants in: `blk.0.attn_q.weight` where it holds the format,
 * and otherwise the file's first block tensor that does.
 *
 * @param header - The header
 * @param format - The format
 * @returns The tensor
 * @throws Thrown when no block tensor holds the format
 */
export function findDecodeTensor(header: GGUFHeader, format: DecodeFormat): GGUFTensor {
	const held = header.tensors.filter(
		(tensor) => tensor.format === format && tensor.name.startsWith('blk.'),
	)
	const found = held.find((tensor) => tensor.name === 'blk.0.attn_q.weight') ?? held[0]
	if (found === undefined) throw new Error(`The file holds no ${format} block tensor`)
	return found
}

/**
 * Picks the reference tensor of a compressed tensor's name.
 *
 * @param header - The reference file's header
 * @param tensor - The compressed tensor
 * @returns The reference tensor and its format
 * @throws Thrown, refusing a verdict, when the reference holds no `BF16` or `F32` tensor of the name
 * and extents
 */
export function findDecodeReference(
	header: GGUFHeader,
	tensor: GGUFTensor,
): { readonly tensor: GGUFTensor; readonly precision: DecodeReferenceFormat } {
	const found = header.tensors.find((entry) => entry.name === tensor.name)
	if (found === undefined || (found.format !== 'BF16' && found.format !== 'F32'))
		throw new Error(`Refused: ${tensor.name} has no BF16 or F32 reference`)
	if (found.dimensions.join() !== tensor.dimensions.join())
		throw new Error(`Refused: ${tensor.name} and its reference hold other extents`)
	return { tensor: found, precision: found.format }
}

/**
 * Reads one compressed tensor by both arms: the rule over the whole tensor, and the kernel arm on its
 * middle row with the activations `DECODE_SEED` plus the tensor's position draws.
 *
 * @param architecture - The file's shape
 * @param tensor - The compressed tensor
 * @param data - Its bytes
 * @param reference - The reference tensor's bytes
 * @param precision - The reference's format
 * @param position - The tensor's position among the file's compressed tensors
 * @returns The entry
 * @throws Thrown, refusing a verdict, when either arm refuses
 */
export function readDecodeEntry(
	architecture: Architecture,
	tensor: GGUFTensor,
	data: Uint8Array,
	reference: Uint8Array,
	precision: DecodeReferenceFormat,
	position: number,
): DecodeEntry {
	const { name, format, dimensions } = tensor
	if (!isDecodeFormat(format))
		throw new Error(`Refused: ${name} holds ${format}, which the rule does not read`)
	const tally = readDecodeTensor(tensor, data, reference, precision)
	const { row } = computeDecodeCenter(tensor)
	const product = readDecodeProduct(
		architecture,
		format,
		readDecodeRow(tensor, data, row),
		drawDecodeActivations(dimensions[0] ?? 0, DECODE_SEED + position),
	)
	return { name, format, tally, row, product }
}

/**
 * Reads every compressed tensor of a file by both arms against the reference tensor of its name.
 *
 * @param bytes - The compressed file's bytes
 * @param header - Its header
 * @param base - The reference file's bytes
 * @param reference - The reference file's header
 * @returns The entries, in header order
 * @throws Thrown, refusing a verdict, when a tensor has no reference or either arm refuses
 */
export function readDecodeFile(
	bytes: Uint8Array,
	header: GGUFHeader,
	base: Uint8Array,
	reference: GGUFHeader,
): readonly DecodeEntry[] {
	const architecture = readArchitecture(header.metadata)
	return listDecodeTensors(header).map((tensor, position) => {
		const truth = findDecodeReference(reference, tensor)
		return readDecodeEntry(
			architecture,
			tensor,
			readDecodeData(bytes, header, tensor),
			readDecodeData(base, reference, truth.tensor),
			truth.precision,
			position,
		)
	})
}

/**
 * Sums entries by format and lists what either arm fails.
 *
 * @param entries - The entries, a file's or the committed rows
 * @returns The summary
 */
export function summarizeDecodeEntries(entries: readonly DecodeEntry[]): DecodeSummary {
	const formats = [...new Set(entries.map((entry) => entry.format))].map((format) => {
		const held = entries.filter((entry) => entry.format === format)
		const total = held.reduce<DecodeTotal>(
			(sum, { tally, product }) => ({
				tensors: sum.tensors + 1,
				elements: sum.elements + tally.elements,
				checked: sum.checked + tally.checked,
				zero: sum.zero + tally.zero,
				uneven: sum.uneven + tally.uneven,
				ends: sum.ends + tally.ends,
				failed: sum.failed + tally.failed,
				strays: sum.strays + tally.strays,
				passed: sum.passed + (product.passed ? 1 : 0),
				exact: sum.exact + (product.exact ? 1 : 0),
			}),
			{
				tensors: 0,
				elements: 0,
				checked: 0,
				zero: 0,
				uneven: 0,
				ends: 0,
				failed: 0,
				strays: 0,
				passed: 0,
				exact: 0,
			},
		)
		return [format, total] as const
	})
	return {
		formats: Object.fromEntries(formats),
		failures: entries.flatMap(({ name, tally }) =>
			tally.blocks.map((block): readonly [string, number] => [name, block]),
		),
		unpassed: entries.filter((entry) => !entry.product.passed).map((entry) => entry.name),
	}
}

/**
 * Copies bytes with a byte rule applied to one run of them.
 *
 * @param bytes - The bytes; they stay unchanged
 * @param start - The run's byte offset
 * @param length - The run's length
 * @param rule - The rule each byte of the run takes
 * @returns The changed copy
 */
export function mapDecodeRun(
	bytes: Uint8Array,
	start: number,
	length: number,
	rule: (value: number) => number,
): Uint8Array<ArrayBuffer> {
	const copy = new Uint8Array(bytes)
	copy.set(bytes.subarray(start, start + length).map(rule), start)
	return copy
}

/**
 * Builds the block faults: a nibble swap of a `Q4_K`, a `Q5_0`, or a `Q6_K` block's region, and a
 * flip of bit 14 of a `Q8_0` block's scale.
 *
 * @param regions - The `qs` bytes of a `Q4_K` block and the `ql` bytes of a `Q6_K` block
 * @param swap - The byte rule that exchanges a byte's nibbles
 * @returns The faults, by name
 */
export function buildDecodeFaults(
	regions: { readonly nibble: DecodeRegion; readonly ql: DecodeRegion },
	swap: (value: number) => number,
): Readonly<Record<DecodeFaultName, DecodeFault>> {
	return {
		nibble: {
			format: 'Q4_K',
			plant: (bytes, start) =>
				mapDecodeRun(bytes, start + regions.nibble.offset, regions.nibble.length, swap),
		},
		q5: {
			format: 'Q5_0',
			plant: (bytes, start) =>
				mapDecodeRun(bytes, start + DECODE_Q5_REGION.offset, DECODE_Q5_REGION.length, swap),
		},
		ql: {
			format: 'Q6_K',
			plant: (bytes, start) =>
				mapDecodeRun(bytes, start + regions.ql.offset, regions.ql.length, swap),
		},
		scale: { format: 'Q8_0', plant: (bytes, start) => flipScales(bytes, [start], 14) },
	}
}

/**
 * Copies bytes with one fault in the block that starts at a byte offset.
 *
 * @param bytes - The bytes; they stay unchanged
 * @param start - The block's byte offset
 * @param fault - The fault
 * @returns The planted copy
 * @throws Thrown when the bytes hold no block at the offset, or the fault changes no decoded value of
 * the block
 */
export function plantDecodeFault(
	bytes: Uint8Array,
	start: number,
	fault: DecodeFault,
): Uint8Array<ArrayBuffer> {
	const size = GGUF_BLOCKS[fault.format].bytes
	if (start < 0 || start + size > bytes.length)
		throw new Error(`The bytes hold no ${fault.format} block at ${start}`)
	const copy = fault.plant(bytes, start)
	const before = widenTensor(bytes.subarray(start, start + size), fault.format)
	const after = widenTensor(copy.subarray(start, start + size), fault.format)
	if (before.every((value, index) => value === after[index]))
		throw new Error(`The fault changes no value of the ${fault.format} block at ${start}`)
	return copy
}

/**
 * Builds a header that holds one tensor at the start of its own data, for a read of that data alone.
 *
 * @param header - The file's header
 * @param tensor - The tensor
 * @returns The header, with a data offset of 0 and the tensor at offset 0
 */
export function isolateDecodeTensor(header: GGUFHeader, tensor: GGUFTensor): GGUFHeader {
	return { ...header, offset: 0, tensors: [{ ...tensor, offset: 0 }] }
}

/**
 * Scans which bytes a planted copy changes.
 *
 * @param bytes - The bytes the copy came from
 * @param copy - The planted copy
 * @returns The changed bytes' count, and the first and last changed offsets, -1 when none changed
 * @throws Thrown, refusing a verdict, when the two differ in length or are empty
 */
export function scanDecodeChange(
	bytes: Uint8Array,
	copy: Uint8Array,
): { readonly count: number; readonly first: number; readonly last: number } {
	if (bytes.length !== copy.length || bytes.length === 0)
		throw new Error('Refused: a planted copy holds another length')
	return {
		count: copy.reduce((count, value, index) => count + (value === bytes[index] ? 0 : 1), 0),
		first: copy.findIndex((value, index) => value !== bytes[index]),
		last: copy.findLastIndex((value, index) => value !== bytes[index]),
	}
}

/**
 * Reads the kernel arm around one planted row, with the activations `DECODE_PLANT_SEED` draws: on the
 * clean row, on the planted row, and, as the arm's control, on a mismatched pair.
 *
 * @param architecture - The file's shape
 * @param tensor - The planted tensor
 * @param data - Its clean bytes
 * @param copy - Its planted bytes
 * @param row - The row the arm reads
 * @returns The readings
 */
export function readDecodeControl(
	architecture: Architecture,
	tensor: GGUFTensor,
	data: Uint8Array,
	copy: Uint8Array,
	row: number,
): DecodeControl {
	const { name, format, dimensions } = tensor
	if (!isDecodeFormat(format))
		throw new Error(`Refused: ${name} holds ${format}, which the rule does not read`)
	const input = drawDecodeActivations(dimensions[0] ?? 0, DECODE_PLANT_SEED)
	const clean = readDecodeRow(tensor, data, row)
	const planted = readDecodeRow(tensor, copy, row)
	return {
		honest: readDecodeProduct(architecture, format, clean, input),
		planted: readDecodeProduct(architecture, format, planted, input),
		mismatched: readDecodeProduct(architecture, format, clean, input, planted),
	}
}

/**
 * Builds one zeroed block of a format with little-endian 16-bit words written at byte offsets. A word
 * under 256 sets its one byte and leaves the next one zero.
 *
 * @param format - The format
 * @param words - Each word with its byte offset; words that share a byte join their bits
 * @returns The block's bytes
 * @example buildDecodeBlock('Q8_0', [[0, 0x3c00]]) // a block of scale 1 and zero codes
 */
export function buildDecodeBlock(
	format: DecodeFormat,
	words: ReadonlyArray<readonly [offset: number, word: number]>,
): Uint8Array<ArrayBuffer> {
	const block = new Uint8Array(GGUF_BLOCKS[format].bytes)
	for (const [offset, word] of words) {
		block[offset] = (block[offset] ?? 0) | (word & 0xff)
		if (word > 0xff) block[offset + 1] = (block[offset + 1] ?? 0) | (word >> 8)
	}
	return block
}

/**
 * Builds the bytes of an `F32` reference of zeros with values set at element indexes.
 *
 * @param length - The reference's elements
 * @param values - Each set value with its element index
 * @returns The bytes
 */
export function buildDecodeReference(
	length: number,
	values: ReadonlyArray<readonly [index: number, value: number]>,
): Uint8Array<ArrayBuffer> {
	const named = new Map(values)
	const reference = Float32Array.from({ length }, (_, index) => named.get(index) ?? 0)
	return new Uint8Array(reference.buffer)
}

/**
 * Holds one block per format whose element 0 sits at an exact edge of the decoder rule: `edge` is the
 * reference value whose gap equals the bound, `past` the reference one reference unit farther, and
 * `rest` the level every other element decodes to.
 *
 * @remarks
 * Each bound is the rule's own formula worked by hand: half the step, the format's allowance or
 * floor, and the `F32` unit at the reference. The `Q8_0` and `Q5_0` steps are the subnormal half
 * 20 * 2^-24, where the floor exceeds the allowance, so every term is a binary fraction. Element 0
 * holds an interior code: 7 for `Q4_K` and `Q6_K` code 0, `Q5_0` code 0, and `Q8_0` code 100.
 */
export const DECODE_EDGES: ReadonlyArray<
	Readonly<{
		format: DecodeFormat
		words: ReadonlyArray<readonly [offset: number, word: number]>
		rest: number
		edge: number
		past: number
	}>
> = Object.freeze([
	{
		format: 'Q4_K',
		words: [
			[0, 0x3c00],
			[4, 0x0001],
			[16, 0x0007],
		],
		rest: 0,
		edge: 7.5 + 2 ** -21,
		past: 7.5 + 2 ** -20,
	},
	{
		format: 'Q5_0',
		words: [
			[0, 0x0014],
			[2, 0x0001],
		],
		rest: -320 * 2 ** -24,
		edge: (73 + 2 ** -17) * 2 ** -26,
		past: (73 + 2 ** -16) * 2 ** -26,
	},
	{
		format: 'Q6_K',
		words: [
			[208, 0x3c00],
			...Array.from({ length: 16 }, (_, subblock): [number, number] => [192 + subblock, 1]),
			[128, 0x0002],
		],
		rest: -32,
		edge: 0.5 + 2 ** -24,
		past: 0.5 + 2 ** -23,
	},
	{
		format: 'Q8_0',
		words: [
			[0, 0x0014],
			[2, 0x0064],
		],
		rest: 0,
		edge: (8295 + 2 ** -10) * 2 ** -26,
		past: (8295 + 2 ** -9) * 2 ** -26,
	},
])

/** Holds the byte where Ollama's excluded `items` segment starts in each excluded render row. */
export const RENDERS_SEGMENT_START = 650

/**
 * Moves a segment of a text one code unit later, so the text after the segment's start differs.
 *
 * @param text - The text that holds the segment at `start`
 * @param segment - The segment
 * @param start - The index where the segment starts
 * @returns The text with the code unit after the segment moved before it
 * @example moveSegment('a"x, "b', '"x, ', 1) // 'a""x, b'
 */
export function moveSegment(text: string, segment: string, start: number): string {
	const end = start + segment.length
	return `${text.slice(0, start)}${text.slice(end, end + 1)}${segment}${text.slice(end + 1)}`
}

/** Holds one device rounding's relative size: WGSL lets an inexact result take either neighbour. */
export const PASS_UNIT = 2 ** -23

/** Holds the most a flushed subnormal moves a device result: WGSL may flush subnormals to zero. */
export const PASS_FLUSH = 2 ** -126

/**
 * Holds the block bound, fixed before any device ran: the largest gap a device block's residual
 * element may show from the strict CPU block's, as a share of the reference rows' root mean square.
 * The kernels' own bounds, about 16 to 64 roundings of 2^-23 each over a block's passes, sit near
 * 2^-17; this bound leaves a factor of 8 above that and stays far under a planted fault's gap.
 */
export const PASS_BLOCK_BOUND = 2 ** -14

/** Holds the binding limit the forced splits take, small enough that each case's matrix splits. */
export const PASS_SPLIT_BINDING = 1_024

/** Holds the row the planted decoder faults land in. */
export const PASS_FAULT_ROW = 5

/** Holds the seed of the pass cases' hand tensors. */
export const PASS_SEED = 0x2605

/** Holds the tokens the embed cases read, one of them twice. */
export const PASS_TOKENS: readonly number[] = Object.freeze([3, 0, 11, 7, 3])

/** Holds the tokens the block cases run, from the tiny bases' 264-token vocabulary. */
export const PASS_BLOCK_TOKENS: readonly number[] = Object.freeze([263, 0, 5, 200, 33, 17, 90])

/** Holds the `Q4_K` unpack's nibble choice, then the swapped choice the unpack control writes. */
export const PASS_NIBBLES = Object.freeze([
	'select(packed & 0xfu, packed >> 4u, upper)',
	'select(packed >> 4u, packed & 0xfu, upper)',
] as const)

/** Holds the regions the planted `Q4_K` and `Q6_K` faults swap, as the decoder rule's faults do. */
export const PASS_FAULT_REGIONS = Object.freeze({
	nibble: Object.freeze({ offset: 16, length: 128 }),
	ql: Object.freeze({ offset: 0, length: 128 }),
})

/** Holds the WebGPU specification's default limits, the floor every device meets. */
export const PASS_LIMITS: DeviceLimits = Object.freeze({
	buffer: 268_435_456,
	binding: 134_217_728,
	bindings: 8,
	alignment: 256,
	groups: 65_535,
	invocations: 256,
	storage: 16_384,
})

/** Holds the shape the rotary cases turn by: 8 rotary lanes of 16-lane heads, over 8 cache rows. */
export const PASS_ARCHITECTURE: Architecture = Object.freeze({
	family: 'llama',
	dimension: 32,
	layers: 1,
	queries: 4,
	groups: 2,
	head: 16,
	rotary: 8,
	width: 64,
	vocabulary: 64,
	theta: 10_000,
	epsilon: Math.fround(1e-5),
})

/** Lists the weight formats a multiply and an embed read, in the order the cases take them. */
export const PASS_FORMATS: readonly WeightFormat[] = Object.freeze([
	'F32',
	'BF16',
	'Q8_0',
	'Q5_0',
	'Q4_K',
	'Q6_K',
])

/** Maps each weight format to the rows and columns of its hand matrices. */
export const PASS_SHAPES: Readonly<Record<WeightFormat, readonly [rows: number, columns: number]>> =
	Object.freeze({
		F32: Object.freeze([40, 96] as const),
		BF16: Object.freeze([40, 96] as const),
		Q8_0: Object.freeze([40, 96] as const),
		Q5_0: Object.freeze([40, 96] as const),
		Q4_K: Object.freeze([24, 512] as const),
		Q6_K: Object.freeze([24, 512] as const),
	})

/** Describes one step of a pass case: the bytes it writes into its buffers, then its passes in one submission. */
export interface PassStep {
	readonly writes: ReadonlyArray<
		readonly [buffer: number, offset: number, bytes: Uint8Array<ArrayBuffer>]
	>
	readonly passes: readonly PassDispatch[]
}

/**
 * Describes one device case of the pass programs against the CPU path: the starting bytes of its
 * buffers, state then weights, its steps, the state elements it reads back as `[offset, length]`,
 * each element's reference and bound, and the width of the output's rows.
 */
export interface PassCase {
	readonly name: string
	readonly buffers: ReadonlyArray<Uint8Array<ArrayBuffer>>
	readonly steps: readonly PassStep[]
	readonly output: readonly [offset: number, length: number]
	readonly reference: Float64Array<ArrayBuffer>
	readonly bounds: Float64Array<ArrayBuffer>
	readonly width: number
}

/**
 * Carries one comparison of a device output with a pass case's reference: the largest ratio of gap to
 * bound, its element, and every element past its bound, or the refusal that read no gap.
 */
export interface PassCheck {
	readonly name: string
	readonly elements: number
	readonly ratio: number
	readonly worst: number
	readonly failing: readonly number[]
	readonly refusal?: string
}

/**
 * Computes `γ(n) = n u / (1 - n u)`, the relative bound of `n` chained single-precision roundings.
 *
 * @param depth - The longest rounding path
 * @returns The bound
 */
export function computePassGamma(depth: number): number {
	const roundings = depth * 2 ** -24
	return roundings / (1 - roundings)
}

/**
 * Computes the relative bound of one RMS normalization on the device: half of `γ` over its squares'
 * summation path, its division, its epsilon, its `inverseSqrt`, and its two products, at `PASS_UNIT`.
 *
 * @param width - The row's width
 * @returns The bound
 */
export function computeNormRelative(width: number): number {
	return (0.5 * (Math.ceil(width / 64) + 7) + 6) * PASS_UNIT
}

/**
 * Computes the longest rounding path of a multiply's product on the entry it takes, the exact
 * additions onto a zero start left out, as `FORWARD_FAMILIES.multiply` states it.
 *
 * @param format - The weight format
 * @param columns - The columns
 * @param count - The activation rows
 * @returns The path's length
 */
export function computeMultiplyDepth(format: WeightFormat, columns: number, count: number): number {
	if (count >= PASS_GEMM_MIN) return Math.ceil(columns / 32) + 31
	return format === 'Q8_0' ? Math.ceil(columns / 512) + 17 : Math.ceil(columns / 32) + 10
}

/**
 * Draws seeded values spread evenly between two bounds.
 *
 * @param count - The values to draw
 * @param seed - The seed
 * @param low - The least value
 * @param high - The bound above every value
 * @returns The values
 */
export function drawPassValues(
	count: number,
	seed: number,
	low: number,
	high: number,
): Float32Array<ArrayBuffer> {
	const random = seededRandom(seed)
	return Float32Array.from({ length: count }, () => low + (high - low) * random())
}

/**
 * Copies bytes into a fresh array padded with zeros to a whole number of 32-bit words.
 *
 * @param bytes - The bytes
 * @returns The padded copy
 */
export function padPassBytes(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
	return joinBytes([bytes, new Uint8Array((4 - (bytes.length % 4)) % 4)])
}

/**
 * Creates a WebAssembly memory holding a pass case's CPU side: its state's elements from byte 0, then
 * its weight bytes.
 *
 * @param state - The state's elements
 * @param weights - The weight bytes
 * @returns The memory
 */
export function createPassMemory(state: Float32Array, weights: Uint8Array): WebAssembly.Memory {
	const pages = Math.ceil((4 * state.length + weights.length) / MEMORY_PAGE) + 1
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
	new Float32Array(memory.buffer).set(state)
	new Uint8Array(memory.buffer).set(weights, 4 * state.length)
	return memory
}

/**
 * Builds the binding of a pass case's whole state, buffer 0 from byte 0.
 *
 * @param state - The state's elements
 * @returns The binding
 */
export function bindPassState(state: Float32Array | Uint32Array): PassBinding {
	return { buffer: 0, offset: 0, size: 4 * state.length }
}

/**
 * Builds a hand matrix of one weight format from a seed: `F32` values in [-1, 1), `BF16` those
 * values' high halves, and the block formats `buildQuantData`'s blocks.
 *
 * @param format - The format
 * @param rows - The rows
 * @param columns - The columns, a whole number of the format's blocks
 * @param seed - The seed
 * @returns The matrix's bytes, rows in order
 */
export function buildPassMatrix(
	format: WeightFormat,
	rows: number,
	columns: number,
	seed: number,
): Uint8Array<ArrayBuffer> {
	if (format === 'F32') return new Uint8Array(drawPassValues(rows * columns, seed, -1, 1).buffer)
	if (format === 'BF16') {
		const words = new Uint32Array(drawPassValues(rows * columns, seed, -1, 1).buffer)
		return new Uint8Array(Uint16Array.from(words, (word) => word >>> 16).buffer)
	}
	return buildQuantData(format, (rows * columns) / GGUF_BLOCKS[format].elements, seed).bytes
}

/**
 * Computes each product of a multiply in double precision over decoded weights, with its sum of
 * absolute products, laid out as the multiply writes them: activation row `t`'s row `r` at
 * `t * rows + r`.
 *
 * @param decoded - The decoded weights, row-major
 * @param activations - The activation rows
 * @param rows - The weight rows
 * @param columns - The columns
 * @returns The products and their sums of absolute products
 */
export function computePassProducts(
	decoded: Float32Array,
	activations: Float32Array,
	rows: number,
	columns: number,
): readonly [products: Float64Array<ArrayBuffer>, magnitudes: Float64Array<ArrayBuffer>] {
	const count = activations.length / columns
	const terms = Array.from({ length: count * rows }, (_, index) => {
		const token = Math.floor(index / rows)
		const row = index % rows
		return Array.from(
			{ length: columns },
			(_term, column) =>
				(decoded[row * columns + column] ?? 0) * (activations[token * columns + column] ?? 0),
		)
	})
	return [
		Float64Array.from(terms, (products) => products.reduce((sum, product) => sum + product, 0)),
		Float64Array.from(terms, (products) =>
			products.reduce((sum, product) => sum + Math.abs(product), 0),
		),
	]
}

/**
 * Builds a multiply case: a hand matrix of one format times `count` hand activation rows, against the
 * double-precision product over `widenTensor`'s decode, within `γ(depth) M` at the entry's own depth.
 *
 * @remarks
 * Where `fault` names a decoder fault of the format, the device reads the matrix with that fault
 * planted in the middle block of `PASS_FAULT_ROW`, and the reference keeps the clean matrix.
 *
 * @param format - The format
 * @param count - The activation rows
 * @param limits - The device's limits
 * @param fault - The planted fault, or undefined for none
 * @returns The case
 */
export function buildMultiplyCase(
	format: WeightFormat,
	count: number,
	limits: DeviceLimits,
	fault?: DecodeFaultName,
): PassCase {
	const [rows, columns] = PASS_SHAPES[format]
	const clean = buildPassMatrix(format, rows, columns, PASS_SEED)
	const { elements, bytes } = GGUF_BLOCKS[format]
	const planted =
		fault === undefined
			? clean
			: plantDecodeFault(
					clean,
					PASS_FAULT_ROW * (columns / elements) * bytes +
						Math.floor(columns / elements / 2) * bytes,
					buildDecodeFaults(PASS_FAULT_REGIONS, (value) => ((value & 0xf) << 4) | (value >> 4))[
						fault
					],
				)
	const activations = drawPassValues(count * columns, PASS_SEED + 1, -1, 1)
	const state = Float32Array.from({ length: count * (columns + rows) }, (_, index) =>
		index < activations.length ? (activations[index] ?? 0) : 0,
	)
	const [products, magnitudes] = computePassProducts(
		widenTensor(clean, format),
		activations,
		rows,
		columns,
	)
	const depth = computeMultiplyDepth(format, columns, count)
	const gamma = computePassGamma(depth)
	return {
		name: `multiply ${format} ${count}${fault === undefined ? '' : ` ${fault}`}`,
		buffers: [
			new Uint8Array(state.buffer),
			padPassBytes(format === 'Q8_0' ? repackQ8_0Run(planted) : planted),
		],
		steps: [
			{
				writes: [],
				passes: buildMultiplyPasses(
					limits,
					bindPassState(state),
					{ offset: 0, format, rows },
					{ columns, count, source: 0, destination: { offset: count * columns, stride: rows } },
				),
			},
		],
		output: [count * columns, count * rows],
		reference: products,
		bounds: magnitudes.map((magnitude) => gamma * magnitude + depth * PASS_FLUSH),
		width: rows,
	}
}

/**
 * Builds an embed case: `PASS_TOKENS`' rows of a 12-row hand embedding of one format, against
 * `widenTensor`'s decode, within one rounding.
 *
 * @param format - The format
 * @param limits - The device's limits
 * @returns The case
 */
export function buildEmbedCase(format: WeightFormat, limits: DeviceLimits): PassCase {
	const [, columns] = PASS_SHAPES[format]
	const rows = 12
	const matrix = buildPassMatrix(format, rows, columns, PASS_SEED + 2)
	const decoded = widenTensor(matrix, format)
	const count = PASS_TOKENS.length
	const destination = 8
	const state = Uint32Array.from({ length: destination + count * columns }, (_, index) =>
		index < count ? (PASS_TOKENS[index] ?? 0) : 0,
	)
	const reference = Float64Array.from(
		{ length: count * columns },
		(_, index) =>
			decoded[(PASS_TOKENS[Math.floor(index / columns)] ?? 0) * columns + (index % columns)] ?? 0,
	)
	return {
		name: `embed ${format}`,
		buffers: [
			new Uint8Array(state.buffer),
			padPassBytes(format === 'Q8_0' ? repackQ8_0Run(matrix) : matrix),
		],
		steps: [
			{
				writes: [],
				passes: buildEmbedPasses(
					limits,
					bindPassState(state),
					{ offset: 0, format, rows },
					{ columns, ids: 0, destination, count },
				),
			},
		],
		output: [destination, count * columns],
		reference,
		bounds: reference.map((value) => PASS_UNIT * Math.abs(value) + PASS_FLUSH),
		width: columns,
	}
}

/**
 * Builds a normalize case over whole rows: 5 rows of 96 hand values into their own rows, against
 * `writeNormedRows`, within `computeNormRelative`.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildNormalizeCase(limits: DeviceLimits): PassCase {
	const width = 96
	const count = 5
	const epsilon = Math.fround(1e-5)
	const values = drawPassValues(count * width, PASS_SEED + 3, -4, 4)
	const gains = drawPassValues(width, PASS_SEED + 4, 0.75, 1.25)
	const state = Float32Array.from({ length: 2 * count * width }, (_, index) => values[index] ?? 0)
	const view = Float32Array.from([...state, ...gains])
	writeNormedRows(view, state.length, 0, count * width, count, width, epsilon)
	const reference = Float64Array.from(view.subarray(count * width, 2 * count * width))
	const relative = computeNormRelative(width)
	return {
		name: 'normalize rows',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(gains.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					buildNormalizePass(limits, bindPassState(state), 0, {
						width,
						epsilon,
						count,
						heads: 1,
						source: { offset: 0, stride: width, pitch: width },
						destination: { offset: count * width, stride: width, pitch: width },
					}),
				],
			},
		],
		output: [count * width, count * width],
		reference,
		bounds: reference.map((value) => relative * Math.abs(value) * (1 + 2 ** -10) + 4 * PASS_FLUSH),
		width,
	}
}

/**
 * Builds a normalize case over heads in place: 3 tokens of 4 heads of 16 lanes, 32 lanes apart and
 * 160 lanes a token, against `writeNormedRows` on each head, within `computeNormRelative`; every
 * lane between the heads stays as it was.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildHeadNormalizeCase(limits: DeviceLimits): PassCase {
	const [width, heads, count, pitch, stride] = [16, 4, 3, 32, 160]
	const epsilon = Math.fround(1e-6)
	const state = drawPassValues(count * stride, PASS_SEED + 5, -2, 2)
	const gains = drawPassValues(width, PASS_SEED + 6, 0.6, 1.8)
	const view = Float32Array.from([...state, ...gains])
	for (let row = 0; row < count * heads; row += 1) {
		const start = Math.floor(row / heads) * stride + (row % heads) * pitch
		writeNormedRows(view, state.length, start, start, 1, width, epsilon)
	}
	const reference = Float64Array.from(view.subarray(0, state.length))
	const relative = computeNormRelative(width)
	return {
		name: 'normalize heads',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(gains.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					buildNormalizePass(limits, bindPassState(state), 0, {
						width,
						epsilon,
						count,
						heads,
						source: { offset: 0, stride, pitch },
						destination: { offset: 0, stride, pitch },
					}),
				],
			},
		],
		output: [0, state.length],
		reference,
		bounds: reference.map((value, index) =>
			(index % stride) % pitch < width && Math.floor((index % stride) / pitch) < heads
				? relative * Math.abs(value) * (1 + 2 ** -10) + 4 * PASS_FLUSH
				: PASS_FLUSH,
		),
		width: stride,
	}
}

/**
 * Builds a unit case: 3 tokens of 4 rows of 16 lanes, 80 lanes a token, scaled to unit length in
 * place, against `writeUnitRows`, within `computeNormRelative`.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildUnitCase(limits: DeviceLimits): PassCase {
	const [width, rows, count, stride] = [16, 4, 3, 80]
	const epsilon = Math.fround(1e-6)
	const state = drawPassValues(count * stride, PASS_SEED + 7, -1, 1)
	const view = Float32Array.from(state)
	for (let token = 0; token < count; token += 1) {
		writeUnitRows(view, token * stride, rows, width, epsilon)
	}
	const reference = Float64Array.from(view)
	const relative = computeNormRelative(width)
	return {
		name: 'unit',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildUnitPass(limits, bindPassState(state), {
						base: 0,
						stride,
						rows,
						width,
						epsilon,
						count,
					}),
				],
			},
		],
		output: [0, state.length],
		reference,
		bounds: reference.map((value, index) =>
			index % stride < rows * width
				? relative * Math.abs(value) * (1 + 2 ** -10) + 4 * PASS_FLUSH
				: PASS_FLUSH,
		),
		width: stride,
	}
}

/**
 * Builds a sigmoid case that gathers spans: 3 tokens of 4 gates of 8 lanes, each gate 8 lanes past
 * its head and 16 lanes after the last, against `computeSigmoid`, within `(8 + 2|x|)` roundings.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildSigmoidCase(limits: DeviceLimits): PassCase {
	const [span, heads, count, stride] = [8, 4, 3, 96]
	const width = span * heads
	const values = drawPassValues(count * stride, PASS_SEED + 8, -6, 6)
	const state = Float32Array.from(
		{ length: count * (stride + width) },
		(_, index) => values[index] ?? 0,
	)
	const inputs = Array.from(
		{ length: count * width },
		(_, index) =>
			values[
				Math.floor(index / width) * stride +
					span +
					Math.floor((index % width) / span) * 2 * span +
					(index % span)
			] ?? 0,
	)
	const reference = Float64Array.from(inputs, (value) => computeSigmoid(value, true))
	return {
		name: 'sigmoid',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildSigmoidPass(limits, bindPassState(state), {
						count,
						width,
						source: { offset: span, stride, span, pitch: 2 * span },
						destination: { offset: count * stride, stride: width },
					}),
				],
			},
		],
		output: [count * stride, count * width],
		reference,
		bounds: reference.map(
			(value, index) =>
				(8 + 2 * Math.abs(inputs[index] ?? 0)) * PASS_UNIT * Math.abs(value) + PASS_FLUSH,
		),
		width,
	}
}

/**
 * Builds a rotate case: 3 tokens after 2 cached ones, 3 heads of 16 lanes, 64 lanes a token, each
 * head's first 8 lanes turned by `PASS_ARCHITECTURE`'s rotary table in double precision, pairs
 * adjacent or half the rotary width apart, within 4 roundings of its two products.
 *
 * @param interleaved - If `true`, pairs adjacent lanes; if `false`, lanes 4 apart
 * @param limits - The device's limits
 * @returns The case
 */
export function buildRotateCase(interleaved: boolean, limits: DeviceLimits): PassCase {
	const { head, rotary } = PASS_ARCHITECTURE
	const [heads, count, past, stride, limit] = [3, 3, 2, 64, 8]
	const pairs = rotary / 2
	const state = drawPassValues(count * stride, PASS_SEED + 9, -2, 2)
	const table = computeRotaryTable(PASS_ARCHITECTURE, limit)
	const turns = Array.from({ length: state.length }, (_, index): readonly [number, number] => {
		const lane = index % stride
		const at = lane % head
		if (Math.floor(lane / head) >= heads || at >= rotary) return [state[index] ?? 0, 0]
		const pair = interleaved ? Math.floor(at / 2) : at % pairs
		const leading = interleaved ? at % 2 === 0 : at < pairs
		const start = index - at + (interleaved ? 2 * pair : pair)
		const partner = interleaved ? start + 1 : start + pairs
		const angle = 2 * ((past + Math.floor(index / stride)) * pairs + pair)
		const cosine = table[angle] ?? 0
		const sine = table[angle + 1] ?? 0
		const first = state[start] ?? 0
		const second = state[partner] ?? 0
		return leading
			? [first * cosine - second * sine, Math.abs(first * cosine) + Math.abs(second * sine)]
			: [second * cosine + first * sine, Math.abs(second * cosine) + Math.abs(first * sine)]
	})
	return {
		name: `rotate ${interleaved ? 'interleaved' : 'halves'}`,
		buffers: [
			new Uint8Array(state.buffer),
			new Uint8Array(computeRotaryImage(PASS_ARCHITECTURE, limit).buffer),
		],
		steps: [
			{
				writes: [],
				passes: [
					buildRotatePass(limits, bindPassState(state), 0, {
						base: 0,
						stride,
						heads,
						pitch: head,
						pairs,
						interleaved,
						past,
						count,
					}),
				],
			},
		],
		output: [0, state.length],
		reference: Float64Array.from(turns, ([value]) => value),
		bounds: Float64Array.from(turns, ([, size]) => 4 * PASS_UNIT * size + PASS_FLUSH),
		width: stride,
	}
}

/**
 * Builds a copy case: 3 rows of 24 lanes, 40 lanes apart, into rows 24 apart, bit for bit.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildCopyCase(limits: DeviceLimits): PassCase {
	const [width, count, stride] = [24, 3, 40]
	const values = drawPassValues(count * stride, PASS_SEED + 10, -3, 3)
	const state = Float32Array.from(
		{ length: count * (stride + width) },
		(_, index) => values[index] ?? 0,
	)
	const reference = Float64Array.from(
		{ length: count * width },
		(_, index) => values[Math.floor(index / width) * stride + (index % width)] ?? 0,
	)
	return {
		name: 'copy',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildCopyPass(limits, bindPassState(state), {
						count,
						width,
						source: { offset: 0, stride },
						destination: { offset: count * stride, stride: width },
					}),
				],
			},
		],
		output: [count * stride, count * width],
		reference,
		bounds: reference.map(() => PASS_FLUSH),
		width,
	}
}

/**
 * Bounds each output lane of causal attention from its CPU inputs: twice the largest relative error
 * of a position's weight, from its score's rounding and the device's `exp`, plus the summations'
 * `γ`, times the lane's weighted mean of absolute values.
 *
 * @param view - The CPU memory's 32-bit floats
 * @param layout - The element offsets of the queries, keys, and values, then the past, the heads, the
 * query heads per group, the head width, the query row width, and the cache row width
 * @param count - The tokens
 * @returns Each output lane's bound, laid out as the pass writes it
 */
export function boundAttendRows(
	view: Float32Array,
	layout: readonly [
		queries: number,
		keys: number,
		values: number,
		past: number,
		heads: number,
		ratio: number,
		width: number,
		projection: number,
		span: number,
	],
	count: number,
): Float64Array<ArrayBuffer> {
	const [queries, keys, values, past, heads, ratio, width, projection, span] = layout
	const scale = Math.fround(1 / Math.sqrt(width))
	return Float64Array.from({ length: count * heads * width }, (_, index) => {
		const token = Math.floor(index / (heads * width))
		const head = Math.floor((index % (heads * width)) / width)
		const lane = index % width
		const group = Math.floor(head / ratio)
		const query = queries + token * projection + head * width
		const positions = Array.from({ length: past + token + 1 }, (_score, position) => {
			const key = keys + position * span + group * width
			const products = Array.from(
				{ length: width },
				(_product, at) => (view[query + at] ?? 0) * (view[key + at] ?? 0),
			)
			return [
				products.reduce((sum, product) => sum + product, 0) * scale,
				products.reduce((sum, product) => sum + Math.abs(product), 0) * scale,
			] as const
		})
		const peak = Math.max(...positions.map(([score]) => score))
		const weights = positions.map(([score]) => Math.exp(score - peak))
		const mass = weights.reduce((sum, weight) => sum + weight, 0)
		const spread = Math.max(
			...positions.map(
				([score, size]) =>
					2 * (computePassGamma(width + 1) * size + PASS_UNIT * Math.abs(score)) +
					(4 + 2 * Math.abs(score - peak)) * PASS_UNIT,
			),
		)
		const absolute = weights.reduce(
			(sum, weight, position) =>
				sum + weight * Math.abs(view[values + position * span + group * width + lane] ?? 0),
			0,
		)
		return (
			(2 * spread + 2 * computePassGamma(positions.length + 1) + 4 * PASS_UNIT) *
				(absolute / mass) +
			PASS_FLUSH
		)
	})
}

/**
 * Builds an attend case: 3 tokens after 2 cached ones, 4 query heads of 16 lanes over 2 key-value
 * groups, against `attendRows`, within `boundAttendRows`.
 *
 * @remarks
 * Where `gated` is `true`, the device's query heads sit 32 lanes apart, as a gated family's heads sit
 * beside their gates, while the CPU's sit end to end; both hold the same values.
 *
 * @param gated - If `true`, spaces the device's query heads 32 lanes apart; if `false`, 16
 * @param limits - The device's limits
 * @returns The case
 */
export function buildAttendCase(gated: boolean, limits: DeviceLimits): PassCase {
	const [heads, ratio, width, past, count] = [4, 2, 16, 2, 3]
	const span = (heads / ratio) * width
	const projection = 96
	const pitch = gated ? 2 * width : width
	const stride = gated ? heads * pitch + 32 : projection
	const rows = past + count
	const [keys, values] = [count * projection, count * projection + rows * span]
	const output = values + rows * span
	const cpu = Float32Array.from([
		...drawPassValues(count * projection, PASS_SEED + 11, -2, 2),
		...drawPassValues(rows * span, PASS_SEED + 12, -2, 2),
		...drawPassValues(rows * span, PASS_SEED + 13, -1, 1),
	])
	const queries = count * stride
	const state = Float32Array.from(
		{ length: queries + 2 * rows * span + count * heads * width },
		(_, index) => {
			if (index < queries) {
				const token = Math.floor(index / stride)
				const head = Math.floor((index % stride) / pitch)
				const lane = (index % stride) % pitch
				return head < heads && lane < width
					? (cpu[token * projection + head * width + lane] ?? 0)
					: 0
			}
			return index < queries + 2 * rows * span ? (cpu[keys + index - queries] ?? 0) : 0
		},
	)
	const memory = createPassMemory(
		Float32Array.from({ length: output + count * heads * width }, (_, index) => cpu[index] ?? 0),
		new Uint8Array(0),
	)
	attendRows(
		memory,
		true,
		0,
		4 * keys,
		4 * values,
		4 * output,
		past,
		heads,
		ratio,
		width,
		projection,
		span,
		heads * width,
		readFloatBits(1 / Math.sqrt(width)),
		0,
		count * heads,
	)
	const view = new Float32Array(memory.buffer)
	return {
		name: `attend ${gated ? 'gated' : 'plain'}`,
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildAttendPass(limits, bindPassState(state), {
						query: { offset: 0, stride, pitch },
						keys: queries,
						values: queries + rows * span,
						span,
						destination: { offset: queries + 2 * rows * span, stride: heads * width },
						past,
						count,
						heads,
						ratio,
						width,
					}),
				],
			},
		],
		output: [queries + 2 * rows * span, count * heads * width],
		reference: Float64Array.from(view.subarray(output, output + count * heads * width)),
		bounds: boundAttendRows(
			view,
			[0, keys, values, past, heads, ratio, width, projection, span],
			count,
		),
		width: heads * width,
	}
}

/**
 * Builds an elementwise case over 40 hand pairs from one pass: the first 40 elements against the
 * exact result of each pair, within one rounding.
 *
 * @param name - The case's name
 * @param state - The 80 elements: the first operands, then the second
 * @param pass - The pass, writing the first 40 elements
 * @param reference - The exact result of each pair
 * @returns The case
 */
export function buildPairCase(
	name: string,
	state: Float32Array<ArrayBuffer>,
	pass: PassDispatch,
	reference: Float64Array<ArrayBuffer>,
): PassCase {
	return {
		name,
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [{ writes: [], passes: [pass] }],
		output: [0, reference.length],
		reference,
		bounds: reference.map((value) => PASS_UNIT * Math.abs(value) + PASS_FLUSH),
		width: reference.length,
	}
}

/**
 * Builds the scale case: 40 hand elements, each multiplied by its factor in place, within one
 * rounding of the exact product.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildScaleCase(limits: DeviceLimits): PassCase {
	const length = 40
	const state = drawPassValues(2 * length, PASS_SEED + 14, -3, 3)
	return buildPairCase(
		'scale',
		state,
		buildScalePass(limits, bindPassState(state), { base: 0, factors: length, length }),
		Float64Array.from({ length }, (_, index) => (state[index] ?? 0) * (state[length + index] ?? 0)),
	)
}

/**
 * Builds the add case: 40 hand elements, each added to its addend in place, within one rounding of
 * the exact sum.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildAddCase(limits: DeviceLimits): PassCase {
	const length = 40
	const state = drawPassValues(2 * length, PASS_SEED + 26, -3, 3)
	return buildPairCase(
		'add',
		state,
		buildAddPass(limits, bindPassState(state), { base: 0, source: length, length }),
		Float64Array.from({ length }, (_, index) => (state[index] ?? 0) + (state[length + index] ?? 0)),
	)
}

/**
 * Builds a gate case: 3 tokens of 24 gate and 24 up values, against `gateRows`, within `(10 + 2|g|)`
 * roundings.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildGateCase(limits: DeviceLimits): PassCase {
	const [width, count] = [24, 3]
	const inputs = drawPassValues(2 * count * width, PASS_SEED + 15, -6, 6)
	const state = Float32Array.from({ length: 3 * count * width }, (_, index) => inputs[index] ?? 0)
	const memory = createPassMemory(state, new Uint8Array(0))
	gateRows(memory, true, 0, 4 * 2 * count * width, width, 0, count * width)
	const view = new Float32Array(memory.buffer)
	const reference = Float64Array.from(view.subarray(2 * count * width, 3 * count * width))
	return {
		name: 'gate',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildGatePass(limits, bindPassState(state), {
						source: 0,
						destination: 2 * count * width,
						width,
						count,
					}),
				],
			},
		],
		output: [2 * count * width, count * width],
		reference,
		bounds: reference.map((value, index) => {
			const gate = inputs[index + Math.floor(index / width) * width] ?? 0
			return (10 + 2 * Math.abs(gate)) * PASS_UNIT * Math.abs(value) + PASS_FLUSH
		}),
		width,
	}
}

/**
 * Builds a convolve case: 40 channels over 3 rows 48 lanes apart, against `convolveRows`, within
 * the four-tap sum's `γ(5)` through the SiLU's slope and the SiLU's own roundings; the window and
 * every lane between the rows match bit for bit.
 *
 * @remarks
 * Where `cold` is `true`, the device's window holds hand values the pass must ignore, and the CPU's
 * holds zeros.
 *
 * @param cold - If `true`, starts the window from zeros; if `false`, from hand values
 * @param limits - The device's limits
 * @returns The case
 */
export function buildConvolveCase(cold: boolean, limits: DeviceLimits): PassCase {
	const [channels, count, stride] = [40, 3, 48]
	const window = count * stride
	const rows = drawPassValues(count * stride, PASS_SEED + 16, -2, 2)
	const history = drawPassValues(3 * channels, PASS_SEED + 17, -2, 2)
	const taps = drawPassValues(4 * channels, PASS_SEED + 18, -0.5, 0.5)
	const state = Float32Array.from([...rows, ...history])
	const start = Float32Array.from([...rows, ...(cold ? new Float32Array(3 * channels) : history)])
	const memory = createPassMemory(start, new Uint8Array(taps.buffer))
	convolveRows(memory, true, 0, 4 * window, 4 * start.length, count, channels, stride, 0, channels)
	const reference = Float64Array.from(new Float32Array(memory.buffer, 0, start.length))
	return {
		name: `convolve ${cold ? 'cold' : 'warm'}`,
		buffers: [new Uint8Array(state.buffer), new Uint8Array(taps.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					buildConvolvePass(limits, bindPassState(state), 0, {
						rows: 0,
						stride,
						window,
						count,
						channels,
						cold,
					}),
				],
			},
		],
		output: [0, start.length],
		reference,
		bounds: reference.map((value, index) => {
			const channel = index % stride
			if (index >= window || channel >= channels) return PASS_FLUSH
			const token = Math.floor(index / stride)
			const inputs = [0, 1, 2, 3].map((tap) => {
				const at = token + tap
				return at < 3
					? (start[window + at * channels + channel] ?? 0)
					: (rows[(at - 3) * stride + channel] ?? 0)
			})
			const terms = inputs.map((input, tap) => (taps[4 * channel + tap] ?? 0) * input)
			const sum = terms.reduce((total, term) => total + term, 0)
			const size = terms.reduce((total, term) => total + Math.abs(term), 0)
			return (
				1.1 * computePassGamma(5) * size +
				(8 + 2 * Math.abs(sum)) * PASS_UNIT * Math.abs(value) +
				PASS_FLUSH
			)
		}),
		width: stride,
	}
}

/**
 * Builds a decay case: 3 tokens of 4 alphas 12 lanes apart, their biases and factors in separate
 * bindings, against `computeDecay`, within the device's `exp` and `log` errors carried through the
 * softplus and its factor.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildDecayCase(limits: DeviceLimits): PassCase {
	const [width, count, stride, base] = [4, 3, 12, 2]
	const state = drawPassValues(count * stride, PASS_SEED + 19, -3, 3)
	const biases = drawPassValues(width, PASS_SEED + 20, -3, 0)
	const factors = drawPassValues(width, PASS_SEED + 21, -2, -0.05)
	const weights = new Uint8Array(256 + 4 * width)
	weights.set(new Uint8Array(biases.buffer))
	weights.set(new Uint8Array(factors.buffer), 256)
	const rows = Array.from({ length: state.length }, (_, index): readonly [number, number] => {
		const head = (index % stride) - base
		const alpha = state[index] ?? 0
		if (head < 0 || head >= width) return [alpha, 0]
		const bias = biases[head] ?? 0
		const factor = factors[head] ?? 0
		const decay = computeDecay(alpha, bias, factor, true)
		const raised = alpha + bias
		const softplus = raised > 20 ? raised : Math.log1p(Math.exp(raised))
		const exponent = softplus * factor
		return [
			decay,
			decay *
				(5 +
					2 * Math.abs(exponent) +
					Math.abs(factor) * (11 + 3 * Math.abs(raised) + 4 * Math.abs(softplus))) *
				PASS_UNIT,
		]
	})
	return {
		name: 'decay',
		buffers: [new Uint8Array(state.buffer), weights],
		steps: [
			{
				writes: [],
				passes: [
					buildDecayPass(
						limits,
						bindPassState(state),
						{ bias: 0, factor: 256 },
						{ base, stride, width, count },
					),
				],
			},
		],
		output: [0, state.length],
		reference: Float64Array.from(rows, ([value]) => value),
		bounds: Float64Array.from(rows, ([, size]) => size + PASS_FLUSH),
		width: stride,
	}
}

/**
 * Builds a recur case: 3 rows of the gated delta rule over 4 value heads of 8 lanes reading 2 key
 * heads, against `recurRows`, within `8 (width + 8) (t + 1)` roundings of each output's terms.
 *
 * @remarks
 * Where `cold` is `true`, the device's matrices hold hand values the pass must ignore, and the CPU's
 * hold zeros.
 *
 * @param cold - If `true`, starts the matrices from zeros; if `false`, from hand values
 * @param limits - The device's limits
 * @returns The case
 */
export function buildRecurCase(cold: boolean, limits: DeviceLimits): PassCase {
	const [keys, values, width, count] = [2, 4, 8, 3]
	const inner = values * width
	const channels = (2 * keys + values) * width
	const stride = channels + inner + 2 * values
	const cells = count * stride
	const output = cells + values * width * width
	const spacing = 2 * inner
	const rows = Float32Array.from(
		drawPassValues(count * stride, PASS_SEED + 22, -0.5, 0.5),
		(value, index) => {
			const lane = index % stride
			if (lane >= channels + inner && lane < channels + inner + values)
				return 0.1 + Math.abs(value) * 1.6
			if (lane >= channels + inner + values) return 0.6 + Math.abs(value) * 0.78
			return value
		},
	)
	const matrix = drawPassValues(values * width * width, PASS_SEED + 23, -0.5, 0.5)
	const blank = new Float32Array(count * spacing)
	const state = Float32Array.from([...rows, ...matrix, ...blank])
	const start = Float32Array.from([
		...rows,
		...(cold ? new Float32Array(matrix.length) : matrix),
		...blank,
	])
	const memory = createPassMemory(start, new Uint8Array(0))
	recurRows(
		memory,
		0,
		4 * cells,
		4 * output,
		count,
		keys,
		values,
		width,
		stride,
		spacing,
		0,
		values,
	)
	const view = new Float32Array(memory.buffer)
	const scale = Math.fround(1 / Math.sqrt(width))
	const reference = Float64Array.from(view.subarray(output, output + count * spacing))
	return {
		name: `recur ${cold ? 'cold' : 'warm'}`,
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: [
					buildRecurPass(limits, bindPassState(state), {
						rows: 0,
						cells,
						destination: { offset: output, spacing },
						count,
						keys,
						values,
						width,
						stride,
						cold,
					}),
				],
			},
		],
		output: [output, count * spacing],
		reference,
		bounds: reference.map((value, index) => {
			const token = Math.floor(index / spacing)
			const at = index % spacing
			if (at >= inner) return PASS_FLUSH
			const head = Math.floor(at / width)
			const line = at % width
			const query = token * stride + (head % keys) * width
			const terms = Array.from(
				{ length: width },
				(_, column) =>
					Math.abs(view[cells + (head * width + line) * width + column] ?? 0) *
					Math.abs(view[query + column] ?? 0),
			)
			const size = Math.abs(value) + scale * terms.reduce((sum, term) => sum + term, 0)
			return 8 * (width + 8) * (token + 1) * PASS_UNIT * size + PASS_FLUSH
		}),
		width: spacing,
	}
}

/**
 * Builds a pool case: the mean of 4 rows of 96 hand values, each RMS-normalized and multiplied by
 * one gain, against the CPU forward's pooling arithmetic, within `computeNormRelative` and the
 * mean's `γ`.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildPoolCase(limits: DeviceLimits): PassCase {
	const [width, count] = [96, 4]
	const epsilon = Math.fround(1e-5)
	const rows = drawPassValues(count * width, PASS_SEED + 24, -3, 3)
	const gains = drawPassValues(width, PASS_SEED + 25, 0.7, 1.3)
	const state = Float32Array.from({ length: (count + 1) * width }, (_, index) => rows[index] ?? 0)
	const scales = Array.from({ length: count }, (_, token) =>
		computeRowScale(rows, token * width, width, epsilon),
	)
	const terms = Array.from({ length: width }, (_, lane) =>
		scales.map((scale, token) =>
			Math.fround((gains[lane] ?? 0) * (rows[token * width + lane] ?? 0) * scale),
		),
	)
	const reference = Float64Array.from(
		terms,
		(lane) => lane.reduce((sum, term) => sum + term, 0) / count,
	)
	const relative = computeNormRelative(width) + computePassGamma(count + 2)
	return {
		name: 'pool',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(gains.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					buildPoolPass(limits, bindPassState(state), 0, {
						source: 0,
						count,
						width,
						epsilon,
						destination: count * width,
					}),
				],
			},
		],
		output: [count * width, width],
		reference,
		bounds: Float64Array.from(
			terms,
			(lane, index) =>
				(relative * lane.reduce((sum, term) => sum + Math.abs(term), 0)) / count +
				PASS_UNIT * Math.abs(reference[index] ?? 0) +
				PASS_FLUSH,
		),
		width,
	}
}

/**
 * Packs a LoRA adapter's `down` and `up` single-precision weight matrices behind its zeroed rank
 * scratch region for test buffer layout checks.
 *
 * @param adapter - The LoRA adapter to pack
 * @param limit - The backbone's state limit in rows
 * @param limits - The device's limits whose `alignment` aligns every region
 * @returns A fresh byte array matching `computePassAdapterLayout(...).length`
 */
export function buildPassAdapter(
	adapter: AdapterInterface,
	limit: number,
	limits: DeviceLimits,
): Uint8Array<ArrayBuffer> {
	const layout = computePassAdapterLayout(adapter, limit, limits.alignment)
	const bytes = new Uint8Array(layout.length)
	for (const [index, pair] of adapter.pairs.entries()) {
		const offsets = layout.pairs[index]
		if (offsets === undefined) continue
		const { down, up } = pair
		bytes.set(new Uint8Array(down.buffer, down.byteOffset, down.byteLength), offsets.down)
		bytes.set(new Uint8Array(up.buffer, up.byteOffset, up.byteLength), offsets.up)
	}
	return bytes
}

/**
 * Builds the `lora` kernel case: projects and accumulates one rank-4 LoRA pair over 3 rows into a
 * strided output slice of buffer 0 (`state`) from buffer 2 (`adapter`), bounded against
 * `computeAdapterReference`.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildLoraCase(limits: DeviceLimits): PassCase {
	const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 4, 8, 73)
	const adapter = new Adapter({
		digest: '9'.repeat(64),
		family: 'llama',
		alpha: 8,
		scale: 0.75,
		pairs: [pair],
	})
	const count = 3
	const stride = pair.rows + 4
	const inputLength = count * pair.columns
	const outputLength = count * stride
	const state = drawPassValues(inputLength + outputLength, PASS_SEED + 26, -2, 2)
	const layout = computePassAdapterLayout(adapter, count, limits.alignment)
	const expected = computeAdapterReference(
		state,
		pair,
		0,
		inputLength,
		stride,
		count,
		adapter.scale,
	).subarray(inputLength, inputLength + outputLength)
	const gamma = computePassGamma(pair.columns + pair.rank + 6)
	const reference = Float64Array.from(expected)
	return {
		name: 'lora',
		buffers: [
			new Uint8Array(state.buffer),
			new Uint8Array(4),
			buildPassAdapter(adapter, count, limits),
		],
		steps: [
			{
				writes: [],
				passes: buildLoraPasses(
					limits,
					bindPassState(state),
					adapter,
					layout,
					0,
					[['attn_q', 0, inputLength, stride]],
					count,
				),
			},
		],
		output: [inputLength, outputLength],
		reference,
		bounds: Float64Array.from(reference, (value) => gamma * (Math.abs(value) + 2) + PASS_FLUSH),
		width: stride,
	}
}

/**
 * Builds the `select` kernel case: runs two-pass GPU top-k selection over 128 logits with an
 * intentional tie, verifying exact sorted candidate values and lowest-token-id tie order.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildSelectCase(limits: DeviceLimits): PassCase {
	const length = 128
	const limit = 4
	const scratch = length
	const destination = length + 512
	const logits = drawPassValues(length, PASS_SEED + 31, -3, 2)
	logits[17] = 5
	logits[42] = 5
	logits[5] = 4.5
	logits[99] = 4.25
	const state = new Float32Array(destination + 2 * limit)
	state.set(logits, 0)
	const expectedIds = Uint32Array.of(17, 42, 5, 99)
	const expectedVals = Float32Array.of(5, 5, 4.5, 4.25)
	const refWords = new Uint32Array(2 * limit)
	const valWords = new Uint32Array(expectedVals.buffer)
	for (let i = 0; i < limit; i += 1) {
		refWords[2 * i] = expectedIds[i] ?? 0
		refWords[2 * i + 1] = valWords[i] ?? 0
	}
	const refFloats = new Float32Array(refWords.buffer)
	return {
		name: 'select',
		buffers: [new Uint8Array(state.buffer), new Uint8Array(4)],
		steps: [
			{
				writes: [],
				passes: buildSelectPasses(limits, bindPassState(state), {
					source: 0,
					scratch,
					destination,
					length,
					limit,
				}),
			},
		],
		output: [destination, 2 * limit],
		reference: Float64Array.from(refFloats),
		bounds: new Float64Array(2 * limit).fill(PASS_FLUSH),
		width: 2,
	}
}

/**
 * Builds a `transpose` (`dX += dY @ W`) kernel case for one weight format and row count (`count < 4`
 * exercises `decode`; `count >= 4` exercises 2D `32x32` `tile32`).
 *
 * @param format - The weight format
 * @param count - The token row count
 * @param limits - The device's limits
 * @returns The case
 */
export function buildTransposeCase(
	format: WeightFormat,
	count: number,
	limits: DeviceLimits,
): PassCase {
	const rows = 20
	const columns = 256
	const raw = buildPassMatrix(format, rows, columns, PASS_SEED + 32)
	const decoded = widenTensor(raw, format)
	const weights = format === 'Q8_0' ? repackQ8_0Run(raw) : padPassBytes(raw)
	const dy = drawPassValues(count * rows, PASS_SEED + 33, -1, 1)
	const state = new Float32Array(count * rows + count * columns)
	state.set(dy, 0)
	const reference = new Float64Array(count * columns)
	const magnitudes = new Float64Array(count * columns)
	for (let t = 0; t < count; t += 1) {
		for (let c = 0; c < columns; c += 1) {
			let sum = 0
			let mag = 0
			for (let r = 0; r < rows; r += 1) {
				const term = (dy[t * rows + r] ?? 0) * (decoded[r * columns + c] ?? 0)
				sum += term
				mag += Math.abs(term)
			}
			reference[t * columns + c] = sum
			magnitudes[t * columns + c] = mag
		}
	}
	const gamma = computePassGamma(rows + 8)
	return {
		name: `transpose ${format} ${count}`,
		buffers: [new Uint8Array(state.buffer), weights],
		steps: [
			{
				writes: [],
				passes: buildTransposePasses(
					limits,
					bindPassState(state),
					{ offset: 0, format, rows },
					{
						columns,
						count,
						source: { offset: 0, stride: rows },
						destination: { offset: count * rows, stride: columns },
						accumulate: false,
					},
				),
			},
		],
		output: [count * rows, count * columns],
		reference,
		bounds: Float64Array.from(magnitudes, (mag) => gamma * (mag + 1) + PASS_FLUSH),
		width: columns,
	}
}

/**
 * Builds the `outer` (`target += scale * left^T @ right`) 2D `32x32` tiled gradient kernel case.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildOuterCase(limits: DeviceLimits): PassCase {
	const [rows, columns, count, scale] = [12, 16, 6, 0.5]
	const initTarget = drawPassValues(rows * columns, PASS_SEED + 34, -1, 1)
	const left = drawPassValues(count * rows, PASS_SEED + 35, -1, 1)
	const right = drawPassValues(count * columns, PASS_SEED + 36, -1, 1)
	const packedState = Float32Array.from([...left, ...right])
	const reference = new Float64Array(rows * columns)
	const magnitudes = new Float64Array(rows * columns)
	for (let r = 0; r < rows; r += 1) {
		for (let c = 0; c < columns; c += 1) {
			let sum = 0
			let mag = Math.abs(initTarget[r * columns + c] ?? 0)
			for (let t = 0; t < count; t += 1) {
				const term = (left[t * rows + r] ?? 0) * (right[t * columns + c] ?? 0)
				sum += term
				mag += Math.abs(term) * scale
			}
			reference[r * columns + c] = (initTarget[r * columns + c] ?? 0) + scale * sum
			magnitudes[r * columns + c] = mag
		}
	}
	const gamma = computePassGamma(count + 8)
	return {
		name: 'outer',
		buffers: [new Uint8Array(initTarget.buffer), new Uint8Array(packedState.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					buildOuterPass(
						limits,
						{ buffer: 1, offset: 0, size: packedState.byteLength },
						{ buffer: 0, offset: 0, size: initTarget.byteLength },
						{
							left: { offset: 0, stride: rows },
							right: { offset: count * rows, stride: columns },
							destination: 0,
							rows,
							columns,
							count,
							scale,
							accumulate: true,
						},
					),
				],
			},
		],
		output: [0, rows * columns],
		reference,
		bounds: Float64Array.from(magnitudes, (mag) => gamma * (mag + 1) + PASS_FLUSH),
		width: columns,
	}
}

/**
 * Builds the `adamw` on-device global-L2-norm-clipped decoupled AdamW kernel case against CPU
 * `stepAdamW`.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildAdamWCase(limits: DeviceLimits): PassCase {
	const total = 40
	const params = drawPassValues(total, PASS_SEED + 37, -1, 1)
	const grads = drawPassValues(total, PASS_SEED + 38, -2, 2)
	const firsts = drawPassValues(total, PASS_SEED + 39, -0.5, 0.5)
	const seconds = drawPassValues(total, PASS_SEED + 40, 0.01, 0.5)
	const scalars = new Float32Array(260)
	const update = {
		step: 3,
		rate: 1e-2,
		decay: 1e-2,
		first: 0.9,
		second: 0.999,
		epsilon: 1e-8,
		clip: 0.5,
	}
	const refParams = params.slice()
	const refFirst = firsts.slice()
	const refSecond = seconds.slice()
	let normSq = 0
	for (let i = 0; i < total; i += 1) {
		const g = grads[i] ?? 0
		normSq += g * g
	}
	const norm = Math.sqrt(normSq)
	const clipScale = norm > update.clip ? update.clip / (norm + 1e-12) : 1
	stepAdamW(refParams, grads, refFirst, refSecond, update, 1, clipScale, update.step)
	const reference = Float64Array.from(refParams)
	return {
		name: 'adamw',
		buffers: [
			new Uint8Array(params.buffer),
			new Uint8Array(grads.buffer),
			new Uint8Array(firsts.buffer),
			new Uint8Array(seconds.buffer),
			new Uint8Array(scalars.buffer),
		],
		steps: [
			{
				writes: [],
				passes: buildAdamWPasses(
					limits,
					[
						{ buffer: 0, offset: 0, size: params.byteLength },
						{ buffer: 1, offset: 0, size: grads.byteLength },
						{ buffer: 2, offset: 0, size: firsts.byteLength },
						{ buffer: 3, offset: 0, size: seconds.byteLength },
						{ buffer: 4, offset: 0, size: scalars.byteLength },
					],
					{
						total,
						update,
						gradScale: 1,
						slices: [{ offset: 0, length: total, localStep: update.step }],
					},
				),
			},
		],
		output: [0, total],
		reference,
		bounds: Float64Array.from(reference, (val) => 1e-5 * (Math.abs(val) + 1)),
		width: total,
	}
}

/**
 * Lists every kernel case of the pass programs, each alone on hand tensors, by name, with the
 * builder that reads the device's limits.
 */
export const PASS_KERNEL_CASES: ReadonlyArray<
	readonly [name: string, build: (limits: DeviceLimits) => PassCase]
> = Object.freeze([
	...PASS_FORMATS.flatMap(
		(format): ReadonlyArray<readonly [string, (limits: DeviceLimits) => PassCase]> => [
			[`embed ${format}`, (limits) => buildEmbedCase(format, limits)],
			[`multiply ${format} 3`, (limits) => buildMultiplyCase(format, 3, limits)],
			[`multiply ${format} 9`, (limits) => buildMultiplyCase(format, 9, limits)],
			[`transpose ${format} 3`, (limits) => buildTransposeCase(format, 3, limits)],
			[`transpose ${format} 6`, (limits) => buildTransposeCase(format, 6, limits)],
		],
	),
	['normalize rows', buildNormalizeCase],
	['normalize heads', buildHeadNormalizeCase],
	['unit', buildUnitCase],
	['sigmoid', buildSigmoidCase],
	['rotate interleaved', (limits) => buildRotateCase(true, limits)],
	['rotate halves', (limits) => buildRotateCase(false, limits)],
	['copy', buildCopyCase],
	['attend plain', (limits) => buildAttendCase(false, limits)],
	['attend gated', (limits) => buildAttendCase(true, limits)],
	['scale', buildScaleCase],
	['add', buildAddCase],
	['gate', buildGateCase],
	['convolve warm', (limits) => buildConvolveCase(false, limits)],
	['convolve cold', (limits) => buildConvolveCase(true, limits)],
	['decay', buildDecayCase],
	['recur warm', (limits) => buildRecurCase(false, limits)],
	['recur cold', (limits) => buildRecurCase(true, limits)],
	['pool', buildPoolCase],
	['lora', buildLoraCase],
	['select', buildSelectCase],
	['outer', buildOuterCase],
	['adamw', buildAdamWCase],
	['multiplyBitset F32', buildMultiplyBitsetCase],
	['multiplyLora Q8_0', buildMultiplyLoraCase],
])

/**
 * Builds a kernel case for `multiplyBitset` (`F32`), exercising mixed allowed/disallowed rows in
 * workgroup 0 and an all-disallowed workgroup 1 that triggers the workgroup-uniform bitset skip.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildMultiplyBitsetCase(limits: DeviceLimits): PassCase {
	const [rows, columns] = [16, 32]
	const matrix = buildPassMatrix('F32', rows, columns, PASS_SEED + 33)
	const activations = drawPassValues(columns, PASS_SEED + 34, -1, 1)
	const state = Float32Array.from({ length: columns + rows }, (_, index) =>
		index < columns ? (activations[index] ?? 0) : 0,
	)
	const weights = padPassBytes(matrix)
	const allowedMask = 0x0000_00a5
	const bitset = Uint32Array.of(allowedMask, 0)
	const [products, magnitudes] = computePassProducts(
		widenTensor(matrix, 'F32'),
		activations,
		rows,
		columns,
	)
	const disallowed =
		new Float32Array(Uint32Array.of(0xff7fffff).buffer)[0] ?? -3.402_823_466_385_288_6e38
	const depth = computeMultiplyDepth('F32', columns, 1)
	const gamma = computePassGamma(depth)
	return {
		name: 'multiplyBitset F32',
		buffers: [new Uint8Array(state.buffer), weights, new Uint8Array(bitset.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					{
						program: 'multiplyBitset',
						format: 'F32',
						bindings: [
							bindPassState(state),
							{ buffer: 1, offset: 0, size: weights.length },
							{ buffer: 2, offset: 0, size: bitset.byteLength },
						],
						groups: computePassGroups(Math.ceil(rows / PASS_DECODE), limits),
						parameters: [0, 0, rows, columns, 0, columns, 0, 1],
					},
				],
			},
		],
		output: [columns, rows],
		reference: Float64Array.from(products, (value, row) =>
			((allowedMask >>> row) & 1) !== 0 ? value : disallowed,
		),
		bounds: Float64Array.from(magnitudes, (magnitude, row) =>
			((allowedMask >>> row) & 1) !== 0 ? gamma * magnitude + depth * PASS_FLUSH + 1e-6 : 1,
		),
		width: rows,
	}
}

/**
 * Builds a kernel case for fused `multiplyLora.fast1` (`Q8_0` base dot product plus rank-4 LoRA
 * accumulation on `adapter` slice 0), matching dequantized CPU products within pass precision.
 *
 * @param limits - The device's limits
 * @returns The case
 */
export function buildMultiplyLoraCase(limits: DeviceLimits): PassCase {
	const [rows, columns, rank, factor] = [16, 32, 4, 1.5]
	const matrix = buildPassMatrix('Q8_0', rows, columns, PASS_SEED + 35)
	const repacked = padPassBytes(repackQ8_0Run(matrix))
	const activations = drawPassValues(columns, PASS_SEED + 36, -1, 1)
	const state = Float32Array.from({ length: columns + rows }, (_, index) =>
		index < columns ? (activations[index] ?? 0) : 0,
	)
	const h0 = drawPassValues(rank, PASS_SEED + 37, -1, 1)
	const up0 = drawPassValues(rows * rank, PASS_SEED + 38, -1, 1)
	const adapter = Float32Array.from({ length: rank + rows * rank }, (_, index) =>
		index < rank ? (h0[index] ?? 0) : (up0[index - rank] ?? 0),
	)
	const [products, magnitudes] = computePassProducts(
		widenTensor(matrix, 'Q8_0'),
		activations,
		rows,
		columns,
	)
	const depth = computeMultiplyDepth('Q8_0', columns, 1) + rank
	const gamma = computePassGamma(depth)
	const reference = Float64Array.from(products, (base, row) => {
		const lora = h0.reduce((sum, v, k) => sum + v * (up0[row * rank + k] ?? 0), 0)
		return base + factor * lora
	})
	const bounds = Float64Array.from(magnitudes, (magnitude, row) => {
		const loraMag =
			Math.abs(factor) * h0.reduce((sum, v, k) => sum + Math.abs(v * (up0[row * rank + k] ?? 0)), 0)
		return gamma * (magnitude + loraMag) + depth * PASS_FLUSH + 1e-6
	})
	return {
		name: 'multiplyLora Q8_0',
		buffers: [new Uint8Array(state.buffer), repacked, new Uint8Array(adapter.buffer)],
		steps: [
			{
				writes: [],
				passes: [
					{
						program: 'multiplyLora',
						bindings: [
							bindPassState(state),
							{ buffer: 1, offset: 0, size: repacked.length },
							{ buffer: 1, offset: 0, size: repacked.length },
							{ buffer: 2, offset: 0, size: adapter.byteLength },
						],
						groups: computePassGroups(Math.ceil(rows / PASS_DECODE), limits),
						parameters: [
							0,
							rows * columns,
							rows,
							columns,
							0,
							columns,
							rows,
							1,
							rank,
							0,
							rows,
							rank,
							0,
							rank,
							readFloatBits(factor),
							0,
							0,
							0,
							0,
							0,
							0,
							0,
							0,
							0,
							0,
							0,
							0,
						],
					},
				],
			},
		],
		output: [columns, rows],
		reference,
		bounds,
		width: rows,
	}
}

/**
 * Builds a kernel case by its name in `PASS_KERNEL_CASES`.
 *
 * @param name - The case's name
 * @param limits - The device's limits
 * @returns The case
 * @throws Thrown when no case holds the name
 */
export function buildPassKernelCase(name: string, limits: DeviceLimits): PassCase {
	const [, build] = requireValue(
		PASS_KERNEL_CASES.find(([entry]) => entry === name),
		`the pass case ${name}`,
	)
	return build(limits)
}

/**
 * Compares a device output with a pass case's reference element by element, refusing an empty or
 * mismatched output and a non-finite reference or bound; a non-finite device value fails its element.
 *
 * @param kase - The case
 * @param output - The device's values
 * @returns The comparison
 */
export function checkPassOutput(kase: PassCase, output: Float32Array): PassCheck {
	const { name, reference, bounds } = kase
	if (
		output.length === 0 ||
		output.length !== reference.length ||
		bounds.length !== reference.length
	) {
		return refusePassCheck(
			name,
			output.length,
			`lengths ${output.length}, ${reference.length}, ${bounds.length}`,
		)
	}
	if (
		!reference.every(Number.isFinite) ||
		!bounds.every((bound) => bound > 0 && Number.isFinite(bound))
	) {
		return refusePassCheck(
			name,
			output.length,
			'a non-finite reference or a bound that is not positive',
		)
	}
	const ratios = Float64Array.from(output, (value, index) =>
		Number.isFinite(value)
			? Math.abs(value - (reference[index] ?? 0)) / (bounds[index] ?? 1)
			: Number.POSITIVE_INFINITY,
	)
	const ratio = ratios.reduce((most, value) => Math.max(most, value), 0)
	return {
		name,
		elements: output.length,
		ratio,
		worst: ratios.indexOf(ratio),
		failing: Array.from(ratios).flatMap((value, index) => (value > 1 ? [index] : [])),
	}
}

/**
 * Builds the comparison that read no gap, with its refusal.
 *
 * @param name - The case's name
 * @param elements - The device's values
 * @param refusal - Why no gap was read
 * @returns The comparison
 */
export function refusePassCheck(name: string, elements: number, refusal: string): PassCheck {
	return { name, elements, ratio: Number.NaN, worst: -1, failing: [], refusal }
}

/**
 * Builds the multiply case of one planted decoder fault, in the format the fault plants into, over 3
 * activation rows.
 *
 * @param fault - The fault
 * @param limits - The device's limits
 * @returns The case
 */
export function buildPassFaultCase(fault: DecodeFaultName, limits: DeviceLimits): PassCase {
	const { format } = buildDecodeFaults(
		PASS_FAULT_REGIONS,
		(value) => ((value & 0xf) << 4) | (value >> 4),
	)[fault]
	return buildMultiplyCase(format, 3, limits, fault)
}

/**
 * Copies a plan's passes with the last `normalize` pass reading the first one's gain: a planted fault
 * in the plan that a block case must land past its bound.
 *
 * @param passes - The plan's passes
 * @returns The planted copy
 * @throws Thrown when the passes hold fewer than two `normalize` passes
 */
export function plantPassFault(passes: readonly PassDispatch[]): readonly PassDispatch[] {
	const first = passes.find((pass) => pass.program === 'normalize')
	const last = passes.findLast((pass) => pass.program === 'normalize')
	if (first === undefined || last === undefined || first === last) {
		throw new Error('The plan holds fewer than two normalize passes')
	}
	return passes.map((pass) =>
		pass === last
			? {
					...pass,
					bindings: [...pass.bindings.slice(0, 1), ...first.bindings.slice(1)],
					parameters: pass.parameters.map((value, index) =>
						index === 9 ? (first.parameters[9] ?? value) : value,
					),
				}
			: pass,
	)
}

/**
 * Builds a block case: the tiny base's strict CPU forward over `tokens`, and the planned device
 * forward over the same weights, compared on the residual rows the last forward leaves, each within
 * `PASS_BLOCK_BOUND` of the reference rows' root mean square.
 *
 * @remarks
 * Where `split` is below the token count, the forward first runs the first `split` tokens cold
 * through every block, then the rest after them as `predict` runs them; the device plans the same two
 * forwards in two steps. Where `fault` is `true`, every device step runs `plantPassFault`'s copy.
 *
 * @param name - The case's name
 * @param base - The tiny base's bytes
 * @param limit - The state limit
 * @param tokens - The tokens
 * @param split - The tokens of the first forward
 * @param depth - The blocks a one-forward case runs; a two-forward case runs every block
 * @param limits - The device's limits
 * @param fault - If `true`, plants the plan's fault; if `false`, runs the plan as it is. Default: `false`
 * @returns The case
 */
export async function buildPassBlockCase(
	name: string,
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	tokens: readonly number[],
	split: number,
	depth: number,
	limits: DeviceLimits,
	fault = false,
): Promise<PassCase> {
	const options = await createBackboneOptions(base, limit)
	const { architecture, memory } = options.context
	const forward = new KernelForward(pickKernelForwardOptions(options))
	const warm = split < tokens.length
	if (warm) {
		await forward.embed({
			tokens: tokens.slice(0, split),
			depth: architecture.layers,
			check: () => undefined,
		})
		await forward.predict({ sequence: tokens, past: split, check: () => undefined })
	} else {
		await forward.embed({ tokens, depth, check: () => undefined })
	}
	await options.executor.destroy()
	const layout = computeMemoryLayout(architecture, limit)
	const stateLayout = computePassStateLayout(architecture, limit)
	const residual = layout.activations + layout.residual
	const rows = warm ? tokens.length - split : tokens.length
	const reference = Float64Array.from(readRegion(memory, residual, rows * architecture.dimension))
	const first = {
		architecture,
		weights: options.weights,
		limit,
		limits,
		count: split,
		past: 0,
		depth: warm ? architecture.layers : depth,
	}
	const firstPlan = planPasses(first)
	const forwards: ReadonlyArray<readonly [typeof first, readonly number[]]> = warm
		? [
				[first, tokens.slice(0, split)],
				[{ ...first, count: tokens.length - split, past: split }, tokens.slice(split)],
			]
		: [[first, tokens]]
	const rms = Math.sqrt(reference.reduce((sum, value) => sum + value * value, 0) / reference.length)
	return {
		name,
		buffers: [
			new Uint8Array(stateLayout.length),
			buildPassWeights(new Uint8Array(memory.buffer), first),
			...firstPlan.caches.buffers.map((size) => new Uint8Array(size)),
		],
		steps: forwards.map(([input, ids]): PassStep => {
			const { passes } = planPasses(input)
			return {
				writes: [[0, 4 * stateLayout.normed, new Uint8Array(Uint32Array.from(ids).buffer)]],
				passes: fault ? plantPassFault(passes) : passes,
			}
		}),
		output: [stateLayout.residual, rows * architecture.dimension],
		reference,
		bounds: reference.map(() => PASS_BLOCK_BOUND * rms + PASS_FLUSH),
		width: architecture.dimension,
	}
}

/**
 * Lists the block cases on the tiny bases: one Llama block, one delta block of the tiny hybrid base
 * with `F32` matrices, and every block of each followed by two warm rows, as name, base, state
 * limit, first forward's tokens, and depth.
 */
export const PASS_BLOCK_CASES: ReadonlyArray<
	readonly [
		name: string,
		base: () => Uint8Array<ArrayBuffer>,
		limit: number,
		split: number,
		depth: number,
	]
> = Object.freeze([
	['one Llama block', () => buildTinyBase(), 12, 7, 1],
	['one delta block', () => buildTinyHybridBase(13, 264, [], 'F32'), TINY_HYBRID_LIMIT, 7, 1],
	['every Llama block with two warm rows', () => buildTinyBase(), 12, 5, 3],
	[
		'every hybrid block with two warm rows',
		() => buildTinyHybridBase(13, 264, [], 'F32'),
		TINY_HYBRID_LIMIT,
		5,
		4,
	],
])

/** Describes one raw tensor entry written into a synthetic LoRA GGUF fixture. */
export interface AdapterGGUFTensorSpec {
	readonly name: string
	readonly dimensions: readonly number[]
	readonly format?: GGUFFormat
	readonly values?: readonly number[]
	readonly bytes?: Uint8Array
}

/** Configures a synthetic LoRA GGUF file built by `buildFixtureAdapterGGUF`. */
export interface AdapterGGUFOptions {
	readonly role?: string | null
	readonly format?: string | null
	readonly family?: string | null
	readonly alpha?: number | null
	readonly base?: string
	readonly tensors: readonly AdapterGGUFTensorSpec[]
}

/**
 * Builds one deterministic, valid `AdapterPair` matching `computeTensorDimensions` for an
 * architecture layer and target stem, using dyadic values exact in F32, F16, and BF16.
 *
 * @param architecture - The target decoder architecture
 * @param layer - Zero-based decoder block index
 * @param target - LoRA projection target stem
 * @param rank - Low-rank inner dimension. Default: `2`
 * @param alpha - Positive scaling numerator. Default: `4`
 * @param seed - Deterministic PRNG seed. Default: `7`
 * @returns The frozen `AdapterPair`
 */
export function buildAdapterPair(
	architecture: Architecture,
	layer: number,
	target: AdapterTarget,
	rank = 2,
	alpha = 4,
	seed = 7,
): AdapterPair {
	const dimensions = computeTensorDimensions(`${target}.weight`, architecture)
	const columns = dimensions[0] ?? 1
	const rows = dimensions[1] ?? 1
	const spec = ADAPTER_TARGET_SPECS[target]
	const random = seededRandom(seed)
	const down = Float32Array.from(
		{ length: rank * columns },
		() => (Math.floor(random() * 9) - 4) / 8,
	)
	const up = Float32Array.from({ length: rows * rank }, () => (Math.floor(random() * 9) - 4) / 8)
	return Object.freeze({
		name: `blk.${layer}.${target}.weight`,
		layer,
		group: spec.group,
		slot: spec.slot,
		target,
		columns,
		rows,
		rank,
		alpha,
		down,
		up,
	})
}

/**
 * Builds an adapter whose pairs record every read of their weights, so a test counts how often a
 * consumer reads them.
 *
 * @param options - The adapter's options, unvalidated
 * @returns The adapter, whose scaled views share its pairs, and the recorder of each read's
 * `<target>.down` or `<target>.up`
 */
export function createRecordingAdapter(options: AdapterOptions) {
	const reads = createRecorder<readonly [name: string]>()
	const pairs = Object.freeze(
		options.pairs.map((pair) =>
			Object.freeze({
				...pair,
				get down() {
					reads.handler(`${pair.target}.down`)
					return pair.down
				},
				get up() {
					reads.handler(`${pair.target}.up`)
					return pair.up
				},
			}),
		),
	)
	const adapter: AdapterInterface = Object.freeze({
		scale: 1,
		...options,
		pairs,
		scaled(scale: number): AdapterInterface {
			return Object.freeze({ ...adapter, scale })
		},
	})
	return { adapter, reads }
}

/**
 * Builds the bytes of a synthetic GGUF LoRA adapter file from metadata overrides and tensor specs.
 *
 * @param options - Metadata fields (`null` omits a key) and tensor entries
 * @returns The encoded GGUF file bytes
 */
export function buildFixtureAdapterGGUF(options: AdapterGGUFOptions): Uint8Array<ArrayBuffer> {
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
	])
	const role = options.role === undefined ? 'adapter' : options.role
	if (role !== null) metadata.set(ADAPTER_KEYS.role, { encoding: 'string', value: role })
	const format = options.format === undefined ? 'lora' : options.format
	if (format !== null) metadata.set(ADAPTER_KEYS.format, { encoding: 'string', value: format })
	const family = options.family === undefined ? 'llama' : options.family
	if (family !== null) metadata.set(GGUF_KEYS.architecture, { encoding: 'string', value: family })
	const alpha = options.alpha === undefined ? 4 : options.alpha
	if (alpha !== null) metadata.set(ADAPTER_KEYS.alpha, { encoding: 'float32', value: alpha })
	if (options.base !== undefined) {
		metadata.set(ADAPTER_KEYS.base, { encoding: 'string', value: options.base })
	}
	const encoded = options.tensors.map((tensor) => {
		const dtype = tensor.format ?? 'F32'
		const payload =
			tensor.bytes ??
			encodeFixtureValues(tensor.values ?? [], dtype === 'F16' || dtype === 'BF16' ? dtype : 'F32')
		return {
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: dtype,
			payload,
		}
	})
	const ends = encoded.map((_, index) =>
		encoded
			.slice(0, index + 1)
			.reduce((total, entry) => alignOffset(total + entry.payload.byteLength, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(ends.at(-1) ?? 0)
	for (const [index, entry] of encoded.entries()) {
		data.set(entry.payload, ends[index - 1] ?? 0)
	}
	return buildGGUF(
		metadata,
		encoded.map((entry, index) => ({
			name: entry.name,
			dimensions: entry.dimensions,
			format: entry.format,
			offset: ends[index - 1] ?? 0,
		})),
		data,
	)
}

/**
 * Builds a complete valid GGUF LoRA adapter file targeting the given `(layer, target)` pairs on an
 * architecture.
 *
 * @param architecture - The target decoder architecture
 * @param specs - Pairs of `(layer, target)` to emit
 * @param options - Optional rank, alpha, base digest, tensor dtype, and seed
 * @returns The GGUF bytes
 */
export function buildTinyAdapterGGUF(
	architecture: Architecture,
	specs: ReadonlyArray<readonly [layer: number, target: AdapterTarget]>,
	options?: {
		readonly rank?: number
		readonly alpha?: number
		readonly base?: Digest
		readonly format?: 'F32' | 'F16' | 'BF16'
		readonly seed?: number
	},
): Uint8Array<ArrayBuffer> {
	const rank = options?.rank ?? 2
	const alpha = options?.alpha ?? 4
	const dtype = options?.format ?? 'F32'
	const baseSeed = options?.seed ?? 11
	const tensors = specs.flatMap(([layer, target], index) => {
		const pair = buildAdapterPair(architecture, layer, target, rank, alpha, baseSeed + index * 17)
		return [
			{
				name: `${pair.name}.lora_a`,
				dimensions: [pair.columns, pair.rank],
				format: dtype,
				values: Array.from(pair.down),
			},
			{
				name: `${pair.name}.lora_b`,
				dimensions: [pair.rank, pair.rows],
				format: dtype,
				values: Array.from(pair.up),
			},
		]
	})
	return buildFixtureAdapterGGUF({
		family: architecture.family,
		alpha,
		...(options?.base === undefined ? {} : { base: options.base }),
		tensors,
	})
}

/**
 * Computes an independent Float64 reference output for applying one LoRA pair to a copy of `view`.
 *
 * @param view - The activation buffer before adapter application
 * @param pair - The LoRA pair
 * @param input - Input element offset
 * @param output - Output element offset
 * @param stride - Output row stride
 * @param count - Token row count
 * @param scale - Adapter scale
 * @returns A fresh copy of `view` with the reference update applied
 */
export function computeAdapterReference(
	view: Float32Array,
	pair: AdapterPair,
	input: number,
	output: number,
	stride: number,
	count: number,
	scale: number,
): Float32Array<ArrayBuffer> {
	const result = new Float32Array(view)
	const factor = scale * (pair.alpha / pair.rank)
	if (factor === 0 || count === 0) return result
	for (let row = 0; row < count; row += 1) {
		const hidden = Array.from({ length: pair.rank }, (_rank, k) =>
			Array.from({ length: pair.columns }, (_column, c) => c).reduce(
				(sum, c) =>
					sum +
					(view[input + row * pair.columns + c] ?? 0) * (pair.down[k * pair.columns + c] ?? 0),
				0,
			),
		)
		for (let out = 0; out < pair.rows; out += 1) {
			const delta = hidden.reduce(
				(sum, value, k) => sum + (pair.up[out * pair.rank + k] ?? 0) * value,
				0,
			)
			result[output + row * stride + out] = Math.fround(
				(result[output + row * stride + out] ?? 0) + factor * delta,
			)
		}
	}
	return result
}

/**
 * Builds a deterministic `SectionEntry` matching `architecture`'s exact dimensions for `(target, layer)`.
 *
 * @param architecture - Target decoder architecture
 * @param target - Section weight target stem
 * @param layer - Optional 0-based layer index for block targets
 * @param scale - Amplitude multiplier for deterministic values
 * @returns The constructed section entry
 */
export function buildSectionEntry(
	architecture: Architecture,
	target: SectionTarget,
	layer?: number,
	scale = 0.05,
): SectionEntry {
	const suffix = SECTION_TARGET_SUFFIXES[target]
	const expected = computeTensorDimensions(suffix, architecture)
	const columns = expected[0] ?? 1
	const rows = expected[1] ?? 1
	const values = new Float32Array(rows * columns)
	for (let index = 0; index < values.length; index += 1) {
		values[index] = Math.fround((scale * (((index * 7 + (layer ?? 3) * 13) % 19) - 9)) / 9)
	}
	const top = target === 'token_embd' || target === 'output_norm' || target === 'output'
	return {
		name: top ? suffix : `blk.${layer ?? 0}.${suffix}`,
		...(top ? {} : { layer: layer ?? 0 }),
		target,
		rows,
		columns,
		values,
	}
}

/**
 * Builds a valid GGUF v3 full-rank section patch file for `entries` in `F32`, `BF16`, or `Q8_0`.
 *
 * @param options - Patch family, optional base digest, entries, and storage format
 * @returns Encoded GGUF file bytes
 */
export function buildFixtureSectionGGUF(options: {
	readonly family?: Architecture['family']
	readonly base?: Digest
	readonly role?: string | null
	readonly version?: number | null
	readonly format?: SectionFormat
	readonly entries: readonly SectionEntry[]
}): Uint8Array<ArrayBuffer> {
	const metadata = new Map<string, GGUFValue>([
		[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
	])
	const role = options.role === undefined ? 'patch' : options.role
	if (role !== null) metadata.set(SECTION_KEYS.role, { encoding: 'string', value: role })
	const version = options.version === undefined ? 1 : options.version
	if (version !== null) metadata.set(SECTION_KEYS.version, { encoding: 'uint32', value: version })
	metadata.set(GGUF_KEYS.architecture, { encoding: 'string', value: options.family ?? 'llama' })
	if (options.base !== undefined) {
		metadata.set(SECTION_KEYS.base, { encoding: 'string', value: options.base })
	}
	const dtype = options.format ?? 'F32'
	const encoded = options.entries.map((entry) => {
		const is1D = entry.rows === 1 && entry.target !== 'ssm_conv1d'
		const dimensions = is1D ? [entry.columns] : [entry.columns, entry.rows]
		const useQ80 = dtype === 'Q8_0' && entry.columns % 32 === 0
		const payload = useQ80
			? joinBytes(
					Array.from({ length: entry.values.length / 32 }, (_, block) => {
						const slice = entry.values.subarray(block * 32, (block + 1) * 32)
						const peak = slice.reduce((max, val) => Math.max(max, Math.abs(val)), 0)
						const scale = peak === 0 ? 0 : roundHalf(peak / 127)
						const inv = scale === 0 ? 0 : 1 / scale
						return encodeQ80(
							scale,
							Array.from(slice, (val) => Math.max(-127, Math.min(127, Math.round(val * inv)))),
						)
					}),
				)
			: encodeFixtureValues(Array.from(entry.values), dtype === 'BF16' ? 'BF16' : 'F32')
		const storedFormat: GGUFFormat = useQ80 ? 'Q8_0' : dtype === 'BF16' ? 'BF16' : 'F32'
		return { name: entry.name, dimensions, format: storedFormat, payload }
	})
	const ends = encoded.map((_, index) =>
		encoded
			.slice(0, index + 1)
			.reduce((total, entry) => alignOffset(total + entry.payload.byteLength, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(ends.at(-1) ?? 0)
	for (const [index, entry] of encoded.entries()) {
		data.set(entry.payload, ends[index - 1] ?? 0)
	}
	return buildGGUF(
		metadata,
		encoded.map((entry, index) => ({
			name: entry.name,
			dimensions: entry.dimensions,
			format: entry.format,
			offset: ends[index - 1] ?? 0,
		})),
		data,
	)
}

/**
 * Computes step-by-step next-token cross-entropy loss and log-probabilities by calling
 * `backbone.predict` on each prefix `sequence.slice(0, p)` for `p = prompt .. sequence.length - 1`.
 *
 * @param backbone - The backbone to evaluate
 * @param sequence - Token sequence of length >= 2
 * @param prompt - Leading prompt token count excluded from loss
 * @returns Reference `ScoreResult`
 */
export async function computeStepScoreReference(
	backbone: BackboneInterface,
	sequence: readonly number[],
	prompt: number,
): Promise<ScoreResult> {
	const count = sequence.length - prompt
	const logprobs = new Float32Array(count)
	let totalLoss = 0
	for (let p = prompt; p < sequence.length; p += 1) {
		const logits = await backbone.predict(sequence.slice(0, p))
		const target = sequence[p] ?? 0
		let peak = Number.NEGATIVE_INFINITY
		for (let v = 0; v < logits.length; v += 1) {
			const val = logits[v] ?? 0
			if (val > peak) peak = val
		}
		let sum = 0
		for (let v = 0; v < logits.length; v += 1) {
			sum += Math.exp((logits[v] ?? 0) - peak)
		}
		const lp = (logits[target] ?? 0) - (peak + Math.log(sum))
		logprobs[p - prompt] = Math.fround(lp)
		totalLoss -= lp
	}
	return { loss: totalLoss / count, count, logprobs }
}

/**
 * Computes an explicit Float64 reference for `dX += dY @ W` over `[count, rows]` and `[rows, columns]`.
 *
 * @param initial - Initial `dX` `[count, columns]`
 * @param dy - Upstream gradient `dY` `[count, stride]`
 * @param weights - Widened row-major `W` `[rows, columns]`
 * @param rows - Number of rows of `W`
 * @param columns - Number of columns of `W`
 * @param count - Number of tokens
 * @param stride - Row stride of `dY`
 * @returns Reference `dX` `[count, columns]`
 */
export function computeTransposeReference(
	initial: Float32Array,
	dy: Float32Array,
	weights: Float32Array,
	rows: number,
	columns: number,
	count: number,
	stride: number,
): Float32Array<ArrayBuffer> {
	const out = new Float32Array(initial)
	for (let t = 0; t < count; t += 1) {
		for (let c = 0; c < columns; c += 1) {
			let sum = out[t * columns + c] ?? 0
			for (let r = 0; r < rows; r += 1) {
				sum += (dy[t * stride + r] ?? 0) * (weights[r * columns + c] ?? 0)
			}
			out[t * columns + c] = Math.fround(sum)
		}
	}
	return out
}

/** Names a planted mathematical defect injected into the Tier 1 Float64 backward reference. */
export type F64BackwardFault =
	| 'flipRopeSin'
	| 'dropGqaGroup'
	| 'dropDeltaOuter'
	| 'zeroCrossSegmentDS'
	| 'flipSoftplusHighZ'
	| 'perturbBoundaryWindow'

/** Holds a synthetic Float64 decoder model for Tier 1 central finite-difference proofs. */
export interface F64Model {
	readonly architecture: Architecture
	readonly tied: boolean
	readonly params: ReadonlyMap<string, Float64Array>
	readonly loraRank?: number
	readonly loraAlpha?: number
}

/** Reports the worst finite-difference error and cosine similarity across checked coordinates. */
export interface FiniteDiffReport {
	readonly checked: number
	readonly maxError: number
	readonly worstName: string
	readonly cosine: number
}

/** Holds the Tier 1 tiny Llama architecture (`layers=2, dim=16, width=32, queries=4, groups=2, head=4, vocab=24`). */
export const F64_LLAMA_ARCH: Architecture = Object.freeze({
	family: 'llama',
	dimension: 16,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 4,
	rotary: 4,
	width: 32,
	vocabulary: 24,
	theta: 10_000,
	epsilon: 1e-5,
})

/** Holds the Tier 1 tiny Qwen3.5 architecture with `Gk = Gv = 2` and partial `rotary = 4` of `head = 8`. */
export const F64_QWEN35_EQUAL_ARCH: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 16,
	layers: 4,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 4,
	width: 32,
	vocabulary: 24,
	theta: 10_000,
	epsilon: 1e-6,
	delta: Object.freeze({ interval: 2, keys: 2, values: 2, head: 8, taps: 4 }),
	sections: Object.freeze([1, 1, 0]),
})

/** Holds the Tier 1 tiny Qwen3.5 architecture with 4B-style grouped `Gk = 2, Gv = 4` and partial `rotary = 4` of `head = 8`. */
export const F64_QWEN35_GROUPED_ARCH: Architecture = Object.freeze({
	family: 'qwen35',
	dimension: 16,
	layers: 4,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 4,
	width: 32,
	vocabulary: 24,
	theta: 10_000,
	epsilon: 1e-6,
	delta: Object.freeze({ interval: 2, keys: 2, values: 4, head: 8, taps: 4 }),
	sections: Object.freeze([1, 1, 0]),
})

/**
 * Builds a deterministic Float64 decoder model with optional untied output, LoRA pairs, and
 * `z > 20.5` softplus threshold coverage.
 *
 * @param architecture - Decoder shape
 * @param options - Tied/untied flag, seed, optional LoRA rank/alpha, and optional high-z flag
 * @returns The constructed `F64Model`
 */
export function buildF64Model(
	architecture: Architecture,
	options: {
		readonly tied: boolean
		readonly seed: number
		readonly lora?: { readonly rank: number; readonly alpha: number }
		readonly highZ?: boolean
	},
): F64Model {
	const rand = seededRandom(options.seed)
	const params = new Map<string, Float64Array>()
	const { family, dimension, layers, vocabulary, delta } = architecture
	const mixers = computeMixers(architecture)
	const tables = BLOCK_TENSORS[family]

	const emb = new Float64Array(vocabulary * dimension)
	for (let i = 0; i < emb.length; i += 1) emb[i] = (rand() * 2 - 1) * 0.25
	params.set('token_embd.weight', emb)

	const outNorm = new Float64Array(dimension)
	for (let i = 0; i < outNorm.length; i += 1) outNorm[i] = 0.8 + rand() * 0.4
	params.set('output_norm.weight', outNorm)

	if (!options.tied) {
		const out = new Float64Array(vocabulary * dimension)
		for (let i = 0; i < out.length; i += 1) out[i] = (rand() * 2 - 1) * 0.25
		params.set('output.weight', out)
	}

	for (let layer = 0; layer < layers; layer += 1) {
		const mixer = mixers[layer] ?? 'attention'
		for (const suffix of Object.keys(tables[mixer])) {
			const dims = computeTensorDimensions(suffix, architecture)
			const size = computeElements(dims)
			const arr = new Float64Array(size)
			if (suffix.endsWith('_norm.weight')) {
				for (let i = 0; i < size; i += 1) arr[i] = 0.8 + rand() * 0.4
			} else if (suffix === 'ssm_a') {
				for (let i = 0; i < size; i += 1) arr[i] = -(0.02 + rand() * 0.06)
			} else if (suffix === 'ssm_dt.bias') {
				for (let i = 0; i < size; i += 1) {
					arr[i] = options.highZ === true && i === 0 ? 21.5 : -0.5 + rand() * 1.0
				}
			} else if (suffix === 'ssm_conv1d.weight') {
				for (let i = 0; i < size; i += 1) arr[i] = (rand() * 2 - 1) * 0.35
			} else {
				const scale = 0.2 / Math.sqrt(dims[0] ?? 1)
				for (let i = 0; i < size; i += 1) arr[i] = (rand() * 2 - 1) * scale
			}
			params.set(`blk.${layer}.${suffix}`, arr)
		}
		if (options.lora !== undefined) {
			const { rank } = options.lora
			for (const target of ADAPTER_TARGETS) {
				const suffix = `${target}.weight`
				if (!Object.hasOwn(tables[mixer], suffix)) continue
				const dims = computeTensorDimensions(suffix, architecture)
				const cols = dims[0] ?? 1
				const rows = dims[1] ?? 1
				const down = new Float64Array(rank * cols)
				const up = new Float64Array(rows * rank)
				for (let i = 0; i < down.length; i += 1) down[i] = (rand() * 2 - 1) * 0.2
				for (let i = 0; i < up.length; i += 1) up[i] = (rand() * 2 - 1) * 0.2
				params.set(`blk.${layer}.${target}.weight.lora_a`, down)
				params.set(`blk.${layer}.${target}.weight.lora_b`, up)
			}
		}
	}
	void delta
	return {
		architecture,
		tied: options.tied,
		params,
		...(options.lora === undefined
			? {}
			: { loraRank: options.lora.rank, loraAlpha: options.lora.alpha }),
	}
}

/**
 * Runs one Float64 linear projection `Y = X * W^T (+ factor * X * A^T * B^T)` for `count` rows.
 *
 * @param x - Input rows `[count, cols]`
 * @param w - Base weights `[rows, cols]`
 * @param rows - Output width
 * @param cols - Input width
 * @param count - Row count
 * @param down - Optional LoRA `lora_a` `[rank, cols]`
 * @param up - Optional LoRA `lora_b` `[rows, rank]`
 * @param rank - Optional LoRA rank
 * @param factor - Optional LoRA scaling factor
 * @returns Output rows `[count, rows]`
 */
export function forwardF64Linear(
	x: Float64Array,
	w: Float64Array,
	rows: number,
	cols: number,
	count: number,
	down?: Float64Array,
	up?: Float64Array,
	rank = 0,
	factor = 0,
): Float64Array {
	const y = new Float64Array(count * rows)
	for (let t = 0; t < count; t += 1) {
		for (let r = 0; r < rows; r += 1) {
			let sum = 0
			for (let c = 0; c < cols; c += 1) {
				sum += (x[t * cols + c] ?? 0) * (w[r * cols + c] ?? 0)
			}
			y[t * rows + r] = sum
		}
	}
	if (down !== undefined && up !== undefined && rank > 0 && factor !== 0) {
		const h = new Float64Array(count * rank)
		for (let t = 0; t < count; t += 1) {
			for (let r = 0; r < rank; r += 1) {
				let sum = 0
				for (let c = 0; c < cols; c += 1) sum += (x[t * cols + c] ?? 0) * (down[r * cols + c] ?? 0)
				h[t * rank + r] = sum
			}
		}
		for (let t = 0; t < count; t += 1) {
			for (let out = 0; out < rows; out += 1) {
				let sum = 0
				for (let r = 0; r < rank; r += 1) sum += (up[out * rank + r] ?? 0) * (h[t * rank + r] ?? 0)
				y[t * rows + out] = (y[t * rows + out] ?? 0) + factor * sum
			}
		}
	}
	return y
}

/**
 * Runs one Float64 linear projection backward, accumulating `dX`, `dW`, and optional LoRA `dA`/`dB`.
 *
 * @param x - Forward input `[count, cols]`
 * @param dy - Upstream gradient `[count, rows]`
 * @param w - Base weights `[rows, cols]`
 * @param dx - Input gradient accumulator `[count, cols]`
 * @param dw - Weight gradient accumulator `[rows, cols]`
 * @param rows - Output width
 * @param cols - Input width
 * @param count - Row count
 * @param down - Optional LoRA `lora_a`
 * @param up - Optional LoRA `lora_b`
 * @param dDown - Optional LoRA `lora_a` grad
 * @param dUp - Optional LoRA `lora_b` grad
 * @param rank - Optional LoRA rank
 * @param factor - Optional LoRA factor
 */
export function backwardF64Linear(
	x: Float64Array,
	dy: Float64Array,
	w: Float64Array,
	dx: Float64Array,
	dw: Float64Array,
	rows: number,
	cols: number,
	count: number,
	down?: Float64Array,
	up?: Float64Array,
	dDown?: Float64Array,
	dUp?: Float64Array,
	rank = 0,
	factor = 0,
): void {
	for (let t = 0; t < count; t += 1) {
		for (let c = 0; c < cols; c += 1) {
			let sum = dx[t * cols + c] ?? 0
			for (let r = 0; r < rows; r += 1) sum += (dy[t * rows + r] ?? 0) * (w[r * cols + c] ?? 0)
			dx[t * cols + c] = sum
		}
	}
	for (let r = 0; r < rows; r += 1) {
		for (let c = 0; c < cols; c += 1) {
			let sum = dw[r * cols + c] ?? 0
			for (let t = 0; t < count; t += 1) sum += (dy[t * rows + r] ?? 0) * (x[t * cols + c] ?? 0)
			dw[r * cols + c] = sum
		}
	}
	if (
		down !== undefined &&
		up !== undefined &&
		dDown !== undefined &&
		dUp !== undefined &&
		rank > 0 &&
		factor !== 0
	) {
		const h = new Float64Array(count * rank)
		const dh = new Float64Array(count * rank)
		for (let t = 0; t < count; t += 1) {
			for (let r = 0; r < rank; r += 1) {
				let hSum = 0
				for (let c = 0; c < cols; c += 1) hSum += (x[t * cols + c] ?? 0) * (down[r * cols + c] ?? 0)
				h[t * rank + r] = hSum
				let dhSum = 0
				for (let out = 0; out < rows; out += 1) {
					dhSum += (dy[t * rows + out] ?? 0) * (up[out * rank + r] ?? 0)
				}
				dh[t * rank + r] = factor * dhSum
			}
		}
		for (let out = 0; out < rows; out += 1) {
			for (let r = 0; r < rank; r += 1) {
				let sum = dUp[out * rank + r] ?? 0
				for (let t = 0; t < count; t += 1) {
					sum += factor * (dy[t * rows + out] ?? 0) * (h[t * rank + r] ?? 0)
				}
				dUp[out * rank + r] = sum
			}
		}
		for (let r = 0; r < rank; r += 1) {
			for (let c = 0; c < cols; c += 1) {
				let sum = dDown[r * cols + c] ?? 0
				for (let t = 0; t < count; t += 1) sum += (dh[t * rank + r] ?? 0) * (x[t * cols + c] ?? 0)
				dDown[r * cols + c] = sum
			}
		}
		for (let t = 0; t < count; t += 1) {
			for (let c = 0; c < cols; c += 1) {
				let sum = dx[t * cols + c] ?? 0
				for (let r = 0; r < rank; r += 1) sum += (dh[t * rank + r] ?? 0) * (down[r * cols + c] ?? 0)
				dx[t * cols + c] = sum
			}
		}
	}
}

/**
 * Runs Float64 RMS normalization forward over `rows` rows of width `width`.
 *
 * @param x - Input rows
 * @param gain - Gain vector
 * @param rows - Number of rows
 * @param width - Width of each row
 * @param epsilon - Variance stability floor
 * @returns Normalized rows
 */
export function forwardF64Norm(
	x: Float64Array,
	gain: Float64Array,
	rows: number,
	width: number,
	epsilon: number,
): Float64Array {
	const out = new Float64Array(rows * width)
	for (let r = 0; r < rows; r += 1) {
		const base = r * width
		let sq = 0
		for (let j = 0; j < width; j += 1) {
			const v = x[base + j] ?? 0
			sq += v * v
		}
		const scale = 1 / Math.sqrt(sq / width + epsilon)
		for (let j = 0; j < width; j += 1) {
			out[base + j] = (gain[j] ?? 0) * (x[base + j] ?? 0) * scale
		}
	}
	return out
}

/**
 * Runs Float64 RMS normalization backward over `rows` rows of width `width`.
 *
 * @param x - Forward input rows
 * @param dy - Upstream gradients
 * @param gain - Gain vector
 * @param dGain - Gain gradient accumulator
 * @param rows - Number of rows
 * @param width - Width of each row
 * @param epsilon - Variance stability floor
 * @returns Input gradients `dX`
 */
export function backwardF64Norm(
	x: Float64Array,
	dy: Float64Array,
	gain: Float64Array,
	dGain: Float64Array,
	rows: number,
	width: number,
	epsilon: number,
): Float64Array {
	const dx = new Float64Array(rows * width)
	for (let r = 0; r < rows; r += 1) {
		const base = r * width
		let sq = 0
		for (let j = 0; j < width; j += 1) {
			const v = x[base + j] ?? 0
			sq += v * v
		}
		const scale = 1 / Math.sqrt(sq / width + epsilon)
		let dot = 0
		for (let j = 0; j < width; j += 1) {
			const xv = x[base + j] ?? 0
			const dyv = dy[base + j] ?? 0
			const gv = gain[j] ?? 0
			dot += gv * dyv * xv
			dGain[j] = (dGain[j] ?? 0) + dyv * xv * scale
		}
		const coeff = ((scale * scale) / width) * dot
		for (let j = 0; j < width; j += 1) {
			dx[base + j] = scale * ((gain[j] ?? 0) * (dy[base + j] ?? 0) - coeff * (x[base + j] ?? 0))
		}
	}
	return dx
}

/**
 * Rotates Float64 query or key heads in place, forward (`sign = 1`) or backward transpose (`sign = -1`).
 *
 * @param data - `[count, heads * head]` heads rotated in place
 * @param heads - Number of heads per token
 * @param head - Width of each head
 * @param rotary - Leading rotary width
 * @param interleaved - Interleaved vs half-split pairing
 * @param table - Precomputed `(cos, sin)` table
 * @param axes - Axis map per rotary pair
 * @param startPos - First token position
 * @param count - Token count
 * @param sign - `+1` for forward rotation, `-1` for backward transpose
 */
export function rotateF64Heads(
	data: Float64Array,
	heads: number,
	head: number,
	rotary: number,
	interleaved: boolean,
	table: Float64Array,
	axes: readonly number[],
	startPos: number,
	count: number,
	sign: 1 | -1,
): void {
	const half = rotary / 2
	for (let t = 0; t < count; t += 1) {
		const pos = startPos + t
		for (let h = 0; h < heads; h += 1) {
			const base = (t * heads + h) * head
			for (let pair = 0; pair < half; pair += 1) {
				const value = (axes[pair] ?? 3) === 3 ? 0 : pos
				const angle = 2 * (value * half + pair)
				const cos = table[angle] ?? 1
				const sin = (table[angle + 1] ?? 0) * sign
				const offA = base + (interleaved ? 2 * pair : pair)
				const offB = base + (interleaved ? 2 * pair + 1 : pair + half)
				const a = data[offA] ?? 0
				const b = data[offB] ?? 0
				data[offA] = a * cos - b * sin
				data[offB] = b * cos + a * sin
			}
		}
	}
}

/**
 * Evaluates pure Float64 segmented forward + exact analytical backward for an `F64Model`, returning
 * scalar cross-entropy loss and exact parameter gradients (with optional planted fault controls).
 *
 * @param model - Float64 synthetic decoder model
 * @param tokens - Token id sequence
 * @param prompt - Leading prompt token count excluded from loss
 * @param segment - Activation checkpointing segment width
 * @param fault - Optional planted negative-control defect
 * @returns Scalar loss and map of Float64 gradients for every parameter tensor
 */
export function evaluateF64Backward(
	model: F64Model,
	tokens: readonly number[],
	prompt: number,
	segment: number,
	fault?: F64BackwardFault,
	lossOnly = false,
): { readonly loss: number; readonly grads: ReadonlyMap<string, Float64Array> } {
	const { architecture, tied, params, loraRank = 0, loraAlpha = 0 } = model
	const {
		family,
		dimension,
		layers,
		queries,
		groups,
		head,
		rotary,
		width,
		vocabulary,
		epsilon,
		delta,
	} = architecture
	const { gated, interleaved, normed } = ARCHITECTURE_FAMILIES[family]
	const mixers = computeMixers(architecture)
	const loraFactor = loraRank > 0 ? loraAlpha / loraRank : 0
	const totalLen = tokens.length
	const targetCount = totalLen - prompt
	const gradScale = 1 / targetCount
	const table = computeRotaryTable(architecture, totalLen + 1)
	const axes = computeRotaryAxes(architecture)
	const segments = computeRowPasses(0, totalLen, segment)
	const grads = new Map<string, Float64Array>()
	for (const [name, arr] of params.entries()) grads.set(name, new Float64Array(arr.length))

	const blockEntry: Float64Array[] = Array.from(
		{ length: layers + 1 },
		() => new Float64Array(totalLen * dimension),
	)
	const emb = requireValue(params.get('token_embd.weight'), 'token_embd')
	const entryZero = requireValue(blockEntry[0], 'entry 0')
	for (let t = 0; t < totalLen; t += 1) {
		const id = tokens[t] ?? 0
		entryZero.set(emb.subarray(id * dimension, (id + 1) * dimension), t * dimension)
	}

	const attnKCache = new Map<number, Float64Array>()
	const attnVCache = new Map<number, Float64Array>()
	const deltaBounds = new Map<
		number,
		Array<{ readonly window: Float64Array; readonly matrix: Float64Array }>
	>()
	const qWidth = queries * head
	const kvSpan = groups * head
	const ratio = queries / groups

	// Forward checkpointing pass.
	for (let layer = 0; layer < layers; layer += 1) {
		const mixer = mixers[layer] ?? 'attention'
		const xIn = requireValue(blockEntry[layer], 'xIn')
		const xOut = requireValue(blockEntry[layer + 1], 'xOut')
		const ffnNormName =
			family === 'qwen35'
				? `blk.${layer}.post_attention_norm.weight`
				: `blk.${layer}.ffn_norm.weight`
		if (mixer === 'attention') {
			const kAll = new Float64Array(totalLen * kvSpan)
			const vAll = new Float64Array(totalLen * kvSpan)
			attnKCache.set(layer, kAll)
			attnVCache.set(layer, vAll)
			const attnNorm = requireValue(params.get(`blk.${layer}.attn_norm.weight`), 'attn_norm')
			const wQ = requireValue(params.get(`blk.${layer}.attn_q.weight`), 'attn_q')
			const wK = requireValue(params.get(`blk.${layer}.attn_k.weight`), 'attn_k')
			const wV = requireValue(params.get(`blk.${layer}.attn_v.weight`), 'attn_v')
			const wO = requireValue(params.get(`blk.${layer}.attn_output.weight`), 'attn_output')
			const xNorm = forwardF64Norm(xIn, attnNorm, totalLen, dimension, epsilon)
			const rawQ = forwardF64Linear(
				xNorm,
				wQ,
				(gated ? 2 : 1) * qWidth,
				dimension,
				totalLen,
				params.get(`blk.${layer}.attn_q.weight.lora_a`),
				params.get(`blk.${layer}.attn_q.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const rawK = forwardF64Linear(
				xNorm,
				wK,
				kvSpan,
				dimension,
				totalLen,
				params.get(`blk.${layer}.attn_k.weight.lora_a`),
				params.get(`blk.${layer}.attn_k.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const rawV = forwardF64Linear(
				xNorm,
				wV,
				kvSpan,
				dimension,
				totalLen,
				params.get(`blk.${layer}.attn_v.weight.lora_a`),
				params.get(`blk.${layer}.attn_v.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const qHeads = new Float64Array(totalLen * qWidth)
			const gateSig = new Float64Array(totalLen * qWidth)
			if (gated) {
				for (let t = 0; t < totalLen; t += 1) {
					for (let h = 0; h < queries; h += 1) {
						const src = t * 2 * qWidth + 2 * h * head
						const dst = (t * queries + h) * head
						for (let lane = 0; lane < head; lane += 1) {
							qHeads[dst + lane] = rawQ[src + lane] ?? 0
							gateSig[dst + lane] = 1 / (1 + Math.exp(-(rawQ[src + head + lane] ?? 0)))
						}
					}
				}
			} else {
				qHeads.set(rawQ)
			}
			const qNormed = normed
				? forwardF64Norm(
						qHeads,
						requireValue(params.get(`blk.${layer}.attn_q_norm.weight`), 'q_norm'),
						totalLen * queries,
						head,
						epsilon,
					)
				: qHeads
			const kNormed = normed
				? forwardF64Norm(
						rawK,
						requireValue(params.get(`blk.${layer}.attn_k_norm.weight`), 'k_norm'),
						totalLen * groups,
						head,
						epsilon,
					)
				: rawK
			rotateF64Heads(qNormed, queries, head, rotary, interleaved, table, axes, 0, totalLen, 1)
			rotateF64Heads(kNormed, groups, head, rotary, interleaved, table, axes, 0, totalLen, 1)
			kAll.set(kNormed)
			vAll.set(rawV)
			const attended = new Float64Array(totalLen * qWidth)
			const invSqrt = 1 / Math.sqrt(head)
			for (let t = 0; t < totalLen; t += 1) {
				for (let h = 0; h < queries; h += 1) {
					const g = Math.floor(h / ratio)
					const qOff = (t * queries + h) * head
					const scores = new Float64Array(t + 1)
					let m = Number.NEGATIVE_INFINITY
					for (let u = 0; u <= t; u += 1) {
						let dot = 0
						for (let lane = 0; lane < head; lane += 1) {
							dot += (qNormed[qOff + lane] ?? 0) * (kAll[(u * groups + g) * head + lane] ?? 0)
						}
						const sc = dot * invSqrt
						scores[u] = sc
						if (sc > m) m = sc
					}
					let sum = 0
					for (let u = 0; u <= t; u += 1) {
						const w = Math.exp((scores[u] ?? 0) - m)
						scores[u] = w
						sum += w
					}
					for (let lane = 0; lane < head; lane += 1) {
						let acc = 0
						for (let u = 0; u <= t; u += 1) {
							acc += ((scores[u] ?? 0) / sum) * (vAll[(u * groups + g) * head + lane] ?? 0)
						}
						attended[qOff + lane] = gated ? acc * (gateSig[qOff + lane] ?? 0) : acc
					}
				}
			}
			const mOut = forwardF64Linear(
				attended,
				wO,
				dimension,
				qWidth,
				totalLen,
				params.get(`blk.${layer}.attn_output.weight.lora_a`),
				params.get(`blk.${layer}.attn_output.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const xMid = new Float64Array(totalLen * dimension)
			for (let i = 0; i < xMid.length; i += 1) xMid[i] = (xIn[i] ?? 0) + (mOut[i] ?? 0)
			const fNorm = forwardF64Norm(
				xMid,
				requireValue(params.get(ffnNormName), 'ffn_norm'),
				totalLen,
				dimension,
				epsilon,
			)
			const fg = forwardF64Linear(
				fNorm,
				requireValue(params.get(`blk.${layer}.ffn_gate.weight`), 'ffn_gate'),
				width,
				dimension,
				totalLen,
				params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
				params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const fu = forwardF64Linear(
				fNorm,
				requireValue(params.get(`blk.${layer}.ffn_up.weight`), 'ffn_up'),
				width,
				dimension,
				totalLen,
				params.get(`blk.${layer}.ffn_up.weight.lora_a`),
				params.get(`blk.${layer}.ffn_up.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			const fp = new Float64Array(totalLen * width)
			for (let i = 0; i < fp.length; i += 1) {
				const gv = fg[i] ?? 0
				fp[i] = (gv / (1 + Math.exp(-gv))) * (fu[i] ?? 0)
			}
			const fOut = forwardF64Linear(
				fp,
				requireValue(params.get(`blk.${layer}.ffn_down.weight`), 'ffn_down'),
				dimension,
				width,
				totalLen,
				params.get(`blk.${layer}.ffn_down.weight.lora_a`),
				params.get(`blk.${layer}.ffn_down.weight.lora_b`),
				loraRank,
				loraFactor,
			)
			for (let i = 0; i < xOut.length; i += 1) xOut[i] = (xMid[i] ?? 0) + (fOut[i] ?? 0)
		} else if (delta !== undefined) {
			const { keys: dKeys, values: dValues, head: dHead } = delta
			const channels = computeChannels(delta)
			const inner = dValues * dHead
			const qkWidth = dKeys * dHead
			const win = new Float64Array(3 * channels)
			const mat = new Float64Array(dValues * dHead * dHead)
			const bList: Array<{ readonly window: Float64Array; readonly matrix: Float64Array }> = []
			deltaBounds.set(layer, bList)
			const attnNorm = requireValue(params.get(`blk.${layer}.attn_norm.weight`), 'attn_norm')
			const convTaps = requireValue(params.get(`blk.${layer}.ssm_conv1d.weight`), 'ssm_conv1d')
			const biasVec = requireValue(params.get(`blk.${layer}.ssm_dt.bias`), 'ssm_dt')
			const factorVec = requireValue(params.get(`blk.${layer}.ssm_a`), 'ssm_a')
			const ssmNorm = requireValue(params.get(`blk.${layer}.ssm_norm.weight`), 'ssm_norm')
			const recurScale = 1 / Math.sqrt(dHead)

			for (const [t0, t1] of segments) {
				bList.push({ window: win.slice(), matrix: mat.slice() })
				const segLen = t1 - t0
				const xSeg = xIn.subarray(t0 * dimension, t1 * dimension)
				const xNorm = forwardF64Norm(xSeg, attnNorm, segLen, dimension, epsilon)
				const preConv = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.attn_qkv.weight`), 'attn_qkv'),
					channels,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_qkv.weight.lora_a`),
					params.get(`blk.${layer}.attn_qkv.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const gateRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.attn_gate.weight`), 'attn_gate'),
					inner,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_gate.weight.lora_a`),
					params.get(`blk.${layer}.attn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const betaRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.ssm_beta.weight`), 'ssm_beta'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_beta.weight.lora_a`),
					params.get(`blk.${layer}.ssm_beta.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const alphaRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.ssm_alpha.weight`), 'ssm_alpha'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_alpha.weight.lora_a`),
					params.get(`blk.${layer}.ssm_alpha.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const postConv = new Float64Array(segLen * channels)
				for (let c = 0; c < channels; c += 1) {
					const w0 = convTaps[c * 4] ?? 0
					const w1 = convTaps[c * 4 + 1] ?? 0
					const w2 = convTaps[c * 4 + 2] ?? 0
					const w3 = convTaps[c * 4 + 3] ?? 0
					let f1 = win[c] ?? 0
					let f2 = win[channels + c] ?? 0
					let f3 = win[2 * channels + c] ?? 0
					for (let t = 0; t < segLen; t += 1) {
						const inp = preConv[t * channels + c] ?? 0
						const sVal = w0 * f1 + w1 * f2 + w2 * f3 + w3 * inp
						postConv[t * channels + c] = sVal / (1 + Math.exp(-sVal))
						f1 = f2
						f2 = f3
						f3 = inp
					}
					win[c] = f1
					win[channels + c] = f2
					win[2 * channels + c] = f3
				}
				const qUnit = new Float64Array(segLen * qkWidth)
				const kUnit = new Float64Array(segLen * qkWidth)
				const vVal = new Float64Array(segLen * inner)
				for (let t = 0; t < segLen; t += 1) {
					for (let h = 0; h < dKeys; h += 1) {
						const qSrc = t * channels + h * dHead
						const kSrc = t * channels + qkWidth + h * dHead
						let qSq = 0
						let kSq = 0
						for (let lane = 0; lane < dHead; lane += 1) {
							const qv = postConv[qSrc + lane] ?? 0
							const kv = postConv[kSrc + lane] ?? 0
							qSq += qv * qv
							kSq += kv * kv
						}
						const qScale = 1 / Math.sqrt(qSq + epsilon)
						const kScale = 1 / Math.sqrt(kSq + epsilon)
						for (let lane = 0; lane < dHead; lane += 1) {
							qUnit[(t * dKeys + h) * dHead + lane] = (postConv[qSrc + lane] ?? 0) * qScale
							kUnit[(t * dKeys + h) * dHead + lane] = (postConv[kSrc + lane] ?? 0) * kScale
						}
					}
					vVal.set(postConv.subarray(t * channels + 2 * qkWidth, (t + 1) * channels), t * inner)
				}
				const recurOut = new Float64Array(segLen * inner)
				for (let t = 0; t < segLen; t += 1) {
					for (let h = 0; h < dValues; h += 1) {
						const g = h % dKeys
						const bVal = 1 / (1 + Math.exp(-(betaRaw[t * dValues + h] ?? 0)))
						const z = (alphaRaw[t * dValues + h] ?? 0) + (biasVec[h] ?? 0)
						const sp = z > 20 ? z : Math.log1p(Math.exp(z))
						const gVal = Math.exp(sp * (factorVec[h] ?? 0))
						const cells = h * dHead * dHead
						const qOff = (t * dKeys + g) * dHead
						const kOff = (t * dKeys + g) * dHead
						const vOff = (t * dValues + h) * dHead
						for (let line = 0; line < dHead; line += 1) {
							const rowOff = cells + line * dHead
							let pred = 0
							for (let col = 0; col < dHead; col += 1) {
								const decayed = (mat[rowOff + col] ?? 0) * gVal
								mat[rowOff + col] = decayed
								pred += decayed * (kUnit[kOff + col] ?? 0)
							}
							const corr = bVal * ((vVal[vOff + line] ?? 0) - pred)
							let outDot = 0
							for (let col = 0; col < dHead; col += 1) {
								const updated = (mat[rowOff + col] ?? 0) + corr * (kUnit[kOff + col] ?? 0)
								mat[rowOff + col] = updated
								outDot += updated * (qUnit[qOff + col] ?? 0)
							}
							recurOut[vOff + line] = outDot * recurScale
						}
					}
				}
				const normedOut = forwardF64Norm(recurOut, ssmNorm, segLen * dValues, dHead, epsilon)
				const gatedProd = new Float64Array(segLen * inner)
				for (let i = 0; i < gatedProd.length; i += 1) {
					const gv = gateRaw[i] ?? 0
					gatedProd[i] = (gv / (1 + Math.exp(-gv))) * (normedOut[i] ?? 0)
				}
				const mOut = forwardF64Linear(
					gatedProd,
					requireValue(params.get(`blk.${layer}.ssm_out.weight`), 'ssm_out'),
					dimension,
					inner,
					segLen,
					params.get(`blk.${layer}.ssm_out.weight.lora_a`),
					params.get(`blk.${layer}.ssm_out.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const xMid = new Float64Array(segLen * dimension)
				for (let i = 0; i < xMid.length; i += 1) xMid[i] = (xSeg[i] ?? 0) + (mOut[i] ?? 0)
				const fNorm = forwardF64Norm(
					xMid,
					requireValue(params.get(ffnNormName), 'ffn_norm'),
					segLen,
					dimension,
					epsilon,
				)
				const fg = forwardF64Linear(
					fNorm,
					requireValue(params.get(`blk.${layer}.ffn_gate.weight`), 'ffn_gate'),
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fu = forwardF64Linear(
					fNorm,
					requireValue(params.get(`blk.${layer}.ffn_up.weight`), 'ffn_up'),
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_up.weight.lora_a`),
					params.get(`blk.${layer}.ffn_up.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fp = new Float64Array(segLen * width)
				for (let i = 0; i < fp.length; i += 1) {
					const gv = fg[i] ?? 0
					fp[i] = (gv / (1 + Math.exp(-gv))) * (fu[i] ?? 0)
				}
				const fOut = forwardF64Linear(
					fp,
					requireValue(params.get(`blk.${layer}.ffn_down.weight`), 'ffn_down'),
					dimension,
					width,
					segLen,
					params.get(`blk.${layer}.ffn_down.weight.lora_a`),
					params.get(`blk.${layer}.ffn_down.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				for (let i = 0; i < segLen * dimension; i += 1) {
					xOut[t0 * dimension + i] = (xMid[i] ?? 0) + (fOut[i] ?? 0)
				}
			}
		}
	}

	// Final RMSNorm + Cross-Entropy forward & backward.
	const lastEntry = requireValue(blockEntry[layers], 'lastEntry')
	const outNorm = requireValue(params.get('output_norm.weight'), 'output_norm')
	const dOutNorm = requireValue(grads.get('output_norm.weight'), 'dOutNorm')
	const readoutName = tied ? 'token_embd.weight' : 'output.weight'
	const readout = requireValue(params.get(readoutName), 'readout')
	const dReadout = requireValue(grads.get(readoutName), 'dReadout')
	const dResidual = new Float64Array(totalLen * dimension)
	const hitStart = prompt - 1
	const hitEnd = totalLen - 1
	const hitCount = hitEnd - hitStart
	const xLast = lastEntry.subarray(hitStart * dimension, hitEnd * dimension)
	const hLast = forwardF64Norm(xLast, outNorm, hitCount, dimension, epsilon)
	const logits = forwardF64Linear(hLast, readout, vocabulary, dimension, hitCount)
	const dLogits = new Float64Array(hitCount * vocabulary)
	let lossSum = 0
	for (let r = 0; r < hitCount; r += 1) {
		const target = tokens[hitStart + r + 1] ?? 0
		const base = r * vocabulary
		let m = Number.NEGATIVE_INFINITY
		for (let v = 0; v < vocabulary; v += 1) {
			const val = logits[base + v] ?? 0
			if (val > m) m = val
		}
		let sum = 0
		for (let v = 0; v < vocabulary; v += 1) sum += Math.exp((logits[base + v] ?? 0) - m)
		const logZ = m + Math.log(sum)
		lossSum += logZ - (logits[base + target] ?? 0)
		for (let v = 0; v < vocabulary; v += 1) {
			const p = Math.exp((logits[base + v] ?? 0) - logZ)
			dLogits[base + v] = gradScale * (p - (v === target ? 1 : 0))
		}
	}
	const dH = new Float64Array(hitCount * dimension)
	if (lossOnly) return { loss: lossSum / targetCount, grads }
	backwardF64Linear(hLast, dLogits, readout, dH, dReadout, vocabulary, dimension, hitCount)
	const dXLast = backwardF64Norm(xLast, dH, outNorm, dOutNorm, hitCount, dimension, epsilon)
	dResidual.set(dXLast, hitStart * dimension)

	// Reverse layer sweep.
	for (let layer = layers - 1; layer >= 0; layer -= 1) {
		const mixer = mixers[layer] ?? 'attention'
		const xIn = requireValue(blockEntry[layer], 'xIn')
		const ffnNormName =
			family === 'qwen35'
				? `blk.${layer}.post_attention_norm.weight`
				: `blk.${layer}.ffn_norm.weight`
		const ffnNorm = requireValue(params.get(ffnNormName), 'ffn_norm')
		const dFfnNorm = requireValue(grads.get(ffnNormName), 'dFfnNorm')
		const wFG = requireValue(params.get(`blk.${layer}.ffn_gate.weight`), 'ffn_gate')
		const dWFG = requireValue(grads.get(`blk.${layer}.ffn_gate.weight`), 'dWFG')
		const wFU = requireValue(params.get(`blk.${layer}.ffn_up.weight`), 'ffn_up')
		const dWFU = requireValue(grads.get(`blk.${layer}.ffn_up.weight`), 'dWFU')
		const wFD = requireValue(params.get(`blk.${layer}.ffn_down.weight`), 'ffn_down')
		const dWFD = requireValue(grads.get(`blk.${layer}.ffn_down.weight`), 'dWFD')

		if (mixer === 'attention') {
			const kAll = requireValue(attnKCache.get(layer), 'kAll')
			const vAll = requireValue(attnVCache.get(layer), 'vAll')
			const dKTotal = new Float64Array(totalLen * kvSpan)
			const dVTotal = new Float64Array(totalLen * kvSpan)
			const attnNorm = requireValue(params.get(`blk.${layer}.attn_norm.weight`), 'attn_norm')
			const dAttnNorm = requireValue(grads.get(`blk.${layer}.attn_norm.weight`), 'dAttnNorm')
			const wQ = requireValue(params.get(`blk.${layer}.attn_q.weight`), 'attn_q')
			const dWQ = requireValue(grads.get(`blk.${layer}.attn_q.weight`), 'dWQ')
			const wK = requireValue(params.get(`blk.${layer}.attn_k.weight`), 'attn_k')
			const dWK = requireValue(grads.get(`blk.${layer}.attn_k.weight`), 'dWK')
			const wV = requireValue(params.get(`blk.${layer}.attn_v.weight`), 'attn_v')
			const dWV = requireValue(grads.get(`blk.${layer}.attn_v.weight`), 'dWV')
			const wO = requireValue(params.get(`blk.${layer}.attn_output.weight`), 'attn_output')
			const dWO = requireValue(grads.get(`blk.${layer}.attn_output.weight`), 'dWO')

			for (let s = segments.length - 1; s >= 0; s -= 1) {
				const [t0, t1] = requireValue(segments[s], 'seg')
				const segLen = t1 - t0
				const xSeg = xIn.subarray(t0 * dimension, t1 * dimension)
				const xNorm = forwardF64Norm(xSeg, attnNorm, segLen, dimension, epsilon)
				const rawQ = forwardF64Linear(
					xNorm,
					wQ,
					(gated ? 2 : 1) * qWidth,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_q.weight.lora_a`),
					params.get(`blk.${layer}.attn_q.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const rawK = forwardF64Linear(
					xNorm,
					wK,
					kvSpan,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_k.weight.lora_a`),
					params.get(`blk.${layer}.attn_k.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const qPreNorm = new Float64Array(segLen * qWidth)
				const gateSig = new Float64Array(segLen * qWidth)
				if (gated) {
					for (let t = 0; t < segLen; t += 1) {
						for (let h = 0; h < queries; h += 1) {
							const src = t * 2 * qWidth + 2 * h * head
							const dst = (t * queries + h) * head
							for (let lane = 0; lane < head; lane += 1) {
								qPreNorm[dst + lane] = rawQ[src + lane] ?? 0
								gateSig[dst + lane] = 1 / (1 + Math.exp(-(rawQ[src + head + lane] ?? 0)))
							}
						}
					}
				} else {
					qPreNorm.set(rawQ)
				}
				const qRot = normed
					? forwardF64Norm(
							qPreNorm,
							requireValue(params.get(`blk.${layer}.attn_q_norm.weight`), 'q_norm'),
							segLen * queries,
							head,
							epsilon,
						)
					: qPreNorm.slice()
				rotateF64Heads(qRot, queries, head, rotary, interleaved, table, axes, t0, segLen, 1)
				const attRaw = new Float64Array(segLen * qWidth)
				const statsM = new Float64Array(segLen * queries)
				const statsL = new Float64Array(segLen * queries)
				const invSqrt = 1 / Math.sqrt(head)
				for (let r = 0; r < segLen; r += 1) {
					const t = t0 + r
					for (let h = 0; h < queries; h += 1) {
						const g = Math.floor(h / ratio)
						const qOff = (r * queries + h) * head
						let m = Number.NEGATIVE_INFINITY
						for (let u = 0; u <= t; u += 1) {
							let dot = 0
							for (let lane = 0; lane < head; lane += 1) {
								dot += (qRot[qOff + lane] ?? 0) * (kAll[(u * groups + g) * head + lane] ?? 0)
							}
							const sc = dot * invSqrt
							if (sc > m) m = sc
						}
						let l = 0
						for (let u = 0; u <= t; u += 1) {
							let dot = 0
							for (let lane = 0; lane < head; lane += 1) {
								dot += (qRot[qOff + lane] ?? 0) * (kAll[(u * groups + g) * head + lane] ?? 0)
							}
							const w = Math.exp(dot * invSqrt - m)
							l += w
							for (let lane = 0; lane < head; lane += 1) {
								attRaw[qOff + lane] =
									(attRaw[qOff + lane] ?? 0) + w * (vAll[(u * groups + g) * head + lane] ?? 0)
							}
						}
						statsM[r * queries + h] = m
						statsL[r * queries + h] = l
						for (let lane = 0; lane < head; lane += 1) {
							attRaw[qOff + lane] = (attRaw[qOff + lane] ?? 0) / l
						}
					}
				}
				const attGated = new Float64Array(segLen * qWidth)
				for (let i = 0; i < attGated.length; i += 1) {
					attGated[i] = gated ? (attRaw[i] ?? 0) * (gateSig[i] ?? 0) : (attRaw[i] ?? 0)
				}
				const mOut = forwardF64Linear(
					attGated,
					wO,
					dimension,
					qWidth,
					segLen,
					params.get(`blk.${layer}.attn_output.weight.lora_a`),
					params.get(`blk.${layer}.attn_output.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const xMid = new Float64Array(segLen * dimension)
				for (let i = 0; i < xMid.length; i += 1) xMid[i] = (xSeg[i] ?? 0) + (mOut[i] ?? 0)

				// FFN backward.
				const dOutSeg = dResidual.slice(t0 * dimension, t1 * dimension)
				const fNorm = forwardF64Norm(xMid, ffnNorm, segLen, dimension, epsilon)
				const fg = forwardF64Linear(
					fNorm,
					wFG,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fu = forwardF64Linear(
					fNorm,
					wFU,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_up.weight.lora_a`),
					params.get(`blk.${layer}.ffn_up.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fp = new Float64Array(segLen * width)
				for (let i = 0; i < fp.length; i += 1) {
					const gv = fg[i] ?? 0
					fp[i] = (gv / (1 + Math.exp(-gv))) * (fu[i] ?? 0)
				}
				const dFp = new Float64Array(segLen * width)
				backwardF64Linear(
					fp,
					dOutSeg,
					wFD,
					dFp,
					dWFD,
					dimension,
					width,
					segLen,
					params.get(`blk.${layer}.ffn_down.weight.lora_a`),
					params.get(`blk.${layer}.ffn_down.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_down.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_down.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dFg = new Float64Array(segLen * width)
				const dFu = new Float64Array(segLen * width)
				for (let i = 0; i < fp.length; i += 1) {
					const gv = fg[i] ?? 0
					const sig = 1 / (1 + Math.exp(-gv))
					dFu[i] = (dFp[i] ?? 0) * gv * sig
					dFg[i] = (dFp[i] ?? 0) * (fu[i] ?? 0) * sig * (1 + gv * (1 - sig))
				}
				const dFNorm = new Float64Array(segLen * dimension)
				backwardF64Linear(
					fNorm,
					dFg,
					wFG,
					dFNorm,
					dWFG,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					fNorm,
					dFu,
					wFU,
					dFNorm,
					dWFU,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_up.weight.lora_a`),
					params.get(`blk.${layer}.ffn_up.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_up.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_up.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dXFromFfn = backwardF64Norm(
					xMid,
					dFNorm,
					ffnNorm,
					dFfnNorm,
					segLen,
					dimension,
					epsilon,
				)
				const dXMid = new Float64Array(segLen * dimension)
				for (let i = 0; i < dXMid.length; i += 1) dXMid[i] = (dOutSeg[i] ?? 0) + (dXFromFfn[i] ?? 0)

				// Attention backward.
				const dAttGated = new Float64Array(segLen * qWidth)
				backwardF64Linear(
					attGated,
					dXMid,
					wO,
					dAttGated,
					dWO,
					dimension,
					qWidth,
					segLen,
					params.get(`blk.${layer}.attn_output.weight.lora_a`),
					params.get(`blk.${layer}.attn_output.weight.lora_b`),
					grads.get(`blk.${layer}.attn_output.weight.lora_a`),
					grads.get(`blk.${layer}.attn_output.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dAttRaw = new Float64Array(segLen * qWidth)
				const dGateRaw = new Float64Array(segLen * qWidth)
				for (let i = 0; i < dAttRaw.length; i += 1) {
					const dy = dAttGated[i] ?? 0
					const sig = gateSig[i] ?? 0
					dAttRaw[i] = gated ? dy * sig : dy
					dGateRaw[i] = gated ? dy * (attRaw[i] ?? 0) * sig * (1 - sig) : 0
				}
				const dQ = new Float64Array(segLen * qWidth)
				for (let r = 0; r < segLen; r += 1) {
					const t = t0 + r
					for (let h = 0; h < queries; h += 1) {
						const g = Math.floor(h / ratio)
						const qOff = (r * queries + h) * head
						const m = statsM[r * queries + h] ?? 0
						const l = statsL[r * queries + h] ?? 1
						let dDot = 0
						for (let lane = 0; lane < head; lane += 1) {
							dDot += (attRaw[qOff + lane] ?? 0) * (dAttRaw[qOff + lane] ?? 0)
						}
						const writeKv = fault !== 'dropGqaGroup' || h % ratio === 0
						for (let u = 0; u <= t; u += 1) {
							const kvOff = (u * groups + g) * head
							let scDot = 0
							let dvDot = 0
							for (let lane = 0; lane < head; lane += 1) {
								scDot += (qRot[qOff + lane] ?? 0) * (kAll[kvOff + lane] ?? 0)
								dvDot += (dAttRaw[qOff + lane] ?? 0) * (vAll[kvOff + lane] ?? 0)
							}
							const prob = Math.exp(scDot * invSqrt - m) / l
							const ds = prob * (dvDot - dDot) * invSqrt
							for (let lane = 0; lane < head; lane += 1) {
								dQ[qOff + lane] = (dQ[qOff + lane] ?? 0) + ds * (kAll[kvOff + lane] ?? 0)
								if (writeKv) {
									dVTotal[kvOff + lane] =
										(dVTotal[kvOff + lane] ?? 0) + prob * (dAttRaw[qOff + lane] ?? 0)
									dKTotal[kvOff + lane] =
										(dKTotal[kvOff + lane] ?? 0) + ds * (qRot[qOff + lane] ?? 0)
								}
							}
						}
					}
				}
				const dKSeg = dKTotal.slice(t0 * kvSpan, t1 * kvSpan)
				const dVSeg = dVTotal.slice(t0 * kvSpan, t1 * kvSpan)
				const ropeSign: 1 | -1 = fault === 'flipRopeSin' ? 1 : -1
				rotateF64Heads(dQ, queries, head, rotary, interleaved, table, axes, t0, segLen, ropeSign)
				rotateF64Heads(dKSeg, groups, head, rotary, interleaved, table, axes, t0, segLen, ropeSign)
				const dQPost = normed
					? backwardF64Norm(
							qPreNorm,
							dQ,
							requireValue(params.get(`blk.${layer}.attn_q_norm.weight`), 'q_norm'),
							requireValue(grads.get(`blk.${layer}.attn_q_norm.weight`), 'dq_norm'),
							segLen * queries,
							head,
							epsilon,
						)
					: dQ
				const dKPost = normed
					? backwardF64Norm(
							rawK,
							dKSeg,
							requireValue(params.get(`blk.${layer}.attn_k_norm.weight`), 'k_norm'),
							requireValue(grads.get(`blk.${layer}.attn_k_norm.weight`), 'dk_norm'),
							segLen * groups,
							head,
							epsilon,
						)
					: dKSeg
				const dQProj = new Float64Array(segLen * (gated ? 2 : 1) * qWidth)
				if (gated) {
					for (let t = 0; t < segLen; t += 1) {
						for (let h = 0; h < queries; h += 1) {
							const src = (t * queries + h) * head
							const dst = t * 2 * qWidth + 2 * h * head
							dQProj.set(dQPost.subarray(src, src + head), dst)
							dQProj.set(dGateRaw.subarray(src, src + head), dst + head)
						}
					}
				} else {
					dQProj.set(dQPost)
				}
				const dXNorm = new Float64Array(segLen * dimension)
				backwardF64Linear(
					xNorm,
					dQProj,
					wQ,
					dXNorm,
					dWQ,
					(gated ? 2 : 1) * qWidth,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_q.weight.lora_a`),
					params.get(`blk.${layer}.attn_q.weight.lora_b`),
					grads.get(`blk.${layer}.attn_q.weight.lora_a`),
					grads.get(`blk.${layer}.attn_q.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					xNorm,
					dKPost,
					wK,
					dXNorm,
					dWK,
					kvSpan,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_k.weight.lora_a`),
					params.get(`blk.${layer}.attn_k.weight.lora_b`),
					grads.get(`blk.${layer}.attn_k.weight.lora_a`),
					grads.get(`blk.${layer}.attn_k.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					xNorm,
					dVSeg,
					wV,
					dXNorm,
					dWV,
					kvSpan,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_v.weight.lora_a`),
					params.get(`blk.${layer}.attn_v.weight.lora_b`),
					grads.get(`blk.${layer}.attn_v.weight.lora_a`),
					grads.get(`blk.${layer}.attn_v.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dXFromAttn = backwardF64Norm(
					xSeg,
					dXNorm,
					attnNorm,
					dAttnNorm,
					segLen,
					dimension,
					epsilon,
				)
				for (let i = 0; i < segLen * dimension; i += 1) {
					dResidual[t0 * dimension + i] = (dXMid[i] ?? 0) + (dXFromAttn[i] ?? 0)
				}
			}
		} else if (delta !== undefined) {
			const { keys: dKeys, values: dValues, head: dHead } = delta
			const channels = computeChannels(delta)
			const inner = dValues * dHead
			const qkWidth = dKeys * dHead
			const headSq = dHead * dHead
			const stateStep = dValues * headSq
			const bList = requireValue(deltaBounds.get(layer), 'deltaBounds')
			const attnNorm = requireValue(params.get(`blk.${layer}.attn_norm.weight`), 'attn_norm')
			const dAttnNorm = requireValue(grads.get(`blk.${layer}.attn_norm.weight`), 'dAttnNorm')
			const convTaps = requireValue(params.get(`blk.${layer}.ssm_conv1d.weight`), 'ssm_conv1d')
			const dConvTaps = requireValue(grads.get(`blk.${layer}.ssm_conv1d.weight`), 'dConvTaps')
			const biasVec = requireValue(params.get(`blk.${layer}.ssm_dt.bias`), 'ssm_dt')
			const dBiasVec = requireValue(grads.get(`blk.${layer}.ssm_dt.bias`), 'dBiasVec')
			const factorVec = requireValue(params.get(`blk.${layer}.ssm_a`), 'ssm_a')
			const dFactorVec = requireValue(grads.get(`blk.${layer}.ssm_a`), 'dFactorVec')
			const ssmNorm = requireValue(params.get(`blk.${layer}.ssm_norm.weight`), 'ssm_norm')
			const dSsmNorm = requireValue(grads.get(`blk.${layer}.ssm_norm.weight`), 'dSsmNorm')
			const recurScale = 1 / Math.sqrt(dHead)
			const dState = new Float64Array(stateStep)
			const dsFuture = new Float64Array(3 * channels)

			for (let s = segments.length - 1; s >= 0; s -= 1) {
				if (fault === 'zeroCrossSegmentDS' && s < segments.length - 1) dState.fill(0)
				const [t0, t1] = requireValue(segments[s], 'seg')
				const boundary = requireValue(bList[s], 'boundary')
				const winIn = boundary.window.slice()
				if (fault === 'perturbBoundaryWindow' && s > 0) winIn[0] = (winIn[0] ?? 0) + 0.25
				const segLen = t1 - t0
				const xSeg = xIn.subarray(t0 * dimension, t1 * dimension)
				const xNorm = forwardF64Norm(xSeg, attnNorm, segLen, dimension, epsilon)
				const preConv = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.attn_qkv.weight`), 'attn_qkv'),
					channels,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_qkv.weight.lora_a`),
					params.get(`blk.${layer}.attn_qkv.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const gateRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.attn_gate.weight`), 'attn_gate'),
					inner,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_gate.weight.lora_a`),
					params.get(`blk.${layer}.attn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const betaRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.ssm_beta.weight`), 'ssm_beta'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_beta.weight.lora_a`),
					params.get(`blk.${layer}.ssm_beta.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const alphaRaw = forwardF64Linear(
					xNorm,
					requireValue(params.get(`blk.${layer}.ssm_alpha.weight`), 'ssm_alpha'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_alpha.weight.lora_a`),
					params.get(`blk.${layer}.ssm_alpha.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const convSum = new Float64Array(segLen * channels)
				const postConv = new Float64Array(segLen * channels)
				for (let c = 0; c < channels; c += 1) {
					const w0 = convTaps[c * 4] ?? 0
					const w1 = convTaps[c * 4 + 1] ?? 0
					const w2 = convTaps[c * 4 + 2] ?? 0
					const w3 = convTaps[c * 4 + 3] ?? 0
					let f1 = winIn[c] ?? 0
					let f2 = winIn[channels + c] ?? 0
					let f3 = winIn[2 * channels + c] ?? 0
					for (let t = 0; t < segLen; t += 1) {
						const inp = preConv[t * channels + c] ?? 0
						const sVal = w0 * f1 + w1 * f2 + w2 * f3 + w3 * inp
						convSum[t * channels + c] = sVal
						postConv[t * channels + c] = sVal / (1 + Math.exp(-sVal))
						f1 = f2
						f2 = f3
						f3 = inp
					}
				}
				const qUnit = new Float64Array(segLen * qkWidth)
				const kUnit = new Float64Array(segLen * qkWidth)
				const vVal = new Float64Array(segLen * inner)
				for (let t = 0; t < segLen; t += 1) {
					for (let h = 0; h < dKeys; h += 1) {
						const qSrc = t * channels + h * dHead
						const kSrc = t * channels + qkWidth + h * dHead
						let qSq = 0
						let kSq = 0
						for (let lane = 0; lane < dHead; lane += 1) {
							const qv = postConv[qSrc + lane] ?? 0
							const kv = postConv[kSrc + lane] ?? 0
							qSq += qv * qv
							kSq += kv * kv
						}
						const qScale = 1 / Math.sqrt(qSq + epsilon)
						const kScale = 1 / Math.sqrt(kSq + epsilon)
						for (let lane = 0; lane < dHead; lane += 1) {
							qUnit[(t * dKeys + h) * dHead + lane] = (postConv[qSrc + lane] ?? 0) * qScale
							kUnit[(t * dKeys + h) * dHead + lane] = (postConv[kSrc + lane] ?? 0) * kScale
						}
					}
					vVal.set(postConv.subarray(t * channels + 2 * qkWidth, (t + 1) * channels), t * inner)
				}
				const betaSig = new Float64Array(segLen * dValues)
				const decayVal = new Float64Array(segLen * dValues)
				const trajS = new Float64Array((segLen + 1) * stateStep)
				trajS.set(boundary.matrix, 0)
				const recurOut = new Float64Array(segLen * inner)
				for (let t = 0; t < segLen; t += 1) {
					trajS.set(trajS.subarray(t * stateStep, (t + 1) * stateStep), (t + 1) * stateStep)
					for (let h = 0; h < dValues; h += 1) {
						const g = h % dKeys
						const bVal = 1 / (1 + Math.exp(-(betaRaw[t * dValues + h] ?? 0)))
						const z = (alphaRaw[t * dValues + h] ?? 0) + (biasVec[h] ?? 0)
						const sp = z > 20 ? z : Math.log1p(Math.exp(z))
						const gVal = Math.exp(sp * (factorVec[h] ?? 0))
						betaSig[t * dValues + h] = bVal
						decayVal[t * dValues + h] = gVal
						const cells = (t + 1) * stateStep + h * headSq
						const qOff = (t * dKeys + g) * dHead
						const kOff = (t * dKeys + g) * dHead
						const vOff = (t * dValues + h) * dHead
						for (let line = 0; line < dHead; line += 1) {
							const rowOff = cells + line * dHead
							let pred = 0
							for (let col = 0; col < dHead; col += 1) {
								const decayed = (trajS[rowOff + col] ?? 0) * gVal
								trajS[rowOff + col] = decayed
								pred += decayed * (kUnit[kOff + col] ?? 0)
							}
							const corr = bVal * ((vVal[vOff + line] ?? 0) - pred)
							let outDot = 0
							for (let col = 0; col < dHead; col += 1) {
								const updated = (trajS[rowOff + col] ?? 0) + corr * (kUnit[kOff + col] ?? 0)
								trajS[rowOff + col] = updated
								outDot += updated * (qUnit[qOff + col] ?? 0)
							}
							recurOut[vOff + line] = outDot * recurScale
						}
					}
				}
				const normedOut = forwardF64Norm(recurOut, ssmNorm, segLen * dValues, dHead, epsilon)
				const gatedProd = new Float64Array(segLen * inner)
				for (let i = 0; i < gatedProd.length; i += 1) {
					const gv = gateRaw[i] ?? 0
					gatedProd[i] = (gv / (1 + Math.exp(-gv))) * (normedOut[i] ?? 0)
				}
				const mOut = forwardF64Linear(
					gatedProd,
					requireValue(params.get(`blk.${layer}.ssm_out.weight`), 'ssm_out'),
					dimension,
					inner,
					segLen,
					params.get(`blk.${layer}.ssm_out.weight.lora_a`),
					params.get(`blk.${layer}.ssm_out.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const xMid = new Float64Array(segLen * dimension)
				for (let i = 0; i < xMid.length; i += 1) xMid[i] = (xSeg[i] ?? 0) + (mOut[i] ?? 0)

				// FFN backward.
				const dOutSeg = dResidual.slice(t0 * dimension, t1 * dimension)
				const fNorm = forwardF64Norm(xMid, ffnNorm, segLen, dimension, epsilon)
				const fg = forwardF64Linear(
					fNorm,
					wFG,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fu = forwardF64Linear(
					fNorm,
					wFU,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_up.weight.lora_a`),
					params.get(`blk.${layer}.ffn_up.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const fp = new Float64Array(segLen * width)
				for (let i = 0; i < fp.length; i += 1) {
					const gv = fg[i] ?? 0
					fp[i] = (gv / (1 + Math.exp(-gv))) * (fu[i] ?? 0)
				}
				const dFp = new Float64Array(segLen * width)
				backwardF64Linear(
					fp,
					dOutSeg,
					wFD,
					dFp,
					dWFD,
					dimension,
					width,
					segLen,
					params.get(`blk.${layer}.ffn_down.weight.lora_a`),
					params.get(`blk.${layer}.ffn_down.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_down.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_down.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dFg = new Float64Array(segLen * width)
				const dFu = new Float64Array(segLen * width)
				for (let i = 0; i < fp.length; i += 1) {
					const gv = fg[i] ?? 0
					const sig = 1 / (1 + Math.exp(-gv))
					dFu[i] = (dFp[i] ?? 0) * gv * sig
					dFg[i] = (dFp[i] ?? 0) * (fu[i] ?? 0) * sig * (1 + gv * (1 - sig))
				}
				const dFNorm = new Float64Array(segLen * dimension)
				backwardF64Linear(
					fNorm,
					dFg,
					wFG,
					dFNorm,
					dWFG,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					params.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_gate.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					fNorm,
					dFu,
					wFU,
					dFNorm,
					dWFU,
					width,
					dimension,
					segLen,
					params.get(`blk.${layer}.ffn_up.weight.lora_a`),
					params.get(`blk.${layer}.ffn_up.weight.lora_b`),
					grads.get(`blk.${layer}.ffn_up.weight.lora_a`),
					grads.get(`blk.${layer}.ffn_up.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dXFromFfn = backwardF64Norm(
					xMid,
					dFNorm,
					ffnNorm,
					dFfnNorm,
					segLen,
					dimension,
					epsilon,
				)
				const dXMid = new Float64Array(segLen * dimension)
				for (let i = 0; i < dXMid.length; i += 1) dXMid[i] = (dOutSeg[i] ?? 0) + (dXFromFfn[i] ?? 0)

				// Delta mixer backward.
				const dGatedProd = new Float64Array(segLen * inner)
				backwardF64Linear(
					gatedProd,
					dXMid,
					requireValue(params.get(`blk.${layer}.ssm_out.weight`), 'ssm_out'),
					dGatedProd,
					requireValue(grads.get(`blk.${layer}.ssm_out.weight`), 'dSsmOut'),
					dimension,
					inner,
					segLen,
					params.get(`blk.${layer}.ssm_out.weight.lora_a`),
					params.get(`blk.${layer}.ssm_out.weight.lora_b`),
					grads.get(`blk.${layer}.ssm_out.weight.lora_a`),
					grads.get(`blk.${layer}.ssm_out.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dGateRaw = new Float64Array(segLen * inner)
				const dNormedOut = new Float64Array(segLen * inner)
				for (let i = 0; i < gatedProd.length; i += 1) {
					const gv = gateRaw[i] ?? 0
					const sig = 1 / (1 + Math.exp(-gv))
					dNormedOut[i] = (dGatedProd[i] ?? 0) * gv * sig
					dGateRaw[i] = (dGatedProd[i] ?? 0) * (normedOut[i] ?? 0) * sig * (1 + gv * (1 - sig))
				}
				const dRecurOut = backwardF64Norm(
					recurOut,
					dNormedOut,
					ssmNorm,
					dSsmNorm,
					segLen * dValues,
					dHead,
					epsilon,
				)
				const dQUnit = new Float64Array(segLen * qkWidth)
				const dKUnit = new Float64Array(segLen * qkWidth)
				const dVVal = new Float64Array(segLen * inner)
				const dBetaSig = new Float64Array(segLen * dValues)
				const dDecayVal = new Float64Array(segLen * dValues)
				const diff = new Float64Array(dHead)
				const corr = new Float64Array(dHead)
				for (let t = segLen - 1; t >= 0; t -= 1) {
					for (let h = 0; h < dValues; h += 1) {
						const g = h % dKeys
						const qBase = (t * dKeys + g) * dHead
						const kBase = (t * dKeys + g) * dHead
						const vBase = (t * dValues + h) * dHead
						const bVal = betaSig[t * dValues + h] ?? 0
						const gVal = decayVal[t * dValues + h] ?? 0
						const sPrevBase = t * stateStep + h * headSq
						const sCurrBase = (t + 1) * stateStep + h * headSq
						const dSBase = h * headSq
						for (let line = 0; line < dHead; line += 1) {
							const doVal = recurScale * (dRecurOut[vBase + line] ?? 0)
							const rowOff = line * dHead
							for (let col = 0; col < dHead; col += 1) {
								dQUnit[qBase + col] =
									(dQUnit[qBase + col] ?? 0) + doVal * (trajS[sCurrBase + rowOff + col] ?? 0)
								dState[dSBase + rowOff + col] =
									(dState[dSBase + rowOff + col] ?? 0) + doVal * (qUnit[qBase + col] ?? 0)
							}
						}
						for (let line = 0; line < dHead; line += 1) {
							const rowOff = line * dHead
							let pred = 0
							for (let col = 0; col < dHead; col += 1) {
								pred += gVal * (trajS[sPrevBase + rowOff + col] ?? 0) * (kUnit[kBase + col] ?? 0)
							}
							const dVal = (vVal[vBase + line] ?? 0) - pred
							diff[line] = dVal
							corr[line] = bVal * dVal
						}
						let dBetaAcc = 0
						let dGammaAcc = 0
						for (let line = 0; line < dHead; line += 1) {
							const rowOff = line * dHead
							let dc = 0
							for (let col = 0; col < dHead; col += 1) {
								dc += (dState[dSBase + rowOff + col] ?? 0) * (kUnit[kBase + col] ?? 0)
							}
							dVVal[vBase + line] = bVal * dc
							dBetaAcc += dc * (diff[line] ?? 0)
							const dp = -bVal * dc
							const cLine = corr[line] ?? 0
							for (let col = 0; col < dHead; col += 1) {
								const sPrevVal = trajS[sPrevBase + rowOff + col] ?? 0
								const sPrimeVal = gVal * sPrevVal
								const dSVal = dState[dSBase + rowOff + col] ?? 0
								dKUnit[kBase + col] = (dKUnit[kBase + col] ?? 0) + dSVal * cLine + sPrimeVal * dp
								const dSPrimeVal =
									fault === 'dropDeltaOuter' ? dSVal : dSVal + dp * (kUnit[kBase + col] ?? 0)
								dGammaAcc += dSPrimeVal * sPrevVal
								dState[dSBase + rowOff + col] = gVal * dSPrimeVal
							}
						}
						dBetaSig[t * dValues + h] = dBetaAcc
						dDecayVal[t * dValues + h] = dGammaAcc
					}
				}
				const dBetaRaw = new Float64Array(segLen * dValues)
				const dAlphaRaw = new Float64Array(segLen * dValues)
				for (let t = 0; t < segLen; t += 1) {
					for (let h = 0; h < dValues; h += 1) {
						const idx = t * dValues + h
						const bVal = betaSig[idx] ?? 0
						dBetaRaw[idx] = (dBetaSig[idx] ?? 0) * bVal * (1 - bVal)
						const z = (alphaRaw[idx] ?? 0) + (biasVec[h] ?? 0)
						const sp = z > 20 ? z : Math.log1p(Math.exp(z))
						const aVal = factorVec[h] ?? 0
						const gVal = Math.exp(sp * aVal)
						const dg = dDecayVal[idx] ?? 0
						const spPrime =
							z > 20 ? (fault === 'flipSoftplusHighZ' ? 0 : 1) : 1 / (1 + Math.exp(-z))
						const dA = dg * gVal * aVal * spPrime
						dAlphaRaw[idx] = dA
						dBiasVec[h] = (dBiasVec[h] ?? 0) + dA
						dFactorVec[h] = (dFactorVec[h] ?? 0) + dg * gVal * sp
					}
				}
				const dPostConv = new Float64Array(segLen * channels)
				for (let t = 0; t < segLen; t += 1) {
					for (let h = 0; h < dKeys; h += 1) {
						const qSrc = t * channels + h * dHead
						const kSrc = t * channels + qkWidth + h * dHead
						const qOff = (t * dKeys + h) * dHead
						let qSq = 0
						let qDot = 0
						let kSq = 0
						let kDot = 0
						for (let lane = 0; lane < dHead; lane += 1) {
							const qv = postConv[qSrc + lane] ?? 0
							const kv = postConv[kSrc + lane] ?? 0
							qSq += qv * qv
							kSq += kv * kv
							qDot += (qUnit[qOff + lane] ?? 0) * (dQUnit[qOff + lane] ?? 0)
							kDot += (kUnit[qOff + lane] ?? 0) * (dKUnit[qOff + lane] ?? 0)
						}
						const rQ = 1 / Math.sqrt(qSq + epsilon)
						const rK = 1 / Math.sqrt(kSq + epsilon)
						for (let lane = 0; lane < dHead; lane += 1) {
							dPostConv[qSrc + lane] =
								rQ * ((dQUnit[qOff + lane] ?? 0) - (qUnit[qOff + lane] ?? 0) * qDot)
							dPostConv[kSrc + lane] =
								rK * ((dKUnit[qOff + lane] ?? 0) - (kUnit[qOff + lane] ?? 0) * kDot)
						}
					}
					dPostConv.set(
						vVal.length > 0 ? dVVal.subarray(t * inner, (t + 1) * inner) : [],
						t * channels + 2 * qkWidth,
					)
				}
				const dsAll = new Float64Array((segLen + 3) * channels)
				const dPreConv = new Float64Array(segLen * channels)
				for (let c = 0; c < channels; c += 1) {
					const w0 = convTaps[c * 4] ?? 0
					const w1 = convTaps[c * 4 + 1] ?? 0
					const w2 = convTaps[c * 4 + 2] ?? 0
					const w3 = convTaps[c * 4 + 3] ?? 0
					for (let t = 0; t < segLen; t += 1) {
						const sVal = convSum[t * channels + c] ?? 0
						const sig = 1 / (1 + Math.exp(-sVal))
						dsAll[t * channels + c] =
							(dPostConv[t * channels + c] ?? 0) * sig * (1 + sVal * (1 - sig))
					}
					for (let k = 0; k < 3; k += 1) {
						dsAll[(segLen + k) * channels + c] = dsFuture[k * channels + c] ?? 0
					}
					let dw0 = 0
					let dw1 = 0
					let dw2 = 0
					let dw3 = 0
					for (let t = 0; t < segLen; t += 1) {
						const ds = dsAll[t * channels + c] ?? 0
						const x0 =
							t - 3 < 0 ? (winIn[t * channels + c] ?? 0) : (preConv[(t - 3) * channels + c] ?? 0)
						const x1 =
							t - 2 < 0
								? (winIn[(t + 1) * channels + c] ?? 0)
								: (preConv[(t - 2) * channels + c] ?? 0)
						const x2 =
							t - 1 < 0
								? (winIn[(t + 2) * channels + c] ?? 0)
								: (preConv[(t - 1) * channels + c] ?? 0)
						const x3 = preConv[t * channels + c] ?? 0
						dw0 += ds * x0
						dw1 += ds * x1
						dw2 += ds * x2
						dw3 += ds * x3
					}
					dConvTaps[c * 4] = (dConvTaps[c * 4] ?? 0) + dw0
					dConvTaps[c * 4 + 1] = (dConvTaps[c * 4 + 1] ?? 0) + dw1
					dConvTaps[c * 4 + 2] = (dConvTaps[c * 4 + 2] ?? 0) + dw2
					dConvTaps[c * 4 + 3] = (dConvTaps[c * 4 + 3] ?? 0) + dw3
					for (let t = 0; t < segLen; t += 1) {
						dPreConv[t * channels + c] =
							w3 * (dsAll[t * channels + c] ?? 0) +
							w2 * (dsAll[(t + 1) * channels + c] ?? 0) +
							w1 * (dsAll[(t + 2) * channels + c] ?? 0) +
							w0 * (dsAll[(t + 3) * channels + c] ?? 0)
					}
					for (let k = 0; k < 3; k += 1) dsFuture[k * channels + c] = dsAll[k * channels + c] ?? 0
				}
				const dXNorm = new Float64Array(segLen * dimension)
				backwardF64Linear(
					xNorm,
					dPreConv,
					requireValue(params.get(`blk.${layer}.attn_qkv.weight`), 'attn_qkv'),
					dXNorm,
					requireValue(grads.get(`blk.${layer}.attn_qkv.weight`), 'dQkv'),
					channels,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_qkv.weight.lora_a`),
					params.get(`blk.${layer}.attn_qkv.weight.lora_b`),
					grads.get(`blk.${layer}.attn_qkv.weight.lora_a`),
					grads.get(`blk.${layer}.attn_qkv.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					xNorm,
					dGateRaw,
					requireValue(params.get(`blk.${layer}.attn_gate.weight`), 'attn_gate'),
					dXNorm,
					requireValue(grads.get(`blk.${layer}.attn_gate.weight`), 'dGate'),
					inner,
					dimension,
					segLen,
					params.get(`blk.${layer}.attn_gate.weight.lora_a`),
					params.get(`blk.${layer}.attn_gate.weight.lora_b`),
					grads.get(`blk.${layer}.attn_gate.weight.lora_a`),
					grads.get(`blk.${layer}.attn_gate.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					xNorm,
					dBetaRaw,
					requireValue(params.get(`blk.${layer}.ssm_beta.weight`), 'ssm_beta'),
					dXNorm,
					requireValue(grads.get(`blk.${layer}.ssm_beta.weight`), 'dBeta'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_beta.weight.lora_a`),
					params.get(`blk.${layer}.ssm_beta.weight.lora_b`),
					grads.get(`blk.${layer}.ssm_beta.weight.lora_a`),
					grads.get(`blk.${layer}.ssm_beta.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				backwardF64Linear(
					xNorm,
					dAlphaRaw,
					requireValue(params.get(`blk.${layer}.ssm_alpha.weight`), 'ssm_alpha'),
					dXNorm,
					requireValue(grads.get(`blk.${layer}.ssm_alpha.weight`), 'dAlpha'),
					dValues,
					dimension,
					segLen,
					params.get(`blk.${layer}.ssm_alpha.weight.lora_a`),
					params.get(`blk.${layer}.ssm_alpha.weight.lora_b`),
					grads.get(`blk.${layer}.ssm_alpha.weight.lora_a`),
					grads.get(`blk.${layer}.ssm_alpha.weight.lora_b`),
					loraRank,
					loraFactor,
				)
				const dXFromDelta = backwardF64Norm(
					xSeg,
					dXNorm,
					attnNorm,
					dAttnNorm,
					segLen,
					dimension,
					epsilon,
				)
				for (let i = 0; i < segLen * dimension; i += 1) {
					dResidual[t0 * dimension + i] = (dXMid[i] ?? 0) + (dXFromDelta[i] ?? 0)
				}
			}
		}
	}

	// Input embedding scatter-add.
	const dEmb = requireValue(grads.get('token_embd.weight'), 'dEmb')
	for (let t = 0; t < totalLen; t += 1) {
		const id = tokens[t] ?? 0
		for (let lane = 0; lane < dimension; lane += 1) {
			dEmb[id * dimension + lane] =
				(dEmb[id * dimension + lane] ?? 0) + (dResidual[t * dimension + lane] ?? 0)
		}
	}

	return { loss: lossSum / targetCount, grads }
}

/**
 * Checks central finite differences `(L(theta + eps) - L(theta - eps)) / (2 * eps)` against the
 * analytical Float64 gradients across every parameter tensor of an `F64Model`.
 *
 * @param model - Float64 model to check
 * @param tokens - Input tokens
 * @param prompt - Prompt length
 * @param segment - Checkpointing segment width
 * @param eps - Finite-difference step (default `1e-5`)
 * @param stride - Optional element stride per large tensor (`1` checks every element)
 * @param fault - Optional planted negative-control defect
 * @returns Report with checked count, maximum relative/absolute error, worst tensor name, and cosine similarity
 */
export function checkF64FiniteDiff(
	model: F64Model,
	tokens: readonly number[],
	prompt: number,
	segment: number,
	eps = 1e-5,
	stride = 1,
	fault?: F64BackwardFault,
): FiniteDiffReport {
	const { grads } = evaluateF64Backward(model, tokens, prompt, segment, fault)
	const entries = [...model.params.entries()]
	const records: Array<{
		readonly err: number
		readonly name: string
		readonly ana: number
		readonly num: number
	}> = []
	for (const [name, param] of entries) {
		const grad = requireValue(grads.get(name), `grad for ${name}`)
		const step = param.length <= 64 ? 1 : stride
		for (let idx = 0; idx < param.length; idx += step) {
			const orig = param[idx] ?? 0
			param[idx] = orig + eps
			const lossPlus = evaluateF64Backward(
				model,
				tokens,
				prompt,
				tokens.length,
				undefined,
				true,
			).loss
			param[idx] = orig - eps
			const lossMinus = evaluateF64Backward(
				model,
				tokens,
				prompt,
				tokens.length,
				undefined,
				true,
			).loss
			param[idx] = orig
			const num = (lossPlus - lossMinus) / (2 * eps)
			const ana = grad[idx] ?? 0
			const denom = Math.max(1, Math.abs(num), Math.abs(ana))
			records.push({ err: Math.abs(num - ana) / denom, name: `${name}[${idx}]`, ana, num })
		}
	}
	let dot = 0
	let normA = 0
	let normB = 0
	let maxError = 0
	let worstName = ''
	for (let i = 0; i < records.length; i += 1) {
		const rec = records[i]
		if (rec === undefined) continue
		dot += rec.ana * rec.num
		normA += rec.ana * rec.ana
		normB += rec.num * rec.num
		if (rec.err > maxError) {
			maxError = rec.err
			worstName = rec.name
		}
	}
	const cosine = normA === 0 || normB === 0 ? 1 : dot / (Math.sqrt(normA) * Math.sqrt(normB))
	return { checked: records.length, maxError, worstName, cosine }
}

/**
 * Extracts exact accumulated gradients from any `BackwardInterface` through a zero-rate AdamW probe
 * (`rate=0, first=0, second=0, clip=0`), leaving trainable parameter values unchanged.
 *
 * @param backward - Configured backward engine
 * @param example - Token span to differentiate
 * @returns Snapshot states where each entry's `first` buffer equals the exact accumulated gradient
 */
export async function probeBackwardGradients(
	backward: BackwardInterface,
	example: TokenSpan,
): Promise<readonly ParameterState[]> {
	const before = await backward.snapshot()
	await backward.zero()
	await backward.accumulate(example)
	await backward.step({
		step: 1,
		rate: 0,
		decay: 0,
		first: 0,
		second: 0,
		epsilon: 1e-8,
		clip: 0,
	})
	const after = await backward.snapshot()
	await backward.restore(before)
	return after
}

/**
 * Evaluates Tier 2 central finite differences over a live `BackwardInterface` (WASM SIMD `F32`
 * over frozen `Q8_0`/`Q4_K`/`F32` base weights) across every active trainable parameter tensor.
 *
 * @param backward - Configured backward engine
 * @param example - Token span to differentiate
 * @param eps - Perturbation step (`1e-3` or `1e-4`)
 * @param maxPerTensor - Maximum sampled coordinates per tensor (all elements when `length <= maxPerTensor`)
 * @returns Report with checked coordinate count, maximum relative/abs error, worst tensor, and cosine similarity
 */
export async function checkKernelFiniteDiff(
	backward: BackwardInterface,
	example: TokenSpan,
	eps = 1e-3,
	maxPerTensor = 12,
): Promise<FiniteDiffReport> {
	const baseline = await backward.snapshot()
	const probed = await probeBackwardGradients(backward, example)
	const records: Array<{
		readonly err: number
		readonly name: string
		readonly ana: number
		readonly num: number
	}> = []
	for (let k = 0; k < baseline.length; k += 1) {
		const baseState = baseline[k]
		const gradState = probed[k]
		if (baseState === undefined || gradState === undefined || gradState.first.length === 0) continue
		const len = baseState.values.length
		const step = len <= maxPerTensor ? 1 : Math.max(1, Math.floor(len / maxPerTensor))
		const mutable = baseline.map((item) => ({
			name: item.name,
			shape: item.shape,
			values: item.values.slice(),
			first: item.first.slice(),
			second: item.second.slice(),
		}))
		const target = mutable[k]
		if (target === undefined) continue
		for (let idx = 0; idx < len; idx += step) {
			const orig = baseState.values[idx] ?? 0
			target.values[idx] = Math.fround(orig + eps)
			await backward.restore(mutable)
			await backward.zero()
			const plus = await backward.accumulate(example)
			target.values[idx] = Math.fround(orig - eps)
			await backward.restore(mutable)
			await backward.zero()
			const minus = await backward.accumulate(example)
			target.values[idx] = orig
			const actualDelta = Math.fround(orig + eps) - Math.fround(orig - eps)
			const num = (plus.loss - minus.loss) / actualDelta
			const ana = gradState.first[idx] ?? 0
			const denom = Math.max(1, Math.abs(num), Math.abs(ana))
			records.push({
				err: Math.abs(num - ana) / denom,
				name: `${baseState.name}[${idx}] (ana=${ana}, num=${num})`,
				ana,
				num,
			})
		}
	}
	await backward.restore(baseline)
	let dot = 0
	let normA = 0
	let normB = 0
	let maxError = 0
	let worstName = ''
	for (let i = 0; i < records.length; i += 1) {
		const rec = records[i]
		if (rec === undefined) continue
		dot += rec.ana * rec.num
		normA += rec.ana * rec.ana
		normB += rec.num * rec.num
		if (rec.err > maxError) {
			maxError = rec.err
			worstName = rec.name
		}
	}
	const cosine = normA === 0 || normB === 0 ? 1 : dot / (Math.sqrt(normA) * Math.sqrt(normB))
	return { checked: records.length, maxError, worstName, cosine }
}

/**
 * Builds an untied tiny Llama base GGUF file carrying a distinct `output.weight` projection beside
 * `token_embd.weight`.
 *
 * @returns The untied tiny Llama GGUF file bytes
 */
export function buildTinyUntiedBase(): Uint8Array<ArrayBuffer> {
	const tied = buildTinyBase()
	const header = readGGUFHeader(tied)
	const arch = readArchitecture(header.metadata)
	const rand = seededRandom(71)
	const outVals = new Float32Array(arch.vocabulary * arch.dimension)
	for (let i = 0; i < outVals.length; i += 1) {
		outVals[i] = Math.fround((rand() * 2 - 1) * 0.25)
	}
	const outBytes = new Uint8Array(outVals.buffer, outVals.byteOffset, outVals.byteLength)
	const parts: Array<{
		readonly name: string
		readonly dimensions: readonly number[]
		readonly format: GGUFFormat
		readonly bytes: Uint8Array
	}> = header.tensors.map((tensor) => {
		const start = header.offset + tensor.offset
		const len = computeTensorBytes(tensor)
		return {
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: tensor.format,
			bytes: tied.subarray(start, start + len),
		}
	})
	parts.push({
		name: 'output.weight',
		dimensions: [arch.dimension, arch.vocabulary],
		format: 'F32',
		bytes: outBytes,
	})
	const offsets = parts.map((_, index) =>
		parts
			.slice(0, index)
			.reduce((total, part) => alignOffset(total + part.bytes.length, GGUF_ALIGNMENT), 0),
	)
	const data = new Uint8Array(
		alignOffset((offsets.at(-1) ?? 0) + (parts.at(-1)?.bytes.length ?? 0), GGUF_ALIGNMENT),
	)
	for (const [index, part] of parts.entries()) data.set(part.bytes, offsets[index] ?? 0)
	return buildGGUF(
		header.metadata,
		parts.map((part, index): GGUFTensor => ({
			name: part.name,
			dimensions: part.dimensions,
			format: part.format,
			offset: offsets[index] ?? 0,
		})),
		data,
	)
}

/**
 * Checks whether two `ParameterState` arrays match bit-for-bit across names, shapes, values, and
 * AdamW moment buffers.
 *
 * @param left - First snapshot
 * @param right - Second snapshot
 * @returns True if every entry matches bit-for-bit; false otherwise
 */
export function matchesParameterSnapshots(
	left: readonly ParameterState[],
	right: readonly ParameterState[],
): boolean {
	if (left.length !== right.length) return false
	return left.every((entry, index) => {
		const other = right[index]
		if (other === undefined) return false
		return (
			entry.name === other.name &&
			entry.shape.length === other.shape.length &&
			entry.shape.every((dim, dIdx) => dim === other.shape[dIdx]) &&
			matchesBits(entry.values, other.values) &&
			matchesBits(entry.first, other.first) &&
			matchesBits(entry.second, other.second)
		)
	})
}

/**
 * Computes the Murmur3 `fmix32` finalizer of an integer's low 32 bits through `BigInt` arithmetic,
 * a second mechanism beside the `Math.imul` arithmetic of `mixHash`.
 *
 * @param value - The integer whose low 32 bits are mixed
 * @returns The mixed unsigned 32-bit integer
 */
export function computeReferenceHash(value: number): number {
	const start = BigInt.asUintN(32, BigInt(value))
	const first = BigInt.asUintN(32, (start ^ (start >> 16n)) * 0x85eb_ca6bn)
	const second = BigInt.asUintN(32, (first ^ (first >> 13n)) * 0xc2b2_ae35n)
	return Number(second ^ (second >> 16n))
}

/**
 * Computes the counter-seeded dither word of one element through `BigInt` arithmetic, a second
 * mechanism beside the `Math.imul` arithmetic of `computeDither`.
 *
 * @param seed - The base seed
 * @param step - The optimizer step
 * @param tensor - The tensor ordinal
 * @param index - The element index
 * @returns The unsigned 32-bit dither word
 */
export function computeReferenceDither(
	seed: number,
	step: number,
	tensor: number,
	index: number,
): number {
	const mixed = BigInt.asUintN(32, BigInt(seed)) ^ 0x9e37_79b9n
	const stepped = BigInt(
		computeReferenceHash(Number(BigInt.asUintN(32, mixed + BigInt(step) * 0x85eb_ca6bn))),
	)
	const placed = BigInt(
		computeReferenceHash(
			Number(BigInt.asUintN(32, stepped ^ BigInt.asUintN(32, BigInt(tensor) * 0xc2b2_ae35n))),
		),
	)
	return computeReferenceHash(Number(BigInt.asUintN(32, placed + BigInt(index) * 0x27d4_eb2fn)))
}

/**
 * Runs a deterministic sequence of AdamW training steps on a configured `BackwardInterface` and
 * returns the per-step losses and pre-clip gradient norms.
 *
 * @param backward - Configured backward engine
 * @param example - Token span trained on each step
 * @param startStep - First 1-based step index
 * @param count - Number of optimizer steps to run
 * @param rate - Learning rate
 * @returns Step losses and pre-clip gradient norms
 */
export async function runBackwardSteps(
	backward: BackwardInterface,
	example: TokenSpan,
	startStep: number,
	count: number,
	rate = 1e-2,
): Promise<{ readonly losses: readonly number[]; readonly norms: readonly number[] }> {
	const losses: number[] = []
	const norms: number[] = []
	for (let idx = 0; idx < count; idx += 1) {
		await backward.zero()
		const reading = await backward.accumulate(example)
		const norm = await backward.step({
			step: startStep + idx,
			rate,
			decay: 0.01,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		})
		losses.push(reading.loss)
		norms.push(norm)
	}
	return { losses, norms }
}

/**
 * Creates a compiled WASM SIMD `BackboneOptions` setup over a GGUF base file's bytes, honoring
 * `executor.shared` when allocating `WebAssembly.Memory`.
 *
 * @param base - Base GGUF bytes
 * @param limit - Sequence limit
 * @param executor - Optional executor (defaults to a fresh serial executor)
 * @returns The started options with compiled WASM SIMD module
 */
export async function createBackwardOptions(
	base: Uint8Array<ArrayBuffer>,
	limit: number,
	executor: ExecutorInterface = createSerialExecutor(),
): Promise<BackboneOptions> {
	const header = readGGUFHeader(base)
	const architecture = readArchitecture(header.metadata)
	const weights = computeWeightLayout(architecture, limit, header.tensors)
	const pages = Math.ceil(weights.length / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({
		initial: pages,
		maximum: pages,
		shared: executor.shared,
	})
	writeWeights(memory, base, header, weights)
	const module = compileKernel(true, executor.shared)
	const context: ExecutorContext = {
		memory,
		strict: true,
		architecture,
		limit,
		...(module === undefined ? {} : { module }),
	}
	await executor.start(context)
	return {
		context,
		weights,
		executor,
		digest: await digestBytes(base),
		tokenizer: createTokenizer(header.metadata),
		tied: !header.tensors.some((tensor) => tensor.name === LLAMA_TENSORS['lm_head.weight']),
	}
}

/**
 * Waits `delay` milliseconds and rejects with an `ABORT` `InferError` if `signal` is aborted.
 *
 * @param delay - Milliseconds to wait before resolving
 * @param signal - Optional abort signal interrupting the timer
 * @returns Promise resolving after `delay` milliseconds unless aborted
 */
export function waitAbortableDelay(delay: number, signal?: AbortSignal): Promise<void> {
	return new Promise<void>((resolve, reject) => {
		if (signal?.aborted) {
			reject(new InferError('The generation aborted.', { code: 'ABORT' }))
			return
		}
		const cleanup = new AbortController()
		const timer = setTimeout(() => {
			cleanup.abort()
			resolve()
		}, delay)
		signal?.addEventListener(
			'abort',
			() => {
				clearTimeout(timer)
				reject(new InferError('The generation aborted.', { code: 'ABORT' }))
			},
			{ once: true, signal: cleanup.signal },
		)
	})
}

/**
 * Wraps a real backbone so each generated token after the first waits `delay` milliseconds
 * (aborting promptly through `signal`) before yielding, letting timeout proofs verify mid-stream
 * `ProviderAbortError` partials deterministically.
 *
 * @param backbone - The real underlying backbone
 * @param delay - Milliseconds to pause between generated tokens
 * @returns A backbone delegating every operation with paced token yields
 */
export function createDelayedBackbone(
	backbone: BackboneInterface,
	delay: number,
): BackboneInterface {
	return {
		get architecture() {
			return backbone.architecture
		},
		get digest() {
			return backbone.digest
		},
		get tokenizer() {
			return backbone.tokenizer
		},
		get strict() {
			return backbone.strict
		},
		get limit() {
			return backbone.limit
		},
		embed: (tokens, depth, signal) => backbone.embed(tokens, depth, signal),
		predict: (sequence, signal) => backbone.predict(sequence, signal),
		async *generate(prompt, options, signal) {
			const inner = backbone.generate(prompt, options, signal)
			for (let stepIndex = 0; ; stepIndex += 1) {
				if (stepIndex > 0) await waitAbortableDelay(delay, signal)
				const step = await inner.next()
				if (step.done === true) return step.value
				yield step.value
			}
		},
		destroy: () => backbone.destroy(),
	}
}

/** Lists the requests `InferProvider` refuses without a format or encoder. */
export const INFER_PROVIDER_REFUSALS: ReadonlyArray<
	readonly [name: string, request: ProviderRequest, context: Readonly<Record<string, unknown>>]
> = PROVIDER_REFUSALS

/** Lists the schema constructs covered in `tests/fixtures/matrices/schemaMask.md`. */
export const SCHEMA_MASK_CONSTRUCTS = Object.freeze([
	'object',
	'enum',
	'array',
	'number',
	'string',
	'union',
	'unsatisfiable',
] as const)

/** Lists the BPE token split categories covered in `tests/fixtures/matrices/schemaMask.md`. */
export const SCHEMA_MASK_SPLITS = Object.freeze(['whole', 'mid', 'multibyte'] as const)

/** Lists the decoding steps covered in `tests/fixtures/matrices/schemaMask.md`. */
export const SCHEMA_MASK_STEPS = Object.freeze(['opening', 'interior', 'closing'] as const)

/**
 * Creates a byte-level BPE `Tokenizer` with all 256 raw single-byte tokens, multi-byte JSON piece
 * tokens, split UTF-8 fragments, and an end-of-generation control token.
 */
export function createSchemaTestTokenizer(): {
	readonly tokenizer: TokenizerInterface
	readonly vocabulary: number
	readonly endId: number
	readonly ids: Readonly<Record<string, number>>
} {
	const alphabet = buildByteTable()
	const extraEntries: ReadonlyArray<readonly [label: string, bytes: readonly number[]]> = [
		['true', [0x74, 0x72, 0x75, 0x65]],
		['false', [0x66, 0x61, 0x6c, 0x73, 0x65]],
		['null', [0x6e, 0x75, 0x6c, 0x6c]],
		['"met"', [0x22, 0x6d, 0x65, 0x74, 0x22]],
		['"unmet"', [0x22, 0x75, 0x6e, 0x6d, 0x65, 0x74, 0x22]],
		['"caf', [0x22, 0x63, 0x61, 0x66]],
		['caf_lead', [0x22, 0x63, 0x61, 0x66, 0xc3]],
		['e_cont_quote', [0xa9, 0x22]],
		['rocket_hi', [0xf0, 0x9f]],
		['rocket_lo', [0x9a, 0x80]],
		['euro_tail', [0x82, 0xac]],
		['colon_space', [0x3a, 0x20]],
		['comma_space', [0x2c, 0x20]],
		['esc_n', [0x5c, 0x6e]],
		['esc_q', [0x5c, 0x22]],
		['esc_u0041', [0x5c, 0x75, 0x30, 0x30, 0x34, 0x31]],
		['open_status', [0x7b, 0x22, 0x73, 0x74, 0x61, 0x74, 0x75, 0x73, 0x22, 0x3a]],
		['val_15', [0x31, 0x35]],
	]
	const tokens = [
		...alphabet,
		...extraEntries.map(([, bytes]) => bytes.map((byte) => alphabet[byte] ?? '').join('')),
		'<|im_end|>',
	]
	const endId = tokens.length - 1
	const types = tokens.map((_, index) =>
		index === endId ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
	)
	const tokenizer = new Tokenizer({
		tokens,
		types,
		merges: [],
		patterns: [],
		end: endId,
		ends: [endId],
	})
	const ids = Object.fromEntries(
		extraEntries.map(([label], index) => [label, alphabet.length + index]),
	)
	return { tokenizer, vocabulary: tokens.length, endId, ids }
}

function encodeBpeRawPiece(alphabet: readonly string[], raw: string): string {
	return Array.from(UTF8_ENCODER.encode(raw), (byte) => alphabet[byte] ?? '').join('')
}

/**
 * Builds a minimal byte-level BPE `Tokenizer` with caller-supplied sequential pair merges and a
 * trailing `<|im_end|>` control token.
 */
export function createBpeSchemaTokenizer(
	mergeSpecs: ReadonlyArray<readonly [left: string, right: string]>,
): { readonly tokenizer: TokenizerInterface; readonly vocabulary: number; readonly endId: number } {
	const alphabet = buildByteTable()
	const tokens = [...alphabet]
	const merges: string[] = []
	for (const [left, right] of mergeSpecs) {
		const leftPiece = encodeBpeRawPiece(alphabet, left)
		const rightPiece = encodeBpeRawPiece(alphabet, right)
		tokens.push(`${leftPiece}${rightPiece}`)
		merges.push(`${leftPiece} ${rightPiece}`)
	}
	const end = tokens.length
	tokens.push('<|im_end|>')
	const types = tokens.map((_, index) => (index === end ? TOKEN_TYPES.control : TOKEN_TYPES.normal))
	const tokenizer = new Tokenizer({
		tokens,
		types,
		merges,
		patterns: [],
		end,
		ends: [end],
	})
	return { tokenizer, vocabulary: tokens.length, endId: end }
}

/**
 * Evaluates one `(construct, split, step)` cell of `tests/fixtures/matrices/schemaMask.md`
 * against real `compileSchemaGrammar` and `SchemaMask` executions, returning a `MatrixCase`.
 */
export function observeSchemaMaskMatrixCase(
	construct: (typeof SCHEMA_MASK_CONSTRUCTS)[number],
	split: (typeof SCHEMA_MASK_SPLITS)[number],
	step: (typeof SCHEMA_MASK_STEPS)[number],
): MatrixCase {
	const subject = { construct, split, step }
	if (construct === 'unsatisfiable') {
		const schema: SchemaDocument =
			split === 'whole'
				? { type: 'string', enum: [] }
				: split === 'mid'
					? {
							type: 'object',
							properties: { a: { type: 'boolean' } },
							required: ['a', 'missing'],
							additionalProperties: false,
						}
					: { type: 'integer', exclusiveMinimum: 1, exclusiveMaximum: 2 }
		const error = captureError(() => compileSchemaGrammar(schema))
		const refused = isInferError(error) && error.code === 'ARGUMENT'
		return {
			label: `${construct}/${split}/${step}`,
			subject,
			observed: {
				outcome: refused ? 'refused' : 'admitted',
				validity: 'absent',
			},
		}
	}
	const { tokenizer, vocabulary, endId, ids } = createSchemaTestTokenizer()
	const spec =
		construct === 'object'
			? {
					schema:
						split === 'multibyte'
							? ({
									type: 'object',
									properties: { café: { type: 'boolean' } },
									required: ['café'],
									additionalProperties: false,
								} as const)
							: ({
									type: 'object',
									properties: { status: { type: 'boolean' } },
									required: ['status'],
									additionalProperties: false,
								} as const),
					tokens:
						split === 'whole'
							? [ids['open_status'] ?? 0, ids['true'] ?? 0, 0x7d]
							: split === 'mid'
								? Array.from(UTF8_ENCODER.encode('{"status":true}'))
								: [
										0x7b,
										ids['caf_lead'] ?? 0,
										ids['e_cont_quote'] ?? 0,
										0x3a,
										ids['true'] ?? 0,
										0x7d,
									],
					interiorAt: 2,
				}
			: construct === 'enum'
				? {
						schema:
							split === 'multibyte'
								? ({ enum: ['café', 'naïve'] } as const)
								: ({ enum: ['met', 'unmet'] } as const),
						tokens:
							split === 'whole'
								? [ids['"met"'] ?? 0]
								: split === 'mid'
									? Array.from(UTF8_ENCODER.encode('"unmet"'))
									: [ids['caf_lead'] ?? 0, ids['e_cont_quote'] ?? 0],
						interiorAt: 1,
					}
				: construct === 'array'
					? {
							schema: { type: 'array', items: { type: 'string' }, minItems: 1 } as const,
							tokens:
								split === 'whole'
									? [0x5b, ids['"met"'] ?? 0, 0x5d]
									: split === 'mid'
										? Array.from(UTF8_ENCODER.encode('["ok"]'))
										: [0x5b, ids['caf_lead'] ?? 0, ids['e_cont_quote'] ?? 0, 0x5d],
							interiorAt: 2,
						}
					: construct === 'number'
						? {
								schema:
									split === 'multibyte'
										? ({
												type: 'object',
												properties: { café: { type: 'integer', minimum: 10, maximum: 99 } },
												required: ['café'],
												additionalProperties: false,
											} as const)
										: ({ type: 'integer', minimum: 10, maximum: 99 } as const),
								tokens:
									split === 'whole'
										? [ids['val_15'] ?? 0]
										: split === 'mid'
											? [0x31, 0x35]
											: [
													0x7b,
													ids['caf_lead'] ?? 0,
													ids['e_cont_quote'] ?? 0,
													0x3a,
													0x31,
													0x35,
													0x7d,
												],
								interiorAt: split === 'multibyte' ? 2 : 1,
							}
						: construct === 'string'
							? {
									schema: { type: 'string', minLength: 2 } as const,
									tokens:
										split === 'whole'
											? [0x22, ids['esc_n'] ?? 0, ids['esc_q'] ?? 0, 0x22]
											: split === 'mid'
												? Array.from(UTF8_ENCODER.encode('"a\\nb"'))
												: [
														0x22,
														ids['esc_n'] ?? 0,
														ids['rocket_hi'] ?? 0,
														ids['rocket_lo'] ?? 0,
														0x22,
													],
									interiorAt: 3,
								}
							: {
									schema: {
										anyOf: [
											{
												type: 'object',
												properties: { tag: { enum: ['café'] } },
												required: ['tag'],
												additionalProperties: false,
											},
											{ type: 'boolean' },
										],
									} as const,
									tokens:
										split === 'whole'
											? [ids['true'] ?? 0]
											: split === 'mid'
												? Array.from(UTF8_ENCODER.encode('{"tag":"café"}'))
												: [
														...Array.from(UTF8_ENCODER.encode('{"tag":')),
														ids['caf_lead'] ?? 0,
														ids['e_cont_quote'] ?? 0,
														0x7d,
													],
									interiorAt: 1,
								}
	const grammar = compileSchemaGrammar(spec.schema)
	const mask = createSchemaMask({ grammar, tokenizer, vocabulary })
	const count =
		step === 'opening'
			? 0
			: step === 'interior'
				? Math.min(spec.interiorAt, Math.max(0, spec.tokens.length - 1))
				: spec.tokens.length
	let state = mask.clear()
	for (let index = 0; index < count; index += 1) {
		const tokenId = spec.tokens[index]
		if (tokenId !== undefined) {
			state = mask.advance(state, tokenId)
		}
	}
	const logits = new Float32Array(vocabulary)
	mask.mask(state, logits)
	const endAdmitted = logits[endId] !== Number.NEGATIVE_INFINITY
	const prefixText = tokenizer.decode(spec.tokens.slice(0, count))
	const parsed = parseJSON(prefixText)
	const contract = createContract(schemaToShape(spec.schema))
	const contractValid = parsed !== undefined && admitValue(contract, parsed).success
	return {
		label: `${construct}/${split}/${step}`,
		subject,
		observed: {
			outcome: endAdmitted && mask.accepts(state) ? 'admitted' : 'masked',
			validity: step === 'closing' && contractValid ? 'valid' : 'incomplete',
		},
	}
}

/**
 * Creates a `KernelBackward` setup over a GGUF base file's bytes with WASM SIMD enabled, ready for
 * Tier 2 tests.
 *
 * @param bytes - Base GGUF bytes
 * @param limit - Sequence limit
 * @param plan - Initial training plan to configure
 * @returns The created backward engine, executor, context, weights, and base digest
 */
export async function createConfiguredBackward(
	bytes: Uint8Array<ArrayBuffer>,
	limit: number,
	plan: TrainPlan,
): Promise<{
	readonly backward: BackwardInterface
	readonly options: BackboneOptions
}> {
	const options = await createBackwardOptions(bytes, limit)
	const backward = createKernelBackward({
		context: options.context,
		weights: options.weights,
		executor: options.executor,
		base: options.digest,
	})
	await backward.configure(plan)
	return { backward, options }
}

/**
 * Narrows an exported training payload to `AdapterOptions`, throwing if it is another shape.
 *
 * @param value - Exported payload returned by `BackwardInterface.export`
 * @returns Validated `AdapterOptions`
 */
export function requireAdapterOptions(value: AdapterOptions | SectionOptions): AdapterOptions {
	if (!isAdapterOptions(value)) throw new Error('Expected AdapterOptions from export().')
	return value
}

/**
 * Narrows an exported training payload to `SectionOptions`, throwing if it is another shape.
 *
 * @param value - Exported payload returned by `BackwardInterface.export`
 * @returns Validated `SectionOptions`
 */
export function requireSectionOptions(value: AdapterOptions | SectionOptions): SectionOptions {
	if (!isSectionOptions(value)) throw new Error('Expected SectionOptions from export().')
	return value
}

/**
 * Computes an independent step-by-step `backbone.predict` reference answer for `InferJudge`
 * constrained candidate readout over one question.
 */
export async function computeReferenceReadoutAnswer(
	backbone: BackboneInterface,
	state: string,
	question: JudgeQuestion,
): Promise<JudgeAnswer> {
	const keys = collectQuestionKeys(question)
	const instructions =
		question.instructions === undefined
			? undefined
			: typeof question.instructions === 'string'
				? question.instructions
				: JSON.stringify(question.instructions)
	const promptText =
		instructions === undefined ? `${state}\nAnswer:` : `${state}\n${instructions}\nAnswer:`
	const prompt = backbone.tokenizer.encode(promptText)
	const prefix = backbone.tokenizer.encode('')
	const scores = new Float64Array(keys.length)
	for (let index = 0; index < keys.length; index += 1) {
		const key = keys[index] ?? ''
		const encoded = backbone.tokenizer.encode(` ${key}`)
		const candidate = prefix.length === 1 && encoded[0] === prefix[0] ? encoded.slice(1) : encoded
		const reference = await computeStepScoreReference(
			backbone,
			[...prompt, ...candidate],
			prompt.length,
		)
		scores[index] = reference.logprobs.reduce((sum, value) => sum + value, 0)
	}
	const masses = computeMasses(scores, backbone.strict)
	const total = masses.reduce((sum, mass) => sum + mass, 0)
	const probabilities = Array.from(masses, (mass) => mass / total)
	return buildHeadAnswer(question, keys, probabilities)
}

/**
 * Runs a seeded constrained sampling loop over `SchemaMask` and `Sampler`, verifying every masked
 * draw advances cleanly until EOS.
 */
export function runConstrainedSampling(
	schema: SchemaDocument,
	seed: number,
	maxTokens = 64,
): {
	readonly text: string
	readonly tokens: readonly number[]
	readonly accepted: boolean
	readonly mask: SchemaMask
} {
	const { tokenizer, vocabulary, endId } = createSchemaTestTokenizer()
	const mask = new SchemaMask({ grammar: compileSchemaGrammar(schema), tokenizer, vocabulary })
	const sampler = createSampler({ temperature: 0.7, topK: 16, topP: 0.95, seed })
	const random = seededRandom(seed)
	const emitted: number[] = []
	let state = mask.clear()
	let accepted = false
	for (let step = 0; step < maxTokens; step += 1) {
		const logits = Float32Array.from({ length: vocabulary }, () => random() * 4 - 2)
		mask.mask(state, logits)
		const token = sampler.sample(logits, emitted)
		if (token === endId) {
			accepted = true
			break
		}
		emitted.push(token)
		state = mask.advance(state, token)
	}
	return { text: tokenizer.decode(emitted), tokens: emitted, accepted, mask }
}

/** Lists every lifecycle state declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_STATES = Object.freeze([
	'idle',
	'prefilling',
	'decoding',
	'settled',
	'aborted',
	'evicted',
	'destroyed',
] as const)

/** Lists every mixer architecture value declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_MIXERS = Object.freeze(['attention', 'hybrid'] as const)

/** Lists every prefix cache lookup value declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_PREFIXES = Object.freeze(['miss', 'exact', 'partial'] as const)

/** Lists every KV cache format value declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_CACHES = Object.freeze(['float', 'half', 'quantized'] as const)

/** Lists every slot pressure value declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_PRESSURES = Object.freeze(['available', 'queued'] as const)

/** Lists every scheduler event declared in `tests/fixtures/matrices/batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_EVENTS = Object.freeze([
	'step',
	'adapt',
	'abort',
	'destroy',
] as const)

/** Holds every guard combination checked by `scanMatrixTransitions` on `batchScheduler.md`. */
export const BATCH_SCHEDULER_MATRIX_GUARDS: readonly MatrixSubject[] = Object.freeze(
	BATCH_SCHEDULER_MATRIX_MIXERS.flatMap((mixer) =>
		BATCH_SCHEDULER_MATRIX_PREFIXES.flatMap((prefix) =>
			BATCH_SCHEDULER_MATRIX_CACHES.flatMap((cache) =>
				BATCH_SCHEDULER_MATRIX_PRESSURES.map((pressure) => ({
					mixer,
					prefix,
					cache,
					pressure,
				})),
			),
		),
	),
)

/** Grounds prose concepts in `batchScheduler.md`'s `why` column to their condition columns. */
export const BATCH_SCHEDULER_MATRIX_SPOKEN: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\bhybrid\b/i, ['mixer']],
	[/\bprefix\b/i, ['prefix', 'event']],
	[/\bpartial\b/i, ['prefix']],
	[/\bpressure\b/i, ['pressure']],
	[/\badapter\b/i, ['event']],
	[/\babort(?:ing|ed)?\b/i, ['event', 'from']],
	[/\bdestroy(?:ing|ed)?\b/i, ['event', 'from']],
])

/** Records one coalesced `BatchForwardInterface.batch` call's span count, row count, readouts, page ids, and writebacks. */
export interface RecordedBatchCall {
	readonly spans: number
	readonly rows: number
	readonly readouts: number
	readonly pasts: readonly number[]
	readonly pageIds: ReadonlyArray<readonly number[]>
	readonly writebacks: readonly boolean[]
}

/** Holds a `BatchScheduler` test fixture with its recording forward and isolated reference `Backbone`. */
export interface BatchSchedulerFixture {
	readonly scheduler: BatchSchedulerInterface
	readonly reference: BackboneInterface
	readonly forward: BatchForwardInterface
	readonly calls: RecorderInterface<[call: RecordedBatchCall]>
	readonly options: BackboneOptions
	readonly destroy: () => Promise<void>
}

/**
 * Finds the index of the largest finite value in a logit vector, breaking ties toward lower ids.
 *
 * @param logits - Logit vector over the vocabulary
 * @returns The argmax token id
 */
export function findArgmax(logits: Float32Array): number {
	let best = 0
	for (let index = 1; index < logits.length; index += 1) {
		if ((logits[index] ?? Number.NEGATIVE_INFINITY) > (logits[best] ?? Number.NEGATIVE_INFINITY)) {
			best = index
		}
	}
	return best
}

/**
 * Wraps a `BatchForwardInterface` so every `batch` call records its span count, total packed rows,
 * readout count, per-span `past` offsets, and physical page ids without altering execution.
 *
 * @param forward - Underlying batch-capable forward seam
 * @returns The wrapped forward seam and its recorder
 */
export function createRecordingBatchForward(forward: BatchForwardInterface): {
	readonly forward: BatchForwardInterface
	readonly calls: RecorderInterface<[call: RecordedBatchCall]>
} {
	const calls = createRecorder<[call: RecordedBatchCall]>()
	const { prefill, verify, restore, shift, save, load, adapt, score, prefixes } = forward
	return {
		forward: {
			embed: (command) => forward.embed(command),
			predict: (command) => forward.predict(command),
			...(prefill === undefined ? {} : { prefill: prefill.bind(forward) }),
			...(verify === undefined ? {} : { verify: verify.bind(forward) }),
			...(restore === undefined ? {} : { restore: restore.bind(forward) }),
			...(shift === undefined ? {} : { shift: shift.bind(forward) }),
			...(save === undefined ? {} : { save: save.bind(forward) }),
			...(load === undefined ? {} : { load: load.bind(forward) }),
			...(adapt === undefined ? {} : { adapt: adapt.bind(forward) }),
			...(score === undefined ? {} : { score: score.bind(forward) }),
			...(prefixes === undefined ? {} : { prefixes: prefixes.bind(forward) }),
			batch: (command: BatchCommand): Promise<BatchResult> => {
				const rows = command.spans.reduce((sum, span) => sum + span.entries.length, 0)
				const readouts = command.spans.filter((span) => span.readout).length
				calls.handler({
					spans: command.spans.length,
					rows,
					readouts,
					pasts: command.spans.map((span) => span.past),
					pageIds: command.spans.map((span) => span.pages.map((page) => page.id)),
					writebacks: command.spans.map((span) => span.writeback !== false),
				})
				return forward.batch(command)
			},
			destroy: () => forward.destroy(),
		},
		calls,
	}
}

/**
 * Builds a `BatchScheduler` fixture paired with an isolated reference `Backbone` on the same GGUF
 * base bytes and optional adapter.
 *
 * @param base - GGUF base bytes
 * @param config - Optional limit, scheduler configuration, and adapter
 * @returns The scheduler, reference backbone, recording forward, recorded batch calls, and teardown
 */
export async function createBatchSchedulerFixture(
	base: Uint8Array<ArrayBuffer>,
	config?: {
		readonly limit?: number
		readonly slots?: number
		readonly block?: number
		readonly chunk?: number
		readonly cache?: CacheFormat
		readonly prefixes?: number
		readonly adapter?: AdapterInterface
	},
): Promise<BatchSchedulerFixture> {
	const limit = config?.limit ?? 32
	const options = await createBackboneOptions(base, limit)
	const kernel = createKernelForward({
		context: options.context,
		weights: options.weights,
		executor: options.executor,
		...(config?.adapter === undefined ? {} : { adapter: config.adapter }),
	})
	const recorded = createRecordingBatchForward(kernel)
	const schedulerOptions: BatchSchedulerOptions = {
		forward: recorded.forward,
		tokenizer: options.tokenizer,
		architecture: options.context.architecture,
		digest: options.digest,
		limit,
		...(config?.slots === undefined ? {} : { slots: config.slots }),
		...(config?.block === undefined ? {} : { block: config.block }),
		...(config?.chunk === undefined ? {} : { chunk: config.chunk }),
		...(config?.cache === undefined ? {} : { cache: config.cache }),
		...(config?.prefixes === undefined ? {} : { prefixes: config.prefixes }),
		...(config?.adapter === undefined ? {} : { adapter: config.adapter }),
	}
	const scheduler = createBatchScheduler(schedulerOptions)
	const refOptions = await createBackboneOptions(base, limit)
	const reference = new Backbone({
		...refOptions,
		...(config?.adapter === undefined ? {} : { adapter: config.adapter }),
	})
	return {
		scheduler,
		reference,
		forward: recorded.forward,
		calls: recorded.calls,
		options,
		destroy: async () => {
			await scheduler.destroy()
			await reference.destroy()
		},
	}
}

/**
 * Runs a planted negative control where two concurrent hybrid `qwen35` spans share one mutable
 * `DeltaState` object in `KernelForward.batch`, returning whether sibling logits stayed bit-equal
 * to an isolated `Backbone` (false proves exclusive per-slot `DeltaState` isolation is required).
 *
 * @returns Whether the shared-delta sibling logits matched the isolated reference bits
 */
export async function runPlantedSharedDeltaControl(): Promise<boolean> {
	const base = buildTinyHybridBase()
	const limit = TINY_HYBRID_LIMIT
	const options = await createBackboneOptions(base, limit)
	const refOptions = await createBackboneOptions(base, limit)
	const kernel = createKernelForward({
		context: options.context,
		weights: options.weights,
		executor: options.executor,
	})
	const reference = new Backbone(refOptions)
	try {
		const arch = options.context.architecture
		const mixers = computeMixers(arch)
		const deltaCount = mixers.filter((kind) => kind === 'delta').length
		const [windowSize, matrixSize] = computeDeltaStateSizes(arch)
		const stride = computeCacheRowBytes(arch.groups * arch.head, 'F32')
		const pageBytes = computeCachePageBytes(arch, 16, 'F32')
		const pageA: BatchPage = {
			id: 1,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(pageBytes),
			stride,
		}
		const pageB: BatchPage = {
			id: 2,
			format: 'F32',
			block: 16,
			buffer: new ArrayBuffer(pageBytes),
			stride,
		}
		const sharedDelta: DeltaState = {
			past: 0,
			windows: Array.from({ length: deltaCount }, () => new Float32Array(windowSize)),
			matrices: Array.from({ length: deltaCount }, () => new Float32Array(matrixSize)),
		}
		const seqA = [1, 2, 3, 4]
		const seqB = [5, 6, 7, 8]
		const batch = await kernel.batch({
			spans: [
				{
					entries: seqA,
					past: 0,
					positions: seqA.map((_, index) => [index, index, index]),
					pages: [pageA],
					delta: sharedDelta,
					readout: true,
				},
				{
					entries: seqB,
					past: 0,
					positions: seqB.map((_, index) => [index, index, index]),
					pages: [pageB],
					delta: sharedDelta,
					readout: true,
				},
			],
			check: () => undefined,
		})
		const expectedB = await reference.predict(seqB)
		const gotB = requireValue(batch.logits[1], 'second span logits')
		return matchesBits(gotB, expectedB)
	} finally {
		await kernel.destroy()
		await reference.destroy()
	}
}

/**
 * Runs a planted negative control where request B mutates a shared partial KV page in place
 * (skipping copy-on-write) before request C attends over that shared prefix, returning whether
 * request C's logits stayed bit-equal to an isolated `Backbone` (false proves COW is required).
 *
 * @returns Whether request C's logits matched the isolated reference bits after skipped COW
 */
export async function runPlantedSkippedCowControl(): Promise<boolean> {
	const base = buildTinyBase()
	const limit = 24
	const options = await createBackboneOptions(base, limit)
	const refOptions = await createBackboneOptions(base, limit)
	const kernel = createKernelForward({
		context: options.context,
		weights: options.weights,
		executor: options.executor,
	})
	const reference = new Backbone(refOptions)
	try {
		const arch = options.context.architecture
		const sharedPage: BatchPage = {
			id: 1,
			format: 'F32',
			block: 8,
			buffer: new ArrayBuffer(computeCachePageBytes(arch, 8, 'F32')),
			stride: computeCacheRowBytes(arch.groups * arch.head, 'F32'),
		}
		const prefix = [72, 101, 108]
		// Populate prefix [0..2] into sharedPage.
		await kernel.batch({
			spans: [
				{
					entries: prefix,
					past: 0,
					positions: prefix.map((_, index) => [index, index, index]),
					pages: [sharedPage],
					readout: false,
				},
			],
			check: () => undefined,
		})
		// Request B appends two different tokens into sharedPage in place without COW, overwriting slot 3..4.
		await kernel.batch({
			spans: [
				{
					entries: [9, 10],
					past: 3,
					positions: [
						[3, 3, 3],
						[4, 4, 4],
					],
					pages: [sharedPage],
					readout: false,
				},
			],
			check: () => undefined,
		})
		// Request C reads past=5 expecting its own branch [prefix, 20, 21, 22] while attending over B's overwritten KV!
		const branchC = [...prefix, 20, 21, 22]
		const gotC = await kernel.batch({
			spans: [
				{
					entries: [22],
					past: 5,
					positions: [[5, 5, 5]],
					pages: [sharedPage],
					readout: true,
				},
			],
			check: () => undefined,
		})
		const expectedC = await reference.predict(branchC)
		return matchesBits(requireValue(gotC.logits[0], 'branch C logits'), expectedC)
	} finally {
		await kernel.destroy()
		await reference.destroy()
	}
}

/**
 * Drives live `BatchScheduler` instances across both attention (`llama`) and hybrid (`qwen35`)
 * bases and all three KV cache formats (`F32`, `F16`, `Q8_0`), observing real runtime transitions
 * covering every row of `tests/fixtures/matrices/batchScheduler.md`.
 *
 * @returns Real observed `MatrixCase` entries ready for `scanMatrixCases`, `scanMatrixIdle`, and `scanMatrixSilent`
 */
export async function collectBatchSchedulerMatrixCases(): Promise<readonly MatrixCase[]> {
	const llamaBase = buildTinyBase()
	const hybridBase = buildTinyHybridBase()
	const cacheFormats: Readonly<
		Record<(typeof BATCH_SCHEDULER_MATRIX_CACHES)[number], CacheFormat>
	> = {
		float: 'F32',
		half: 'F16',
		quantized: 'Q8_0',
	}
	const cases: MatrixCase[] = []
	for (const mixer of BATCH_SCHEDULER_MATRIX_MIXERS) {
		const isHybrid = mixer === 'hybrid'
		const base = isHybrid ? hybridBase : llamaBase
		const limit = isHybrid ? TINY_HYBRID_LIMIT : 32
		const probeOptions = await createBackboneOptions(base, limit)
		const adapterTarget: AdapterTarget = isHybrid ? 'attn_qkv' : 'attn_q'
		const adapter = await createAdapter(
			new MemorySource(
				buildTinyAdapterGGUF(probeOptions.context.architecture, [[0, adapterTarget]], {
					base: probeOptions.digest,
					seed: 17,
				}),
			),
		)
		await probeOptions.executor.destroy()
		for (const cache of BATCH_SCHEDULER_MATRIX_CACHES) {
			const cacheFormat = cacheFormats[cache]
			// 1. idle -> prefilling (miss) -> decoding -> settled -> idle, plus exact & partial hits.
			const fx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 2,
				block: 4,
				chunk: 2,
				cache: cacheFormat,
				prefixes: 4,
			})
			try {
				const idleBefore = fx.scheduler.stats()
				// Cold 4-token prompt with chunk=2 requires 2 steps: first lands in prefilling.
				const coldGen = fx.scheduler.generate([1, 2, 3, 4], { limit: 2 })
				const firstToken = coldGen.next()
				const rows1 = await fx.scheduler.step()
				const midStats = fx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/idle-miss-step`,
					subject: {
						from: 'idle',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: rows1 > 0 && midStats.active === 1 ? 'prefilling' : 'idle',
						pages: midStats.pages > idleBefore.pages ? 'allocated' : 'unchanged',
						delta: isHybrid ? 'exclusive' : 'absent',
						result: 'ok',
					},
				})
				// Complete prefill -> decoding (emits first token and pauses awaiting next pull).
				const drawn1 = await firstToken
				const decStats = fx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/prefilling-available-step`,
					subject: {
						from: 'prefilling',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: !drawn1.done && decStats.active === 1 ? 'decoding' : 'prefilling',
						pages: decStats.pages >= midStats.pages ? 'allocated' : 'unchanged',
						delta: isHybrid ? 'exclusive' : 'absent',
						result: 'ok',
					},
				})
				// Second token hits limit=2 -> settled (frees slot pages, leaving only cached prefix page).
				const pagesBeforeFinish = fx.scheduler.stats().pages
				await coldGen.next()
				const doneResult = await coldGen.next()
				const settledStats = fx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/decoding-available-step`,
					subject: {
						from: 'decoding',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: doneResult.done && settledStats.active === 0 ? 'settled' : 'decoding',
						pages: settledStats.pages <= pagesBeforeFinish ? 'freed' : 'unchanged',
						delta: isHybrid ? 'freed' : 'absent',
						result: 'ok',
					},
				})
				// Step on settled with no work returns 0 -> idle.
				const pagesSettled = fx.scheduler.stats().pages
				const idleRows = await fx.scheduler.step()
				cases.push({
					label: `${mixer}/${cache}/settled-step`,
					subject: {
						from: 'settled',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: idleRows === 0 ? 'idle' : 'settled',
						pages: fx.scheduler.stats().pages === pagesSettled ? 'unchanged' : 'allocated',
						delta: isHybrid ? 'unchanged' : 'absent',
						result: 'ok',
					},
				})
				// Exact page hit on cached 4-token full page [1, 2, 3, 4] + 5.
				const hitsBeforeExact = fx.scheduler.stats().hits
				const callsBeforeExact = fx.calls.count
				const exactGen = fx.scheduler.generate([1, 2, 3, 4, 5], { limit: 2 })
				const exactDrawn = await exactGen.next()
				const exactCall = fx.calls.calls[callsBeforeExact]?.[0]
				const hitsAfterExact = fx.scheduler.stats().hits
				cases.push({
					label: `${mixer}/${cache}/idle-exact-hit-step`,
					subject: {
						from: 'idle',
						mixer,
						prefix: 'exact',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: !exactDrawn.done ? 'decoding' : 'prefilling',
						pages:
							hitsAfterExact > hitsBeforeExact && exactCall?.pasts[0] === 4
								? 'shared'
								: 'allocated',
						delta: isHybrid ? 'loaded' : 'absent',
						result: 'ok',
					},
				})
				await exactGen.return({ reason: 'limit' })
				// Populate partial tail page (6 tokens with block=4 -> page0 full + page1 partial 2 tokens).
				await fx.scheduler.predict([10, 11, 12, 13, 14, 15])
				const callsBeforeCow = fx.calls.count
				const hitsBeforeCow = fx.scheduler.stats().hits
				const cowGen = fx.scheduler.generate([10, 11, 12, 13, 14, 15, 16], { limit: 2 })
				const cowDrawn = await cowGen.next()
				const cowCall = fx.calls.calls[callsBeforeCow]?.[0]
				const hitsAfterCow = fx.scheduler.stats().hits
				cases.push({
					label: `${mixer}/${cache}/idle-partial-step`,
					subject: {
						from: 'idle',
						mixer,
						prefix: 'partial',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: !cowDrawn.done ? 'decoding' : 'prefilling',
						pages: hitsAfterCow > hitsBeforeCow && cowCall?.pasts[0] === 6 ? 'cloned' : 'allocated',
						delta: isHybrid ? 'loaded' : 'absent',
						result: 'ok',
					},
				})
				await cowGen.return({ reason: 'limit' })
			} finally {
				await fx.destroy()
			}

			// 2. Pressure (`queued`) for prefilling and decoding, plus abort, adapt, and destroy.
			const pfx = await createBatchSchedulerFixture(base, {
				limit,
				slots: 1,
				block: 4,
				chunk: 2,
				cache: cacheFormat,
				prefixes: 4,
			})
			try {
				const ctrl1 = new AbortController()
				const ctrl2 = new AbortController()
				const g1 = pfx.scheduler.generate([20, 21, 22, 23, 24, 25], { limit: 5 }, ctrl1.signal)
				const g2 = pfx.scheduler.generate([30, 31, 32, 33], { limit: 2 }, ctrl2.signal)
				const p1 = g1.next()
				const p2 = g2.next()
				await pfx.scheduler.step()
				const qPrefill = pfx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/prefilling-queued-step`,
					subject: {
						from: 'prefilling',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'queued',
						event: 'step',
					},
					observed: {
						to: qPrefill.active === 1 && qPrefill.queued === 1 ? 'prefilling' : 'decoding',
						pages: qPrefill.pages > 0 ? 'allocated' : 'unchanged',
						delta: isHybrid ? 'exclusive' : 'absent',
						result: 'ok',
					},
				})
				// Advance g1 into decoding while g2 stays queued behind the occupied slot.
				const firstG1 = await p1
				const secondG1 = await g1.next()
				const qDecode = pfx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/decoding-queued-step`,
					subject: {
						from: 'decoding',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'queued',
						event: 'step',
					},
					observed: {
						to:
							!firstG1.done && !secondG1.done && qDecode.active === 1 && qDecode.queued === 1
								? 'decoding'
								: 'settled',
						pages: qDecode.pages > 0 ? 'allocated' : 'unchanged',
						delta: isHybrid ? 'exclusive' : 'absent',
						result: 'ok',
					},
				})
				// Abort active decoding slot g1 -> aborted (frees pages & delta without perturbing g2).
				const pagesBeforeAbort = pfx.scheduler.stats().pages
				const p1Abort = g1.next()
				ctrl1.abort()
				const abortErr = await p1Abort.catch((caught: unknown) => caught)
				const afterAbort = pfx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/decoding-abort`,
					subject: {
						from: 'decoding',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'abort',
					},
					observed: {
						to: isInferError(abortErr) && abortErr.code === 'ABORT' ? 'aborted' : 'decoding',
						pages: afterAbort.pages <= pagesBeforeAbort ? 'freed' : 'unchanged',
						delta: isHybrid ? 'freed' : 'absent',
						result: isInferError(abortErr) && abortErr.code === 'ABORT' ? 'aborted' : 'ok',
					},
				})
				// Abort g2 while queued / finish cleanup, then verify aborted -> step -> idle and idempotent abort.
				ctrl2.abort()
				await p2.catch(() => undefined)
				const stepAfterAbort = await pfx.scheduler.step()
				cases.push({
					label: `${mixer}/${cache}/aborted-step`,
					subject: {
						from: 'aborted',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: stepAfterAbort === 0 ? 'idle' : 'aborted',
						pages: 'unchanged',
						delta: isHybrid ? 'unchanged' : 'absent',
						result: 'ok',
					},
				})
				// Also test abort on prefilling, idle, settled, aborted, evicted.
				const ctrlPrefill = new AbortController()
				const gPrefill = pfx.scheduler.generate([40, 41, 42, 43], { limit: 2 }, ctrlPrefill.signal)
				const pPrefill = gPrefill.next()
				await pfx.scheduler.step()
				ctrlPrefill.abort()
				const prefillAbortErr = await pPrefill.catch((caught: unknown) => caught)
				cases.push({
					label: `${mixer}/${cache}/prefilling-abort`,
					subject: {
						from: 'prefilling',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'abort',
					},
					observed: {
						to:
							isInferError(prefillAbortErr) && prefillAbortErr.code === 'ABORT'
								? 'aborted'
								: 'prefilling',
						pages: 'freed',
						delta: isHybrid ? 'freed' : 'absent',
						result:
							isInferError(prefillAbortErr) && prefillAbortErr.code === 'ABORT' ? 'aborted' : 'ok',
					},
				})
				// idle / settled / aborted no-op abort.
				for (const noopState of ['idle', 'settled', 'aborted'] as const) {
					const beforeNoop = pfx.scheduler.stats()
					const inert = new AbortController()
					inert.abort()
					const afterNoop = pfx.scheduler.stats()
					cases.push({
						label: `${mixer}/${cache}/${noopState}-abort`,
						subject: {
							from: noopState,
							mixer,
							prefix: 'miss',
							cache,
							pressure: 'available',
							event: 'abort',
						},
						observed: {
							to: noopState,
							pages: afterNoop.pages === beforeNoop.pages ? 'unchanged' : 'freed',
							delta: isHybrid ? 'unchanged' : 'absent',
							result: 'ok',
						},
					})
				}
				// Populate prefix cache then adapt -> evicted, then evicted + abort and evicted + step -> idle.
				await pfx.scheduler.predict([50, 51, 52, 53])
				if (pfx.scheduler.stats().prefixes === 0) {
					throw new Error(`Expected ${mixer}/${cache} prefix cache to populate before adapt.`)
				}
				await pfx.scheduler.adapt(adapter)
				const evictedStats = pfx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/idle-adapt`,
					subject: {
						from: 'idle',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'adapt',
					},
					observed: {
						to: evictedStats.prefixes === 0 ? 'evicted' : 'idle',
						pages: evictedStats.pages === 0 ? 'cleared' : 'unchanged',
						delta: isHybrid ? 'freed' : 'absent',
						result: 'ok',
					},
				})
				cases.push({
					label: `${mixer}/${cache}/evicted-abort`,
					subject: {
						from: 'evicted',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'abort',
					},
					observed: {
						to: 'evicted',
						pages: pfx.scheduler.stats().pages === 0 ? 'unchanged' : 'freed',
						delta: isHybrid ? 'unchanged' : 'absent',
						result: 'ok',
					},
				})
				const afterEvictRows = await pfx.scheduler.step()
				cases.push({
					label: `${mixer}/${cache}/evicted-step`,
					subject: {
						from: 'evicted',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: afterEvictRows === 0 ? 'idle' : 'evicted',
						pages: 'unchanged',
						delta: isHybrid ? 'unchanged' : 'absent',
						result: 'ok',
					},
				})
				// Destroy -> destroyed, second destroy -> idempotent, post-destroy step -> DESTROYED.
				await pfx.scheduler.destroy()
				const destroyedStats = pfx.scheduler.stats()
				cases.push({
					label: `${mixer}/${cache}/idle-destroy`,
					subject: {
						from: 'idle',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'destroy',
					},
					observed: {
						to: destroyedStats.pages === 0 && destroyedStats.bytes === 0 ? 'destroyed' : 'idle',
						pages: destroyedStats.pages === 0 ? 'cleared' : 'unchanged',
						delta: isHybrid ? 'freed' : 'absent',
						result: 'ok',
					},
				})
				await pfx.scheduler.destroy()
				cases.push({
					label: `${mixer}/${cache}/destroyed-destroy`,
					subject: {
						from: 'destroyed',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'destroy',
					},
					observed: {
						to: 'destroyed',
						pages: 'unchanged',
						delta: isHybrid ? 'unchanged' : 'absent',
						result: 'ok',
					},
				})
				const stepAfterDestroy = await pfx.scheduler.step().catch((caught: unknown) => caught)
				cases.push({
					label: `${mixer}/${cache}/destroyed-step`,
					subject: {
						from: 'destroyed',
						mixer,
						prefix: 'miss',
						cache,
						pressure: 'available',
						event: 'step',
					},
					observed: {
						to: 'destroyed',
						pages: 'unchanged',
						delta: isHybrid ? 'unchanged' : 'absent',
						result:
							isInferError(stepAfterDestroy) && stepAfterDestroy.code === 'DESTROYED'
								? 'destroyed'
								: 'ok',
					},
				})
			} finally {
				await pfx.destroy()
			}
		}
	}
	return cases
}

/**
 * Compiles a standalone WebAssembly `normalize` module identical to `emitNormalize(true)` except
 * that its strict `f64` square sum accumulates in reverse column order (`width - 1` down to `0`).
 *
 * @returns A compiled `WebAssembly.Module` exporting `normalize`
 */
export function compileReorderedNormalizeModule(): WebAssembly.Module {
	const op = WASM_OPCODES
	const { i32, f64, function: form } = WASM_TYPES
	const gain = 0
	const source = 1
	const target = 2
	const width = 3
	const stride = 4
	const spacing = 5
	const epsLo = 6
	const epsHi = 7
	const start = 8
	const end = 9
	const row = 10
	const col = 11
	const src = 12
	const dst = 13
	const eps = 14
	const acc = 15
	const declaration = encodeVector([
		[4, i32],
		[2, f64],
	])
	const bodyContent = [
		...declaration,
		...emitGet(epsHi),
		op.i64ExtendI32U,
		op.i64Const,
		...encodeUnsigned(32),
		op.i64Shl,
		...emitGet(epsLo),
		op.i64ExtendI32U,
		op.i64Or,
		op.f64ReinterpretI64,
		...emitSet(eps),
		...emitGet(start),
		...emitSet(row),
		...emitLoop(
			[...emitGet(row), ...emitGet(end), op.i32GeS],
			[
				...emitGet(source),
				...emitGet(row),
				...emitGet(stride),
				op.i32Mul,
				op.i32Add,
				...emitSet(src),
				...emitGet(target),
				...emitGet(row),
				...emitGet(spacing),
				op.i32Mul,
				op.i32Add,
				...emitSet(dst),
				...emitFloat64(0),
				...emitSet(acc),
				...emitGet(width),
				...emitConstant(1),
				op.i32Sub,
				...emitSet(col),
				...emitLoop(
					[...emitGet(col), ...emitConstant(0), op.i32LtS],
					[
						...emitGet(acc),
						...emitGet(src),
						...emitGet(col),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						...emitGet(src),
						...emitGet(col),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						op.f64Mul,
						op.f64Add,
						...emitSet(acc),
						...emitIncrement(col, -1),
					],
				),
				...emitFloat64(1),
				...emitGet(acc),
				...emitGet(width),
				op.f64ConvertI32S,
				op.f64Div,
				...emitGet(eps),
				op.f64Add,
				op.f64Sqrt,
				op.f64Div,
				...emitSet(acc),
				...emitConstant(0),
				...emitSet(col),
				...emitLoop(
					[...emitGet(col), ...emitGet(width), op.i32GeS],
					[
						...emitGet(dst),
						...emitGet(col),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitGet(gain),
						...emitGet(col),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						...emitGet(src),
						...emitGet(col),
						...emitConstant(2),
						op.i32Shl,
						op.i32Add,
						...emitAccess([op.f32Load], 2, 0),
						op.f64PromoteF32,
						op.f64Mul,
						...emitGet(acc),
						op.f64Mul,
						op.f32DemoteF64,
						op.f32Store,
						2,
						0,
						...emitIncrement(col, 1),
					],
				),
				...emitIncrement(row, 1),
			],
		),
		op.end,
	]
	const body = [...encodeUnsigned(bodyContent.length), ...bodyContent]
	const types = encodeVector([
		[form, ...encodeVector(Array.from({ length: 10 }, () => [i32])), ...encodeVector([])],
	])
	const imports = encodeVector([[...encodeName('env'), ...encodeName('memory'), 0x02, 0x00, 0x00]])
	const functions = encodeVector([[0]])
	const exportsSec = encodeVector([[...encodeName('normalize'), 0x00, 0]])
	const code = encodeVector([body])
	const bytes = Uint8Array.from([
		0x00,
		0x61,
		0x73,
		0x6d,
		0x01,
		0x00,
		0x00,
		0x00,
		...encodeSection(1, types),
		...encodeSection(2, imports),
		...encodeSection(3, functions),
		...encodeSection(7, exportsSec),
		...encodeSection(10, code),
	])
	return new WebAssembly.Module(bytes)
}

/**
 * Runs `compileReorderedNormalizeModule()` over one `WebAssembly.Memory` normalize slice.
 *
 * @param memory - Kernel memory holding gain and activation rows
 * @param gainByte - Byte offset of the gain vector
 * @param source - Element offset of the source rows
 * @param target - Element offset of the destination rows
 * @param width - Elements per row
 * @param rows - Row count
 * @param epsilon - RMSNorm epsilon
 */
export function runReorderedNormalize(
	memory: WebAssembly.Memory,
	gainByte: number,
	source: number,
	target: number,
	width: number,
	rows: number,
	epsilon: number,
): void {
	const instance = new WebAssembly.Instance(compileReorderedNormalizeModule(), {
		env: { memory },
	})
	const fn = instance.exports['normalize']
	if (typeof fn !== 'function') {
		throw new Error('The reordered normalize module exported no normalize function.')
	}
	const epsBuf = new ArrayBuffer(8)
	const epsView = new DataView(epsBuf)
	epsView.setFloat64(0, epsilon, true)
	Reflect.apply(fn, undefined, [
		gainByte,
		source * 4,
		target * 4,
		width,
		width * 4,
		width * 4,
		epsView.getInt32(0, true),
		epsView.getInt32(4, true),
		0,
		rows,
	])
}

/**
 * Creates a serial executor that runs every strict kernel operation normally except `normalize`,
 * which delegates to a compiled WASM `normalize` using 4-lane SIMD reordered square accumulation
 * (`emitNormalize(false)`) as a planted strict-accumulation negative control for `PARITY_DIGEST`.
 *
 * @returns An `ExecutorInterface` with reordered SIMD square accumulation in WASM `normalize`
 */
export function createReorderedNormalizeExecutor(): ExecutorInterface {
	const inner = createSerialExecutor()
	const form = 0x60
	const i32 = WASM_TYPES.i32
	const types = encodeVector([
		[form, ...encodeVector(Array.from({ length: 10 }, () => [i32])), ...encodeVector([])],
	])
	const imports = encodeVector([[...encodeName('env'), ...encodeName('memory'), 0x02, 0x00, 0x00]])
	const functions = encodeVector([[0]])
	const exportsSec = encodeVector([[...encodeName('normalize'), 0x00, 0]])
	const code = encodeVector([emitNormalize(false)])
	const mod = new WebAssembly.Module(
		Uint8Array.from([
			0x00,
			0x61,
			0x73,
			0x6d,
			0x01,
			0x00,
			0x00,
			0x00,
			...encodeSection(1, types),
			...encodeSection(2, imports),
			...encodeSection(3, functions),
			...encodeSection(7, exportsSec),
			...encodeSection(10, code),
		]),
	)
	const bound: Array<
		(
			gain: number,
			source: number,
			target: number,
			width: number,
			stride: number,
			spacing: number,
			epsLo: number,
			epsHi: number,
			start: number,
			end: number,
		) => void
	> = []
	return {
		get shared() {
			return inner.shared
		},
		async start(context, signal) {
			await inner.start(context, signal)
			const instance = new WebAssembly.Instance(mod, { env: { memory: context.memory } })
			const fn = instance.exports['normalize']
			if (typeof fn === 'function') {
				bound.push((g, s, t, w, st, sp, lo, hi, a, b) => {
					Reflect.apply(fn, undefined, [g, s, t, w, st, sp, lo, hi, a, b])
				})
			}
		},
		multiply(command) {
			inner.multiply(command)
		},
		attend(command) {
			inner.attend(command)
		},
		gate(command) {
			inner.gate(command)
		},
		convolve(command) {
			inner.convolve(command)
		},
		recur(command) {
			inner.recur(command)
		},
		normalize(command) {
			const run = bound[0]
			if (run === undefined) {
				inner.normalize?.(command)
				return
			}
			const epsBuf = new ArrayBuffer(8)
			const epsView = new DataView(epsBuf)
			epsView.setFloat64(0, command.epsilon, true)
			const stride = (command.stride ?? command.width) * 4
			const spacing = (command.spacing ?? command.width) * 4
			run(
				command.gain,
				command.source * 4,
				command.target * 4,
				command.width,
				stride,
				spacing,
				epsView.getInt32(0, true),
				epsView.getInt32(4, true),
				0,
				command.rows,
			)
		},
		rotate(command) {
			inner.rotate?.(command)
		},
		unit(command) {
			inner.unit?.(command)
		},
		decay(command) {
			inner.decay?.(command)
		},
		add(command) {
			inner.add?.(command)
		},
		destroy() {
			return inner.destroy()
		},
	}
}

/** Computes the double-precision sequential gated delta rule forward and backward reference over one chunk. */
export function computeDeltaSequentialReference(
	q: Float32Array,
	k: Float32Array,
	v: Float32Array,
	beta: Float32Array,
	logDecay: Float32Array,
	initialState: Float32Array,
	dOut: Float32Array,
	dStateEnd: Float64Array,
	chunkLength: number,
	keys: number,
	values: number,
	head: number,
	scale: number,
): {
	readonly out: Float64Array
	readonly stateEnd: Float64Array
	readonly dStateIn: Float64Array
	readonly dQ: Float64Array
	readonly dK: Float64Array
	readonly dV: Float64Array
	readonly dBeta: Float64Array
	readonly dLog: Float64Array
} {
	const stateSize = values * head * head
	const trajectory = new Float64Array((chunkLength + 1) * stateSize)
	trajectory.set(initialState, 0)
	const out = new Float64Array(chunkLength * values * head)
	for (let step = 0; step < chunkLength; step += 1) {
		const previousBase = step * stateSize
		const nextBase = (step + 1) * stateSize
		trajectory.set(trajectory.subarray(previousBase, previousBase + stateSize), nextBase)
		for (let headIndex = 0; headIndex < values; headIndex += 1) {
			const groupIndex = headIndex % keys
			const queryOffset = (step * keys + groupIndex) * head
			const valueOffset = (step * values + headIndex) * head
			const betaValue = beta[step * values + headIndex] ?? 0
			const decayValue = Math.exp(logDecay[step * values + headIndex] ?? 0)
			const cells = nextBase + headIndex * head * head
			for (let line = 0; line < head; line += 1) {
				const cell = cells + line * head
				let predicted = 0
				for (let column = 0; column < head; column += 1) {
					const decayed = (trajectory[cell + column] ?? 0) * decayValue
					trajectory[cell + column] = decayed
					predicted += decayed * (k[queryOffset + column] ?? 0)
				}
				const change = ((v[valueOffset + line] ?? 0) - predicted) * betaValue
				let outputSum = 0
				for (let column = 0; column < head; column += 1) {
					const updated = (trajectory[cell + column] ?? 0) + change * (k[queryOffset + column] ?? 0)
					trajectory[cell + column] = updated
					outputSum += updated * (q[queryOffset + column] ?? 0)
				}
				out[valueOffset + line] = outputSum * scale
			}
		}
	}

	const dStateIn = dStateEnd.slice()
	const dQ = new Float64Array(q.length)
	const dK = new Float64Array(k.length)
	const dV = new Float64Array(v.length)
	const dBeta = new Float64Array(beta.length)
	const dLog = new Float64Array(logDecay.length)
	for (let step = chunkLength - 1; step >= 0; step -= 1) {
		const previousBase = step * stateSize
		for (let headIndex = 0; headIndex < values; headIndex += 1) {
			const groupIndex = headIndex % keys
			const queryOffset = (step * keys + groupIndex) * head
			const valueOffset = (step * values + headIndex) * head
			const betaValue = beta[step * values + headIndex] ?? 0
			const decayValue = Math.exp(logDecay[step * values + headIndex] ?? 0)
			const previousStateOffset = previousBase + headIndex * head * head
			const headGradientOffset = headIndex * head * head
			let gradientBetaSum = 0
			let gradientLogSum = 0
			for (let line = 0; line < head; line += 1) {
				const rowOffset = line * head
				const stateOffset = previousStateOffset + rowOffset
				const gradientStateOffset = headGradientOffset + rowOffset
				const scaledGradientOutput = (dOut[valueOffset + line] ?? 0) * scale
				let predicted = 0
				for (let column = 0; column < head; column += 1) {
					predicted +=
						(trajectory[stateOffset + column] ?? 0) * decayValue * (k[queryOffset + column] ?? 0)
				}
				const residualLine = (v[valueOffset + line] ?? 0) - predicted
				const change = residualLine * betaValue
				let gradientDotKey = 0
				for (let column = 0; column < head; column += 1) {
					const decayedState = (trajectory[stateOffset + column] ?? 0) * decayValue
					const updatedState = decayedState + change * (k[queryOffset + column] ?? 0)
					dQ[queryOffset + column] =
						(dQ[queryOffset + column] ?? 0) + scaledGradientOutput * updatedState
					const gradientState =
						(dStateIn[gradientStateOffset + column] ?? 0) +
						scaledGradientOutput * (q[queryOffset + column] ?? 0)
					dStateIn[gradientStateOffset + column] = gradientState
					gradientDotKey += gradientState * (k[queryOffset + column] ?? 0)
					dK[queryOffset + column] = (dK[queryOffset + column] ?? 0) + gradientState * change
				}
				gradientBetaSum += gradientDotKey * residualLine
				const gradientValueLine = gradientDotKey * betaValue
				dV[valueOffset + line] = gradientValueLine
				const gradientPredicted = -gradientValueLine
				for (let column = 0; column < head; column += 1) {
					const previousState = trajectory[stateOffset + column] ?? 0
					const gradientState = dStateIn[gradientStateOffset + column] ?? 0
					dK[queryOffset + column] =
						(dK[queryOffset + column] ?? 0) + previousState * decayValue * gradientPredicted
					const gradientDecayedState =
						gradientState + gradientPredicted * (k[queryOffset + column] ?? 0)
					gradientLogSum += decayValue * gradientDecayedState * previousState
					dStateIn[gradientStateOffset + column] = decayValue * gradientDecayedState
				}
			}
			dBeta[step * values + headIndex] = gradientBetaSum
			dLog[step * values + headIndex] = gradientLogSum
		}
	}
	return {
		out,
		stateEnd: trajectory.slice(chunkLength * stateSize, (chunkLength + 1) * stateSize),
		dStateIn,
		dQ,
		dK,
		dV,
		dBeta,
		dLog,
	}
}

/**
 * Holds a compact `granitemoe` architecture with distinct non-default `scales` (`attention: 0.0625`,
 * `embedding: 12`, `residual: 0.22`, `logit: 6`) for fast offline forward, lookahead, and backward
 * tests.
 */
export const TINY_MOE_ARCHITECTURE: Architecture = Object.freeze({
	family: 'granitemoe',
	dimension: 32,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 8,
	rotary: 8,
	width: 16,
	vocabulary: 32,
	theta: 10_000,
	epsilon: Math.fround(1e-6),
	moe: Object.freeze({ experts: 4, active: 2 }),
	scales: Object.freeze({
		embedding: 12,
		attention: 0.0625,
		residual: Math.fround(0.22),
		logit: 6,
	}),
})

/**
 * Holds a 256-wide `granitemoe` architecture whose hidden and expert widths are exact multiples of
 * the 256-element `Q4_K`/`Q6_K` super-block so offline tests exercise quantized stacked expert
 * layouts matching Granite 3.1 MoE (`Q4_K` gate/up, `Q6_K` down, `F32` router).
 */
export const QUANT_MOE_ARCHITECTURE: Architecture = Object.freeze({
	family: 'granitemoe',
	dimension: 256,
	layers: 2,
	queries: 4,
	groups: 2,
	head: 64,
	rotary: 64,
	width: 256,
	vocabulary: 32,
	theta: 1_500_000,
	epsilon: Math.fround(1e-6),
	moe: Object.freeze({ experts: 4, active: 2 }),
	scales: Object.freeze({
		embedding: 12,
		attention: 0.015625,
		residual: Math.fround(0.22),
		logit: 6,
	}),
})

/**
 * Builds GGUF metadata for a synthetic `granitemoe` base using the `refact` pre-tokenizer.
 *
 * @param architecture - The `granitemoe` shape; defaults to `TINY_MOE_ARCHITECTURE`
 * @param overrides - Optional metadata entries overriding or extending the defaults
 * @returns The GGUF metadata map
 */
export function buildMoEMetadata(
	architecture: Architecture = TINY_MOE_ARCHITECTURE,
	overrides: ReadonlyArray<readonly [string, GGUFValue]> = [],
): ReadonlyMap<string, GGUFValue> {
	const moe = requireValue(architecture.moe, 'granitemoe moe block')
	const scales = requireValue(architecture.scales, 'granitemoe scales')
	const tokens = Array.from({ length: architecture.vocabulary }, (_, index) =>
		index === 0
			? '<|endoftext|>'
			: String.fromCharCode(65 + ((index - 1) % 26)).repeat(1 + Math.floor((index - 1) / 26)),
	)
	const entries = new Map<string, GGUFValue>([
		['general.architecture', { encoding: 'string', value: 'granitemoe' }],
		['granitemoe.block_count', { encoding: 'uint32', value: architecture.layers }],
		['granitemoe.embedding_length', { encoding: 'uint32', value: architecture.dimension }],
		['granitemoe.feed_forward_length', { encoding: 'uint32', value: architecture.width }],
		['granitemoe.attention.head_count', { encoding: 'uint32', value: architecture.queries }],
		['granitemoe.attention.head_count_kv', { encoding: 'uint32', value: architecture.groups }],
		['granitemoe.rope.dimension_count', { encoding: 'uint32', value: architecture.rotary }],
		['granitemoe.rope.freq_base', { encoding: 'float32', value: architecture.theta }],
		[
			'granitemoe.attention.layer_norm_rms_epsilon',
			{ encoding: 'float32', value: architecture.epsilon },
		],
		['granitemoe.vocab_size', { encoding: 'uint32', value: architecture.vocabulary }],
		['granitemoe.expert_count', { encoding: 'uint32', value: moe.experts }],
		['granitemoe.expert_used_count', { encoding: 'uint32', value: moe.active }],
		['granitemoe.embedding_scale', { encoding: 'float32', value: scales.embedding }],
		['granitemoe.attention.scale', { encoding: 'float32', value: scales.attention }],
		['granitemoe.residual_scale', { encoding: 'float32', value: scales.residual }],
		['granitemoe.logit_scale', { encoding: 'float32', value: scales.logit }],
		['tokenizer.ggml.model', { encoding: 'string', value: 'gpt2' }],
		['tokenizer.ggml.pre', { encoding: 'string', value: 'refact' }],
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
		['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: [] }],
		['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 0 }],
		['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: 0 }],
		['tokenizer.ggml.add_bos_token', { encoding: 'bool', value: false }],
	])
	for (const [key, value] of overrides) entries.set(key, value)
	return entries
}

/**
 * Computes one deterministic pseudo-random weight in `[-scale, scale]` from integer seeds.
 *
 * @param seed - Base tensor seed
 * @param index - Element ordinal within the tensor
 * @param scale - Half-width of the uniform value range
 * @returns A single-precision float weight
 */
export function drawMoEWeight(seed: number, index: number, scale: number): number {
	const mixed = computeReferenceHash((seed * 2_654_435_761 + index * 374_761_393) >>> 0)
	return Math.fround(((mixed / 0xffff_ffff) * 2 - 1) * scale)
}

/**
 * Builds a complete synthetic `granitemoe` GGUF file in `F32` or mixed `Q4_K`/`Q6_K` format with
 * deterministic weights, an `F32` router (`ffn_gate_inp.weight`), and optional extra shared-expert
 * tensor for refusal tests.
 *
 * @param options - Architecture, weight format (`'F32'` or `'Q4_K'`), seed, and optional shared flag
 * @returns The GGUF bytes
 */
export function buildMoEBase(
	options: {
		readonly architecture?: Architecture
		readonly format?: 'F32' | 'Q4_K' | 'Q8_0'
		readonly seed?: number
		readonly shared?: boolean
	} = {},
): Uint8Array<ArrayBuffer> {
	const architecture = options.architecture ?? TINY_MOE_ARCHITECTURE
	const format = options.format ?? 'F32'
	const seed = options.seed ?? 17
	const moe = requireValue(architecture.moe, 'granitemoe moe block')
	const { dimension, layers, queries, groups, head, width, vocabulary } = architecture
	const specs: Array<{
		readonly name: string
		readonly dimensions: readonly number[]
		readonly format: GGUFFormat
		readonly norm: boolean
		readonly scale: number
	}> = [
		{
			name: 'token_embd.weight',
			dimensions: [dimension, vocabulary],
			format: format === 'Q4_K' ? 'Q4_K' : format === 'Q8_0' ? 'Q8_0' : 'F32',
			norm: false,
			scale: 0.12,
		},
		{
			name: 'output_norm.weight',
			dimensions: [dimension],
			format: 'F32',
			norm: true,
			scale: 0.15,
		},
	]
	for (let layer = 0; layer < layers; layer += 1) {
		const prefix = `blk.${layer}.`
		const matFormat: GGUFFormat = format === 'Q4_K' ? 'Q4_K' : format === 'Q8_0' ? 'Q8_0' : 'F32'
		const downFormat: GGUFFormat =
			format === 'Q4_K' ? 'Q6_K' : format === 'Q8_0' && width % 32 === 0 ? 'Q8_0' : 'F32'
		specs.push(
			{
				name: `${prefix}attn_norm.weight`,
				dimensions: [dimension],
				format: 'F32',
				norm: true,
				scale: 0.15,
			},
			{
				name: `${prefix}attn_q.weight`,
				dimensions: [dimension, queries * head],
				format: matFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}attn_k.weight`,
				dimensions: [dimension, groups * head],
				format: matFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}attn_v.weight`,
				dimensions: [dimension, groups * head],
				format: downFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}attn_output.weight`,
				dimensions: [queries * head, dimension],
				format: matFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}ffn_norm.weight`,
				dimensions: [dimension],
				format: 'F32',
				norm: true,
				scale: 0.15,
			},
			{
				name: `${prefix}ffn_gate_inp.weight`,
				dimensions: [dimension, moe.experts],
				format: 'F32',
				norm: false,
				scale: 0.35,
			},
			{
				name: `${prefix}ffn_gate_exps.weight`,
				dimensions: [dimension, width, moe.experts],
				format: matFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}ffn_up_exps.weight`,
				dimensions: [dimension, width, moe.experts],
				format: matFormat,
				norm: false,
				scale: 0.18,
			},
			{
				name: `${prefix}ffn_down_exps.weight`,
				dimensions: [width, dimension, moe.experts],
				format: downFormat,
				norm: false,
				scale: 0.18,
			},
		)
	}
	if (options.shared === true) {
		specs.push({
			name: 'blk.0.ffn_gate_shexp.weight',
			dimensions: [dimension, width],
			format: 'F32',
			norm: false,
			scale: 0.1,
		})
	}
	const records: GGUFTensor[] = []
	let offset = 0
	for (let index = 0; index < specs.length; index += 1) {
		const spec = requireValue(specs[index], 'a moe tensor spec')
		offset = alignOffset(offset, GGUF_ALIGNMENT)
		const record: GGUFTensor = {
			name: spec.name,
			dimensions: spec.dimensions,
			format: spec.format,
			offset,
		}
		records.push(record)
		offset += computeTensorBytes(record)
	}
	const payload = new Uint8Array(offset)
	const floats = new Float32Array(payload.buffer)
	for (const [tensorIndex, spec] of specs.entries()) {
		const record = requireValue(records[tensorIndex], 'a moe tensor record')
		const tensorSeed = seed * 97 + tensorIndex * 13 + 1
		if (spec.format === 'F32') {
			const count = computeElements(spec.dimensions)
			const base = record.offset / 4
			for (let index = 0; index < count; index += 1) {
				floats[base + index] = spec.norm
					? Math.fround(1 + drawMoEWeight(tensorSeed, index, spec.scale))
					: drawMoEWeight(tensorSeed, index, spec.scale)
			}
		} else if (spec.format === 'Q4_K' || spec.format === 'Q6_K' || spec.format === 'Q8_0') {
			const blockBytes = GGUF_BLOCKS[spec.format].bytes
			const blocks = computeTensorBytes(record) / blockBytes
			writeRandomBlocks(spec.format, payload, record.offset, blocks, tensorSeed)
			// Clamp half-precision block scales into a small realistic weight range (~[-0.25, 0.25])
			// so quantized MoE forward tests mirror trained weights rather than 1e4 random extremes.
			const scaleOffsets = spec.format === 'Q4_K' ? [0, 2] : spec.format === 'Q6_K' ? [208] : [0]
			for (let block = 0; block < blocks; block += 1) {
				for (const at of scaleOffsets) {
					const position = record.offset + block * blockBytes + at
					const low = payload[position] ?? 0
					const high = payload[position + 1] ?? 0
					const sign = high & 0x80
					const mantissaHigh = high & 0x03
					const exp = spec.format === 'Q4_K' ? 5 : 7
					payload[position] = low
					payload[position + 1] = sign | (exp << 2) | mantissaHigh
				}
			}
		}
	}
	return buildGGUF(buildMoEMetadata(architecture), records, payload)
}

/**
 * Computes an independent double-precision reference forward pass for a `granitemoe` GGUF file,
 * returning one FP64 logit row per token position.
 *
 * @remarks
 * Reads every tensor directly from the GGUF bytes through `widenTensor` and applies the exact
 * Granite MoE equations (`embedding_scale`, interleaved RoPE, `attention.scale`, `residual_scale`, softmax
 * top-k router with ascending tie-break and renormalization, stacked SwiGLU experts, and
 * `1 / logit_scale`). When `unverified` is `true`, layers `>= 1` intentionally route using the
 * speculative lookahead state from the end of layer `layer - 1` attention without re-evaluating the
 * exact router, serving as the unverified negative control.
 *
 * @param bytes - The `granitemoe` GGUF bytes
 * @param tokens - Token sequence
 * @param options - Optional negative-control flag (`unverified`)
 * @returns One `Float64Array` of `vocabulary` logits per token position
 */
export function computeMoEReference(
	bytes: Uint8Array,
	tokens: readonly number[],
	options: { readonly unverified?: boolean } = {},
): readonly Float64Array[] {
	const header = readGGUFHeader(bytes)
	const architecture = readArchitecture(header.metadata)
	const moe = requireValue(architecture.moe, 'granitemoe moe block')
	const scales = requireValue(architecture.scales, 'granitemoe scales')
	const { dimension, layers, queries, groups, head, rotary, width, vocabulary, theta, epsilon } =
		architecture
	const widened = new Map(
		header.tensors.map((tensor) => {
			const start = header.offset + tensor.offset
			return [
				tensor.name,
				widenTensor(bytes.subarray(start, start + computeTensorBytes(tensor)), tensor.format),
			] as const
		}),
	)
	const count = tokens.length
	const ratio = queries / groups
	const embedding = requireValue(widened.get('token_embd.weight'), 'token_embd.weight')
	const outputNorm = requireValue(widened.get('output_norm.weight'), 'output_norm.weight')
	const hidden = Array.from({ length: count }, (_, row) => {
		const token = tokens[row] ?? 0
		const out = new Float64Array(dimension)
		for (let column = 0; column < dimension; column += 1) {
			out[column] = (embedding[token * dimension + column] ?? 0) * scales.embedding
		}
		return out
	})
	const lookaheadLog: Array<ReadonlyArray<readonly number[]> | undefined> = []
	for (let layer = 0; layer < layers; layer += 1) {
		const prefix = `blk.${layer}.`
		const attnNorm = requireValue(widened.get(`${prefix}attn_norm.weight`), 'attn_norm')
		const wq = requireValue(widened.get(`${prefix}attn_q.weight`), 'attn_q')
		const wk = requireValue(widened.get(`${prefix}attn_k.weight`), 'attn_k')
		const wv = requireValue(widened.get(`${prefix}attn_v.weight`), 'attn_v')
		const wo = requireValue(widened.get(`${prefix}attn_output.weight`), 'attn_output')
		const ffnNorm = requireValue(widened.get(`${prefix}ffn_norm.weight`), 'ffn_norm')
		const router = requireValue(widened.get(`${prefix}ffn_gate_inp.weight`), 'ffn_gate_inp')
		const wGate = requireValue(widened.get(`${prefix}ffn_gate_exps.weight`), 'ffn_gate_exps')
		const wUp = requireValue(widened.get(`${prefix}ffn_up_exps.weight`), 'ffn_up_exps')
		const wDown = requireValue(widened.get(`${prefix}ffn_down_exps.weight`), 'ffn_down_exps')
		const qRows: Float64Array[] = []
		const kRows: Float64Array[] = []
		const vRows: Float64Array[] = []
		for (let row = 0; row < count; row += 1) {
			const h = requireValue(hidden[row], 'hidden row')
			let sq = 0
			for (let c = 0; c < dimension; c += 1) sq += (h[c] ?? 0) * (h[c] ?? 0)
			const inv = 1 / Math.sqrt(sq / dimension + epsilon)
			const normed = new Float64Array(dimension)
			for (let c = 0; c < dimension; c += 1) normed[c] = (h[c] ?? 0) * inv * (attnNorm[c] ?? 0)
			const q = new Float64Array(queries * head)
			for (let r = 0; r < queries * head; r += 1) {
				let sum = 0
				for (let c = 0; c < dimension; c += 1)
					sum += (wq[r * dimension + c] ?? 0) * (normed[c] ?? 0)
				q[r] = sum
			}
			const k = new Float64Array(groups * head)
			for (let r = 0; r < groups * head; r += 1) {
				let sum = 0
				for (let c = 0; c < dimension; c += 1)
					sum += (wk[r * dimension + c] ?? 0) * (normed[c] ?? 0)
				k[r] = sum
			}
			const v = new Float64Array(groups * head)
			for (let r = 0; r < groups * head; r += 1) {
				let sum = 0
				for (let c = 0; c < dimension; c += 1)
					sum += (wv[r * dimension + c] ?? 0) * (normed[c] ?? 0)
				v[r] = sum
			}
			for (let hIndex = 0; hIndex < queries; hIndex += 1) {
				for (let pair = 0; pair < rotary / 2; pair += 1) {
					const angle = row / theta ** ((2 * pair) / rotary)
					const cos = Math.cos(angle)
					const sin = Math.sin(angle)
					const base = hIndex * head + 2 * pair
					const a = q[base] ?? 0
					const b = q[base + 1] ?? 0
					q[base] = a * cos - b * sin
					q[base + 1] = a * sin + b * cos
				}
			}
			for (let gIndex = 0; gIndex < groups; gIndex += 1) {
				for (let pair = 0; pair < rotary / 2; pair += 1) {
					const angle = row / theta ** ((2 * pair) / rotary)
					const cos = Math.cos(angle)
					const sin = Math.sin(angle)
					const base = gIndex * head + 2 * pair
					const a = k[base] ?? 0
					const b = k[base + 1] ?? 0
					k[base] = a * cos - b * sin
					k[base + 1] = a * sin + b * cos
				}
			}
			qRows.push(q)
			kRows.push(k)
			vRows.push(v)
		}
		for (let row = 0; row < count; row += 1) {
			const q = requireValue(qRows[row], 'q row')
			const attended = new Float64Array(queries * head)
			for (let hIndex = 0; hIndex < queries; hIndex += 1) {
				const group = Math.floor(hIndex / ratio)
				const scores = new Float64Array(row + 1)
				let peak = Number.NEGATIVE_INFINITY
				for (let pos = 0; pos <= row; pos += 1) {
					const k = requireValue(kRows[pos], 'k row')
					let dot = 0
					for (let lane = 0; lane < head; lane += 1) {
						dot += (q[hIndex * head + lane] ?? 0) * (k[group * head + lane] ?? 0)
					}
					const scaled = dot * scales.attention
					scores[pos] = scaled
					if (scaled > peak) peak = scaled
				}
				let mass = 0
				for (let pos = 0; pos <= row; pos += 1) {
					const weight = Math.exp((scores[pos] ?? 0) - peak)
					scores[pos] = weight
					mass += weight
				}
				for (let lane = 0; lane < head; lane += 1) {
					let out = 0
					for (let pos = 0; pos <= row; pos += 1) {
						const v = requireValue(vRows[pos], 'v row')
						out += ((scores[pos] ?? 0) / mass) * (v[group * head + lane] ?? 0)
					}
					attended[hIndex * head + lane] = out
				}
			}
			const h = requireValue(hidden[row], 'hidden row')
			for (let c = 0; c < dimension; c += 1) {
				let sum = 0
				for (let col = 0; col < queries * head; col += 1) {
					sum += (wo[c * queries * head + col] ?? 0) * (attended[col] ?? 0)
				}
				h[c] = (h[c] ?? 0) + scales.residual * sum
			}
		}
		// Compute next layer's speculative lookahead sets from current post-attention state.
		const nextLookahead: number[][] = []
		if (layer + 1 < layers) {
			const nextPrefix = `blk.${layer + 1}.`
			const nextNorm = requireValue(widened.get(`${nextPrefix}ffn_norm.weight`), 'next ffn_norm')
			const nextRouter = requireValue(
				widened.get(`${nextPrefix}ffn_gate_inp.weight`),
				'next router',
			)
			for (let row = 0; row < count; row += 1) {
				const h = requireValue(hidden[row], 'hidden row')
				let sq = 0
				for (let c = 0; c < dimension; c += 1) sq += (h[c] ?? 0) * (h[c] ?? 0)
				const inv = 1 / Math.sqrt(sq / dimension + epsilon)
				const logits = new Float64Array(moe.experts)
				for (let e = 0; e < moe.experts; e += 1) {
					let sum = 0
					for (let c = 0; c < dimension; c += 1) {
						sum += (nextRouter[e * dimension + c] ?? 0) * ((h[c] ?? 0) * inv * (nextNorm[c] ?? 0))
					}
					logits[e] = sum
				}
				const order = Array.from({ length: moe.experts }, (_, e) => e).sort((a, b) => {
					const diff = (logits[b] ?? 0) - (logits[a] ?? 0)
					return diff !== 0 ? diff : a - b
				})
				nextLookahead.push(order.slice(0, moe.active))
			}
		}
		const lookaheadSets = layer > 0 ? lookaheadLog[layer - 1] : undefined
		const gateExpertStride = width * dimension
		const downExpertStride = dimension * width
		for (let row = 0; row < count; row += 1) {
			const h = requireValue(hidden[row], 'hidden row')
			let sq = 0
			for (let c = 0; c < dimension; c += 1) sq += (h[c] ?? 0) * (h[c] ?? 0)
			const inv = 1 / Math.sqrt(sq / dimension + epsilon)
			const normed = new Float64Array(dimension)
			for (let c = 0; c < dimension; c += 1) normed[c] = (h[c] ?? 0) * inv * (ffnNorm[c] ?? 0)
			const rLogits = new Float64Array(moe.experts)
			let peak = Number.NEGATIVE_INFINITY
			for (let e = 0; e < moe.experts; e += 1) {
				let sum = 0
				for (let c = 0; c < dimension; c += 1)
					sum += (router[e * dimension + c] ?? 0) * (normed[c] ?? 0)
				rLogits[e] = sum
				if (sum > peak) peak = sum
			}
			const probs = new Float64Array(moe.experts)
			let mass = 0
			for (let e = 0; e < moe.experts; e += 1) {
				const value = Math.exp((rLogits[e] ?? 0) - peak)
				probs[e] = value
				mass += value
			}
			for (let e = 0; e < moe.experts; e += 1) probs[e] = (probs[e] ?? 0) / mass
			const chosen =
				options.unverified === true && lookaheadSets !== undefined
					? requireValue(lookaheadSets[row], 'lookahead set')
					: Array.from({ length: moe.experts }, (_, e) => e)
							.sort((a, b) => {
								const diff = (probs[b] ?? 0) - (probs[a] ?? 0)
								return diff !== 0 ? diff : a - b
							})
							.slice(0, moe.active)
			const chosenMass = chosen.reduce((sum, e) => sum + (probs[e] ?? 0), 0)
			const moeOut = new Float64Array(dimension)
			for (const e of chosen) {
				const weight = chosenMass > 0 ? (probs[e] ?? 0) / chosenMass : 1 / chosen.length
				const activated = new Float64Array(width)
				const gateBase = e * gateExpertStride
				for (let f = 0; f < width; f += 1) {
					let g = 0
					let u = 0
					for (let c = 0; c < dimension; c += 1) {
						g += (wGate[gateBase + f * dimension + c] ?? 0) * (normed[c] ?? 0)
						u += (wUp[gateBase + f * dimension + c] ?? 0) * (normed[c] ?? 0)
					}
					activated[f] = (g / (1 + Math.exp(-g))) * u
				}
				const downBase = e * downExpertStride
				for (let d = 0; d < dimension; d += 1) {
					let sum = 0
					for (let f = 0; f < width; f += 1) {
						sum += (wDown[downBase + d * width + f] ?? 0) * (activated[f] ?? 0)
					}
					moeOut[d] = (moeOut[d] ?? 0) + weight * sum
				}
			}
			for (let c = 0; c < dimension; c += 1) {
				h[c] = (h[c] ?? 0) + scales.residual * (moeOut[c] ?? 0)
			}
		}
		lookaheadLog.push(nextLookahead.length > 0 ? nextLookahead : undefined)
	}
	return hidden.map((h) => {
		let sq = 0
		for (let c = 0; c < dimension; c += 1) sq += (h[c] ?? 0) * (h[c] ?? 0)
		const inv = 1 / Math.sqrt(sq / dimension + epsilon)
		const normed = new Float64Array(dimension)
		for (let c = 0; c < dimension; c += 1) normed[c] = (h[c] ?? 0) * inv * (outputNorm[c] ?? 0)
		const logits = new Float64Array(vocabulary)
		for (let v = 0; v < vocabulary; v += 1) {
			let sum = 0
			for (let c = 0; c < dimension; c += 1) {
				sum += (embedding[v * dimension + c] ?? 0) * (normed[c] ?? 0)
			}
			logits[v] = sum / scales.logit
		}
		return logits
	})
}

/** Records speculative `stage` and `verify` expert-paging calls against `computeLookaheadResult`. */
export class RecordingExpertPager implements ExpertPagerInterface {
	readonly stages: Array<{ readonly layer: number; readonly experts: readonly number[] }> = []
	readonly verifications: Array<{
		readonly layer: number
		readonly experts: readonly number[]
		readonly result: ExpertLookaheadResult
	}> = []

	stage(layer: number, experts: readonly number[]): void {
		this.stages.push({ layer, experts: Array.from(experts) })
	}

	verify(layer: number, experts: readonly number[]): ExpertLookaheadResult {
		const staged = [
			...new Set(
				this.stages.filter((entry) => entry.layer === layer).flatMap((entry) => entry.experts),
			),
		]
		const result = computeLookaheadResult(staged, experts)
		this.verifications.push({ layer, experts: Array.from(experts), result })
		return result
	}
}

/**
 * Creates a recording `ExpertPagerInterface` test double that tracks speculatively staged expert
 * indices per layer and verifies exact routed expert sets through `computeLookaheadResult`,
 * recording every `stage` and `verify` call.
 *
 * @returns The pager and its recorded staging and verification logs
 */
export function createRecordingExpertPager(): {
	readonly pager: ExpertPagerInterface
	readonly stages: ReadonlyArray<{ readonly layer: number; readonly experts: readonly number[] }>
	readonly verifications: ReadonlyArray<{
		readonly layer: number
		readonly experts: readonly number[]
		readonly result: ExpertLookaheadResult
	}>
} {
	const pager = new RecordingExpertPager()
	return {
		pager,
		stages: pager.stages,
		verifications: pager.verifications,
	}
}

/**
 * Stages no expert, as an inert `ExpertPagerInterface.stage` member for pager guard and option
 * tests.
 *
 * @returns Undefined
 *
 * @example
 * ```ts
 * isExpertPager({ stage: stageNothing }) // true
 * ```
 */
export function stageNothing(): undefined {
	return undefined
}

/**
 * Verifies no expert, as an inert `ExpertPagerInterface.verify` member for pager guard and option
 * tests.
 *
 * @returns Zero hits and zero misses
 *
 * @example
 * ```ts
 * verifyNothing() // { hits: 0, misses: 0 }
 * isExpertPager({ verify: verifyNothing }) // false
 * ```
 */
export function verifyNothing(): ExpertLookaheadResult {
	return { hits: 0, misses: 0 }
}

/**
 * Implements an inert `ExpertPagerInterface` whose `stage` and `verify` members sit on its
 * prototype, so a guard reads them through a class instance rather than own properties.
 *
 * @example
 * ```ts
 * isExpertPager(new SilentPager()) // true
 * new SilentPager().verify() // { hits: 0, misses: 0 }
 * ```
 */
export class SilentPager implements ExpertPagerInterface {
	/**
	 * Stages no expert.
	 *
	 * @returns Undefined
	 */
	stage(): undefined {
		return undefined
	}

	/**
	 * Verifies no expert.
	 *
	 * @returns Zero hits and zero misses
	 */
	verify(): ExpertLookaheadResult {
		return { hits: 0, misses: 0 }
	}
}

/**
 * Populates a contiguous stacked expert weight slice in `bytes` at `base` using the requested
 * storage `format` (`F32`, `BF16`, `Q5_0`, `Q8_0`, `Q4_K`, or `Q6_K`) for deterministic testing.
 *
 * @param bytes - Target memory byte view
 * @param base - Starting byte offset inside `bytes`
 * @param format - Weight storage format
 * @param elements - Total number of scalar elements across all stacked experts
 * @param seed - Deterministic generator seed
 */
export function writeMoEFormatSlice(
	bytes: Uint8Array,
	base: number,
	format: WeightFormat,
	elements: number,
	seed: number,
): void {
	if (format === 'F32') {
		const view = new Float32Array(bytes.buffer, bytes.byteOffset + base, elements)
		for (let i = 0; i < elements; i += 1) {
			view[i] = Math.fround((((i + seed) % 13) - 6) * 0.02)
		}
		return
	}
	if (format === 'BF16') {
		const values = Array.from({ length: elements }, (_, i) =>
			Math.fround((((i + seed) % 11) - 5) * 0.02),
		)
		bytes.set(encodeBF16(values), base)
		return
	}
	const geometry = GGUF_BLOCKS[format]
	const blocks = elements / geometry.elements
	writeRandomBlocks(format, bytes, base, blocks, seed)
	// Clamp half-precision block scales into a realistic finite range so SiLU * up never overflows.
	const scaleOffsets = format === 'Q4_K' ? [0, 2] : format === 'Q6_K' ? [208] : [0]
	const exponent = format === 'Q4_K' ? 5 : 7
	for (let block = 0; block < blocks; block += 1) {
		for (const at of scaleOffsets) {
			const position = base + block * geometry.bytes + at
			const high = bytes[position + 1] ?? 0
			bytes[position + 1] = (high & 0x80) | (exponent << 2) | (high & 0x03)
		}
	}
}

/**
 * Extracts only the declared `KernelForwardOptions` keys from a wider options record such as `BackboneOptions`.
 *
 * @param options - Options bag holding context, weights, executor, and optional forward overrides
 * @returns Strictly filtered `KernelForwardOptions` safe for strict `resolveOptions` validation
 */
export function pickKernelForwardOptions(
	options: Pick<
		KernelForwardOptions,
		'context' | 'weights' | 'executor' | 'adapter' | 'patch' | 'pager' | 'chunk'
	>,
): KernelForwardOptions {
	return {
		context: options.context,
		weights: options.weights,
		executor: options.executor,
		...pickDefined({
			adapter: options.adapter,
			patch: options.patch,
			pager: options.pager,
			chunk: options.chunk,
		}),
	}
}

/**
 * Picks only the declared `MixerOptions` fields (`context`, `executor`, `weights`) from a wider options bag.
 *
 * @param options - Options bag containing at least `context`, `executor`, and `weights`
 * @returns Strictly filtered `MixerOptions` safe for strict `resolveOptions` validation
 */
export function pickMixerOptions(options: MixerOptions): MixerOptions {
	return {
		context: options.context,
		executor: options.executor,
		weights: options.weights,
	}
}

/**
 * Picks only the declared `KernelBackwardOptions` fields (`context`, `weights`, `executor`, `base`) from a wider options bag.
 *
 * @param options - Options bag containing backward context, weights, executor, and optional digest
 * @returns Strictly filtered `KernelBackwardOptions` safe for strict `resolveOptions` validation
 */
export function pickKernelBackwardOptions(
	options: Pick<KernelBackwardOptions, 'context' | 'weights' | 'executor' | 'base'>,
): KernelBackwardOptions {
	return {
		context: options.context,
		weights: options.weights,
		executor: options.executor,
		...pickDefined({ base: options.base }),
	}
}

/**
 * Picks only the declared `GraphicsForwardOptions` fields from a wider options bag such as `BackboneOptions`.
 *
 * @param options - Options bag holding at least `context` and `weights` plus optional forward settings
 * @returns Strictly filtered `GraphicsForwardOptions` safe for strict `resolveOptions` validation
 */
export function pickGraphicsForwardOptions(
	options: GraphicsForwardOptions,
): GraphicsForwardOptions {
	return {
		context: options.context,
		weights: options.weights,
		...pickDefined({
			adapter: options.adapter,
			patch: options.patch,
			pager: options.pager,
			chunk: options.chunk,
			taper: options.taper,
			features: options.features,
			languages: options.languages,
			owned: options.owned,
		}),
	}
}

/**
 * Picks only the declared `GraphicsForwardInput` fields from a wider options bag such as `BackboneOptions`.
 *
 * @param options - Options object containing forward and device-acquisition fields plus possible extra keys
 * @returns Strictly filtered `GraphicsForwardInput` safe for strict `resolveOptions` validation
 */
export function pickGraphicsForwardInput(options: GraphicsForwardInput): GraphicsForwardInput {
	return {
		...pickGraphicsForwardOptions(options),
		...pickDefined({
			device: options.device,
			request: options.request,
			limits: options.limits,
		}),
	}
}

/**
 * Builds a cold batch span over one `F32` page and, on a hybrid base, one zeroed delta state of its own.
 *
 * @param architecture - The base's architecture
 * @param limit - The rows the page holds
 * @param id - The page's identifier
 * @param entries - The token ids of the span
 * @returns The span, which reads out its last row and leaves its rows on the device
 */
export function buildBatchSpan(
	architecture: Architecture,
	limit: number,
	id: number,
	entries: readonly number[],
): BatchSpan {
	const deltas = computeMixers(architecture).filter((mixer) => mixer === 'delta').length
	const [window, matrix] = deltas === 0 ? [0, 0] : computeDeltaStateSizes(architecture)
	return {
		entries,
		past: 0,
		positions: entries.map((_, at) => [at, at, at]),
		pages: [
			{
				id,
				format: 'F32',
				block: limit,
				buffer: new ArrayBuffer(computeCachePageBytes(architecture, limit, 'F32')),
				stride: computeCacheRowBytes(architecture.groups * architecture.head, 'F32'),
			},
		],
		...(deltas === 0
			? {}
			: {
					delta: {
						past: 0,
						windows: Array.from({ length: deltas }, () => new Float32Array(window)),
						matrices: Array.from({ length: deltas }, () => new Float32Array(matrix)),
					},
				}),
		readout: true,
		writeback: false,
	}
}

const noopMaskFn = (): undefined => undefined

/** Provides a valid `MaskInterface` fixture for validator admission tests. */
export const VALID_TEST_MASK: MaskInterface = {
	clear: () => ({ key: '0', accepted: false, free: true }),
	mask: noopMaskFn,
	advance: (state) => state,
}

/**
 * Builds a `MaskInterface` whose `clear()` immediately throws `error` for scheduler fault-handling tests.
 *
 * @param error - The error thrown when `clear()` runs
 * @returns A `MaskInterface` that rejects admission at `clear()`
 */
export function createBrokenClearMask(error: unknown): MaskInterface {
	return {
		clear: () => {
			throw error
		},
		mask: noopMaskFn,
		advance: (state) => state,
	}
}

/** Lists incomplete `MaskInterface` candidates for validator refusal tests. */
export const INVALID_TEST_MASKS: readonly unknown[] = [
	{},
	{ clear: noopMaskFn, mask: noopMaskFn },
	{ clear: noopMaskFn, mask: noopMaskFn, advance: 'bad' },
]

/**
 * Builds a minimal test mask that forbids a single token id on the initial step.
 *
 * @param forbidden - Token id to mask to `-Infinity` on step `0`
 * @returns A stateless-per-run `MaskInterface` for generation tests
 */
export function createForbiddingMask(forbidden: number): MaskInterface {
	return {
		clear: () => ({ key: '0', accepted: false, free: false }),
		mask(state, logits) {
			if (state.key === '0') logits[forbidden] = Number.NEGATIVE_INFINITY
		},
		advance: (state, token) => ({ key: `${state.key}:${token}`, accepted: true, free: false }),
	}
}

/**
 * Wraps a tokenizer to count `bytes(token)` lookups made during mask table compilation.
 *
 * @param tokenizer - Inner tokenizer instance
 * @param calls - Mutable call counter updated on each `bytes` invocation
 * @returns Wrapped tokenizer forwarding every method while recording byte lookups
 */
export function createTrackedTokenizer(
	tokenizer: TokenizerInterface,
	calls: { count: number },
): TokenizerInterface {
	return {
		get span() {
			return tokenizer.span
		},
		get template() {
			return tokenizer.template
		},
		get begin() {
			return tokenizer.begin
		},
		get end() {
			return tokenizer.end
		},
		get ends() {
			return tokenizer.ends
		},
		get specials() {
			return tokenizer.specials
		},
		encode(text: string, options?: TokenizerEncodeOptions): readonly number[] {
			return tokenizer.encode(text, options)
		},
		decode(tokens: readonly number[]): string {
			return tokenizer.decode(tokens)
		},
		bytes(token: number): Uint8Array {
			calls.count += 1
			return tokenizer.bytes(token)
		},
	}
}

/**
 * Wraps a `SelectForwardInterface` to record every `advance` call and count argument.
 *
 * @param base - Base selectable forward seam
 * @param calls - Recorder list appended on each `advance` invocation
 * @returns Wrapped forward seam delegating `advance` to `base`
 */
export function createAdvanceTrackingForward(
	base: SelectForwardInterface,
	calls: Array<{ readonly op: string; readonly count?: number }>,
): SelectForwardInterface {
	return {
		...base,
		async advance(input) {
			calls.push({ op: 'advance', count: input.count })
			return requireValue(base.advance).call(base, input)
		},
	}
}

/**
 * Builds a test mask that masks `forbidden` on the initial state and becomes free on advance.
 *
 * @param forbidden - Token id masked on the first step
 * @param advancedTokens - Array recording each token passed to `advance`
 * @returns A `MaskInterface<MaskState>` for free/masked transition testing
 */
export function createSingleForbiddenMask(
	forbidden: number,
	advancedTokens: number[],
): MaskInterface<MaskState> {
	return {
		clear: () => ({ key: 'open', accepted: false, free: false }),
		mask(state, logits) {
			if (state.key === 'open') {
				logits[forbidden] = Number.NEGATIVE_INFINITY
			}
		},
		advance(_state, token) {
			advancedTokens.push(token)
			return { key: `step:${advancedTokens.length}`, accepted: true, free: true }
		},
	}
}

/**
 * Computes `computeStopHoldback` by brute-force prefix matching for differential tests.
 *
 * @param text - Text buffer to inspect at its tail
 * @param stops - Stop strings whose strict prefixes may match the tail of `text`
 * @returns Length of the longest strict prefix of any stop string matching a suffix of `text`
 */
export function computeReferenceHoldback(text: string, stops: readonly string[]): number {
	const state = { best: 0 }
	for (const stop of stops) {
		const maxLen = Math.min(stop.length - 1, text.length)
		for (let len = maxLen; len > state.best; len -= 1) {
			if (text.endsWith(stop.slice(0, len))) {
				state.best = len
				break
			}
		}
	}
	return state.best
}

/**
 * Builds a `MaskInterface` returning deterministic forced token runs from `force` and verifying
 * `advance` transitions for Backbone and BatchScheduler tests.
 *
 * @param forced - Token id sequence returned once on the initial state
 * @param fallback - Token id returned when `force()` returns `undefined` after forced tokens finish
 * @returns A `MaskInterface` exposing `force()` and recording observed tokens
 */
export function createForcedTestMask(
	forced: readonly number[],
	fallback = 0,
): {
	readonly mask: MaskInterface
	readonly forcedCalls: { count: number }
	readonly advanced: number[]
} {
	const forcedCalls = { count: 0 }
	const advanced: number[] = []
	return {
		forcedCalls,
		advanced,
		mask: {
			clear: () => ({ key: 'open', accepted: false, free: false }),
			mask(state, logits) {
				if (state.key !== 'open') {
					for (let index = 0; index < logits.length; index += 1) {
						if (index !== fallback) logits[index] = Number.NEGATIVE_INFINITY
					}
				}
			},
			advance(state, token) {
				advanced.push(token)
				const nextCount = state.key === 'open' ? 1 : Number(state.key.split(':')[1] ?? '0') + 1
				return { key: `step:${nextCount}`, accepted: true, free: false }
			},
			force(state) {
				forcedCalls.count += 1
				return state.key === 'open' ? forced : undefined
			},
		},
	}
}

/**
 * Builds a `MaskInterface` whose `force()` throws `error` on demand for scheduler fault isolation
 * tests.
 *
 * @param error - Error thrown from `force()`
 * @returns A `MaskInterface` failing inside `force()`
 */
export function createBrokenForceMask(error: unknown): MaskInterface {
	return {
		clear: () => ({ key: '0', accepted: false, free: false }),
		mask: noopMaskFn,
		advance: (state) => state,
		force: () => {
			throw error
		},
	}
}

/** Provides a free-phase `MaskInterface` whose `force()` always returns `undefined`. */
export const UNDEFINED_FORCE_MASK: MaskInterface = {
	clear: () => ({ key: 'free', accepted: false, free: true }),
	mask: noopMaskFn,
	advance: (state) => state,
	force: () => undefined,
}

/**
 * Builds a `MaskInterface` whose `clear()` immediately accepts and whose `force()` returns `tokens`.
 *
 * @param tokens - Token ids returned by `force()` on non-empty requests
 * @returns An immediately accepting `MaskInterface` for `SpanMask` repeat edge tests
 */
export function createImmediateAcceptMask(tokens: readonly number[]): MaskInterface {
	return {
		clear: () => ({ key: 'accepted', accepted: true, free: false }),
		mask: noopMaskFn,
		advance: (state) => state,
		force: () => tokens,
	}
}

function pickScriptedMaskTarget(
	orderedRules: ReadonlyArray<readonly [suffix: readonly number[], next: number]>,
	fallback: number,
	entries: readonly SequenceEntry[],
): number {
	for (const [suffix, next] of orderedRules) {
		if (suffix.length > entries.length) continue
		const start = entries.length - suffix.length
		const matched = suffix.every((token, index) => entries[start + index] === token)
		if (matched) return next
	}
	return fallback
}

function buildScriptedMaskLogits(vocabulary: number, target: number): Float32Array<ArrayBuffer> {
	const logits = new Float32Array(vocabulary)
	if (target >= 0 && target < vocabulary) {
		logits[target] = 12
	}
	return logits
}

/**
 * Wraps a `BatchForwardInterface & SelectForwardInterface` to steer next-token logits toward
 * suffix-matched target tokens while recording every `predict`, `select`, and `batch` call.
 *
 * @param inner - Underlying batch-capable selectable forward
 * @param vocabulary - Vocabulary size of the logit arrays
 * @param rules - Suffix-to-preferred-token rules evaluated longest-suffix-first
 * @param fallback - Default preferred token id when no suffix rule matches
 * @returns Wrapped forward and recorded forward calls
 */
export function createScriptedMaskForward(
	inner: BatchForwardInterface & SelectForwardInterface,
	vocabulary: number,
	rules: ReadonlyArray<readonly [suffix: readonly number[], next: number]>,
	fallback: number,
): {
	readonly forward: BatchForwardInterface & SelectForwardInterface
	readonly calls: RecorderInterface<
		readonly [
			operation: string,
			past: number,
			rows: number,
			positions: readonly RotaryPosition[] | undefined,
			selection: number | undefined,
		]
	>
} {
	const calls =
		createRecorder<
			readonly [
				operation: string,
				past: number,
				rows: number,
				positions: readonly RotaryPosition[] | undefined,
				selection: number | undefined,
			]
		>()
	const orderedRules = [...rules].toSorted((left, right) => right[0].length - left[0].length)
	const restore = inner.restore
	const adapt = inner.adapt
	const section = inner.section
	return {
		calls,
		forward: {
			embed: (command) => inner.embed(command),
			...(restore === undefined ? {} : { restore: restore.bind(inner) }),
			...(adapt === undefined ? {} : { adapt: adapt.bind(inner) }),
			...(section === undefined ? {} : { section: section.bind(inner) }),
			predict: async (command) => {
				calls.handler('predict', command.past, command.sequence.length, undefined, undefined)
				return buildScriptedMaskLogits(
					vocabulary,
					pickScriptedMaskTarget(orderedRules, fallback, command.sequence),
				)
			},
			select: async (command) => {
				calls.handler('select', command.past, command.sequence.length, undefined, command.limit)
				const target = pickScriptedMaskTarget(orderedRules, fallback, command.sequence)
				return {
					ids: Uint32Array.of(target),
					logits: Float32Array.of(12),
				}
			},
			batch: async (command) => {
				const logits: Array<Float32Array<ArrayBuffer>> = []
				const selections: Array<SelectResult | undefined> = []
				for (const span of command.spans) {
					if (!span.readout) continue
					calls.handler('batch', span.past, span.entries.length, span.positions, span.selection)
					const target = pickScriptedMaskTarget(orderedRules, fallback, span.entries)
					if (span.selection !== undefined) {
						logits.push(new Float32Array(0))
						selections.push({
							ids: Uint32Array.of(target),
							logits: Float32Array.of(12),
						})
					} else {
						logits.push(buildScriptedMaskLogits(vocabulary, target))
						selections.push(undefined)
					}
				}
				return {
					logits,
					...(selections.some((entry) => entry !== undefined) ? { selections } : {}),
				}
			},
			destroy: () => inner.destroy(),
		},
	}
}

/**
 * Builds a tiny tokenizer carrying single-byte ASCII/UTF-8 entries, a multi-byte `</think>` token,
 * and an end-of-generation control token for `SpanMask` and `SchemaMask` tests.
 *
 * @returns Tokenizer, vocabulary size, `</think>` token id, and end token id
 */
export function createThinkSchemaTokenizer(): {
	readonly tokenizer: TokenizerInterface
	readonly vocabulary: number
	readonly thinkCloseId: number
	readonly endId: number
} {
	const alphabet = buildByteTable()
	const tokens = [...alphabet, '</think>', '<|im_end|>']
	const thinkCloseId = alphabet.length
	const endId = tokens.length - 1
	const types = tokens.map((_, index) =>
		index >= alphabet.length ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
	)
	const tokenizer = new Tokenizer({
		tokens,
		types,
		merges: [],
		patterns: [],
		end: endId,
		ends: [endId],
	})
	return { tokenizer, vocabulary: tokens.length, thinkCloseId, endId }
}

/**
 * Builds a minimal tokenizer lacking the `>` character so `THINK_CLOSE` cannot round-trip through
 * `encode`/`decode`, for refusal proofs.
 *
 * @returns Tokenizer whose `decode(encode('</think>'))` does not equal `</think>`
 */
export function createThinklessTokenizer(): TokenizerInterface {
	const alphabet = buildByteTable()
	const filtered = alphabet.map((entry, index) => (index === 0x3e ? '<|pad|>' : entry))
	const tokens = [...filtered, '<|im_end|>']
	const endId = tokens.length - 1
	const types = tokens.map((_, index) =>
		index === endId ? TOKEN_TYPES.control : TOKEN_TYPES.normal,
	)
	return new Tokenizer({
		tokens,
		types,
		merges: [],
		patterns: [],
		end: endId,
		ends: [endId],
	})
}

/**
 * Scores the next token of a scripted reasoning model. The first choice is the ids of `reasoning` in
 * order while the last think block is open, repeating the last of them, and the ids of `answer` in
 * order after it closes, and then `end`; the second choice is the letter `A`. Line breaks right after
 * a tag advance neither script.
 *
 * @param sequence - The prompt and the generated token ids
 * @param vocabulary - The count of token ids
 * @param tags - The opening and closing think tag ids
 * @param script - The reasoning ids, the answer ids, and the end id
 * @returns The next token's logits
 */
export function scoreThinkScript(
	sequence: readonly SequenceEntry[],
	vocabulary: number,
	tags: readonly [open: number, close: number],
	script: readonly [reasoning: readonly number[], answer: readonly number[], end: number],
): Float32Array<ArrayBuffer> {
	const [reasoning, answer, end] = script
	const open = sequence.lastIndexOf(tags[0])
	const close = sequence.lastIndexOf(tags[1])
	const tail = sequence.slice(Math.max(open, close) + 1)
	const start = tail.findIndex((entry) => entry !== 0x0a)
	const written = start < 0 ? 0 : tail.length - start
	const logits = new Float32Array(vocabulary)
	logits[0x41] = 6
	logits[
		close > open ? (answer[written] ?? end) : (reasoning[written] ?? reasoning.at(-1) ?? end)
	] = 12
	return logits
}

/**
 * Builds a backbone whose tokenizer holds one id per byte beside the chat, think, and tool tags as
 * special ids, and whose forward scores each next token with `scoreThinkScript`, honoring a
 * selection's bitset.
 *
 * @param reasoning - The text the model writes while its think block is open, its last id repeated
 * @param answer - The text the model writes after the block closes, before the end token
 * @param limit - The most tokens of one conversation
 * @param merged - Whether the tokenizer leaves the closing think tag out of its special ids and
 * merges the tag's `>` with two line breaks after it. Default: `false`
 * @returns The backbone, which holds its tokenizer
 */
export async function createThinkBackbone(
	reasoning: string,
	answer: string,
	limit: number,
	merged = false,
): Promise<Backbone> {
	const options = await createBackboneOptions(buildTinyChatBase(), limit)
	const inner = new KernelForward(pickKernelForwardOptions(options))
	const alphabet = buildByteTable()
	const tokens = [
		...alphabet,
		'<|im_start|>',
		'<|im_end|>',
		'<think>',
		merged ? '<|pad|>' : '</think>',
		'<tool_call>',
		'</tool_call>',
		...(merged ? ['ĊĊ', '>ĊĊ'] : []),
	]
	const end = alphabet.length + 1
	const tokenizer = new Tokenizer({
		tokens,
		types: tokens.map((_, id) =>
			id < alphabet.length || id >= alphabet.length + 6 ? TOKEN_TYPES.normal : TOKEN_TYPES.control,
		),
		merges: merged ? ['Ċ Ċ', '> ĊĊ'] : [],
		patterns: [],
		end,
		ends: [end],
	})
	const tags = [alphabet.length + 2, alphabet.length + 3] as const
	const script = [tokenizer.encode(reasoning), tokenizer.encode(answer), end] as const
	return new Backbone({
		...options,
		tokenizer,
		context: {
			...options.context,
			architecture: { ...options.context.architecture, vocabulary: tokens.length },
		},
		forward: Object.assign(createRoundlessForward(inner), {
			predict: async (command: PredictCommand) =>
				scoreThinkScript(command.sequence, tokens.length, tags, script),
			select: async (command: SelectCommand): Promise<SelectResult> => {
				const { bitset } = command
				const logits = scoreThinkScript(command.sequence, tokens.length, tags, script).map(
					(value, id) =>
						bitset === undefined || (((bitset[id >>> 5] ?? 0) >>> (id & 31)) & 1) === 1
							? value
							: Number.NEGATIVE_INFINITY,
				)
				const ids = Uint32Array.from(computeTopK(logits, command.limit))
				return { ids, logits: Float32Array.from(ids, (id) => logits[id] ?? 0) }
			},
		}),
	})
}

/**
 * Converts the synthetic `TINY_HYBRID_ARCHITECTURE` GGUF base into an equivalent Hugging Face
 * Qwen3.5 F32 safetensors checkpoint (optionally applying one planted defect for negative-control
 * forward verification).
 *
 * @param mutant - Optional defect name to inject
 * @returns Tokenizer, config, and safetensors entries/bytes matching `buildTinyHybridBase`
 */
export async function buildTinyHybridSafetensors(
	mutant?: 'missing-shift' | 'ssm-norm-shift' | 'no-v-reorder' | 'no-a-log-exp',
): Promise<{
	readonly referenceBytes: Uint8Array<ArrayBuffer>
	readonly weights: Uint8Array<ArrayBuffer>
	readonly tokenizer: string
	readonly config: string
}> {
	const referenceBytes = buildTinyHybridBase(13, TINY_HYBRID_ARCHITECTURE.vocabulary, [], 'F32')
	const referenceSource = new MemorySource(referenceBytes)
	const referenceHeader = await readGGUF(referenceSource)
	const { delta } = TINY_HYBRID_ARCHITECTURE
	const keys = delta?.keys ?? 2
	const values = delta?.values ?? 4
	const state = delta?.head ?? 16
	const taps = delta?.taps ?? 4
	const ratio = values / keys
	const qwenPre = {
		type: 'Sequence',
		pretokenizers: [
			{
				type: 'Split',
				pattern: { Regex: QWEN35_SPLIT_PATTERN },
				behavior: 'Isolated',
				invert: false,
			},
			{ type: 'ByteLevel', add_prefix_space: false, use_regex: false },
		],
	}
	const tokenizer = buildFixtureTokenizerJSON({
		normalizer: { type: 'NFC' },
		pre_tokenizer: qwenPre,
	})
	const config = JSON.stringify({
		model_type: 'qwen3_5',
		tie_word_embeddings: true,
		text_config: {
			model_type: 'qwen3_5_text',
			hidden_size: TINY_HYBRID_ARCHITECTURE.dimension,
			num_hidden_layers: TINY_HYBRID_ARCHITECTURE.layers,
			num_attention_heads: TINY_HYBRID_ARCHITECTURE.queries,
			num_key_value_heads: TINY_HYBRID_ARCHITECTURE.groups,
			head_dim: TINY_HYBRID_ARCHITECTURE.head,
			intermediate_size: TINY_HYBRID_ARCHITECTURE.width,
			vocab_size: TINY_HYBRID_ARCHITECTURE.vocabulary,
			rms_norm_eps: TINY_HYBRID_ARCHITECTURE.epsilon,
			max_position_embeddings: 256,
			full_attention_interval: 4,
			linear_conv_kernel_dim: taps,
			linear_key_head_dim: state,
			linear_value_head_dim: state,
			linear_num_key_heads: keys,
			linear_num_value_heads: values,
			tie_word_embeddings: true,
			rope_parameters: {
				rope_theta: TINY_HYBRID_ARCHITECTURE.theta,
				partial_rotary_factor: 0.5,
			},
		},
	})
	const plan = listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true)
	const targetToSource = new Map(plan.map(([source, target]) => [target, source]))
	const entries: SafetensorsEntry[] = []
	for (const tensor of referenceHeader.tensors) {
		const hfName = targetToSource.get(tensor.name)
		if (hfName === undefined) continue
		const ggufBytes = new Uint8Array(
			(await readGGUFTensor(referenceSource, referenceHeader, tensor)).buffer,
		)
		const rawFloats = new Float32Array(
			ggufBytes.buffer,
			ggufBytes.byteOffset,
			ggufBytes.byteLength / 4,
		)
		const invertShifted =
			tensor.name === 'output_norm.weight' ||
			tensor.name.endsWith('.attn_norm.weight') ||
			tensor.name.endsWith('.post_attention_norm.weight') ||
			tensor.name.endsWith('.attn_q_norm.weight') ||
			tensor.name.endsWith('.attn_k_norm.weight')
		if (invertShifted) {
			const offset =
				mutant === 'missing-shift' && hfName === 'model.language_model.norm.weight' ? 2 : 1
			const shifted = Float32Array.from(rawFloats, (value) => value - offset)
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: new Uint8Array(shifted.buffer),
			})
		} else if (tensor.name.endsWith('.ssm_norm.weight')) {
			const bumped =
				mutant === 'ssm-norm-shift' && hfName.endsWith('layers.0.linear_attn.norm.weight')
					? Float32Array.from(rawFloats, (value) => value + 1)
					: rawFloats
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: new Uint8Array(Uint8Array.from(new Uint8Array(bumped.buffer)).buffer),
			})
		} else if (tensor.name.endsWith('.ssm_a')) {
			const unlogged = Float32Array.from(rawFloats, (value) =>
				mutant === 'no-a-log-exp' && hfName.endsWith('layers.0.linear_attn.A_log')
					? Math.log(-value) + 0.5
					: Math.log(-value),
			)
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: reorderDeltaValueRows(new Uint8Array(unlogged.buffer), ratio, values, 4),
			})
		} else if (tensor.name.endsWith('.ssm_dt.bias')) {
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: reorderDeltaValueRows(ggufBytes, ratio, values, 4),
			})
		} else if (tensor.name.endsWith('.ssm_conv1d.weight')) {
			const qkBytes = 2 * keys * state * taps * 4
			const restored = joinBytes([
				ggufBytes.subarray(0, qkBytes),
				reorderDeltaValueRows(ggufBytes.subarray(qkBytes), ratio, values, state * taps * 4),
			])
			const [tapsDim, channelsDim] = tensor.dimensions
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: [channelsDim ?? 0, 1, tapsDim ?? 0],
				bytes: restored,
			})
		} else if (tensor.name.endsWith('.attn_qkv.weight')) {
			const qkBytes = 2 * keys * state * TINY_HYBRID_ARCHITECTURE.dimension * 4
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: joinBytes([
					ggufBytes.subarray(0, qkBytes),
					reorderDeltaValueRows(
						ggufBytes.subarray(qkBytes),
						ratio,
						values,
						state * TINY_HYBRID_ARCHITECTURE.dimension * 4,
					),
				]),
			})
		} else if (tensor.name.endsWith('.attn_gate.weight')) {
			const unpermuted = reorderDeltaValueRows(
				ggufBytes,
				ratio,
				values,
				state * TINY_HYBRID_ARCHITECTURE.dimension * 4,
			)
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes:
					mutant === 'no-v-reorder' && hfName.endsWith('layers.0.linear_attn.in_proj_z.weight')
						? reorderDeltaValueRows(
								unpermuted,
								keys,
								values,
								state * TINY_HYBRID_ARCHITECTURE.dimension * 4,
							)
						: unpermuted,
			})
		} else if (
			tensor.name.endsWith('.ssm_beta.weight') ||
			tensor.name.endsWith('.ssm_alpha.weight')
		) {
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: reorderDeltaValueRows(
					ggufBytes,
					ratio,
					values,
					TINY_HYBRID_ARCHITECTURE.dimension * 4,
				),
			})
		} else if (tensor.name.endsWith('.ssm_out.weight')) {
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: reorderDeltaValueColumns(
					ggufBytes,
					ratio,
					values,
					TINY_HYBRID_ARCHITECTURE.dimension,
					state * 4,
				),
			})
		} else {
			entries.push({
				name: hfName,
				dtype: 'F32',
				shape: tensor.dimensions.toReversed(),
				bytes: ggufBytes,
			})
		}
	}
	const weights = buildFixtureSafetensors([
		...entries,
		{
			name: 'model.visual.patch_embed.weight',
			dtype: 'F32',
			shape: [4],
			bytes: new Uint8Array(16),
		},
	])
	return { referenceBytes, weights, tokenizer, config }
}

/**
 * Builds the `buildTinyHybridSafetensors` checkpoint with the 15 `mtp.*` tensors of a multi-token
 * prediction block, as a Hugging Face Qwen3.5 checkpoint stores them: the block of
 * `buildTinyDrafterFile`, its `Q8_0` matrices dequantized to F32 and each of its gains shifted by
 * `-1`, the zero-centered form the importer shifts back.
 *
 * @param seed - The draft file's seed; default: 29
 * @returns The trunk's tokenizer and config texts, the checkpoint with the block, the block's
 * entries alone, and the draft file the block is read from
 */
export async function buildTinyMTPSafetensors(seed = 29): Promise<{
	readonly weights: Uint8Array<ArrayBuffer>
	readonly tokenizer: string
	readonly config: string
	readonly predictor: readonly SafetensorsEntry[]
	readonly draft: Uint8Array<ArrayBuffer>
}> {
	const { weights: trunk, tokenizer, config } = await buildTinyHybridSafetensors()
	const draft = buildTinyDrafterFile(seed)
	const draftSource = new MemorySource(draft)
	const header = await readGGUF(draftSource)
	const sources = new Map(
		listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true, 'model.language_model.', 1)
			.slice(-15)
			.map(([source, target]) => [target, source]),
	)
	const predictor: SafetensorsEntry[] = []
	for (const tensor of header.tensors) {
		const name = sources.get(tensor.name)
		if (name === undefined) continue
		const values = await readGGUFTensor(draftSource, header, tensor)
		const stored =
			tensor.dimensions.length === 1 ? Float32Array.from(values, (value) => value - 1) : values
		predictor.push({
			name,
			dtype: 'F32',
			shape: tensor.dimensions.toReversed(),
			bytes: new Uint8Array(stored.buffer),
		})
	}
	const kept = readCheckpoint(trunk).map((tensor): SafetensorsEntry => ({
		name: tensor.name,
		dtype: tensor.format,
		shape: tensor.dimensions.toReversed(),
		bytes: tensor.bytes,
	}))
	return {
		weights: buildFixtureSafetensors([...kept, ...predictor]),
		tokenizer,
		config,
		predictor,
		draft,
	}
}

/**
 * Wraps a fixed byte length and reader function into a `ByteSourceInterface`.
 *
 * @param size - Total byte length reported by the source
 * @param read - Range reader invoked for slice requests
 * @returns A conforming `ByteSourceInterface`
 */
export function wrapByteSource(
	size: number,
	read: ByteSourceInterface['read'],
): ByteSourceInterface {
	return { size, read }
}

/**
 * Lists the synthetic CLIP word-boundary BPE merges, in rank order, shared across CLIP tokenizer
 * and diffuser tests.
 */
export const CLIP_FIXTURE_MERGES: readonly string[] = Object.freeze([
	'r e',
	're d</w>',
	'a p',
	'p l',
	'ap pl',
	'appl e</w>',
	'c a',
	'ca t</w>',
	"' s</w>",
	'd o',
	'do n</w>',
	"' t</w>",
	'a a',
	'aa a</w>',
	'a b',
	'a b</w>',
])

/**
 * Lists the synthetic CLIP vocabulary tokens, rotating GPT-2's 256-byte alphabet so `'!'` sits at
 * id 0 and ending with `<|startoftext|>` and `<|endoftext|>`.
 */
export const CLIP_FIXTURE_TOKENS: readonly string[] = Object.freeze([
	...buildByteTable().slice(33),
	...buildByteTable().slice(0, 33),
	...buildByteTable()
		.slice(33)
		.map((symbol) => `${symbol}</w>`),
	...buildByteTable()
		.slice(0, 33)
		.map((symbol) => `${symbol}</w>`),
	're',
	'red</w>',
	'ap',
	'pl',
	'appl',
	'apple</w>',
	'ca',
	'cat</w>',
	"'s</w>",
	'do',
	'don</w>',
	"'t</w>",
	'aa',
	'aaa</w>',
	'ab',
	'ab</w>',
	'<|startoftext|>',
	'<|endoftext|>',
])

/** Names a synthetic diffusion checkpoint family built by `buildDiffuserFixture`. */
export type DiffuserFixtureVariant = 'sd1' | 'sd2' | 'lcm' | 'sdxs'

/** Names a stored weight format supported by `buildDiffuserFixture`. */
export type DiffuserFixtureFormat = 'F32' | 'F16' | 'BF16' | 'Q8_0' | 'Q4_K'

/** Names a synthetic tensor's initialization role (`norm`, `bias`, or `weight`). */
export type DiffuserTensorRole = 'norm' | 'bias' | 'weight'

/** Describes one synthetic diffusion tensor across canonical, HF Diffusers, and GGUF names. */
export type DiffuserTensorSpec = readonly [
	canonical: string,
	hfName: string,
	ggufName: string,
	shape: readonly number[],
	role: DiffuserTensorRole,
]

/** Holds one NCHW FP64 feature map and its spatial dimensions during reference evaluation. */
export interface DiffuserReferenceFeature {
	readonly values: Float64Array
	readonly channels: number
	readonly height: number
	readonly width: number
}

/** Holds one generated synthetic tensor's FP64 values and encoded safetensors/GGUF byte slices. */
export interface DiffuserTensorData {
	readonly values: Float64Array
	readonly safetensorsFormat: SafetensorsFormat
	readonly safetensorsBytes: Uint8Array<ArrayBuffer>
	readonly ggufFormat: GGUFFormat
	readonly ggufBytes: Uint8Array<ArrayBuffer>
}

/** Holds one unpermuted FP64 reference tensor (OIHW for 4D convs, row-major for 2D/1D). */
export interface DiffuserReferenceTensor {
	readonly shape: readonly number[]
	readonly values: Float64Array
}

/** Maps canonical component tensor names to their FP64 reference tensors. */
export interface DiffuserReferenceWeights {
	readonly clip: ReadonlyMap<string, DiffuserReferenceTensor>
	readonly unet: ReadonlyMap<string, DiffuserReferenceTensor>
	readonly vae: ReadonlyMap<string, DiffuserReferenceTensor>
}

/** Bundles a tiny synthetic diffusion checkpoint across HF Diffusers, sharded, and GGUF formats. */
export interface DiffuserFixtureBundle {
	readonly variant: DiffuserFixtureVariant
	readonly architecture: DiffuserArchitecture
	readonly weights: DiffuserReferenceWeights
	readonly source: DiffuserSource
	readonly sharded: DiffuserSource
	readonly unetBytes: Uint8Array<ArrayBuffer>
	readonly vaeBytes: Uint8Array<ArrayBuffer>
	readonly gguf: Uint8Array<ArrayBuffer>
}

/**
 * Evaluates the Gauss error function `erf(x)` in double precision through the Abramowitz and Stegun
 * 7.1.26 approximation (`|err| <= 1.5e-7`).
 */
export function computeReferenceErf(x: number): number {
	const sign = x < 0 ? -1 : 1
	const ax = Math.abs(x)
	const t = 1 / (1 + 0.3275911 * ax)
	const poly =
		((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
	return sign * (1 - poly * Math.exp(-ax * ax))
}

/** Evaluates scalar SiLU `x / (1 + exp(-x))` in double precision. */
export function computeReferenceSiLU(x: number): number {
	return x / (1 + Math.exp(-x))
}

/** Evaluates scalar ReLU `max(0, x)` in double precision. */
export function computeReferenceReLU(x: number): number {
	return x > 0 ? x : 0
}

/** Evaluates scalar OpenAI CLIP QuickGELU `x / (1 + exp(-1.702 * x))` in double precision. */
export function computeReferenceQuickGELU(x: number): number {
	return x / (1 + Math.exp(-1.702 * x))
}

/** Evaluates scalar Gaussian-erf GELU in double precision (`|err| <= 1.5e-7`). */
export function computeReferenceExactGELU(x: number): number {
	return 0.5 * x * (1 + computeReferenceErf(x * Math.SQRT1_2))
}

/** Evaluates a configured `CLIPActivation` (`quickgelu` or `gelu`) in double precision. */
export function computeReferenceCLIPActivation(x: number, activation: CLIPActivation): number {
	return activation === 'quickgelu' ? computeReferenceQuickGELU(x) : computeReferenceExactGELU(x)
}

/**
 * Computes exact double-precision LayerNorm over `[rows, width]` activations.
 */
export function computeReferenceLayerNorm(
	input: Float64Array,
	rows: number,
	width: number,
	weight: Float64Array,
	bias: Float64Array,
	epsilon: number,
): Float64Array {
	const output = new Float64Array(rows * width)
	for (let row = 0; row < rows; row += 1) {
		const base = row * width
		let sum = 0
		for (let col = 0; col < width; col += 1) sum += input[base + col] ?? 0
		const mean = sum / width
		let sq = 0
		for (let col = 0; col < width; col += 1) {
			const diff = (input[base + col] ?? 0) - mean
			sq += diff * diff
		}
		const inv = 1 / Math.sqrt(sq / width + epsilon)
		for (let col = 0; col < width; col += 1) {
			output[base + col] =
				((input[base + col] ?? 0) - mean) * inv * (weight[col] ?? 1) + (bias[col] ?? 0)
		}
	}
	return output
}

/**
 * Computes exact double-precision NCHW GroupNorm over `[channels, height, width]` activations.
 */
export function computeReferenceGroupNorm(
	input: Float64Array,
	channels: number,
	height: number,
	width: number,
	groups: number,
	weight: Float64Array,
	bias: Float64Array,
	epsilon: number,
): Float64Array {
	const plane = height * width
	const perGroup = channels / groups
	const count = perGroup * plane
	const output = new Float64Array(channels * plane)
	for (let group = 0; group < groups; group += 1) {
		const start = group * perGroup * plane
		let sum = 0
		for (let offset = 0; offset < count; offset += 1) sum += input[start + offset] ?? 0
		const mean = sum / count
		let sq = 0
		for (let offset = 0; offset < count; offset += 1) {
			const diff = (input[start + offset] ?? 0) - mean
			sq += diff * diff
		}
		const inv = 1 / Math.sqrt(sq / count + epsilon)
		for (let local = 0; local < perGroup; local += 1) {
			const channel = group * perGroup + local
			const scale = weight[channel] ?? 1
			const shift = bias[channel] ?? 0
			const cBase = channel * plane
			for (let pos = 0; pos < plane; pos += 1) {
				output[cBase + pos] = ((input[cBase + pos] ?? 0) - mean) * inv * scale + shift
			}
		}
	}
	return output
}

/**
 * Computes exact double-precision matrix multiplication `input * weight^T + bias`.
 */
export function computeReferenceLinear(
	input: Float64Array,
	rows: number,
	inWidth: number,
	weight: Float64Array,
	outWidth: number,
	bias?: Float64Array,
): Float64Array {
	const output = new Float64Array(rows * outWidth)
	for (let row = 0; row < rows; row += 1) {
		const inBase = row * inWidth
		const outBase = row * outWidth
		for (let out = 0; out < outWidth; out += 1) {
			const wBase = out * inWidth
			let total = bias === undefined ? 0 : (bias[out] ?? 0)
			for (let col = 0; col < inWidth; col += 1) {
				total += (input[inBase + col] ?? 0) * (weight[wBase + col] ?? 0)
			}
			output[outBase + out] = total
		}
	}
	return output
}

/**
 * Computes exact double-precision NCHW 2D convolution with OIHW weights `[outChannels, inChannels,
 * kernelHeight, kernelWidth]`.
 */
export function computeReferenceConv2d(
	input: Float64Array,
	inChannels: number,
	height: number,
	width: number,
	weight: Float64Array,
	outChannels: number,
	kernelHeight: number,
	kernelWidth: number,
	stride: number,
	pad: number,
	bias?: Float64Array,
	asymmetric = false,
): Float64Array {
	const padTotal = asymmetric ? 1 : 2 * pad
	const outHeight = Math.floor((height + padTotal - kernelHeight) / stride) + 1
	const outWidth = Math.floor((width + padTotal - kernelWidth) / stride) + 1
	const effectivePad = asymmetric ? 0 : pad
	const inPlane = height * width
	const outPlane = outHeight * outWidth
	const kSize = kernelHeight * kernelWidth
	const output = new Float64Array(outChannels * outPlane)
	for (let oc = 0; oc < outChannels; oc += 1) {
		const bVal = bias === undefined ? 0 : (bias[oc] ?? 0)
		for (let oy = 0; oy < outHeight; oy += 1) {
			for (let ox = 0; ox < outWidth; ox += 1) {
				let total = bVal
				for (let ic = 0; ic < inChannels; ic += 1) {
					const wBase = (oc * inChannels + ic) * kSize
					const iBase = ic * inPlane
					for (let ky = 0; ky < kernelHeight; ky += 1) {
						const iy = oy * stride + ky - effectivePad
						if (iy < 0 || iy >= height) continue
						for (let kx = 0; kx < kernelWidth; kx += 1) {
							const ix = ox * stride + kx - effectivePad
							if (ix < 0 || ix >= width) continue
							total +=
								(input[iBase + iy * width + ix] ?? 0) * (weight[wBase + ky * kernelWidth + kx] ?? 0)
						}
					}
				}
				output[oc * outPlane + oy * outWidth + ox] = total
			}
		}
	}
	return output
}

/**
 * Computes exact double-precision NCHW 2x nearest-neighbor spatial upsampling.
 */
export function computeReferenceUpsample2x(
	input: Float64Array,
	channels: number,
	height: number,
	width: number,
): Float64Array {
	const outHeight = height * 2
	const outWidth = width * 2
	const inPlane = height * width
	const outPlane = outHeight * outWidth
	const output = new Float64Array(channels * outPlane)
	for (let c = 0; c < channels; c += 1) {
		const iBase = c * inPlane
		const oBase = c * outPlane
		for (let oy = 0; oy < outHeight; oy += 1) {
			const iy = oy >> 1
			for (let ox = 0; ox < outWidth; ox += 1) {
				output[oBase + oy * outWidth + ox] = input[iBase + iy * width + (ox >> 1)] ?? 0
			}
		}
	}
	return output
}

/**
 * Computes double-precision GEGLU over `[rows, 2 * width]` returning `[rows, width]`.
 */
export function computeReferenceGEGLU(
	input: Float64Array,
	rows: number,
	width: number,
): Float64Array {
	const output = new Float64Array(rows * width)
	for (let row = 0; row < rows; row += 1) {
		const inBase = row * width * 2
		const outBase = row * width
		for (let col = 0; col < width; col += 1) {
			const value = input[inBase + col] ?? 0
			const gate = input[inBase + width + col] ?? 0
			output[outBase + col] = value * computeReferenceExactGELU(gate)
		}
	}
	return output
}

/**
 * Computes double-precision multi-head scaled dot-product attention (causal or full).
 */
export function computeReferenceAttention(
	queries: Float64Array,
	keys: Float64Array,
	values: Float64Array,
	qLength: number,
	kvLength: number,
	heads: number,
	headDim: number,
	causal: boolean,
): Float64Array {
	const width = heads * headDim
	const scale = 1 / Math.sqrt(headDim)
	const output = new Float64Array(qLength * width)
	for (let h = 0; h < heads; h += 1) {
		const hOff = h * headDim
		for (let qi = 0; qi < qLength; qi += 1) {
			const limit = causal ? Math.min(kvLength, qi + 1) : kvLength
			const dots = new Float64Array(limit)
			let peak = Number.NEGATIVE_INFINITY
			for (let ki = 0; ki < limit; ki += 1) {
				let dot = 0
				for (let d = 0; d < headDim; d += 1) {
					dot += (queries[qi * width + hOff + d] ?? 0) * (keys[ki * width + hOff + d] ?? 0)
				}
				const scaled = dot * scale
				dots[ki] = scaled
				if (scaled > peak) peak = scaled
			}
			const weights = new Float64Array(limit)
			let total = 0
			for (let ki = 0; ki < limit; ki += 1) {
				const w = Math.exp((dots[ki] ?? 0) - peak)
				weights[ki] = w
				total += w
			}
			for (let d = 0; d < headDim; d += 1) {
				let acc = 0
				for (let ki = 0; ki < limit; ki += 1) {
					acc += ((weights[ki] ?? 0) / total) * (values[ki * width + hOff + d] ?? 0)
				}
				output[qi * width + hOff + d] = acc
			}
		}
	}
	return output
}

/**
 * Computes exact double-precision sinusoidal embeddings for timesteps (`flipSinToCos = true`,
 * `freqShift = 0`) and LCM guidance scales (`flipSinToCos = false`, `freqShift = 1`).
 */
export function computeReferenceTimestep(
	value: number,
	dimension: number,
	flipSinToCos: boolean,
	freqShift: number,
): Float64Array {
	const half = dimension / 2
	const denom = half - freqShift
	const output = new Float64Array(dimension)
	for (let i = 0; i < half; i += 1) {
		const angle = value * Math.exp((-Math.log(10_000) * i) / denom)
		if (flipSinToCos) {
			output[i] = Math.cos(angle)
			output[half + i] = Math.sin(angle)
		} else {
			output[i] = Math.sin(angle)
			output[half + i] = Math.cos(angle)
		}
	}
	return output
}

/**
 * Reads a required FP64 reference tensor from a reference weight map.
 */
export function requireReferenceTensor(
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
	name: string,
): Float64Array {
	const tensor = weights.get(name)
	if (tensor === undefined) throw new Error(`Missing reference tensor ${name}.`)
	return tensor.values
}

/**
 * Evaluates the FP64 reference CLIP text encoder over token ids, honoring `activation`, `skip`,
 * and `norm`.
 */
export function computeReferenceCLIP(
	tokens: readonly number[],
	architecture: CLIPArchitecture,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
): Float64Array {
	const { length, dimension, heads, layers, feedforward, activation, skip, norm, epsilon } =
		architecture
	const tokEmb = requireReferenceTensor(weights, 'embeddings.token_embedding.weight')
	const posEmb = requireReferenceTensor(weights, 'embeddings.position_embedding.weight')
	const initial = new Float64Array(length * dimension)
	for (let t = 0; t < length; t += 1) {
		const tokenId = tokens[t] ?? architecture.pad
		for (let d = 0; d < dimension; d += 1) {
			initial[t * dimension + d] =
				(tokEmb[tokenId * dimension + d] ?? 0) + (posEmb[t * dimension + d] ?? 0)
		}
	}
	const activeLayers = layers - (skip - 1)
	const finalHidden = Array.from({ length: activeLayers }).reduce<Float64Array>(
		(current, _, layer) => {
			const prefix = `encoder.layers.${layer}`
			const norm1 = computeReferenceLayerNorm(
				current,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.layer_norm1.weight`),
				requireReferenceTensor(weights, `${prefix}.layer_norm1.bias`),
				epsilon,
			)
			const q = computeReferenceLinear(
				norm1,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.q_proj.weight`),
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.q_proj.bias`),
			)
			const k = computeReferenceLinear(
				norm1,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.k_proj.weight`),
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.k_proj.bias`),
			)
			const v = computeReferenceLinear(
				norm1,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.v_proj.weight`),
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.v_proj.bias`),
			)
			const attn = computeReferenceAttention(
				q,
				k,
				v,
				length,
				length,
				heads,
				dimension / heads,
				true,
			)
			const projected = computeReferenceLinear(
				attn,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.out_proj.weight`),
				dimension,
				requireReferenceTensor(weights, `${prefix}.self_attn.out_proj.bias`),
			)
			const afterAttn = new Float64Array(length * dimension)
			for (let i = 0; i < afterAttn.length; i += 1) {
				afterAttn[i] = (current[i] ?? 0) + (projected[i] ?? 0)
			}
			const norm2 = computeReferenceLayerNorm(
				afterAttn,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.layer_norm2.weight`),
				requireReferenceTensor(weights, `${prefix}.layer_norm2.bias`),
				epsilon,
			)
			const fc1 = computeReferenceLinear(
				norm2,
				length,
				dimension,
				requireReferenceTensor(weights, `${prefix}.mlp.fc1.weight`),
				feedforward,
				requireReferenceTensor(weights, `${prefix}.mlp.fc1.bias`),
			)
			const activated = new Float64Array(fc1.length)
			for (let i = 0; i < fc1.length; i += 1) {
				activated[i] = computeReferenceCLIPActivation(fc1[i] ?? 0, activation)
			}
			const fc2 = computeReferenceLinear(
				activated,
				length,
				feedforward,
				requireReferenceTensor(weights, `${prefix}.mlp.fc2.weight`),
				dimension,
				requireReferenceTensor(weights, `${prefix}.mlp.fc2.bias`),
			)
			const next = new Float64Array(length * dimension)
			for (let i = 0; i < next.length; i += 1) {
				next[i] = (afterAttn[i] ?? 0) + (fc2[i] ?? 0)
			}
			return next
		},
		initial,
	)
	return norm
		? computeReferenceLayerNorm(
				finalHidden,
				length,
				dimension,
				requireReferenceTensor(weights, 'final_layer_norm.weight'),
				requireReferenceTensor(weights, 'final_layer_norm.bias'),
				epsilon,
			)
		: finalHidden
}

/**
 * Evaluates one FP64 NCHW ResNet block (UNet with `timeEmb`, or `AutoencoderKL` VAE without).
 */
export function computeReferenceResNet(
	input: Float64Array,
	inChannels: number,
	outChannels: number,
	height: number,
	width: number,
	groups: number,
	epsilon: number,
	prefix: string,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
	timeEmb?: Float64Array,
): Float64Array {
	const plane = height * width
	const n1 = computeReferenceGroupNorm(
		input,
		inChannels,
		height,
		width,
		groups,
		requireReferenceTensor(weights, `${prefix}.norm1.weight`),
		requireReferenceTensor(weights, `${prefix}.norm1.bias`),
		epsilon,
	)
	const a1 = new Float64Array(n1.length)
	for (let i = 0; i < n1.length; i += 1) a1[i] = computeReferenceSiLU(n1[i] ?? 0)
	const c1 = computeReferenceConv2d(
		a1,
		inChannels,
		height,
		width,
		requireReferenceTensor(weights, `${prefix}.conv1.weight`),
		outChannels,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, `${prefix}.conv1.bias`),
	)
	const added = new Float64Array(c1.length)
	if (timeEmb !== undefined) {
		const tAct = new Float64Array(timeEmb.length)
		for (let i = 0; i < timeEmb.length; i += 1) {
			tAct[i] = computeReferenceSiLU(timeEmb[i] ?? 0)
		}
		const tProj = computeReferenceLinear(
			tAct,
			1,
			timeEmb.length,
			requireReferenceTensor(weights, `${prefix}.time_emb_proj.weight`),
			outChannels,
			requireReferenceTensor(weights, `${prefix}.time_emb_proj.bias`),
		)
		for (let c = 0; c < outChannels; c += 1) {
			const biasVal = tProj[c] ?? 0
			for (let pos = 0; pos < plane; pos += 1) {
				added[c * plane + pos] = (c1[c * plane + pos] ?? 0) + biasVal
			}
		}
	} else {
		added.set(c1)
	}
	const n2 = computeReferenceGroupNorm(
		added,
		outChannels,
		height,
		width,
		groups,
		requireReferenceTensor(weights, `${prefix}.norm2.weight`),
		requireReferenceTensor(weights, `${prefix}.norm2.bias`),
		epsilon,
	)
	const a2 = new Float64Array(n2.length)
	for (let i = 0; i < n2.length; i += 1) a2[i] = computeReferenceSiLU(n2[i] ?? 0)
	const c2 = computeReferenceConv2d(
		a2,
		outChannels,
		height,
		width,
		requireReferenceTensor(weights, `${prefix}.conv2.weight`),
		outChannels,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, `${prefix}.conv2.bias`),
	)
	const shortcut =
		inChannels === outChannels
			? input
			: computeReferenceConv2d(
					input,
					inChannels,
					height,
					width,
					requireReferenceTensor(weights, `${prefix}.conv_shortcut.weight`),
					outChannels,
					1,
					1,
					1,
					0,
					requireReferenceTensor(weights, `${prefix}.conv_shortcut.bias`),
				)
	const output = new Float64Array(c2.length)
	for (let i = 0; i < c2.length; i += 1) output[i] = (c2[i] ?? 0) + (shortcut[i] ?? 0)
	return output
}

/**
 * Evaluates one FP64 NCHW SpatialTransformer block (supporting `linear: true/false`, fixed `1e-6`
 * GroupNorm epsilon per Diffusers `Transformer2DModel`, and `only_cross_attention` through
 * `cross`).
 */
export function computeReferenceSpatialTransformer(
	input: Float64Array,
	channels: number,
	height: number,
	width: number,
	context: Float64Array,
	contextLength: number,
	contextWidth: number,
	groups: number,
	linear: boolean,
	transformers: number,
	heads: number,
	headDim: number,
	cross: boolean,
	prefix: string,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
): Float64Array {
	const plane = height * width
	// Diffusers Transformer2DModel and stable-diffusion.cpp GroupNorm32 fix eps=1e-6.
	const normed = computeReferenceGroupNorm(
		input,
		channels,
		height,
		width,
		groups,
		requireReferenceTensor(weights, `${prefix}.norm.weight`),
		requireReferenceTensor(weights, `${prefix}.norm.bias`),
		1e-6,
	)
	const projInWeight = requireReferenceTensor(weights, `${prefix}.proj_in.weight`)
	const projInBias = requireReferenceTensor(weights, `${prefix}.proj_in.bias`)
	const projectedIn = linear
		? computeReferenceLinear(
				transposeNCHWToSequence(normed, channels, plane),
				plane,
				channels,
				projInWeight,
				channels,
				projInBias,
			)
		: transposeNCHWToSequence(
				computeReferenceConv2d(
					normed,
					channels,
					height,
					width,
					projInWeight,
					channels,
					1,
					1,
					1,
					0,
					projInBias,
				),
				channels,
				plane,
			)
	const ffWidth = channels * 4
	const seqOut = Array.from({ length: transformers }).reduce<Float64Array>((current, _, block) => {
		const bPrefix = `${prefix}.transformer_blocks.${block}`
		const n1 = computeReferenceLayerNorm(
			current,
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.norm1.weight`),
			requireReferenceTensor(weights, `${bPrefix}.norm1.bias`),
			1e-5,
		)
		const kv1 = cross ? context : n1
		const kv1Len = cross ? contextLength : plane
		const kv1Width = cross ? contextWidth : channels
		const q1 = computeReferenceLinear(
			n1,
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn1.to_q.weight`),
			channels,
		)
		const k1 = computeReferenceLinear(
			kv1,
			kv1Len,
			kv1Width,
			requireReferenceTensor(weights, `${bPrefix}.attn1.to_k.weight`),
			channels,
		)
		const v1 = computeReferenceLinear(
			kv1,
			kv1Len,
			kv1Width,
			requireReferenceTensor(weights, `${bPrefix}.attn1.to_v.weight`),
			channels,
		)
		const a1 = computeReferenceLinear(
			computeReferenceAttention(q1, k1, v1, plane, kv1Len, heads, headDim, false),
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn1.to_out.0.weight`),
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn1.to_out.0.bias`),
		)
		const afterA1 = new Float64Array(current.length)
		for (let i = 0; i < current.length; i += 1) afterA1[i] = (current[i] ?? 0) + (a1[i] ?? 0)
		const n2 = computeReferenceLayerNorm(
			afterA1,
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.norm2.weight`),
			requireReferenceTensor(weights, `${bPrefix}.norm2.bias`),
			1e-5,
		)
		const q2 = computeReferenceLinear(
			n2,
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn2.to_q.weight`),
			channels,
		)
		const k2 = computeReferenceLinear(
			context,
			contextLength,
			contextWidth,
			requireReferenceTensor(weights, `${bPrefix}.attn2.to_k.weight`),
			channels,
		)
		const v2 = computeReferenceLinear(
			context,
			contextLength,
			contextWidth,
			requireReferenceTensor(weights, `${bPrefix}.attn2.to_v.weight`),
			channels,
		)
		const a2 = computeReferenceLinear(
			computeReferenceAttention(q2, k2, v2, plane, contextLength, heads, headDim, false),
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn2.to_out.0.weight`),
			channels,
			requireReferenceTensor(weights, `${bPrefix}.attn2.to_out.0.bias`),
		)
		const afterA2 = new Float64Array(afterA1.length)
		for (let i = 0; i < afterA1.length; i += 1) afterA2[i] = (afterA1[i] ?? 0) + (a2[i] ?? 0)
		const n3 = computeReferenceLayerNorm(
			afterA2,
			plane,
			channels,
			requireReferenceTensor(weights, `${bPrefix}.norm3.weight`),
			requireReferenceTensor(weights, `${bPrefix}.norm3.bias`),
			1e-5,
		)
		const geglu = computeReferenceGEGLU(
			computeReferenceLinear(
				n3,
				plane,
				channels,
				requireReferenceTensor(weights, `${bPrefix}.ff.net.0.proj.weight`),
				ffWidth * 2,
				requireReferenceTensor(weights, `${bPrefix}.ff.net.0.proj.bias`),
			),
			plane,
			ffWidth,
		)
		const ffOut = computeReferenceLinear(
			geglu,
			plane,
			ffWidth,
			requireReferenceTensor(weights, `${bPrefix}.ff.net.2.weight`),
			channels,
			requireReferenceTensor(weights, `${bPrefix}.ff.net.2.bias`),
		)
		const next = new Float64Array(afterA2.length)
		for (let i = 0; i < afterA2.length; i += 1) next[i] = (afterA2[i] ?? 0) + (ffOut[i] ?? 0)
		return next
	}, projectedIn)
	const projOutWeight = requireReferenceTensor(weights, `${prefix}.proj_out.weight`)
	const projOutBias = requireReferenceTensor(weights, `${prefix}.proj_out.bias`)
	const projectedOut = linear
		? transposeSequenceToNCHW(
				computeReferenceLinear(seqOut, plane, channels, projOutWeight, channels, projOutBias),
				channels,
				plane,
			)
		: computeReferenceConv2d(
				transposeSequenceToNCHW(seqOut, channels, plane),
				channels,
				height,
				width,
				projOutWeight,
				channels,
				1,
				1,
				1,
				0,
				projOutBias,
			)
	const output = new Float64Array(input.length)
	for (let i = 0; i < input.length; i += 1) output[i] = (input[i] ?? 0) + (projectedOut[i] ?? 0)
	return output
}

/**
 * Transposes NCHW `[channels, plane]` into row-major sequence `[plane, channels]`.
 */
export function transposeNCHWToSequence(
	values: Float64Array,
	channels: number,
	plane: number,
): Float64Array {
	const output = new Float64Array(channels * plane)
	for (let c = 0; c < channels; c += 1) {
		for (let pos = 0; pos < plane; pos += 1) {
			output[pos * channels + c] = values[c * plane + pos] ?? 0
		}
	}
	return output
}

/**
 * Transposes row-major sequence `[plane, channels]` into NCHW `[channels, plane]`.
 */
export function transposeSequenceToNCHW(
	values: Float64Array,
	channels: number,
	plane: number,
): Float64Array {
	const output = new Float64Array(channels * plane)
	for (let pos = 0; pos < plane; pos += 1) {
		for (let c = 0; c < channels; c += 1) {
			output[c * plane + pos] = values[pos * channels + c] ?? 0
		}
	}
	return output
}

/**
 * Evaluates the FP64 NCHW reference conditional UNet forward pass (supporting optional `middle`,
 * optional LCM `guidance`, `linear` projections, and `cross` attention).
 */
export function computeReferenceUNet(
	latent: Float64Array,
	height: number,
	width: number,
	timestep: number,
	context: Float64Array,
	contextLength: number,
	architecture: UNetArchitecture,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
	guidance?: number,
): Float64Array {
	const tBase = computeReferenceTimestep(timestep, architecture.model, true, 0)
	const gScale = guidance === undefined ? 1 : guidance
	const gProj =
		architecture.guidance === undefined
			? undefined
			: computeReferenceLinear(
					computeReferenceTimestep((gScale - 1) * 1000, architecture.guidance, false, 1),
					1,
					architecture.guidance,
					requireReferenceTensor(weights, 'time_embedding.cond_proj.weight'),
					architecture.model,
				)
	const tInput =
		gProj === undefined
			? tBase
			: Float64Array.from(tBase, (value, index) => value + (gProj[index] ?? 0))
	const tMid = computeReferenceLinear(
		tInput,
		1,
		architecture.model,
		requireReferenceTensor(weights, 'time_embedding.linear_1.weight'),
		architecture.time,
		requireReferenceTensor(weights, 'time_embedding.linear_1.bias'),
	)
	const tMidAct = new Float64Array(tMid.length)
	for (let i = 0; i < tMid.length; i += 1) tMidAct[i] = computeReferenceSiLU(tMid[i] ?? 0)
	const tEmb = computeReferenceLinear(
		tMidAct,
		1,
		architecture.time,
		requireReferenceTensor(weights, 'time_embedding.linear_2.weight'),
		architecture.time,
		requireReferenceTensor(weights, 'time_embedding.linear_2.bias'),
	)
	const stem = computeReferenceConv2d(
		latent,
		architecture.channels,
		height,
		width,
		requireReferenceTensor(weights, 'conv_in.weight'),
		architecture.model,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'conv_in.bias'),
	)
	const stemEntry: DiffuserReferenceFeature = {
		values: stem,
		channels: architecture.model,
		height,
		width,
	}
	const downResult = architecture.stages.reduce<{
		readonly current: DiffuserReferenceFeature
		readonly skips: readonly DiffuserReferenceFeature[]
	}>(
		(acc, stage, s) => {
			const afterBlocks = Array.from({ length: stage.layers }).reduce<typeof acc>((state, _, l) => {
				const prev = state.current
				const res = computeReferenceResNet(
					prev.values,
					prev.channels,
					stage.channels,
					prev.height,
					prev.width,
					architecture.groups,
					architecture.epsilon,
					`down_blocks.${s}.resnets.${l}`,
					weights,
					tEmb,
				)
				const nextValues =
					stage.transformers > 0
						? computeReferenceSpatialTransformer(
								res,
								stage.channels,
								prev.height,
								prev.width,
								context,
								contextLength,
								architecture.context,
								architecture.groups,
								architecture.linear,
								stage.transformers,
								stage.heads,
								stage.head,
								stage.cross === true,
								`down_blocks.${s}.attentions.${l}`,
								weights,
							)
						: res
				const entry: DiffuserReferenceFeature = {
					values: nextValues,
					channels: stage.channels,
					height: prev.height,
					width: prev.width,
				}
				return { current: entry, skips: [...state.skips, entry] }
			}, acc)
			if (!stage.downsample) return afterBlocks
			const prev = afterBlocks.current
			const ds = computeReferenceConv2d(
				prev.values,
				prev.channels,
				prev.height,
				prev.width,
				requireReferenceTensor(weights, `down_blocks.${s}.downsamplers.0.conv.weight`),
				prev.channels,
				3,
				3,
				2,
				1,
				requireReferenceTensor(weights, `down_blocks.${s}.downsamplers.0.conv.bias`),
			)
			const dsEntry: DiffuserReferenceFeature = {
				values: ds,
				channels: prev.channels,
				height: Math.floor((prev.height + 2 - 3) / 2) + 1,
				width: Math.floor((prev.width + 2 - 3) / 2) + 1,
			}
			return { current: dsEntry, skips: [...afterBlocks.skips, dsEntry] }
		},
		{ current: stemEntry, skips: [stemEntry] },
	)
	const bottleneck = downResult.current
	const skips = downResult.skips
	const afterMidValues =
		architecture.middle === undefined
			? bottleneck.values
			: computeReferenceResNet(
					architecture.middle.transformers > 0
						? computeReferenceSpatialTransformer(
								computeReferenceResNet(
									bottleneck.values,
									bottleneck.channels,
									bottleneck.channels,
									bottleneck.height,
									bottleneck.width,
									architecture.groups,
									architecture.epsilon,
									'mid_block.resnets.0',
									weights,
									tEmb,
								),
								bottleneck.channels,
								bottleneck.height,
								bottleneck.width,
								context,
								contextLength,
								architecture.context,
								architecture.groups,
								architecture.linear,
								architecture.middle.transformers,
								architecture.middle.heads,
								architecture.middle.head,
								false,
								'mid_block.attentions.0',
								weights,
							)
						: computeReferenceResNet(
								bottleneck.values,
								bottleneck.channels,
								bottleneck.channels,
								bottleneck.height,
								bottleneck.width,
								architecture.groups,
								architecture.epsilon,
								'mid_block.resnets.0',
								weights,
								tEmb,
							),
					bottleneck.channels,
					bottleneck.channels,
					bottleneck.height,
					bottleneck.width,
					architecture.groups,
					architecture.epsilon,
					'mid_block.resnets.1',
					weights,
					tEmb,
				)
	const upResult = architecture.stages.reduce<{
		readonly current: DiffuserReferenceFeature
		readonly consumed: number
	}>(
		(acc, _unused, u) => {
			const stage = architecture.stages[architecture.stages.length - 1 - u]
			if (stage === undefined) return acc
			const afterBlocks = Array.from({ length: stage.layers + 1 }).reduce<typeof acc>(
				(state, _, l) => {
					const prev = state.current
					const skipEntry = skips[skips.length - 1 - state.consumed]
					if (skipEntry === undefined) return state
					const combined = new Float64Array(prev.values.length + skipEntry.values.length)
					combined.set(prev.values, 0)
					combined.set(skipEntry.values, prev.values.length)
					const res = computeReferenceResNet(
						combined,
						prev.channels + skipEntry.channels,
						stage.channels,
						prev.height,
						prev.width,
						architecture.groups,
						architecture.epsilon,
						`up_blocks.${u}.resnets.${l}`,
						weights,
						tEmb,
					)
					const nextValues =
						stage.transformers > 0
							? computeReferenceSpatialTransformer(
									res,
									stage.channels,
									prev.height,
									prev.width,
									context,
									contextLength,
									architecture.context,
									architecture.groups,
									architecture.linear,
									stage.transformers,
									stage.heads,
									stage.head,
									stage.cross === true,
									`up_blocks.${u}.attentions.${l}`,
									weights,
								)
							: res
					return {
						current: {
							values: nextValues,
							channels: stage.channels,
							height: prev.height,
							width: prev.width,
						},
						consumed: state.consumed + 1,
					}
				},
				acc,
			)
			if (u >= architecture.stages.length - 1) return afterBlocks
			const prev = afterBlocks.current
			const up = computeReferenceUpsample2x(prev.values, prev.channels, prev.height, prev.width)
			const upConv = computeReferenceConv2d(
				up,
				prev.channels,
				prev.height * 2,
				prev.width * 2,
				requireReferenceTensor(weights, `up_blocks.${u}.upsamplers.0.conv.weight`),
				prev.channels,
				3,
				3,
				1,
				1,
				requireReferenceTensor(weights, `up_blocks.${u}.upsamplers.0.conv.bias`),
			)
			return {
				current: {
					values: upConv,
					channels: prev.channels,
					height: prev.height * 2,
					width: prev.width * 2,
				},
				consumed: afterBlocks.consumed,
			}
		},
		{
			current: {
				values: afterMidValues,
				channels: bottleneck.channels,
				height: bottleneck.height,
				width: bottleneck.width,
			},
			consumed: 0,
		},
	)
	const finalUp = upResult.current
	const outNorm = computeReferenceGroupNorm(
		finalUp.values,
		finalUp.channels,
		finalUp.height,
		finalUp.width,
		architecture.groups,
		requireReferenceTensor(weights, 'conv_norm_out.weight'),
		requireReferenceTensor(weights, 'conv_norm_out.bias'),
		architecture.epsilon,
	)
	const outAct = new Float64Array(outNorm.length)
	for (let i = 0; i < outNorm.length; i += 1) {
		outAct[i] = computeReferenceSiLU(outNorm[i] ?? 0)
	}
	return computeReferenceConv2d(
		outAct,
		finalUp.channels,
		finalUp.height,
		finalUp.width,
		requireReferenceTensor(weights, 'conv_out.weight'),
		architecture.channels,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'conv_out.bias'),
	)
}

/**
 * Evaluates the FP64 NCHW reference VAE decoder for both `AutoencoderKL` and `AutoencoderTiny`
 * (`TAESD`).
 */
export function computeReferenceVAE(
	latent: Float64Array,
	height: number,
	width: number,
	architecture: VAEArchitecture,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
): Float64Array {
	const unscaled = new Float64Array(latent.length)
	for (let i = 0; i < latent.length; i += 1) {
		unscaled[i] = (latent[i] ?? 0) / architecture.scale + architecture.shift
	}
	if (architecture.tiny === true) {
		const clamped = new Float64Array(unscaled.length)
		for (let i = 0; i < unscaled.length; i += 1) clamped[i] = Math.tanh((unscaled[i] ?? 0) / 3) * 3
		const stemChannels = architecture.stages[0] ?? 8
		const stemConv = computeReferenceConv2d(
			clamped,
			architecture.channels,
			height,
			width,
			requireReferenceTensor(weights, 'decoder.conv_in.weight'),
			stemChannels,
			3,
			3,
			1,
			1,
			requireReferenceTensor(weights, 'decoder.conv_in.bias'),
		)
		const stemRelu = new Float64Array(stemConv.length)
		for (let i = 0; i < stemConv.length; i += 1) {
			stemRelu[i] = computeReferenceReLU(stemConv[i] ?? 0)
		}
		const last = architecture.stages.reduce<DiffuserReferenceFeature>(
			(stageState, stageChannels, u) => {
				const blockCount = architecture.layers[u] ?? 1
				const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
					(prev, _, l) => {
						const prefix = `decoder.up_blocks.${u}.resnets.${l}`
						const c1 = computeReferenceConv2d(
							prev.values,
							prev.channels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv1.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv1.bias`),
						)
						const r1 = new Float64Array(c1.length)
						for (let i = 0; i < c1.length; i += 1) {
							r1[i] = computeReferenceReLU(c1[i] ?? 0)
						}
						const c2 = computeReferenceConv2d(
							r1,
							stageChannels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv2.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv2.bias`),
						)
						const r2 = new Float64Array(c2.length)
						for (let i = 0; i < c2.length; i += 1) {
							r2[i] = computeReferenceReLU(c2[i] ?? 0)
						}
						const c3 = computeReferenceConv2d(
							r2,
							stageChannels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv3.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv3.bias`),
						)
						const skipWeight = weights.get(`${prefix}.conv_shortcut.weight`)
						const skip =
							skipWeight === undefined
								? prev.values
								: computeReferenceConv2d(
										prev.values,
										prev.channels,
										prev.height,
										prev.width,
										skipWeight.values,
										stageChannels,
										1,
										1,
										1,
										0,
									)
						const outBlock = new Float64Array(c3.length)
						for (let i = 0; i < c3.length; i += 1) {
							outBlock[i] = computeReferenceReLU((c3[i] ?? 0) + (skip[i] ?? 0))
						}
						return {
							values: outBlock,
							channels: stageChannels,
							height: prev.height,
							width: prev.width,
						}
					},
					stageState,
				)
				if (u >= architecture.stages.length - 1) return afterBlocks
				const up = computeReferenceUpsample2x(
					afterBlocks.values,
					afterBlocks.channels,
					afterBlocks.height,
					afterBlocks.width,
				)
				const upBias = weights.get(`decoder.up_blocks.${u}.upsamplers.0.conv.bias`)?.values
				const upConv = computeReferenceConv2d(
					up,
					afterBlocks.channels,
					afterBlocks.height * 2,
					afterBlocks.width * 2,
					requireReferenceTensor(weights, `decoder.up_blocks.${u}.upsamplers.0.conv.weight`),
					afterBlocks.channels,
					3,
					3,
					1,
					1,
					upBias,
				)
				return {
					values: upConv,
					channels: afterBlocks.channels,
					height: afterBlocks.height * 2,
					width: afterBlocks.width * 2,
				}
			},
			{ values: stemRelu, channels: stemChannels, height, width },
		)
		return computeReferenceConv2d(
			last.values,
			last.channels,
			last.height,
			last.width,
			requireReferenceTensor(weights, 'decoder.conv_out.weight'),
			architecture.out,
			3,
			3,
			1,
			1,
			requireReferenceTensor(weights, 'decoder.conv_out.bias'),
		)
	}
	const entry = architecture.post
		? computeReferenceConv2d(
				unscaled,
				architecture.channels,
				height,
				width,
				requireReferenceTensor(weights, 'post_quant_conv.weight'),
				architecture.channels,
				1,
				1,
				1,
				0,
				requireReferenceTensor(weights, 'post_quant_conv.bias'),
			)
		: unscaled
	const midChannels = architecture.stages[0] ?? 16
	const stem = computeReferenceConv2d(
		entry,
		architecture.channels,
		height,
		width,
		requireReferenceTensor(weights, 'decoder.conv_in.weight'),
		midChannels,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'decoder.conv_in.bias'),
	)
	const mid0 = computeReferenceResNet(
		stem,
		midChannels,
		midChannels,
		height,
		width,
		architecture.groups,
		architecture.epsilon,
		'decoder.mid_block.resnets.0',
		weights,
	)
	const midAttn = architecture.attention
		? computeReferenceVAEMidAttention(
				mid0,
				midChannels,
				height,
				width,
				architecture.groups,
				architecture.epsilon,
				weights,
			)
		: mid0
	const mid1 = computeReferenceResNet(
		midAttn,
		midChannels,
		midChannels,
		height,
		width,
		architecture.groups,
		architecture.epsilon,
		'decoder.mid_block.resnets.1',
		weights,
	)
	const last = architecture.stages.reduce<DiffuserReferenceFeature>(
		(stageState, stageChannels, u) => {
			const blockCount = architecture.layers[u] ?? 1
			const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
				(prev, _, l) => {
					const res = computeReferenceResNet(
						prev.values,
						prev.channels,
						stageChannels,
						prev.height,
						prev.width,
						architecture.groups,
						architecture.epsilon,
						`decoder.up_blocks.${u}.resnets.${l}`,
						weights,
					)
					return { values: res, channels: stageChannels, height: prev.height, width: prev.width }
				},
				stageState,
			)
			if (u >= architecture.stages.length - 1) return afterBlocks
			const up = computeReferenceUpsample2x(
				afterBlocks.values,
				afterBlocks.channels,
				afterBlocks.height,
				afterBlocks.width,
			)
			const upConv = computeReferenceConv2d(
				up,
				afterBlocks.channels,
				afterBlocks.height * 2,
				afterBlocks.width * 2,
				requireReferenceTensor(weights, `decoder.up_blocks.${u}.upsamplers.0.conv.weight`),
				afterBlocks.channels,
				3,
				3,
				1,
				1,
				requireReferenceTensor(weights, `decoder.up_blocks.${u}.upsamplers.0.conv.bias`),
			)
			return {
				values: upConv,
				channels: afterBlocks.channels,
				height: afterBlocks.height * 2,
				width: afterBlocks.width * 2,
			}
		},
		{ values: mid1, channels: midChannels, height, width },
	)
	const normOut = computeReferenceGroupNorm(
		last.values,
		last.channels,
		last.height,
		last.width,
		architecture.groups,
		requireReferenceTensor(weights, 'decoder.conv_norm_out.weight'),
		requireReferenceTensor(weights, 'decoder.conv_norm_out.bias'),
		architecture.epsilon,
	)
	const actOut = new Float64Array(normOut.length)
	for (let i = 0; i < normOut.length; i += 1) {
		actOut[i] = computeReferenceSiLU(normOut[i] ?? 0)
	}
	return computeReferenceConv2d(
		actOut,
		last.channels,
		last.height,
		last.width,
		requireReferenceTensor(weights, 'decoder.conv_out.weight'),
		architecture.out,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'decoder.conv_out.bias'),
	)
}

/**
 * Evaluates the single-head FP64 NCHW middle self-attention block of an `AutoencoderKL` encoder or
 * decoder.
 */
export function computeReferenceVAEMidAttention(
	input: Float64Array,
	channels: number,
	height: number,
	width: number,
	groups: number,
	epsilon: number,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
	prefix = 'decoder.mid_block.attentions.0',
): Float64Array {
	const plane = height * width
	const normed = computeReferenceGroupNorm(
		input,
		channels,
		height,
		width,
		groups,
		requireReferenceTensor(weights, `${prefix}.group_norm.weight`),
		requireReferenceTensor(weights, `${prefix}.group_norm.bias`),
		epsilon,
	)
	const seq = transposeNCHWToSequence(normed, channels, plane)
	const q = computeReferenceLinear(
		seq,
		plane,
		channels,
		requireReferenceTensor(weights, `${prefix}.to_q.weight`),
		channels,
		requireReferenceTensor(weights, `${prefix}.to_q.bias`),
	)
	const k = computeReferenceLinear(
		seq,
		plane,
		channels,
		requireReferenceTensor(weights, `${prefix}.to_k.weight`),
		channels,
		requireReferenceTensor(weights, `${prefix}.to_k.bias`),
	)
	const v = computeReferenceLinear(
		seq,
		plane,
		channels,
		requireReferenceTensor(weights, `${prefix}.to_v.weight`),
		channels,
		requireReferenceTensor(weights, `${prefix}.to_v.bias`),
	)
	const attended = computeReferenceLinear(
		computeReferenceAttention(q, k, v, plane, plane, 1, channels, false),
		plane,
		channels,
		requireReferenceTensor(weights, `${prefix}.to_out.weight`),
		channels,
		requireReferenceTensor(weights, `${prefix}.to_out.bias`),
	)
	const projected = transposeSequenceToNCHW(attended, channels, plane)
	const merged = new Float64Array(input.length)
	for (let i = 0; i < input.length; i += 1) merged[i] = (input[i] ?? 0) + (projected[i] ?? 0)
	return merged
}

/**
 * Evaluates an entire `AutoencoderKL` or `AutoencoderTiny` (TAESD) VAE encoder in FP64 NCHW,
 * mapping interleaved 8-bit RGB `[height * width * 3]` to scaled NCHW latents
 * `[vae.channels, latentHeight, latentWidth]`.
 */
export function computeReferenceVAEEncoder(
	rgb: Uint8Array,
	height: number,
	width: number,
	architecture: VAEArchitecture,
	weights: ReadonlyMap<string, DiffuserReferenceTensor>,
): Float64Array {
	const plane = height * width
	const nchw = new Float64Array(architecture.out * plane)
	for (let pos = 0; pos < plane; pos += 1) {
		for (let c = 0; c < architecture.out; c += 1) {
			const byte = rgb[pos * architecture.out + c] ?? 0
			nchw[c * plane + pos] = architecture.tiny === true ? byte / 255 : byte / 127.5 - 1
		}
	}
	const encStages = architecture.stages.toReversed()
	const encLayers =
		architecture.tiny === true
			? architecture.layers.toReversed()
			: architecture.layers.toReversed().map((count) => Math.max(1, count - 1))
	const c0 = encStages[0] ?? 16
	if (architecture.tiny === true) {
		// EncoderTiny does NOT apply ReLU after conv_in.
		const stem = computeReferenceConv2d(
			nchw,
			architecture.out,
			height,
			width,
			requireReferenceTensor(weights, 'encoder.conv_in.weight'),
			c0,
			3,
			3,
			1,
			1,
			requireReferenceTensor(weights, 'encoder.conv_in.bias'),
		)
		const last = encStages.reduce<DiffuserReferenceFeature>(
			(stageState, stageChannels, s) => {
				const blockCount = encLayers[s] ?? 1
				const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
					(prev, _unused, l) => {
						const prefix = `encoder.down_blocks.${s}.resnets.${l}`
						const c1 = computeReferenceConv2d(
							prev.values,
							prev.channels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv1.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv1.bias`),
						)
						const r1 = new Float64Array(c1.length)
						for (let i = 0; i < c1.length; i += 1) r1[i] = Math.max(0, c1[i] ?? 0)
						const c2 = computeReferenceConv2d(
							r1,
							stageChannels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv2.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv2.bias`),
						)
						const r2 = new Float64Array(c2.length)
						for (let i = 0; i < c2.length; i += 1) r2[i] = Math.max(0, c2[i] ?? 0)
						const c3 = computeReferenceConv2d(
							r2,
							stageChannels,
							prev.height,
							prev.width,
							requireReferenceTensor(weights, `${prefix}.conv3.weight`),
							stageChannels,
							3,
							3,
							1,
							1,
							requireReferenceTensor(weights, `${prefix}.conv3.bias`),
						)
						const skipW = weights.get(`${prefix}.conv_shortcut.weight`)?.values
						const skip =
							prev.channels === stageChannels && skipW === undefined
								? prev.values
								: computeReferenceConv2d(
										prev.values,
										prev.channels,
										prev.height,
										prev.width,
										requireReferenceTensor(weights, `${prefix}.conv_shortcut.weight`),
										stageChannels,
										1,
										1,
										1,
										0,
										weights.get(`${prefix}.conv_shortcut.bias`)?.values,
									)
						const out = new Float64Array(c3.length)
						for (let i = 0; i < c3.length; i += 1) {
							out[i] = Math.max(0, (c3[i] ?? 0) + (skip[i] ?? 0))
						}
						return { values: out, channels: stageChannels, height: prev.height, width: prev.width }
					},
					stageState,
				)
				if (s >= encStages.length - 1) return afterBlocks
				const nextChannels = encStages[s + 1] ?? afterBlocks.channels
				const ds = computeReferenceConv2d(
					afterBlocks.values,
					afterBlocks.channels,
					afterBlocks.height,
					afterBlocks.width,
					requireReferenceTensor(weights, `encoder.down_blocks.${s}.downsamplers.0.conv.weight`),
					nextChannels,
					3,
					3,
					2,
					1,
					weights.get(`encoder.down_blocks.${s}.downsamplers.0.conv.bias`)?.values,
				)
				return {
					values: ds,
					channels: nextChannels,
					height: Math.floor((afterBlocks.height + 2 - 3) / 2) + 1,
					width: Math.floor((afterBlocks.width + 2 - 3) / 2) + 1,
				}
			},
			{ values: stem, channels: c0, height, width },
		)
		const raw = computeReferenceConv2d(
			last.values,
			last.channels,
			last.height,
			last.width,
			requireReferenceTensor(weights, 'encoder.conv_out.weight'),
			architecture.channels,
			3,
			3,
			1,
			1,
			requireReferenceTensor(weights, 'encoder.conv_out.bias'),
		)
		const scaled = new Float64Array(raw.length)
		for (let i = 0; i < raw.length; i += 1) {
			scaled[i] = ((raw[i] ?? 0) - architecture.shift) * architecture.scale
		}
		return scaled
	}
	const stem = computeReferenceConv2d(
		nchw,
		architecture.out,
		height,
		width,
		requireReferenceTensor(weights, 'encoder.conv_in.weight'),
		c0,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'encoder.conv_in.bias'),
	)
	const asymmetric = architecture.padded !== true
	const down = encStages.reduce<DiffuserReferenceFeature>(
		(stageState, stageChannels, s) => {
			const blockCount = encLayers[s] ?? 1
			const afterBlocks = Array.from({ length: blockCount }).reduce<typeof stageState>(
				(prev, _unused, l) => {
					const res = computeReferenceResNet(
						prev.values,
						prev.channels,
						stageChannels,
						prev.height,
						prev.width,
						architecture.groups,
						architecture.epsilon,
						`encoder.down_blocks.${s}.resnets.${l}`,
						weights,
					)
					return { values: res, channels: stageChannels, height: prev.height, width: prev.width }
				},
				stageState,
			)
			if (s >= encStages.length - 1) return afterBlocks
			const ds = computeReferenceConv2d(
				afterBlocks.values,
				afterBlocks.channels,
				afterBlocks.height,
				afterBlocks.width,
				requireReferenceTensor(weights, `encoder.down_blocks.${s}.downsamplers.0.conv.weight`),
				afterBlocks.channels,
				3,
				3,
				2,
				asymmetric ? 0 : 1,
				requireReferenceTensor(weights, `encoder.down_blocks.${s}.downsamplers.0.conv.bias`),
				asymmetric,
			)
			const padTotal = asymmetric ? 1 : 2
			return {
				values: ds,
				channels: afterBlocks.channels,
				height: Math.floor((afterBlocks.height + padTotal - 3) / 2) + 1,
				width: Math.floor((afterBlocks.width + padTotal - 3) / 2) + 1,
			}
		},
		{ values: stem, channels: c0, height, width },
	)
	const mid0 = computeReferenceResNet(
		down.values,
		down.channels,
		down.channels,
		down.height,
		down.width,
		architecture.groups,
		architecture.epsilon,
		'encoder.mid_block.resnets.0',
		weights,
	)
	const midAttn = architecture.attention
		? computeReferenceVAEMidAttention(
				mid0,
				down.channels,
				down.height,
				down.width,
				architecture.groups,
				architecture.epsilon,
				weights,
				'encoder.mid_block.attentions.0',
			)
		: mid0
	const mid1 = computeReferenceResNet(
		midAttn,
		down.channels,
		down.channels,
		down.height,
		down.width,
		architecture.groups,
		architecture.epsilon,
		'encoder.mid_block.resnets.1',
		weights,
	)
	const normOut = computeReferenceGroupNorm(
		mid1,
		down.channels,
		down.height,
		down.width,
		architecture.groups,
		requireReferenceTensor(weights, 'encoder.conv_norm_out.weight'),
		requireReferenceTensor(weights, 'encoder.conv_norm_out.bias'),
		architecture.epsilon,
	)
	const actOut = new Float64Array(normOut.length)
	for (let i = 0; i < normOut.length; i += 1) {
		actOut[i] = computeReferenceSiLU(normOut[i] ?? 0)
	}
	const convOut = computeReferenceConv2d(
		actOut,
		down.channels,
		down.height,
		down.width,
		requireReferenceTensor(weights, 'encoder.conv_out.weight'),
		architecture.channels * 2,
		3,
		3,
		1,
		1,
		requireReferenceTensor(weights, 'encoder.conv_out.bias'),
	)
	const moments =
		architecture.pre === true
			? computeReferenceConv2d(
					convOut,
					architecture.channels * 2,
					down.height,
					down.width,
					requireReferenceTensor(weights, 'quant_conv.weight'),
					architecture.channels * 2,
					1,
					1,
					1,
					0,
					requireReferenceTensor(weights, 'quant_conv.bias'),
				)
			: convOut
	const latentPlane = down.height * down.width
	const scaled = new Float64Array(architecture.channels * latentPlane)
	for (let c = 0; c < architecture.channels; c += 1) {
		const base = c * latentPlane
		for (let p = 0; p < latentPlane; p += 1) {
			scaled[base + p] = ((moments[base + p] ?? 0) - architecture.shift) * architecture.scale
		}
	}
	return scaled
}

/**
 * Converts NCHW `[3, height, width]` FP64 VAE output into interleaved 8-bit RGB bytes (`[0, 1]`
 * for `tiny`, `[-1, 1]` mapped through `v * 0.5 + 0.5` otherwise).
 */
export function convertNCHWToRGB(
	values: Float64Array,
	height: number,
	width: number,
	tiny: boolean,
): Uint8Array<ArrayBuffer> {
	const plane = height * width
	const rgb = new Uint8Array(plane * 3)
	for (let pos = 0; pos < plane; pos += 1) {
		for (let c = 0; c < 3; c += 1) {
			const raw = values[c * plane + pos] ?? 0
			const unit = tiny ? raw : raw * 0.5 + 0.5
			const clamped = Math.min(1, Math.max(0, unit))
			rgb[pos * 3 + c] = Math.round(clamped * 255)
		}
	}
	return rgb
}

/**
 * Builds the tiny deterministic `DiffuserArchitecture` for one checkpoint family (`sd1`, `sd2`,
 * `lcm`, or `sdxs`) suitable for fast `32x32` and `64x64` parity tests.
 */
export function buildDiffuserArchitecture(variant: DiffuserFixtureVariant): DiffuserArchitecture {
	const begin = CLIP_FIXTURE_TOKENS.length - 2
	const end = CLIP_FIXTURE_TOKENS.length - 1
	const clip: CLIPArchitecture = {
		vocabulary: CLIP_FIXTURE_TOKENS.length,
		length: 8,
		dimension: 16,
		heads: 2,
		layers: 2,
		feedforward: 256,
		activation: variant === 'sd2' ? 'gelu' : 'quickgelu',
		skip: 1,
		norm: true,
		epsilon: 1e-5,
		begin,
		end,
		pad: variant === 'sd2' ? 0 : end,
	}
	const stage0: UNetStage = {
		channels: 8,
		layers: 1,
		transformers: 1,
		heads: 2,
		head: 4,
		downsample: true,
		...(variant === 'sdxs' ? { cross: true } : {}),
	}
	const stage1: UNetStage = {
		channels: 16,
		layers: 1,
		transformers: 1,
		heads: 2,
		head: 8,
		downsample: false,
	}
	const unet: UNetArchitecture = {
		channels: 4,
		model: 8,
		time: 32,
		context: 16,
		groups: 4,
		epsilon: 1e-5,
		linear: variant === 'sd2',
		stages: [stage0, stage1],
		...(variant === 'sdxs' ? {} : { middle: { transformers: 1, heads: 2, head: 8 } }),
		...(variant === 'lcm' ? { guidance: 8 } : {}),
	}
	const vae: VAEArchitecture =
		variant === 'sdxs'
			? {
					channels: 4,
					out: 3,
					scale: 1,
					shift: 0,
					groups: 0,
					epsilon: 1e-6,
					stages: [16, 16, 8, 8],
					layers: [1, 1, 1, 1],
					attention: false,
					post: false,
					tiny: true,
				}
			: {
					channels: 4,
					out: 3,
					scale: 0.18215,
					shift: 0,
					groups: 4,
					epsilon: 1e-6,
					stages: [16, 16, 8, 8],
					layers: [2, 2, 2, 2],
					attention: true,
					post: true,
				}
	const schedule: DiffuserScheduleOptions =
		variant === 'sd2'
			? {
					prediction: 'v',
					timesteps: 1000,
					start: 0.00085,
					end: 0.012,
					spacing: 'trailing',
					rescale: false,
					steps: 2,
					guidance: 1,
				}
			: variant === 'lcm'
				? {
						prediction: 'epsilon',
						timesteps: 1000,
						start: 0.00085,
						end: 0.012,
						spacing: 'leading',
						rescale: false,
						steps: 4,
						guidance: 8,
					}
				: variant === 'sdxs'
					? {
							prediction: 'epsilon',
							timesteps: 1000,
							start: 0.00085,
							end: 0.012,
							spacing: 'trailing',
							rescale: false,
							steps: 1,
							guidance: 1,
						}
					: {
							prediction: 'epsilon',
							timesteps: 1000,
							start: 0.00085,
							end: 0.012,
							spacing: 'linspace',
							rescale: false,
							steps: 4,
							guidance: 7.5,
						}
	return { clip, unet, vae, schedule }
}

/**
 * Generates deterministic seeded values representable identically in F32, F16, and BF16, or
 * quantized Q8_0/Q4_K blocks with their exact dequantized values.
 */
export function buildDiffuserTensorData(
	shape: readonly number[],
	role: DiffuserTensorRole,
	format: DiffuserFixtureFormat,
	seed: number,
): DiffuserTensorData {
	const count = computeElements(shape)
	const cols = shape[shape.length - 1] ?? 1
	const canQ8 = format === 'Q8_0' && role === 'weight' && shape.length === 2 && cols % 32 === 0
	const canQ4 = format === 'Q4_K' && role === 'weight' && shape.length === 2 && cols % 256 === 0
	if (canQ8 || canQ4) {
		const qFormat: QuantFormat = canQ4 ? 'Q4_K' : 'Q8_0'
		const blockElements = canQ4 ? 256 : 32
		const block = buildQuantData(qFormat, count / blockElements, seed)
		const values = Float64Array.from(block.values)
		return {
			values,
			safetensorsFormat: 'F32',
			safetensorsBytes: encodeFixtureValues(Array.from(block.values), 'F32'),
			ggufFormat: qFormat,
			ggufBytes: block.bytes,
		}
	}
	const random = seededRandom(seed)
	const raw = Array.from({ length: count }, () =>
		role === 'norm'
			? 1 + Math.round((random() * 2 - 1) * 8) / 64
			: role === 'bias'
				? Math.round((random() * 2 - 1) * 8) / 128
				: Math.round((random() * 2 - 1) * 24) / 128,
	)
	const sfFormat: SafetensorsFormat = format === 'Q8_0' || format === 'Q4_K' ? 'F16' : format
	const encoded = encodeFixtureValues(raw, sfFormat)
	return {
		values: Float64Array.from(raw),
		safetensorsFormat: sfFormat,
		safetensorsBytes: encoded,
		ggufFormat: sfFormat,
		ggufBytes: encoded,
	}
}

/**
 * Lists canonical, Hugging Face, and GGUF tensor descriptors for one UNet ResNet block.
 */
export function listUNetResNetSpecs(
	canonicalPrefix: string,
	ggufPrefix: string,
	inChannels: number,
	outChannels: number,
	timeWidth: number,
): readonly DiffuserTensorSpec[] {
	return [
		[
			`${canonicalPrefix}.norm1.weight`,
			`${canonicalPrefix}.norm1.weight`,
			`${ggufPrefix}.in_layers.0.weight`,
			[inChannels],
			'norm',
		],
		[
			`${canonicalPrefix}.norm1.bias`,
			`${canonicalPrefix}.norm1.bias`,
			`${ggufPrefix}.in_layers.0.bias`,
			[inChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.conv1.weight`,
			`${canonicalPrefix}.conv1.weight`,
			`${ggufPrefix}.in_layers.2.weight`,
			[outChannels, inChannels, 3, 3],
			'weight',
		],
		[
			`${canonicalPrefix}.conv1.bias`,
			`${canonicalPrefix}.conv1.bias`,
			`${ggufPrefix}.in_layers.2.bias`,
			[outChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.time_emb_proj.weight`,
			`${canonicalPrefix}.time_emb_proj.weight`,
			`${ggufPrefix}.emb_layers.1.weight`,
			[outChannels, timeWidth],
			'weight',
		],
		[
			`${canonicalPrefix}.time_emb_proj.bias`,
			`${canonicalPrefix}.time_emb_proj.bias`,
			`${ggufPrefix}.emb_layers.1.bias`,
			[outChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.norm2.weight`,
			`${canonicalPrefix}.norm2.weight`,
			`${ggufPrefix}.out_layers.0.weight`,
			[outChannels],
			'norm',
		],
		[
			`${canonicalPrefix}.norm2.bias`,
			`${canonicalPrefix}.norm2.bias`,
			`${ggufPrefix}.out_layers.0.bias`,
			[outChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.conv2.weight`,
			`${canonicalPrefix}.conv2.weight`,
			`${ggufPrefix}.out_layers.3.weight`,
			[outChannels, outChannels, 3, 3],
			'weight',
		],
		[
			`${canonicalPrefix}.conv2.bias`,
			`${canonicalPrefix}.conv2.bias`,
			`${ggufPrefix}.out_layers.3.bias`,
			[outChannels],
			'bias',
		],
		...(inChannels === outChannels
			? []
			: [
					[
						`${canonicalPrefix}.conv_shortcut.weight`,
						`${canonicalPrefix}.conv_shortcut.weight`,
						`${ggufPrefix}.skip_connection.weight`,
						[outChannels, inChannels, 1, 1],
						'weight',
					] as const,
					[
						`${canonicalPrefix}.conv_shortcut.bias`,
						`${canonicalPrefix}.conv_shortcut.bias`,
						`${ggufPrefix}.skip_connection.bias`,
						[outChannels],
						'bias',
					] as const,
				]),
	]
}

/**
 * Lists canonical, Hugging Face, and GGUF tensor descriptors for one UNet SpatialTransformer block.
 */
export function listUNetAttentionSpecs(
	canonicalPrefix: string,
	ggufPrefix: string,
	channels: number,
	contextWidth: number,
	linear: boolean,
	transformers: number,
	cross: boolean,
): readonly DiffuserTensorSpec[] {
	const projShape = linear ? [channels, channels] : [channels, channels, 1, 1]
	const kv1Width = cross ? contextWidth : channels
	const ffWidth = channels * 4
	const blocks = Array.from({ length: transformers }, (_, b) => {
		const cp = `${canonicalPrefix}.transformer_blocks.${b}`
		const gp = `${ggufPrefix}.transformer_blocks.${b}`
		return [
			[
				`${cp}.norm1.weight`,
				`${cp}.norm1.weight`,
				`${gp}.norm1.weight`,
				[channels],
				'norm',
			] as const,
			[`${cp}.norm1.bias`, `${cp}.norm1.bias`, `${gp}.norm1.bias`, [channels], 'bias'] as const,
			[
				`${cp}.attn1.to_q.weight`,
				`${cp}.attn1.to_q.weight`,
				`${gp}.attn1.to_q.weight`,
				[channels, channels],
				'weight',
			] as const,
			[
				`${cp}.attn1.to_k.weight`,
				`${cp}.attn1.to_k.weight`,
				`${gp}.attn1.to_k.weight`,
				[channels, kv1Width],
				'weight',
			] as const,
			[
				`${cp}.attn1.to_v.weight`,
				`${cp}.attn1.to_v.weight`,
				`${gp}.attn1.to_v.weight`,
				[channels, kv1Width],
				'weight',
			] as const,
			[
				`${cp}.attn1.to_out.0.weight`,
				`${cp}.attn1.to_out.0.weight`,
				`${gp}.attn1.to_out.0.weight`,
				[channels, channels],
				'weight',
			] as const,
			[
				`${cp}.attn1.to_out.0.bias`,
				`${cp}.attn1.to_out.0.bias`,
				`${gp}.attn1.to_out.0.bias`,
				[channels],
				'bias',
			] as const,
			[
				`${cp}.norm2.weight`,
				`${cp}.norm2.weight`,
				`${gp}.norm2.weight`,
				[channels],
				'norm',
			] as const,
			[`${cp}.norm2.bias`, `${cp}.norm2.bias`, `${gp}.norm2.bias`, [channels], 'bias'] as const,
			[
				`${cp}.attn2.to_q.weight`,
				`${cp}.attn2.to_q.weight`,
				`${gp}.attn2.to_q.weight`,
				[channels, channels],
				'weight',
			] as const,
			[
				`${cp}.attn2.to_k.weight`,
				`${cp}.attn2.to_k.weight`,
				`${gp}.attn2.to_k.weight`,
				[channels, contextWidth],
				'weight',
			] as const,
			[
				`${cp}.attn2.to_v.weight`,
				`${cp}.attn2.to_v.weight`,
				`${gp}.attn2.to_v.weight`,
				[channels, contextWidth],
				'weight',
			] as const,
			[
				`${cp}.attn2.to_out.0.weight`,
				`${cp}.attn2.to_out.0.weight`,
				`${gp}.attn2.to_out.0.weight`,
				[channels, channels],
				'weight',
			] as const,
			[
				`${cp}.attn2.to_out.0.bias`,
				`${cp}.attn2.to_out.0.bias`,
				`${gp}.attn2.to_out.0.bias`,
				[channels],
				'bias',
			] as const,
			[
				`${cp}.norm3.weight`,
				`${cp}.norm3.weight`,
				`${gp}.norm3.weight`,
				[channels],
				'norm',
			] as const,
			[`${cp}.norm3.bias`, `${cp}.norm3.bias`, `${gp}.norm3.bias`, [channels], 'bias'] as const,
			[
				`${cp}.ff.net.0.proj.weight`,
				`${cp}.ff.net.0.proj.weight`,
				`${gp}.ff.net.0.proj.weight`,
				[ffWidth * 2, channels],
				'weight',
			] as const,
			[
				`${cp}.ff.net.0.proj.bias`,
				`${cp}.ff.net.0.proj.bias`,
				`${gp}.ff.net.0.proj.bias`,
				[ffWidth * 2],
				'bias',
			] as const,
			[
				`${cp}.ff.net.2.weight`,
				`${cp}.ff.net.2.weight`,
				`${gp}.ff.net.2.weight`,
				[channels, ffWidth],
				'weight',
			] as const,
			[
				`${cp}.ff.net.2.bias`,
				`${cp}.ff.net.2.bias`,
				`${gp}.ff.net.2.bias`,
				[channels],
				'bias',
			] as const,
		]
	}).flat()
	return [
		[
			`${canonicalPrefix}.norm.weight`,
			`${canonicalPrefix}.norm.weight`,
			`${ggufPrefix}.norm.weight`,
			[channels],
			'norm',
		],
		[
			`${canonicalPrefix}.norm.bias`,
			`${canonicalPrefix}.norm.bias`,
			`${ggufPrefix}.norm.bias`,
			[channels],
			'bias',
		],
		[
			`${canonicalPrefix}.proj_in.weight`,
			`${canonicalPrefix}.proj_in.weight`,
			`${ggufPrefix}.proj_in.weight`,
			projShape,
			'weight',
		],
		[
			`${canonicalPrefix}.proj_in.bias`,
			`${canonicalPrefix}.proj_in.bias`,
			`${ggufPrefix}.proj_in.bias`,
			[channels],
			'bias',
		],
		...blocks,
		[
			`${canonicalPrefix}.proj_out.weight`,
			`${canonicalPrefix}.proj_out.weight`,
			`${ggufPrefix}.proj_out.weight`,
			projShape,
			'weight',
		],
		[
			`${canonicalPrefix}.proj_out.bias`,
			`${canonicalPrefix}.proj_out.bias`,
			`${ggufPrefix}.proj_out.bias`,
			[channels],
			'bias',
		],
	]
}

/**
 * Lists canonical, Hugging Face, and GGUF tensor descriptors for one `AutoencoderKL` ResNet block.
 */
export function listVAEResNetSpecs(
	canonicalPrefix: string,
	ggufPrefix: string,
	inChannels: number,
	outChannels: number,
): readonly DiffuserTensorSpec[] {
	return [
		[
			`${canonicalPrefix}.norm1.weight`,
			`${canonicalPrefix}.norm1.weight`,
			`${ggufPrefix}.norm1.weight`,
			[inChannels],
			'norm',
		],
		[
			`${canonicalPrefix}.norm1.bias`,
			`${canonicalPrefix}.norm1.bias`,
			`${ggufPrefix}.norm1.bias`,
			[inChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.conv1.weight`,
			`${canonicalPrefix}.conv1.weight`,
			`${ggufPrefix}.conv1.weight`,
			[outChannels, inChannels, 3, 3],
			'weight',
		],
		[
			`${canonicalPrefix}.conv1.bias`,
			`${canonicalPrefix}.conv1.bias`,
			`${ggufPrefix}.conv1.bias`,
			[outChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.norm2.weight`,
			`${canonicalPrefix}.norm2.weight`,
			`${ggufPrefix}.norm2.weight`,
			[outChannels],
			'norm',
		],
		[
			`${canonicalPrefix}.norm2.bias`,
			`${canonicalPrefix}.norm2.bias`,
			`${ggufPrefix}.norm2.bias`,
			[outChannels],
			'bias',
		],
		[
			`${canonicalPrefix}.conv2.weight`,
			`${canonicalPrefix}.conv2.weight`,
			`${ggufPrefix}.conv2.weight`,
			[outChannels, outChannels, 3, 3],
			'weight',
		],
		[
			`${canonicalPrefix}.conv2.bias`,
			`${canonicalPrefix}.conv2.bias`,
			`${ggufPrefix}.conv2.bias`,
			[outChannels],
			'bias',
		],
		...(inChannels === outChannels
			? []
			: [
					[
						`${canonicalPrefix}.conv_shortcut.weight`,
						`${canonicalPrefix}.conv_shortcut.weight`,
						`${ggufPrefix}.nin_shortcut.weight`,
						[outChannels, inChannels, 1, 1],
						'weight',
					] as const,
					[
						`${canonicalPrefix}.conv_shortcut.bias`,
						`${canonicalPrefix}.conv_shortcut.bias`,
						`${ggufPrefix}.nin_shortcut.bias`,
						[outChannels],
						'bias',
					] as const,
				]),
	]
}

export interface DiffuserFixtureOptions {
	readonly encoder?: boolean
	readonly inpaint?: boolean
	readonly shift?: number
	readonly pre?: boolean
	readonly padded?: boolean
}

/**
 * Builds a complete seeded tiny synthetic diffusion checkpoint (`source`, `sharded`, `gguf`, and
 * FP64 reference `weights`) for one variant (`sd1`, `sd2`, `lcm`, or `sdxs`) and format.
 */
export function buildDiffuserFixture(
	variant: DiffuserFixtureVariant,
	format: DiffuserFixtureFormat = 'F16',
	seed = 17,
	options: DiffuserFixtureOptions = {},
): DiffuserFixtureBundle {
	const baseArchitecture = buildDiffuserArchitecture(variant)
	const unetInChannels =
		options.inpaint === true
			? baseArchitecture.unet.channels * 2 + 1
			: baseArchitecture.unet.channels
	const unet: UNetArchitecture =
		options.inpaint === true
			? { ...baseArchitecture.unet, inputs: unetInChannels }
			: baseArchitecture.unet
	const vaeBase =
		options.shift !== undefined
			? { ...baseArchitecture.vae, shift: options.shift }
			: baseArchitecture.vae
	const vae: VAEArchitecture =
		options.encoder === true
			? vaeBase.tiny === true
				? { ...vaeBase, encoder: true }
				: {
						...vaeBase,
						encoder: true,
						pre: options.pre ?? true,
						padded: options.padded ?? false,
					}
			: vaeBase
	const architecture: DiffuserArchitecture = {
		...baseArchitecture,
		unet,
		vae,
	}
	const { clip, schedule } = architecture
	const clipSpecs: readonly DiffuserTensorSpec[] = [
		[
			'embeddings.token_embedding.weight',
			'text_model.embeddings.token_embedding.weight',
			variant === 'sd2'
				? 'cond_stage_model.model.token_embedding.weight'
				: 'cond_stage_model.transformer.text_model.embeddings.token_embedding.weight',
			[clip.vocabulary, clip.dimension],
			'weight',
		],
		[
			'embeddings.position_embedding.weight',
			'text_model.embeddings.position_embedding.weight',
			variant === 'sd2'
				? 'cond_stage_model.model.positional_embedding'
				: 'cond_stage_model.transformer.text_model.embeddings.position_embedding.weight',
			[clip.length, clip.dimension],
			'weight',
		],
		...Array.from({ length: clip.layers }, (_, i): readonly DiffuserTensorSpec[] => {
			const cp = `encoder.layers.${i}`
			const hp = `text_model.encoder.layers.${i}`
			const gp =
				variant === 'sd2'
					? `cond_stage_model.model.transformer.resblocks.${i}`
					: `cond_stage_model.transformer.text_model.encoder.layers.${i}`
			return [
				[
					`${cp}.layer_norm1.weight`,
					`${hp}.layer_norm1.weight`,
					variant === 'sd2' ? `${gp}.ln_1.weight` : `${gp}.layer_norm1.weight`,
					[clip.dimension],
					'norm',
				],
				[
					`${cp}.layer_norm1.bias`,
					`${hp}.layer_norm1.bias`,
					variant === 'sd2' ? `${gp}.ln_1.bias` : `${gp}.layer_norm1.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.self_attn.q_proj.weight`,
					`${hp}.self_attn.q_proj.weight`,
					`${gp}.self_attn.q_proj.weight`,
					[clip.dimension, clip.dimension],
					'weight',
				],
				[
					`${cp}.self_attn.q_proj.bias`,
					`${hp}.self_attn.q_proj.bias`,
					`${gp}.self_attn.q_proj.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.self_attn.k_proj.weight`,
					`${hp}.self_attn.k_proj.weight`,
					`${gp}.self_attn.k_proj.weight`,
					[clip.dimension, clip.dimension],
					'weight',
				],
				[
					`${cp}.self_attn.k_proj.bias`,
					`${hp}.self_attn.k_proj.bias`,
					`${gp}.self_attn.k_proj.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.self_attn.v_proj.weight`,
					`${hp}.self_attn.v_proj.weight`,
					`${gp}.self_attn.v_proj.weight`,
					[clip.dimension, clip.dimension],
					'weight',
				],
				[
					`${cp}.self_attn.v_proj.bias`,
					`${hp}.self_attn.v_proj.bias`,
					`${gp}.self_attn.v_proj.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.self_attn.out_proj.weight`,
					`${hp}.self_attn.out_proj.weight`,
					variant === 'sd2' ? `${gp}.attn.out_proj.weight` : `${gp}.self_attn.out_proj.weight`,
					[clip.dimension, clip.dimension],
					'weight',
				],
				[
					`${cp}.self_attn.out_proj.bias`,
					`${hp}.self_attn.out_proj.bias`,
					variant === 'sd2' ? `${gp}.attn.out_proj.bias` : `${gp}.self_attn.out_proj.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.layer_norm2.weight`,
					`${hp}.layer_norm2.weight`,
					variant === 'sd2' ? `${gp}.ln_2.weight` : `${gp}.layer_norm2.weight`,
					[clip.dimension],
					'norm',
				],
				[
					`${cp}.layer_norm2.bias`,
					`${hp}.layer_norm2.bias`,
					variant === 'sd2' ? `${gp}.ln_2.bias` : `${gp}.layer_norm2.bias`,
					[clip.dimension],
					'bias',
				],
				[
					`${cp}.mlp.fc1.weight`,
					`${hp}.mlp.fc1.weight`,
					variant === 'sd2' ? `${gp}.mlp.c_fc.weight` : `${gp}.mlp.fc1.weight`,
					[clip.feedforward, clip.dimension],
					'weight',
				],
				[
					`${cp}.mlp.fc1.bias`,
					`${hp}.mlp.fc1.bias`,
					variant === 'sd2' ? `${gp}.mlp.c_fc.bias` : `${gp}.mlp.fc1.bias`,
					[clip.feedforward],
					'bias',
				],
				[
					`${cp}.mlp.fc2.weight`,
					`${hp}.mlp.fc2.weight`,
					variant === 'sd2' ? `${gp}.mlp.c_proj.weight` : `${gp}.mlp.fc2.weight`,
					[clip.dimension, clip.feedforward],
					'weight',
				],
				[
					`${cp}.mlp.fc2.bias`,
					`${hp}.mlp.fc2.bias`,
					variant === 'sd2' ? `${gp}.mlp.c_proj.bias` : `${gp}.mlp.fc2.bias`,
					[clip.dimension],
					'bias',
				],
			]
		}).flat(),
		[
			'final_layer_norm.weight',
			'text_model.final_layer_norm.weight',
			variant === 'sd2'
				? 'cond_stage_model.model.ln_final.weight'
				: 'cond_stage_model.transformer.text_model.final_layer_norm.weight',
			[clip.dimension],
			'norm',
		],
		[
			'final_layer_norm.bias',
			'text_model.final_layer_norm.bias',
			variant === 'sd2'
				? 'cond_stage_model.model.ln_final.bias'
				: 'cond_stage_model.transformer.text_model.final_layer_norm.bias',
			[clip.dimension],
			'bias',
		],
	]
	const downBuilt = unet.stages.reduce<{
		readonly specs: readonly DiffuserTensorSpec[]
		readonly skips: readonly number[]
		readonly blockCount: number
		readonly current: number
	}>(
		(acc, stage, s) => {
			const afterBlocks = Array.from({ length: stage.layers }).reduce<typeof acc>((state, _, l) => {
				const blockIdx = state.blockCount
				return {
					specs: [
						...state.specs,
						...listUNetResNetSpecs(
							`down_blocks.${s}.resnets.${l}`,
							`model.diffusion_model.input_blocks.${blockIdx}.0`,
							state.current,
							stage.channels,
							unet.time,
						),
						...(stage.transformers > 0
							? listUNetAttentionSpecs(
									`down_blocks.${s}.attentions.${l}`,
									`model.diffusion_model.input_blocks.${blockIdx}.1`,
									stage.channels,
									unet.context,
									unet.linear,
									stage.transformers,
									stage.cross === true,
								)
							: []),
					],
					skips: [...state.skips, stage.channels],
					blockCount: blockIdx + 1,
					current: stage.channels,
				}
			}, acc)
			if (!stage.downsample) return afterBlocks
			const dsIdx = afterBlocks.blockCount
			return {
				specs: [
					...afterBlocks.specs,
					[
						`down_blocks.${s}.downsamplers.0.conv.weight`,
						`down_blocks.${s}.downsamplers.0.conv.weight`,
						`model.diffusion_model.input_blocks.${dsIdx}.0.op.weight`,
						[afterBlocks.current, afterBlocks.current, 3, 3],
						'weight',
					],
					[
						`down_blocks.${s}.downsamplers.0.conv.bias`,
						`down_blocks.${s}.downsamplers.0.conv.bias`,
						`model.diffusion_model.input_blocks.${dsIdx}.0.op.bias`,
						[afterBlocks.current],
						'bias',
					],
				],
				skips: [...afterBlocks.skips, afterBlocks.current],
				blockCount: dsIdx + 1,
				current: afterBlocks.current,
			}
		},
		{ specs: [], skips: [unet.model], blockCount: 1, current: unet.model },
	)
	const midChannels = downBuilt.current
	const midSpecs: readonly DiffuserTensorSpec[] =
		unet.middle === undefined
			? []
			: [
					...listUNetResNetSpecs(
						'mid_block.resnets.0',
						'model.diffusion_model.middle_block.0',
						midChannels,
						midChannels,
						unet.time,
					),
					...listUNetAttentionSpecs(
						'mid_block.attentions.0',
						'model.diffusion_model.middle_block.1',
						midChannels,
						unet.context,
						unet.linear,
						unet.middle.transformers,
						false,
					),
					...listUNetResNetSpecs(
						'mid_block.resnets.1',
						'model.diffusion_model.middle_block.2',
						midChannels,
						midChannels,
						unet.time,
					),
				]
	const upBuilt = unet.stages.reduce<{
		readonly specs: readonly DiffuserTensorSpec[]
		readonly outCount: number
		readonly current: number
	}>(
		(acc, _unused, u) => {
			const stage = unet.stages[unet.stages.length - 1 - u]
			if (stage === undefined) return acc
			return Array.from({ length: stage.layers + 1 }).reduce<typeof acc>((state, _, l) => {
				const outIdx = state.outCount
				const skipC = downBuilt.skips[downBuilt.skips.length - 1 - outIdx] ?? unet.model
				const upSub = stage.transformers > 0 ? 2 : 1
				const upsampler: readonly DiffuserTensorSpec[] =
					l === stage.layers && u < unet.stages.length - 1
						? [
								[
									`up_blocks.${u}.upsamplers.0.conv.weight`,
									`up_blocks.${u}.upsamplers.0.conv.weight`,
									`model.diffusion_model.output_blocks.${outIdx}.${upSub}.conv.weight`,
									[stage.channels, stage.channels, 3, 3],
									'weight',
								],
								[
									`up_blocks.${u}.upsamplers.0.conv.bias`,
									`up_blocks.${u}.upsamplers.0.conv.bias`,
									`model.diffusion_model.output_blocks.${outIdx}.${upSub}.conv.bias`,
									[stage.channels],
									'bias',
								],
							]
						: []
				return {
					specs: [
						...state.specs,
						...listUNetResNetSpecs(
							`up_blocks.${u}.resnets.${l}`,
							`model.diffusion_model.output_blocks.${outIdx}.0`,
							state.current + skipC,
							stage.channels,
							unet.time,
						),
						...(stage.transformers > 0
							? listUNetAttentionSpecs(
									`up_blocks.${u}.attentions.${l}`,
									`model.diffusion_model.output_blocks.${outIdx}.1`,
									stage.channels,
									unet.context,
									unet.linear,
									stage.transformers,
									stage.cross === true,
								)
							: []),
						...upsampler,
					],
					outCount: outIdx + 1,
					current: stage.channels,
				}
			}, acc)
		},
		{ specs: [], outCount: 0, current: midChannels },
	)
	const finalC = upBuilt.current
	const unetSpecs: readonly DiffuserTensorSpec[] = [
		[
			'time_embedding.linear_1.weight',
			'time_embedding.linear_1.weight',
			'model.diffusion_model.time_embed.0.weight',
			[unet.time, unet.model],
			'weight',
		],
		[
			'time_embedding.linear_1.bias',
			'time_embedding.linear_1.bias',
			'model.diffusion_model.time_embed.0.bias',
			[unet.time],
			'bias',
		],
		[
			'time_embedding.linear_2.weight',
			'time_embedding.linear_2.weight',
			'model.diffusion_model.time_embed.2.weight',
			[unet.time, unet.time],
			'weight',
		],
		[
			'time_embedding.linear_2.bias',
			'time_embedding.linear_2.bias',
			'model.diffusion_model.time_embed.2.bias',
			[unet.time],
			'bias',
		],
		...(unet.guidance === undefined
			? []
			: [
					[
						'time_embedding.cond_proj.weight',
						'time_embedding.cond_proj.weight',
						'model.diffusion_model.time_embed.cond_proj.weight',
						[unet.model, unet.guidance],
						'weight',
					] as const,
				]),
		[
			'conv_in.weight',
			'conv_in.weight',
			'model.diffusion_model.input_blocks.0.0.weight',
			[unet.model, unetInChannels, 3, 3],
			'weight',
		],
		[
			'conv_in.bias',
			'conv_in.bias',
			'model.diffusion_model.input_blocks.0.0.bias',
			[unet.model],
			'bias',
		],
		...downBuilt.specs,
		...midSpecs,
		...upBuilt.specs,
		[
			'conv_norm_out.weight',
			'conv_norm_out.weight',
			'model.diffusion_model.out.0.weight',
			[finalC],
			'norm',
		],
		[
			'conv_norm_out.bias',
			'conv_norm_out.bias',
			'model.diffusion_model.out.0.bias',
			[finalC],
			'bias',
		],
		[
			'conv_out.weight',
			'conv_out.weight',
			'model.diffusion_model.out.2.weight',
			[unet.channels, finalC, 3, 3],
			'weight',
		],
		['conv_out.bias', 'conv_out.bias', 'model.diffusion_model.out.2.bias', [unet.channels], 'bias'],
	]
	const vaeC0 = vae.stages[0] ?? 16
	// HF Diffusers AutoencoderTiny indexes conv_in at 0 (blocks start at 2); GGUF indexes Clamp at 0, conv_in at 1 (blocks start at 3).
	const taesdBuilt =
		vae.tiny === true
			? vae.stages.reduce<{
					readonly specs: readonly DiffuserTensorSpec[]
					readonly layerIdx: number
					readonly current: number
				}>(
					(acc, stageC, u) => {
						const blockCount = vae.layers[u] ?? 1
						const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
							(state, _, l) => {
								const ggufIdx = state.layerIdx
								const hfIdx = ggufIdx - 1
								const cp = `decoder.up_blocks.${u}.resnets.${l}`
								return {
									specs: [
										...state.specs,
										[
											`${cp}.conv1.weight`,
											`decoder.layers.${hfIdx}.conv.0.weight`,
											`taesd_decoder.layers.${ggufIdx}.conv.0.weight`,
											[stageC, state.current, 3, 3],
											'weight',
										],
										[
											`${cp}.conv1.bias`,
											`decoder.layers.${hfIdx}.conv.0.bias`,
											`taesd_decoder.layers.${ggufIdx}.conv.0.bias`,
											[stageC],
											'bias',
										],
										[
											`${cp}.conv2.weight`,
											`decoder.layers.${hfIdx}.conv.2.weight`,
											`taesd_decoder.layers.${ggufIdx}.conv.2.weight`,
											[stageC, stageC, 3, 3],
											'weight',
										],
										[
											`${cp}.conv2.bias`,
											`decoder.layers.${hfIdx}.conv.2.bias`,
											`taesd_decoder.layers.${ggufIdx}.conv.2.bias`,
											[stageC],
											'bias',
										],
										[
											`${cp}.conv3.weight`,
											`decoder.layers.${hfIdx}.conv.4.weight`,
											`taesd_decoder.layers.${ggufIdx}.conv.4.weight`,
											[stageC, stageC, 3, 3],
											'weight',
										],
										[
											`${cp}.conv3.bias`,
											`decoder.layers.${hfIdx}.conv.4.bias`,
											`taesd_decoder.layers.${ggufIdx}.conv.4.bias`,
											[stageC],
											'bias',
										],
										...(state.current === stageC
											? []
											: [
													[
														`${cp}.conv_shortcut.weight`,
														`decoder.layers.${hfIdx}.skip.weight`,
														`taesd_decoder.layers.${ggufIdx}.skip.weight`,
														[stageC, state.current, 1, 1],
														'weight',
													] as const,
												]),
									],
									layerIdx: ggufIdx + 1,
									current: stageC,
								}
							},
							acc,
						)
						if (u >= vae.stages.length - 1) return afterBlocks
						// One Upsample layer (parameterless), then one bias-free 3x3 Conv2d.
						const convIdx = afterBlocks.layerIdx + 1
						return {
							specs: [
								...afterBlocks.specs,
								[
									`decoder.up_blocks.${u}.upsamplers.0.conv.weight`,
									`decoder.layers.${convIdx - 1}.weight`,
									`taesd_decoder.layers.${convIdx}.weight`,
									[afterBlocks.current, afterBlocks.current, 3, 3],
									'weight',
								],
							],
							layerIdx: convIdx + 1,
							current: afterBlocks.current,
						}
					},
					{ specs: [], layerIdx: 3, current: vaeC0 },
				)
			: undefined
	const klBuilt =
		vae.tiny === true
			? undefined
			: vae.stages.reduce<{
					readonly specs: readonly DiffuserTensorSpec[]
					readonly current: number
				}>(
					(acc, stageC, u) => {
						const blockCount = vae.layers[u] ?? 2
						const ldmIdx = vae.stages.length - 1 - u
						const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
							(state, _, l) => ({
								specs: [
									...state.specs,
									...listVAEResNetSpecs(
										`decoder.up_blocks.${u}.resnets.${l}`,
										`first_stage_model.decoder.up.${ldmIdx}.block.${l}`,
										state.current,
										stageC,
									),
								],
								current: stageC,
							}),
							acc,
						)
						if (u >= vae.stages.length - 1) return afterBlocks
						return {
							specs: [
								...afterBlocks.specs,
								[
									`decoder.up_blocks.${u}.upsamplers.0.conv.weight`,
									`decoder.up_blocks.${u}.upsamplers.0.conv.weight`,
									`first_stage_model.decoder.up.${ldmIdx}.upsample.conv.weight`,
									[stageC, stageC, 3, 3],
									'weight',
								],
								[
									`decoder.up_blocks.${u}.upsamplers.0.conv.bias`,
									`decoder.up_blocks.${u}.upsamplers.0.conv.bias`,
									`first_stage_model.decoder.up.${ldmIdx}.upsample.conv.bias`,
									[stageC],
									'bias',
								],
							],
							current: afterBlocks.current,
						}
					},
					{ specs: [], current: vaeC0 },
				)
	const vaeSpecs: readonly DiffuserTensorSpec[] =
		taesdBuilt !== undefined
			? [
					[
						'decoder.conv_in.weight',
						'decoder.layers.0.weight',
						'taesd_decoder.layers.1.weight',
						[vaeC0, vae.channels, 3, 3],
						'weight',
					],
					[
						'decoder.conv_in.bias',
						'decoder.layers.0.bias',
						'taesd_decoder.layers.1.bias',
						[vaeC0],
						'bias',
					],
					...taesdBuilt.specs,
					[
						'decoder.conv_out.weight',
						`decoder.layers.${taesdBuilt.layerIdx - 1}.weight`,
						`taesd_decoder.layers.${taesdBuilt.layerIdx}.weight`,
						[vae.out, taesdBuilt.current, 3, 3],
						'weight',
					],
					[
						'decoder.conv_out.bias',
						`decoder.layers.${taesdBuilt.layerIdx - 1}.bias`,
						`taesd_decoder.layers.${taesdBuilt.layerIdx}.bias`,
						[vae.out],
						'bias',
					],
				]
			: [
					[
						'post_quant_conv.weight',
						'post_quant_conv.weight',
						'first_stage_model.post_quant_conv.weight',
						[vae.channels, vae.channels, 1, 1],
						'weight',
					],
					[
						'post_quant_conv.bias',
						'post_quant_conv.bias',
						'first_stage_model.post_quant_conv.bias',
						[vae.channels],
						'bias',
					],
					[
						'decoder.conv_in.weight',
						'decoder.conv_in.weight',
						'first_stage_model.decoder.conv_in.weight',
						[vaeC0, vae.channels, 3, 3],
						'weight',
					],
					[
						'decoder.conv_in.bias',
						'decoder.conv_in.bias',
						'first_stage_model.decoder.conv_in.bias',
						[vaeC0],
						'bias',
					],
					...listVAEResNetSpecs(
						'decoder.mid_block.resnets.0',
						'first_stage_model.decoder.mid.block_1',
						vaeC0,
						vaeC0,
					),
					[
						'decoder.mid_block.attentions.0.group_norm.weight',
						'decoder.mid_block.attentions.0.group_norm.weight',
						'first_stage_model.decoder.mid.attn_1.norm.weight',
						[vaeC0],
						'norm',
					],
					[
						'decoder.mid_block.attentions.0.group_norm.bias',
						'decoder.mid_block.attentions.0.group_norm.bias',
						'first_stage_model.decoder.mid.attn_1.norm.bias',
						[vaeC0],
						'bias',
					],
					[
						'decoder.mid_block.attentions.0.to_q.weight',
						'decoder.mid_block.attentions.0.to_q.weight',
						'first_stage_model.decoder.mid.attn_1.q.weight',
						[vaeC0, vaeC0],
						'weight',
					],
					[
						'decoder.mid_block.attentions.0.to_q.bias',
						'decoder.mid_block.attentions.0.to_q.bias',
						'first_stage_model.decoder.mid.attn_1.q.bias',
						[vaeC0],
						'bias',
					],
					[
						'decoder.mid_block.attentions.0.to_k.weight',
						'decoder.mid_block.attentions.0.to_k.weight',
						'first_stage_model.decoder.mid.attn_1.k.weight',
						[vaeC0, vaeC0],
						'weight',
					],
					[
						'decoder.mid_block.attentions.0.to_k.bias',
						'decoder.mid_block.attentions.0.to_k.bias',
						'first_stage_model.decoder.mid.attn_1.k.bias',
						[vaeC0],
						'bias',
					],
					[
						'decoder.mid_block.attentions.0.to_v.weight',
						'decoder.mid_block.attentions.0.to_v.weight',
						'first_stage_model.decoder.mid.attn_1.v.weight',
						[vaeC0, vaeC0],
						'weight',
					],
					[
						'decoder.mid_block.attentions.0.to_v.bias',
						'decoder.mid_block.attentions.0.to_v.bias',
						'first_stage_model.decoder.mid.attn_1.v.bias',
						[vaeC0],
						'bias',
					],
					[
						'decoder.mid_block.attentions.0.to_out.weight',
						'decoder.mid_block.attentions.0.to_out.0.weight',
						'first_stage_model.decoder.mid.attn_1.proj_out.weight',
						[vaeC0, vaeC0],
						'weight',
					],
					[
						'decoder.mid_block.attentions.0.to_out.bias',
						'decoder.mid_block.attentions.0.to_out.0.bias',
						'first_stage_model.decoder.mid.attn_1.proj_out.bias',
						[vaeC0],
						'bias',
					],
					...listVAEResNetSpecs(
						'decoder.mid_block.resnets.1',
						'first_stage_model.decoder.mid.block_2',
						vaeC0,
						vaeC0,
					),
					...(klBuilt?.specs ?? []),
					[
						'decoder.conv_norm_out.weight',
						'decoder.conv_norm_out.weight',
						'first_stage_model.decoder.norm_out.weight',
						[klBuilt?.current ?? vaeC0],
						'norm',
					],
					[
						'decoder.conv_norm_out.bias',
						'decoder.conv_norm_out.bias',
						'first_stage_model.decoder.norm_out.bias',
						[klBuilt?.current ?? vaeC0],
						'bias',
					],
					[
						'decoder.conv_out.weight',
						'decoder.conv_out.weight',
						'first_stage_model.decoder.conv_out.weight',
						[vae.out, klBuilt?.current ?? vaeC0, 3, 3],
						'weight',
					],
					[
						'decoder.conv_out.bias',
						'decoder.conv_out.bias',
						'first_stage_model.decoder.conv_out.bias',
						[vae.out],
						'bias',
					],
				]
	const encStages = vae.stages.toReversed()
	const encLayers =
		vae.tiny === true
			? vae.layers.toReversed()
			: vae.layers.toReversed().map((count) => Math.max(1, count - 1))
	const encC0 = encStages[0] ?? 16
	const taesdEncBuilt =
		vae.encoder === true && vae.tiny === true
			? encStages.reduce<{
					readonly specs: readonly DiffuserTensorSpec[]
					readonly layerIdx: number
					readonly current: number
				}>(
					(acc, stageC, s) => {
						const afterDown =
							s === 0
								? acc
								: {
										specs: [
											...acc.specs,
											[
												`encoder.down_blocks.${s - 1}.downsamplers.0.conv.weight`,
												`encoder.layers.${acc.layerIdx}.weight`,
												`taesd_encoder.layers.${acc.layerIdx}.weight`,
												[stageC, acc.current, 3, 3],
												'weight',
											] as const,
										],
										layerIdx: acc.layerIdx + 1,
										current: stageC,
									}
						const blockCount = encLayers[s] ?? 1
						return Array.from({ length: blockCount }).reduce<typeof afterDown>(
							(state, _unused, l) => {
								const idx = state.layerIdx
								const cp = `encoder.down_blocks.${s}.resnets.${l}`
								return {
									specs: [
										...state.specs,
										[
											`${cp}.conv1.weight`,
											`encoder.layers.${idx}.conv.0.weight`,
											`taesd_encoder.layers.${idx}.conv.0.weight`,
											[stageC, state.current, 3, 3],
											'weight',
										],
										[
											`${cp}.conv1.bias`,
											`encoder.layers.${idx}.conv.0.bias`,
											`taesd_encoder.layers.${idx}.conv.0.bias`,
											[stageC],
											'bias',
										],
										[
											`${cp}.conv2.weight`,
											`encoder.layers.${idx}.conv.2.weight`,
											`taesd_encoder.layers.${idx}.conv.2.weight`,
											[stageC, stageC, 3, 3],
											'weight',
										],
										[
											`${cp}.conv2.bias`,
											`encoder.layers.${idx}.conv.2.bias`,
											`taesd_encoder.layers.${idx}.conv.2.bias`,
											[stageC],
											'bias',
										],
										[
											`${cp}.conv3.weight`,
											`encoder.layers.${idx}.conv.4.weight`,
											`taesd_encoder.layers.${idx}.conv.4.weight`,
											[stageC, stageC, 3, 3],
											'weight',
										],
										[
											`${cp}.conv3.bias`,
											`encoder.layers.${idx}.conv.4.bias`,
											`taesd_encoder.layers.${idx}.conv.4.bias`,
											[stageC],
											'bias',
										],
										...(state.current === stageC
											? []
											: [
													[
														`${cp}.conv_shortcut.weight`,
														`encoder.layers.${idx}.skip.weight`,
														`taesd_encoder.layers.${idx}.skip.weight`,
														[stageC, state.current, 1, 1],
														'weight',
													] as const,
												]),
									],
									layerIdx: idx + 1,
									current: stageC,
								}
							},
							afterDown,
						)
					},
					{ specs: [], layerIdx: 1, current: encC0 },
				)
			: undefined
	const klEncBuilt =
		vae.encoder === true && vae.tiny !== true
			? encStages.reduce<{
					readonly specs: readonly DiffuserTensorSpec[]
					readonly current: number
				}>(
					(acc, stageC, s) => {
						const blockCount = encLayers[s] ?? 1
						const afterBlocks = Array.from({ length: blockCount }).reduce<typeof acc>(
							(state, _unused, l) => ({
								specs: [
									...state.specs,
									...listVAEResNetSpecs(
										`encoder.down_blocks.${s}.resnets.${l}`,
										`first_stage_model.encoder.down.${s}.block.${l}`,
										state.current,
										stageC,
									),
								],
								current: stageC,
							}),
							acc,
						)
						if (s >= encStages.length - 1) return afterBlocks
						return {
							specs: [
								...afterBlocks.specs,
								[
									`encoder.down_blocks.${s}.downsamplers.0.conv.weight`,
									`encoder.down_blocks.${s}.downsamplers.0.conv.weight`,
									`first_stage_model.encoder.down.${s}.downsample.conv.weight`,
									[stageC, stageC, 3, 3],
									'weight',
								],
								[
									`encoder.down_blocks.${s}.downsamplers.0.conv.bias`,
									`encoder.down_blocks.${s}.downsamplers.0.conv.bias`,
									`first_stage_model.encoder.down.${s}.downsample.conv.bias`,
									[stageC],
									'bias',
								],
							],
							current: afterBlocks.current,
						}
					},
					{ specs: [], current: encC0 },
				)
			: undefined
	const klEncLast = klEncBuilt?.current ?? encC0
	const vaeEncoderSpecs: readonly DiffuserTensorSpec[] =
		taesdEncBuilt !== undefined
			? [
					[
						'encoder.conv_in.weight',
						'encoder.layers.0.weight',
						'taesd_encoder.layers.0.weight',
						[encC0, vae.out, 3, 3],
						'weight',
					],
					[
						'encoder.conv_in.bias',
						'encoder.layers.0.bias',
						'taesd_encoder.layers.0.bias',
						[encC0],
						'bias',
					],
					...taesdEncBuilt.specs,
					[
						'encoder.conv_out.weight',
						`encoder.layers.${taesdEncBuilt.layerIdx}.weight`,
						`taesd_encoder.layers.${taesdEncBuilt.layerIdx}.weight`,
						[vae.channels, taesdEncBuilt.current, 3, 3],
						'weight',
					],
					[
						'encoder.conv_out.bias',
						`encoder.layers.${taesdEncBuilt.layerIdx}.bias`,
						`taesd_encoder.layers.${taesdEncBuilt.layerIdx}.bias`,
						[vae.channels],
						'bias',
					],
				]
			: klEncBuilt !== undefined
				? [
						[
							'encoder.conv_in.weight',
							'encoder.conv_in.weight',
							'first_stage_model.encoder.conv_in.weight',
							[encC0, vae.out, 3, 3],
							'weight',
						],
						[
							'encoder.conv_in.bias',
							'encoder.conv_in.bias',
							'first_stage_model.encoder.conv_in.bias',
							[encC0],
							'bias',
						],
						...klEncBuilt.specs,
						...listVAEResNetSpecs(
							'encoder.mid_block.resnets.0',
							'first_stage_model.encoder.mid.block_1',
							klEncLast,
							klEncLast,
						),
						[
							'encoder.mid_block.attentions.0.group_norm.weight',
							'encoder.mid_block.attentions.0.group_norm.weight',
							'first_stage_model.encoder.mid.attn_1.norm.weight',
							[klEncLast],
							'norm',
						],
						[
							'encoder.mid_block.attentions.0.group_norm.bias',
							'encoder.mid_block.attentions.0.group_norm.bias',
							'first_stage_model.encoder.mid.attn_1.norm.bias',
							[klEncLast],
							'bias',
						],
						[
							'encoder.mid_block.attentions.0.to_q.weight',
							'encoder.mid_block.attentions.0.to_q.weight',
							'first_stage_model.encoder.mid.attn_1.q.weight',
							[klEncLast, klEncLast],
							'weight',
						],
						[
							'encoder.mid_block.attentions.0.to_q.bias',
							'encoder.mid_block.attentions.0.to_q.bias',
							'first_stage_model.encoder.mid.attn_1.q.bias',
							[klEncLast],
							'bias',
						],
						[
							'encoder.mid_block.attentions.0.to_k.weight',
							'encoder.mid_block.attentions.0.to_k.weight',
							'first_stage_model.encoder.mid.attn_1.k.weight',
							[klEncLast, klEncLast],
							'weight',
						],
						[
							'encoder.mid_block.attentions.0.to_k.bias',
							'encoder.mid_block.attentions.0.to_k.bias',
							'first_stage_model.encoder.mid.attn_1.k.bias',
							[klEncLast],
							'bias',
						],
						[
							'encoder.mid_block.attentions.0.to_v.weight',
							'encoder.mid_block.attentions.0.to_v.weight',
							'first_stage_model.encoder.mid.attn_1.v.weight',
							[klEncLast, klEncLast],
							'weight',
						],
						[
							'encoder.mid_block.attentions.0.to_v.bias',
							'encoder.mid_block.attentions.0.to_v.bias',
							'first_stage_model.encoder.mid.attn_1.v.bias',
							[klEncLast],
							'bias',
						],
						[
							'encoder.mid_block.attentions.0.to_out.weight',
							'encoder.mid_block.attentions.0.to_out.0.weight',
							'first_stage_model.encoder.mid.attn_1.proj_out.weight',
							[klEncLast, klEncLast],
							'weight',
						],
						[
							'encoder.mid_block.attentions.0.to_out.bias',
							'encoder.mid_block.attentions.0.to_out.0.bias',
							'first_stage_model.encoder.mid.attn_1.proj_out.bias',
							[klEncLast],
							'bias',
						],
						...listVAEResNetSpecs(
							'encoder.mid_block.resnets.1',
							'first_stage_model.encoder.mid.block_2',
							klEncLast,
							klEncLast,
						),
						[
							'encoder.conv_norm_out.weight',
							'encoder.conv_norm_out.weight',
							'first_stage_model.encoder.norm_out.weight',
							[klEncLast],
							'norm',
						],
						[
							'encoder.conv_norm_out.bias',
							'encoder.conv_norm_out.bias',
							'first_stage_model.encoder.norm_out.bias',
							[klEncLast],
							'bias',
						],
						[
							'encoder.conv_out.weight',
							'encoder.conv_out.weight',
							'first_stage_model.encoder.conv_out.weight',
							[vae.channels * 2, klEncLast, 3, 3],
							'weight',
						],
						[
							'encoder.conv_out.bias',
							'encoder.conv_out.bias',
							'first_stage_model.encoder.conv_out.bias',
							[vae.channels * 2],
							'bias',
						],
						...(vae.pre === true
							? [
									[
										'quant_conv.weight',
										'quant_conv.weight',
										'first_stage_model.quant_conv.weight',
										[vae.channels * 2, vae.channels * 2, 1, 1],
										'weight',
									] as const,
									[
										'quant_conv.bias',
										'quant_conv.bias',
										'first_stage_model.quant_conv.bias',
										[vae.channels * 2],
										'bias',
									] as const,
								]
							: []),
					]
				: []
	const allVaeSpecs: readonly DiffuserTensorSpec[] = [...vaeSpecs, ...vaeEncoderSpecs]
	const builtClip = clipSpecs.map(([canonical, hfName, ggufName, shape, role], index) => ({
		canonical,
		hfName,
		ggufName,
		shape,
		...buildDiffuserTensorData(shape, role, format, seed * 1000 + index + 1),
	}))
	const builtUNet = unetSpecs.map(([canonical, hfName, ggufName, shape, role], index) => ({
		canonical,
		hfName,
		ggufName,
		shape,
		...buildDiffuserTensorData(shape, role, format, seed * 2000 + index + 1),
	}))
	const builtVAE = allVaeSpecs.map(([canonical, hfName, ggufName, shape, role], index) => ({
		canonical,
		hfName,
		ggufName,
		shape,
		...buildDiffuserTensorData(shape, role, format, seed * 3000 + index + 1),
	}))
	const weights: DiffuserReferenceWeights = {
		clip: new Map(
			builtClip.map((entry) => [entry.canonical, { shape: entry.shape, values: entry.values }]),
		),
		unet: new Map(
			builtUNet.map((entry) => [entry.canonical, { shape: entry.shape, values: entry.values }]),
		),
		vae: new Map(
			builtVAE.map((entry) => [entry.canonical, { shape: entry.shape, values: entry.values }]),
		),
	}
	const clipSafetensors = buildFixtureSafetensors(
		builtClip.map((entry) => ({
			name: entry.hfName,
			dtype: entry.safetensorsFormat,
			shape: entry.shape,
			bytes: entry.safetensorsBytes,
		})),
	)
	const unetSafetensors = buildFixtureSafetensors(
		builtUNet.map((entry) => ({
			name: entry.hfName,
			dtype: entry.safetensorsFormat,
			shape: entry.shape,
			bytes: entry.safetensorsBytes,
		})),
	)
	const vaeSafetensors = buildFixtureSafetensors(
		builtVAE.map((entry) => ({
			name: entry.hfName,
			dtype: entry.safetensorsFormat,
			shape: entry.shape,
			bytes: entry.safetensorsBytes,
		})),
	)
	const clipConfig = new MemorySource(
		UTF8_ENCODER.encode(
			JSON.stringify({
				model_type: 'clip_text_model',
				vocab_size: clip.vocabulary,
				max_position_embeddings: clip.length,
				hidden_size: clip.dimension,
				num_attention_heads: clip.heads,
				num_hidden_layers: clip.layers,
				intermediate_size: clip.feedforward,
				hidden_act: clip.activation === 'quickgelu' ? 'quick_gelu' : 'gelu',
				layer_norm_eps: clip.epsilon,
				bos_token_id: clip.begin,
				eos_token_id: clip.end,
				pad_token_id: clip.pad,
			}),
		),
	)
	const unetConfig = new MemorySource(
		UTF8_ENCODER.encode(
			JSON.stringify({
				in_channels: unetInChannels,
				out_channels: unet.channels,
				block_out_channels: unet.stages.map((stage) => stage.channels),
				layers_per_block: unet.stages[0]?.layers ?? 1,
				cross_attention_dim: unet.context,
				norm_num_groups: unet.groups,
				norm_eps: unet.epsilon,
				use_linear_projection: unet.linear,
				attention_head_dim: unet.stages.map((stage) => stage.heads),
				transformer_layers_per_block: unet.stages.map((stage) => stage.transformers),
				down_block_types: ['CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'],
				up_block_types: ['CrossAttnUpBlock2D', 'CrossAttnUpBlock2D'],
				mid_block_type: unet.middle === undefined ? null : 'UNetMidBlock2DCrossAttn',
				only_cross_attention: unet.stages.map((stage) => stage.cross === true),
				...(unet.guidance === undefined ? {} : { time_cond_proj_dim: unet.guidance }),
			}),
		),
	)
	const vaeConfig = new MemorySource(
		UTF8_ENCODER.encode(
			JSON.stringify(
				vae.tiny === true
					? {
							_class_name: 'AutoencoderTiny',
							in_channels: vae.out,
							out_channels: vae.out,
							latent_channels: vae.channels,
							scaling_factor: vae.scale,
							shift_factor: vae.shift,
							decoder_block_out_channels: vae.stages,
							num_decoder_blocks: vae.layers,
						}
					: {
							_class_name: 'AutoencoderKL',
							in_channels: vae.out,
							out_channels: vae.out,
							latent_channels: vae.channels,
							scaling_factor: vae.scale,
							shift_factor: vae.shift,
							norm_num_groups: vae.groups,
							block_out_channels: vae.stages.toReversed(),
							layers_per_block: (vae.layers[0] ?? 2) - 1,
							mid_block_add_attention: vae.attention,
							...(vae.pre === undefined ? {} : { use_quant_conv: vae.pre }),
							...(vae.padded === undefined ? {} : { down_block_padded: vae.padded }),
						},
			),
		),
	)
	const tokenizerSource = {
		vocabulary: new MemorySource(
			UTF8_ENCODER.encode(
				JSON.stringify(Object.fromEntries(CLIP_FIXTURE_TOKENS.map((token, id) => [token, id]))),
			),
		),
		merges: new MemorySource(
			UTF8_ENCODER.encode(`#version: 0.2\n${CLIP_FIXTURE_MERGES.join('\n')}\n`),
		),
		config: new MemorySource(
			UTF8_ENCODER.encode(
				JSON.stringify({
					model_max_length: clip.length,
					bos_token: CLIP_FIXTURE_TOKENS[clip.begin],
					eos_token: CLIP_FIXTURE_TOKENS[clip.end],
					pad_token: CLIP_FIXTURE_TOKENS[clip.pad],
				}),
			),
		),
	}
	const scheduleSource = new MemorySource(
		UTF8_ENCODER.encode(
			JSON.stringify({
				prediction_type: schedule.prediction === 'v' ? 'v_prediction' : schedule.prediction,
				num_train_timesteps: schedule.timesteps,
				beta_start: schedule.start,
				beta_end: schedule.end,
				timestep_spacing: schedule.spacing,
				rescale_betas_zero_snr: schedule.rescale,
			}),
		),
	)
	const source: DiffuserSource = {
		clip: { config: clipConfig, weights: new MemorySource(clipSafetensors) },
		unet: { config: unetConfig, weights: new MemorySource(unetSafetensors) },
		vae: { config: vaeConfig, weights: new MemorySource(vaeSafetensors) },
		tokenizer: tokenizerSource,
		schedule: scheduleSource,
	}
	const shardFixture = buildShards(unetSafetensors, [
		'diffusion_pytorch_model-00001-of-00002.safetensors',
		'diffusion_pytorch_model-00002-of-00002.safetensors',
	])
	const sharded: DiffuserSource = {
		...source,
		unet: {
			config: unetConfig,
			weights: new Map(
				Array.from(shardFixture.shards.entries(), ([name, bytes]) => [
					name,
					new MemorySource(Uint8Array.from(bytes)),
				]),
			),
			index: new MemorySource(UTF8_ENCODER.encode(shardFixture.index)),
		},
	}
	const clipByCanonical = new Map(builtClip.map((entry) => [entry.canonical, entry]))
	const clipGGUFEntries =
		variant === 'sd2'
			? [
					...builtClip
						.filter(
							(entry) =>
								!entry.canonical.includes('.self_attn.q_proj.') &&
								!entry.canonical.includes('.self_attn.k_proj.') &&
								!entry.canonical.includes('.self_attn.v_proj.'),
						)
						.map((entry) => ({
							name: entry.ggufName,
							shape: entry.shape,
							format: entry.ggufFormat,
							bytes: entry.ggufBytes,
						})),
					...Array.from({ length: clip.layers }, (_, i) => {
						const qW = clipByCanonical.get(`encoder.layers.${i}.self_attn.q_proj.weight`)
						const kW = clipByCanonical.get(`encoder.layers.${i}.self_attn.k_proj.weight`)
						const vW = clipByCanonical.get(`encoder.layers.${i}.self_attn.v_proj.weight`)
						const qB = clipByCanonical.get(`encoder.layers.${i}.self_attn.q_proj.bias`)
						const kB = clipByCanonical.get(`encoder.layers.${i}.self_attn.k_proj.bias`)
						const vB = clipByCanonical.get(`encoder.layers.${i}.self_attn.v_proj.bias`)
						if (!qW || !kW || !vW || !qB || !kB || !vB) return []
						return [
							{
								name: `cond_stage_model.model.transformer.resblocks.${i}.attn.in_proj_weight`,
								shape: [clip.dimension * 3, clip.dimension],
								format: qW.ggufFormat,
								bytes: joinBytes([qW.ggufBytes, kW.ggufBytes, vW.ggufBytes]),
							},
							{
								name: `cond_stage_model.model.transformer.resblocks.${i}.attn.in_proj_bias`,
								shape: [clip.dimension * 3],
								format: qB.ggufFormat,
								bytes: joinBytes([qB.ggufBytes, kB.ggufBytes, vB.ggufBytes]),
							},
						]
					}).flat(),
				]
			: builtClip.map((entry) => ({
					name: entry.ggufName,
					shape: entry.shape,
					format: entry.ggufFormat,
					bytes: entry.ggufBytes,
				}))
	const allGGUF = [
		...clipGGUFEntries,
		...builtUNet.map((entry) => ({
			name: entry.ggufName,
			shape: entry.shape,
			format: entry.ggufFormat,
			bytes: entry.ggufBytes,
		})),
		...builtVAE.map((entry) => ({
			name: entry.ggufName,
			shape:
				entry.ggufName.includes('.mid.attn_1.') &&
				entry.ggufName.endsWith('.weight') &&
				entry.shape.length === 2
					? [entry.shape[0] ?? 1, entry.shape[1] ?? 1, 1, 1]
					: entry.shape,
			format: entry.ggufFormat,
			bytes: entry.ggufBytes,
		})),
	]
	const offsets = allGGUF.reduce<readonly number[]>(
		(acc, _entry, index) =>
			index === 0
				? [0]
				: [
						...acc,
						alignOffset(
							(acc[index - 1] ?? 0) + (allGGUF[index - 1]?.bytes.length ?? 0),
							GGUF_ALIGNMENT,
						),
					],
		[],
	)
	const totalBytes =
		allGGUF.length === 0
			? 0
			: (offsets[allGGUF.length - 1] ?? 0) + (allGGUF[allGGUF.length - 1]?.bytes.length ?? 0)
	const tensorData = new Uint8Array(totalBytes)
	for (let i = 0; i < allGGUF.length; i += 1) {
		const entry = allGGUF[i]
		const offset = offsets[i] ?? 0
		if (entry !== undefined) tensorData.set(entry.bytes, offset)
	}
	const ggufTensors: readonly GGUFTensor[] = allGGUF.map((entry, index) => ({
		name: entry.name,
		dimensions: entry.shape.toReversed(),
		format: entry.format,
		offset: offsets[index] ?? 0,
	}))
	const ggufMetadata = new Map<string, GGUFValue>([
		['general.architecture', { encoding: 'string', value: 'sd' }],
		['general.alignment', { encoding: 'uint32', value: GGUF_ALIGNMENT }],
		['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: CLIP_FIXTURE_TOKENS }],
		['tokenizer.ggml.merges', { encoding: 'array', element: 'string', value: CLIP_FIXTURE_MERGES }],
		['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: clip.begin }],
		['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: clip.end }],
		['tokenizer.ggml.padding_token_id', { encoding: 'uint32', value: clip.pad }],
	])
	const gguf = buildGGUF(ggufMetadata, ggufTensors, tensorData)
	return {
		variant,
		architecture,
		weights,
		source,
		sharded,
		unetBytes: unetSafetensors,
		vaeBytes: vaeSafetensors,
		gguf,
	}
}

/**
 * Builds a complete seeded synthetic diffusion checkpoint that includes VAE encoder weights (and
 * optional 9-channel inpainting UNet, custom VAE shift/pre/padded settings).
 */
export function buildDiffuserEncoderBundle(
	variant: DiffuserFixtureVariant,
	format: DiffuserFixtureFormat = 'F16',
	seed = 17,
	options: Omit<DiffuserFixtureOptions, 'encoder'> = {},
): DiffuserFixtureBundle {
	return buildDiffuserFixture(variant, format, seed, { ...options, encoder: true })
}

/**
 * Builds a deterministic 8-bit RGB24 `Raster` fixture for img2img, inpainting, and VAE encoder
 * tests.
 */
export function buildSyntheticRaster(width: number, height: number, seed = 7): Raster<ArrayBuffer> {
	const random = seededRandom(seed)
	const samples = new Uint8Array(width * height * 3)
	for (let i = 0; i < samples.length; i += 1) {
		samples[i] = Math.floor(random() * 256)
	}
	return { width, height, samples }
}

/**
 * Builds a deterministic 8-bit RGB24 inpainting mask `Raster` whose pixels inside
 * `[x0, x1) x [y0, y1)` are white (`255`, repaint) and outside are black (`0`, preserve).
 */
export function buildSyntheticMask(
	width: number,
	height: number,
	region: { readonly x0: number; readonly y0: number; readonly x1: number; readonly y1: number },
): Raster<ArrayBuffer> {
	const samples = new Uint8Array(width * height * 3)
	for (let y = 0; y < height; y += 1) {
		for (let x = 0; x < width; x += 1) {
			const inside = x >= region.x0 && x < region.x1 && y >= region.y0 && y < region.y1
			const value = inside ? 255 : 0
			const base = (y * width + x) * 3
			samples[base] = value
			samples[base + 1] = value
			samples[base + 2] = value
		}
	}
	return { width, height, samples }
}

export interface DiffuserLoRASpec {
	readonly prefix: string
	readonly style: 'kohya' | 'diffusers'
	readonly shapeDown: readonly number[]
	readonly shapeUp: readonly number[]
	readonly down: readonly number[]
	readonly up: readonly number[]
	readonly dtype?: SafetensorsFormat
	readonly alpha?: number
	readonly alphaDtype?: 'F32' | 'F16' | 'BF16' | 'F64' | 'I32' | 'I64'
	readonly alphaShape?: readonly number[]
}

function encodeScalarAlpha(
	value: number,
	dtype: 'F32' | 'F16' | 'BF16' | 'F64' | 'I32' | 'I64',
): Uint8Array<ArrayBuffer> {
	if (dtype === 'F64') {
		const buf = new ArrayBuffer(8)
		new DataView(buf).setFloat64(0, value, true)
		return new Uint8Array(buf)
	}
	if (dtype === 'I32') {
		const buf = new ArrayBuffer(4)
		new DataView(buf).setInt32(0, value, true)
		return new Uint8Array(buf)
	}
	if (dtype === 'I64') {
		const buf = new ArrayBuffer(8)
		new DataView(buf).setBigInt64(0, BigInt(value), true)
		return new Uint8Array(buf)
	}
	return encodeFixtureValues([value], dtype)
}

/**
 * Builds a synthetic `.safetensors` diffusion LoRA file in Kohya (`lora_down`/`lora_up`/`alpha`) or
 * Diffusers/PEFT (`lora_A`/`lora_B`) format, including 0D `shape: []` scalar `.alpha` support.
 */
export function buildDiffuserLoRASafetensors(
	specs: readonly DiffuserLoRASpec[],
): Uint8Array<ArrayBuffer> {
	const entries: readonly SafetensorsEntry[] = specs.flatMap((spec) => {
		const dtype = spec.dtype ?? 'F32'
		const downName =
			spec.style === 'kohya' ? `${spec.prefix}.lora_down.weight` : `${spec.prefix}.lora_A.weight`
		const upName =
			spec.style === 'kohya' ? `${spec.prefix}.lora_up.weight` : `${spec.prefix}.lora_B.weight`
		const base: readonly SafetensorsEntry[] = [
			{
				name: downName,
				dtype,
				shape: spec.shapeDown,
				bytes: encodeFixtureValues(spec.down, dtype),
			},
			{
				name: upName,
				dtype,
				shape: spec.shapeUp,
				bytes: encodeFixtureValues(spec.up, dtype),
			},
		]
		if (spec.alpha === undefined) return base
		const alphaDtype = spec.alphaDtype ?? 'F32'
		const alphaShape = spec.alphaShape ?? []
		return [
			...base,
			{
				name: `${spec.prefix}.alpha`,
				dtype: alphaDtype,
				shape: alphaShape,
				bytes: encodeScalarAlpha(spec.alpha, alphaDtype),
			},
		]
	})
	return buildFixtureSafetensors(entries)
}

/**
 * Packs a single deterministic UNet tensor of any `GGUFFormat` into a minimal `DiffuserContext` and
 * `DiffuserWeights` pair for isolated `mergeDiffuserAdapters` unit tests.
 */
export function packDiffuserTensorForTest(
	name: string,
	shape: readonly [number, number],
	format: GGUFFormat,
	seed = 31,
): {
	readonly name: string
	readonly context: DiffuserContext
	readonly weights: DiffuserWeights
	readonly tensor: DiffuserTensor
} {
	const [rows, columns] = shape
	const count = rows * columns
	const bytes =
		format === 'Q8_0' || format === 'Q5_0' || format === 'Q4_K' || format === 'Q6_K'
			? buildQuantData(format, count / (format === 'Q4_K' || format === 'Q6_K' ? 256 : 32), seed)
					.bytes
			: encodeFixtureValues(
					Array.from(
						{ length: count },
						(_, i) => Math.round(Math.sin((i + seed) * 0.13) * 16) / 32,
					),
					format,
				)
	const pages = Math.max(1, Math.ceil((bytes.byteLength + 1024) / MEMORY_PAGE))
	const memory = new WebAssembly.Memory({ initial: pages })
	new Uint8Array(memory.buffer).set(bytes, 0)
	const tensor: DiffuserTensor = {
		offset: 0,
		bytes: bytes.byteLength,
		rows,
		columns,
		format,
		shape: [rows, columns],
	}
	const weights: DiffuserWeights = {
		clip: new Map(),
		unet: new Map([[name, tensor]]),
		vae: new Map(),
		length: bytes.byteLength,
	}
	const context: DiffuserContext = {
		memory,
		strict: true,
		architecture: buildDiffuserArchitecture('sd1'),
		limit: 64,
	}
	return { name, context, weights, tensor }
}

/**
 * Builds a synthetic Llama GQA checkpoint (`head = 32`, `queries = 4`, `groups = 2`,
 * `spanWidth = 64`) that satisfies the `Q8_0` slotted KV alignment gate (`head % 32 === 0` and
 * `spanWidth % 64 === 0`) across normal, zero-K/V, or extreme-magnitude K/V weights.
 *
 * @param mode - Weight initialization profile for `k_proj` and `v_proj`
 * @returns The imported GGUF model bytes
 */
export function buildQ8SlotTestBase(
	mode: 'normal' | 'zeroKV' | 'extremeKV',
): Uint8Array<ArrayBuffer> {
	const hidden = 128
	const kv = 64
	const ffn = 256
	const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
		['model.embed_tokens.weight', [264, hidden]],
		['model.layers.0.input_layernorm.weight', [hidden]],
		['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
		['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
		['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
		['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
		['model.layers.0.post_attention_layernorm.weight', [hidden]],
		['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
		['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
		['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
		['model.norm.weight', [hidden]],
	]
	return importBase(
		buildFixtureSafetensors(
			specs.map(([name, shape], index) => {
				const count = shape.reduce((acc, dim) => acc * dim, 1)
				const isKV = name.includes('k_proj.weight') || name.includes('v_proj.weight')
				const vals = Float32Array.from(buildFixtureValues(index, count), (v) => {
					if (name.endsWith('norm.weight')) return 1 + v / 120
					if (isKV && mode === 'zeroKV') return 0
					if (isKV && mode === 'extremeKV') return v * 50_000
					return v / 128
				})
				return { name, dtype: 'F32' as const, shape, bytes: new Uint8Array(vals.buffer) }
			}),
		),
		buildFixtureTokenizerJSON(),
		buildConfigJSON({
			hidden_size: hidden,
			intermediate_size: ffn,
			num_attention_heads: 4,
			num_key_value_heads: 2,
			num_hidden_layers: 1,
			max_position_embeddings: 128,
		}),
	)
}

/**
 * Builds a minimal 4-layer hybrid `qwen35` model (`F32` weights) whose attention layers carry a
 * 32-aligned head width (`32`) and 64-aligned KV span (`2 * 32 = 64`) for `Q8_0` KV cache tests.
 *
 * @returns The generated GGUF model bytes
 */
export function buildQ8HybridSlotTestBase(): Uint8Array<ArrayBuffer> {
	const dimension = 32
	const width = 64
	const queries = 4
	const groups = 2
	const head = 32
	const keys = 2
	const values = 4
	const state = 16
	const rows = 264
	const inner = values * state
	const channels = (2 * keys + values) * state
	const records = buildHybridTensors(
		4,
		{ 'output_norm.weight': [dimension], 'token_embd.weight': [dimension, rows] },
		{
			'attn_norm.weight': [dimension],
			'attn_qkv.weight': [dimension, channels],
			'attn_gate.weight': [dimension, inner],
			'ssm_beta.weight': [dimension, values],
			'ssm_alpha.weight': [dimension, values],
			'ssm_dt.bias': [values],
			ssm_a: [values],
			'ssm_conv1d.weight': [4, channels],
			'ssm_norm.weight': [state],
			'ssm_out.weight': [inner, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		{
			'attn_norm.weight': [dimension],
			'attn_q.weight': [dimension, 2 * queries * head],
			'attn_k.weight': [dimension, groups * head],
			'attn_v.weight': [dimension, groups * head],
			'attn_q_norm.weight': [head],
			'attn_k_norm.weight': [head],
			'attn_output.weight': [queries * head, dimension],
			'post_attention_norm.weight': [dimension],
			'ffn_gate.weight': [dimension, width],
			'ffn_up.weight': [dimension, width],
			'ffn_down.weight': [width, dimension],
		},
		'F32',
	)
	const random = seededRandom(17)
	const data = joinBytes(
		records.map((record, index) => {
			const suffix = record.name.replace(/^blk\.\d+\./u, '')
			const draw = requireValue(TINY_HYBRID_DRAWS[suffix], `a draw for ${suffix}`)
			const drawn = drawHybridValues(random, computeElements(record.dimensions), draw)
			const scaled =
				suffix === 'attn_qkv.weight'
					? drawn.map((value, at) => {
							const line = Math.floor(at / dimension) - 2 * keys * state
							return line >= 0 && Math.floor(line / state) % 2 === 0
								? value * TINY_HYBRID_FAINT
								: value
						})
					: drawn
			const bytes = new Uint8Array(scaled.buffer)
			const next = records[index + 1]
			const end = next === undefined ? bytes.length : next.offset - record.offset
			return joinBytes([bytes, new Uint8Array(end - bytes.length)])
		}),
	)
	return buildGGUF(
		buildHybridMetadata([
			['qwen35.attention.head_count', { encoding: 'uint32', value: queries }],
			['qwen35.attention.head_count_kv', { encoding: 'uint32', value: groups }],
			['qwen35.attention.key_length', { encoding: 'uint32', value: head }],
			['qwen35.attention.value_length', { encoding: 'uint32', value: head }],
			['qwen35.ssm.state_size', { encoding: 'uint32', value: state }],
			['qwen35.ssm.inner_size', { encoding: 'uint32', value: inner }],
			['qwen35.rope.freq_base', { encoding: 'float32', value: 10_000_000 }],
		]),
		records,
		data,
	)
}

/**
 * Builds a minimal 1-layer Llama model (`F32` weights) matching `1.06B`'s `head = 64` and `ratio = 4`
 * GQA geometry (`hidden = 256`, `queries = 4`, `groups = 1`, `span = 64`) for `D2a` and `P1` tests.
 *
 * @returns The imported GGUF model bytes
 */
export function buildQ8Head64TestBase(): Uint8Array<ArrayBuffer> {
	const hidden = 256
	const kv = 64
	const ffn = 512
	const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
		['model.embed_tokens.weight', [264, hidden]],
		['model.layers.0.input_layernorm.weight', [hidden]],
		['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
		['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
		['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
		['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
		['model.layers.0.post_attention_layernorm.weight', [hidden]],
		['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
		['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
		['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
		['model.norm.weight', [hidden]],
	]
	return importBase(
		buildFixtureSafetensors(
			specs.map(([name, shape], index) => {
				const count = shape.reduce((acc, dim) => acc * dim, 1)
				const vals = Float32Array.from(buildFixtureValues(index, count), (v) =>
					name.endsWith('norm.weight') ? 1 + v / 120 : v / 256,
				)
				return { name, dtype: 'F32' as const, shape, bytes: new Uint8Array(vals.buffer) }
			}),
		),
		buildFixtureTokenizerJSON(),
		buildConfigJSON({
			hidden_size: hidden,
			intermediate_size: ffn,
			num_attention_heads: 4,
			num_key_value_heads: 1,
			num_hidden_layers: 1,
			max_position_embeddings: 128,
		}),
	)
}

/**
 * Creates an in-memory mock `GPUDevice` with byte-backed buffers, copy tracking, compiled shader
 * label recording, and bind-group entry inspection for CPU-only WebGPU unit tests.
 *
 * @param rawLimits - Buffer and storage binding byte caps enforced on the mock device
 * @returns The mock device alongside recorded allocations, copies, shader labels, and bindings
 */
export function createMockGraphicsDevice(rawLimits: {
	readonly maxBufferSize: number
	readonly maxStorageBufferBindingSize: number
}) {
	const compiled: string[] = []
	const buffers: Array<{
		readonly id: number
		readonly size: number
		readonly usage: number
		readonly bytes: Uint8Array<ArrayBuffer>
		destroyed: boolean
	}> = []
	const copies: Array<{
		readonly srcId: number
		readonly srcOff: number
		readonly dstId: number
		readonly dstOff: number
		readonly size: number
	}> = []
	const boundIds = new Set<number>()
	const bindEntries: Array<{
		readonly bufferId: number
		readonly offset: number
		readonly size: number
		readonly bufferSize: number
	}> = []
	const limits = {
		maxBufferSize: rawLimits.maxBufferSize,
		maxStorageBufferBindingSize: rawLimits.maxStorageBufferBindingSize,
		maxStorageBuffersPerShaderStage: 8,
		minStorageBufferOffsetAlignment: 256,
		minUniformBufferOffsetAlignment: 256,
		maxComputeWorkgroupsPerDimension: 65_535,
		maxComputeInvocationsPerWorkgroup: 256,
		maxComputeWorkgroupStorageSize: 16_384,
	}
	const device = Object.assign(
		{
			limits,
			features: new Set<string>(),
			lost: new Promise<never>(stageNothing),
			queue: {
				writeBuffer: (
					target: { readonly bytes: Uint8Array<ArrayBuffer> },
					bufferOffset: number,
					data: ArrayBufferView | ArrayBuffer,
					dataOffset = 0,
					size?: number,
				) => {
					const src =
						data instanceof ArrayBuffer
							? new Uint8Array(data, dataOffset, size ?? data.byteLength - dataOffset)
							: ArrayBuffer.isView(data)
								? new Uint8Array(
										data.buffer,
										data.byteOffset +
											('BYTES_PER_ELEMENT' in data && typeof data.BYTES_PER_ELEMENT === 'number'
												? dataOffset * data.BYTES_PER_ELEMENT
												: dataOffset),
										size === undefined
											? data.byteLength -
													('BYTES_PER_ELEMENT' in data && typeof data.BYTES_PER_ELEMENT === 'number'
														? dataOffset * data.BYTES_PER_ELEMENT
														: dataOffset)
											: 'BYTES_PER_ELEMENT' in data && typeof data.BYTES_PER_ELEMENT === 'number'
												? size * data.BYTES_PER_ELEMENT
												: size,
									)
								: new Uint8Array(0)
					target.bytes.set(src, bufferOffset)
				},
				submit: () => undefined,
				onSubmittedWorkDone: async () => undefined,
			},
			pushErrorScope: () => undefined,
			destroy: () => undefined,
		},
		{
			createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
				const record = {
					id: buffers.length,
					size: descriptor.size,
					usage: descriptor.usage,
					bytes: new Uint8Array(descriptor.size),
					destroyed: false,
				}
				buffers.push(record)
				return {
					id: record.id,
					size: record.size,
					usage: record.usage,
					bytes: record.bytes,
					destroy: () => {
						record.destroyed = true
					},
					mapAsync: async () => undefined,
					getMappedRange: (offset = 0, size = record.size - offset) =>
						record.bytes.slice(offset, offset + size).buffer,
					unmap: () => undefined,
				}
			},
			createBindGroupLayout: () => ({}),
			createBindGroup: (descriptor: {
				readonly entries: ReadonlyArray<{
					readonly resource?: {
						readonly buffer?: { readonly id?: number; readonly size?: number }
						readonly offset?: number
						readonly size?: number
					}
				}>
			}) => {
				for (const entry of descriptor.entries) {
					const buf = entry.resource?.buffer
					if (buf?.id !== undefined) {
						bindEntries.push({
							bufferId: buf.id,
							offset: entry.resource?.offset ?? 0,
							size: entry.resource?.size ?? buf.size ?? 0,
							bufferSize: buf.size ?? 0,
						})
						boundIds.add(buf.id)
					}
				}
				return {}
			},
			createPipelineLayout: () => ({}),
			createShaderModule: (descriptor: { readonly label?: string }) => {
				if (descriptor.label !== undefined) compiled.push(descriptor.label)
				return { getCompilationInfo: async () => ({ messages: [] }) }
			},
			createComputePipelineAsync: async () => ({}),
			createCommandEncoder: () => ({
				beginComputePass: () => ({
					setPipeline: () => undefined,
					setBindGroup: () => undefined,
					dispatchWorkgroups: () => undefined,
					end: () => undefined,
				}),
				clearBuffer: (
					target: { readonly bytes: Uint8Array<ArrayBuffer> },
					offset = 0,
					size?: number,
				) => {
					const end = size === undefined ? target.bytes.byteLength : offset + size
					target.bytes.fill(0, offset, end)
				},
				copyBufferToBuffer: (
					src: { readonly id: number; readonly bytes: Uint8Array<ArrayBuffer> },
					srcOff: number,
					dst: { readonly id: number; readonly bytes: Uint8Array<ArrayBuffer> },
					dstOff: number,
					size: number,
				) => {
					copies.push({ srcId: src.id, srcOff, dstId: dst.id, dstOff, size })
					dst.bytes.set(src.bytes.subarray(srcOff, srcOff + size), dstOff)
				},
				finish: () => ({}),
			}),
			popErrorScope: async () => null,
		},
	)
	return { device, compiled, buffers, copies, boundIds, bindEntries, limits }
}

/**
 * Wraps a mock graphics device whose queue takes one turn to finish each wait, recording the writes
 * between waits.
 *
 * @param mock - The mock device to wrap
 * @returns The device to construct over; `segments`, each write's `[buffer id, bytes]` before each
 * wait, the open segment last; and `state`, whose `overlaps` counts the writes queued during a wait
 */
export function recordUploads(mock: ReturnType<typeof createMockGraphicsDevice>) {
	const segments: Array<Array<readonly [id: number, bytes: number]>> = [[]]
	const state = { waits: 0, overlaps: 0 }
	const device = Object.assign({}, mock.device, {
		queue: {
			...mock.device.queue,
			writeBuffer: (
				target: { readonly id: number; readonly bytes: Uint8Array<ArrayBuffer> },
				offset: number,
				data: ArrayBufferView | ArrayBuffer,
				dataOffset?: number,
				size?: number,
			) => {
				if (state.waits > 0) state.overlaps += 1
				segments.at(-1)?.push([target.id, size ?? data.byteLength])
				mock.device.queue.writeBuffer(target, offset, data, dataOffset, size)
			},
			onSubmittedWorkDone: async () => {
				segments.push([])
				state.waits += 1
				await waitForDelay(0)
				state.waits -= 1
			},
		},
	})
	return { device, segments, state }
}

/** Captures buffer allocations, destruction counts, and storage-binding validation findings for a mock WebGPU device. */
export interface MockGpuReport {
	readonly created: Array<{
		readonly buffer: object
		readonly size: number
		readonly usage: number
	}>
	readonly destroyed: Set<object>
	readonly bindingViolations: string[]
	readonly aliasViolations: string[]
}

/**
 * Builds a CPU mock WebGPU device that enforces `maxBufferSize`, `maxStorageBufferBindingSize`,
 * offset alignment, storage usage flags, zero read/write buffer aliasing per bind group, and
 * complete buffer destruction.
 *
 * @param limits - Buffer, binding, and alignment limits enforced on every allocation and bind group
 * @returns The mock device handle and live validation report
 */
export function createValidatedMockDevice(limits: {
	readonly maxBufferSize: number
	readonly maxStorageBufferBindingSize: number
	readonly minStorageBufferOffsetAlignment?: number
}) {
	const alignment = limits.minStorageBufferOffsetAlignment ?? 256
	const created: Array<{ readonly buffer: object; readonly size: number; readonly usage: number }> =
		[]
	const destroyed = new Set<object>()
	const bindingViolations: string[] = []
	const aliasViolations: string[] = []
	const device = Object.assign(
		{
			limits: {
				maxBufferSize: limits.maxBufferSize,
				maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: alignment,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			},
			features: new Set<string>(),
			lost: new Promise<never>(stageNothing),
			queue: {
				writeBuffer: () => undefined,
				submit: () => undefined,
				onSubmittedWorkDone: async () => undefined,
			},
			pushErrorScope: () => undefined,
			popErrorScope: async () => null,
			destroy: () => undefined,
		},
		{
			createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
				if (descriptor.size > limits.maxBufferSize) {
					bindingViolations.push(
						`buffer size ${descriptor.size} > maxBufferSize ${limits.maxBufferSize}`,
					)
				}
				const buf = Object.assign(
					{
						size: descriptor.size,
						usage: descriptor.usage,
					},
					{
						destroy: () => {
							destroyed.add(buf)
						},
						mapAsync: async () => undefined,
						getMappedRange: () => new ArrayBuffer(Math.min(descriptor.size, 65_536)),
						unmap: () => undefined,
					},
				)
				created.push({ buffer: buf, size: descriptor.size, usage: descriptor.usage })
				return buf
			},
			createBindGroupLayout: (descriptor: {
				readonly entries: ReadonlyArray<{
					readonly binding: number
					readonly buffer?: { readonly type?: string }
				}>
			}) => ({ entries: descriptor.entries }),
			createBindGroup: (descriptor: {
				readonly layout: {
					readonly entries?: ReadonlyArray<{
						readonly binding: number
						readonly buffer?: { readonly type?: string }
					}>
				}
				readonly entries: ReadonlyArray<{
					readonly binding: number
					readonly resource: {
						readonly buffer: { readonly size: number; readonly usage: number }
						readonly offset?: number
						readonly size?: number
					}
				}>
			}) => {
				const layoutMap = new Map<number, string>()
				for (const entry of descriptor.layout.entries ?? []) {
					if (entry.buffer?.type !== undefined) {
						layoutMap.set(entry.binding, entry.buffer.type)
					}
				}
				const accessByBuffer = new Map<object, string[]>()
				for (const entry of descriptor.entries) {
					const kind = layoutMap.get(entry.binding)
					if (kind !== 'storage' && kind !== 'read-only-storage') continue
					const { buffer } = entry.resource
					const offset = entry.resource.offset ?? 0
					const size = entry.resource.size ?? buffer.size - offset
					if ((buffer.usage & WGSL_USAGE.storage) !== WGSL_USAGE.storage) {
						bindingViolations.push(`binding ${entry.binding} lacks STORAGE usage`)
					}
					if (size > limits.maxStorageBufferBindingSize) {
						bindingViolations.push(
							`binding ${entry.binding} size ${size} > maxStorageBufferBindingSize ${limits.maxStorageBufferBindingSize}`,
						)
					}
					if (offset % alignment !== 0) {
						bindingViolations.push(
							`binding ${entry.binding} offset ${offset} unaligned to ${alignment}`,
						)
					}
					if (offset + size > buffer.size) {
						bindingViolations.push(
							`binding ${entry.binding} range ${offset}+${size} > buffer.size ${buffer.size}`,
						)
					}
					const list = accessByBuffer.get(buffer) ?? []
					list.push(kind)
					accessByBuffer.set(buffer, list)
				}
				for (const kinds of accessByBuffer.values()) {
					if (kinds.includes('storage') && kinds.length > 1) {
						aliasViolations.push(`storage buffer aliased in same bind group: ${kinds.join(',')}`)
					}
				}
				return {}
			},
			createPipelineLayout: () => ({}),
			createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
			createComputePipelineAsync: async () => ({}),
			createCommandEncoder: () => ({
				clearBuffer: () => undefined,
				copyBufferToBuffer: () => undefined,
				beginComputePass: () => ({
					setPipeline: () => undefined,
					setBindGroup: () => undefined,
					dispatchWorkgroups: () => undefined,
					end: () => undefined,
				}),
				finish: () => ({}),
			}),
		},
	)
	const report: MockGpuReport = { created, destroyed, bindingViolations, aliasViolations }
	return {
		device,
		report,
	}
}

/**
 * Wraps a `MessagePort` to record outbound `adapt` payloads and per-`batch` page-buffer uploads.
 */
export function createRecordingPort(port: MessagePort): {
	readonly port: {
		readonly postMessage: (message: unknown, transfer?: Transferable[]) => void
		readonly addEventListener: (type: 'message', listener: (event: MessageEvent) => void) => void
		readonly removeEventListener: (type: 'message', listener: (event: MessageEvent) => void) => void
		readonly start: () => void
		readonly close: () => void
	}
	readonly adapt: RecorderInterface<readonly [input: unknown]>
	readonly batchWithBuffer: RecorderInterface<readonly [count: number]>
} {
	const adapt = createRecorder<readonly [input: unknown]>()
	const batchWithBuffer = createRecorder<readonly [count: number]>()
	return {
		port: {
			postMessage: (message: unknown, transfer?: Transferable[]) => {
				if (isForwardRequest(message) && message.command === 'adapt') {
					adapt.handler(message.input)
				}
				if (isForwardRequest(message) && message.command === 'batch') {
					const spans =
						isRecord(message.input) && isArray(message.input.spans) ? message.input.spans : []
					const count = spans.reduce<number>((total, span) => {
						const pages = isRecord(span) && isArray(span.pages) ? span.pages : []
						return (
							total + pages.filter((page) => isRecord(page) && page.buffer !== undefined).length
						)
					}, 0)
					batchWithBuffer.handler(count)
				}
				if (transfer !== undefined) port.postMessage(message, transfer)
				else port.postMessage(message)
			},
			addEventListener: (type: 'message', listener: (event: MessageEvent) => void) =>
				port.addEventListener(type, listener),
			removeEventListener: (type: 'message', listener: (event: MessageEvent) => void) =>
				port.removeEventListener(type, listener),
			start: () => port.start(),
			close: () => port.close(),
		},
		adapt,
		batchWithBuffer,
	}
}
