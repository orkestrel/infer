import { computeWGSLPhilox, renderWGSLProgram } from '@orkestrel/wgsl'
import type {
	AdapterPair,
	Architecture,
	CheckpointTensor,
	GGUFTensor,
	GGUFValue,
	ExecutorContext,
	ThreadSetup,
	GoValue,
	BackboneOptions,
	DeviceReading,
	PassDispatch,
	SectionRun,
	SkinnyPass,
	SpanMaskState,
	ThinkOptions,
	ThinkUsage,
	WeightFormat,
	BatchPage,
	BackboneInterface,
	CacheSnapshot,
	DeltaState,
	DraftRound,
	DraftVerdict,
	HostChoiceInput,
	HostReading,
	ImageEmbedding,
	OptimizerStep,
	DeviceLimits,
	DiffuserSchedule,
	DiffuserScheduleOptions,
	DiffuserWeights,
	QuantizationRecipe,
	UNetArchitecture,
	VAEArchitecture,
	MaskFrame,
} from '@src/core'
import type { QuantFormat } from '../../setup.js'
import {
	buildAdamWPasses,
	buildAdamWSlices,
	buildSectionRuns,
	checkCacheFormat,
	checkOptimizerStep,
	computeParameterReading,
	resolveOptimizerStep,
	stepAdamW,
	BACKWARD_LIMITS,
	buildConvolveArguments,
	scanRepetition,
	buildOuterPass,
	buildPassSection,
	buildRecurArguments,
	buildRunCommands,
	buildSelectPasses,
	buildTransposePasses,
	matchesPassAlignment,
	computeDecay,
	computePassSectionLayout,
	computePassStateLayout,
	computeRowScale,
	computeSigmoid,
	computeSoftplus,
	CONVOLUTION_TAPS,
	convolveRows,
	correctLine,
	decayLine,
	FORWARD_CHUNK,
	FORWARD_FAMILIES,
	FORWARD_PROGRAMS,
	FORWARD_TAPER,
	buildDeviceReading,
	inferDeviceTier,
	readDeviceLimits,
	readShaderFeatures,
	recurRows,
	resolveGraphicsDevice,
	resolveRequiredFeatures,
	resolveRequiredLimits,
	Section,
	writeNormedRows,
	writeUnitRows,
	yieldFrame,
	admitHeadRecord,
	alignOffset,
	buildLimitFault,
	buildThreadMessage,
	checkDestroyed,
	checkFaults,
	checkStart,
	checkThreadReply,
	computeDot,
	computeFastExponential,
	createThreadDeadline,
	findTensorOverlap,
	matchesElements,
	buildSchemaKey,
	compareTokenBytes,
	computeMaskLength,
	matchesHexDigit,
	matchesJSONSpace,
	renderMaskFrameKey,
	raceThreadStart,
	readGGUFFile,
	renderNumber,
	requireKernel,
	matchesOutOfVocabulary,
	checkSourceSize,
	checkSourcePiece,
	compressSHA256,
	computePieces,
	finishSHA256,
	PIECE_LIMIT,
	SHA256_START,
	absorbSHA256,
	updateSHA256,
	checkCount,
	buildByteTable,
	buildGGUF,
	buildSourceError,
	checkBackboneOptions,
	checkBytes,
	checkGGUFNumber,
	checkGGUFTensors,
	checkRead,
	checkVocabulary,
	collectEndTokens,
	computeElements,
	computeTensorBytes,
	computeTensorCount,
	computeTensorDimensions,
	decodeQ4K,
	decodeQ50,
	decodeQ6K,
	decodeQ80,
	encodeQ4K,
	encodeQ50,
	encodeQ6K,
	encodeQ80,
	QUANTIZATION_RECIPES,
	QUANTIZATION_VERSION,
	findGGMLType,
	GGML_TYPES,
	GGUF_BLOCKS,
	matchesBlocks,
	readBlockScale,
	readSafetensorsEntry,
	readScaleMin,
	joinBytes,
	buildBaseMetadata,
	configToMetadata,
	createBackbone,
	createDrafter,
	createSampler,
	createSerialExecutor,
	createThreadExecutor,
	createTokenizer,
	END_TOKEN_NAMES,
	encodeGGUFBigInts,
	encodeGGUFNumbers,
	encodeGGUFString,
	encodeGGUFTensor,
	encodeGGUFValue,
	escapePattern,
	extractTruncation,
	findGGUFEncoding,
	findGGUFFormat,
	findMergePair,
	GGUF_CHUNK,
	GGUF_ENCODINGS,
	GGUF_FORMATS,
	dropTensors,
	headRecordToMetadata,
	importBase,
	importShards,
	importTensors,
	interleaveRotary,
	compileSchemaGrammar,
	isInferError,
	sanitizeToolSchema,
	SCHEMA_GRAMMAR_KEYWORDS,
	KERNEL_PAGES,
	InferError,
	listLlamaTensors,
	listQwen35Tensors,
	QWEN35_BOOKKEEPING,
	QWEN35_MTP_TENSORS,
	LLAMA_BOOKKEEPING,
	matchesPrintable,
	matchesTensor,
	matchesTokenBound,
	MemorySource,
	nestEntries,
	readArchitecture,
	checkDrafterBinding,
	computeDrafterLayout,
	computeDrafterPrefix,
	extractDrafterTensors,
	mapDrafterTensors,
	readDrafterArchitecture,
	readSharedEmbedding,
	sumDrafterResults,
	writeDrafterSlices,
	writeDrafterWeights,
	writeSharedEmbedding,
	DRAFTER_TENSORS,
	readGGUF,
	readGGUFHeader,
	readGGUFPrefix,
	readGGUFTensor,
	readHeadRecord,
	readMerges,
	readMetadataBoolean,
	readMetadataInteger,
	readMetadataIntegers,
	readMetadataNumber,
	readMetadataString,
	readMetadataStrings,
	readCheckpoint,
	readSafetensors,
	readSafetensorsSource,
	readShards,
	readTokenizerPre,
	quoteFaultText,
	quantizeBase,
	quantizeTensor,
	reorderDeltaValueColumns,
	reorderDeltaValueRows,
	requireMetadata,
	resolveBaseTensorFormat,
	resolveQuantizedFormat,
	splitPieces,
	streamBase,
	streamPassWeights,
	streamQuantizedBase,
	tokenizerToMetadata,
	transformBaseTensor,
	QWEN35_SPLIT_PATTERN,
	widenHalf,
	narrowHalf,
	widenTensor,
	attendRows,
	buildAttendArguments,
	buildGateArguments,
	buildKernel,
	buildMultiplyArguments,
	buildQuantizeArguments,
	buildVisionAttendArguments,
	computeActivationBytes,
	computeBlockSum,
	computeLaneSum,
	computeQ4_KDot,
	computeQ5_0Dot,
	computeQ6_KDot,
	computeQ8_0Dot,
	computeWeightLayout,
	emitAccess,
	emitBlockClear,
	emitBlockDots,
	emitBlockGroup,
	emitBlockMultiply,
	emitBlockScale,
	emitBlockStep,
	emitBlockWiden,
	emitBytes,
	emitFloat,
	emitHalf,
	emitNarrow,
	emitQ4_KBlock,
	emitQ5_0Block,
	emitQ6_KBlock,
	emitQ8_0Block,
	emitQ8_0Quantize,
	emitQ8_KQuantize,
	emitQuantize,
	emitRoundAway,
	emitRoundHalf,
	emitVector,
	emitWiden,
	emitWords,
	quantizeQ8_0Row,
	quantizeQ8_KRow,
	readEmbeddingRow,
	renderMultiplyExport,
	roundAway,
	roundEven,
	roundHalf,
	THREAD_OPCODES,
	checkContext,
	checkShare,
	checkSignal,
	ARCHITECTURE_FAMILIES,
	BLOCK_TENSORS,
	collectBlockRuns,
	computeActivationOffset,
	computeBlockOffset,
	computeCacheOffset,
	computeChannels,
	computeDeltaCount,
	computeDeltaProjection,
	computeMixers,
	computePower,
	computeProjectedWidth,
	computeProjection,
	LLAMA_BLOCK_TENSORS,
	readArchitectureInteger,
	readDeltaBlock,
	readFamily,
	readMetadataBooleans,
	renderArchitectureKey,
	computeShare,
	computeWeightLength,
	emitAdd,
	emitAddress,
	emitConstant,
	emitFloat64,
	emitGet,
	emitIncrement,
	emitLane,
	emitLoad,
	emitLoop,
	emitMultiplyAdd,
	emitOffset,
	emitPower,
	emitSet,
	emitSimd,
	emitStore,
	emitZero,
	encodeFloat32,
	encodeFloat64,
	encodeName,
	encodeSection,
	encodeSigned,
	encodeUnsigned,
	encodeVector,
	EXPONENTIAL_FAST,
	EXPONENTIAL_OVERFLOW,
	EXPONENTIAL_UNDERFLOW,
	exponentiate,
	emitFastAttend,
	emitFastConvolve,
	emitFastExponential,
	emitFastGate,
	checkSamplerOptions,
	computeDraw,
	computeMasses,
	computeSoftmax,
	computeTopK,
	computeTopP,
	SAMPLER_SELECTION_LIMIT,
	gateRows,
	LITTLE_ENDIAN,
	MEMORY_ALIGNMENT,
	matchesCount,
	matchesReady,
	multiplyBF16Rows,
	multiplyRows,
	readExport,
	renderThreadFault,
	scatterExpertRows,
	resolveThreadSize,
	resolveThreadTimeout,
	describeThreadProgram,
	checkIsolation,
	checkThreadFault,
	checkThreadProgram,
	recordThreadFault,
	rejectOnAbort,
	createThreadStatus,
	THREAD_FAULT_LIMIT,
	THREAD_STATUS_SLOTS,
	THREAD_TIMEOUT,
	wrapThreadError,
	admitJudgeRequest,
	buildHeadAnswer,
	buildHeadGGUF,
	checkForward,
	checkHeadWeights,
	digestBytes,
	streamWeights,
	computeMemoryLayout,
	Kernel,
	buildChatMessages,
	computeMemoryLength,
	computePassTable,
	computeRotaryTable,
	computeSharedPrefix,
	computeSignature,
	buildCompletion,
	checkGeneration,
	computeStopHoldback,
	UTF8_ENCODER,
	HEAD_TENSORS,
	matchesHeadLabels,
	MEMORY_PAGE,
	readHeadWeights,
	readNamedTensor,
	renderQuestion,
	writeWeights,
	yieldTurn,
	biasLogits,
	adjustSelectLogits,
	checkSelectAdjustment,
	collectSelectEntries,
	computeAdjustedLogit,
	mergeSelectCandidates,
	resolveSelectAdjustment,
	PRESENCE_WINDOW,
	computeMinP,
	penalizeLogits,
	resolveProviderSampler,
	checkProviderOptions,
	encodeProviderPrompt,
	buildTokenPrefixTable,
	checkProviderRequest,
	computeCommonPrefixBytes,
	truncateSequence,
	computeCompletionUsage,
	computeThinkLimit,
	computeThinkUsage,
	GGUF_KEYS,
	INFER_PROVIDER_SAMPLER,
	buildRangeHeaders,
	createHTTPSource,
	HTTPSource,
	readResponseBytes,
	renderRangeResponse,
	requestRange,
	computeImageGrid,
	normalizeRaster,
	prepareImage,
	checkRound,
	computeDeltaStateSizes,
	computeRotaryAxes,
	computeRotaryPositions,
	computeRoundLayout,
	copyDeltaState,
	countSequenceRows,
	matchesSequenceEntry,
	matchesSequenceImage,
	readRotarySections,
	restoreDeltaState,
	ROUND_ROWS,
	writeSequenceRows,
	checkEncoderImage,
	checkEncoderOptions,
	checkVisionCommand,
	checkVisionContext,
	computeGELU,
	buildGELUTable,
	computeTableGELU,
	biasRows,
	buildActivateArguments,
	buildBiasArguments,
	buildCenterArguments,
	buildCopyArguments,
	copyRows,
	splitFloat64,
	computePatchAngles,
	computePatchOrder,
	computePatchPositions,
	computeProjectorLayout,
	computeVisionLayout,
	listProjectorRegions,
	listProjectorShapes,
	readProjector,
	readProjectorNumbers,
	rotatePatchRows,
	writeLayerNormRows,
	writePatchRows,
	writeProjectorWeights,
	buildGoTool,
	buildPromptResult,
	buildQwen35Prompt,
	buildToolCallParts,
	checkTemplateSpecials,
	collectSpecialTexts,
	compareGoKeys,
	computeHeldSuffix,
	decodeGoXML,
	findImageTag,
	findSpecialToken,
	matchesLiteralRange,
	penalizePresence,
	QWEN35_IDENTIFIER_PATTERN,
	readToolCall,
	renderGoFloat,
	renderGoJSON,
	renderGoString,
	renderGoValue,
	renderImageTags,
	renderQwen35Prompt,
	renderToolCall,
	sliceTextRanges,
	sliceTokenPieces,
	spaceGoJSON,
	splitQwen35Reasoning,
	trimGoSpace,
	typeToolArgument,
	buildImageSequence,
	buildProviderSequence,
	checkImageChatOptions,
	checkImageTokens,
	collectImageFiles,
	createEncoder,
	createQwen35Format,
	encodeImageFiles,
	encodeImages,
	buildPDFSourceFault,
	resolvePDFPages,
	renderPDFImages,
	encodePDFPage,
	encodePDFPages,
	extractPDFPages,
	findImageChatTokens,
	ATTEND_TILE,
	buildVisionTileArguments,
	computeVisionRuns,
	emitAttend,
	emitAttendTile,
	emitMember,
	emitPositions,
	emitTileItem,
	Adapter,
	applyAdapterPair,
	applyLayerAdapters,
	buildLoraPasses,
	checkAdapterBinding,
	checkAdapterOptions,
	chooseDevice,
	computePassAdapterLayout,
	computePassSubmissions,
	computeRowPasses,
	PASS_PROGRAMS,
	PASS_GEMM_MIN,
	PASS_SKINNY_RANK,
	PASS_SKINNY_SPAN,
	PASS_BANK_CAP,
	planPassBanks,
	planPassCaches,
	planPassRotary,
	planPasses,
	resolvePassBank,
	readAdapter,
	resolvePassProgram,
	resolveSkinnyPass,
	fusePasses,
	checkTrainPlan,
	computeDither,
	computeSectionOrdinal,
	decodeCompactTensor,
	DITHER_SNAP,
	encodeCompactTensor,
	mixHash,
	SECTION_TARGETS,
	SEED_LIMIT,
	DELTA_WY_CHUNK,
	backwardDeltaDecay,
	backwardDeltaLogDecay,
	backwardDeltaWY,
	computeDeltaLogDecay,
	createDeltaWYScratch,
	forwardDeltaWY,
	stepDeltaSpan,
	addRows,
	addScaledSlice,
	ATTEND_LOCALS,
	backwardExpertRouter,
	buildExpertArguments,
	compileKernel,
	computeExpertRoute,
	computeLookaheadExperts,
	computeLookaheadResult,
	decodeFloatBits,
	emitAttendPrologue,
	forwardExperts,
	GGUF_ALIGNMENT,
	quantizeInputRows,
	readArchitectureScales,
	readFloatBits,
	readMoEBlock,
	readSection,
	resolveArchitectureScales,
	scaleSlice,
	TOKENIZER_PATTERNS,
	WASM_OPCODES,
	buildAttendPass,
	buildAttentionPasses,
	buildCopyPass,
	buildFeedPasses,
	buildExpertFeedPasses,
	buildExpertLoraPasses,
	buildExpertPass,
	buildFactorPass,
	buildMixturePass,
	buildPassWeights,
	buildResidualPasses,
	buildRotatePass,
	buildRoutePasses,
	buildRouterPasses,
	computeExpertScratch,
	computeLedgerLength,
	isStackedTarget,
	readExpertLedger,
	repackQ8_0Run,
	STACKED_TARGETS,
	UPLOAD_CHUNK,
	buildPassValues,
	PASS_SHAPES,
	computeCacheRowBytes,
	writeCacheRow,
	readCacheRow,
	WASM_SIMD,
	WASM_TYPES,
	emitFastBlockGemv,
	emitFastBlockMultiply,
	adapterToOptions,
	applyBatchPageRows,
	collectBuffers,
	computeCachedSpans,
	extractBatchPageRows,
	extractCachedDigests,
	extractPieceBytes,
	sectionToOptions,
	chooseHost,
	computeBindingKey,
	computeDeltaSnapshotBytes,
	computeDraftCount,
	computeRoundSeed,
	computeTokenConfidence,
	decodeCacheSnapshot,
	decodeDeltaSnapshot,
	decodeDraftRound,
	decodeDraftVerdict,
	decodeHostReading,
	decodeImageEmbedding,
	encodeCacheSnapshot,
	encodeDeltaSnapshot,
	encodeDraftRound,
	encodeDraftVerdict,
	encodeHostReading,
	encodeImageEmbedding,
	computePrefixStamp,
	computeResidual,
	coupleProposal,
	readHostSimd,
	HOST_SIMDS,
	CLIP_CONTEXT_LENGTH,
	DIFFUSER_ALIGNMENT,
	DIFFUSER_BANK_LIMIT,
	DIFFUSER_NOISE_KEY,
	DIFFUSER_NOISE_STREAM,
	DIFFUSER_STEP_STREAM,
	readCLIPArchitecture,
	readUNetArchitecture,
	readVAEArchitecture,
	readDiffuserScheduleOptions,
	readCLIPTokenizerSource,
	permuteConvWeights,
	normalizeCLIPTensorName,
	normalizeUNetTensorName,
	normalizeLDMResNetTail,
	normalizeVAETensorName,
	inferDiffuserArchitecture,
	computeDiffuserLayout,
	CLIPTokenizer,
	readDiffuserComponent,
	readDiffuserSafetensors,
	readDiffuserShards,
	packDiffuserWeights,
	loadDiffuserSource,
	computeDiffuserAlphas,
	computeScheduleTimesteps,
	buildEulerSteps,
	buildDDIMSteps,
	buildLCMSteps,
	resolveDiffuserSchedule,
	sampleDiffuserNoise,
	computeTimestepEmbedding,
	buildHalfTable,
	checkDiffuserOptions,
	checkDiffuserRequest,
	checkDiffuserWeights,
	computeGroupNorm,
	computeLayerNorm,
	computeSiLU,
	computeReLU,
	computeQuickGELU,
	computeExactGELU,
	computeGEGLU,
	upsampleNearest2x,
	concatChannels,
	attendDiffuser,
	packIm2ColStrip,
	rasterizeVAEOutput,
	planDiffuserBanks,
	BYTE_LEVEL_PATTERN,
	CLIP_PATTERN,
	DIGIT_PATTERN,
	QWEN35_PATTERN,
} from '@src/core'
import type { JudgeRequest } from '@orkestrel/agent'
import { isJudgeError } from '@orkestrel/agent'
import { MAX_TIMEOUT_MS } from '@orkestrel/timeout'
import { decodeBase64, encodeBase64, encodeHex } from '@orkestrel/codec'
import { createPNGDecoder, createPNGEncoder } from '@orkestrel/image'
import type { PDFJob } from '@orkestrel/pdf'
import {
	computePDFGrid,
	createPDFDocument,
	createPDFPageAnalyzer,
	createPDFPageRenderer,
	executePDFJob,
	inferPDFPageCategory,
	isPDFError,
	PDF_GRID_PRESET_TOKENS,
	PDFInMemorySource,
} from '@orkestrel/pdf'
import { beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	buildFixtureAdapterGGUF,
	buildAdapterPair,
	buildQ8SlotTestBase,
	buildMoEBase,
	buildMoEMetadata,
	buildChatBaseCheckpoint,
	buildChatBaseTokenizerJSON,
	buildConfigJSON,
	buildFixtureAdded,
	buildFixtureCheckpoint,
	buildFixtureEntries,
	buildTinyAdapterGGUF,
	computeAdapterReference,
	computeRelativeError,
	buildFixtureModel,
	buildFixtureOutput,
	buildFixtureTensor,
	buildFixtureTokens,
	buildFixtureTypes,
	buildFixtureValues,
	buildHandGGUF,
	buildFixtureSafetensors,
	buildSafetensorsHeader,
	buildShardIndex,
	buildShardNames,
	buildShards,
	buildCompressedBase,
	buildSectionEntry,
	buildCompressedWeights,
	buildQuantBlock,
	buildQuantData,
	captureHeaderRefusal,
	generateBase,
	OFFSET_SHIFTS,
	QUANT_FORMATS,
	buildTinyChatBase,
	buildTinyWeights,
	buildTokenizerConfigJSON,
	buildFixtureTokenizerJSON,
	buildTokenizerMetadata,
	CHAT_BASE_TEMPLATE,
	COMPLETION_CASES,
	splitCompletionBytes,
	streamCompletion,
	createRecordingSource,
	encodeBF16,
	flipTensorBit,
	QUANT_MOE_ARCHITECTURE,
	TINY_MOE_ARCHITECTURE,
	matchesBits,
	PARITY_STATES,
	readTinyTensor,
	TINY_CONFIG,
	TINY_TENSORS,
	encodeFixtureValues,
	FIXTURE_INV_FREQ,
	encodeHandString,
	encodeHandUnsigned,
	FIXTURE_MERGES,
	FIXTURE_SPECIAL,
	FIXTURE_TARGETS,
	FIXTURE_TENSORS,
	GGUF_REFUSALS,
	HOSTILE_LAYERS,
	HAND_DATA,
	HAND_FILE,
	HAND_METADATA,
	HEAD_RECORD_FIXTURE,
	createContext,
	createWASMMemory,
	createVisionContext,
	buildGELUProbes,
	readRegion,
	SMOLLM_ARCHITECTURE,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	LAYOUT_ARCHITECTURE,
	LAYOUT_FORMATS,
	buildHybridBase,
	buildHybridMetadata,
	buildQwen35Header,
	buildQwen35Tensors,
	HYBRID_ARCHITECTURE,
	QWEN35_ARCHITECTURE,
	QWEN35_SIZE,
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	createBlockContext,
	writeActivationRows,
	buildLayoutTensors,
	buildHeadFixture,
	buildTinyBase,
	writeMoEFormatSlice,
	countYieldsBeforeTimer,
	JUDGE_QUESTIONS,
	MALFORMED_PROGRAMS,
	SLOT_PROGRAM,
	TINY_ARCHITECTURE,
	SAMPLER_BOUNDARIES,
	SAMPLER_REFUSALS,
	CHAT_TEMPLATE_MESSAGES,
	createBackboneOptions,
	createInertHost,
	buildProviderChatBase,
	GENERATION_CHAT_PROMPT,
	loadThreadRecorder,
	PROVIDER_ADMISSIONS,
	PROVIDER_MESSAGES,
	PROVIDER_REFUSALS,
	RECORDED_FAILURES,
	createRangeFetch,
	convolveHybridColumns,
	recurHybridHead,
	TINY_HYBRID_ARCHITECTURE,
	drawIntegers,
	SHA256_VECTORS,
	IMAGE_DIGEST,
	IMAGE_PROJECTOR,
	readPNGFixture,
	buildTinyHybridBase,
	buildTinyHybridSafetensors,
	buildTinyMTPSafetensors,
	collectDrafterGeneration,
	DRAFTER_PROMPT,
	wrapByteSource,
	TINY_HYBRID_LIMIT,
	buildTinyDrafterFile,
	buildTinyInlineDrafterBundle,
	createTrackingSource,
	buildDrafterStates,
	buildRotaryHybridBase,
	buildSequenceImage,
	createRoundOptions,
	ROTARY_HYBRID_SECTIONS,
	buildTinyImage,
	buildTinyProjector,
	createEncoderOptions,
	readProjectorTensor,
	TINY_PROJECTORS,
	QWEN35_ARGUMENT_TYPES,
	QWEN35_REFUND_JSON,
	QWEN35_REFUND_TOOL,
	QWEN35_RENDERS,
	buildImageChatBase,
	createThinklessTokenizer,
	buildTinyHybridChatBase,
	createImageChat,
	createRecordingAdapter,
	createRecordingExecutor,
	IMAGE_CHAT_ENCODER_LIMIT,
	IMAGE_CHAT_PROJECTOR,
	countSequence,
	PASS_LIMITS,
	computeReferenceDither,
	computeReferenceHash,
	computeReferenceHoldback,
	computeDeltaSequentialReference,
	buildDiffuserArchitecture,
	buildDiffuserFixture,
	CLIP_FIXTURE_MERGES,
	CLIP_FIXTURE_TOKENS,
	computeReferenceAttention,
	computeReferenceConv2d,
	computeReferenceGEGLU,
	computeReferenceGroupNorm,
	computeReferenceLayerNorm,
	computeReferenceTimestep,
	computeReferenceUpsample2x,
	convertNCHWToRGB,
	buildSeededWords,
} from '../../setup.js'
import { isRecord, parseJSONAs, seededRandom } from '@orkestrel/contract'
import {
	captureError,
	createHostileValues,
	createRecorder,
	invokeUnchecked,
	requireValue,
	waitForDelay,
} from '@orkestrel/test'

describe('computeImageGrid', () => {
	it.each([
		[32, 32, 96, 96, 9],
		[50, 50, 96, 96, 9],
		[80, 80, 96, 96, 9],
		[96, 96, 96, 96, 9],
		[100, 100, 96, 96, 9],
		[256, 256, 256, 256, 64],
		[640, 480, 640, 480, 300],
		[800, 600, 800, 608, 475],
		[1024, 768, 1024, 768, 768],
		[1920, 1080, 1920, 1088, 2040],
		[2048, 2048, 2048, 2048, 4096],
		[4000, 3000, 2336, 1760, 4015],
		[1000, 4, 992, 32, 31],
		[80, 400, 64, 384, 24],
		[2, 2, 96, 96, 9],
		[13, 11, 128, 96, 12],
	])(
		'sizes a %i by %i image at %i by %i pixels, %i tokens',
		(width, height, preparedWidth, preparedHeight, tokens) => {
			const grid = computeImageGrid(width, height, IMAGE_PROJECTOR)
			expect(grid).toStrictEqual({
				width: preparedWidth,
				height: preparedHeight,
				columns: preparedWidth / 32,
				rows: preparedHeight / 32,
			})
			expect(grid.columns * grid.rows).toBe(tokens)
		},
	)

	it('refuses a side or a projector field that is not a positive integer, naming each', () => {
		expect(
			captureError(() => computeImageGrid(0, 1.5, { ...IMAGE_PROJECTOR, merge: 0 })),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { width: 0, height: 1.5, merge: 0 },
		})
	})
})

describe('normalizeRaster', () => {
	it('writes three planes of each sample over 255, less its mean, over its scale, in single precision', () => {
		const pixel = {
			width: 1,
			height: 1,
			samples: Uint8Array.of(0, 128, 255),
		}
		// 128 / 255 rounds to 8421505 / 2^24; less 0.5 leaves 32897 / 2^24, which over 0.5 is 65794 / 2^24.
		expect(Array.from(normalizeRaster(pixel, IMAGE_PROJECTOR))).toStrictEqual([
			-1,
			65794 / 2 ** 24,
			1,
		])
		const pair = {
			width: 2,
			height: 1,
			samples: Uint8Array.of(255, 255, 255, 0, 0, 0),
		}
		const projector = {
			...IMAGE_PROJECTOR,
			mean: [0, 0.5, 1],
			scale: [1, 0.5, 0.25],
		}
		expect(Array.from(normalizeRaster(pair, projector))).toStrictEqual([1, 0, 1, -1, 0, -4])
	})

	it('refuses an invalid raster with ARGUMENT', () => {
		const error = captureError(() =>
			normalizeRaster({ width: 1, height: 1, samples: new Uint8Array(2) }, IMAGE_PROJECTOR),
		)
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})

	it('refuses a mean that does not hold three numbers', () => {
		const pixel = { width: 1, height: 1, samples: new Uint8Array(3) }
		expect(
			captureError(() =>
				normalizeRaster(pixel, {
					...IMAGE_PROJECTOR,
					mean: [0.5, 0.5],
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { mean: 2 },
		})
	})
})

describe('prepareImage', () => {
	it('enlarges a small uniform image to its grid and normalizes every value alike', () => {
		const image = prepareImage(
			{ width: 2, height: 2, samples: new Uint8Array(12).fill(128) },
			IMAGE_PROJECTOR,
		)
		expect(image.grid).toStrictEqual({
			width: 96,
			height: 96,
			columns: 3,
			rows: 3,
		})
		expect(image.values.length).toBe(3 * 96 * 96)
		expect(image.values.every((value) => value === 65794 / 2 ** 24)).toBe(true)
	})

	it('normalizes an image already at its grid size from its own samples, with no resize', () => {
		const raster = {
			width: 128,
			height: 64,
			samples: Uint8Array.from({ length: 128 * 64 * 3 }, (_, index) => (index * 7) % 256),
		}
		const image = prepareImage(raster, IMAGE_PROJECTOR)
		expect(image.grid).toStrictEqual({
			width: 128,
			height: 64,
			columns: 4,
			rows: 2,
		})
		expect(image.values).toStrictEqual(normalizeRaster(raster, IMAGE_PROJECTOR))
	})

	it('refuses an invalid raster with ARGUMENT', () => {
		const error = captureError(() =>
			prepareImage({ width: 0, height: 1, samples: new Uint8Array(0) }, IMAGE_PROJECTOR),
		)
		expect(isInferError(error) && error.code).toBe('ARGUMENT')
	})

	it('prepares the rgb8 fixture to the values whose digest Chromium reads too', async () => {
		const files = import.meta.glob<string>('../../fixtures/png/rgb8.png', {
			query: '?inline',
			import: 'default',
			eager: true,
		})
		const image = prepareImage(
			createPNGDecoder(readPNGFixture(requireValue(files['../../fixtures/png/rgb8.png'])), {
				checksum: false,
				strict: false,
			}).decode(),
			IMAGE_PROJECTOR,
		)
		expect(image.grid).toStrictEqual({
			width: 128,
			height: 96,
			columns: 4,
			rows: 3,
		})
		expect(await digestBytes(new Uint8Array(Float32Array.from(image.values).buffer))).toBe(
			IMAGE_DIGEST,
		)
	})

	it('decodes, prepares, and encodes the CgBI apple fixture and diverges on a 1-sample mutation', async () => {
		const files = import.meta.glob<string>('../../fixtures/png/apple.png', {
			query: '?inline',
			import: 'default',
			eager: true,
		})
		const encoded = requireValue(files['../../fixtures/png/apple.png'])
		const bytes = Uint8Array.from(readPNGFixture(encoded))
		expect(bytes.byteLength).toBe(661)
		expect(await digestBytes(bytes)).toBe(
			'6021e1f6251fc9066c4b446a7f97999eac6202e32d388bbe5e484caa01bbe6d4',
		)
		const raster = createPNGDecoder(bytes, { checksum: false, strict: false }).decode()
		expect([raster.width, raster.height, raster.samples.length]).toStrictEqual([13, 11, 429])
		const image = prepareImage(raster, IMAGE_PROJECTOR)
		expect(image.grid).toStrictEqual({ width: 128, height: 96, columns: 4, rows: 3 })
		const imageDigest = await digestBytes(new Uint8Array(Float32Array.from(image.values).buffer))
		expect(imageDigest).toBe('74319599ad1d9721c469107cdbb5cf9b628674a6cf876a23feabab1eadef1308')

		const movedSamples = raster.samples.slice()
		movedSamples[0] = ((movedSamples[0] ?? 0) + 1) & 255
		const movedImage = prepareImage({ ...raster, samples: movedSamples }, IMAGE_PROJECTOR)
		const movedDigest = await digestBytes(
			new Uint8Array(Float32Array.from(movedImage.values).buffer),
		)
		expect(movedDigest).toBe('3db682ab8487c189ea78444900cf5c61b8ad001d050367d2f3d480ffee8048ce')
		expect(movedDigest).not.toBe(imageDigest)

		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const embeddings = await encodeImages(
			[
				{
					id: 'm1',
					role: 'user',
					content: 'a',
					images: [encoded.slice(encoded.indexOf(',') + 1)],
				},
			],
			encoder,
		)
		const direct = await encoder.encode(prepareImage(raster, IMAGE_CHAT_PROJECTOR))
		const movedEncoded = await encoder.encode(
			prepareImage({ ...raster, samples: movedSamples }, IMAGE_CHAT_PROJECTOR),
		)
		expect(embeddings).toStrictEqual([direct])
		expect(movedEncoded.digest).not.toBe(direct.digest)
	})
})

describe('byte and range helpers', () => {
	it('aligns an offset up to the next multiple', () => {
		expect([0, 1, 32, 33, 64].map((offset) => alignOffset(offset, 32))).toStrictEqual([
			0, 32, 32, 64, 64,
		])
		expect([0, 1, 16, 17].map((offset) => alignOffset(offset, MEMORY_ALIGNMENT))).toStrictEqual([
			0, 16, 16, 32,
		])
	})

	it('counts elements and tensor bytes', () => {
		expect(computeElements([576, 49152])).toBe(28_311_552)
		expect(computeElements([])).toBe(1)
		const tensor: GGUFTensor = {
			name: 'w',
			dimensions: [3, 2],
			format: 'BF16',
			offset: 0,
		}
		expect(computeTensorBytes(tensor)).toBe(12)
		expect(computeTensorBytes({ ...tensor, format: 'F32' })).toBe(24)
	})

	it('quotes and caps untrusted text', () => {
		expect(quoteFaultText('blk.0')).toBe('"blk.0"')
		expect(quoteFaultText('"\n')).toBe('"\\"\\n"')
		expect(quoteFaultText('x'.repeat(500)).length).toBeLessThan(80)
	})

	it('throws ABORT for an aborted signal and nothing otherwise', () => {
		const reason = new Error('stop')
		expect(() => checkSignal(AbortSignal.abort(reason), 'The read')).toThrow(
			expect.objectContaining({ code: 'ABORT', cause: reason }),
		)
		expect(() => checkSignal(new AbortController().signal, 'The read')).not.toThrow()
		expect(() => checkSignal(undefined, 'The read')).not.toThrow()
	})

	it('refuses a malformed range with ARGUMENT and a range past the end with SOURCE', () => {
		expect(() => checkRead(0, 4, 4)).not.toThrow()
		expect(() => checkRead(4, 0, 4)).not.toThrow()
		for (const [offset, length] of [
			[-1, 1],
			[0.5, 1],
			[0, -1],
			[Number.NaN, 1],
			[0, Number.POSITIVE_INFINITY],
		] as const) {
			expect(() => checkRead(offset, length, 4)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() => checkRead(1, 4, 4)).toThrow(expect.objectContaining({ code: 'SOURCE' }))
	})

	it('refuses a source size that is not a non-negative integer with ARGUMENT, naming the source', () => {
		expect(checkSourceSize(0, 'A file source')).toBeUndefined()
		expect(checkSourceSize(Number.MAX_SAFE_INTEGER, 'A file source')).toBeUndefined()
		for (const size of [-1, 0.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53]) {
			expect(captureError(() => checkSourceSize(size, 'An HTTP source'))).toMatchObject({
				code: 'ARGUMENT',
				context: { size },
				message: `An HTTP source takes a non-negative integer size; it received ${String(size)}.`,
			})
		}
		expect(
			captureError(() => invokeUnchecked(undefined, checkSourceSize, ['7', 'A file source'])),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { size: '7' },
			message: 'A file source takes a non-negative integer size; it received 7.',
		})
	})

	it('keeps an infer error, maps an aborted signal to ABORT, and wraps the rest as SOURCE', () => {
		const owned = new InferError('Owned.', { code: 'FORMAT' })
		expect(buildSourceError(owned, 'x')).toBe(owned)
		const host = new Error('ENOENT')
		expect(buildSourceError(host, 'Unreadable.')).toMatchObject({
			code: 'SOURCE',
			message: 'Unreadable.',
			cause: host,
		})
		const reason = new Error('stop')
		expect(buildSourceError(host, 'x', AbortSignal.abort(reason))).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
	})

	it('reports an aborted read as ABORT even when the host rejects with an infer error reason', () => {
		const reason = new InferError('caller reason', { code: 'FORMAT' })
		const aborted = buildSourceError(reason, 'x', AbortSignal.abort(reason))
		expect(aborted).not.toBe(reason)
		expect(aborted).toMatchObject({ code: 'ABORT', cause: reason })
		const owned = new InferError('Short read.', { code: 'SOURCE' })
		expect(buildSourceError(owned, 'x', new AbortController().signal)).toBe(owned)
	})

	it('joins byte arrays in order', () => {
		expect(
			Array.from(joinBytes([Uint8Array.of(1), new Uint8Array(0), Uint8Array.of(2, 3)])),
		).toStrictEqual([1, 2, 3])
		expect(joinBytes([]).length).toBe(0)
	})

	it('finds encodings and formats by identifier and nothing else', () => {
		for (const [name, code] of Object.entries(GGUF_ENCODINGS))
			expect(findGGUFEncoding(code)).toBe(name)
		for (const [name, code] of Object.entries(GGUF_FORMATS)) expect(findGGUFFormat(code)).toBe(name)
		expect(findGGUFEncoding(13)).toBeUndefined()
		expect(findGGUFEncoding(-1)).toBeUndefined()
		expect(findGGUFFormat(2)).toBeUndefined()
	})
})

describe('readGGUFHeader', () => {
	it('reads every encoding, the tensors, and the data offset of a hand-written file', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const header = readGGUFHeader(bytes)
		expect(header.version).toBe(3)
		expect(header.metadata).toStrictEqual(HAND_METADATA)
		expect([...header.metadata.keys()]).toStrictEqual([...HAND_METADATA.keys()])
		expect(header.tensors).toStrictEqual([
			{ name: 'w', dimensions: [2, 3], format: 'F32', offset: 0 },
			{ name: 'b', dimensions: [4], format: 'BF16', offset: 32 },
		])
		expect(header.offset).toBe(bytes.length - HAND_DATA.length)
		expect(header.offset % 32).toBe(0)
	})

	it('reads version 2, which shares the version 3 layout', () => {
		expect(readGGUFHeader(buildHandGGUF({ version: 2 })).version).toBe(2)
	})

	it('reads a header from a prefix when the file size is given', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const header = readGGUFHeader(bytes.slice(0, bytes.length - HAND_DATA.length), bytes.length)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(['w', 'b'])
	})

	it.each(GGUF_REFUSALS)('refuses %s with FORMAT', (_, bytes) => {
		expect(() => readGGUFHeader(bytes)).toThrow(
			expect.objectContaining({ name: 'InferError', code: 'FORMAT' }),
		)
	})

	it('records the byte a truncated header needs, and only for a truncation', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		expect(() => readGGUFHeader(bytes.slice(0, 60), bytes.length)).toThrow(
			expect.objectContaining({
				code: 'FORMAT',
				context: expect.objectContaining({ end: 64 }),
			}),
		)
		expect(extractTruncation(new InferError('x', { code: 'FORMAT', context: { end: 64 } }))).toBe(
			64,
		)
		expect(extractTruncation(new InferError('x', { code: 'FORMAT' }))).toBeUndefined()
		expect(
			extractTruncation(new InferError('x', { code: 'SOURCE', context: { end: 4 } })),
		).toBeUndefined()
		expect(extractTruncation(new Error('x'))).toBeUndefined()
		expect(() => checkBytes(new DataView(new ArrayBuffer(4)), 2, 4)).toThrow(
			expect.objectContaining({
				code: 'FORMAT',
				context: { offset: 2, end: 6, available: 4 },
			}),
		)
	})
})

describe('readGGUF', () => {
	it('grows a short prefix until the header fits and reads only from the start', async () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const { source, recorder } = createRecordingSource(bytes)
		const header = await readGGUFPrefix(source, 16)
		expect(header).toStrictEqual(readGGUFHeader(bytes))
		expect(recorder.count).toBeGreaterThan(1)
		expect(recorder.calls.every(([offset]) => offset === 0)).toBe(true)
		const lengths = recorder.calls.map(([, length]) => length)
		expect(
			lengths
				.slice(1)
				.every((length, index) => length >= 2 * (lengths[index] ?? 0) || length === bytes.length),
		).toBe(true)
	})

	it('reads a header longer than the first chunk without reading the data', async () => {
		const tokens = Array.from({ length: 200_000 }, (_, index) => `token${index}`)
		const data = new Uint8Array(8 * 1024 * 1024)
		const bytes = buildGGUF(
			new Map<string, GGUFValue>([
				['tokenizer.ggml.tokens', { encoding: 'array', element: 'string', value: tokens }],
			]),
			[
				{
					name: 'w',
					dimensions: [data.length / 4],
					format: 'F32',
					offset: 0,
				},
			],
			data,
		)
		const { source, recorder } = createRecordingSource(bytes)
		const header = await readGGUF(source)
		expect(header.metadata.get('tokenizer.ggml.tokens')).toStrictEqual({
			encoding: 'array',
			element: 'string',
			value: tokens,
		})
		expect(recorder.calls[0]).toStrictEqual([0, GGUF_CHUNK])
		expect(recorder.calls.every(([, length]) => length < bytes.length)).toBe(true)
	})

	it('reads a file shorter than the first chunk in one read', async () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const { source, recorder } = createRecordingSource(bytes)
		await readGGUF(source)
		expect(recorder.calls).toStrictEqual([[0, bytes.length]])
	})

	it('refuses a file whose header is truncated at its end', async () => {
		await expect(
			readGGUF(new MemorySource(buildHandGGUF(HAND_FILE).slice(0, 60))),
		).rejects.toMatchObject({
			code: 'FORMAT',
		})
	})

	it('rejects with ABORT for an aborted signal', async () => {
		await expect(
			readGGUF(new MemorySource(buildHandGGUF(HAND_FILE)), AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('reads and widens a tensor through a byte source', async () => {
		const source = new MemorySource(buildHandGGUF(HAND_FILE))
		const header = await readGGUF(source)
		const [weights, bias] = header.tensors
		if (weights === undefined || bias === undefined)
			throw new Error('The hand file holds two tensors.')
		expect(Array.from(await readGGUFTensor(source, header, weights))).toStrictEqual([
			1, 2, 3, 4, 5, 6,
		])
		expect(Array.from(await readGGUFTensor(source, header, bias))).toStrictEqual([1, -2, 0.5, 3])
	})
})

describe('readGGUFFile', () => {
	it('reads every byte in one read, digests them, and reads the header', async () => {
		const bytes = buildHandGGUF(HAND_FILE)
		const { source, recorder } = createRecordingSource(bytes)
		const [read, digest, header] = await readGGUFFile(source, 'The test load')
		expect(read).toStrictEqual(bytes)
		expect(recorder.calls).toStrictEqual([[0, bytes.length]])
		expect(digest).toBe(await digestBytes(bytes))
		expect(header).toStrictEqual(readGGUFHeader(bytes))
	})

	it('names its subject when the signal aborts during the read, before it reads the header', async () => {
		const controller = new AbortController()
		const reason = new Error('stopped during the read')
		const memory = new MemorySource(UTF8_ENCODER.encode('not a GGUF file'))
		await expect(
			readGGUFFile(
				{
					size: memory.size,
					read: async (offset: number, length: number) => {
						controller.abort(reason)
						return memory.read(offset, length)
					},
				},
				'The head load',
				controller.signal,
			),
		).rejects.toMatchObject({
			code: 'ABORT',
			message: 'The head load was aborted.',
			cause: reason,
		})
	})

	it('refuses bytes that are not GGUF with FORMAT, and a signal aborted before the read with ABORT', async () => {
		await expect(
			readGGUFFile(new MemorySource(UTF8_ENCODER.encode('abc')), 'The test load'),
		).rejects.toMatchObject({ code: 'FORMAT' })
		await expect(
			readGGUFFile(
				new MemorySource(buildHandGGUF(HAND_FILE)),
				'The test load',
				AbortSignal.abort(),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('widenTensor', () => {
	it('widens BF16 as the high half of an f32', () => {
		expect(
			Array.from(
				widenTensor(Uint8Array.of(0x80, 0x3f, 0x00, 0xc0, 0x80, 0x7f, 0x80, 0xff), 'BF16'),
			),
		).toStrictEqual([1, -2, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])
		expect(Object.is(widenTensor(Uint8Array.of(0x00, 0x80), 'BF16')[0], -0)).toBe(true)
	})

	it('widens F16 across normal, subnormal, signed zero, infinite, and NaN values', () => {
		expect(widenHalf(0x3c00)).toBe(1)
		expect(widenHalf(0xc000)).toBe(-2)
		expect(widenHalf(0x7bff)).toBe(65_504)
		expect(widenHalf(0x0001)).toBe(2 ** -24)
		expect(widenHalf(0x0400)).toBe(2 ** -14)
		expect(Object.is(widenHalf(0x8000), -0)).toBe(true)
		expect(widenHalf(0x7c00)).toBe(Number.POSITIVE_INFINITY)
		expect(widenHalf(0xfc00)).toBe(Number.NEGATIVE_INFINITY)
		expect(widenHalf(0x7e00)).toBeNaN()
		expect(Array.from(widenTensor(Uint8Array.of(0x00, 0x3c, 0x00, 0x38), 'F16'))).toStrictEqual([
			1, 0.5,
		])
	})

	it('widens BF16 and F16 to the same values from an even and an odd byte offset', () => {
		expect(LITTLE_ENDIAN).toBe(new DataView(Uint16Array.of(1).buffer).getUint16(0, true) === 1)
		const values = buildFixtureValues(4, 33)
		for (const format of ['BF16', 'F16'] as const) {
			const encoded = encodeFixtureValues(values, format)
			const even = new Uint8Array(encoded.length + 2)
			even.set(encoded, 2)
			const odd = new Uint8Array(encoded.length + 1)
			odd.set(encoded, 1)
			const expected = widenTensor(Uint8Array.from(encoded), format)
			expect(Array.from(expected)).toStrictEqual(values)
			expect(widenTensor(even.subarray(2), format)).toStrictEqual(expected)
			expect(widenTensor(odd.subarray(1), format)).toStrictEqual(expected)
		}
	})

	it('reads F32 little-endian from an unaligned view', () => {
		const backing = new Uint8Array(9)
		backing.set(new Uint8Array(Float32Array.of(1.5, -3).buffer), 1)
		expect(Array.from(widenTensor(backing.subarray(1), 'F32'))).toStrictEqual([1.5, -3])
	})

	it('refuses data that is not a whole number of elements', () => {
		expect(() => widenTensor(Uint8Array.of(1, 2, 3), 'BF16')).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('helpers ggml type names and block geometry', () => {
	it('names every ggml type by its identifier and no retired one', () => {
		for (const [name, code] of Object.entries(GGML_TYPES)) expect(findGGMLType(code)).toBe(name)
		for (const code of [4, 5, 31, 32, 33, 36, 37, 38, 44, 99, -1, 0.5]) {
			expect(findGGMLType(code)).toBeUndefined()
		}
	})

	it('sizes a tensor by whole blocks a row', () => {
		expect(
			computeTensorBytes({
				name: 'w',
				dimensions: [64, 2],
				format: 'Q8_0',
				offset: 0,
			}),
		).toBe(4 * 34)
		expect(
			computeTensorBytes({
				name: 'w',
				dimensions: [96, 3],
				format: 'Q5_0',
				offset: 0,
			}),
		).toBe(9 * 22)
		expect(
			computeTensorBytes({
				name: 'w',
				dimensions: [512, 3],
				format: 'Q4_K',
				offset: 0,
			}),
		).toBe(6 * 144)
		expect(
			computeTensorBytes({
				name: 'w',
				dimensions: [256],
				format: 'Q6_K',
				offset: 0,
			}),
		).toBe(210)
		expect(
			computeTensorBytes({
				name: 'w',
				dimensions: [3, 5],
				format: 'F16',
				offset: 0,
			}),
		).toBe(30)
	})

	it('reads a partial block as a mismatch of the innermost extent alone', () => {
		expect(matchesBlocks([32], 'Q8_0')).toBe(true)
		expect(matchesBlocks([64, 3], 'Q5_0')).toBe(true)
		expect(matchesBlocks([256, 2], 'Q4_K')).toBe(true)
		expect(matchesBlocks([31], 'Q8_0')).toBe(false)
		expect(matchesBlocks([16, 2], 'Q8_0')).toBe(false)
		expect(matchesBlocks([255, 2], 'Q6_K')).toBe(false)
		expect(matchesBlocks([3], 'F32')).toBe(true)
		expect(matchesBlocks([3, 5], 'BF16')).toBe(true)
	})

	it('finds each admitted format by identifier and refuses the rest', () => {
		expect(findGGUFFormat(8)).toBe('Q8_0')
		expect(findGGUFFormat(6)).toBe('Q5_0')
		expect(findGGUFFormat(12)).toBe('Q4_K')
		expect(findGGUFFormat(14)).toBe('Q6_K')
		for (const code of [2, 3, 7, 9, 10, 11, 13, 15, 16, 24, 28, 34, 39]) {
			expect(findGGUFFormat(code)).toBeUndefined()
		}
	})
})

describe('helpers block format admissions', () => {
	it.each(QUANT_FORMATS)('reads a %s tensor of whole blocks', (format) => {
		const code = GGUF_FORMATS[format]
		const header = readGGUFHeader(
			buildHandGGUF({
				tensors: [
					{
						name: 'w',
						dimensions: [GGUF_BLOCKS[format].elements * 2, 2],
						code,
						offset: 0,
					},
				],
				data: new Array<number>(GGUF_BLOCKS[format].bytes * 4).fill(0),
			}),
		)
		expect(header.tensors).toStrictEqual([
			{
				name: 'w',
				dimensions: [GGUF_BLOCKS[format].elements * 2, 2],
				format,
				offset: 0,
			},
		])
	})

	it('names a refused format by its ggml name and identifier, and Q8_K as no format', () => {
		for (const [name, code] of [
			['Q4_0', 2],
			['Q5_K', 13],
			['Q8_K', 15],
			['IQ4_XS', 23],
			['F64', 28],
			['MXFP4', 39],
		] as const) {
			const error = captureHeaderRefusal(code, [256], 1024)
			expect(error).toMatchObject({
				code: 'FORMAT',
				context: { name: 'blk.0.attn_q.weight', format: code },
			})
			expect(isInferError(error) && error.message).toContain(`${name} (${code})`)
			expect(isInferError(error) && error.message).toContain('Q4_K (12)')
		}
	})

	it('refuses an identifier no ggml type holds, naming the number alone', () => {
		const error = captureHeaderRefusal(99, [32], 64)
		expect(error).toMatchObject({
			code: 'FORMAT',
			context: { format: 99 },
		})
		expect(isInferError(error) && error.message).toContain('format 99')
	})

	it('refuses a partial block, a partial block in each row, and a truncated tensor', () => {
		expect(captureHeaderRefusal(8, [31], 64)).toMatchObject({
			code: 'FORMAT',
			context: { extent: 31 },
		})
		expect(captureHeaderRefusal(8, [16, 2], 64)).toMatchObject({
			code: 'FORMAT',
			context: { extent: 16 },
		})
		expect(captureHeaderRefusal(14, [255], 512)).toMatchObject({
			code: 'FORMAT',
			context: { extent: 255 },
		})
		expect(captureHeaderRefusal(8, [64], 64)).toMatchObject({
			code: 'FORMAT',
		})
		expect(captureHeaderRefusal(12, [256], 128)).toMatchObject({
			code: 'FORMAT',
		})
	})

	it('refuses a partial block in the records a writer is given, with ARGUMENT', () => {
		expect(
			captureError(() =>
				checkGGUFTensors(
					[
						{
							name: 'w',
							dimensions: [16, 2],
							format: 'Q8_0',
							offset: 0,
						},
					],
					64,
					32,
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(() =>
			checkGGUFTensors([{ name: 'w', dimensions: [64], format: 'Q8_0', offset: 0 }], 68, 32),
		).not.toThrow()
	})

	it('reads a compressed tensor through a byte source and decodes it', async () => {
		const data = buildQuantData('Q8_0', 4, 7)
		const bytes = buildGGUF(
			HAND_METADATA,
			[{ name: 'w', dimensions: [64, 2], format: 'Q8_0', offset: 0 }],
			data.bytes,
		)
		const source = new MemorySource(bytes)
		const header = await readGGUF(source)
		const tensor = requireValue(header.tensors[0], 'the file holds one tensor')
		expect(header.tensors.map((entry) => entry.format)).toStrictEqual(['Q8_0'])
		expect(matchesBits(await readGGUFTensor(source, header, tensor), data.values)).toBe(true)
	})

	it('refuses a safetensors Q8_0 data type, and each other compressed one, with FORMAT', () => {
		for (const dtype of ['Q8_0', 'Q4_K', 'Q6_K', 'Q5_0']) {
			const bytes = buildFixtureSafetensors([
				{ name: 'a', dtype, shape: [32], bytes: new Uint8Array(34) },
			])
			expect(captureError(() => readSafetensors(bytes))).toMatchObject({
				code: 'FORMAT',
			})
			expect(
				captureError(() =>
					readSafetensorsEntry('a', { dtype, shape: [32], data_offsets: [0, 34] }, 34),
				),
			).toMatchObject({ code: 'FORMAT' })
		}
		expect(
			readSafetensorsEntry('a', { dtype: 'F16', shape: [2, 3], data_offsets: [0, 12] }, 12),
		).toStrictEqual({
			name: 'a',
			dimensions: [3, 2],
			format: 'F16',
			offset: 0,
		})
	})

	it('refuses a block whose scale is infinite or NaN, in any block of any format', () => {
		const flaws: ReadonlyArray<readonly [name: string, bits: readonly [number, number]]> = [
			['positive infinity', [0x00, 0x7c]],
			['negative infinity', [0x00, 0xfc]],
			['a quiet NaN', [0x00, 0x7e]],
			['a signalling NaN', [0x01, 0x7c]],
		]
		const scales: ReadonlyArray<readonly [QuantFormat, number]> = [
			['Q5_0', 0],
			['Q8_0', 0],
			['Q4_K', 0],
			['Q4_K', 2],
			['Q6_K', 208],
		]
		for (const [format, position] of scales) {
			for (const [, bits] of flaws) {
				for (const block of [0, 1]) {
					const data = buildQuantData(format, 2, 3).bytes
					const target = block * GGUF_BLOCKS[format].bytes + position
					data.set(bits, target)
					const error = captureError(() => widenTensor(data, format))
					expect(error).toMatchObject({
						code: 'FORMAT',
						context: { format, offset: target },
					})
				}
			}
		}
	})

	it('reads a finite scale from any byte offset', () => {
		const data = buildQuantData('Q4_K', 2, 5).bytes
		const view = new DataView(data.buffer)
		expect(readBlockScale(view, 0, 'Q4_K')).toBe(widenHalf(view.getUint16(0, true)))
		expect(readBlockScale(view, 2, 'Q4_K')).toBe(widenHalf(view.getUint16(2, true)))
		expect(readBlockScale(view, 145, 'Q4_K')).toBe(widenHalf(view.getUint16(145, true)))
	})
})

describe('helpers block format dequantizers', () => {
	it.each([
		['Q5_0', decodeQ50],
		['Q8_0', decodeQ80],
		['Q4_K', decodeQ4K],
		['Q6_K', decodeQ6K],
	] as const)('decodes seeded %s blocks to the reference values, bit for bit', (format, leaf) => {
		for (const seed of [1, 2, 3, 4, 5, 6, 7, 8]) {
			const block = buildQuantBlock(format, seed)
			expect(block.bytes.length).toBe(GGUF_BLOCKS[format].bytes)
			expect(matchesBits(widenTensor(block.bytes, format), block.values)).toBe(true)
			expect(matchesBits(leaf(block.bytes), block.values)).toBe(true)
		}
		const run = buildQuantData(format, 5, 40)
		expect(matchesBits(widenTensor(run.bytes, format), run.values)).toBe(true)
	})

	it.each(QUANT_FORMATS)(
		'decodes %s from an even and an odd byte offset to the same values',
		(format) => {
			const run = buildQuantData(format, 3, 90)
			for (const shift of OFFSET_SHIFTS) {
				const backing = new Uint8Array(run.bytes.length + shift + 1)
				backing.set(run.bytes, shift)
				const view = backing.subarray(shift, shift + run.bytes.length)
				expect(view.byteOffset % 2).toBe(shift % 2)
				expect(matchesBits(widenTensor(view, format), run.values)).toBe(true)
			}
		},
	)

	it('decodes a hand-written Q8_0 block', () => {
		const bytes = Uint8Array.from([
			0x00,
			0x38,
			1,
			255,
			127,
			128,
			0,
			2,
			254,
			64,
			...new Array<number>(24).fill(0),
		])
		expect(Array.from(widenTensor(bytes, 'Q8_0'))).toStrictEqual([
			0.5,
			-0.5,
			63.5,
			-64,
			0,
			1,
			-1,
			32,
			...new Array<number>(24).fill(0),
		])
	})

	it('decodes a hand-written Q5_0 block: nibbles low then high, the fifth bit from its word', () => {
		const bytes = Uint8Array.from([
			0x00,
			0x3c,
			0x00,
			0x00,
			0xff,
			0xff,
			...Array.from({ length: 16 }, (_, index) => index | (index << 4)),
		])
		expect(Array.from(widenTensor(bytes, 'Q5_0'))).toStrictEqual(
			Array.from({ length: 32 }, (_, index) => index - 16),
		)
	})

	it('decodes a hand-written Q4_K block: low nibbles then high, each from its sub-block scale', () => {
		const bytes = Uint8Array.from([
			0x00,
			0x3c,
			0x00,
			0x3c,
			1,
			2,
			3,
			4,
			0,
			0,
			0,
			0,
			5,
			6,
			7,
			8,
			...new Array<number>(128).fill(0x21),
		])
		expect(Array.from(widenTensor(bytes, 'Q4_K'))).toStrictEqual(
			[1, 4, 3, 8, 5, 12, 7, 16].flatMap((value) => new Array<number>(32).fill(value)),
		)
	})

	it('decodes a hand-written Q4_K block through its minimums', () => {
		const bytes = Uint8Array.from([
			0x00,
			0x3c,
			0x00,
			0x38,
			0,
			0,
			0,
			0,
			2,
			4,
			6,
			8,
			0,
			0,
			0,
			0,
			...new Array<number>(128).fill(0x00),
		])
		expect(Array.from(widenTensor(bytes, 'Q4_K'))).toStrictEqual(
			[-1, -2, -3, -4, 0, 0, 0, 0].flatMap((value) => new Array<number>(32).fill(value)),
		)
	})

	it('reads the scale and minimum of each sub-block through get_scale_min_k4, high bits included', () => {
		const scales = Uint8Array.from([0x41, 0xc2, 0, 0, 0x80, 0x40, 0, 0, 0x35, 0x07, 0, 0])
		expect(readScaleMin(scales, 0, 0)).toStrictEqual([1, 0])
		expect(readScaleMin(scales, 0, 1)).toStrictEqual([2, 0])
		expect(readScaleMin(scales, 0, 4)).toStrictEqual([21, 35])
		expect(readScaleMin(scales, 0, 5)).toStrictEqual([55, 16])
		const shifted = new Uint8Array(15)
		shifted.set(scales, 3)
		expect(readScaleMin(shifted, 3, 5)).toStrictEqual([55, 16])
	})

	it('decodes a hand-written Q6_K block: six-bit weights from low nibbles and high bit pairs', () => {
		const bytes = new Uint8Array(210)
		bytes.set(
			Array.from({ length: 16 }, (_, index) => (index - 8) & 0xff),
			192,
		)
		bytes.set([0x00, 0x3c], 208)
		const base = Array.from({ length: 256 }, (_, index) => -32 * (Math.floor(index / 16) - 8))
		expect(Array.from(widenTensor(bytes, 'Q6_K'))).toStrictEqual(base)
		bytes[128] = 0xff
		expect(Array.from(widenTensor(bytes, 'Q6_K'))).toStrictEqual(
			base.map((value, index) =>
				[0, 32, 64, 96].includes(index) ? 16 * (Math.floor(index / 16) - 8) : value,
			),
		)
		bytes[128] = 0x01
		expect(Array.from(widenTensor(bytes, 'Q6_K'))).toStrictEqual(
			base.map((value, index) => (index === 0 ? -16 * -8 : value)),
		)
		bytes[128] = 0x10
		expect(Array.from(widenTensor(bytes, 'Q6_K'))).toStrictEqual(
			base.map((value, index) => (index === 64 ? -16 * -4 : value)),
		)
		bytes[128] = 0x00
		bytes[0] = 0xf1
		expect(Array.from(widenTensor(bytes, 'Q6_K'))).toStrictEqual(
			base.map((value, index) => {
				if (index === 0) return (1 - 32) * -8
				if (index === 64) return (15 - 32) * -4
				return value
			}),
		)
	})

	it('refuses data that is not a whole number of blocks with ARGUMENT', () => {
		for (const format of QUANT_FORMATS) {
			const block = buildQuantBlock(format, 1).bytes
			expect(captureError(() => widenTensor(block.subarray(1), format))).toMatchObject({
				code: 'ARGUMENT',
				context: { format, bytes: block.length - 1 },
			})
			expect(widenTensor(new Uint8Array(0), format)).toHaveLength(0)
		}
	})

	it('widens BF16 to the f32 whose high half it holds, from any byte offset', () => {
		const halves = Uint16Array.from({ length: 64 }, (_, index) => (index * 1031 + 7) & 0xffff)
		const expected = new Float32Array(Uint32Array.from(halves, (half) => half * 65_536).buffer)
		for (const shift of OFFSET_SHIFTS) {
			const backing = new Uint8Array(halves.byteLength + shift)
			backing.set(new Uint8Array(halves.buffer), shift)
			const widened = widenTensor(backing.subarray(shift), 'BF16')
			expect(matchesBits(widened, expected)).toBe(true)
		}
	})
})

describe('helpers compressed base reading', () => {
	const { compressed, twin } = buildCompressedBase()

	it('holds every admitted format, with every innermost extent a multiple of 256', () => {
		const header = readGGUFHeader(compressed)
		expect(new Set(header.tensors.map((tensor) => tensor.format))).toStrictEqual(
			new Set(['F32', 'F16', 'BF16', 'Q5_0', 'Q8_0', 'Q4_K', 'Q6_K']),
		)
		expect(header.tensors.every((tensor) => (tensor.dimensions[0] ?? 0) % 256 === 0)).toBe(true)
	})

	it('decodes each tensor to the bits its twin stores', async () => {
		const source = new MemorySource(compressed)
		const reference = new MemorySource(twin)
		const header = await readGGUF(source)
		const expected = await readGGUF(reference)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(
			expected.tensors.map((tensor) => tensor.name),
		)
		for (const [index, tensor] of header.tensors.entries()) {
			const twinTensor = requireValue(expected.tensors[index], 'the twin holds the tensor')
			expect(
				matchesBits(
					await readGGUFTensor(source, header, tensor),
					await readGGUFTensor(reference, expected, twinTensor),
				),
			).toBe(true)
		}
	})

	it('generates the tokens its twin generates', async () => {
		const [tokens, reason] = await generateBase(compressed, 'Refund my order', 6)
		expect(tokens).toHaveLength(6)
		expect(reason).toBe('limit')
		expect(await generateBase(twin, 'Refund my order', 6)).toStrictEqual([tokens, reason])
	})
})

describe('buildGGUF', () => {
	it('writes the bytes a hand-written file holds, byte for byte', () => {
		const tensors: readonly GGUFTensor[] = [
			{ name: 'w', dimensions: [2, 3], format: 'F32', offset: 0 },
			{ name: 'b', dimensions: [4], format: 'BF16', offset: 32 },
		]
		expect(buildGGUF(HAND_METADATA, tensors, Uint8Array.from(HAND_DATA))).toStrictEqual(
			buildHandGGUF(HAND_FILE),
		)
	})

	it('round-trips through the reader, with a custom alignment', () => {
		const metadata = new Map<string, GGUFValue>([
			['general.alignment', { encoding: 'uint32', value: 64 }],
			[
				'a.i64s',
				{
					encoding: 'array',
					element: 'int64',
					value: [-1n, 2n ** 62n],
				},
			],
			['a.empty', { encoding: 'array', element: 'string', value: [] }],
			['a.text', { encoding: 'string', value: 'naïve 😀' }],
		])
		const tensors: readonly GGUFTensor[] = [
			{ name: 'a', dimensions: [3], format: 'F16', offset: 0 },
			{ name: 'b', dimensions: [1, 2], format: 'F32', offset: 64 },
		]
		const header = readGGUFHeader(buildGGUF(metadata, tensors, new Uint8Array(72)))
		expect(header.metadata).toStrictEqual(metadata)
		expect(header.tensors).toStrictEqual(tensors)
		expect(header.offset % 64).toBe(0)
	})

	it('writes a file with no tensors and no metadata', () => {
		const header = readGGUFHeader(buildGGUF(new Map(), [], new Uint8Array(0)))
		expect(header).toStrictEqual({
			version: 3,
			metadata: new Map(),
			tensors: [],
			offset: 32,
		})
	})

	it('encodes values as the hand encoder does', () => {
		expect(Array.from(encodeGGUFString('GG'))).toStrictEqual(encodeHandString('GG'))
		expect(Array.from(encodeGGUFNumbers('int16', [-300]))).toStrictEqual([0xd4, 0xfe])
		expect(Array.from(encodeGGUFBigInts('uint64', [2n ** 40n]))).toStrictEqual(
			encodeHandUnsigned(2n ** 40n, 8),
		)
		expect(Array.from(encodeGGUFValue({ encoding: 'uint8', value: 7 }))).toStrictEqual([
			0, 0, 0, 0, 7,
		])
		expect(
			Array.from(
				encodeGGUFTensor({
					name: 'a',
					dimensions: [2],
					format: 'F32',
					offset: 0,
				}),
			),
		).toStrictEqual([
			...encodeHandString('a'),
			...encodeHandUnsigned(1, 4),
			...encodeHandUnsigned(2, 8),
			...encodeHandUnsigned(0, 4),
			...encodeHandUnsigned(0, 8),
		])
	})

	it('refuses a number its encoding cannot hold with ARGUMENT', () => {
		for (const [encoding, value] of [
			['uint8', 256],
			['uint8', -1],
			['int8', 128],
			['uint32', 1.5],
			['int32', Number.NaN],
			['uint16', Number.POSITIVE_INFINITY],
		] as const) {
			expect(() => checkGGUFNumber(encoding, value)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() => checkGGUFNumber('float32', Number.NaN)).not.toThrow()
		expect(() => encodeGGUFBigInts('uint64', [-1n])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => encodeGGUFBigInts('int64', [2n ** 63n])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() =>
			buildGGUF(new Map([['k', { encoding: 'uint8', value: 300 }]]), [], new Uint8Array(0)),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it('refuses tensor records that do not fit their data with ARGUMENT', () => {
		const tensor: GGUFTensor = {
			name: 't',
			dimensions: [2],
			format: 'F32',
			offset: 0,
		}
		const cases: ReadonlyArray<readonly GGUFTensor[]> = [
			[{ ...tensor, offset: 4 }],
			[{ ...tensor, dimensions: [32] }],
			[{ ...tensor, dimensions: [] }],
			[{ ...tensor, dimensions: [1, 1, 1, 1, 1] }],
			[{ ...tensor, dimensions: [0] }],
			[{ ...tensor, dimensions: [1.5] }],
			[{ ...tensor, offset: -32 }],
			[tensor, { ...tensor }],
			[
				{ ...tensor, dimensions: [16] },
				{ ...tensor, name: 'u', offset: 32 },
			],
		]
		for (const tensors of cases) {
			expect(() => checkGGUFTensors(tensors, 64, 32)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() =>
			checkGGUFTensors([tensor, { ...tensor, name: 'u', offset: 32 }], 64, 32),
		).not.toThrow()
		expect(() =>
			buildGGUF(
				new Map([['general.alignment', { encoding: 'uint32', value: 0 }]]),
				[],
				new Uint8Array(0),
			),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('findTensorOverlap', () => {
	it('finds the first tensor, in data order, whose data starts inside the data before it', () => {
		const wide: GGUFTensor = {
			name: 'wide',
			dimensions: [8],
			format: 'F32',
			offset: 0,
		}
		const middle: GGUFTensor = {
			name: 'middle',
			dimensions: [4],
			format: 'F32',
			offset: 16,
		}
		const last: GGUFTensor = {
			name: 'last',
			dimensions: [2, 2],
			format: 'BF16',
			offset: 48,
		}
		expect(findTensorOverlap([wide, middle, last])).toBe(middle)
		expect(findTensorOverlap([last, middle, wide])).toBe(middle)
		const narrow: GGUFTensor = { ...wide, dimensions: [4] }
		expect(findTensorOverlap([narrow, middle, last])).toBeUndefined()
		expect(findTensorOverlap([narrow, middle, { ...last, offset: 30 }])?.name).toBe('last')
	})

	it('keeps the listed order of tensors at one offset, and finds nothing in fewer than two', () => {
		const first: GGUFTensor = {
			name: 'first',
			dimensions: [4],
			format: 'F32',
			offset: 0,
		}
		const second: GGUFTensor = {
			name: 'second',
			dimensions: [4],
			format: 'F32',
			offset: 0,
		}
		expect(findTensorOverlap([first, second])).toBe(second)
		expect(findTensorOverlap([second, first])).toBe(first)
		expect(findTensorOverlap([first])).toBeUndefined()
		expect(findTensorOverlap([])).toBeUndefined()
		const listed = [second, first]
		findTensorOverlap(listed)
		expect(listed).toStrictEqual([second, first])
	})

	it('decides the overlap refusals of the GGUF writer and the safetensors reader, each with its own code', () => {
		const tensors: readonly GGUFTensor[] = [
			{ name: 'a', dimensions: [8], format: 'F32', offset: 0 },
			{ name: 'b', dimensions: [4], format: 'F32', offset: 16 },
		]
		expect(captureError(() => checkGGUFTensors(tensors, 64, 16))).toMatchObject({
			code: 'ARGUMENT',
			message: 'The tensor "b" overlaps the tensor before it.',
			context: { name: 'b', offset: 16 },
		})
		const header = buildSafetensorsHeader(
			JSON.stringify({
				a: { dtype: 'F32', shape: [8], data_offsets: [0, 32] },
				b: { dtype: 'F32', shape: [4], data_offsets: [16, 32] },
			}),
		)
		expect(
			captureError(() => readSafetensors(joinBytes([header, new Uint8Array(32)]))),
		).toMatchObject({
			code: 'FORMAT',
			message: 'The safetensors entry "b" overlaps the entry before it.',
			context: { name: 'b' },
		})
	})
})

describe('helpers metadata readers', () => {
	const metadata = new Map<string, GGUFValue>([
		['i', { encoding: 'uint16', value: 7 }],
		['b', { encoding: 'uint64', value: 9n }],
		['h', { encoding: 'int64', value: 2n ** 60n }],
		['f', { encoding: 'float32', value: 0.5 }],
		['s', { encoding: 'string', value: 'x' }],
		['t', { encoding: 'bool', value: true }],
		['l', { encoding: 'array', element: 'string', value: ['a'] }],
		['n', { encoding: 'array', element: 'int32', value: [1, -2] }],
		['u', { encoding: 'array', element: 'uint64', value: [3n] }],
		['v', { encoding: 'array', element: 'float32', value: [0.5] }],
		['w', { encoding: 'array', element: 'bool', value: [true, false] }],
	])

	it('reads each value of its encoding and undefined for an absent key', () => {
		expect(readMetadataBooleans(metadata, 'w')).toStrictEqual([true, false])
		expect(readMetadataBooleans(metadata, 'absent')).toBeUndefined()
		expect(readMetadataInteger(metadata, 'i')).toBe(7)
		expect(readMetadataInteger(metadata, 'b')).toBe(9)
		expect(readMetadataNumber(metadata, 'f')).toBe(0.5)
		expect(readMetadataNumber(metadata, 'i')).toBe(7)
		expect(readMetadataString(metadata, 's')).toBe('x')
		expect(readMetadataBoolean(metadata, 't')).toBe(true)
		expect(readMetadataStrings(metadata, 'l')).toStrictEqual(['a'])
		expect(readMetadataIntegers(metadata, 'n')).toStrictEqual([1, -2])
		expect(readMetadataIntegers(metadata, 'u')).toStrictEqual([3])
		for (const read of [
			readMetadataInteger,
			readMetadataNumber,
			readMetadataString,
			readMetadataBoolean,
			readMetadataStrings,
			readMetadataIntegers,
		]) {
			expect(read(metadata, 'absent')).toBeUndefined()
		}
	})

	it('refuses a value of another encoding with FORMAT', () => {
		for (const [read, key] of [
			[readMetadataInteger, 'f'],
			[readMetadataInteger, 'h'],
			[readMetadataNumber, 's'],
			[readMetadataString, 'i'],
			[readMetadataBoolean, 's'],
			[readMetadataStrings, 'n'],
			[readMetadataIntegers, 'v'],
			[readMetadataIntegers, 's'],
			[readMetadataBooleans, 't'],
			[readMetadataBooleans, 'n'],
		] as const) {
			expect(() => read(metadata, key)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})

	it('requires a present value', () => {
		expect(requireMetadata(3, 'k')).toBe(3)
		expect(() => requireMetadata(undefined, 'llama.block_count')).toThrow(
			expect.objectContaining({
				code: 'FORMAT',
				context: { key: 'llama.block_count' },
			}),
		)
	})
})

describe('readArchitecture', () => {
	const llama = new Map<string, GGUFValue>([
		['general.architecture', { encoding: 'string', value: 'llama' }],
		['llama.embedding_length', { encoding: 'uint32', value: 576 }],
		['llama.block_count', { encoding: 'uint32', value: 30 }],
		['llama.attention.head_count', { encoding: 'uint32', value: 9 }],
		['llama.attention.head_count_kv', { encoding: 'uint32', value: 3 }],
		['llama.feed_forward_length', { encoding: 'uint32', value: 1536 }],
		['llama.vocab_size', { encoding: 'uint32', value: 49_152 }],
		['llama.rope.freq_base', { encoding: 'float32', value: 100_000 }],
		['llama.attention.layer_norm_rms_epsilon', { encoding: 'float32', value: Math.fround(1e-5) }],
	])

	it('reads the decoder shape the llama keys record', () => {
		expect(readArchitecture(llama)).toStrictEqual({
			family: 'llama',
			dimension: 576,
			layers: 30,
			queries: 9,
			groups: 3,
			head: 64,
			rotary: 64,
			width: 1536,
			vocabulary: 49_152,
			theta: 100_000,
			epsilon: Math.fround(1e-5),
		})
	})

	it('defaults the groups, the vocabulary, and theta as llama.cpp does', () => {
		const sparse = new Map(llama)
		sparse.delete('llama.attention.head_count_kv')
		sparse.delete('llama.vocab_size')
		sparse.delete('llama.rope.freq_base')
		sparse.set('tokenizer.ggml.tokens', {
			encoding: 'array',
			element: 'string',
			value: ['a', 'b'],
		})
		expect(readArchitecture(sparse)).toMatchObject({
			groups: 9,
			vocabulary: 2,
			theta: 10_000,
		})
	})

	it('refuses another architecture, heads that do not divide, and an unusable value', () => {
		const cases: ReadonlyArray<readonly [string, GGUFValue]> = [
			['general.architecture', { encoding: 'string', value: 'gpt2' }],
			['llama.attention.head_count', { encoding: 'uint32', value: 7 }],
			['llama.attention.head_count_kv', { encoding: 'uint32', value: 2 }],
			['llama.block_count', { encoding: 'uint32', value: 0 }],
			['llama.attention.layer_norm_rms_epsilon', { encoding: 'float32', value: 0 }],
			['llama.block_count', { encoding: 'string', value: '30' }],
		]
		for (const [key, value] of cases) {
			const changed = new Map(llama).set(key, value)
			expect(() => readArchitecture(changed)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})

	it('refuses a missing key', () => {
		for (const key of [
			'general.architecture',
			'llama.block_count',
			'llama.attention.layer_norm_rms_epsilon',
		]) {
			const changed = new Map(llama)
			changed.delete(key)
			expect(() => readArchitecture(changed)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})

	it("reads the 0.8B file's own header, whose delta shape, head, and rotary width are its keys'", () => {
		const header = readGGUFHeader(buildQwen35Header(), QWEN35_SIZE)
		expect(readArchitecture(header.metadata)).toStrictEqual({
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
			epsilon: 9.999999974752427e-7,
			delta: { interval: 4, keys: 16, values: 16, head: 128, taps: 4 },
			sections: [11, 11, 10, 0],
		})
		expect(readArchitecture(header.metadata)).toStrictEqual(QWEN35_ARCHITECTURE)
		expect(readArchitecture(buildHybridMetadata())).toStrictEqual(HYBRID_ARCHITECTURE)
	})

	it('leaves out the prediction blocks a qwen35 file counts, and derives its mixers where it lists no flags', () => {
		const listed: GGUFValue = {
			encoding: 'array',
			element: 'bool',
			value: [true, true, true, false, false],
		}
		const counted = [
			['qwen35.block_count', { encoding: 'uint32', value: 5 }],
			['qwen35.nextn_predict_layers', { encoding: 'uint32', value: 1 }],
		] as const
		for (const flags of [undefined, listed]) {
			const metadata = buildHybridMetadata([
				...counted,
				['qwen35.attention.recurrent_layers', flags],
			])
			expect(readArchitecture(metadata)).toStrictEqual({
				...HYBRID_ARCHITECTURE,
				predictors: 1,
			})
		}
		const defaulted = buildHybridMetadata([
			['qwen35.attention.head_count_kv', undefined],
			['qwen35.rope.freq_base', undefined],
		])
		expect(readArchitecture(defaulted)).toMatchObject({
			groups: 2,
			theta: 10_000,
		})
	})

	it('reads an unlisted layer count past any file without building a list for it', () => {
		const metadata = buildHybridMetadata([
			['qwen35.block_count', { encoding: 'uint32', value: 4_000_000_000 }],
			['qwen35.attention.recurrent_layers', undefined],
		])
		expect(readArchitecture(metadata).layers).toBe(4_000_000_000)
	})

	it('refuses recurrent flags that disagree with the interval with FORMAT, naming the key', () => {
		const key = 'qwen35.attention.recurrent_layers'
		for (const value of [
			[true, true, false, true],
			[true, true, true, true],
			[false, false, false, false],
			[true, true, true],
			[true, true, true, false, true],
			[true, true, true, false, false],
			[],
		]) {
			const metadata = buildHybridMetadata([[key, { encoding: 'array', element: 'bool', value }]])
			expect(captureError(() => readArchitecture(metadata))).toMatchObject({
				code: 'FORMAT',
				context: { key, blocks: 4, flags: value.length },
			})
		}
		const flagged = buildHybridMetadata([
			['qwen35.block_count', { encoding: 'uint32', value: 5 }],
			['qwen35.nextn_predict_layers', { encoding: 'uint32', value: 1 }],
			[
				key,
				{
					encoding: 'array',
					element: 'bool',
					value: [true, true, true, false, true],
				},
			],
		])
		expect(captureError(() => readArchitecture(flagged))).toMatchObject({
			code: 'FORMAT',
			context: { key },
		})
		const interval = buildHybridMetadata([
			['qwen35.full_attention_interval', { encoding: 'uint32', value: 2 }],
		])
		expect(captureError(() => readArchitecture(interval))).toMatchObject({
			code: 'FORMAT',
			context: { key },
		})
		const scalar = buildHybridMetadata([[key, { encoding: 'bool', value: true }]])
		expect(captureError(() => readArchitecture(scalar))).toMatchObject({
			code: 'FORMAT',
			context: { key, encoding: 'bool' },
		})
	})

	it('refuses a qwen35 file that lacks a key its shape needs, naming the key', () => {
		for (const name of [
			'block_count',
			'embedding_length',
			'feed_forward_length',
			'attention.head_count',
			'attention.key_length',
			'attention.value_length',
			'attention.layer_norm_rms_epsilon',
			'rope.dimension_count',
			'ssm.conv_kernel',
			'ssm.state_size',
			'ssm.group_count',
			'ssm.time_step_rank',
			'ssm.inner_size',
			'full_attention_interval',
		]) {
			const key = `qwen35.${name}`
			expect(
				captureError(() => readArchitecture(buildHybridMetadata([[key, undefined]]))),
			).toMatchObject({ code: 'FORMAT', context: { key } })
		}
	})

	it('refuses a qwen35 shape the runtime cannot read with FORMAT, each fault alone', () => {
		const faults: ReadonlyArray<readonly [name: string, value: GGUFValue]> = [
			['embedding_length', { encoding: 'uint32', value: 0 }],
			['block_count', { encoding: 'uint32', value: 0 }],
			['nextn_predict_layers', { encoding: 'uint32', value: 4 }],
			['nextn_predict_layers', { encoding: 'int32', value: -1 }],
			['attention.head_count_kv', { encoding: 'uint32', value: 3 }],
			['attention.value_length', { encoding: 'uint32', value: 16 }],
			['rope.dimension_count', { encoding: 'uint32', value: 7 }],
			['rope.dimension_count', { encoding: 'uint32', value: 34 }],
			['rope.dimension_count', { encoding: 'uint32', value: 0 }],
			['rope.freq_base', { encoding: 'float32', value: 0 }],
			['attention.layer_norm_rms_epsilon', { encoding: 'float32', value: 0 }],
			['ssm.conv_kernel', { encoding: 'uint32', value: 0 }],
			['full_attention_interval', { encoding: 'uint32', value: 0 }],
			['ssm.group_count', { encoding: 'uint32', value: 3 }],
			['ssm.inner_size', { encoding: 'uint32', value: 64 }],
			['feed_forward_length', { encoding: 'uint32', value: 31 }],
		]
		for (const [name, value] of faults) {
			const metadata = buildHybridMetadata([
				['qwen35.attention.recurrent_layers', undefined],
				[`qwen35.${name}`, value],
			])
			expect([name, captureError(() => readArchitecture(metadata))]).toMatchObject([
				name,
				{
					code: 'FORMAT',
					message: expect.stringContaining('describes no'),
				},
			])
		}
		// The heads' inner width alone reaches the width, so the bound is read at its edge.
		const edge = buildHybridMetadata([
			['qwen35.feed_forward_length', { encoding: 'uint32', value: 32 }],
		])
		expect(readArchitecture(edge).width).toBe(32)
		expect(readDeltaBlock(edge, 32)).toStrictEqual(HYBRID_ARCHITECTURE.delta)
		expect(captureError(() => readDeltaBlock(edge, 31))).toMatchObject({
			code: 'FORMAT',
			context: { values: 4, head: 8, inner: 32, width: 31 },
		})
	})

	it('names a family by its keys, and refuses another architecture naming the families it reads', () => {
		expect(readFamily(llama)).toBe('llama')
		expect(readFamily(buildHybridMetadata())).toBe('qwen35')
		expect(renderArchitectureKey('qwen35', 'layers')).toBe('qwen35.block_count')
		expect(renderArchitectureKey('llama', 'epsilon')).toBe('llama.attention.layer_norm_rms_epsilon')
		expect(readArchitectureInteger(buildHybridMetadata(), 'qwen35', 'state')).toBe(8)
		expect(captureError(() => readArchitectureInteger(llama, 'qwen35', 'state'))).toMatchObject({
			code: 'FORMAT',
			context: { key: 'qwen35.ssm.state_size' },
		})
		const other = new Map(llama)
		other.set('general.architecture', {
			encoding: 'string',
			value: 'toString',
		})
		expect(captureError(() => readFamily(other))).toMatchObject({
			code: 'FORMAT',
			message:
				'The file\'s architecture is "toString"; the runtime reads "llama", "qwen35", "granitemoe".',
			context: { key: 'general.architecture' },
		})
	})
})

describe('helpers decoder mixers and tensors', () => {
	it('derives the mixer of each block from the interval, and counts the delta blocks the same way', () => {
		expect(computeMixers(SMOLLM_ARCHITECTURE)).toStrictEqual(
			Array.from({ length: 30 }, () => 'attention'),
		)
		const mixers = computeMixers(QWEN35_ARCHITECTURE)
		expect(mixers.flatMap((mixer, layer) => (mixer === 'attention' ? [layer] : []))).toStrictEqual([
			3, 7, 11, 15, 19, 23,
		])
		expect(mixers).toHaveLength(24)
		for (const interval of [1, 2, 3, 4, 30]) {
			const architecture: Architecture = {
				...QWEN35_ARCHITECTURE,
				delta: { interval, keys: 16, values: 16, head: 128, taps: 4 },
			}
			const listed = computeMixers(architecture)
			for (const depth of [0, 1, 2, 3, 4, 5, 23, 24]) {
				expect(computeDeltaCount(architecture, depth)).toBe(
					listed.slice(0, depth).filter((mixer) => mixer === 'delta').length,
				)
			}
		}
		expect(computeDeltaCount(SMOLLM_ARCHITECTURE, 30)).toBe(0)
	})

	it("gives each tensor of the 0.8B file's header the extents the file stores, and counts them", () => {
		const header = readGGUFHeader(buildQwen35Header(), QWEN35_SIZE)
		const computed = header.tensors.map((tensor) => [
			tensor.name,
			computeTensorDimensions(
				tensor.name.replace(/^blk\.\d+\./, ''),
				readArchitecture(header.metadata),
			),
		])
		expect(computed).toStrictEqual(header.tensors.map((tensor) => [tensor.name, tensor.dimensions]))
		expect(computeTensorCount(QWEN35_ARCHITECTURE, true)).toBe(320)
		expect(computeTensorCount(QWEN35_ARCHITECTURE, false)).toBe(321)
		expect(computeTensorCount({ ...QWEN35_ARCHITECTURE, layers: 4_000_000_000 }, true)).toBe(
			3_000_000_000 * 14 + 1_000_000_000 * 11 + 2,
		)
		expect(computeWeightLength(QWEN35_ARCHITECTURE)).toBe(
			header.tensors.reduce((sum, tensor) => sum + computeElements(tensor.dimensions), 0),
		)
		for (const suffix of ['ssm_a', 'attn_qkv.weight']) {
			expect(
				captureError(() => computeTensorDimensions(suffix, SMOLLM_ARCHITECTURE)),
			).toMatchObject({ code: 'ARGUMENT', context: { suffix } })
		}
	})

	it("holds the family table's facts and the GGUF names the Hugging Face table maps", () => {
		expect(ARCHITECTURE_FAMILIES).toStrictEqual({
			llama: { interleaved: true, normed: false, gated: false },
			qwen35: { interleaved: false, normed: true, gated: true },
			granitemoe: { interleaved: true, normed: false, gated: false },
		})
		expect(Object.keys(BLOCK_TENSORS.llama.attention)).toStrictEqual(
			Object.values(LLAMA_BLOCK_TENSORS),
		)
		expect(
			Object.entries(BLOCK_TENSORS.qwen35.delta).filter(([, member]) => member === 'projection'),
		).toStrictEqual([
			['attn_qkv.weight', 'projection'],
			['attn_gate.weight', 'projection'],
			['ssm_beta.weight', 'projection'],
			['ssm_alpha.weight', 'projection'],
		])
	})
})

describe('helpers head records', () => {
	it('round-trips a record through a built and read head file', () => {
		const bytes = buildGGUF(headRecordToMetadata(HEAD_RECORD_FIXTURE), [], new Uint8Array(0))
		expect(readHeadRecord(readGGUFHeader(bytes).metadata)).toEqual(HEAD_RECORD_FIXTURE)
	})

	it('stores each member under its orkestrel key and encoding', () => {
		const metadata = headRecordToMetadata(HEAD_RECORD_FIXTURE)
		expect(metadata.get('orkestrel.depth')).toStrictEqual({
			encoding: 'uint32',
			value: 18,
		})
		expect(metadata.get('orkestrel.calibration.temperature')).toStrictEqual({
			encoding: 'float64',
			value: 1.4,
		})
		expect(metadata.get('orkestrel.metrics.auc')).toStrictEqual({
			encoding: 'float64',
			value: 0.93,
		})
		expect([...metadata.keys()].every((key) => key.startsWith('orkestrel.'))).toBe(true)
	})

	it('round-trips a record with no metric', () => {
		const record = { ...HEAD_RECORD_FIXTURE, metrics: {} }
		expect(readHeadRecord(headRecordToMetadata(record))).toEqual(record)
	})

	it('refuses a record with an extra member, at the top or nested, with RECORD', () => {
		const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
		metadata.set('orkestrel.color', { encoding: 'string', value: 'red' })
		expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		const nested = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
		nested.set('orkestrel.calibration.scale', {
			encoding: 'float64',
			value: 2,
		})
		expect(() => readHeadRecord(nested)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		expect(() => admitHeadRecord({ ...HEAD_RECORD_FIXTURE, color: 'red' })).toThrow(
			expect.objectContaining({ code: 'RECORD' }),
		)
	})

	it('refuses a record with a missing member with RECORD', () => {
		for (const key of [
			'orkestrel.seed',
			'orkestrel.base',
			'orkestrel.calibration.bias',
			'orkestrel.labels',
		]) {
			const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
			metadata.delete(key)
			expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('refuses a member of the wrong shape and broken cross-member invariants with RECORD', () => {
		const cases: ReadonlyArray<readonly [string, GGUFValue]> = [
			['orkestrel.depth', { encoding: 'string', value: '18' }],
			['orkestrel.depth', { encoding: 'float64', value: 0 }],
			['orkestrel.pooling', { encoding: 'string', value: 'max' }],
			['orkestrel.base', { encoding: 'string', value: 'A'.repeat(64) }],
			['orkestrel.seed', { encoding: 'int64', value: 7n }],
			['orkestrel.calibration.temperature', { encoding: 'float64', value: 0 }],
			['orkestrel.calibration.bias', { encoding: 'array', element: 'float64', value: [0, 0] }],
			[
				'orkestrel.labels',
				{
					encoding: 'array',
					element: 'string',
					value: ['a', 'a', 'b'],
				},
			],
			['orkestrel.labels', { encoding: 'array', element: 'string', value: ['a'] }],
			['orkestrel.calibration', { encoding: 'float64', value: 1 }],
			['orkestrel.metrics.auc', { encoding: 'float64', value: Number.NaN }],
		]
		for (const [key, value] of cases) {
			const metadata = new Map(headRecordToMetadata(HEAD_RECORD_FIXTURE))
			metadata.set(key, value)
			expect(() => readHeadRecord(metadata)).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('refuses a file with no record, and a metric name that cannot be one key segment', () => {
		expect(() => readHeadRecord(new Map())).toThrow(expect.objectContaining({ code: 'RECORD' }))
		for (const name of ['', 'a.b']) {
			expect(() =>
				headRecordToMetadata({
					...HEAD_RECORD_FIXTURE,
					metrics: { [name]: 1 },
				}),
			).toThrow(expect.objectContaining({ code: 'RECORD' }))
		}
	})

	it('nests dotted paths and refuses a key that is both a value and a record', () => {
		expect(
			nestEntries([
				[['a'], 1],
				[['b', 'c'], 2],
				[['b', 'd'], 3],
			]),
		).toStrictEqual({ a: 1, b: { c: 2, d: 3 } })
		expect(() =>
			nestEntries([
				[['b'], 1],
				[['b', 'c'], 2],
			]),
		).toThrow(expect.objectContaining({ code: 'RECORD' }))
	})
})

describe('helpers safetensors', () => {
	it('reads entries with GGUF-ordered extents and data-section offsets', () => {
		const bytes = buildFixtureSafetensors([
			{
				name: 'a',
				dtype: 'BF16',
				shape: [2, 3],
				bytes: new Uint8Array(12),
			},
			{ name: 'b', dtype: 'F32', shape: [2], bytes: new Uint8Array(8) },
		])
		const [tensors, start] = readSafetensors(bytes)
		expect(tensors).toStrictEqual([
			{ name: 'a', dimensions: [3, 2], format: 'BF16', offset: 0 },
			{ name: 'b', dimensions: [2], format: 'F32', offset: 12 },
		])
		expect(start).toBe(bytes.length - 20)
	})

	it('refuses each malformed file with FORMAT', () => {
		const entry = {
			name: 'a',
			dtype: 'F32',
			shape: [2],
			bytes: new Uint8Array(8),
		}
		const cases: readonly Uint8Array[] = [
			buildFixtureSafetensors([entry]).slice(0, 4),
			Uint8Array.from(encodeHandUnsigned(2n ** 40n, 8)),
			buildSafetensorsHeader('not json'),
			buildSafetensorsHeader('[1]'),
			Uint8Array.from([...encodeHandUnsigned(1, 8), 0xff]),
			buildFixtureSafetensors([{ ...entry, dtype: 'I8' }]),
			buildFixtureSafetensors([{ ...entry, shape: [3] }]),
			buildFixtureSafetensors([{ ...entry, shape: [-2] }]),
			buildSafetensorsHeader('{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'),
			buildSafetensorsHeader('{"a":{"dtype":"F32","shape":[2]}}'),
			Uint8Array.from([
				...buildSafetensorsHeader(
					'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
				),
				0,
				0,
				0,
				0,
			]),
		]
		for (const bytes of cases) {
			expect(() => readSafetensors(bytes)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})
})

describe('configToMetadata', () => {
	it('projects the configuration into llama and special-token keys', () => {
		const metadata = configToMetadata(buildConfigJSON())
		expect(metadata.get('general.architecture')).toStrictEqual({
			encoding: 'string',
			value: 'llama',
		})
		expect(readArchitecture(metadata)).toStrictEqual({
			family: 'llama',
			dimension: 8,
			layers: 1,
			queries: 2,
			groups: 1,
			head: 4,
			rotary: 4,
			width: 12,
			vocabulary: 264,
			theta: 10_000,
			epsilon: Math.fround(1e-5),
		})
		expect(metadata.get('llama.rope.dimension_count')).toStrictEqual({
			encoding: 'uint32',
			value: 4,
		})
		expect(metadata.get('llama.context_length')).toStrictEqual({
			encoding: 'uint32',
			value: 64,
		})
		expect(metadata.get('tokenizer.ggml.bos_token_id')).toStrictEqual({
			encoding: 'uint32',
			value: 0,
		})
		expect(metadata.get('tokenizer.ggml.eos_token_id')).toStrictEqual({
			encoding: 'uint32',
			value: 0,
		})
	})

	it('defaults the key-value heads, theta, and the context', () => {
		const metadata = configToMetadata(
			buildConfigJSON({
				num_key_value_heads: undefined,
				rope_theta: undefined,
				max_position_embeddings: undefined,
				bos_token_id: undefined,
			}),
		)
		expect(metadata.get('llama.attention.head_count_kv')).toStrictEqual({
			encoding: 'uint32',
			value: 2,
		})
		expect(metadata.get('llama.context_length')).toStrictEqual({
			encoding: 'uint32',
			value: 2048,
		})
		expect(metadata.has('tokenizer.ggml.bos_token_id')).toBe(false)
	})

	it('refuses a configuration the projection cannot read with FORMAT', () => {
		for (const changes of [
			{ model_type: 'mistral' },
			{ hidden_act: 'gelu' },
			{ rope_scaling: { type: 'linear', factor: 2 } },
			{ attention_bias: true },
			{ hidden_size: 0 },
			{ num_attention_heads: 3 },
			{ num_key_value_heads: 3, num_attention_heads: 2 },
			{ head_dim: 8 },
			{ rms_norm_eps: -1 },
		]) {
			expect(() => configToMetadata(buildConfigJSON(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
		expect(() => configToMetadata('[]')).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})

	it('projects qwen3_5 (nested text_config) and qwen3_5_text (flat) into qwen35 metadata with head value_length', () => {
		const textConfig: Readonly<Record<string, unknown>> = {
			model_type: 'qwen3_5_text',
			hidden_size: 32,
			num_hidden_layers: 4,
			num_attention_heads: 4,
			num_key_value_heads: 2,
			head_dim: 16,
			intermediate_size: 64,
			vocab_size: 264,
			rms_norm_eps: 1e-6,
			max_position_embeddings: 256,
			full_attention_interval: 4,
			linear_conv_kernel_dim: 4,
			linear_key_head_dim: 16,
			linear_value_head_dim: 16,
			linear_num_key_heads: 2,
			linear_num_value_heads: 4,
			tie_word_embeddings: true,
			bos_token_id: 1,
			eos_token_id: 2,
			rope_parameters: {
				rope_type: 'default',
				rope_theta: 10_000_000,
				partial_rotary_factor: 0.5,
				mrope_section: [2, 1, 1],
			},
			layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
		}
		const nested = configToMetadata(
			JSON.stringify({
				model_type: 'qwen3_5',
				tie_word_embeddings: true,
				text_config: textConfig,
			}),
		)
		const flat = configToMetadata(JSON.stringify(textConfig))
		expect(nested).toStrictEqual(flat)
		expect(nested.get('general.architecture')).toStrictEqual({
			encoding: 'string',
			value: 'qwen35',
		})
		expect(nested.get('qwen35.attention.value_length')).toStrictEqual({
			encoding: 'uint32',
			value: 16,
		})
		expect(nested.get('qwen35.ssm.state_size')).toStrictEqual({
			encoding: 'uint32',
			value: 16,
		})
		expect(nested.get('qwen35.ssm.inner_size')).toStrictEqual({
			encoding: 'uint32',
			value: 64,
		})
		expect(nested.get('qwen35.rope.dimension_sections')).toStrictEqual({
			encoding: 'array',
			element: 'int32',
			value: [2, 1, 1, 0],
		})
		expect(readArchitecture(nested)).toStrictEqual({
			...TINY_HYBRID_ARCHITECTURE,
			sections: [2, 1, 1, 0],
		})
		const fourAxis = configToMetadata(
			JSON.stringify({
				...textConfig,
				rope_parameters: {
					rope_theta: 10_000_000,
					partial_rotary_factor: 0.5,
					mrope_section: [2, 1, 1, 0],
				},
			}),
		)
		expect(fourAxis.get('qwen35.rope.dimension_sections')).toStrictEqual({
			encoding: 'array',
			element: 'int32',
			value: [2, 1, 1, 0],
		})
	})

	it('refuses invalid qwen35 configurations with FORMAT', () => {
		const baseText = {
			model_type: 'qwen3_5_text',
			hidden_size: 32,
			num_hidden_layers: 4,
			num_attention_heads: 4,
			num_key_value_heads: 2,
			head_dim: 16,
			intermediate_size: 64,
			vocab_size: 264,
			rms_norm_eps: 1e-6,
			full_attention_interval: 4,
			linear_conv_kernel_dim: 4,
			linear_key_head_dim: 16,
			linear_value_head_dim: 16,
			linear_num_key_heads: 2,
			linear_num_value_heads: 4,
			tie_word_embeddings: true,
		}
		expect(() =>
			configToMetadata(
				JSON.stringify({
					model_type: 'qwen3_5',
					tie_word_embeddings: true,
					text_config: { ...baseText, tie_word_embeddings: false },
				}),
			),
		).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		for (const bad of [
			{ hidden_act: 'gelu' },
			{ linear_value_head_dim: 8 },
			{ linear_num_key_heads: 3 },
			{ linear_num_value_heads: 8 },
			{ rope_parameters: { mrope_section: [0, 0, 0, 0] } },
			{
				layer_types: ['full_attention', 'linear_attention', 'linear_attention', 'full_attention'],
			},
		]) {
			expect(() => configToMetadata(JSON.stringify({ ...baseText, ...bad }))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})
})

describe('tokenizerToMetadata', () => {
	it('projects the vocabulary, its types, its merges, and the SmolLM pre-tokenizer', () => {
		const metadata = tokenizerToMetadata(buildFixtureTokenizerJSON())
		expect(metadata.get('tokenizer.ggml.model')).toStrictEqual({
			encoding: 'string',
			value: 'gpt2',
		})
		expect(metadata.get('tokenizer.ggml.pre')).toStrictEqual({
			encoding: 'string',
			value: 'smollm',
		})
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.tokens')).toStrictEqual(
			buildFixtureTokens(),
		)
		expect(readMetadataIntegers(metadata, 'tokenizer.ggml.token_type')).toStrictEqual(
			buildFixtureTypes(),
		)
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.merges')).toStrictEqual(FIXTURE_MERGES)
		expect(metadata.get('tokenizer.ggml.add_bos_token')).toStrictEqual({
			encoding: 'bool',
			value: false,
		})
	})

	it('reads the GPT-2 pre-tokenizer and the string merge form', () => {
		expect(
			readTokenizerPre({
				pre_tokenizer: {
					type: 'ByteLevel',
					add_prefix_space: false,
					use_regex: true,
				},
			}),
		).toBe('gpt-2')
		expect(readMerges([['a', 'b'], 'c d'])).toStrictEqual(['a b', 'c d'])
		expect(() => readMerges(['a b c'])).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		expect(() => readMerges('a b')).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})

	it('marks a non-special added token as defined', () => {
		const metadata = tokenizerToMetadata(
			buildFixtureTokenizerJSON({
				added_tokens: [buildFixtureAdded({ special: false })],
			}),
		)
		expect(readMetadataIntegers(metadata, 'tokenizer.ggml.token_type')?.[0]).toBe(4)
	})

	it('writes no special id and no template, and add_bos_token false, without a tokenizer_config.json', () => {
		const metadata = tokenizerToMetadata(buildChatBaseTokenizerJSON())
		expect([...metadata.keys()]).toStrictEqual([
			'tokenizer.ggml.model',
			'tokenizer.ggml.pre',
			'tokenizer.ggml.tokens',
			'tokenizer.ggml.token_type',
			'tokenizer.ggml.merges',
			'tokenizer.ggml.add_bos_token',
		])
		expect(metadata.get('tokenizer.ggml.add_bos_token')).toStrictEqual({
			encoding: 'bool',
			value: false,
		})
		expect(tokenizerToMetadata(buildChatBaseTokenizerJSON(), undefined)).toStrictEqual(metadata)
	})

	it('writes the template and the four special ids a tokenizer_config.json names, in GGUF order', () => {
		const metadata = tokenizerToMetadata(
			buildChatBaseTokenizerJSON(),
			buildTokenizerConfigJSON({
				bos_token: '<|im_start|>',
				eos_token: {
					content: '<|im_end|>',
					lstrip: false,
					normalized: false,
					special: true,
				},
				eot_token: FIXTURE_SPECIAL,
				eom_token: '<|im_end|>',
				chat_template: CHAT_BASE_TEMPLATE,
			}),
		)
		expect([...metadata.keys()].slice(5)).toStrictEqual([
			'tokenizer.ggml.bos_token_id',
			'tokenizer.ggml.eos_token_id',
			'tokenizer.ggml.eot_token_id',
			'tokenizer.ggml.eom_token_id',
			'tokenizer.ggml.add_bos_token',
			'tokenizer.chat_template',
		])
		expect(
			[
				'tokenizer.ggml.bos_token_id',
				'tokenizer.ggml.eos_token_id',
				'tokenizer.ggml.eot_token_id',
				'tokenizer.ggml.eom_token_id',
			].map((key) => metadata.get(key)),
		).toStrictEqual([264, 265, 0, 265].map((value) => ({ encoding: 'uint32', value })))
		expect(metadata.get('tokenizer.chat_template')).toStrictEqual({
			encoding: 'string',
			value: CHAT_BASE_TEMPLATE,
		})
	})

	it('reads add_bos_token where no post-processor overrides it, as llama.cpp does', () => {
		for (const [processor, asked, written] of [
			[null, true, true],
			[null, false, false],
			[null, null, false],
			[null, undefined, false],
			[
				{
					type: 'ByteLevel',
					add_prefix_space: false,
					trim_offsets: true,
				},
				true,
				false,
			],
		] as const) {
			const metadata = tokenizerToMetadata(
				buildFixtureTokenizerJSON({ post_processor: processor }),
				buildTokenizerConfigJSON({ add_bos_token: asked }),
			)
			expect([processor, asked, metadata.get('tokenizer.ggml.add_bos_token')]).toStrictEqual([
				processor,
				asked,
				{ encoding: 'bool', value: written },
			])
		}
	})

	it('writes nothing for a special token no added token carries, or one set to null', () => {
		const metadata = tokenizerToMetadata(
			buildChatBaseTokenizerJSON(),
			buildTokenizerConfigJSON({
				bos_token: 'hell',
				eos_token: { content: '<|im_stop|>' },
				eot_token: null,
				chat_template: null,
			}),
		)
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.tokens')).toContain('hell')
		for (const key of [
			'tokenizer.ggml.bos_token_id',
			'tokenizer.ggml.eos_token_id',
			'tokenizer.ggml.eot_token_id',
			'tokenizer.ggml.eom_token_id',
			'tokenizer.chat_template',
		]) {
			expect([key, metadata.has(key)]).toStrictEqual([key, false])
		}
	})

	it('refuses a tokenizer_config.json member it cannot read with FORMAT, naming the member', () => {
		for (const [changes, key] of [
			[{ bos_token: 1 }, 'bos_token'],
			[{ eos_token: { content: 2 } }, 'eos_token'],
			[{ eot_token: ['<|im_end|>'] }, 'eot_token'],
			[{ eom_token: true }, 'eom_token'],
			[
				{
					chat_template: [{ name: 'default', template: CHAT_BASE_TEMPLATE }],
				},
				'chat_template',
			],
			[{ add_bos_token: 'yes' }, 'add_bos_token'],
		] as const) {
			expect(
				captureError(() =>
					tokenizerToMetadata(buildChatBaseTokenizerJSON(), buildTokenizerConfigJSON(changes)),
				),
			).toMatchObject({
				code: 'FORMAT',
				context: { subject: 'tokenizer_config.json', key },
				message: expect.stringContaining(key),
			})
		}
		for (const text of ['[]', 'not json']) {
			expect(
				captureError(() => tokenizerToMetadata(buildFixtureTokenizerJSON(), text)),
			).toMatchObject({
				code: 'FORMAT',
				context: { subject: 'tokenizer_config.json' },
			})
		}
	})

	it('refuses a definition the projection cannot read with FORMAT', () => {
		const cases: ReadonlyArray<Readonly<Record<string, unknown>>> = [
			{ normalizer: { type: 'NFC' } },
			{ pre_tokenizer: { type: 'Metaspace' } },
			{ pre_tokenizer: { type: 'ByteLevel', add_prefix_space: true } },
			{ decoder: { type: 'Metaspace' } },
			{ post_processor: { type: 'TemplateProcessing' } },
			{ model: buildFixtureModel({ type: 'WordPiece' }) },
			{ model: buildFixtureModel({ byte_fallback: true }) },
			{ model: buildFixtureModel({}, { he: 300 }) },
			{ model: buildFixtureModel({}, { extra: 5 }) },
			{ model: buildFixtureModel({}, { he: -1 }) },
			{ added_tokens: [buildFixtureAdded({ lstrip: true })] },
			{ added_tokens: [buildFixtureAdded({ content: 'other' })] },
			{ added_tokens: ['x'] },
		]
		for (const changes of cases) {
			expect(() => tokenizerToMetadata(buildFixtureTokenizerJSON(changes))).toThrow(
				expect.objectContaining({ code: 'FORMAT' }),
			)
		}
	})

	it('reads the qwen35 pre-tokenizer, NFC normalizer, added_tokens_decoder, template fallback, and unused padding', () => {
		const qwenPre = {
			type: 'Sequence',
			pretokenizers: [
				{
					type: 'Split',
					pattern: { Regex: QWEN35_SPLIT_PATTERN },
					behavior: 'Isolated',
					invert: false,
				},
				{
					type: 'ByteLevel',
					add_prefix_space: false,
					use_regex: false,
				},
			],
		}
		expect(readTokenizerPre({ pre_tokenizer: qwenPre })).toBe('qwen35')
		const metadata = tokenizerToMetadata(
			buildFixtureTokenizerJSON({
				normalizer: { type: 'NFC' },
				pre_tokenizer: qwenPre,
			}),
			JSON.stringify({
				bos_token: '<|im_start|>',
				eos_token: '<|im_end|>',
				added_tokens_decoder: {
					264: { content: '<|im_start|>', special: true },
					265: { content: '<|im_end|>', special: true },
				},
			}),
			'{{ messages[0].content }}',
		)
		expect(metadata.get('tokenizer.ggml.pre')).toStrictEqual({
			encoding: 'string',
			value: 'qwen35',
		})
		expect(metadata.get('tokenizer.chat_template')).toStrictEqual({
			encoding: 'string',
			value: '{{ messages[0].content }}',
		})
		expect(metadata.get('tokenizer.ggml.bos_token_id')).toStrictEqual({
			encoding: 'uint32',
			value: 264,
		})
		expect(readMetadataStrings(metadata, 'tokenizer.ggml.tokens')?.slice(264)).toStrictEqual([
			'<|im_start|>',
			'<|im_end|>',
		])
		expect(() =>
			tokenizerToMetadata(
				buildFixtureTokenizerJSON({ pre_tokenizer: qwenPre }),
				JSON.stringify({
					added_tokens_decoder: {
						0: { content: 'conflict', special: true },
					},
				}),
			),
		).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		const qwenConfig = JSON.stringify({
			model_type: 'qwen3_5_text',
			hidden_size: 32,
			num_hidden_layers: 4,
			num_attention_heads: 4,
			num_key_value_heads: 2,
			head_dim: 16,
			intermediate_size: 64,
			vocab_size: 266,
			rms_norm_eps: 1e-6,
			full_attention_interval: 4,
			linear_conv_kernel_dim: 4,
			linear_key_head_dim: 16,
			linear_value_head_dim: 16,
			linear_num_key_heads: 2,
			linear_num_value_heads: 4,
			tie_word_embeddings: true,
		})
		const { metadata: padded } = buildBaseMetadata(
			buildFixtureTokenizerJSON({
				normalizer: { type: 'NFC' },
				pre_tokenizer: qwenPre,
			}),
			qwenConfig,
		)
		expect(readMetadataStrings(padded, 'tokenizer.ggml.tokens')?.slice(264)).toStrictEqual([
			'[PAD264]',
			'[PAD265]',
		])
		expect(readMetadataIntegers(padded, 'tokenizer.ggml.token_type')?.slice(264)).toStrictEqual([
			5, 5,
		])
		expect(
			readMetadataStrings(
				buildBaseMetadata(buildFixtureTokenizerJSON(), buildConfigJSON({ vocab_size: 266 }))
					.metadata,
				'tokenizer.ggml.tokens',
			),
		).toHaveLength(264)
		expect(() =>
			importBase(
				buildFixtureCheckpoint(true),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({ vocab_size: 266 }),
			),
		).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})
})

describe('importBase', () => {
	it('imports a tied checkpoint into a GGUF file the reader reads back', () => {
		const base = importBase(
			buildFixtureCheckpoint(true),
			buildFixtureTokenizerJSON(),
			buildConfigJSON(),
		)
		const header = readGGUFHeader(base)
		expect(header.metadata).toStrictEqual(
			new Map([
				...configToMetadata(buildConfigJSON()),
				...tokenizerToMetadata(buildFixtureTokenizerJSON()),
			]),
		)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(FIXTURE_TARGETS)
		expect(header.tensors.every((tensor) => tensor.offset % 32 === 0)).toBe(true)
		expect(header.tensors.map((tensor) => tensor.format)).toStrictEqual(
			FIXTURE_TENSORS.map(([, shape]) => (shape.length === 1 ? 'F32' : 'BF16')),
		)
		expect(header.tensors.map((tensor) => tensor.dimensions)).toStrictEqual(
			FIXTURE_TENSORS.map(([, shape]) => shape.toReversed()),
		)
	})

	it('writes every one-dimensional tensor as F32 and every other tensor as stored, from each format', async () => {
		for (const format of ['F32', 'F16', 'BF16'] as const) {
			const entries = buildFixtureEntries(format)
			const source = new MemorySource(
				importBase(
					buildFixtureSafetensors(entries),
					buildFixtureTokenizerJSON(),
					buildConfigJSON(),
				),
			)
			const header = await readGGUF(source)
			const gains = header.tensors.filter((tensor) => tensor.dimensions.length === 1)
			expect(gains.map((tensor) => tensor.name)).toStrictEqual([
				'blk.0.attn_norm.weight',
				'blk.0.ffn_norm.weight',
				'output_norm.weight',
			])
			expect(header.tensors.map((tensor) => [tensor.name, tensor.format])).toStrictEqual(
				header.tensors.map((tensor) => [
					tensor.name,
					tensor.dimensions.length === 1 ? 'F32' : format,
				]),
			)
			for (const tensor of gains) {
				const index = FIXTURE_TARGETS.indexOf(tensor.name)
				const [, shape] = FIXTURE_TENSORS[index] ?? ['', [0]]
				expect(computeTensorBytes(tensor)).toBe(4 * computeElements(shape))
				expect(Array.from(await readGGUFTensor(source, header, tensor))).toStrictEqual(
					buildFixtureValues(index, computeElements(shape)),
				)
			}
		}
	})

	it('runs a forward over its F32 gains bit for bit as over the same checkpoint with BF16 gains', async () => {
		const weights = buildTinyWeights()
		const checkpoint = buildFixtureSafetensors(
			TINY_TENSORS.map(([name, shape]) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: encodeBF16(Array.from(readTinyTensor(weights, name))),
			})),
		)
		const base = importBase(checkpoint, buildFixtureTokenizerJSON(), buildConfigJSON(TINY_CONFIG))
		const header = readGGUFHeader(base)
		const gains = header.tensors.filter((tensor) => tensor.dimensions.length === 1)
		expect(gains).toHaveLength(2 * TINY_ARCHITECTURE.layers + 1)
		expect(gains.every((tensor) => tensor.format === 'F32')).toBe(true)
		// The same tensors with each gain narrowed back into the first half of its slot as BF16, the
		// format the checkpoint stores it in: an F32 widened from BF16 keeps its high half exactly.
		const data = base.slice(header.offset)
		for (const tensor of gains) {
			const values = Array.from(
				widenTensor(
					data.subarray(tensor.offset, tensor.offset + computeTensorBytes(tensor)),
					'F32',
				),
			)
			data.set(encodeBF16(values), tensor.offset)
		}
		const narrowed = buildGGUF(
			header.metadata,
			header.tensors.map((tensor): GGUFTensor =>
				tensor.dimensions.length === 1 ? { ...tensor, format: 'BF16' } : tensor,
			),
			data,
		)
		const control = flipTensorBit(base, 'blk.1.ffn_norm.weight', 20)
		const states = PARITY_STATES.map((state) => createTokenizer(header.metadata).encode(state))
		const features = await Promise.all(
			[base, narrowed, control].map(async (bytes) => {
				const backbone = await createBackbone(new MemorySource(bytes), {
					executor: createSerialExecutor(),
					strict: true,
				})
				try {
					const read: Float32Array[] = []
					for (const tokens of states)
						read.push(await backbone.embed(tokens, TINY_ARCHITECTURE.layers))
					return read
				} finally {
					await backbone.destroy()
				}
			}),
		)
		const [wide, narrow, flipped] = features
		expect(
			readGGUFHeader(narrowed).tensors.filter((tensor) => tensor.format === 'BF16'),
		).toHaveLength(header.tensors.length)
		expect(
			wide?.every((feature, index) => matchesBits(feature, narrow?.[index] ?? new Float32Array(0))),
		).toBe(true)
		expect(
			wide?.some(
				(feature, index) => !matchesBits(feature, flipped?.[index] ?? new Float32Array(0)),
			),
		).toBe(true)
	})

	it("writes the template, the special ids, and add_bos_token from tokenizer_config.json, its ids taking config.json's place", () => {
		const header = readGGUFHeader(buildTinyChatBase())
		expect(readMetadataString(header.metadata, 'tokenizer.chat_template')).toBe(CHAT_BASE_TEMPLATE)
		expect(readMetadataInteger(header.metadata, 'tokenizer.ggml.bos_token_id')).toBe(264)
		expect(readMetadataInteger(header.metadata, 'tokenizer.ggml.eos_token_id')).toBe(265)
		expect(readMetadataBoolean(header.metadata, 'tokenizer.ggml.add_bos_token')).toBe(false)
		const tokenizer = buildChatBaseTokenizerJSON()
		const config = buildConfigJSON({
			...TINY_CONFIG,
			vocab_size: 266,
			bos_token_id: 0,
			eos_token_id: 0,
		})
		const settings = buildTokenizerConfigJSON({
			bos_token: '<|im_start|>',
			eos_token: '<|im_end|>',
		})
		const replaced = readGGUFHeader(
			importBase(buildChatBaseCheckpoint(), tokenizer, config, settings),
		)
		expect(readMetadataInteger(replaced.metadata, 'tokenizer.ggml.bos_token_id')).toBe(264)
		expect(readMetadataInteger(replaced.metadata, 'tokenizer.ggml.eos_token_id')).toBe(265)
		expect(replaced.metadata).toStrictEqual(
			new Map([...configToMetadata(config), ...tokenizerToMetadata(tokenizer, settings)]),
		)
		const kept = readGGUFHeader(importBase(buildChatBaseCheckpoint(), tokenizer, config))
		expect(readMetadataInteger(kept.metadata, 'tokenizer.ggml.bos_token_id')).toBe(0)
		expect(readMetadataInteger(kept.metadata, 'tokenizer.ggml.eos_token_id')).toBe(0)
	})

	it("imports a checkpoint without a tokenizer_config.json as before: config.json's ids, no template, nothing prepended", () => {
		const weights = buildFixtureCheckpoint(true)
		const base = importBase(weights, buildFixtureTokenizerJSON(), buildConfigJSON())
		expect(
			importBase(weights, buildFixtureTokenizerJSON(), buildConfigJSON(), undefined),
		).toStrictEqual(base)
		const { metadata } = readGGUFHeader(base)
		expect(readMetadataInteger(metadata, 'tokenizer.ggml.bos_token_id')).toBe(0)
		expect(readMetadataInteger(metadata, 'tokenizer.ggml.eos_token_id')).toBe(0)
		expect(readMetadataBoolean(metadata, 'tokenizer.ggml.add_bos_token')).toBe(false)
		for (const key of [
			'tokenizer.chat_template',
			'tokenizer.ggml.eot_token_id',
			'tokenizer.ggml.eom_token_id',
		]) {
			expect([key, metadata.has(key)]).toStrictEqual([key, false])
		}
		const settings = buildTokenizerConfigJSON()
		expect(
			importBase(weights, buildFixtureTokenizerJSON(), buildConfigJSON(), settings),
		).toStrictEqual(base)
	})

	it('refuses a special id past the vocabulary, and add_bos_token with no beginning-of-sequence id, with FORMAT', () => {
		const weights = buildFixtureCheckpoint(true)
		for (const [config, settings, key, named] of [
			[buildConfigJSON({ eos_token_id: 264 }), undefined, 'tokenizer.ggml.eos_token_id', '264'],
			[buildConfigJSON({ bos_token_id: 300 }), undefined, 'tokenizer.ggml.bos_token_id', '300'],
			[
				buildConfigJSON({ bos_token_id: undefined }),
				buildTokenizerConfigJSON({
					bos_token: undefined,
					add_bos_token: true,
				}),
				'tokenizer.ggml.add_bos_token',
				'add_bos_token',
			],
		] as const) {
			expect(
				captureError(() => importBase(weights, buildFixtureTokenizerJSON(), config, settings)),
			).toMatchObject({
				code: 'FORMAT',
				context: { key },
				message: expect.stringContaining(named),
			})
		}
		expect(() =>
			importBase(
				weights,
				buildFixtureTokenizerJSON(),
				buildConfigJSON({ bos_token_id: undefined }),
				buildTokenizerConfigJSON({ add_bos_token: true }),
			),
		).not.toThrow()
	})

	it('keeps every value, reordering only the query and key rows into interleaved heads', async () => {
		const base = importBase(
			buildFixtureCheckpoint(true),
			buildFixtureTokenizerJSON(),
			buildConfigJSON(),
		)
		const source = new MemorySource(base)
		const header = await readGGUF(source)
		const orders = new Map([
			['blk.0.attn_q.weight', [0, 2, 1, 3, 4, 6, 5, 7]],
			['blk.0.attn_k.weight', [0, 2, 1, 3]],
		])
		for (const [index, tensor] of header.tensors.entries()) {
			const [, shape] = FIXTURE_TENSORS[index] ?? ['', [0]]
			const columns = shape[1] ?? shape[0] ?? 0
			const values = buildFixtureValues(index, computeElements(shape))
			const order =
				orders.get(tensor.name) ??
				Array.from({ length: shape.length === 2 ? (shape[0] ?? 0) : 1 }, (_, row) => row)
			const expected =
				shape.length === 2
					? order.flatMap((row) => values.slice(row * columns, (row + 1) * columns))
					: values
			expect(Array.from(await readGGUFTensor(source, header, tensor))).toStrictEqual(expected)
		}
	})

	it('imports an untied checkpoint with its output projection last, whether config.json says false or omits the key', () => {
		for (const tie of [false, undefined]) {
			const header = readGGUFHeader(
				importBase(
					buildFixtureCheckpoint(false),
					buildFixtureTokenizerJSON(),
					buildConfigJSON({ tie_word_embeddings: tie }),
				),
			)
			expect(header.tensors.at(-1)).toMatchObject({
				name: 'output.weight',
				dimensions: [8, 264],
			})
		}
	})

	it('refuses a checkpoint that lacks a tensor, holds an unmapped one, or disagrees with the configuration, naming the tensor', () => {
		const tokenizer = buildFixtureTokenizerJSON()
		const config = buildConfigJSON()
		const extra = buildFixtureSafetensors([
			...FIXTURE_TENSORS.map(([name, shape]) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: new Uint8Array(computeElements(shape) * 2),
			})),
			{
				name: 'model.rotary.inv_freq',
				dtype: 'F32',
				shape: [2],
				bytes: new Uint8Array(8),
			},
		])
		const missing = buildFixtureSafetensors(
			FIXTURE_TENSORS.slice(1).map(([name, shape]) => ({
				name,
				dtype: 'BF16',
				shape,
				bytes: new Uint8Array(computeElements(shape) * 2),
			})),
		)
		for (const [weights, text, settings, name] of [
			[extra, tokenizer, config, 'model.rotary.inv_freq'],
			[missing, tokenizer, config, 'model.embed_tokens.weight'],
			[
				buildFixtureCheckpoint(true),
				tokenizer,
				buildConfigJSON({ intermediate_size: 16 }),
				'model.layers.0.mlp.gate_proj.weight',
			],
		] as const) {
			expect(captureError(() => importBase(weights, text, settings))).toMatchObject({
				code: 'FORMAT',
				context: { name },
				message: expect.stringContaining(name),
			})
		}
		expect(() =>
			importBase(buildFixtureCheckpoint(true), tokenizer, buildConfigJSON({ vocab_size: 265 })),
		).toThrow(expect.objectContaining({ code: 'FORMAT' }))
	})

	it('reorders rotary rows into interleaved pairs within each head', () => {
		expect(Array.from(interleaveRotary(Uint8Array.of(0, 1, 2, 3, 4, 5, 6, 7), 2, 1))).toStrictEqual(
			[0, 2, 1, 3, 4, 6, 5, 7],
		)
		expect(
			Array.from(interleaveRotary(Uint8Array.of(10, 11, 20, 21, 30, 31, 40, 41), 1, 2)),
		).toStrictEqual([10, 11, 30, 31, 20, 21, 40, 41])
		for (const [length, heads, row] of [
			[6, 1, 4],
			[6, 4, 1],
			[6, 2, 1],
			[6, 0, 1],
		] as const) {
			expect(() => interleaveRotary(new Uint8Array(length), heads, row)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(Array.from(interleaveRotary(Uint8Array.of(0, 1, 2, 3, 4, 5), 1, 1))).toStrictEqual([
			0, 3, 1, 4, 2, 5,
		])
		expect(Array.from(encodeBF16([1]))).toStrictEqual([0x80, 0x3f])
	})

	it('lists Llama tensors in GGUF order with their extents', () => {
		const architecture = readArchitecture(configToMetadata(buildConfigJSON()))
		expect(
			listLlamaTensors(architecture, true).map(([source, target]) => [source, target]),
		).toStrictEqual(FIXTURE_TENSORS.map(([name], index) => [name, FIXTURE_TARGETS[index]]))
		expect(listLlamaTensors(architecture, false).at(-1)).toStrictEqual([
			'lm_head.weight',
			'output.weight',
			[8, 264],
		])
		expect(computeTensorDimensions('attn_output.weight', architecture)).toStrictEqual([8, 8])
		expect(() => computeTensorDimensions('rope_freqs.weight', architecture)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})

	it('counts the tensors listLlamaTensors lists, without listing them', () => {
		const shape = readArchitecture(configToMetadata(buildConfigJSON()))
		for (const layers of [1, 2, 3, 30]) {
			const architecture = { ...shape, layers }
			for (const tied of [true, false]) {
				expect(computeTensorCount(architecture, tied)).toBe(
					listLlamaTensors(architecture, tied).length,
				)
			}
		}
		expect(computeTensorCount({ ...shape, layers: 1 }, true)).toBe(FIXTURE_TENSORS.length)
		expect(computeTensorCount({ ...shape, layers: 4_000_000_000 }, true)).toBe(36_000_000_002)
	})

	it('refuses a declared layer count the checkpoint cannot hold with FORMAT, naming the count and the first missing tensor', () => {
		for (const layers of HOSTILE_LAYERS) {
			const error = captureError(() =>
				importBase(
					buildFixtureCheckpoint(true),
					buildFixtureTokenizerJSON(),
					buildConfigJSON({ num_hidden_layers: layers }),
				),
			)
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({
				code: 'FORMAT',
				context: {
					name: 'model.layers.1.input_layernorm.weight',
					layers,
					needed: computeTensorCount({ ...TINY_ARCHITECTURE, layers }, true),
					tensors: FIXTURE_TENSORS.length,
				},
				message: expect.stringContaining(String(layers)),
			})
		}
		const base = importBase(
			buildFixtureCheckpoint(true),
			buildFixtureTokenizerJSON(),
			buildConfigJSON(),
		)
		expect(readArchitecture(readGGUFHeader(base).metadata).layers).toBe(1)
	})

	it('refuses a model whose F32 weights overflow the 4 GiB WebAssembly memory, before reading a tensor', () => {
		const error = captureError(() =>
			importBase(
				buildFixtureCheckpoint(true),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({ intermediate_size: 45_000_000 }),
			),
		)
		expect(error).toBeInstanceOf(InferError)
		expect(error).toMatchObject({
			code: 'FORMAT',
			context: { subject: 'config.json' },
			message: expect.stringContaining(String(KERNEL_PAGES * MEMORY_PAGE)),
		})
	})
})

describe('helpers checkpoint readers', () => {
	it('reads one file into tensors that view its data', () => {
		const entries = buildFixtureEntries('F16')
		const weights = buildFixtureSafetensors(entries)
		const tensors = readCheckpoint(weights)
		expect(tensors.map((tensor) => [tensor.name, tensor.format, tensor.dimensions])).toStrictEqual(
			entries.map((entry) => [entry.name, 'F16', entry.shape.toReversed()]),
		)
		expect(tensors.map((tensor) => Array.from(tensor.bytes))).toStrictEqual(
			entries.map((entry) => Array.from(entry.bytes)),
		)
		expect(tensors[0]?.bytes.buffer).toBe(weights.buffer)
	})

	it('reads every shard an index names, a single shard included, to the tensors of the one file', () => {
		const weights = buildFixtureSafetensors(buildFixtureEntries('BF16'))
		const whole = readCheckpoint(weights)
		for (const names of [
			buildShardNames(2),
			buildShardNames(3),
			['model.safetensors-00001-of-00001.safetensors'],
		]) {
			const { index, shards } = buildShards(weights, names)
			const read = readShards(index, shards)
			expect(read.map((tensor) => tensor.name).toSorted()).toStrictEqual(
				whole.map((tensor) => tensor.name).toSorted(),
			)
			for (const tensor of read) {
				const original = whole.find((entry) => entry.name === tensor.name)
				expect(original).toBeDefined()
				expect(tensor.dimensions).toStrictEqual(original?.dimensions)
				expect(Array.from(tensor.bytes)).toStrictEqual(Array.from(original?.bytes ?? []))
			}
		}
	})

	it('refuses each shard inconsistency with its code, naming the shard and the tensor', () => {
		const entries = buildFixtureEntries('BF16')
		const first = entries.slice(0, 6)
		const second = entries.slice(6)
		const shards = new Map([
			['a.safetensors', buildFixtureSafetensors(first)],
			['b.safetensors', buildFixtureSafetensors(second)],
		])
		const mapping = [
			...first.map((entry) => [entry.name, 'a.safetensors'] as const),
			...second.map((entry) => [entry.name, 'b.safetensors'] as const),
		]
		const embedding = 'model.embed_tokens.weight'
		const norm = 'model.norm.weight'
		expect(readShards(buildShardIndex(mapping), shards)).toHaveLength(entries.length)
		const cases = [
			[
				'an index naming a shard the call lacks',
				buildShardIndex(mapping),
				new Map([['a.safetensors', buildFixtureSafetensors(first)]]),
				'ARGUMENT',
				{ shard: 'b.safetensors' },
			],
			[
				'a supplied shard the index names for no tensor',
				buildShardIndex(mapping),
				new Map([...shards, ['c.safetensors', buildFixtureSafetensors([])]]),
				'ARGUMENT',
				{ shard: 'c.safetensors' },
			],
			[
				'a tensor stored in two shards',
				buildShardIndex(mapping),
				new Map([
					['a.safetensors', buildFixtureSafetensors(first)],
					['b.safetensors', buildFixtureSafetensors([...second, ...entries.slice(0, 1)])],
				]),
				'FORMAT',
				{ name: embedding, shards: ['a.safetensors', 'b.safetensors'] },
			],
			[
				'a shard holding a tensor the index does not list',
				buildShardIndex(mapping.filter(([name]) => name !== norm)),
				shards,
				'FORMAT',
				{ name: norm, shard: 'b.safetensors' },
			],
			[
				'a shard holding a tensor the index maps to another shard',
				buildShardIndex(
					mapping.map(([name, shard]) => [name, name === norm ? 'a.safetensors' : shard] as const),
				),
				shards,
				'FORMAT',
				{ name: norm, shard: 'b.safetensors' },
			],
			[
				'an index mapping a tensor to a shard that does not hold it',
				buildShardIndex([...mapping, ['model.extra.weight', 'a.safetensors']]),
				shards,
				'FORMAT',
				{ name: 'model.extra.weight', shard: 'a.safetensors' },
			],
			[
				'an unreadable shard',
				buildShardIndex(mapping),
				new Map([...shards, ['b.safetensors', buildSafetensorsHeader('[1]')]]),
				'FORMAT',
				{ shard: 'b.safetensors' },
			],
			[
				'a weight_map entry that is no file name',
				JSON.stringify({ weight_map: { [embedding]: 1 } }),
				shards,
				'FORMAT',
				{ name: embedding },
			],
		] as const
		for (const [label, index, supplied, code, context] of cases) {
			const error = captureError(() => readShards(index, supplied))
			expect([label, isInferError(error)]).toStrictEqual([label, true])
			expect([label, error]).toMatchObject([label, { code, context }])
			for (const value of Object.values(context).flat()) {
				expect([label, error]).toMatchObject([
					label,
					{ message: expect.stringContaining(String(value)) },
				])
			}
		}
		for (const index of ['[]', '{}', '{"weight_map":[]}']) {
			expect(() => readShards(index, shards)).toThrow(expect.objectContaining({ code: 'FORMAT' }))
		}
	})

	it('drops only the names a pattern matches, whatever the pattern flags', () => {
		const tensors = readCheckpoint(
			buildFixtureSafetensors([
				...buildFixtureEntries('F32'),
				FIXTURE_INV_FREQ,
				{ ...FIXTURE_INV_FREQ, name: 'model.rotary_emb.inv_freq' },
				{ ...FIXTURE_INV_FREQ, name: 'rotary_emb.inv_freq' },
			]),
		)
		expect(dropTensors(tensors, LLAMA_BOOKKEEPING).map((tensor) => tensor.name)).toStrictEqual([
			...FIXTURE_TENSORS.map(([name]) => name),
			'rotary_emb.inv_freq',
		])
		const global = /inv_freq$/g
		for (const _ of [0, 1]) {
			expect(dropTensors(tensors, [global]).map((tensor) => tensor.name)).toStrictEqual(
				FIXTURE_TENSORS.map(([name]) => name),
			)
		}
		expect(dropTensors(tensors, [])).toHaveLength(tensors.length)
	})

	it('matches two tensors by extents and value bits, across formats', () => {
		expect(
			matchesTensor(buildFixtureTensor([1, -2], 'BF16'), buildFixtureTensor([1, -2], 'BF16')),
		).toBe(true)
		expect(
			matchesTensor(buildFixtureTensor([1, -2], 'BF16'), buildFixtureTensor([1, -2], 'F32')),
		).toBe(true)
		expect(
			matchesTensor(buildFixtureTensor([1, -2], 'F16'), buildFixtureTensor([1, -2], 'BF16')),
		).toBe(true)
		expect(
			matchesTensor(buildFixtureTensor([1, -2], 'BF16'), buildFixtureTensor([1, 2], 'BF16')),
		).toBe(false)
		expect(matchesTensor(buildFixtureTensor([0], 'F32'), buildFixtureTensor([-0], 'F16'))).toBe(
			false,
		)
		expect(
			matchesTensor(buildFixtureTensor([1, 2], 'F32'), {
				...buildFixtureTensor([1, 2], 'F32'),
				dimensions: [1, 2],
			}),
		).toBe(false)
		expect(matchesTensor(buildFixtureTensor([1], 'F32'), buildFixtureTensor([1, 1], 'F32'))).toBe(
			false,
		)
	})
})

describe('matchesElements', () => {
	it('matches extent lists of one length with equal extents at every index', () => {
		expect(matchesElements([576, 49152], [576, 49152])).toBe(true)
		expect(matchesElements([], [])).toBe(true)
		expect(matchesElements([-0], [0])).toBe(true)
		expect(matchesElements([576], [576, 1])).toBe(false)
		expect(matchesElements([576, 1], [576])).toBe(false)
		expect(matchesElements([576, 49152], [49152, 576])).toBe(false)
		expect(matchesElements([Number.NaN], [Number.NaN])).toBe(false)
	})

	it('matches typed arrays element for element, and skips a hole in the first list as every does', () => {
		expect(matchesElements(Uint8Array.of(1, 255), Uint8Array.of(1, 255))).toBe(true)
		expect(matchesElements(Uint8Array.of(1, 255), Uint8Array.of(1, 254))).toBe(false)
		expect(matchesElements(Uint8Array.of(1, 2), Uint8Array.of(1))).toBe(false)
		expect(matchesElements(Uint32Array.of(0x80000000), Uint32Array.of(0))).toBe(false)
		expect(matchesElements(Uint32Array.of(7, 8), [7, 8])).toBe(true)
		expect(matchesElements(new Array<number>(2), [7, 8])).toBe(true)
		expect(matchesElements([7, 8], new Array<number>(2))).toBe(false)
	})

	it('decides the extent checks of matchesTensor and readNamedTensor', () => {
		const base = buildTinyBase()
		const header = readGGUFHeader(base)
		const width = TINY_ARCHITECTURE.dimension
		expect(readNamedTensor(base, header, 'output_norm.weight', [width])).toHaveLength(width)
		expect(
			captureError(() => readNamedTensor(base, header, 'output_norm.weight', [width, 1])),
		).toMatchObject({
			code: 'FORMAT',
			context: {
				name: 'output_norm.weight',
				dimensions: [width],
				expected: [width, 1],
			},
		})
		const tensor: CheckpointTensor = {
			name: 'grid',
			dimensions: [2, 3],
			format: 'F32',
			bytes: new Uint8Array(24),
		}
		expect(matchesTensor(tensor, { ...tensor })).toBe(true)
		expect(matchesTensor(tensor, { ...tensor, dimensions: [3, 2] })).toBe(false)
	})
})

describe('helpers checkpoint interop', () => {
	const tokenizer = buildFixtureTokenizerJSON()
	const formats = ['F32', 'F16', 'BF16'] as const

	it('imports one file and its 2-shard, 3-shard, and single-shard forms to the same bytes, in each format, tied and untied', () => {
		for (const format of formats) {
			for (const tied of [true, false]) {
				const config = buildConfigJSON({ tie_word_embeddings: tied })
				const weights = buildFixtureSafetensors([
					...buildFixtureEntries(format),
					...(tied ? [] : [buildFixtureOutput(format)]),
				])
				const base = importBase(weights, tokenizer, config)
				expect(readGGUFHeader(base).tensors.at(-1)?.name).toBe(
					tied ? 'output_norm.weight' : 'output.weight',
				)
				for (const names of [
					buildShardNames(2),
					buildShardNames(3),
					['model.safetensors-00001-of-00001.safetensors'],
				]) {
					const { index, shards } = buildShards(weights, names)
					expect(importShards(index, shards, tokenizer, config)).toStrictEqual(base)
				}
			}
		}
	})

	it('keeps each format, with the values of its single-file F32 twin', async () => {
		const config = buildConfigJSON({ tie_word_embeddings: false })
		const twin = new MemorySource(
			importBase(
				buildFixtureSafetensors([...buildFixtureEntries('F32'), buildFixtureOutput('F32')]),
				tokenizer,
				config,
			),
		)
		const reference = await readGGUF(twin)
		for (const format of formats) {
			const { index, shards } = buildShards(
				buildFixtureSafetensors([...buildFixtureEntries(format), buildFixtureOutput(format)]),
				buildShardNames(3),
			)
			const source = new MemorySource(importShards(index, shards, tokenizer, config))
			const header = await readGGUF(source)
			expect(header.metadata).toStrictEqual(reference.metadata)
			expect(header.tensors.map((tensor) => [tensor.name, tensor.dimensions])).toStrictEqual(
				reference.tensors.map((tensor) => [tensor.name, tensor.dimensions]),
			)
			expect(
				header.tensors.every(
					(tensor) => tensor.format === (tensor.dimensions.length === 1 ? 'F32' : format),
				),
			).toBe(true)
			for (const [position, tensor] of header.tensors.entries()) {
				const expected = requireValue(reference.tensors[position], 'the twin holds the tensor')
				expect(Array.from(await readGGUFTensor(source, header, tensor))).toStrictEqual(
					Array.from(await readGGUFTensor(twin, reference, expected)),
				)
			}
		}
	})

	it('drops a stored rotary frequency, per block or model-wide, in one file or a shard, to the same bytes', () => {
		const config = buildConfigJSON()
		for (const format of formats) {
			const entries = buildFixtureEntries(format)
			const base = importBase(buildFixtureSafetensors(entries), tokenizer, config)
			const stored = buildFixtureSafetensors([
				FIXTURE_INV_FREQ,
				...entries,
				{ ...FIXTURE_INV_FREQ, name: 'model.rotary_emb.inv_freq' },
			])
			expect(importBase(stored, tokenizer, config)).toStrictEqual(base)
			const { index, shards } = buildShards(stored, buildShardNames(2))
			expect(importShards(index, shards, tokenizer, config)).toStrictEqual(base)
		}
	})

	it('still refuses, by name, an unmapped tensor that is not bookkeeping', () => {
		const entries = buildFixtureEntries('BF16')
		for (const name of [
			'model.layers.0.self_attn.q_proj.bias',
			'model.layers.0.attention.bias',
			'model.layers.0.attention.masked_bias',
			'model.layers.0.self_attn.rotary_emb.inv_freq.scale',
			'rotary_emb.inv_freq',
			'model.rotary.inv_freq',
		]) {
			const weights = buildFixtureSafetensors([...entries, { ...FIXTURE_INV_FREQ, name }])
			const { index, shards } = buildShards(weights, buildShardNames(2))
			const refusal = {
				code: 'FORMAT',
				context: { name },
				message: expect.stringContaining(name),
			}
			expect(captureError(() => importBase(weights, tokenizer, buildConfigJSON()))).toMatchObject(
				refusal,
			)
			expect(
				captureError(() => importShards(index, shards, tokenizer, buildConfigJSON())),
			).toMatchObject(refusal)
		}
	})

	it('drops a tied output a saver wrote out in full when it equals the embedding, and refuses one that differs', () => {
		const config = buildConfigJSON({ tie_word_embeddings: true })
		const entries = buildFixtureEntries('BF16')
		const embedding = requireValue(entries[0], 'the fixture holds the embedding')
		const base = importBase(buildFixtureSafetensors(entries), tokenizer, config)
		for (const copy of [
			{ ...embedding, name: 'lm_head.weight' },
			{
				...embedding,
				name: 'lm_head.weight',
				dtype: 'F32',
				bytes: encodeFixtureValues(buildFixtureValues(0, 264 * 8), 'F32'),
			},
		]) {
			const weights = buildFixtureSafetensors([...entries, copy])
			expect(importBase(weights, tokenizer, config)).toStrictEqual(base)
			const { index, shards } = buildShards(weights, buildShardNames(2))
			expect(importShards(index, shards, tokenizer, config)).toStrictEqual(base)
		}
		const differing = buildFixtureSafetensors([...entries, buildFixtureOutput('BF16')])
		expect(captureError(() => importBase(differing, tokenizer, config))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'lm_head.weight' },
			message: expect.stringContaining('lm_head.weight'),
		})
	})

	it('refuses an untied configuration without lm_head.weight, and a tie_word_embeddings that is no boolean', () => {
		const weights = buildFixtureSafetensors(buildFixtureEntries('BF16'))
		expect(
			captureError(() =>
				importBase(weights, tokenizer, buildConfigJSON({ tie_word_embeddings: false })),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'lm_head.weight' },
			message: expect.stringContaining('tie_word_embeddings'),
		})
		expect(
			captureError(() =>
				importBase(weights, tokenizer, buildConfigJSON({ tie_word_embeddings: 'yes' })),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { key: 'tie_word_embeddings' },
		})
	})

	it('refuses tensors that share a name or whose bytes disagree with their extents', () => {
		const tensors = readCheckpoint(buildFixtureSafetensors(buildFixtureEntries('F32')))
		const config = buildConfigJSON()
		const first = requireValue(tensors[0], 'the fixture holds the embedding')
		const duplicated = captureError(() => importTensors([...tensors, first], tokenizer, config))
		expect(duplicated).toMatchObject({
			code: 'FORMAT',
			context: { name: first.name },
		})
		expect(
			captureError(() =>
				importTensors(
					[{ ...first, bytes: first.bytes.subarray(4) }, ...tensors.slice(1)],
					tokenizer,
					config,
				),
			),
		).toMatchObject({ code: 'FORMAT', context: { name: first.name } })
		expect(importTensors(tensors, tokenizer, config)).toStrictEqual(
			importBase(buildFixtureSafetensors(buildFixtureEntries('F32')), tokenizer, config),
		)
	})
})

describe('Qwen3.5 & streamBase import helpers', () => {
	it('lists Qwen3.5 tensors in tied/untied forms and refuses non-qwen35 architectures', () => {
		const tiedPlan = listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true)
		const untiedPlan = listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, false, 'model.')
		expect(tiedPlan).toHaveLength(1 + 3 * 14 + 11 + 1)
		expect(untiedPlan).toHaveLength(tiedPlan.length + 1)
		expect(tiedPlan[0]?.[0]).toBe('model.language_model.embed_tokens.weight')
		expect(untiedPlan.at(-1)).toStrictEqual(['lm_head.weight', 'output.weight', [32, 264]])
		expect(captureError(() => listQwen35Tensors(TINY_ARCHITECTURE, true))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('lists the 15 mtp.* tensors of a prediction block under blk.<layers>. and keeps mtp.* out of QWEN35_BOOKKEEPING', () => {
		const { layers, dimension } = TINY_HYBRID_ARCHITECTURE
		const trunk = listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true)
		const plan = listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true, 'model.language_model.', 1)
		expect(plan.slice(0, trunk.length)).toStrictEqual(trunk)
		const block = plan.slice(trunk.length)
		expect(block).toHaveLength(15)
		expect(block.slice(0, 4)).toStrictEqual(
			Object.entries(QWEN35_MTP_TENSORS).map(([source, target]) => [
				`mtp.${source}`,
				`blk.${layers}.${target}`,
				target === 'nextn.eh_proj.weight' ? [2 * dimension, dimension] : [dimension],
			]),
		)
		expect(block.slice(4).map(([source, target]) => [source, target])).toStrictEqual(
			trunk
				.filter(([, target]) => target.startsWith('blk.3.'))
				.map(([source, target]) => [
					source.replace('model.language_model.layers.3.', 'mtp.layers.0.'),
					target.replace('blk.3.', `blk.${layers}.`),
				]),
		)
		expect(
			listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, false, 'model.', 1).map(([source]) => source),
		).toContain('mtp.layers.0.self_attn.q_proj.weight')
		for (const predictors of [2, -1, 0.5]) {
			expect(
				captureError(() => listQwen35Tensors(TINY_HYBRID_ARCHITECTURE, true, 'model.', predictors)),
			).toMatchObject({ code: 'ARGUMENT', context: { predictors } })
		}
		expect(computeTensorDimensions('nextn.hnorm.weight', TINY_HYBRID_ARCHITECTURE)).toStrictEqual([
			dimension,
		])
		expect(
			[
				'model.visual.patch_embed.weight',
				'visual.blocks.0.attn.qkv.weight',
				'model.language_model.layers.0.self_attn.rotary_emb.inv_freq',
				'mtp.fc.weight',
				'mtp.layers.0.input_layernorm.weight',
			].map((name) => QWEN35_BOOKKEEPING.some((pattern) => pattern.test(name))),
		).toStrictEqual([true, true, true, false, false])
	})

	it('imports a complete mtp.* block as an inline prediction block that createBackbone and createDrafter read, unquantized, Q8_0, and Q4_K_M', async () => {
		const { weights, tokenizer, config, draft } = await buildTinyMTPSafetensors()
		const trunk = await buildTinyHybridSafetensors()
		const { layers } = TINY_HYBRID_ARCHITECTURE
		const imported = importBase(weights, tokenizer, config)
		const streamed = joinBytes(
			await Array.fromAsync(
				streamBase({
					source: {
						layout: 'single',
						weights: new MemorySource(weights),
					},
					tokenizer,
					config,
					chunk: 256,
				}),
			),
		)
		expect(streamed).toStrictEqual(imported)
		const header = readGGUFHeader(imported)
		expect(header.metadata.get('qwen35.block_count')).toStrictEqual({
			encoding: 'uint32',
			value: layers + 1,
		})
		expect(header.metadata.get('qwen35.nextn_predict_layers')).toStrictEqual({
			encoding: 'uint32',
			value: 1,
		})
		const architecture = readArchitecture(header.metadata)
		expect([architecture.layers, architecture.predictors]).toStrictEqual([layers, 1])
		const block = header.tensors.filter((tensor) => tensor.name.startsWith(`blk.${layers}.`))
		expect(block).toHaveLength(15)
		const draftHeader = readGGUFHeader(draft)
		const draftSource = new MemorySource(draft)
		const importedSource = new MemorySource(imported)
		for (const tensor of block) {
			const reference = requireValue(
				draftHeader.tensors.find((entry) => entry.name === tensor.name),
				tensor.name,
			)
			expect(tensor.format).toBe('F32')
			expect(tensor.dimensions).toStrictEqual(reference.dimensions)
			const values = await readGGUFTensor(importedSource, header, tensor)
			const expected = await readGGUFTensor(draftSource, draftHeader, reference)
			expect(values).toHaveLength(expected.length)
			const drift = values.reduce(
				(most, value, index) => Math.max(most, Math.abs(value - (expected[index] ?? 0))),
				0,
			)
			expect(drift).toBeLessThan(1e-6)
		}
		const recipes: ReadonlyArray<QuantizationRecipe | undefined> = [undefined, 'Q8_0', 'Q4_K_M']
		for (const recipe of recipes) {
			const file =
				recipe === undefined
					? imported
					: joinBytes(
							await Array.fromAsync(
								streamBase({
									source: {
										layout: 'single',
										weights: new MemorySource(weights),
									},
									tokenizer,
									config,
									recipe,
								}),
							),
						)
			const plain = joinBytes(
				await Array.fromAsync(
					streamBase({
						source: {
							layout: 'single',
							weights: new MemorySource(trunk.weights),
						},
						tokenizer: trunk.tokenizer,
						config: trunk.config,
						...(recipe === undefined ? {} : { recipe }),
					}),
				),
			)
			const fileHeader = readGGUFHeader(file)
			expect(
				fileHeader.tensors
					.filter((tensor) => tensor.name.startsWith(`blk.${layers}.nextn.`))
					.filter((tensor) => tensor.dimensions.length === 1)
					.map((tensor) => tensor.format),
			).toStrictEqual(['F32', 'F32', 'F32'])
			const backbone = await createBackbone(new MemorySource(file), {
				executor: createSerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => backbone.destroy())
			const lone = await createBackbone(new MemorySource(plain), {
				executor: createSerialExecutor(),
				strict: true,
				limit: TINY_HYBRID_LIMIT,
			})
			onTestFinished(() => lone.destroy())
			expect(backbone.architecture.predictors).toBe(1)
			expect(Array.from(await backbone.predict([1, 2, 3, 4]))).toStrictEqual(
				Array.from(await lone.predict([1, 2, 3, 4])),
			)
			const drafter = await createDrafter(new MemorySource(file), {
				backbone,
				executor: createSerialExecutor(),
				count: 2,
			})
			onTestFinished(() => drafter.destroy())
			const [plainTokens] = await collectDrafterGeneration(
				backbone.generate(DRAFTER_PROMPT, {
					limit: 6,
					sampler: createSampler({ temperature: 0 }),
				}),
			)
			const [draftedTokens, drafted] = await collectDrafterGeneration(
				backbone.generate(DRAFTER_PROMPT, {
					limit: 6,
					sampler: createSampler({ temperature: 0 }),
					drafter,
				}),
			)
			expect(draftedTokens).toStrictEqual(plainTokens)
			expect(drafted.drafter?.generated ?? 0).toBeGreaterThan(0)
		}
	})

	it('refuses a partial or misshapen mtp.* block with FORMAT and appends a recurrent flag for the prediction block', async () => {
		const { weights, tokenizer, config, predictor } = await buildTinyMTPSafetensors()
		const trunk = await buildTinyHybridSafetensors()
		const kept = readCheckpoint(trunk.weights)
		const lone = requireValue(
			readCheckpoint(weights).find((tensor) => tensor.name === 'mtp.fc.weight'),
			'mtp.fc.weight',
		)
		expect(captureError(() => importTensors([...kept, lone], tokenizer, config))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'mtp.pre_fc_norm_embedding.weight' },
		})
		const misshapen = predictor.map((entry) =>
			entry.name === 'mtp.norm.weight'
				? {
						...entry,
						shape: [entry.shape.length],
						bytes: entry.bytes.subarray(0, 4),
					}
				: entry,
		)
		const checkpoint = readCheckpoint(
			buildFixtureSafetensors([
				...kept.map((tensor) => ({
					name: tensor.name,
					dtype: tensor.format,
					shape: tensor.dimensions.toReversed(),
					bytes: tensor.bytes,
				})),
				...misshapen,
			]),
		)
		expect(captureError(() => importTensors(checkpoint, tokenizer, config))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'mtp.norm.weight' },
		})
		const stray = { ...lone, name: 'mtp.layers.1.mlp.up_proj.weight' }
		expect(
			captureError(() => importTensors([...readCheckpoint(weights), stray], tokenizer, config)),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'mtp.layers.1.mlp.up_proj.weight' },
		})
		const root = requireValue(parseJSONAs(config, isRecord), 'config.json')
		const text = root['text_config']
		const textConfig = isRecord(text) ? text : {}
		const layered = JSON.stringify({
			...root,
			text_config: {
				...textConfig,
				layer_types: ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
				mtp_num_hidden_layers: 1,
			},
		})
		const header = readGGUFHeader(importBase(weights, tokenizer, layered))
		expect(header.metadata.get('qwen35.attention.recurrent_layers')).toStrictEqual({
			encoding: 'array',
			element: 'bool',
			value: [true, true, true, false, false],
		})
		expect(readArchitecture(header.metadata).predictors).toBe(1)
		const stripped = readGGUFHeader(importBase(trunk.weights, trunk.tokenizer, layered))
		expect(stripped.metadata.has('qwen35.nextn_predict_layers')).toBe(false)
		expect(stripped.metadata.get('qwen35.block_count')).toStrictEqual({
			encoding: 'uint32',
			value: TINY_HYBRID_ARCHITECTURE.layers,
		})
		for (const count of [-1, 1.5, '1']) {
			expect(
				captureError(() =>
					configToMetadata(
						JSON.stringify({
							...root,
							text_config: {
								...textConfig,
								mtp_num_hidden_layers: count,
							},
						}),
					),
				),
			).toMatchObject({ code: 'FORMAT' })
			expect(
				captureError(() =>
					configToMetadata(
						JSON.stringify({
							...root,
							mtp_num_hidden_layers: count,
						}),
					),
				),
			).toMatchObject({ code: 'FORMAT' })
		}
	})

	it('resolves tensor formats and applies pointwise Qwen3.5 transforms directly', () => {
		expect(
			resolveBaseTensorFormat(
				TINY_HYBRID_ARCHITECTURE,
				'blk.0.ssm_conv1d.weight',
				[4, 128],
				'BF16',
			),
		).toBe('F32')
		expect(
			resolveBaseTensorFormat(TINY_HYBRID_ARCHITECTURE, 'blk.0.attn_qkv.weight', [32, 128], 'BF16'),
		).toBe('BF16')
		const one = Float32Array.of(0.25)
		const shiftedNorm = transformBaseTensor(
			new Uint8Array(one.buffer),
			'output_norm.weight',
			[1],
			'F32',
			TINY_HYBRID_ARCHITECTURE,
		)
		expect(new Float32Array(shiftedNorm.buffer)[0]).toBeCloseTo(1.25, 6)
		const equalDeltaArch = {
			...TINY_HYBRID_ARCHITECTURE,
			delta: { interval: 4, keys: 2, values: 2, head: 16, taps: 4 },
		}
		const aLog = Float32Array.of(0, Math.log(2))
		const transformedA = transformBaseTensor(
			new Uint8Array(aLog.buffer),
			'blk.0.ssm_a',
			[2],
			'F32',
			equalDeltaArch,
		)
		const aFloats = Array.from(new Float32Array(transformedA.buffer))
		expect(aFloats[0]).toBeCloseTo(-1, 6)
		expect(aFloats[1]).toBeCloseTo(-2, 6)
		const streamBad = streamBase({
			source: {
				layout: 'single',
				weights: new MemorySource(Uint8Array.of(1)),
			},
			tokenizer: '{}',
			config: '{}',
			chunk: 0,
		})
		return expect(Array.fromAsync(streamBad)).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('reorders delta value-head rows and columns between HF grouped and GGUF tiled order', () => {
		expect(Array.from(reorderDeltaValueRows(Uint8Array.of(0, 1, 2, 3), 2, 4, 1))).toStrictEqual([
			0, 2, 1, 3,
		])
		expect(
			Array.from(reorderDeltaValueColumns(Uint8Array.of(0, 1, 2, 3, 4, 5, 6, 7), 2, 4, 2, 1)),
		).toStrictEqual([0, 2, 1, 3, 4, 6, 5, 7])
		expect(Array.from(reorderDeltaValueRows(Uint8Array.of(9, 8), 2, 2, 1))).toStrictEqual([9, 8])
		expect(
			captureError(() => reorderDeltaValueRows(Uint8Array.of(0, 1, 2), 2, 3, 1)),
		).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('reads safetensors headers over ByteSourceInterface and honors abort', async () => {
		const bytes = buildFixtureSafetensors(buildFixtureEntries('BF16'))
		const [tensors, offset] = await readSafetensorsSource(new MemorySource(bytes))
		const [syncTensors, syncOffset] = readSafetensors(bytes)
		expect(offset).toBe(syncOffset)
		expect(tensors).toStrictEqual(syncTensors)
		const controller = new AbortController()
		controller.abort()
		await expect(
			readSafetensorsSource(new MemorySource(bytes), controller.signal),
		).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('streams Llama checkpoints byte-for-byte with importBase and importShards at small chunk sizes', async () => {
		const tokenizer = buildFixtureTokenizerJSON()
		for (const format of ['F32', 'F16', 'BF16'] as const) {
			for (const tied of [true, false]) {
				const config = buildConfigJSON({ tie_word_embeddings: tied })
				const weights = buildFixtureSafetensors([
					...buildFixtureEntries(format),
					...(tied ? [] : [buildFixtureOutput(format)]),
				])
				const expected = importBase(weights, tokenizer, config)
				const events: Array<readonly [number, number]> = []
				const single = joinBytes(
					await Array.fromAsync(
						streamBase({
							source: {
								layout: 'single',
								weights: new MemorySource(weights),
							},
							tokenizer,
							config,
							chunk: 64,
							progress: (bytes, size) => {
								events.push([bytes, size])
							},
						}),
					),
				)
				expect(single).toStrictEqual(expected)
				expect(events[0]?.[1]).toBe(expected.length)
				expect(events.at(-1)).toStrictEqual([expected.length, expected.length])
				for (let index = 1; index < events.length; index += 1) {
					expect(events[index]?.[0]).toBeGreaterThanOrEqual(events[index - 1]?.[0] ?? 0)
				}
				const { index: shardIndex, shards } = buildShards(weights, buildShardNames(2))
				const shardSources = new Map(
					Array.from(shards, ([name, data]) => [name, new MemorySource(data)] as const),
				)
				const sharded = joinBytes(
					await Array.fromAsync(
						streamBase({
							source: {
								layout: 'sharded',
								index: shardIndex,
								shards: shardSources,
							},
							tokenizer,
							config,
							chunk: 64,
						}),
					),
				)
				expect(sharded).toStrictEqual(expected)
			}
		}
		const controller = new AbortController()
		const stream = streamBase({
			source: {
				layout: 'single',
				weights: new MemorySource(buildFixtureSafetensors(buildFixtureEntries('F32'))),
			},
			tokenizer,
			config: buildConfigJSON(),
			chunk: 64,
			signal: controller.signal,
		})
		await expect(stream.next()).resolves.toMatchObject({ done: false })
		controller.abort()
		await expect(stream.next()).rejects.toMatchObject({ code: 'ABORT' })
	})

	it('imports synthetic Qwen3.5 checkpoints identically across importBase, importShards, and streamBase and matches tiny hybrid strict forward parity', async () => {
		const { referenceBytes, weights, tokenizer, config } = await buildTinyHybridSafetensors()
		const syncImported = importBase(weights, tokenizer, config)
		const streamedImported = joinBytes(
			await Array.fromAsync(
				streamBase({
					source: {
						layout: 'single',
						weights: new MemorySource(weights),
					},
					tokenizer,
					config,
					chunk: 256,
				}),
			),
		)
		const { index: qIndex, shards: qShards } = buildShards(weights, buildShardNames(2))
		const shardedImported = importShards(qIndex, qShards, tokenizer, config)
		expect(streamedImported).toStrictEqual(syncImported)
		expect(shardedImported).toStrictEqual(syncImported)
		const refBackbone = await createBackbone(new MemorySource(referenceBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const impBackbone = await createBackbone(new MemorySource(streamedImported), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const refLogits = await refBackbone.predict([1, 2, 3, 4])
		const impLogits = await impBackbone.predict([1, 2, 3, 4])
		await refBackbone.destroy()
		await impBackbone.destroy()
		expect(impLogits).toHaveLength(refLogits.length)
		const maxDiff = Math.max(
			...Array.from(refLogits, (value, index) => Math.abs(value - (impLogits[index] ?? 0))),
		)
		expect(maxDiff).toBeLessThan(1e-4)
		for (const mutant of [
			'missing-shift',
			'ssm-norm-shift',
			'no-v-reorder',
			'no-a-log-exp',
		] as const) {
			const {
				weights: mWeights,
				tokenizer: mTok,
				config: mCfg,
			} = await buildTinyHybridSafetensors(mutant)
			const mutantGGUF = importBase(mWeights, mTok, mCfg)
			const mutantBackbone = await createBackbone(new MemorySource(mutantGGUF), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const mutantLogits = await mutantBackbone.predict([1, 2, 3, 4])
			await mutantBackbone.destroy()
			const mutantDiff = Math.max(
				...Array.from(refLogits, (value, index) => Math.abs(value - (mutantLogits[index] ?? 0))),
			)
			expect(mutantDiff).toBeGreaterThan(1e-2)
		}
	})

	it('refuses short ByteSourceInterface reads in readSafetensorsSource and streamBase with FORMAT', async () => {
		const valid = buildFixtureSafetensors(buildFixtureEntries('F32'))
		const backing = new MemorySource(valid)
		const shortPrefix = wrapByteSource(backing.size, async (offset, length, signal) =>
			offset === 0 ? new Uint8Array(4) : backing.read(offset, length, signal),
		)
		await expect(readSafetensorsSource(shortPrefix)).rejects.toMatchObject({
			code: 'FORMAT',
		})
		const shortHeader = wrapByteSource(backing.size, async (offset, length, signal) =>
			offset === 8 ? new Uint8Array(Math.max(0, length - 2)) : backing.read(offset, length, signal),
		)
		await expect(readSafetensorsSource(shortHeader)).rejects.toMatchObject({
			code: 'FORMAT',
		})
		const [, dataOffset] = await readSafetensorsSource(backing)
		const shortTensor = wrapByteSource(backing.size, async (offset, length, signal) =>
			offset >= dataOffset ? new Uint8Array(0) : backing.read(offset, length, signal),
		)
		await expect(
			Array.fromAsync(
				streamBase({
					source: { layout: 'single', weights: shortTensor },
					tokenizer: buildFixtureTokenizerJSON(),
					config: buildConfigJSON(),
					chunk: 64,
				}),
			),
		).rejects.toMatchObject({ code: 'FORMAT' })
		const tiedSame = buildFixtureSafetensors([
			...buildFixtureEntries('F32'),
			buildFixtureOutput('F32'),
		])
		const tiedBacking = new MemorySource(tiedSame)
		const [tiedTensors, tiedDataOffset] = await readSafetensorsSource(tiedBacking)
		const tiedOut = tiedTensors.find((tensor) => tensor.name === 'lm_head.weight')
		const tiedEmb = tiedTensors.find((tensor) => tensor.name === 'model.embed_tokens.weight')
		if (tiedOut === undefined || tiedEmb === undefined) {
			throw new Error('Missing tied tensors')
		}
		const tiedSameShort = wrapByteSource(tiedBacking.size, async (offset, length, signal) => {
			if (
				offset === tiedDataOffset + tiedOut.offset ||
				offset === tiedDataOffset + tiedEmb.offset
			) {
				return new Uint8Array(0)
			}
			return tiedBacking.read(offset, length, signal)
		})
		await expect(
			Array.fromAsync(
				streamBase({
					source: { layout: 'single', weights: tiedSameShort },
					tokenizer: buildFixtureTokenizerJSON(),
					config: buildConfigJSON({ tie_word_embeddings: true }),
					chunk: 64,
				}),
			),
		).rejects.toMatchObject({
			code: 'FORMAT',
			context: { name: 'lm_head.weight', received: 0 },
		})
		const tiedMixed = buildFixtureSafetensors([
			...buildFixtureEntries('F32'),
			buildFixtureOutput('F16'),
		])
		const mixedBacking = new MemorySource(tiedMixed)
		const [mixedTensors, mixedDataOffset] = await readSafetensorsSource(mixedBacking)
		const mixedOut = mixedTensors.find((tensor) => tensor.name === 'lm_head.weight')
		if (mixedOut === undefined) throw new Error('Missing mixed output tensor')
		const tiedCrossShort = wrapByteSource(mixedBacking.size, async (offset, length, signal) =>
			offset === mixedDataOffset + mixedOut.offset
				? new Uint8Array(1)
				: mixedBacking.read(offset, length, signal),
		)
		await expect(
			Array.fromAsync(
				streamBase({
					source: { layout: 'single', weights: tiedCrossShort },
					tokenizer: buildFixtureTokenizerJSON(),
					config: buildConfigJSON({ tie_word_embeddings: true }),
					chunk: 64,
				}),
			),
		).rejects.toMatchObject({
			code: 'FORMAT',
			context: { name: 'lm_head.weight' },
		})
		const seenProgress: Array<readonly [number, number]> = []
		const firstGenerator = streamBase({
			source: { layout: 'single', weights: backing },
			tokenizer: buildFixtureTokenizerJSON(),
			config: buildConfigJSON(),
			chunk: 64,
			progress: (bytes, size) => seenProgress.push([bytes, size]),
		})
		const firstYield = await firstGenerator.next()
		expect(firstYield.done).toBe(false)
		expect(seenProgress[0]?.[0]).toBe(0)
		expect(seenProgress[0]?.[1]).toBeGreaterThan(0)
		expect(firstYield.value?.byteLength).toBeGreaterThan(0)
		expect(firstYield.value?.byteLength).toBeLessThanOrEqual(seenProgress[0]?.[1] ?? 0)
	})

	it('streams grouped delta value heads in chunk-sized reads matching importBase byte-for-byte', async () => {
		const { weights, tokenizer, config } = await buildTinyHybridSafetensors()
		const expected = importBase(weights, tokenizer, config)
		const backing = new MemorySource(weights)
		const [tensors, dataOffset] = await readSafetensorsSource(backing)
		const targetRanges = tensors
			.filter(
				(tensor) =>
					tensor.name.endsWith('.in_proj_qkv.weight') ||
					tensor.name.endsWith('.in_proj_z.weight') ||
					tensor.name.endsWith('.in_proj_b.weight') ||
					tensor.name.endsWith('.in_proj_a.weight'),
			)
			.map((tensor) => ({
				name: tensor.name,
				start: dataOffset + tensor.offset,
				end: dataOffset + tensor.offset + tensor.dimensions.reduce((a, b) => a * b, 1) * 4,
			}))
		const oversized: Array<{
			readonly name: string
			readonly length: number
		}> = []
		const spy = wrapByteSource(backing.size, async (offset, length, signal) => {
			for (const range of targetRanges) {
				if (offset >= range.start && offset < range.end && length > 31) {
					oversized.push({ name: range.name, length })
				}
			}
			return backing.read(offset, length, signal)
		})
		const streamed = joinBytes(
			await Array.fromAsync(
				streamBase({
					source: { layout: 'single', weights: spy },
					tokenizer,
					config,
					chunk: 31,
				}),
			),
		)
		expect(streamed).toStrictEqual(expected)
		expect(oversized).toStrictEqual([])
	})
})

describe('quantization encoders, quantizeBase, and streamQuantizedBase', () => {
	it('encodes Q8_0, Q5_0, Q4_K, and Q6_K superblocks with expected byte sizes and decode parity', () => {
		const values = Float32Array.from(
			{ length: 512 },
			(_, index) => Math.sin(index * 0.13) * (index < 256 ? 1.5 : 0.35),
		)
		const zero = new Float32Array(256)

		const q8 = encodeQ80(values)
		expect(q8.byteLength).toBe(16 * GGUF_BLOCKS.Q8_0.bytes)
		expect(quantizeTensor(values, 'Q8_0')).toStrictEqual(q8)
		expect(encodeQ80(zero)).toStrictEqual(new Uint8Array(8 * GGUF_BLOCKS.Q8_0.bytes))
		const q8Decoded = decodeQ80(q8)
		let q8ErrSq = 0
		let refSq = 0
		for (let index = 0; index < values.length; index += 1) {
			const diff = (q8Decoded[index] ?? 0) - (values[index] ?? 0)
			const base = values[index] ?? 0
			q8ErrSq += diff * diff
			refSq += base * base
		}
		expect(Math.sqrt(q8ErrSq / refSq)).toBeLessThan(0.0045)

		const q5 = encodeQ50(values)
		expect(q5.byteLength).toBe(16 * GGUF_BLOCKS.Q5_0.bytes)
		expect(decodeQ50(encodeQ50(zero))).toStrictEqual(zero)
		const q5Decoded = decodeQ50(q5)
		let q5ErrSq = 0
		for (let index = 0; index < values.length; index += 1) {
			const diff = (q5Decoded[index] ?? 0) - (values[index] ?? 0)
			q5ErrSq += diff * diff
		}
		expect(Math.sqrt(q5ErrSq / refSq)).toBeLessThan(0.05)

		const q4k = encodeQ4K(values)
		expect(q4k.byteLength).toBe(2 * GGUF_BLOCKS.Q4_K.bytes)
		expect(encodeQ4K(zero)).toStrictEqual(new Uint8Array(GGUF_BLOCKS.Q4_K.bytes))
		const q4kDecoded = decodeQ4K(q4k)
		let q4kErrSq = 0
		for (let index = 0; index < values.length; index += 1) {
			const diff = (q4kDecoded[index] ?? 0) - (values[index] ?? 0)
			q4kErrSq += diff * diff
		}
		expect(Math.sqrt(q4kErrSq / refSq)).toBeLessThan(0.07)

		const q6k = encodeQ6K(values)
		expect(q6k.byteLength).toBe(2 * GGUF_BLOCKS.Q6_K.bytes)
		expect(decodeQ6K(encodeQ6K(zero))).toStrictEqual(zero)
		const q6kDecoded = decodeQ6K(q6k)
		let q6kErrSq = 0
		for (let index = 0; index < values.length; index += 1) {
			const diff = (q6kDecoded[index] ?? 0) - (values[index] ?? 0)
			q6kErrSq += diff * diff
		}
		expect(Math.sqrt(q6kErrSq / refSq)).toBeLessThan(0.025)

		expect(() => quantizeTensor(new Float32Array(255), 'Q4_K')).toThrow(/multiple of 256/)
		expect(() => quantizeTensor(new Float32Array(30), 'Q8_0')).toThrow(/multiple of 32/)
		expect(() => Reflect.apply(quantizeTensor, undefined, [zero, 'F32'])).toThrow(
			/tensor quantizer accepts/,
		)
		for (const fn of [encodeQ80, encodeQ50, encodeQ4K, encodeQ6K] as const) {
			const badNaN = new Float32Array(256)
			badNaN[17] = Number.NaN
			expect(() => fn(badNaN)).toThrow(/must be finite/)
			const badInf = new Float32Array(256)
			badInf[31] = Number.POSITIVE_INFINITY
			expect(() => fn(badInf)).toThrow(/must be finite/)
		}
		const tinyPos5 = decodeQ50(encodeQ50(new Float32Array(32).fill(1e-7)))
		expect(Object.is(tinyPos5[0], 0)).toBe(true)
		const tinyNeg6 = decodeQ6K(encodeQ6K(new Float32Array(256).fill(-1e-7)))
		expect(Object.is(tinyNeg6[0], 0)).toBe(true)
	})

	it('resolves GGUF target tensor formats for Q8_0 and Q4_K_M across Llama, Qwen3.5, and small dimensions', () => {
		const llama30 = {
			...SMOLLM_ARCHITECTURE,
			family: 'llama' as const,
			layers: 30,
		}
		const qwenHybrid = { ...TINY_HYBRID_ARCHITECTURE, layers: 24 }
		expect([
			resolveQuantizedFormat(llama30, 'blk.0.attn_norm.weight', [576], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.0.ssm_conv1d.weight', [4, 576], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(
				qwenHybrid,
				'blk.0.ssm_conv1d.weight',
				[4, 256],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				qwenHybrid,
				'blk.0.ffn_gate_inp.weight',
				[256, 8],
				'BF16',
				false,
				'Q4_K_M',
			),
			resolveQuantizedFormat(llama30, 'blk.0.attn_q.weight', [576, 576], 'BF16', true, 'Q8_0'),
			resolveQuantizedFormat(llama30, 'blk.0.attn_q.weight', [16, 16], 'BF16', true, 'Q8_0'),
			resolveQuantizedFormat(llama30, 'token_embd.weight', [576, 49152], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'token_embd.weight', [576, 49152], 'BF16', false, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.0.attn_v.weight', [576, 192], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.3.ffn_down.weight', [800, 576], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.5.ffn_down.weight', [800, 576], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.0.attn_v.weight', [1024, 1024], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'blk.3.attn_v.weight', [1024, 1024], 'BF16', true, 'Q4_K_M'),
			resolveQuantizedFormat(llama30, 'output.weight', [1024, 32000], 'BF16', false, 'Q4_K_M'),
			resolveQuantizedFormat(
				qwenHybrid,
				'blk.3.attn_v.weight',
				[1024, 1024],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				qwenHybrid,
				'blk.3.ssm_alpha.weight',
				[1024, 32],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				qwenHybrid,
				'blk.3.ssm_beta.weight',
				[1024, 32],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				{ ...qwenHybrid, layers: 25 },
				'blk.21.ffn_down.weight',
				[1024, 1024],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				{ ...qwenHybrid, layers: 25 },
				'blk.20.ffn_down.weight',
				[1024, 1024],
				'BF16',
				true,
				'Q4_K_M',
			),
			resolveQuantizedFormat(
				{ ...qwenHybrid, layers: 25 },
				'blk.19.ffn_down.weight',
				[1024, 1024],
				'BF16',
				true,
				'Q4_K_M',
			),
		]).toStrictEqual([
			'F32',
			'BF16',
			'F32',
			'F32',
			'Q8_0',
			'BF16',
			'Q8_0',
			'Q5_0',
			'Q8_0',
			'Q5_0',
			'Q8_0',
			'Q6_K',
			'Q4_K',
			'Q6_K',
			'Q6_K',
			'Q8_0',
			'Q8_0',
			'Q6_K',
			'Q6_K',
			'Q4_K',
		])
	})

	it('quantizes Llama safetensors and GGUF identically across streamBase, quantizeBase, and streamQuantizedBase with forward parity', async () => {
		const config = buildConfigJSON({
			hidden_size: 256,
			intermediate_size: 256,
			num_hidden_layers: 3,
			num_attention_heads: 4,
			num_key_value_heads: 2,
			head_dim: 64,
		})
		const tokenizer = buildFixtureTokenizerJSON()
		const architecture = {
			...SMOLLM_ARCHITECTURE,
			family: 'llama' as const,
			vocabulary: 264,
			context: 64,
			layers: 3,
			dimension: 256,
			width: 256,
			queries: 4,
			groups: 2,
			head: 64,
			rotary: 64,
			theta: 10000,
			epsilon: 1e-5,
			tied: true,
		}
		const specs = listLlamaTensors(architecture, true)
		const entries = specs.map(([source, , dimensions], tensorIndex) => {
			const elements = computeElements(dimensions)
			const shape = [...dimensions].toReversed()
			const values = Array.from({ length: elements }, (_, elementIndex) =>
				dimensions.length === 1
					? 1 + (elementIndex % 7) * 0.01
					: ((((((tensorIndex + 1) * 2654435761) ^ ((elementIndex + 1) * 2246822519)) >>> 0) %
							2001) -
							1000) *
						0.00012,
			)
			return {
				name: source,
				dtype: 'BF16' as const,
				shape,
				bytes: encodeBF16(values),
			}
		})
		const weights = buildFixtureSafetensors(entries)
		const baseBytes = importBase(weights, tokenizer, config)
		const baseBackbone = await createBackbone(new MemorySource(baseBytes), {
			executor: createSerialExecutor(),
			strict: true,
		})
		const baseLogits = await baseBackbone.predict([1, 2, 3])
		await baseBackbone.destroy()

		for (const recipe of ['Q8_0', 'Q4_K_M'] as const) {
			const buffered = quantizeBase(baseBytes, recipe)
			const streamedGGUF = joinBytes(
				await Array.fromAsync(
					streamQuantizedBase({
						source: new MemorySource(baseBytes),
						recipe,
						chunk: 16384,
					}),
				),
			)
			const streamedSafetensors = joinBytes(
				await Array.fromAsync(
					streamBase({
						source: {
							layout: 'single',
							weights: new MemorySource(weights),
						},
						tokenizer,
						config,
						recipe,
						chunk: 16384,
					}),
				),
			)
			expect(streamedGGUF).toStrictEqual(buffered)
			expect(streamedSafetensors).toStrictEqual(buffered)
			const header = readGGUFHeader(buffered)
			expect(header.metadata.get(GGUF_KEYS.fileType)?.value).toBe(QUANTIZATION_RECIPES[recipe])
			expect(header.metadata.get(GGUF_KEYS.quantizationVersion)?.value).toBe(QUANTIZATION_VERSION)
			const byName = new Map(header.tensors.map((tensor) => [tensor.name, tensor.format]))
			expect([
				byName.get('token_embd.weight'),
				byName.get('blk.0.attn_v.weight'),
				byName.get('blk.0.ffn_down.weight'),
				byName.get('blk.2.attn_v.weight'),
				byName.get('blk.2.ffn_down.weight'),
				byName.get('blk.0.attn_q.weight'),
			]).toStrictEqual(
				recipe === 'Q4_K_M'
					? ['Q6_K', 'Q4_K', 'Q4_K', 'Q6_K', 'Q6_K', 'Q4_K']
					: ['Q8_0', 'Q8_0', 'Q8_0', 'Q8_0', 'Q8_0', 'Q8_0'],
			)
			const qBackbone = await createBackbone(new MemorySource(buffered), {
				executor: createSerialExecutor(),
				strict: true,
			})
			const qLogits = await qBackbone.predict([1, 2, 3])
			await qBackbone.destroy()
			let dot = 0
			let normA = 0
			let normB = 0
			for (let index = 0; index < baseLogits.length; index += 1) {
				const a = baseLogits[index] ?? 0
				const b = qLogits[index] ?? 0
				dot += a * b
				normA += a * a
				normB += b * b
			}
			const cosine = dot / Math.sqrt(normA * normB)
			expect(cosine).toBeGreaterThan(recipe === 'Q8_0' ? 0.995 : 0.975)
		}
	})

	it('quantizes synthetic Qwen3.5 checkpoints identically across streamBase, quantizeBase, and streamQuantizedBase', async () => {
		const { weights, tokenizer, config } = await buildTinyHybridSafetensors()
		const baseBytes = importBase(weights, tokenizer, config)
		for (const recipe of ['Q8_0', 'Q4_K_M'] as const) {
			const buffered = quantizeBase(baseBytes, recipe)
			const streamedGGUF = joinBytes(
				await Array.fromAsync(
					streamQuantizedBase({
						source: new MemorySource(baseBytes),
						recipe,
						chunk: 256,
					}),
				),
			)
			const streamedSafetensors = joinBytes(
				await Array.fromAsync(
					streamBase({
						source: {
							layout: 'single',
							weights: new MemorySource(weights),
						},
						tokenizer,
						config,
						recipe,
						chunk: 256,
					}),
				),
			)
			expect(streamedGGUF).toStrictEqual(buffered)
			expect(streamedSafetensors).toStrictEqual(buffered)
			const header = readGGUFHeader(buffered)
			const byName = new Map(header.tensors.map((tensor) => [tensor.name, tensor.format]))
			expect(byName.get('blk.0.ssm_conv1d.weight')).toBe('F32')
			expect(byName.get('blk.0.ssm_a')).toBe('F32')
		}
	})

	it('refuses already-quantized GGUF, short reads, and aborts in streamQuantizedBase', async () => {
		const { weights, tokenizer, config } = await buildTinyHybridSafetensors()
		const baseBytes = importBase(weights, tokenizer, config)
		const backing = new MemorySource(baseBytes)
		const quantized = quantizeBase(baseBytes, 'Q8_0')
		expect(() => quantizeBase(quantized, 'Q4_K_M')).toThrow(/unquantized tensors/)
		expect(() => quantizeBase(quantized, 'Q4_K_M')).toThrow(
			expect.objectContaining({ code: 'FORMAT' }),
		)
		await expect(
			Array.fromAsync(
				streamQuantizedBase({
					source: new MemorySource(quantized),
					recipe: 'Q4_K_M',
				}),
			),
		).rejects.toMatchObject({ code: 'FORMAT' })

		const header = readGGUFHeader(baseBytes)
		const firstTensor = header.tensors[0]
		const shortSource = wrapByteSource(backing.size, async (offset, length, signal) => {
			const data = await backing.read(offset, length, signal)
			if (firstTensor !== undefined && offset >= header.offset + firstTensor.offset) {
				return data.subarray(0, Math.max(0, data.byteLength - 1))
			}
			return data
		})
		await expect(
			Array.fromAsync(streamQuantizedBase({ source: shortSource, recipe: 'Q8_0' })),
		).rejects.toMatchObject({ code: 'FORMAT' })

		const progressCalls: Array<readonly [number, number]> = []
		const output = joinBytes(
			await Array.fromAsync(
				streamQuantizedBase({
					source: backing,
					recipe: 'Q8_0',
					progress: (done, total) => {
						progressCalls.push([done, total])
					},
				}),
			),
		)
		expect(progressCalls[0]?.[0]).toBe(0)
		expect(progressCalls[0]?.[1]).toBe(output.byteLength)
		expect(progressCalls.at(-1)).toStrictEqual([output.byteLength, output.byteLength])

		const controller = new AbortController()
		controller.abort()
		await expect(
			Array.fromAsync(
				streamQuantizedBase({
					source: backing,
					recipe: 'Q8_0',
					signal: controller.signal,
				}),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('byte-level BPE helpers', () => {
	it('builds the GPT-2 byte alphabet', () => {
		const table = buildByteTable()
		expect(table).toHaveLength(256)
		expect(new Set(table).size).toBe(256)
		expect(table[33]).toBe('!')
		expect(table[32]).toBe('Ġ')
		expect(table[0]).toBe('Ā')
		expect(table[10]).toBe('Ċ')
		expect(table[173]).toBe('Ń')
		expect(matchesPrintable(65)).toBe(true)
		expect(matchesPrintable(173)).toBe(false)
	})

	it('splits text into matches and gaps', () => {
		expect(splitPieces('ab12c', /\p{N}/gu)).toStrictEqual(['ab', '1', '2', 'c'])
		expect(splitPieces('', /\p{N}/gu)).toStrictEqual([])
		expect(splitPieces('abc', /\p{N}/gu)).toStrictEqual(['abc'])
	})

	it('splits text at an empty match and keeps no empty piece', () => {
		expect(splitPieces('abab', /(?=b)/gu)).toStrictEqual(['a', 'ba', 'b'])
		expect(splitPieces('ab', /x*/gu)).toStrictEqual(['a', 'b'])
		expect(splitPieces('a1', /(?<=a)1|\s*/gu)).toStrictEqual(['a', '1'])
	})

	it.for([
		{ label: 'the digit pattern', pattern: DIGIT_PATTERN },
		{ label: 'the byte-level pattern', pattern: BYTE_LEVEL_PATTERN },
		{ label: 'the Qwen3.5 pattern', pattern: QWEN35_PATTERN },
		{ label: 'the CLIP pattern', pattern: CLIP_PATTERN },
		{ label: 'a pattern of empty matches', pattern: /(?=b)|(?<=\s)/gu },
		{ label: 'a pattern mixing empty and lookbehind matches', pattern: /(?<=a)b|\s*|'s/gu },
	])('splits seeded texts by $label into the pieces its cut list gives', ({ pattern }) => {
		const alphabet = [
			'a',
			'b',
			'Z',
			'\u{e9}',
			'x\u{301}',
			'1',
			'7',
			'\u{663}',
			' ',
			'  ',
			'\n',
			'\r\n',
			'\t',
			"'s",
			"'LL",
			'!',
			'.',
			'-',
			'<|endoftext|>',
			'\u{4e2d}',
			'\u{1f600}',
		]
		const texts = buildSeededWords(20_261_222, alphabet, 400, 64).map((word) => word.join(''))
		for (const text of texts) {
			const bounds = Array.from(text.matchAll(pattern), (match) => [
				match.index,
				match.index + match[0].length,
			]).flat()
			const cuts = [0, ...bounds, text.length]
			const expected = cuts
				.slice(1)
				.map((end, index) => text.slice(cuts[index] ?? 0, end))
				.filter((piece) => piece.length > 0)
			const pieces = splitPieces(text, pattern)
			expect(pieces).toStrictEqual(expected)
			expect(pieces.join('')).toBe(text)
		}
		expect(pattern.lastIndex).toBe(0)
	})

	it('finds the pair ranked first, leftmost on a tie', () => {
		const ranks = new Map(FIXTURE_MERGES.map((merge, rank) => [merge, rank]))
		expect(findMergePair(['h', 'e', 'l', 'l'], ranks)).toBe(0)
		expect(findMergePair(['l', 'l', 'l', 'l'], ranks)).toBe(0)
		expect(findMergePair(['x', 'h', 'e'], ranks)).toBe(1)
		expect(findMergePair(['x', 'y'], ranks)).toBeUndefined()
		expect(findMergePair([], ranks)).toBeUndefined()
	})

	it('bounds a text by the bytes a token limit can cover, before encoding it', () => {
		const tokenizer = createTokenizer(buildTokenizerMetadata())
		expect(tokenizer.span).toBe(new TextEncoder().encode(FIXTURE_SPECIAL).length)
		const bound = 12 * tokenizer.span
		expect(matchesTokenBound(tokenizer, 'a'.repeat(bound), 12)).toBe(true)
		expect(matchesTokenBound(tokenizer, 'a'.repeat(bound + 1), 12)).toBe(false)
		expect(matchesTokenBound(tokenizer, '', 12)).toBe(true)
		const wide = 'é'.repeat(bound / 2)
		expect(new TextEncoder().encode(wide).length).toBe(bound)
		expect(matchesTokenBound(tokenizer, wide, 12)).toBe(true)
		expect(matchesTokenBound(tokenizer, `${wide}a`, 12)).toBe(false)
		expect(matchesTokenBound(tokenizer, '\ud800'.repeat(bound / 3 + 1), 12)).toBe(false)
		// The bound holds whatever the text: no text past it encodes within the limit.
		for (const text of ['a'.repeat(bound + 1), `${wide}a`, FIXTURE_SPECIAL.repeat(13)]) {
			expect(tokenizer.encode(text).length).toBeGreaterThan(12)
		}
		expect(tokenizer.encode(FIXTURE_SPECIAL.repeat(12))).toHaveLength(12)
		expect(matchesTokenBound(tokenizer, FIXTURE_SPECIAL.repeat(12), 12)).toBe(true)
	})

	it('escapes text for a literal pattern', () => {
		expect(new RegExp(escapePattern('<|a.b*|>')).test('x<|a.b*|>y')).toBe(true)
		expect(new RegExp(escapePattern('<|a.b*|>')).test('<|aXbb|>')).toBe(false)
		expect(new RegExp(escapePattern('<|a-b[c]{2}|>'), 'u').test('<|a-b[c]{2}|>')).toBe(true)
	})

	it('refuses a vocabulary encoding and decoding cannot rely on with FORMAT', () => {
		const tokens = buildFixtureTokens()
		const types = buildFixtureTypes()
		expect(() => checkVocabulary(tokens, types, FIXTURE_MERGES, 0, true, [263])).not.toThrow()
		expect(() => checkVocabulary(tokens, types, FIXTURE_MERGES, 0, false, [])).not.toThrow()
		expect(() =>
			checkVocabulary(tokens.slice(0, 100), types.slice(0, 100), [], undefined, false, []),
		).not.toThrow()
		for (const [list, kinds, merges, begin, prepend, ends, fault] of [
			[tokens, types.slice(1), FIXTURE_MERGES, undefined, false, [], '263 token types'],
			[[...tokens, 'he'], [...types, 1], FIXTURE_MERGES, undefined, false, [], 'repeats'],
			[
				tokens.filter((token) => token !== 'h'),
				types.slice(1),
				FIXTURE_MERGES,
				undefined,
				false,
				[],
				'the merge "h e"',
			],
			[tokens, types, ['x y'], undefined, false, [], 'the merge "x y"'],
			[tokens, types, ['h e l'], undefined, false, [], 'the merge "h e l"'],
			[tokens, types, FIXTURE_MERGES, 264, false, [], 'beginning-of-sequence id 264'],
			[tokens, types, FIXTURE_MERGES, 0.5, true, [], 'beginning-of-sequence id 0.5'],
			[tokens, types, FIXTURE_MERGES, undefined, true, [], 'with no id'],
			[tokens, types, FIXTURE_MERGES, undefined, false, [0, 264], 'end-of-generation id 264'],
			[tokens, types, FIXTURE_MERGES, undefined, false, [-1], 'end-of-generation id -1'],
		] as const) {
			expect(
				captureError(() => checkVocabulary(list, kinds, merges, begin, prepend, ends)),
			).toMatchObject({
				code: 'FORMAT',
				message: expect.stringContaining(fault),
			})
		}
	})
})

describe('collectEndTokens', () => {
	it('collects the declared ids and every token whose text llama.cpp names, ascending, each once', () => {
		expect(collectEndTokens(['<|endoftext|>', 'a', '<|im_end|>'], [1])).toStrictEqual([0, 1, 2])
		expect(collectEndTokens(['a', 'b'], [1, 0, 1])).toStrictEqual([0, 1])
		expect(collectEndTokens(['a', '<|eom_id|>'], [1])).toStrictEqual([1])
		expect(collectEndTokens([], [])).toStrictEqual([])
	})

	it('matches each name it lists, and no near miss', () => {
		expect(collectEndTokens(END_TOKEN_NAMES, [])).toStrictEqual(END_TOKEN_NAMES.map((_, id) => id))
		expect(END_TOKEN_NAMES).toContain('<｜end▁of▁sentence｜>')
		expect(END_TOKEN_NAMES).not.toContain('<|user|>')
		expect(
			collectEndTokens(
				['<|IM_END|>', ' <|im_end|>', '<|im_end|> ', 'im_end', '<|end_of_turn|>', '<|user|>', 's'],
				[],
			),
		).toStrictEqual([])
	})
})

describe('helpers LEB128 and float encoders', () => {
	it('encodes unsigned integers low group first', () => {
		expect(encodeUnsigned(0)).toStrictEqual([0])
		expect(encodeUnsigned(127)).toStrictEqual([127])
		expect(encodeUnsigned(128)).toStrictEqual([0x80, 1])
		expect(encodeUnsigned(624485)).toStrictEqual([0xe5, 0x8e, 0x26])
		expect(encodeUnsigned(65536)).toStrictEqual([0x80, 0x80, 0x04])
		expect(encodeUnsigned(2 ** 32)).toStrictEqual([0x80, 0x80, 0x80, 0x80, 0x10])
	})

	it('encodes signed integers with the sign in the last group', () => {
		expect(encodeSigned(0)).toStrictEqual([0])
		expect(encodeSigned(63)).toStrictEqual([63])
		expect(encodeSigned(64)).toStrictEqual([0xc0, 0])
		expect(encodeSigned(-1)).toStrictEqual([0x7f])
		expect(encodeSigned(-64)).toStrictEqual([0x40])
		expect(encodeSigned(-65)).toStrictEqual([0xbf, 0x7f])
		expect(encodeSigned(-123456)).toStrictEqual([0xc0, 0xbb, 0x78])
	})

	it('encodes names, vectors, and sections with their lengths', () => {
		expect(encodeName('env')).toStrictEqual([3, 0x65, 0x6e, 0x76])
		expect(encodeName('')).toStrictEqual([0])
		expect(encodeVector([[1, 2], [3]])).toStrictEqual([2, 1, 2, 3])
		expect(encodeVector([])).toStrictEqual([0])
		expect(encodeSection(3, [1, 0])).toStrictEqual([3, 2, 1, 0])
	})

	it('encodes floats little-endian', () => {
		expect(encodeFloat32(1)).toStrictEqual([0, 0, 0x80, 0x3f])
		expect(encodeFloat32(Number.NEGATIVE_INFINITY)).toStrictEqual([0, 0, 0x80, 0xff])
		expect(encodeFloat64(1)).toStrictEqual([0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
		expect(encodeFloat64(-0)).toStrictEqual([0, 0, 0, 0, 0, 0, 0, 0x80])
	})
})

describe('helpers instruction emitters', () => {
	it('emits locals, constants, offsets, and floats', () => {
		expect(emitGet(3)).toStrictEqual([0x20, 3])
		expect(emitSet(3)).toStrictEqual([0x21, 3])
		expect(emitConstant(-1)).toStrictEqual([0x41, 0x7f])
		expect(emitOffset(3, 0)).toStrictEqual([0x20, 3])
		expect(emitOffset(3, 16)).toStrictEqual([0x20, 3, 0x41, 16, 0x6a])
		expect(emitIncrement(3, 16)).toStrictEqual([0x20, 3, 0x41, 16, 0x6a, 0x21, 3])
		expect(emitAddress(1, 2)).toStrictEqual([0x20, 1, 0x20, 2, 0x6a])
		expect(emitFloat64(1)).toStrictEqual([0x44, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
	})

	it('emits SIMD instructions behind their prefix', () => {
		expect(emitSimd(0x105)).toStrictEqual([0xfd, 0x85, 0x02])
		expect(emitLoad()).toStrictEqual([0xfd, 0, 2, 0])
		expect(emitStore()).toStrictEqual([0xfd, 0x0b, 2, 0])
		expect(emitZero()).toStrictEqual([0xfd, 0x0c, ...Array.from({ length: 16 }, () => 0)])
		expect(emitLane(23, 2)).toStrictEqual([0x20, 23, 0xfd, 0x1f, 2])
	})

	it('emits a loop that exits once its condition holds', () => {
		expect(emitLoop([0x20, 0], [0x01])).toStrictEqual([
			0x02, 0x40, 0x03, 0x40, 0x20, 0, 0x0d, 1, 0x01, 0x0c, 0, 0x0b, 0x0b,
		])
	})

	it('emits the strict multiply-add as two roundings and the fast one as one relaxed instruction', () => {
		expect(emitMultiplyAdd(true, [1], [2], [3])).toStrictEqual([
			3, 1, 2, 0xfd, 0xe6, 0x01, 0xfd, 0xe4, 0x01,
		])
		expect(emitMultiplyAdd(false, [1], [2], [3])).toStrictEqual([1, 2, 3, 0xfd, 0x85, 0x02])
	})

	it('emits the power of two as an exponent shifted into the double bits', () => {
		expect(emitPower([0x41, 0])).toStrictEqual([
			0x41, 0, 0x41, 0xff, 0x07, 0x6a, 0xac, 0x42, 52, 0x86, 0xbf,
		])
	})
})

describe('exponentiate', () => {
	const grid = Array.from({ length: 4001 }, (_, index) => -740 + (index * 1445) / 4000)

	it('sits within 1e-15 relative error of Math.exp across the finite range', () => {
		const worst = grid.reduce(
			(most, value) =>
				Math.max(most, Math.abs(exponentiate(value) - Math.exp(value)) / Math.exp(value)),
			0,
		)
		expect(worst).toBeLessThan(1e-15)
	})

	it('fails the same bound when the exponential is rounded to single precision', () => {
		const worst = grid.reduce(
			(most, value) =>
				Math.max(most, Math.abs(Math.fround(Math.exp(value)) - Math.exp(value)) / Math.exp(value)),
			0,
		)
		expect(worst).toBeGreaterThan(1e-15)
	})

	it('answers the special and boundary arguments', () => {
		expect(exponentiate(Number.NaN)).toBeNaN()
		expect(exponentiate(0)).toBe(1)
		expect(exponentiate(-0)).toBe(1)
		expect(exponentiate(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)
		expect(exponentiate(Number.NEGATIVE_INFINITY)).toBe(0)
		expect(exponentiate(EXPONENTIAL_OVERFLOW + 1)).toBe(Number.POSITIVE_INFINITY)
		expect(exponentiate(EXPONENTIAL_UNDERFLOW - 1)).toBe(0)
		expect(Number.isFinite(exponentiate(EXPONENTIAL_OVERFLOW))).toBe(true)
		expect(exponentiate(-745)).toBeGreaterThan(0)
		expect(exponentiate(-745)).toBeLessThan(1e-323)
		expect(Math.abs(exponentiate(1) - Math.E)).toBeLessThan(1e-15)
	})

	it('reads exact powers of two from its table', () => {
		expect(computePower(0)).toBe(1)
		expect(computePower(-1)).toBe(0.5)
		expect(computePower(10)).toBe(1024)
		expect(computePower(1023)).toBe(Number.MAX_VALUE / (2 - 2 ** -52))
		expect(computePower(-1074)).toBe(Number.MIN_VALUE)
		expect(computePower(1024)).toBeNaN()
	})
})

describe('computeTopK', () => {
	it('orders by logit, highest first, and by id, lowest first, among equal logits', () => {
		const logits = Float32Array.from([2, 1, 2, 3])
		expect(Array.from(computeTopK(logits, 3))).toStrictEqual([3, 0, 2])
		expect(Array.from(computeTopK(logits, 4))).toStrictEqual([3, 0, 2, 1])
		expect(Array.from(computeTopK(logits, 9))).toStrictEqual([3, 0, 2, 1])
		expect(Array.from(computeTopK(logits, 1))).toStrictEqual([3])
		expect(Array.from(computeTopK(new Float32Array(0), 1))).toStrictEqual([])
		expect(Array.from(computeTopK(Float32Array.from([2, 2, 1]), 1))).toStrictEqual([0])
		expect(Array.from(computeTopK(Float32Array.from([Number.NaN, 1]), 1))).toStrictEqual([0])
		expect(Array.from(computeTopK(Float32Array.from([1, Number.NaN]), 1))).toStrictEqual([0])
		expect(
			Array.from(
				computeTopK(Float32Array.from([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY]), 1),
			),
		).toStrictEqual([0])
	})

	it('reads -0 as 0 and puts Infinity first and -Infinity last', () => {
		const logits = Float32Array.from([0, Number.NEGATIVE_INFINITY, -0, Number.POSITIVE_INFINITY, 1])
		expect(Array.from(computeTopK(logits, 5))).toStrictEqual([3, 4, 0, 2, 1])
		expect(Array.from(computeTopK(logits, 4))).toStrictEqual([3, 4, 0, 2])
		expect(Array.from(computeTopK(Float32Array.from([-0, 0, -0]), 2))).toStrictEqual([0, 1])
	})

	it('selects in one pass the ids the full sort orders, at every count to the limit and past it', () => {
		const random = seededRandom(5)
		const tied = Float32Array.from({ length: 300 }, () => Math.floor(random() * 6) - 3)
		const ascending = Float32Array.from({ length: 300 }, (_, index) => index / 8)
		for (const logits of [tied, ascending]) {
			const full = Array.from(computeTopK(logits, logits.length))
			const reference = Array.from(logits.keys()).toSorted(
				(left, right) => (logits[right] ?? 0) - (logits[left] ?? 0) || left - right,
			)
			expect(full).toStrictEqual(reference)
			for (const count of [1, 2, 7, SAMPLER_SELECTION_LIMIT, SAMPLER_SELECTION_LIMIT + 1, 299]) {
				expect(Array.from(computeTopK(logits, count))).toStrictEqual(full.slice(0, count))
			}
		}
	})

	it('refuses a count that is not a positive integer with ARGUMENT', () => {
		for (const count of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			const refusal = captureError(() => computeTopK(Float32Array.from([1, 2]), count))
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		}
	})
})

describe('computeSoftmax', () => {
	it('weighs equal logits equally, and only the listed ids', () => {
		const logits = Float32Array.from([0, 0, 5])
		expect(Array.from(computeSoftmax(logits, Uint32Array.from([0, 1]), 1))).toStrictEqual([
			0.5, 0.5,
		])
		expect(Array.from(computeSoftmax(logits, new Uint32Array(0), 1))).toStrictEqual([])
	})

	it('agrees with a Math.exp softmax within 1e-15 relative error, in the listed order', () => {
		const random = seededRandom(3)
		const logits = Float32Array.from({ length: 64 }, () => random() * 40 - 20)
		const order = Uint32Array.from({ length: 64 }, (_, index) => 63 - index)
		for (const temperature of [0.3, 1, 2.5]) {
			const peak = Math.max(...logits)
			const masses = Array.from(order, (id) => Math.exp(((logits[id] ?? 0) - peak) / temperature))
			const total = masses.reduce((sum, mass) => sum + mass, 0)
			const probabilities = computeSoftmax(logits, order, temperature)
			const worst = masses.reduce(
				(most, mass, place) =>
					Math.max(most, Math.abs((probabilities[place] ?? 0) - mass / total) / (mass / total)),
				0,
			)
			expect(worst).toBeLessThan(1e-15)
		}
	})

	it('reads an infinite logit as its limit', () => {
		const order = Uint32Array.from([0, 2, 1])
		expect(
			Array.from(
				computeSoftmax(
					Float32Array.from([Number.POSITIVE_INFINITY, 0, Number.POSITIVE_INFINITY]),
					order,
					1,
				),
			),
		).toStrictEqual([0.5, 0.5, 0])
		expect(
			Array.from(
				computeSoftmax(
					Float32Array.from([Number.NEGATIVE_INFINITY, 4, Number.NEGATIVE_INFINITY]),
					Uint32Array.from([1, 0, 2]),
					1,
				),
			),
		).toStrictEqual([1, 0, 0])
		expect(
			Array.from(
				computeSoftmax(
					Float32Array.from([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY]),
					Uint32Array.from([0, 1]),
					1,
				),
			),
		).toStrictEqual([0.5, 0.5])
	})
})

describe('computeMasses', () => {
	it('weighs the highest score by exactly 1, wherever it sits, and each other by e to its distance below it', () => {
		for (const strict of [true, false]) {
			const masses = computeMasses(Float64Array.of(-1, 3, 3, 0.5), strict)
			expect([masses[1], masses[2]]).toStrictEqual([1, 1])
			for (const [index, distance] of [
				[0, 4],
				[3, 2.5],
			] as const) {
				const expected = Math.E ** -distance
				expect(Math.abs((masses[index] ?? 0) - expected) / expected).toBeLessThan(1e-14)
			}
			expect(computeMasses(Float64Array.of(-0, 0), strict)).toStrictEqual(Float64Array.of(1, 1))
		}
	})

	it('writes the bits of the spread-peak arithmetic it replaced in Head and attendRows, in both modes', () => {
		const random = seededRandom(11)
		for (const length of [1, 2, 7, 64, 513]) {
			const scores = Float64Array.from({ length }, () => random() * 60 - 30)
			for (const strict of [true, false]) {
				const peak = Math.max(...scores)
				const reference = Array.from(scores, (score) =>
					strict ? exponentiate(score - peak) : Math.exp(score - peak),
				)
				expect(Array.from(computeMasses(scores, strict))).toStrictEqual(reference)
			}
		}
	})

	it('agrees with Math.exp within 1e-15 relative error in the strict mode', () => {
		const random = seededRandom(12)
		const scores = Float64Array.from({ length: 256 }, () => random() * 80 - 40)
		const strict = computeMasses(scores, true)
		const fast = computeMasses(scores, false)
		const worst = Array.from(fast).reduce(
			(most, mass, index) =>
				mass === 0 ? most : Math.max(most, Math.abs((strict[index] ?? 0) - mass) / mass),
			0,
		)
		expect(worst).toBeLessThan(1e-15)
	})

	it('reads no infinite score as its limit, returns nothing for no scores, and leaves its input', () => {
		for (const strict of [true, false]) {
			expect(
				Array.from(computeMasses(Float64Array.of(Number.POSITIVE_INFINITY, 0, -4), strict)),
			).toStrictEqual([Number.NaN, 0, 0])
			expect(
				Array.from(computeMasses(Float64Array.of(Number.NEGATIVE_INFINITY, 1), strict)),
			).toStrictEqual([0, 1])
			expect(
				Array.from(
					computeMasses(
						Float64Array.of(Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY),
						strict,
					),
				),
			).toStrictEqual([Number.NaN, Number.NaN])
			expect(computeMasses(new Float64Array(0), strict)).toStrictEqual(new Float64Array(0))
		}
		const scores = Float64Array.of(3, 1, 2)
		computeMasses(scores, true)
		expect(scores).toStrictEqual(Float64Array.of(3, 1, 2))
	})

	it('weighs more scores than one spread call takes as arguments', () => {
		const masses = computeMasses(new Float64Array(600_000), false)
		expect(masses).toHaveLength(600_000)
		expect(masses.every((mass) => mass === 1)).toBe(true)
	})
})

describe('computeTopP', () => {
	it('keeps the token whose probability reaches the threshold, and never fewer than one', () => {
		const logits = new Float32Array(4)
		const order = Uint32Array.from([0, 1, 2, 3])
		expect(
			[0.25, 0.5, 0.75, 0.7500001, 1e-9].map((threshold) => computeTopP(logits, order, threshold)),
		).toStrictEqual([1, 2, 3, 4, 1])
	})

	it('keeps every token at a threshold of 1, and when rounding leaves the sum short', () => {
		const order = Uint32Array.from({ length: 7 }, (_, index) => index)
		expect(computeTopP(Float32Array.from([1, 0, 0, 0]), Uint32Array.from([0, 1, 2, 3]), 1)).toBe(4)
		expect(computeTopP(new Float32Array(7), order, 1 - 2 ** -53)).toBe(7)
	})

	it('weighs only the listed run', () => {
		const logits = Float32Array.from([3, 2, 1, 1])
		expect(computeTopP(logits, Uint32Array.from([0, 1]), 0.7)).toBe(1)
		expect(computeTopP(logits, Uint32Array.from([0, 1, 2, 3]), 0.7)).toBe(2)
	})
})

describe('computeDraw', () => {
	it('lands on the first position whose running sum passes the value', () => {
		const probabilities = Float64Array.from([0.5, 0.25, 0.25])
		expect(
			[0, 0.25, 0.5, 0.6, 0.75, 0.9999].map((value) => computeDraw(probabilities, value)),
		).toStrictEqual([0, 0, 1, 1, 2, 2])
		expect(computeDraw(Float64Array.from([2, 1, 1]), 0.6)).toBe(1)
	})

	it('never lands on a probability of 0, even at the largest draw seededRandom returns', () => {
		const largest = 1 - 2 ** -32
		expect(computeDraw(Float64Array.from([0.5, 0, 0.5]), 0.5)).toBe(2)
		expect(computeDraw(Float64Array.from([1, 0]), largest)).toBe(0)
		expect(computeDraw(new Float64Array(10).fill(0.1), largest)).toBe(9)
		expect(computeDraw(Float64Array.from([0.3, 0.7, 0, 0]), largest)).toBe(1)
	})

	it('returns -1 when no position is reached', () => {
		expect(computeDraw(new Float64Array(0), 0.5)).toBe(-1)
		expect(computeDraw(new Float64Array(2), 0.5)).toBe(-1)
		expect(computeDraw(Float64Array.from([1]), 1)).toBe(-1)
		expect(computeDraw(Float64Array.from([1]), Number.NaN)).toBe(-1)
	})
})

describe('renderNumber', () => {
	it('writes a number as String writes it and names the type of any other value', () => {
		expect(
			[0, -0, 1.5, Number.NaN, Number.NEGATIVE_INFINITY, 2 ** 53].map((value) =>
				renderNumber(value),
			),
		).toStrictEqual(['0', '0', '1.5', 'NaN', '-Infinity', '9007199254740992'])
		expect(
			['7', undefined, null, 7n, true, {}, [], Symbol('seed')].map((value) => renderNumber(value)),
		).toStrictEqual([
			'of type string',
			'of type undefined',
			'of type object',
			'of type bigint',
			'of type boolean',
			'of type object',
			'of type object',
			'of type symbol',
		])
	})
})

describe('checkFaults', () => {
	it('returns for a table whose rows all pass, building no message', () => {
		const renders = createRecorder<readonly [named: string]>()
		expect(
			checkFaults([[{ limit: 8 }, true, 'its limit is 8']], (named) => {
				renders.handler(named)
				return named
			}),
		).toBeUndefined()
		expect(
			checkFaults([], (named) => {
				renders.handler(named)
				return named
			}),
		).toBeUndefined()
		expect(renders.count).toBe(0)
	})

	it('names every failing row in table order, joined by semicolons, with each detail in the context', () => {
		const renders = createRecorder<readonly [named: string]>()
		const refusal = captureError(() =>
			checkFaults(
				[
					[{ tokens: 0 }, false, 'its prompt holds 0 tokens'],
					[{ index: -1 }, true, 'every token is an id'],
					[{ bytes: 4, needed: 8 }, false, 'the memory is short'],
				],
				(named) => {
					renders.handler(named)
					return `A run refuses its input: ${named}.`
				},
			),
		)
		expect(renders.calls).toStrictEqual([['its prompt holds 0 tokens; the memory is short']])
		expect(isInferError(refusal)).toBe(true)
		expect(refusal).toMatchObject({
			code: 'ARGUMENT',
			message: 'A run refuses its input: its prompt holds 0 tokens; the memory is short.',
		})
		const context = isInferError(refusal) ? refusal.context : undefined
		expect(context).toStrictEqual({ tokens: 0, bytes: 4, needed: 8 })
		expect(Object.keys(context ?? {})).toStrictEqual(['tokens', 'bytes', 'needed'])
	})
})

describe('buildLimitFault', () => {
	it('passes an absent or positive integer cap and names any other', () => {
		expect(buildLimitFault(undefined)).toStrictEqual([
			{ limit: undefined },
			true,
			'its limit is of type undefined, not a positive integer',
		])
		expect(buildLimitFault(64)).toStrictEqual([
			{ limit: 64 },
			true,
			'its limit is 64, not a positive integer',
		])
		expect(buildLimitFault(0)).toStrictEqual([
			{ limit: 0 },
			false,
			'its limit is 0, not a positive integer',
		])
		expect(buildLimitFault('8')).toStrictEqual([
			{ limit: '8' },
			false,
			'its limit is of type string, not a positive integer',
		])
		expect(buildLimitFault(1.5)[1]).toBe(false)
		expect(buildLimitFault(Number.NaN)[2]).toBe('its limit is NaN, not a positive integer')
	})

	it('words the limit refusal of a generation and of an infer provider alike', () => {
		expect(
			captureError(() => checkGeneration([1], { limit: 0 }, TINY_ARCHITECTURE, 128)),
		).toMatchObject({
			code: 'ARGUMENT',
			message: 'A generation refuses its input: its limit is 0, not a positive integer.',
			context: { limit: 0 },
		})
		expect(captureError(() => checkProviderOptions({ limit: 0 }))).toMatchObject({
			code: 'ARGUMENT',
			message: 'An infer provider refuses its options: its limit is 0, not a positive integer.',
			context: { limit: 0 },
		})
	})
})

describe('checkSamplerOptions', () => {
	it('admits options at the edges of their ranges, and absent options', () => {
		for (const options of SAMPLER_BOUNDARIES)
			expect(() => checkSamplerOptions(options)).not.toThrow()
	})

	it.each(SAMPLER_REFUSALS)(
		'refuses %s with ARGUMENT, holding every faulty option in its context',
		(_name, options, keys) => {
			const refusal = captureError(() => invokeUnchecked(undefined, checkSamplerOptions, [options]))
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
			expect(isInferError(refusal) && refusal.context).toStrictEqual(
				Object.fromEntries(keys.map((key) => [key, options[key]])),
			)
		},
	)

	it('names each value, or its type when it is not a number', () => {
		const refusal = captureError(() =>
			invokeUnchecked(undefined, checkSamplerOptions, [
				{ temperature: '0.8', topK: 0, seed: 2 ** 32 },
			]),
		)
		expect(isInferError(refusal) && refusal.message).toBe(
			'A sampler refuses its options: temperature is of type string, not a finite number of at least 0; topK is 0, not a positive integer; seed is 4294967296, not an integer from 0 to 4294967295.',
		)
	})
})

describe('helpers memory layout', () => {
	it('lays out SmolLM2-135M at its known parameter count', () => {
		expect(computeProjection(SMOLLM_ARCHITECTURE)).toBe(960)
		expect(computeProjectedWidth(SMOLLM_ARCHITECTURE)).toBe(960)
		expect(computeWeightLength(SMOLLM_ARCHITECTURE)).toBe(134515008)
		expect(computeCacheOffset(SMOLLM_ARCHITECTURE)).toBe(0)
		expect(computeBlockOffset(SMOLLM_ARCHITECTURE, 128, 1)).toBe(49152)
		expect(computeActivationOffset(SMOLLM_ARCHITECTURE, 128)).toBe(1474560)
	})

	it('sizes the rows of Qwen3.5-0.8B: its channels, and the fused rows of each mixer', () => {
		const delta = requireValue(QWEN35_ARCHITECTURE.delta)
		expect(computeChannels(delta)).toBe(6144)
		expect(computeDeltaProjection(delta)).toBe(8224)
		expect(computeProjection(QWEN35_ARCHITECTURE)).toBe(5120)
		expect(computeProjectedWidth(QWEN35_ARCHITECTURE)).toBe(8224)
		// Where the attention rows are the wider ones, they set the row.
		const narrow = {
			...QWEN35_ARCHITECTURE,
			delta: { ...delta, keys: 1, values: 1 },
		}
		expect(computeProjectedWidth(narrow)).toBe(5120)
	})

	it('opens the memory with the cache and aligns the activations to 16 elements', () => {
		const odd = {
			...TEST_ARCHITECTURE,
			dimension: 20,
			layers: 1,
			groups: 1,
			head: 5,
			rotary: 5,
			width: 1,
			vocabulary: 1,
		}
		expect(computeWeightLength(odd)).toBe(1140)
		expect(computeCacheOffset(odd)).toBe(0)
		expect(computeActivationOffset(odd, 3)).toBe(32)
	})
})

describe('computeShare', () => {
	it('splits rows into whole two-row bands', () => {
		expect([0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 2))).toStrictEqual([
			0, 2, 4, 6, 10,
		])
		expect([0, 1, 2, 3].map((index) => computeShare(7, index, 3, 2))).toStrictEqual([0, 2, 4, 7])
	})

	it('splits items one at a time', () => {
		expect([0, 1, 2, 3, 4].map((index) => computeShare(10, index, 4, 1))).toStrictEqual([
			0, 2, 5, 7, 10,
		])
	})

	it('leaves shares empty when the range holds fewer units than threads', () => {
		expect([0, 1, 2, 3, 4, 5].map((index) => computeShare(3, index, 5, 1))).toStrictEqual([
			0, 0, 1, 1, 2, 3,
		])
		expect([0, 1, 2, 3].map((index) => computeShare(1, index, 3, 2))).toStrictEqual([0, 0, 0, 1])
	})
})

describe('matchesCount', () => {
	it('admits safe integers at or above the floor', () => {
		expect(matchesCount(1, 1)).toBe(true)
		expect(matchesCount(0, 0)).toBe(true)
		expect(matchesCount(0, 1)).toBe(false)
		expect(matchesCount(1.5, 1)).toBe(false)
		expect(matchesCount(Number.NaN, 0)).toBe(false)
		expect(matchesCount(2 ** 53, 0)).toBe(false)
	})
})

describe('checkCount', () => {
	it('passes a positive integer and refuses any other count with ARGUMENT, naming its entity and name', () => {
		expect(checkCount(1, 'A backbone', 'limit')).toBeUndefined()
		expect(checkCount(Number.MAX_SAFE_INTEGER, 'A thread host', 'size')).toBeUndefined()
		for (const value of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53]) {
			expect(captureError(() => checkCount(value, 'A backbone', 'limit'))).toMatchObject({
				code: 'ARGUMENT',
				context: { limit: value },
				message: `A backbone needs a positive integer limit; ${value} is not one.`,
			})
		}
		const refusal = captureError(() => checkCount(0, 'A thread host', 'size'))
		expect(isInferError(refusal) && [refusal.message, refusal.context]).toStrictEqual([
			'A thread host needs a positive integer size; 0 is not one.',
			{ size: 0 },
		])
	})
})

describe('computeDot', () => {
	it('sums the products of two runs from 0 in index order, in double precision', () => {
		expect(computeDot(Float32Array.of(1, 2, 3, 4), 0, 2, 2)).toBe(11)
		expect(computeDot(Float32Array.of(2 ** 53, 1, -(2 ** 53), 1, 1, 1), 0, 3, 3)).toBe(0)
		expect(computeDot(Float32Array.of(-(2 ** 53), 1, 2 ** 53, 1, 1, 1), 0, 3, 3)).toBe(1)
		expect(computeDot(Float32Array.of(1, 2 ** -30, 1, 1), 0, 2, 2)).toBe(1 + 2 ** -30)
	})

	it('reads an index past the view as 0, starts from positive 0, and sums no elements to 0', () => {
		expect(computeDot(Float32Array.of(1, 2), 0, 1, 3)).toBe(2)
		expect(Object.is(computeDot(Float32Array.of(-0, 1), 0, 1, 1), 0)).toBe(true)
		expect(computeDot(Float32Array.of(1, 2), 0, 1, 0)).toBe(0)
		expect(computeDot(Float32Array.of(Number.NaN, 1), 0, 1, 1)).toBeNaN()
	})

	it('orders the row sums multiplyRows writes', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 1, 1], 100)
		view.set([2 ** 53, 1, -(2 ** 53)], 0)
		multiplyRows(memory, 0, 400, 800, 1, 3, 1, 3, 0, 1)
		expect(readRegion(memory, 200, 1)).toStrictEqual(Float32Array.of(0))
		view.set([-(2 ** 53), 1, 2 ** 53], 0)
		multiplyRows(memory, 0, 400, 800, 1, 3, 1, 3, 0, 1)
		expect(readRegion(memory, 200, 1)).toStrictEqual(Float32Array.of(1))
	})
})

describe('multiplyRows', () => {
	it('multiplies a share of rows into the memory and leaves the rest', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 2, 3, 4, 5, 6], 0)
		view.set([1, 0, -1, 2, 1, 0], 100)
		view.set([99, 99, 99, 99], 200)
		multiplyRows(memory, 0, 400, 800, 2, 3, 2, 2, 1, 2)
		expect(readRegion(memory, 200, 4)).toStrictEqual(new Float32Array([99, -2, 99, 13]))
		multiplyRows(memory, 0, 400, 800, 2, 3, 2, 2, 0, 1)
		expect(readRegion(memory, 200, 4)).toStrictEqual(new Float32Array([-2, -2, 4, 13]))
	})

	it('writes each token row a stride apart, leaving the elements between untouched', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 2, 3, 4, 5, 6], 0)
		view.set([1, 0, -1, 2, 1, 0], 100)
		view.fill(99, 200, 210)
		multiplyRows(memory, 0, 400, 800, 2, 3, 2, 5, 0, 2)
		expect(readRegion(memory, 200, 7)).toStrictEqual(new Float32Array([-2, -2, 99, 99, 99, 4, 13]))
	})
})

describe('multiplyBF16Rows', () => {
	it('multiplies a share of BF16 rows from any column count into the memory and leaves the rest', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		new Uint8Array(memory.buffer).set(encodeBF16([1, 2, 3, 4, 5, 6]), 0)
		view.set([1, 0, -1, 2, 1, 0], 100)
		view.fill(99, 200, 210)
		multiplyBF16Rows(memory, 0, 400, 800, 2, 3, 2, 5, 1, 2)
		expect(readRegion(memory, 200, 7)).toStrictEqual(new Float32Array([99, -2, 99, 99, 99, 99, 13]))
		multiplyBF16Rows(memory, 0, 400, 800, 2, 3, 2, 5, 0, 1)
		expect(readRegion(memory, 200, 7)).toStrictEqual(new Float32Array([-2, -2, 99, 99, 99, 4, 13]))
	})
})

describe('helpers block kernel emission', () => {
	it('emits constants, vectors, and memory accesses with their immediates', () => {
		expect(emitFloat(1)).toStrictEqual([0x43, 0, 0, 0x80, 0x3f])
		expect(emitWords(0x0f0f0f0f).slice(-2)).toStrictEqual([0xfd, 0x11])
		expect(emitWords(0x80000000).slice(0, 2)).toStrictEqual([0x41, 0x80])
		expect(emitBytes(Array.from({ length: 16 }, () => 0))).toStrictEqual(emitZero())
		expect(emitAccess([0x28], 2, 4)).toStrictEqual([0x28, 2, 4])
		expect(emitAccess([0x28], 0, 208)).toStrictEqual([0x28, 0, 0xd0, 0x01])
		expect(emitVector([0x20, 15], 2)).toStrictEqual([0x20, 15, 0xfd, 0, 0, 2])
	})

	it('emits the half-precision widening, the rounding, and the block steps', () => {
		expect(emitWiden(19).at(-1)).toBe(0xbe)
		expect(emitHalf(15, 208, 19).slice(0, 5)).toStrictEqual([0x20, 15, 0x2f, 1, 0xd0])
		expect(emitRoundHalf(21, 12, 13, 20, 14).at(-1)).toBe(0x1b)
		expect(emitBlockDots(0, 16, 2, 3).at(-1)).toBe(38)
		expect(emitBlockScale(1).at(-1)).toBe(35)
		expect(emitBlockStep(34, 32)).toHaveLength(28)
		expect(emitBlockClear(1).at(-1)).toBe(38)
		expect(emitBlockWiden(1).at(-1)).toBe(45)
		expect(emitBlockGroup(1, emitQ8_0Block).at(-1)).toBe(10)
		expect(emitNarrow(16).slice(-3)).toStrictEqual([0x0b, 0, 16])
		expect(emitRoundAway(26).at(-1)).toBe(26)
	})

	it('emits block and quantizer bodies that differ by format', () => {
		const bodies = [
			emitQ8_0Block(4),
			emitQ5_0Block(4),
			emitQ4_KBlock(4),
			emitQ6_KBlock(4),
			emitQ8_0Quantize(),
			emitQ8_KQuantize(),
		]
		expect(new Set(bodies.map((body) => body.join(','))).size).toBe(bodies.length)
		expect(emitBlockMultiply(GGUF_BLOCKS.Q8_0, 36, emitQ8_0Block).length).toBeGreaterThan(0)
		expect(emitQuantize(32, 36, emitQ8_0Quantize()).length).toBeGreaterThan(0)
	})
})

describe('helpers block kernel references', () => {
	it('counts the bytes of an activation row for each weight format', () => {
		expect(computeActivationBytes('F32', 8)).toBe(32)
		expect(computeActivationBytes('BF16', 8)).toBe(32)
		expect(computeActivationBytes('Q8_0', 32)).toBe(36)
		expect(computeActivationBytes('Q5_0', 64)).toBe(72)
		expect(computeActivationBytes('Q4_K', 256)).toBe(276)
		expect(computeActivationBytes('Q6_K', 512)).toBe(552)
	})

	it('rounds to half precision ties to even, through the subnormals, and to infinity past the largest', () => {
		expect(roundHalf(1 + 2 ** -11)).toBe(1)
		expect(roundHalf(1 + 3 * 2 ** -11)).toBe(1 + 2 ** -9)
		expect(roundHalf(-(1 + 2 ** -10))).toBe(-(1 + 2 ** -10))
		expect(roundHalf(2 ** -25)).toBe(0)
		expect(roundHalf(3 * 2 ** -25)).toBe(2 ** -23)
		expect(roundHalf(65_519)).toBe(65_504)
		expect(roundHalf(65_520)).toBe(Number.POSITIVE_INFINITY)
		expect(roundHalf(-0)).toBe(-0)
		expect(roundHalf(Number.NaN)).toBeNaN()
	})

	it('rounds half away from zero and half to even', () => {
		expect(
			[2.5, -2.5, 0.5, Math.fround(0.49999997)].map((value) => roundAway(value)),
		).toStrictEqual([3, -3, 1, 0])
		expect([2.5, 3.5, -2.5, 0.5].map((value) => roundEven(value))).toStrictEqual([2, 4, -2, 0])
	})

	it('quantizes a Q8_0 row and a Q8_K row, a near-zero Q8_K block to zero', () => {
		const ones = quantizeQ8_0Row(new Float32Array(32).fill(1), 0, 32)
		expect(ones).toHaveLength(36)
		expect(ones[0]).toBe(127)
		expect(new Float32Array(ones.buffer, 32, 1)[0]).toBe(roundHalf(Math.fround(1 / 127)))
		const keyed = quantizeQ8_KRow(new Float32Array(256).fill(1), 0, 256)
		expect(keyed).toHaveLength(276)
		expect(keyed[0]).toBe(129)
		expect(new Int16Array(keyed.buffer, 260, 8)[0]).toBe(-127 * 32)
		const tiny = quantizeQ8_KRow(new Float32Array(256).fill(1e-31), 0, 256)
		expect(tiny.every((byte) => byte === 0)).toBe(true)
	})

	it('narrows a Q8_0 quant whose reciprocal step overflows to the ends of the signed byte, and writes a Q8_K scale as 1 / iscale', () => {
		// Below about 3.7e-37 the step is subnormal and `1 / step` overflows to infinity, which llama.cpp's
		// cast leaves undefined; the compiled kernel's saturating narrow gives +127 and -128.
		const tiny = Float32Array.from({ length: 32 }, (_, index) => (index % 2 === 0 ? 1e-37 : -1e-37))
		expect([...new Int8Array(quantizeQ8_0Row(tiny, 0, 32).buffer, 0, 4)]).toStrictEqual([
			127, -128, 127, -128,
		])
		const infinite = new Float32Array(256)
		infinite[0] = Number.POSITIVE_INFINITY
		expect(new Float32Array(quantizeQ8_KRow(infinite, 0, 256).buffer, 256, 1)[0]).toBe(
			Number.NEGATIVE_INFINITY,
		)
	})

	it('quantizes a Q8_0 block whose scale overflows half precision to the infinity of its sign, as the reference does', () => {
		const { context, command } = createBlockContext('Q8_0', 1)
		const values = new Float32Array(context.memory.buffer)
		writeActivationRows(
			32,
			values,
			computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT).activations,
			command.columns,
			1,
			1,
			[8.32e6, 8.33e6, 1e7, 1e30],
		)
		new Kernel(context).quantize(command)
		const [input, output, columns] = buildQuantizeArguments(context, command)
		const span = computeActivationBytes('Q8_0', columns)
		const written = new Uint8Array(context.memory.buffer, output, span)
		expect([...written]).toStrictEqual([...quantizeQ8_0Row(values, input / 4, columns)])
		const scales = new Float32Array(written.buffer, output + columns, columns / 32)
		expect([3, 4, 5, 6].map((block) => scales[block])).toStrictEqual([
			65_504,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
		])
	})

	it('sums a block into the dot lanes and the lanes in the kernel order', () => {
		expect(computeLaneSum(8, 1, (index) => index)).toBe(5)
		expect(computeLaneSum(16, 3, (index) => index)).toBe(6 + 7 + 14 + 15)
		expect(computeBlockSum(2, (_, lane) => lane)).toBe(12)
		expect(computeBlockSum(1, () => 2 ** 24)).toBe(2 ** 26)
	})

	it('computes each format dot from hand-built blocks', () => {
		// One block at byte 0 and its activation row at byte 1024, each weight scale 1, so each output
		// is an integer sum read off the block layout.
		const small = new Uint8Array(2048)
		const smallView = new DataView(small.buffer)
		smallView.setUint16(0, 0x3c00, true)
		small.fill(1, 2, 34)
		small.fill(2, 1024, 1056)
		smallView.setFloat32(1056, 0.5, true)
		expect(computeQ8_0Dot(smallView, 0, 1024, 32)).toBe(32)
		small.fill(0xff, 2, 6)
		small.fill(0x11, 6, 22)
		expect(computeQ5_0Dot(smallView, 0, 1024, 32)).toBe(32)
		const large = new Uint8Array(2048)
		const largeView = new DataView(large.buffer)
		large.fill(1, 1024, 1280)
		largeView.setFloat32(1280, 1, true)
		Array.from({ length: 8 }, (_, run) => largeView.setInt16(1284 + 2 * run, 32, true))
		largeView.setUint16(0, 0x3c00, true)
		largeView.setUint16(2, 0x3c00, true)
		large.fill(1, 4, 8)
		large.fill(2, 8, 12)
		large.fill(0x21, 12, 16)
		large.fill(0x11, 16, 144)
		expect(computeQ4_KDot(largeView, 0, 1024, 256)).toBe(256 - 2 * 32 * 8)
		large.fill(0, 0, 192)
		large.fill(1, 192, 208)
		largeView.setUint16(208, 0x3c00, true)
		expect(computeQ6_KDot(largeView, 0, 1024, 256)).toBe(-32 * 256)
	})
})

describe('attendRows', () => {
	it('returns the only value a first token attends, and a softmax mix for the second', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([1, 0, 0, 0, 0, 1, 0, 0], 0)
		view.set([1, 0, 0, 0, 0, 2, 0, 0], 100)
		view.set([10, 20, 30, 40, 50, 60, 70, 80], 200)
		attendRows(memory, true, 0, 400, 800, 1200, 0, 1, 1, 4, 4, 4, 4, readFloatBits(0.5), 0, 2)
		expect(readRegion(memory, 300, 4)).toStrictEqual(new Float32Array([10, 20, 30, 40]))
		const first = Math.exp(0 / 2)
		const second = Math.exp(2 / 2)
		const later = [50, 60, 70, 80]
		const mixed = [10, 20, 30, 40].map(
			(value, lane) => (first * value + second * (later[lane] ?? 0)) / (first + second),
		)
		const actual = readRegion(memory, 304, 4)
		for (const [lane, value] of mixed.entries()) expect(actual[lane]).toBeCloseTo(value, 4)
	})

	it('matches compiled fast attend within 1e-5 of strict reference across past=0 and multi-key runs', () => {
		const fastCtx = createContext({
			compiled: true,
			strict: false,
			limit: 16,
		})
		const strictCtx = createContext({
			compiled: false,
			strict: true,
			limit: 16,
		})
		const fastModule = new WebAssembly.Instance(
			fastCtx.module ?? new WebAssembly.Module(buildKernel(false, false)),
			{
				env: { memory: fastCtx.memory, exp: Math.exp },
			},
		)
		const view = new Float32Array(fastCtx.memory.buffer)
		const strictView = new Float32Array(strictCtx.memory.buffer)
		view.set([1, 0, 0, 0, 0, 1, 0, 0], 0)
		view.set(
			[
				0.3, -0.7, 0.2, 0.5, 1, 0, 0, 0, 0, 2, 0, 0, -0.4, 0.8, 0.1, -0.2, 0.5, -0.5, 0.5, 0.5, 0.1,
				0.2, 0.3, 0.4,
			],
			100,
		)
		view.set(
			[10, 20, 30, 40, 50, 60, 70, 80, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
			200,
		)
		strictView.set(view)
		const fastAttend = fastModule.exports['attend']
		if (typeof fastAttend !== 'function') throw new Error('attend export missing')
		// past = 0 -> exact copy of value[0]
		Reflect.apply(fastAttend, undefined, [
			0,
			400,
			800,
			1200,
			0,
			1,
			1,
			4,
			4,
			4,
			4,
			readFloatBits(0.5),
			0,
			1,
		])
		expect(readRegion(fastCtx.memory, 300, 4)).toStrictEqual(
			new Float32Array([0.3, -0.7, 0.2, 0.5].map((_, i) => [10, 20, 30, 40][i] ?? 0)),
		)
		// 6 keys (4-key vector loop + 2 scalar tail keys)
		Reflect.apply(fastAttend, undefined, [
			0,
			400,
			800,
			1600,
			5,
			1,
			1,
			4,
			4,
			4,
			4,
			readFloatBits(0.5),
			0,
			1,
		])
		attendRows(
			strictCtx.memory,
			true,
			0,
			400,
			800,
			1600,
			5,
			1,
			1,
			4,
			4,
			4,
			4,
			readFloatBits(0.5),
			0,
			1,
		)
		expect(
			computeRelativeError(
				readRegion(strictCtx.memory, 400, 4),
				readRegion(fastCtx.memory, 400, 4),
			),
		).toBeLessThan(1e-5)
		expect(emitFastAttend().length).toBeGreaterThan(0)
	})
})

describe('gateRows', () => {
	it('gates each row of a share by its own gate and up values, and leaves the rest', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const view = new Float32Array(memory.buffer)
		view.set([0, 1, 4, 3, -2, 0.5, 2, -1], 100)
		view.set([99, 99, 99, 99], 200)
		gateRows(memory, true, 400, 800, 2, 1, 3)
		const share = readRegion(memory, 200, 4)
		expect(share[0]).toBe(99)
		expect(share[1]).toBeCloseTo((3 * Math.E) / (1 + Math.E), 6)
		expect(share[2]).toBeCloseTo((-4 * Math.exp(-2)) / (1 + Math.exp(-2)), 6)
		expect(share[3]).toBe(99)
		gateRows(memory, false, 400, 800, 2, 0, 1)
		expect(readRegion(memory, 200, 1)).toStrictEqual(new Float32Array([0]))
	})

	it('writes the bits of the inline loop it replaced in the backbone, in both modes', () => {
		for (const strict of [true, false]) {
			const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
			const view = new Float32Array(memory.buffer)
			const rows = Float32Array.from({ length: 60 }, (_, index) => Math.sin(index * 0.7) * 6)
			view.set(rows, 100)
			gateRows(memory, strict, 400, 1600, 10, 0, 30)
			const products = Float32Array.from({ length: 30 }, (_, index) => {
				const token = Math.floor(index / 10)
				const row = 100 + token * 2 * 10 + index - token * 10
				const gate = view[row] ?? 0
				const up = view[row + 10] ?? 0
				if (strict) return (gate / (1 + exponentiate(-gate))) * up
				return Math.fround(
					Math.fround(gate / Math.fround(1 + computeFastExponential(Math.fround(-gate)))) * up,
				)
			})
			expect(readRegion(memory, 400, 30)).toStrictEqual(products)
		}
	})

	it('matches compiled fast gate and fast exponential bit for bit with computeFastExponential', () => {
		const context = createContext({
			compiled: true,
			strict: false,
			limit: 16,
		})
		const { activations } = computeMemoryLayout(context.architecture, context.limit)
		const view = new Float32Array(context.memory.buffer)
		const samples = Float32Array.from({ length: 74 }, (_, index) => (index - 37) * 0.6)
		view.set(samples, activations + 200)
		const kernel = new Kernel(context)
		const twin = createContext({
			compiled: false,
			strict: false,
			limit: 16,
		})
		new Float32Array(twin.memory.buffer).set(view)
		const command = { input: 200, output: 1000, width: 37, count: 1 }
		kernel.gate(command, 0, 37)
		gateRows(twin.memory, false, 4 * (activations + 200), 4 * (activations + 1000), 37, 0, 37)
		expect(
			matchesBits(
				readRegion(context.memory, activations + 1000, 37),
				readRegion(twin.memory, activations + 1000, 37),
			),
		).toBe(true)
		expect(emitFastGate().length).toBeGreaterThan(0)
		expect(emitFastConvolve().length).toBeGreaterThan(0)
		expect(emitFastExponential(0, 1, 2, 3, 4).length).toBeGreaterThan(0)
		expect(Number.isNaN(computeFastExponential(Number.NaN))).toBe(true)
		for (const sample of [-87, -2.5, -0.5, -0, 0, 0.5, 1, 10, 88.376, 95]) {
			const expected = Math.exp(
				Math.max(EXPONENTIAL_FAST.min, Math.min(EXPONENTIAL_FAST.max, sample)),
			)
			const actual = computeFastExponential(sample)
			expect(Math.abs(actual - expected) / Math.max(1e-30, expected)).toBeLessThan(1e-5)
		}
		for (const sample of [-95, -87.3365]) {
			const expected = Math.exp(Math.max(EXPONENTIAL_FAST.min, sample))
			const actual = computeFastExponential(sample)
			expect(Math.abs(actual - expected) / Math.max(1e-45, expected)).toBeLessThan(1e-3)
		}
	})
})

describe('checkContext', () => {
	const context: ExecutorContext = createContext({
		compiled: false,
		limit: 8,
	})

	it('admits a context whose memory holds the layout', () => {
		expect(() => checkContext(context)).not.toThrow()
	})

	it('refuses counts that are not positive integers, naming each', () => {
		const error = captureError(() => checkContext({ ...context, limit: 0 }))
		expect(error).toBeInstanceOf(InferError)
		expect(error).toMatchObject({
			code: 'ARGUMENT',
			message: expect.stringContaining('limit'),
		})
		expect(captureError(() => checkContext({ ...context, limit: 1.5 }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses a llama shape whose heads do not span the dimension, rotate whole, or divide each other, or that has delta blocks', () => {
		const faults: ReadonlyArray<Partial<Architecture>> = [
			{ queries: 5 },
			{ groups: 3 },
			{ head: 8, rotary: 8 },
			{ rotary: 8 },
			{ delta: { interval: 4, keys: 2, values: 2, head: 8, taps: 4 } },
		]
		for (const fault of faults) {
			const architecture = { ...TEST_ARCHITECTURE, ...fault }
			expect(captureError(() => checkContext({ ...context, architecture }))).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining('architecture needs'),
			})
		}
	})

	it('admits a hybrid shape, and refuses its delta blocks, rotary width, or heads outside their bounds, each fault alone', () => {
		const pages = Math.ceil(computeMemoryLayout(HYBRID_ARCHITECTURE, 8).weights / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		const hybrid = {
			...context,
			memory,
			architecture: HYBRID_ARCHITECTURE,
		}
		const delta = requireValue(HYBRID_ARCHITECTURE.delta)
		expect(() => checkContext(hybrid)).not.toThrow()
		const faults: ReadonlyArray<readonly [fault: Partial<Architecture>, message: string]> = [
			// 4 value heads of 8 pass a width of 31, and 3 key heads do not divide 4 value heads.
			[{ width: 31 }, 'fit the feed-forward width of 31'],
			[{ delta: { ...delta, keys: 3 } }, 'divide their 4 value heads'],
			[{ delta: { ...delta, values: 16 } }, 'fit the feed-forward width of 64'],
			[{ rotary: 7 }, 'even rotary width'],
			[{ rotary: 34 }, 'even rotary width'],
			[{ groups: 3 }, 'divide its 2 query heads'],
			[{ head: 0 }, 'head is not one'],
			[{ delta: { ...delta, interval: 0 } }, 'delta.interval is not one'],
			[{ delta: { ...delta, keys: 1.5 } }, 'delta.keys is not one'],
			[{ delta: { ...delta, values: -1 } }, 'delta.values is not one'],
			[{ delta: { ...delta, head: Number.NaN } }, 'delta.head is not one'],
			[{ delta: { ...delta, taps: 0 } }, 'delta.taps is not one'],
		]
		for (const [fault, message] of faults) {
			const architecture = { ...HYBRID_ARCHITECTURE, ...fault }
			expect(captureError(() => checkContext({ ...hybrid, architecture }))).toMatchObject({
				code: 'ARGUMENT',
				message: expect.stringContaining(message),
			})
		}
		const edge = { ...HYBRID_ARCHITECTURE, width: 32 }
		expect(() => checkContext({ ...hybrid, architecture: edge })).not.toThrow()
	})

	it("counts a hybrid shape's caches, its widest fused rows, and its attention rows as the least memory", () => {
		// 3 delta blocks of 192 + 256 elements at any limit, an attention block's key and value rows of 32,
		// and fused rows of 192 and attention rows of 64: one page holds 8 of each row and not 64.
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const hybrid = {
			...context,
			memory,
			architecture: HYBRID_ARCHITECTURE,
		}
		expect(() => checkContext({ ...hybrid, limit: 8 })).not.toThrow()
		expect(captureError(() => checkContext({ ...hybrid, limit: 64 }))).toMatchObject({
			code: 'ARGUMENT',
			context: {
				bytes: MEMORY_PAGE,
				needed: 4 * (3 * 448 + 64 * (2 * 32 + 192 + 64)),
			},
		})
	})

	it('refuses a SIMD head width that is not a multiple of 4', () => {
		const architecture = {
			...TEST_ARCHITECTURE,
			queries: 32,
			groups: 16,
			head: 2,
			rotary: 2,
		}
		const module = requireValue(createContext({ limit: 8 }).module)
		expect(captureError(() => checkContext({ ...context, architecture, module }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(() => checkContext({ ...context, architecture })).not.toThrow()
	})

	it('refuses a memory too small for the layout', () => {
		// One page holds the cache and the attention rows at a limit of 48, and not at 96.
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		expect(captureError(() => checkContext({ ...context, memory, limit: 96 }))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('caps checkContext activation scratch requirement at FORWARD_CHUNK when limit is larger', () => {
		const largeLimit = 2048
		const pages = Math.ceil((4 * computeMemoryLength(TEST_ARCHITECTURE, largeLimit)) / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		expect(() => checkContext({ ...context, memory, limit: largeLimit })).not.toThrow()
		const minimumBytes =
			(computeActivationOffset(TEST_ARCHITECTURE, largeLimit) +
				FORWARD_CHUNK *
					(computeProjectedWidth(TEST_ARCHITECTURE) +
						TEST_ARCHITECTURE.queries * TEST_ARCHITECTURE.head)) *
			4
		const shortPages = Math.floor((minimumBytes - 4) / MEMORY_PAGE)
		const shortMemory = new WebAssembly.Memory({
			initial: shortPages,
			maximum: shortPages,
		})
		expect(
			captureError(() =>
				checkContext({
					...context,
					memory: shortMemory,
					limit: largeLimit,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes: shortPages * MEMORY_PAGE, needed: minimumBytes },
		})
	})
})

describe('checkBackboneOptions', () => {
	const held: { options?: BackboneOptions; short?: ExecutorContext } = {}
	const threaded = createThreadExecutor(createInertHost(2).host)
	const needed = 4 * computeMemoryLength(TINY_ARCHITECTURE, 128)

	beforeAll(async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		held.options = options
		// One page holds what the kernels read at a limit of 128 and not the backbone's whole layout.
		held.short = {
			...options.context,
			memory: new WebAssembly.Memory({ initial: 1 }),
			limit: 128,
		}
	})

	it('admits the options a started executor holds, and a serial executor over a shared memory', () => {
		const options = requireValue(held.options, 'the backbone options')
		const pages = options.context.memory.buffer.byteLength / MEMORY_PAGE
		const shared = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
			shared: true,
		})
		expect(() => checkBackboneOptions(options)).not.toThrow()
		const context = { ...options.context, memory: shared }
		expect(() => checkBackboneOptions({ ...options, context })).not.toThrow()
		expect(() => checkBackboneOptions({ ...options, context, executor: threaded })).not.toThrow()
	})

	it('refuses a digest that is no SHA-256, naming it', () => {
		const options = requireValue(held.options, 'the backbone options')
		for (const digest of ['abc', options.digest.toUpperCase(), `${options.digest}0`]) {
			expect(captureError(() => checkBackboneOptions({ ...options, digest }))).toMatchObject({
				code: 'ARGUMENT',
				context: { digest },
				message: `A backbone refuses its options: digest is ${quoteFaultText(digest)}, not 64 lowercase hexadecimal characters.`,
			})
		}
		expect(
			captureError(() =>
				invokeUnchecked(undefined, checkBackboneOptions, [{ ...options, digest: 7 }]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { digest: 7 },
			message:
				'A backbone refuses its options: digest is of type number, not 64 lowercase hexadecimal characters.',
		})
	})

	it('admits a qwen35 architecture whose memory holds its layout, and refuses one whose memory does not', () => {
		const options = requireValue(held.options, 'the backbone options')
		const architecture = HYBRID_ARCHITECTURE
		const bytes = 4 * computeMemoryLength(architecture, 8)
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(bytes / MEMORY_PAGE),
		})
		const context = { memory, strict: true, architecture, limit: 8 }
		expect(() => checkContext(context)).not.toThrow()
		expect(() => checkBackboneOptions({ ...options, context })).not.toThrow()
		const longer = { ...context, limit: 4096 }
		expect(captureError(() => checkBackboneOptions({ ...options, context: longer }))).toMatchObject(
			{
				code: 'ARGUMENT',
			},
		)
	})

	it('refuses a tied that is no boolean', () => {
		const options = requireValue(held.options, 'the backbone options')
		expect(
			captureError(() =>
				invokeUnchecked(undefined, checkBackboneOptions, [{ ...options, tied: 'yes' }]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { tied: 'yes' },
			message: 'A backbone refuses its options: tied is of type string, not a boolean.',
		})
	})

	it('refuses a memory the kernels can run over but the backbone layout passes', () => {
		const options = requireValue(held.options, 'the backbone options')
		const short = requireValue(held.short, 'the short context')
		expect(() => checkContext(short)).not.toThrow()
		expect(needed).toBeGreaterThan(MEMORY_PAGE)
		expect(captureError(() => checkBackboneOptions({ ...options, context: short }))).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes: MEMORY_PAGE, needed },
			message: `A backbone refuses its options: the memory holds ${MEMORY_PAGE} bytes, fewer than the ${needed} its architecture lays out at a limit of 128.`,
		})
		const exact = new WebAssembly.Memory({
			initial: Math.ceil(needed / MEMORY_PAGE),
		})
		const fits = { ...short, memory: exact }
		expect(() => checkBackboneOptions({ ...options, context: fits })).not.toThrow()
	})

	it('refuses an executor that needs a shared memory over one that is not shared', () => {
		const options = requireValue(held.options, 'the backbone options')
		expect(
			captureError(() => checkBackboneOptions({ ...options, executor: threaded })),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { shared: true },
			message:
				'A backbone refuses its options: the executor needs a shared memory, and the memory is not shared.',
		})
	})

	it('names every fault in one refusal, and refuses a context no executor starts on first', () => {
		const options = requireValue(held.options, 'the backbone options')
		const short = requireValue(held.short, 'the short context')
		const error = captureError(() =>
			invokeUnchecked(undefined, checkBackboneOptions, [
				{
					...options,
					context: short,
					executor: threaded,
					digest: 'abc',
					tied: 1,
				},
			]),
		)
		expect(error).toMatchObject({
			code: 'ARGUMENT',
			context: {
				digest: 'abc',
				tied: 1,
				bytes: MEMORY_PAGE,
				needed,
				shared: true,
			},
		})
		expect(isInferError(error) && error.message.split('; ')).toHaveLength(4)
		expect(
			captureError(() =>
				checkBackboneOptions({
					...options,
					context: { ...short, limit: 0 },
					digest: 'abc',
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			message: 'The executor context needs positive integers; limit is not one.',
		})
	})
})

describe('checkShare and checkSignal', () => {
	it('admits whole shares within the total and refuses the rest', () => {
		expect(() => checkShare(0, 0, 4)).not.toThrow()
		expect(() => checkShare(1, 4, 4)).not.toThrow()
		expect(captureError(() => checkShare(2, 1, 4))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => checkShare(0, 5, 4))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => checkShare(-1, 2, 4))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => checkShare(0.5, 2, 4))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('refuses an aborted signal with its reason as the cause', () => {
		const reason = new Error('stop')
		expect(() => checkSignal(undefined, 'The work')).not.toThrow()
		expect(() => checkSignal(new AbortController().signal, 'The work')).not.toThrow()
		expect(captureError(() => checkSignal(AbortSignal.abort(reason), 'The work'))).toMatchObject({
			code: 'ABORT',
			cause: reason,
			message: 'The work was aborted.',
		})
	})
})

describe('checkDestroyed', () => {
	it('refuses a destroyed entity with DESTROYED, naming it, and passes a live one', () => {
		expect(checkDestroyed(false, 'The executor')).toBeUndefined()
		const refusal = captureError(() => checkDestroyed(true, 'The thread host'))
		expect(isInferError(refusal)).toBe(true)
		expect(refusal).toMatchObject({
			code: 'DESTROYED',
			message: 'The thread host has been destroyed.',
			context: undefined,
		})
	})

	it('words the destroyed refusal of both executors', async () => {
		const command = TEST_MULTIPLY
		for (const executor of [
			createSerialExecutor(),
			createThreadExecutor(createInertHost(1).host),
		]) {
			await executor.destroy()
			await expect(executor.start(createContext({ compiled: false }))).rejects.toMatchObject({
				code: 'DESTROYED',
				message: 'The executor has been destroyed.',
			})
			expect(captureError(() => executor.multiply(command))).toMatchObject({
				code: 'DESTROYED',
				message: 'The executor has been destroyed.',
			})
		}
	})
})

describe('checkStart', () => {
	it('refuses a destroyed entity before a started one, and passes a fresh one', () => {
		expect(checkStart(false, false, 'The executor')).toBeUndefined()
		expect(captureError(() => checkStart(true, true, 'The executor'))).toMatchObject({
			code: 'DESTROYED',
			message: 'The executor has been destroyed.',
		})
		expect(captureError(() => checkStart(false, true, 'The thread host'))).toMatchObject({
			code: 'ARGUMENT',
			message: 'The thread host has already started; destroy it and create another.',
			context: undefined,
		})
	})

	it('refuses a second start of either executor before it reads the signal', async () => {
		const context = createContext({ compiled: false })
		for (const executor of [
			createSerialExecutor(),
			createThreadExecutor(createInertHost(2).host),
		]) {
			await executor.start(context)
			await expect(executor.start(context, AbortSignal.abort())).rejects.toMatchObject({
				code: 'ARGUMENT',
				message: 'The executor has already started; destroy it and create another.',
			})
			await executor.destroy()
		}
	})
})

describe('requireKernel', () => {
	it('returns the bound kernel, and refuses before a start with ARGUMENT and after destroy with DESTROYED', () => {
		const kernel = { label: 'bound kernel' }
		expect(requireKernel(kernel, false)).toBe(kernel)
		expect(captureError(() => requireKernel(undefined, false))).toMatchObject({
			code: 'ARGUMENT',
			message: 'The executor has not started; call start with a context first.',
		})
		expect(captureError(() => requireKernel(kernel, true))).toMatchObject({
			code: 'DESTROYED',
			message: 'The executor has been destroyed.',
		})
		expect(captureError(() => requireKernel(undefined, true))).toMatchObject({ code: 'DESTROYED' })
	})

	it('guards every kernel call of both executors before a start', () => {
		const command = TEST_MULTIPLY
		for (const executor of [
			createSerialExecutor(),
			createThreadExecutor(createInertHost(1).host),
		]) {
			expect(captureError(() => executor.multiply(command))).toMatchObject({
				code: 'ARGUMENT',
				message: 'The executor has not started; call start with a context first.',
			})
			expect(captureError(() => executor.attend({ layer: 0, count: 1, past: 0 }))).toMatchObject({
				code: 'ARGUMENT',
			})
			expect(
				captureError(() => executor.gate({ input: 0, output: 64, width: 4, count: 1 })),
			).toMatchObject({ code: 'ARGUMENT' })
		}
	})
})

describe('buildMultiplyArguments', () => {
	const context = createContext({ limit: 8 })
	const layout = computeMemoryLayout(TEST_ARCHITECTURE, 8)
	const activations = layout.activations
	const base = {
		weight: layout.weights,
		format: 'F32',
		rows: 2,
		columns: 4,
		input: 0,
		output: 0,
		stride: 2,
		count: 1,
	} as const

	it('resolves byte addresses from the weight byte and the activations, and the stride', () => {
		const command = {
			...base,
			weight: 48,
			input: 8,
			output: 40,
			stride: 5,
			count: 3,
		}
		expect(buildMultiplyArguments(context, command)).toStrictEqual([
			48,
			(activations + 8) * 4,
			(activations + 40) * 4,
			2,
			4,
			3,
			5,
		])
	})

	it('reads a quantizing format from the quantized region', () => {
		const command = {
			...base,
			format: 'Q8_0',
			columns: 64,
			count: 2,
		} as const
		expect(buildMultiplyArguments(context, command)[1]).toBe(layout.quantized)
		expect(buildQuantizeArguments(context, command)).toStrictEqual([
			activations * 4,
			layout.quantized,
			64,
			2,
		])
	})

	it('refuses sizes and offsets that are not integers, and a stride below the rows', () => {
		for (const command of [
			{ ...base, rows: 0 },
			{ ...base, weight: -1 },
			{ ...base, stride: 1 },
			{ ...base, stride: 2.5 },
		]) {
			expect(captureError(() => buildMultiplyArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('refuses SIMD columns that are not a multiple of 4, and admits them for the reference', () => {
		const command = { ...base, rows: 1, columns: 3, stride: 1 }
		expect(captureError(() => buildMultiplyArguments(context, command))).toMatchObject({
			code: 'ARGUMENT',
		})
		const reference = createContext({ limit: 8, compiled: false })
		expect(buildMultiplyArguments(reference, command)[4]).toBe(3)
	})

	it('admits a BF16 matrix at 2 bytes a weight, and refuses a compiled column count that is not a multiple of 4', () => {
		const length = context.memory.buffer.byteLength
		const half = {
			...base,
			format: 'BF16',
			weight: length - 2 * 4 * 2,
		} as const
		expect(buildMultiplyArguments(context, half)[0]).toBe(length - 16)
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...half,
					weight: length - 14,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...half,
					weight: 0,
					columns: 3,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { columns: 3 } })
	})

	it('refuses a block row that is not whole blocks, and an unknown format', () => {
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...base,
					format: 'Q4_K',
					columns: 64,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			message: 'A Q4_K row holds whole blocks of 256 values; 64 columns is not a multiple of 256.',
		})
		expect(
			captureError(() =>
				Reflect.apply(buildMultiplyArguments, undefined, [context, { ...base, format: 'F16' }]),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { format: 'F16' } })
	})

	it("refuses a weight matrix that ends past the memory's last byte, and admits one that ends on it", () => {
		const length = context.memory.buffer.byteLength
		const last = { ...base, weight: length - 2 * 4 * 4 }
		expect(buildMultiplyArguments(context, last)[0]).toBe(length - 32)
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...last,
					weight: length - 28,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { weight: length - 28, length },
		})
		const blocks = {
			...base,
			format: 'Q8_0',
			columns: 32,
			weight: length - 2 * 34,
		} as const
		expect(buildMultiplyArguments(context, blocks)[0]).toBe(length - 68)
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...blocks,
					weight: length - 67,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(
			captureError(() => buildMultiplyArguments(context, { ...base, weight: 2 ** 32 })),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses rows past the memory and quantized rows past their region', () => {
		expect(
			captureError(() => buildMultiplyArguments(context, { ...base, input: 2 ** 30 })),
		).toMatchObject({ code: 'ARGUMENT' })
		const region = layout.weights - layout.quantized
		const columns = 160
		const fits = Math.floor(region / computeActivationBytes('Q8_0', columns))
		const quantized = {
			...base,
			format: 'Q8_0',
			columns,
			count: fits,
		} as const
		expect(() => buildMultiplyArguments(createContext({ limit: 8 }), quantized)).not.toThrow()
		expect(
			captureError(() =>
				buildMultiplyArguments(context, {
					...quantized,
					count: fits + 1,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('renderMultiplyExport', () => {
	it('names the F32 multiply and each block format multiply, each a THREAD_OPCODES key', () => {
		const formats = ['F32', 'Q5_0', 'Q8_0', 'Q4_K', 'Q6_K', 'BF16'] as const
		const names = formats.map((format) => renderMultiplyExport(format))
		expect(names).toStrictEqual([
			'multiply',
			'multiplyQ5_0',
			'multiplyQ8_0',
			'multiplyQ4_K',
			'multiplyQ6_K',
			'multiplyBF16',
		])
		expect(names.every((name) => Object.hasOwn(THREAD_OPCODES, name))).toBe(true)
	})
})

describe('buildAttendArguments', () => {
	const context = createContext({ limit: 8 })

	it('resolves the layer cache and the attention rows', () => {
		const cache = computeCacheOffset(TEST_ARCHITECTURE)
		const activations = computeActivationOffset(TEST_ARCHITECTURE, 8)
		expect(buildAttendArguments(context, { layer: 1, count: 2, past: 3 })).toStrictEqual([
			activations * 4,
			(cache + 2 * 8 * 32) * 4,
			(cache + 3 * 8 * 32) * 4,
			(activations + 8 * 128) * 4,
			3,
			4,
			2,
			16,
			128,
			32,
			64,
			readFloatBits(1 / Math.sqrt(16)),
		])
	})

	it('refuses a layer, count, or past outside the context', () => {
		for (const command of [
			{ layer: 2, count: 1, past: 0 },
			{ layer: -1, count: 1, past: 0 },
			{ layer: 0, count: 0, past: 0 },
			{ layer: 0, count: 4, past: 5 },
			{ layer: 0, count: 1, past: -1 },
		]) {
			expect(captureError(() => buildAttendArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		expect(() => buildAttendArguments(context, { layer: 0, count: 4, past: 4 })).not.toThrow()
	})

	it('refuses count above active FORWARD_CHUNK scratch limit even when limit is larger', () => {
		const largeContext = createContext({ limit: 512 })
		expect(() =>
			buildAttendArguments(largeContext, {
				layer: 0,
				count: FORWARD_CHUNK,
				past: 0,
			}),
		).not.toThrow()
		expect(
			captureError(() =>
				buildAttendArguments(largeContext, {
					layer: 0,
					count: FORWARD_CHUNK + 1,
					past: 0,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it("resolves a hybrid shape's attention block after its delta blocks, over its own head and output width, and refuses a delta block", () => {
		const hybrid = { ...context, architecture: HYBRID_ARCHITECTURE }
		const activations = computeActivationOffset(HYBRID_ARCHITECTURE, 8)
		expect(activations).toBe(3 * 448 + 2 * 8 * 32)
		expect(buildAttendArguments(hybrid, { layer: 3, count: 2, past: 3 })).toStrictEqual([
			activations * 4,
			3 * 448 * 4,
			(3 * 448 + 8 * 32) * 4,
			(activations + 8 * 192) * 4,
			3,
			2,
			2,
			32,
			192,
			32,
			64,
			readFloatBits(1 / Math.sqrt(32)),
		])
		for (const layer of [0, 2, 4]) {
			expect(
				captureError(() => buildAttendArguments(hybrid, { layer, count: 1, past: 0 })),
			).toMatchObject({ code: 'ARGUMENT', context: { layer } })
		}
	})
})

describe('buildGateArguments', () => {
	const context = createContext({ limit: 8 })
	const activations = computeActivationOffset(TEST_ARCHITECTURE, 8)
	const length = context.memory.buffer.byteLength / 4 - activations

	it('resolves byte addresses from the activations and keeps the width', () => {
		const command = { input: 8, output: 40, width: 4, count: 3 }
		expect(buildGateArguments(context, command)).toStrictEqual([
			(activations + 8) * 4,
			(activations + 40) * 4,
			4,
		])
	})

	it('refuses sizes and offsets that are not integers', () => {
		for (const command of [
			{ input: 0, output: 0, width: 0, count: 1 },
			{ input: 0, output: 0, width: 4, count: 0 },
			{ input: -1, output: 0, width: 4, count: 1 },
			{ input: 0, output: 0.5, width: 4, count: 1 },
		]) {
			expect(captureError(() => buildGateArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('admits rows that end at the memory and refuses rows past it', () => {
		const fits = {
			input: length - 8,
			output: length - 4,
			width: 4,
			count: 1,
		}
		expect(() => buildGateArguments(context, fits)).not.toThrow()
		for (const command of [
			{ ...fits, input: length - 7 },
			{ ...fits, output: length - 3 },
		]) {
			expect(captureError(() => buildGateArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})
})

describe('readExport', () => {
	it('reads a function export and refuses a missing one', () => {
		const memory = new WebAssembly.Memory({ initial: 1 })
		const instance = new WebAssembly.Instance(new WebAssembly.Module(buildKernel(true, false)), {
			env: { memory },
		})
		expect(readExport(instance, 'exponentiate')(0)).toBe(1)
		expect(captureError(() => readExport(instance, 'missing'))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('thread helpers', () => {
	it('resolves the default size from the processors, and keeps an explicit one', () => {
		expect(resolveThreadSize(undefined, 16)).toBe(15)
		expect(resolveThreadSize(undefined, 4)).toBe(3)
		expect(resolveThreadSize(undefined, 3)).toBe(2)
		expect(resolveThreadSize(undefined, 2)).toBe(1)
		expect(resolveThreadSize(undefined, 1)).toBe(1)
		expect(resolveThreadSize(undefined, Number.NaN)).toBe(1)
		expect(resolveThreadSize(3, 16)).toBe(3)
		expect(resolveThreadSize(15, 16)).toBe(15)
		for (const size of [0, -1, 1.5, Number.NaN]) {
			expect(captureError(() => resolveThreadSize(size, 16))).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('reads a ready reply and renders a failure reply', () => {
		expect(matchesReady({ ready: true })).toBe(true)
		expect(matchesReady({ ready: 'true' })).toBe(false)
		expect(matchesReady(null)).toBe(false)
		expect(renderThreadFault({ error: 'LinkError: memory import' })).toBe(
			'LinkError: memory import',
		)
		expect(renderThreadFault({ error: 'x'.repeat(600) })).toHaveLength(500)
		expect(renderThreadFault(7)).toBe('an unreadable reply')
	})

	it('wraps a start failure by whether the caller aborted', () => {
		const cause = new Error('exit 1')
		const known = new InferError('Worker failed.', { code: 'THREAD' })
		expect(wrapThreadError(known, undefined)).toBe(known)
		expect(wrapThreadError(cause, undefined)).toMatchObject({
			code: 'THREAD',
			cause,
		})
		const reason = new Error('stop')
		expect(wrapThreadError(cause, AbortSignal.abort(reason))).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		expect(wrapThreadError(cause, new AbortController().signal)).toMatchObject({ code: 'THREAD' })
	})

	it('names the start bound when it passed, under the caller abort and an infer error', () => {
		const cause = new Error('timed out')
		const bounded = wrapThreadError(cause, undefined, 250)
		expect(bounded).toMatchObject({
			code: 'THREAD',
			context: { timeout: 250 },
			cause,
		})
		expect(bounded.message).toContain('within the start bound of 250 ms')
		expect(wrapThreadError(cause, undefined).message).not.toContain('start bound')
		const reason = new Error('stop')
		expect(wrapThreadError(cause, AbortSignal.abort(reason), 250)).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		const known = new InferError('Worker failed.', { code: 'THREAD' })
		expect(wrapThreadError(known, undefined, 250)).toBe(known)
	})

	it('reports an aborted start as ABORT with the reason as its cause, even when that reason is an infer error', () => {
		const reason = new InferError('caller reason', { code: 'FORMAT' })
		const aborted = wrapThreadError(reason, AbortSignal.abort(reason))
		expect(aborted).not.toBe(reason)
		expect(aborted).toMatchObject({ code: 'ABORT', cause: reason })
		const failed = new InferError('Worker failed.', { code: 'THREAD' })
		expect(wrapThreadError(failed, AbortSignal.abort(reason), 250)).toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		expect(wrapThreadError(failed, new AbortController().signal)).toBe(failed)
	})

	it('resolves the start bound to THREAD_TIMEOUT, keeps an explicit one, and refuses the rest', () => {
		expect(resolveThreadTimeout(undefined)).toBe(THREAD_TIMEOUT)
		expect(resolveThreadTimeout(1)).toBe(1)
		expect(resolveThreadTimeout(250)).toBe(250)
		expect(resolveThreadTimeout(MAX_TIMEOUT_MS)).toBe(MAX_TIMEOUT_MS)
		for (const timeout of [
			0,
			-0,
			-1,
			1.5,
			Number.NaN,
			Number.POSITIVE_INFINITY,
			MAX_TIMEOUT_MS + 1,
			2 ** 53,
		]) {
			expect(captureError(() => resolveThreadTimeout(timeout))).toMatchObject({
				code: 'ARGUMENT',
				context: { timeout },
			})
		}
		expect(String(captureError(() => resolveThreadTimeout(MAX_TIMEOUT_MS + 1)))).toContain(
			`at most ${MAX_TIMEOUT_MS}`,
		)
	})

	it('records the first failed worker in a status buffer and refuses with THREAD after it', () => {
		const status = createThreadStatus()
		expect(() => checkThreadFault(status)).not.toThrow()
		recordThreadFault(status, 0)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.claim)).toBe(1)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(1)
		recordThreadFault(status, 4)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.claim)).toBe(1)
		expect(Atomics.load(status, THREAD_STATUS_SLOTS.fault)).toBe(1)
		for (const slot of ['watch', 'value', 'name', 'message'] as const) {
			expect(Atomics.load(status, THREAD_STATUS_SLOTS[slot])).toBe(0)
		}
		const refusal = captureError(() => checkThreadFault(status))
		expect(refusal).toMatchObject({ code: 'THREAD' })
		expect(isInferError(refusal) && refusal.context).toStrictEqual({
			worker: 0,
		})
		expect(String(refusal)).toContain(
			'Worker thread 0 failed after it started; destroy the host and start another.',
		)
		// A claimed record that has not yet published its worker refuses nothing, and keeps a later
		// failure out.
		const pending = createThreadStatus()
		Atomics.store(pending, THREAD_STATUS_SLOTS.claim, 3)
		recordThreadFault(pending, 6)
		expect(() => checkThreadFault(pending)).not.toThrow()
		expect(Atomics.load(pending, THREAD_STATUS_SLOTS.fault)).toBe(0)
	})

	it.for(RECORDED_FAILURES)(
		'refuses with the record the shipped recorder writes for %s',
		([, thrown, context]) => {
			const status = createThreadStatus()
			const control = new Int32Array(new SharedArrayBuffer(8))
			const record = loadThreadRecorder()
			record(status.buffer, control.buffer, 2, thrown)
			record(status.buffer, control.buffer, 5, {
				error: new Error('a later failure'),
			})
			const refusal = captureError(() => checkThreadFault(status))
			expect(refusal).toMatchObject({ code: 'THREAD' })
			expect(isInferError(refusal) && refusal.context).toStrictEqual(context)
			expect(Array.from(control)).toStrictEqual([0, 0])
		},
	)

	it('cuts a recorded text at THREAD_FAULT_LIMIT code units, and quotes at most 64 in the message', () => {
		const record = loadThreadRecorder()
		const control = new SharedArrayBuffer(4)
		const exact = createThreadStatus()
		record(exact.buffer, control, 0, {
			error: 'x'.repeat(THREAD_FAULT_LIMIT),
		})
		const kept = captureError(() => checkThreadFault(exact))
		expect(isInferError(kept) && kept.context).toStrictEqual({
			worker: 0,
			message: 'x'.repeat(THREAD_FAULT_LIMIT),
		})
		const long = createThreadStatus()
		record(long.buffer, control, 0, {
			error: new RangeError('y'.repeat(THREAD_FAULT_LIMIT * 3)),
		})
		const cut = captureError(() => checkThreadFault(long))
		const message = isInferError(cut) ? cut.context?.['message'] : undefined
		expect(typeof message === 'string' && message.length).toBe(THREAD_FAULT_LIMIT)
		expect(typeof message === 'string' && message.endsWith('y…')).toBe(true)
		expect(String(cut)).toContain('raising "RangeError: yyy')
		expect(String(cut).length).toBeLessThan(200)
	})

	it('wakes the control slot a blocked wait watches when the recorder publishes a failure', () => {
		const record = loadThreadRecorder()
		const status = createThreadStatus()
		const control = new Int32Array(new SharedArrayBuffer(16))
		Atomics.store(control, 2, 9)
		Atomics.store(status, THREAD_STATUS_SLOTS.value, 9)
		Atomics.store(status, THREAD_STATUS_SLOTS.watch, 3)
		record(status.buffer, control.buffer, 1)
		expect(Atomics.load(control, 2)).toBe(~9)
		expect(isInferError(captureError(() => checkThreadFault(status)))).toBe(true)
		// A slot that has moved off the watched value is left as it is.
		const moved = createThreadStatus()
		Atomics.store(control, 2, 4)
		Atomics.store(moved, THREAD_STATUS_SLOTS.value, 9)
		Atomics.store(moved, THREAD_STATUS_SLOTS.watch, 3)
		record(moved.buffer, control.buffer, 1)
		expect(Atomics.load(control, 2)).toBe(4)
	})

	it('passes an isolated page and refuses one that is not with HOST and the reading', () => {
		expect(() => checkIsolation(true)).not.toThrow()
		const refusal = captureError(() => checkIsolation(false))
		expect(isInferError(refusal)).toBe(true)
		expect(refusal).toMatchObject({
			code: 'HOST',
			context: { isolated: false },
		})
		expect(String(refusal)).toContain(
			'serve the document with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp',
		)
	})

	it('rejects with the reason when the signal aborts, and never after its scope ends', async () => {
		const reason = new Error('expired')
		const signal = new AbortController()
		const scope = new AbortController()
		const pending = rejectOnAbort(signal.signal, scope.signal)
		signal.abort(reason)
		await expect(pending).rejects.toBe(reason)
		const quiet = new AbortController()
		const ended = new AbortController()
		const silent = rejectOnAbort(quiet.signal, ended.signal)
		ended.abort()
		quiet.abort(reason)
		const settled = await Promise.race([
			silent.then(
				() => 'resolved',
				() => 'rejected',
			),
			waitForDelay(20).then(() => 'pending'),
		])
		expect(settled).toBe('pending')
	})

	it('passes a program record and refuses every malformed one with its faults named', () => {
		expect(() => checkThreadProgram(SLOT_PROGRAM)).not.toThrow()
		for (const [value, fault] of MALFORMED_PROGRAMS) {
			expect(describeThreadProgram(value)).toBe(fault)
			const refusal = captureError(() => checkThreadProgram(value))
			expect(refusal).toMatchObject({ code: 'ARGUMENT' })
			expect(String(refusal)).toContain(`This one fails: ${fault}.`)
		}
		expect(describeThreadProgram({ source: 7, name: 'fit' })).toBe(
			'its source is a number, not a string; it carries "name", which a program does not declare',
		)
		const crowded = Object.fromEntries(
			Array.from({ length: 10 }, (_, index) => [`member${index}`, index]),
		)
		expect(describeThreadProgram({ source: 'x', ...crowded })).toContain('"member7" and 2 more')
		expect(describeThreadProgram({ source: 'x', ['k'.repeat(1000)]: 1 }).length).toBeLessThan(200)
	})

	it('refuses every hostile value as a program with an infer error, reading no accessor', () => {
		const reads = createRecorder<readonly []>()
		const accessor = Object.defineProperty({}, 'source', {
			enumerable: true,
			get: () => {
				reads.handler()
				return 7
			},
		})
		expect(describeThreadProgram(accessor)).toBe('its source is an accessor, not a string')
		expect(reads.count).toBe(0)
		for (const value of createHostileValues()) {
			const refusal = captureError(() => checkThreadProgram(value))
			expect(refusal === undefined || isInferError(refusal)).toBe(true)
		}
	})
})

describe('buildThreadMessage', () => {
	it('adds the worker index and the host size to a copy of the setup, beside the status buffer', () => {
		const control = new SharedArrayBuffer(64)
		const status = createThreadStatus()
		const setup = { control, label: 'kernel' }
		const message = buildThreadMessage(setup, 1, 2, status)
		expect(message).toStrictEqual({
			setup: { control, label: 'kernel', index: 1, size: 2 },
			status: status.buffer,
		})
		expect(message.status).toBe(status.buffer)
		expect(message.setup.control).toBe(control)
		expect(Object.keys(message.setup)).toStrictEqual(['control', 'label', 'index', 'size'])
		expect(setup).toStrictEqual({ control, label: 'kernel' })
	})

	it('replaces an index or a size the setup carries', () => {
		const control = new SharedArrayBuffer(64)
		const crowded: ThreadSetup = Object.assign({ control }, { index: 9, size: 9 })
		expect(buildThreadMessage(crowded, 0, 3, createThreadStatus()).setup).toStrictEqual({
			control,
			index: 0,
			size: 3,
		})
	})
})

describe('checkThreadReply', () => {
	it('passes a ready reply and refuses any other with THREAD, naming the worker and the reason', () => {
		expect(checkThreadReply({ ready: true }, 0)).toBeUndefined()
		expect(
			captureError(() => checkThreadReply({ error: 'LinkError: memory import' }, 2)),
		).toMatchObject({
			code: 'THREAD',
			message: 'Worker thread 2 failed to start: LinkError: memory import',
			context: { worker: 2 },
		})
		expect(captureError(() => checkThreadReply(7, 0))).toMatchObject({
			code: 'THREAD',
			message: 'Worker thread 0 failed to start: an unreadable reply',
			context: { worker: 0 },
		})
		expect(captureError(() => checkThreadReply({ ready: 'true' }, 1))).toMatchObject({
			code: 'THREAD',
			context: { worker: 1 },
		})
		expect(captureError(() => checkThreadReply({ error: 'x'.repeat(600) }, 0))).toMatchObject({
			message: `Worker thread 0 failed to start: ${'x'.repeat(500)}`,
		})
	})
})

describe('raceThreadStart', () => {
	it('resolves when every worker is ready, clears the deadline, and ends the scope', async () => {
		const deadline = createThreadDeadline(40, undefined)
		const scopes = createRecorder<readonly [scope: AbortSignal]>()
		const stops = createRecorder<readonly []>()
		await raceThreadStart(
			async (scope) => scopes.handler(scope),
			() => stops.handler(),
			deadline,
			undefined,
		)
		expect(scopes.calls.map(([scope]) => scope.aborted)).toStrictEqual([true])
		expect(stops.count).toBe(0)
		await waitForDelay(80)
		expect(deadline.expired).toBe(false)
	})

	it('stops the workers before it ends the scope, and rejects with the wrapped failure', async () => {
		const cause = new Error('worker exited')
		const scopes = createRecorder<readonly [scope: AbortSignal]>()
		const stops = createRecorder<readonly [ended: boolean]>()
		await expect(
			raceThreadStart(
				(scope) => {
					scopes.handler(scope)
					return Promise.reject(cause)
				},
				() => stops.handler(scopes.calls.some(([scope]) => scope.aborted)),
				createThreadDeadline(60_000, undefined),
				undefined,
			),
		).rejects.toMatchObject({
			code: 'THREAD',
			message: 'A worker thread failed to start.',
			cause,
		})
		expect(stops.calls).toStrictEqual([[false]])
		expect(scopes.calls.map(([scope]) => scope.aborted)).toStrictEqual([true])
	})

	it('passes an infer error through, and awaits an asynchronous stop before it rejects', async () => {
		const failure = new InferError('Worker thread 0 failed to start: LinkError', {
			code: 'THREAD',
			context: { worker: 0 },
		})
		const steps = createRecorder<readonly [step: string]>()
		const settled = raceThreadStart(
			() => Promise.reject(failure),
			async () => {
				await yieldTurn()
				await yieldTurn()
				steps.handler('stopped')
			},
			createThreadDeadline(60_000, undefined),
			undefined,
		).catch((error: unknown) => {
			steps.handler('rejected')
			return error
		})
		expect(await settled).toBe(failure)
		expect(steps.calls).toStrictEqual([['stopped'], ['rejected']])
	})

	it('rejects with THREAD naming the bound when no worker answers in time', async () => {
		const stops = createRecorder<readonly []>()
		await expect(
			raceThreadStart(
				() => new Promise(() => undefined),
				() => stops.handler(),
				createThreadDeadline(30, undefined),
				undefined,
			),
		).rejects.toMatchObject({
			code: 'THREAD',
			message: 'Not every worker thread reported ready within the start bound of 30 ms.',
			context: { timeout: 30 },
		})
		expect(stops.count).toBe(1)
	})

	it('rejects with ABORT carrying the reason when the caller aborts', async () => {
		const controller = new AbortController()
		const reason = new Error('caller stopped')
		const stops = createRecorder<readonly []>()
		const started = raceThreadStart(
			() => new Promise(() => undefined),
			() => stops.handler(),
			createThreadDeadline(60_000, controller.signal),
			controller.signal,
		)
		controller.abort(reason)
		await expect(started).rejects.toMatchObject({
			code: 'ABORT',
			message: 'The thread start was aborted.',
			cause: reason,
		})
		expect(stops.count).toBe(1)
	})
})

describe('forward helpers', () => {
	const fixture = {
		...TINY_ARCHITECTURE,
		dimension: 8,
		layers: 1,
		queries: 2,
		groups: 1,
		width: 12,
	}

	it('lays out the cache from element 0, the activation rows, the quantized region, and where the weights begin', () => {
		expect(computeMemoryLayout(fixture, 128)).toStrictEqual({
			cache: 0,
			blocks: [{ mixer: 'attention', keys: 0, values: 512 }],
			activations: 1024,
			projected: 0,
			attended: 2048,
			residual: 3072,
			normed: 4096,
			gated: 5120,
			product: 8192,
			logits: 9728,
			gates: 9992,
			quantized: 44_096,
			weights: 50_240,
		})
		expect(computeCacheOffset(fixture)).toBe(0)
	})

	it("lays out SmolLM2-135M's caches, activations, quantized region, and weights as literals, at a limit of 128", () => {
		expect(computeMemoryLayout(SMOLLM_ARCHITECTURE, 128)).toStrictEqual({
			cache: 0,
			blocks: Array.from({ length: 30 }, (_, layer) => ({
				mixer: 'attention',
				keys: 49_152 * layer,
				values: 49_152 * layer + 24_576,
			})),
			activations: 1_474_560,
			projected: 0,
			attended: 122_880,
			residual: 196_608,
			normed: 270_336,
			gated: 344_064,
			product: 737_280,
			logits: 933_888,
			gates: 983_040,
			quantized: 9_830_400,
			weights: 10_616_832,
		})
		const weights = computeWeightLayout(
			SMOLLM_ARCHITECTURE,
			128,
			buildLayoutTensors(SMOLLM_ARCHITECTURE, {}),
		)
		// An embedding of 49,152 rows of 612 bytes, then blocks of 3,764,736 bytes.
		expect(weights).toStrictEqual({
			embedding: { offset: 10_616_832, format: 'Q8_0', rows: 49_152 },
			blocks: Array.from({ length: 30 }, (_, layer) => {
				const start = 40_697_856 + 3_764_736 * layer
				return {
					mixer: 'attention',
					attention: start,
					projection: [{ offset: start + 2304, format: 'Q8_0', rows: 960 }],
					output: {
						offset: start + 589_824,
						format: 'Q8_0',
						rows: 576,
					},
					feedforward: start + 942_336,
					gate: [{ offset: start + 944_640, format: 'Q8_0', rows: 3072 }],
					down: {
						offset: start + 2_824_704,
						format: 'Q8_0',
						rows: 576,
					},
				}
			}),
			norm: 153_639_936,
			length: 153_642_240,
		})
	})

	it("lays out Qwen3.5-0.8B's caches, activations, quantized region, and weights as literals, at a limit of 128", () => {
		const layout = computeMemoryLayout(QWEN35_ARCHITECTURE, 128)
		const { blocks, ...regions } = layout
		expect(regions).toStrictEqual({
			cache: 0,
			activations: 5_836_800,
			projected: 0,
			attended: 1_052_672,
			residual: 1_314_816,
			normed: 1_445_888,
			gated: 1_576_960,
			product: 2_494_464,
			logits: 2_953_216,
			gates: 3_201_536,
			quantized: 37_201_920,
			weights: 39_036_928,
		})
		expect(blocks.slice(0, 5)).toStrictEqual([
			{ mixer: 'delta', window: 0, matrix: 18_432 },
			{ mixer: 'delta', window: 280_576, matrix: 299_008 },
			{ mixer: 'delta', window: 561_152, matrix: 579_584 },
			{ mixer: 'attention', keys: 841_728, values: 907_264 },
			{ mixer: 'delta', window: 972_800, matrix: 991_232 },
		])
		expect(blocks.map((block) => block.mixer)).toStrictEqual(computeMixers(QWEN35_ARCHITECTURE))
		expect(blocks.at(-1)).toStrictEqual({
			mixer: 'attention',
			keys: 5_705_728,
			values: 5_771_264,
		})
		// The bytes the design states: the cache and its recurrent part, the activations, the quantized
		// region, and the weights.
		expect(4 * layout.activations).toBe(23_347_200)
		expect(4 * 18 * 280_576).toBe(20_201_472)
		expect(layout.quantized - 4 * layout.activations).toBe(13_854_720)
		expect(layout.weights - layout.quantized).toBe(1_835_008)
		expect(4 * computeMemoryLength(QWEN35_ARCHITECTURE, 128)).toBe(layout.weights)
		const weights = computeWeightLayout(QWEN35_ARCHITECTURE, 128, buildQwen35Tensors())
		expect(weights.embedding).toStrictEqual({
			offset: 39_036_928,
			format: 'Q8_0',
			rows: 248_320,
		})
		expect(weights.blocks[0]).toStrictEqual({
			mixer: 'delta',
			delta: 309_209_088,
			projection: [{ offset: 309_213_184, format: 'Q8_0', rows: 8224 }],
			taps: 318_160_896,
			bias: 318_259_200,
			decay: 318_259_264,
			norm: 318_259_328,
			output: { offset: 318_259_840, format: 'Q8_0', rows: 1024 },
			feedforward: 320_488_064,
			gate: [{ offset: 320_492_160, format: 'Q8_0', rows: 7168 }],
			down: { offset: 328_290_944, format: 'Q8_0', rows: 1024 },
		})
		expect(weights.blocks[3]).toStrictEqual({
			mixer: 'attention',
			attention: 378_152_832,
			projection: [{ offset: 378_156_928, format: 'Q8_0', rows: 5120 }],
			query: 383_727_488,
			key: 383_728_512,
			output: { offset: 383_729_536, format: 'Q8_0', rows: 1024 },
			feedforward: 385_957_760,
			gate: [{ offset: 385_961_856, format: 'Q8_0', rows: 7168 }],
			down: { offset: 393_760_640, format: 'Q8_0', rows: 1024 },
		})
		expect(weights.blocks.map((block) => block.mixer)).toStrictEqual(
			computeMixers(QWEN35_ARCHITECTURE),
		)
		expect(weights.length - layout.weights).toBe(800_881_920)
		expect(weights.length).toBe(839_918_848)
		expect(weights.length).toBeLessThan(2 ** 31)
	})

	it('sizes the caches of Qwen3.5-0.8B and 4B at three limits, the recurrent part fixed', () => {
		const larger: Architecture = {
			...QWEN35_ARCHITECTURE,
			dimension: 2560,
			layers: 32,
			queries: 16,
			groups: 4,
			width: 9216,
			delta: { interval: 4, keys: 16, values: 32, head: 128, taps: 4 },
		}
		for (const [architecture, recurrent, totals] of [
			[QWEN35_ARCHITECTURE, 20_201_472, [23_347_200, 32_784_384, 70_533_120]],
			[larger, 52_690_944, [61_079_552, 86_245_376, 186_908_672]],
		] as const) {
			expect(4 * computeBlockOffset(architecture, 0, architecture.layers)).toBe(recurrent)
			expect(
				[128, 512, 2048].map((limit) => 4 * computeActivationOffset(architecture, limit)),
			).toStrictEqual(totals)
		}
	})

	it("splits a delta block's fused rows into a run per format, in the table's order, and refuses taps that are not F32", () => {
		const tensors = buildQwen35Tensors()
		const mixed = tensors.map((tensor): GGUFTensor => {
			if (tensor.name === 'blk.0.attn_gate.weight') return { ...tensor, format: 'Q4_K' }
			return tensor.name === 'blk.0.ssm_alpha.weight' ? { ...tensor, format: 'BF16' } : tensor
		})
		const [block] = computeWeightLayout(QWEN35_ARCHITECTURE, 128, mixed).blocks
		expect(block?.projection.map((run) => [run.format, run.rows])).toStrictEqual([
			['Q8_0', 6144],
			['Q4_K', 2048],
			['Q8_0', 16],
			['BF16', 16],
		])
		for (const format of ['F16', 'BF16', 'Q8_0'] as const) {
			const name = 'blk.5.ssm_conv1d.weight'
			const stored = tensors.map((tensor) =>
				tensor.name === name ? { ...tensor, format } : tensor,
			)
			expect(
				captureError(() => computeWeightLayout(QWEN35_ARCHITECTURE, 128, stored)),
			).toMatchObject({ code: 'FORMAT', context: { name, format } })
		}
		for (const name of ['blk.0.ssm_a', 'blk.3.attn_q_norm.weight', 'blk.3.attn_q.weight']) {
			const lacking = tensors.filter((tensor) => tensor.name !== name)
			expect(
				captureError(() => computeWeightLayout(QWEN35_ARCHITECTURE, 128, lacking)),
			).toMatchObject({ code: 'FORMAT', context: { name } })
			const widened = tensors.map((tensor) =>
				tensor.name === name ? { ...tensor, dimensions: [1, ...tensor.dimensions] } : tensor,
			)
			expect(
				captureError(() => computeWeightLayout(QWEN35_ARCHITECTURE, 128, widened)),
			).toMatchObject({ code: 'FORMAT', context: { name } })
		}
	})

	it("writes each tensor of a hybrid base where the layout places its member, in the table's order", () => {
		const base = buildHybridBase()
		const header = readGGUFHeader(base)
		const architecture = readArchitecture(header.metadata)
		const weights = computeWeightLayout(architecture, 8, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		writeWeights(memory, base, header, weights)
		const [delta, attention] = [weights.blocks[1], weights.blocks[3]]
		if (delta?.mixer !== 'delta' || attention?.mixer !== 'attention') {
			throw new Error('The hybrid base lays out another block pattern.')
		}
		const places: ReadonlyArray<readonly [name: string, offset: number | undefined]> = [
			['token_embd.weight', weights.embedding.offset],
			['blk.1.attn_norm.weight', delta.delta],
			['blk.1.attn_qkv.weight', delta.projection[0]?.offset],
			['blk.1.attn_gate.weight', (delta.projection[0]?.offset ?? 0) + 4 * 32 * 64],
			['blk.1.ssm_beta.weight', (delta.projection[0]?.offset ?? 0) + 4 * 32 * 96],
			['blk.1.ssm_alpha.weight', (delta.projection[0]?.offset ?? 0) + 4 * 32 * 100],
			['blk.1.ssm_conv1d.weight', delta.taps],
			['blk.1.ssm_dt.bias', delta.bias],
			['blk.1.ssm_a', delta.decay],
			['blk.1.ssm_norm.weight', delta.norm],
			['blk.1.ssm_out.weight', delta.output.offset],
			['blk.1.post_attention_norm.weight', delta.feedforward],
			['blk.1.ffn_gate.weight', delta.gate[0]?.offset],
			['blk.1.ffn_up.weight', (delta.gate[0]?.offset ?? 0) + 4 * 32 * 64],
			['blk.1.ffn_down.weight', delta.down.offset],
			['blk.3.attn_norm.weight', attention.attention],
			['blk.3.attn_q.weight', attention.projection[0]?.offset],
			['blk.3.attn_k.weight', (attention.projection[0]?.offset ?? 0) + 4 * 32 * 128],
			['blk.3.attn_v.weight', (attention.projection[0]?.offset ?? 0) + 4 * 32 * 160],
			['blk.3.attn_q_norm.weight', attention.query],
			['blk.3.attn_k_norm.weight', attention.key],
			['blk.3.attn_output.weight', attention.output.offset],
			['blk.3.post_attention_norm.weight', attention.feedforward],
			['blk.3.ffn_gate.weight', attention.gate[0]?.offset],
			['blk.3.ffn_up.weight', (attention.gate[0]?.offset ?? 0) + 4 * 32 * 64],
			['blk.3.ffn_down.weight', attention.down.offset],
			['output_norm.weight', weights.norm],
		]
		for (const [name, offset] of places) {
			const tensor = requireValue(
				header.tensors.find((entry) => entry.name === name),
				name,
			)
			const start = header.offset + tensor.offset
			const length = computeTensorBytes(tensor)
			expect([
				name,
				new Uint8Array(memory.buffer).slice(requireValue(offset), requireValue(offset) + length),
			]).toStrictEqual([name, base.slice(start, start + length)])
		}
		const runs = collectBlockRuns(delta)
		expect([...runs.keys()].toSorted()).toStrictEqual(
			[...new Set(Object.values(BLOCK_TENSORS.qwen35.delta))].toSorted(),
		)
		expect(runs.get('gate')).toBe(delta.gate)
		expect(runs.get('taps')).toStrictEqual([{ offset: delta.taps, format: 'F32', rows: 1 }])
		expect([...collectBlockRuns(attention).keys()].toSorted()).toStrictEqual(
			[...new Set(Object.values(BLOCK_TENSORS.qwen35.attention))].toSorted(),
		)
	})

	it('turns only the rotary width, over the base its own width divides, apart from the head', () => {
		const table = computeRotaryTable(QWEN35_ARCHITECTURE, 3)
		expect(table).toHaveLength(3 * 64)
		for (const [position, pair] of [
			[1, 0],
			[2, 1],
			[2, 31],
		] as const) {
			const angle = position * 10_000_000 ** -(pair / 32)
			const slot = 2 * (position * 32 + pair)
			expect(Math.abs((table[slot] ?? 0) - Math.cos(angle))).toBeLessThan(1e-12)
			expect(Math.abs((table[slot + 1] ?? 0) - Math.sin(angle))).toBeLessThan(1e-12)
		}
	})

	it('derives every region but the weights from the shape and the limit, the quantized region holding 4 * limit * the widest input', () => {
		for (const architecture of [TINY_ARCHITECTURE, SMOLLM_ARCHITECTURE, TEST_ARCHITECTURE]) {
			for (const limit of [1, 16, 128]) {
				const layout = computeMemoryLayout(architecture, limit)
				const widest = Math.max(architecture.dimension, architecture.width)
				expect(layout.logits).toBe(layout.product + limit * architecture.width)
				const span = limit * architecture.groups * architecture.head
				expect(layout.blocks[1]).toStrictEqual({
					mixer: 'attention',
					keys: 2 * span,
					values: 3 * span,
				})
				expect(layout.gates).toBe(layout.logits + architecture.vocabulary)
				expect(4 * (layout.activations + layout.gates)).toBeLessThanOrEqual(layout.quantized)
				expect(layout.weights - layout.quantized).toBe(
					4 * alignOffset(limit * widest, MEMORY_ALIGNMENT),
				)
				expect(4 * computeMemoryLength(architecture, limit)).toBe(layout.weights)
			}
		}
		const layout = computeMemoryLayout(TINY_ARCHITECTURE, 16)
		const pages = Math.ceil(layout.weights / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		expect(() =>
			checkContext({
				memory,
				strict: true,
				architecture: TINY_ARCHITECTURE,
				limit: 16,
			}),
		).not.toThrow()
		const malformed = { ...TINY_ARCHITECTURE, layers: 4_000_000_000 }
		expect(4 * computeMemoryLength(malformed, 1)).toBeGreaterThan(KERNEL_PAGES * MEMORY_PAGE)
		expect(Number.isSafeInteger(computeMemoryLength(malformed, 1))).toBe(true)
	})

	it('keeps each matrix in its file format from the weights byte, one run per format of a fused matrix, each on a 64-byte boundary', () => {
		const tensors = buildLayoutTensors(LAYOUT_ARCHITECTURE, LAYOUT_FORMATS)
		const weights = computeWeightLayout(LAYOUT_ARCHITECTURE, 16, tensors)
		const start = computeMemoryLayout(LAYOUT_ARCHITECTURE, 16).weights
		expect(weights.embedding).toStrictEqual({
			offset: start,
			format: 'Q8_0',
			rows: 8,
		})
		const blocks = weights.blocks.filter((entry) => entry.mixer === 'attention')
		expect(blocks).toHaveLength(2)
		const block = requireValue(blocks[0], 'block 0')
		expect(block.attention).toBe(start + 2176)
		expect(block.projection.map((run) => [run.format, run.rows])).toStrictEqual([
			['Q8_0', 384],
			['Q5_0', 128],
		])
		expect(block.gate.map((run) => [run.format, run.rows])).toStrictEqual([['Q4_K', 1024]])
		expect([block.output.format, block.down.format]).toStrictEqual(['Q6_K', 'F32'])
		const [first, second] = block.projection
		expect((second?.offset ?? 0) - (first?.offset ?? 0)).toBe(104_448)
		expect(block.output.offset - (second?.offset ?? 0)).toBe(22_528)
		expect(block.feedforward - block.output.offset).toBe(53_760)
		expect(block.down.offset - (block.gate[0]?.offset ?? 0)).toBe(1024 * 144)
		expect(weights.blocks[1]?.projection.map((run) => run.format)).toStrictEqual(['Q8_0'])
		expect(weights.length).toBe(weights.norm + 4 * 256)
		const offsets = [
			weights.embedding.offset,
			...blocks.flatMap((entry) => [
				entry.attention,
				...entry.projection.map((run) => run.offset),
				entry.output.offset,
				entry.feedforward,
				...entry.gate.map((run) => run.offset),
				entry.down.offset,
			]),
			weights.norm,
		]
		expect(offsets.every((offset) => offset % 64 === 0)).toBe(true)
		expect(offsets.toSorted((left, right) => left - right)).toStrictEqual(offsets)
	})

	it('rounds each run up to a 64-byte boundary, as literals, over a shape whose runs are not multiples of 64 bytes', () => {
		// A head of 3 (768 over 256 query heads) makes the fused query and key run 771 rows of 816 bytes
		// (629,136, which 64 does not divide) and the value run 3 rows of 528 bytes (1,584, likewise).
		const shape: Architecture = {
			...LAYOUT_ARCHITECTURE,
			dimension: 768,
			layers: 1,
			queries: 256,
			groups: 1,
			head: 3,
			rotary: 2,
			width: 768,
		}
		const weights = computeWeightLayout(shape, 16, buildLayoutTensors(shape, LAYOUT_FORMATS))
		const start = computeMemoryLayout(shape, 16).weights
		const block = requireValue(
			weights.blocks.filter((entry) => entry.mixer === 'attention')[0],
			'block 0',
		)
		expect(start % 64).toBe(0)
		expect(block.projection.map((run) => [run.format, run.rows])).toStrictEqual([
			['Q8_0', 771],
			['Q5_0', 3],
		])
		expect(
			[
				weights.embedding.offset,
				block.attention,
				...block.projection.map((run) => run.offset),
				block.output.offset,
				block.feedforward,
				...block.gate.map((run) => run.offset),
				block.down.offset,
				weights.norm,
				weights.length,
			].map((offset) => offset - start),
		).toStrictEqual([
			0, 6528, 9600, 638_784, 640_384, 1_124_224, 1_127_296, 1_790_848, 4_150_144, 4_153_216,
		])
	})

	it('counts the memory past 4 GiB in bytes for a shape whose weights pass it, and refuses a missing tensor or other extents with FORMAT', () => {
		const tensors = buildLayoutTensors(LAYOUT_ARCHITECTURE, LAYOUT_FORMATS)
		expect(computeWeightLayout(LAYOUT_ARCHITECTURE, 2 ** 21, tensors).length).toBeGreaterThan(
			KERNEL_PAGES * MEMORY_PAGE,
		)
		expect(
			captureError(() =>
				computeWeightLayout(
					LAYOUT_ARCHITECTURE,
					16,
					tensors.filter((tensor) => tensor.name !== 'blk.1.ffn_up.weight'),
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'blk.1.ffn_up.weight' },
		})
		expect(
			captureError(() =>
				computeWeightLayout(
					LAYOUT_ARCHITECTURE,
					16,
					tensors.map((tensor) =>
						tensor.name === 'output_norm.weight' ? { ...tensor, dimensions: [255] } : tensor,
					),
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'output_norm.weight' },
		})
	})

	it('tabulates the cosine and the sine of each position and pair', () => {
		const table = computeRotaryTable(TINY_ARCHITECTURE, 16)
		expect(table).toHaveLength(16 * 4)
		expect(Array.from(table.subarray(0, 4))).toStrictEqual([1, 0, 1, 0])
		expect(Math.abs((table[2 * (3 * 2 + 1)] ?? 0) - Math.cos(3 * 10_000 ** -0.5))).toBeLessThan(
			1e-15,
		)
		expect(Math.abs((table[2 * (3 * 2 + 1) + 1] ?? 0) - Math.sin(3 * 10_000 ** -0.5))).toBeLessThan(
			1e-15,
		)
		expect(Math.abs((table[2 * (5 * 2)] ?? 0) - Math.cos(5))).toBeLessThan(1e-15)
	})

	it('reads a named tensor of the expected extents, and refuses a missing one or other extents with FORMAT', () => {
		const base = buildTinyBase()
		const header = readGGUFHeader(base)
		const norm = readNamedTensor(base, header, 'output_norm.weight', [16])
		expect(norm).toHaveLength(16)
		expect(norm.every((value) => value >= 0.75 && value <= 1.25)).toBe(true)
		expect(
			captureError(() => readNamedTensor(base, header, 'output.weight', [16, 264])),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'output.weight' },
		})
		expect(
			captureError(() => readNamedTensor(base, header, 'output_norm.weight', [8])),
		).toMatchObject({
			code: 'FORMAT',
		})
	})

	it('keeps the mixed fixture resident in its formats, reads a Q8_0 embedding row decoded, and refuses a copied block whose scale is not finite', () => {
		const { compressed } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const architecture = readArchitecture(header.metadata)
		const weights = computeWeightLayout(architecture, 4, header.tensors)
		const [first, second] = weights.blocks
		expect(weights.embedding.format).toBe('Q8_0')
		expect(first?.projection.map((run) => run.format)).toStrictEqual(['Q4_K', 'Q5_0', 'Q6_K'])
		expect(second?.projection.map((run) => run.format)).toStrictEqual(['Q6_K', 'Q8_0', 'Q4_K'])
		expect(second?.gate.map((run) => [run.format, run.rows])).toStrictEqual([
			['Q8_0', 256],
			['F32', 256],
		])
		expect(second?.down.format).toBe('BF16')
		// The same tensors named F32 place the down matrix over 4 bytes a weight instead of 2.
		const widened = computeWeightLayout(
			architecture,
			4,
			header.tensors.map((tensor): GGUFTensor =>
				tensor.format === 'BF16' ? { ...tensor, format: 'F32' } : tensor,
			),
		)
		const down = requireValue(second, 'the second block').down.offset
		expect(weights.norm - down).toBe(256 * 256 * 2)
		expect(widened.norm - (widened.blocks[1]?.down.offset ?? Number.NaN)).toBe(256 * 256 * 4)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		writeWeights(memory, compressed, header, weights)
		const stored = requireValue(
			header.tensors.find((entry) => entry.name === 'blk.1.ffn_down.weight'),
			'the down tensor',
		)
		expect(
			matchesElements(
				new Uint8Array(memory.buffer, down, 256 * 256 * 2),
				compressed.subarray(
					header.offset + stored.offset,
					header.offset + stored.offset + 256 * 256 * 2,
				),
			),
		).toBe(true)
		const embedding = requireValue(
			buildCompressedWeights().values.get('model.embed_tokens.weight'),
			'the embedding values',
		)
		expect(readEmbeddingRow(memory, weights.embedding, 256, 7)).toStrictEqual(
			embedding.slice(7 * 256, 8 * 256),
		)
		const tensor = requireValue(
			header.tensors.find((entry) => entry.name === 'token_embd.weight'),
			'the embedding tensor',
		)
		const broken = Uint8Array.from(compressed)
		broken.set([0x00, 0x7c], header.offset + tensor.offset + 34)
		expect(captureError(() => writeWeights(memory, broken, header, weights))).toMatchObject({
			code: 'FORMAT',
			context: { format: 'Q8_0', offset: 34 },
		})
	})

	it('streams the mixed fixture and a tied qwen35 base into the memory and digest a whole load gives, whatever the length of a piece', async () => {
		for (const base of [buildCompressedBase().compressed, buildTinyBase()]) {
			const header = readGGUFHeader(base)
			const weights = computeWeightLayout(readArchitecture(header.metadata), 4, header.tensors)
			const pages = Math.ceil(weights.length / MEMORY_PAGE)
			const whole = new WebAssembly.Memory({ initial: pages, maximum: pages })
			writeWeights(whole, base, header, weights)
			const digest = await digestBytes(base)
			for (const length of [997, 65_536, base.length]) {
				const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
				const loaded: number[] = []
				const pieces = computePieces(0, base.length, length)
				expect(
					await streamWeights({
						source: new MemorySource(base),
						pieces,
						header,
						weights,
						memory,
						progress: (count) => loaded.push(count),
					}),
				).toBe(digest)
				expect(matchesElements(new Uint8Array(memory.buffer), new Uint8Array(whole.buffer))).toBe(
					true,
				)
				expect(loaded).toStrictEqual(pieces.map(([offset, size]) => offset + size))
			}
		}
	})

	it('stops a streamed load at its signal, and at a tensor two pieces share whose scale is not finite', async () => {
		const { compressed } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const weights = computeWeightLayout(readArchitecture(header.metadata), 4, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		const pieces = computePieces(0, compressed.length, 997)
		const controller = new AbortController()
		const loaded: number[] = []
		await expect(
			streamWeights({
				source: new MemorySource(compressed),
				pieces,
				header,
				weights,
				memory,
				signal: controller.signal,
				progress: (count) => {
					loaded.push(count)
					controller.abort()
				},
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(loaded).toStrictEqual([997])
		const tensor = requireValue(
			header.tensors.find((entry) => entry.name === 'token_embd.weight'),
			'the embedding tensor',
		)
		const broken = Uint8Array.from(compressed)
		broken.set([0x00, 0x7c], header.offset + tensor.offset + 34)
		await expect(
			streamWeights({ source: new MemorySource(broken), pieces, header, weights, memory }),
		).rejects.toMatchObject({ code: 'FORMAT', context: { format: 'Q8_0', offset: 34 } })
	})

	it('refuses to load a mixed file whose quantized matrix holds a non-finite scale, one matrix of each format', async () => {
		const { compressed } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const control = await createBackbone(new MemorySource(compressed), {
			executor: createSerialExecutor(),
			strict: true,
		})
		await control.destroy()
		for (const [format, at] of [
			['Q8_0', 0],
			['Q5_0', 0],
			['Q4_K', 2],
			['Q6_K', 208],
		] as const) {
			const tensor = requireValue(
				header.tensors.find((entry) => entry.format === format),
				`a ${format} tensor`,
			)
			const broken = Uint8Array.from(compressed)
			broken.set(
				[0x00, 0x7c],
				header.offset + tensor.offset + computeTensorBytes(tensor) - GGUF_BLOCKS[format].bytes + at,
			)
			await expect(
				createBackbone(new MemorySource(broken), {
					executor: createSerialExecutor(),
					strict: true,
				}),
			).rejects.toMatchObject({ code: 'FORMAT', context: { format } })
		}
	})

	it('writes the embedding, the value rows, the up rows, and the final gain where the weight layout places them', () => {
		const base = buildTinyBase()
		const header = readGGUFHeader(base)
		const weights = computeWeightLayout(TINY_ARCHITECTURE, 16, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		writeWeights(memory, base, header, weights)
		const embedding = readTinyTensor(buildTinyWeights(), 'model.embed_tokens.weight')
		expect(readEmbeddingRow(memory, weights.embedding, 16, 5)).toStrictEqual(
			embedding.slice(5 * 16, 6 * 16),
		)
		const block = requireValue(weights.blocks[1], 'block 1')
		const projection = requireValue(block.projection[0], 'the projection run')
		const gate = requireValue(block.gate[0], 'the gate run')
		for (const [name, offset, length] of [
			['token_embd.weight', weights.embedding.offset / 4, 264 * 16],
			['blk.1.attn_v.weight', projection.offset / 4 + (16 + 8) * 16, 8 * 16],
			['blk.1.ffn_up.weight', gate.offset / 4 + 24 * 16, 24 * 16],
			['blk.1.ffn_down.weight', block.down.offset / 4, 16 * 24],
			['output_norm.weight', weights.norm / 4, 16],
		] as const) {
			const tensor = requireValue(
				header.tensors.find((entry) => entry.name === name),
				name,
			)
			expect(Array.from(readRegion(memory, offset, length))).toStrictEqual(
				Array.from(
					widenTensor(
						base.subarray(
							header.offset + tensor.offset,
							header.offset + tensor.offset + 4 * length,
						),
						tensor.format,
					),
				),
			)
		}
		expect(
			captureError(() =>
				writeWeights(
					memory,
					base,
					{
						...header,
						tensors: header.tensors.filter((tensor) => tensor.name !== 'blk.2.ffn_gate.weight'),
					},
					weights,
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'blk.2.ffn_gate.weight' },
		})
	})

	it('refuses a forward outside the limit, the vocabulary, or the blocks with ARGUMENT', () => {
		expect(() => checkForward([0, 263], 3, TINY_ARCHITECTURE, 2)).not.toThrow()
		for (const [tokens, depth, limit] of [
			[[], 1, 2],
			[[1, 2, 3], 1, 2],
			[[264], 1, 2],
			[[-1], 1, 2],
			[[0.5], 1, 2],
			[[Number.NaN], 1, 2],
			[[1], 0, 2],
			[[1], 4, 2],
			[[1], 2.5, 2],
		] as const) {
			expect(
				captureError(() => checkForward(tokens, depth, TINY_ARCHITECTURE, limit)),
			).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('digests bytes as lowercase SHA-256 hexadecimal', async () => {
		expect(await digestBytes(new TextEncoder().encode('abc'))).toBe(
			'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
		)
		expect(await digestBytes(new Uint8Array(0))).toBe(
			'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
		)
	})

	it('yields a task: a chain of 1000 microtasks queued before it drains before it resolves', async () => {
		const steps: number[] = []
		void Array.from({ length: 1000 }, (_, index) => index).reduce<Promise<void>>(
			(chain, index) =>
				chain.then(() => {
					steps.push(index)
				}),
			Promise.resolve(),
		)
		const microtask = Promise.resolve().then(() => steps.length)
		const task = yieldTurn().then(() => steps.length)
		expect(await microtask).toBeLessThan(1000)
		expect(await task).toBe(1000)
	})

	// The proof is an ordering, not a duration, so suite load cannot flip it. A host runs timers of
	// equal delay in the order they were armed, so a setTimeout(0) yield never resolves before a
	// setTimeout(0) armed ahead of it: that control reads 0 in every window. A message is delivered in
	// the poll phase, which runs before the loop's next timer phase, so yieldTurn resolves first in
	// any window armed from a timer callback, which every window after the first is.
	it('yields without a timer: yields resolve before a setTimeout(0) armed ahead of them, and setTimeout(0) yields never do', async () => {
		const windows = Array.from({ length: 17 })
		const yielded: number[] = []
		const timed: number[] = []
		for (const _ of windows) {
			yielded.push(await countYieldsBeforeTimer(yieldTurn, 1000))
			timed.push(await countYieldsBeforeTimer(() => waitForDelay(0), 1000))
		}
		expect(yielded.some((count) => count > 0)).toBe(true)
		expect(timed).toStrictEqual(windows.map(() => 0))
	})
})

describe('computeSharedPrefix', () => {
	it('counts the leading tokens two sequences share, in either order, without changing them', () => {
		const cached = Object.freeze([1, 4093, 198, 504])
		for (const [other, shared] of [
			[[1, 4093, 198, 504], 4],
			[[1, 4093, 198, 504, 77], 4],
			[[1, 4093], 2],
			[[1, 4093, 32], 2],
			[[2, 4093, 198, 504], 0],
			[[], 0],
		] as const) {
			expect(computeSharedPrefix(cached, other)).toBe(shared)
			expect(computeSharedPrefix(other, cached)).toBe(shared)
		}
		expect(computeSharedPrefix([], [])).toBe(0)
		expect(cached).toStrictEqual([1, 4093, 198, 504])
	})

	it('counts an image as shared by its digest and grid, and stops at the first image that differs', async () => {
		const image = await buildSequenceImage(2, 2, 4, 1)
		const other = await buildSequenceImage(2, 2, 4, 2)
		expect(computeSharedPrefix([1, image, 2, 3], [1, image, 2])).toBe(3)
		expect(computeSharedPrefix([1, image, 2], [1, other, 2])).toBe(1)
	})
})

describe('matchesOutOfVocabulary', () => {
	it('matches a value that is no safe integer from 0 to below the vocabulary size', () => {
		for (const token of [0, 1, 263]) expect(matchesOutOfVocabulary(token, 264)).toBe(false)
		for (const token of [264, -1, 0.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53]) {
			expect(matchesOutOfVocabulary(token, 264)).toBe(true)
		}
		expect(matchesOutOfVocabulary(-0, 264)).toBe(false)
		expect(matchesOutOfVocabulary(0, 0)).toBe(true)
		expect(matchesOutOfVocabulary(7, Number.NaN)).toBe(false)
	})
})

describe('checkGeneration', () => {
	it('admits a prompt filling 1 to limit - 1 cache rows of ids and images, with or without a positive integer cap', async () => {
		const image = await buildSequenceImage(2, 2, TINY_ARCHITECTURE.dimension, 1)
		for (const [tokens, options] of [
			[[0], {}],
			[[1, 2, 263], { limit: 1 }],
			[Array.from({ length: 11 }, () => 263), { limit: Number.MAX_SAFE_INTEGER }],
			[[1, image, 2, 3, 4, 5, 6], {}],
		] as const) {
			expect(checkGeneration(tokens, options, TINY_ARCHITECTURE, 12)).toBeUndefined()
		}
	})

	it('refuses with ARGUMENT, naming every fault of the prompt and the cap in one refusal', async () => {
		const image = await buildSequenceImage(2, 2, TINY_ARCHITECTURE.dimension, 1)
		for (const [tokens, options, context] of [
			[[], {}, { rows: 0 }],
			[Array.from({ length: 12 }, () => 1), {}, { rows: 12 }],
			[[1, image, 2, 3, 4, 5, 6, 7, 8], {}, { rows: 12 }],
			[[1, 264], {}, { index: 1 }],
			[[image, 264], {}, { index: 1 }],
			[[Number.NaN], {}, { index: 0 }],
			[[1], { limit: 0 }, { limit: 0 }],
			[[1], { limit: 2.5 }, { limit: 2.5 }],
		] as const) {
			expect(
				captureError(() => checkGeneration(tokens, options, TINY_ARCHITECTURE, 12)),
			).toMatchObject({ code: 'ARGUMENT', context })
		}
		const error = captureError(() =>
			checkGeneration([-1], { limit: Number.NaN }, TINY_ARCHITECTURE, 1),
		)
		expect(error).toMatchObject({
			code: 'ARGUMENT',
			context: { rows: 1, index: 0, limit: Number.NaN },
			message:
				'A generation refuses its input: its prompt fills 1 cache rows, not 1 to 0; entry 0 of its prompt is no id of the 264-token vocabulary; its limit is NaN, not a positive integer.',
		})
		expect(
			captureError(() =>
				invokeUnchecked(undefined, checkGeneration, [[1], { limit: '8' }, TINY_ARCHITECTURE, 12]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { limit: '8' },
			message:
				'A generation refuses its input: its limit is of type string, not a positive integer.',
		})
	})

	it.each([[0], [4], [40], [[]], [[0]], [[4, 9]], [[9, 4, 4, 0, 40]]])(
		'admits a prefix of %j, a non-negative integer or a list of them',
		(prefix) => {
			expect(checkGeneration([1, 2, 3], { prefix }, TINY_ARCHITECTURE, 12)).toBeUndefined()
		},
	)

	it.each([
		[-1, 'its prefix is -1, not a non-negative integer or a list of them'],
		[1.5, 'its prefix is 1.5, not a non-negative integer or a list of them'],
		[Number.NaN, 'its prefix is NaN, not a non-negative integer or a list of them'],
		[[4, -1], 'entry 1 of its prefix is -1, not a non-negative integer'],
		[[1.5], 'entry 0 of its prefix is 1.5, not a non-negative integer'],
		[[Number.NaN], 'entry 0 of its prefix is NaN, not a non-negative integer'],
		[
			[2, 4, Number.POSITIVE_INFINITY],
			'entry 2 of its prefix is Infinity, not a non-negative integer',
		],
	] as const)(
		'refuses a prefix of %j with ARGUMENT, the option as its context, and a message that names the fault',
		(prefix, fault) => {
			expect(
				captureError(() => checkGeneration([1, 2, 3], { prefix }, TINY_ARCHITECTURE, 12)),
			).toMatchObject({
				code: 'ARGUMENT',
				context: { prefix },
				message: `A generation refuses its input: ${fault}.`,
			})
		},
	)

	it('refuses a prefix that is neither a number nor a list, and a list entry that is no number, naming its type', () => {
		expect(
			captureError(() =>
				invokeUnchecked(undefined, checkGeneration, [[1], { prefix: '8' }, TINY_ARCHITECTURE, 12]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { prefix: '8' },
			message:
				'A generation refuses its input: its prefix is of type string, not a non-negative integer or a list of them.',
		})
		expect(
			captureError(() =>
				invokeUnchecked(undefined, checkGeneration, [
					[1],
					{ prefix: [2, '8'] },
					TINY_ARCHITECTURE,
					12,
				]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { prefix: [2, '8'] },
			message:
				'A generation refuses its input: entry 1 of its prefix is of type string, not a non-negative integer.',
		})
	})
})

describe('readDrafterArchitecture', () => {
	it("reads a draft file's block as a decoder of one attention block, with the base's shape", () => {
		const { delta: _delta, ...shape } = TINY_HYBRID_ARCHITECTURE
		expect(readDrafterArchitecture(readGGUFHeader(buildTinyDrafterFile()).metadata)).toStrictEqual({
			...shape,
			layers: 1,
		})
	})

	it('refuses a file of no prediction block with FORMAT', () => {
		expect(
			captureError(() => readDrafterArchitecture(readGGUFHeader(buildTinyHybridBase()).metadata)),
		).toMatchObject({ code: 'FORMAT', context: { family: 'qwen35' } })
	})
})

describe('mapDrafterTensors', () => {
	it('moves the draft block to block 0 and its shared head gain to the final gain, dropping the file final gain', () => {
		const tensors = readGGUFHeader(buildTinyDrafterFile()).tensors
		const mapped = mapDrafterTensors(tensors)
		const names = mapped.map((tensor) => tensor.name)
		expect(names).toContain(DRAFTER_TENSORS.projection)
		expect(names).toContain('blk.0.attn_q.weight')
		expect(names.filter((name) => name === 'output_norm.weight')).toHaveLength(1)
		expect(names.some((name) => name.startsWith('blk.4.'))).toBe(false)
		const shared = tensors.find((tensor) => tensor.name === 'blk.4.nextn.shared_head_norm.weight')
		expect(mapped.find((tensor) => tensor.name === 'output_norm.weight')?.offset).toBe(
			shared?.offset,
		)
		expect(mapped).toHaveLength(tensors.length - 1)
	})

	it('refuses tensors with no joining matrix, or a tensor under another block, with FORMAT', () => {
		const tensors = readGGUFHeader(buildTinyDrafterFile()).tensors
		const lacking = tensors.filter((tensor) => !tensor.name.endsWith(DRAFTER_TENSORS.block))
		const stray = [
			...tensors,
			{
				...tensors[2],
				name: 'blk.3.attn_k.weight',
				offset: 0,
				dimensions: [1],
				format: 'F32' as const,
			},
		]
		for (const records of [lacking, stray, readGGUFHeader(buildTinyHybridBase()).tensors]) {
			expect(captureError(() => mapDrafterTensors(records))).toMatchObject({ code: 'FORMAT' })
		}
	})
})

describe('extractDrafterTensors', () => {
	it('extracts inline blk.<layers> tensors, renames shared_head_norm to output_norm, and drops backbone tensors', () => {
		const bundle = buildTinyInlineDrafterBundle()
		const header = readGGUFHeader(bundle.combined)
		const fullArchitecture = readArchitecture(header.metadata)
		expect(fullArchitecture.layers).toBe(4)
		expect(fullArchitecture.predictors).toBe(1)
		expect(readDrafterArchitecture(header.metadata).predictors).toBeUndefined()
		expect(readArchitecture(readGGUFHeader(bundle.base).metadata).predictors).toBeUndefined()

		const extracted = extractDrafterTensors(header.tensors, fullArchitecture.layers)
		expect(extracted).toHaveLength(15)
		expect(extracted.some((tensor) => tensor.name === 'token_embd.weight')).toBe(false)
		expect(extracted.some((tensor) => tensor.name.startsWith('blk.4.'))).toBe(false)
		expect(extracted.some((tensor) => tensor.name === DRAFTER_TENSORS.projection)).toBe(true)
		const sharedNorm = header.tensors.find(
			(tensor) => tensor.name === 'blk.4.nextn.shared_head_norm.weight',
		)
		const backboneNorm = header.tensors.find((tensor) => tensor.name === 'output_norm.weight')
		const mappedNorm = extracted.find((tensor) => tensor.name === 'output_norm.weight')
		expect(mappedNorm?.offset).toBe(sharedNorm?.offset)
		expect(mappedNorm?.offset).not.toBe(backboneNorm?.offset)
	})

	it('extracts GGUF-suffixed mtp.* tensors and refuses invalid layers or blocks past layers', () => {
		const header = readGGUFHeader(buildTinyInlineDrafterBundle().combined)
		const mtpTensors = header.tensors.map((tensor) =>
			tensor.name.startsWith('blk.4.')
				? {
						...tensor,
						name: `mtp.${tensor.name.slice('blk.4.'.length)}`,
					}
				: tensor,
		)
		const extracted = extractDrafterTensors(mtpTensors, 4)
		expect(extracted).toHaveLength(15)
		expect(extracted.some((tensor) => tensor.name === 'output_norm.weight')).toBe(true)
		expect(extracted.some((tensor) => tensor.name === DRAFTER_TENSORS.projection)).toBe(true)

		expect(captureError(() => extractDrafterTensors(header.tensors, 0))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => extractDrafterTensors(header.tensors, 3))).toMatchObject({
			code: 'FORMAT',
		})
		const pastLayer: readonly GGUFTensor[] = [
			...header.tensors,
			{
				name: 'blk.5.attn_norm.weight',
				dimensions: [32],
				format: 'F32',
				offset: 0,
			},
		]
		expect(captureError(() => extractDrafterTensors(pastLayer, 4))).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('writeDrafterSlices', () => {
	it('reads only the 15 inline predictor slices and omits token_embd.weight from the shared layout', async () => {
		const bundle = buildTinyInlineDrafterBundle()
		const header = readGGUFHeader(bundle.combined)
		const architecture = readDrafterArchitecture(header.metadata)
		const sharedLayout = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors, {
			layers: 4,
			shared: true,
		})
		const fullLayout = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors, {
			layers: 4,
			shared: false,
		})
		expect(sharedLayout.embedding.rows).toBe(0)
		expect(fullLayout.length - sharedLayout.length).toBe(
			alignOffset(bundle.tokenEmbeddingBytes, 64),
		)

		const extracted = extractDrafterTensors(header.tensors, 4)
		const tracked = createTrackingSource(bundle.combined)
		const pages = Math.ceil(sharedLayout.length / 65_536)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		const digest = await writeDrafterSlices(memory, tracked.source, header, sharedLayout, extracted)
		expect(digest).toMatch(/^[0-9a-f]{64}$/u)
		expect(tracked.reads).toHaveLength(15)
		const embd = header.tensors.find((tensor) => tensor.name === 'token_embd.weight')
		const embdStart = header.offset + (embd?.offset ?? 0)
		const embdEnd = embdStart + bundle.tokenEmbeddingBytes
		expect(
			tracked.reads.every(([start, length]) => start + length <= embdStart || start >= embdEnd),
		).toBe(true)

		await expect(
			writeDrafterSlices(
				memory,
				tracked.source,
				header,
				sharedLayout,
				extracted,
				AbortSignal.abort(new Error('stop')),
			),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('readSharedEmbedding and writeSharedEmbedding', () => {
	it('binds one SharedEmbedding per owner and refuses duplicate registration with ARGUMENT', () => {
		const owner = {}
		expect(readSharedEmbedding(owner)).toBeUndefined()
		writeSharedEmbedding(owner, {
			embedding: { offset: 256, format: 'Q8_0', rows: 16 },
			check: () => undefined,
		})
		const stored = readSharedEmbedding(owner)
		expect(stored?.embedding).toStrictEqual({
			offset: 256,
			format: 'Q8_0',
			rows: 16,
		})
		expect(
			captureError(() =>
				writeSharedEmbedding(owner, {
					embedding: { offset: 256, format: 'Q8_0', rows: 16 },
					check: () => undefined,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('computeDrafterLayout', () => {
	it("places one block's weights after the regions, then the two joining gains and the joining matrix on 64-byte boundaries", () => {
		const header = readGGUFHeader(buildTinyDrafterFile())
		const architecture = readDrafterArchitecture(header.metadata)
		const layout = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors)
		const decoder = computeWeightLayout(
			architecture,
			TINY_HYBRID_LIMIT,
			mapDrafterTensors(header.tensors),
		)
		const { dimension } = architecture
		expect(layout.blocks).toStrictEqual(decoder.blocks)
		expect(layout.token).toBe(decoder.length)
		expect(layout.state).toBe(decoder.length + 4 * dimension)
		expect(layout.projection).toStrictEqual({
			offset: decoder.length + 8 * dimension,
			format: 'Q8_0',
			rows: dimension,
		})
		expect(layout.length).toBe(
			decoder.length + 8 * dimension + (2 * dimension * dimension * 34) / 32,
		)
		expect(
			[layout.token, layout.state, layout.projection.offset].every((at) => at % 64 === 0),
		).toBe(true)
	})

	it('keeps a BF16 joining matrix at 2 bytes a weight', () => {
		const header = readGGUFHeader(buildTinyDrafterFile())
		const architecture = readDrafterArchitecture(header.metadata)
		const tensors = header.tensors.map((tensor): GGUFTensor =>
			tensor.name.endsWith('nextn.eh_proj.weight') ? { ...tensor, format: 'BF16' } : tensor,
		)
		const layout = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, tensors)
		const { dimension } = architecture
		expect(layout.projection.format).toBe('BF16')
		expect(layout.length - layout.projection.offset).toBe(2 * dimension * dimension * 2)
	})

	it('refuses a joining tensor of other extents and a width below the dimension with FORMAT', () => {
		const header = readGGUFHeader(buildTinyDrafterFile())
		const architecture = readDrafterArchitecture(header.metadata)
		const bent = header.tensors.map((tensor) =>
			tensor.name.endsWith('nextn.hnorm.weight') ? { ...tensor, dimensions: [16] } : tensor,
		)
		expect(
			captureError(() => computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, bent)),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: DRAFTER_TENSORS.state },
		})
		expect(
			captureError(() =>
				computeDrafterLayout({ ...architecture, width: 16 }, TINY_HYBRID_LIMIT, header.tensors),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { width: 16, dimension: 32 },
		})
	})
})

describe('writeDrafterWeights', () => {
	it('writes the joining gains as the file holds them and the joining matrix as its stored blocks', () => {
		const bytes = buildTinyDrafterFile()
		const header = readGGUFHeader(bytes)
		const architecture = readDrafterArchitecture(header.metadata)
		const layout = computeDrafterLayout(architecture, TINY_HYBRID_LIMIT, header.tensors)
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(layout.length / 65_536),
		})
		writeDrafterWeights(memory, bytes, header, layout)
		const view = new Uint8Array(memory.buffer)
		for (const [suffix, offset] of [
			['nextn.enorm.weight', layout.token],
			['nextn.hnorm.weight', layout.state],
			['nextn.eh_proj.weight', layout.projection.offset],
			['nextn.shared_head_norm.weight', layout.norm],
		] as const) {
			const tensor = requireValue(header.tensors.find((entry) => entry.name === `blk.4.${suffix}`))
			const size = suffix === 'nextn.eh_proj.weight' ? (64 * 32 * 34) / 32 : 4 * 32
			const stored = bytes.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + size,
			)
			expect(Array.from(view.subarray(offset, offset + size))).toStrictEqual(Array.from(stored))
		}
	})
})

describe('checkDrafterBinding', () => {
	it('admits a draft shape of the backbone vocabulary and dimension, whatever its depth', () => {
		expect(
			checkDrafterBinding({ ...TINY_HYBRID_ARCHITECTURE, layers: 1 }, TINY_HYBRID_ARCHITECTURE),
		).toBeUndefined()
	})

	it('refuses another vocabulary or dimension with BINDING, naming both counts of each', () => {
		expect(
			captureError(() =>
				checkDrafterBinding(
					{
						...TINY_HYBRID_ARCHITECTURE,
						vocabulary: 266,
						dimension: 16,
					},
					TINY_HYBRID_ARCHITECTURE,
				),
			),
		).toMatchObject({
			code: 'BINDING',
			context: { vocabulary: [266, 264], dimension: [16, 32] },
			message:
				"A draft file does not fit its backbone: its vocabulary is 266, the backbone's 264; its dimension is 16, the backbone's 32.",
		})
	})
})

describe('computeDrafterPrefix', () => {
	it('counts the leading rows whose token and paired state bytes both match', () => {
		const [one, two, three] = buildDrafterStates(3, 4, 1)
		const copy = Float32Array.from(one ?? [])
		const other = Float32Array.of(0, 0, 0, 0)
		const states = [one ?? other, two ?? other]
		for (const [tokens, paired, fed, cached, count] of [
			[[7, 8, 9], states, [7, 8, 9], states, 3],
			[[7, 8, 9], states, [7, 8], [one ?? other], 2],
			[[7, 8, 9], [copy, two ?? other], [7, 8, 9], states, 3],
			[[7, 8, 9], [other, two ?? other], [7, 8, 9], states, 1],
			[[7, 5, 9], states, [7, 8, 9], states, 1],
			[[6], [], [7], [], 0],
			[[7], [], [7, 8, 9], states, 1],
			[[7, 8, 9], [one ?? other, three ?? other], [7, 8, 9], states, 2],
			[[], [], [], [], 0],
		] as const) {
			expect(computeDrafterPrefix(tokens, paired, fed, cached)).toBe(count)
		}
	})
})

describe('sumDrafterResults', () => {
	it('sums each count over the steps, and gives zeros for none', () => {
		expect(
			sumDrafterResults([
				{ accepted: 1, generated: 2 },
				{ accepted: 2, generated: 2 },
				{ accepted: 0, generated: 1 },
			]),
		).toStrictEqual({ accepted: 3, generated: 5 })
		expect(sumDrafterResults([])).toStrictEqual({
			accepted: 0,
			generated: 0,
		})
	})
})

describe('computeStopHoldback', () => {
	it('counts the longest tail that is a proper prefix of a stop string, and 0 for none', () => {
		for (const [text, stops, held] of [
			['Your refund is on its way.\nUs', ['\nUser:'], 3],
			['Your refund is on its way.\n', ['\nUser:', '\n\n'], 1],
			['Done.', ['\nUser:'], 0],
			['Done.\nUser:', ['\nUser:'], 0],
			['ab', ['b', 'abc'], 2],
			['xa', ['ab', 'aab'], 1],
			['café é', ['été'], 1],
			['', ['\nUser:'], 0],
			['abc', [], 0],
		] as const) {
			expect(computeStopHoldback(text, stops)).toBe(held)
		}
	})

	it('matches brute-force tail prefix matching across seeded overlaps, repeated chars, and UTF-16 surrogates', () => {
		const alphabet = ['a', 'b', 'é', '\uD83D', '\uDE00', '<', '|', '>']
		const random = seededRandom(20261207)
		for (let trial = 0; trial < 80; trial += 1) {
			const text = Array.from(
				{ length: Math.floor(random() * 48) },
				() => alphabet[Math.floor(random() * alphabet.length)] ?? 'a',
			).join('')
			const stops = Array.from({ length: 1 + Math.floor(random() * 4) }, () =>
				Array.from(
					{ length: 1 + Math.floor(random() * 12) },
					() => alphabet[Math.floor(random() * alphabet.length)] ?? 'a',
				).join(''),
			)
			expect(computeStopHoldback(text, stops)).toBe(computeReferenceHoldback(text, stops))
		}
	})
})

describe('buildCompletion', () => {
	it.each(COMPLETION_CASES)(
		'emits deltas that join to the final text and never take text back, over every split of the bytes: $name',
		(entry) => {
			expect(buildCompletion(entry.bytes, entry.stops, 'end')).toStrictEqual(
				entry.reason === 'stop'
					? { text: entry.text, reason: 'stop' }
					: { text: entry.text, reason: 'end' },
			)
			const splits = splitCompletionBytes(entry.bytes)
			expect(splits).toHaveLength(2 ** (entry.bytes.length - 1))
			for (const chunks of splits) {
				const results = streamCompletion(chunks, entry.stops, 'end')
				const texts = results.map((result) => result.text)
				const deltas = texts.map((text, index) => text.slice((texts[index - 1] ?? '').length))
				expect(texts.every((text, index) => text.startsWith(texts[index - 1] ?? ''))).toBe(true)
				expect(deltas.join('')).toBe(entry.text)
				expect(results.at(-1)?.reason).toBe(entry.reason)
				expect(results.slice(0, -1).every((result) => result.reason === undefined)).toBe(true)
			}
		},
	)

	it('holds back a stop prefix until a later byte rules it out, and releases it when the generation ends', () => {
		const bytes = UTF8_ENCODER.encode('Hi\nUsage')
		const stops = ['\nUser:']
		expect(
			[3, 4, 5, 6, 7, 8].map((length) => buildCompletion(bytes.subarray(0, length), stops).text),
		).toStrictEqual(['Hi', 'Hi', 'Hi', 'Hi\nUsa', 'Hi\nUsag', 'Hi\nUsage'])
		expect(buildCompletion(bytes.subarray(0, 5), stops, 'limit')).toStrictEqual({
			text: 'Hi\nUs',
			reason: 'limit',
		})
	})

	it('holds back an unfinished character until its last byte arrives, and releases it as U+FFFD when the generation ends', () => {
		const bytes = UTF8_ENCODER.encode('café \u{1F389}')
		expect(
			[4, 5, 6, 7, 8, 9, 10].map((length) => buildCompletion(bytes.subarray(0, length), []).text),
		).toStrictEqual(['caf', 'café', 'café ', 'café ', 'café ', 'café ', 'café \u{1F389}'])
		expect(buildCompletion(bytes.subarray(0, 8), [], 'context')).toStrictEqual({
			text: `café ${String.fromCodePoint(0xfffd)}`,
			reason: 'context',
		})
	})

	it('ends at a stop with the reason stop whatever reason it is given, and passes the reason through otherwise', () => {
		const bytes = UTF8_ENCODER.encode('Done.\nUser: next')
		for (const reason of [undefined, 'end', 'limit', 'context'] as const) {
			expect(buildCompletion(bytes, ['\nUser:'], reason)).toStrictEqual({
				text: 'Done.',
				reason: 'stop',
			})
		}
		expect(buildCompletion(bytes, [], 'limit')).toStrictEqual({
			text: 'Done.\nUser: next',
			reason: 'limit',
		})
		expect(buildCompletion(bytes, [])).toStrictEqual({
			text: 'Done.\nUser: next',
		})
	})

	it('settles on the text the tokenizer decodes from the tokens a generation drew', () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
		const tokens = [30, 30, 45, 55, 34, 49, 45, 55, 3, 196]
		const bytes = joinBytes(tokens.map((token) => tokenizer.bytes(token)))
		for (const reason of ['end', 'limit', 'context'] as const) {
			expect(buildCompletion(bytes, [], reason)).toStrictEqual({
				text: tokenizer.decode(tokens),
				reason,
			})
		}
		expect(buildCompletion(bytes, []).text).toBe(tokenizer.decode(tokens.slice(0, -1)))
	})

	it('refuses an empty stop string and one that is not well-formed with ARGUMENT', () => {
		for (const [stops, index] of [
			[[''], 0],
			[['\nUser:', '\uD800'], 1],
		] as const) {
			expect(
				captureError(() => buildCompletion(UTF8_ENCODER.encode('Done.'), stops)),
			).toMatchObject({ code: 'ARGUMENT', context: { index } })
		}
		const stop = `${'a'.repeat(40)}b`
		expect(computeStopHoldback('a'.repeat(40), [stop])).toBe(40)
		expect(buildCompletion(UTF8_ENCODER.encode(`${'a'.repeat(120)}b`), [stop])).toStrictEqual({
			text: 'a'.repeat(80),
			reason: 'stop',
		})
		expect(computeStopHoldback('aaabaa', ['aabaaac'])).toBe(5)
		expect(buildCompletion(UTF8_ENCODER.encode('aaabaaac'), ['aabaaac'])).toStrictEqual({
			text: 'a',
			reason: 'stop',
		})
	})
})

describe('judge helpers', () => {
	it('renders a question as its canonical content', () => {
		expect(renderQuestion({ form: 'noul', instructions: 'Is a refund owed?' })).toBe(
			'{"criteria":{"false":null,"true":null},"form":"noul","instructions":"Is a refund owed?"}',
		)
		expect(renderQuestion({ form: 'choice', criteria: { b: null, a: 'x' } })).toBe(
			'{"criteria":[["b",null],["a","x"]],"form":"choice","instructions":null}',
		)
		expect(renderQuestion(JUDGE_QUESTIONS.score)).toBe(
			'{"criteria":["Cosmetic",null,"Blocking"],"form":"score","instructions":"How severe is the reported issue?"}',
		)
	})

	it('keeps the option order but not the member order of a JSON entry', () => {
		expect(renderQuestion({ form: 'noul', instructions: { b: 1, a: [2, 3] } })).toBe(
			renderQuestion({ form: 'noul', instructions: { a: [2, 3], b: 1 } }),
		)
		expect(renderQuestion({ form: 'choice', criteria: { a: null, b: null } })).not.toBe(
			renderQuestion({ form: 'choice', criteria: { b: null, a: null } }),
		)
		expect(renderQuestion({ form: 'noul' })).not.toBe(
			renderQuestion({ form: 'noul', criteria: { true: 'yes' } }),
		)
	})

	it('signs a question by the digest of its canonical content', async () => {
		const signature = await computeSignature(JUDGE_QUESTIONS.choice)
		expect(signature).toMatch(/^[0-9a-f]{64}$/)
		expect(signature).toBe(
			await digestBytes(new TextEncoder().encode(renderQuestion(JUDGE_QUESTIONS.choice))),
		)
		expect(await computeSignature({ ...JUDGE_QUESTIONS.choice })).toBe(signature)
		expect(
			await computeSignature({
				...JUDGE_QUESTIONS.choice,
				instructions: 'Which queue?',
			}),
		).not.toBe(signature)
	})

	it('admits a request as its state text and owned copies of its questions', () => {
		const question = {
			form: 'noul',
			instructions: 'Is a refund owed?',
		} as const
		const [state, questions] = admitJudgeRequest({
			state: 'Refund me',
			questions: { refund: question },
		})
		expect([state, questions]).toStrictEqual(['Refund me', [['refund', question]]])
		expect(questions[0]?.[1]).not.toBe(question)
		expect(
			admitJudgeRequest({
				state: { ticket: 7 },
				questions: JUDGE_QUESTIONS,
			})[0],
		).toBe('{"ticket":7}')
	})

	it('refuses a request with no question, a state that is no entry, or a malformed question with QUESTION', () => {
		const requests: readonly JudgeRequest[] = [
			{ state: 'Refund me', questions: {} },
			{ state: '', questions: JUDGE_QUESTIONS },
			{
				state: 'Refund me',
				questions: {
					lonely: { form: 'choice', criteria: { only: null } },
				},
			},
		]
		for (const request of requests) {
			const error = captureError(() => admitJudgeRequest(request))
			expect(isJudgeError(error)).toBe(true)
			expect(error).toMatchObject({ code: 'QUESTION' })
		}
	})

	it('matches a head whose labels are the question candidate keys in any order', () => {
		expect(matchesHeadLabels({ form: 'noul' }, ['false', 'true'])).toBe(true)
		expect(matchesHeadLabels(JUDGE_QUESTIONS.score, ['2', '0', '1'])).toBe(true)
		expect(matchesHeadLabels(JUDGE_QUESTIONS.score, ['low', 'middle', 'high'])).toBe(false)
		expect(matchesHeadLabels(JUDGE_QUESTIONS.choice, ['billing', 'bug'])).toBe(false)
		expect(matchesHeadLabels(JUDGE_QUESTIONS.choice, ['billing', 'bug', 'other', 'spam'])).toBe(
			false,
		)
	})

	it('builds each form of answer from a distribution in label order', () => {
		const choice = buildHeadAnswer(
			JUDGE_QUESTIONS.choice,
			['other', 'billing', 'bug'],
			[0.2, 0.5, 0.3],
		)
		expect(choice).toStrictEqual({
			form: 'choice',
			probabilities: { billing: 0.5, bug: 0.3, other: 0.2 },
		})
		expect(Object.keys(choice.form === 'choice' ? choice.probabilities : {})).toStrictEqual([
			'billing',
			'bug',
			'other',
		])
		expect(buildHeadAnswer(JUDGE_QUESTIONS.score, ['2', '0', '1'], [0.6, 0.1, 0.3])).toStrictEqual({
			form: 'score',
			probabilities: [0.1, 0.3, 0.6],
		})
		expect(buildHeadAnswer({ form: 'noul' }, ['false', 'true'], [0.2, 0.8])).toStrictEqual({
			form: 'noul',
			noul: 0.8,
		})
	})
})

describe('head file helpers', () => {
	it('builds a head file whose record and weights read back exactly, in aligned F32 tensors', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.choice, 'a'.repeat(64), 2, 7)
		const bytes = buildHeadGGUF(fixture.record, fixture.weights)
		const header = readGGUFHeader(bytes)
		expect(readHeadRecord(header.metadata)).toEqual(fixture.record)
		expect(
			header.tensors.map((tensor) => [tensor.name, tensor.format, tensor.offset % 32]),
		).toStrictEqual(Object.values(HEAD_TENSORS).map((name) => [name, 'F32', 0]))
		const weights = readHeadWeights(bytes, header, 3)
		expect(weights).toStrictEqual(fixture.weights)
		expect(captureError(() => readHeadWeights(bytes, header, 4))).toMatchObject({ code: 'FORMAT' })
	})

	it('refuses a record that fails its contract with RECORD, and weights that do not fit with ARGUMENT', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.noul, 'a'.repeat(64), 1, 3)
		expect(() => checkHeadWeights(fixture.weights, 2)).not.toThrow()
		expect(
			captureError(() => buildHeadGGUF({ ...fixture.record, labels: ['true'] }, fixture.weights)),
		).toMatchObject({ code: 'RECORD' })
		for (const weights of [
			{
				...fixture.weights,
				mean: new Float32Array(0),
				scale: new Float32Array(0),
			},
			{ ...fixture.weights, bias: Float32Array.of(0, 0, 0) },
			{
				...fixture.weights,
				scale: Float32Array.from(fixture.weights.scale, () => -1),
			},
			{
				...fixture.weights,
				matrix: Float32Array.from(fixture.weights.matrix, () => Infinity),
			},
		]) {
			expect(captureError(() => buildHeadGGUF(fixture.record, weights))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})
})

describe('buildChatMessages', () => {
	it('builds mapped message records with role and content', () => {
		expect(buildChatMessages(CHAT_TEMPLATE_MESSAGES)).toStrictEqual([
			new Map([
				['role', 'user'],
				['content', 'Hi'],
			]),
			new Map([
				['role', 'assistant'],
				['content', 'Hello!'],
			]),
			new Map([
				['role', 'user'],
				['content', 'Bye'],
			]),
		])
	})

	it('projects images, multimodal content parts, thinking, tool calls, and tool call ids', () => {
		const projected = buildChatMessages([
			{
				id: 'm1',
				role: 'user',
				content: 'Describe',
				images: ['img-1'],
				thinking: '',
			},
			{ id: 'm2', role: 'user', content: 'Only text', images: [] },
			{
				id: 'm3',
				role: 'assistant',
				content: '',
				thinking: 'Checking weather',
				calls: [
					{
						id: 'c1',
						name: 'weather',
						arguments: { city: 'Boston' },
					},
				],
			},
			{ id: 'm4', role: 'tool', content: '{"temp":20}', call: 'c1' },
			{
				id: 'm5',
				role: 'user',
				content: 'Mixed',
				images: ['a', 'b'],
			},
		])
		expect(projected).toStrictEqual([
			new Map<string, unknown>([
				['role', 'user'],
				[
					'content',
					[
						new Map([
							['type', 'image'],
							['image', 'img-1'],
						]),
						new Map([
							['type', 'text'],
							['text', 'Describe'],
						]),
					],
				],
				['reasoning_content', ''],
			]),
			new Map([
				['role', 'user'],
				['content', 'Only text'],
			]),
			new Map<string, unknown>([
				['role', 'assistant'],
				['content', ''],
				['reasoning_content', 'Checking weather'],
				[
					'tool_calls',
					[
						new Map<string, unknown>([
							['id', 'c1'],
							['type', 'function'],
							[
								'function',
								new Map<string, unknown>([
									['name', 'weather'],
									['arguments', new Map([['city', 'Boston']])],
								]),
							],
						]),
					],
				],
			]),
			new Map([
				['role', 'tool'],
				['content', '{"temp":20}'],
				['tool_call_id', 'c1'],
			]),
			new Map<string, unknown>([
				['role', 'user'],
				[
					'content',
					[
						new Map([
							['type', 'image'],
							['image', 'a'],
						]),
						new Map([
							['type', 'image'],
							['image', 'b'],
						]),
						new Map([
							['type', 'text'],
							['text', 'Mixed'],
						]),
					],
				],
			]),
		])
	})

	it('projects array content parts into normalized mappings', () => {
		const mixed = [
			{
				id: 'm1',
				role: 'user',
				content: [
					{ type: 'image_url', image_url: { url: 'x' } },
					{ type: 'text', text: 'See' },
				],
			},
		]
		expect(Reflect.apply(buildChatMessages, undefined, [mixed])).toStrictEqual([
			new Map<string, unknown>([
				['role', 'user'],
				[
					'content',
					[
						new Map<string, unknown>([
							['type', 'image_url'],
							['image_url', new Map([['url', 'x']])],
						]),
						new Map<string, unknown>([
							['type', 'text'],
							['text', 'See'],
						]),
					],
				],
			]),
		])
	})

	it('refuses non-array conversations and malformed message entries by index', () => {
		expect(captureError(() => Reflect.apply(buildChatMessages, undefined, ['Hi']))).toMatchObject({
			code: 'ARGUMENT',
		})
		for (const bad of [
			null,
			{ role: 'user' },
			{ role: 1, content: 'x' },
			{ role: 'user', content: 'x', images: [1] },
			{ role: 'user', content: [{ type: 'text' }], images: ['img'] },
			{ role: 'user', content: [123] },
			{ role: 'assistant', content: 'x', thinking: 7 },
			{ role: 'assistant', content: 'x', calls: 'bad' },
			{
				role: 'assistant',
				content: 'x',
				calls: [{ name: 'f', arguments: 'bad' }],
			},
			{ role: 'tool', content: 'x', call: 9 },
		]) {
			expect(
				captureError(() => Reflect.apply(buildChatMessages, undefined, [[bad]])),
			).toMatchObject({ code: 'ARGUMENT', context: { index: 0 } })
		}
	})
})

describe('resolveProviderSampler', () => {
	it("defaults each key to Ollama's temperature 0.8, top-k 40, and top-p 0.9 on its own, and leaves an absent seed absent", () => {
		expect(INFER_PROVIDER_SAMPLER).toStrictEqual({
			temperature: 0.8,
			topK: 40,
			topP: 0.9,
		})
		expect(resolveProviderSampler()).toStrictEqual({
			temperature: 0.8,
			topK: 40,
			topP: 0.9,
		})
		expect(resolveProviderSampler({})).toStrictEqual({
			temperature: 0.8,
			topK: 40,
			topP: 0.9,
		})
		expect(resolveProviderSampler({ seed: 7 })).toStrictEqual({
			temperature: 0.8,
			topK: 40,
			topP: 0.9,
			seed: 7,
		})
		expect(resolveProviderSampler({ temperature: 0, seed: 0 })).toStrictEqual({
			temperature: 0,
			topK: 40,
			topP: 0.9,
			seed: 0,
		})
		const given = Object.freeze({
			temperature: 1.2,
			topK: 5,
			topP: 0.5,
			minP: 0.05,
			presence: 0.4,
			frequency: 0.2,
			repeat: 1.1,
			window: 32,
			bias: { 0: -1 },
			seed: 3,
		})
		expect(resolveProviderSampler(given)).toStrictEqual(given)
		expect('seed' in resolveProviderSampler({ topK: 1 })).toBe(false)
		expect('minP' in resolveProviderSampler({ topK: 1 })).toBe(false)
	})
})

describe('checkProviderOptions', () => {
	it('passes valid provider options including model, think, replay, shift, truncate, and timeout', () => {
		for (const options of [
			{},
			{ limit: 1 },
			{ stop: [] },
			{ limit: 256, stop: ['\n\n', 'User:'] },
			{
				model: 'custom-model',
				think: true,
				replay: 'turn' as const,
				shift: { keep: 4, discard: 8 },
				truncate: true,
				timeout: 5_000,
			},
			{ think: {} },
			{ think: { limit: 0 } },
			{ think: { limit: 16 } },
			{ think: { reserve: 512, cue: 'I will answer now.' } },
			{ think: { limit: 16, cue: 'I will answer now.' } },
		]) {
			expect(() => checkProviderOptions(options)).not.toThrow()
		}
	})

	it('refuses invalid provider option values and mutually exclusive shift plus drafter with ARGUMENT', () => {
		for (const limit of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			const error = captureError(() => checkProviderOptions({ limit }))
			expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
				'ARGUMENT',
				{ limit },
			])
		}
		const stops = captureError(() =>
			checkProviderOptions({
				stop: ['', 'User:', String.fromCodePoint(0xd800)],
			}),
		)
		expect(isInferError(stops) && [stops.code, stops.context]).toStrictEqual([
			'ARGUMENT',
			{ stop: [0, 2] },
		])
		const both = captureError(() => checkProviderOptions({ limit: 0, stop: [''] }))
		expect(isInferError(both) && [both.code, both.context, both.message]).toStrictEqual([
			'ARGUMENT',
			{ limit: 0, stop: [0] },
			'An infer provider refuses its options: its limit is 0, not a positive integer; its stop strings 0, "", are not strings of at least one character in well-formed UTF-16.',
		])
		expect(captureError(() => checkProviderOptions({ model: '' }))).toMatchObject({
			code: 'ARGUMENT',
			context: { model: '' },
		})
		for (const think of [
			{ limit: -1 },
			{ limit: 1.5 },
			{ limit: Number.NaN },
			{ reserve: -1 },
			{ limit: 2, cue: '' },
			{ limit: 2, cue: 'Done.</think>' },
			{ cue: 'I will answer now.' },
		]) {
			expect(captureError(() => checkProviderOptions({ think }))).toMatchObject({
				code: 'ARGUMENT',
				context: { think },
			})
		}
		expect(
			captureError(() => Reflect.apply(checkProviderOptions, undefined, [{ think: { extra: 1 } }])),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { think: { extra: 1 } },
		})
		expect(
			captureError(() =>
				checkProviderOptions({
					timeout: 0,
					shift: { keep: -1 },
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { timeout: 0, shift: { keep: -1 } },
		})
		expect(
			captureError(() =>
				checkProviderOptions({
					shift: { keep: 2 },
					drafter: {
						digest: 'b'.repeat(64),
						base: 'a'.repeat(64),
						count: 2,
						propose: async () => [],
						destroy: async () => undefined,
					},
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { shift: true, drafter: true },
		})
	})
})

describe('truncateSequence', () => {
	it('drops leading entries to fit within limit rows and leaves fitting sequences unchanged', () => {
		const seq = [10, 20, 30, 40]
		expect(truncateSequence(seq, 4)).toBe(seq)
		expect(truncateSequence(seq, 2)).toStrictEqual([30, 40])
		expect(truncateSequence(seq, 0)).toStrictEqual([])
		const image = {
			grid: { width: 28, height: 28, columns: 2, rows: 2 },
			values: new Float32Array(0),
			digest: 'a'.repeat(64),
		}
		expect(truncateSequence([1, image, 2, 3], 5)).toStrictEqual([2, 3])
		expect(truncateSequence([1, image, 2], 5)).toStrictEqual([image, 2])
		expect(truncateSequence([image], 3)).toStrictEqual([])
	})
})

describe('computeMinP', () => {
	it('keeps leading candidates whose probability reaches threshold times the peak probability', () => {
		const logits = Float32Array.of(4, 2, 0)
		const order = Uint32Array.of(0, 1, 2)
		expect(computeMinP(logits, order, 0)).toBe(3)
		expect(computeMinP(logits, order, 0.1)).toBe(2)
		expect(computeMinP(logits, order, 0.5)).toBe(1)
		expect(computeMinP(logits, order, 1)).toBe(1)
	})
})

describe('penalizeLogits', () => {
	it('applies repeat, frequency, and presence penalties over the trailing window without mutating input', () => {
		const logits = Float32Array.of(4, -2, 3)
		expect(penalizeLogits(logits, [0, 1], { window: 0, presence: 2 })).toBe(logits)
		expect(
			penalizeLogits(logits, [0, 1], {
				repeat: 1,
				frequency: 0,
				presence: 0,
			}),
		).toBe(logits)
		const repeated = penalizeLogits(logits, [0, 1], { repeat: 2 })
		expect(Array.from(repeated)).toStrictEqual([2, -4, 3])
		const frequent = penalizeLogits(logits, [0, 0, 2], {
			frequency: 0.5,
			window: 2,
		})
		expect(Array.from(frequent)).toStrictEqual([3.5, -2, 2.5])
		expect(Array.from(logits)).toStrictEqual([4, -2, 3])
	})
})

describe('biasLogits', () => {
	it('adds finite and -Infinity token biases on a copy and returns logits unchanged when empty', () => {
		const logits = Float32Array.of(1, 2, 3)
		expect(biasLogits(logits, {})).toBe(logits)
		const biased = biasLogits(logits, {
			0: 2.5,
			1: Number.NEGATIVE_INFINITY,
			99: 5,
		})
		expect(Array.from(biased)).toStrictEqual([3.5, Number.NEGATIVE_INFINITY, 3])
		expect(Array.from(logits)).toStrictEqual([1, 2, 3])
	})
})

describe('computeAdjustedLogit', () => {
	it('applies repeat, frequency, presence, then bias, each rounded to single precision', () => {
		// By hand: 3.3 / 1.3, then − 2 × 0.4, then − 1.5, each through Math.fround; −3.3 × 1.3
		// for the negative logit, which repeat multiplies.
		const step = Math.fround(Math.fround(3.3) / Math.fround(1.3))
		const frequent = Math.fround(step - Math.fround(2 * Math.fround(0.4)))
		const penalty = { repeat: 1.3, frequency: 0.4, presence: 1.5 }
		expect(computeAdjustedLogit(Math.fround(3.3), 2, undefined, penalty)).toBe(
			Math.fround(frequent - 1.5),
		)
		expect(
			computeAdjustedLogit(Math.fround(-3.3), 1, undefined, {
				repeat: 1.3,
			}),
		).toBe(Math.fround(Math.fround(-3.3) * Math.fround(1.3)))
		expect(computeAdjustedLogit(2, 1, -0.5, { presence: 1.5 })).toBe(0)
		expect(computeAdjustedLogit(2, 1, Number.NEGATIVE_INFINITY, penalty)).toBe(
			Number.NEGATIVE_INFINITY,
		)
		expect(computeAdjustedLogit(2, 0, 0.25, penalty)).toBe(2.25)
		expect(Object.is(computeAdjustedLogit(-0, 0, undefined, penalty), -0)).toBe(true)
	})

	it('equals biasLogits over penalizeLogits on every id, positive, negative, and zero logits', () => {
		const logits = Float32Array.of(3.3, -3.3, 0, -0, 1e-3, 7.25)
		const tokens = [0, 1, 1, 2, 3, 4, 4, 4]
		const penalty = {
			presence: 1.5,
			frequency: 0.3,
			repeat: 1.7,
			window: 8,
		}
		const bias = { 0: -0.75, 2: Number.NEGATIVE_INFINITY, 5: 1.5 }
		const expected = biasLogits(penalizeLogits(logits, tokens, penalty), bias)
		const counts = [1, 2, 1, 1, 3, 0]
		const biases = [-0.75, undefined, Number.NEGATIVE_INFINITY, undefined, undefined, 1.5]
		const actual = Array.from(logits, (raw, id) =>
			computeAdjustedLogit(raw, counts[id] ?? 0, biases[id], penalty),
		)
		expect(actual).toStrictEqual(Array.from(expected))
	})
})

describe('collectSelectEntries', () => {
	it('counts the last window token ids and lists biased ids, ascending by id', () => {
		expect(
			collectSelectEntries(
				{
					sequence: [4, 2, 4],
					bias: { 7: Number.NEGATIVE_INFINITY },
					penalty: { presence: 1 },
				},
				8,
			),
		).toStrictEqual([
			[2, 1, undefined],
			[4, 2, undefined],
			[7, 0, Number.NEGATIVE_INFINITY],
		])
		expect(
			collectSelectEntries({ sequence: [1, 2, 3], penalty: { presence: 1, window: 2 } }, 8),
		).toStrictEqual([
			[2, 1, undefined],
			[3, 1, undefined],
		])
	})

	it('skips image embeddings, counting the window over token ids alone', async () => {
		const image = await buildSequenceImage(2, 2, 4, 3)
		expect(
			collectSelectEntries(
				{
					sequence: [1, image, 2, 3],
					penalty: { frequency: 1, window: 3 },
				},
				8,
			),
		).toStrictEqual([
			[1, 1, undefined],
			[2, 1, undefined],
			[3, 1, undefined],
		])
	})

	it('reads no window under neutral penalties or a window of 0, and drops ids past the vocabulary', () => {
		expect(collectSelectEntries({ sequence: [1, 2] }, 8)).toStrictEqual([])
		expect(
			collectSelectEntries({ sequence: [1, 2], penalty: { repeat: 1, frequency: 0 } }, 8),
		).toStrictEqual([])
		expect(
			collectSelectEntries({ sequence: [1, 2], penalty: { presence: 2, window: 0 } }, 8),
		).toStrictEqual([])
		expect(
			collectSelectEntries(
				{
					sequence: [1, 9],
					bias: { 8: 1, 3: 2 },
					penalty: { presence: 1 },
				},
				8,
			),
		).toStrictEqual([
			[1, 1, undefined],
			[3, 0, 2],
		])
	})
})

describe('adjustSelectLogits', () => {
	it('equals the scores Sampler draws from: biasLogits over penalizeLogits over the token ids', async () => {
		const image = await buildSequenceImage(1, 1, 4, 5)
		const logits = Float32Array.of(2.5, -1.25, 0.75, 3.5, -0.5, 1)
		const sequence = [3, 1, image, 1, 0, 3, 3]
		const penalty = {
			presence: 1.5,
			frequency: 0.25,
			repeat: 1.1,
			window: 5,
		}
		const bias = { 4: 2, 5: Number.NEGATIVE_INFINITY }
		const tokens = [3, 1, 1, 0, 3, 3]
		expect(Array.from(adjustSelectLogits(logits, { sequence, bias, penalty }))).toStrictEqual(
			Array.from(biasLogits(penalizeLogits(logits, tokens, penalty), bias)),
		)
		expect(Array.from(logits)).toStrictEqual(
			Array.from(Float32Array.of(2.5, -1.25, 0.75, 3.5, -0.5, 1)),
		)
	})

	it('returns the logits unchanged when no token is adjusted', () => {
		const logits = Float32Array.of(1, 2)
		expect(adjustSelectLogits(logits, { sequence: [0, 1] })).toBe(logits)
		expect(adjustSelectLogits(logits, { sequence: [0, 1], bias: {} })).toBe(logits)
	})
})

describe('mergeSelectCandidates', () => {
	it('adjusts the masked raws and merges them into the cut by descending logit, then ascending id', () => {
		expect(
			mergeSelectCandidates(
				{ ids: Uint32Array.of(1), logits: Float32Array.of(3) },
				Float32Array.of(5),
				{ sequence: [0], limit: 1, penalty: { presence: 1.5 } },
				2,
			),
		).toStrictEqual({
			ids: Uint32Array.of(0),
			logits: Float32Array.of(3.5),
		})
		// Id 2's raw 4 drops to 2.5, tying id 3's unmasked 2.5, so the lower id leads.
		expect(
			mergeSelectCandidates(
				{ ids: Uint32Array.of(3, 1), logits: Float32Array.of(2.5, 2) },
				Float32Array.of(4),
				{ sequence: [2], limit: 2, penalty: { presence: 1.5 } },
				6,
			),
		).toStrictEqual({
			ids: Uint32Array.of(2, 3),
			logits: Float32Array.of(2.5, 2.5),
		})
	})

	it('returns undefined when the cut keeps too few unmasked tokens to decide the selection', () => {
		const mask = -3.4028234663852886e38
		const command = { sequence: [0], limit: 2, penalty: { presence: 1 } }
		expect(
			mergeSelectCandidates(
				{
					ids: Uint32Array.of(1, 0),
					logits: Float32Array.of(-3.4e38, mask),
				},
				Float32Array.of(2),
				command,
				4,
			),
		).toBeUndefined()
		expect(
			mergeSelectCandidates(
				{
					ids: Uint32Array.of(1, 0),
					logits: Float32Array.of(-3.4e38, mask),
				},
				Float32Array.of(2),
				command,
				2,
			),
		).toStrictEqual({
			ids: Uint32Array.of(0, 1),
			logits: Float32Array.of(1, -3.4e38),
		})
	})
})

describe('checkSelectAdjustment', () => {
	it('passes absent and in-range bias and penalties', () => {
		expect(checkSelectAdjustment({})).toBeUndefined()
		expect(
			checkSelectAdjustment({
				bias: { 0: Number.NEGATIVE_INFINITY, 5: -2 },
				penalty: {
					presence: -1,
					frequency: 0.5,
					repeat: 1.1,
					window: 0,
				},
			}),
		).toBeUndefined()
	})

	it.each([
		['an infinite bias', { bias: { 0: Number.POSITIVE_INFINITY } }, ['bias']],
		['a repeat of 0', { penalty: { repeat: 0 } }, ['repeat']],
		['a negative window', { penalty: { window: -1 } }, ['window']],
		[
			'a NaN presence and an infinite frequency',
			{
				penalty: {
					presence: Number.NaN,
					frequency: Number.POSITIVE_INFINITY,
				},
			},
			['presence', 'frequency'],
		],
		['a penalty that is no record', { penalty: 3 }, ['penalty']],
	])('refuses %s with ARGUMENT', (_name, command, keys) => {
		const refusal = captureError(() => invokeUnchecked(undefined, checkSelectAdjustment, [command]))
		expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		expect(isInferError(refusal) && Object.keys(refusal.context ?? {})).toStrictEqual(keys)
	})
})

describe('resolveSelectAdjustment', () => {
	it('carries a penalty only off its neutral values and a bias only with a key', () => {
		expect(resolveSelectAdjustment(undefined)).toStrictEqual({})
		expect(resolveSelectAdjustment({ temperature: 1, topK: 20 })).toStrictEqual({})
		expect(resolveSelectAdjustment({ presence: 1.5, window: 0, bias: {} })).toStrictEqual({})
		expect(resolveSelectAdjustment({ presence: 1.5, temperature: 1 })).toStrictEqual({
			penalty: {
				presence: 1.5,
				frequency: 0,
				repeat: 1,
				window: PRESENCE_WINDOW,
			},
		})
		const bias = { 2: Number.NEGATIVE_INFINITY }
		expect(resolveSelectAdjustment({ repeat: 1.1, window: 8, bias })).toStrictEqual({
			bias,
			penalty: { presence: 0, frequency: 0, repeat: 1.1, window: 8 },
		})
	})
})

describe('encodeProviderPrompt', () => {
	const plain = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
	const prepending = createTokenizer(
		readGGUFHeader(
			buildProviderChatBase(new Map([[GGUF_KEYS.prepend, { encoding: 'bool', value: true }]])),
		).metadata,
	)

	it('keeps one leading beginning-of-sequence id where the tokenizer prepends one and the text opens with its text', () => {
		const encoded = plain.encode(GENERATION_CHAT_PROMPT)
		expect(prepending.encode(GENERATION_CHAT_PROMPT)).toStrictEqual([264, ...encoded])
		expect(encodeProviderPrompt(prepending, GENERATION_CHAT_PROMPT)).toStrictEqual(encoded)
		expect(encodeProviderPrompt(prepending, '<|im_start|><|im_start|>hi')).toStrictEqual([
			264,
			264,
			...plain.encode('hi'),
		])
	})

	it('keeps the prepended id before text that does not open with it, and adds none where the tokenizer prepends none', () => {
		expect(encodeProviderPrompt(prepending, 'hi')).toStrictEqual([264, ...plain.encode('hi')])
		expect(encodeProviderPrompt(prepending, '')).toStrictEqual([264])
		expect(encodeProviderPrompt(plain, GENERATION_CHAT_PROMPT)).toStrictEqual(
			plain.encode(GENERATION_CHAT_PROMPT),
		)
		expect(encodeProviderPrompt(plain, '<|im_start|><|im_start|>hi')).toStrictEqual([
			264,
			264,
			...plain.encode('hi'),
		])
		expect(encodeProviderPrompt(plain, '')).toStrictEqual([])
	})
})

describe('computeCommonPrefixBytes', () => {
	it('returns the longest shared leading byte slice or undefined when empty or disjoint', () => {
		expect(computeCommonPrefixBytes([])).toBeUndefined()
		expect(computeCommonPrefixBytes([new Uint8Array(0)])).toBeUndefined()
		expect(computeCommonPrefixBytes([Uint8Array.of(1, 2), Uint8Array.of(3, 4)])).toBeUndefined()
		expect(computeCommonPrefixBytes([Uint8Array.of(0x22, 0x61, 0x22)])).toStrictEqual(
			Uint8Array.of(0x22, 0x61, 0x22),
		)
		expect(
			computeCommonPrefixBytes([
				Uint8Array.of(0x22, 0x61, 0x62, 0x22),
				Uint8Array.of(0x22, 0x61, 0x63, 0x22),
				Uint8Array.of(0x22, 0x61, 0x64, 0x22),
			]),
		).toStrictEqual(Uint8Array.of(0x22, 0x61))
	})
})

describe('buildTokenPrefixTable', () => {
	it('computes KMP longest-proper-prefix lengths across repeating token patterns', () => {
		expect(Array.from(buildTokenPrefixTable([]))).toStrictEqual([])
		expect(Array.from(buildTokenPrefixTable([42]))).toStrictEqual([0])
		expect(Array.from(buildTokenPrefixTable([1, 2, 1, 2, 3, 1, 2, 1]))).toStrictEqual([
			0, 0, 1, 2, 0, 1, 2, 3,
		])
	})
})

describe('checkProviderRequest', () => {
	it.each(PROVIDER_REFUSALS)(
		'refuses %s with ARGUMENT, named in its context',
		(_name, request, context) => {
			const error = captureError(() => checkProviderRequest(request.messages, request.tools))
			expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
				'ARGUMENT',
				context,
			])
		},
	)

	it.each(PROVIDER_ADMISSIONS)('admits %s', (_name, request) => {
		expect(() => checkProviderRequest(request.messages, request.tools)).not.toThrow()
	})

	it('names every refused field in one message, quoting each name and id', () => {
		const error = captureError(() =>
			checkProviderRequest(
				[{ id: 'm"1', role: 'user', content: 'hi', images: ['aGk='] }],
				[{ name: 'lookup_order' }],
			),
		)
		expect(isInferError(error) && error.message).toBe(
			'An infer provider refuses its request: tools advertises "lookup_order", and infer calls no tool without a chat format; the messages "m\\"1" carry images, which infer reads only with an encoder beside a chat format. Send it without them.',
		)
		expect(() => checkProviderRequest(PROVIDER_MESSAGES)).not.toThrow()
	})

	it('admits tools and replayed calls under a chat format, and refuses images without an encoder', () => {
		const calls = [
			{ id: 'm1', role: 'user' as const, content: 'hi' },
			{
				id: 'm2',
				role: 'assistant' as const,
				content: '',
				calls: [{ id: 'c1', name: 'lookup_order', arguments: {} }],
			},
		]
		expect(() => checkProviderRequest(calls, [{ name: 'lookup_order' }], true)).not.toThrow()
		const error = captureError(() =>
			checkProviderRequest(
				[{ id: 'm3', role: 'user', content: 'hi', images: ['aGk='] }],
				[{ name: 'lookup_order' }],
				true,
			),
		)
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ images: ['m3'] },
		])
	})

	it('admits images only with an encoder beside a chat format, and refuses them with an encoder alone', () => {
		const images = [
			{
				id: 'm4',
				role: 'user' as const,
				content: 'hi',
				images: ['aGk='],
			},
		]
		expect(() => checkProviderRequest(images, undefined, true, true)).not.toThrow()
		const error = captureError(() => checkProviderRequest(images, undefined, false, true))
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ images: ['m4'] },
		])
	})
})

describe('findImageChatTokens', () => {
	it('finds the vision tokens of the image chat base, and none on a base without them', async () => {
		const chat = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => chat.destroy())
		const plain = await createBackbone(new MemorySource(buildTinyHybridChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => plain.destroy())
		expect(findImageChatTokens(chat.tokenizer)).toStrictEqual([266, 267])
		expect(findImageChatTokens(plain.tokenizer)).toBeUndefined()
	})
})

describe('checkImageChatOptions', () => {
	it('admits an encoder beside a format on a base that reads images, and options without an encoder', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		expect(() =>
			checkImageChatOptions({
				backbone,
				encoder,
				format: createQwen35Format(),
			}),
		).not.toThrow()
		expect(() => checkImageChatOptions({ backbone })).not.toThrow()
	})

	it('refuses an encoder without a format, on a base without sections or vision tokens, with ARGUMENT, naming every fault', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const plain = await createBackbone(new MemorySource(buildTinyHybridChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => plain.destroy())
		const error = captureError(() => checkImageChatOptions({ backbone: plain, encoder }))
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ format: false, sections: false, tokens: false },
		])
	})

	it('refuses an encoder whose rows are not as wide as the backbone reads them, with ARGUMENT', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const [narrow] = TINY_PROJECTORS
		const other = await createEncoder(
			new MemorySource(buildTinyProjector(requireValue(narrow).projector)),
			{ executor: createSerialExecutor(), strict: true, limit: 8 },
		)
		onTestFinished(() => other.destroy())
		const error = captureError(() =>
			checkImageChatOptions({
				backbone,
				encoder: other,
				format: createQwen35Format(),
			}),
		)
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ projection: 12, dimension: TINY_HYBRID_ARCHITECTURE.dimension },
		])
	})
})

describe('encodeImages', () => {
	const files = import.meta.glob<string>('../../fixtures/png/{rgb8,palette8}.png', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const color = requireValue(files['../../fixtures/png/rgb8.png'])
	const palette = requireValue(files['../../fixtures/png/palette8.png'])

	it('encodes every image of a conversation in conversation order, as the encoder encodes each prepared image', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const embeddings = await encodeImages(
			[
				{
					id: 'm1',
					role: 'user',
					content: 'a',
					images: [color.slice(color.indexOf(',') + 1)],
				},
				{ id: 'm2', role: 'assistant', content: 'b' },
				{
					id: 'm3',
					role: 'user',
					content: 'c',
					images: [palette.slice(palette.indexOf(',') + 1)],
				},
			],
			encoder,
		)
		const first = await encoder.encode(
			prepareImage(
				createPNGDecoder(readPNGFixture(color), {
					checksum: false,
					strict: false,
				}).decode(),
				IMAGE_CHAT_PROJECTOR,
			),
		)
		const second = await encoder.encode(
			prepareImage(
				createPNGDecoder(readPNGFixture(palette), {
					checksum: false,
					strict: false,
				}).decode(),
				IMAGE_CHAT_PROJECTOR,
			),
		)
		expect(embeddings).toStrictEqual([first, second])
		expect(first.digest).not.toBe(second.digest)
	})

	it('returns no embeddings for a conversation without images, and runs no encode', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		expect(await encodeImages(PROVIDER_MESSAGES, encoder)).toStrictEqual([])
		expect(recording.multiplies.count).toBe(0)
	})

	it('refuses texts that are not canonical Base64 with ARGUMENT before any encode, naming each image', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		await expect(
			encodeImages(
				[
					{
						id: 'm1',
						role: 'user',
						content: 'a',
						images: [color.slice(color.indexOf(',') + 1), 'aa=='],
					},
					{ id: 'm2', role: 'user', content: 'b', images: ['%%%%'] },
				],
				encoder,
			),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: {
				images: [
					{ message: 'm1', index: 1 },
					{ message: 'm2', index: 0 },
				],
			},
		})
		expect(recording.multiplies.count).toBe(0)
	})

	it('refuses unsupported or invalid image bytes with FORMAT before any encode', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const gif = encodeBase64(Uint8Array.of(71, 73, 70, 56, 57, 97, 1, 0, 1))
		await expect(
			encodeImages([{ id: 'm1', role: 'user', content: 'a', images: [gif] }], encoder),
		).rejects.toMatchObject({ code: 'FORMAT' })
		expect(recording.multiplies.count).toBe(0)
	})

	it('refuses an image past the encoder limit with ARGUMENT before any encode', async () => {
		const grid = prepareImage(
			createPNGDecoder(readPNGFixture(palette), {
				checksum: false,
				strict: false,
			}).decode(),
			IMAGE_CHAT_PROJECTOR,
		).grid
		const recording = createRecordingExecutor(createSerialExecutor())
		const encoder = await createEncoder(
			new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)),
			{
				executor: recording.executor,
				strict: true,
				limit: grid.columns * grid.rows - 1,
			},
		)
		onTestFinished(() => encoder.destroy())
		await expect(
			encodeImages(
				[
					{
						id: 'm1',
						role: 'user',
						content: 'a',
						images: [palette.slice(palette.indexOf(',') + 1)],
					},
				],
				encoder,
			),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(recording.multiplies.count).toBe(0)
	})

	it('checks image header limits before decoding any earlier image pixels', async () => {
		const side = IMAGE_CHAT_PROJECTOR.patch * IMAGE_CHAT_PROJECTOR.merge
		const tiny = createPNGEncoder({
			width: side,
			height: side,
			samples: new Uint8Array(side * side * 3),
		}).encode()
		const tinyBase64 = encodeBase64(tiny)
		const paletteBase64 = palette.slice(palette.indexOf(',') + 1)
		const grid = prepareImage(
			createPNGDecoder(readPNGFixture(palette), {
				checksum: false,
				strict: false,
			}).decode(),
			IMAGE_CHAT_PROJECTOR,
		).grid
		const recording = createRecordingExecutor(createSerialExecutor())
		const encoder = await createEncoder(
			new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)),
			{
				executor: recording.executor,
				strict: true,
				limit: grid.columns * grid.rows - 1,
			},
		)
		onTestFinished(() => encoder.destroy())
		const calls = createRecorder<readonly [bytes: Uint8Array]>()
		await expect(
			encodeImages(
				[
					{
						id: 'm1',
						role: 'user',
						content: 'a',
						images: [tinyBase64, paletteBase64],
					},
				],
				encoder,
				undefined,
				(bytes) => {
					calls.handler(bytes)
					return createPNGDecoder(bytes, {
						checksum: false,
						strict: false,
					}).decode()
				},
			),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		expect(calls.calls.length).toBe(0)
		expect(recording.multiplies.count).toBe(0)
	})
})

describe('collectImageFiles', () => {
	it('returns the bytes of every image of a conversation, in conversation order', () => {
		const one = Uint8Array.of(1, 2, 3)
		const two = Uint8Array.of(4, 5)
		const three = Uint8Array.of(6)
		expect(
			collectImageFiles([
				{ id: 'm1', role: 'user', content: 'a', images: [encodeBase64(one), encodeBase64(two)] },
				{ id: 'm2', role: 'assistant', content: 'b' },
				{ id: 'm3', role: 'user', content: 'c', images: [encodeBase64(three)] },
			]),
		).toStrictEqual([one, two, three])
	})

	it('returns no file for a conversation without images', () => {
		expect(collectImageFiles(PROVIDER_MESSAGES)).toStrictEqual([])
		expect(collectImageFiles([{ id: 'm1', role: 'user', content: 'a', images: [] }])).toStrictEqual(
			[],
		)
	})

	it('refuses texts that are not canonical Base64 with ARGUMENT, naming each by its message and index', () => {
		const error = captureError(() =>
			collectImageFiles([
				{ id: 'm1', role: 'user', content: 'a', images: ['AQID', '%%%%'] },
				{ id: 'm2', role: 'user', content: 'b', images: ['AQI'] },
			]),
		)
		expect(isInferError(error) && [error.code, error.message, error.context]).toStrictEqual([
			'ARGUMENT',
			'An infer provider refuses its request: the images 1 of "m1", 0 of "m2" are not canonical Base64 text.',
			{
				images: [
					{ message: 'm1', index: 1 },
					{ message: 'm2', index: 0 },
				],
			},
		])
	})
})

describe('checkImageTokens', () => {
	it('admits a grid whose tokens reach the limit', () => {
		expect(checkImageTokens({ width: 16, height: 16, columns: 4, rows: 4 }, 16)).toBeUndefined()
		expect(checkImageTokens({ width: 20, height: 8, columns: 5, rows: 2 }, 16)).toBeUndefined()
	})

	it('refuses a grid of more tokens than the limit with ARGUMENT, naming its tokens and the limit', () => {
		const error = captureError(() =>
			checkImageTokens({ width: 32, height: 32, columns: 8, rows: 8 }, 16),
		)
		expect(isInferError(error) && [error.code, error.message, error.context]).toStrictEqual([
			'ARGUMENT',
			'An encoder refuses the image: the image takes 64 tokens, more than the limit of 16.',
			{ tokens: 64, limit: 16 },
		])
	})
})

describe('encodeImageFiles', () => {
	const files = import.meta.glob<string>('../../fixtures/png/{rgb8,palette8}.png', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const color = requireValue(files['../../fixtures/png/rgb8.png'])
	const palette = requireValue(files['../../fixtures/png/palette8.png'])

	it('encodes raw image byte buffers matching encodeImages and skips empty file lists', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		expect(await encodeImageFiles([], encoder)).toStrictEqual([])
		expect(recording.multiplies.count).toBe(0)
		const raw = [readPNGFixture(color), readPNGFixture(palette)]
		const fromFiles = await encodeImageFiles(raw, encoder)
		const fromMessages = await encodeImages(
			[
				{
					id: 'm1',
					role: 'user',
					content: 'a',
					images: [color.slice(color.indexOf(',') + 1)],
				},
				{
					id: 'm2',
					role: 'user',
					content: 'b',
					images: [palette.slice(palette.indexOf(',') + 1)],
				},
			],
			encoder,
		)
		expect(fromFiles).toStrictEqual(fromMessages)
	})

	it('forwards unparseable headers to a custom decoder and refuses bad inputs with ARGUMENT, FORMAT, or ABORT', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const customBytes = Uint8Array.of(1, 2, 3, 4)
		const side = IMAGE_CHAT_PROJECTOR.patch * IMAGE_CHAT_PROJECTOR.merge
		const decoded = await encodeImageFiles([customBytes], encoder, undefined, async () => ({
			width: side,
			height: side,
			samples: new Uint8Array(side * side * 3),
		}))
		expect(decoded).toHaveLength(1)
		await expect(
			invokeUnchecked(undefined, encodeImageFiles, ['bad', encoder]),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(encodeImageFiles([customBytes], encoder)).rejects.toMatchObject({
			code: 'FORMAT',
		})
		await expect(
			encodeImageFiles([customBytes], encoder, AbortSignal.abort('stop'), async () => ({
				width: side,
				height: side,
				samples: new Uint8Array(side * side * 3),
			})),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('buildPDFSourceFault', () => {
	it('passes a byte array and a PDF source, and fails any other value', () => {
		expect(buildPDFSourceFault(new Uint8Array(0))).toStrictEqual([
			{ source: 'object' },
			true,
			'its source is not a Uint8Array or a PDFSourceInterface',
		])
		expect(buildPDFSourceFault(new PDFInMemorySource(new Uint8Array(4)))[1]).toBe(true)
		expect(
			['file.pdf', null, undefined, new ArrayBuffer(4), [37, 80, 68, 70], { size: 4 }].map(
				(source) => buildPDFSourceFault(source)[1],
			),
		).toStrictEqual([false, false, false, false, false, false])
		expect(buildPDFSourceFault('file.pdf')[0]).toStrictEqual({
			source: 'string',
		})
	})
})

describe('resolvePDFPages', () => {
	it('returns every page in order when no pages are given', () => {
		expect(resolvePDFPages(undefined, 3)).toStrictEqual([0, 1, 2])
		expect(resolvePDFPages(undefined, 0)).toStrictEqual([])
	})

	it('returns the pages given in their order, repeats included', () => {
		expect(resolvePDFPages([2, 0, 2], 3)).toStrictEqual([2, 0, 2])
		expect(resolvePDFPages([], 3)).toStrictEqual([])
	})

	it('refuses every page past the last with ARGUMENT, naming each one and the count', () => {
		const refusal = captureError(() => resolvePDFPages([0, 3, 1, 7], 3))
		expect(isInferError(refusal) && [refusal.code, refusal.context]).toStrictEqual([
			'ARGUMENT',
			{ pages: [3, 7], count: 3 },
		])
		expect(isInferError(refusal) && refusal.message).toBe(
			"A PDF request refuses its pages: the pages 3, 7 are past the document's last page, of the 3 indexed from 0.",
		)
	})
})

describe('renderPDFImages', () => {
	const files = import.meta.glob<string>('../../fixtures/pdf/pages.pdf', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const url = requireValue(files['../../fixtures/pdf/pages.pdf'])
	const bytes = requireValue(decodeBase64(url.slice(url.indexOf(',') + 1)))

	it('renders every page in order to Base64 PNG images at the balanced grid of 32-pixel tokens', async () => {
		const document = await createPDFDocument(bytes)
		const pages = await Promise.all([0, 1, 2].map(async (index) => document.page(index)))
		const images = await renderPDFImages(bytes)
		expect(images).toHaveLength(3)
		const rasters = images.map((text) =>
			createPNGDecoder(requireValue(decodeBase64(text))).decode(),
		)
		expect(rasters.map(({ width, height }) => [width, height])).toStrictEqual(
			pages.map((page) => {
				const grid = computePDFGrid(page.width, page.height, {
					preset: 'balanced',
					align: 32,
				})
				return [grid.width, grid.height]
			}),
		)
		expect(rasters.map(({ width, height }) => [width, height])).toStrictEqual([
			[640, 800],
			[800, 640],
			[704, 736],
		])
		const direct = await Promise.all(
			pages.map(async (page) => createPDFPageRenderer(page).render()),
		)
		expect(rasters.map(({ samples }) => samples)).toStrictEqual(direct.map(({ pixels }) => pixels))
	})

	it('renders each preset within its token budget, so a denser preset renders more tokens', async () => {
		const tokens = await Promise.all(
			(['sparse', 'balanced', 'dense'] as const).map(async (preset) => {
				const [text] = await renderPDFImages(bytes, {
					pages: [0],
					preset,
				})
				const { width, height } = createPNGDecoder(
					requireValue(decodeBase64(requireValue(text))),
				).decode()
				expect(width % 32 === 0 && height % 32 === 0).toBe(true)
				expect((width / 32) * (height / 32)).toBeLessThanOrEqual(PDF_GRID_PRESET_TOKENS[preset])
				return (width / 32) * (height / 32)
			}),
		)
		expect(tokens[0]).toBeLessThan(tokens[1] ?? 0)
		expect(tokens[1]).toBeLessThan(tokens[2] ?? 0)
	}, 15_000)

	it('renders the pages given in their order, with tokens over the preset and the align given', async () => {
		const document = await createPDFDocument(new PDFInMemorySource(bytes))
		const images = await renderPDFImages(new PDFInMemorySource(bytes), {
			pages: [2, 0],
			preset: 'dense',
			tokens: 60,
			align: 28,
		})
		const sizes = images.map((text) => {
			const { width, height } = createPNGDecoder(requireValue(decodeBase64(text))).decode()
			return [width, height]
		})
		const expected = await Promise.all(
			[2, 0].map(async (index) => {
				const page = await document.page(index)
				const grid = computePDFGrid(page.width, page.height, {
					tokens: 60,
					align: 28,
				})
				return [grid.width, grid.height]
			}),
		)
		expect(sizes).toStrictEqual(expected)
		expect(sizes.every(([width = 0, height = 0]) => (width / 28) * (height / 28) <= 60)).toBe(true)
	})

	it('refuses a bad source, bad options, and a page past the last with ARGUMENT', async () => {
		await expect(invokeUnchecked(undefined, renderPDFImages, ['file.pdf'])).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { source: 'string' },
		})
		await expect(
			invokeUnchecked(undefined, renderPDFImages, [bytes, { pages: [-1], preset: 'huge' }]),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { options: 'object' },
		})
		await expect(renderPDFImages(bytes, { pages: [1, 3] })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { pages: [3], count: 3 },
		})
	})

	it('refuses a signal aborted before the call with ABORT, and an abort while it renders', async () => {
		const refusal = await renderPDFImages(bytes, undefined, AbortSignal.abort('stop')).catch(
			(error: unknown) => error,
		)
		expect(isInferError(refusal) && [refusal.code, refusal.cause]).toStrictEqual(['ABORT', 'stop'])
		const controller = new AbortController()
		const pending = renderPDFImages(bytes, undefined, controller.signal)
		controller.abort('later')
		await expect(pending).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('encodePDFPages', () => {
	const files = import.meta.glob<string>('../../fixtures/pdf/pages.pdf', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const url = requireValue(files['../../fixtures/pdf/pages.pdf'])
	const bytes = requireValue(decodeBase64(url.slice(url.indexOf(',') + 1)))

	it('encodes every page at its exact rendered grid, matching an encode of the unresized raster', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const embeddings = await encodePDFPages(bytes, encoder)
		const document = await createPDFDocument(bytes)
		const direct = await Promise.all(
			[0, 1, 2].map(async (index) => {
				const page = await document.page(index)
				const grid = computePDFGrid(page.width, page.height, {
					tokens: IMAGE_CHAT_ENCODER_LIMIT,
					align: 4,
				})
				const result = await createPDFPageRenderer(page, {
					tokens: IMAGE_CHAT_ENCODER_LIMIT,
					align: 4,
				}).render()
				const raster = {
					width: result.width,
					height: result.height,
					samples: result.pixels,
				}
				expect([result.width, result.height]).toStrictEqual([grid.width, grid.height])
				expect(computeImageGrid(result.width, result.height, IMAGE_CHAT_PROJECTOR)).toStrictEqual({
					width: grid.width,
					height: grid.height,
					columns: grid.columns,
					rows: grid.rows,
				})
				return {
					grid: {
						width: grid.width,
						height: grid.height,
						columns: grid.columns,
						rows: grid.rows,
					},
					values: normalizeRaster(raster, IMAGE_CHAT_PROJECTOR),
				}
			}),
		)
		// The encoder runs its calls one at a time, in the order they arrive.
		const expected = await Promise.all(direct.map(async (tensor) => encoder.encode(tensor)))
		expect(embeddings).toStrictEqual(expected)
		expect(
			embeddings.every(({ grid }) => grid.columns * grid.rows <= IMAGE_CHAT_ENCODER_LIMIT),
		).toBe(true)
	})

	it('encodes each preset at its own budget under a limit above every preset', async () => {
		const encoder = await createEncoder(
			new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)),
			{
				executor: createSerialExecutor(),
				strict: true,
				limit: PDF_GRID_PRESET_TOKENS.dense,
			},
		)
		onTestFinished(() => encoder.destroy())
		const document = await createPDFDocument(bytes)
		const page = await document.page(2)
		const tokens = await Promise.all(
			(['sparse', 'balanced', 'dense'] as const).map(async (preset) => {
				const [embedding] = await encodePDFPages(bytes, encoder, {
					pages: [2],
					preset,
				})
				const grid = computePDFGrid(page.width, page.height, {
					tokens: PDF_GRID_PRESET_TOKENS[preset],
					align: 4,
				})
				expect(embedding?.grid).toStrictEqual({
					width: grid.width,
					height: grid.height,
					columns: grid.columns,
					rows: grid.rows,
				})
				expect(grid.tokens).toBeLessThanOrEqual(PDF_GRID_PRESET_TOKENS[preset])
				return grid.tokens
			}),
		)
		expect(tokens[0]).toBeLessThan(tokens[1] ?? 0)
		expect(tokens[1]).toBeLessThan(tokens[2] ?? 0)
	}, 15_000)

	it('encodes the pages given in their order, with tokens over the preset and capped at the limit', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const all = await encodePDFPages(bytes, encoder, {
			preset: 'sparse',
			tokens: 9,
		})
		const chosen = await encodePDFPages(new PDFInMemorySource(bytes), encoder, {
			pages: [2, 0],
			tokens: 9,
		})
		expect(chosen).toStrictEqual([all[2], all[0]])
		expect(all.every(({ grid }) => grid.columns * grid.rows <= 9)).toBe(true)
		const [capped] = await encodePDFPages(bytes, encoder, {
			pages: [0],
			tokens: 5000,
		})
		const [limited] = await encodePDFPages(bytes, encoder, { pages: [0] })
		expect(capped).toStrictEqual(limited)
		const count = (capped?.grid.columns ?? 0) * (capped?.grid.rows ?? 0)
		expect(count).toBeGreaterThan(9)
		expect(count).toBeLessThanOrEqual(IMAGE_CHAT_ENCODER_LIMIT)
	})

	it('resizes a page whose budget falls under the image floor, as any image prepares', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const [embedding] = await encodePDFPages(bytes, encoder, {
			pages: [0],
			tokens: 2,
		})
		const document = await createPDFDocument(bytes)
		const result = await createPDFPageRenderer(await document.page(0), {
			tokens: 2,
			align: 4,
		}).render()
		const raster = {
			width: result.width,
			height: result.height,
			samples: result.pixels,
		}
		const tensor = prepareImage(raster, IMAGE_CHAT_PROJECTOR)
		expect(tensor.grid.width * tensor.grid.height).toBeGreaterThan(result.width * result.height)
		expect(embedding).toStrictEqual(await encoder.encode(tensor))
	})

	it('refuses with ARGUMENT before its encode a page enlarged past a limit at the image floor', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const encoder = await createEncoder(
			new MemorySource(buildTinyProjector(IMAGE_CHAT_PROJECTOR)),
			{ executor: recording.executor, strict: true, limit: 8 },
		)
		onTestFinished(() => encoder.destroy())
		const document = await createPDFDocument(bytes)
		const page = await document.page(2)
		const grid = computePDFGrid(page.width, page.height, {
			tokens: 8,
			align: 4,
		})
		const enlarged = computeImageGrid(grid.width, grid.height, IMAGE_CHAT_PROJECTOR)
		expect(grid.tokens).toBeLessThan(8)
		expect(enlarged.columns * enlarged.rows).toBeGreaterThan(8)
		await expect(encodePDFPages(bytes, encoder, { pages: [2] })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { tokens: enlarged.columns * enlarged.rows, limit: 8 },
		})
		expect(recording.multiplies.count).toBe(0)
	})

	it('refuses a bad source, encoder, options, or page with ARGUMENT before any encode', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		await expect(
			invokeUnchecked(undefined, encodePDFPages, [new ArrayBuffer(4), { limit: 16 }, { align: 4 }]),
		).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { source: 'object', encoder: 'object', options: 'object' },
		})
		await expect(encodePDFPages(bytes, encoder, { pages: [0, 5] })).rejects.toMatchObject({
			code: 'ARGUMENT',
			context: { pages: [5], count: 3 },
		})
		await expect(encodePDFPages(bytes, encoder, { limits: { extent: -1 } })).rejects.toMatchObject({
			code: 'LIMIT',
		})
		expect(recording.multiplies.count).toBe(0)
	})

	it('refuses a signal aborted before the call with ABORT, and rejects with ABORT when it aborts mid-encode', async () => {
		const controller = new AbortController()
		const recording = createRecordingExecutor(createSerialExecutor(), () => {
			controller.abort('mid')
		})
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const refusal = await encodePDFPages(
			bytes,
			encoder,
			undefined,
			AbortSignal.abort('stop'),
		).catch((error: unknown) => error)
		expect(isInferError(refusal) && [refusal.code, refusal.cause]).toStrictEqual(['ABORT', 'stop'])
		expect(recording.multiplies.count).toBe(0)
		const aborted = await encodePDFPages(bytes, encoder, undefined, controller.signal).catch(
			(error: unknown) => error,
		)
		expect(isInferError(aborted) && aborted.code).toBe('ABORT')
		expect(recording.multiplies.count).toBeGreaterThan(0)
	})

	it('offloads Uint8Array rendering through options.pool without detaching source bytes and maps PDFJobRefusal to PDFError', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const sourceCopy = new Uint8Array(bytes)
		const seenLimits: unknown[] = []
		const direct = await encodePDFPages(sourceCopy, encoder, {
			pages: [2, 0],
			preset: 'sparse',
		})
		const pooled = await encodePDFPages(sourceCopy, encoder, {
			pages: [2, 0],
			preset: 'sparse',
			limits: { extent: 20_000 },
			pool: {
				enqueue: async (job: PDFJob, opts?: { readonly signal?: AbortSignal }) => {
					seenLimits.push(job.limits)
					// Simulate worker transfer detaching the job's copied buffer.
					expect(
						job.source.via === 'bytes' &&
							structuredClone(job.source.bytes, {
								transfer: [job.source.bytes.buffer],
							}).byteLength,
					).toBe(bytes.byteLength)
					return executePDFJob(job, sourceCopy, opts?.signal)
				},
			},
		})
		expect(pooled).toStrictEqual(direct)
		expect(sourceCopy.buffer.byteLength).toBe(bytes.byteLength)
		expect(seenLimits.every((entry) => entry !== undefined)).toBe(true)

		const refusal = await encodePDFPages(sourceCopy, encoder, {
			pool: {
				enqueue: async () => ({
					operation: 'count' as const,
					code: 'ENCRYPTED' as const,
					message: 'Encrypted PDF documents are not supported.',
				}),
			},
		}).catch((error: unknown) => error)
		expect(isPDFError(refusal) && refusal.code).toBe('ENCRYPTED')
	})
})

describe('encodePDFPage', () => {
	const files = import.meta.glob<string>('../../fixtures/pdf/pages.pdf', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const url = requireValue(files['../../fixtures/pdf/pages.pdf'])
	const bytes = requireValue(decodeBase64(url.slice(url.indexOf(',') + 1)))

	it('encodes one opened PDFPageInterface matching encodePDFPages and refuses invalid pages, options, or aborted signals', async () => {
		const { backbone, encoder } = await createImageChat()
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const document = await createPDFDocument(bytes)
		const page = await document.page(1)
		const single = await encodePDFPage(page, encoder, {
			preset: 'sparse',
			tokens: 12,
		})
		const [listed] = await encodePDFPages(bytes, encoder, {
			pages: [1],
			preset: 'sparse',
			tokens: 12,
		})
		expect(single).toStrictEqual(listed)
		await expect(invokeUnchecked(undefined, encodePDFPage, [{}, encoder])).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			invokeUnchecked(undefined, encodePDFPage, [page, encoder, { align: 4 }]),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			encodePDFPage(page, encoder, undefined, AbortSignal.abort('stop')),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})

describe('extractPDFPages', () => {
	const files = import.meta.glob<string>('../../fixtures/pdf/pages.pdf', {
		query: '?inline',
		import: 'default',
		eager: true,
	})
	const url = requireValue(files['../../fixtures/pdf/pages.pdf'])
	const bytes = requireValue(decodeBase64(url.slice(url.indexOf(',') + 1)))

	it('extracts text, profile, and category-filtered embeddings in page order with or without options.pool', async () => {
		const recording = createRecordingExecutor(createSerialExecutor())
		const { backbone, encoder } = await createImageChat(recording.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		const document = await createPDFDocument(bytes)
		const allContents = await extractPDFPages(bytes, encoder, {
			preset: 'sparse',
		})
		expect(allContents).toHaveLength(document.count)
		expect(allContents.every((entry) => entry.embedding !== undefined)).toBe(true)
		expect(allContents.map((entry) => entry.text.index)).toStrictEqual([0, 1, 2])

		const pageZero = await document.page(0)
		const profileZero = await createPDFPageAnalyzer(pageZero).profile()
		const catZero = inferPDFPageCategory(profileZero)
		const excluded = (['blank', 'scanned', 'digital', 'mixed'] as const).filter(
			(category) => category !== catZero,
		)
		const callsBefore = recording.multiplies.count
		const [filteredZero] = await extractPDFPages(bytes, encoder, {
			pages: [0],
			categories: excluded,
		})
		expect(filteredZero?.embedding).toBeUndefined()
		expect(recording.multiplies.count).toBe(callsBefore)

		const sourceCopy = new Uint8Array(bytes)
		const pooled = await extractPDFPages(sourceCopy, encoder, {
			pages: [2, 0],
			preset: 'sparse',
			categories: [catZero],
			limits: { extent: 20_000 },
			pool: {
				enqueue: async (job: PDFJob, opts?: { readonly signal?: AbortSignal }) => {
					expect(
						job.source.via === 'bytes' &&
							structuredClone(job.source.bytes, {
								transfer: [job.source.bytes.buffer],
							}).byteLength,
					).toBe(bytes.byteLength)
					return executePDFJob(job, sourceCopy, opts?.signal)
				},
			},
		})
		expect(sourceCopy.buffer.byteLength).toBe(bytes.byteLength)
		expect(pooled.map((entry) => entry.text.index)).toStrictEqual([2, 0])
		expect(pooled[1]?.embedding).toStrictEqual(allContents[0]?.embedding)
		expect(pooled[0]?.embedding !== undefined).toBe(
			inferPDFPageCategory(requireValue(pooled[0]).profile) === catZero,
		)

		const refusal = await extractPDFPages(sourceCopy, encoder, {
			pool: {
				enqueue: async () => ({
					operation: 'text' as const,
					code: 'FORMAT' as const,
					message: 'Malformed page stream.',
				}),
			},
		}).catch((error: unknown) => error)
		expect(isPDFError(refusal) && refusal.code).toBe('FORMAT')
	})
})

describe('buildImageSequence', () => {
	it('places each image between the vision tokens in place of its tag, keeping the space after it', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const two = await buildSequenceImage(1, 2, TINY_HYBRID_ARCHITECTURE.dimension, 5)
		expect(
			buildImageSequence(tokenizer, '<|im_start|>user\n[img-0][img-1] Compare them.<|im_end|>\n', [
				one,
				two,
			]),
		).toStrictEqual([
			...tokenizer.encode('<|im_start|>user\n'),
			266,
			one,
			267,
			266,
			two,
			267,
			...tokenizer.encode(' Compare them.<|im_end|>\n'),
		])
	})

	it('gives the first tag in the text the first image whatever its number, and replaces only the first copy of a tag', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const two = await buildSequenceImage(1, 2, TINY_HYBRID_ARCHITECTURE.dimension, 5)
		expect(
			buildImageSequence(tokenizer, 'a [img-1] b [img-0] c [img-0]', [one, two]),
		).toStrictEqual([
			...tokenizer.encode('a '),
			266,
			one,
			267,
			...tokenizer.encode(' b '),
			266,
			two,
			267,
			...tokenizer.encode(' c [img-0]'),
		])
	})

	it('encodes a text without images as encodeProviderPrompt encodes it, its tags kept as text', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const text = '<|im_start|>user\n[img-0] hi<|im_end|>\n'
		expect(buildImageSequence(backbone.tokenizer, text, [])).toStrictEqual(
			encodeProviderPrompt(backbone.tokenizer, text),
		)
	})

	it('refuses an image whose tag the text lacks with ARGUMENT, naming its number', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const error = captureError(() =>
			buildImageSequence(backbone.tokenizer, '[img-0] [img-10]', [one, one]),
		)
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ images: [1] },
		])
	})

	it('refuses images on a tokenizer without the vision tokens with FORMAT', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyHybridChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		expect(
			captureError(() => buildImageSequence(backbone.tokenizer, '[img-0]', [one])),
		).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('buildProviderSequence', () => {
	it('builds the sequence buildImageSequence builds from a framed prompt, its literal ranges kept as text', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const text = '<|im_start|>user\n[img-0] a<|im_end|>b<|im_end|>\n'
		const framed = { text, literal: [{ start: 26, end: 36 }] }
		const built = buildProviderSequence(tokenizer, framed, [one])
		expect(text.slice(26, 36)).toBe('<|im_end|>')
		expect(built).toStrictEqual(buildImageSequence(tokenizer, text, [one], framed.literal))
		expect(built).not.toStrictEqual(buildImageSequence(tokenizer, text, [one]))
	})

	it('keeps the last rows a limit names, as truncateSequence cuts them, and every row without one', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const framed = { text: '<|im_start|>user\n[img-0] Compare them.<|im_end|>\n', literal: [] }
		const whole = buildProviderSequence(tokenizer, framed, [one])
		const rows = countSequenceRows(whole)
		expect(buildProviderSequence(tokenizer, framed, [one], rows)).toStrictEqual(whole)
		expect(buildProviderSequence(tokenizer, framed, [one], 6)).toStrictEqual(
			truncateSequence(whole, 6),
		)
		expect(countSequenceRows(buildProviderSequence(tokenizer, framed, [one], 6))).toBe(6)
		expect(rows).toBeGreaterThan(6)
	})

	it('fills the rows of an encoded image for an image that holds its grid and no values', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const one = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const framed = { text: '<|im_start|>user\n[img-0] Compare them.<|im_end|>\n', literal: [] }
		const stand = { grid: one.grid, values: new Float32Array(0), digest: one.digest }
		expect(countSequenceRows(buildProviderSequence(tokenizer, framed, [stand]))).toBe(
			countSequenceRows(buildProviderSequence(tokenizer, framed, [one])),
		)
		expect(one.values.length).toBeGreaterThan(0)
	})
})

describe('computeThinkLimit', () => {
	it.each<
		readonly [
			options: ThinkOptions,
			room: number,
			length: number,
			limit: number | undefined,
			reason: string,
		]
	>([
		[{}, 1024, 18, undefined, 'no bound'],
		[{ limit: 128 }, 1024, 18, 128, 'the limit alone'],
		[{ limit: 128 }, Infinity, 18, 128, 'the limit alone in an endless room'],
		[{ limit: 0, reserve: 512 }, 1024, 18, 0, 'a limit of 0'],
		[{ reserve: 512 }, 1024, 18, 494, 'the room without the reserve and the forced text'],
		[{ reserve: 512 }, 512, 18, 238, 'a reserve held to half of the room'],
		[{ reserve: 512 }, 64, 18, 0, 'a share shorter than the forced text'],
		[{ reserve: 512 }, 1, 1, 0, 'a room of one token'],
		[{ reserve: 0 }, 100, 10, 90, 'a reserve of 0'],
		[{ limit: 100, reserve: 512 }, 1024, 18, 100, 'the limit below the share'],
		[{ limit: 900, reserve: 512 }, 1024, 18, 494, 'the share below the limit'],
		[{ reserve: 512 }, Infinity, 18, undefined, 'a reserve alone in an endless room'],
		[{ limit: 7, reserve: 512 }, Infinity, 18, 7, 'the limit beside a reserve in an endless room'],
	])(
		'resolves %j in a room of %d with %d forced ids to %s, for %s',
		(options, room, length, limit) => {
			expect(computeThinkLimit(options, room, length)).toBe(limit)
		},
	)
})

describe('computeThinkUsage', () => {
	it('folds each step of a span mask into reasoning tokens, cut, and forced conclusion ids', () => {
		const empty = { tokens: 0, cut: false, forced: 0 }
		const free = { key: 'free', accepted: false, free: true, phase: 'free' } as const
		const concluding = {
			key: 'concluding',
			accepted: false,
			free: false,
			phase: 'concluding',
		} as const
		const inner = {
			key: 'inner',
			accepted: false,
			free: true,
			phase: 'inner',
			count: 0,
			matched: 2,
			inner: { key: 'open', accepted: true, free: true },
		} as const
		const cases: ReadonlyArray<
			readonly [
				previous: ThinkUsage,
				before: SpanMaskState,
				after: SpanMaskState,
				usage: ThinkUsage,
			]
		> = [
			[
				empty,
				{ ...free, count: 0, matched: 0 },
				{ ...free, count: 1, matched: 0 },
				{ tokens: 1, cut: false, forced: 0 },
			],
			[
				{ tokens: 3, cut: false, forced: 0 },
				{ ...free, count: 3, matched: 1 },
				inner,
				{ tokens: 2, cut: false, forced: 0 },
			],
			[
				{ tokens: 3, cut: false, forced: 0 },
				{ ...free, count: 3, matched: 0 },
				{ ...concluding, count: 3, position: 1 },
				{ tokens: 3, cut: false, forced: 0 },
			],
			[
				{ tokens: 3, cut: false, forced: 1 },
				{ ...concluding, count: 3, position: 1 },
				{ ...concluding, count: 3, position: 2 },
				{ tokens: 3, cut: false, forced: 2 },
			],
			[
				{ tokens: 3, cut: false, forced: 2 },
				{ ...concluding, count: 3, position: 2 },
				inner,
				{ tokens: 3, cut: true, forced: 3 },
			],
			[{ tokens: 3, cut: true, forced: 3 }, inner, inner, { tokens: 3, cut: true, forced: 3 }],
		]
		for (const [previous, before, after, usage] of cases) {
			expect(computeThinkUsage(previous, before, after)).toStrictEqual(usage)
		}
	})
})

describe('computeCompletionUsage', () => {
	it('counts the prompt, every yielded token, and an end draw, and sums them', () => {
		expect(computeCompletionUsage(21, 3, 'end')).toStrictEqual({
			prompt: 21,
			completion: 4,
			total: 25,
		})
		expect(computeCompletionUsage(21, 0, 'end')).toStrictEqual({
			prompt: 21,
			completion: 1,
			total: 22,
		})
		for (const reason of ['limit', 'context', undefined] as const) {
			expect(computeCompletionUsage(21, 3, reason)).toStrictEqual({
				prompt: 21,
				completion: 3,
				total: 24,
			})
		}
		expect(computeCompletionUsage(0, 0)).toStrictEqual({
			prompt: 0,
			completion: 0,
			total: 0,
		})
	})
})

describe('range helpers', () => {
	it('builds range headers that keep the caller headers and replace their range', () => {
		expect(buildRangeHeaders(undefined, 0, 3)).toStrictEqual({
			range: 'bytes=0-3',
		})
		expect(
			buildRangeHeaders({ authorization: 'Bearer t', RANGE: 'x', range: 'y' }, 4, 4),
		).toStrictEqual({
			authorization: 'Bearer t',
			range: 'bytes=4-4',
		})
	})

	it('sends a range request through the given function with no receiver', async () => {
		const fixture = createRangeFetch(Uint8Array.of(1, 2, 3))
		const response = await requestRange(fixture.fetch, 'https://models.test/a', {
			range: 'bytes=1-2',
		})
		expect(response.status).toBe(206)
		expect(Array.from(await readResponseBytes(response))).toStrictEqual([2, 3])
		const global = await requestRange(
			globalThis.fetch,
			'data:application/octet-stream;base64,AQID',
			{
				range: 'bytes=0-0',
			},
		)
		expect(Array.from(await readResponseBytes(global))).toStrictEqual([1, 2, 3])
	})

	it('maps a failed request to SOURCE and an aborted one to ABORT', async () => {
		const failure = new TypeError('Failed to fetch')
		await expect(
			requestRange(
				async () => {
					throw failure
				},
				'https://models.test/a',
				{},
			),
		).rejects.toMatchObject({ code: 'SOURCE', cause: failure })
		const fixture = createRangeFetch(Uint8Array.of(1), { hold: true })
		await expect(
			requestRange(fixture.fetch, 'https://models.test/a', {}, AbortSignal.abort()),
		).rejects.toMatchObject({
			code: 'ABORT',
		})
	})

	it('maps an unreadable body to SOURCE', async () => {
		const response = new Response('body')
		await response.text()
		await expect(readResponseBytes(response)).rejects.toMatchObject({
			code: 'SOURCE',
		})
	})
})

describe('renderRangeResponse', () => {
	it('renders the status and the quoted Content-Range, null when the response carries none', () => {
		expect(renderRangeResponse(new Response(null, { status: 200 }))).toBe(
			'status 200 and Content-Range "null"',
		)
		expect(
			renderRangeResponse(
				new Response(null, {
					status: 206,
					headers: { 'content-range': 'bytes 0-0/100' },
				}),
			),
		).toBe('status 206 and Content-Range "bytes 0-0/100"')
		expect(
			renderRangeResponse(
				new Response(null, {
					status: 206,
					headers: { 'content-range': `bytes ${'9'.repeat(80)}` },
				}),
			),
		).toBe(`status 206 and Content-Range "bytes ${'9'.repeat(57)}…"`)
	})

	it('words the refusals of the source factory and of a read alike', async () => {
		const bytes = Uint8Array.from({ length: 100 }, (_, index) => index)
		const { fetch } = createRangeFetch(bytes, { skew: 1 })
		await expect(createHTTPSource('https://models.test/a', { fetch })).rejects.toMatchObject({
			code: 'SOURCE',
			message:
				'The server at "https://models.test/a" answered a one-byte range request with status 206 and Content-Range "bytes 1-1/100"; a byte source needs 206 with a readable Content-Range, exposed to a cross-origin page.',
		})
		await expect(
			new HTTPSource('https://models.test/a', { size: 100, fetch }).read(10, 5),
		).rejects.toMatchObject({
			code: 'SOURCE',
			message:
				'The server answered the range 10-14 of "https://models.test/a" with status 206 and Content-Range "bytes 11-15/100"; a read admits 206 with exactly bytes 10-14/100.',
		})
	})
})

describe('helpers delta block references', () => {
	const architecture = TINY_HYBRID_ARCHITECTURE
	const delta = requireValue(architecture.delta, 'the tiny hybrid delta blocks')
	const channels = computeChannels(delta)
	const stride = computeDeltaProjection(delta)
	const layout = computeMemoryLayout(architecture, 8)
	const context: ExecutorContext = {
		memory: createWASMMemory(architecture, 8, false),
		strict: true,
		architecture,
		limit: 8,
	}
	const view = new Float32Array(context.memory.buffer)
	const random = seededRandom(31)
	const rows = Float32Array.from({ length: 6 * stride }, () => random() - 0.5)
	const taps = Float32Array.from({ length: CONVOLUTION_TAPS * channels }, () => random() - 0.5)
	const weight = layout.weights
	const cache = layout.blocks[0]
	const projected = layout.activations + layout.projected

	it('convolves in place to the bits of the column form, carrying the window from one call to the next, and splits by channel', () => {
		if (cache?.mixer !== 'delta') throw new Error('block 0 is a delta block')
		const columns = Float32Array.from({ length: 6 * channels }, (_, at) => {
			const token = Math.floor(at / channels)
			return rows[token * stride + (at - token * channels)] ?? Number.NaN
		})
		const expected = convolveHybridColumns(columns, taps, channels, true)
		view.set(rows, projected)
		view.set(taps, weight / 4)
		view.fill(0, cache.window, cache.matrix)
		const first = buildConvolveArguments(context, {
			layer: 0,
			weight,
			count: 4,
		})
		convolveRows(context.memory, true, ...first, 0, 5)
		convolveRows(context.memory, true, ...first, 5, channels)
		const last = buildConvolveArguments(context, {
			layer: 0,
			weight,
			count: 2,
		})
		convolveRows(
			context.memory,
			true,
			last[0] + 4 * stride * 4,
			last[1],
			last[2],
			last[3],
			last[4],
			last[5],
			0,
			channels,
		)
		const actual = Float32Array.from({ length: 6 * channels }, (_, at) => {
			const token = Math.floor(at / channels)
			return view[projected + token * stride + (at - token * channels)] ?? Number.NaN
		})
		expect(matchesBits(actual, expected)).toBe(true)
		expect(Array.from(view.subarray(cache.window, cache.window + 3 * channels))).toStrictEqual(
			Array.from(rows.subarray(3 * stride, 6 * stride)).filter((_, at) => at % stride < channels),
		)
		expect(
			matchesBits(actual, convolveHybridColumns(columns, taps.toReversed(), channels, true)),
		).toBe(false)
	})

	it('matches compiled fast convolve bit for bit with fast convolveRows across vector and tail channels', () => {
		const fastContext = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			compiled: true,
			strict: false,
			limit: 12,
		})
		const fastTwin = createContext({
			architecture: TINY_HYBRID_ARCHITECTURE,
			compiled: false,
			strict: false,
			limit: 12,
		})
		const fastView = new Float32Array(fastContext.memory.buffer)
		fastView.set(rows, projected)
		fastView.set(taps, weight / 4)
		if (cache?.mixer !== 'delta') throw new Error('block 0 is a delta block')
		fastView.fill(0, cache.window, cache.matrix)
		new Float32Array(fastTwin.memory.buffer).set(fastView)
		const cmd = buildConvolveArguments(fastContext, {
			layer: 0,
			weight,
			count: 4,
		})
		new Kernel(fastContext).convolve({ layer: 0, weight, count: 4 }, 0, channels)
		convolveRows(fastTwin.memory, false, ...cmd, 0, channels)
		expect(
			matchesBits(
				readRegion(fastContext.memory, projected, 4 * stride),
				readRegion(fastTwin.memory, projected, 4 * stride),
			),
		).toBe(true)
	})

	it('updates each value head in two passes to the bits of four passes, value head j reading key head j % keys, and splits by value head', () => {
		if (cache?.mixer !== 'delta') throw new Error('block 0 is a delta block')
		const { keys, values, head } = delta
		const inner = values * head
		view.set(rows, projected)
		for (let token = 0; token < 3; token += 1) {
			const row = projected + token * stride
			view.fill(0.75, row + channels + inner, row + channels + inner + values)
			view.fill(0.9, row + channels + inner + values, row + channels + inner + 2 * values)
		}
		view.fill(0, cache.matrix, cache.matrix + values * head * head)
		const call = buildRecurArguments(context, { layer: 0, count: 3 })
		recurRows(context.memory, ...call, 0, 1)
		recurRows(context.memory, ...call, 1, values)
		const output = layout.activations + layout.gated + inner
		const expected = [0, 1, 2].reduce<{
			readonly matrices: readonly Float32Array[]
			readonly outputs: readonly Float32Array[]
		}>(
			(pass, token) => {
				const row = token * stride
				const heads = pass.matrices.map((matrix, index) =>
					recurHybridHead(
						matrix,
						{
							query: rows.subarray(row + (index % keys) * head, row + ((index % keys) + 1) * head),
							key: rows.subarray(
								row + (keys + (index % keys)) * head,
								row + (keys + (index % keys) + 1) * head,
							),
							value: rows.subarray(
								row + (2 * keys + index) * head,
								row + (2 * keys + index + 1) * head,
							),
						},
						Math.fround(0.9),
						Math.fround(0.75),
					),
				)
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
		const actual = Float32Array.from({ length: 3 * inner }, (_, at) => {
			const token = Math.floor(at / inner)
			return view[output + 2 * token * inner + (at - token * inner)] ?? Number.NaN
		})
		expect(
			matchesBits(actual, Float32Array.from(expected.outputs.flatMap((one) => Array.from(one)))),
		).toBe(true)
		expect(
			matchesBits(
				view.subarray(cache.matrix, cache.matrix + values * head * head),
				Float32Array.from(expected.matrices.flatMap((one) => Array.from(one))),
			),
		).toBe(true)
		expect(call.slice(3)).toStrictEqual([3, keys, values, head, stride, 2 * inner])
	})

	it('decays a row and takes its key dot, then corrects it and takes its query dot, over four lanes', () => {
		const lines = Float32Array.from([
			1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
		])
		expect(decayLine(lines, 0, 8, 8, 0.5)).toBe(18)
		expect(Array.from(lines.subarray(0, 8))).toStrictEqual([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
		expect(correctLine(lines, 0, 8, 16, 8, 2)).toBe(2 * (18 + 16))
		expect(Array.from(lines.subarray(0, 8))).toStrictEqual([2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6])
	})

	it('normalizes rows by their root mean square with a gain, in place or into other rows, and scales rows to unit length', () => {
		const rowsView = Float32Array.from([3, 4, 0, 0, 1, 1, 2, 2])
		expect(computeRowScale(rowsView, 0, 2, 0)).toBe(1 / Math.sqrt(12.5))
		writeNormedRows(rowsView, 6, 0, 2, 1, 2, 0)
		expect(Array.from(rowsView.subarray(2, 4))).toStrictEqual([
			Math.fround((2 * 3) / Math.sqrt(12.5)),
			Math.fround((2 * 4) / Math.sqrt(12.5)),
		])
		const units = Float32Array.from([3, 4, 6, 8])
		writeUnitRows(units, 0, 2, 2, 0)
		expect(Array.from(units)).toStrictEqual([
			Math.fround(0.6),
			Math.fround(0.8),
			Math.fround(0.6),
			Math.fround(0.8),
		])
	})

	it('computes the sigmoid, the softplus, and the decay factor in both modes', () => {
		expect(computeSigmoid(0, true)).toBe(0.5)
		expect(computeSigmoid(2, true)).toBeCloseTo(1 / (1 + Math.exp(-2)), 15)
		expect(computeSigmoid(2, false)).toBe(1 / (1 + Math.exp(-2)))
		expect(computeSoftplus(21, true)).toBe(21)
		expect(computeSoftplus(20, false)).toBe(Math.log1p(Math.exp(20)))
		expect(computeSoftplus(-3, true)).toBe(Math.log1p(exponentiate(-3)))
		expect(computeDecay(0, 0, 0, true)).toBe(1)
		expect(computeDecay(0.5, -1, -2, false)).toBe(Math.exp(Math.log1p(Math.exp(-0.5)) * -2))
		expect(computeDecay(0.5, -1, -2, true)).toBeLessThan(1)
	})

	it('builds one multiply per run, each writing its own columns of the fused rows', () => {
		const runs = [
			{ offset: 64, format: 'Q8_0' as const, rows: 3 },
			{ offset: 512, format: 'F32' as const, rows: 2 },
		]
		expect(buildRunCommands(runs, 32, 10, 100, 5, 4)).toStrictEqual([
			{
				weight: 64,
				format: 'Q8_0',
				rows: 3,
				columns: 32,
				input: 10,
				output: 100,
				stride: 5,
				count: 4,
			},
			{
				weight: 512,
				format: 'F32',
				rows: 2,
				columns: 32,
				input: 10,
				output: 103,
				stride: 5,
				count: 4,
			},
		])
	})

	it('refuses a convolution or a delta pass outside a delta block, the limit, or the memory with ARGUMENT', () => {
		for (const command of [
			{ layer: 3, weight, count: 1 },
			{ layer: 0, weight, count: 0 },
			{ layer: 0, weight, count: 9 },
			{ layer: 0, weight: context.memory.buffer.byteLength, count: 1 },
		]) {
			expect(captureError(() => buildConvolveArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		for (const command of [
			{ layer: 3, count: 1 },
			{ layer: 0, count: 0 },
			{ layer: 0, count: 9 },
		]) {
			expect(captureError(() => buildRecurArguments(context, command))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('refuses convolve and recur count above active FORWARD_CHUNK scratch limit when limit is larger', () => {
		const largeLayout = computeMemoryLayout(architecture, 512)
		const largeContext: ExecutorContext = {
			memory: createWASMMemory(architecture, 512, false),
			strict: true,
			architecture,
			limit: 512,
		}
		expect(() =>
			buildConvolveArguments(largeContext, {
				layer: 0,
				weight: largeLayout.weights,
				count: FORWARD_CHUNK,
			}),
		).not.toThrow()
		expect(
			captureError(() =>
				buildConvolveArguments(largeContext, {
					layer: 0,
					weight: largeLayout.weights,
					count: FORWARD_CHUNK + 1,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
		expect(() =>
			buildRecurArguments(largeContext, {
				layer: 0,
				count: FORWARD_CHUNK,
			}),
		).not.toThrow()
		expect(
			captureError(() =>
				buildRecurArguments(largeContext, {
					layer: 0,
					count: FORWARD_CHUNK + 1,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})

	it('refuses a delta block of other than four taps or of heads no multiple of 4 wide with ARGUMENT', () => {
		for (const changed of [
			{ ...delta, taps: 3 },
			{ ...delta, head: 6 },
		]) {
			expect(
				captureError(() =>
					checkContext({
						...context,
						architecture: { ...architecture, delta: changed },
					}),
				),
			).toMatchObject({
				code: 'ARGUMENT',
				context: { taps: changed.taps, head: changed.head },
			})
		}
	})
})

describe('readProjector', () => {
	it.for(TINY_PROJECTORS)(
		'reads the $name projector file to the shape it was built from',
		({ projector }) => {
			expect(readProjector(readGGUFHeader(buildTinyProjector(projector)).metadata)).toStrictEqual(
				projector,
			)
		},
	)

	it('refuses another graph, a feed-forward without GELU, a deepstack block, a missing key, and heads that split the dimension unevenly, with FORMAT', () => {
		const [tiny] = TINY_PROJECTORS
		const { metadata } = readGGUFHeader(
			buildTinyProjector(requireValue(tiny, 'a projector').projector),
		)
		const cases: ReadonlyArray<readonly [string, GGUFValue | undefined]> = [
			['clip.projector_type', { encoding: 'string', value: 'qwen2vl_merger' }],
			['clip.use_gelu', { encoding: 'bool', value: false }],
			[
				'clip.vision.is_deepstack_layers',
				{ encoding: 'array', element: 'bool', value: [false, true] },
			],
			['clip.vision.patch_size', undefined],
			['clip.vision.attention.head_count', { encoding: 'uint32', value: 3 }],
		]
		const codes = cases.map(([key, value]) => {
			const changed = new Map(metadata)
			if (value === undefined) changed.delete(key)
			else changed.set(key, value)
			const fault = captureError(() => readProjector(changed))
			return isInferError(fault) ? fault.code : fault
		})
		expect(codes).toStrictEqual(cases.map(() => 'FORMAT'))
	})
})

describe('readProjectorNumbers', () => {
	it('reads a float array, returns undefined for an absent key, and refuses a string with FORMAT', () => {
		const metadata = new Map<string, GGUFValue>([
			['mean', { encoding: 'array', element: 'float32', value: [0.5, 0.25] }],
			['name', { encoding: 'string', value: 'clip' }],
		])
		expect(readProjectorNumbers(metadata, 'mean')).toStrictEqual([0.5, 0.25])
		expect(readProjectorNumbers(metadata, 'absent')).toBeUndefined()
		expect(captureError(() => readProjectorNumbers(metadata, 'name'))).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('computeVisionLayout', () => {
	it('aliases disjoint activation live ranges across three slabs and places the GELU table and weights at the aligned end', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		expect(computeVisionLayout(projector, 8)).toStrictEqual({
			activations: 0,
			patches: 1024,
			residual: 0,
			normed: 512,
			projected: 1024,
			attended: 2560,
			up: 1024,
			merged: 0,
			output: 1024,
			table: 3072,
			quantized: 274_432,
			weights: 274_432,
		})
	})

	it('fits 4B projector GPU state within 128 MiB at limit=1024 with disjoint live ranges', () => {
		const projector4b = {
			dimension: 1024,
			layers: 27,
			heads: 16,
			width: 4096,
			projection: 2560,
			patch: 16,
			merge: 2,
			size: 768,
			epsilon: 1e-6,
			mean: [0.5, 0.5, 0.5] as const,
			scale: [0.5, 0.5, 0.5] as const,
		}
		const layout = computeVisionLayout(projector4b, 1024)
		const patches = 4 * 1024
		const patchSpan = 3 * 16 * 16
		const gpuStateBytes = 4 * layout.table
		expect(gpuStateBytes).toBe(100_663_296)
		expect(gpuStateBytes).toBeLessThanOrEqual(128 * 1024 * 1024)
		expect(layout.attended).toBeGreaterThanOrEqual(layout.patches + patches * patchSpan)
		expect(layout.attended).toBeGreaterThanOrEqual(layout.projected + 3 * patches * 1024)
		expect(layout.attended).toBeGreaterThanOrEqual(layout.normed + patches * 1024)
		expect(layout.output).toBeGreaterThanOrEqual(layout.merged + patches * 1024)
	})

	it('places the 65,536-entry GELU table between the output rows and the quantized region', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const layout = computeVisionLayout(projector, 8)
		expect(layout.table % MEMORY_ALIGNMENT).toBe(0)
		expect(layout.table).toBeGreaterThanOrEqual(layout.output + 8 * projector.projection)
		expect(layout.quantized).toBeGreaterThanOrEqual(4 * (layout.table + 0x1_0000))
		expect(layout.quantized).toBe(layout.weights)
	})
})

describe('listProjectorShapes', () => {
	it('lists the patch tensors, twelve tensors a block, and the post norm and merger, innermost extent first', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const shapes = listProjectorShapes(projector)
		expect(shapes).toHaveLength(4 + 12 * projector.layers + 6)
		expect(shapes.slice(0, 4)).toStrictEqual([
			['v.patch_embd.weight', [2, 2, 3, 16]],
			['v.patch_embd.weight.1', [2, 2, 3, 16]],
			['v.patch_embd.bias', [16]],
			['v.position_embd.weight', [16, 16]],
		])
		expect(shapes.slice(-2)).toStrictEqual([
			['mm.2.weight', [64, 12]],
			['mm.2.bias', [12]],
		])
	})
})

describe('computeProjectorLayout', () => {
	it('keeps native BF16 on 2D linear matrices and F32 on all other tensors on 64-byte boundaries', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const header = readGGUFHeader(buildTinyProjector(projector))
		const weights = computeProjectorLayout(projector, 8, header.tensors)
		const regions = listProjectorRegions(weights)
		expect(regions[0]?.offset).toBe(computeVisionLayout(projector, 8).weights)
		expect(
			regions.every(
				(region, index) =>
					region.offset % 64 === 0 &&
					(index === 0 || region.offset > (regions[index - 1]?.offset ?? 0)),
			),
		).toBe(true)
		expect(regions.every((region) => region.format === 'F32' || region.format === 'BF16')).toBe(
			true,
		)
		expect(weights.hidden.matrix.format).toBe('BF16')
		expect(weights.output.matrix.format).toBe('F32')
		expect(weights.blocks.map((block) => block.projection.matrix.rows)).toStrictEqual([48, 48])
		expect([
			weights.patch[0]?.rows,
			weights.hidden.matrix.rows,
			weights.output.matrix.rows,
		]).toStrictEqual([16, 64, 12])
		expect(weights.length).toBeGreaterThan(regions.at(-1)?.offset ?? 0)
	})

	it('refuses a missing tensor, other extents, a quantized tensor, and a normalization before the blocks, with FORMAT', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const { tensors } = readGGUFHeader(buildTinyProjector(projector))
		const variants: ReadonlyArray<readonly GGUFTensor[]> = [
			tensors.filter((tensor) => tensor.name !== 'mm.0.bias'),
			tensors.map((tensor) =>
				tensor.name === 'mm.0.bias' ? { ...tensor, dimensions: [32] } : tensor,
			),
			tensors.map((tensor) =>
				tensor.name === 'mm.0.weight' ? { ...tensor, format: 'Q8_0' } : tensor,
			),
			[
				...tensors,
				{
					name: 'v.pre_ln.weight',
					dimensions: [16],
					format: 'F32',
					offset: 0,
				},
			],
		]
		expect(
			variants.map((variant) => {
				const fault = captureError(() => computeProjectorLayout(projector, 8, variant))
				return isInferError(fault) ? fault.code : fault
			}),
		).toStrictEqual(['FORMAT', 'FORMAT', 'FORMAT', 'FORMAT'])
	})
})

describe('listProjectorRegions', () => {
	it('lists one region for each tensor the shapes list, the patch kernels first and the merger output bias last', () => {
		const projector = requireValue(TINY_PROJECTORS[1], 'a projector').projector
		const weights = computeProjectorLayout(
			projector,
			4,
			readGGUFHeader(buildTinyProjector(projector)).tensors,
		)
		const regions = listProjectorRegions(weights)
		expect(regions).toHaveLength(listProjectorShapes(projector).length)
		expect(regions[0]).toStrictEqual(weights.patch[0])
		expect(regions.at(-1)).toStrictEqual({
			offset: weights.output.bias,
			format: 'F32',
			rows: 1,
		})
	})
})

describe('writeProjectorWeights', () => {
	it('writes every tensor as the values it widens to, BF16, F16, and F32 alike, and refuses a header that lacks one with FORMAT', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const bytes = buildTinyProjector(projector)
		const header = readGGUFHeader(bytes)
		const weights = computeProjectorLayout(projector, 8, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		writeProjectorWeights(memory, bytes, header, weights)
		const regions = listProjectorRegions(weights)
		const matched = listProjectorShapes(projector).map(([name], index) => {
			const expected = readProjectorTensor(bytes, header, name)
			const region = regions[index]
			const offset = region?.offset ?? 0
			const actual =
				region?.format === 'BF16'
					? widenTensor(new Uint8Array(memory.buffer, offset, 2 * expected.length), 'BF16')
					: new Float32Array(memory.buffer, offset, expected.length)
			return matchesBits(actual, expected)
		})
		expect(matched.every(Boolean)).toBe(true)
		expect(header.tensors.find((tensor) => tensor.name === 'mm.2.weight')?.format).toBe('F16')
		expect(header.tensors.find((tensor) => tensor.name === 'mm.0.weight')?.format).toBe('BF16')
		const lacking = {
			...header,
			tensors: header.tensors.filter((tensor) => tensor.name !== 'mm.2.bias'),
		}
		expect(
			captureError(() => writeProjectorWeights(memory, bytes, lacking, weights)),
		).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('checkVisionContext', () => {
	it('admits a context whose memory holds the activations, and refuses a zero limit, uneven heads, and a short memory with ARGUMENT, also through checkContext', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const needed = computeVisionLayout(projector, 8).weights
		const pages = Math.ceil(needed / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		const context = { memory, strict: true, projector, limit: 8 }
		checkVisionContext(context)
		checkContext(context)
		const faults = [
			{ ...context, limit: 0 },
			{ ...context, projector: { ...projector, heads: 3 } },
			{ ...context, limit: 65_536 * pages },
		].map((variant) => {
			const fault = captureError(() => checkContext(variant))
			return isInferError(fault) ? fault.code : fault
		})
		expect(faults).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})
})

describe('checkVisionCommand', () => {
	it('refuses a decoder command on a vision context with ARGUMENT, naming the vision attention pass it runs, and passes a decoder context', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const decoder = createContext({
			architecture: TEST_ARCHITECTURE,
			limit: 4,
			compiled: false,
		})
		const refusal = captureError(() =>
			checkVisionCommand({ memory, strict: true, projector, limit: 1 }, 'attend'),
		)
		expect(refusal).toMatchObject({
			code: 'ARGUMENT',
			context: { command: 'attend' },
		})
		expect(String(refusal)).toContain('multiply and the vision attention pass')
		expect(captureError(() => checkVisionCommand(decoder, 'attend'))).toBeUndefined()
	})
})

describe('buildVisionAttendArguments', () => {
	it("returns a patch's fused row, the first rows' keys and values, its output row, and the pass over every patch", () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const context = { memory, strict: true, projector, limit: 8 }
		// At a limit of 8, the narrow projector places 32 patches: its fused rows start at element
		// 1024 and its output rows at element 2560, a fused row 48 elements and an output row 16.
		expect(buildVisionAttendArguments(context, { patches: 16 }, 3)).toStrictEqual([
			4 * (1024 + 3 * 48),
			4 * (1024 + 16),
			4 * (1024 + 32),
			4 * (2560 + 3 * 16),
			15,
			2,
			1,
			8,
			48,
			48,
			16,
			readFloatBits(1 / Math.sqrt(8)),
		])
		expect(buildVisionAttendArguments(context, { patches: 32 }, 31)[4]).toBe(31)
		expect(buildVisionAttendArguments(context, { patches: 1 }, 0)[4]).toBe(0)
	})

	it('refuses a decoder context, and patches or a patch outside the limit, with ARGUMENT', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const context = { memory, strict: true, projector, limit: 8 }
		const decoder = createContext({
			architecture: TEST_ARCHITECTURE,
			limit: 4,
			compiled: false,
		})
		const refusals = [
			captureError(() => buildVisionAttendArguments(decoder, { patches: 4 }, 0)),
			captureError(() => buildVisionAttendArguments(context, { patches: 0 }, 0)),
			captureError(() => buildVisionAttendArguments(context, { patches: 1.5 }, 0)),
			captureError(() => buildVisionAttendArguments(context, { patches: 33 }, 0)),
			captureError(() => buildVisionAttendArguments(context, { patches: 4 }, 4)),
			captureError(() => buildVisionAttendArguments(context, { patches: 4 }, -1)),
		]
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})
})

describe('buildVisionTileArguments', () => {
	it("returns the run's first fused row and output row, the pass over every patch, and the run's patches in place of the ratio", () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const context = { memory, strict: true, projector, limit: 8 }
		// At a limit of 8, the narrow projector places 32 patches: its fused rows start at element
		// 1024 and its output rows at element 2560, a fused row 48 elements and an output row 16.
		expect(buildVisionTileArguments(context, { patches: 20 }, 16, 4)).toStrictEqual([
			4 * (1024 + 16 * 48),
			4 * (1024 + 16),
			4 * (1024 + 32),
			4 * (2560 + 16 * 16),
			19,
			2,
			4,
			8,
			48,
			48,
			16,
			readFloatBits(1 / Math.sqrt(8)),
		])
		expect(buildVisionTileArguments(context, { patches: 32 }, 0, 32)[6]).toBe(32)
		expect(buildVisionTileArguments(context, { patches: 1 }, 0, 1)[4]).toBe(0)
	})

	it("refuses an empty or fractional run, one past the pass's patches, and what the patch's own arguments refuse, with ARGUMENT", () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const context = { memory, strict: true, projector, limit: 8 }
		const decoder = createContext({
			architecture: TEST_ARCHITECTURE,
			limit: 4,
			compiled: false,
		})
		const refusals = [
			captureError(() => buildVisionTileArguments(context, { patches: 20 }, 0, 0)),
			captureError(() => buildVisionTileArguments(context, { patches: 20 }, 0, 1.5)),
			captureError(() => buildVisionTileArguments(context, { patches: 20 }, 0, 21)),
			captureError(() => buildVisionTileArguments(context, { patches: 20 }, 16, 5)),
			captureError(() => buildVisionTileArguments(context, { patches: 20 }, 20, 1)),
			captureError(() => buildVisionTileArguments(context, { patches: 33 }, 0, 16)),
			captureError(() => buildVisionTileArguments(decoder, { patches: 4 }, 0, 4)),
		]
		expect(refusals).toMatchObject(refusals.map(() => ({ code: 'ARGUMENT' })))
		expect(String(refusals[3])).toContain('at least 1 patch, the last below the pass')
	})
})

describe('computeVisionRuns', () => {
	it("joins a share's whole patches into one run and runs each patch it covers in part alone", () => {
		expect(computeVisionRuns(2, 0, 40)).toStrictEqual([[0, 20, 0, 2]])
		expect(computeVisionRuns(2, 0, 64)).toStrictEqual([[0, 32, 0, 2]])
		expect(computeVisionRuns(2, 3, 35)).toStrictEqual([
			[1, 1, 1, 2],
			[2, 15, 0, 2],
			[17, 1, 0, 1],
		])
		expect(computeVisionRuns(2, 0, 3)).toStrictEqual([
			[0, 1, 0, 2],
			[1, 1, 0, 1],
		])
		expect(computeVisionRuns(12, 5, 7)).toStrictEqual([[0, 1, 5, 7]])
		expect(computeVisionRuns(2, 3, 3)).toStrictEqual([])
	})

	it('runs every item of a share once, in item order', () => {
		const shares = [
			[2, 0, 40],
			[2, 3, 34],
			[12, 5, 7],
			[12, 7, 400],
			[1, 0, 33],
			[3, 1, 98],
		] as const
		expect(
			shares.map(([heads, start, end]) =>
				computeVisionRuns(heads, start, end).flatMap(([patch, count, first, last]) =>
					Array.from({ length: count }, (_, member) => patch + member).flatMap((member) =>
						Array.from({ length: last - first }, (_, head) => member * heads + first + head),
					),
				),
			),
		).toStrictEqual(
			shares.map(([, start, end]) => Array.from({ length: end - start }, (_, at) => start + at)),
		)
	})
})

describe('emitPositions', () => {
	it('emits a loop over the window from position 0 to the last', () => {
		expect(emitPositions([0x01])).toStrictEqual([
			0x41, 0, 0x21, 20, 0x02, 0x40, 0x03, 0x40, 0x20, 20, 0x20, 19, 0x4a, 0x0d, 1, 0x01, 0x20, 20,
			0x41, 1, 0x6a, 0x21, 20, 0x0c, 0, 0x0b, 0x0b,
		])
	})
})

describe('emitMember', () => {
	it("guards a patch's step on the tile's size and points the query and target at its rows", () => {
		expect(emitMember(2, [0x01])).toStrictEqual([
			0x20, 69, 0x41, 2, 0x4a, 0x04, 0x40, 0x20, 35, 0x20, 8, 0x41, 8, 0x6c, 0x6a, 0x21, 18, 0x20,
			36, 0x20, 10, 0x41, 8, 0x6c, 0x6a, 0x21, 25, 0x01, 0x0b,
		])
	})
})

describe('emitTileItem', () => {
	it("guards each of the tile's patches in each of its four phases, and reads the window's end from the past", () => {
		const body = emitTileItem(true)
		expect(
			Array.from({ length: ATTEND_TILE }, (_, member) =>
				countSequence(body, [0x20, 69, 0x41, member, 0x4a, 0x04, 0x40]),
			),
		).toStrictEqual(Array.from({ length: ATTEND_TILE }, () => 4))
		expect(countSequence(body, [0x20, 4, 0x21, 19])).toBe(1)
	})

	it('calls the arithmetic exponential once per patch with no relaxed instruction in the strict mode, and the imported one in the fast mode', () => {
		const strict = emitTileItem(true)
		const fast = emitTileItem(false)
		expect(countSequence(strict, [0x10, 2])).toBe(ATTEND_TILE)
		expect(countSequence(strict, [0xfd, 0x85, 0x02])).toBe(0)
		expect(countSequence(fast, [0x10, 0])).toBe(ATTEND_TILE)
		expect(countSequence(fast, [0xfd, 0x85, 0x02])).toBeGreaterThan(0)
	})
})

describe('emitAttendTile', () => {
	it("declares attend's locals, then two i32 locals, ATTEND_TILE f32 peaks, ATTEND_TILE f64 masses, and the tile's size", () => {
		expect(
			[true, false].map((strict) =>
				countSequence(
					emitAttendTile(strict),
					[8, 14, 0x7f, 3, 0x7d, 2, 0x7c, 2, 0x7b, 2, 0x7f, 16, 0x7d, 16, 0x7c, 1, 0x7f],
				),
			),
		).toStrictEqual([1, 1])
	})

	it("joins the kernel module as its attendTile export, leaving the attend body's bytes in place", () => {
		const modules = [true, false].map((strict) => [...buildKernel(strict, false)])
		expect(
			[true, false].map((strict, index) => [
				countSequence(requireValue(modules[index], 'a module'), emitAttend(strict)),
				countSequence(requireValue(modules[index], 'a module'), emitAttendTile(strict)),
			]),
		).toStrictEqual([
			[1, 1],
			[1, 1],
		])
		expect(
			[true, false].map((strict) =>
				WebAssembly.Module.exports(new WebAssembly.Module(buildKernel(strict, false))).map(
					(entry) => entry.name,
				),
			),
		).toStrictEqual([
			[
				'multiply',
				'attend',
				'exponentiate',
				'gate',
				'multiplyBF16',
				'multiplyQ5_0',
				'multiplyQ8_0',
				'multiplyQ4_K',
				'multiplyQ6_K',
				'quantizeQ8_0',
				'quantizeQ8_K',
				'convolve',
				'recur',
				'attendTile',
				'quantizeQ8_0Share',
				'quantizeQ8_KShare',
				'multiplyTranspose',
				'multiplyTransposeBF16',
				'multiplyTransposeQ5_0',
				'multiplyTransposeQ8_0',
				'multiplyTransposeQ4_K',
				'multiplyTransposeQ6_K',
				'normalize',
				'rotate',
				'unit',
				'decay',
				'add',
				'experts',
				'scatterExperts',
				'activate',
				'bias',
				'center',
				'copy',
				'modulate',
			],
			[
				'multiply',
				'attend',
				'gate',
				'multiplyBF16',
				'multiplyQ5_0',
				'multiplyQ8_0',
				'multiplyQ4_K',
				'multiplyQ6_K',
				'quantizeQ8_0',
				'quantizeQ8_K',
				'convolve',
				'recur',
				'attendTile',
				'quantizeQ8_0Share',
				'quantizeQ8_KShare',
				'multiplyTranspose',
				'multiplyTransposeBF16',
				'multiplyTransposeQ5_0',
				'multiplyTransposeQ8_0',
				'multiplyTransposeQ4_K',
				'multiplyTransposeQ6_K',
				'normalize',
				'rotate',
				'unit',
				'decay',
				'add',
				'experts',
				'scatterExperts',
				'activate',
				'bias',
				'center',
				'copy',
				'modulate',
				'exponentiate',
			],
		])
	})
})

describe('computePatchOrder', () => {
	it('orders patches by token row, token column, row within the token, and column within it', () => {
		expect(computePatchOrder(4, 2, 2)).toStrictEqual([
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1],
			[0, 2],
			[0, 3],
			[1, 2],
			[1, 3],
		])
		expect(computePatchOrder(2, 2, 1)).toStrictEqual([
			[0, 0],
			[0, 1],
			[1, 0],
			[1, 1],
		])
	})
})

describe('writePatchRows', () => {
	it("writes each patch's values by channel, row, and column, in the merged order", () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const image = buildTinyImage(projector, 2, 1)
		const view = new Float32Array(8 * 12)
		writePatchRows(view, 0, image, projector)
		const plane = 8 * 4
		// Position 1 is the patch at row 0, column 1, and position 4 the patch at row 0, column 2.
		expect([view[12], view[12 + 5], view[48 + 10]]).toStrictEqual([
			image.values[2],
			image.values[plane + 3],
			image.values[2 * plane + 8 + 4],
		])
	})
})

describe('computePatchPositions', () => {
	it('copies a grid of the table side in the merged order, and resizes another grid bilinearly with aligned corners', () => {
		const projector = {
			...requireValue(TINY_PROJECTORS[0], 'a projector').projector,
			dimension: 1,
			patch: 1,
			merge: 1,
			size: 2,
		}
		const view = Float32Array.of(0, 1, 2, 3)
		expect(Array.from(computePatchPositions(view, 0, projector, 2, 2))).toStrictEqual([0, 1, 2, 3])
		expect(Array.from(computePatchPositions(view, 0, projector, 3, 3))).toStrictEqual([
			0, 0.5, 1, 1, 1.5, 2, 2, 2.5, 3,
		])
		const multiLane = {
			...projector,
			dimension: 4,
			patch: 2,
			merge: 2,
			size: 4,
		}
		const multiTable = Float32Array.from({ length: 16 }, (_, idx) => (idx - 7) * 0.25)
		const resized = computePatchPositions(multiTable, 0, multiLane, 4, 2)
		expect(resized).toHaveLength(4 * 2 * 4)
		expect(resized.every(Number.isFinite)).toBe(true)
	})
})

describe('computePatchAngles', () => {
	it('turns the first quarter of pairs by the row and the second by the column, stepping each by 10000^(-4 / head)', () => {
		const angles = computePatchAngles(8, 2, 2, 2)
		const step = Math.fround(10_000 ** -0.5)
		// Position 1 is the patch at row 0, column 1; position 2 the patch at row 1, column 0.
		expect(Array.from(angles.subarray(8, 16))).toStrictEqual(
			[0, Math.fround(0 * step), 1, step].flatMap((angle) => [
				Math.fround(Math.cos(angle)),
				Math.fround(Math.sin(angle)),
			]),
		)
		expect(Array.from(angles.subarray(16, 24))).toStrictEqual(
			[1, step, 0, 0].flatMap((angle) => [
				Math.fround(Math.cos(angle)),
				Math.fround(Math.sin(angle)),
			]),
		)
		const asym = computePatchAngles(12, 4, 2, 2)
		expect(asym).toHaveLength(4 * 2 * 12)
		expect(asym.every(Number.isFinite)).toBe(true)
	})
})

describe('rotatePatchRows', () => {
	it('turns the query and key pairs by their angles in single precision and leaves the values', () => {
		const view = Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
		const angles = Float32Array.of(0, 1, 1, 0, 0, 0, 0, 0)
		rotatePatchRows(view, 0, angles, 1, 1, 4)
		// Pair 0 turns by a quarter turn (cos 0, sin 1), and pair 1 not at all (cos 1, sin 0).
		expect(Array.from(view)).toStrictEqual([-3, 2, 1, 4, -7, 6, 5, 8, 9, 10, 11, 12])
	})
})

describe('writeLayerNormRows', () => {
	it('centers, scales, gains, and shifts each row in single precision steps', () => {
		const view = Float32Array.of(1, 2, 3, 4, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)
		writeLayerNormRows(view, 4, 12, 0, 16, 1, 4, 0)
		const scale = Math.fround(1 / Math.fround(Math.sqrt(1.25)))
		expect(Array.from(view.subarray(16, 20))).toStrictEqual(
			[-1.5, -0.5, 0.5, 1.5].map((value) => Math.fround(Math.fround(value * scale) * 2)),
		)
	})

	it('writes the same bits across rows through a caller scratch, a short scratch, and none', () => {
		const wide = new Float32Array(8)
		const short = new Float32Array(3)
		const bits = [undefined, wide, short].map((scratch) => {
			const view = Float32Array.from({ length: 64 }, (_, at) => Math.sin(at * 0.9) * 3)
			writeLayerNormRows(view, 0, 8, 16, 40, 3, 8, 1e-5, scratch)
			return [...new Uint32Array(view.buffer)]
		})
		expect(bits[1]).toStrictEqual(bits[0])
		expect(bits[2]).toStrictEqual(bits[0])
		expect(Array.from(wide).some((value) => value !== 0)).toBe(true)
		expect(Array.from(short)).toStrictEqual([0, 0, 0])
	})
})

describe('computeGELU', () => {
	it("returns llama.cpp's half-precision table GELU: 0 at -10 and below, the input at 10 and above, and the rounded tanh form between", () => {
		expect([
			computeGELU(-10),
			computeGELU(-12),
			computeGELU(10),
			computeGELU(12),
			computeGELU(0),
		]).toStrictEqual([0, 0, 10, 12, 0])
		expect([computeGELU(1), computeGELU(-1)]).toStrictEqual([0.84130859375, -0.1588134765625])
		expect(computeGELU(1.0001)).toBe(computeGELU(1))
		expect(computeGELU(9.99)).toBe(9.9921875)
	})
})

describe('narrowHalf', () => {
	it('returns the half-precision bits nearest a single-precision value, ties to even, overflow to infinity, and NaN quiet', () => {
		expect(
			[
				0x3f80_0000, 0x3f80_1000, 0x3f80_3000, 0xbf80_2000, 0x3300_0000, 0x3340_0000, 0x477f_efff,
				0x477f_f000, 0x8000_0000, 0x0000_0001, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0xffff_ffff,
			].map((bits) => narrowHalf(bits)),
		).toStrictEqual([
			0x3c00, 0x3c00, 0x3c02, 0xbc01, 0x0000, 0x0001, 0x7bff, 0x7c00, 0x8000, 0x0000, 0x7c00,
			0xfc00, 0x7e00, 0xfe00,
		])
	})
})

describe('buildGELUTable', () => {
	it('holds what computeGELU gives every number inside the limits that rounds to each half-precision value, at its 16 bits', () => {
		const table = buildGELUTable()
		expect(table).toHaveLength(0x1_0000)
		expect([table[0x3c00], table[0xbc00], table[0x0000], table[0x48ff]]).toStrictEqual([
			0.84130859375, -0.1588134765625, 0, 9.9921875,
		])
		expect(Object.is(table[0x8000], -0)).toBe(true)
		expect(table[0x7e00]).toBeNaN()
		expect([Object.is(table[0xc900], -0), table[0x4900]]).toStrictEqual([true, 10])
	})
})

describe('computeTableGELU', () => {
	it("returns computeGELU's value, and `narrowHalf` the bits roundHalf rounds to, on every half-precision value, each midpoint and its neighbours, and the limits", () => {
		const middles = new Uint32Array(
			Float32Array.from(
				{ length: 0x7c00 },
				(_, bits) => (widenHalf(bits) + Math.min(widenHalf(bits + 1), 65_536)) / 2,
			).buffer,
		)
		const limits = new Uint32Array(
			Float32Array.of(10, -10, 10.5, -10.5, 65_519, 65_520, -65_520, 1e6, -1e6).buffer,
		)
		const words = Uint32Array.from([
			...new Uint32Array(
				Float32Array.from({ length: 0x1_0000 }, (_, bits) => widenHalf(bits)).buffer,
			),
			...[...middles].flatMap((word) =>
				[word - 1, word, word + 1].flatMap((step) => [step, step + 0x8000_0000]),
			),
			...[...limits].flatMap((word) => [word - 1, word, word + 1]),
			0x0000_0001,
			0x007f_ffff,
			0x8000_0001,
			0x807f_ffff,
			0x7f7f_ffff,
			0xff7f_ffff,
			0x7fc0_0001,
			0xffff_ffff,
			0x7f80_0001,
		])
		const inputs = new Float32Array(words.buffer)
		const table = buildGELUTable()
		expect(inputs).toHaveLength(256_036)
		expect(
			Array.from(inputs).filter(
				(value, index) => !Object.is(widenHalf(narrowHalf(words[index] ?? 0)), roundHalf(value)),
			),
		).toStrictEqual([])
		expect(
			Array.from(inputs).filter(
				(value, index) =>
					!Object.is(computeTableGELU(table, value, words[index] ?? 0), computeGELU(value)),
			),
		).toStrictEqual([])
		expect(computeTableGELU(table, 1, 0x3f80_0000)).toBe(0.84130859375)
	})
})

describe('emitGELU', () => {
	it.each([true, false])(
		'runs the activate export to computeTableGELU bit for bit over every half value, its rounding ties, the limits, zeros, subnormals, NaNs, and infinities, in two shares, strict %s',
		(strict) => {
			const probes = buildGELUProbes()
			const table = buildGELUTable()
			const pages = Math.ceil((4 * (0x1_0000 + probes.length)) / 65_536)
			const memory = new WebAssembly.Memory({
				initial: pages,
				maximum: pages,
			})
			new Float32Array(memory.buffer).set(table, 0)
			new Uint32Array(memory.buffer).set(probes, 0x1_0000)
			const instance = new WebAssembly.Instance(
				new WebAssembly.Module(buildKernel(strict, false)),
				{ env: { memory, exp: Math.exp } },
			)
			const activate = readExport(instance, 'activate')
			activate(4 * 0x1_0000, 0, 0, 1001)
			activate(4 * 0x1_0000, 0, 1001, probes.length)
			const inputs = new Float32Array(probes.buffer)
			const expected = Float32Array.from(inputs, (value, index) =>
				computeTableGELU(table, value, probes[index] ?? 0),
			)
			const actual = new Float32Array(memory.buffer, 4 * 0x1_0000, probes.length)
			expect(probes.length % 4).toBe(3)
			expect(matchesBits(actual, expected)).toBe(true)
			expect(matchesBits(actual, inputs)).toBe(false)
		},
	)
})

describe('emitBias and biasRows', () => {
	it('adds the bias row to each row in single precision', () => {
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const view = new Float32Array(memory.buffer)
		view.set([1, 2, 3, 4, 5, 6], 0)
		view.set([0.5, -1, 2 ** -30], 8)
		biasRows(memory, 0, 32, 3, 1, 2)
		expect(Array.from(view.subarray(0, 6))).toStrictEqual([1, 2, 3, 4.5, 4, 6])
	})

	it.each([true, false])(
		'runs the bias export to biasRows bit for bit over widths 1, 4, 7, and 19, strict %s',
		(strict) => {
			const module = new WebAssembly.Module(buildKernel(strict, false))
			for (const width of [1, 4, 7, 19]) {
				const memory = new WebAssembly.Memory({
					initial: 1,
					maximum: 1,
				})
				const twin = new WebAssembly.Memory({ initial: 1, maximum: 1 })
				const values = Float32Array.from({ length: 4096 }, (_, at) => Math.sin(at * 0.37) * 3)
				new Float32Array(memory.buffer).set(values)
				new Float32Array(twin.buffer).set(values)
				const instance = new WebAssembly.Instance(module, {
					env: { memory, exp: Math.exp },
				})
				readExport(instance, 'bias')(64, 8192, width, 1, 5)
				biasRows(twin, 64, 8192, width, 1, 5)
				const written = new Float32Array(memory.buffer)
				expect(matchesBits(written, new Float32Array(twin.buffer))).toBe(true)
				expect(matchesBits(written.subarray(0, 4096), values)).toBe(false)
			}
		},
	)
})

describe('emitLayerNorm', () => {
	it.each([true, false])(
		'runs the center export to writeLayerNormRows bit for bit over widths 1, 3, 4, 16, and 37, apart and in place, strict %s',
		(strict) => {
			const module = new WebAssembly.Module(buildKernel(strict, false))
			const [epsLo, epsHi] = splitFloat64(1e-6)
			for (const width of [1, 3, 4, 16, 37]) {
				for (const target of [1024, 256]) {
					const memory = new WebAssembly.Memory({
						initial: 1,
						maximum: 1,
					})
					const twin = new WebAssembly.Memory({
						initial: 1,
						maximum: 1,
					})
					const values = Float32Array.from(
						{ length: 4096 },
						(_, at) => Math.sin(at * 0.61) * 2 + Math.cos(at * 0.11),
					)
					new Float32Array(memory.buffer).set(values)
					new Float32Array(twin.buffer).set(values)
					const instance = new WebAssembly.Instance(module, {
						env: { memory, exp: Math.exp },
					})
					readExport(instance, 'center')(0, 256, 1024, 4 * target, width, epsLo, epsHi, 0, 5)
					writeLayerNormRows(new Float32Array(twin.buffer), 0, 64, 256, target, 5, width, 1e-6)
					const written = new Float32Array(memory.buffer)
					expect(matchesBits(written, new Float32Array(twin.buffer))).toBe(true)
					expect(matchesBits(written.subarray(0, 4096), values)).toBe(false)
				}
			}
		},
	)
})

describe('emitCopy and copyRows', () => {
	it('copies each row of words unchanged, NaN payloads and -0 among them', () => {
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const words = new Uint32Array(memory.buffer)
		words.set([0x7f80_0001, 0x8000_0000, 7, 8], 0)
		copyRows(memory, 64, 0, 8, 16, 8, 0, 2)
		expect(Array.from(words.subarray(16, 22))).toStrictEqual([0x7f80_0001, 0x8000_0000, 0, 0, 7, 8])
	})

	it.each([true, false])(
		'runs the copy export to copyRows bit for bit over rows of 1, 4, 5, and 9 words, strict %s',
		(strict) => {
			const module = new WebAssembly.Module(buildKernel(strict, false))
			for (const width of [1, 4, 5, 9]) {
				const memory = new WebAssembly.Memory({
					initial: 1,
					maximum: 1,
				})
				const twin = new WebAssembly.Memory({ initial: 1, maximum: 1 })
				const values = Uint32Array.from({ length: 4096 }, (_, at) =>
					at % 3 === 0
						? 0x7f80_0001 + at
						: at % 3 === 1
							? 0x8000_0000
							: Math.imul(at, 0x9e37_79b1) >>> 0,
				)
				new Uint32Array(memory.buffer).set(values)
				new Uint32Array(twin.buffer).set(values)
				const instance = new WebAssembly.Instance(module, {
					env: { memory, exp: Math.exp },
				})
				const args: readonly [number, number, number, number, number] = [
					4 * 2048,
					4 * 16,
					4 * width,
					4 * (width + 3),
					4 * (width + 1),
				]
				readExport(instance, 'copy')(...args, 0, 6)
				copyRows(twin, ...args, 0, 6)
				const written = new Uint32Array(memory.buffer)
				expect(written).toStrictEqual(new Uint32Array(twin.buffer))
				expect(written[2048]).toBe(values[16])
				expect(written.subarray(0, 4096)).not.toStrictEqual(values)
			}
		},
	)
})

describe('buildActivateArguments', () => {
	it('returns the slice and table byte addresses, and refuses a decoder context, a slice or a table outside memory, and invalid bounds, with ARGUMENT', () => {
		const context = createVisionContext({ compiled: false })
		const { table } = computeVisionLayout(context.projector, context.limit)
		const bytes = context.memory.buffer.byteLength
		expect(buildActivateArguments(context, { target: 16, length: 32 })).toStrictEqual([
			64,
			4 * table,
		])
		const small = {
			...context,
			memory: new WebAssembly.Memory({ initial: 1, maximum: 1 }),
		}
		const refusals = [
			captureError(() =>
				buildActivateArguments(createContext({ compiled: false }), {
					target: 0,
					length: 4,
				}),
			),
			captureError(() =>
				buildActivateArguments(context, {
					target: bytes / 4 - 3,
					length: 4,
				}),
			),
			captureError(() => buildActivateArguments(context, { target: 0, length: 0 })),
			captureError(() => buildActivateArguments(context, { target: -1, length: 4 })),
			captureError(() => buildActivateArguments(context, { target: 0.5, length: 4 })),
			captureError(() => buildActivateArguments(small, { target: 0, length: 4 })),
		]
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual(
			Array.from({ length: 6 }, () => 'ARGUMENT'),
		)
	})

	it('refuses a slice that overlaps the GELU table with ARGUMENT, and admits slices that end at its start or begin at its end', () => {
		const context = createVisionContext({ compiled: false })
		const { table } = computeVisionLayout(context.projector, context.limit)
		const before = buildActivateArguments(context, {
			target: table - 16,
			length: 16,
		})
		const after = buildActivateArguments(context, {
			target: table + 0x1_0000,
			length: 16,
		})
		expect([before, after]).toStrictEqual([
			[4 * (table - 16), 4 * table],
			[4 * (table + 0x1_0000), 4 * table],
		])
		const refusals = [
			{ target: table - 16, length: 17 },
			{ target: table, length: 16 },
			{ target: table + 0x1_0000 - 1, length: 1 },
			{ target: table - 16, length: 0x1_0000 + 32 },
		].map((entry) => captureError(() => buildActivateArguments(context, entry)))
		expect(refusals).toMatchObject(Array.from({ length: 4 }, () => ({ code: 'ARGUMENT' })))
		expect(refusals.every((fault) => fault instanceof InferError)).toBe(true)
	})
})

describe('buildBiasArguments', () => {
	it('returns the target and bias byte addresses and the width, and refuses a command outside memory or with invalid bounds, with ARGUMENT', () => {
		const context = createContext({ compiled: false })
		const bytes = context.memory.buffer.byteLength
		const command = { bias: 256, target: 16, width: 8, count: 3 }
		expect(buildBiasArguments(context, command)).toStrictEqual([64, 256, 8])
		const refusals = [
			{ ...command, bias: 258 },
			{ ...command, bias: -4 },
			{ ...command, bias: bytes - 4 },
			{ ...command, target: 1.5 },
			{ ...command, target: bytes / 4 - 16 },
			{ ...command, width: 0 },
			{ ...command, count: 0 },
		].map((entry) => captureError(() => buildBiasArguments(context, entry)))
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual(
			Array.from({ length: 7 }, () => 'ARGUMENT'),
		)
	})

	it('refuses a bias row that overlaps the target rows with ARGUMENT, and admits bias rows that end at their start or begin at their end', () => {
		const context = createContext({ compiled: false })
		// The target rows span bytes 64 to 160, and the bias row spans 32 bytes.
		const command = { bias: 256, target: 16, width: 8, count: 3 }
		const below = buildBiasArguments(context, { ...command, bias: 32 })
		const above = buildBiasArguments(context, { ...command, bias: 160 })
		expect([below, above]).toStrictEqual([
			[64, 32, 8],
			[64, 160, 8],
		])
		const refusals = [
			{ ...command, bias: 36 },
			{ ...command, bias: 64 },
			{ ...command, bias: 100 },
			{ ...command, bias: 156 },
		].map((entry) => captureError(() => buildBiasArguments(context, entry)))
		expect(refusals).toMatchObject(Array.from({ length: 4 }, () => ({ code: 'ARGUMENT' })))
		expect(refusals.every((fault) => fault instanceof InferError)).toBe(true)
	})
})

describe('buildCenterArguments', () => {
	it('returns the byte addresses, the width, and the epsilon words, admits rows in place or apart, and refuses a partial overlap, invalid bounds, and a command outside memory, with ARGUMENT', () => {
		const context = createContext({ compiled: false })
		const bytes = context.memory.buffer.byteLength
		const command = {
			gain: 0,
			bias: 256,
			source: 512,
			target: 1024,
			rows: 3,
			width: 16,
			epsilon: 1e-6,
		}
		expect(buildCenterArguments(context, command)).toStrictEqual([
			0,
			256,
			2048,
			4096,
			16,
			...splitFloat64(1e-6),
		])
		expect(buildCenterArguments(context, { ...command, target: 512 })[3]).toBe(2048)
		expect(buildCenterArguments(context, { ...command, target: 560 })[3]).toBe(2240)
		expect(buildCenterArguments(context, { ...command, target: 464 })[3]).toBe(1856)
		const refusals = [
			{ ...command, target: 520 },
			{ ...command, target: 500 },
			{ ...command, gain: 2 },
			{ ...command, bias: 6 },
			{ ...command, epsilon: -1 },
			{ ...command, epsilon: Number.NaN },
			{ ...command, rows: 0 },
			{ ...command, width: 0 },
			{ ...command, source: bytes / 4 - 16 },
			{ ...command, gain: bytes - 32 },
		].map((entry) => captureError(() => buildCenterArguments(context, entry)))
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual(
			Array.from({ length: 10 }, () => 'ARGUMENT'),
		)
	})

	it('refuses a gain or bias row that overlaps the target rows with ARGUMENT, and admits rows that end at their start or begin at their end', () => {
		const context = createContext({ compiled: false })
		// The target rows span bytes 4096 to 4288, and each gain or bias row spans 64 bytes.
		const command = {
			gain: 0,
			bias: 256,
			source: 512,
			target: 1024,
			rows: 3,
			width: 16,
			epsilon: 1e-6,
		}
		const below = buildCenterArguments(context, {
			...command,
			gain: 4032,
			bias: 4032,
		})
		const above = buildCenterArguments(context, {
			...command,
			gain: 4288,
			bias: 4288,
		})
		expect([below.slice(0, 4), above.slice(0, 4)]).toStrictEqual([
			[4032, 4032, 2048, 4096],
			[4288, 4288, 2048, 4096],
		])
		const refusals = [
			{ ...command, gain: 4036 },
			{ ...command, gain: 4096 },
			{ ...command, gain: 4284 },
			{ ...command, bias: 4036 },
			{ ...command, bias: 4096 },
			{ ...command, bias: 4284 },
		].map((entry) => captureError(() => buildCenterArguments(context, entry)))
		expect(refusals).toMatchObject(Array.from({ length: 6 }, () => ({ code: 'ARGUMENT' })))
		expect(refusals.every((fault) => fault instanceof InferError)).toBe(true)
	})
})

describe('buildCopyArguments', () => {
	it('returns byte addresses and steps, admits a target at or before an overlapping source, and refuses an upward overlap, overlapping rows, invalid bounds, and a command outside memory, with ARGUMENT', () => {
		const context = createContext({ compiled: false })
		const bytes = context.memory.buffer.byteLength
		const command = {
			source: 0,
			target: 64,
			width: 16,
			count: 2,
			stride: 16,
			pitch: 32,
		}
		expect(buildCopyArguments(context, command)).toStrictEqual([256, 0, 64, 128, 64])
		expect(
			buildCopyArguments(context, {
				source: 64,
				target: 48,
				width: 16,
				count: 2,
				stride: 16,
				pitch: 16,
			}),
		).toStrictEqual([192, 256, 64, 64, 64])
		expect(
			buildCopyArguments(context, {
				source: 0,
				target: 100,
				width: 16,
				count: 1,
				stride: 0,
				pitch: 0,
			}),
		).toStrictEqual([400, 0, 64, 0, 0])
		const refusals = [
			{
				source: 0,
				target: 8,
				width: 16,
				count: 1,
				stride: 16,
				pitch: 16,
			},
			{
				source: 10,
				target: 0,
				width: 10,
				count: 3,
				stride: 10,
				pitch: 30,
			},
			{ ...command, stride: 8 },
			{ ...command, pitch: 8 },
			{ ...command, width: 0 },
			{ ...command, count: 0 },
			{ ...command, source: -1 },
			{ ...command, source: bytes / 4 - 16 },
			{ ...command, target: bytes / 4 - 16 },
		].map((entry) => captureError(() => buildCopyArguments(context, entry)))
		expect(refusals.map((fault) => (isInferError(fault) ? fault.code : fault))).toStrictEqual(
			Array.from({ length: 9 }, () => 'ARGUMENT'),
		)
	})
})

describe('checkEncoderOptions', () => {
	it('refuses a shared executor over an unshared memory and a digest that is no SHA-256 in one refusal, with ARGUMENT', async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		const shared = { ...options.executor, shared: true }
		const fault = captureError(() =>
			checkEncoderOptions({
				...options,
				executor: shared,
				digest: 'abc',
			}),
		)
		await options.executor.destroy()
		expect(fault).toMatchObject({ code: 'ARGUMENT' })
		expect(String(fault)).toContain(
			'not 64 lowercase hexadecimal characters; the executor needs a shared memory',
		)
	})
})

describe('checkEncoderImage', () => {
	it('names every fault of an image in one refusal, with ARGUMENT', () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const image = buildTinyImage(projector, 2, 2)
		const fault = captureError(() =>
			checkEncoderImage(
				{
					grid: { ...image.grid, columns: 3 },
					values: new Float32Array(2),
				},
				projector,
				3,
			),
		)
		expect(fault).toMatchObject({ code: 'ARGUMENT' })
		expect(String(fault)).toContain(
			'the grid counts 3 by 2 tokens, not 2 by 2; the image takes 6 tokens, more than the limit of 3; values holds 2 values',
		)
	})
})

describe('updateSHA256', () => {
	it('gives the digest of each standard example through finishSHA256', () => {
		expect(
			SHA256_VECTORS.map(([text, repeat]) =>
				finishSHA256(updateSHA256(SHA256_START, UTF8_ENCODER.encode(text.repeat(repeat)))),
			),
		).toStrictEqual(SHA256_VECTORS.map(([, , digest]) => digest))
	})

	it('gives the crypto.subtle digest of seeded bytes at every length from 0 to 256 bytes', async () => {
		const random = seededRandom(7)
		const inputs = Array.from({ length: 257 }, (_, length) =>
			Uint8Array.from(drawIntegers(random, length, 0, 255)),
		)
		const expected = await Promise.all(
			inputs.map(async (bytes) =>
				encodeHex(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))),
			),
		)
		expect(inputs.map((bytes) => finishSHA256(updateSHA256(SHA256_START, bytes)))).toStrictEqual(
			expected,
		)
	})

	it('returns the one-call state for an input split at every offset or absorbed a byte at a time', () => {
		const bytes = Uint8Array.from(drawIntegers(seededRandom(11), 200, 0, 255))
		const whole = updateSHA256(SHA256_START, bytes)
		expect(whole).toMatchObject({ length: 200, tail: bytes.slice(192) })
		expect(
			Array.from({ length: 201 }, (_, at) =>
				updateSHA256(updateSHA256(SHA256_START, bytes.subarray(0, at)), bytes.subarray(at)),
			),
		).toStrictEqual(Array.from({ length: 201 }, () => whole))
		expect(
			bytes.reduce((state, byte) => updateSHA256(state, Uint8Array.of(byte)), SHA256_START),
		).toStrictEqual(whole)
	})

	it('gives the same state through absorbSHA256, from any state before it', async () => {
		const bytes = Uint8Array.from(drawIntegers(seededRandom(13), 300, 0, 255))
		const first = await absorbSHA256(SHA256_START, bytes.subarray(0, 90))
		expect(await absorbSHA256(first, bytes.subarray(90))).toStrictEqual(
			updateSHA256(SHA256_START, bytes),
		)
	})

	it('returns a state that keeps its tail when the caller refills a reused Node Buffer', async () => {
		const buffer = Buffer.alloc(100, 1)
		const first = updateSHA256(SHA256_START, buffer)
		buffer.fill(2)
		const digest = finishSHA256(updateSHA256(first, buffer))
		const bytes = Uint8Array.from({ length: 200 }, (_, index) => (index < 100 ? 1 : 2))
		expect(digest).toBe(encodeHex(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))))
	})

	it('returns a fresh frozen state and changes neither argument', () => {
		const bytes = Uint8Array.from({ length: 100 }, (_, index) => index)
		const state = updateSHA256(SHA256_START, bytes.subarray(0, 30))
		const words = [...state.words]
		const tail = Array.from(state.tail)
		const next = updateSHA256(state, bytes.subarray(30))
		expect(next).not.toBe(state)
		expect(Object.isFrozen(next)).toBe(true)
		expect([state.words, Array.from(state.tail), state.length]).toStrictEqual([words, tail, 30])
		expect(Array.from(bytes)).toStrictEqual(Array.from({ length: 100 }, (_, index) => index))
		expect([SHA256_START.length, SHA256_START.tail.length]).toStrictEqual([0, 0])
	})
})

describe('finishSHA256', () => {
	it('digests the start state as the empty message and leaves the state unchanged', () => {
		const state = updateSHA256(SHA256_START, UTF8_ENCODER.encode('abc'))
		expect(finishSHA256(SHA256_START)).toBe(
			'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
		)
		const digest = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
		expect([finishSHA256(state), finishSHA256(state)]).toStrictEqual([digest, digest])
		expect([Array.from(state.tail), state.length]).toStrictEqual([[97, 98, 99], 3])
	})
})

describe('compressSHA256', () => {
	it('returns the words it takes for no blocks', () => {
		expect(compressSHA256(SHA256_START.words, new Uint8Array(0), 0, 0)).toStrictEqual(
			SHA256_START.words,
		)
	})

	it('reads each block from its start byte, through a view at its own offset', () => {
		const block = Uint8Array.from({ length: 64 }, (_, index) => index * 3)
		const padded = Uint8Array.from([7, 7, 7, ...block, 9])
		const words = compressSHA256(SHA256_START.words, block, 0, 1)
		expect(words).not.toStrictEqual(SHA256_START.words)
		expect(compressSHA256(SHA256_START.words, padded, 3, 1)).toStrictEqual(words)
		expect(compressSHA256(SHA256_START.words, padded.subarray(3), 0, 1)).toStrictEqual(words)
	})

	it('gives the block-by-block chained words for 0, 1, 2, and 16 blocks through one reused schedule', () => {
		const bytes = Uint8Array.from(drawIntegers(seededRandom(19), 16 * 64 + 6, 0, 255))
		const counts = [0, 1, 2, 16]
		const direct = counts.map((blocks) => compressSHA256(SHA256_START.words, bytes, 0, blocks))
		const chained = counts.map((blocks) =>
			Array.from({ length: blocks }, (_, block) => block).reduce<readonly number[]>(
				(words, block) => compressSHA256(words, bytes, block * 64, 1),
				SHA256_START.words,
			),
		)
		expect(direct).toStrictEqual(chained)
		expect(updateSHA256(SHA256_START, bytes).words).toStrictEqual(direct[3])
	})

	it('gives the FIPS 180-4 digests of the one-block and two-block examples from their padded blocks', () => {
		const abc = new Uint8Array(64)
		abc.set([97, 98, 99, 0x80])
		abc[63] = 24
		const two = new Uint8Array(128)
		two.set(UTF8_ENCODER.encode('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'))
		two[56] = 0x80
		two[126] = 0x01
		two[127] = 0xc0
		const digests = [
			compressSHA256(SHA256_START.words, abc, 0, 1),
			compressSHA256(SHA256_START.words, two, 0, 2),
		].map((words) => words.map((word) => word.toString(16).padStart(8, '0')).join(''))
		expect(digests).toStrictEqual([
			'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
			'248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
		])
	})
})

const CACHE_NORMALS = [1, -2.5, 0.1, 3.140625, 65504, 65520, 1e6, -1e6, 6e-5, 1e-6, 1e-40]

const CACHE_SPECIALS = [2 ** -24, 2 ** -25, 0, -0, Number.NaN, Infinity, -Infinity]

describe('writeCacheRow', () => {
	it('narrows every F16 row value to the bits narrowHalf gives its single-precision bits, overflow and specials included', () => {
		const values = Float32Array.from([...CACHE_NORMALS, ...CACHE_SPECIALS])
		const page: BatchPage = {
			id: 0,
			format: 'F16',
			block: 1,
			buffer: new ArrayBuffer(4 * values.length),
			stride: 2 * values.length,
		}
		writeCacheRow(page, 0, false, 0, values, 0, values.length)
		const halves = Array.from(new Uint16Array(page.buffer, 0, values.length))
		expect(LITTLE_ENDIAN).toBe(true)
		expect(halves).toStrictEqual(Array.from(values, (value) => narrowHalf(readFloatBits(value))))
		expect(halves.slice(4, 8)).toStrictEqual([0x7bff, 0x7c00, 0x7c00, 0xfc00])
		expect(halves.slice(11)).toStrictEqual([1, 0, 0, 0x8000, 0x7e00, 0x7c00, 0xfc00])
	})

	it('reads a source subarray at its own byte offset and writes 0 past a short source', () => {
		const page: BatchPage = {
			id: 0,
			format: 'F16',
			block: 2,
			buffer: new ArrayBuffer(32),
			stride: 8,
		}
		new Uint8Array(page.buffer).fill(0xff)
		writeCacheRow(page, 0, true, 1, Float32Array.of(9, 9, 1.5, -3).subarray(2), 0, 4)
		writeCacheRow(page, 0, false, 0, Float32Array.of(1, 2), 1, 4)
		writeCacheRow(page, 0, false, 1, Float32Array.of(1, 2), 5, 4)
		expect(Array.from(new Uint16Array(page.buffer))).toStrictEqual([
			0x4000, 0, 0, 0, 0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff, 0x3e00, 0xc200, 0, 0,
		])
	})

	it('writes and reads back an odd-based F16 row through the DataView fallback with the same bits', () => {
		const values = Float32Array.from([...CACHE_NORMALS, ...CACHE_SPECIALS])
		const stride = 2 * values.length + 1
		const page: BatchPage = {
			id: 0,
			format: 'F16',
			block: 2,
			buffer: new ArrayBuffer(4 * stride),
			stride,
		}
		writeCacheRow(page, 0, false, 1, values, 0, values.length)
		const view = new DataView(page.buffer)
		const halves = Array.from(values, (value) => narrowHalf(readFloatBits(value)))
		const widened = Float32Array.from(halves, (half) => widenHalf(half))
		const target = new Float32Array(values.length)
		readCacheRow(page, 0, false, 1, target, 0, values.length)
		expect(
			Array.from({ length: values.length }, (_, at) => view.getUint16(stride + 2 * at, true)),
		).toStrictEqual(halves)
		expect(new Uint32Array(target.buffer)).toStrictEqual(new Uint32Array(widened.buffer))
	})

	it('writes 512 rows of 512 F16 halves in under 30 ms', () => {
		const span = 512
		const page: BatchPage = {
			id: 0,
			format: 'F16',
			block: 512,
			buffer: new ArrayBuffer(4 * 512 * span),
			stride: 2 * span,
		}
		const source = Float32Array.from({ length: 512 * span }, (_, at) => Math.sin(at) * 100)
		for (let row = 0; row < 512; row += 1) {
			writeCacheRow(page, 0, false, row, source, row * span, span)
		}
		const started = performance.now()
		for (let row = 0; row < 512; row += 1) {
			writeCacheRow(page, 0, true, row, source, row * span, span)
		}
		const elapsed = performance.now() - started
		const last = new Uint16Array(page.buffer, (512 + 511) * 2 * span, span)
		expect(elapsed).toBeLessThan(30)
		expect(Array.from(last)).toStrictEqual(
			Array.from(source.subarray(511 * span), (value) => narrowHalf(readFloatBits(value))),
		)
	})
})

describe('readCacheRow', () => {
	it('widens all 65,536 halves of an even-based F16 row to the bits widenHalf gives', () => {
		const page: BatchPage = {
			id: 0,
			format: 'F16',
			block: 1,
			buffer: new ArrayBuffer(4 * 65_536),
			stride: 2 * 65_536,
		}
		const halves = new Uint16Array(page.buffer, 0, 65_536)
		halves.set(Array.from(halves.keys()))
		const target = new Float32Array(65_536)
		readCacheRow(page, 0, false, 0, target, 0, 65_536)
		const widened = Float32Array.from(halves, (half) => widenHalf(half))
		expect(new Uint32Array(target.buffer)).toStrictEqual(new Uint32Array(widened.buffer))
	})
})

describe('buildKernel', () => {
	it('takes strict and shared alone, builds two valid modules, and emits relaxed SIMD in the fast module alone', () => {
		const strict = buildKernel(true, false)
		const fast = buildKernel(false, false)
		const relaxed = [WASM_SIMD.madd, 0x112, WASM_SIMD.i32RelaxedDotAdd]
		const counts = relaxed.map((code) => countSequence([...strict], emitSimd(code)))
		expect(buildKernel.length).toBe(2)
		expect([WebAssembly.validate(strict), WebAssembly.validate(fast)]).toStrictEqual([true, true])
		expect(relaxed.map((code) => emitSimd(code))).toStrictEqual([
			[0xfd, 0x85, 0x02],
			[0xfd, 0x92, 0x02],
			[0xfd, 0x93, 0x02],
		])
		expect(counts).toStrictEqual([0, 0, 0])
		expect(countSequence([...fast], emitSimd(WASM_SIMD.i32RelaxedDotAdd))).toBeGreaterThan(0)
	})
})

describe('emitFastBlockMultiply', () => {
	it('declares 24 i32, 2 f32, and 28 v128 locals in every format, with relaxedDot and without', () => {
		const declarations = (['Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const).flatMap((format) =>
			[false, true].map((relaxedDot) => {
				const body = emitFastBlockMultiply(format, relaxedDot)
				const prefix = body.findIndex((byte) => byte < 0x80) + 1
				return body.slice(prefix, prefix + 7)
			}),
		)
		expect(declarations).toStrictEqual(
			Array.from({ length: 8 }, () => [3, 24, 0x7f, 2, 0x7d, 28, 0x7b]),
		)
	})

	it('emits the relaxed dot in each unsigned-code format with relaxedDot alone', () => {
		const relaxed = emitSimd(WASM_SIMD.i32RelaxedDotAdd)
		const found = (['Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const).map((format) =>
			[false, true].map((relaxedDot) => emitFastBlockMultiply(format, relaxedDot)),
		)
		const flags = found.map((pair) => pair.map((body) => countSequence([...body], relaxed) > 0))
		expect(flags).toStrictEqual([
			[false, false],
			[false, true],
			[false, true],
			[false, true],
		])
	})

	it.each([
		{ format: 'Q8_0', relaxedDot: false, columns: 320, halves: [0] },
		{ format: 'Q8_0', relaxedDot: true, columns: 320, halves: [0] },
		{ format: 'Q5_0', relaxedDot: false, columns: 320, halves: [0] },
		{ format: 'Q5_0', relaxedDot: true, columns: 320, halves: [0] },
		{ format: 'Q4_K', relaxedDot: false, columns: 512, halves: [0, 2] },
		{ format: 'Q4_K', relaxedDot: true, columns: 512, halves: [0, 2] },
		{ format: 'Q6_K', relaxedDot: false, columns: 512, halves: [208] },
		{ format: 'Q6_K', relaxedDot: true, columns: 512, halves: [208] },
	] as const)(
		'matches the count=1 kernel bit for bit at counts 2, 4, 5, and 8 on $format with relaxedDot $relaxedDot, over rows 1 to 7 and a partial last panel',
		({ format, relaxedDot, columns, halves }) => {
			const geometry = GGUF_BLOCKS[format]
			const blocks = columns / geometry.elements
			const span = computeActivationBytes(format, columns)
			const { i32, function: form } = WASM_TYPES
			const signature = encodeVector(Array.from({ length: 9 }, () => [i32]))
			const bytes = new Uint8Array([
				...[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00],
				...encodeSection(1, encodeVector([[form, ...signature, ...encodeVector([])]])),
				...encodeSection(
					2,
					encodeVector([[...encodeName('env'), ...encodeName('memory'), 0x02, 0x00, 0x01]]),
				),
				...encodeSection(3, encodeVector([[0], [0]])),
				...encodeSection(7, encodeVector([[...encodeName('multiply'), 0x00, 0x01]])),
				...encodeSection(
					10,
					encodeVector([
						emitFastBlockGemv(format, relaxedDot),
						emitFastBlockMultiply(format, relaxedDot, 0),
					]),
				),
			])
			const memory = new WebAssembly.Memory({ initial: 1 })
			const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory } })
			const multiply = readExport(instance, 'multiply')
			const view = new DataView(memory.buffer)
			const floats = new Float32Array(memory.buffer)
			new Uint8Array(memory.buffer).set(
				Array.from({ length: 32_768 }, (_, at) => Math.imul(at + 1, 0x9e37_79b1) >>> 24),
			)
			// Every weight block carries finite half-precision scales, and every activation block a
			// small positive single-precision scale.
			for (const block of Array.from({ length: 8 * blocks }, (_, index) => index)) {
				for (const offset of halves) {
					view.setUint16(block * geometry.bytes + offset, 0x2000 + ((37 * block) % 0x1000), true)
				}
			}
			for (const index of Array.from({ length: 8 * blocks }, (_, at) => at)) {
				const [token, block] = [Math.floor(index / blocks), index % blocks]
				const scale = 16_384 + token * span + columns + 4 * block
				view.setFloat32(scale, (1 + (index % 13)) / 256, true)
			}
			const results = [2, 4, 5, 8].flatMap((count) => {
				floats.fill(Number.NaN, 8192, 8192 + 72)
				multiply(0, 16_384, 32_768, 0, columns, count, 9, 1, 8)
				return Array.from({ length: count }, (_, token) => {
					floats.fill(Number.NaN, 10_240, 10_248)
					multiply(0, 16_384 + token * span, 40_960, 0, columns, 1, 9, 1, 8)
					const single = floats.slice(10_241, 10_248)
					const batch = floats.slice(8192 + 9 * token + 1, 8192 + 9 * token + 8)
					return [matchesBits(single, batch), single.every(Number.isFinite)]
				})
			})
			expect(results).toStrictEqual(Array.from({ length: 19 }, () => [true, true]))
		},
	)
})

describe('yieldFrame', () => {
	it('yields 17 turns through yieldTurn in under 50 ms when the host exposes no scheduler', async () => {
		expect('scheduler' in globalThis).toBe(false)
		const started = performance.now()
		for (let turn = 0; turn < 17; turn += 1) {
			await yieldFrame()
		}
		expect(performance.now() - started).toBeLessThan(50)
	})
})

describe('computePieces', () => {
	it('splits a range into consecutive pieces of at most the piece length, in order', () => {
		expect(computePieces(10, 5, 2)).toStrictEqual([
			[10, 2],
			[12, 2],
			[14, 1],
		])
		expect(computePieces(0, 6, 3)).toStrictEqual([
			[0, 3],
			[3, 3],
		])
		expect(computePieces(4, 2, 8)).toStrictEqual([[4, 2]])
		expect(computePieces(7, 0, 3)).toStrictEqual([])
		expect(computePieces(0, 2 ** 31 + 5, PIECE_LIMIT)).toStrictEqual([
			[0, 2 ** 30],
			[2 ** 30, 2 ** 30],
			[2 ** 31, 5],
		])
	})
})

describe('checkSourcePiece', () => {
	it('refuses a piece that is not an integer from 1 to PIECE_LIMIT with ARGUMENT, naming the source', () => {
		expect(checkSourcePiece(1, 'A file source')).toBeUndefined()
		expect(checkSourcePiece(PIECE_LIMIT, 'A file source')).toBeUndefined()
		for (const piece of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, PIECE_LIMIT + 1]) {
			expect(captureError(() => checkSourcePiece(piece, 'An HTTP source'))).toMatchObject({
				code: 'ARGUMENT',
				context: { piece },
				message: `An HTTP source takes a piece from 1 to ${PIECE_LIMIT} bytes; it received ${String(piece)}.`,
			})
		}
	})
})

describe('readRotarySections', () => {
	it('reads the four counts a file declares, and undefined from a file without them', () => {
		const rotary = readGGUFHeader(buildRotaryHybridBase()).metadata
		const plain = readGGUFHeader(buildTinyHybridBase()).metadata
		expect(readRotarySections(rotary, 'qwen35', 8)).toStrictEqual(ROTARY_HYBRID_SECTIONS)
		expect(readArchitecture(rotary).sections).toStrictEqual(ROTARY_HYBRID_SECTIONS)
		expect(readRotarySections(plain, 'qwen35', 8)).toBeUndefined()
		expect(readArchitecture(plain).sections).toBeUndefined()
	})

	it('refuses another count of sections, a negative count, no positive count among the first three, and a sum past half the rotary width, with FORMAT', () => {
		for (const value of [
			[2, 1, 1],
			[2, 1, -1, 0],
			[0, 0, 0, 4],
			[3, 1, 1, 0],
		]) {
			const metadata = readGGUFHeader(
				buildTinyHybridBase(13, 264, [
					['qwen35.rope.dimension_sections', { encoding: 'array', element: 'int32', value }],
				]),
			).metadata
			expect(captureError(() => readRotarySections(metadata, 'qwen35', 8))).toMatchObject({
				code: 'FORMAT',
				context: { key: 'qwen35.rope.dimension_sections' },
			})
		}
		const text = readGGUFHeader(
			buildTinyHybridBase(13, 264, [
				['qwen35.rope.dimension_sections', { encoding: 'string', value: '2,1,1,0' }],
			]),
		).metadata
		expect(captureError(() => readArchitecture(text))).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('computeRotaryAxes', () => {
	it("assigns each pair llama.cpp's interleaved sector: Qwen3.5's sections, the tiny sections, a fourth-axis pair, and every pair by time without sections", () => {
		const architecture = TINY_HYBRID_ARCHITECTURE
		expect(
			computeRotaryAxes({
				...architecture,
				rotary: 64,
				sections: [11, 11, 10, 0],
			}),
		).toStrictEqual([
			0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
			1,
		])
		expect(computeRotaryAxes({ ...architecture, sections: [2, 1, 1, 0] })).toStrictEqual([
			0, 1, 2, 0,
		])
		expect(computeRotaryAxes({ ...architecture, sections: [1, 1, 1, 1] })).toStrictEqual([
			0, 1, 2, 3,
		])
		expect(computeRotaryAxes({ ...architecture, sections: [1, 1, 0, 0] })).toStrictEqual([
			0, 1, 0, 1,
		])
		expect(computeRotaryAxes(architecture)).toStrictEqual([0, 0, 0, 0])
	})
})

describe('computeRotaryPositions', () => {
	it("places text at its own position on every axis, an image's rows on its grid, and the text after it at the grid's longer side", async () => {
		const square = await buildSequenceImage(2, 2, 4, 1)
		const wide = await buildSequenceImage(3, 1, 4, 2)
		expect(computeRotaryPositions([7, square, 9])).toStrictEqual([
			[0, 0, 0],
			[1, 1, 1],
			[1, 1, 2],
			[1, 2, 1],
			[1, 2, 2],
			[3, 3, 3],
		])
		expect(computeRotaryPositions([wide, 9, 9])).toStrictEqual([
			[0, 0, 0],
			[0, 0, 1],
			[0, 0, 2],
			[3, 3, 3],
			[4, 4, 4],
		])
		expect(computeRotaryPositions([5, 6])).toStrictEqual([
			[0, 0, 0],
			[1, 1, 1],
		])
		expect(computeRotaryPositions([])).toStrictEqual([])
	})
})

describe('countSequenceRows', () => {
	it('counts one row per token and one per token of each grid', async () => {
		const image = await buildSequenceImage(3, 2, 4, 1)
		expect(countSequenceRows([1, image, 2, image])).toBe(14)
		expect(countSequenceRows([1, 2])).toBe(2)
		expect(countSequenceRows([])).toBe(0)
	})
})

describe('matchesSequenceImage', () => {
	it('admits a grid of positive whole sides with one row per token, and refuses every other shape', async () => {
		const image = await buildSequenceImage(2, 3, 4, 1)
		expect(matchesSequenceImage(image, 4)).toBe(true)
		expect(matchesSequenceImage(image, 5)).toBe(false)
		expect(matchesSequenceImage({ ...image, values: image.values.slice(1) }, 4)).toBe(false)
		for (const columns of [0, -2, 1.5, Number.NaN]) {
			expect(matchesSequenceImage({ ...image, grid: { ...image.grid, columns } }, 4)).toBe(false)
		}
	})
})

describe('matchesSequenceEntry', () => {
	it('matches equal ids, and images of one digest and grid, and nothing else', async () => {
		const image = await buildSequenceImage(2, 2, 4, 1)
		const other = await buildSequenceImage(2, 2, 4, 2)
		expect(matchesSequenceEntry(198, 198)).toBe(true)
		expect(matchesSequenceEntry(198, 199)).toBe(false)
		expect(
			matchesSequenceEntry(image, {
				...image,
				values: image.values.slice(),
			}),
		).toBe(true)
		expect(matchesSequenceEntry(image, other)).toBe(false)
		expect(
			matchesSequenceEntry(image, {
				...image,
				grid: { ...image.grid, columns: 4, rows: 1 },
			}),
		).toBe(false)
		expect(matchesSequenceEntry(image, 198)).toBe(false)
		expect(matchesSequenceEntry(198, image)).toBe(false)
		expect(matchesSequenceEntry(198, undefined)).toBe(false)
		expect(matchesSequenceEntry(image, undefined)).toBe(false)
	})
})

describe('checkForward', () => {
	it('admits images on a base with sections, and refuses an image without them, of another width, at the end, or past the limit, with ARGUMENT', async () => {
		const architecture = {
			...TINY_HYBRID_ARCHITECTURE,
			sections: ROTARY_HYBRID_SECTIONS,
		}
		const image = await buildSequenceImage(2, 2, 32, 1)
		expect(() => checkForward([1, image, 2], 4, architecture, 6)).not.toThrow()
		for (const [sequence, shape, limit, index] of [
			[[1, image, 2], TINY_HYBRID_ARCHITECTURE, 6, 1],
			[[1, { ...image, values: image.values.slice(32) }, 2], architecture, 6, 1],
			[[1, image], architecture, 6, 1],
		] as const) {
			expect(captureError(() => checkForward(sequence, 4, shape, limit))).toMatchObject({
				code: 'ARGUMENT',
				context: { index },
			})
		}
		expect(captureError(() => checkForward([1, image, 2], 4, architecture, 5))).toMatchObject({
			code: 'ARGUMENT',
			context: { tokens: 6, limit: 5 },
		})
	})
})

describe('writeSequenceRows', () => {
	it("writes each token's embedding row and each image row from the first row to before the end, and nothing past it", async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { memory } = options.context
		const { embedding } = options.weights
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const start = layout.activations + layout.residual
		const image = await buildSequenceImage(1, 2, 32, 1)
		new Float32Array(memory.buffer).fill(7, start, start + 4 * 32)
		writeSequenceRows(memory, embedding, 32, [5, image, 9], 1, 3, start)
		expect(matchesBits(readRegion(memory, start, 2 * 32), image.values)).toBe(true)
		expect(readRegion(memory, start + 2 * 32, 32).every((value) => value === 7)).toBe(true)
		writeSequenceRows(memory, embedding, 32, [5, image, 9], 0, 4, start)
		expect(
			matchesBits(readRegion(memory, start, 32), readEmbeddingRow(memory, embedding, 32, 5)),
		).toBe(true)
		expect(
			matchesBits(
				readRegion(memory, start + 3 * 32, 32),
				readEmbeddingRow(memory, embedding, 32, 9),
			),
		).toBe(true)
	})
})

describe('computeRoundLayout', () => {
	it('places the state, logits, and projection rows after the weights, in order and aligned, and ends at its length', () => {
		const round = computeRoundLayout(TINY_HYBRID_ARCHITECTURE, 1000)
		expect(round).toStrictEqual({
			states: 1024,
			// 9 state rows of 32 elements, then 9 logits rows of 264 aligned up to 2,384 elements.
			logits: 1024 + 4 * 288,
			projections: 1024 + 4 * 288 + 4 * 2384,
			rows: ROUND_ROWS,
			// 8,328 elements end the projection rows, and the region ends at the next 16-element boundary.
			length: 4 * 8336,
		})
		expect(round.rows).toBe(9)
		expect(computeRoundLayout(TINY_ARCHITECTURE, 1024).projections).toBe(
			computeRoundLayout(TINY_ARCHITECTURE, 1024).length,
		)
	})
})

describe('checkRound', () => {
	it('admits a round of 1 to ROUND_ROWS trailing token ids in a memory that holds it, and refuses every fault in one ARGUMENT', async () => {
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const round = computeRoundLayout(TINY_HYBRID_ARCHITECTURE, 1024)
		const image = await buildSequenceImage(1, 1, 32, 1)
		expect(() => checkRound([1, 2, 3], 3, memory, round)).not.toThrow()
		expect(() => checkRound([1, 2, 3, 4, 5], 5, memory, round)).not.toThrow()
		expect(() => checkRound([1, 2, 3, 4, 5, 6, 7, 8, 9], ROUND_ROWS, memory, round)).not.toThrow()
		expect(
			captureError(() => checkRound([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 10, memory, round)),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { count: ROUND_ROWS + 1 },
		})
		for (const count of [0, ROUND_ROWS + 1, 1.5, Number.NaN]) {
			expect(captureError(() => checkRound([1, 2, 3, 4], count, memory, round))).toMatchObject({
				code: 'ARGUMENT',
				context: { count },
			})
		}
		expect(captureError(() => checkRound([1, image, 2], 2, memory, round))).toMatchObject({
			code: 'ARGUMENT',
			context: { count: 2 },
		})
		expect(captureError(() => checkRound([2], 2, memory, round))).toMatchObject({
			code: 'ARGUMENT',
		})
		const short = { ...round, length: 2 * 65_536 }
		expect(captureError(() => checkRound([1, 2], 2, memory, short))).toMatchObject({
			code: 'ARGUMENT',
			context: { bytes: 65_536, needed: 2 * 65_536 },
		})
	})
})

describe('copyDeltaState', () => {
	it("copies every delta block's window and matrices out of the memory, apart from later writes", async () => {
		const options = await createRoundOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { memory } = options.context
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const deltas = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
		const [window, matrix] = computeDeltaStateSizes(TINY_HYBRID_ARCHITECTURE)
		const view = new Float32Array(memory.buffer)
		view.fill(0.75, deltas[0]?.window ?? 0, (deltas[2]?.matrix ?? 0) + matrix)
		const state = copyDeltaState(memory, TINY_HYBRID_ARCHITECTURE, layout, 6)
		view.fill(0, deltas[0]?.window ?? 0, (deltas[2]?.matrix ?? 0) + matrix)
		expect(state.past).toBe(6)
		expect(state.windows.map((copy) => copy.length)).toStrictEqual([window, window, window])
		expect(state.matrices.map((copy) => copy.length)).toStrictEqual([matrix, matrix, matrix])
		expect(
			[...state.windows, ...state.matrices].every((copy) => copy.every((value) => value === 0.75)),
		).toBe(true)
	})
})

describe('restoreDeltaState', () => {
	it('writes a copy back over every delta block, and refuses a copy of another shape with ARGUMENT', async () => {
		const options = await createRoundOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const { memory } = options.context
		const layout = computeMemoryLayout(TINY_HYBRID_ARCHITECTURE, TINY_HYBRID_LIMIT)
		const deltas = layout.blocks.flatMap((block) => (block.mixer === 'delta' ? [block] : []))
		const [window, matrix] = computeDeltaStateSizes(TINY_HYBRID_ARCHITECTURE)
		const state = {
			past: 2,
			windows: deltas.map((_, index) => new Float32Array(window).fill(index + 1)),
			matrices: deltas.map((_, index) => new Float32Array(matrix).fill(-index - 1)),
		}
		restoreDeltaState(memory, TINY_HYBRID_ARCHITECTURE, layout, state)
		const copy = copyDeltaState(memory, TINY_HYBRID_ARCHITECTURE, layout, 2)
		expect(
			copy.windows.map((values) => matchesBits(values, state.windows[0] ?? values)),
		).toStrictEqual([true, false, false])
		expect(copy.matrices.map((values, index) => values[0] === -index - 1)).toStrictEqual([
			true,
			true,
			true,
		])
		for (const shaped of [
			{ ...state, windows: state.windows.slice(1) },
			{
				...state,
				matrices: [...state.matrices.slice(1), new Float32Array(matrix - 1)],
			},
		]) {
			expect(
				captureError(() => restoreDeltaState(memory, TINY_HYBRID_ARCHITECTURE, layout, shaped)),
			).toMatchObject({ code: 'ARGUMENT' })
		}
	})
})

describe('computeDeltaStateSizes', () => {
	it("counts a delta block's window and matrices: Qwen3.5-0.8B's 18,432 and 262,144 values, and none without delta blocks", () => {
		const qwen = {
			...TINY_HYBRID_ARCHITECTURE,
			delta: { interval: 4, keys: 16, values: 16, head: 128, taps: 4 },
		}
		expect(computeDeltaStateSizes(qwen)).toStrictEqual([18_432, 262_144])
		expect(18 * 4 * (18_432 + 262_144)).toBe(20_201_472)
		expect(computeDeltaStateSizes(TINY_ARCHITECTURE)).toStrictEqual([0, 0])
	})
})

describe('renderGoFloat', () => {
	it("writes Go's %v text: exponent form from 10⁶ and below 10⁻⁴, plain digits between", () => {
		expect(
			[1e6, 123_456, 1_234_567, 0.0001, 0.00001, 1.5e-7, 2.5, -0, 0, 1e21, 2 ** 53, -42].map(
				(value) => renderGoFloat(value),
			),
		).toStrictEqual([
			'1e+06',
			'123456',
			'1.234567e+06',
			'0.0001',
			'1e-05',
			'1.5e-07',
			'2.5',
			'-0',
			'0',
			'1e+21',
			'9.007199254740992e+15',
			'-42',
		])
		expect([Number.NaN, Infinity, -Infinity].map((value) => renderGoFloat(value))).toStrictEqual([
			'NaN',
			'+Inf',
			'-Inf',
		])
	})
})

describe('renderGoString', () => {
	it("writes Go's escapes: the short ones, lowercase \\u00XX, the HTML characters, and U+2028", () => {
		const text = String.fromCodePoint(
			0x22,
			0x5c,
			0x08,
			0x0c,
			0x0a,
			0x0d,
			0x09,
			0x01,
			0x3c,
			0x3e,
			0x26,
			0x2028,
			0x7f,
		)
		expect(renderGoString(text)).toBe(
			`"\\"\\\\\\b\\f\\n\\r\\t\\u0001\\u003c\\u003e\\u0026\\u2028${String.fromCodePoint(0x7f)}"`,
		)
		expect(renderGoString(String.fromCharCode(0xd800))).toBe(`"${String.fromCodePoint(0xfffd)}"`)
	})
})

describe('renderGoJSON', () => {
	it("writes members in their listed order and -0 as Go writes it, and spaceGoJSON adds Ollama's spaces outside strings", () => {
		const json = renderGoJSON({
			members: [
				['b', [1, -0, 1e-7]],
				['a', { members: [['k', 'x:y, z']] }],
			],
		})
		expect(json).toBe('{"b":[1,-0,1e-7],"a":{"k":"x:y, z"}}')
		expect(spaceGoJSON(json)).toBe('{"b": [1, -0, 1e-7], "a": {"k": "x:y, z"}}')
	})
})

describe('compareGoKeys', () => {
	it('sorts keys by code point, as Go sorts a map by its UTF-8 bytes', () => {
		const keys = ['b', '10', '9', String.fromCodePoint(0xff5e), String.fromCodePoint(0x1f600), 'B']
		expect(keys.toSorted(compareGoKeys)).toStrictEqual([
			'10',
			'9',
			'B',
			'b',
			String.fromCodePoint(0xff5e),
			String.fromCodePoint(0x1f600),
		])
	})
})

describe('buildGoTool', () => {
	it("builds a tool in Go's field order, its unmodeled keys sorted and its HTML characters escaped", () => {
		expect(spaceGoJSON(renderGoJSON(buildGoTool(QWEN35_REFUND_TOOL)))).toBe(QWEN35_REFUND_JSON)
	})

	it("writes Go's zero parameters, reads a field in any letter case with the last key winning, and a null type as one empty type", () => {
		expect(renderGoJSON(buildGoTool({ name: 'ping' }))).toBe(
			'{"type":"function","function":{"name":"ping","parameters":{"type":"","properties":null}}}',
		)
		expect(
			renderGoJSON(
				buildGoTool({
					name: 'ping',
					description: '',
					parameters: {
						TYPE: 'array',
						type: 'object',
						properties: { at: { type: null, enum: [] } },
					},
				}),
			),
		).toBe(
			'{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"at":{"type":""}}}}}',
		)
	})

	it('refuses a member Go cannot decode into its field with ARGUMENT, naming its path', () => {
		const error = captureError(() =>
			buildGoTool({
				name: 'ping',
				parameters: { properties: { at: { description: 3 } } },
			}),
		)
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ path: 'ping.parameters.properties.at.description' },
		])
	})
})

describe('trimGoSpace', () => {
	it("strips U+0085 and keeps U+FEFF, where JavaScript's trim does the reverse", () => {
		const text = String.fromCodePoint(0x85, 0x3000, 0x48, 0xfeff)
		expect(trimGoSpace(text)).toBe(String.fromCodePoint(0x48, 0xfeff))
		expect(text.trim()).toBe(String.fromCodePoint(0x85, 0x3000, 0x48))
	})
})

describe('computeHeldSuffix', () => {
	it('holds the longest tail that begins a tag, a whole tag included, with the white space before it', () => {
		expect(computeHeldSuffix('Late. </th', ['</think>'])).toStrictEqual([5, 4])
		expect(computeHeldSuffix('Late. \n', ['</think>'])).toStrictEqual([5, 0])
		expect(computeHeldSuffix('a<tool_call>', ['</think>', '<tool_call>'])).toStrictEqual([1, 11])
		expect(computeHeldSuffix('a<b', ['<tool_call>'])).toStrictEqual([3, 0])
	})
})

describe('typeToolArgument', () => {
	it.each(QWEN35_ARGUMENT_TYPES)('types %j under %j as Ollama types it', (text, types, value) => {
		expect(typeToolArgument(text, types)).toStrictEqual(value)
	})

	it('sorts the keys of a typed object as Go writes a map', () => {
		expect(Object.keys(typeToolArgument('{"b": 1, "a": 2}', ['object']) ?? {})).toStrictEqual([
			'a',
			'b',
		])
	})

	it('refuses NaN under the number type with FORMAT', () => {
		const error = captureError(() => typeToolArgument('nan', ['number']))
		expect(isInferError(error) && error.code).toBe('FORMAT')
	})
})

describe('decodeGoXML', () => {
	it('decodes the named and numeric entities and reads carriage returns as line feeds', () => {
		expect(decodeGoXML('a &amp; &lt;b&gt; &#34;&#x41;\r\nc\rd')).toBe('a & <b> "A\nc\nd')
	})

	it('refuses an unknown entity and a character outside XML with FORMAT', () => {
		for (const text of ['&nbsp;', 'a & b', String.fromCodePoint(0x01), '&#1;']) {
			const error = captureError(() => decodeGoXML(text))
			expect(isInferError(error) && error.code).toBe('FORMAT')
		}
	})
})

describe('readToolCall', () => {
	it('reads a call as Ollama does: one line feed trimmed each side, a </function> in a parameter kept as text, and its \\r\\n read as \\n', () => {
		expect(
			readToolCall(
				'<function=note>\n<parameter=text>\n\na </function> & <b=c>\r\nz\n\n</parameter>\n</function>',
				[],
			),
		).toStrictEqual({
			name: 'note',
			arguments: { text: '\na </function> & <b name="c">\nz\n' },
		})
	})

	it('keeps a repeated parameter in its first place with its last value, typed by the tool schema', () => {
		const tools = [
			buildGoTool({
				name: 'add',
				parameters: {
					properties: {
						a: { anyOf: [{ type: 'integer' }, { type: 'string' }] },
					},
				},
			}),
		]
		const call = readToolCall(
			'<function=add><parameter=a>1</parameter><parameter=b>2</parameter><parameter=a>x</parameter></function>',
			tools,
		)
		expect(call).toStrictEqual({
			name: 'add',
			arguments: { a: 'x', b: '2' },
		})
		expect(Object.keys(call.arguments)).toStrictEqual(['a', 'b'])
	})

	it('refuses a call Go cannot decode with FORMAT: no root, a stray end tag, a mismatch, and an open root', () => {
		const reasons = [
			'plain text',
			'</parameter><function=x></function>',
			'<function=x></parameter>',
			'<function=x><parameter=a>1</function>',
		].map((text) => {
			const error = captureError(() => readToolCall(text, []))
			return isInferError(error) ? error.context?.reason : undefined
		})
		expect(reasons).toStrictEqual([
			'EOF',
			'unexpected end element </parameter>',
			'element <function> closed by </parameter>',
			'unexpected EOF',
		])
	})
})

describe('renderImageTags', () => {
	it("places tags as Ollama's server does: placeholders first, the rest as a prefix spaced from a non-space start", () => {
		expect(renderImageTags('Hi', 0, 3)).toBe('Hi')
		expect(renderImageTags('Hi', 2, 3)).toBe('[img-3][img-4] Hi')
		expect(renderImageTags(' Hi', 1, 0)).toBe('[img-0] Hi')
		expect(renderImageTags('', 1, 0)).toBe('[img-0]')
		expect(renderImageTags('a [img] b [img]', 1, 0)).toBe('a [img-0] b [img]')
		expect(renderImageTags('a [img-7]', 1, 0)).toBe('a [img-7]')
		expect(renderImageTags(String.fromCodePoint(0xfffd), 1, 0)).toBe(
			`[img-0]${String.fromCodePoint(0xfffd)}`,
		)
	})
})

describe('splitQwen35Reasoning', () => {
	it("takes the message's reasoning when the block is written, and otherwise the text before the first </think>", () => {
		expect(splitQwen35Reasoning('Ships.', ' Late. ', true)).toStrictEqual(['Late.', 'Ships.'])
		expect(splitQwen35Reasoning('x<think>Late.</think>\n\nShips.', '', true)).toStrictEqual([
			'Late.',
			'Ships.',
		])
		expect(splitQwen35Reasoning('Late.</think>\nShips.</think>', 'kept', false)).toStrictEqual([
			'Late.',
			'Ships.</think>',
		])
		expect(splitQwen35Reasoning('Ships.', '', false)).toStrictEqual(['', 'Ships.'])
	})
})

describe('renderGoValue', () => {
	it("writes an argument as Ollama's formatToolCallArgument does", () => {
		const values: readonly GoValue[] = [
			'Paris',
			null,
			true,
			1e6,
			[1, 'a<b'],
			{ members: [['k', 2]] },
		]
		expect(values.map((value) => renderGoValue(value))).toStrictEqual([
			'Paris',
			'null',
			'true',
			'1e+06',
			'[1,"a\\u003cb"]',
			'{"k":2}',
		])
	})
})

describe('renderQwen35Prompt', () => {
	it('opens the reply with <think> and a line break when thinking is on, and with an empty block when off', () => {
		const messages = [{ id: 'm1', role: 'user' as const, content: 'Hi' }]
		expect(renderQwen35Prompt(messages, [], true)).toBe(
			'<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n',
		)
		expect(renderQwen35Prompt(messages, [], false)).toBe(
			'<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		)
	})

	it('ends after the last message when closed, opening no reply and closing a last assistant turn', () => {
		const user = [{ id: 'm1', role: 'user' as const, content: 'Hi' }]
		const replied = [...user, { id: 'm2', role: 'assistant' as const, content: 'Hel' }]
		expect(renderQwen35Prompt(user, [], true, true)).toBe('<|im_start|>user\nHi<|im_end|>\n')
		expect(renderQwen35Prompt(user, [], false, true)).toBe('<|im_start|>user\nHi<|im_end|>\n')
		expect(renderQwen35Prompt(replied, [], false, true)).toBe(
			'<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHel<|im_end|>\n',
		)
		expect(renderQwen35Prompt(replied, [], false)).toBe(
			'<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHel',
		)
		expect(renderQwen35Prompt(user, [], true, false)).toBe(renderQwen35Prompt(user, [], true))
		expect(
			renderQwen35Prompt([{ id: 'm1', role: 'system', content: 'Be brief.' }], [], true, true),
		).toBe('<|im_start|>system\nBe brief.<|im_end|>\n')
		expect(renderQwen35Prompt([], [], true, true)).toBe('')
	})

	it.each(QWEN35_RENDERS)(
		'writes $name closed as buildQwen35Prompt writes its trusted closed text',
		(fixture) => {
			const tools = (fixture.tools ?? []).map((tool) => buildGoTool(tool))
			const think = fixture.think ?? true
			expect(renderQwen35Prompt(fixture.messages, tools, think, true)).toBe(
				buildQwen35Prompt(fixture.messages, tools, think, true, true).text,
			)
			expect(renderQwen35Prompt(fixture.messages, tools, think)).toBe(fixture.expected)
		},
	)
})

describe('buildQwen35Prompt', () => {
	it('frames a closed conversation with its literal ranges inside the text, and the open one as before', () => {
		const user = [{ id: 'm1', role: 'user' as const, content: 'Hi' }]
		const replied = [...user, { id: 'm2', role: 'assistant' as const, content: 'Hel' }]
		expect(buildQwen35Prompt(user, [], false, false, true)).toStrictEqual({
			text: '<|im_start|>user\nHi<|im_end|>\n',
			literal: [{ start: 17, end: 19 }],
		})
		expect(buildQwen35Prompt(replied, [], false, false, true)).toStrictEqual({
			text: '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHel<|im_end|>\n',
			literal: [
				{ start: 17, end: 19 },
				{ start: 52, end: 55 },
			],
		})
		expect(buildQwen35Prompt(user, [], false, false, false)).toStrictEqual(
			buildQwen35Prompt(user, [], false),
		)
		expect(buildQwen35Prompt(user, [], false, true, true)).toStrictEqual({
			text: '<|im_start|>user\nHi<|im_end|>\n',
			literal: [],
		})
	})
})

describe('penalizePresence', () => {
	it('subtracts the penalty once per distinct recent id in single precision, on a copy', () => {
		const logits = Float32Array.of(2, 1, 3.4)
		const penalized = penalizePresence(logits, [2, 0, 2, 9], 1.5)
		expect(Array.from(penalized)).toStrictEqual([0.5, 1, 1.9000000953674316])
		expect(Array.from(logits)).toStrictEqual(Array.from(Float32Array.of(2, 1, 3.4)))
		expect(penalizePresence(logits, [], 1.5)).toBe(logits)
		expect(penalizePresence(logits, [0], 0)).toBe(logits)
	})
})

describe('chooseDevice', () => {
	const reading: DeviceReading = {
		vendor: 'maker',
		architecture: 'family',
		tier: 'unknown',
		fallback: false,
		subgroups: true,
		f16: false,
		limits: PASS_LIMITS,
		features: ['subgroups'],
		language: [],
	}
	const { buffer, binding } = PASS_LIMITS

	it('admits a run whose buffer and binding equal the limits, in a frozen result with tier and shader flags', () => {
		const result = chooseDevice({ reading, buffer, binding })
		expect(result).toStrictEqual({
			refusals: [],
			vendor: 'maker',
			architecture: 'family',
			tier: 'unknown',
			subgroups: true,
			f16: false,
		})
		expect([Object.isFrozen(result), Object.isFrozen(result.refusals)]).toStrictEqual([true, true])
	})

	it('refuses a page with no reading as absent alone and reports empty diagnostics', () => {
		expect(chooseDevice({ buffer: buffer + 1, binding: binding + 1 })).toStrictEqual({
			refusals: ['absent'],
			vendor: '',
			architecture: '',
			tier: 'unknown',
			subgroups: false,
			f16: false,
		})
	})

	it('refuses a fallback adapter as fallback alone', () => {
		expect(
			chooseDevice({
				reading: { ...reading, fallback: true },
				buffer,
				binding,
			}).refusals,
		).toStrictEqual(['fallback'])
	})

	it('refuses a buffer one byte past its limit as buffer alone', () => {
		expect(chooseDevice({ reading, buffer: buffer + 1, binding }).refusals).toStrictEqual([
			'buffer',
		])
	})

	it('refuses a binding one byte past its limit as binding alone', () => {
		expect(chooseDevice({ reading, buffer, binding: binding + 1 }).refusals).toStrictEqual([
			'binding',
		])
	})

	it('returns every refusal a reading earns, in the order of the refusal list', () => {
		expect(
			chooseDevice({
				reading: { ...reading, fallback: true },
				buffer: buffer + 1,
				binding: binding + 1,
			}).refusals,
		).toStrictEqual(['fallback', 'buffer', 'binding'])
	})

	it.each([-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53])(
		'refuses a byte count of %s with ARGUMENT, with or without a reading',
		(count) => {
			for (const input of [
				{ reading, buffer: count, binding: 0 },
				{ reading, buffer: 0, binding: count },
				{ buffer: count, binding: 0 },
			]) {
				expect(() => chooseDevice(input)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			}
		},
	)

	it('admits a run of no bytes on a reading', () => {
		expect(chooseDevice({ reading, buffer: 0, binding: 0 }).refusals).toStrictEqual([])
	})
})

describe('inferDeviceTier & WGSL shader helpers', () => {
	it('classifies discrete, integrated, software, and unknown WebGPU adapters accurately', () => {
		expect(inferDeviceTier('nvidia', 'turing', false)).toBe('discrete')
		expect(inferDeviceTier('amd', 'rdna-3', false, 'AMD Radeon(TM) RX 7800 XT')).toBe('discrete')
		expect(inferDeviceTier('amd', 'rdna-3', false, 'AMD Radeon(TM) Graphics')).toBe('integrated')
		expect(inferDeviceTier('apple', 'common-3', false)).toBe('integrated')
		expect(inferDeviceTier('intel', 'gen-9', false)).toBe('integrated')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) HD Graphics 530')).toBe('integrated')
		expect(inferDeviceTier('intel', 'gen-12lp', false)).toBe('integrated')
		expect(inferDeviceTier('google', 'swiftshader', false)).toBe('software')
		expect(inferDeviceTier('nvidia', 'turing', true)).toBe('software')
		expect(inferDeviceTier('custom', 'mystery', false)).toBe('unknown')
	})

	it('leaves unknown the tier of a GPU whose names fit both a card and a built-in GPU', () => {
		expect(inferDeviceTier('amd', 'rdna-3', false)).toBe('unknown')
		expect(inferDeviceTier('intel', '', false)).toBe('unknown')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) Graphics')).toBe('unknown')
	})

	it('tells a separate Arc card from a built-in Arc GPU by the model name', () => {
		expect(inferDeviceTier('intel', 'xe-lpg', false, 'Intel(R) Arc(TM) Graphics')).toBe(
			'integrated',
		)
		expect(inferDeviceTier('intel', 'xe-3lpg', false, 'Intel(R) Arc(TM) B390 GPU')).toBe(
			'integrated',
		)
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) B390 GPU')).toBe('unknown')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) B370 GPU')).toBe('unknown')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) B580 Graphics')).toBe('discrete')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) A770 Graphics')).toBe('discrete')
		expect(inferDeviceTier('intel', '', false, 'Intel(R) Arc(TM) Pro B50 Graphics')).toBe(
			'discrete',
		)
	})

	it('builds one device reading from the metadata, limits, and names it is given', () => {
		const limits = {
			maxBufferSize: 1024,
			maxStorageBufferBindingSize: 512,
			maxStorageBuffersPerShaderStage: 8,
			minStorageBufferOffsetAlignment: 256,
			maxComputeWorkgroupsPerDimension: 65_535,
			maxComputeInvocationsPerWorkgroup: 256,
			maxComputeWorkgroupStorageSize: 16_384,
		}
		const reading = buildDeviceReading(
			{ vendor: 'nvidia', architecture: 'turing', description: '', isFallbackAdapter: false },
			limits,
			new Set(['subgroups', 'shader-f16']),
			['b', 'a'],
		)
		expect(reading).toStrictEqual({
			vendor: 'nvidia',
			architecture: 'turing',
			tier: 'discrete',
			fallback: false,
			subgroups: true,
			f16: true,
			limits: readDeviceLimits(limits),
			features: ['shader-f16', 'subgroups'],
			language: ['a', 'b'],
		})
		expect([Object.isFrozen(reading.features), Object.isFrozen(reading.language)]).toStrictEqual([
			true,
			true,
		])
	})

	it('feature-gates subgroups and f16 cleanly in renderWGSLProgram while keeping f32 accumulators', () => {
		const plain = renderWGSLProgram(FORWARD_PROGRAMS.normalize.main, {
			extensions: { subgroups: false, f16: false },
		})
		expect(plain.includes('enable subgroups;')).toBe(false)
		expect(plain.includes('subgroupShuffleXor(')).toBe(false)
		expect(plain.includes('subgroupAdd(')).toBe(false)

		const sg = renderWGSLProgram(FORWARD_PROGRAMS.normalize.main, {
			extensions: { subgroups: true, f16: false },
		})
		expect(sg.startsWith('enable subgroups;')).toBe(true)
		expect(sg.includes('subgroupShuffleXor(')).toBe(true)
		expect(sg.includes('subgroupAdd(')).toBe(false)

		const unitSg = renderWGSLProgram(FORWARD_PROGRAMS.unit.main, {
			extensions: { subgroups: true, f16: false },
		})
		const deltaPrepSg = renderWGSLProgram(FORWARD_PROGRAMS.deltaPrep.main, {
			extensions: { subgroups: true, f16: false },
		})
		expect(unitSg).toContain('fn sumRow(')
		expect(deltaPrepSg).toContain('fn sumRow(')

		for (const program of [
			FORWARD_FAMILIES.multiply.F32.tile32,
			FORWARD_FAMILIES.multiply.F32.tile,
			FORWARD_FAMILIES.transpose.F32.tile32,
		]) {
			expect(
				renderWGSLProgram(program, {
					extensions: { subgroups: false, f16: true },
				}).includes('enable f16;'),
			).toBe(false)
		}

		for (const program of [
			FORWARD_FAMILIES.multiply.Q8_0.tile32,
			FORWARD_FAMILIES.multiply.Q8_0.tile,
			FORWARD_FAMILIES.transpose.Q8_0.tile32,
		]) {
			const fallback = renderWGSLProgram(program, {
				extensions: { subgroups: false, f16: false },
			})
			expect(fallback.includes('enable f16;')).toBe(false)
			const half = renderWGSLProgram(program, {
				extensions: { subgroups: false, f16: true },
			})
			expect(half.startsWith('enable f16;')).toBe(true)
			expect(half.includes('f16')).toBe(true)
		}
	})

	it('builds select, transpose, outer, adamw, and section pass helpers cleanly', async () => {
		const state = { buffer: 0, offset: 0, size: 4096 }
		const target = { buffer: 1, offset: 0, size: 4096 }
		const selGreedy = buildSelectPasses(PASS_LIMITS, state, {
			source: 0,
			scratch: 128,
			destination: 512,
			length: 64,
			limit: 1,
		})
		expect(selGreedy.map((p) => p.parameters[0])).toStrictEqual([0, 1])
		const selTopK = buildSelectPasses(PASS_LIMITS, state, {
			source: 0,
			scratch: 128,
			destination: 512,
			length: 64,
			limit: 8,
		})
		expect(selTopK.map((p) => p.parameters[0])).toStrictEqual([2, 3])
		expect(() =>
			buildSelectPasses(PASS_LIMITS, state, {
				source: 0,
				scratch: 128,
				destination: 512,
				length: 64,
				limit: 65,
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		const trSmall = buildTransposePasses(
			PASS_LIMITS,
			state,
			{ offset: 0, format: 'F32', rows: 8 },
			{
				columns: 16,
				count: 2,
				source: { offset: 0, stride: 8 },
				destination: { offset: 64, stride: 16 },
				accumulate: false,
			},
		)
		const trTiled = buildTransposePasses(
			PASS_LIMITS,
			state,
			{ offset: 0, format: 'F32', rows: 8 },
			{
				columns: 16,
				count: 4,
				source: { offset: 0, stride: 8 },
				destination: { offset: 64, stride: 16 },
				accumulate: true,
			},
		)
		const trLarge = buildTransposePasses(
			PASS_LIMITS,
			state,
			{ offset: 0, format: 'F32', rows: 8 },
			{
				columns: 96,
				count: 32,
				source: { offset: 0, stride: 8 },
				destination: { offset: 64, stride: 96 },
				accumulate: true,
			},
		)
		expect(trSmall[0]?.program).toBe('transpose')
		expect(trTiled[0]?.groups).toStrictEqual([1, 1, 1])
		expect(resolvePassProgram(requireValue(trTiled[0], 'trTiled'))).toStrictEqual({
			program: 'transpose',
			entry: 'tile32',
			format: 'F32',
		})
		expect(trLarge[0]?.groups).toStrictEqual([2, 1, 1])
		expect(resolvePassProgram(requireValue(trLarge[0], 'trLarge'))).toStrictEqual({
			program: 'transpose',
			entry: 'tile',
			format: 'F32',
		})

		const outer = buildOuterPass(PASS_LIMITS, state, target, {
			left: { offset: 0, stride: 8 },
			right: { offset: 64, stride: 16 },
			destination: 0,
			rows: 8,
			columns: 16,
			count: 4,
			scale: 0.5,
			accumulate: true,
		})
		expect(outer.program).toBe('outer')

		const adam = buildAdamWPasses(PASS_LIMITS, [state, target, state, target, state], {
			total: 32,
			update: {
				step: 1,
				rate: 1e-3,
				decay: 1e-2,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			},
			gradScale: 1,
			slices: [
				{ offset: 0, length: 16, localStep: 1 },
				{
					offset: 16,
					length: 16,
					localStep: 1,
					rate: 5e-4,
					decay: 0,
				},
			],
		})
		expect(adam.map((p) => p.parameters[0])).toStrictEqual([0, 1, 2, 2])
		expect(adam[2]?.parameters[6]).toBe(readFloatBits(1e-3))
		expect(adam[2]?.parameters[7]).toBe(readFloatBits(1e-2))
		expect(adam[3]?.parameters[6]).toBe(readFloatBits(5e-4))
		expect(adam[3]?.parameters[7]).toBe(readFloatBits(0))

		const patch = new Section({
			digest: 'a'.repeat(64),
			family: 'llama',
			entries: [
				{
					name: 'blk.0.attn_norm.weight',
					layer: 0,
					target: 'attn_norm',
					rows: 1,
					columns: 4,
					values: Float32Array.of(1, 2, 3, 4),
				},
			],
		})
		const secLayout = computePassSectionLayout(patch, 256)
		const secBytes = buildPassSection(patch, PASS_LIMITS)
		expect(secBytes.byteLength).toBe(secLayout.length)
		expect(Array.from(new Float32Array(secBytes.buffer, 0, 4))).toStrictEqual([1, 2, 3, 4])
		await expect(yieldFrame()).resolves.toBeUndefined()
	})
})

describe('planPasses', () => {
	it.for<readonly [name: string, base: () => Uint8Array<ArrayBuffer>, limit: number]>([
		['the tiny Llama base', () => buildTinyBase(), 12],
		['the tiny hybrid base', () => buildTinyHybridBase(), TINY_HYBRID_LIMIT],
	])(
		'spans the embedding rows of %s, then each block through its residual sum, summing to its passes',
		async ([, base, limit]) => {
			const options = await createBackboneOptions(base(), limit)
			await options.executor.destroy()
			const { architecture } = options.context
			const { passes, spans } = planPasses({
				architecture,
				weights: options.weights,
				limit,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: architecture.layers,
			})
			const embedded = passes.filter((pass) => pass.program === 'embed').length
			const ends = spans.map((_, index) =>
				spans.slice(0, index + 1).reduce((sum, span) => sum + span, 0),
			)
			expect(spans).toHaveLength(architecture.layers + 1)
			expect(spans.slice(0, 1)).toStrictEqual([embedded])
			expect(passes.slice(0, embedded).every((pass) => pass.program === 'embed')).toBe(true)
			expect(ends.at(-1)).toBe(passes.length)
			expect(ends.map((end) => passes[end - 1]?.program)).toStrictEqual([
				'embed',
				...Array.from({ length: architecture.layers }, () => 'add'),
			])
		},
	)

	it('spans the embedding rows alone at a depth of 0', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { architecture } = options.context
		const { passes, spans } = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits: PASS_LIMITS,
			count: 1,
			past: 4,
			depth: 0,
		})
		expect(spans).toStrictEqual([passes.length])
		expect(passes.every((pass) => pass.program === 'embed')).toBe(true)
	})

	it('ends the embedding span of a granitemoe base with its embedding factor and plans its experts', async () => {
		const options = await createBackboneOptions(buildMoEBase(), 8)
		await options.executor.destroy()
		const { architecture } = options.context
		const { passes, spans } = planPasses({
			architecture,
			weights: options.weights,
			limit: 8,
			limits: PASS_LIMITS,
			count: 3,
			past: 0,
			depth: architecture.layers,
		})
		const [embedded = 0] = spans
		const factor = passes[embedded - 1]
		expect(factor?.program).toBe('factor')
		expect(factor?.parameters[6]).toBe(readFloatBits(12))
		const programs = new Set(passes.map((pass) => pass.program))
		expect(
			(['route', 'expert', 'mixture', 'factor'] as const).every((name) => programs.has(name)),
		).toBe(true)
		expect(passes.at(-1)?.program).toBe('add')
	})

	it('plans no route, expert, mixture, or factor pass for a dense base', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { architecture } = options.context
		const { passes } = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits: PASS_LIMITS,
			count: 3,
			past: 0,
			depth: architecture.layers,
		})
		expect(
			passes.filter((pass) => ['route', 'expert', 'mixture', 'factor'].includes(pass.program)),
		).toStrictEqual([])
	})
	it('plans multi-bank buffers, preserves modulo alignment, routes adapter/section past all banks, and spills rotary on tight caps', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { architecture } = options.context
		const totalWeights = options.weights.length - options.weights.embedding.offset
		const tightCap = Math.max(4096, Math.floor(totalWeights / 3))
		const wideAlignmentLimits = { ...PASS_LIMITS, alignment: 512 }
		const banks = planPassBanks(options.weights, wideAlignmentLimits, tightCap)
		expect(banks.length).toBeGreaterThanOrEqual(2)
		const base = options.weights.embedding.offset
		for (const block of options.weights.blocks) {
			const [localOff, buf] = resolvePassBank(banks, block.output.offset)
			expect(buf).toBeGreaterThanOrEqual(1)
			expect(buf).toBeLessThanOrEqual(banks.length)
			expect(localOff % wideAlignmentLimits.alignment).toBe(
				(block.output.offset - base) % wideAlignmentLimits.alignment,
			)
		}
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			base: 'b'.repeat(64),
			family: architecture.family,
			alpha: 4,
			scale: 1,
			pairs: [buildAdapterPair(architecture, 0, 'attn_q', 2, 4, 71)],
		})
		const patch = new Section({
			digest: 'c'.repeat(64),
			base: 'b'.repeat(64),
			family: architecture.family,
			entries: [buildSectionEntry(architecture, 'output_norm')],
		})
		const multi = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: architecture.layers,
			adapter,
			patch,
			cap: tightCap,
		})
		expect(multi.banks.length).toBeGreaterThanOrEqual(2)
		const loraPasses = multi.passes.filter((pass) => pass.program === 'lora')
		expect(loraPasses.length).toBeGreaterThan(0)
		expect(multi.adapter).toBe(1 + multi.banks.length + multi.caches.buffers.length)
		expect(multi.section).toBe(1 + (multi.adapter ?? 0))
		expect(loraPasses.every((pass) => pass.bindings[1]?.buffer === multi.adapter)).toBe(true)
		const rotatePasses = multi.passes.filter((pass) => pass.program === 'rotate')
		expect(rotatePasses.length).toBeGreaterThan(0)
		expect(
			rotatePasses.every(
				(pass) =>
					pass.bindings[1]?.buffer === multi.banks.length &&
					pass.bindings[1].size >= 4 * 12 * architecture.rotary,
			),
		).toBe(true)

		// Force rotarySpill === true by capping banks right below tailAligned + rotaryBytes so the
		// rotary table spills to buffer (1 + banks.length) and adapter/section shift by +1.
		const rotaryBytes = 4 * 12 * architecture.rotary
		const fullSpan = options.weights.length - options.weights.embedding.offset
		const spillCap = alignOffset(fullSpan, PASS_LIMITS.alignment)
		expect(spillCap + rotaryBytes).toBeGreaterThan(spillCap)
		const spilledInput = {
			architecture,
			weights: options.weights,
			limit: 12,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: architecture.layers,
			adapter,
			patch,
			cap: spillCap,
		}
		const spilled = planPasses(spilledInput)
		const spilledRotaryBuffer = 1 + spilled.banks.length
		expect(spilled.buffers.length).toBe(spilledRotaryBuffer + spilled.caches.buffers.length + 3)
		expect(spilled.buffers[spilledRotaryBuffer]).toBe(rotaryBytes)
		expect(spilled.rotary).toStrictEqual({
			buffer: spilledRotaryBuffer,
			offset: 0,
			size: rotaryBytes,
		})
		expect(spilled.caches.blocks.every((block) => block.buffer > spilledRotaryBuffer)).toBe(true)
		const spilledRotate = spilled.passes.filter((pass) => pass.program === 'rotate')
		expect(spilledRotate.length).toBeGreaterThan(0)
		expect(
			spilledRotate.every(
				(pass) =>
					pass.bindings[1]?.buffer === spilledRotaryBuffer &&
					pass.bindings[1].offset === 0 &&
					pass.bindings[1].size >= rotaryBytes,
			),
		).toBe(true)
		const spilledLora = spilled.passes.filter((pass) => pass.program === 'lora')
		expect(spilledLora.length).toBeGreaterThan(0)
		expect(spilledLora.every((pass) => pass.bindings[1]?.buffer === spilled.adapter)).toBe(true)
		expect(spilled.adapter).toBe(spilledRotaryBuffer + 1 + spilled.caches.buffers.length)
		expect(spilled.section).toBe((spilled.adapter ?? 0) + 1)
		expect(buildAttentionPasses(spilledInput, 0)).toStrictEqual(
			spilled.passes.slice(
				spilled.spans[0] ?? 0,
				(spilled.spans[0] ?? 0) + buildAttentionPasses(spilledInput, 0).length,
			),
		)

		expect(PASS_BANK_CAP).toBe(2 ** 30)
		const badCap = captureError(() => planPassBanks(options.weights, PASS_LIMITS, 0))
		const badOff = captureError(() => resolvePassBank(multi.banks, options.weights.length + 64))
		const tooSmall = captureError(() =>
			planPassBanks(options.weights, { ...PASS_LIMITS, buffer: 128 }),
		)
		expect([
			isInferError(badCap) ? badCap.code : badCap,
			isInferError(badOff) ? badOff.code : badOff,
			isInferError(tooSmall) ? tooSmall.code : tooSmall,
		]).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'DEVICE'])
	})

	it('streams odd-block Q8_0 matrices and odd-stride Q8_0 MoE stacks through streamPassWeights with 4-byte-aligned writes matching buildPassWeights bit-for-bit', async () => {
		const oddHybrid = await createBackboneOptions(
			buildTinyHybridBase(
				13,
				265,
				[
					[
						'tokenizer.ggml.tokens',
						{
							encoding: 'array',
							element: 'string',
							value: [...buildFixtureTokens(), '<|odd|>'],
						},
					],
					[
						'tokenizer.ggml.token_type',
						{
							encoding: 'array',
							element: 'int32',
							value: [...buildFixtureTypes(), 3],
						},
					],
				],
				'Q8_0',
			),
			12,
		)
		await oddHybrid.executor.destroy()
		const oddMoeArch = {
			...TINY_MOE_ARCHITECTURE,
			width: 17,
			vocabulary: 33,
			moe: { experts: 3, active: 2 },
		}
		const oddMoe = await createBackboneOptions(
			buildMoEBase({
				architecture: oddMoeArch,
				format: 'Q8_0',
				seed: 29,
			}),
			12,
		)
		await oddMoe.executor.destroy()

		for (const options of [oddHybrid, oddMoe]) {
			const input = {
				architecture: options.context.architecture,
				weights: options.weights,
				limit: 12,
				limits: PASS_LIMITS,
				count: 1,
				past: 0,
				depth: options.context.architecture.layers,
			}
			const raw = new Uint8Array(options.context.memory.buffer)
			const mono = buildPassWeights(raw, input)
			const [bank] = planPassBanks(options.weights, PASS_LIMITS)
			const singleBank = requireValue(bank, 'single bank')
			const streamed = new Uint8Array(alignOffset(singleBank.end - singleBank.start, 4))
			// A chunk that is no multiple of 4 goes down to one.
			const writes = Array.from(streamPassWeights(raw, input, singleBank, 2050))
			expect(writes.length).toBeGreaterThan(1)
			for (const { offset, bytes } of writes) {
				expect([offset % 4, bytes.byteLength % 4]).toStrictEqual([0, 0])
				expect(bytes.byteLength).toBeLessThanOrEqual(2048)
				streamed.set(bytes, offset)
			}
			const span = singleBank.end - singleBank.start
			expect(streamed.subarray(0, span)).toStrictEqual(mono.subarray(0, span))
			// The final normalization's gain needs no repacking, so the writes inside it view the memory.
			const gain = options.weights.norm - singleBank.start
			const plain = Array.from(streamPassWeights(raw, input, singleBank, 16)).filter(
				({ offset, bytes }) =>
					offset >= gain &&
					offset + bytes.byteLength <= gain + 4 * options.context.architecture.dimension,
			)
			expect(plain.length).toBeGreaterThan(1)
			expect(plain.every(({ bytes }) => bytes.buffer === raw.buffer)).toBe(true)
			const { embedding } = options.weights
			const size = (embedding.rows * options.context.architecture.dimension * 34) / 32
			const at = embedding.offset - singleBank.start
			expect(embedding.format).toBe('Q8_0')
			expect(streamed.subarray(at, at + size)).toStrictEqual(
				repackQ8_0Run(raw.subarray(embedding.offset, embedding.offset + size)),
			)
		}
	})

	it('writes each byte of a bank once, in ascending order, with every Q8_0 slice repacked', async () => {
		const hybrid = await createBackboneOptions(buildTinyHybridBase(), 12)
		// 33 rows of one block and 17-row experts end inside a 4-byte word.
		const moe = await createBackboneOptions(
			buildMoEBase({
				architecture: {
					...TINY_MOE_ARCHITECTURE,
					width: 17,
					vocabulary: 33,
					moe: { experts: 3, active: 2 },
				},
				format: 'Q8_0',
				seed: 29,
			}),
			12,
		)
		await Promise.all([hybrid.executor.destroy(), moe.executor.destroy()])
		for (const options of [hybrid, moe]) {
			const { architecture } = options.context
			const { dimension, queries, head, width, delta } = architecture
			const { embedding, output, blocks } = options.weights
			const inner = (delta?.values ?? 0) * (delta?.head ?? 0)
			const input = {
				architecture,
				weights: options.weights,
				limit: 12,
				limits: PASS_LIMITS,
				count: 1,
				past: 0,
				depth: architecture.layers,
			}
			const raw = new Uint8Array(options.context.memory.buffer)
			const [bank] = planPassBanks(options.weights, PASS_LIMITS)
			const { start, end } = requireValue(bank, 'single bank')
			const expected = new Uint8Array(alignOffset(end - start, 4))
			expected.set(raw.subarray(start, end))
			const runs = [
				[embedding, dimension] as const,
				...(output === undefined ? [] : [[output, dimension] as const]),
				...blocks.flatMap((block) => [
					...block.projection.map((run) => [run, dimension] as const),
					[block.output, block.mixer === 'attention' ? queries * head : inner] as const,
					...block.gate.map((run) => [run, dimension] as const),
					[block.down, width] as const,
				]),
			]
			const slices = [
				...runs
					.filter(([run]) => run.format === 'Q8_0' && run.rows > 0)
					.map(([run, columns]) => [run.offset, (run.rows * columns) / 32] as const),
				...blocks.flatMap((block) =>
					block.experts === undefined
						? []
						: [block.experts.gate, block.experts.up, block.experts.down]
								.filter((stack) => stack.format === 'Q8_0')
								.flatMap((stack) =>
									Array.from(
										{ length: stack.experts },
										(_, expert) =>
											[stack.offset + expert * stack.stride, stack.stride / 34] as const,
									),
								),
				),
			]
			expect(slices.length).toBeGreaterThan(1)
			for (const [offset, count] of slices) {
				// The layout by its definition: every block's 32 codes, then every block's 2 scale bytes.
				expected.set(
					Uint8Array.from({ length: 34 * count }, (_, at) =>
						requireValue(
							at < 32 * count
								? raw[offset + Math.floor(at / 32) * 34 + 2 + (at % 32)]
								: raw[offset + Math.floor((at - 32 * count) / 2) * 34 + (at % 2)],
							'a source byte',
						),
					),
					offset - start,
				)
			}
			for (const chunk of [36, 2050, undefined]) {
				const written = { bytes: 0 }
				const streamed = new Uint8Array(expected.length)
				for (const { offset, bytes } of streamPassWeights(raw, input, { start, end }, chunk)) {
					expect(offset).toBe(written.bytes)
					expect(bytes.byteLength % 4).toBe(0)
					expect(bytes.byteLength).toBeLessThanOrEqual(chunk ?? UPLOAD_CHUNK)
					streamed.set(bytes, offset)
					written.bytes += bytes.byteLength
				}
				expect(written.bytes).toBe(expected.length)
				expect(streamed).toStrictEqual(expected)
			}
		}
	})

	it('meets 128 MiB binding and bank buffer caps across Option 2 (T=2048/4096/8192) and Qwen3.5-4B (T=4096/8192) with ropeCache.slot and attend.slotDecode', () => {
		const opt2Arch: Architecture = {
			family: 'llama',
			dimension: 512,
			layers: 24,
			queries: 8,
			groups: 4,
			head: 64,
			rotary: 64,
			width: 1536,
			vocabulary: 16_384,
			theta: 500_000,
			epsilon: Math.fround(1e-5),
		}
		const qwen4bArch: Architecture = {
			...QWEN35_ARCHITECTURE,
			dimension: 2560,
			layers: 32,
			queries: 16,
			groups: 4,
			head: 256,
			rotary: 64,
			width: 9216,
			vocabulary: 248_320,
			delta: { interval: 4, keys: 16, values: 32, head: 128, taps: 4 },
		}
		const opt2Tensors = buildLayoutTensors(opt2Arch, {})
		const qwen4bTensors: readonly GGUFTensor[] = listQwen35Tensors(qwen4bArch, true).map(
			([, name, dimensions]): GGUFTensor => ({
				name,
				dimensions,
				format: dimensions.length === 1 || name.endsWith('.ssm_conv1d.weight') ? 'F32' : 'Q8_0',
				offset: 0,
			}),
		)
		const bindingCap = 134_217_728
		const cases: ReadonlyArray<{
			readonly name: string
			readonly architecture: Architecture
			readonly tensors: readonly GGUFTensor[]
			readonly limit: number
			readonly bufferCap: number
			readonly minCacheBanks: number
			readonly hasDelta: boolean
		}> = [
			{
				name: 'Option 2 T=2048',
				architecture: opt2Arch,
				tensors: opt2Tensors,
				limit: 2048,
				bufferCap: 268_435_456,
				minCacheBanks: 1,
				hasDelta: false,
			},
			{
				name: 'Option 2 T=4096',
				architecture: opt2Arch,
				tensors: opt2Tensors,
				limit: 4096,
				bufferCap: 268_435_456,
				minCacheBanks: 1,
				hasDelta: false,
			},
			{
				name: 'Option 2 T=8192',
				architecture: opt2Arch,
				tensors: opt2Tensors,
				limit: 8192,
				bufferCap: 268_435_456,
				minCacheBanks: 2,
				hasDelta: false,
			},
			{
				name: 'Qwen3.5-4B T=4096',
				architecture: qwen4bArch,
				tensors: qwen4bTensors,
				limit: 4096,
				bufferCap: 1_073_741_824,
				minCacheBanks: 1,
				hasDelta: true,
			},
			{
				name: 'Qwen3.5-4B T=8192',
				architecture: qwen4bArch,
				tensors: qwen4bTensors,
				limit: 8192,
				bufferCap: 1_073_741_824,
				minCacheBanks: 1,
				hasDelta: true,
			},
		]
		for (const item of cases) {
			const limits: DeviceLimits = {
				buffer: item.bufferCap,
				binding: bindingCap,
				bindings: 8,
				alignment: 256,
				groups: 65_535,
				invocations: 256,
				storage: 16_384,
			}
			const weights = computeWeightLayout(item.architecture, item.limit, item.tensors)
			const plan = planPasses({
				architecture: item.architecture,
				weights,
				limit: item.limit,
				limits,
				count: 1,
				past: 1,
				depth: item.architecture.layers,
			})
			expect(plan.buffers[0]).toBeLessThanOrEqual(bindingCap)
			expect(plan.buffers.every((bytes) => bytes <= limits.buffer)).toBe(true)
			expect(plan.caches.buffers.length).toBeGreaterThanOrEqual(item.minCacheBanks)
			expect(plan.caches.blocks).toHaveLength(item.architecture.layers)
			const loose = fusePasses(plan.passes, { limits, strict: false })
			const strictFused = fusePasses(plan.passes, {
				limits,
				strict: true,
			})
			for (const list of [plan.passes, loose, strictFused]) {
				for (const pass of list) {
					expect(pass.bindings.length).toBeLessThanOrEqual(8)
					for (const bind of pass.bindings) {
						expect(bind.size).toBeLessThanOrEqual(bindingCap)
						expect(bind.offset % 256).toBe(0)
						const bufBytes = plan.buffers[bind.buffer] ?? 0
						expect(bind.offset + bind.size).toBeLessThanOrEqual(bufBytes)
					}
				}
			}
			const looseSelections = loose.map((pass) => resolvePassProgram(pass))
			expect(looseSelections).toContainEqual({
				program: 'ropeCache',
				entry: 'slot',
			})
			expect(looseSelections).toContainEqual({
				program: 'attend',
				entry: 'slotDecode',
			})
			const strictSelections = strictFused.map((pass) => resolvePassProgram(pass))
			expect(strictSelections).toContainEqual({
				program: 'ropeCache',
				entry: 'slot',
			})
			expect(strictSelections).toContainEqual({
				program: 'attend',
				entry: 'slot',
			})
			expect(
				looseSelections.some((sel) => sel.program === 'convolve' && sel.entry === 'slot'),
			).toBe(item.hasDelta)
			expect(looseSelections.some((sel) => sel.program === 'recur' && sel.entry === 'slot')).toBe(
				item.hasDelta,
			)
		}
	})
})

describe('computePassStateLayout', () => {
	it('sizes Option 2 dense at 8.81 MiB, Qwen3.5-4B dense at 66.03 MiB, includes hidden on MoE, and leaves computeMemoryLayout untouched', () => {
		const opt2Arch: Architecture = {
			family: 'llama',
			dimension: 512,
			layers: 24,
			queries: 8,
			groups: 4,
			head: 64,
			rotary: 64,
			width: 1536,
			vocabulary: 16_384,
			theta: 500_000,
			epsilon: Math.fround(1e-5),
		}
		const qwen4bArch: Architecture = {
			...QWEN35_ARCHITECTURE,
			dimension: 2560,
			layers: 32,
			queries: 16,
			groups: 4,
			head: 256,
			rotary: 64,
			width: 9216,
			vocabulary: 248_320,
			delta: { interval: 4, keys: 16, values: 32, head: 128, taps: 4 },
		}
		const opt2State = computePassStateLayout(opt2Arch, 4096)
		expect(opt2State.projected).toBe(0)
		expect(opt2State.hidden).toBeUndefined()
		expect(opt2State.experts).toBeUndefined()
		expect(opt2State.length).toBe(9_240_576)
		expect((opt2State.length / 2 ** 20).toFixed(2)).toBe('8.81')
		expect(computePassStateLayout(opt2Arch, 8192).length).toBe(opt2State.length)

		const qwen4bState = computePassStateLayout(qwen4bArch, 4096)
		expect(qwen4bState.projected).toBe(0)
		expect(qwen4bState.hidden).toBeUndefined()
		expect(qwen4bState.experts).toBeUndefined()
		expect(qwen4bState.length).toBe(69_232_640)
		expect((qwen4bState.length / 2 ** 20).toFixed(2)).toBe('66.03')
		expect(computePassStateLayout(qwen4bArch, 8192).length).toBe(qwen4bState.length)

		const moeState = computePassStateLayout(TINY_MOE_ARCHITECTURE, 64)
		expect(moeState.projected).toBe(0)
		expect(moeState.experts).toBeDefined()
		expect(moeState.hidden).toBeDefined()
		const widest = Math.max(
			TINY_MOE_ARCHITECTURE.dimension,
			TINY_MOE_ARCHITECTURE.queries * TINY_MOE_ARCHITECTURE.head,
			TINY_MOE_ARCHITECTURE.width,
		)
		const active = Math.min(64, FORWARD_CHUNK)
		expect(moeState.length).toBe(
			4 * alignOffset((moeState.hidden ?? 0) + active * widest, MEMORY_ALIGNMENT),
		)

		// Verify computeMemoryLayout and computeMemoryLength still include caches + quantized scratch
		const monoOpt2 = computeMemoryLayout(opt2Arch, 4096)
		expect(monoOpt2.activations).toBeGreaterThan(0)
		expect(monoOpt2.weights).toBe(4 * computeMemoryLength(opt2Arch, 4096))
		expect(monoOpt2.weights).toBeGreaterThan(134_217_728)
		expect(opt2State.length).toBeLessThan(monoOpt2.weights)
	})
})

describe('planPassRotary', () => {
	it('places rotary inline on the last bank, spills when the cap is exceeded, and returns undefined for delta-only models', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		await options.executor.destroy()
		const { architecture } = options.context
		const input = {
			architecture,
			weights: options.weights,
			limit: 32,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: architecture.layers,
		}
		const banks = planPassBanks(options.weights, PASS_LIMITS)
		const lastBank = requireValue(banks.at(-1))
		const expectedSize = 4 * 32 * architecture.rotary
		const tailAligned = alignOffset(lastBank.end - lastBank.start, PASS_LIMITS.alignment)

		const inline = planPassRotary(input, banks)
		expect(inline).toStrictEqual({
			buffer: banks.length,
			offset: tailAligned,
			size: expectedSize,
		})

		const spilled = planPassRotary({ ...input, cap: tailAligned }, banks)
		expect(spilled).toStrictEqual({
			buffer: 1 + banks.length,
			offset: 0,
			size: expectedSize,
		})

		const noBanks = planPassRotary(input, [])
		expect(noBanks).toStrictEqual({
			buffer: 1,
			offset: 0,
			size: expectedSize,
		})

		const hybrid = await createBackboneOptions(buildTinyHybridBase(), 32)
		await hybrid.executor.destroy()
		const deltaOnly = {
			...input,
			architecture: { ...hybrid.context.architecture, layers: 1 },
			weights: {
				...hybrid.weights,
				blocks: hybrid.weights.blocks.slice(0, 1),
			},
		}
		expect(planPassRotary(deltaOnly, banks)).toBeUndefined()
		expect(
			planPassRotary({ ...input, architecture: { ...architecture, rotary: 0 } }, banks),
		).toBeUndefined()
	})
})

describe('planPassCaches', () => {
	it('packs multi-bank aligned cache slices under tight buffer caps and enforces the 128 MiB binding limit', async () => {
		const hybrid = await createBackboneOptions(buildTinyHybridBase(), 32)
		await hybrid.executor.destroy()
		const { architecture } = hybrid.context
		const delta = requireValue(architecture.delta)
		const winElems = (delta.taps - 1) * computeChannels(delta)
		const matElems = delta.values * delta.head * delta.head
		const deltaSliceBytes = 4 * (winElems + matElems)
		const attnSliceBytes = 8 * 32 * architecture.groups * architecture.head
		const singleCap = Math.max(deltaSliceBytes, attnSliceBytes)
		// Tight buffer cap forces each slice into its own bank when two do not fit together, ignoring input.cap
		const tightLimits: DeviceLimits = {
			...PASS_LIMITS,
			buffer: alignOffset(singleCap, PASS_LIMITS.alignment) + 256,
			binding: 134_217_728,
			alignment: 256,
		}
		const plan = planPassCaches(
			{
				architecture,
				weights: hybrid.weights,
				limit: 32,
				limits: tightLimits,
				count: 1,
				past: 0,
				depth: architecture.layers,
				cap: 1024,
			},
			4,
		)
		expect(plan.blocks).toHaveLength(architecture.layers)
		expect(plan.buffers.length).toBeGreaterThanOrEqual(2)
		for (const bytes of plan.buffers) {
			expect(bytes).toBeLessThanOrEqual(tightLimits.buffer)
		}
		for (const block of plan.blocks) {
			expect(block.offset % 256).toBe(0)
			expect(block.buffer).toBeGreaterThanOrEqual(4)
			const bankBytes = plan.buffers[block.buffer - 4] ?? 0
			expect(block.offset + block.size).toBeLessThanOrEqual(bankBytes)
		}
		expect(
			plan.blocks.map((block) =>
				block.mixer === 'attention'
					? {
							mixer: block.mixer,
							keys: block.keys,
							values: block.values,
							stride: block.stride,
							size: block.size,
						}
					: {
							mixer: block.mixer,
							window: block.window,
							matrix: block.matrix,
							size: block.size,
						},
			),
		).toStrictEqual(
			computeMixers(architecture).map((mixer) =>
				mixer === 'attention'
					? {
							mixer,
							keys: 0,
							values: 32 * architecture.groups * architecture.head,
							stride: 4 * architecture.groups * architecture.head,
							size: attnSliceBytes,
						}
					: {
							mixer,
							window: 0,
							matrix: winElems,
							size: deltaSliceBytes,
						},
			),
		)

		// Boundary check: exact 128 MiB single attention slice allowed; > 128 MiB refused with DEVICE
		const boundaryArch: Architecture = {
			family: 'llama',
			dimension: 1024,
			layers: 2,
			queries: 4,
			groups: 4,
			head: 256,
			rotary: 64,
			width: 2048,
			vocabulary: 256,
			theta: 500_000,
			epsilon: Math.fround(1e-5),
		}
		const boundaryLimits: DeviceLimits = {
			...PASS_LIMITS,
			buffer: 268_435_456,
			binding: 134_217_728,
			alignment: 256,
		}
		const exact = planPassCaches(
			{
				architecture: boundaryArch,
				weights: hybrid.weights,
				limit: 16_384,
				limits: boundaryLimits,
				count: 1,
				past: 0,
				depth: 2,
			},
			2,
		)
		expect(exact.blocks.map((block) => block.size)).toStrictEqual([134_217_728, 134_217_728])
		expect(exact.buffers).toStrictEqual([268_435_456])

		const refused = captureError(() =>
			planPassCaches(
				{
					architecture: boundaryArch,
					weights: hybrid.weights,
					limit: 16_385,
					limits: boundaryLimits,
					count: 1,
					past: 0,
					depth: 2,
				},
				2,
			),
		)
		expect(isInferError(refused) ? refused.code : refused).toBe('DEVICE')
	})

	it('sizes F16 and Q8_0 attention caches for Opt2 and 4B scales at 4K and 8K and enforces alignment with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildQ8SlotTestBase('normal'), 16)
		await options.executor.destroy()
		const limits128: DeviceLimits = {
			...PASS_LIMITS,
			buffer: 1_073_741_824,
			binding: 134_217_728,
			alignment: 256,
		}
		const opt2Arch: Architecture = {
			family: 'qwen35',
			dimension: 2048,
			layers: 32,
			queries: 16,
			groups: 2,
			head: 256,
			rotary: 64,
			width: 6144,
			vocabulary: 264,
			theta: 10_000_000,
			epsilon: Math.fround(1e-6),
		}
		const fourBArch: Architecture = {
			...opt2Arch,
			dimension: 2560,
			layers: 36,
			queries: 16,
			groups: 4,
			head: 256,
		}
		for (const [arch, limit, format] of [
			[opt2Arch, 4096, 'F16'],
			[opt2Arch, 8192, 'F16'],
			[opt2Arch, 4096, 'Q8_0'],
			[opt2Arch, 8192, 'Q8_0'],
			[fourBArch, 4096, 'F16'],
			[fourBArch, 8192, 'F16'],
			[fourBArch, 4096, 'Q8_0'],
			[fourBArch, 8192, 'Q8_0'],
		] as const) {
			const plan = planPassCaches(
				{
					architecture: arch,
					weights: options.weights,
					limit,
					limits: limits128,
					count: 1,
					past: 0,
					depth: arch.layers,
					cache: format,
				},
				4,
			)
			const rowBytes = computeCacheRowBytes(arch.groups * arch.head, format)
			const expectedSlice = 2 * limit * rowBytes
			expect(plan.blocks).toHaveLength(arch.layers)
			for (const block of plan.blocks) {
				if (block.mixer !== 'attention') throw new Error('expected attention cache block')
				expect(block.format).toBe(format)
				expect(block.stride).toBe(rowBytes)
				expect(block.values).toBe((limit * rowBytes) / 4)
				expect(block.size).toBe(expectedSlice)
				expect(block.size).toBeLessThanOrEqual(limits128.binding)
				expect(block.offset % limits128.alignment).toBe(0)
			}
			for (const bytes of plan.buffers) {
				expect(bytes).toBeLessThanOrEqual(PASS_BANK_CAP)
			}
		}

		// Refusals: odd head for F16, unaligned head or span for Q8_0
		const oddHead = captureError(() =>
			planPassCaches(
				{
					architecture: { ...options.context.architecture, head: 31 },
					weights: options.weights,
					limit: 16,
					limits: limits128,
					count: 1,
					past: 0,
					depth: 1,
					cache: 'F16',
				},
				2,
			),
		)
		const badQ8Head = captureError(() =>
			planPassCaches(
				{
					architecture: {
						...options.context.architecture,
						head: 16,
						groups: 4,
					},
					weights: options.weights,
					limit: 16,
					limits: limits128,
					count: 1,
					past: 0,
					depth: 1,
					cache: 'Q8_0',
				},
				2,
			),
		)
		const badQ8Span = captureError(() =>
			planPassCaches(
				{
					architecture: {
						...options.context.architecture,
						head: 32,
						groups: 1,
					},
					weights: options.weights,
					limit: 16,
					limits: limits128,
					count: 1,
					past: 0,
					depth: 1,
					cache: 'Q8_0',
				},
				2,
			),
		)
		expect(
			[oddHead, badQ8Head, badQ8Span].map((e) => (isInferError(e) ? e.code : e)),
		).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT'])
	})

	it('emits plan.table, shifts adapter/section indices, and selects slotsF16/slotsQ8_0 in planPasses while keeping F32 identical', async () => {
		const options = await createBackboneOptions(buildQ8SlotTestBase('normal'), 16)
		await options.executor.destroy()
		const arch = options.context.architecture
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: arch.family,
			alpha: 4,
			pairs: [buildAdapterPair(arch, 0, 'ffn_gate')],
		})
		const section = new Section({
			digest: 'b'.repeat(64),
			family: arch.family,
			entries: [buildSectionEntry(arch, 'attn_output', 0)],
		})
		const f32Plan = planPasses({
			architecture: arch,
			weights: options.weights,
			limit: 16,
			limits: PASS_LIMITS,
			count: 3,
			past: 5,
			depth: arch.layers,
			adapter,
			patch: section,
		})
		expect(f32Plan.table).toBeUndefined()
		const f32RotarySpill =
			f32Plan.rotary !== undefined && f32Plan.rotary.buffer > f32Plan.banks.length ? 1 : 0
		const f32CacheEnd = 1 + f32Plan.banks.length + f32RotarySpill + f32Plan.caches.buffers.length
		const f32Lora = f32Plan.passes.find((pass) => pass.program === 'lora')
		expect(f32Lora?.bindings[1]?.buffer).toBe(f32CacheEnd)
		expect(
			f32Plan.passes.some((pass) => pass.bindings.some((b) => b.buffer === f32CacheEnd + 1)),
		).toBe(true)

		for (const format of ['F16', 'Q8_0'] as const) {
			const compactPlan = planPasses({
				architecture: arch,
				weights: options.weights,
				limit: 16,
				limits: PASS_LIMITS,
				count: 3,
				past: 5,
				depth: arch.layers,
				cache: format,
				adapter,
				patch: section,
			})
			const rotarySpill =
				compactPlan.rotary !== undefined && compactPlan.rotary.buffer > compactPlan.banks.length
					? 1
					: 0
			const cacheEnd =
				1 + compactPlan.banks.length + rotarySpill + compactPlan.caches.buffers.length
			expect(compactPlan.table).toBe(cacheEnd)
			expect(compactPlan.buffers[cacheEnd]).toBe(alignOffset(4 * (4 + 2 * 16), 16))
			const compactLora = compactPlan.passes.find((pass) => pass.program === 'lora')
			expect(compactLora?.bindings[1]?.buffer).toBe(cacheEnd + 1)
			expect(
				compactPlan.passes.some((pass) => pass.bindings.some((b) => b.buffer === cacheEnd + 2)),
			).toBe(true)
			const copies = compactPlan.passes.filter((pass) => pass.program === 'copy')
			const attends = compactPlan.passes.filter((pass) => pass.program === 'attend')
			expect(copies.length).toBeGreaterThanOrEqual(2)
			expect(attends.length).toBeGreaterThanOrEqual(1)
			const copyEntry = format === 'F16' ? 'slotsF16' : 'slotsQ8_0'
			const attendEntry = format === 'F16' ? 'slotsF16Fast' : 'slotsQ8_0Fast'
			for (const copy of copies) {
				expect(copy.bindings).toHaveLength(3)
				expect(copy.bindings[2]?.buffer).toBe(cacheEnd)
				expect(resolvePassProgram(copy)).toStrictEqual({
					program: 'copy',
					entry: copyEntry,
				})
			}
			for (const attend of attends) {
				expect(attend.bindings).toHaveLength(3)
				expect(attend.bindings[2]?.buffer).toBe(cacheEnd)
				expect(attend.parameters[8]).toBe(8)
				expect(resolvePassProgram(attend)).toStrictEqual({
					program: 'attend',
					entry: attendEntry,
				})
			}
		}
	})
})

describe('computeExpertScratch', () => {
	it('returns undefined for a dense architecture', () => {
		const { moe: _moe, ...dense } = TINY_MOE_ARCHITECTURE
		expect(computeExpertScratch(dense, 8, 1000)).toBeUndefined()
	})

	it('places the regions in order on aligned boundaries, the routing weights and the ledger after the outputs', () => {
		const [layout, end] = requireValue(computeExpertScratch(TINY_MOE_ARCHITECTURE, 8, 1000))
		const order = [
			layout.descriptor,
			layout.routes,
			layout.scores,
			layout.scratch,
			layout.output,
			layout.weights,
			layout.ledger,
		]
		expect(order.every((offset) => offset % MEMORY_ALIGNMENT === 0)).toBe(true)
		expect(layout.descriptor).toBeGreaterThanOrEqual(1000)
		expect(layout.routes - layout.descriptor).toBeGreaterThanOrEqual(19)
		expect(layout.scores - layout.routes).toBeGreaterThanOrEqual(8 * 2)
		expect(layout.scratch - layout.scores).toBeGreaterThanOrEqual(8 * 4)
		expect(layout.output - layout.scratch).toBeGreaterThanOrEqual(8 * 2 * 2 * 16)
		expect(layout.weights - layout.output).toBeGreaterThanOrEqual(8 * 2 * 32)
		expect(layout.ledger - layout.weights).toBeGreaterThanOrEqual(8 * 2)
		expect(end).toBe(layout.ledger + computeLedgerLength(TINY_MOE_ARCHITECTURE))
	})

	it('keeps computeMemoryLength a quarter of computeMemoryLayout weights for granitemoe and dense shapes', () => {
		const { moe: _moe, scales: _scales, ...dense } = TINY_MOE_ARCHITECTURE
		const architectures: readonly Architecture[] = [
			TINY_MOE_ARCHITECTURE,
			QUANT_MOE_ARCHITECTURE,
			dense,
		]
		for (const architecture of architectures) {
			for (const limit of [1, 7, 32]) {
				const layout = computeMemoryLayout(architecture, limit)
				expect(4 * computeMemoryLength(architecture, limit)).toBe(layout.weights)
				expect(layout.experts === undefined).toBe(architecture.moe === undefined)
			}
		}
	})

	it('leaves every dense offset unchanged beside the expert scratch', () => {
		const { moe: _moe, ...dense } = TINY_MOE_ARCHITECTURE
		const sparse = computeMemoryLayout(TINY_MOE_ARCHITECTURE, 8)
		const plain = computeMemoryLayout(dense, 8)
		expect({
			...sparse,
			experts: undefined,
			quantized: 0,
			weights: 0,
		}).toStrictEqual({
			...plain,
			experts: undefined,
			quantized: 0,
			weights: 0,
		})
		expect(sparse.quantized).toBeGreaterThan(plain.quantized)
	})

	it('decouples activation and adapter scratch capacity at FORWARD_CHUNK while scaling KV cache with limit', () => {
		const adapter = new Adapter({
			digest: 'd'.repeat(64),
			family: 'llama',
			alpha: 8,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 17)],
		})
		for (const architecture of [SMOLLM_ARCHITECTURE, QWEN35_ARCHITECTURE, TINY_MOE_ARCHITECTURE]) {
			const baseLayout = computeMemoryLayout(architecture, FORWARD_CHUNK)
			const baseScratch = baseLayout.weights / 4 - baseLayout.activations
			for (const limit of [1024, 4096, 8192, 16384, 65536]) {
				const largeLayout = computeMemoryLayout(architecture, limit)
				const largeScratch = largeLayout.weights / 4 - largeLayout.activations
				expect(largeScratch).toBe(baseScratch)
				expect(largeLayout.activations).toBeGreaterThan(baseLayout.activations)
				expect(4 * computeMemoryLength(architecture, limit)).toBe(largeLayout.weights)
			}
		}
		for (const [architecture, tensors] of [
			[SMOLLM_ARCHITECTURE, buildLayoutTensors(SMOLLM_ARCHITECTURE, {})],
			[QWEN35_ARCHITECTURE, buildQwen35Tensors()],
		] as const) {
			const baseWeights = computeWeightLayout(architecture, FORWARD_CHUNK, tensors)
			const baseTable = computePassTable({
				architecture,
				weights: baseWeights,
				limit: FORWARD_CHUNK,
				limits: PASS_LIMITS,
				count: 1,
				past: 0,
				depth: 1,
			})
			for (const limit of [8192, 65536]) {
				const deepWeights = computeWeightLayout(architecture, limit, tensors)
				expect(
					computePassTable({
						architecture,
						weights: deepWeights,
						limit,
						limits: PASS_LIMITS,
						count: 1,
						past: 0,
						depth: 1,
					}),
				).toBe(baseTable)
			}
		}
		expect(computePassAdapterLayout(adapter, 65536, PASS_LIMITS.alignment)).toStrictEqual(
			computePassAdapterLayout(adapter, FORWARD_CHUNK, PASS_LIMITS.alignment),
		)
	})
})

describe('computeLedgerLength', () => {
	it('counts the fault word and two masks per layer of ceil(experts / 32) words', () => {
		expect(
			computeLedgerLength({
				...TINY_MOE_ARCHITECTURE,
				layers: 24,
				moe: { experts: 40, active: 8 },
			}),
		).toBe(97)
		expect(computeLedgerLength(TINY_MOE_ARCHITECTURE)).toBe(5)
		expect(
			computeLedgerLength({
				...TINY_MOE_ARCHITECTURE,
				moe: { experts: 32, active: 8 },
			}),
		).toBe(5)
		expect(
			computeLedgerLength({
				...TINY_MOE_ARCHITECTURE,
				moe: { experts: 33, active: 8 },
			}),
		).toBe(9)
	})

	it('returns 0 for a dense architecture', () => {
		const { moe: _moe, ...dense } = TINY_MOE_ARCHITECTURE
		expect(computeLedgerLength(dense)).toBe(0)
	})
})

describe('readExpertLedger', () => {
	it('reads each layer predicted and routed experts in ascending order and a clear fault word', () => {
		expect(
			readExpertLedger(Uint32Array.of(0, 0b1001, 0b0110, 0b0011, 0b1100), TINY_MOE_ARCHITECTURE),
		).toStrictEqual({
			fault: false,
			predicted: [
				[0, 3],
				[0, 1],
			],
			routed: [
				[1, 2],
				[2, 3],
			],
		})
	})

	it('reads any nonzero fault word as a fault', () => {
		expect(readExpertLedger(Uint32Array.of(1, 0, 0, 0, 0), TINY_MOE_ARCHITECTURE).fault).toBe(true)
		expect(
			readExpertLedger(Uint32Array.of(0x8000_0000, 0, 0, 0, 0), TINY_MOE_ARCHITECTURE).fault,
		).toBe(true)
	})

	it('reads mask bits at or past the expert count as no expert', () => {
		const ledger = readExpertLedger(Uint32Array.of(0, 0b11_0001, 0, 0, 0), TINY_MOE_ARCHITECTURE)
		expect(ledger.predicted[0]).toStrictEqual([0])
	})

	it('reads masks that span more than one word', () => {
		const architecture = {
			...TINY_MOE_ARCHITECTURE,
			layers: 1,
			moe: { experts: 40, active: 8 },
		}
		const ledger = readExpertLedger(Uint32Array.of(0, 0x8000_0000, 0b1000_0001, 0, 0), architecture)
		expect(ledger.predicted).toStrictEqual([[31, 32, 39]])
		expect(ledger.routed).toStrictEqual([[]])
	})

	it('reads the words a short ledger lacks as zeros', () => {
		expect(readExpertLedger(Uint32Array.of(0, 0b10), TINY_MOE_ARCHITECTURE)).toStrictEqual({
			fault: false,
			predicted: [[1], []],
			routed: [[], []],
		})
	})

	it('reads no layer for a dense architecture', () => {
		const { moe: _moe, ...dense } = TINY_MOE_ARCHITECTURE
		expect(readExpertLedger(Uint32Array.of(1, 1, 1), dense)).toStrictEqual({
			fault: false,
			predicted: [],
			routed: [],
		})
	})
})

const TILE_STATE = { buffer: 0, offset: 0, size: 65_536 }

const TILE_WEIGHTS = { buffer: 1, offset: 0, size: 65_536 }

const GATE_WORDS: readonly number[] = [0, 0, 4096, 0, 2, 32, 256, 0, 0, 256, 1, 512, 64, 2, 0]

const UP_WORDS: readonly number[] = [0, 0, 4096, 0, 2, 32, 256, 0, 0, 256, 1, 544, 64, 2, 0]

const TILE_PASSES: readonly PassDispatch[] = [
	{
		program: 'expertBucket',
		bindings: [TILE_STATE, TILE_WEIGHTS],
		groups: [1, 1, 1],
		parameters: [0, 4, 2, 2, 32, 2],
	},
	{
		program: 'expert',
		format: 'Q4_K',
		bindings: [TILE_STATE, TILE_WEIGHTS],
		groups: [1, 2, 1],
		parameters: [...GATE_WORDS, 3],
	},
	{
		program: 'expert',
		format: 'Q4_K',
		bindings: [TILE_STATE, TILE_WEIGHTS],
		groups: [1, 2, 1],
		parameters: [...UP_WORDS, 3],
	},
	{
		program: 'gate',
		bindings: [TILE_STATE],
		groups: [1, 1, 1],
		parameters: [512, 0, 32, 2],
	},
	{
		program: 'expertGate',
		format: 'Q4_K',
		bindings: [TILE_STATE, TILE_WEIGHTS, TILE_WEIGHTS, TILE_WEIGHTS],
		groups: [1, 2, 1],
		parameters: [...Array.from({ length: 18 }, () => 0), 2],
	},
]

const FUSABLE_PASSES: readonly PassDispatch[] = TILE_PASSES.map((pass) =>
	pass.program === 'expert' ? { ...pass, parameters: [...pass.parameters.slice(0, 15), 0] } : pass,
)

describe('resolvePassProgram', () => {
	it('resolves expertBucket to main and the tile32 selector words to tile32 for expert and expertGate', () => {
		expect(TILE_PASSES.map((pass) => resolvePassProgram(pass))).toStrictEqual([
			{ program: 'expertBucket', entry: 'main' },
			{ program: 'expert', entry: 'tile32', format: 'Q4_K' },
			{ program: 'expert', entry: 'tile32', format: 'Q4_K' },
			{ program: 'gate', entry: 'main' },
			{ program: 'expertGate', entry: 'tile32', format: 'Q4_K' },
		])
	})

	it.for(['F32', 'BF16', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const)(
		'resolves the %s expert selection, main for the forward and gradient for the transpose',
		(format) => {
			const stack = {
				offset: 0,
				format,
				rows: 32,
				experts: 2,
				stride: 4096,
			}
			const options = {
				columns: 256,
				count: 2,
				routes: 0,
				source: { offset: 0, stride: 256, spread: 1 },
				destination: { offset: 0, stride: 32 },
				accumulate: false,
			}
			const state = { buffer: 0, offset: 0, size: 4096 }
			const forward = buildExpertPass(PASS_LIMITS, state, stack, {
				...options,
				transpose: false,
			})
			const gradient = buildExpertPass(PASS_LIMITS, state, stack, {
				...options,
				transpose: true,
			})
			expect(resolvePassProgram(forward)).toStrictEqual({
				program: 'expert',
				format,
				entry: 'main',
			})
			expect(resolvePassProgram(gradient)).toStrictEqual({
				program: 'expert',
				format,
				entry: 'gradient',
			})
		},
	)

	it('resolves the route program, main then tally, and the mixture and factor programs at main', () => {
		const state = { buffer: 0, offset: 0, size: 4096 }
		const [main, tally] = buildRoutePasses(PASS_LIMITS, state, {
			logits: { offset: 0, stride: 4 },
			routes: 64,
			weights: 128,
			count: 2,
			experts: 4,
			active: 2,
			fault: 256,
			mask: 257,
		})
		expect(resolvePassProgram(requireValue(main))).toStrictEqual({
			program: 'route',
			entry: 'main',
		})
		expect(resolvePassProgram(requireValue(tally))).toStrictEqual({
			program: 'route',
			entry: 'tally',
		})
		const rows = { offset: 0, stride: 4 }
		expect(
			resolvePassProgram(
				buildFactorPass(PASS_LIMITS, state, {
					source: rows,
					destination: rows,
					count: 1,
					width: 4,
					scale: 2,
				}),
			),
		).toStrictEqual({ program: 'factor', entry: 'main' })
		expect(
			resolvePassProgram(
				buildMixturePass(PASS_LIMITS, state, {
					output: rows,
					weights: 64,
					active: 2,
					destination: rows,
					count: 1,
					width: 4,
					accumulate: false,
				}),
			),
		).toStrictEqual({ program: 'mixture', entry: 'main' })
	})

	it('refuses an expert pass that names no weight format with ARGUMENT', () => {
		expect(() =>
			resolvePassProgram({
				program: 'expert',
				bindings: [],
				groups: [1, 1, 1],
				parameters: [],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it('resolves a select pass with mode 4 to mask', () => {
		expect(
			resolvePassProgram({
				program: 'select',
				bindings: [],
				groups: [1, 1, 1],
				parameters: [4, 0, 0, 0, 1, 0, 0],
			}),
		).toStrictEqual({ program: 'select', entry: 'mask' })
	})

	it('resolves the slots entry from the trailing selector word of copy, convolve, and recur', () => {
		const range = { buffer: 0, offset: 0, size: 4096 }
		const groups: [number, number, number] = [1, 1, 1]
		expect(
			resolvePassProgram({
				program: 'copy',
				bindings: [range],
				groups,
				parameters: [0, 64, 128, 64, 1, 64, 1],
			}),
		).toStrictEqual({ program: 'copy', entry: 'slots' })
		expect(
			resolvePassProgram({
				program: 'convolve',
				bindings: [range],
				groups,
				parameters: [0, 8224, 4, 1, 6144, 100, 0, 1],
			}),
		).toStrictEqual({ program: 'convolve', entry: 'slots' })
		expect(
			resolvePassProgram({
				program: 'recur',
				bindings: [range],
				groups,
				parameters: [0, 8, 16, 4096, 1, 16, 16, 128, 8224, 0, 0, 1],
			}),
		).toStrictEqual({ program: 'recur', entry: 'slots' })
	})

	it('resolves attend to slots or slotsFast from the words at indices 14 and 15', () => {
		const range = { buffer: 0, offset: 0, size: 4096 }
		const groups: [number, number, number] = [1, 1, 1]
		const base = [0, 64, 64, 128, 192, 256, 512, 64, 1, 1, 2, 2, 64, 1]
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [range],
				groups,
				parameters: [...base, 0, 1],
			}),
		).toStrictEqual({ program: 'attend', entry: 'slots' })
		expect(
			resolvePassProgram({
				program: 'attend',
				bindings: [range],
				groups,
				parameters: [...base, 1, 1],
			}),
		).toStrictEqual({ program: 'attend', entry: 'slotsFast' })
	})

	it('keeps the main and slot entries of copy, convolve, and recur when the trailing word is omitted or 0', () => {
		const range = { buffer: 0, offset: 0, size: 4096 }
		const other = { buffer: 1, offset: 0, size: 4096 }
		const third = { buffer: 2, offset: 0, size: 4096 }
		const groups: [number, number, number] = [1, 1, 1]
		const omitted: readonly number[] = []
		const zero: readonly number[] = [0]
		for (const tail of [omitted, zero]) {
			const copy = [0, 64, 128, 64, 1, 64, ...tail]
			expect(
				resolvePassProgram({
					program: 'copy',
					bindings: [range],
					groups,
					parameters: copy,
				}),
			).toStrictEqual({ program: 'copy', entry: 'main' })
			expect(
				resolvePassProgram({
					program: 'copy',
					bindings: [range, other],
					groups,
					parameters: copy,
				}),
			).toStrictEqual({ program: 'copy', entry: 'slot' })
			const convolve = [0, 8224, 4, 1, 6144, 100, 0, ...tail]
			expect(
				resolvePassProgram({
					program: 'convolve',
					bindings: [range, other],
					groups,
					parameters: convolve,
				}),
			).toStrictEqual({ program: 'convolve', entry: 'main' })
			expect(
				resolvePassProgram({
					program: 'convolve',
					bindings: [range, other, third],
					groups,
					parameters: convolve,
				}),
			).toStrictEqual({ program: 'convolve', entry: 'slot' })
			const recur = [0, 8, 16, 4096, 1, 16, 16, 128, 8224, 0, 0, ...tail]
			expect(
				resolvePassProgram({
					program: 'recur',
					bindings: [range],
					groups,
					parameters: recur,
				}),
			).toStrictEqual({ program: 'recur', entry: 'main' })
			expect(
				resolvePassProgram({
					program: 'recur',
					bindings: [range, other],
					groups,
					parameters: recur,
				}),
			).toStrictEqual({ program: 'recur', entry: 'slot' })
		}
	})

	it('keeps the main, slot, fast, and slotFast entries of attend when the trailing word is omitted or 0', () => {
		const range = { buffer: 0, offset: 0, size: 4096 }
		const other = { buffer: 1, offset: 0, size: 4096 }
		const groups: [number, number, number] = [1, 1, 1]
		const base = [0, 64, 64, 128, 192, 256, 512, 64, 1, 1, 2, 2, 64, 1]
		const omitted: readonly number[] = []
		const zero: readonly number[] = [0]
		for (const tail of [omitted, zero]) {
			const main = [...base, 0, ...tail]
			const fast = [...base, 1, ...tail]
			expect(
				resolvePassProgram({
					program: 'attend',
					bindings: [range],
					groups,
					parameters: main,
				}),
			).toStrictEqual({ program: 'attend', entry: 'main' })
			expect(
				resolvePassProgram({
					program: 'attend',
					bindings: [range, other],
					groups,
					parameters: main,
				}),
			).toStrictEqual({ program: 'attend', entry: 'slot' })
			expect(
				resolvePassProgram({
					program: 'attend',
					bindings: [range],
					groups,
					parameters: fast,
				}),
			).toStrictEqual({ program: 'attend', entry: 'fast' })
			expect(
				resolvePassProgram({
					program: 'attend',
					bindings: [range, other],
					groups,
					parameters: fast,
				}),
			).toStrictEqual({ program: 'attend', entry: 'slotFast' })
		}
	})
})

const SKINNY_LIMIT = 65_535

const SKINNY_SHAPES: ReadonlyArray<
	readonly [
		label: string,
		program: 'multiply' | 'transpose',
		format: WeightFormat,
		rows: number,
		columns: number,
		count: number,
		mode: number,
		skinny: SkinnyPass['program'] | undefined,
	]
> = [
	['profiled multiply 8 x 1024', 'multiply', 'F32', 8, 1024, 64, 0, 'skinnyMultiply'],
	['profiled multiply 8 x 3584', 'multiply', 'F32', 8, 3584, 64, 0, 'skinnyMultiply'],
	['profiled multiply 8 x 2048', 'multiply', 'F32', 8, 2048, 64, 0, 'skinnyMultiply'],
	['profiled multiply 3584 x 8', 'multiply', 'F32', 3584, 8, 64, 0, undefined],
	['profiled multiply 6144 x 8', 'multiply', 'F32', 6144, 8, 64, 0, undefined],
	['profiled multiply 1024 x 8', 'multiply', 'F32', 1024, 8, 64, 0, undefined],
	['profiled multiply 2048 x 8', 'multiply', 'F32', 2048, 8, 64, 0, undefined],
	['profiled multiply 4096 x 8', 'multiply', 'F32', 4096, 8, 64, 0, undefined],
	['profiled multiply 16 x 8', 'multiply', 'F32', 16, 8, 64, 0, undefined],
	['profiled multiply 512 x 8', 'multiply', 'F32', 512, 8, 64, 0, undefined],
	['profiled transpose 3584 x 8', 'transpose', 'F32', 3584, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 6144 x 8', 'transpose', 'F32', 6144, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 1024 x 8', 'transpose', 'F32', 1024, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 8 x 1024', 'transpose', 'F32', 8, 1024, 64, 0, undefined],
	['profiled transpose 2048 x 8', 'transpose', 'F32', 2048, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 4096 x 8', 'transpose', 'F32', 4096, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 8 x 3584', 'transpose', 'F32', 8, 3584, 64, 0, undefined],
	['profiled transpose 8 x 2048', 'transpose', 'F32', 8, 2048, 64, 0, undefined],
	['profiled transpose 512 x 8', 'transpose', 'F32', 512, 8, 64, 0, 'skinnyTranspose'],
	['profiled transpose 16 x 8', 'transpose', 'F32', 16, 8, 64, 0, undefined],
	['multiply at the low bounds', 'multiply', 'F32', 1, 256, 4, 0, 'skinnyMultiply'],
	['multiply at the high bounds', 'multiply', 'F32', 16, 1024, 65_535, 0, 'skinnyMultiply'],
	['transpose at the low bounds', 'transpose', 'F32', 256, 1, 4, 0, 'skinnyTranspose'],
	['transpose at the high bounds', 'transpose', 'F32', 1024, 16, 65_535, 0, 'skinnyTranspose'],
	['multiply over Q8_0 weights', 'multiply', 'Q8_0', 8, 1024, 64, 0, undefined],
	['transpose over BF16 weights', 'transpose', 'BF16', 1024, 8, 64, 0, undefined],
	['multiply in a nonzero mode', 'multiply', 'F32', 8, 1024, 64, 1, undefined],
	['multiply under the count floor', 'multiply', 'F32', 8, 1024, 3, 0, undefined],
	['transpose under the count floor', 'transpose', 'F32', 1024, 8, 3, 0, undefined],
	['multiply past the count limit', 'multiply', 'F32', 8, 1024, 65_536, 0, undefined],
	['transpose past the count limit', 'transpose', 'F32', 1024, 8, 65_536, 0, undefined],
	['multiply past the rank', 'multiply', 'F32', 17, 1024, 64, 0, undefined],
	['transpose past the rank', 'transpose', 'F32', 1024, 17, 64, 0, undefined],
	['multiply with no rows', 'multiply', 'F32', 0, 1024, 64, 0, undefined],
	['transpose with no columns', 'transpose', 'F32', 1024, 0, 64, 0, undefined],
	['multiply under the span', 'multiply', 'F32', 8, 255, 64, 0, undefined],
	['transpose under the span', 'transpose', 'F32', 255, 8, 64, 0, undefined],
]

const SKINNY_CASES: ReadonlyArray<{
	readonly label: string
	readonly dispatch: PassDispatch
	readonly expected: SkinnyPass | undefined
}> = SKINNY_SHAPES.map(([label, program, format, rows, columns, count, mode, skinny]) => ({
	label,
	dispatch: {
		program,
		format,
		bindings: [TILE_STATE, TILE_WEIGHTS],
		groups: [1, 1, 1],
		parameters:
			program === 'multiply'
				? [0, 0, rows, columns, 0, 65_536, rows, count, mode]
				: [0, 0, rows, columns, 0, rows, 65_536, columns, count, 0],
	},
	expected: skinny === undefined ? undefined : { program: skinny, groups: [count, 1, 1] },
}))

describe('resolveSkinnyPass', () => {
	it('routes 3 of the 10 profiled multiply shapes and 6 of the 10 profiled transpose shapes', () => {
		const profiled = SKINNY_SHAPES.filter(([label]) => label.startsWith('profiled'))
		expect(profiled).toHaveLength(20)
		expect(profiled.filter((shape) => shape[7] === 'skinnyMultiply')).toHaveLength(3)
		expect(profiled.filter((shape) => shape[7] === 'skinnyTranspose')).toHaveLength(6)
	})

	it('pins the bound rows to PASS_GEMM_MIN, PASS_SKINNY_RANK, and PASS_SKINNY_SPAN', () => {
		expect([PASS_GEMM_MIN, PASS_SKINNY_RANK, PASS_SKINNY_SPAN]).toStrictEqual([4, 16, 256])
	})

	it.for(SKINNY_CASES)('resolves the $label outside strict mode', ({ dispatch, expected }) => {
		expect(resolveSkinnyPass(dispatch, SKINNY_LIMIT, false)).toStrictEqual(expected)
	})

	it.for(SKINNY_CASES)('keeps the $label on its own program in strict mode', ({ dispatch }) => {
		expect(resolveSkinnyPass(dispatch, SKINNY_LIMIT, true)).toBeUndefined()
	})

	it('keeps every other program on its own program', () => {
		const dispatch: PassDispatch = {
			program: 'add',
			bindings: [TILE_STATE],
			groups: [1, 1, 1],
			parameters: [0, 64, 64],
		}
		expect(resolveSkinnyPass(dispatch, SKINNY_LIMIT, false)).toBeUndefined()
	})
})

describe('buildPassValues', () => {
	it('drops the trailing slots word and keeps every struct field of copy, attend, convolve, and recur', () => {
		const copy = [10, 20, 30, 40, 50, 60]
		expect(PASS_SHAPES.copy.members).toHaveLength(6)
		expect(Object.values(buildPassValues(PASS_SHAPES.copy, [...copy, 1]))).toStrictEqual(copy)
		const attend = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
		expect(PASS_SHAPES.attend.members).toHaveLength(14)
		expect(Object.values(buildPassValues(PASS_SHAPES.attend, [...attend, 1, 1]))).toStrictEqual(
			attend,
		)
		const convolve = [11, 22, 33, 44, 55, 66, 77]
		expect(PASS_SHAPES.convolve.members).toHaveLength(7)
		expect(Object.values(buildPassValues(PASS_SHAPES.convolve, [...convolve, 1]))).toStrictEqual(
			convolve,
		)
		const recur = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]
		expect(PASS_SHAPES.recur.members).toHaveLength(11)
		expect(Object.values(buildPassValues(PASS_SHAPES.recur, [...recur, 1]))).toStrictEqual(recur)
	})
})

describe('buildRotatePass', () => {
	const state = { buffer: 0, offset: 0, size: 65_536 }
	const options = {
		base: 0,
		stride: 64,
		heads: 4,
		pitch: 16,
		pairs: 4,
		interleaved: false,
		past: 5,
		count: 2,
	}

	it('binds the table rows up to past plus count, or past plus one in the shift mode, without a limit', () => {
		expect(buildRotatePass(PASS_LIMITS, state, 512, options).bindings).toStrictEqual([
			state,
			{ buffer: 1, offset: 512, size: 224 },
		])
		expect(
			buildRotatePass(PASS_LIMITS, state, 512, {
				...options,
				mode: 'shift',
			}).bindings,
		).toStrictEqual([state, { buffer: 1, offset: 512, size: 192 }])
	})

	it('binds the whole table of limit rows for every past, count, and mode, keeping its table offset', () => {
		const passes = [
			buildRotatePass(PASS_LIMITS, state, 512, { ...options, limit: 16 }),
			buildRotatePass(PASS_LIMITS, state, 512, {
				...options,
				past: 0,
				count: 9,
				limit: 16,
			}),
			buildRotatePass(PASS_LIMITS, state, 512, {
				...options,
				mode: 'shift',
				limit: 16,
			}),
		]
		expect(passes.map((pass) => pass.bindings[1])).toStrictEqual([
			{ buffer: 1, offset: 512, size: 512 },
			{ buffer: 1, offset: 512, size: 512 },
			{ buffer: 1, offset: 512, size: 512 },
		])
		expect(passes.map((pass) => pass.parameters[8])).toStrictEqual([0, 0, 0])
	})

	it('falls back to the rows it reads when the whole table passes the binding limit', () => {
		const pass = buildRotatePass({ ...PASS_LIMITS, binding: 256 }, state, 512, {
			...options,
			limit: 16,
		})
		expect(pass.bindings[1]).toStrictEqual({
			buffer: 1,
			offset: 512,
			size: 224,
		})
	})

	it('keeps the rows it reads for a table outside the weights buffer', () => {
		const pass = buildRotatePass(PASS_LIMITS, state, 0, {
			...options,
			buffer: 3,
			limit: 16,
		})
		expect(pass.bindings[1]).toStrictEqual({
			buffer: 3,
			offset: 0,
			size: 224,
		})
	})
})

describe('buildExpertPass', () => {
	const state = { buffer: 0, offset: 0, size: 65_536 }
	const options = {
		columns: 32,
		count: 6,
		routes: 40,
		source: { offset: 100, stride: 32, spread: 2 },
		destination: { offset: 400, stride: 16 },
		accumulate: true,
	}

	it('binds the whole F32 stack once and writes its uniform members in order', () => {
		const stack = {
			offset: 4400,
			format: 'F32' as const,
			rows: 16,
			experts: 4,
			stride: 2048,
		}
		const pass = buildExpertPass(PASS_LIMITS, state, stack, {
			...options,
			transpose: false,
		})
		expect(pass.program).toBe('expert')
		expect(pass.format).toBe('F32')
		expect(pass.bindings).toStrictEqual([state, { buffer: 1, offset: 4352, size: 8240 }])
		expect(pass.parameters).toStrictEqual([
			48, 0, 2048, 0, 4, 16, 32, 40, 100, 32, 2, 400, 16, 6, 1, 0,
		])
		expect(pass.groups).toStrictEqual([12, 1, 1])
	})

	it('binds a Q8_0 stack twice, its scales after each expert codes at the expert stride', () => {
		const stack = {
			offset: 0,
			format: 'Q8_0' as const,
			rows: 16,
			experts: 2,
			stride: 544,
		}
		const pass = buildExpertPass(PASS_LIMITS, state, stack, {
			...options,
			transpose: false,
			buffer: 3,
		})
		expect(pass.bindings).toStrictEqual([
			state,
			{ buffer: 3, offset: 0, size: 1088 },
			{ buffer: 3, offset: 0, size: 1088 },
		])
		expect(pass.parameters.slice(0, 4)).toStrictEqual([0, 16 * 32, 544, 544])
	})

	it('dispatches an invocation an element of the transpose and selects its gradient entry', () => {
		const stack = {
			offset: 0,
			format: 'F32' as const,
			rows: 16,
			experts: 4,
			stride: 2048,
		}
		const pass = buildExpertPass(PASS_LIMITS, state, stack, {
			...options,
			transpose: true,
		})
		expect(pass.parameters[15]).toBe(1)
		expect(pass.groups).toStrictEqual([3, 1, 1])
	})

	it('refuses a stack past the binding limit with DEVICE', () => {
		const stack = {
			offset: 0,
			format: 'F32' as const,
			rows: 16,
			experts: 4,
			stride: 2048,
		}
		expect(() =>
			buildExpertPass({ ...PASS_LIMITS, binding: 4096 }, state, stack, {
				...options,
				transpose: false,
			}),
		).toThrow(expect.objectContaining({ code: 'DEVICE' }))
	})
})

describe('buildRoutePasses', () => {
	const state = { buffer: 0, offset: 0, size: 4096 }
	const options = {
		logits: { offset: 8, stride: 4 },
		routes: 64,
		weights: 128,
		count: 130,
		experts: 4,
		active: 2,
		fault: 256,
		mask: 257,
	}

	it('runs main a token an invocation and tally in one workgroup, with no lists by default', () => {
		const [main, tally] = buildRoutePasses(PASS_LIMITS, state, options)
		expect(main?.parameters).toStrictEqual([8, 4, 64, 128, 130, 4, 2, 256, 257, 0, 0, 0, 0])
		expect(main?.groups).toStrictEqual([3, 1, 1])
		expect(tally?.parameters).toStrictEqual([8, 4, 64, 128, 130, 4, 2, 256, 257, 0, 0, 0, 1])
		expect(tally?.groups).toStrictEqual([1, 1, 1])
	})

	it('writes the prefix counts and item lists where lists are given', () => {
		const [, tally] = buildRoutePasses(PASS_LIMITS, state, {
			...options,
			lists: { counts: 512, items: 600 },
		})
		expect(tally?.parameters.slice(9)).toStrictEqual([512, 600, 1, 1])
	})
})

describe('buildResidualPasses', () => {
	const state = { buffer: 0, offset: 0, size: 4096 }

	it('emits the add pass alone at a scale of 1', () => {
		const passes = buildResidualPasses(PASS_LIMITS, state, 1, {
			base: 0,
			source: 64,
			count: 2,
			width: 32,
		})
		expect(passes.map((pass) => pass.program)).toStrictEqual(['add'])
		expect(passes[0]?.parameters).toStrictEqual([0, 64, 64])
	})

	it('scales the branch rows in place before the add at another scale', () => {
		const passes = buildResidualPasses(PASS_LIMITS, state, 0.22, {
			base: 0,
			source: 64,
			count: 2,
			width: 32,
		})
		expect(passes.map((pass) => pass.program)).toStrictEqual(['factor', 'add'])
		expect(passes[0]?.parameters).toStrictEqual([64, 32, 64, 32, 2, 32, readFloatBits(0.22)])
	})
})

describe('buildMixturePass', () => {
	it('writes the output rows, weights, active count, destination, and accumulate flag in order', () => {
		const pass = buildMixturePass(
			PASS_LIMITS,
			{ buffer: 0, offset: 0, size: 4096 },
			{
				output: { offset: 100, stride: 32 },
				weights: 50,
				active: 2,
				destination: { offset: 300, stride: 32 },
				count: 3,
				width: 32,
				accumulate: true,
			},
		)
		expect(pass.parameters).toStrictEqual([100, 32, 50, 2, 300, 32, 3, 32, 1])
		expect(pass.groups).toStrictEqual([2, 1, 1])
	})
})

describe('buildFactorPass', () => {
	it('writes the rows, the count, the width, and the scale bits', () => {
		const pass = buildFactorPass(
			PASS_LIMITS,
			{ buffer: 0, offset: 0, size: 4096 },
			{
				source: { offset: 10, stride: 8 },
				destination: { offset: 20, stride: 4 },
				count: 3,
				width: 4,
				scale: 1 / 6,
			},
		)
		expect(pass.parameters).toStrictEqual([10, 8, 20, 4, 3, 4, readFloatBits(1 / 6)])
	})
})

describe('buildAttendPass', () => {
	const options = {
		query: { offset: 0, stride: 32, pitch: 8 },
		keys: 100,
		values: 200,
		span: 16,
		destination: { offset: 300, stride: 32 },
		past: 0,
		count: 1,
		heads: 4,
		ratio: 2,
		width: 8,
	}

	it('scales the scores by 1 / sqrt(width) by default and by an explicit scale otherwise', () => {
		const state = { buffer: 0, offset: 0, size: 4096 }
		expect(buildAttendPass(PASS_LIMITS, state, options).parameters[13]).toBe(
			readFloatBits(1 / Math.sqrt(8)),
		)
		expect(buildAttendPass(PASS_LIMITS, state, { ...options, scale: 0.0625 }).parameters[13]).toBe(
			readFloatBits(0.0625),
		)
	})

	it('emits 3-binding slots passes for table + format + variant and refuses mismatched bindings with ARGUMENT', () => {
		const state = { buffer: 0, offset: 0, size: 4096 }
		const cache = { buffer: 1, offset: 0, size: 8192 }
		const table = { buffer: 2, offset: 0, size: 256 }
		const f16Fast = buildAttendPass(PASS_LIMITS, state, {
			...options,
			cache,
			table,
			format: 'F16',
			variant: 'fast',
		})
		expect(f16Fast.bindings).toStrictEqual([state, cache, table])
		expect(f16Fast.groups).toStrictEqual([2, 1, 1])
		expect(resolvePassProgram(f16Fast)).toStrictEqual({
			program: 'attend',
			entry: 'slotsF16Fast',
		})

		const q8Decode = buildAttendPass(PASS_LIMITS, state, {
			...options,
			cache,
			table,
			format: 'Q8_0',
			variant: 'decode',
		})
		expect(q8Decode.bindings).toStrictEqual([state, cache, table])
		expect(q8Decode.groups).toStrictEqual([4, 1, 1])
		expect(resolvePassProgram(q8Decode)).toStrictEqual({
			program: 'attend',
			entry: 'slotsQ8_0Decode',
		})

		const copyQ8 = buildCopyPass(PASS_LIMITS, state, {
			source: { offset: 0, stride: 64 },
			destination: { offset: 0, stride: 17 },
			count: 2,
			width: 64,
			cache,
			table,
			format: 'Q8_0',
		})
		expect(copyQ8.bindings).toStrictEqual([state, cache, table])
		expect(resolvePassProgram(copyQ8)).toStrictEqual({
			program: 'copy',
			entry: 'slotsQ8_0',
		})

		const copyFaults = [
			captureError(() =>
				buildCopyPass(PASS_LIMITS, state, {
					source: { offset: 0, stride: 64 },
					destination: { offset: 0, stride: 64 },
					count: 1,
					width: 64,
					table,
				}),
			),
			captureError(() =>
				buildCopyPass(PASS_LIMITS, state, {
					source: { offset: 0, stride: 64 },
					destination: { offset: 0, stride: 32 },
					count: 1,
					width: 64,
					cache,
					format: 'F16',
				}),
			),
			captureError(() => buildAttendPass(PASS_LIMITS, state, { ...options, table })),
			captureError(() =>
				buildAttendPass(PASS_LIMITS, state, {
					...options,
					cache,
					format: 'Q8_0',
				}),
			),
		]
		expect(copyFaults.map((e) => (isInferError(e) ? e.code : e))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})
})

describe('buildExpertLoraPasses', () => {
	const state = { buffer: 0, offset: 0, size: 65_536 }
	const lora = {
		rank: 2,
		factor: 3,
		down: {
			offset: 256,
			format: 'F32' as const,
			rows: 2,
			experts: 4,
			stride: 256,
		},
		up: {
			offset: 1280,
			format: 'F32' as const,
			rows: 16,
			experts: 4,
			stride: 128,
		},
	}
	const options = {
		columns: 32,
		active: 2,
		routes: 40,
		source: { offset: 100, stride: 32, spread: 2 },
		hidden: 900,
		destination: { offset: 400, stride: 32 },
	}

	it('projects, scales, and adds each token run from its own items', () => {
		const passes = buildExpertLoraPasses(
			PASS_LIMITS,
			state,
			lora,
			[
				[0, 1],
				[1, 3],
			],
			options,
		)
		expect(passes.map((pass) => pass.program)).toStrictEqual([
			'expert',
			'factor',
			'expert',
			'expert',
			'factor',
			'expert',
		])
		const [, scale, add, project] = passes
		expect(scale?.parameters).toStrictEqual([900, 2, 900, 2, 2, 2, readFloatBits(3)])
		expect(add?.parameters.slice(7, 15)).toStrictEqual([40, 900, 2, 1, 400, 32, 2, 1])
		expect(project?.parameters.slice(7, 15)).toStrictEqual([42, 132, 32, 2, 900, 2, 4, 0])
		expect(passes[5]?.parameters.slice(11, 14)).toStrictEqual([464, 32, 4])
		expect(
			passes.every((pass) => pass.program !== 'expert' || pass.bindings[1]?.buffer === 2),
		).toBe(true)
	})

	it('emits no pass for a factor of 0', () => {
		expect(
			buildExpertLoraPasses(PASS_LIMITS, state, { ...lora, factor: 0 }, [[0, 1]], options),
		).toStrictEqual([])
	})
})

describe('buildRouterPasses', () => {
	it('multiplies the router into the scores and routes them into the given mask', async () => {
		const options = await createBackboneOptions(buildMoEBase(), 8)
		await options.executor.destroy()
		const { architecture } = options.context
		const layout = computePassStateLayout(architecture, 8)
		const scratch = requireValue(layout.experts)
		const passes = buildRouterPasses(
			{
				architecture,
				weights: options.weights,
				limit: 8,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: 2,
			},
			1,
			777,
		)
		expect(passes.map((pass) => pass.program)).toStrictEqual(['multiply', 'route', 'route'])
		expect(passes[0]?.parameters.slice(5, 8)).toStrictEqual([scratch.scores, 4, 3])
		expect(passes[2]?.parameters.slice(7, 9)).toStrictEqual([scratch.ledger, 777])
	})

	it('refuses a block that holds no experts with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		expect(() =>
			buildRouterPasses(
				{
					architecture: options.context.architecture,
					weights: options.weights,
					limit: 12,
					limits: PASS_LIMITS,
					count: 1,
					past: 0,
					depth: 1,
				},
				0,
				0,
			),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('buildExpertFeedPasses', () => {
	it('normalizes, routes into the routed mask, multiplies, gates, mixes, and adds the scaled branch', async () => {
		const options = await createBackboneOptions(buildMoEBase(), 8)
		await options.executor.destroy()
		const { architecture } = options.context
		const layout = computePassStateLayout(architecture, 8)
		const scratch = requireValue(layout.experts)
		const passes = buildExpertFeedPasses(
			{
				architecture,
				weights: options.weights,
				limit: 8,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: 2,
			},
			1,
		)
		expect(passes.map((pass) => pass.program)).toStrictEqual([
			'normalize',
			'multiply',
			'route',
			'route',
			'expert',
			'expert',
			'gate',
			'expert',
			'mixture',
			'factor',
			'add',
		])
		expect(passes[3]?.parameters[8]).toBe(scratch.ledger + 1 + 3)
		expect(passes[4]?.parameters.slice(7, 14)).toStrictEqual([
			scratch.routes,
			layout.normed,
			32,
			2,
			scratch.scratch,
			32,
			6,
		])
		expect(passes[9]?.parameters[6]).toBe(readFloatBits(Math.fround(0.22)))
	})

	it('runs the gate and down multiplies over runs of items that fit three rows of the limit', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({
				architecture: {
					...TINY_MOE_ARCHITECTURE,
					moe: { experts: 4, active: 4 },
				},
			}),
			2,
		)
		await options.executor.destroy()
		const { architecture } = options.context
		const layout = computePassStateLayout(architecture, 2)
		const routes = requireValue(layout.experts).routes
		const passes = buildExpertFeedPasses(
			{
				architecture,
				weights: options.weights,
				limit: 2,
				limits: PASS_LIMITS,
				count: 2,
				past: 0,
				depth: 2,
			},
			0,
		)
		expect(
			passes.filter((pass) => pass.program === 'gate').map((pass) => pass.parameters[3]),
		).toStrictEqual([6, 2])
		expect(
			passes
				.filter((pass) => pass.program === 'expert')
				.slice(2)
				.map((pass) => pass.parameters[7]),
		).toStrictEqual([routes, routes + 6])
	})

	it('caps gate and down item runs at 3 * FORWARD_CHUNK when limit exceeds FORWARD_CHUNK', async () => {
		const overLimit = FORWARD_CHUNK + 128
		const options = await createBackboneOptions(
			buildMoEBase({
				architecture: {
					...TINY_MOE_ARCHITECTURE,
					moe: { experts: 4, active: 4 },
				},
			}),
			overLimit,
		)
		await options.executor.destroy()
		const { architecture } = options.context
		const passes = buildExpertFeedPasses(
			{
				architecture,
				weights: options.weights,
				limit: overLimit,
				limits: PASS_LIMITS,
				count: FORWARD_CHUNK,
				past: 0,
				depth: 2,
			},
			0,
		)
		expect(
			passes.filter((pass) => pass.program === 'gate').map((pass) => pass.parameters[3]),
		).toStrictEqual([3 * FORWARD_CHUNK, FORWARD_CHUNK])
	})

	it('refuses a dense block with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		expect(() =>
			buildExpertFeedPasses(
				{
					architecture: options.context.architecture,
					weights: options.weights,
					limit: 12,
					limits: PASS_LIMITS,
					count: 1,
					past: 0,
					depth: 1,
				},
				0,
			),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('buildFeedPasses', () => {
	it('opens with the next expert block lookahead into its predicted mask inside the depth alone', async () => {
		const options = await createBackboneOptions(buildMoEBase(), 8)
		await options.executor.destroy()
		const { architecture } = options.context
		const layout = computePassStateLayout(architecture, 8)
		const ledger = requireValue(layout.experts).ledger
		const input = {
			architecture,
			weights: options.weights,
			limit: 8,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: 2,
		}
		const first = buildFeedPasses(input, 0)
		expect(first.slice(0, 4).map((pass) => pass.program)).toStrictEqual([
			'normalize',
			'multiply',
			'route',
			'route',
		])
		expect(first[3]?.parameters[8]).toBe(ledger + 1 + 2)
		expect(first[7]?.parameters[8]).toBe(ledger + 1 + 1)
		const last = buildFeedPasses(input, 1)
		expect(
			last.filter((pass) => pass.program === 'route').map((pass) => pass.parameters[8]),
		).toStrictEqual([ledger + 1 + 3, ledger + 1 + 3])
		const shallow = buildFeedPasses({ ...input, depth: 1 }, 0)
		expect(shallow.filter((pass) => pass.program === 'route')).toHaveLength(2)
		const noLookahead = buildFeedPasses({ ...input, lookahead: false }, 0)
		expect(noLookahead.slice(0, 4).map((pass) => pass.program)).toStrictEqual([
			'normalize',
			'multiply',
			'route',
			'route',
		])
		expect(noLookahead[3]?.parameters[8]).toBe(ledger + 1 + 1)
		expect(noLookahead.filter((pass) => pass.program === 'route')).toHaveLength(2)
	})

	it('plans a dense block with no route and ends it with the add', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const passes = buildFeedPasses(
			{
				architecture: options.context.architecture,
				weights: options.weights,
				limit: 12,
				limits: PASS_LIMITS,
				count: 2,
				past: 0,
				depth: options.context.architecture.layers,
			},
			0,
		)
		expect(passes.some((pass) => pass.program === 'route')).toBe(false)
		expect(passes.at(-1)?.program).toBe('add')
	})
})

describe('buildPassWeights', () => {
	it('repacks each Q8_0 expert slice of a stacked tensor on its own', () => {
		const architecture = { ...TINY_MOE_ARCHITECTURE, layers: 1 }
		const limit = 4
		const base = computeMemoryLayout(architecture, limit).weights
		const stride = (16 * 32 * 34) / 32
		const stack = { format: 'Q8_0' as const, rows: 16, experts: 4, stride }
		const gate = { ...stack, offset: base }
		const up = { ...stack, offset: base + 4 * stride }
		const down = {
			...stack,
			rows: 32,
			offset: base + 8 * stride,
			stride: (32 * 16 * 34) / 32,
		}
		const length = down.offset + 4 * down.stride
		const memory = new Uint8Array(length)
		writeMoEFormatSlice(memory, gate.offset, 'Q8_0', 4 * 16 * 32, 3)
		writeMoEFormatSlice(memory, up.offset, 'Q8_0', 4 * 16 * 32, 5)
		writeMoEFormatSlice(memory, down.offset, 'Q8_0', 4 * 32 * 16, 7)
		const empty = { offset: base, format: 'F32' as const, rows: 0 }
		const bytes = buildPassWeights(memory, {
			architecture,
			weights: {
				embedding: empty,
				blocks: [
					{
						mixer: 'attention',
						attention: base,
						projection: [],
						output: empty,
						feedforward: base,
						gate: [],
						down: empty,
						experts: { router: empty, gate, up, down },
					},
				],
				norm: base,
				length,
			},
			limit,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: 1,
		})
		for (const matrix of [gate, up, down]) {
			for (let expert = 0; expert < 4; expert += 1) {
				const start = matrix.offset + expert * matrix.stride
				expect(
					Array.from(bytes.subarray(start - base, start - base + matrix.stride)),
				).toStrictEqual(Array.from(repackQ8_0Run(memory.subarray(start, start + matrix.stride))))
			}
		}
		expect(
			Array.from(bytes.subarray(gate.offset - base, gate.offset - base + 4 * stride)),
		).not.toStrictEqual(
			Array.from(repackQ8_0Run(memory.subarray(gate.offset, gate.offset + 4 * stride))),
		)
		expect(STACKED_TARGETS.every((target) => isStackedTarget(target))).toBe(true)
	})
})

describe('computeRowPasses', () => {
	it('splits rows into passes of chunk rows, the last one holding the rest', () => {
		expect(computeRowPasses(5, 17, 5)).toStrictEqual([
			[5, 10],
			[10, 15],
			[15, 17],
		])
		expect(computeRowPasses(0, 12, 4)).toStrictEqual([
			[0, 4],
			[4, 8],
			[8, 12],
		])
		expect(computeRowPasses(0, 1713, 128)).toHaveLength(14)
		expect(computeRowPasses(0, 1713, 128).at(-1)).toStrictEqual([1664, 1713])
	})

	it('runs the rows in one pass with no chunk or a chunk that holds them', () => {
		expect(computeRowPasses(3, 303)).toStrictEqual([[3, 303]])
		expect(computeRowPasses(0, 7, 7)).toStrictEqual([[0, 7]])
		expect(computeRowPasses(0, 7, 128)).toStrictEqual([[0, 7]])
	})

	it('runs no pass when the rows end where they start, with or without a chunk', () => {
		expect(computeRowPasses(4, 4)).toStrictEqual([])
		expect(computeRowPasses(4, 4, 2)).toStrictEqual([])
		expect(computeRowPasses(0, 0)).toStrictEqual([])
	})

	it('covers every row once, in order, for every chunk', () => {
		for (const chunk of [1, 2, 3, 5, 8, 128, 1000]) {
			const passes = computeRowPasses(11, 314, chunk)
			expect(
				passes.flatMap(([start, end]) =>
					Array.from({ length: end - start }, (_, row) => start + row),
				),
			).toStrictEqual(Array.from({ length: 303 }, (_, row) => 11 + row))
			expect(passes.every(([start, end]) => end - start <= chunk && end > start)).toBe(true)
		}
	})

	it('returns a frozen list of frozen pairs', () => {
		const passes = computeRowPasses(0, 9, 4)
		expect(Object.isFrozen(passes)).toBe(true)
		expect(passes.every((pass) => Object.isFrozen(pass))).toBe(true)
	})

	it('refuses rows that end before they start or are no non-negative integers with ARGUMENT', () => {
		for (const [from, to] of [
			[5, 4],
			[-1, 3],
			[0, 2.5],
			[Number.NaN, 3],
			[0, Number.POSITIVE_INFINITY],
		] as const) {
			expect(() => computeRowPasses(from, to, 4)).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { from, to },
				}),
			)
		}
	})

	it.each([0, -1, 1.5, Number.NaN])('refuses a chunk of %s with ARGUMENT', (chunk) => {
		expect(() => computeRowPasses(0, 12, chunk)).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { chunk },
			}),
		)
	})

	it('shortens each pass with a taper as the rows before it grow, the last one holding the rest', () => {
		expect(computeRowPasses(0, 1713, 320, 1280).map(([start, end]) => end - start)).toStrictEqual([
			320, 256, 221, 197, 180, 167, 156, 147, 69,
		])
		expect(computeRowPasses(0, 12, 6, 6)).toStrictEqual([
			[0, 6],
			[6, 9],
			[9, 11],
			[11, 12],
		])
		expect(computeRowPasses(5, 12, 6, 6)).toStrictEqual([
			[5, 8],
			[8, 11],
			[11, 12],
		])
	})

	it('returns every one-row pass of a long prompt at chunk 1 and taper 1, past any call depth', () => {
		const passes = computeRowPasses(0, 200_000, 1, 1)
		expect(passes).toHaveLength(200_000)
		expect(passes[0]).toStrictEqual([0, 1])
		expect(passes.at(-1)).toStrictEqual([199_999, 200_000])
		expect(passes.every(([start, end], index) => start === index && end === index + 1)).toBe(true)
	})

	it('runs one pass with a taper when chunk rows from row 0 hold every row', () => {
		expect(computeRowPasses(0, 303, 320, 1280)).toStrictEqual([[0, 303]])
	})

	it('keeps the passes of chunk 4 and 5 over 12 rows at a taper of 1280', () => {
		expect(computeRowPasses(0, 12, 4, 1280)).toStrictEqual([
			[0, 4],
			[4, 8],
			[8, 12],
		])
		expect(computeRowPasses(0, 12, 5, 1280)).toStrictEqual([
			[0, 5],
			[5, 10],
			[10, 12],
		])
		expect(computeRowPasses(5, 12, 4, 1280)).toStrictEqual([
			[5, 9],
			[9, 12],
		])
	})

	it('runs every row in one pass with a taper and no chunk, and no pass for no rows', () => {
		expect(computeRowPasses(3, 303, undefined, 6)).toStrictEqual([[3, 303]])
		expect(computeRowPasses(7, 7, 6, 6)).toStrictEqual([])
	})

	it('covers every row once, in order, with a taper, each pass at most chunk rows', () => {
		for (const [chunk, taper] of [
			[1, 1],
			[6, 6],
			[320, 1280],
			[8, 1280],
		] as const) {
			const passes = computeRowPasses(11, 314, chunk, taper)
			expect(
				passes.flatMap(([start, end]) =>
					Array.from({ length: end - start }, (_, row) => start + row),
				),
			).toStrictEqual(Array.from({ length: 303 }, (_, row) => 11 + row))
			expect(passes.every(([start, end]) => end - start <= chunk && end > start)).toBe(true)
			expect(Object.isFrozen(passes)).toBe(true)
		}
	})

	it.each([0, -1, 1.5, Number.NaN])('refuses a taper of %s with ARGUMENT', (taper) => {
		expect(() => computeRowPasses(0, 12, 6, taper)).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { taper },
			}),
		)
	})
})

describe('computePassSubmissions', () => {
	it('keeps every block of a one-row step in one submission at a chunk that holds them', () => {
		expect(computePassSubmissions([1, 20, 20, 20], 1, 128)).toStrictEqual([61])
		expect(computePassSubmissions([2, 13, 21, 13, 21], 1, 4)).toStrictEqual([70])
	})

	it('submits one block at a time when the pass holds chunk rows or more', () => {
		expect(computePassSubmissions([1, 20, 20, 20], 128, 128)).toStrictEqual([21, 20, 20])
		expect(computePassSubmissions([1, 20, 20, 20], 2048, 128)).toStrictEqual([21, 20, 20])
		expect(computePassSubmissions([2, 13, 21, 13, 21], 4, 4)).toStrictEqual([15, 21, 13, 21])
	})

	it('submits floor(chunk / count) blocks at a time, the last group short, the embedding in the first', () => {
		expect(computePassSubmissions([1, 20, 20, 20], 47, 128)).toStrictEqual([41, 20])
		expect(computePassSubmissions([2, 13, 21, 13, 21], 5, 12)).toStrictEqual([36, 34])
		expect(computePassSubmissions([1, 20, 20, 20, 20, 20], 2, 5)).toStrictEqual([41, 40, 20])
	})

	it('takes one submission of the embedding rows alone when the spans hold no block', () => {
		expect(computePassSubmissions([3], 12, 128)).toStrictEqual([3])
	})

	it('sums every grouping to the passes its spans count', () => {
		const spans = [1, 20, 21, 22, 23, 24, 25, 26]
		const total = 162
		for (const count of [1, 2, 3, 7, 47, 64, 127, 128, 129, 2048]) {
			for (const chunk of [1, 4, 5, 32, 128, 4096]) {
				expect(
					computePassSubmissions(spans, count, chunk).reduce((sum, size) => sum + size, 0),
				).toBe(total)
			}
		}
	})

	it('returns a frozen list', () => {
		expect(Object.isFrozen(computePassSubmissions([1, 20], 1, 128))).toBe(true)
	})

	it.each([0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY])(
		'refuses a count or a chunk of %s with ARGUMENT',
		(value) => {
			expect(() => computePassSubmissions([1, 20], value, 128)).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { count: value },
				}),
			)
			expect(() => computePassSubmissions([1, 20], 1, value)).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { chunk: value },
				}),
			)
		},
	)

	it('refuses empty spans and a span that is no non-negative integer with ARGUMENT', () => {
		for (const spans of [[], [1, -1], [1, 2.5], [Number.NaN]]) {
			expect(() => computePassSubmissions(spans, 1, 128)).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { spans },
				}),
			)
		}
	})
})

describe('checkAdapterOptions', () => {
	it('admits valid adapter options and refuses malformed options with ARGUMENT', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const digest = 'a'.repeat(64)
		expect(() =>
			checkAdapterOptions({
				digest,
				family: 'llama',
				alpha: 4,
				base: 'b'.repeat(64),
				scale: 1,
				pairs: [pair],
			}),
		).not.toThrow()
		for (const bad of [
			{
				digest: 'bad',
				family: 'llama' as const,
				alpha: 4,
				pairs: [pair],
			},
			{ digest, family: 'llama' as const, alpha: 0, pairs: [pair] },
			{
				digest,
				family: 'llama' as const,
				alpha: 4,
				base: 'bad',
				pairs: [pair],
			},
			{
				digest,
				family: 'llama' as const,
				alpha: 4,
				scale: Number.NaN,
				pairs: [pair],
			},
			{ digest, family: 'llama' as const, alpha: 4, pairs: [] },
			{ digest, family: 'llama' as const, alpha: 4, pairs: [pair, pair] },
		]) {
			expect(() => checkAdapterOptions(bad)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}
	})
})

describe('checkAdapterBinding', () => {
	it('admits matching Llama and hybrid Qwen3.5 adapters and refuses family, base, layer, mixer, and shape mismatches with BINDING', () => {
		const digest = 'a'.repeat(64)
		const base = 'b'.repeat(64)
		const llamaPair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const llamaAdapter = new Adapter({
			digest,
			family: 'llama',
			alpha: 4,
			base,
			pairs: [llamaPair],
		})
		expect(() => checkAdapterBinding(llamaAdapter, TINY_ARCHITECTURE, base)).not.toThrow()
		const hybridDelta = buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_qkv')
		const hybridAttn = buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 3, 'attn_q')
		const hybridAdapter = new Adapter({
			digest,
			family: 'qwen35',
			alpha: 4,
			pairs: [hybridDelta, hybridAttn],
		})
		expect(() => checkAdapterBinding(hybridAdapter, TINY_HYBRID_ARCHITECTURE)).not.toThrow()
		const wrongFamily = new Adapter({
			digest,
			family: 'qwen35',
			alpha: 4,
			pairs: [llamaPair],
		})
		expect(() => checkAdapterBinding(wrongFamily, TINY_ARCHITECTURE, base)).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
		expect(() => checkAdapterBinding(llamaAdapter, TINY_ARCHITECTURE, 'c'.repeat(64))).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
		const outOfRange = new Adapter({
			digest,
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, TINY_ARCHITECTURE.layers, 'attn_q')],
		})
		expect(() => checkAdapterBinding(outOfRange, TINY_ARCHITECTURE)).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
		const wrongMixer = new Adapter({
			digest,
			family: 'qwen35',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_HYBRID_ARCHITECTURE, 0, 'attn_q')],
		})
		expect(() => checkAdapterBinding(wrongMixer, TINY_HYBRID_ARCHITECTURE)).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
		const wrongShape = new Adapter({
			digest,
			family: 'llama',
			alpha: 4,
			pairs: [
				{
					...llamaPair,
					columns: llamaPair.columns + 2,
					down: new Float32Array(llamaPair.rank * (llamaPair.columns + 2)),
				},
			],
		})
		expect(() => checkAdapterBinding(wrongShape, TINY_ARCHITECTURE)).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
		const wrongRows = new Adapter({
			digest,
			family: 'llama',
			alpha: 4,
			pairs: [
				{
					...llamaPair,
					rows: llamaPair.rows + 2,
					up: new Float32Array((llamaPair.rows + 2) * llamaPair.rank),
				},
			],
		})
		expect(() => checkAdapterBinding(wrongRows, TINY_ARCHITECTURE)).toThrow(
			expect.objectContaining({ code: 'BINDING' }),
		)
	})
})

describe('readAdapter', () => {
	it.for(['F32', 'F16', 'BF16'] as const)(
		'reads a valid %s GGUF LoRA file and widens weights to single precision',
		async (format) => {
			const base = 'c'.repeat(64)
			const bytes = buildTinyAdapterGGUF(
				TINY_ARCHITECTURE,
				[
					[0, 'attn_q'],
					[1, 'ffn_down'],
				],
				{ rank: 2, alpha: 4, base, format, seed: 23 },
			)
			const parsed = await readAdapter(new MemorySource(bytes))
			expect(parsed.family).toBe('llama')
			expect(parsed.alpha).toBe(4)
			expect(parsed.base).toBe(base)
			expect(parsed.pairs).toHaveLength(2)
			expect(parsed.pairs[0]?.target).toBe('attn_q')
			expect(parsed.pairs[1]?.target).toBe('ffn_down')
			expect(parsed.pairs[0]?.down).toBeInstanceOf(Float32Array)
			expect(parsed.pairs[0]?.down.buffer).toBe(parsed.pairs[0]?.up.buffer)
			expect(parsed.pairs[0]?.down.buffer).toBe(parsed.pairs[1]?.down.buffer)
			expect(parsed.pairs[1]?.down.buffer).toBe(parsed.pairs[1]?.up.buffer)
		},
	)

	it('refuses invalid metadata, empty or unpaired tensors, rank mismatch, non-2D tensors, unsupported dtype, and non-finite weights with FORMAT', async () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')
		const validA = {
			name: `${pair.name}.lora_a`,
			dimensions: [pair.columns, pair.rank],
			values: Array.from(pair.down),
		}
		const validB = {
			name: `${pair.name}.lora_b`,
			dimensions: [pair.rank, pair.rows],
			values: Array.from(pair.up),
		}
		const nanDown = Array.from(pair.down)
		nanDown[0] = Number.NaN
		const badFiles = [
			buildFixtureAdapterGGUF({
				role: 'model',
				tensors: [validA, validB],
			}),
			buildFixtureAdapterGGUF({ role: null, tensors: [validA, validB] }),
			buildFixtureAdapterGGUF({
				format: 'ia3',
				tensors: [validA, validB],
			}),
			buildFixtureAdapterGGUF({
				family: 'gemma',
				tensors: [validA, validB],
			}),
			buildFixtureAdapterGGUF({ alpha: 0, tensors: [validA, validB] }),
			buildFixtureAdapterGGUF({
				alpha: Number.NaN,
				tensors: [validA, validB],
			}),
			buildFixtureAdapterGGUF({
				base: 'not-a-digest',
				tensors: [validA, validB],
			}),
			buildFixtureAdapterGGUF({ tensors: [] }),
			buildFixtureAdapterGGUF({ tensors: [validA] }),
			buildFixtureAdapterGGUF({
				tensors: [
					validA,
					{
						name: validB.name,
						dimensions: [pair.rank + 1, pair.rows],
						values: Array.from({ length: (pair.rank + 1) * pair.rows }, () => 0.25),
					},
				],
			}),
			buildFixtureAdapterGGUF({
				tensors: [
					{
						name: validA.name,
						dimensions: [pair.columns],
						values: Array.from({ length: pair.columns }, () => 0.25),
					},
					validB,
				],
			}),
			buildFixtureAdapterGGUF({
				tensors: [{ ...validA, name: 'blk.0.token_embd.weight.lora_a' }, validB],
			}),
			buildFixtureAdapterGGUF({
				tensors: [
					{
						name: validA.name,
						dimensions: [32, pair.rank],
						format: 'Q8_0',
						bytes: new Uint8Array(pair.rank * 34),
					},
					validB,
				],
			}),
			buildFixtureAdapterGGUF({
				tensors: [{ ...validA, values: nanDown }, validB],
			}),
		]
		await Promise.all(
			badFiles.map((file) =>
				expect(readAdapter(new MemorySource(file))).rejects.toMatchObject({ code: 'FORMAT' }),
			),
		)
	})
})

describe('applyAdapterPair', () => {
	it('matches an independent Float64 reference bit-for-bit in strict mode, runs Float32 in fast mode, and is a no-op at scale 0', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_k', 2, 4, 31)
		const stride = pair.rows + 4
		const count = 2
		const initial = new Float32Array(count * pair.columns + count * stride)
		for (let index = 0; index < initial.length; index += 1) {
			initial[index] = Math.fround(((index % 11) - 5) / 7)
		}
		const strictView = new Float32Array(initial)
		const fastView = new Float32Array(initial)
		const zeroView = new Float32Array(initial)
		const outputOffset = count * pair.columns
		const reference = computeAdapterReference(initial, pair, 0, outputOffset, stride, count, 0.75)
		applyAdapterPair(strictView, pair, 0, outputOffset, stride, count, 0.75, true)
		applyAdapterPair(fastView, pair, 0, outputOffset, stride, count, 0.75, false)
		applyAdapterPair(zeroView, pair, 0, outputOffset, stride, count, 0, true)
		expect(Array.from(new Uint32Array(strictView.buffer))).toStrictEqual(
			Array.from(new Uint32Array(reference.buffer)),
		)
		expect(Array.from(new Uint32Array(zeroView.buffer))).toStrictEqual(
			Array.from(new Uint32Array(initial.buffer)),
		)
		for (let index = 0; index < fastView.length; index += 1) {
			expect(Math.abs((fastView[index] ?? 0) - (reference[index] ?? 0))).toBeLessThan(1e-5)
		}
		expect(() =>
			applyAdapterPair(strictView, pair, 0, outputOffset, stride, count, Number.NaN, true),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('applyLayerAdapters', () => {
	it('applies only matching layer targets and skips when adapter is absent or scale is zero', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_gate', 2, 4, 41)
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [pair],
		})
		const initial = Float32Array.from(
			{ length: pair.columns + 2 * pair.rows },
			(_, i) => ((i % 7) - 3) / 4,
		)
		const untouched = new Float32Array(initial)
		applyLayerAdapters(
			untouched,
			undefined,
			1,
			[['ffn_gate', 0, pair.columns, 2 * pair.rows]],
			1,
			true,
		)
		applyLayerAdapters(
			untouched,
			adapter.scaled(0),
			1,
			[['ffn_gate', 0, pair.columns, 2 * pair.rows]],
			1,
			true,
		)
		applyLayerAdapters(
			untouched,
			adapter,
			0,
			[['ffn_gate', 0, pair.columns, 2 * pair.rows]],
			1,
			true,
		)
		expect(Array.from(new Uint32Array(untouched.buffer))).toStrictEqual(
			Array.from(new Uint32Array(initial.buffer)),
		)
		const applied = new Float32Array(initial)
		const expected = computeAdapterReference(initial, pair, 0, pair.columns, 2 * pair.rows, 1, 1)
		applyLayerAdapters(applied, adapter, 1, [['ffn_gate', 0, pair.columns, 2 * pair.rows]], 1, true)
		expect(Array.from(new Uint32Array(applied.buffer))).toStrictEqual(
			Array.from(new Uint32Array(expected.buffer)),
		)
	})
})

describe('computePassAdapterLayout', () => {
	it('aligns scratch and every pair down and up matrix to the device storage alignment', () => {
		const qPair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 17)
		const ffnPair = buildAdapterPair(TINY_ARCHITECTURE, 1, 'ffn_down', 4, 8, 29)
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 8,
			pairs: [qPair, ffnPair],
		})
		const layout = computePassAdapterLayout(adapter, 12, PASS_LIMITS.alignment)
		expect(layout.scratch).toBe(0)
		expect(layout.pairs).toHaveLength(2)
		const first = requireValue(layout.pairs[0])
		const second = requireValue(layout.pairs[1])
		expect(first.down % PASS_LIMITS.alignment).toBe(0)
		expect(first.up % PASS_LIMITS.alignment).toBe(0)
		expect(second.down % PASS_LIMITS.alignment).toBe(0)
		expect(second.up % PASS_LIMITS.alignment).toBe(0)
		expect(first.down).toBeGreaterThanOrEqual(12 * 4 * 4)
		expect(first.up).toBeGreaterThanOrEqual(first.down + qPair.down.byteLength)
		expect(second.down).toBeGreaterThanOrEqual(first.up + qPair.up.byteLength)
		expect(layout.length).toBeGreaterThanOrEqual(second.up + ffnPair.up.byteLength)
	})

	it('sizes flat and stacked expert pairs from their dimensions and reads no weight', () => {
		const flat = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 3, 4, 17)
		const experts = 5
		const stacked: AdapterPair = {
			...flat,
			name: 'blk.1.ffn_gate_exps.weight',
			layer: 1,
			group: 'moe',
			slot: 'gate',
			target: 'ffn_gate_exps',
			experts,
			down: new Float32Array(experts * flat.rank * flat.columns),
			up: new Float32Array(experts * flat.rows * flat.rank),
		}
		const { adapter, reads } = createRecordingAdapter({
			digest: 'a'.repeat(64),
			family: 'granitemoe',
			alpha: 4,
			pairs: [flat, stacked],
		})
		const layout = computePassAdapterLayout(adapter, 12, 4)
		expect(reads.count).toBe(0)
		const scratch = 4 * 12 * flat.rank
		const [down = 0, up = 0, wideDown = 0, wideUp = 0] = [
			flat.down,
			flat.up,
			stacked.down,
			stacked.up,
		].map((array) => array.byteLength)
		expect(layout).toStrictEqual({
			scratch: 0,
			pairs: [
				{ down: scratch, up: scratch + down },
				{ down: scratch + down + up, up: scratch + down + up + wideDown },
			],
			length: scratch + down + up + wideDown + wideUp,
		})
	})
})

describe('buildLoraPasses and resolvePassProgram', () => {
	it('emits project and accumulate dispatches per matching target and resolves their entries', () => {
		expect(PASS_PROGRAMS).toContain('lora')
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 23)
		const adapter = new Adapter({
			digest: 'c'.repeat(64),
			family: 'llama',
			alpha: 4,
			scale: 0.75,
			pairs: [pair],
		})
		const layout = computePassAdapterLayout(adapter, 12, PASS_LIMITS.alignment)
		const state = { buffer: 0, offset: 0, size: 4096 }
		const passes = buildLoraPasses(
			PASS_LIMITS,
			state,
			adapter,
			layout,
			0,
			[['attn_q', 16, 128, 64]],
			3,
		)
		expect(passes).toHaveLength(2)
		const project = requireValue(passes[0])
		const accumulate = requireValue(passes[1])
		expect(resolvePassProgram(project)).toStrictEqual({
			program: 'lora',
			entry: 'project',
		})
		expect(resolvePassProgram(accumulate)).toStrictEqual({
			program: 'lora',
			entry: 'accumulate',
		})
		expect(project.bindings.map((binding) => binding.buffer)).toStrictEqual([0, 2])
		expect(accumulate.bindings.map((binding) => binding.buffer)).toStrictEqual([0, 2])
		expect(
			buildLoraPasses(
				PASS_LIMITS,
				state,
				adapter.scaled(0),
				layout,
				0,
				[['attn_q', 16, 128, 64]],
				3,
			),
		).toStrictEqual([])
		expect(
			buildLoraPasses(PASS_LIMITS, state, adapter, layout, 1, [['attn_q', 16, 128, 64]], 3),
		).toStrictEqual([])
	})

	it('rejects pass plans whose count exceeds FORWARD_CHUNK even when context limit is larger', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 512)
		await options.executor.destroy()
		expect(
			captureError(() =>
				planPasses({
					architecture: options.context.architecture,
					weights: options.weights,
					limit: 512,
					limits: PASS_LIMITS,
					count: FORWARD_CHUNK + 1,
					past: 0,
					depth: options.context.architecture.layers,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('planPasses with adapter', () => {
	it.for<
		readonly [
			name: string,
			base: () => Uint8Array<ArrayBuffer>,
			limit: number,
			targets: ReadonlyArray<
				readonly [
					layer: number,
					target: 'attn_q' | 'attn_output' | 'attn_qkv' | 'ssm_out' | 'ffn_gate' | 'ffn_down',
				]
			>,
		]
	>([
		[
			'the tiny Llama base',
			() => buildTinyBase(),
			12,
			[
				[0, 'attn_q'],
				[0, 'attn_output'],
				[1, 'ffn_gate'],
				[1, 'ffn_down'],
			],
		],
		[
			'the tiny hybrid base',
			() => buildTinyHybridBase(),
			TINY_HYBRID_LIMIT,
			[
				[0, 'attn_qkv'],
				[0, 'ssm_out'],
				[3, 'attn_q'],
				[3, 'ffn_down'],
			],
		],
	])(
		'adds buffer 2 and emits LoRA passes inside block spans for %s, and omits them at scale 0',
		async ([, base, limit, targets]) => {
			const options = await createBackboneOptions(base(), limit)
			await options.executor.destroy()
			const { architecture } = options.context
			const pairs = targets.map(([layer, target], index) =>
				buildAdapterPair(architecture, layer, target, 2, 4, 51 + index),
			)
			const adapter = new Adapter({
				digest: 'd'.repeat(64),
				family: architecture.family,
				alpha: 4,
				pairs,
			})
			const plain = planPasses({
				architecture,
				weights: options.weights,
				limit,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: architecture.layers,
			})
			const zero = planPasses({
				architecture,
				weights: options.weights,
				limit,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: architecture.layers,
				adapter: adapter.scaled(0),
			})
			expect(zero.buffers).toStrictEqual(plain.buffers)
			expect(zero.passes).toStrictEqual(plain.passes)
			expect(zero.spans).toStrictEqual(plain.spans)

			const adapted = planPasses({
				architecture,
				weights: options.weights,
				limit,
				limits: PASS_LIMITS,
				count: 3,
				past: 0,
				depth: architecture.layers,
				adapter,
			})
			const adapterLayout = computePassAdapterLayout(adapter, limit, PASS_LIMITS.alignment)
			expect(adapted.buffers).toStrictEqual([...plain.buffers, adapterLayout.length])
			expect(adapted.spans).toHaveLength(architecture.layers + 1)
			expect(adapted.spans.reduce((sum, span) => sum + span, 0)).toBe(adapted.passes.length)
			expect(adapted.passes.filter((pass) => pass.program === 'lora')).toHaveLength(
				targets.length * 2,
			)
			const ends = adapted.spans.map((_, index) =>
				adapted.spans.slice(0, index + 1).reduce((sum, span) => sum + span, 0),
			)
			expect(ends.map((end) => adapted.passes[end - 1]?.program)).toStrictEqual([
				'embed',
				...Array.from({ length: architecture.layers }, () => 'add'),
			])
		},
	)

	it('refuses an adapter buffer that exceeds device buffer or binding limits with DEVICE', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		await options.executor.destroy()
		const { architecture } = options.context
		const adapter = new Adapter({
			digest: 'e'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(architecture, 0, 'attn_q', 2, 4, 61)],
		})
		const adapterLayout = computePassAdapterLayout(adapter, 12, PASS_LIMITS.alignment)
		const basePlan = planPasses({
			architecture,
			weights: options.weights,
			limit: 12,
			limits: PASS_LIMITS,
			count: 1,
			past: 0,
			depth: 1,
		})
		const tightBuffer = Math.max(basePlan.buffers[0] ?? 0, basePlan.buffers[1] ?? 0)
		// Construct a larger adapter so buffer 2 exceeds tight limits while buffers 0 and 1 fit.
		const largeAdapter = new Adapter({
			digest: 'f'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [
				buildAdapterPair(architecture, 0, 'attn_q', 128, 256, 62),
				buildAdapterPair(architecture, 0, 'attn_k', 128, 256, 63),
				buildAdapterPair(architecture, 0, 'attn_v', 128, 256, 64),
				buildAdapterPair(architecture, 0, 'ffn_gate', 128, 256, 65),
			],
		})
		const largeLayout = computePassAdapterLayout(largeAdapter, 12, PASS_LIMITS.alignment)
		expect(largeLayout.length).toBeGreaterThan(tightBuffer)
		expect(adapterLayout.length).toBeGreaterThan(0)
		expect(() =>
			planPasses({
				architecture,
				weights: options.weights,
				limit: 12,
				limits: {
					...PASS_LIMITS,
					buffer: tightBuffer,
					binding: largeLayout.length,
				},
				count: 1,
				past: 0,
				depth: 1,
				adapter: largeAdapter,
			}),
		).toThrow(expect.objectContaining({ code: 'DEVICE' }))
		expect(() =>
			planPasses({
				architecture,
				weights: options.weights,
				limit: 12,
				limits: {
					...PASS_LIMITS,
					buffer: largeLayout.length,
					binding: tightBuffer,
				},
				count: 1,
				past: 0,
				depth: 1,
				adapter: largeAdapter,
			}),
		).toThrow(expect.objectContaining({ code: 'DEVICE' }))
	})
})

describe('mixHash', () => {
	it('matches the BigInt fmix32 reference over edge and spread inputs', () => {
		const inputs = [0, 1, -1, 2 ** 31 - 1, -(2 ** 31), 0xffff_ffff, 0x9e37_79b9, 123_456_789]
		expect(inputs.map((value) => mixHash(value))).toStrictEqual(
			inputs.map((value) => computeReferenceHash(value)),
		)
		expect(mixHash(0)).toBe(0)
	})

	it('reads only the low 32 bits of its input', () => {
		expect(mixHash(1 + 2 ** 32)).toBe(mixHash(1))
		expect(mixHash(-1)).toBe(mixHash(0xffff_ffff))
	})
})

describe('computeDither', () => {
	it('matches the BigInt reference and stays within unsigned 32 bits', () => {
		const cases = [
			[0, 0, 0, 0],
			[7, 10, 3, 0],
			[7, 10, 3, 65_535],
			[SEED_LIMIT, 1, 255, 1_000_000],
			[1, -1, -2, 3],
		] as const
		for (const [seed, step, tensor, index] of cases) {
			const word = computeDither(seed, step, tensor, index)
			expect(word).toBe(computeReferenceDither(seed, step, tensor, index))
			expect(Number.isInteger(word) && word >= 0 && word <= 0xffff_ffff).toBe(true)
		}
	})

	it('changes the word when any one of seed, step, tensor, or index changes', () => {
		const word = computeDither(7, 10, 3, 5)
		expect(
			[
				computeDither(8, 10, 3, 5),
				computeDither(7, 11, 3, 5),
				computeDither(7, 10, 4, 5),
				computeDither(7, 10, 3, 6),
			].every((other) => other !== word),
		).toBe(true)
	})

	it('spreads the low 16 bits evenly over consecutive indices', () => {
		const count = 65_536
		const mean =
			Array.from(
				{ length: count },
				(_, index) => (computeDither(3, 4, 5, index) & 0xffff) / 65_536,
			).reduce((sum, value) => sum + value, 0) / count
		expect(Math.abs(mean - 0.5)).toBeLessThanOrEqual(0.005)
	})
})

describe('computeSectionOrdinal', () => {
	it('assigns every layer and target pair a distinct ordinal covering 0 to layers × targets − 1', () => {
		const ordinals = [0, 1, 2, 3].flatMap((layer) =>
			SECTION_TARGETS.map((target) => computeSectionOrdinal(layer, target)),
		)
		expect(new Set(ordinals).size).toBe(4 * SECTION_TARGETS.length)
		expect(Math.min(...ordinals)).toBe(0)
		expect(Math.max(...ordinals)).toBe(4 * SECTION_TARGETS.length - 1)
	})

	it('places the first target of a layer right after the last target of the layer before', () => {
		const first = requireValue(SECTION_TARGETS[0], 'the first section target')
		const last = requireValue(SECTION_TARGETS.at(-1), 'the last section target')
		expect(computeSectionOrdinal(3, first)).toBe(computeSectionOrdinal(2, last) + 1)
	})
})

describe('encodeCompactTensor', () => {
	it('keeps the round-to-nearest-even BF16 encoding when no dither is given', () => {
		const values = Float32Array.of(1, 1 + 2 ** -8, 1 + 3 * 2 ** -8, -2.5, 0, -0)
		expect(encodeCompactTensor(values, 1, values.length, 'BF16').halves).toStrictEqual(
			Uint16Array.of(0x3f80, 0x3f80, 0x3f82, 0xc020, 0x0000, 0x8000),
		)
	})

	it('rounds BF16 stochastically without bias and within a quarter ulp squared of variance where round to nearest stalls', () => {
		const count = 4096
		const ulp = 2 ** -7
		const value = Math.fround(1 + 2 ** -9)
		const values = new Float32Array(count).fill(value)
		const dithered = decodeCompactTensor(
			encodeCompactTensor(values, 1, count, 'BF16', {
				seed: 7,
				step: 1,
				tensor: 0,
			}),
		)
		const nearest = decodeCompactTensor(encodeCompactTensor(values, 1, count, 'BF16'))
		const mean = dithered.reduce((sum, item) => sum + item, 0) / count
		const variance = dithered.reduce((sum, item) => sum + (item - mean) ** 2, 0) / count
		const bound = (4 * ulp * Math.sqrt(0.25 * 0.75)) / Math.sqrt(count)
		expect(dithered.every((item) => item === 1 || item === 1 + ulp)).toBe(true)
		expect(Math.abs(mean - value)).toBeLessThanOrEqual(bound)
		expect(variance).toBeLessThanOrEqual(ulp ** 2 / 4)
		expect(nearest.every((item) => item === 1)).toBe(true)
		expect(Math.abs((nearest[0] ?? 0) - value)).toBeGreaterThan(bound)
	})

	it('accumulates sub-ulp BF16 increments under dither where round to nearest stalls at 1', () => {
		const count = 1024
		const steps = Array.from({ length: 100 }, (_, index) => index + 1)
		const start: Float32Array = new Float32Array(count).fill(1)
		const dithered = steps.reduce(
			(state, step) =>
				decodeCompactTensor(
					encodeCompactTensor(
						Float32Array.from(state, (item) => item + 5e-5),
						1,
						count,
						'BF16',
						{ seed: 3, step, tensor: 0 },
					),
				),
			start,
		)
		const nearest = steps.reduce(
			(state) =>
				decodeCompactTensor(
					encodeCompactTensor(
						Float32Array.from(state, (item) => item + 5e-5),
						1,
						count,
						'BF16',
					),
				),
			start,
		)
		const mean = dithered.reduce((sum, item) => sum + item, 0) / count
		expect(Math.abs(mean - 1.005)).toBeLessThanOrEqual(0.002)
		expect(nearest.every((item) => item === 1)).toBe(true)
	})

	it('keeps every exactly representable BF16 value, ±0, Infinity, and NaN across seeds and steps', () => {
		const halves = Uint16Array.of(
			0x0000,
			0x8000,
			0x3f80,
			0xbf81,
			0x7f7f,
			0xff7f,
			0x0001,
			0x7f80,
			0xff80,
			0x7fc0,
			0x4049,
		)
		const values = decodeCompactTensor({
			format: 'BF16',
			rows: 1,
			columns: halves.length,
			halves,
		})
		for (const [seed, step] of [
			[0, 1],
			[7, 10],
			[SEED_LIMIT, 99],
		] as const) {
			expect(
				encodeCompactTensor(values, 1, values.length, 'BF16', {
					seed,
					step,
					tensor: 5,
				}).halves,
			).toStrictEqual(halves)
		}
	})

	it('clamps finite values past the largest finite BF16 instead of carrying into Infinity', () => {
		const values = new Float32Array(
			Uint32Array.of(0x7f7f_ffff, 0xff7f_ffff, 0x7f7f_8000, 0x7f7f_0001).buffer,
		)
		const largest = requireValue(
			decodeCompactTensor({
				format: 'BF16',
				rows: 1,
				columns: 1,
				halves: Uint16Array.of(0x7f7f),
			})[0],
			'the largest finite BF16',
		)
		for (const [seed, step] of [
			[0, 1],
			[7, 10],
			[SEED_LIMIT, 99],
		] as const) {
			expect(
				decodeCompactTensor(
					encodeCompactTensor(values, 1, values.length, 'BF16', {
						seed,
						step,
						tensor: 1,
					}),
				),
			).toStrictEqual(Float32Array.of(largest, -largest, largest, largest))
		}
		expect(decodeCompactTensor(encodeCompactTensor(values, 1, values.length, 'BF16'))[0]).toBe(
			Number.POSITIVE_INFINITY,
		)
	})

	it('rounds Q8_0 lanes stochastically without bias and keeps each block peak where round to nearest puts it', () => {
		const rows = 128
		const columns = 32
		const values = Float32Array.from({ length: rows * columns }, (_, index) =>
			index % columns === 0 ? 1 : 0.3,
		)
		const value = Math.fround(0.3)
		const dithered = decodeCompactTensor(
			encodeCompactTensor(values, rows, columns, 'Q8_0', {
				seed: 5,
				step: 2,
				tensor: 1,
			}),
		)
		const nearest = decodeCompactTensor(encodeCompactTensor(values, rows, columns, 'Q8_0'))
		const scale = (dithered[0] ?? 0) / 127
		const lanes = dithered.filter((_, index) => index % columns !== 0)
		const nearestLanes = nearest.filter((_, index) => index % columns !== 0)
		const bound = (4 * scale * 0.5) / Math.sqrt(lanes.length)
		const mean = lanes.reduce((sum, item) => sum + item, 0) / lanes.length
		const nearestMean = nearestLanes.reduce((sum, item) => sum + item, 0) / nearestLanes.length
		expect(Math.abs(mean - value)).toBeLessThanOrEqual(bound)
		expect(Math.abs(nearestMean - value)).toBeGreaterThan(bound)
		expect(
			dithered.filter((_, index) => index % columns === 0).every((item) => item === nearest[0]),
		).toBe(true)
	})

	it('reproduces Q8_0 bytes when re-encoding a decoded tensor under any dither', () => {
		const values = Float32Array.from({ length: 256 }, (_, index) =>
			index < 32 ? 0 : Math.sin(index * 0.37),
		)
		const compact = encodeCompactTensor(values, 8, 32, 'Q8_0')
		const decoded = decodeCompactTensor(compact)
		expect(DITHER_SNAP).toBe(2 ** -12)
		for (const [seed, step] of [
			[0, 1],
			[7, 10],
			[SEED_LIMIT, 99],
		] as const) {
			expect(
				encodeCompactTensor(decoded, 8, 32, 'Q8_0', {
					seed,
					step,
					tensor: 2,
				}).bytes,
			).toStrictEqual(compact.bytes)
		}
	})

	it('reads the dither stream from the offset so a slice encodes like the matching span of the whole', () => {
		const values = Float32Array.from({ length: 64 }, (_, index) => 1 + index * 1e-3 + 1e-5)
		const dither = { seed: 4, step: 3, tensor: 7 }
		const whole = encodeCompactTensor(values, 1, 64, 'BF16', dither)
		const part = encodeCompactTensor(values.subarray(16), 1, 48, 'BF16', {
			...dither,
			offset: 16,
		})
		expect(part.halves).toStrictEqual(whole.halves?.slice(16))
		const block = encodeCompactTensor(values, 1, 64, 'Q8_0', dither)
		const tail = encodeCompactTensor(values.subarray(32), 1, 32, 'Q8_0', {
			...dither,
			offset: 32,
		})
		expect(tail.bytes).toStrictEqual(block.bytes?.slice(34))
	})

	it('ignores the dither for F32', () => {
		const values = Float32Array.of(1 + 2 ** -20, -3)
		expect(
			encodeCompactTensor(values, 1, 2, 'F32', {
				seed: 1,
				step: 1,
				tensor: 0,
			}).floats,
		).toStrictEqual(values)
	})

	it('refuses a malformed dither with the ARGUMENT code', () => {
		const throwing = Object.defineProperty({ step: 1, tensor: 0 }, 'seed', {
			enumerable: true,
			get(): number {
				throw new Error('boom')
			},
		})
		const malformed = [
			{ seed: 1.5, step: 1, tensor: 0 },
			{ seed: 1, step: 1, tensor: 0, offset: -1 },
			{ seed: 1, step: 1 },
			{ seed: 1, step: 1, tensor: 0, extra: 1 },
			throwing,
			null,
			...createHostileValues(),
		]
		for (const dither of malformed) {
			expect(
				captureError(() =>
					invokeUnchecked(undefined, encodeCompactTensor, [
						Float32Array.of(1),
						1,
						1,
						'BF16',
						dither,
					]),
				),
			).toMatchObject({ code: 'ARGUMENT' })
		}
	})

	it('snapshots a dither descriptor once before encoding elements', () => {
		const reads: string[] = []
		const singleRead = Object.defineProperty({ step: 1, tensor: 0 }, 'seed', {
			enumerable: true,
			get(): number {
				reads.push('seed')
				return reads.length === 1 ? 1 : 1.5
			},
		})
		const values = Float32Array.from({ length: 32 }, (_, i) => (i + 1) * 0.1 + 2 ** -20)
		const expected = encodeCompactTensor(values, 1, 32, 'Q8_0', {
			seed: 1,
			step: 1,
			tensor: 0,
		})
		const actual = invokeUnchecked(undefined, encodeCompactTensor, [
			values,
			1,
			32,
			'Q8_0',
			singleRead,
		])
		expect(reads).toStrictEqual(['seed'])
		expect(actual).toStrictEqual(expected)
	})
})

describe('checkTrainPlan', () => {
	it('accepts a stochastic section plan with a seed up to SEED_LIMIT', () => {
		expect(() =>
			checkTrainPlan(
				{
					mode: 'section',
					section: {
						blocks: 1,
						interval: 2,
						stochastic: true,
						seed: SEED_LIMIT,
					},
				},
				TINY_ARCHITECTURE,
			),
		).not.toThrow()
	})

	it('refuses a non-boolean stochastic switch, null-prototype objects, throwing getters, and invalid seeds with the ARGUMENT code', () => {
		const nullProto = Object.create(null)
		const throwingStochastic = Object.defineProperty({}, 'stochastic', {
			enumerable: true,
			get(): boolean {
				throw new Error('boom')
			},
		})
		const throwingSeed = Object.defineProperty({ stochastic: true }, 'seed', {
			enumerable: true,
			get(): number {
				throw new Error('boom')
			},
		})
		const sections = [
			{ stochastic: 'yes' },
			{ stochastic: 1 },
			{ stochastic: nullProto },
			{ format: nullProto },
			throwingStochastic,
			throwingSeed,
			{ seed: -1 },
			{ seed: 2 ** 32 },
			{ seed: 1.5 },
			{ seed: Number.NaN },
		]
		for (const section of sections) {
			const refusal = captureError(() =>
				invokeUnchecked(undefined, checkTrainPlan, [
					{ mode: 'section', section },
					TINY_ARCHITECTURE,
				]),
			)
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
		}
	})

	it('reads section format, stochastic, and seed at most once per checkTrainPlan call', () => {
		const reads: string[] = []
		const section = Object.defineProperties(
			{},
			{
				blocks: { enumerable: true, value: 1 },
				interval: { enumerable: true, value: 2 },
				format: {
					enumerable: true,
					get(): string {
						reads.push('format')
						return 'BF16'
					},
				},
				stochastic: {
					enumerable: true,
					get(): boolean {
						reads.push('stochastic')
						return reads.filter((key) => key === 'stochastic').length === 1
					},
				},
				seed: {
					enumerable: true,
					get(): number {
						reads.push('seed')
						return reads.filter((key) => key === 'seed').length === 1 ? 7 : -1
					},
				},
			},
		)
		expect(() =>
			invokeUnchecked(undefined, checkTrainPlan, [{ mode: 'section', section }, TINY_ARCHITECTURE]),
		).not.toThrow()
		expect(reads).toStrictEqual(['format', 'stochastic', 'seed'])
	})
})

describe('forwardDeltaWY & backwardDeltaWY', () => {
	it('matches the double-precision sequential reference across variable chunk lengths, non-zero entry state, non-zero dState, and grouped heads', () => {
		const configs = [
			{ chunkLen: 1, keys: 2, values: 4, head: 8 },
			{ chunkLen: 7, keys: 2, values: 4, head: 8 },
			{ chunkLen: 17, keys: 2, values: 4, head: 8 },
			{ chunkLen: 63, keys: 2, values: 4, head: 8 },
			{ chunkLen: 64, keys: 2, values: 4, head: 8 },
			{ chunkLen: 64, keys: 4, values: 16, head: 16 },
		]
		for (const { chunkLen, keys, values, head } of configs) {
			const scale = Math.fround(1 / Math.sqrt(head))
			const scratch = createDeltaWYScratch(head, DELTA_WY_CHUNK, keys)
			const q = new Float32Array(chunkLen * keys * head)
			const k = new Float32Array(chunkLen * keys * head)
			const v = new Float32Array(chunkLen * values * head)
			const beta = new Float32Array(chunkLen * values)
			const logDecay = new Float32Array(chunkLen * values)
			for (let t = 0; t < chunkLen; t += 1) {
				for (let g = 0; g < keys; g += 1) {
					const base = (t * keys + g) * head
					for (let d = 0; d < head; d += 1) {
						q[base + d] = Math.sin(t * 0.37 + g * 1.1 + d * 0.23)
						k[base + d] = Math.cos(t * 0.29 - g * 0.7 + d * 0.19)
					}
					writeUnitRows(q, base, 1, head, 1e-6)
					writeUnitRows(k, base, 1, head, 1e-6)
				}
				for (let h = 0; h < values; h += 1) {
					const vBase = (t * values + h) * head
					for (let d = 0; d < head; d += 1) {
						v[vBase + d] = 0.5 * Math.sin(t * 0.53 + h * 0.9 - d * 0.17)
					}
					beta[t * values + h] = computeSigmoid(0.3 * Math.cos(t * 0.41 + h * 0.8), false)
					logDecay[t * values + h] = computeDeltaLogDecay(
						0.2 * Math.sin(t * 0.19 + h),
						-0.4,
						-0.35,
						false,
					)
				}
			}
			const stateSize = values * head * head
			const initState = Float32Array.from(
				{ length: stateSize },
				(_, idx) => 0.15 * Math.sin(idx * 0.13 + 0.4),
			)
			const dOut = Float32Array.from(
				{ length: chunkLen * values * head },
				(_, idx) => 0.4 * Math.cos(idx * 0.21 - 0.3),
			)
			const dStateEnd = Float64Array.from(
				{ length: stateSize },
				(_, idx) => 0.2 * Math.sin(idx * 0.17 - 0.2),
			)

			const wyState = initState.slice()
			const wyOut = new Float32Array(chunkLen * values * head)
			forwardDeltaWY(
				q,
				k,
				v,
				beta,
				logDecay,
				wyState,
				wyOut,
				chunkLen,
				keys,
				values,
				head,
				scale,
				scratch,
			)

			const wyDState = dStateEnd.slice()
			const wyDQ = new Float32Array(q.length)
			const wyDK = new Float32Array(k.length)
			const wyDV = new Float32Array(v.length)
			const wyDBeta = new Float32Array(beta.length)
			const wyDLog = new Float32Array(logDecay.length)
			backwardDeltaWY(
				q,
				k,
				v,
				beta,
				logDecay,
				initState,
				dOut,
				wyDState,
				wyDQ,
				wyDK,
				wyDV,
				wyDBeta,
				wyDLog,
				chunkLen,
				keys,
				values,
				head,
				scale,
				scratch,
			)

			const ref = computeDeltaSequentialReference(
				q,
				k,
				v,
				beta,
				logDecay,
				initState,
				dOut,
				dStateEnd,
				chunkLen,
				keys,
				values,
				head,
				scale,
			)

			const pairs: ReadonlyArray<readonly [ArrayLike<number>, ArrayLike<number>, string]> = [
				[wyOut, ref.out, 'out'],
				[wyState, ref.stateEnd, 'stateEnd'],
				[wyDState, ref.dStateIn, 'dStateIn'],
				[wyDQ, ref.dQ, 'dQ'],
				[wyDK, ref.dK, 'dK'],
				[wyDV, ref.dV, 'dV'],
				[wyDBeta, ref.dBeta, 'dBeta'],
				[wyDLog, ref.dLog, 'dLogDecay'],
			]
			for (const [actual, expected, label] of pairs) {
				let maxErr = 0
				let maxRef = 0
				for (let i = 0; i < actual.length; i += 1) {
					const aVal = actual[i] ?? 0
					const eVal = expected[i] ?? 0
					expect(Number.isFinite(aVal), `${label}[${i}] chunk=${chunkLen}`).toBe(true)
					maxErr = Math.max(maxErr, Math.abs(aVal - eVal))
					maxRef = Math.max(maxRef, Math.abs(eVal))
				}
				const scaledErr = maxErr / Math.max(1, maxRef)
				expect(scaledErr, `${label} chunk=${chunkLen} keys=${keys} values=${values}`).toBeLessThan(
					1e-4,
				)
			}
		}
	})

	it('stays finite and matches Float64 sequential recurrence under stiff cumulative decay where Float32 quotient underflows to NaN', () => {
		const chunkLen = 64
		const keys = 1
		const values = 1
		const head = 8
		const scale = Math.fround(1 / Math.sqrt(head))
		const scratch = createDeltaWYScratch(head, chunkLen, keys)
		const q = new Float32Array(chunkLen * head)
		const k = new Float32Array(chunkLen * head)
		const v = new Float32Array(chunkLen * head)
		const beta = new Float32Array(chunkLen).fill(0.5)
		const logDecay = new Float32Array(chunkLen).fill(-4)
		for (let t = 0; t < chunkLen; t += 1) {
			for (let d = 0; d < head; d += 1) {
				q[t * head + d] = Math.sin(t * 0.31 + d * 0.4)
				k[t * head + d] = Math.cos(t * 0.27 - d * 0.3)
				v[t * head + d] = 0.25 * Math.sin(t + d)
			}
			writeUnitRows(q, t * head, 1, head, 1e-6)
			writeUnitRows(k, t * head, 1, head, 1e-6)
		}
		// Negative control: Float32 quotient exp(-256) / exp(-120) hits 0 / 0 = NaN.
		let quotientNonFinite = 0
		for (let t = 0; t < chunkLen; t += 1) {
			const f32Num = Math.fround(Math.exp((t + 1) * -4))
			for (let s = 0; s <= t; s += 1) {
				const f32Den = Math.fround(Math.exp((s + 1) * -4))
				quotientNonFinite += Number.isFinite(f32Num / f32Den) ? 0 : 1
			}
		}
		expect(quotientNonFinite).toBeGreaterThan(0)

		const initState = new Float32Array(head * head).fill(0.05)
		const wyState = initState.slice()
		const wyOut = new Float32Array(chunkLen * head)
		forwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			wyState,
			wyOut,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
		)
		const dOut = new Float32Array(chunkLen * head).fill(0.25)
		const dStateEnd = new Float64Array(head * head).fill(0.1)
		const wyDState = dStateEnd.slice()
		const wyDQ = new Float32Array(q.length)
		const wyDK = new Float32Array(k.length)
		const wyDV = new Float32Array(v.length)
		const wyDBeta = new Float32Array(chunkLen)
		const wyDLog = new Float32Array(chunkLen)
		backwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			initState,
			dOut,
			wyDState,
			wyDQ,
			wyDK,
			wyDV,
			wyDBeta,
			wyDLog,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
		)
		const ref = computeDeltaSequentialReference(
			q,
			k,
			v,
			beta,
			logDecay,
			initState,
			dOut,
			dStateEnd,
			chunkLen,
			keys,
			values,
			head,
			scale,
		)
		const pairs: ReadonlyArray<readonly [ArrayLike<number>, ArrayLike<number>]> = [
			[wyOut, ref.out],
			[wyState, ref.stateEnd],
			[wyDState, ref.dStateIn],
			[wyDQ, ref.dQ],
			[wyDK, ref.dK],
			[wyDV, ref.dV],
			[wyDBeta, ref.dBeta],
			[wyDLog, ref.dLog],
		]
		for (const [actual, expected] of pairs) {
			let maxErr = 0
			let maxRef = 0
			for (let i = 0; i < actual.length; i += 1) {
				const aVal = actual[i] ?? 0
				const eVal = expected[i] ?? 0
				expect(Number.isFinite(aVal)).toBe(true)
				maxErr = Math.max(maxErr, Math.abs(aVal - eVal))
				maxRef = Math.max(maxRef, Math.abs(eVal))
			}
			const scaledErr = maxErr / Math.max(1e-6, maxRef)
			expect(scaledErr).toBeLessThan(1e-4)
		}
	})

	it('refuses invalid dimensions, mismatched divisibility, and undersized scratch with ARGUMENT and returns early for non-positive counts', () => {
		const invalidScratchArgs: ReadonlyArray<readonly [number, number, number]> = [
			[0, 4, 1],
			[-2, 4, 1],
			[1.5, 4, 1],
			[4, 0, 1],
			[4, -4, 1],
			[4, 2.5, 1],
			[4, 4, 0],
			[4, 4, -1],
			[4, 4, Number.NaN],
		]
		for (const [badHead, badChunk, badKeys] of invalidScratchArgs) {
			expect(captureError(() => createDeltaWYScratch(badHead, badChunk, badKeys))).toMatchObject({
				code: 'ARGUMENT',
			})
		}

		const scratch = createDeltaWYScratch(4, 4, 1)
		const q = new Float32Array(64)
		const k = new Float32Array(64)
		const v = new Float32Array(64)
		const beta = new Float32Array(16)
		const logDecay = new Float32Array(16)
		const state = new Float32Array(64).fill(3.25)
		const out = new Float32Array(64).fill(-1.5)
		const dOut = new Float32Array(64)
		const dState = new Float64Array(64).fill(2.75)
		const dQ = new Float32Array(64).fill(4.5)
		const dK = new Float32Array(64).fill(-2.5)
		const dV = new Float32Array(64).fill(1.25)
		const dBeta = new Float32Array(16).fill(0.75)
		const dLog = new Float32Array(16).fill(-0.75)

		const invalidCalls: ReadonlyArray<readonly [number, number, number, number]> = [
			[2, 0, 2, 4],
			[2, 2, 0, 4],
			[2, 2, 2, 0],
			[2, 1.5, 3, 4],
			[2, 2, 3, 4],
			[2, 3, 4, 4],
			[5, 1, 2, 4],
			[1.5, 1, 2, 4],
			[2, 1, 2, 8],
		]
		for (const [badCount, badKeys, badValues, badHead] of invalidCalls) {
			expect(
				captureError(() =>
					forwardDeltaWY(
						q,
						k,
						v,
						beta,
						logDecay,
						state,
						out,
						badCount,
						badKeys,
						badValues,
						badHead,
						0.5,
						scratch,
					),
				),
			).toMatchObject({ code: 'ARGUMENT' })
			expect(
				captureError(() =>
					backwardDeltaWY(
						q,
						k,
						v,
						beta,
						logDecay,
						state,
						dOut,
						dState,
						dQ,
						dK,
						dV,
						dBeta,
						dLog,
						badCount,
						badKeys,
						badValues,
						badHead,
						0.5,
						scratch,
					),
				),
			).toMatchObject({ code: 'ARGUMENT' })
		}
		// Backward also requires keys <= scratch.keys (scratch.keys is 1 here).
		expect(
			captureError(() =>
				backwardDeltaWY(
					q,
					k,
					v,
					beta,
					logDecay,
					state,
					dOut,
					dState,
					dQ,
					dK,
					dV,
					dBeta,
					dLog,
					2,
					2,
					2,
					4,
					0.5,
					scratch,
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		const stateBefore = state.slice()
		const outBefore = out.slice()
		const dStateBefore = dState.slice()
		const dQBefore = dQ.slice()
		const dKBefore = dK.slice()
		const dVBefore = dV.slice()
		const dBetaBefore = dBeta.slice()
		const dLogBefore = dLog.slice()
		for (const nonPositive of [0, -3]) {
			forwardDeltaWY(q, k, v, beta, logDecay, state, out, nonPositive, 1, 2, 4, 0.5, scratch)
			backwardDeltaWY(
				q,
				k,
				v,
				beta,
				logDecay,
				state,
				dOut,
				dState,
				dQ,
				dK,
				dV,
				dBeta,
				dLog,
				nonPositive,
				1,
				2,
				4,
				0.5,
				scratch,
			)
		}
		expect(state).toStrictEqual(stateBefore)
		expect(out).toStrictEqual(outBefore)
		expect(dState).toStrictEqual(dStateBefore)
		expect(dQ).toStrictEqual(dQBefore)
		expect(dK).toStrictEqual(dKBefore)
		expect(dV).toStrictEqual(dVBefore)
		expect(dBeta).toStrictEqual(dBetaBefore)
		expect(dLog).toStrictEqual(dLogBefore)
	})

	it('supports Float64Array state with non-zero stateOffset, matches strict and non-strict exponentials, and exposes nested scratch groups', () => {
		const chunkLen = 6
		const scratchChunk = 8
		const keys = 2
		const values = 4
		const head = 8
		const scale = Math.fround(1 / Math.sqrt(head))
		const scratch = createDeltaWYScratch(head, scratchChunk, keys)

		expect(scratch.chunk).toBe(scratchChunk)
		expect(scratch.keys).toBe(keys)
		expect(scratch.head).toBe(head)
		expect(scratch.scalars.cumulative.length).toBe(scratchChunk)
		expect(scratch.scalars.boundary.length).toBe(scratchChunk)
		expect(scratch.scalars.final.length).toBe(scratchChunk)
		expect(scratch.scalars.beta.length).toBe(scratchChunk)
		expect(scratch.matrices.gram.length).toBe(scratchChunk * scratchChunk)
		expect(scratch.matrices.lower.length).toBe(scratchChunk * scratchChunk)
		expect(scratch.matrices.inverse.length).toBe(scratchChunk * scratchChunk)
		expect(scratch.matrices.attention.length).toBe(scratchChunk * scratchChunk)
		expect(scratch.panels.queries.length).toBe(scratchChunk * head)
		expect(scratch.panels.keys.length).toBe(scratchChunk * head)
		expect(scratch.panels.values.length).toBe(scratchChunk * head)
		expect(scratch.panels.projected.length).toBe(scratchChunk * head)
		expect(scratch.panels.carried.length).toBe(scratchChunk * head)
		expect(scratch.panels.targets.length).toBe(scratchChunk * head)
		expect(scratch.panels.writes.length).toBe(scratchChunk * head)
		expect(scratch.gradients.cumulative.length).toBe(scratchChunk)
		expect(scratch.gradients.boundary.length).toBe(scratchChunk)
		expect(scratch.gradients.beta.length).toBe(scratchChunk)
		expect(scratch.gradients.writes.length).toBe(scratchChunk * head)
		expect(scratch.gradients.targets.length).toBe(scratchChunk * head)
		expect(scratch.gradients.state.length).toBe(scratchChunk * head)
		expect(scratch.gradients.output.length).toBe(scratchChunk * head)
		expect(scratch.gradients.queries.length).toBe(scratchChunk * keys * head)
		expect(scratch.gradients.keys.length).toBe(scratchChunk * keys * head)

		const q = new Float32Array(chunkLen * keys * head)
		const k = new Float32Array(chunkLen * keys * head)
		const v = new Float32Array(chunkLen * values * head)
		const beta = new Float32Array(chunkLen * values)
		const logDecay = new Float32Array(chunkLen * values)
		for (let t = 0; t < chunkLen; t += 1) {
			for (let g = 0; g < keys; g += 1) {
				const base = (t * keys + g) * head
				for (let d = 0; d < head; d += 1) {
					q[base + d] = Math.sin(t * 0.43 + g * 0.9 + d * 0.21)
					k[base + d] = Math.cos(t * 0.31 - g * 0.6 + d * 0.17)
				}
				writeUnitRows(q, base, 1, head, 1e-6)
				writeUnitRows(k, base, 1, head, 1e-6)
			}
			for (let h = 0; h < values; h += 1) {
				const vBase = (t * values + h) * head
				for (let d = 0; d < head; d += 1) {
					v[vBase + d] = 0.45 * Math.sin(t * 0.51 + h * 0.7 - d * 0.13)
				}
				beta[t * values + h] = computeSigmoid(0.25 * Math.cos(t * 0.37 + h * 0.6), false)
				logDecay[t * values + h] = computeDeltaLogDecay(
					0.15 * Math.sin(t * 0.23 + h),
					-0.3,
					-0.4,
					false,
				)
			}
		}
		const stateSize = values * head * head
		const initStateF32 = Float32Array.from(
			{ length: stateSize },
			(_, index) => 0.12 * Math.sin(index * 0.11 + 0.3),
		)
		const dOut = Float32Array.from(
			{ length: chunkLen * values * head },
			(_, index) => 0.35 * Math.cos(index * 0.19 - 0.2),
		)
		const dStateEnd = Float64Array.from(
			{ length: stateSize },
			(_, index) => 0.18 * Math.sin(index * 0.15 - 0.1),
		)
		const ref = computeDeltaSequentialReference(
			q,
			k,
			v,
			beta,
			logDecay,
			initStateF32,
			dOut,
			dStateEnd,
			chunkLen,
			keys,
			values,
			head,
			scale,
		)

		const stateOffset = 5
		const paddedF64 = new Float64Array(stateOffset + stateSize + 5)
		paddedF64.fill(-77.25, 0, stateOffset)
		paddedF64.set(initStateF32, stateOffset)
		paddedF64.fill(91.5, stateOffset + stateSize)
		const f64Out = new Float32Array(chunkLen * values * head)
		forwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			paddedF64,
			f64Out,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
			0,
			keys * head,
			0,
			keys * head,
			0,
			values * head,
			0,
			values,
			0,
			values,
			stateOffset,
			0,
			values * head,
			false,
		)
		for (let i = 0; i < stateOffset; i += 1) {
			expect(paddedF64[i]).toBe(-77.25)
			expect(paddedF64[stateOffset + stateSize + i]).toBe(91.5)
		}
		let maxStateF64Err = 0
		for (let i = 0; i < stateSize; i += 1) {
			maxStateF64Err = Math.max(
				maxStateF64Err,
				Math.abs((paddedF64[stateOffset + i] ?? 0) - (ref.stateEnd[i] ?? 0)),
			)
		}
		expect(maxStateF64Err).toBeLessThan(1e-10)

		const strictState = initStateF32.slice()
		const strictOut = new Float32Array(chunkLen * values * head)
		forwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			strictState,
			strictOut,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
			0,
			keys * head,
			0,
			keys * head,
			0,
			values * head,
			0,
			values,
			0,
			values,
			0,
			0,
			values * head,
			true,
		)
		const fastDState = dStateEnd.slice()
		const fastDQ = new Float32Array(q.length)
		const fastDK = new Float32Array(k.length)
		const fastDV = new Float32Array(v.length)
		const fastDBeta = new Float32Array(beta.length)
		const fastDLog = new Float32Array(logDecay.length)
		backwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			Float64Array.from(initStateF32),
			dOut,
			fastDState,
			fastDQ,
			fastDK,
			fastDV,
			fastDBeta,
			fastDLog,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
			false,
		)
		const strictDState = dStateEnd.slice()
		const strictDQ = new Float32Array(q.length)
		const strictDK = new Float32Array(k.length)
		const strictDV = new Float32Array(v.length)
		const strictDBeta = new Float32Array(beta.length)
		const strictDLog = new Float32Array(logDecay.length)
		backwardDeltaWY(
			q,
			k,
			v,
			beta,
			logDecay,
			initStateF32,
			dOut,
			strictDState,
			strictDQ,
			strictDK,
			strictDV,
			strictDBeta,
			strictDLog,
			chunkLen,
			keys,
			values,
			head,
			scale,
			scratch,
			true,
		)

		const strictVsFast: ReadonlyArray<readonly [ArrayLike<number>, ArrayLike<number>]> = [
			[strictOut, f64Out],
			[strictState, paddedF64.subarray(stateOffset, stateOffset + stateSize)],
			[strictDState, fastDState],
			[strictDQ, fastDQ],
			[strictDK, fastDK],
			[strictDV, fastDV],
			[strictDBeta, fastDBeta],
			[strictDLog, fastDLog],
		]
		for (const [strictArr, fastArr] of strictVsFast) {
			let maxDiff = 0
			let maxRef = 0
			for (let i = 0; i < strictArr.length; i += 1) {
				const sVal = strictArr[i] ?? 0
				const fVal = fastArr[i] ?? 0
				expect(Number.isFinite(sVal)).toBe(true)
				expect(Number.isFinite(fVal)).toBe(true)
				maxDiff = Math.max(maxDiff, Math.abs(sVal - fVal))
				maxRef = Math.max(maxRef, Math.abs(fVal))
			}
			expect(maxDiff / Math.max(1, maxRef)).toBeLessThan(1e-5)
		}
		expect(scratch.scalars.cumulative.subarray(0, chunkLen).every(Number.isFinite)).toBe(true)
		expect(scratch.matrices.inverse.subarray(0, chunkLen * chunkLen).every(Number.isFinite)).toBe(
			true,
		)
		expect(scratch.panels.writes.subarray(0, chunkLen * head).some((val) => val !== 0)).toBe(true)
		expect(
			scratch.gradients.queries.subarray(0, chunkLen * keys * head).some((val) => val !== 0),
		).toBe(true)
	})
})

describe('backwardDeltaLogDecay', () => {
	it('matches backwardDeltaDecay at moderate decay and stays non-vanishing when exp(g) underflows single precision', () => {
		const count = 8
		const values = 4
		const alphaRaw = Float32Array.from({ length: count * values }, (_, i) => -0.5 + 0.1 * (i % 5))
		const betaSig = Float32Array.from({ length: count * values }, (_, i) => 0.2 + 0.1 * (i % 6))
		const bias = Float32Array.from({ length: values }, (_, h) => -0.3 + 0.05 * h)
		const factor = Float32Array.from({ length: values }, () => -0.8)
		const dBeta = Float32Array.from({ length: count * values }, (_, i) => Math.sin(i + 1))
		const dDecay = Float32Array.from({ length: count * values }, (_, i) => Math.cos(i + 0.5))
		const dLogDecay = new Float32Array(count * values)
		for (let t = 0; t < count; t += 1) {
			for (let h = 0; h < values; h += 1) {
				const idx = t * values + h
				const gamma = computeDecay(alphaRaw[idx] ?? 0, bias[h] ?? 0, factor[h] ?? 0, false)
				dLogDecay[idx] = Math.fround((dDecay[idx] ?? 0) * gamma)
			}
		}
		const refDBetaRaw = new Float32Array(count * values)
		const refDAlphaRaw = new Float32Array(count * values)
		const refDBias = new Float32Array(values)
		const refDFactor = new Float32Array(values)
		backwardDeltaDecay(
			alphaRaw,
			betaSig,
			bias,
			factor,
			dBeta,
			dDecay,
			refDBetaRaw,
			refDAlphaRaw,
			refDBias,
			refDFactor,
			count,
			values,
			false,
		)
		const wyDBetaRaw = new Float32Array(count * values)
		const wyDAlphaRaw = new Float32Array(count * values)
		const wyDBias = new Float32Array(values)
		const wyDFactor = new Float32Array(values)
		backwardDeltaLogDecay(
			alphaRaw,
			betaSig,
			bias,
			factor,
			dBeta,
			dLogDecay,
			wyDBetaRaw,
			wyDAlphaRaw,
			wyDBias,
			wyDFactor,
			count,
			values,
			false,
		)
		for (let i = 0; i < count * values; i += 1) {
			expect(Math.abs((wyDBetaRaw[i] ?? 0) - (refDBetaRaw[i] ?? 0))).toBeLessThan(1e-6)
			expect(Math.abs((wyDAlphaRaw[i] ?? 0) - (refDAlphaRaw[i] ?? 0))).toBeLessThan(1e-5)
		}
		for (let h = 0; h < values; h += 1) {
			expect(Math.abs((wyDBias[h] ?? 0) - (refDBias[h] ?? 0))).toBeLessThan(1e-5)
			expect(Math.abs((wyDFactor[h] ?? 0) - (refDFactor[h] ?? 0))).toBeLessThan(1e-5)
		}

		// Extreme g = -120 underflow test: exp(-120) === 0 in Float32 so backwardDeltaDecay gives 0 while backwardDeltaLogDecay gives non-zero gradients.
		const extremeAlpha = Float32Array.of(120)
		const extremeFactor = Float32Array.of(-1)
		const underflowDAlpha = new Float32Array(1)
		backwardDeltaDecay(
			extremeAlpha,
			Float32Array.of(0.5),
			Float32Array.of(0),
			extremeFactor,
			Float32Array.of(0),
			Float32Array.of(1),
			new Float32Array(1),
			underflowDAlpha,
			undefined,
			undefined,
			1,
			1,
			false,
		)
		expect(underflowDAlpha[0] === 0).toBe(true)

		const wyExtremeDAlpha = new Float32Array(1)
		const wyExtremeDFactor = new Float32Array(1)
		backwardDeltaLogDecay(
			extremeAlpha,
			Float32Array.of(0.5),
			Float32Array.of(0),
			extremeFactor,
			Float32Array.of(0),
			Float32Array.of(0.5),
			new Float32Array(1),
			wyExtremeDAlpha,
			undefined,
			wyExtremeDFactor,
			1,
			1,
			false,
		)
		expect(wyExtremeDAlpha[0]).toBe(-0.5)
		expect(wyExtremeDFactor[0]).toBe(60)
	})
})

describe('stepDeltaSpan', () => {
	it('matches the strict sequential reference across multi-chunk prefill (count = 70) when strict is false', () => {
		const delta = { interval: 4, keys: 2, values: 4, head: 8, taps: 4 }
		const architecture = {
			...TINY_HYBRID_ARCHITECTURE,
			layers: 1,
			delta,
		}
		const count = 70
		const channels = computeChannels(delta)
		const stride = computeDeltaProjection(delta)
		const inner = delta.values * delta.head
		const projectedBase = 0
		const projectedSize = count * stride
		const gatedBase = projectedSize
		const gatedSize = count * 2 * inner
		const tapsByte = (gatedBase + gatedSize) * 4
		const biasByte = tapsByte + channels * delta.taps * 4
		const decayByte = biasByte + delta.values * 4
		const totalFloats = decayByte / 4 + delta.values

		const baseMem = new Float32Array(totalFloats)
		for (let i = 0; i < projectedSize; i += 1) {
			baseMem[i] = 0.25 * Math.sin(i * 0.13 + 0.2)
		}
		for (let c = 0; c < channels; c += 1) {
			const tOff = tapsByte / 4 + c * delta.taps
			baseMem[tOff] = 0.1
			baseMem[tOff + 1] = -0.15
			baseMem[tOff + 2] = 0.2
			baseMem[tOff + 3] = 0.75
		}
		for (let h = 0; h < delta.values; h += 1) {
			baseMem[biasByte / 4 + h] = -0.2 + 0.05 * h
			baseMem[decayByte / 4 + h] = -0.3 - 0.05 * h
		}

		const strictView = baseMem.slice()
		const fastView = baseMem.slice()
		const strictWin = Float32Array.from(
			{ length: (delta.taps - 1) * channels },
			(_, i) => 0.1 * Math.cos(i),
		)
		const fastWin = strictWin.slice()
		const strictMat = Float32Array.from(
			{ length: delta.values * delta.head * delta.head },
			(_, i) => 0.05 * Math.sin(i),
		)
		const fastMat = strictMat.slice()

		stepDeltaSpan(
			strictView,
			architecture,
			true,
			projectedBase,
			gatedBase,
			0,
			count,
			tapsByte,
			biasByte,
			decayByte,
			strictWin,
			strictMat,
		)
		stepDeltaSpan(
			fastView,
			architecture,
			false,
			projectedBase,
			gatedBase,
			0,
			count,
			tapsByte,
			biasByte,
			decayByte,
			fastWin,
			fastMat,
		)

		const gatedStrict = strictView.subarray(gatedBase, gatedBase + gatedSize)
		const gatedFast = fastView.subarray(gatedBase, gatedBase + gatedSize)
		const comparePairs: ReadonlyArray<readonly [Float32Array, Float32Array]> = [
			[gatedFast, gatedStrict],
			[fastMat, strictMat],
		]
		for (const [fast, strictRef] of comparePairs) {
			let dot = 0
			let normFast = 0
			let normStrict = 0
			for (let i = 0; i < fast.length; i += 1) {
				const f = fast[i] ?? 0
				const s = strictRef[i] ?? 0
				dot += f * s
				normFast += f * f
				normStrict += s * s
			}
			expect(dot / Math.sqrt(normFast * normStrict)).toBeGreaterThan(0.99999)
		}
	})
})

describe('granitemoe MoE helpers', () => {
	it('reads granitemoe metadata, scales, and refact pre-tokenizer, and refuses positive shared width using UNSUPPORTED', () => {
		const metadata = buildMoEMetadata(TINY_MOE_ARCHITECTURE)
		const architecture = readArchitecture(metadata)
		expect(architecture).toStrictEqual(TINY_MOE_ARCHITECTURE)
		expect(readMoEBlock(metadata)).toStrictEqual({ experts: 4, active: 2 })
		expect(readArchitectureScales(metadata, 'granitemoe', 8)).toStrictEqual(
			TINY_MOE_ARCHITECTURE.scales,
		)
		expect(resolveArchitectureScales(SMOLLM_ARCHITECTURE)).toStrictEqual({
			embedding: 1,
			attention: 1 / Math.sqrt(SMOLLM_ARCHITECTURE.head),
			residual: 1,
			logit: 1,
		})
		expect(TOKENIZER_PATTERNS.refact).toHaveLength(2)
		const tokenizer = createTokenizer(metadata)
		expect(tokenizer.encode('AB')).toStrictEqual([1, 2])

		const sharedMetadata = buildMoEMetadata(TINY_MOE_ARCHITECTURE, [
			['granitemoe.expert_shared_feed_forward_length', { encoding: 'uint32', value: 128 }],
		])
		expect(captureError(() => readArchitecture(sharedMetadata))).toMatchObject({
			code: 'UNSUPPORTED',
		})
	})

	it('lays out 3D stacked expert weights separately and refuses shared-expert tensors using UNSUPPORTED', () => {
		const quantBytes = buildMoEBase({
			architecture: QUANT_MOE_ARCHITECTURE,
			format: 'Q4_K',
			seed: 7,
		})
		const header = readGGUFHeader(quantBytes)
		const layout = computeWeightLayout(QUANT_MOE_ARCHITECTURE, 16, header.tensors)
		const block0 = requireValue(layout.blocks[0], 'layer 0')
		const experts = requireValue(block0.experts, 'layer 0 experts')
		expect(experts.router.format).toBe('F32')
		expect(experts.router.rows).toBe(4)
		expect(experts.gate.format).toBe('Q4_K')
		expect(experts.gate.experts).toBe(4)
		expect(experts.up.format).toBe('Q4_K')
		expect(experts.up.experts).toBe(4)
		expect(experts.gate.offset).not.toBe(experts.up.offset)
		expect(experts.down.format).toBe('Q6_K')
		expect(experts.down.experts).toBe(4)

		const sharedBytes = buildMoEBase({
			architecture: TINY_MOE_ARCHITECTURE,
			format: 'F32',
			seed: 9,
			shared: true,
		})
		const sharedHeader = readGGUFHeader(sharedBytes)
		expect(
			captureError(() => computeWeightLayout(TINY_MOE_ARCHITECTURE, 16, sharedHeader.tensors)),
		).toMatchObject({ code: 'UNSUPPORTED' })
	})

	it('computes MoE scratch layout without changing dense llama or hybrid qwen35 memory layouts', () => {
		const moeLayout = computeMemoryLayout(TINY_MOE_ARCHITECTURE, 8)
		const scratch = requireValue(moeLayout.experts, 'granitemoe scratch layout')
		expect(scratch.descriptor).toBeGreaterThan(moeLayout.logits)
		expect(scratch.routes).toBeGreaterThan(scratch.descriptor)
		expect(scratch.scores).toBeGreaterThan(scratch.routes)
		expect(scratch.scratch).toBeGreaterThan(scratch.scores)
		expect(scratch.output).toBeGreaterThan(scratch.scratch)

		const llamaLayout = computeMemoryLayout(SMOLLM_ARCHITECTURE, 8)
		expect(llamaLayout.experts).toBeUndefined()
		expect(llamaLayout.activations).toBe(computeActivationOffset(SMOLLM_ARCHITECTURE, 8))
		expect(llamaLayout.logits).toBeGreaterThan(llamaLayout.normed)
		expect(
			llamaLayout.activations + llamaLayout.logits + SMOLLM_ARCHITECTURE.vocabulary,
		).toBeLessThanOrEqual(computeMemoryLength(SMOLLM_ARCHITECTURE, 8))
		const qwenLayout = computeMemoryLayout(QWEN35_ARCHITECTURE, 8)
		expect(qwenLayout.experts).toBeUndefined()
		expect(qwenLayout.activations).toBe(computeActivationOffset(QWEN35_ARCHITECTURE, 8))
		expect(qwenLayout.logits).toBeGreaterThan(qwenLayout.normed)
		expect(
			qwenLayout.activations + qwenLayout.logits + QWEN35_ARCHITECTURE.vocabulary,
		).toBeLessThanOrEqual(computeMemoryLength(QWEN35_ARCHITECTURE, 8))
		expect(decodeFloatBits(readFloatBits(0.015625))).toBe(0.015625)
		expect(decodeFloatBits(0)).toBe(0)
	})

	it('routes tokens through softmax, ascending tie-break top-k, and renormalization, and handles edge cases and lookahead tallies', () => {
		// Exact tie between experts 1 and 2, with expert 0 strictly highest.
		const route = computeExpertRoute(Float32Array.of(2, 1, 1, -1), 4, 2, 1, true)
		expect(Array.from(route.indices)).toStrictEqual([0, 1])
		expect(route.weights[0]).toBeGreaterThan(route.weights[1] ?? 0)
		expect((route.weights[0] ?? 0) + (route.weights[1] ?? 0)).toBeCloseTo(1, 6)

		// active === experts keeps every expert in descending order, summing to 1.
		const fullRoute = computeExpertRoute(Float32Array.of(-0.5, 1.5, 0.25, 0.25), 4, 4, 1, true)
		expect(Array.from(fullRoute.indices)).toStrictEqual([1, 2, 3, 0])
		const fullSum = Array.from(fullRoute.weights).reduce((sum, weight) => sum + weight, 0)
		expect(fullSum).toBeCloseTo(1, 6)

		// active === 1 picks the top expert with weight 1.
		const singleRoute = computeExpertRoute(Float32Array.of(-2, 3, 1, 0), 4, 1, 1, true)
		expect(Array.from(singleRoute.indices)).toStrictEqual([1])
		expect(singleRoute.weights[0]).toBe(1)

		// Non-finite router logits throw ARGUMENT.
		for (const bad of [
			Float32Array.of(1, Number.NaN, 0, 0),
			Float32Array.of(Number.POSITIVE_INFINITY, 0, 0, 0),
			Float32Array.of(0, 0, Number.NEGATIVE_INFINITY, 0),
		]) {
			expect(captureError(() => computeExpertRoute(bad, 4, 2, 1, true))).toMatchObject({
				code: 'ARGUMENT',
			})
		}

		const state = Float32Array.of(1, 0, 0, 0)
		const gain = Float32Array.of(1, 1, 1, 1)
		const router = Float32Array.of(2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0)
		const predicted = computeLookaheadExperts(state, 0, gain, 0, router, 0, 4, 4, 2, 1, 1e-6, true)
		expect(predicted).toStrictEqual([0, 1])
		expect(computeLookaheadResult([0, 1], [0, 2])).toStrictEqual({
			hits: 1,
			misses: 1,
		})
	})

	it('matches finite differences on backwardExpertRouter across softmax and top-k renormalization', () => {
		const logits = Float32Array.of(0.7, -0.3, 1.2, 0.1, -0.9)
		const experts = logits.length
		const active = 3
		const route = computeExpertRoute(logits, experts, active, 1, true)
		let peak = Number.NEGATIVE_INFINITY
		for (let expert = 0; expert < experts; expert += 1) {
			peak = Math.max(peak, logits[expert] ?? 0)
		}
		const probabilities = new Float64Array(experts)
		let mass = 0
		for (let expert = 0; expert < experts; expert += 1) {
			const value = Math.exp((logits[expert] ?? 0) - peak)
			probabilities[expert] = value
			mass += value
		}
		for (let expert = 0; expert < experts; expert += 1) {
			probabilities[expert] = (probabilities[expert] ?? 0) / mass
		}
		const dWeights = Float64Array.of(0.4, -0.6, 0.25)
		const dLogits = new Float32Array(experts)
		backwardExpertRouter(dWeights, probabilities, route.indices, active, experts, 1, dLogits)
		const step = 1e-4
		for (let expert = 0; expert < experts; expert += 1) {
			const plus = logits.slice()
			const minus = logits.slice()
			plus[expert] = (plus[expert] ?? 0) + step
			minus[expert] = (minus[expert] ?? 0) - step
			const weightsPlus = computeExpertRoute(plus, experts, active, 1, true).weights
			const weightsMinus = computeExpertRoute(minus, experts, active, 1, true).weights
			let lossPlus = 0
			let lossMinus = 0
			for (let slot = 0; slot < active; slot += 1) {
				lossPlus += (dWeights[slot] ?? 0) * (weightsPlus[slot] ?? 0)
				lossMinus += (dWeights[slot] ?? 0) * (weightsMinus[slot] ?? 0)
			}
			const numeric = (lossPlus - lossMinus) / (2 * step)
			expect(Math.abs((dLogits[expert] ?? 0) - numeric)).toBeLessThan(1e-4)
		}
	})

	it('emits the shared attention prologue inside both emitAttend and emitAttendTile', () => {
		const prologue = emitAttendPrologue()
		expect(prologue).toStrictEqual([
			WASM_OPCODES.localGet,
			ATTEND_LOCALS.head,
			WASM_OPCODES.i32Const,
			2,
			WASM_OPCODES.i32Shl,
			WASM_OPCODES.localSet,
			ATTEND_LOCALS.width,
			WASM_OPCODES.localGet,
			ATTEND_LOCALS.span,
			WASM_OPCODES.i32Const,
			2,
			WASM_OPCODES.i32Shl,
			WASM_OPCODES.localSet,
			ATTEND_LOCALS.stride,
			WASM_OPCODES.localGet,
			ATTEND_LOCALS.bits,
			WASM_OPCODES.f32ReinterpretI32,
			WASM_OPCODES.localSet,
			ATTEND_LOCALS.scale,
			WASM_OPCODES.localGet,
			ATTEND_LOCALS.start,
			WASM_OPCODES.localSet,
			ATTEND_LOCALS.item,
		])
		expect(countSequence(emitAttend(true), prologue)).toBe(1)
		expect(countSequence(emitAttendTile(true), prologue)).toBe(1)
	})

	it('scales slices, adds scaled slices, and quantizes input rows to exact Q8_0 and Q8_K bytes', () => {
		const target = Float32Array.of(2, -4, 6, 8)
		scaleSlice(target, 1, 2, 0.5)
		expect(Array.from(target)).toStrictEqual([2, -2, 3, 8])

		const buffer = Float32Array.of(10, 20, 30, 40, 1, 2, 3, 4)
		addScaledSlice(buffer, 1, 4, 2, 0.25)
		expect(Array.from(buffer.subarray(0, 4))).toStrictEqual([10, 20.25, 30.5, 40])

		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const floats = new Float32Array(memory.buffer)
		for (let i = 0; i < 512; i += 1) floats[i] = ((i % 7) - 3) * 0.125
		const q8RowBytes = computeActivationBytes('Q8_0', 32)
		quantizeInputRows(memory, 'Q8_0', 0, 4096, 2, 32)
		const expectedQ8_0 = new Uint8Array(2 * q8RowBytes)
		expectedQ8_0.set(quantizeQ8_0Row(floats, 0, 32), 0)
		expectedQ8_0.set(quantizeQ8_0Row(floats, 32, 32), q8RowBytes)
		expect(Array.from(new Uint8Array(memory.buffer, 4096, 2 * q8RowBytes))).toStrictEqual(
			Array.from(expectedQ8_0),
		)

		const q8kRowBytes = computeActivationBytes('Q4_K', 256)
		quantizeInputRows(memory, 'Q4_K', 0, 8192, 2, 256)
		const expectedQ8_K = new Uint8Array(2 * q8kRowBytes)
		expectedQ8_K.set(quantizeQ8_KRow(floats, 0, 256), 0)
		expectedQ8_K.set(quantizeQ8_KRow(floats, 256, 256), q8kRowBytes)
		expect(Array.from(new Uint8Array(memory.buffer, 8192, 2 * q8kRowBytes))).toStrictEqual(
			Array.from(expectedQ8_K),
		)

		quantizeInputRows(memory, 'F32', 0, 12288, 2, 32)
		expect(new Uint8Array(memory.buffer, 12288, 2 * q8RowBytes).every((byte) => byte === 0)).toBe(
			true,
		)
	})

	it('adds scaled slices with a single-precision factor to the exact bits of addRows', () => {
		const factor = 0.22
		const targets = [1.5, -0.3, 0, 2.2, -4.1, 0.7, 100.25, -0.01]
		const sources = [3, -3, 0, 0.1, 1.7, 7.3, -2.5, 9]
		const length = targets.length
		const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const floats = new Float32Array(memory.buffer)
		floats.set(targets, 0)
		floats.set(sources, length)
		addRows(memory, 0, 4 * length, readFloatBits(factor), 0, length)
		const view = new Float32Array(2 * length)
		view.set(targets, 0)
		view.set(sources, length)
		addScaledSlice(view, 0, length, length, factor)
		expect(Array.from(new Int32Array(view.buffer, 0, length))).toStrictEqual(
			Array.from(new Int32Array(memory.buffer, 0, length)),
		)
	})

	it('compiles SIMD quantizeQ8_K to match quantizeQ8_KRow byte-for-byte on ties, zeros, subnormals, NaN, and mixed values', () => {
		const module = requireValue(compileKernel(false, false))
		const pages = 2
		const memory = new WebAssembly.Memory({
			initial: pages,
			maximum: pages,
		})
		const floats = new Float32Array(memory.buffer)
		const instance = new WebAssembly.Instance(module, {
			env: { memory, exp: Math.exp },
		})
		const quantize = readExport(instance, 'quantizeQ8_K')
		const rowBytes = computeActivationBytes('Q4_K', 256)
		const cases = [
			Float32Array.from({ length: 256 }, (_, i) => (i === 0 ? -5 : i === 1 ? 5 : (i % 5) - 2)),
			Float32Array.from({ length: 256 }, (_, i) =>
				i === 5 ? 5 : i === 6 ? -5 : i === 255 ? 5 : 0,
			),
			Float32Array.from({ length: 256 }, (_, i) => (i === 255 ? -7 : 0)),
			new Float32Array(256),
			new Float32Array(256).fill(1e-35),
			Float32Array.from({ length: 256 }, (_, i) => (i === 3 ? Number.NaN : Math.sin(i + 1) * 3.5)),
		]
		for (const [caseIndex, row] of cases.entries()) {
			floats.set(row, 0)
			const outOffset = 4096 + caseIndex * rowBytes
			quantize(0, outOffset, 256, 1)
			const actual = new Uint8Array(memory.buffer, outOffset, rowBytes)
			const expected = quantizeQ8_KRow(row, 0, 256)
			expect(Array.from(actual)).toStrictEqual(Array.from(expected))
		}
		expect(emitAdd().length).toBeGreaterThan(0)
	})

	it('matches forwardExperts and Kernel.experts across all six weight formats (0-ULP on quantized formats, < 1e-6 on F32 and BF16)', () => {
		const quantizedFormats: readonly WeightFormat[] = ['Q5_0', 'Q8_0', 'Q4_K', 'Q6_K']
		const formats: readonly WeightFormat[] = [...quantizedFormats, 'F32', 'BF16']
		const architecture: Architecture = {
			...QUANT_MOE_ARCHITECTURE,
			layers: 1,
			width: 256,
			moe: Object.freeze({ experts: 2, active: 2 }),
		}
		const layout = computeMemoryLayout(architecture, 2)
		const scratch = requireValue(layout.experts, 'moe scratch')
		const count = 2
		const module = requireValue(compileKernel(true, false))

		// Verify granitemoe attention scale bits through buildAttendArguments.
		const tinyMemory = new WebAssembly.Memory({ initial: 16, maximum: 16 })
		const tinyContext: ExecutorContext = {
			memory: tinyMemory,
			strict: true,
			architecture: TINY_MOE_ARCHITECTURE,
			limit: 8,
		}
		expect(
			buildAttendArguments(tinyContext, {
				layer: 0,
				count: 2,
				past: 0,
			})[11],
		).toBe(readFloatBits(0.0625))

		for (const [formatIndex, format] of formats.entries()) {
			const stride = computeTensorBytes({
				name: 'w',
				dimensions: [256, 256],
				format,
				offset: 0,
			})
			const matrixBytes = stride * 2
			const gateOffset = alignOffset(computeMemoryLength(architecture, 2) * 4, GGUF_ALIGNMENT)
			const upOffset = alignOffset(gateOffset + matrixBytes, GGUF_ALIGNMENT)
			const downOffset = alignOffset(upOffset + matrixBytes, GGUF_ALIGNMENT)
			const totalBytes = downOffset + matrixBytes
			const pages = Math.ceil(totalBytes / MEMORY_PAGE)
			const memory = new WebAssembly.Memory({
				initial: pages,
				maximum: pages,
			})
			const bytes = new Uint8Array(memory.buffer)
			const floats = new Float32Array(memory.buffer)
			const ints = new Int32Array(memory.buffer)

			for (const [matrixIndex, base] of [gateOffset, upOffset, downOffset].entries()) {
				const seed = formatIndex * 100 + matrixIndex * 17 + 5
				writeMoEFormatSlice(bytes, base, format, 2 * 256 * 256, seed)
			}

			for (let i = 0; i < count * 256; i += 1) {
				floats[layout.activations + layout.normed + i] = Math.fround(((i % 9) - 4) * 0.05)
			}
			ints[layout.activations + scratch.routes + 0] = 0
			ints[layout.activations + scratch.routes + 1] = 1
			ints[layout.activations + scratch.routes + 2] = 1
			ints[layout.activations + scratch.routes + 3] = 0

			const context: ExecutorContext = {
				memory,
				strict: true,
				architecture,
				limit: 2,
			}
			const command = {
				gate: {
					offset: gateOffset,
					stride,
					format,
					rows: 256,
					columns: 256,
					experts: 2,
				},
				up: {
					offset: upOffset,
					stride,
					format,
					rows: 256,
					columns: 256,
					experts: 2,
				},
				down: {
					offset: downOffset,
					stride,
					format,
					rows: 256,
					columns: 256,
					experts: 2,
				},
				input: layout.normed,
				routes: scratch.routes,
				scratch: scratch.scratch,
				output: scratch.output,
				dimension: 256,
				width: 256,
				active: 2,
				count,
			}
			const kernel = new Kernel({ ...context, module })
			kernel.quantize(command)
			const args = buildExpertArguments(context, command)
			forwardExperts(memory, true, args[0], 0, count * 2)
			const tsOutput = readRegion(
				memory,
				layout.activations + scratch.output,
				count * 2 * 256,
			).slice()
			expect(tsOutput.some((value) => value !== 0 && Number.isFinite(value))).toBe(true)

			floats.fill(
				0,
				layout.activations + scratch.output,
				layout.activations + scratch.output + count * 2 * 256,
			)
			kernel.experts(command, 0, count * 2)
			const wasmOutput = readRegion(memory, layout.activations + scratch.output, count * 2 * 256)
			expect(
				quantizedFormats.includes(format)
					? matchesBits(tsOutput, wasmOutput)
					: computeRelativeError(tsOutput, wasmOutput) < 1e-6,
			).toBe(true)
		}
	})

	it.each([true, false])(
		'matches Kernel.scatterExperts and scatterExpertRows bit-for-bit for strict=%s and refuses missing or out-of-bounds scatter fields',
		(strict) => {
			const module = requireValue(compileKernel(strict, false))
			for (const [count, active, dimension] of [
				[1, 8, 19],
				[3, 8, 32],
			] as const) {
				const architecture: Architecture = {
					...QUANT_MOE_ARCHITECTURE,
					layers: 1,
					dimension,
					width: 64,
					moe: Object.freeze({ experts: 8, active }),
				}
				const layout = computeMemoryLayout(architecture, count)
				const scratch = requireValue(layout.experts, 'moe scratch')
				const pages = Math.ceil((computeMemoryLength(architecture, count) * 4) / MEMORY_PAGE)
				const memory = new WebAssembly.Memory({
					initial: pages,
					maximum: pages,
				})
				const twin = new WebAssembly.Memory({
					initial: pages,
					maximum: pages,
				})
				const floats = new Float32Array(memory.buffer)
				for (let i = 0; i < count * active * dimension; i += 1) {
					floats[layout.activations + scratch.output + i] = Math.fround(Math.sin(i + 1) * 0.75)
				}
				for (let i = 0; i < count * active; i += 1) {
					floats[layout.activations + scratch.weights + i] = Math.fround(((i % 7) + 1) * 0.1)
				}
				new Uint8Array(twin.buffer).set(new Uint8Array(memory.buffer))
				const context: ExecutorContext = {
					memory,
					strict,
					architecture,
					limit: count,
					module,
				}
				const kernel = new Kernel(context)
				const gate = {
					offset: layout.weights,
					stride: 0,
					format: 'F32' as const,
					rows: 64,
					columns: dimension,
					experts: 8,
				}
				const command = {
					gate,
					up: gate,
					down: gate,
					input: layout.normed,
					routes: scratch.routes,
					scratch: scratch.scratch,
					output: scratch.output,
					weights: scratch.weights,
					target: layout.normed,
					dimension,
					width: 64,
					active,
					count,
				}
				kernel.scatterExperts(command, 0, count)
				scatterExpertRows(
					twin,
					strict,
					4 * (layout.activations + scratch.output),
					4 * (layout.activations + scratch.weights),
					4 * (layout.activations + layout.normed),
					dimension,
					active,
					0,
					count,
				)
				expect(
					matchesBits(
						readRegion(memory, layout.activations + layout.normed, count * dimension),
						readRegion(twin, layout.activations + layout.normed, count * dimension),
					),
				).toBe(true)
				const { weights: _w, ...missingWeights } = command
				expect(captureError(() => kernel.scatterExperts(missingWeights, 0, count))).toMatchObject({
					code: 'ARGUMENT',
				})
				expect(
					captureError(() =>
						buildExpertArguments(context, {
							...command,
							target: 100_000_000,
						}),
					),
				).toMatchObject({ code: 'ARGUMENT' })
			}
		},
	)

	it('encodes 3D expert tensors in compact section entries and reads 3D adapter and section GGUF files', async () => {
		const values = Float32Array.from({ length: 4 * 8 * 4 }, (_, i) => ((i % 11) - 5) * 0.05)
		const compact = encodeCompactTensor(values, 8, 4, 'F32', undefined, 4)
		expect(compact.experts).toBe(4)
		expect(compact.floats?.length).toBe(4 * 8 * 4)

		const down = Float32Array.from({ length: 4 * 2 * 32 }, (_, i) => ((i % 7) - 3) * 0.02)
		const up = Float32Array.from({ length: 4 * 16 * 2 }, (_, i) => ((i % 5) - 2) * 0.03)
		const downBytes = new Uint8Array(down.buffer)
		const upBytes = new Uint8Array(up.buffer)
		const upOffset = alignOffset(downBytes.byteLength, GGUF_ALIGNMENT)
		const adapterPayload = new Uint8Array(upOffset + upBytes.byteLength)
		adapterPayload.set(downBytes, 0)
		adapterPayload.set(upBytes, upOffset)
		const adapterGGUF = buildGGUF(
			new Map<string, GGUFValue>([
				['general.architecture', { encoding: 'string', value: 'granitemoe' }],
				['general.type', { encoding: 'string', value: 'adapter' }],
				['adapter.type', { encoding: 'string', value: 'lora' }],
				['adapter.lora.alpha', { encoding: 'float32', value: 4 }],
			]),
			[
				{
					name: 'blk.0.ffn_gate_exps.weight.lora_a',
					dimensions: [32, 2, 4],
					format: 'F32',
					offset: 0,
				},
				{
					name: 'blk.0.ffn_gate_exps.weight.lora_b',
					dimensions: [2, 16, 4],
					format: 'F32',
					offset: upOffset,
				},
			],
			adapterPayload,
		)
		const parsedAdapter = await readAdapter(new MemorySource(adapterGGUF))
		expect(parsedAdapter.family).toBe('granitemoe')
		expect(parsedAdapter.pairs[0]?.experts).toBe(4)
		expect(parsedAdapter.pairs[0]?.down.length).toBe(4 * 2 * 32)
		expect(parsedAdapter.pairs[0]?.up.length).toBe(4 * 16 * 2)

		const sectionValues = Float32Array.from({ length: 4 * 32 * 16 }, (_, i) => ((i % 9) - 4) * 0.01)
		const sectionGGUF = buildGGUF(
			new Map<string, GGUFValue>([
				['general.architecture', { encoding: 'string', value: 'granitemoe' }],
				['general.type', { encoding: 'string', value: 'patch' }],
				['orkestrel.patch.version', { encoding: 'uint32', value: 1 }],
			]),
			[
				{
					name: 'blk.1.ffn_down_exps.weight',
					dimensions: [16, 32, 4],
					format: 'F32',
					offset: 0,
				},
			],
			new Uint8Array(sectionValues.buffer),
		)
		const parsedSection = await readSection(new MemorySource(sectionGGUF))
		expect(parsedSection.family).toBe('granitemoe')
		expect(parsedSection.entries[0]?.experts).toBe(4)
		expect(parsedSection.entries[0]?.values.length).toBe(4 * 32 * 16)
	})
})

describe('DOM-free WebGPU helpers and constants', () => {
	it('reads device limits, resolves required limits and features, and exposes graphics constants', async () => {
		expect(FORWARD_CHUNK).toBe(320)
		expect(FORWARD_TAPER).toBe(4096)
		expect(BACKWARD_LIMITS.uniformCapacity).toBe(16_384)
		expect(BACKWARD_LIMITS.headLimit).toBe(512)
		expect(BACKWARD_LIMITS.scalarBytes).toBe(12)
		expect(BACKWARD_LIMITS.readoutCacheCap).toBe(128 * 1024 * 1024)
		const limits = readDeviceLimits({
			maxBufferSize: PASS_LIMITS.buffer,
			maxStorageBufferBindingSize: PASS_LIMITS.binding,
			maxStorageBuffersPerShaderStage: PASS_LIMITS.bindings,
			minStorageBufferOffsetAlignment: PASS_LIMITS.alignment,
			maxComputeWorkgroupsPerDimension: PASS_LIMITS.groups,
			maxComputeInvocationsPerWorkgroup: PASS_LIMITS.invocations,
			maxComputeWorkgroupStorageSize: PASS_LIMITS.storage,
		})
		expect(limits).toStrictEqual(PASS_LIMITS)
		expect(resolveRequiredLimits(limits, { binding: 4096 }).maxStorageBufferBindingSize).toBe(4096)
		const featureSet = new Set(['subgroups', 'shader-f16'])
		expect(resolveRequiredFeatures({ features: featureSet })).toStrictEqual([
			'subgroups',
			'shader-f16',
		])
		expect(resolveRequiredFeatures({ features: featureSet }, { f16: false })).toStrictEqual([
			'subgroups',
		])
		expect(readShaderFeatures({ features: featureSet }, true)).toStrictEqual({
			subgroups: true,
			f16: false,
		})
		expect(readShaderFeatures({ features: featureSet }, false)).toStrictEqual({
			subgroups: true,
			f16: true,
		})
		await expect(resolveGraphicsDevice({}, 'The graphics forward')).rejects.toMatchObject({
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
		const stop = new AbortController()
		stop.abort()
		await expect(
			resolveGraphicsDevice({}, 'The graphics forward', stop.signal),
		).rejects.toMatchObject({ code: 'ABORT' })

		// Borrowed device resolution safely handles missing navigator.gpu without throwing
		// and forwards explicit language overrides.
		const borrowed: GPUDevice = Object.create(null)
		expect(await resolveGraphicsDevice({ device: borrowed }, 'The graphics forward')).toStrictEqual(
			[borrowed, false, undefined],
		)
		expect(
			await resolveGraphicsDevice(
				{ device: borrowed, languages: ['subgroup_id'] },
				'The graphics forward',
			),
		).toStrictEqual([borrowed, false, ['subgroup_id']])
	})
})

describe('forward seam helpers', () => {
	it('projects an adapter and a section patch onto plain options holding fresh copies', () => {
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'ffn_gate')],
		})
		const patch = new Section({
			digest: 'b'.repeat(64),
			family: 'granitemoe',
			entries: [buildSectionEntry(TINY_ARCHITECTURE, 'output_norm')],
		})
		const adapterOptions = adapterToOptions(adapter)
		const patchOptions = sectionToOptions(patch)
		expect(new Adapter(adapterOptions).pairs).toStrictEqual(adapter.pairs)
		expect(adapterOptions.pairs[0]?.down).not.toBe(adapter.pairs[0]?.down)
		expect(new Section(patchOptions).entries).toStrictEqual(patch.entries)
		expect(patchOptions.entries[0]?.values).not.toBe(patch.entries[0]?.values)
	})

	it('collects each unshared buffer of a value once', () => {
		const shared = new Float32Array(4)
		const values = new Float32Array(new SharedArrayBuffer(16))
		const value = {
			logits: [shared, shared.subarray(1)],
			pages: [new Uint8Array(2)],
			values,
		}
		const buffers = collectBuffers(value)
		expect(buffers).toHaveLength(2)
		expect(buffers).toContain(shared.buffer)
		expect(buffers).not.toContain(values.buffer)
	})

	it('collects a buffer behind a long array', () => {
		const values = new Float32Array(1)
		const items: unknown[] = Array.from({ length: 600_000 }, (_, index) => index)
		items.push(values)
		expect(collectBuffers([items])).toStrictEqual([values.buffer])
	})

	it('packs the rows a batch appended and writes them back to other pages bit for bit', () => {
		const pages = [0, 1].map((id) => ({
			id,
			format: 'F32' as const,
			block: 2,
			stride: 4,
			buffer: Uint8Array.from({ length: 32 }, (_, index) => id * 32 + index).buffer,
		}))
		const targets = pages.map((page) => ({
			...page,
			buffer: new ArrayBuffer(32),
		}))
		const rows = extractBatchPageRows(pages, 2, 1, 2)
		applyBatchPageRows(targets, 2, 1, 2, rows)
		expect(extractBatchPageRows(targets, 2, 1, 2)).toStrictEqual(rows)
		expect(rows.byteLength).toBe(2 * 2 * 2 * 4)
	})

	it('reads cached spans, digests, and piece bytes from untrusted records', () => {
		const digest = 'c'.repeat(64)
		expect(computeCachedSpans(6, 6, 4)).toStrictEqual([
			[1, 2, 4],
			[2, 0, 4],
		])
		expect(computeCachedSpans(0, 0, 4)).toStrictEqual([])
		expect(
			extractCachedDigests({ key: 'a', size: 4, piece: 4, digests: [digest] }, 4, 4),
		).toStrictEqual([digest])
		expect(extractCachedDigests({ key: 'a', size: 4, piece: 2, digests: [digest] }, 4, 4)).toBe(
			undefined,
		)
		expect(extractPieceBytes({ key: 'a', index: 0, bytes: Uint8Array.of(1, 2) }, 2)).toStrictEqual(
			Uint8Array.of(1, 2),
		)
		expect(extractPieceBytes({ key: 'a', index: 0, bytes: Uint8Array.of(1, 2) }, 3)).toBe(undefined)
		expect(extractPieceBytes(undefined, 2)).toBe(undefined)
	})
})

describe('fusePasses', () => {
	const state = { buffer: 0, offset: 0, size: 65_536 }
	const gain = { buffer: 1, offset: 0, size: 1024 }
	const weights = { buffer: 1, offset: 0, size: 8192 }
	const scales = { buffer: 1, offset: 4096, size: 1024 }

	it.for([true, false])(
		'keeps expertBucket and the tile32 expert and expertGate passes unfused and unchanged with strict %s',
		(strict) => {
			expect(fusePasses(TILE_PASSES, { limits: PASS_LIMITS, strict })).toStrictEqual(TILE_PASSES)
			expect(
				fusePasses(FUSABLE_PASSES, { limits: PASS_LIMITS, strict }).map((pass) => pass.program),
			).toStrictEqual(['expertBucket', 'expertGate', 'expertGate'])
		},
	)

	it('fuses factor + add + normalize into addNorm when strict is true or false, and skips mismatched factor writes', () => {
		const raw: PassDispatch[] = [
			{
				program: 'factor',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [128, 64, 128, 64, 1, 64, 0x3e6147ae],
			},
			{
				program: 'add',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 128, 64],
			},
			{
				program: 'normalize',
				bindings: [state, gain],
				groups: [1, 1, 1],
				parameters: [0, 64, 64, 128, 64, 64, 1, 1, 64, 16, 0x3727c5ac],
			},
		]
		const fused = fusePasses(raw, { limits: PASS_LIMITS, strict: true })
		expect(fused).toHaveLength(1)
		expect(fused[0]?.program).toBe('addNorm')
		expect(fused[0]?.parameters[7]).toBe(0x3e6147ae)
		expect(fused[0]?.parameters[8]).toBe(1)

		// When factor writes elsewhere than normalize destination, factor is preserved and add + normalize fuse.
		const unaliased: PassDispatch[] = [
			{
				program: 'factor',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [128, 64, 128, 64, 1, 64, 0x3e6147ae],
			},
			{
				program: 'add',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 128, 64],
			},
			{
				program: 'normalize',
				bindings: [state, gain],
				groups: [1, 1, 1],
				parameters: [0, 64, 64, 256, 64, 64, 1, 1, 64, 16, 0x3727c5ac],
			},
		]
		const partial = fusePasses(unaliased, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(partial.map((pass) => pass.program)).toStrictEqual(['factor', 'addNorm'])
	})

	it('fuses rotate(Q) + rotate(K) + copy(K) + copy(V) into ropeCache and leaves inverse mode alone', () => {
		const table = { buffer: 1, offset: 0, size: 4096 }
		const passes: PassDispatch[] = [
			{
				program: 'rotate',
				bindings: [state, table],
				groups: [1, 1, 1],
				parameters: [100, 256, 4, 32, 16, 0, 5, 1, 0],
			},
			{
				program: 'rotate',
				bindings: [state, table],
				groups: [1, 1, 1],
				parameters: [228, 256, 2, 32, 16, 0, 5, 1, 0],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [228, 256, 1000, 64, 1, 64],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [292, 256, 2000, 64, 1, 64],
			},
		]
		const fused = fusePasses(passes, { limits: PASS_LIMITS, strict: true })
		expect(fused).toHaveLength(1)
		expect(fused[0]?.program).toBe('ropeCache')
		expect(fused[0]?.parameters[13]).toBe(1000)
		expect(fused[0]?.parameters[14]).toBe(2000)

		const firstPass = passes[0]
		const inverseFirst =
			firstPass === undefined
				? []
				: [
						{
							...firstPass,
							parameters: [...firstPass.parameters, 1],
						},
						...passes.slice(1),
					]
		expect(fusePasses(inverseFirst, { limits: PASS_LIMITS, strict: true })).toHaveLength(4)

		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const slotCopyPasses = passes.map((pass) =>
			pass.program === 'copy' ? { ...pass, bindings: [...pass.bindings, slotCache] } : pass,
		)
		const slotFused = fusePasses(slotCopyPasses, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(slotFused).toHaveLength(1)
		expect(resolvePassProgram(requireValue(slotFused[0]))).toStrictEqual({
			program: 'ropeCache',
			entry: 'slot',
		})
		expect(slotFused[0]?.bindings).toStrictEqual([state, table, slotCache])
		expect(slotFused[0]?.parameters).toStrictEqual(fused[0]?.parameters)

		// With split state and cache buffers (`kCache !== undefined`), `copy` dst offsets may match
		// state `kBase` / `cVSrc` (`0`-based cache slice offsets) and still fuse into `ropeCache.slot`
		const sameOffsetSlotPasses = slotCopyPasses.map((pass, at) => {
			if (at === 2) {
				const params = [...pass.parameters]
				params[2] = 228
				return { ...pass, parameters: params }
			}
			if (at === 3) {
				const params = [...pass.parameters]
				params[2] = 292
				return { ...pass, parameters: params }
			}
			return pass
		})
		const sameOffsetStateOnly = sameOffsetSlotPasses.map((pass) =>
			pass.program === 'copy' ? { ...pass, bindings: [state] } : pass,
		)
		expect(
			fusePasses(sameOffsetStateOnly, {
				limits: PASS_LIMITS,
				strict: true,
			}),
		).toHaveLength(4)
		const sameOffsetSlotFused = fusePasses(sameOffsetSlotPasses, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(sameOffsetSlotFused).toHaveLength(1)
		expect(resolvePassProgram(requireValue(sameOffsetSlotFused[0]))).toStrictEqual({
			program: 'ropeCache',
			entry: 'slot',
		})
		expect(sameOffsetSlotFused[0]?.bindings).toStrictEqual([state, table, slotCache])
		expect(sameOffsetSlotFused[0]?.parameters[13]).toBe(228)
		expect(sameOffsetSlotFused[0]?.parameters[14]).toBe(292)

		const mismatchedCache = slotCopyPasses.map((pass, at) =>
			at === 3 ? { ...pass, bindings: [state, { ...slotCache, offset: 256 }] } : pass,
		)
		expect(
			fusePasses(mismatchedCache, {
				limits: PASS_LIMITS,
				strict: true,
			}).map((pass) => pass.program),
		).toStrictEqual(['rotate', 'rotate', 'copy', 'copy'])
		const mixedBindings = passes.map((pass, at) =>
			at === 3 ? { ...pass, bindings: [state, slotCache] } : pass,
		)
		expect(
			fusePasses(mixedBindings, {
				limits: PASS_LIMITS,
				strict: true,
			}).map((pass) => pass.program),
		).toStrictEqual(['rotate', 'rotate', 'copy', 'copy'])
		const batchedCopies = slotCopyPasses.map((pass) =>
			pass.program === 'copy' ? { ...pass, parameters: [...pass.parameters, 1] } : pass,
		)
		expect(
			fusePasses(batchedCopies, {
				limits: PASS_LIMITS,
				strict: true,
			}).map((pass) => pass.program),
		).toStrictEqual(['rotate', 'rotate', 'copy', 'copy'])
	})

	it('fuses delta unit + sigmoid + decay into deltaPrep and normalize + copy + gate into deltaGateNorm', () => {
		const biases = { buffer: 1, offset: 0, size: 256 }
		const factors = { buffer: 1, offset: 256, size: 256 }
		const prep: PassDispatch[] = [
			{
				program: 'unit',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [100, 512, 4, 64, 1, 0x3727c5ac],
			},
			{
				program: 'sigmoid',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [400, 512, 8, 0, 400, 512, 1, 8],
			},
			{
				program: 'decay',
				bindings: [state, biases, factors],
				groups: [1, 1, 1],
				parameters: [408, 512, 8, 1, 0, 64],
			},
		]
		const prepFused = fusePasses(prep, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(prepFused.map((pass) => pass.program)).toStrictEqual(['deltaPrep'])

		const gateNorm: PassDispatch[] = [
			{
				program: 'normalize',
				bindings: [state, gain],
				groups: [1, 1, 1],
				parameters: [628, 256, 64, 628, 256, 64, 1, 2, 64, 0, 0x3727c5ac],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [300, 512, 500, 256, 1, 128],
			},
			{
				program: 'gate',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [500, 900, 128, 1],
			},
		]
		const gnFused = fusePasses(gateNorm, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(gnFused.map((pass) => pass.program)).toStrictEqual(['deltaGateNorm'])

		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const slotGateNorm = gateNorm.map((pass) =>
			pass.program === 'copy' ? { ...pass, bindings: [...pass.bindings, slotCache] } : pass,
		)
		expect(
			fusePasses(slotGateNorm, { limits: PASS_LIMITS, strict: true }).map((pass) => pass.program),
		).toStrictEqual(['normalize', 'copy', 'gate'])
	})

	it('fuses multiply(Gate+Up) + gate, expert(Gate+Up) + gate, and routes by strictness and BF16 alignment', () => {
		const mlpGate: PassDispatch[] = [
			{
				program: 'multiply',
				format: 'Q4_K',
				bindings: [state, weights],
				groups: [16, 1, 1],
				parameters: [0, 0, 128, 256, 100, 500, 128, 1],
			},
			{
				program: 'gate',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [500, 800, 64, 1],
			},
		]
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(mlpGate, {
						limits: PASS_LIMITS,
						strict: true,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'multiply',
			format: 'Q4_K',
			entry: 'gate',
		})
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(mlpGate, {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'multiply',
			format: 'Q4_K',
			entry: 'gateFast',
		})

		// Unaligned BF16 stays on safe non-fast entry even when strict is false.
		const unalignedBF16: PassDispatch = {
			program: 'multiply',
			format: 'BF16',
			bindings: [state, weights],
			groups: [8, 1, 1],
			parameters: [2, 0, 64, 128, 100, 500, 64, 1],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([unalignedBF16], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'multiply',
			format: 'BF16',
			entry: 'decode',
		})

		const expertGatePasses: PassDispatch[] = [
			{
				program: 'expert',
				format: 'Q8_0',
				bindings: [state, weights, scales],
				groups: [8, 1, 1],
				parameters: [0, 2048, 4096, 4096, 8, 64, 128, 10, 100, 128, 2, 500, 128, 2, 0, 0],
			},
			{
				program: 'expert',
				format: 'Q8_0',
				bindings: [state, weights, scales],
				groups: [8, 1, 1],
				parameters: [0, 2048, 4096, 4096, 8, 64, 128, 10, 100, 128, 2, 564, 128, 2, 0, 0],
			},
			{
				program: 'gate',
				bindings: [state],
				groups: [2, 1, 1],
				parameters: [500, 900, 64, 2],
			},
		]
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(expertGatePasses, {
						limits: PASS_LIMITS,
						strict: true,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'expertGate',
			format: 'Q8_0',
			entry: 'main',
		})
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(expertGatePasses, {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'expertGate',
			format: 'Q8_0',
			entry: 'fast',
		})

		const routePair: PassDispatch[] = [
			{
				program: 'route',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 32, 64, 128, 1, 32, 8, 256, 258, 0, 0, 0, 0],
			},
			{
				program: 'route',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 32, 64, 128, 1, 32, 8, 256, 258, 0, 0, 0, 1],
			},
		]
		const routerWithPair: PassDispatch[] = [
			{
				program: 'multiply',
				format: 'F32',
				bindings: [state, weights],
				groups: [4, 1, 1],
				parameters: [0, 0, 32, 64, 32, 0, 32, 1],
			},
			...routePair,
		]
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(routerWithPair, {
						limits: PASS_LIMITS,
						strict: true,
					})[1],
				),
			),
		).toStrictEqual({ program: 'route', entry: 'combined' })
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses(routerWithPair, {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'routeFused', entry: 'main' })

		// F32, BF16, Q8_0, Q4_K, and Q6_K batched decode promote multiply and multiply+gate up to count <= 16 in fast mode only.
		for (const format of ['F32', 'BF16', 'Q8_0', 'Q4_K', 'Q6_K'] as const) {
			for (const count of [4, 8, 16]) {
				const batchMult: PassDispatch = {
					program: 'multiply',
					format,
					bindings: [state, weights, ...(format === 'Q8_0' ? [scales] : [])],
					groups: [4, 1, 1],
					parameters: [0, 0, 128, 256, 100, 500, 128, count],
				}
				const strictMult = requireValue(
					fusePasses([batchMult], {
						limits: PASS_LIMITS,
						strict: true,
					})[0],
				)
				expect(resolvePassProgram(strictMult)).toStrictEqual({
					program: 'multiply',
					format,
					entry: 'tile32',
				})
				const fastMult = requireValue(
					fusePasses([batchMult], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				)
				expect(resolvePassProgram(fastMult)).toStrictEqual({
					program: 'multiply',
					format,
					entry: 'fast',
				})
				expect(fastMult.groups).toStrictEqual([16, 1, 1])

				const batchGate: PassDispatch[] = [
					{
						program: 'multiply',
						format,
						bindings: [state, weights, ...(format === 'Q8_0' ? [scales] : [])],
						groups: [4, 1, 1],
						parameters: [0, 0, 128, 256, 100, 500, 128, count],
					},
					{
						program: 'gate',
						bindings: [state],
						groups: [count, 1, 1],
						parameters: [500, 1800, 64, count],
					},
				]
				expect(
					resolvePassProgram(
						requireValue(
							fusePasses(batchGate, {
								limits: PASS_LIMITS,
								strict: true,
							})[0],
						),
					),
				).toStrictEqual({
					program: 'multiply',
					format,
					entry: 'tile32',
				})
				const fastGate = requireValue(
					fusePasses(batchGate, {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				)
				expect(resolvePassProgram(fastGate)).toStrictEqual({
					program: 'multiply',
					format,
					entry: 'gateFast',
				})
				expect(fastGate.groups).toStrictEqual([8, 1, 1])
			}

			const batchOver: PassDispatch = {
				program: 'multiply',
				format,
				bindings: [state, weights, ...(format === 'Q8_0' ? [scales] : [])],
				groups: [4, 1, 1],
				parameters: [0, 0, 128, 256, 100, 500, 128, 17],
			}
			expect(
				resolvePassProgram(
					requireValue(
						fusePasses([batchOver], {
							limits: PASS_LIMITS,
							strict: false,
						})[0],
					),
				),
			).toStrictEqual({ program: 'multiply', format, entry: 'tile32' })
		}

		// F32 accepts any column count (including odd columns = 5) at 4-byte aligned offsets.
		const oddColF32: PassDispatch = {
			program: 'multiply',
			format: 'F32',
			bindings: [state, weights],
			groups: [1, 1, 1],
			parameters: [0, 0, 16, 5, 100, 500, 16, 5],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([oddColF32], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'multiply', format: 'F32', entry: 'fast' })

		// Unaligned F32 offsets stay off fast entries.
		const unalignedF32: PassDispatch = {
			program: 'multiply',
			format: 'F32',
			bindings: [state, weights],
			groups: [1, 1, 1],
			parameters: [2, 0, 16, 8, 100, 500, 16, 4],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([unalignedF32], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({
			program: 'multiply',
			format: 'F32',
			entry: 'tile32',
		})

		// BF16 accepts any even column count (cols & 1 === 0), including cols % 4 === 2.
		const oddPairBf16: PassDispatch = {
			program: 'multiply',
			format: 'BF16',
			bindings: [state, weights],
			groups: [1, 1, 1],
			parameters: [0, 0, 16, 6, 100, 500, 16, 5],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([oddPairBf16], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'multiply', format: 'BF16', entry: 'fast' })

		// Unaligned offsets, unaligned expert spans, or invalid block column counts stay off fast entries.
		const unalignedCases: ReadonlyArray<{
			readonly passes: readonly PassDispatch[]
			readonly expected: ReturnType<typeof resolvePassProgram>
		}> = [
			{
				passes: [
					{
						program: 'multiply',
						format: 'Q8_0',
						bindings: [state, weights, scales],
						groups: [8, 1, 1],
						parameters: [2, 0, 64, 128, 100, 500, 64, 1],
					},
				],
				expected: {
					program: 'multiply',
					format: 'Q8_0',
					entry: 'decode',
				},
			},
			{
				passes: [
					{
						program: 'multiply',
						format: 'Q8_0',
						bindings: [state, weights, scales],
						groups: [4, 1, 1],
						parameters: [0, 1, 128, 256, 100, 500, 128, 8],
					},
				],
				expected: {
					program: 'multiply',
					format: 'Q8_0',
					entry: 'tile32',
				},
			},
			{
				passes: [
					{
						program: 'multiply',
						format: 'Q4_K',
						bindings: [state, weights],
						groups: [8, 1, 1],
						parameters: [2, 0, 64, 256, 100, 500, 64, 1],
					},
				],
				expected: {
					program: 'multiply',
					format: 'Q4_K',
					entry: 'decode',
				},
			},
			{
				passes: [
					{
						program: 'multiply',
						format: 'Q6_K',
						bindings: [state, weights],
						groups: [8, 1, 1],
						parameters: [1, 0, 64, 256, 100, 500, 64, 1],
					},
				],
				expected: {
					program: 'multiply',
					format: 'Q6_K',
					entry: 'decode',
				},
			},
			{
				passes: [
					{
						program: 'expert',
						format: 'Q8_0',
						bindings: [state, weights, scales],
						groups: [8, 1, 1],
						parameters: [0, 0, 34, 2, 8, 64, 128, 10, 100, 128, 2, 500, 128, 2, 0, 0],
					},
				],
				expected: { program: 'expert', format: 'Q8_0', entry: 'main' },
			},
			{
				passes: [
					{
						program: 'expert',
						format: 'Q8_0',
						bindings: [state, weights, scales],
						groups: [8, 1, 1],
						parameters: [0, 0, 4096, 4096, 8, 64, 128, 10, 100, 128, 2, 500, 128, 2, 0, 0],
					},
					{
						program: 'expert',
						format: 'Q8_0',
						bindings: [state, weights, scales],
						groups: [8, 1, 1],
						parameters: [0, 0, 4098, 4096, 8, 64, 128, 10, 100, 128, 2, 564, 128, 2, 0, 0],
					},
					{
						program: 'gate',
						bindings: [state],
						groups: [2, 1, 1],
						parameters: [500, 900, 64, 2],
					},
				],
				expected: {
					program: 'expertGate',
					format: 'Q8_0',
					entry: 'main',
				},
			},
		]
		for (const item of unalignedCases) {
			expect(
				resolvePassProgram(
					requireValue(
						fusePasses(item.passes, {
							limits: PASS_LIMITS,
							strict: false,
						})[0],
					),
				),
			).toStrictEqual(item.expected)
		}
	})

	it('never fuses copy.slots passes into ropeCache or deltaGateNorm, with two bindings or one', () => {
		const table = { buffer: 1, offset: 0, size: 4096 }
		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const bindingSets = [[state], [state, slotCache]]
		for (const bindings of bindingSets) {
			const rope: PassDispatch[] = [
				{
					program: 'rotate',
					bindings: [state, table],
					groups: [1, 1, 1],
					parameters: [100, 256, 4, 32, 16, 0, 5, 1, 0],
				},
				{
					program: 'rotate',
					bindings: [state, table],
					groups: [1, 1, 1],
					parameters: [228, 256, 2, 32, 16, 0, 5, 1, 0],
				},
				{
					program: 'copy',
					bindings,
					groups: [1, 1, 1],
					parameters: [228, 256, 1000, 64, 1, 64, 1],
				},
				{
					program: 'copy',
					bindings,
					groups: [1, 1, 1],
					parameters: [292, 256, 2000, 64, 1, 64, 1],
				},
			]
			const gateNorm: PassDispatch[] = [
				{
					program: 'normalize',
					bindings: [state, gain],
					groups: [1, 1, 1],
					parameters: [628, 256, 64, 628, 256, 64, 1, 2, 64, 0, 0x3727c5ac],
				},
				{
					program: 'copy',
					bindings,
					groups: [1, 1, 1],
					parameters: [300, 512, 500, 256, 1, 128, 1],
				},
				{
					program: 'gate',
					bindings: [state],
					groups: [1, 1, 1],
					parameters: [500, 900, 128, 1],
				},
			]
			for (const strict of [true, false]) {
				expect(
					fusePasses(rope, { limits: PASS_LIMITS, strict }).map((pass) => pass.program),
				).toStrictEqual(['rotate', 'rotate', 'copy', 'copy'])
				expect(
					fusePasses(gateNorm, { limits: PASS_LIMITS, strict }).map((pass) => pass.program),
				).toStrictEqual(['normalize', 'copy', 'gate'])
			}
		}
	})

	it('still fuses single-binding copy passes whose trailing slots word is 0 into ropeCache and deltaGateNorm', () => {
		const table = { buffer: 1, offset: 0, size: 4096 }
		const rope: PassDispatch[] = [
			{
				program: 'rotate',
				bindings: [state, table],
				groups: [1, 1, 1],
				parameters: [100, 256, 4, 32, 16, 0, 5, 1, 0],
			},
			{
				program: 'rotate',
				bindings: [state, table],
				groups: [1, 1, 1],
				parameters: [228, 256, 2, 32, 16, 0, 5, 1, 0],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [228, 256, 1000, 64, 1, 64, 0],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [292, 256, 2000, 64, 1, 64, 0],
			},
		]
		expect(
			fusePasses(rope, { limits: PASS_LIMITS, strict: true }).map((pass) => pass.program),
		).toStrictEqual(['ropeCache'])
		const gateNorm: PassDispatch[] = [
			{
				program: 'normalize',
				bindings: [state, gain],
				groups: [1, 1, 1],
				parameters: [628, 256, 64, 628, 256, 64, 1, 2, 64, 0, 0x3727c5ac],
			},
			{
				program: 'copy',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [300, 512, 500, 256, 1, 128, 0],
			},
			{
				program: 'gate',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [500, 900, 128, 1],
			},
		]
		expect(
			fusePasses(gateNorm, { limits: PASS_LIMITS, strict: true }).map((pass) => pass.program),
		).toStrictEqual(['deltaGateNorm'])
	})

	it('keeps attend.slots under strict true, promotes it to attend.slotsFast under strict false, and keeps attend.slotsFast', () => {
		const base = [0, 64, 64, 128, 192, 256, 512, 64, 1, 9, 2, 2, 64, 1]
		const slots: PassDispatch = {
			program: 'attend',
			bindings: [state],
			groups: [1, 1, 1],
			parameters: [...base, 0, 1],
		}
		const strictSlots = requireValue(fusePasses([slots], { limits: PASS_LIMITS, strict: true })[0])
		expect(resolvePassProgram(strictSlots)).toStrictEqual({
			program: 'attend',
			entry: 'slots',
		})
		expect(strictSlots.parameters).toStrictEqual([...base, 0, 1])
		expect(strictSlots.groups).toStrictEqual([1, 1, 1])
		const looseSlots = requireValue(fusePasses([slots], { limits: PASS_LIMITS, strict: false })[0])
		expect(resolvePassProgram(looseSlots)).toStrictEqual({
			program: 'attend',
			entry: 'slotsFast',
		})
		expect(looseSlots.parameters).toStrictEqual([...base, 1, 1])
		expect(looseSlots.groups).toStrictEqual([9, 1, 1])
		const gqaPass: PassDispatch = {
			program: 'attend',
			bindings: [state],
			groups: [32, 1, 1],
			parameters: [0, 64, 64, 128, 192, 256, 512, 64, 1, 9, 8, 4, 64, 1],
		}
		const gqaFused = requireValue(fusePasses([gqaPass], { limits: PASS_LIMITS, strict: false })[0])
		expect(gqaFused.groups).toStrictEqual([18, 1, 1])
		expect(resolvePassProgram(gqaFused)).toStrictEqual({
			program: 'attend',
			entry: 'fast',
		})
		const slotsFast: PassDispatch = {
			...slots,
			parameters: [...base, 1, 1],
		}
		for (const strict of [true, false]) {
			const kept = requireValue(fusePasses([slotsFast], { limits: PASS_LIMITS, strict })[0])
			expect(resolvePassProgram(kept)).toStrictEqual({
				program: 'attend',
				entry: 'slotsFast',
			})
			expect(kept.parameters).toStrictEqual([...base, 1, 1])
		}
		const decodeBase = [0, 64, 64, 128, 192, 256, 512, 64, 1, 4, 8, 4, 128, 1]
		for (const [mode, entry] of [
			[1, 'slotsDecode'],
			[2, 'slotsF16Decode'],
		] as const) {
			for (const initialVariant of [0, 1]) {
				const pass: PassDispatch = {
					program: 'attend',
					bindings: [state, { buffer: 2, offset: 0, size: 65_536 }],
					groups: [8, 1, 1],
					parameters: [...decodeBase, initialVariant, mode],
				}
				const keptStrict = requireValue(
					fusePasses([pass], {
						limits: PASS_LIMITS,
						strict: true,
					})[0],
				)
				expect(resolvePassProgram(keptStrict)).toStrictEqual({
					program: 'attend',
					entry: mode === 2 ? 'slotsF16Fast' : initialVariant === 1 ? 'slotsFast' : 'slots',
				})
				const promoted = requireValue(
					fusePasses([pass], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				)
				expect(resolvePassProgram(promoted)).toStrictEqual({
					program: 'attend',
					entry,
				})
				expect(promoted.groups).toStrictEqual([32, 1, 1])
				expect(promoted.parameters).toStrictEqual([...decodeBase, 2, mode])
			}
		}
		const oddF16: PassDispatch = {
			program: 'attend',
			bindings: [state, { buffer: 2, offset: 0, size: 65_536 }],
			groups: [8, 1, 1],
			parameters: [0, 64, 64, 128, 192, 256, 512, 64, 1, 4, 8, 4, 65, 1, 1, 2],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([oddF16], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'attend', entry: 'slotsF16Fast' })
	})

	it('promotes 14-word and 15-word attend.main and attend.slot passes to fast and slotFast under strict false', () => {
		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const baseFast = [0, 64, 64, 128, 192, 256, 512, 64, 1, 9, 2, 2, 64, 1]
		const baseSlot = [0, 64, 64, 128, 192, 256, 512, 64, 1, 9, 2, 2, 64, 1]
		const cases = [
			{
				bindings: [state],
				base: baseFast,
				parameters: baseFast,
				entry: 'fast',
			},
			{
				bindings: [state],
				base: baseFast,
				parameters: [...baseFast, 0],
				entry: 'fast',
			},
			{
				bindings: [state, slotCache],
				base: baseSlot,
				parameters: baseSlot,
				entry: 'slotFast',
			},
			{
				bindings: [state, slotCache],
				base: baseSlot,
				parameters: [...baseSlot, 0],
				entry: 'slotFast',
			},
		]
		for (const item of cases) {
			const pass: PassDispatch = {
				program: 'attend',
				bindings: item.bindings,
				groups: [1, 1, 1],
				parameters: item.parameters,
			}
			const strictPass = requireValue(fusePasses([pass], { limits: PASS_LIMITS, strict: true })[0])
			expect(strictPass.parameters).toStrictEqual(item.parameters)
			const promoted = requireValue(fusePasses([pass], { limits: PASS_LIMITS, strict: false })[0])
			expect(promoted.parameters).toStrictEqual([...item.base, 1])
			expect(resolvePassProgram(promoted)).toStrictEqual({
				program: 'attend',
				entry: item.entry,
			})
		}
	})

	it('promotes eligible short-window non-slot attend passes to attend.decode under strict false', () => {
		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const decodePass: PassDispatch = {
			program: 'attend',
			bindings: [state],
			groups: [1, 1, 1],
			parameters: [0, 64, 64, 128, 192, 256, 512, 64, 1, 4, 8, 4, 128, 1],
		}
		const strictKept = requireValue(
			fusePasses([decodePass], { limits: PASS_LIMITS, strict: true })[0],
		)
		expect(resolvePassProgram(strictKept)).toStrictEqual({
			program: 'attend',
			entry: 'main',
		})
		const promoted = requireValue(
			fusePasses([decodePass], { limits: PASS_LIMITS, strict: false })[0],
		)
		expect(resolvePassProgram(promoted)).toStrictEqual({
			program: 'attend',
			entry: 'decode',
		})
		expect(promoted.groups).toStrictEqual([32, 1, 1])
		expect(promoted.parameters).toStrictEqual([...decodePass.parameters, 2])

		const trailingZero = requireValue(
			fusePasses(
				[
					{
						...decodePass,
						parameters: [...decodePass.parameters, 0, 0],
					},
				],
				{
					limits: PASS_LIMITS,
					strict: false,
				},
			)[0],
		)
		expect(resolvePassProgram(trailingZero)).toStrictEqual({
			program: 'attend',
			entry: 'decode',
		})
		expect(trailingZero.parameters).toStrictEqual([...decodePass.parameters, 2])

		const wideHead = requireValue(
			fusePasses(
				[
					{
						...decodePass,
						parameters: [0, 64, 64, 128, 192, 256, 512, 64, 1, 2, 8, 4, 320, 1],
					},
				],
				{ limits: PASS_LIMITS, strict: false },
			)[0],
		)
		expect(resolvePassProgram(wideHead)).toStrictEqual({
			program: 'attend',
			entry: 'fast',
		})

		const slotted = requireValue(
			fusePasses([{ ...decodePass, bindings: [state, slotCache] }], {
				limits: PASS_LIMITS,
				strict: false,
			})[0],
		)
		expect(resolvePassProgram(slotted)).toStrictEqual({
			program: 'attend',
			entry: 'slotDecode',
		})
		expect(slotted.parameters).toStrictEqual([...decodePass.parameters, 2])
		expect(slotted.bindings).toStrictEqual([state, slotCache])
		expect(slotted.groups).toStrictEqual([32, 1, 1])

		const slottedWide = requireValue(
			fusePasses(
				[
					{
						...decodePass,
						bindings: [state, slotCache],
						parameters: [0, 64, 64, 128, 192, 256, 512, 64, 1, 9, 8, 4, 128, 1],
					},
				],
				{ limits: PASS_LIMITS, strict: false },
			)[0],
		)
		expect(resolvePassProgram(slottedWide)).toStrictEqual({
			program: 'attend',
			entry: 'slotFast',
		})
		const slottedStrict = requireValue(
			fusePasses([{ ...decodePass, bindings: [state, slotCache] }], {
				limits: PASS_LIMITS,
				strict: true,
			})[0],
		)
		expect(resolvePassProgram(slottedStrict)).toStrictEqual({
			program: 'attend',
			entry: 'slot',
		})
	})

	it('promotes eligible addNorm passes to fast when non-strict and width divides by 4, keeping strict and unaligned widths on main', () => {
		const raw: PassDispatch[] = [
			{
				program: 'add',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 128, 64],
			},
			{
				program: 'normalize',
				bindings: [state, gain],
				groups: [1, 1, 1],
				parameters: [0, 64, 64, 128, 64, 64, 1, 1, 64, 16, 0x3727c5ac],
			},
		]
		const fastFused = fusePasses(raw, {
			limits: PASS_LIMITS,
			strict: false,
		})
		expect(resolvePassProgram(requireValue(fastFused[0]))).toStrictEqual({
			program: 'addNorm',
			entry: 'fast',
		})
		const strictFused = fusePasses(raw, {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(resolvePassProgram(requireValue(strictFused[0]))).toStrictEqual({
			program: 'addNorm',
			entry: 'main',
		})
		const oddStandalone: PassDispatch = {
			program: 'addNorm',
			bindings: [state, gain],
			groups: [1, 1, 1],
			parameters: [0, 128, 256, 1, 66, 16, 0x3727c5ac, 0, 0],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([oddStandalone], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'addNorm', entry: 'main' })
		const evenStandalone: PassDispatch = {
			...oddStandalone,
			parameters: [0, 128, 256, 1, 64, 16, 0x3727c5ac, 0, 0],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([evenStandalone], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'addNorm', entry: 'fast' })
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([evenStandalone], {
						limits: PASS_LIMITS,
						strict: true,
					})[0],
				),
			),
		).toStrictEqual({ program: 'addNorm', entry: 'main' })
	})

	it('promotes lora.project to projectFast when non-strict and columns divide by 4, leaving parameters[0] and accumulate untouched', () => {
		const adapter = { buffer: 2, offset: 0, size: 4096 }
		const proj: PassDispatch = {
			program: 'lora',
			bindings: [state, adapter],
			groups: [16, 1, 1],
			parameters: [0, 0, 1024, 64, 128, 256, 128, 16, 2, 0],
		}
		const acc: PassDispatch = {
			program: 'lora',
			bindings: [state, adapter],
			groups: [8, 1, 1],
			parameters: [1, 2048, 1024, 64, 256, 256, 128, 16, 2, 0x3f800000],
		}
		const oddProj: PassDispatch = {
			...proj,
			parameters: [0, 0, 1024, 64, 130, 256, 130, 16, 2, 0],
		}
		const fastOut = fusePasses([proj, acc], {
			limits: PASS_LIMITS,
			strict: false,
		})
		const fastProj = requireValue(fastOut[0])
		const fastAcc = requireValue(fastOut[1])
		expect(fastProj.parameters[0]).toBe(0)
		expect(fastProj.parameters[10]).toBe(1)
		expect(fastProj.groups).toStrictEqual([4, 1, 1])
		expect(resolvePassProgram(fastProj)).toStrictEqual({
			program: 'lora',
			entry: 'projectFast',
		})
		expect(resolvePassProgram(fastAcc)).toStrictEqual({
			program: 'lora',
			entry: 'accumulate',
		})
		expect(fastAcc.parameters).toStrictEqual(acc.parameters)

		const strictOut = fusePasses([proj, acc], {
			limits: PASS_LIMITS,
			strict: true,
		})
		expect(resolvePassProgram(requireValue(strictOut[0]))).toStrictEqual({
			program: 'lora',
			entry: 'project',
		})
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([oddProj], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'lora', entry: 'project' })
	})

	it('promotes attend.slotsQ8_0 (mode 3) to slotsQ8_0Decode for short 32-aligned decode windows and slotsQ8_0Fast otherwise', () => {
		const slotCache = { buffer: 2, offset: 0, size: 65_536 }
		const shortQ8: PassDispatch = {
			program: 'attend',
			bindings: [state, slotCache],
			groups: [2, 1, 1],
			parameters: [0, 64, 64, 128, 192, 136, 512, 64, 1, 4, 8, 4, 256, 1, 1, 3],
		}
		const decodedQ8 = requireValue(fusePasses([shortQ8], { limits: PASS_LIMITS, strict: false })[0])
		expect(resolvePassProgram(decodedQ8)).toStrictEqual({
			program: 'attend',
			entry: 'slotsQ8_0Decode',
		})
		expect(decodedQ8.groups).toStrictEqual([32, 1, 1])
		expect(decodedQ8.parameters[14]).toBe(2)
		expect(decodedQ8.parameters[15]).toBe(3)

		const longQ8: PassDispatch = {
			...shortQ8,
			parameters: [0, 64, 64, 128, 192, 136, 512, 64, 1, 12, 8, 4, 256, 1, 0, 3],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([longQ8], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'attend', entry: 'slotsQ8_0Fast' })

		const unalignedQ8: PassDispatch = {
			...shortQ8,
			parameters: [0, 64, 64, 128, 192, 136, 512, 64, 1, 4, 8, 4, 48, 1, 1, 3],
		}
		expect(
			resolvePassProgram(
				requireValue(
					fusePasses([unalignedQ8], {
						limits: PASS_LIMITS,
						strict: false,
					})[0],
				),
			),
		).toStrictEqual({ program: 'attend', entry: 'slotsQ8_0Fast' })
	})

	it('passes convolve.slots and recur.slots through unchanged under strict true and strict false', () => {
		const passes: PassDispatch[] = [
			{
				program: 'convolve',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 8224, 4, 1, 6144, 100, 0, 1],
			},
			{
				program: 'recur',
				bindings: [state],
				groups: [1, 1, 1],
				parameters: [0, 8, 16, 4096, 1, 16, 16, 128, 8224, 0, 0, 1],
			},
		]
		for (const strict of [true, false]) {
			for (const pass of passes) {
				const fused = fusePasses([pass], {
					limits: PASS_LIMITS,
					strict,
				})
				expect(fused).toHaveLength(1)
				const kept = requireValue(fused[0])
				expect(kept.parameters).toStrictEqual(pass.parameters)
				expect(resolvePassProgram(kept)).toStrictEqual({
					program: pass.program,
					entry: 'slots',
				})
			}
		}
	})
})

describe('computeCacheRowBytes', () => {
	it('computes 68-byte (17 u32 word) Q8_0 rows per 64-value pair at <= 0.27x F32 bytes', () => {
		expect(computeCacheRowBytes(64, 'Q8_0')).toBe(68)
		expect(computeCacheRowBytes(64, 'Q8_0') % 4).toBe(0)
		expect(computeCacheRowBytes(512, 'Q8_0')).toBe(544)
		expect(
			computeCacheRowBytes(512, 'Q8_0') / computeCacheRowBytes(512, 'F32'),
		).toBeLessThanOrEqual(0.27)
	})
})

describe('encodeDeltaSnapshot and decodeDeltaSnapshot', () => {
	it('restores an F32 snapshot bit for bit', () => {
		const state: DeltaState = {
			past: 3,
			windows: [Float32Array.of(1.5, -0, 1e-40, -3.25)],
			matrices: [Float32Array.of(65_504, 1e30)],
		}
		const snapshot = encodeDeltaSnapshot(state, 'F32')
		const target: DeltaState = {
			past: 0,
			windows: [new Float32Array(4)],
			matrices: [new Float32Array(2)],
		}
		decodeDeltaSnapshot(snapshot, target)
		const first = requireValue(target.windows[0])
		const second = requireValue(target.matrices[0])
		expect(snapshot.format).toBe('F32')
		expect(matchesBits(first, requireValue(state.windows[0]))).toBe(true)
		expect(matchesBits(second, requireValue(state.matrices[0]))).toBe(true)
		expect(computeDeltaSnapshotBytes(snapshot)).toBe(24)
	})

	it('narrows to F16 by default and widens binary16 values exactly', () => {
		const state: DeltaState = {
			past: 1,
			windows: [Float32Array.of(1, -2, 0.5)],
			matrices: [Float32Array.of(0.25)],
		}
		const snapshot = encodeDeltaSnapshot(state)
		const target: DeltaState = {
			past: 0,
			windows: [new Float32Array(3)],
			matrices: [new Float32Array(1)],
		}
		decodeDeltaSnapshot(snapshot, target)
		expect(snapshot.format).toBe('F16')
		expect(computeDeltaSnapshotBytes(snapshot)).toBe(8)
		expect(Array.from(requireValue(target.windows[0]))).toStrictEqual([1, -2, 0.5])
		expect(Array.from(requireValue(target.matrices[0]))).toStrictEqual([0.25])
	})

	it('quantizes Q8_0 across a partial block and several blocks within one block step', () => {
		const short = Float32Array.of(0.5, -1, 0.25, 2, -0.75)
		const long = Float32Array.from({ length: 70 }, (_value, index) => Math.sin(index) * 3)
		const snapshot = encodeDeltaSnapshot({ past: 2, windows: [short], matrices: [long] }, 'Q8_0')
		expect(snapshot.format).toBe('Q8_0')
		expect(snapshot.windows.map((entry) => entry.byteLength)).toStrictEqual([7])
		expect(snapshot.matrices.map((entry) => entry.byteLength)).toStrictEqual([76])
		expect(computeDeltaSnapshotBytes(snapshot)).toBe(83)
		const target: DeltaState = {
			past: 0,
			windows: [new Float32Array(5)],
			matrices: [new Float32Array(70)],
		}
		decodeDeltaSnapshot(snapshot, target)
		const first = requireValue(target.windows[0])
		const second = requireValue(target.matrices[0])
		const shortGaps = Array.from(short, (value, index) => Math.abs((first[index] ?? 0) - value))
		const longGaps = Array.from(long, (value, index) => Math.abs((second[index] ?? 0) - value))
		expect(Math.max(...shortGaps)).toBeLessThanOrEqual(2 / 127)
		expect(Math.max(...longGaps)).toBeLessThanOrEqual(3 / 127)
		const wrong: DeltaState = {
			past: 0,
			windows: [new Float32Array(6)],
			matrices: [new Float32Array(70)],
		}
		expect(captureError(() => decodeDeltaSnapshot(snapshot, wrong))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('computeBindingKey', () => {
	it('derives a deterministic 8-byte key that tracks every binding input', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
		})
		onTestFinished(() => backbone.destroy())
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q')],
		})
		const other = new Adapter({
			digest: 'd'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: adapter.pairs,
		})
		const entries = [
			{
				name: 'blk.0.attn_norm.weight',
				layer: 0,
				target: 'attn_norm' as const,
				rows: 1,
				columns: 4,
				values: Float32Array.of(1, 2, 3, 4),
			},
		]
		const patch = new Section({
			digest: 'e'.repeat(64),
			family: 'llama',
			entries,
		})
		const swapped = new Section({
			digest: 'f'.repeat(64),
			family: 'llama',
			entries,
		})
		const base: BackboneInterface = {
			...backbone,
			digest: backbone.digest,
			architecture: backbone.architecture,
			strict: true,
			adapter: undefined,
			patch: undefined,
		}
		const vocabulary = base.architecture.vocabulary + 1
		const variants: readonly BackboneInterface[] = [
			base,
			{ ...base, digest: 'c'.repeat(64) },
			{ ...base, adapter },
			{ ...base, adapter: other },
			{ ...base, adapter: adapter.scaled(0.5) },
			{ ...base, patch },
			{ ...base, patch: swapped },
			{ ...base, strict: false },
			{ ...base, architecture: { ...base.architecture, vocabulary } },
		]
		const keys = await Promise.all(variants.map((variant) => computeBindingKey(variant)))
		const hexes = keys.map((key) => encodeHex(key))
		expect(new Set(hexes).size).toBe(variants.length)
		expect(keys.map((key) => key.byteLength)).toStrictEqual(variants.map(() => 8))
		expect(keys.every((key) => key.buffer instanceof ArrayBuffer)).toBe(true)
		expect(encodeHex(await computeBindingKey(base))).toBe(hexes[0])
		const zero = encodeHex(await computeBindingKey({ ...base, adapter: adapter.scaled(0) }))
		expect(
			encodeHex(
				await computeBindingKey({
					...base,
					adapter: adapter.scaled(-0),
				}),
			),
		).toBe(zero)
	})
})

describe('computeRoundSeed', () => {
	it('mixes the seed, past, and stream into a deterministic unsigned 32-bit seed', () => {
		const seeds = [0, 1, 2, 3, 4].map((past) => computeRoundSeed(42, past, 0))
		const streams = [0, 1, 2, 3, 4].map((past) => computeRoundSeed(42, past, 1))
		expect(seeds.every((value) => Number.isInteger(value))).toBe(true)
		expect(seeds.every((value) => value >= 0 && value <= 0xffff_ffff)).toBe(true)
		expect(seeds.every((value, index) => value !== streams[index])).toBe(true)
		expect(new Set(seeds).size).toBe(5)
		expect(computeRoundSeed(42, 3, 0)).toBe(seeds[3])
		expect(computeRoundSeed(43, 3, 0)).not.toBe(seeds[3])
	})

	it('refuses negative or fractional inputs with the ARGUMENT code', () => {
		const cases: ReadonlyArray<readonly [number, number, number]> = [
			[-1, 0, 0],
			[0, 1.5, 0],
			[0, 0, Number.NaN],
		]
		for (const [seed, past, stream] of cases) {
			const error = captureError(() => computeRoundSeed(seed, past, stream))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'ARGUMENT' })
		}
	})
})

describe('computeDraftCount', () => {
	const link = { latency: 1, up: 1e9, down: 1e9 }
	const input = {
		acceptance: 0.9,
		draft: 1,
		verify: 20,
		slope: 0.05,
		link,
		bytes: 256,
	}

	it('drafts a bounded positive count where acceptance is high and the link and slope are low', () => {
		const count = computeDraftCount(input)
		expect(count).toBeGreaterThan(0)
		expect(count).toBeLessThanOrEqual(ROUND_ROWS - 1)
	})

	it('returns 0 for a slow link, a slope of 1, or an acceptance of 0', () => {
		expect(computeDraftCount({ ...input, link: { ...link, latency: 1000 } })).toBe(0)
		expect(computeDraftCount({ ...input, slope: 1 })).toBe(0)
		expect(computeDraftCount({ ...input, acceptance: 0 })).toBe(0)
	})

	it('refuses invalid fields with the ARGUMENT code', () => {
		for (const bad of [
			{ ...input, acceptance: 1.5 },
			{ ...input, verify: 0 },
			{ ...input, slope: -1 },
			{ ...input, link: { ...link, up: 0 } },
			{ ...input, bytes: Number.NaN },
		]) {
			expect(captureError(() => computeDraftCount(bad))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})
})

describe('computeTokenConfidence', () => {
	const candidates = {
		ids: Uint32Array.of(4, 9, 2),
		logits: Float32Array.of(3, 1, 0),
	}

	it('reads a greedy draw as certain at a temperature of 0', () => {
		expect(computeTokenConfidence(candidates, 0)).toStrictEqual({
			probability: 1,
			margin: 2,
			entropy: 0,
		})
	})

	it('computes the softmax probability, the top-two margin, and the entropy', () => {
		const weights = [1, Math.exp(-2), Math.exp(-3)]
		const total = weights.reduce((sum, weight) => sum + weight, 0)
		const expected = weights.reduce((sum, w) => sum - (w / total) * Math.log(w / total), 0)
		const confidence = computeTokenConfidence(candidates)
		expect(confidence.probability).toBeCloseTo(1 / total, 12)
		expect(confidence.margin).toBe(2)
		expect(confidence.entropy).toBeCloseTo(expected, 12)
		expect(confidence.entropy).toBeGreaterThan(0)
		expect(computeTokenConfidence(candidates, 2).probability).toBeLessThan(1 / total)
	})

	it('reads one candidate with an infinite margin', () => {
		const single = { ids: Uint32Array.of(5), logits: Float32Array.of(1.5) }
		expect(computeTokenConfidence(single, 1)).toStrictEqual({
			probability: 1,
			margin: Number.POSITIVE_INFINITY,
			entropy: 0,
		})
	})

	it('refuses empty or mismatched candidates and a negative temperature with ARGUMENT', () => {
		const empty = { ids: new Uint32Array(0), logits: new Float32Array(0) }
		const mismatched = {
			ids: Uint32Array.of(1, 2),
			logits: Float32Array.of(1),
		}
		expect(captureError(() => computeTokenConfidence(empty))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => computeTokenConfidence(mismatched))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => computeTokenConfidence(candidates, -1))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('chooseHost', () => {
	const local: HostReading = {
		threads: 8,
		isolated: true,
		simd: 'relaxed',
		rates: { decode: 25, slope: 0.1, prefill: 900 },
	}
	const remote: HostReading = {
		threads: 16,
		isolated: true,
		simd: 'relaxed',
		rates: { decode: 10, slope: 0.1, prefill: 5000 },
	}
	const link = { latency: 5, up: 1e9, down: 1e9 }

	it('runs everything on the local host without a remote host or link, frozen', () => {
		const choice = chooseHost({ local, prompt: 64 })
		expect(choice).toStrictEqual({
			decode: 'local',
			prefill: 'local',
			count: 0,
			refusals: [],
		})
		expect(Object.isFrozen(choice)).toBe(true)
		expect(Object.isFrozen(choice.refusals)).toBe(true)
		expect(chooseHost({ local, remote, prompt: 64 }).decode).toBe('local')
	})

	it('refuses a different base with binding and a remote host without memory with memory', () => {
		const bound = chooseHost({
			local: { ...local, base: 'a'.repeat(64) },
			remote: { ...remote, base: 'b'.repeat(64) },
			link,
			prompt: 64,
		})
		expect(bound).toStrictEqual({
			decode: 'local',
			prefill: 'local',
			count: 0,
			refusals: ['binding'],
		})
		const starved = chooseHost({
			local,
			remote: { ...remote, memory: 0 },
			link,
			prompt: 64,
		})
		expect(starved).toStrictEqual({
			decode: 'local',
			prefill: 'local',
			count: 0,
			refusals: ['memory'],
		})
	})

	it('refuses a verify slope of 1 or more with slope and a slow link with latency', () => {
		const steep = chooseHost({
			local,
			remote: {
				...remote,
				rates: { decode: 10, slope: 1.5, prefill: 5000 },
			},
			link,
			prompt: 64,
		})
		expect(steep.refusals).toStrictEqual(['slope'])
		expect(steep.count).toBe(0)
		const slow = chooseHost({
			local,
			remote,
			link: { ...link, latency: 500 },
			prompt: 64,
		})
		expect(slow).toStrictEqual({
			decode: 'local',
			prefill: 'local',
			count: 0,
			refusals: ['latency'],
		})
	})

	it('decodes and prefills on the remote host where it is faster', () => {
		const choice = chooseHost({
			local,
			remote,
			link,
			prompt: 64,
			acceptance: 0.7,
		})
		expect(choice.decode).toBe('remote')
		expect(choice.prefill).toBe('remote')
		expect(choice.count).toBe(0)
		expect(chooseHost({ local, remote, link, prompt: 0 }).prefill).toBe('local')
	})

	it('prefers a remote non-fallback device over a local host without one where rates are absent', () => {
		const device = {
			vendor: 'nvidia',
			architecture: 'turing',
			tier: 'discrete' as const,
			fallback: false,
			subgroups: true,
			f16: true,
			limits: {
				buffer: 2 ** 31,
				binding: 2 ** 27,
				bindings: 8,
				alignment: 256,
				groups: 65_535,
				invocations: 256,
				storage: 16_384,
			},
			features: ['shader-f16'],
			language: [],
		}
		const bare: HostReading = { threads: 4, isolated: false, simd: 'none' }
		const equipped = chooseHost({
			local: bare,
			remote: { ...bare, device },
			link,
			prompt: 8,
		})
		expect(equipped).toStrictEqual({
			decode: 'remote',
			prefill: 'remote',
			count: 0,
			refusals: [],
		})
		const emulated: HostReading = {
			...bare,
			device: { ...device, fallback: true },
		}
		const declined = chooseHost({
			local: bare,
			remote: emulated,
			link,
			prompt: 8,
		})
		expect(declined.decode).toBe('local')
		expect(declined.prefill).toBe('local')
	})

	it('refuses a non-finite memory with ARGUMENT and a memory of 0 with memory', () => {
		const inputs: readonly HostChoiceInput[] = [
			{
				local: { ...local, memory: Number.NaN },
				remote,
				link,
				prompt: 64,
			},
			{
				local: { ...local, memory: Number.POSITIVE_INFINITY },
				prompt: 64,
			},
			{
				local,
				remote: { ...remote, memory: Number.NaN },
				link,
				prompt: 64,
			},
			{
				local,
				remote: { ...remote, memory: Number.POSITIVE_INFINITY },
				link,
				prompt: 64,
			},
			{
				local,
				remote: { ...remote, memory: Number.NEGATIVE_INFINITY },
				link,
				prompt: 64,
			},
		]
		for (const input of inputs) {
			expect(captureError(() => chooseHost(input))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
		const starved = chooseHost({
			local,
			remote: { ...remote, memory: 0 },
			link,
			prompt: 64,
		})
		expect(starved.refusals).toStrictEqual(['memory'])
	})

	it('refuses invalid local and remote rates with ARGUMENT, even where the slope refuses', () => {
		const inputs: readonly HostChoiceInput[] = [
			{
				local: {
					...local,
					rates: { decode: 0, slope: 0.1, prefill: 900 },
				},
				prompt: 64,
			},
			{
				local: {
					...local,
					rates: { decode: 25, slope: 0.1, prefill: Number.NaN },
				},
				prompt: 64,
			},
			{
				local: {
					...local,
					rates: { decode: 25, slope: -0.1, prefill: 900 },
				},
				prompt: 64,
			},
			{
				local,
				remote: {
					...remote,
					rates: { decode: Number.NaN, slope: 0.1, prefill: 5000 },
				},
				link,
				prompt: 64,
			},
			{
				local,
				remote: {
					...remote,
					rates: { decode: 10, slope: 1.5, prefill: Number.NaN },
				},
				link,
				prompt: 64,
			},
			{
				local,
				remote: {
					...remote,
					rates: { decode: 10, slope: Number.NaN, prefill: 5000 },
				},
				link,
				prompt: 64,
			},
			{
				local: { ...local, base: 'a'.repeat(64) },
				remote: {
					...remote,
					base: 'b'.repeat(64),
					rates: { decode: -1, slope: 0, prefill: 1 },
				},
				link,
				prompt: 64,
			},
		]
		for (const input of inputs) {
			expect(captureError(() => chooseHost(input))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('refuses a negative or NaN link latency and an invalid bandwidth with ARGUMENT', () => {
		const links = [
			{ ...link, latency: -1 },
			{ ...link, latency: Number.NaN },
			{ ...link, up: 0 },
			{ ...link, down: Number.NaN },
			{ ...link, down: Number.POSITIVE_INFINITY },
		]
		for (const bad of links) {
			const error = captureError(() => chooseHost({ local, remote, link: bad, prompt: 64 }))
			expect(error).toMatchObject({ code: 'ARGUMENT' })
		}
	})
})

describe('readHostSimd', () => {
	it('returns a HOST_SIMDS member and the same cached value on every call', () => {
		const first = readHostSimd()
		expect(HOST_SIMDS).toContain(first)
		expect(readHostSimd()).toBe(first)
		expect(readHostSimd()).toBe(first)
	})
})

describe('computePrefixStamp', () => {
	it('computes a deterministic fresh 8-byte stamp from a number array or a Uint32Array', () => {
		const stamp = computePrefixStamp([1, 2, 3])
		expect(stamp).toBeInstanceOf(Uint8Array)
		expect(stamp.buffer).toBeInstanceOf(ArrayBuffer)
		expect(stamp.byteLength).toBe(8)
		expect(computePrefixStamp([1, 2, 3])).toStrictEqual(stamp)
		expect(computePrefixStamp(Uint32Array.of(1, 2, 3))).toStrictEqual(stamp)
		expect(computePrefixStamp([1, 2, 3])).not.toBe(stamp)
	})

	it('stamps empty, [0], [0, 0], [1, 2], and [2, 1] apart', () => {
		const prefixes = [[], [0], [0, 0], [1, 2], [2, 1]]
		const stamps = prefixes.map((prefix) => encodeHex(computePrefixStamp(prefix)))
		expect(new Set(stamps).size).toBe(prefixes.length)
	})
})

describe('draft round prefix stamps and wire validation', () => {
	const binding = Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8)
	const base: DraftRound = {
		binding,
		tokens: Uint32Array.of(5, 6, 7),
		past: 3,
		proposals: [],
		greedy: true,
		sampler: {},
	}

	it('computes the stamp of a prefix-less round with tokens and sets the stamp flag', () => {
		const frame = encodeDraftRound(base, false)
		expect(frame[6]).toBe(0x5)
		expect(decodeDraftRound(frame).stamp).toStrictEqual(computePrefixStamp(base.tokens))
	})

	it('omits the stamp of a prefix-less round without tokens or an explicit stamp', () => {
		const frame = encodeDraftRound({ ...base, tokens: new Uint32Array(0) }, false)
		expect(frame[6]).toBe(0x1)
		const decoded = decodeDraftRound(frame)
		expect(decoded).toStrictEqual({ ...base, tokens: new Uint32Array(0) })
		expect('stamp' in decoded).toBe(false)
	})

	it('preserves an explicit stamp without a prefix and ignores it with one', () => {
		const stamp = Uint8Array.of(9, 8, 7, 6, 5, 4, 3, 2)
		const sent = decodeDraftRound(encodeDraftRound({ ...base, stamp }, false))
		expect(sent.stamp).toStrictEqual(stamp)
		const full = encodeDraftRound({ ...base, stamp }, true)
		expect(full[6]).toBe(0x3)
		expect(decodeDraftRound(full)).toStrictEqual(base)
	})

	it('refuses a stamp that is not 8 bytes with ARGUMENT', () => {
		for (const stamp of [new Uint8Array(0), new Uint8Array(7), new Uint8Array(9)]) {
			expect(captureError(() => encodeDraftRound({ ...base, stamp }, false))).toMatchObject({
				code: 'ARGUMENT',
			})
		}
	})

	it('refuses both the prefix and stamp flags and a truncated stamp with FORMAT', () => {
		const prefixed = encodeDraftRound(base, true)
		const both = Uint8Array.from(prefixed, (byte, index) => (index === 6 ? byte | 0x4 : byte))
		const stamped = encodeDraftRound(base, false)
		for (const frame of [both, stamped.subarray(0, 26)]) {
			const error = captureError(() => decodeDraftRound(frame))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'FORMAT' })
		}
	})

	it('refuses a sampled proposal with no entries or an invalid distribution with FORMAT', () => {
		const lists = [
			new Float64Array(0),
			Float64Array.of(Number.NaN),
			Float64Array.of(-0.5, 1),
			Float64Array.of(1.5),
			Float64Array.of(0, 0),
		]
		for (const probabilities of lists) {
			const ids = Uint32Array.from(probabilities, (_value, index) => index)
			const round: DraftRound = {
				...base,
				proposals: [{ token: 0, distribution: { ids, probabilities } }],
				greedy: false,
			}
			const error = captureError(() => decodeDraftRound(encodeDraftRound(round, false)))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'FORMAT' })
		}
	})

	it('refuses an invalid elapsed and a missing verdict that keeps proposals with FORMAT', () => {
		const verdicts: readonly DraftVerdict[] = [
			{
				past: 1,
				accepted: 0,
				token: 2,
				status: 'settled',
				elapsed: Number.NaN,
			},
			{ past: 1, accepted: 0, token: 2, status: 'settled', elapsed: -1 },
			{
				past: 1,
				accepted: 0,
				token: 2,
				status: 'settled',
				elapsed: Number.POSITIVE_INFINITY,
			},
			{ past: 1, accepted: 2, token: 2, status: 'missing', elapsed: 1 },
		]
		for (const verdict of verdicts) {
			const error = captureError(() => decodeDraftVerdict(encodeDraftVerdict(verdict, binding)))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'FORMAT' })
		}
	})
})

describe('decodeHostReading validation', () => {
	const limits = {
		buffer: 2 ** 31,
		binding: 2 ** 27,
		bindings: 8,
		alignment: 256,
		groups: 65_535,
		invocations: 256,
		storage: 16_384,
	}
	const device: DeviceReading = {
		vendor: 'nvidia',
		architecture: 'turing',
		tier: 'discrete',
		fallback: false,
		subgroups: true,
		f16: true,
		limits,
		features: [],
		language: [],
	}
	const bare: HostReading = { threads: 4, isolated: false, simd: 'none' }
	const rates = { decode: 25, slope: 0.1, prefill: 900 }

	it('refuses a NaN or negative memory and invalid rates with FORMAT', () => {
		const readings: readonly HostReading[] = [
			{ ...bare, memory: Number.NaN },
			{ ...bare, memory: -1 },
			{ ...bare, rates: { ...rates, decode: 0 } },
			{ ...bare, rates: { ...rates, decode: -1 } },
			{ ...bare, rates: { ...rates, decode: Number.NaN } },
			{ ...bare, rates: { ...rates, prefill: 0 } },
			{ ...bare, rates: { ...rates, prefill: Number.NaN } },
			{ ...bare, rates: { ...rates, slope: -0.1 } },
			{ ...bare, rates: { ...rates, slope: Number.NaN } },
		]
		for (const reading of readings) {
			const error = captureError(() => decodeHostReading(encodeHostReading(reading)))
			expect(error).toBeInstanceOf(InferError)
			expect(error).toMatchObject({ code: 'FORMAT' })
		}
		expect(decodeHostReading(encodeHostReading({ ...bare, memory: 0, rates }))).toStrictEqual({
			...bare,
			memory: 0,
			rates,
		})
	})

	it('refuses a negative or NaN device limit with FORMAT', () => {
		for (const key of Object.keys(limits)) {
			for (const value of [-1, Number.NaN]) {
				const reading: HostReading = {
					...bare,
					device: { ...device, limits: { ...limits, [key]: value } },
				}
				const error = captureError(() => decodeHostReading(encodeHostReading(reading)))
				expect(error).toBeInstanceOf(InferError)
				expect(error).toMatchObject({ code: 'FORMAT' })
			}
		}
	})
})

describe('maximal coupling probability validation', () => {
	const valid = {
		ids: Uint32Array.of(0, 1),
		probabilities: Float64Array.of(0.5, 0.5),
	}

	it('refuses a NaN or negative probability in either distribution with ARGUMENT', () => {
		const invalid = [
			{
				ids: Uint32Array.of(0, 1),
				probabilities: Float64Array.of(Number.NaN, 0.5),
			},
			{
				ids: Uint32Array.of(0, 1),
				probabilities: Float64Array.of(-0.5, 1.5),
			},
		]
		for (const bad of invalid) {
			expect(captureError(() => computeResidual(bad, valid))).toMatchObject({ code: 'ARGUMENT' })
			expect(captureError(() => computeResidual(valid, bad))).toMatchObject({ code: 'ARGUMENT' })
			expect(
				captureError(() => coupleProposal(bad, { token: 0, distribution: valid }, () => 0.1)),
			).toMatchObject({ code: 'ARGUMENT' })
			expect(
				captureError(() => coupleProposal(valid, { token: 0, distribution: bad }, () => 0.1)),
			).toMatchObject({ code: 'ARGUMENT' })
		}
	})
})

describe('peer frame codecs', () => {
	const binding = Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8)
	const digest = 'ab'.repeat(32)

	it('round-trips a greedy round without its prefix tokens or distributions', () => {
		const sure = {
			ids: Uint32Array.of(11),
			probabilities: Float64Array.of(1),
		}
		const empty = {
			ids: new Uint32Array(0),
			probabilities: new Float64Array(0),
		}
		const round: DraftRound = {
			binding,
			tokens: Uint32Array.of(5, 6, 7),
			past: 3,
			proposals: [{ token: 11, distribution: sure }],
			greedy: true,
			sampler: {},
		}
		expect(decodeDraftRound(encodeDraftRound(round, false))).toStrictEqual({
			...round,
			tokens: new Uint32Array(0),
			proposals: [{ token: 11, distribution: empty }],
			stamp: computePrefixStamp(round.tokens),
		})
	})

	it('round-trips a sampled round with its prefix, sampler, bias, and exact probabilities', () => {
		const probabilities = Float64Array.of(0.1 + 0.2, 0.7 - 1e-17, 1 / 3)
		const sure = {
			ids: Uint32Array.of(3),
			probabilities: Float64Array.of(1),
		}
		const round: DraftRound = {
			binding,
			tokens: Uint32Array.of(1, 2, 3, 4),
			past: 4,
			proposals: [
				{
					token: 9,
					distribution: {
						ids: Uint32Array.of(9, 3, 12),
						probabilities,
					},
				},
				{ token: 3, distribution: sure },
			],
			greedy: false,
			sampler: {
				temperature: 0.8,
				topK: 40,
				topP: 0.95,
				minP: 0.05,
				presence: 0.1,
				frequency: 0.2,
				repeat: 1.1,
				window: 64,
				seed: 42,
				bias: { 3: Number.NEGATIVE_INFINITY, 17: 1.5 },
			},
		}
		const decoded = decodeDraftRound(encodeDraftRound(round, true))
		expect(decoded).toStrictEqual(round)
		const restored = requireValue(decoded.proposals[0]).distribution.probabilities
		expect(Array.from(restored)).toStrictEqual(Array.from(probabilities))
	})

	it('round-trips settled and missing verdicts', () => {
		for (const verdict of [
			{
				past: 3,
				accepted: 2,
				token: 7,
				status: 'settled' as const,
				elapsed: 12.5,
			},
			{
				past: 9,
				accepted: 0,
				token: 0,
				status: 'missing' as const,
				elapsed: 0.25,
			},
		]) {
			expect(decodeDraftVerdict(encodeDraftVerdict(verdict, binding))).toStrictEqual(verdict)
		}
	})

	it('round-trips cache snapshots in every page and delta format and without a delta', () => {
		const pages = [new Uint8Array(Float32Array.of(1.5, -2.25, 1e-40).buffer)]
		const snapshots: readonly CacheSnapshot[] = [
			{
				binding,
				tokens: Uint32Array.of(1, 2, 3),
				format: 'F32',
				pages,
				delta: {
					past: 3,
					format: 'F32',
					windows: [Float32Array.of(0.5, -0, 7)],
					matrices: [Float32Array.of(1e-42, -3)],
				},
			},
			{
				binding,
				tokens: Uint32Array.of(4),
				format: 'F16',
				pages: [Uint8Array.of(1, 2, 3, 4)],
				delta: {
					past: 1,
					format: 'F16',
					windows: [Uint16Array.of(0x3c00, 0x8000)],
					matrices: [Uint16Array.of(0x7bff)],
				},
			},
			{
				binding,
				tokens: Uint32Array.of(4, 5),
				format: 'Q8_0',
				pages: [Uint8Array.of(0, 0x3c, 1, 0xff)],
				delta: {
					past: 2,
					format: 'Q8_0',
					windows: [Uint8Array.of(0, 0x3c, 127, 129)],
					matrices: [Uint8Array.of(0, 0, 5)],
				},
			},
			{ binding, tokens: Uint32Array.of(8), format: 'F32', pages: [] },
		]
		for (const snapshot of snapshots) {
			expect(decodeCacheSnapshot(encodeCacheSnapshot(snapshot))).toStrictEqual(snapshot)
		}
	})

	it('round-trips image embeddings in F32 exactly and in F16 and Q8_0 within their steps', () => {
		const values = Float32Array.from({ length: 40 }, (_value, index) => Math.sin(index) * 2)
		const embedding: ImageEmbedding = {
			grid: { width: 640, height: 56, columns: 20, rows: 2 },
			values,
			digest,
		}
		const exact = decodeImageEmbedding(encodeImageEmbedding(embedding))
		expect(matchesBits(exact.values, values)).toBe(true)
		expect(exact.grid).toStrictEqual(embedding.grid)
		expect(exact.digest).toBe(digest)
		const half = decodeImageEmbedding(encodeImageEmbedding(embedding, 'F16'))
		const gaps = Array.from(values, (value, index) => Math.abs((half.values[index] ?? 0) - value))
		expect(Math.max(...gaps)).toBeLessThanOrEqual(2 ** -10)
		expect(half.grid).toStrictEqual(embedding.grid)
		expect(half.digest).toBe(digest)
		const quant = decodeImageEmbedding(encodeImageEmbedding(embedding, 'Q8_0'))
		const miss = Array.from(values, (value, index) => Math.abs((quant.values[index] ?? 0) - value))
		expect(Math.max(...miss)).toBeLessThanOrEqual(2 / 127)
		expect(quant.values).toHaveLength(40)
		expect(quant.grid).toStrictEqual(embedding.grid)
		expect(quant.digest).toBe(digest)
	})

	it('round-trips a minimal and a full host reading', () => {
		const minimal: HostReading = {
			threads: 8,
			isolated: true,
			simd: 'relaxed',
		}
		const full: HostReading = {
			threads: 4,
			isolated: false,
			simd: 'fixed',
			memory: 8e9,
			base: 'cd'.repeat(32),
			rates: { decode: 25, slope: 0.1, prefill: 900 },
			device: {
				vendor: 'nvidia',
				architecture: 'turing',
				tier: 'discrete',
				fallback: false,
				subgroups: true,
				f16: true,
				limits: {
					buffer: 2 ** 31,
					binding: 2 ** 27,
					bindings: 8,
					alignment: 256,
					groups: 65_535,
					invocations: 256,
					storage: 16_384,
				},
				features: ['shader-f16', 'subgroups'],
				language: ['packed_4x8_integer_dot_product'],
			},
		}
		expect(decodeHostReading(encodeHostReading(minimal))).toStrictEqual(minimal)
		expect(decodeHostReading(encodeHostReading(full))).toStrictEqual(full)
	})

	it('refuses short, foreign, truncated, unknown, and padded frames with the FORMAT code', () => {
		const round = encodeDraftRound(
			{
				binding,
				tokens: Uint32Array.of(1),
				past: 1,
				proposals: [],
				greedy: true,
				sampler: {},
			},
			true,
		)
		const verdict = encodeDraftVerdict(
			{ past: 1, accepted: 0, token: 2, status: 'settled', elapsed: 1 },
			binding,
		)
		const snapshot = encodeCacheSnapshot({
			binding,
			tokens: Uint32Array.of(1),
			format: 'F32',
			pages: [],
		})
		const image = encodeImageEmbedding({
			grid: { width: 28, height: 28, columns: 1, rows: 1 },
			values: Float32Array.of(1, 2),
			digest,
		})
		const host = encodeHostReading({
			threads: 2,
			isolated: false,
			simd: 'none',
		})
		const cases = [
			{ decode: decodeDraftRound, frame: round, at: 21, code: 0x80 },
			{ decode: decodeDraftVerdict, frame: verdict, at: 28, code: 9 },
			{ decode: decodeCacheSnapshot, frame: snapshot, at: 6, code: 0x0c },
			{ decode: decodeImageEmbedding, frame: image, at: 6, code: 0x0c },
			{ decode: decodeHostReading, frame: host, at: 20, code: 9 },
		]
		for (const { decode, frame, at, code } of cases) {
			const corrupt = [
				frame.subarray(0, 15),
				Uint8Array.from(frame, (byte, index) => (index === 0 ? byte ^ 0xff : byte)),
				Uint8Array.from(frame, (byte, index) => (index === 4 ? 2 : byte)),
				Uint8Array.from(frame, (byte, index) => (index === 5 ? 0x7f : byte)),
				frame.subarray(0, frame.length - 1),
				Uint8Array.from(frame, (byte, index) => (index === at ? code : byte)),
				Uint8Array.of(...frame, 0),
			]
			for (const bytes of corrupt) {
				const error = captureError(() => decode(bytes))
				expect(error).toBeInstanceOf(InferError)
				expect(error).toMatchObject({ code: 'FORMAT' })
			}
		}
	})

	it('refuses a binding key that is not 8 bytes with the ARGUMENT code', () => {
		const short = new Uint8Array(7)
		const verdict = {
			past: 1,
			accepted: 0,
			token: 2,
			status: 'settled' as const,
			elapsed: 1,
		}
		const round: DraftRound = {
			binding: short,
			tokens: new Uint32Array(0),
			past: 0,
			proposals: [],
			greedy: true,
			sampler: {},
		}
		const snapshot: CacheSnapshot = {
			binding: short,
			tokens: new Uint32Array(0),
			format: 'F32',
			pages: [],
		}
		expect(captureError(() => encodeDraftRound(round, false))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => encodeDraftVerdict(verdict, short))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => encodeCacheSnapshot(snapshot))).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('readCLIPArchitecture', () => {
	it('parses SD 1.5 quick_gelu and SD 2.x gelu CLIP config.json files and defaults bos to vocabulary - 2', () => {
		const sd1 = readCLIPArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					vocab_size: 49_408,
					max_position_embeddings: 77,
					hidden_size: 768,
					num_attention_heads: 12,
					num_hidden_layers: 12,
					intermediate_size: 3072,
					hidden_act: 'quick_gelu',
					layer_norm_eps: 1e-5,
					bos_token_id: 49_406,
					eos_token_id: 49_407,
					pad_token_id: 49_407,
				}),
			),
		)
		expect(sd1).toStrictEqual({
			vocabulary: 49_408,
			length: 77,
			dimension: 768,
			heads: 12,
			layers: 12,
			feedforward: 3072,
			activation: 'quickgelu',
			skip: 1,
			norm: true,
			epsilon: 1e-5,
			begin: 49_406,
			end: 49_407,
			pad: 49_407,
		})
		const sd2 = readCLIPArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					text_config: {
						vocab_size: 49_408,
						hidden_size: 1024,
						num_attention_heads: 16,
						num_hidden_layers: 23,
						intermediate_size: 4096,
						hidden_act: 'gelu',
						pad_token_id: 0,
					},
				}),
			),
		)
		expect(sd2).toMatchObject({
			dimension: 1024,
			heads: 16,
			layers: 23,
			activation: 'gelu',
			length: CLIP_CONTEXT_LENGTH,
			pad: 0,
			skip: 1,
			norm: true,
		})
		const tiny = readCLIPArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					vocab_size: 16,
					hidden_size: 16,
					num_attention_heads: 2,
					num_hidden_layers: 1,
					intermediate_size: 32,
				}),
			),
		)
		expect(tiny.begin).toBe(14)
		expect(tiny.end).toBe(15)
		expect(tiny.pad).toBe(15)
	})

	it('refuses invalid UTF-8, unsupported activation, or non-divisible head widths with FORMAT', () => {
		expect(captureError(() => readCLIPArchitecture(Uint8Array.of(0xff, 0xfe)))).toMatchObject({
			code: 'FORMAT',
		})
		expect(
			captureError(() =>
				readCLIPArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							vocab_size: 16,
							hidden_size: 16,
							num_attention_heads: 2,
							num_hidden_layers: 1,
							intermediate_size: 32,
							hidden_act: 'silu',
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				readCLIPArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							vocab_size: 16,
							hidden_size: 15,
							num_attention_heads: 2,
							num_hidden_layers: 1,
							intermediate_size: 32,
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
	})
})

describe('readUNetArchitecture', () => {
	it('maps attention_head_dim and num_attention_heads as head counts across SD 1.5, SD-Turbo, LCM, and SDXS', () => {
		const sd15 = readUNetArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					in_channels: 4,
					out_channels: 4,
					block_out_channels: [320, 640, 1280, 1280],
					layers_per_block: 2,
					cross_attention_dim: 768,
					attention_head_dim: 8,
					down_block_types: [
						'CrossAttnDownBlock2D',
						'CrossAttnDownBlock2D',
						'CrossAttnDownBlock2D',
						'DownBlock2D',
					],
				}),
			),
		)
		expect(sd15.stages.map((stage) => [stage.heads, stage.head, stage.transformers])).toStrictEqual(
			[
				[8, 40, 1],
				[8, 80, 1],
				[8, 160, 1],
				[0, 0, 0],
			],
		)
		expect(sd15.middle).toStrictEqual({
			transformers: 1,
			heads: 8,
			head: 160,
		})

		const sdTurbo = readUNetArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					in_channels: 4,
					block_out_channels: [320, 640, 1280, 1280],
					layers_per_block: 2,
					cross_attention_dim: 1024,
					attention_head_dim: [5, 10, 20, 20],
					use_linear_projection: true,
					down_block_types: [
						'CrossAttnDownBlock2D',
						'CrossAttnDownBlock2D',
						'CrossAttnDownBlock2D',
						'DownBlock2D',
					],
				}),
			),
		)
		expect(sdTurbo.linear).toBe(true)
		expect(sdTurbo.stages.slice(0, 3).map((stage) => [stage.heads, stage.head])).toStrictEqual([
			[5, 64],
			[10, 64],
			[20, 64],
		])

		const sdxsLcm = readUNetArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					in_channels: 4,
					block_out_channels: [320, 640, 1280],
					layers_per_block: 1,
					cross_attention_dim: 768,
					num_attention_heads: 8,
					attention_head_dim: 40,
					only_cross_attention: [true, false, false],
					mid_block_type: null,
					time_cond_proj_dim: 256,
				}),
			),
		)
		expect(sdxsLcm.middle).toBeUndefined()
		expect(sdxsLcm.guidance).toBe(256)
		expect(sdxsLcm.stages[0]?.cross).toBe(true)
		expect(sdxsLcm.stages[1]?.cross).toBeUndefined()
		expect(sdxsLcm.stages[0]?.heads).toBe(8)
		expect(sdxsLcm.stages[0]?.head).toBe(40)

		const defaultHeads = readUNetArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					in_channels: 4,
					block_out_channels: [320, 640],
					cross_attention_dim: 768,
				}),
			),
		)
		expect(defaultHeads.stages.map((stage) => [stage.heads, stage.head])).toStrictEqual([
			[8, 40],
			[8, 80],
		])
	})

	it('refuses mismatched out_channels, invalid group divisibility, and non-UTF-8 bytes with FORMAT', () => {
		expect(captureError(() => readUNetArchitecture(Uint8Array.of(0xff)))).toMatchObject({
			code: 'FORMAT',
		})
		expect(
			captureError(() =>
				readUNetArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							in_channels: 4,
							out_channels: 3,
							block_out_channels: [32],
							cross_attention_dim: 32,
							attention_head_dim: 4,
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				readUNetArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							in_channels: 4,
							block_out_channels: [30],
							cross_attention_dim: 32,
							norm_num_groups: 32,
							attention_head_dim: 5,
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
	})
})

describe('readVAEArchitecture', () => {
	it('parses AutoencoderKL reversed decoder stages and AutoencoderTiny TAESD configs', () => {
		const kl = readVAEArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					_class_name: 'AutoencoderKL',
					latent_channels: 4,
					out_channels: 3,
					scaling_factor: 0.18215,
					shift_factor: 0.05,
					norm_num_groups: 32,
					block_out_channels: [128, 256, 512, 512],
					layers_per_block: 2,
					mid_block_add_attention: true,
				}),
			),
		)
		expect(kl).toStrictEqual({
			channels: 4,
			out: 3,
			scale: 0.18215,
			shift: 0.05,
			groups: 32,
			epsilon: 1e-6,
			stages: [512, 512, 256, 128],
			layers: [3, 3, 3, 3],
			attention: true,
			post: true,
		})

		const tiny = readVAEArchitecture(
			UTF8_ENCODER.encode(
				JSON.stringify({
					_class_name: 'AutoencoderTiny',
					latent_channels: 4,
					out_channels: 3,
					decoder_block_out_channels: [64, 64, 64, 64],
					num_decoder_blocks: [3, 3, 3, 1],
				}),
			),
		)
		expect(tiny).toStrictEqual({
			channels: 4,
			out: 3,
			scale: 1,
			shift: 0,
			groups: 0,
			epsilon: 1e-6,
			stages: [64, 64, 64, 64],
			layers: [3, 3, 3, 1],
			attention: false,
			post: false,
			tiny: true,
		})
	})

	it('refuses invalid UTF-8, mismatched TAESD stage counts, and non-divisible KL groups with FORMAT', () => {
		expect(captureError(() => readVAEArchitecture(Uint8Array.of(0xc0, 0xaf)))).toMatchObject({
			code: 'FORMAT',
		})
		expect(
			captureError(() =>
				readVAEArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							_class_name: 'AutoencoderTiny',
							decoder_block_out_channels: [64, 64],
							num_decoder_blocks: [3],
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				readVAEArchitecture(
					UTF8_ENCODER.encode(
						JSON.stringify({
							block_out_channels: [12, 24],
							norm_num_groups: 32,
						}),
					),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
	})
})

describe('readDiffuserScheduleOptions', () => {
	it('parses epsilon, v_prediction, sample, spacing, and zero-SNR rescale fields', () => {
		const vPred = readDiffuserScheduleOptions(
			UTF8_ENCODER.encode(
				JSON.stringify({
					prediction_type: 'v_prediction',
					num_train_timesteps: 1000,
					beta_start: 0.00085,
					beta_end: 0.012,
					timestep_spacing: 'trailing',
					rescale_betas_zero_snr: true,
				}),
			),
		)
		expect(vPred).toStrictEqual({
			prediction: 'v',
			timesteps: 1000,
			start: 0.00085,
			end: 0.012,
			spacing: 'trailing',
			rescale: true,
			steps: 4,
			guidance: 1,
		})
		const sample = readDiffuserScheduleOptions(
			UTF8_ENCODER.encode(
				JSON.stringify({
					prediction_type: 'sample',
					timestep_spacing: 'linspace',
				}),
			),
		)
		expect(sample.prediction).toBe('sample')
		expect(sample.spacing).toBe('linspace')
	})

	it('refuses unsupported prediction_type, inverted beta bounds, and unknown spacing with FORMAT', () => {
		expect(
			captureError(() =>
				readDiffuserScheduleOptions(
					UTF8_ENCODER.encode(JSON.stringify({ prediction_type: 'flow' })),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				readDiffuserScheduleOptions(
					UTF8_ENCODER.encode(JSON.stringify({ beta_start: 0.02, beta_end: 0.01 })),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				readDiffuserScheduleOptions(
					UTF8_ENCODER.encode(JSON.stringify({ timestep_spacing: 'cosine' })),
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			readDiffuserScheduleOptions(
				UTF8_ENCODER.encode(JSON.stringify({ _class_name: 'LCMScheduler' })),
			),
		).toMatchObject({ steps: 4, guidance: 8 })
	})
})

describe('readCLIPTokenizerSource', () => {
	it('reads both Hugging Face vocabulary/merges/config sources and embedded GGUF tokenizer metadata', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 11)
		const hf = await readCLIPTokenizerSource(fixture.source.tokenizer)
		expect(hf.tokens).toStrictEqual(CLIP_FIXTURE_TOKENS)
		expect(hf.merges).toStrictEqual(CLIP_FIXTURE_MERGES)
		expect(hf.begin).toBe(fixture.architecture.clip.begin)
		expect(hf.end).toBe(fixture.architecture.clip.end)
		expect(hf.pad).toBe(fixture.architecture.clip.pad)
		expect(hf.length).toBe(fixture.architecture.clip.length)

		const gguf = await readCLIPTokenizerSource(new MemorySource(fixture.gguf))
		expect(gguf.tokens).toStrictEqual(CLIP_FIXTURE_TOKENS)
		expect(gguf.merges).toStrictEqual(CLIP_FIXTURE_MERGES)
		expect(gguf.begin).toBe(fixture.architecture.clip.begin)
		expect(gguf.end).toBe(fixture.architecture.clip.end)
		expect(gguf.pad).toBe(fixture.architecture.clip.pad)
		expect(gguf.length).toBe(fixture.architecture.clip.length)

		const sd2 = buildDiffuserFixture('sd2', 'F16', 13)
		const sd2Header = readGGUFHeader(sd2.gguf)
		const sd2NoPadMeta = new Map(
			[...sd2Header.metadata.entries()].filter(
				([key]) => key !== 'tokenizer.ggml.padding_token_id',
			),
		)
		const sd2NoPadBytes = buildGGUF(
			sd2NoPadMeta,
			sd2Header.tensors,
			sd2.gguf.subarray(sd2Header.offset),
		)
		const openClipNoPad = await readCLIPTokenizerSource(new MemorySource(sd2NoPadBytes))
		expect(openClipNoPad.pad).toBe(0)
	})

	it('refuses pre-aborted signals with ABORT and sparse, duplicate, or colliding boundary ids with FORMAT', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 12)
		await expect(
			readCLIPTokenizerSource(fixture.source.tokenizer, AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })
		const badVocabulary = {
			vocabulary: new MemorySource(
				UTF8_ENCODER.encode(JSON.stringify({ '<|startoftext|>': 0, bad: 5 })),
			),
			merges: new MemorySource(UTF8_ENCODER.encode('#version: 0.2\n')),
		}
		await expect(readCLIPTokenizerSource(badVocabulary)).rejects.toMatchObject({ code: 'FORMAT' })
		const duplicateGGUF = buildGGUF(
			new Map<string, GGUFValue>([
				[
					'tokenizer.ggml.tokens',
					{
						encoding: 'array',
						element: 'string',
						value: ['<|startoftext|>', '<|endoftext|>', 'dup</w>', 'dup</w>'],
					},
				],
				['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 0 }],
				['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: 1 }],
			]),
			[],
			new Uint8Array(0),
		)
		await expect(readCLIPTokenizerSource(new MemorySource(duplicateGGUF))).rejects.toMatchObject({
			code: 'FORMAT',
		})
		const collidingGGUF = buildGGUF(
			new Map<string, GGUFValue>([
				[
					'tokenizer.ggml.tokens',
					{
						encoding: 'array',
						element: 'string',
						value: ['<|startoftext|>', '<|endoftext|>'],
					},
				],
				['tokenizer.ggml.bos_token_id', { encoding: 'uint32', value: 0 }],
				['tokenizer.ggml.eos_token_id', { encoding: 'uint32', value: 0 }],
			]),
			[],
			new Uint8Array(0),
		)
		await expect(readCLIPTokenizerSource(new MemorySource(collidingGGUF))).rejects.toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('permuteConvWeights', () => {
	it('permutes 3x3 OIHW weights into OHWI with 0-ULP byte preservation across F16, BF16, and F32', () => {
		const oc = 2
		const ic = 3
		const kh = 3
		const kw = 3
		const count = oc * ic * kh * kw
		const values = Array.from({ length: count }, (_unused, index) => (index - 20) / 16)
		for (const format of ['F16', 'BF16', 'F32'] as const) {
			const encoded = encodeFixtureValues(values, format)
			const permuted = permuteConvWeights(encoded, [oc, ic, kh, kw], format)
			const width = format === 'F32' ? 4 : 2
			expect(permuted.length).toBe(encoded.length)
			for (let o = 0; o < oc; o += 1) {
				for (let i = 0; i < ic; i += 1) {
					for (let y = 0; y < kh; y += 1) {
						for (let x = 0; x < kw; x += 1) {
							const src = (((o * ic + i) * kh + y) * kw + x) * width
							const dst = (((o * kh + y) * kw + x) * ic + i) * width
							expect(Array.from(permuted.subarray(dst, dst + width))).toStrictEqual(
								Array.from(encoded.subarray(src, src + width)),
							)
						}
					}
				}
			}
		}
	})

	it('copies 1x1 weights verbatim including quantized Q8_0 and refuses quantized 3x3 kernels', () => {
		const block = buildQuantData('Q8_0', 2, 7)
		const copied = permuteConvWeights(block.bytes, [2, 32, 1, 1], 'Q8_0')
		expect(copied).toStrictEqual(block.bytes)
		expect(copied.buffer).not.toBe(block.bytes.buffer)
		expect(
			captureError(() => permuteConvWeights(block.bytes, [2, 32, 3, 3], 'Q8_0')),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() => permuteConvWeights(new Uint8Array(4), [2, 2, 3, 3], 'F16')),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('normalizeCLIPTensorName', () => {
	it('maps Hugging Face, CompVis LDM, and OpenCLIP names to canonical keys and ignores position_ids', () => {
		expect(normalizeCLIPTensorName('text_model.embeddings.token_embedding.weight')).toBe(
			'embeddings.token_embedding.weight',
		)
		expect(
			normalizeCLIPTensorName(
				'cond_stage_model.transformer.text_model.encoder.layers.3.mlp.fc1.bias',
			),
		).toBe('encoder.layers.3.mlp.fc1.bias')
		expect(normalizeCLIPTensorName('cond_stage_model.model.positional_embedding')).toBe(
			'embeddings.position_embedding.weight',
		)
		expect(
			normalizeCLIPTensorName('cond_stage_model.model.transformer.resblocks.2.ln_1.weight'),
		).toBe('encoder.layers.2.layer_norm1.weight')
		expect(
			normalizeCLIPTensorName('cond_stage_model.model.transformer.resblocks.2.attn.in_proj_weight'),
		).toBe('encoder.layers.2.self_attn.in_proj.weight')
		expect(
			normalizeCLIPTensorName('cond_stage_model.model.transformer.resblocks.2.mlp.c_proj.bias'),
		).toBe('encoder.layers.2.mlp.fc2.bias')
		expect(normalizeCLIPTensorName('cond_stage_model.model.ln_final.weight')).toBe(
			'final_layer_norm.weight',
		)
		expect(normalizeCLIPTensorName('text_model.embeddings.position_ids')).toBeUndefined()
		expect(normalizeCLIPTensorName('model.diffusion_model.conv_in.weight')).toBeUndefined()
	})
})

describe('normalizeLDMResNetTail', () => {
	it('translates every LDM ResBlock inner suffix to its Diffusers equivalent', () => {
		expect(normalizeLDMResNetTail('in_layers.0.weight')).toBe('norm1.weight')
		expect(normalizeLDMResNetTail('in_layers.2.bias')).toBe('conv1.bias')
		expect(normalizeLDMResNetTail('emb_layers.1.weight')).toBe('time_emb_proj.weight')
		expect(normalizeLDMResNetTail('out_layers.0.bias')).toBe('norm2.bias')
		expect(normalizeLDMResNetTail('out_layers.3.weight')).toBe('conv2.weight')
		expect(normalizeLDMResNetTail('skip_connection.weight')).toBe('conv_shortcut.weight')
		expect(normalizeLDMResNetTail('unknown.weight')).toBeUndefined()
	})
})

describe('normalizeUNetTensorName', () => {
	it('maps LDM input_blocks, middle_block, output_blocks, and time_embed.cond_proj identically to Diffusers names', () => {
		const lcmArch = buildDiffuserArchitecture('lcm').unet
		expect(normalizeUNetTensorName('model.diffusion_model.time_embed.0.weight', lcmArch)).toBe(
			'time_embedding.linear_1.weight',
		)
		expect(
			normalizeUNetTensorName('model.diffusion_model.time_embed.cond_proj.weight', lcmArch),
		).toBe('time_embedding.cond_proj.weight')
		expect(normalizeUNetTensorName('diffusion_model.input_blocks.0.0.weight', lcmArch)).toBe(
			'conv_in.weight',
		)
		expect(
			normalizeUNetTensorName('model.diffusion_model.input_blocks.1.0.in_layers.2.weight', lcmArch),
		).toBe('down_blocks.0.resnets.0.conv1.weight')
		expect(
			normalizeUNetTensorName('model.diffusion_model.input_blocks.2.0.op.weight', lcmArch),
		).toBe('down_blocks.0.downsamplers.0.conv.weight')
		expect(
			normalizeUNetTensorName('model.diffusion_model.middle_block.1.proj_in.weight', lcmArch),
		).toBe('mid_block.attentions.0.proj_in.weight')
		expect(
			normalizeUNetTensorName('model.diffusion_model.output_blocks.1.2.conv.weight', lcmArch),
		).toBe('up_blocks.0.upsamplers.0.conv.weight')
		expect(normalizeUNetTensorName('model.diffusion_model.out.0.weight', lcmArch)).toBe(
			'conv_norm_out.weight',
		)
		expect(normalizeUNetTensorName('down_blocks.0.resnets.0.conv1.weight', lcmArch)).toBe(
			'down_blocks.0.resnets.0.conv1.weight',
		)
		const sdxsArch: UNetArchitecture = buildDiffuserArchitecture('sdxs').unet
		expect(
			normalizeUNetTensorName('model.diffusion_model.middle_block.0.in_layers.0.weight', sdxsArch),
		).toBeUndefined()
		expect(
			normalizeUNetTensorName('first_stage_model.decoder.conv_in.weight', lcmArch),
		).toBeUndefined()
	})
})

describe('normalizeVAETensorName', () => {
	it('reverses LDM AutoencoderKL up stages, unifies all three mid-attn variants, and drops encoder weights', () => {
		const kl: VAEArchitecture = buildDiffuserArchitecture('sd1').vae
		expect(normalizeVAETensorName('first_stage_model.decoder.up.3.block.0.conv1.weight', kl)).toBe(
			'decoder.up_blocks.0.resnets.0.conv1.weight',
		)
		expect(
			normalizeVAETensorName('first_stage_model.decoder.up.0.block.1.nin_shortcut.weight', kl),
		).toBe('decoder.up_blocks.3.resnets.1.conv_shortcut.weight')
		expect(normalizeVAETensorName('first_stage_model.decoder.up.2.upsample.conv.bias', kl)).toBe(
			'decoder.up_blocks.1.upsamplers.0.conv.bias',
		)
		expect(normalizeVAETensorName('first_stage_model.decoder.mid.attn_1.q.weight', kl)).toBe(
			'decoder.mid_block.attentions.0.to_q.weight',
		)
		expect(normalizeVAETensorName('decoder.mid_block.attentions.0.query.weight', kl)).toBe(
			'decoder.mid_block.attentions.0.to_q.weight',
		)
		expect(normalizeVAETensorName('decoder.mid_block.attentions.0.to_out.0.bias', kl)).toBe(
			'decoder.mid_block.attentions.0.to_out.bias',
		)
		expect(normalizeVAETensorName('first_stage_model.encoder.conv_in.weight', kl)).toBeUndefined()
		expect(normalizeVAETensorName('quant_conv.weight', kl)).toBeUndefined()
	})

	it('maps both 0-based HF AutoencoderTiny decoder.layers and 1-based taesd_decoder.layers', () => {
		const tiny: VAEArchitecture = buildDiffuserArchitecture('sdxs').vae
		expect(normalizeVAETensorName('decoder.layers.0.weight', tiny)).toBe('decoder.conv_in.weight')
		expect(normalizeVAETensorName('decoder.layers.2.conv.0.weight', tiny)).toBe(
			'decoder.up_blocks.0.resnets.0.conv1.weight',
		)
		expect(normalizeVAETensorName('decoder.layers.4.weight', tiny)).toBe(
			'decoder.up_blocks.0.upsamplers.0.conv.weight',
		)
		expect(normalizeVAETensorName('decoder.layers.12.bias', tiny)).toBe('decoder.conv_out.bias')
		expect(normalizeVAETensorName('taesd_decoder.layers.1.weight', tiny)).toBe(
			'decoder.conv_in.weight',
		)
		expect(normalizeVAETensorName('taesd_decoder.layers.3.conv.4.bias', tiny)).toBe(
			'decoder.up_blocks.0.resnets.0.conv3.bias',
		)
		expect(normalizeVAETensorName('taesd_decoder.layers.5.weight', tiny)).toBe(
			'decoder.up_blocks.0.upsamplers.0.conv.weight',
		)
		expect(normalizeVAETensorName('taesd_decoder.layers.13.weight', tiny)).toBe(
			'decoder.conv_out.weight',
		)
		expect(normalizeVAETensorName('taesd_encoder.layers.0.weight', tiny)).toBeUndefined()
	})
})

describe('inferDiffuserArchitecture', () => {
	it('infers CLIP, UNet, and VAE topologies across sd1, sd2, lcm, and sdxs GGUF checkpoints', () => {
		for (const variant of ['sd1', 'sd2', 'lcm', 'sdxs'] as const) {
			const fixture = buildDiffuserFixture(variant, 'F16', 23)
			const header = readGGUFHeader(fixture.gguf)
			const inferred = inferDiffuserArchitecture(header.tensors, header.metadata)
			expect(inferred.clip).toStrictEqual(fixture.architecture.clip)
			expect(inferred.unet).toStrictEqual(fixture.architecture.unet)
			expect(inferred.vae).toStrictEqual(fixture.architecture.vae)
		}
	})

	it('infers linear-projection SDXS checkpoints without a middle block as 1-step trailing epsilon', () => {
		const fixture = buildDiffuserFixture('sdxs', 'F16', 25)
		const header = readGGUFHeader(fixture.gguf)
		const linearTensors = header.tensors.map((tensor) =>
			tensor.name.endsWith('.proj_in.weight') || tensor.name.endsWith('.proj_out.weight')
				? { ...tensor, dimensions: tensor.dimensions.slice(-2) }
				: tensor,
		)
		const inferred = inferDiffuserArchitecture(linearTensors, header.metadata)
		expect(inferred.unet.linear).toBe(true)
		expect(inferred.unet.middle).toBeUndefined()
		expect(inferred.schedule).toMatchObject({
			prediction: 'epsilon',
			spacing: 'trailing',
			steps: 1,
			guidance: 1,
		})
	})

	it('honors GGUF diffusion.prediction_type metadata and v_pred sentinel tensors over unet.linear', () => {
		const sd2 = buildDiffuserFixture('sd2', 'F16', 26)
		const sd2Header = readGGUFHeader(sd2.gguf)
		const epsMeta = new Map(sd2Header.metadata).set('diffusion.prediction_type', {
			encoding: 'string',
			value: 'epsilon',
		})
		expect(inferDiffuserArchitecture(sd2Header.tensors, epsMeta).schedule.prediction).toBe(
			'epsilon',
		)
		const sd1 = buildDiffuserFixture('sd1', 'F16', 27)
		const sd1Header = readGGUFHeader(sd1.gguf)
		const withSentinel: readonly GGUFTensor[] = [
			...sd1Header.tensors,
			{ name: 'v_pred', dimensions: [1], format: 'F32', offset: 0 },
		]
		expect(inferDiffuserArchitecture(withSentinel, sd1Header.metadata).schedule.prediction).toBe(
			'v',
		)
	})

	it('refuses incomplete tensor lists with the FORMAT code', () => {
		expect(captureError(() => inferDiffuserArchitecture([]))).toMatchObject({ code: 'FORMAT' })
	})
})

describe('computeDiffuserLayout', () => {
	it('returns DIFFUSER_ALIGNMENT-aligned regions sized past weightsLength and workspace bounds', () => {
		const architecture = buildDiffuserArchitecture('sd1')
		const layout = computeDiffuserLayout(architecture, 1000, 64)
		expect(layout.weights).toBe(0)
		expect(Object.keys(layout).toSorted()).toStrictEqual([
			'activations',
			'length',
			'quantized',
			'weights',
		])
		expect(layout.activations).toBe(alignOffset(1000, DIFFUSER_ALIGNMENT))
		expect(layout.activations % DIFFUSER_ALIGNMENT).toBe(0)
		expect(layout.quantized % DIFFUSER_ALIGNMENT).toBe(0)
		expect(layout.length % DIFFUSER_ALIGNMENT).toBe(0)
		expect(layout.quantized).toBeGreaterThan(layout.activations)
		expect(layout.length).toBeGreaterThan(layout.quantized)
		const wideGuidance = {
			...buildDiffuserArchitecture('lcm'),
			unet: {
				...buildDiffuserArchitecture('lcm').unet,
				guidance: 131_072,
			},
		}
		const guidanceLayout = computeDiffuserLayout(wideGuidance, 1024, 64)
		expect(guidanceLayout.length - guidanceLayout.quantized).toBeGreaterThanOrEqual(131_072 * 4)
	})

	it('refuses negative weightsLength, non-positive limit, or safe-integer overflow with the ARGUMENT code', () => {
		const architecture = buildDiffuserArchitecture('sd1')
		expect(captureError(() => computeDiffuserLayout(architecture, -1, 64))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => computeDiffuserLayout(architecture, 0, 0))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			captureError(() => computeDiffuserLayout(architecture, 0, 100_000_000_000_000)),
		).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('checkDiffuserWeights', () => {
	it('accepts packed weights across sd1, sd2, lcm, and sdxs architectures', async () => {
		for (const variant of ['sd1', 'sd2', 'lcm', 'sdxs'] as const) {
			const fixture = buildDiffuserFixture(variant, 'F16', 28)
			const [context, weights] = await loadDiffuserSource(fixture.source, 64, true)
			expect(() =>
				checkDiffuserWeights(context.architecture, weights, context.memory.buffer.byteLength),
			).not.toThrow()
		}
	})

	it('refuses cross-component mismatches, short tensor byte lengths, wrong shapes, and broken GEGLU pairs with FORMAT', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 30)
		const [context, weights] = await loadDiffuserSource(fixture.source, 64, true)
		const memoryBytes = context.memory.buffer.byteLength
		expect(
			captureError(() =>
				checkDiffuserWeights(
					{
						...context.architecture,
						unet: {
							...context.architecture.unet,
							context: context.architecture.clip.dimension * 2,
						},
					},
					weights,
					memoryBytes,
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		expect(
			captureError(() =>
				checkDiffuserWeights(
					{
						...context.architecture,
						vae: {
							...context.architecture.vae,
							channels: context.architecture.unet.channels + 1,
						},
					},
					weights,
					memoryBytes,
				),
			),
		).toMatchObject({ code: 'FORMAT' })
		const fc1 = requireValue(weights.clip.get('encoder.layers.0.mlp.fc1.weight'), 'fc1')
		const shortBytesWeights: DiffuserWeights = {
			...weights,
			clip: new Map(weights.clip).set('encoder.layers.0.mlp.fc1.weight', {
				...fc1,
				bytes: fc1.bytes - 4,
			}),
		}
		expect(
			captureError(() =>
				checkDiffuserWeights(context.architecture, shortBytesWeights, memoryBytes),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'encoder.layers.0.mlp.fc1.weight' },
		})
		const wrongShapeWeights: DiffuserWeights = {
			...weights,
			clip: new Map(weights.clip).set('encoder.layers.0.mlp.fc1.weight', {
				...fc1,
				rows: fc1.rows / 2,
				shape: [fc1.rows / 2, fc1.columns],
				bytes: fc1.bytes / 2,
			}),
		}
		expect(
			captureError(() =>
				checkDiffuserWeights(context.architecture, wrongShapeWeights, memoryBytes),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'encoder.layers.0.mlp.fc1.weight' },
		})
		const missingWeights: DiffuserWeights = {
			...weights,
			unet: new Map([...weights.unet.entries()].filter(([key]) => key !== 'conv_out.weight')),
		}
		expect(
			captureError(() => checkDiffuserWeights(context.architecture, missingWeights, memoryBytes)),
		).toMatchObject({
			code: 'FORMAT',
			context: { name: 'conv_out.weight' },
		})
		const gegluOut = requireValue(
			weights.unet.get('down_blocks.0.attentions.0.transformer_blocks.0.ff.net.2.weight'),
			'ff.net.2',
		)
		const badGegluWeights: DiffuserWeights = {
			...weights,
			unet: new Map(weights.unet).set(
				'down_blocks.0.attentions.0.transformer_blocks.0.ff.net.2.weight',
				{
					...gegluOut,
					columns: gegluOut.columns / 2,
					shape: [gegluOut.rows, gegluOut.columns / 2],
					bytes: gegluOut.bytes / 2,
				},
			),
		}
		expect(
			captureError(() => checkDiffuserWeights(context.architecture, badGegluWeights, memoryBytes)),
		).toMatchObject({
			code: 'FORMAT',
			context: {
				name: 'down_blocks.0.attentions.0.transformer_blocks.0.ff.net.2.weight',
			},
		})
	})
})

describe('readDiffuserComponent', () => {
	it('reads both single-file and sharded safetensors components identically', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 29)
		const [singleTensors, singleChunks] = await readDiffuserComponent(fixture.source.unet)
		const [shardedTensors, shardedChunks] = await readDiffuserComponent(fixture.sharded.unet)
		expect(singleChunks.length).toBe(1)
		expect(shardedChunks.length).toBe(3)
		const singleByName = new Map(singleTensors.map((tensor) => [tensor.name, tensor.bytes]))
		const shardedByName = new Map(shardedTensors.map((tensor) => [tensor.name, tensor.bytes]))
		expect(shardedByName.size).toBe(singleByName.size)
		for (const [name, bytes] of singleByName) {
			expect(shardedByName.get(name)).toStrictEqual(bytes)
		}
	})

	it('refuses sharded weights missing index.json with the ARGUMENT code', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 31)
		await expect(
			readDiffuserComponent({
				config: fixture.sharded.unet.config,
				weights: fixture.sharded.unet.weights,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('packDiffuserWeights', () => {
	it('splits OpenCLIP fused in_proj weights and aligns every tensor to DIFFUSER_ALIGNMENT', () => {
		const fixture = buildDiffuserFixture('sd2', 'F16', 37)
		const header = readGGUFHeader(fixture.gguf)
		const raw = header.tensors.map((tensor) => ({
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: tensor.format,
			bytes: fixture.gguf.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + computeTensorBytes(tensor),
			),
		}))
		const [context, weights] = packDiffuserWeights(fixture.architecture, raw, raw, raw, 64, true)
		expect(context.strict).toBe(true)
		expect(weights.clip.has('encoder.layers.0.self_attn.q_proj.weight')).toBe(true)
		expect(weights.clip.has('encoder.layers.0.self_attn.k_proj.weight')).toBe(true)
		expect(weights.clip.has('encoder.layers.0.self_attn.v_proj.weight')).toBe(true)
		for (const tensor of [
			...weights.clip.values(),
			...weights.unet.values(),
			...weights.vae.values(),
		]) {
			expect(tensor.offset % DIFFUSER_ALIGNMENT).toBe(0)
		}
	})

	it('refuses incomplete component sets, truncated tensors, and misaligned blocks with FORMAT', () => {
		const architecture = buildDiffuserArchitecture('sd1')
		expect(
			captureError(() => packDiffuserWeights(architecture, [], [], [], 64, false)),
		).toMatchObject({
			code: 'FORMAT',
			context: { clip: 0, unet: 0, vae: 0 },
		})
		expect(
			captureError(() =>
				packDiffuserWeights(
					architecture,
					[
						{
							name: 'embeddings.token_embedding.weight',
							dimensions: [16, 4],
							format: 'F16',
							bytes: new Uint8Array(10),
						},
					],
					[],
					[],
					64,
					false,
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: { expected: 128, actual: 10 },
		})
		expect(
			captureError(() =>
				packDiffuserWeights(
					architecture,
					[
						{
							name: 'embeddings.token_embedding.weight',
							dimensions: [16, 4],
							format: 'Q8_0',
							bytes: new Uint8Array(68),
						},
					],
					[],
					[],
					64,
					false,
				),
			),
		).toMatchObject({ code: 'FORMAT', context: { format: 'Q8_0' } })
	})

	it('refuses memory budgets past KERNEL_PAGES with InferError ARGUMENT instead of RangeError', () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 39)
		const header = readGGUFHeader(fixture.gguf)
		const raw = header.tensors.map((tensor) => ({
			name: tensor.name,
			dimensions: tensor.dimensions,
			format: tensor.format,
			bytes: fixture.gguf.subarray(
				header.offset + tensor.offset,
				header.offset + tensor.offset + computeTensorBytes(tensor),
			),
		}))
		const fault = captureError(() =>
			packDiffuserWeights(fixture.architecture, raw, raw, raw, 10_000_000, false),
		)
		expect(isInferError(fault)).toBe(true)
		expect(fault).toMatchObject({
			code: 'ARGUMENT',
			context: { limit: 10_000_000 },
		})
		expect(
			isInferError(fault) &&
				typeof fault.context?.['pages'] === 'number' &&
				fault.context['pages'] > KERNEL_PAGES,
		).toBe(true)
	})
})

describe('loadDiffuserSource', () => {
	it('loads HF single, HF sharded, and GGUF checkpoints into matching permuted OHWI weights across CLIP, UNet, and VAE', async () => {
		for (const variant of ['sd1', 'sd2', 'lcm', 'sdxs'] as const) {
			const fixture = buildDiffuserFixture(variant, 'F16', 41)
			const [hfContext, hfWeights, hfDigest, hfTokenizer] = await loadDiffuserSource(
				fixture.source,
				64,
				true,
			)
			const [shardedContext, shardedWeights] = await loadDiffuserSource(fixture.sharded, 64, true)
			const [ggufContext, ggufWeights, ggufDigest, ggufTokenizer] = await loadDiffuserSource(
				new MemorySource(fixture.gguf),
				64,
				true,
			)
			expect(hfDigest).toMatch(/^[0-9a-f]{64}$/u)
			expect(ggufDigest).toMatch(/^[0-9a-f]{64}$/u)
			expect(hfTokenizer?.tokens).toStrictEqual(CLIP_FIXTURE_TOKENS)
			expect(ggufTokenizer?.tokens).toStrictEqual(CLIP_FIXTURE_TOKENS)
			expect(shardedWeights.unet.size).toBe(hfWeights.unet.size)
			expect(ggufWeights.clip.size).toBe(hfWeights.clip.size)
			expect(ggufWeights.unet.size).toBe(hfWeights.unet.size)
			expect(ggufWeights.vae.size).toBe(hfWeights.vae.size)
			const hfBuf = new Uint8Array(hfContext.memory.buffer)
			const shardedBuf = new Uint8Array(shardedContext.memory.buffer)
			const ggufBuf = new Uint8Array(ggufContext.memory.buffer)
			for (const [name, hfTensor] of hfWeights.clip) {
				const ggufTensor = ggufWeights.clip.get(name)
				expect(ggufTensor).toBeDefined()
				expect(
					ggufBuf.subarray(
						ggufTensor?.offset ?? 0,
						(ggufTensor?.offset ?? 0) + (ggufTensor?.bytes ?? 0),
					),
				).toStrictEqual(hfBuf.subarray(hfTensor.offset, hfTensor.offset + hfTensor.bytes))
			}
			for (const [name, hfTensor] of hfWeights.unet) {
				const shardedTensor = shardedWeights.unet.get(name)
				expect(shardedTensor).toBeDefined()
				expect(
					shardedBuf.subarray(
						shardedTensor?.offset ?? 0,
						(shardedTensor?.offset ?? 0) + (shardedTensor?.bytes ?? 0),
					),
				).toStrictEqual(hfBuf.subarray(hfTensor.offset, hfTensor.offset + hfTensor.bytes))
				const ggufTensor = ggufWeights.unet.get(name)
				expect(ggufTensor).toBeDefined()
				expect(
					ggufBuf.subarray(
						ggufTensor?.offset ?? 0,
						(ggufTensor?.offset ?? 0) + (ggufTensor?.bytes ?? 0),
					),
				).toStrictEqual(hfBuf.subarray(hfTensor.offset, hfTensor.offset + hfTensor.bytes))
			}
			for (const [name, hfTensor] of hfWeights.vae) {
				const ggufTensor = ggufWeights.vae.get(name)
				expect(ggufTensor).toBeDefined()
				expect(
					ggufBuf.subarray(
						ggufTensor?.offset ?? 0,
						(ggufTensor?.offset ?? 0) + (ggufTensor?.bytes ?? 0),
					),
				).toStrictEqual(hfBuf.subarray(hfTensor.offset, hfTensor.offset + hfTensor.bytes))
			}
		}
	})

	it('loads a combined single-file safetensors checkpoint with undefined tokenizer and matching weights', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 42)
		const header = readGGUFHeader(fixture.gguf)
		const combinedSafetensors = buildFixtureSafetensors(
			header.tensors.map((tensor) => ({
				name: tensor.name,
				dtype: tensor.format === 'BF16' || tensor.format === 'F32' ? tensor.format : 'F16',
				shape: tensor.dimensions.toReversed(),
				bytes: fixture.gguf.subarray(
					header.offset + tensor.offset,
					header.offset + tensor.offset + computeTensorBytes(tensor),
				),
			})),
		)
		const [sfContext, sfWeights, sfDigest, sfTokenizer] = await loadDiffuserSource(
			new MemorySource(combinedSafetensors),
			64,
			true,
		)
		const [hfContext, hfWeights] = await loadDiffuserSource(fixture.source, 64, true)
		expect(sfDigest).toMatch(/^[0-9a-f]{64}$/u)
		expect(sfTokenizer).toBeUndefined()
		expect(sfWeights.clip.size).toBe(hfWeights.clip.size)
		expect(sfWeights.unet.size).toBe(hfWeights.unet.size)
		expect(sfWeights.vae.size).toBe(hfWeights.vae.size)
		const sfBuf = new Uint8Array(sfContext.memory.buffer)
		const hfBuf = new Uint8Array(hfContext.memory.buffer)
		for (const [name, hfTensor] of hfWeights.vae) {
			const sfTensor = sfWeights.vae.get(name)
			expect(sfTensor).toBeDefined()
			expect(
				sfBuf.subarray(sfTensor?.offset ?? 0, (sfTensor?.offset ?? 0) + (sfTensor?.bytes ?? 0)),
			).toStrictEqual(hfBuf.subarray(hfTensor.offset, hfTensor.offset + hfTensor.bytes))
		}
	})

	it('loads quantized Q8_0 and Q4_K GGUF checkpoints and refuses aborted signals with ABORT', async () => {
		const q8 = buildDiffuserFixture('sd1', 'Q8_0', 43)
		const [, q8Weights] = await loadDiffuserSource(new MemorySource(q8.gguf), 64, false)
		expect([...q8Weights.clip.values()].some((tensor) => tensor.format === 'Q8_0')).toBe(true)
		const q4 = buildDiffuserFixture('sd1', 'Q4_K', 47)
		const [, q4Weights] = await loadDiffuserSource(new MemorySource(q4.gguf), 64, false)
		expect([...q4Weights.clip.values()].some((tensor) => tensor.format === 'Q4_K')).toBe(true)
		await expect(
			loadDiffuserSource(q8.source, 64, true, AbortSignal.abort()),
		).rejects.toMatchObject({ code: 'ABORT' })

		const header = readGGUFHeader(q8.gguf)
		const rawData = q8.gguf.subarray(header.offset)
		const dupMeta = new Map(header.metadata)
		dupMeta.set('tokenizer.ggml.tokens', {
			encoding: 'array',
			element: 'string',
			value: ['<|startoftext|>', '<|startoftext|>', '<|endoftext|>'],
		})
		await expect(
			loadDiffuserSource(new MemorySource(buildGGUF(dupMeta, header.tensors, rawData)), 64, false),
		).rejects.toMatchObject({ code: 'FORMAT' })

		const sameBoundaryMeta = new Map(header.metadata)
		sameBoundaryMeta.set('tokenizer.ggml.bos_token_id', {
			encoding: 'uint32',
			value: 1,
		})
		sameBoundaryMeta.set('tokenizer.ggml.eos_token_id', {
			encoding: 'uint32',
			value: 1,
		})
		await expect(
			loadDiffuserSource(
				new MemorySource(buildGGUF(sameBoundaryMeta, header.tensors, rawData)),
				64,
				false,
			),
		).rejects.toMatchObject({ code: 'FORMAT' })
	})

	it('defaults LCM Hugging Face scheduler_config.json without steps or guidance to 4 steps and guidance 8', async () => {
		const lcm = buildDiffuserFixture('lcm', 'F16', 49)
		const [context] = await loadDiffuserSource(lcm.source, 64, true)
		expect(context.architecture.schedule.steps).toBe(4)
		expect(context.architecture.schedule.guidance).toBe(8)
	})
})

describe('computeDiffuserAlphas', () => {
	it('computes monotonically decreasing scaled-linear alphas_cumprod and exact zero-terminal-SNR rescaling', () => {
		const options: DiffuserScheduleOptions = {
			prediction: 'epsilon',
			timesteps: 1000,
			start: 0.00085,
			end: 0.012,
			spacing: 'linspace',
			rescale: false,
			steps: 20,
			guidance: 7.5,
		}
		const base = computeDiffuserAlphas(options)
		expect(base.length).toBe(1000)
		expect(base[0]).toBeCloseTo(1 - 0.00085, 12)
		expect(base[999]).toBeCloseTo(0.004660095, 6)
		for (let t = 1; t < base.length; t += 1) {
			expect(base[t] ?? 1).toBeLessThan(base[t - 1] ?? 0)
		}
		const zeroSnr = computeDiffuserAlphas({ ...options, rescale: true })
		expect(zeroSnr[0]).toBeCloseTo(base[0] ?? 0, 12)
		expect(zeroSnr[999]).toBe(0)
	})

	it('refuses invalid timestep counts or beta bounds with the ARGUMENT code', () => {
		const base = buildDiffuserArchitecture('sd1').schedule
		expect(captureError(() => computeDiffuserAlphas({ ...base, timesteps: 0 }))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(
			captureError(() => computeDiffuserAlphas({ ...base, start: 0.05, end: 0.01 })),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('computeScheduleTimesteps', () => {
	it('produces exact leading, linspace, and trailing descending timestep sequences', () => {
		const base = buildDiffuserArchitecture('sd1').schedule
		expect(computeScheduleTimesteps({ ...base, spacing: 'leading' }, 4)).toStrictEqual([
			750, 500, 250, 0,
		])
		expect(computeScheduleTimesteps({ ...base, spacing: 'linspace' }, 4)).toStrictEqual([
			999, 666, 333, 0,
		])
		expect(computeScheduleTimesteps({ ...base, spacing: 'trailing' }, 4)).toStrictEqual([
			999, 749, 499, 249,
		])
		expect(computeScheduleTimesteps({ ...base, spacing: 'trailing' }, 1)).toStrictEqual([999])
	})

	it('refuses zero or out-of-range step counts with the ARGUMENT code', () => {
		const base = buildDiffuserArchitecture('sd1').schedule
		expect(captureError(() => computeScheduleTimesteps(base, 0))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => computeScheduleTimesteps(base, 1001))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('buildEulerSteps', () => {
	it('computes exact Euler coefficients across epsilon, v, and sample predictions', () => {
		const base: DiffuserScheduleOptions = {
			prediction: 'epsilon',
			timesteps: 1000,
			start: 0.00085,
			end: 0.012,
			spacing: 'trailing',
			rescale: false,
			steps: 1,
			guidance: 1,
		}
		const eps = buildEulerSteps(base, 1)
		const alphas = computeDiffuserAlphas(base)
		const sigma0 = Math.sqrt((1 - (alphas[999] ?? 0)) / (alphas[999] ?? 1))
		expect(eps.scale).toBeCloseTo(sigma0, 10)
		expect(eps.steps[0]?.state).toBe(1)
		expect(eps.steps[0]?.output).toBeCloseTo(-sigma0, 10)
		expect(eps.steps[0]?.input).toBeCloseTo(1 / Math.hypot(sigma0, 1), 10)
		expect(eps.steps[0]?.noise).toBe(0)

		const leadingSched = buildEulerSteps({ ...base, spacing: 'leading' }, 4)
		const sigmaLeading = Math.sqrt((1 - (alphas[750] ?? 0)) / (alphas[750] ?? 1))
		expect(leadingSched.scale).toBeCloseTo(Math.hypot(sigmaLeading, 1), 10)

		const vSched = buildEulerSteps({ ...base, prediction: 'v' }, 1)
		expect(vSched.steps[0]?.state).toBeCloseTo(1 / (sigma0 * sigma0 + 1), 10)
		expect(vSched.steps[0]?.output).toBeCloseTo(-sigma0 / Math.hypot(sigma0, 1), 10)

		const sampleSched = buildEulerSteps({ ...base, prediction: 'sample', spacing: 'linspace' }, 1)
		expect(sampleSched.scale).toBeCloseTo(sigma0, 10)
		expect(sampleSched.steps[0]?.state).toBeCloseTo(0, 10)
		expect(sampleSched.steps[0]?.output).toBeCloseTo(1, 10)
	})
})

describe('buildDDIMSteps', () => {
	it('computes exact deterministic DDIM coefficients across epsilon, v, and sample predictions', () => {
		const base: DiffuserScheduleOptions = {
			prediction: 'epsilon',
			timesteps: 1000,
			start: 0.00085,
			end: 0.012,
			spacing: 'linspace',
			rescale: false,
			steps: 2,
			guidance: 7.5,
		}
		const alphas = computeDiffuserAlphas(base)
		const a0 = Math.sqrt(alphas[999] ?? 0)
		const b0 = Math.sqrt(1 - (alphas[999] ?? 0))
		const a1 = Math.sqrt(alphas[0] ?? 1)
		const b1 = Math.sqrt(1 - (alphas[0] ?? 1))

		const eps = buildDDIMSteps(base, 2)
		expect(eps.scale).toBe(1)
		expect(eps.steps[0]?.state).toBeCloseTo(a1 / a0, 10)
		expect(eps.steps[0]?.output).toBeCloseTo(b1 - (a1 * b0) / a0, 10)
		expect(eps.steps[1]?.noise).toBe(0)

		const vSched = buildDDIMSteps({ ...base, prediction: 'v', rescale: true }, 2)
		expect(vSched.steps[0]?.state).toBeCloseTo(b1, 10)
		expect(vSched.steps[0]?.output).toBeCloseTo(-a1, 10)

		const sampleSched = buildDDIMSteps({ ...base, prediction: 'sample' }, 2)
		expect(sampleSched.steps[0]?.state).toBeCloseTo(b1 / b0, 10)
		expect(sampleSched.steps[0]?.output).toBeCloseTo(a1 - (b1 * a0) / b0, 10)
	})
})

describe('buildLCMSteps', () => {
	it('derives non-zero LCM timesteps over the 50-step grid with ancestral noise on intermediate steps and non-zero output on the final step', () => {
		const lcm = buildDiffuserArchitecture('lcm').schedule
		const built = buildLCMSteps(lcm, 4)
		expect(built.scale).toBe(1)
		expect(built.steps.map((step) => step.timestep)).toStrictEqual([999, 759, 499, 259])
		expect(built.steps[0]?.noise).toBeGreaterThan(0)
		expect(built.steps[1]?.noise).toBeGreaterThan(0)
		expect(built.steps[2]?.noise).toBeGreaterThan(0)
		expect(built.steps[3]?.noise).toBe(0)
		expect(Math.abs(built.steps[3]?.output ?? 0)).toBeGreaterThan(0)

		const single = buildLCMSteps(lcm, 1)
		expect(single.steps.map((step) => step.timestep)).toStrictEqual([999])
		expect(single.steps[0]?.noise).toBe(0)
		expect(Math.abs(single.steps[0]?.output ?? 0)).toBeGreaterThan(0)
	})
})

describe('resolveDiffuserSchedule', () => {
	it('selects LCM for guidance-distilled UNets, Euler for trailing spacing, DDIM otherwise, or caller override', () => {
		const lcm = resolveDiffuserSchedule(buildDiffuserArchitecture('lcm'), {
			prompt: 'cat',
		})
		expect(lcm.steps[0]?.noise).toBeGreaterThan(0)

		const sdxs = resolveDiffuserSchedule(buildDiffuserArchitecture('sdxs'), { prompt: 'cat' })
		expect(sdxs.scale).toBeGreaterThan(1)
		expect(sdxs.steps.length).toBe(1)

		const sd1 = resolveDiffuserSchedule(buildDiffuserArchitecture('sd1'), {
			prompt: 'cat',
			steps: 3,
		})
		expect(sd1.scale).toBe(1)
		expect(sd1.steps.length).toBe(3)
		expect(sd1.steps[0]?.noise).toBe(0)

		const custom: DiffuserSchedule = {
			scale: 2,
			steps: [
				{
					timestep: 500,
					input: 0.5,
					state: 0.5,
					output: -0.5,
					noise: 0,
				},
			],
		}
		expect(
			resolveDiffuserSchedule(buildDiffuserArchitecture('sd1'), {
				prompt: 'cat',
				schedule: custom,
			}),
		).toBe(custom)
	})

	it('refuses an empty explicit schedule with the ARGUMENT code', () => {
		expect(
			captureError(() =>
				resolveDiffuserSchedule(buildDiffuserArchitecture('sd1'), {
					prompt: 'cat',
					schedule: { scale: 1, steps: [] },
				}),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('sampleDiffuserNoise', () => {
	it('produces deterministic standard-normal noise separated by seed, step, and stream', () => {
		const initial = sampleDiffuserNoise(256, 42, 0, DIFFUSER_NOISE_STREAM)
		const repeat = sampleDiffuserNoise(256, 42, 0, DIFFUSER_NOISE_STREAM)
		const stepNoise = sampleDiffuserNoise(256, 42, 0, DIFFUSER_STEP_STREAM)
		const nextStep = sampleDiffuserNoise(256, 42, 1, DIFFUSER_STEP_STREAM)
		const otherSeed = sampleDiffuserNoise(256, 43, 0, DIFFUSER_NOISE_STREAM)
		expect(initial).toStrictEqual(repeat)
		expect(initial).not.toStrictEqual(stepNoise)
		expect(stepNoise).not.toStrictEqual(nextStep)
		expect(initial).not.toStrictEqual(otherSeed)
		const odd = sampleDiffuserNoise(7, 42, 0, DIFFUSER_NOISE_STREAM)
		expect(odd).toStrictEqual(initial.subarray(0, 7))
		let sum = 0
		let sq = 0
		for (let i = 0; i < initial.length; i += 1) {
			const v = initial[i] ?? 0
			expect(Number.isFinite(v)).toBe(true)
			sum += v
			sq += v * v
		}
		const mean = sum / initial.length
		const variance = sq / initial.length - mean * mean
		expect(Math.abs(mean)).toBeLessThan(0.25)
		expect(variance).toBeGreaterThan(0.6)
		expect(variance).toBeLessThan(1.5)
	})

	it('pins one (seed, step, stream) quad directly to computeWGSLPhilox and DIFFUSER_NOISE_KEY', () => {
		const seed = 42
		const step = 3
		const stream = DIFFUSER_STEP_STREAM
		const actual = sampleDiffuserNoise(4, seed, step, stream)
		const [w0, w1, w2, w3] = computeWGSLPhilox([0, step, stream, 0], [seed, DIFFUSER_NOISE_KEY])
		const open0 = Math.fround((Math.fround(w0 >>> 9) + 0.5) * 1.1920928955078125e-7)
		const unit0 = Math.fround(Math.fround(w1 >>> 8) * 5.960464477539063e-8)
		const radius0 = Math.fround(Math.sqrt(Math.fround(-2.0 * Math.fround(Math.log(open0)))))
		const angle0 = Math.fround(6.283185307179586 * unit0)
		const open1 = Math.fround((Math.fround(w2 >>> 9) + 0.5) * 1.1920928955078125e-7)
		const unit1 = Math.fround(Math.fround(w3 >>> 8) * 5.960464477539063e-8)
		const radius1 = Math.fround(Math.sqrt(Math.fround(-2.0 * Math.fround(Math.log(open1)))))
		const angle1 = Math.fround(6.283185307179586 * unit1)
		expect(Array.from(actual)).toStrictEqual([
			Math.fround(radius0 * Math.fround(Math.cos(angle0))),
			Math.fround(radius0 * Math.fround(Math.sin(angle0))),
			Math.fround(radius1 * Math.fround(Math.cos(angle1))),
			Math.fround(radius1 * Math.fround(Math.sin(angle1))),
		])
	})

	it('refuses negative counts or out-of-range seeds with the ARGUMENT code', () => {
		expect(captureError(() => sampleDiffuserNoise(-1, 1))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => sampleDiffuserNoise(4, -1))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => sampleDiffuserNoise(4, 1, -1))).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('computeTimestepEmbedding', () => {
	it('matches FP64 reference for both UNet timesteps and LCM guidance embeddings within 1e-5', () => {
		const tCpu = computeTimestepEmbedding(500, 32, true, 0)
		const tRef = computeReferenceTimestep(500, 32, true, 0)
		expect(tCpu.length).toBe(32)
		for (let i = 0; i < 32; i += 1) {
			expect(Math.abs((tCpu[i] ?? 0) - (tRef[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
		const gCpu = computeTimestepEmbedding(7000, 16, false, 1)
		const gRef = computeReferenceTimestep(7000, 16, false, 1)
		expect(gCpu.length).toBe(16)
		for (let i = 0; i < 16; i += 1) {
			expect(Math.abs((gCpu[i] ?? 0) - (gRef[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
	})

	it('refuses odd dimensions, non-finite values, or degenerate denominator with ARGUMENT', () => {
		expect(captureError(() => computeTimestepEmbedding(10, 15))).toMatchObject({ code: 'ARGUMENT' })
		expect(captureError(() => computeTimestepEmbedding(Number.NaN, 16))).toMatchObject({
			code: 'ARGUMENT',
		})
		expect(captureError(() => computeTimestepEmbedding(10, 2, false, 1))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('buildHalfTable', () => {
	it('matches widenHalf across all 65,536 IEEE 754 half-precision bit patterns', () => {
		const table = buildHalfTable()
		expect(table.length).toBe(65_536)
		expect(table[0x3c00]).toBe(1)
		expect(table[0xbc00]).toBe(-1)
		expect(Object.is(table[0x8000], -0)).toBe(true)
		expect(table[0x7c00]).toBe(Number.POSITIVE_INFINITY)
		expect(Number.isNaN(table[0x7e00])).toBe(true)
		for (let bits = 0; bits < 65_536; bits += 257) {
			const expected = widenHalf(bits)
			const actual = table[bits] ?? 0
			expect(Object.is(actual, expected)).toBe(true)
		}
	})
})

describe('checkDiffuserOptions', () => {
	it('accepts valid loaded diffuser options and refuses mismatched digest, tokenizer, or memory', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 53)
		const [context, weights, digest, tokenizerOptions] = await loadDiffuserSource(
			fixture.source,
			64,
			true,
		)
		const requiredTokenizerOptions = requireValue(tokenizerOptions, 'diffuser tokenizer options')
		expect(requiredTokenizerOptions).toMatchObject({
			tokens: CLIP_FIXTURE_TOKENS,
			merges: CLIP_FIXTURE_MERGES,
		})
		const tokenizer = new CLIPTokenizer(requiredTokenizerOptions)
		expect(() => checkDiffuserOptions({ context, weights, tokenizer, digest })).not.toThrow()
		expect(
			captureError(() => Reflect.apply(checkDiffuserOptions, undefined, [null])),
		).toMatchObject({ code: 'ARGUMENT', context: { options: 'object' } })
		expect(
			captureError(() =>
				checkDiffuserOptions({
					context,
					weights,
					tokenizer,
					digest: 'bad',
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { digest: 'bad' } })
		const mismatchedTokenizer = new CLIPTokenizer({
			tokens: [...CLIP_FIXTURE_TOKENS, 'extra</w>'],
			merges: CLIP_FIXTURE_MERGES,
			begin: tokenizer.begin,
			end: tokenizer.end,
			pad: tokenizer.pad,
			length: tokenizer.length,
		})
		expect(
			captureError(() =>
				checkDiffuserOptions({
					context,
					weights,
					tokenizer: mismatchedTokenizer,
					digest,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: {
				vocabulary: mismatchedTokenizer.vocabulary,
				expected: context.architecture.clip.vocabulary,
			},
		})
		expect(
			captureError(() =>
				checkDiffuserOptions({
					context: {
						...context,
						architecture: {
							...context.architecture,
							unet: {
								...context.architecture.unet,
								context: context.architecture.clip.dimension + 8,
							},
						},
					},
					weights,
					tokenizer,
					digest,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: {
				context: context.architecture.clip.dimension + 8,
				dimension: context.architecture.clip.dimension,
			},
		})
		expect(
			captureError(() =>
				checkDiffuserOptions({
					context: {
						...context,
						architecture: {
							...context.architecture,
							vae: {
								...context.architecture.vae,
								channels: context.architecture.unet.channels + 1,
							},
						},
					},
					weights,
					tokenizer,
					digest,
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: {
				unet: context.architecture.unet.channels,
				vae: context.architecture.unet.channels + 1,
			},
		})
		expect(
			captureError(() =>
				checkDiffuserOptions({
					context: {
						...context,
						memory: new WebAssembly.Memory({
							initial: 0,
							maximum: 0,
						}),
					},
					weights,
					tokenizer,
					digest,
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { bytes: 0 } })
	})
})

describe('checkDiffuserRequest', () => {
	it('accepts stride-aligned requests within limit and refuses misaligned, oversized, or invalid requests', () => {
		const architecture = buildDiffuserArchitecture('sd1')
		expect(() =>
			checkDiffuserRequest(
				{
					prompt: 'a red apple',
					width: 32,
					height: 64,
					steps: 4,
					guidance: 7.5,
					seed: 42,
				},
				architecture,
				64,
			),
		).not.toThrow()
		expect(
			captureError(() => Reflect.apply(checkDiffuserRequest, undefined, [null, architecture, 64])),
		).toMatchObject({ code: 'ARGUMENT', context: { request: 'object' } })
		expect(
			captureError(() => checkDiffuserRequest({ prompt: 'a' }, architecture, 0)),
		).toMatchObject({ code: 'ARGUMENT', context: { limit: 0 } })
		expect(
			captureError(() =>
				checkDiffuserRequest({ prompt: 'a', width: 24, height: 32 }, architecture, 64),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { width: 24, stride: 16 },
		})
		expect(
			captureError(() =>
				checkDiffuserRequest({ prompt: 'a', width: 128, height: 32 }, architecture, 64),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { width: 128, limit: 64 },
		})
		expect(
			captureError(() => checkDiffuserRequest({ prompt: 'a', guidance: -1 }, architecture, 64)),
		).toMatchObject({ code: 'ARGUMENT', context: { guidance: -1 } })
		expect(
			captureError(() => checkDiffuserRequest({ prompt: 'a', steps: 0 }, architecture, 64)),
		).toMatchObject({ code: 'ARGUMENT', context: { steps: 0 } })
	})
})

describe('computeGroupNorm', () => {
	it('matches FP64 NCHW reference GroupNorm within 1e-5 including large-offset cancellation inputs', () => {
		const random = seededRandom(59)
		const height = 4
		const width = 4
		const pixels = height * width
		const channels = 8
		const groups = 4
		const epsilon = 1e-6
		const nhwc = Float32Array.from({ length: pixels * channels }, () => 1000 + (random() * 2 - 1))
		const weight = Float32Array.from({ length: channels }, () => 0.5 + random())
		const bias = Float32Array.from({ length: channels }, () => random() - 0.5)
		const actual = computeGroupNorm(nhwc, weight, bias, pixels, channels, groups, epsilon)
		const nchw = new Float64Array(pixels * channels)
		for (let c = 0; c < channels; c += 1) {
			for (let p = 0; p < pixels; p += 1) {
				nchw[c * pixels + p] = nhwc[p * channels + c] ?? 0
			}
		}
		const ref = computeReferenceGroupNorm(
			nchw,
			channels,
			height,
			width,
			groups,
			Float64Array.from(weight),
			Float64Array.from(bias),
			epsilon,
		)
		for (let p = 0; p < pixels; p += 1) {
			for (let c = 0; c < channels; c += 1) {
				expect(
					Math.abs((actual[p * channels + c] ?? 0) - (ref[c * pixels + p] ?? 0)),
				).toBeLessThanOrEqual(1e-5)
			}
		}
	})

	it('refuses non-divisible groups or short buffers with the ARGUMENT code', () => {
		expect(
			captureError(() =>
				computeGroupNorm(
					new Float32Array(16),
					new Float32Array(6),
					new Float32Array(6),
					2,
					6,
					4,
					1e-5,
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('computeLayerNorm', () => {
	it('matches FP64 reference LayerNorm within 1e-5 and refuses short buffers with ARGUMENT', () => {
		const random = seededRandom(61)
		const rows = 5
		const width = 16
		const input = Float32Array.from({ length: rows * width }, () => random() * 6 - 3)
		const weight = Float32Array.from({ length: width }, () => 0.8 + random() * 0.4)
		const bias = Float32Array.from({ length: width }, () => random() - 0.5)
		const actual = computeLayerNorm(input, weight, bias, rows, width, 1e-5)
		const ref = computeReferenceLayerNorm(
			Float64Array.from(input),
			rows,
			width,
			Float64Array.from(weight),
			Float64Array.from(bias),
			1e-5,
		)
		for (let i = 0; i < actual.length; i += 1) {
			expect(Math.abs((actual[i] ?? 0) - (ref[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
		expect(
			captureError(() =>
				computeLayerNorm(new Float32Array(2), new Float32Array(4), new Float32Array(4), 1, 4, 1e-5),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('computeSiLU', () => {
	it('evaluates x / (1 + exp(-x)) within 1e-5 across negative, zero, and positive inputs', () => {
		const input = Float32Array.of(-8, -1.5, 0, 1.5, 8)
		const actual = computeSiLU(input)
		for (let i = 0; i < input.length; i += 1) {
			const x = input[i] ?? 0
			const expected = x / (1 + Math.exp(-x))
			expect(Math.abs((actual[i] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
		}
	})
})

describe('computeReLU', () => {
	it('zeroes negative inputs and preserves non-negative values verbatim', () => {
		expect(Array.from(computeReLU(Float32Array.of(-3.5, -0, 0, 2.25)))).toStrictEqual([
			0, 0, 0, 2.25,
		])
	})
})

describe('computeQuickGELU', () => {
	it('evaluates x / (1 + exp(-1.702 * x)) within 1e-5 across symmetric inputs', () => {
		const input = Float32Array.of(-6, -1, 0, 1, 6)
		const actual = computeQuickGELU(input)
		for (let i = 0; i < input.length; i += 1) {
			const x = input[i] ?? 0
			const expected = x / (1 + Math.exp(-1.702 * x))
			expect(Math.abs((actual[i] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
		}
	})
})

describe('computeExactGELU', () => {
	it('evaluates exact erf-based Gaussian GELU within 1e-5 at analytic points', () => {
		const input = Float32Array.of(-4, -1, 0, 1, 4)
		const actual = computeExactGELU(input)
		const expected = [-0.000126685, -0.158655254, 0, 0.841344746, 3.999873315]
		for (let i = 0; i < input.length; i += 1) {
			expect(Math.abs((actual[i] ?? 0) - (expected[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
	})
})

describe('computeGEGLU', () => {
	it('matches FP64 reference GEGLU within 1e-5 and refuses short inputs with ARGUMENT', () => {
		const random = seededRandom(67)
		const rows = 4
		const inner = 8
		const input = Float32Array.from({ length: rows * inner * 2 }, () => random() * 6 - 3)
		const actual = computeGEGLU(input, rows, inner)
		const ref = computeReferenceGEGLU(Float64Array.from(input), rows, inner)
		for (let i = 0; i < actual.length; i += 1) {
			expect(Math.abs((actual[i] ?? 0) - (ref[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
		expect(captureError(() => computeGEGLU(new Float32Array(3), 1, 2))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('upsampleNearest2x', () => {
	it('matches FP64 NCHW reference 2x nearest upsampling bit-for-bit and refuses invalid shapes', () => {
		const random = seededRandom(71)
		const height = 3
		const width = 4
		const channels = 5
		const nhwc = Float32Array.from({ length: height * width * channels }, () =>
			Math.fround(random() * 4 - 2),
		)
		const actual = upsampleNearest2x(nhwc, height, width, channels)
		const nchw = new Float64Array(nhwc.length)
		for (let c = 0; c < channels; c += 1) {
			for (let pos = 0; pos < height * width; pos += 1) {
				nchw[c * height * width + pos] = nhwc[pos * channels + c] ?? 0
			}
		}
		const ref = computeReferenceUpsample2x(nchw, channels, height, width)
		const outPlane = height * 2 * width * 2
		for (let pos = 0; pos < outPlane; pos += 1) {
			for (let c = 0; c < channels; c += 1) {
				expect(actual[pos * channels + c]).toBe(ref[c * outPlane + pos])
			}
		}
		expect(captureError(() => upsampleNearest2x(new Float32Array(1), 2, 2, 2))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('concatChannels', () => {
	it('interleaves left and right NHWC channels per pixel and refuses mismatched lengths', () => {
		const left = Float32Array.of(1, 2, 10, 20)
		const right = Float32Array.of(3, 4, 5, 30, 40, 50)
		expect(Array.from(concatChannels(left, right, 2, 2, 3))).toStrictEqual([
			1, 2, 3, 4, 5, 10, 20, 30, 40, 50,
		])
		expect(captureError(() => concatChannels(left, right, 3, 2, 3))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('attendDiffuser', () => {
	it('matches FP64 reference attention within 1e-5 for both full cross-attention and causal self-attention', () => {
		const random = seededRandom(73)
		const qLen = 6
		const kvLen = 8
		const heads = 2
		const head = 8
		const width = heads * head
		const q = Float32Array.from({ length: qLen * width }, () => random() * 2 - 1)
		const k = Float32Array.from({ length: kvLen * width }, () => random() * 2 - 1)
		const v = Float32Array.from({ length: kvLen * width }, () => random() * 2 - 1)
		const fullActual = attendDiffuser(q, k, v, qLen, kvLen, heads, head, false)
		const fullRef = computeReferenceAttention(
			Float64Array.from(q),
			Float64Array.from(k),
			Float64Array.from(v),
			qLen,
			kvLen,
			heads,
			head,
			false,
		)
		for (let i = 0; i < fullActual.length; i += 1) {
			expect(Math.abs((fullActual[i] ?? 0) - (fullRef[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
		const causalActual = attendDiffuser(q, q, q, qLen, qLen, heads, head, true)
		const causalRef = computeReferenceAttention(
			Float64Array.from(q),
			Float64Array.from(q),
			Float64Array.from(q),
			qLen,
			qLen,
			heads,
			head,
			true,
		)
		for (let i = 0; i < causalActual.length; i += 1) {
			expect(Math.abs((causalActual[i] ?? 0) - (causalRef[i] ?? 0))).toBeLessThanOrEqual(1e-5)
		}
	})

	it('refuses invalid head dimensions or short input buffers with the ARGUMENT code', () => {
		expect(
			captureError(() =>
				attendDiffuser(
					new Float32Array(4),
					new Float32Array(4),
					new Float32Array(4),
					1,
					1,
					0,
					4,
					false,
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('packIm2ColStrip', () => {
	it('packs NHWC patches whose dot product with OHWI weights matches FP64 NCHW Conv2d within 1e-5', () => {
		const random = seededRandom(79)
		const h = 4
		const w = 4
		const ic = 3
		const oc = 2
		const kh = 3
		const kw = 3
		const stride = 2
		const pad = 1
		const outH = Math.floor((h + 2 * pad - kh) / stride) + 1
		const outW = Math.floor((w + 2 * pad - kw) / stride) + 1
		const nhwc = Float32Array.from({ length: h * w * ic }, () => Math.fround(random() * 2 - 1))
		const oihw = Array.from({ length: oc * ic * kh * kw }, () => Math.fround(random() * 2 - 1))
		const ohwiBytes = permuteConvWeights(encodeFixtureValues(oihw, 'F32'), [oc, ic, kh, kw], 'F32')
		const ohwi = new Float32Array(ohwiBytes.buffer)
		const strip = packIm2ColStrip(nhwc, h, w, ic, kh, kw, stride, pad, 0, outH, outW)
		const nchw = new Float64Array(h * w * ic)
		for (let c = 0; c < ic; c += 1) {
			for (let pos = 0; pos < h * w; pos += 1) {
				nchw[c * h * w + pos] = nhwc[pos * ic + c] ?? 0
			}
		}
		const ref = computeReferenceConv2d(
			nchw,
			ic,
			h,
			w,
			Float64Array.from(oihw),
			oc,
			kh,
			kw,
			stride,
			pad,
		)
		const cols = kh * kw * ic
		for (let pos = 0; pos < outH * outW; pos += 1) {
			for (let o = 0; o < oc; o += 1) {
				let acc = 0
				for (let k = 0; k < cols; k += 1) {
					acc += (strip[pos * cols + k] ?? 0) * (ohwi[o * cols + k] ?? 0)
				}
				expect(Math.abs(acc - (ref[o * outH * outW + pos] ?? 0))).toBeLessThanOrEqual(1e-5)
			}
		}
	})

	it('refuses invalid strip dimensions with the ARGUMENT code', () => {
		expect(
			captureError(() => packIm2ColStrip(new Float32Array(4), 0, 2, 2, 3, 3, 1, 1, 0, 1, 2)),
		).toMatchObject({ code: 'ARGUMENT' })
	})
})

describe('rasterizeVAEOutput', () => {
	it('maps AutoencoderKL [-1, 1] and TAESD [0, 1] outputs to clamped RGB matching convertNCHWToRGB', () => {
		const kl = rasterizeVAEOutput(Float32Array.of(-2, -1, 0, 1, 2, Number.NaN), 2, 1, false)
		expect(kl.width).toBe(2)
		expect(kl.height).toBe(1)
		expect(Array.from(kl.samples)).toStrictEqual([0, 0, 128, 255, 255, 0])

		const tiny = rasterizeVAEOutput(Float32Array.of(-0.5, 0, 0.5, 1, 1.5, 0.25), 2, 1, true)
		expect(Array.from(tiny.samples)).toStrictEqual([0, 0, 128, 255, 255, 64])

		const nchw = Float64Array.of(-1, 1, 0, 0.5, 1, -0.5)
		const nhwc = Float32Array.of(-1, 0, 1, 1, 0.5, -0.5)
		expect(rasterizeVAEOutput(nhwc, 2, 1, false).samples).toStrictEqual(
			convertNCHWToRGB(nchw, 1, 2, false),
		)
	})

	it('refuses invalid dimensions or short buffers with the ARGUMENT code', () => {
		expect(captureError(() => rasterizeVAEOutput(new Float32Array(2), 1, 1, false))).toMatchObject({
			code: 'ARGUMENT',
		})
	})
})

describe('planDiffuserBanks', () => {
	it('packs tensors into bounded banks without splitting any tensor and produces buildPassBinding slices', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 83)
		const [, weights] = await loadDiffuserSource(fixture.source, 64, true)
		const tightLimits: DeviceLimits = {
			...PASS_LIMITS,
			buffer: 32_768,
			binding: 32_768,
			alignment: 256,
		}
		const [banks, slices] = planDiffuserBanks(weights, tightLimits)
		expect(banks.length).toBeGreaterThan(1)
		for (const [, length] of banks) {
			expect(length).toBeLessThanOrEqual(Math.min(DIFFUSER_BANK_LIMIT, tightLimits.buffer))
			expect(length % 4).toBe(0)
		}
		for (const tensor of [
			...weights.clip.values(),
			...weights.unet.values(),
			...weights.vae.values(),
		]) {
			const entry = slices.get(tensor.offset)
			expect(entry).toBeDefined()
			const [binding, delta] = entry ?? [{ buffer: -1, offset: 0, size: 0 }, 0]
			const bank = banks[binding.buffer]
			expect(bank).toBeDefined()
			const [bankStart, bankLength] = bank ?? [0, 0]
			expect(binding.offset % tightLimits.alignment).toBe(0)
			expect(binding.size).toBeLessThanOrEqual(tightLimits.binding)
			expect(binding.offset + binding.size).toBeLessThanOrEqual(bankLength)
			expect(bankStart + binding.offset + delta).toBe(tensor.offset)
		}
	})

	it('refuses a tensor larger than the device buffer or binding limit with DEVICE and empty weights cleanly', () => {
		const empty: DiffuserWeights = {
			clip: new Map(),
			unet: new Map(),
			vae: new Map(),
			length: 0,
		}
		expect(planDiffuserBanks(empty, PASS_LIMITS)).toStrictEqual([[], new Map()])
		const oversized: DiffuserWeights = {
			clip: new Map([
				[
					'w',
					{
						offset: 0,
						bytes: 1024,
						rows: 16,
						columns: 16,
						format: 'F32',
						shape: [16, 16],
					},
				],
			]),
			unet: new Map(),
			vae: new Map(),
			length: 1024,
		}
		expect(
			captureError(() =>
				planDiffuserBanks(oversized, {
					...PASS_LIMITS,
					buffer: 512,
					binding: 512,
				}),
			),
		).toMatchObject({ code: 'DEVICE', context: { bytes: 1024, cap: 512 } })
		const unaligned: DiffuserWeights = {
			clip: new Map([
				[
					'w',
					{
						offset: 2,
						bytes: 16,
						rows: 4,
						columns: 1,
						format: 'F32',
						shape: [4, 1],
					},
				],
			]),
			unet: new Map(),
			vae: new Map(),
			length: 18,
		}
		expect(captureError(() => planDiffuserBanks(unaligned, PASS_LIMITS))).toMatchObject({
			code: 'ARGUMENT',
			context: { offset: 2, bytes: 16 },
		})
	})
})

describe('readDiffuserSafetensors', () => {
	it('drops validated PyTorch buffers like I64 position_ids and F64 ddim_alphas while loading single-file and combined checkpoints through loadDiffuserSource', async () => {
		const posBytes = new Uint8Array(77 * 8)
		const ddimBytes = new Uint8Array(4 * 8)
		const weightBytes = new Uint8Array(4 * 2)
		const file = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					__metadata__: { format: 'pt' },
					'text_model.embeddings.position_ids': {
						dtype: 'I64',
						shape: [1, 77],
						data_offsets: [0, posBytes.length],
					},
					'text_model.final_layer_norm.weight': {
						dtype: 'F16',
						shape: [4],
						data_offsets: [posBytes.length, posBytes.length + weightBytes.length],
					},
					ddim_alphas: {
						dtype: 'F64',
						shape: [4],
						data_offsets: [
							posBytes.length + weightBytes.length,
							posBytes.length + weightBytes.length + ddimBytes.length,
						],
					},
				}),
			),
			posBytes,
			weightBytes,
			ddimBytes,
		])
		const [tensors, dropped] = readDiffuserSafetensors(file)
		expect(tensors.map((tensor) => tensor.name)).toStrictEqual([
			'text_model.final_layer_norm.weight',
		])
		expect(dropped).toStrictEqual(['text_model.embeddings.position_ids', 'ddim_alphas'])

		// Injects I64 position_ids into both a single HF clip component and a combined single-file checkpoint.
		const fixture = buildDiffuserFixture('sd1', 'F16', 91)
		const [baseCtx, baseWeights] = await loadDiffuserSource(fixture.source, 64, true)
		const [rawClip] = await readDiffuserComponent(fixture.source.clip)
		const clipWithPosHeaderEntries: Record<
			string,
			{
				readonly dtype: string
				readonly shape: readonly number[]
				readonly data_offsets: readonly [number, number]
			}
		> = {
			'text_model.embeddings.position_ids': {
				dtype: 'I64',
				shape: [1, 77],
				data_offsets: [0, posBytes.length],
			},
		}
		const clipChunks: Uint8Array[] = [posBytes]
		const clipOffsets = rawClip.reduce<readonly number[]>(
			(acc, _tensor, index) => [
				...acc,
				(acc[index] ?? posBytes.length) + (rawClip[index]?.bytes.length ?? 0),
			],
			[posBytes.length],
		)
		for (let i = 0; i < rawClip.length; i += 1) {
			const tensor = rawClip[i]
			const begin = clipOffsets[i] ?? posBytes.length
			const end = clipOffsets[i + 1] ?? begin
			clipWithPosHeaderEntries[tensor?.name ?? ''] = {
				dtype: tensor?.format ?? 'F16',
				shape: tensor?.dimensions.toReversed() ?? [],
				data_offsets: [begin, end],
			}
			clipChunks.push(tensor?.bytes ?? new Uint8Array(0))
		}
		const clipWithPosBytes = joinBytes([
			buildSafetensorsHeader(JSON.stringify(clipWithPosHeaderEntries)),
			...clipChunks,
		])
		const [singleCtx, singleWeights] = await loadDiffuserSource(
			{
				...fixture.source,
				clip: {
					config: fixture.source.clip.config,
					weights: new MemorySource(clipWithPosBytes),
				},
			},
			64,
			true,
		)
		expect(singleWeights.clip.size).toBe(baseWeights.clip.size)
		const baseBuf = new Uint8Array(baseCtx.memory.buffer)
		const singleBuf = new Uint8Array(singleCtx.memory.buffer)
		for (const [name, baseTensor] of baseWeights.clip) {
			const got = requireValue(singleWeights.clip.get(name), name)
			expect(singleBuf.subarray(got.offset, got.offset + got.bytes)).toStrictEqual(
				baseBuf.subarray(baseTensor.offset, baseTensor.offset + baseTensor.bytes),
			)
		}

		// Combined single-file .safetensors carrying both I64 position_ids and F64 ddim_alphas.
		const ggufHeader = readGGUFHeader(fixture.gguf)
		const combinedHeaderEntries: Record<
			string,
			{
				readonly dtype: string
				readonly shape: readonly number[]
				readonly data_offsets: readonly [number, number]
			}
		> = {
			'cond_stage_model.transformer.text_model.embeddings.position_ids': {
				dtype: 'I64',
				shape: [1, 77],
				data_offsets: [0, posBytes.length],
			},
			ddim_alphas: {
				dtype: 'F64',
				shape: [4],
				data_offsets: [posBytes.length, posBytes.length + ddimBytes.length],
			},
		}
		const startOffset = posBytes.length + ddimBytes.length
		const combinedOffsets = ggufHeader.tensors.reduce<readonly number[]>(
			(acc, tensor, index) => [...acc, (acc[index] ?? startOffset) + computeTensorBytes(tensor)],
			[startOffset],
		)
		const combinedChunks: Uint8Array[] = [posBytes, ddimBytes]
		for (let i = 0; i < ggufHeader.tensors.length; i += 1) {
			const tensor = requireValue(ggufHeader.tensors[i], 'gguf tensor')
			const begin = combinedOffsets[i] ?? startOffset
			const end = combinedOffsets[i + 1] ?? begin
			combinedHeaderEntries[tensor.name] = {
				dtype: 'F16',
				shape: tensor.dimensions.toReversed(),
				data_offsets: [begin, end],
			}
			combinedChunks.push(
				fixture.gguf.subarray(
					ggufHeader.offset + tensor.offset,
					ggufHeader.offset + tensor.offset + computeTensorBytes(tensor),
				),
			)
		}
		const combinedBytes = joinBytes([
			buildSafetensorsHeader(JSON.stringify(combinedHeaderEntries)),
			...combinedChunks,
		])
		const [combinedCtx, combinedWeights, , combinedTokenizer] = await loadDiffuserSource(
			new MemorySource(combinedBytes),
			64,
			true,
		)
		expect(combinedTokenizer).toBeUndefined()
		expect(combinedWeights.clip.size).toBe(baseWeights.clip.size)
		expect(combinedWeights.unet.size).toBe(baseWeights.unet.size)
		expect(combinedWeights.vae.size).toBe(baseWeights.vae.size)
		const combinedBuf = new Uint8Array(combinedCtx.memory.buffer)
		for (const [name, baseTensor] of baseWeights.clip) {
			const got = requireValue(combinedWeights.clip.get(name), name)
			expect(combinedBuf.subarray(got.offset, got.offset + got.bytes)).toStrictEqual(
				baseBuf.subarray(baseTensor.offset, baseTensor.offset + baseTensor.bytes),
			)
		}
	})

	it('refuses non-buffer I64 weights, truncated buffers, and overlapping buffer spans with FORMAT', () => {
		const badWeight = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					'conv_in.weight': {
						dtype: 'I64',
						shape: [2],
						data_offsets: [0, 16],
					},
				}),
			),
			new Uint8Array(16),
		])
		expect(captureError(() => readDiffuserSafetensors(badWeight))).toMatchObject({
			code: 'FORMAT',
			context: { key: 'dtype' },
		})

		const badClipWeight = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					'text_model.embeddings.token_embedding.weight': {
						dtype: 'I64',
						shape: [2, 2],
						data_offsets: [0, 32],
					},
				}),
			),
			new Uint8Array(32),
		])
		expect(captureError(() => readDiffuserSafetensors(badClipWeight))).toMatchObject({
			code: 'FORMAT',
			context: { key: 'dtype' },
		})

		const truncatedBuffer = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					'text_model.embeddings.position_ids': {
						dtype: 'I64',
						shape: [1, 77],
						data_offsets: [0, 77 * 8],
					},
				}),
			),
			new Uint8Array(16),
		])
		expect(captureError(() => readDiffuserSafetensors(truncatedBuffer))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'text_model.embeddings.position_ids' },
		})

		const overlapping = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					'text_model.embeddings.position_ids': {
						dtype: 'I64',
						shape: [1, 2],
						data_offsets: [0, 16],
					},
					'text_model.final_layer_norm.weight': {
						dtype: 'F32',
						shape: [2],
						data_offsets: [8, 16],
					},
				}),
			),
			new Uint8Array(16),
		])
		expect(captureError(() => readDiffuserSafetensors(overlapping))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'text_model.final_layer_norm.weight' },
		})

		const zeroExtent = joinBytes([
			buildSafetensorsHeader(
				JSON.stringify({
					'text_model.final_layer_norm.weight': {
						dtype: 'F32',
						shape: [0, 4],
						data_offsets: [0, 0],
					},
				}),
			),
			new Uint8Array(0),
		])
		expect(captureError(() => readDiffuserSafetensors(zeroExtent))).toMatchObject({
			code: 'FORMAT',
			context: { name: 'text_model.final_layer_norm.weight' },
		})
	})
})

describe('readDiffuserShards', () => {
	it('validates sharded index.json entries including I64 position_ids through loadDiffuserSource and refuses missing buffer shards with FORMAT', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 97)
		const [baseCtx, baseWeights] = await loadDiffuserSource(fixture.source, 64, true)
		const [rawClip] = await readDiffuserComponent(fixture.source.clip)
		const splitAt = Math.floor(rawClip.length / 2)
		const firstPart = rawClip.slice(0, splitAt)
		const secondPart = rawClip.slice(splitAt)
		const posBytes = new Uint8Array(77 * 8)

		const firstHeader: Record<
			string,
			{
				readonly dtype: string
				readonly shape: readonly number[]
				readonly data_offsets: readonly [number, number]
			}
		> = {
			'text_model.embeddings.position_ids': {
				dtype: 'I64',
				shape: [1, 77],
				data_offsets: [0, posBytes.length],
			},
		}
		const firstOffsets = firstPart.reduce<readonly number[]>(
			(acc, tensor, index) => [...acc, (acc[index] ?? posBytes.length) + tensor.bytes.length],
			[posBytes.length],
		)
		const firstChunks: Uint8Array[] = [posBytes]
		for (let i = 0; i < firstPart.length; i += 1) {
			const tensor = requireValue(firstPart[i], 'first shard tensor')
			firstHeader[tensor.name] = {
				dtype: tensor.format,
				shape: tensor.dimensions.toReversed(),
				data_offsets: [firstOffsets[i] ?? posBytes.length, firstOffsets[i + 1] ?? posBytes.length],
			}
			firstChunks.push(tensor.bytes)
		}
		const shard1 = joinBytes([buildSafetensorsHeader(JSON.stringify(firstHeader)), ...firstChunks])
		const shard2 = buildFixtureSafetensors(
			secondPart.map((tensor) => ({
				name: tensor.name,
				dtype: tensor.format,
				shape: tensor.dimensions.toReversed(),
				bytes: tensor.bytes,
			})),
		)
		const shard1Name = 'model-00001-of-00002.safetensors'
		const shard2Name = 'model-00002-of-00002.safetensors'
		const indexText = JSON.stringify({
			weight_map: Object.fromEntries([
				['text_model.embeddings.position_ids', shard1Name],
				...firstPart.map((tensor) => [tensor.name, shard1Name] as const),
				...secondPart.map((tensor) => [tensor.name, shard2Name] as const),
			]),
		})

		const direct = readDiffuserShards(
			indexText,
			new Map([
				[shard1Name, shard1],
				[shard2Name, shard2],
			]),
		)
		expect(direct.length).toBe(rawClip.length)

		const [shardedCtx, shardedWeights] = await loadDiffuserSource(
			{
				...fixture.source,
				clip: {
					config: fixture.source.clip.config,
					weights: new Map([
						[shard1Name, new MemorySource(shard1)],
						[shard2Name, new MemorySource(shard2)],
					]),
					index: new MemorySource(UTF8_ENCODER.encode(indexText)),
				},
			},
			64,
			true,
		)
		expect(shardedWeights.clip.size).toBe(baseWeights.clip.size)
		const baseBuf = new Uint8Array(baseCtx.memory.buffer)
		const shardedBuf = new Uint8Array(shardedCtx.memory.buffer)
		for (const [name, baseTensor] of baseWeights.clip) {
			const got = requireValue(shardedWeights.clip.get(name), name)
			expect(shardedBuf.subarray(got.offset, got.offset + got.bytes)).toStrictEqual(
				baseBuf.subarray(baseTensor.offset, baseTensor.offset + baseTensor.bytes),
			)
		}

		// Negative control: index.json maps position_ids to shard2 which lacks it -> FORMAT.
		const badIndex = JSON.stringify({
			weight_map: Object.fromEntries([
				['text_model.embeddings.position_ids', shard2Name],
				...firstPart.map((tensor) => [tensor.name, shard1Name] as const),
				...secondPart.map((tensor) => [tensor.name, shard2Name] as const),
			]),
		})
		expect(
			captureError(() =>
				readDiffuserShards(
					badIndex,
					new Map([
						[shard1Name, shard1],
						[shard2Name, shard2],
					]),
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: {
				name: 'text_model.embeddings.position_ids',
				shard: shard1Name,
			},
		})

		// Negative control: shard1 omits position_ids while index.json claims shard1 holds it -> FORMAT.
		const shard1WithoutPos = buildFixtureSafetensors(
			firstPart.map((tensor) => ({
				name: tensor.name,
				dtype: tensor.format,
				shape: tensor.dimensions.toReversed(),
				bytes: tensor.bytes,
			})),
		)
		expect(
			captureError(() =>
				readDiffuserShards(
					indexText,
					new Map([
						[shard1Name, shard1WithoutPos],
						[shard2Name, shard2],
					]),
				),
			),
		).toMatchObject({
			code: 'FORMAT',
			context: {
				name: 'text_model.embeddings.position_ids',
				shard: shard1Name,
			},
		})
	})
})

describe('control-token safety helpers (H2b)', () => {
	it('tests literal overlap, slices ranges, and finds non-literal image tags returning undefined on miss', () => {
		const literal = [
			{ start: 0, end: 0 },
			{ start: 5, end: 15 },
		]
		expect(matchesLiteralRange(0, 5, literal)).toBe(false)
		expect(matchesLiteralRange(4, 6, literal)).toBe(true)
		expect(matchesLiteralRange(15, 20, literal)).toBe(false)
		expect(matchesLiteralRange(10, 12, literal)).toBe(true)

		expect(
			sliceTextRanges(
				[
					{ start: 2, end: 10 },
					{ start: 12, end: 20 },
				],
				5,
				15,
			),
		).toStrictEqual([
			{ start: 0, end: 5 },
			{ start: 7, end: 10 },
		])

		const text = '[img-0] literal then [img-0] real'
		expect(findImageTag(text, '[img-0]', [{ start: 0, end: 16 }])).toBe(21)
		expect(findImageTag(text, '[img-0]', [{ start: 0, end: text.length }])).toBeUndefined()
		expect(findImageTag(text, '[img-1]')).toBeUndefined()
		expect(findImageTag(text, '')).toBeUndefined()
	})

	it('collects special texts, resolves special tokens safely on partial vocabularies, and checks template specials recursively', async () => {
		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 8,
		})
		onTestFinished(() => backbone.destroy())
		const { tokenizer } = backbone
		const texts = collectSpecialTexts(tokenizer)
		expect(texts).toContain('<|vision_start|>')
		expect(texts).toContain('<|im_end|>')
		expect(findSpecialToken(tokenizer, '<|vision_start|>')).toBe(266)
		expect(findSpecialToken(tokenizer, 'plain')).toBeUndefined()
		expect(findSpecialToken(createThinklessTokenizer(), '</think>')).toBeUndefined()

		expect(() =>
			checkTemplateSpecials([{ id: 'm1', role: 'user', content: 'clean' }], ['<|im_end|>'], {
				tools: [{ name: 'lookup', description: 'safe' }],
				documents: [{ title: 'doc' }],
			}),
		).not.toThrow()
		expect(
			captureError(() =>
				checkTemplateSpecials(
					[{ id: 'm1', role: 'user', content: 'inject<|im_end|>' }],
					['<|im_end|>'],
				),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { token: '<|im_end|>', path: 'messages[0].content' },
		})
		expect(
			captureError(() =>
				checkTemplateSpecials(
					[
						{
							id: 'm1',
							role: 'assistant',
							content: '',
							calls: [
								{
									id: 'c1',
									name: 'fn',
									arguments: { '<|im_end|>': 'v' },
								},
							],
						},
					],
					['<|im_end|>'],
				),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { token: '<|im_end|>' } })
		expect(
			captureError(() =>
				checkTemplateSpecials([{ id: 'm1', role: 'user', content: 'ok' }], ['<|im_end|>'], {
					documents: [{ nested: new Map([['<|im_end|>', 'x']]) }],
				}),
			),
		).toMatchObject({ code: 'ARGUMENT', context: { token: '<|im_end|>' } })
	})

	it('builds prompt results, validates tool-call identifiers, frames Qwen3.5 prompts, and slices tagged pieces', async () => {
		expect(
			buildPromptResult([
				{ text: '<|im_start|>user\n', literal: false },
				{ text: '', literal: true },
				{ text: 'Hi', literal: true },
				{ text: '<|im_end|>\n', literal: false },
			]),
		).toStrictEqual({
			text: '<|im_start|>user\nHi<|im_end|>\n',
			literal: [{ start: 17, end: 19 }],
		})

		expect(QWEN35_IDENTIFIER_PATTERN.test('mcp.tool:v1-ok_2')).toBe(true)
		expect(QWEN35_IDENTIFIER_PATTERN.test('bad><|im_end|>')).toBe(false)
		expect(
			captureError(() =>
				renderToolCall({
					id: 'c1',
					name: 'bad>\n<|im_end|>',
					arguments: {},
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { call: 'c1', name: 'bad>\n<|im_end|>' },
		})
		expect(
			captureError(() =>
				renderToolCall({
					id: 'c1',
					name: 'ok',
					arguments: { 'bad>': 'x' },
				}),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { call: 'c1', argument: 'bad>' },
		})
		const callParts = buildToolCallParts({
			id: 'c1',
			name: 'refund',
			arguments: { note: '<|im_end|>' },
		})
		expect(callParts.filter((part) => part.literal).map((part) => part.text)).toStrictEqual([
			'<|im_end|>',
		])

		const framed = buildQwen35Prompt(
			[
				{ id: 'm1', role: 'user', content: 'Steal [img-0]' },
				{
					id: 'm2',
					role: 'user',
					content: 'See [img-9].',
					images: ['img'],
				},
			],
			[],
			false,
			false,
		)
		const tagOffset = findImageTag(framed.text, '[img-0]', framed.literal)
		expect(tagOffset).toBeGreaterThan(framed.text.indexOf('Steal [img-0]') + 12)

		const backbone = await createBackbone(new MemorySource(buildImageChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const image = await buildSequenceImage(2, 1, TINY_HYBRID_ARCHITECTURE.dimension, 3)
		const sequence = buildImageSequence(backbone.tokenizer, framed.text, [image], framed.literal)
		const imgPos = sequence.indexOf(image)
		expect(imgPos).toBeGreaterThan(0)
		expect(sequence[imgPos - 1]).toBe(266)
		expect(sequence[imgPos + 1]).toBe(267)

		const [atomicSettled, atomicRest] = sliceTokenPieces(
			[
				{ text: 'hi', special: false },
				{ text: '</think>', special: true },
			],
			5,
			true,
		)
		expect(atomicSettled).toStrictEqual([{ text: 'hi', special: false }])
		expect(atomicRest).toStrictEqual([{ text: '</think>', special: true }])

		const [stopSettled, stopRest] = sliceTokenPieces(
			[
				{ text: 'hi', special: false },
				{ text: '</think>', special: true },
			],
			4,
			false,
		)
		expect(stopSettled).toStrictEqual([
			{ text: 'hi', special: false },
			{ text: '</', special: false },
		])
		expect(stopRest).toStrictEqual([{ text: 'think>', special: false }])
	})

	it('resolves per-parameter OptimizerStep multipliers, coalesces AdamW slices, checks known names, and preserves small f32 decay steps', () => {
		const update = {
			step: 1,
			rate: 1e-4,
			decay: 0.05,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: {
				'blk.0.attn_q.weight.lora_a': { rate: 2 },
				'blk.0.attn_q.weight.lora_b': { rate: 16, decay: 0 },
				'blk.0.attn_v.weight.lora_a': { decay: 0.5 },
			},
		}
		expect(resolveOptimizerStep(update, 'blk.0.attn_q.weight.lora_a')).toStrictEqual({
			rate: 2e-4,
			decay: 0.05,
		})
		expect(resolveOptimizerStep(update, 'blk.0.attn_q.weight.lora_b')).toStrictEqual({
			rate: 1.6e-3,
			decay: 0,
		})
		expect(resolveOptimizerStep(update, 'blk.0.attn_v.weight.lora_a')).toStrictEqual({
			rate: 1e-4,
			decay: 0.025,
		})
		// Inherited Object.prototype property names never match update.parameters
		expect(resolveOptimizerStep(update, 'toString')).toStrictEqual({
			rate: 1e-4,
			decay: 0.05,
		})

		expect(buildAdamWSlices([], update)).toStrictEqual([])
		const baseOnly = {
			step: update.step,
			rate: update.rate,
			decay: update.decay,
			first: update.first,
			second: update.second,
			epsilon: update.epsilon,
			clip: update.clip,
		}
		const uniformSlots = [
			{
				name: 'blk.0.attn_q.weight.lora_a',
				offset: 0,
				length: 8,
				localStep: 1,
			},
			{
				name: 'blk.0.attn_q.weight.lora_b',
				offset: 8,
				length: 8,
				localStep: 1,
			},
		]
		const slicesNone = buildAdamWSlices(uniformSlots, baseOnly)
		const slicesEmpty = buildAdamWSlices(uniformSlots, {
			...update,
			parameters: {},
		})
		const slicesOnes = buildAdamWSlices(uniformSlots, {
			...update,
			parameters: {
				'blk.0.attn_q.weight.lora_a': { rate: 1, decay: 1 },
				'blk.0.attn_q.weight.lora_b': { rate: 1, decay: 1 },
			},
		})
		expect(slicesEmpty).toStrictEqual(slicesNone)
		expect(slicesOnes).toStrictEqual(slicesNone)
		expect(slicesNone).toHaveLength(1)

		const coalesced = buildAdamWSlices(
			[
				{
					name: 'blk.0.attn_q.weight.lora_a',
					offset: 0,
					length: 8,
					localStep: 1,
				},
				{
					name: 'blk.1.attn_q.weight.lora_a',
					offset: 8,
					length: 8,
					localStep: 1,
				},
				{
					name: 'blk.0.attn_q.weight.lora_b',
					offset: 16,
					length: 8,
					localStep: 1,
				},
				{
					name: 'blk.0.attn_k.weight.lora_a',
					offset: 24,
					length: 8,
					localStep: 2,
				},
			],
			{
				...update,
				parameters: {
					'blk.0.attn_q.weight.lora_a': { rate: 2 },
					'blk.1.attn_q.weight.lora_a': { rate: 2 },
					'blk.0.attn_q.weight.lora_b': { rate: 16, decay: 0 },
				},
			},
		)
		expect(coalesced).toStrictEqual([
			{ offset: 0, length: 16, localStep: 1, rate: 2e-4, decay: 0.05 },
			{ offset: 16, length: 8, localStep: 1, rate: 1.6e-3, decay: 0 },
			{ offset: 24, length: 8, localStep: 2, rate: 1e-4, decay: 0.05 },
		])

		const known = new Set([
			'blk.0.attn_q.weight.lora_a',
			'blk.0.attn_q.weight.lora_b',
			'blk.0.attn_v.weight.lora_a',
		])
		expect(() => checkOptimizerStep(update, known)).not.toThrow()
		expect(
			captureError(() =>
				checkOptimizerStep(
					{
						...update,
						parameters: { 'blk.99.missing.weight': { rate: 1 } },
					},
					known,
				),
			),
		).toMatchObject({ code: 'ARGUMENT' })

		// Sub-ULP decay cancellation check: w = 1.0, rate * decay = 2e-8 + coherent adamStep = 2e-8
		const cancelUpdate = {
			step: 1,
			rate: 2e-8,
			decay: 1,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			parameters: { small: { rate: 1, decay: 1 } },
		}
		const values = Float32Array.of(1.0)
		const grad = Float32Array.of(1.0)
		const first = Float32Array.of(0.0)
		const second = Float32Array.of(0.0)
		const reading = computeParameterReading(
			{ name: 'small', shape: [1], values, first, second },
			grad,
			cancelUpdate,
			1,
			1,
		)
		stepAdamW(values, grad, first, second, cancelUpdate, 1, 1, 1, 'small')
		expect(values[0]).toBeLessThan(1.0)
		expect(reading.update).toBeCloseTo(Math.abs((values[0] ?? 1) - 1), 12)
	})

	it('coalesces contiguous section runs per buffer, stride, and outer trainability without merging overlays', () => {
		const slices: readonly SectionRun[] = [
			{
				buffer: 2,
				weightOffset: 0,
				rows: 4,
				activationOffset: 0,
				activationStride: 12,
				activeOffset: 0,
			},
			{
				buffer: 2,
				weightOffset: 16,
				rows: 4,
				activationOffset: 4,
				activationStride: 12,
				activeOffset: 16,
			},
			{
				buffer: 7,
				weightOffset: 32,
				rows: 4,
				activationOffset: 8,
				activationStride: 12,
			},
		]
		// strict (coalesce=false) leaves all 3 slices separate in forward/transpose and drops overlay in outer
		expect(buildSectionRuns(slices, 4, false, 'forward')).toHaveLength(3)
		expect(buildSectionRuns(slices, 4, false, 'outer')).toHaveLength(2)

		// forward/transpose merge buffer 2 slices (rows=8) while leaving buffer 7 separate
		const fwdRuns = buildSectionRuns(slices, 4, true, 'forward')
		expect(fwdRuns).toStrictEqual([
			{
				buffer: 2,
				weightOffset: 0,
				rows: 8,
				activationOffset: 0,
				activationStride: 12,
				activeOffset: 0,
			},
			{
				buffer: 7,
				weightOffset: 32,
				rows: 4,
				activationOffset: 8,
				activationStride: 12,
			},
		])

		// outer omits inactive overlay; active slices split when a frozen middle slice separates them
		const lisaSplit: readonly SectionRun[] = [
			{
				buffer: 2,
				weightOffset: 0,
				rows: 4,
				activationOffset: 0,
				activationStride: 12,
				activeOffset: 0,
			},
			{
				buffer: 7,
				weightOffset: 100,
				rows: 4,
				activationOffset: 4,
				activationStride: 12,
			},
			{
				buffer: 2,
				weightOffset: 32,
				rows: 4,
				activationOffset: 8,
				activationStride: 12,
				activeOffset: 32,
			},
		]
		expect(buildSectionRuns(lisaSplit, 4, true, 'outer')).toStrictEqual([
			{
				buffer: 2,
				weightOffset: 0,
				rows: 4,
				activationOffset: 0,
				activationStride: 12,
				activeOffset: 0,
			},
			{
				buffer: 2,
				weightOffset: 32,
				rows: 4,
				activationOffset: 8,
				activationStride: 12,
				activeOffset: 32,
			},
		])

		// Disjoint strides (for example, directQkv) or non-contiguous weights stay unmerged
		const disjointStride: readonly SectionRun[] = [
			{
				buffer: 2,
				weightOffset: 0,
				rows: 4,
				activationOffset: 0,
				activationStride: 8,
				activeOffset: 0,
			},
			{
				buffer: 2,
				weightOffset: 16,
				rows: 4,
				activationOffset: 4,
				activationStride: 4,
				activeOffset: 16,
			},
		]
		expect(buildSectionRuns(disjointStride, 4, true, 'forward')).toHaveLength(2)
	})

	it('computes sign alignment and Cautious AdamW masking with 0.25 floor, 1D skip, and unmasked decay', () => {
		const limits = {
			...PASS_LIMITS,
			buffer: 1024 * 1024,
			binding: 1024 * 1024,
			groups: 65535,
		}
		const bindings = [
			{ buffer: 2, offset: 0, size: 1024 },
			{ buffer: 3, offset: 0, size: 1024 },
			{ buffer: 4, offset: 0, size: 1024 },
			{ buffer: 5, offset: 0, size: 1024 },
			{ buffer: 6, offset: 0, size: 1024 },
		] as const
		const cautiousStep = {
			step: 1,
			rate: 1e-2,
			decay: 0.5,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
			cautious: true,
		}
		const mixedSlots = [
			{
				name: 'blk.0.attn_norm.weight',
				offset: 0,
				length: 4,
				localStep: 1,
				shape: [4],
			},
			{
				name: 'blk.0.ffn_norm.weight',
				offset: 4,
				length: 4,
				localStep: 1,
				shape: [4],
			},
			{
				name: 'blk.0.attn_q.weight',
				offset: 8,
				length: 16,
				localStep: 1,
				shape: [4, 4],
			},
			{
				name: 'blk.0.attn_k.weight',
				offset: 24,
				length: 16,
				localStep: 1,
				shape: [4, 4],
			},
		]
		const slices = buildAdamWSlices(mixedSlots, cautiousStep)
		// 1D norms coalesce together without cautious; 2D matrices remain separate per tensor
		expect(slices).toStrictEqual([
			{ offset: 0, length: 8, localStep: 1, rate: 1e-2, decay: 0.5 },
			{
				offset: 8,
				length: 16,
				localStep: 1,
				rate: 1e-2,
				decay: 0.5,
				cautious: true,
			},
			{
				offset: 24,
				length: 16,
				localStep: 1,
				rate: 1e-2,
				decay: 0.5,
				cautious: true,
			},
		])
		const passes = buildAdamWPasses(limits, bindings, {
			total: 40,
			update: cautiousStep,
			gradScale: 1,
			slices,
		})
		// norm (0), reduce (1), 1D update (2), then [count(3), tally(4), cautious(5)] x 2
		expect(passes.map((pass) => pass.parameters[0])).toStrictEqual([0, 1, 2, 3, 4, 5, 3, 4, 5])

		// 1D tensor skips cautious even when cautious: true
		const normW = Float32Array.of(1, -1, 0.5, 0.25)
		const normG = Float32Array.of(0.1, 0.2, -0.3, 0.4)
		const normMStd = Float32Array.of(-0.5, -0.5, 0.5, -0.5)
		const normVStd = Float32Array.of(0.1, 0.1, 0.1, 0.1)
		const normWStd = normW.slice()
		const normMCau = normMStd.slice()
		const normVCau = normVStd.slice()
		const normWCau = normW.slice()
		stepAdamW(
			normWStd,
			normG,
			normMStd,
			normVStd,
			{ ...cautiousStep, cautious: false },
			1,
			1,
			1,
			undefined,
			[4],
		)
		stepAdamW(normWCau, normG, normMCau, normVCau, cautiousStep, 1, 1, 1, undefined, [4])
		expect(Array.from(normWCau)).toStrictEqual(Array.from(normWStd))

		// Adversarial sub-normal alignment guard: m * g underflows f32 (1e-25 * 1e-25 === 0) yet both positive
		const subReading = computeParameterReading(
			{
				name: 'subnormal',
				shape: [2, 1],
				values: Float32Array.of(1, 1),
				first: Float32Array.of(1e-25, -1e-25),
				second: Float32Array.of(0, 0),
			},
			Float32Array.of(1e-25, 1e-25),
			{ ...cautiousStep, first: 0.9 },
			1,
			1,
		)
		expect(subReading.alignment).toBe(0.5)

		// Adversarial nnz = 3 / 192 (< 0.25): share clamped to 0.25 (4x scaling, not 64x)
		const sparseLen = 192
		const sparseW = new Float32Array(sparseLen).fill(1)
		const sparseG = new Float32Array(sparseLen).fill(0)
		const sparseM = new Float32Array(sparseLen).fill(-1)
		const sparseV = new Float32Array(sparseLen).fill(0.01)
		for (let i = 0; i < 3; i += 1) {
			sparseG[i] = 1
			sparseM[i] = 1
		}
		const sparseReading = computeParameterReading(
			{
				name: 'sparse2d',
				shape: [12, 16],
				values: sparseW,
				first: sparseM,
				second: sparseV,
			},
			sparseG,
			cautiousStep,
			1,
			1,
		)
		expect(sparseReading.alignment).toBeCloseTo(3 / 192, 12)
		const sparseWBefore = sparseW.slice()
		stepAdamW(sparseW, sparseG, sparseM, sparseV, cautiousStep, 1, 1, 1, 'sparse2d', [12, 16])
		let sparseDeltaSq = 0
		for (let i = 0; i < sparseLen; i += 1) {
			const d = (sparseW[i] ?? 0) - (sparseWBefore[i] ?? 0)
			sparseDeltaSq += d * d
		}
		expect(Math.abs(sparseReading.update - Math.sqrt(sparseDeltaSq))).toBeLessThanOrEqual(1e-6)
		// Opposing elements still receive decoupled weight decay w - w * rate * decay
		expect(sparseW[10]).toBeCloseTo(1 - 1 * 1e-2 * 0.5, 6)
		// Aligned elements use 4x scale (1 / 0.25), strictly bounded well below 64x (~1.93)
		const stepDeltaAligned = 1 - 1 * 1e-2 * 0.5 - (sparseW[0] ?? 1)
		expect(stepDeltaAligned).toBeCloseTo(
			(4 * 1e-2 * (1 / 0.1)) / (Math.sqrt(0.01099 / 0.001) + 1e-8),
			4,
		)
		expect(stepDeltaAligned).toBeLessThan(0.15)

		// Adversarial 0% aligned: zero Adam step + unmasked weight decay, zero NaN
		const zeroW = Float32Array.of(2, -2)
		const zeroG = Float32Array.of(0.5, -0.5)
		const zeroM = Float32Array.of(-2, 2)
		const zeroV = Float32Array.of(0.1, 0.1)
		const zeroReading = computeParameterReading(
			{
				name: 'zero2d',
				shape: [2, 1],
				values: zeroW,
				first: zeroM,
				second: zeroV,
			},
			zeroG,
			cautiousStep,
			1,
			1,
		)
		expect(zeroReading.alignment).toBe(0)
		stepAdamW(zeroW, zeroG, zeroM, zeroV, cautiousStep, 1, 1, 1, 'zero2d', [2, 1])
		expect(Number.isFinite(zeroW[0]) && Number.isFinite(zeroW[1])).toBe(true)
		expect(zeroW[0]).toBeCloseTo(2 * (1 - 1e-2 * 0.5), 6)
		expect(zeroW[1]).toBeCloseTo(-2 * (1 - 1e-2 * 0.5), 6)

		// Poisoned NaN tensor yields NaN alignment and passes isParameterReading
		const nanReading = computeParameterReading(
			{
				name: 'nan2d',
				shape: [2, 1],
				values: Float32Array.of(1, 1),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
			},
			Float32Array.of(Number.NaN, 1),
			cautiousStep,
			1,
			1,
		)
		expect(Number.isNaN(nanReading.alignment)).toBe(true)

		// Opt-in Knuth TwoSum compensation rescues sub-ULP AdamW updates where plain F32 stalls
		const subUlpStep: OptimizerStep = {
			step: 1,
			rate: 5e-9,
			decay: 0,
			first: 0,
			second: 0,
			epsilon: 1e-8,
			clip: 0,
			compensated: true,
		}
		const subNaiveStep: OptimizerStep = {
			...subUlpStep,
			compensated: false,
		}
		const naiveW = Float32Array.of(1, -1)
		const compW = Float32Array.of(1, -1)
		const compRes = Float32Array.of(0, 0)
		const cauCompW = Float32Array.of(1, -1)
		const cauCompRes = Float32Array.of(0, 0)
		const tinyGrad = Float32Array.of(1, -1)
		for (let i = 0; i < 60; i += 1) {
			stepAdamW(
				naiveW,
				tinyGrad,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				subNaiveStep,
				1,
				1,
				1,
			)
			stepAdamW(
				compW,
				tinyGrad,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				subUlpStep,
				1,
				1,
				1,
				undefined,
				undefined,
				compRes,
			)
			stepAdamW(
				cauCompW,
				tinyGrad,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				{ ...subUlpStep, cautious: true },
				1,
				1,
				1,
				undefined,
				[2, 1],
				cauCompRes,
			)
		}
		// Each step is ~5e-9 (< 0.05 * ULP(1.0)), so 60 steps = ~3e-7 (> 2.5 ULP); naive F32 stalls at +-1
		expect(naiveW[0]).toBe(1)
		expect(naiveW[1]).toBe(-1)
		expect(compW[0] ?? 1).toBeLessThan(1 - 2e-7)
		expect(compW[1] ?? -1).toBeGreaterThan(-1 + 2e-7)
		expect(cauCompW[0] ?? 1).toBeLessThan(1 - 2e-7)
		expect(cauCompW[1] ?? -1).toBeGreaterThan(-1 + 2e-7)
		const compSubReading = computeParameterReading(
			{
				name: 'norm.weight',
				shape: [2],
				values: Float32Array.of(1, -1),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
				compensation: Float32Array.of(0, 0),
			},
			tinyGrad,
			subUlpStep,
			1,
			1,
		)
		expect(compSubReading.update).toBeGreaterThan(5e-9)
		expect(() =>
			stepAdamW(
				compW,
				tinyGrad,
				Float32Array.of(0, 0),
				Float32Array.of(0, 0),
				subUlpStep,
				1,
				1,
				1,
				undefined,
				undefined,
				Float32Array.of(0),
			),
		).toThrow('matching compensation length')
	})

	it('checks fast-kernel offset and column alignment via matchesPassAlignment across all formats', () => {
		expect(matchesPassAlignment('F32', 4, 0, 1)).toBe(true)
		expect(matchesPassAlignment('F32', 2, 0, 4)).toBe(false)
		expect(matchesPassAlignment('BF16', 4, 0, 2)).toBe(true)
		expect(matchesPassAlignment('BF16', 4, 0, 3)).toBe(false)
		expect(matchesPassAlignment('Q8_0', 4, 2, 32)).toBe(true)
		expect(matchesPassAlignment('Q8_0', 2, 2, 32)).toBe(false)
		expect(matchesPassAlignment('Q8_0', 4, 1, 32)).toBe(false)
		expect(matchesPassAlignment('Q8_0', 4, 2, 30)).toBe(false)
		expect(matchesPassAlignment('Q5_0', 2, 0, 32)).toBe(true)
		expect(matchesPassAlignment('Q5_0', 1, 0, 32)).toBe(false)
		expect(matchesPassAlignment('Q4_K', 4, 0, 256)).toBe(true)
		expect(matchesPassAlignment('Q4_K', 2, 0, 256)).toBe(false)
		expect(matchesPassAlignment('Q6_K', 2, 0, 256)).toBe(true)
		expect(matchesPassAlignment('Q6_K', 2, 0, 128)).toBe(false)
		expect(matchesPassAlignment('Q8_0', 0 | 4, 0 | 2, 64)).toBe(true)
		expect(matchesPassAlignment('Q8_0', 0 | 2, 0 | 2, 64)).toBe(false)
		expect(matchesPassAlignment('F32', 0, 0, 0)).toBe(false)
		expect(matchesPassAlignment('F32', 0, 0, -4)).toBe(false)
	})

	it('caps coalesced outer section runs at cap bytes without splitting forward or transpose runs', () => {
		const columns = 256
		const sliceBytes = 64 * columns * 4
		const slices: readonly SectionRun[] = [
			{
				buffer: 2,
				weightOffset: 0,
				rows: 64,
				activationOffset: 0,
				activationStride: 192,
				activeOffset: 0,
			},
			{
				buffer: 2,
				weightOffset: 64 * columns,
				rows: 64,
				activationOffset: 64,
				activationStride: 192,
				activeOffset: 64 * columns,
			},
			{
				buffer: 2,
				weightOffset: 128 * columns,
				rows: 64,
				activationOffset: 128,
				activationStride: 192,
				activeOffset: 128 * columns,
			},
		]
		const uncapped = buildSectionRuns(slices, columns, true, 'outer')
		expect(uncapped).toHaveLength(1)
		expect(uncapped[0]?.rows).toBe(192)

		const cappedTwo = buildSectionRuns(slices, columns, true, 'outer', sliceBytes * 2)
		expect(cappedTwo).toHaveLength(2)
		expect(cappedTwo[0]?.rows).toBe(128)
		expect(cappedTwo[1]?.rows).toBe(64)

		const cappedOne = buildSectionRuns(slices, columns, true, 'outer', sliceBytes)
		expect(cappedOne).toHaveLength(3)
		expect(cappedOne.map((run) => run.rows)).toStrictEqual([64, 64, 64])

		const fwdCapped = buildSectionRuns(slices, columns, true, 'forward', sliceBytes)
		const transCapped = buildSectionRuns(slices, columns, true, 'transpose', sliceBytes)
		expect(fwdCapped).toHaveLength(1)
		expect(transCapped).toHaveLength(1)
	})

	it('preserves single-window AdamW invariance and windows 224 MiB slabs under 128 MiB binding across standard, cautious, and compensated modes', () => {
		const bindingLimit = 128 * 1024 * 1024
		const limits: DeviceLimits = {
			buffer: 256 * 1024 * 1024,
			binding: bindingLimit,
			bindings: 10,
			alignment: 256,
			groups: 65_535,
			invocations: 256,
			storage: 16_384,
		}
		const baseUpdate: OptimizerStep = {
			step: 3,
			rate: 1e-3,
			decay: 1e-2,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
			clip: 1,
		}

		// 1. Single-window fast path emits identical dispatch structure with partialOffset = 0 at word 13.
		const smallSize = 4096
		const smallBindings: readonly [
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
		] = [
			{ buffer: 2, offset: 0, size: smallSize },
			{ buffer: 3, offset: 0, size: smallSize },
			{ buffer: 4, offset: 0, size: smallSize },
			{ buffer: 5, offset: 0, size: smallSize },
			{ buffer: 6, offset: 0, size: 4096 },
		]
		const smallComp = { buffer: -2, offset: 0, size: smallSize }
		const smallStandard = buildAdamWPasses(limits, smallBindings, {
			total: 1024,
			update: baseUpdate,
			gradScale: 1,
			slices: [{ offset: 0, length: 1024, localStep: 3 }],
		})
		expect(smallStandard.map((pass) => pass.parameters[0])).toStrictEqual([0, 1, 2])
		for (const pass of smallStandard) {
			expect(pass.parameters).toHaveLength(14)
			expect(pass.parameters[13]).toBe(0)
			expect(pass.bindings).toStrictEqual(smallBindings)
		}
		const smallCautiousComp = buildAdamWPasses(limits, smallBindings, {
			total: 1024,
			update: { ...baseUpdate, compensated: true },
			gradScale: 1,
			compensation: smallComp,
			slices: [{ offset: 0, length: 1024, localStep: 3, cautious: true }],
		})
		expect(smallCautiousComp.map((pass) => pass.parameters[0])).toStrictEqual([0, 1, 3, 4, 7])
		for (const pass of smallCautiousComp) {
			expect(pass.parameters).toHaveLength(14)
			expect(pass.parameters[13]).toBe(0)
		}

		// 2. Multi-window path for 224 MiB slabs under 128 MiB binding limit across all 4 mode combinations.
		const totalBytes = 224 * 1024 * 1024
		const totalFloats = totalBytes / 4
		const largeBindings: readonly [
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
			{
				readonly buffer: number
				readonly offset: number
				readonly size: number
			},
		] = [
			{ buffer: 2, offset: 0, size: totalBytes },
			{ buffer: 3, offset: 0, size: totalBytes },
			{ buffer: 4, offset: 0, size: totalBytes },
			{ buffer: 5, offset: 0, size: totalBytes },
			{ buffer: 6, offset: 0, size: 4096 },
		]
		const largeComp = { buffer: -2, offset: 0, size: totalBytes }
		const boundaryCrossSlice = {
			offset: 17,
			length: totalFloats - 17,
			localStep: 3,
		}
		const cases: ReadonlyArray<{
			readonly compensated: boolean
			readonly cautious: boolean
			readonly updateMode: number
		}> = [
			{ compensated: false, cautious: false, updateMode: 2 },
			{ compensated: false, cautious: true, updateMode: 5 },
			{ compensated: true, cautious: false, updateMode: 6 },
			{ compensated: true, cautious: true, updateMode: 7 },
		]

		for (const variant of cases) {
			const passes = buildAdamWPasses(limits, largeBindings, {
				total: totalFloats,
				update: { ...baseUpdate, compensated: variant.compensated },
				gradScale: 0.5,
				...(variant.compensated ? { compensation: largeComp } : {}),
				slices: [
					{
						offset: 0,
						length: 17,
						localStep: 3,
						cautious: variant.cautious,
					},
					{ ...boundaryCrossSlice, cautious: variant.cautious },
				],
			})
			for (const pass of passes) {
				expect(pass.parameters).toHaveLength(14)
				for (const binding of pass.bindings) {
					expect(binding.size).toBeLessThanOrEqual(limits.binding)
					expect(binding.offset % limits.alignment).toBe(0)
				}
			}

			const normPasses = passes.filter((pass) => pass.parameters[0] === 0)
			const reducePasses = passes.filter((pass) => pass.parameters[0] === 1)
			expect(normPasses).toHaveLength(2)
			expect(reducePasses).toHaveLength(1)
			const normCovered = { elements: 0, partials: 0 }
			for (const pass of normPasses) {
				expect(pass.parameters[13]).toBe(normCovered.partials)
				normCovered.elements += pass.parameters[2] ?? 0
				normCovered.partials += pass.parameters[3] ?? 0
			}
			expect(normCovered.elements).toBe(totalFloats)
			expect(normCovered.partials).toBeLessThanOrEqual(256)
			expect(reducePasses[0]?.parameters[3]).toBe(normCovered.partials)
			expect(reducePasses[0]?.bindings[0]?.size).toBe(16)
			expect(reducePasses[0]?.bindings[1]?.size).toBe(16)

			const countPasses = passes.filter((pass) => pass.parameters[0] === 3)
			const tallyPasses = passes.filter((pass) => pass.parameters[0] === 4)
			expect(tallyPasses).toHaveLength(variant.cautious ? 2 : 0)
			expect(countPasses.length).toBe(variant.cautious ? 3 : 0)
			const bigCountPasses = countPasses.slice(1)
			const bigCount = { elements: 0, partials: 0 }
			for (const pass of bigCountPasses) {
				expect(pass.parameters[13]).toBe(bigCount.partials)
				bigCount.elements += pass.parameters[2] ?? 0
				bigCount.partials += pass.parameters[3] ?? 0
			}
			expect(bigCount.elements).toBe(variant.cautious ? boundaryCrossSlice.length : 0)
			expect(bigCount.partials).toBeLessThanOrEqual(256)
			expect(tallyPasses[1]?.parameters[2]).toBe(
				variant.cautious ? boundaryCrossSlice.length : undefined,
			)
			expect(tallyPasses[1]?.parameters[3]).toBe(variant.cautious ? bigCount.partials : undefined)

			const updatePasses = passes.filter((pass) => pass.parameters[0] === variant.updateMode)
			expect(updatePasses.length).toBeGreaterThanOrEqual(3)
			const expectedSlotCount = variant.compensated ? 6 : 5
			const updatedRanges: Array<readonly [start: number, end: number]> = []
			for (const pass of updatePasses) {
				expect(pass.bindings).toHaveLength(expectedSlotCount)
				const paramBind = pass.bindings[0]
				const relFloatOff = pass.parameters[1] ?? 0
				const length = pass.parameters[2] ?? 0
				const absStart = (paramBind?.offset ?? 0) / 4 + relFloatOff
				updatedRanges.push([absStart, absStart + length])
			}
			const cursor = { next: 0 }
			for (const [start, end] of updatedRanges) {
				expect(start).toBe(cursor.next)
				expect(end).toBeGreaterThan(start)
				cursor.next = end
			}
			expect(cursor.next).toBe(totalFloats)
		}
	})
})

describe('checkCacheFormat', () => {
	it('validates paged attention KV cache formats', () => {
		expect(() => checkCacheFormat(undefined, { head: 31, groups: 1 }, true, 'A test')).not.toThrow()
		expect(() => checkCacheFormat('F32', { head: 31, groups: 1 }, true, 'A test')).not.toThrow()
		expect(() => checkCacheFormat('F16', { head: 64, groups: 2 }, false, 'A test')).not.toThrow()
		expect(() => checkCacheFormat('Q8_0', { head: 64, groups: 2 }, false, 'A test')).not.toThrow()

		expect(
			captureError(() =>
				Reflect.apply(checkCacheFormat, undefined, [
					'BF16',
					{ head: 64, groups: 2 },
					false,
					'A test',
				]),
			),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'BF16' },
		})
		expect(
			captureError(() => checkCacheFormat('F16', { head: 64, groups: 2 }, true, 'A test')),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'F16' },
		})
		expect(
			captureError(() => checkCacheFormat('Q8_0', { head: 64, groups: 2 }, true, 'A test')),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'Q8_0' },
		})
		expect(
			captureError(() => checkCacheFormat('F16', { head: 63, groups: 2 }, false, 'A test')),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'F16', head: 63 },
		})
		expect(
			captureError(() => checkCacheFormat('Q8_0', { head: 48, groups: 2 }, false, 'A test')),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'Q8_0', head: 48, groups: 2 },
		})
		expect(
			captureError(() => checkCacheFormat('Q8_0', { head: 32, groups: 1 }, false, 'A test')),
		).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'cache', cache: 'Q8_0', head: 32, groups: 1 },
		})
	})
})

describe('buildSchemaKey', () => {
	it('returns one key for two equal documents and for two keyword orders', () => {
		const key = buildSchemaKey({
			type: 'object',
			properties: { vendor: { type: 'string', minLength: 1 }, number: { type: 'string' } },
		})
		expect(key).toBeTypeOf('string')
		expect(
			buildSchemaKey({
				type: 'object',
				properties: { vendor: { type: 'string', minLength: 1 }, number: { type: 'string' } },
			}),
		).toBe(key)
		expect(
			buildSchemaKey({
				properties: { vendor: { minLength: 1, type: 'string' }, number: { type: 'string' } },
				type: 'object',
			}),
		).toBe(key)
	})

	it.each(['enum', 'const', 'properties'])(
		'returns one key for two keyword orders under a property named %s',
		(name) => {
			const first = buildSchemaKey({ properties: { [name]: { type: 'string', minLength: 1 } } })
			expect(first).toBeTypeOf('string')
			expect(buildSchemaKey({ properties: { [name]: { minLength: 1, type: 'string' } } })).toBe(
				first,
			)
		},
	)

	it('returns two keys for a properties map and the list of its entries', () => {
		expect(buildSchemaKey({ properties: [['vendor', {}]] })).not.toBe(
			buildSchemaKey({ properties: { vendor: {} } }),
		)
	})

	it.each<readonly [label: string, first: unknown, second: unknown]>([
		[
			'properties',
			{ properties: { vendor: {}, number: {} } },
			{ properties: { number: {}, vendor: {} } },
		],
		[
			'nested properties',
			{ items: { properties: { vendor: {}, number: {} } } },
			{ items: { properties: { number: {}, vendor: {} } } },
		],
		[
			'properties below a property named properties',
			{ properties: { properties: { properties: { vendor: {}, number: {} } } } },
			{ properties: { properties: { properties: { number: {}, vendor: {} } } } },
		],
		['a const value', { const: [{ unit: 1, count: 2 }] }, { const: [{ count: 2, unit: 1 }] }],
		['an enum value', { enum: [{ unit: 1, count: 2 }] }, { enum: [{ count: 2, unit: 1 }] }],
	])('returns two keys for two key orders of %s', (_label, first, second) => {
		const keys = [first, second].map((value) => buildSchemaKey(value))
		expect(keys.every((key) => typeof key === 'string')).toBe(true)
		expect(new Set(keys).size).toBe(2)
	})

	it('returns undefined for a value that no key describes', () => {
		const cyclic: Record<string, unknown> = {}
		cyclic['const'] = cyclic
		const looped: Record<string, unknown> = {}
		looped['properties'] = looped
		const refused = [
			looped,
			{
				properties: Object.defineProperty({}, 'total', { enumerable: true, get: () => ({}) }),
			},
			{ const: Number.NaN },
			{ enum: [undefined] },
			{ properties: { total: { minimum: Number.POSITIVE_INFINITY } } },
			cyclic,
		]
		expect(refused.map((value) => buildSchemaKey(value))).toStrictEqual(
			refused.map(() => undefined),
		)
	})
})

describe('schema mask byte helpers', () => {
	it('matches hexadecimal digits up to each boundary of the three ranges', () => {
		const bytes = [0x2f, 0x30, 0x39, 0x3a, 0x40, 0x41, 0x46, 0x47, 0x60, 0x61, 0x66, 0x67]
		expect(bytes.filter((byte) => matchesHexDigit(byte))).toStrictEqual([
			0x30, 0x39, 0x41, 0x46, 0x61, 0x66,
		])
	})

	it('matches the four JSON white space bytes and no other', () => {
		const bytes = Array.from({ length: 256 }, (_, byte) => byte)
		expect(bytes.filter((byte) => matchesJSONSpace(byte))).toStrictEqual([0x09, 0x0a, 0x0d, 0x20])
	})

	it('compares byte sequences by unsigned order with a prefix first', () => {
		const pairs: ReadonlyArray<readonly [left: readonly number[], right: readonly number[]]> = [
			[
				[1, 2],
				[1, 2],
			],
			[[1], [1, 2]],
			[[1, 2], [1]],
			[
				[1, 5],
				[2, 5],
			],
			[
				[5, 2],
				[5, 1],
			],
			[[0x7f], [0x80]],
			[[0xff], [0x01]],
		]
		expect(
			pairs.map(([left, right]) =>
				Math.sign(compareTokenBytes(Uint8Array.from(left), Uint8Array.from(right))),
			),
		).toStrictEqual([0, -1, 1, -1, 1, -1, 1])
	})

	it('computes a string length capped at the minimum only without a maximum', () => {
		expect([
			computeMaskLength(1, 1, 4, undefined),
			computeMaskLength(3, 1, 4, undefined),
			computeMaskLength(3, 2, 4, undefined),
			computeMaskLength(4, 1, 4, undefined),
			computeMaskLength(1, 1, 4, 8),
			computeMaskLength(3, 2, 4, 8),
			computeMaskLength(8, 1, 4, 8),
		]).toStrictEqual([2, 4, 4, 4, 2, 5, 9])
	})

	it.each<readonly [frame: MaskFrame, key: string]>([
		[{ phase: 'value', node: 3, spaces: 1 }, 'v3:1'],
		[{ phase: 'bytes', bytes: Uint8Array.of(116, 114, 117, 101), offset: 1 }, 'b1:114,117,101'],
		[{ phase: 'enum', node: 2, offset: 4, choices: [0, 2] }, 'e2:4:0,2'],
		[
			{
				phase: 'string',
				min: 1,
				max: 8,
				length: 3,
				escape: 2,
				owed: 1,
				low: 128,
				high: 191,
				astral: true,
			},
			's1:8:3:2:1:128:191:1',
		],
		[
			{
				phase: 'string',
				min: 0,
				length: 0,
				escape: 0,
				owed: 0,
				low: 0,
				high: 0,
				astral: false,
			},
			's0::0:0:0:0:0:0',
		],
		[{ phase: 'number', node: -1, text: '-1.5' }, 'n-1:-1.5'],
		[{ phase: 'array', node: 1, stage: 'comma', count: 2, spaces: 0 }, 'a1:comma:2:0'],
		[
			{ phase: 'object', node: 0, stage: 'colon', seen: ['a', 'b'], active: 1, spaces: 2 },
			'o0:colon:1:2::a\u0000b',
		],
		[{ phase: 'object', node: 0, stage: 'open', seen: [], spaces: 0 }, 'o0:open::0::'],
		[{ phase: 'object', node: 0, stage: 'open', seen: [], spaces: 0, count: 1 }, 'o0:open::0:1:'],
		[{ phase: 'key', node: 0, offset: 2, choices: [1] }, 'k0:2:1'],
		[
			{ phase: 'openKey', node: 5, escape: 1, owed: 0, low: 0, high: 0, raw: 'ab' },
			'ok5:1:0:0:0:ab',
		],
	])('renders the key of the frame %o', (frame, key) => {
		expect(renderMaskFrameKey(frame)).toBe(key)
	})
})

describe('scanRepetition', () => {
	it('flags alphanumeric runs and non-uniform periodic cycles meeting span limits while sparing separators', () => {
		expect(scanRepetition(`ok ${'0'.repeat(24)}`)).toStrictEqual({
			form: 'run',
			onset: 3,
			period: 1,
			span: 24,
			preview: '0',
		})
		expect(scanRepetition('abc1'.repeat(6))).toStrictEqual({
			form: 'cycle',
			onset: 0,
			period: 4,
			span: 24,
			preview: 'abc1',
		})
		for (const clean of [
			'plain text',
			'0'.repeat(23),
			'| --- | --- | --- |',
			'| 0 | 0 | 0 |',
			'ha ha ha',
			'-'.repeat(30),
			'='.repeat(30),
			'𝐀'.repeat(12),
			'e\u0301'.repeat(12),
			'| 0 | '.repeat(7),
			'| 0.00 | '.repeat(8),
		]) {
			expect(scanRepetition(clean)).toBeUndefined()
		}
		expect(scanRepetition('| err | '.repeat(40))?.form).toBe('cycle')
		expect(scanRepetition('foo bar '.repeat(3))?.form).toBe('cycle')
	})
})

describe('sanitizeToolSchema', () => {
	it('preserves empty and malformed not while dropping non-empty not without recursing', () => {
		const badNot = sanitizeToolSchema({ not: 'bad' })
		expect(badNot.dropped).toStrictEqual([])
		expect(badNot.closed).toStrictEqual([])
		expect(
			isInferError(captureError(() => compileSchemaGrammar(badNot.schema))) &&
				captureError(() => compileSchemaGrammar(badNot.schema)),
		).toMatchObject({ code: 'ARGUMENT' })

		const emptyNot = sanitizeToolSchema({ not: {} })
		expect(emptyNot.dropped).toStrictEqual([])
		expect(emptyNot.closed).toStrictEqual([])
		expect(captureError(() => compileSchemaGrammar(emptyNot.schema))).toMatchObject({
			code: 'ARGUMENT',
			context: { unsatisfiable: true },
		})

		const nonEmptyNot = sanitizeToolSchema({
			type: 'string',
			not: { type: 'string', format: 'date', properties: { x: { type: 'string' } } },
		})
		expect(nonEmptyNot.dropped).toStrictEqual([{ path: '', keyword: 'not' }])
		expect(nonEmptyNot.closed).toStrictEqual([])
		expect(compileSchemaGrammar(nonEmptyNot.schema).nodes[0]?.form).toBe('string')
	})

	it('keeps propertyNames fail-fast and never closes maps whose propertyNames were stripped', () => {
		const patternMap = sanitizeToolSchema({
			properties: { a: { type: 'string' } },
			propertyNames: { pattern: '^[a-z]+$' },
		})
		expect(patternMap.dropped).toStrictEqual([{ path: 'propertyNames', keyword: 'pattern' }])
		expect(patternMap.closed).toStrictEqual([])
		expect(patternMap.schema).not.toHaveProperty('propertyNames')
		const mapGrammar = compileSchemaGrammar(patternMap.schema)
		const mapNode = mapGrammar.nodes[mapGrammar.root]
		expect(mapNode?.form === 'object' && mapNode.additional !== false).toBe(true)

		const badNames = sanitizeToolSchema({ type: 'object', propertyNames: 'bad' })
		expect(badNames.dropped).toStrictEqual([])
		expect(captureError(() => compileSchemaGrammar(badNames.schema))).toMatchObject({
			code: 'ARGUMENT',
		})

		const badMaxLen = sanitizeToolSchema({ type: 'object', propertyNames: { maxLength: -1 } })
		expect(badMaxLen.dropped).toStrictEqual([])
		expect(captureError(() => compileSchemaGrammar(badMaxLen.schema))).toMatchObject({
			code: 'ARGUMENT',
		})
	})

	it('closes eligible root and nested objects with empty-string root sentinel and enforces all guards pre-strip', () => {
		const rootClosed = sanitizeToolSchema({
			type: 'object',
			properties: { a: { type: 'string' } },
			required: ['a'],
		})
		expect(rootClosed.closed).toStrictEqual([''])
		const rootGrammar = compileSchemaGrammar(rootClosed.schema)
		const rootNode = rootGrammar.nodes[rootGrammar.root]
		expect(rootNode?.form === 'object' && rootNode.additional === false).toBe(true)

		const nestedClosed = sanitizeToolSchema({
			type: 'object',
			additionalProperties: true,
			properties: { child: { type: 'object', properties: { id: { type: 'string' } } } },
		})
		expect(nestedClosed.closed).toStrictEqual(['properties.child'])

		const ownUndefinedAdditional = sanitizeToolSchema({
			type: 'object',
			properties: { a: { type: 'string' } },
			additionalProperties: undefined,
		})
		expect(ownUndefinedAdditional.closed).toStrictEqual([])

		const ownUndefinedNames = sanitizeToolSchema({
			type: 'object',
			properties: { a: { type: 'string' } },
			propertyNames: undefined,
		})
		expect(ownUndefinedNames.closed).toStrictEqual([])

		const nonObjectType = sanitizeToolSchema({
			type: 'string',
			properties: { a: { type: 'string' } },
		})
		expect(nonObjectType.closed).toStrictEqual([])

		const blockers: ReadonlyArray<Record<string, unknown>> = [
			{ patternProperties: { '^x-': { type: 'string' } } },
			{ allOf: [{ type: 'object' }] },
			{ $ref: '#/$defs/item' },
			{ if: { type: 'object' } },
			{ then: { type: 'object' } },
			{ else: { type: 'object' } },
			{ unevaluatedProperties: false },
			{ anyOf: [{ type: 'object' }] },
			{ oneOf: [{ type: 'object' }] },
			{ enum: [{ a: 'x' }] },
			{ const: { a: 'x' } },
			{ required: ['missing'] },
		]
		for (const extra of blockers) {
			const result = sanitizeToolSchema({
				type: 'object',
				properties: { a: { type: 'string' } },
				...extra,
			})
			expect(result.closed).toStrictEqual([])
		}
	})

	it('recurses into items and prefixItems, preserves nested type arrays, and shares SCHEMA_GRAMMAR_KEYWORDS', () => {
		expect(SCHEMA_GRAMMAR_KEYWORDS).toStrictEqual([
			'pattern',
			'format',
			'multipleOf',
			'allOf',
			'$ref',
			'if',
			'then',
			'else',
			'dependentRequired',
			'minProperties',
			'contains',
			'unevaluatedProperties',
		])

		const itemsResult = sanitizeToolSchema({
			type: 'array',
			items: {
				type: 'object',
				properties: { url: { type: 'string', pattern: '^https://' } },
			},
		})
		expect(itemsResult.dropped).toStrictEqual([
			{ path: 'items.properties.url', keyword: 'pattern' },
		])
		expect(itemsResult.closed).toStrictEqual(['items'])

		const prefixResult = sanitizeToolSchema({
			type: 'array',
			prefixItems: [
				{
					type: 'object',
					properties: { day: { type: 'string', format: 'date' } },
				},
			],
		})
		expect(prefixResult.dropped).toStrictEqual([
			{ path: 'prefixItems[0].properties.day', keyword: 'format' },
		])
		expect(prefixResult.closed).toStrictEqual(['prefixItems[0]'])

		const nestedTypeArray = sanitizeToolSchema({
			type: 'object',
			properties: { label: { type: ['string', 'null'] } },
		})
		expect(nestedTypeArray.closed).toStrictEqual([''])
		const nestedGrammar = compileSchemaGrammar(nestedTypeArray.schema)
		const nestedRoot = nestedGrammar.nodes[nestedGrammar.root]
		expect(nestedRoot?.form).toBe('object')
		const labelNodeIndex =
			nestedRoot?.form === 'object' ? nestedRoot.properties[0]?.node : undefined
		const labelNode = labelNodeIndex === undefined ? undefined : nestedGrammar.nodes[labelNodeIndex]
		expect(labelNode?.form).toBe('union')
		const branchForms =
			labelNode?.form === 'union'
				? labelNode.branches.map((idx) => nestedGrammar.nodes[idx]?.form)
				: []
		expect(branchForms).toStrictEqual(['string', 'null'])
	})
})
