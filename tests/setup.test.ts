import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDiffuserArchitecture,
	buildDiffuserFixture,
	buildDiffuserTensorData,
	buildFixtureAdapterGGUF,
	buildAdapterPair,
	buildTinyAdapterGGUF,
	computeAdapterReference,
	buildCompressedBase,
	buildCompressedWeights,
	buildQuantBlock,
	buildQuantData,
	captureHeaderRefusal,
	COMPRESSED_PLAN,
	drawIntegers,
	encodeQ4K,
	encodeQ50,
	encodeQ6K,
	encodeQ80,
	OFFSET_SHIFTS,
	QUANT_FORMATS,
	referenceQ4K,
	referenceQ50,
	referenceQ6K,
	referenceQ80,
	buildChatBaseCheckpoint,
	buildChatBaseTokenizerJSON,
	buildHybridBase,
	buildHybridMetadata,
	buildQwen35Header,
	buildQwen35Tensors,
	buildQwen35Tokens,
	HYBRID_ARCHITECTURE,
	HYBRID_ATTENTION_EXTENTS,
	HYBRID_DELTA_EXTENTS,
	QWEN35_ENTRIES,
	QWEN35_ENTRIES_DIGEST,
	QWEN35_MERGES,
	QWEN35_RECORDS_DIGEST,
	QWEN35_SIZE,
	buildGenerationOptions,
	buildTinyChatBase,
	buildTokenizerConfigJSON,
	CHAT_BASE_TEMPLATE,
	collectGeneration,
	collectHeardGeneration,
	COMPLETION_CASES,
	computeGenerationParity,
	computeReferenceLogits,
	GENERATION_CASES,
	GENERATION_CHAT_PROMPT,
	GENERATION_DIGEST_CASES,
	GENERATION_DIGEST_OUTPUTS,
	PREDICT_STEPS,
	splitCompletionBytes,
	streamCompletion,
	buildConfigJSON,
	buildFixtureCheckpoint,
	buildFixtureEntries,
	buildFixtureOutput,
	buildFixtureTensor,
	buildFixtureTokens,
	buildFixtureTypes,
	CLIP_FIXTURE_MERGES,
	CLIP_FIXTURE_TOKENS,
	computeReferenceAttention,
	computeReferenceCLIP,
	computeReferenceCLIPActivation,
	computeReferenceConv2d,
	computeReferenceErf,
	computeReferenceExactGELU,
	computeReferenceGEGLU,
	computeReferenceGroupNorm,
	computeReferenceLayerNorm,
	computeReferenceLinear,
	computeReferenceQuickGELU,
	computeReferenceReLU,
	computeReferenceResNet,
	computeReferenceSiLU,
	computeReferenceSpatialTransformer,
	computeReferenceTimestep,
	computeReferenceUNet,
	computeReferenceUpsample2x,
	computeReferenceVAE,
	computeReferenceVAEMidAttention,
	convertNCHWToRGB,
	listUNetAttentionSpecs,
	listUNetResNetSpecs,
	listVAEResNetSpecs,
	requireReferenceTensor,
	transposeNCHWToSequence,
	transposeSequenceToNCHW,
	buildFixtureValues,
	buildHandGGUF,
	buildLlamaSources,
	buildFixtureSafetensors,
	buildSafetensorsHeader,
	buildShardIndex,
	buildShardNames,
	buildShards,
	buildFixtureTokenizerJSON,
	encodeF16,
	encodeFixtureValues,
	FIXTURE_INV_FREQ,
	FIXTURE_TENSORS,
	buildTokenizerMetadata,
	createRangeFetch,
	createRecordingSource,
	encodeBF16,
	encodeHandFloat32,
	encodeHandFloat64,
	encodeHandString,
	encodeHandSigned,
	encodeHandUnsigned,
	FIXTURE_MERGED,
	GGUF_REFUSALS,
	HAND_FILE,
	computeRelativeError,
	createContext,
	createInertHost,
	createWASMMemory,
	computeGateReference,
	executeForward,
	fillMemory,
	GATE_COMMANDS,
	matchesBits,
	MULTIPLY_SHAPES,
	readRegion,
	SMOLLM_ARCHITECTURE,
	TEST_ARCHITECTURE,
	TEST_MULTIPLY,
	attendReference,
	buildHeadFixture,
	buildProbeHeadFixtures,
	buildTinyBase,
	buildTinyWeights,
	computeLogits,
	computeReferenceDistribution,
	computeParity,
	computeReferenceFeature,
	countYields,
	countYieldsBeforeTimer,
	createBackboneOptions,
	createRecordingExecutor,
	createRecordingForward,
	createRoundlessForward,
	createRoundOptions,
	pickKernelForwardOptions,
	predictCold,
	TINY_HYBRID_LIMIT,
	readTinyTensor,
	buildSeededProbeHeads,
	flipScales,
	flipTensorBit,
	gateReference,
	PARITY_STATES,
	cutState,
	decodeProbeHeads,
	JUDGE_QUESTIONS,
	multiplyReference,
	PROBE_CATEGORIES,
	PROBE_HEADS_MAGIC,
	rankToken,
	recoverLastState,
	rotateReference,
	scaleReference,
	TINY_ARCHITECTURE,
	TINY_TENSORS,
	SLOT_PROGRAM,
	createProgramHost,
	EXITING_PROGRAM,
	renderCommandProgram,
	sendThreadCommand,
	SERVING_PROGRAM,
	THROWING_PROGRAM,
	FAULTING_PROGRAMS,
	loadThreadRecorder,
	RAISING_PROGRAMS,
	readTrap,
	RECORDED_FAILURES,
	sendTrapCommand,
	STRING_THROWING_PROGRAM,
	TICK_WAIT,
	TICKING_PROGRAM,
	readSlotRise,
	SILENT_TICKING_PROGRAM,
	TRAP_ARGUMENTS,
	buildLayeredBase,
	buildMergeRanks,
	buildSeededMerges,
	buildSeededWords,
	encodeByteLevel,
	HOSTILE_LAYERS,
	MERGE_ALPHABETS,
	mergeByRescan,
	buildProviderChatBase,
	collectProviderStream,
	PROVIDER_ADMISSIONS,
	PROVIDER_CASES,
	PROVIDER_MESSAGES,
	PROVIDER_REFUSALS,
	PROVIDER_STREAMS,
	buildSpeedShape,
	computeMedian,
	createRecordingBackbone,
	createReplayBackbone,
	INSTRUCT_360M_GENERATION_CASES,
	readGenerationSpeed,
	readSpeedRun,
	scanSlowMeasures,
	SPEED_FLOOR_CASES,
	SPEED_FLOOR_RECORDED,
	SPEED_FLOOR_SHARE,
	SERVICE_MESSAGES,
	SERVICE_PROMPT,
	SMOLLM2_CHAT_TEMPLATE,
	SPEED_PREFILL,
	SPEED_PROMPT,
	SPEED_RUNS,
	SPEED_TEXT,
	SPEED_TOKENS,
	UNCLEAN_TEXT,
	createTracedBackbone,
	matchesConcurrentMembers,
	matchesSharedLease,
	traceCall,
	computeActivationBytes,
	computeHybridMemory,
	computeHybridRegions,
	createKeepingSampler,
	HYBRID_MEMORY_DIGEST,
	matchesCacheBits,
	FORWARD_RUN_TAIL,
	matchesForwardRun,
	readForwardRun,
	createMockGraphicsDevice,
	createRecordingAdapter,
	createRecordingPort,
	createValidatedMockDevice,
	recordUploads,
} from './setup.js'
import type { LeaseEvent } from './setup.js'
import type { AttendCommand, GateCommand, MultiplyCommand } from '@src/core'
import { Backbone, createSerialExecutor } from '@src/core'
import { captureError, createRecorder, requireValue, waitForDelay } from '@orkestrel/test'
import { isRecord, parseJSON } from '@orkestrel/contract'
import {
	BLOCK_ARCHITECTURE,
	BLOCK_LIMIT,
	BLOCK_MATRICES,
	createFloatBlockContext,
	buildTinyHybridBase,
	buildTinyHybridChatBase,
	TINY_HYBRID_CHAT_TEMPLATE,
	computeHybridLogits,
	computeLaneDot,
	convolveHybridColumns,
	drawHybridValues,
	encodeQ8_0Values,
	exponentiateReference,
	gateHybridRows,
	multiplyHybridRows,
	normalizeHybridRows,
	pickHybridHeads,
	readHybridTensor,
	readHybridVector,
	recurHybridHead,
	rotateHybridHeads,
	TINY_HYBRID_ARCHITECTURE,
	TINY_HYBRID_DRAWS,
	TINY_HYBRID_FAINT,
	unitHybridHeads,
} from './setup.js'
import type { DecodeEntry } from './setup.js'
import {
	buildDecodeBlock,
	buildDecodeFaults,
	buildDecodeReference,
	createImageChat,
	moveSegment,
	buildDecodeTotal,
	buildDecodeUnits,
	computeDecodeBound,
	computeDecodeCenter,
	drawDecodeActivations,
	findDecodeReference,
	findDecodeTensor,
	isDecodeFormat,
	isolateDecodeTensor,
	judgeDecodeLevels,
	listDecodeTensors,
	mapDecodeRun,
	mergeDecodeTallies,
	parseDecodeRecords,
	plantDecodeFault,
	readDecodeControl,
	readDecodeData,
	readDecodeFile,
	readDecodeHalf,
	readDecodeLevels,
	readDecodeProduct,
	readDecodeRange,
	readDecodeRow,
	readDecodeTensor,
	scanDecodeChange,
	summarizeDecodeEntries,
	DECODE_SHAPES,
} from './setup.js'
import {
	buildMultiplyCase,
	buildPassFaultCase,
	buildPassKernelCase,
	checkPassOutput,
	computeMultiplyDepth,
	computePassGamma,
	createPassMemory,
	drawPassValues,
	padPassBytes,
	PASS_FAULT_ROW,
	PASS_KERNEL_CASES,
	PASS_LIMITS,
	plantPassFault,
} from './setup.js'
import {
	buildTinyProjector,
	countSequence,
	createEncoderOptions,
	readTilePass,
	TILE_CASES,
	TINY_PROJECTORS,
	BATCH_SCHEDULER_MATRIX_CACHES,
	BATCH_SCHEDULER_MATRIX_EVENTS,
	BATCH_SCHEDULER_MATRIX_GUARDS,
	BATCH_SCHEDULER_MATRIX_MIXERS,
	BATCH_SCHEDULER_MATRIX_PREFIXES,
	BATCH_SCHEDULER_MATRIX_PRESSURES,
	BATCH_SCHEDULER_MATRIX_SPOKEN,
	BATCH_SCHEDULER_MATRIX_STATES,
	collectBatchSchedulerMatrixCases,
	computeDeltaSequentialReference,
	computeReferenceDither,
	computeReferenceHash,
	createBatchSchedulerFixture,
	createRecordingBatchForward,
	findArgmax,
	runPlantedSharedDeltaControl,
	runPlantedSkippedCowControl,
	TINY_MOE_ARCHITECTURE,
	QUANT_MOE_ARCHITECTURE,
	buildMoEMetadata,
	drawMoEWeight,
	buildMoEBase,
	computeMoEReference,
	createRecordingExpertPager,
	RecordingExpertPager,
	waitAbortableDelay,
	SilentPager,
	stageNothing,
	verifyNothing,
	writeMoEFormatSlice,
} from './setup.js'
import {
	compileKernel,
	exponentiate,
	joinBytes,
	computeActivationOffset,
	computeElements,
	computeMemoryLayout,
	computeWeightLength,
	computeMemoryLength,
	computeProjection,
	computeSharedPrefix,
	computeTensorBytes,
	CONTROL_SLOTS,
	createBackbone,
	GGUF_BLOCKS,
	createChatTemplate,
	createInferProvider,
	createTokenizer,
	GGUF_KEYS,
	digestBytes,
	isDiffuserSource,
	isExpertPager,
	KERNEL_PROGRAM,
	KernelForward,
	MEMORY_ALIGNMENT,
	MemorySource,
	readArchitecture,
	readCheckpoint,
	readGGUFHeader,
	readSafetensors,
	SerialExecutor,
	THREAD_OPCODES,
	UTF8_ENCODER,
	widenHalf,
	widenTensor,
} from '@src/core'

describe('setup layer-count and merge fixtures', () => {
	it('builds the tiny base with only its declared layer count changed', () => {
		const base = readGGUFHeader(buildTinyBase())
		for (const layers of HOSTILE_LAYERS) {
			const header = readGGUFHeader(buildLayeredBase(layers))
			expect(readArchitecture(header.metadata).layers).toBe(layers)
			expect(header.tensors).toStrictEqual(base.tensors)
			expect(header.metadata.size).toBe(base.metadata.size)
		}
		expect(HOSTILE_LAYERS[0]).toBe(TINY_ARCHITECTURE.layers + 1)
	})

	it('merges by rescanning every pair after each merge, the leftmost occurrence first', () => {
		const ranks = new Map([
			['a a', 0],
			['aa a', 1],
		])
		expect(mergeByRescan(['a', 'a', 'a'], ranks)).toStrictEqual(['aaa'])
		expect(mergeByRescan(['a', 'a', 'a', 'a'], ranks)).toStrictEqual(['aa', 'aa'])
		expect(mergeByRescan(['b', 'a'], ranks)).toStrictEqual(['b', 'a'])
		expect(mergeByRescan([], ranks)).toStrictEqual([])
	})

	it('draws the same merges and words for a seed, each merge joining symbols already known', () => {
		for (const alphabet of MERGE_ALPHABETS) {
			const merges = buildSeededMerges(7, alphabet, 24)
			expect(merges).toHaveLength(24)
			expect(buildSeededMerges(7, alphabet, 24)).toStrictEqual(merges)
			for (const [index, merge] of merges.entries()) {
				const known = new Set([
					...alphabet,
					...merges.slice(0, index).map((earlier) => earlier.replace(' ', '')),
				])
				const [left, right] = merge.split(' ')
				const joined = known.has(left ?? '') && known.has(right ?? '')
				expect([merge, joined]).toStrictEqual([merge, true])
			}
			const words = buildSeededWords(7, alphabet, 25, 48)
			expect(words).toHaveLength(25)
			expect(buildSeededWords(7, alphabet, 25, 48)).toStrictEqual(words)
			expect(words.every((word) => word.length <= 48)).toBe(true)
			expect(words.flat().every((symbol) => alphabet.includes(symbol))).toBe(true)
		}
		const other = buildSeededMerges(8, ['a', 'b'], 24)
		expect(other).not.toStrictEqual(buildSeededMerges(7, ['a', 'b'], 24))
	})

	it('ranks merges by index, or in runs that share one rank, and maps text to byte-level symbols', () => {
		expect(Array.from(buildMergeRanks(['a b', 'b c', 'c d'], 1))).toStrictEqual([
			['a b', 0],
			['b c', 1],
			['c d', 2],
		])
		const shared = buildMergeRanks(['a b', 'b c', 'c d', 'd e'], 3)
		expect(Array.from(shared.values())).toStrictEqual([0, 0, 0, 1])
		expect(buildMergeRanks(['a b', 'a b'], 1).get('a b')).toBe(1)
		expect(encodeByteLevel('a é')).toStrictEqual(['a', 'Ġ', 'Ã', '©'])
		expect(encodeByteLevel('')).toStrictEqual([])
	})
})

describe('setup byte encoders', () => {
	it('encodes integers little-endian by arithmetic', () => {
		expect(encodeHandUnsigned(0x0102, 4)).toStrictEqual([2, 1, 0, 0])
		expect(encodeHandUnsigned(2n ** 40n, 8)).toStrictEqual([0, 0, 0, 0, 0, 1, 0, 0])
		expect(encodeHandSigned(-1, 2)).toStrictEqual([0xff, 0xff])
		expect(encodeHandSigned(-300, 2)).toStrictEqual([0xd4, 0xfe])
	})

	it('encodes floats and BF16 as their IEEE bits', () => {
		expect(encodeHandFloat32(1)).toStrictEqual([0, 0, 0x80, 0x3f])
		expect(encodeHandFloat64(1)).toStrictEqual([0, 0, 0, 0, 0, 0, 0xf0, 0x3f])
		expect(Array.from(encodeBF16([1, -2]))).toStrictEqual([0x80, 0x3f, 0x00, 0xc0])
	})

	it('encodes a GGUF string with its byte length', () => {
		expect(encodeHandString('é')).toStrictEqual([2, 0, 0, 0, 0, 0, 0, 0, 0xc3, 0xa9])
	})
})

describe('setup block encoders', () => {
	it('lays out each block as the structure of ggml-common.h does', () => {
		expect(
			Array.from(encodeQ80(0.5, [1, -1, 127, -128, ...new Array<number>(28).fill(0)])),
		).toStrictEqual([0x00, 0x38, 1, 255, 127, 128, ...new Array<number>(28).fill(0)])
		expect(
			Array.from(
				encodeQ50(
					1,
					Array.from({ length: 32 }, (_, index) => index),
				),
			),
		).toStrictEqual([
			0x00,
			0x3c,
			0x00,
			0x00,
			0xff,
			0xff,
			...Array.from({ length: 16 }, (_, index) => index | (index << 4)),
		])
		const scales = [1, 2, 3, 4, 21, 55, 7, 8]
		const minimums = [0, 0, 0, 0, 35, 16, 0, 0]
		const packed = encodeQ4K(1, 0.5, scales, minimums, new Array<number>(256).fill(0))
		expect(Array.from(packed.subarray(0, 4))).toStrictEqual([0x00, 0x3c, 0x00, 0x38])
		expect(Array.from(packed.subarray(4, 16))).toStrictEqual([
			0x41, 0xc2, 3, 4, 0x80, 0x40, 0, 0, 0x35, 0x07, 0x07, 0x08,
		])
		expect(packed).toHaveLength(144)
	})

	it('places the quantized weights of a Q6_K block in its nibbles and bit pairs', () => {
		const quants = new Array<number>(256).fill(0)
		quants[0] = 63
		quants[96] = 48
		const bytes = encodeQ6K(
			1,
			Array.from({ length: 16 }, (_, index) => index - 8),
			quants,
		)
		expect(bytes).toHaveLength(210)
		expect(bytes[0]).toBe(0x0f)
		expect(bytes[32]).toBe(0x00)
		expect(bytes[128]).toBe(0x03 | (0x03 << 6))
		expect(Array.from(bytes.subarray(192, 200))).toStrictEqual([
			248, 249, 250, 251, 252, 253, 254, 255,
		])
		expect(Array.from(bytes.subarray(208))).toStrictEqual([0x00, 0x3c])
	})

	it("computes each reference value by the dequantizer's arithmetic", () => {
		expect(Array.from(referenceQ80(0.5, [2, -3]))).toStrictEqual([1, -1.5])
		expect(Array.from(referenceQ50(2, [0, 16, 31]))).toStrictEqual([-32, 0, 30])
		const fourth = referenceQ4K(
			1,
			0.5,
			[1, 2, 0, 0, 0, 0, 0, 0],
			[0, 2, 0, 0, 0, 0, 0, 0],
			new Array<number>(33).fill(3),
		)
		expect([fourth[0], fourth[32]]).toStrictEqual([3, 5])
		const sixth = referenceQ6K(
			2,
			[3, ...new Array<number>(15).fill(1)],
			[33, ...new Array<number>(15).fill(32), 31],
		)
		expect([sixth[0], sixth[16]]).toStrictEqual([6, -2])
	})

	it("draws a block per seed, each of its format's size, the same block for the same seed", () => {
		for (const format of QUANT_FORMATS) {
			const block = buildQuantBlock(format, 11)
			expect(block.bytes).toHaveLength(GGUF_BLOCKS[format].bytes)
			expect(block.values).toHaveLength(GGUF_BLOCKS[format].elements)
			expect(buildQuantBlock(format, 11)).toStrictEqual(block)
			expect(buildQuantBlock(format, 12).bytes).not.toStrictEqual(block.bytes)
			expect(Array.from(block.values).every(Number.isFinite)).toBe(true)
		}
		const run = buildQuantData('Q8_0', 3, 20)
		expect(Array.from(run.bytes)).toStrictEqual(
			[20, 21, 22].flatMap((seed) => Array.from(buildQuantBlock('Q8_0', seed).bytes)),
		)
		expect(run.values).toHaveLength(96)
	})

	it('draws integers inside their bounds, both ends included over many draws', () => {
		const drawn = drawIntegers(() => 0, 2, -3, 4)
		expect(drawn).toStrictEqual([-3, -3])
		expect(drawIntegers(() => 0.999_999, 2, -3, 4)).toStrictEqual([4, 4])
		expect(drawIntegers(() => 0.5, 0, 1, 2)).toStrictEqual([])
	})
})

describe('setup compressed fixture', () => {
	it("stores each tensor in its planned format, its bytes the format's size, its values its elements", () => {
		const { tensors, values } = buildCompressedWeights()
		expect(tensors.map((tensor) => [tensor.name, tensor.format])).toStrictEqual(
			COMPRESSED_PLAN.map(([name, , format]) => [name, format]),
		)
		for (const tensor of tensors) {
			expect(tensor.bytes).toHaveLength(computeTensorBytes({ ...tensor, offset: 0 }))
			expect(values.get(tensor.name)).toHaveLength(computeElements(tensor.dimensions))
		}
	})

	it('builds a compressed base and a twin that name the same tensors in the same order', () => {
		const { compressed, twin } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const other = readGGUFHeader(twin)
		expect(header.tensors.map((tensor) => tensor.name)).toStrictEqual(
			other.tensors.map((tensor) => tensor.name),
		)
		expect(new Set(other.tensors.map((tensor) => tensor.format))).toStrictEqual(new Set(['F32']))
		expect(header.metadata).toStrictEqual(other.metadata)
		expect(compressed.length).toBeLessThan(twin.length)
	})

	it('places a tensor at an offset a refusing reader would read, and each offset aligned', () => {
		const header = readGGUFHeader(buildCompressedBase().compressed)
		expect(header.tensors.every((tensor) => tensor.offset % 32 === 0)).toBe(true)
		expect(OFFSET_SHIFTS.some((shift) => shift % 2 === 1)).toBe(true)
		expect(captureHeaderRefusal(8, [31], 64)).toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('setup GGUF fixtures', () => {
	it('opens a hand-written file with the magic, version 3, and its counts, padded to 32', () => {
		const bytes = buildHandGGUF(HAND_FILE)
		expect(Array.from(bytes.subarray(0, 8))).toStrictEqual([0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0])
		expect(Array.from(bytes.subarray(8, 24))).toStrictEqual([
			...encodeHandUnsigned(2, 8),
			...encodeHandUnsigned(16, 8),
		])
		expect(buildHandGGUF({}).length).toBe(32)
	})

	it('lists distinct refusal cases', () => {
		expect(new Set(GGUF_REFUSALS.map(([defect]) => defect)).size).toBe(GGUF_REFUSALS.length)
	})
})

describe('setup range fixture', () => {
	const bytes = Uint8Array.of(0, 1, 2, 3, 4)

	it('answers a satisfiable range with 206 and its Content-Range, and records the request', async () => {
		const fixture = createRangeFetch(bytes)
		const response = await fixture.fetch('https://models.test/a', {
			headers: { range: 'bytes=1-2' },
		})
		expect(response.status).toBe(206)
		expect(response.headers.get('content-range')).toBe('bytes 1-2/5')
		expect(Array.from(new Uint8Array(await response.arrayBuffer()))).toStrictEqual([1, 2])
		expect(fixture.recorder.calls[0]?.[0]).toBe('bytes=1-2')
	})

	it('clamps a range past the end, refuses an unsatisfiable one with 416, and answers 200 without ranges', async () => {
		const fixture = createRangeFetch(bytes)
		expect(
			(await fixture.fetch('a', { headers: { range: 'bytes=3-9' } })).headers.get('content-range'),
		).toBe('bytes 3-4/5')
		expect((await fixture.fetch('a', { headers: { range: 'bytes=5-9' } })).status).toBe(416)
		expect((await fixture.fetch('a')).status).toBe(200)
		expect(
			(
				await createRangeFetch(bytes, { ranges: false }).fetch('a', {
					headers: { range: 'bytes=0-0' },
				})
			).status,
		).toBe(200)
	})

	it('applies its faults: hidden header, truncation, skew, status, and a held request', async () => {
		const range = { headers: { range: 'bytes=0-3' } }
		expect(
			(await createRangeFetch(bytes, { expose: false }).fetch('a', range)).headers.has(
				'content-range',
			),
		).toBe(false)
		expect(
			(await (await createRangeFetch(bytes, { truncate: 1 }).fetch('a', range)).arrayBuffer())
				.byteLength,
		).toBe(3)
		expect(
			(await createRangeFetch(bytes, { skew: 1 }).fetch('a', range)).headers.get('content-range'),
		).toBe('bytes 1-4/5')
		expect((await createRangeFetch(bytes, { status: 404 }).fetch('a', range)).status).toBe(404)
		const controller = new AbortController()
		const held = createRangeFetch(bytes, { hold: true }).fetch('a', {
			...range,
			signal: controller.signal,
		})
		controller.abort(new Error('stop'))
		await expect(held).rejects.toThrow('stop')
	})

	it('records every read of a recording source', async () => {
		const { source, recorder } = createRecordingSource(bytes)
		expect(Array.from(await source.read(1, 2))).toStrictEqual([1, 2])
		expect(source.size).toBe(5)
		expect(recorder.calls).toStrictEqual([[1, 2]])
	})
})

describe('setup model fixtures', () => {
	it('builds the synthetic vocabulary: a control token, 256 byte characters, then the merged tokens', () => {
		const tokens = buildFixtureTokens()
		expect(tokens).toHaveLength(1 + 256 + FIXTURE_MERGED.length)
		expect(tokens.slice(257)).toStrictEqual(FIXTURE_MERGED)
		expect(buildFixtureTypes().filter((type) => type === 3)).toHaveLength(1)
		expect(
			buildTokenizerMetadata([['tokenizer.ggml.merges', undefined]]).has('tokenizer.ggml.merges'),
		).toBe(false)
		expect(buildFixtureTokenizerJSON()).toContain('"individual_digits":true')
		expect(buildConfigJSON({ hidden_size: 16 })).toContain('"hidden_size":16')
	})

	it('builds a safetensors file whose header length prefix matches its JSON', () => {
		const bytes = buildFixtureSafetensors([
			{
				name: 'a',
				dtype: 'F32',
				shape: [1],
				bytes: Uint8Array.of(1, 2, 3, 4),
			},
		])
		const length = Number(new DataView(bytes.buffer).getBigUint64(0, true))
		expect(new TextDecoder().decode(bytes.subarray(8, 8 + length))).toContain(
			'"data_offsets":[0,4]',
		)
		expect(Array.from(bytes.subarray(8 + length))).toStrictEqual([1, 2, 3, 4])
		expect(buildSafetensorsHeader('{}').length).toBe(10)
		expect(buildFixtureCheckpoint(false).length).toBeGreaterThan(
			buildFixtureCheckpoint(true).length,
		)
	})

	it('encodes exact half-precision values by their IEEE bits and refuses a value it would round', () => {
		expect(Array.from(encodeF16([1, -2, -0, 2 ** -24, 65504]))).toStrictEqual([
			0x00, 0x3c, 0x00, 0xc0, 0x00, 0x80, 0x01, 0x00, 0xff, 0x7b,
		])
		const values = [-30, -1.5, 0, 0.25, 7, 30]
		const bytes = encodeF16(values)
		expect(
			Array.from({ length: values.length }, (_, index) =>
				widenHalf((bytes[2 * index] ?? 0) | ((bytes[2 * index + 1] ?? 0) << 8)),
			),
		).toStrictEqual(values)
		expect(() => encodeF16([0.1])).toThrow('0.1')
		expect(() => encodeF16([65536])).toThrow('65536')
	})

	it('encodes fixture values in each checkpoint format and builds the checkpoint tensors from them', () => {
		const values = [-30, -1, 0, 5, 30]
		for (const format of ['F32', 'F16', 'BF16'] as const) {
			expect(Array.from(widenTensor(encodeFixtureValues(values, format), format))).toStrictEqual(
				values,
			)
			const entries = buildFixtureEntries(format)
			expect(entries.map((entry) => [entry.name, entry.shape, entry.dtype])).toStrictEqual(
				FIXTURE_TENSORS.map(([name, shape]) => [name, shape, format]),
			)
			const norm = requireValue(entries[1], 'the fixture holds the first block norm')
			expect(Array.from(widenTensor(norm.bytes, format))).toStrictEqual(buildFixtureValues(1, 8))
			expect(buildFixtureOutput(format)).toMatchObject({
				name: 'lm_head.weight',
				shape: [264, 8],
				dtype: format,
			})
			expect(buildFixtureTensor(values, format)).toMatchObject({
				name: 'w',
				dimensions: [5],
				format,
			})
		}
		expect(Array.from(new Float32Array(FIXTURE_INV_FREQ.bytes.slice().buffer))).toStrictEqual([
			1,
			Math.fround(0.01),
		])
	})

	it('names shards and writes an index as transformers saves them', () => {
		expect(buildShardNames(2)).toStrictEqual([
			'model-00001-of-00002.safetensors',
			'model-00002-of-00002.safetensors',
		])
		const index = buildShardIndex([['a', 'model-00001-of-00001.safetensors']], 12)
		expect(parseJSON(index)).toStrictEqual({
			metadata: { total_size: 12 },
			weight_map: { a: 'model-00001-of-00001.safetensors' },
		})
	})

	it('splits a file into shards at tensor boundaries, each padded to 8 bytes, with an index of every tensor', () => {
		const entries = buildFixtureEntries('BF16')
		const weights = buildFixtureSafetensors(entries)
		for (const count of [1, 2, 3]) {
			const { index, shards } = buildShards(weights, buildShardNames(count))
			expect([...shards.keys()]).toStrictEqual(buildShardNames(count))
			const lengths = [...shards.values()].map((bytes) =>
				Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true)),
			)
			expect(lengths.every((length) => length % 8 === 0)).toBe(true)
			const read = [...shards].flatMap(([name, bytes]) =>
				readCheckpoint(bytes).map(
					(tensor) => [tensor.name, name, Array.from(tensor.bytes)] as const,
				),
			)
			expect(read.map(([name]) => name)).toStrictEqual(entries.map((entry) => entry.name))
			expect(read.map(([, , bytes]) => bytes)).toStrictEqual(
				entries.map((entry) => Array.from(entry.bytes)),
			)
			expect(parseJSON(index)).toStrictEqual({
				metadata: {
					total_size: entries.reduce((total, entry) => total + entry.bytes.length, 0),
				},
				weight_map: Object.fromEntries(read.map(([name, shard]) => [name, shard])),
			})
			expect(new Set(read.map(([, shard]) => shard)).size).toBe(count)
		}
	})

	it('maps every GGUF Llama tensor name to its Hugging Face name', () => {
		const sources = buildLlamaSources(2)
		expect(sources.size).toBe(3 + 2 * 9)
		expect(sources.get('blk.1.attn_q.weight')).toBe('model.layers.1.self_attn.q_proj.weight')
	})
})

describe('setup tile fixtures', () => {
	it('counts every start of a byte run, overlapping ones included, and finds an empty run nowhere', () => {
		expect([
			countSequence([1, 1, 1, 2], [1, 1]),
			countSequence([1, 2, 1, 2], [1, 2]),
			countSequence([1, 2], [2, 3]),
			countSequence([1, 2], []),
		]).toStrictEqual([2, 2, 0, 0])
	})

	it('lists tile cases whose shares run every patch head of their pass once, in order', () => {
		expect(
			TILE_CASES.map(({ shares }) =>
				shares.flatMap(([start, end]) =>
					Array.from({ length: end - start }, (_, at) => start + at),
				),
			),
		).toStrictEqual(
			TILE_CASES.map(({ patches }) => Array.from({ length: patches * 2 }, (_, at) => at)),
		)
	})

	it('reads a whole tiled pass as bit-equal, and counts the head a share one item short leaves unwritten', async () => {
		const projector = requireValue(TINY_PROJECTORS[0], 'a projector').projector
		const options = await createEncoderOptions(buildTinyProjector(projector), 8)
		onTestFinished(() => options.executor.destroy())
		const module = requireValue(compileKernel(true, false), 'the strict module')
		expect(readTilePass(options.context, module, 20, [[0, 40]])).toStrictEqual({
			differing: 0,
			finite: true,
		})
		expect(readTilePass(options.context, module, 20, [[0, 39]])).toStrictEqual({
			differing: 8,
			finite: false,
		})
	})
})

describe('setup kernel fixtures', () => {
	it('sizes a memory for the weights, the cache, and every activation row', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const rows = computeProjection(TEST_ARCHITECTURE) + 3 * 64 + 3 * 160
		const activations = (computeActivationOffset(TEST_ARCHITECTURE, 8) + 8 * rows) * 4
		const needed =
			computeMemoryLayout(TEST_ARCHITECTURE, 8).weights + 4 * computeWeightLength(TEST_ARCHITECTURE)
		expect(needed).toBeGreaterThan(activations)
		expect(memory.buffer.byteLength).toBeGreaterThanOrEqual(needed)
		expect(memory.buffer.byteLength - needed).toBeLessThan(65536)
		expect(createWASMMemory(TEST_ARCHITECTURE, 8, true).buffer).toBeInstanceOf(SharedArrayBuffer)
	})

	it('fills the same values for the same seed and other values for another', () => {
		const first = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const second = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const third = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		fillMemory(first, 3)
		fillMemory(second, 3)
		fillMemory(third, 4)
		const length = first.buffer.byteLength / 4
		expect(matchesBits(readRegion(first, 0, length), readRegion(second, 0, length))).toBe(true)
		expect(matchesBits(readRegion(first, 0, length), readRegion(third, 0, length))).toBe(false)
		const values = readRegion(first, 0, length)
		expect(values.every((value) => value >= -0.5 && value < 0.5)).toBe(true)
	})

	it('creates a context with a module unless told not to', () => {
		expect(createContext().module).toBeInstanceOf(WebAssembly.Module)
		expect(createContext({ compiled: false }).module).toBeUndefined()
		expect(createContext({ limit: 4, strict: false })).toMatchObject({
			limit: 4,
			strict: false,
		})
	})

	it('copies a region rather than viewing it', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		const copy = readRegion(memory, 2, 3)
		new Float32Array(memory.buffer).set([1, 2, 3], 2)
		expect(copy).toStrictEqual(new Float32Array([0, 0, 0]))
		expect(readRegion(memory, 2, 3)).toStrictEqual(new Float32Array([1, 2, 3]))
	})

	it('measures relative L2 distance', () => {
		const expected = new Float32Array([3, 4])
		expect(computeRelativeError(expected, new Float32Array([3, 4]))).toBe(0)
		expect(computeRelativeError(expected, new Float32Array([0, 0]))).toBe(1)
		expect(computeRelativeError(expected, new Float32Array([3, 4.5]))).toBeCloseTo(0.1, 10)
		expect(computeRelativeError(expected, new Float32Array([3]))).toBeNaN()
	})

	it('compares bits, telling apart the zeros and matching a NaN', () => {
		expect(matchesBits(new Float32Array([1, 2]), new Float32Array([1, 2]))).toBe(true)
		expect(matchesBits(new Float32Array([0]), new Float32Array([-0]))).toBe(false)
		expect(matchesBits(new Float32Array([Number.NaN]), new Float32Array([Number.NaN]))).toBe(true)
		expect(matchesBits(new Float32Array([1]), new Float32Array([1, 2]))).toBe(false)
	})

	it('records the calls of an inert host', async () => {
		const fixture = createInertHost(2)
		const context = {
			...createContext({ shared: true }),
			control: new SharedArrayBuffer(8),
		}
		await fixture.host.start(SLOT_PROGRAM, context)
		fixture.host.wait(new Int32Array(2), 0, 0, 10)
		await fixture.host.destroy()
		expect(fixture.host.size).toBe(2)
		expect(fixture.starts.calls).toStrictEqual([[SLOT_PROGRAM, context]])
		expect(fixture.destroys.count).toBe(1)
	})

	it('renders a protocol program around its command, and the serving, throwing, and exiting ones', () => {
		const source = renderCommandProgram('globalThis.counted = true')
		expect(source.startsWith('function serveThread(setup, post) {')).toBe(true)
		const positions = [
			`Atomics.add(control, ${CONTROL_SLOTS.ready}, 1)`,
			`=== ${THREAD_OPCODES.stop}) break`,
			'globalThis.counted = true',
			`Atomics.sub(control, ${CONTROL_SLOTS.ready}, 1)`,
		].map((fragment) => source.indexOf(fragment))
		expect(positions.every((position) => position >= 0)).toBe(true)
		expect(positions).toStrictEqual(positions.toSorted((one, two) => one - two))
		expect(SERVING_PROGRAM.source).toContain(`Atomics.add(control, ${CONTROL_SLOTS.done}, 1)`)
		expect(THROWING_PROGRAM.source).toContain('throw new Error(')
		expect(STRING_THROWING_PROGRAM.source).toContain("throw 'worker '")
		expect(EXITING_PROGRAM.source).toContain('process.exit(7)')
		expect(TICKING_PROGRAM.source).toContain('setInterval(')
		expect(SILENT_TICKING_PROGRAM.source).toContain('setInterval(')
		expect(SILENT_TICKING_PROGRAM.source).not.toContain('ready')
		const sources = new Set([
			SERVING_PROGRAM.source,
			THROWING_PROGRAM.source,
			STRING_THROWING_PROGRAM.source,
			EXITING_PROGRAM.source,
			TICKING_PROGRAM.source,
			SILENT_TICKING_PROGRAM.source,
		])
		expect(sources.size).toBe(6)
		expect(TICK_WAIT).toBeGreaterThan(1)
	})

	it('reads no rise on slots nothing raises, and the rise of the one slot a timer raises', async () => {
		const control = new Int32Array(new SharedArrayBuffer(3 * 4))
		expect(await readSlotRise(control, TICK_WAIT)).toStrictEqual([0, 0, 0])
		const timer = setInterval(() => Atomics.add(control, 1, 1), 1)
		onTestFinished(() => clearInterval(timer))
		const rise = await readSlotRise(control, TICK_WAIT)
		expect([rise[0], rise[2]]).toStrictEqual([0, 0])
		expect(rise[1]).toBeGreaterThan(0)
	})

	it('lists the raising programs and the faulting ones, each with the context its refusal carries', () => {
		expect(
			RAISING_PROGRAMS.map(([fault, program, context]) => [fault, program, context(3)]),
		).toStrictEqual([
			[
				'throws an Error',
				THROWING_PROGRAM,
				{
					worker: 3,
					name: 'Error',
					message: 'worker 3 fails on its first command',
				},
			],
			[
				'throws a string',
				STRING_THROWING_PROGRAM,
				{ worker: 3, message: 'worker 3 throws a string' },
			],
		])
		expect(FAULTING_PROGRAMS.slice(0, RAISING_PROGRAMS.length)).toStrictEqual(RAISING_PROGRAMS)
		expect(
			FAULTING_PROGRAMS.slice(RAISING_PROGRAMS.length).map(([fault, program, context]) => [
				fault,
				program,
				context(3),
			]),
		).toStrictEqual([['exits with code 7', EXITING_PROGRAM, { worker: 3 }]])
	})

	it('evaluates the shipped status recorder, and lists each failure it takes with its context', () => {
		const record = loadThreadRecorder()
		const status = new Int32Array(new SharedArrayBuffer(4096))
		record(status.buffer, new SharedArrayBuffer(4), 0)
		expect(status.some((slot) => slot !== 0)).toBe(true)
		expect(RECORDED_FAILURES.map(([failure]) => failure)).toStrictEqual([
			'an Error',
			'a TypeError with no message',
			'an Error whose name cannot be read',
			'a thrown string',
			'a thrown number',
			'a thrown undefined',
			'a value whose text cannot be read',
			'an exit, which throws nothing',
		])
		expect(RECORDED_FAILURES.every(([, , context]) => context['worker'] === 2)).toBe(true)
		expect(RECORDED_FAILURES.at(-1)?.[1]).toBeUndefined()
	})

	it('sends a trapping multiply whose one row falls to the last worker, and reads its trap here', () => {
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 4) * 4))
		sendTrapCommand(control, 3)
		expect(
			Array.from(
				control.subarray(CONTROL_SLOTS.arguments, CONTROL_SLOTS.arguments + TRAP_ARGUMENTS.length),
			),
		).toStrictEqual(TRAP_ARGUMENTS)
		expect(Atomics.load(control, CONTROL_SLOTS.arity)).toBe(TRAP_ARGUMENTS.length)
		expect(
			Array.from(control.subarray(CONTROL_SLOTS.bounds, CONTROL_SLOTS.bounds + 4)),
		).toStrictEqual([0, 0, 0, 1])
		expect(Atomics.load(control, CONTROL_SLOTS.done)).toBe(0)
		expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.multiply)
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(1)
		const trap = readTrap(createContext({ shared: true }))
		expect(trap.name).toBe('RuntimeError')
		expect(trap.message.length).toBeGreaterThan(0)
		expect(captureError(() => readTrap(createContext({ compiled: false })))).toBeInstanceOf(Error)
	})

	it('sends a command by its opcode and a raised generation', () => {
		const control = new Int32Array(new SharedArrayBuffer((CONTROL_SLOTS.bounds + 2) * 4))
		sendThreadCommand(control, THREAD_OPCODES.gate)
		expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.gate)
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(1)
		sendThreadCommand(control, THREAD_OPCODES.stop)
		expect(Atomics.load(control, CONTROL_SLOTS.opcode)).toBe(THREAD_OPCODES.stop)
		expect(Atomics.load(control, CONTROL_SLOTS.generation)).toBe(2)
	})

	it('starts its own program on the host it wraps, whatever program the caller names', async () => {
		const inner = createInertHost(3)
		const host = createProgramHost(inner.host, SERVING_PROGRAM)
		const setup = { control: new SharedArrayBuffer(8) }
		await host.start(KERNEL_PROGRAM, setup)
		host.wait(new Int32Array(2), 0, 0, 10)
		await host.destroy()
		expect(host.size).toBe(3)
		expect(inner.starts.calls).toStrictEqual([[SERVING_PROGRAM, setup]])
		expect(inner.destroys.count).toBe(1)
	})

	it('executes four multiplies, one attention pass, and one gate per layer, all within the memory', async () => {
		const multiplies = createRecorder<readonly [MultiplyCommand]>()
		const passes = createRecorder<readonly [AttendCommand]>()
		const gates = createRecorder<readonly [GateCommand]>()
		executeForward(
			{
				shared: false,
				start: async () => undefined,
				multiply: multiplies.handler,
				attend: passes.handler,
				gate: gates.handler,
				convolve: () => undefined,
				recur: () => undefined,
				destroy: async () => undefined,
			},
			TEST_ARCHITECTURE,
			48,
			3,
			5,
		)
		expect(multiplies.count).toBe(8)
		expect(passes.calls).toStrictEqual([
			[{ layer: 0, count: 3, past: 5 }],
			[{ layer: 1, count: 3, past: 5 }],
		])
		expect(gates.calls.map(([command]) => [command.width, command.count])).toStrictEqual([
			[160, 3],
			[160, 3],
		])
		const executor = new SerialExecutor()
		await executor.start(createContext())
		expect(() => executeForward(executor, TEST_ARCHITECTURE, 48, 48, 0)).not.toThrow()
		await executor.destroy()
	})

	it('holds shapes the layout admits', () => {
		expect(SMOLLM_ARCHITECTURE.dimension / SMOLLM_ARCHITECTURE.queries).toBe(64)
		for (const shape of MULTIPLY_SHAPES) {
			expect(shape.columns % 4).toBe(0)
			expect(shape.count).toBeLessThanOrEqual(48)
		}
		const context = createContext()
		const length = context.memory.buffer.byteLength / 4
		const activations = computeActivationOffset(TEST_ARCHITECTURE, 48)
		for (const gate of GATE_COMMANDS) {
			expect(gate.input + 2 * gate.count * gate.width).toBeLessThanOrEqual(gate.output)
			expect(activations + gate.output + gate.count * gate.width).toBeLessThanOrEqual(length)
			expect(gate.count).toBeLessThanOrEqual(48)
		}
	})

	it('computes a gate command products from the rows a memory holds', () => {
		const memory = createWASMMemory(TEST_ARCHITECTURE, 8, false)
		new Float32Array(memory.buffer).set([1, -2, 3, 0.5, 0, 4, 2, 2], 110)
		const products = computeGateReference(memory, 100, {
			input: 10,
			output: 0,
			width: 2,
			count: 2,
		})
		expect(products).toHaveLength(4)
		expect(products[0]).toBeCloseTo((3 * Math.E) / (1 + Math.E), 6)
		expect(products[1]).toBeCloseTo((-1 * Math.exp(-2)) / (1 + Math.exp(-2)), 6)
		expect(products[2]).toBe(0)
		expect(products[3]).toBeCloseTo((8 * Math.exp(4)) / (1 + Math.exp(4)), 5)
	})
})

describe('setup qwen35 fixtures', () => {
	it("builds the 0.8B file's own header bytes: its entries before the tokenizer, and its tensor records", async () => {
		const bytes = buildQwen35Header()
		const entries = bytes.slice(24, 1497)
		const records = bytes.slice(-18_837)
		expect(await digestBytes(entries)).toBe(QWEN35_ENTRIES_DIGEST)
		expect(await digestBytes(records)).toBe(QWEN35_RECORDS_DIGEST)
		const header = readGGUFHeader(bytes, QWEN35_SIZE)
		expect(Array.from(header.metadata).slice(0, QWEN35_ENTRIES.length)).toStrictEqual(
			QWEN35_ENTRIES,
		)
		expect(header.tensors).toStrictEqual(buildQwen35Tensors())
		expect(header.tensors).toHaveLength(320)
	})

	it('gives the recorded texts a vocabulary of every symbol their merges read and join', () => {
		const tokens = new Set(buildQwen35Tokens())
		expect(tokens.size).toBe(buildQwen35Tokens().length)
		expect(
			QWEN35_MERGES.flatMap((merge) => [...merge.split(' '), merge.replace(' ', '')]).filter(
				(symbol) => !tokens.has(symbol),
			),
		).toStrictEqual([])
		expect(new Set(QWEN35_MERGES).size).toBe(165)
	})

	it('builds a hybrid base whose every element differs, over the extents its tables state', () => {
		const base = buildHybridBase()
		const header = readGGUFHeader(base)
		expect(readArchitecture(header.metadata)).toStrictEqual(HYBRID_ARCHITECTURE)
		expect(header.tensors).toHaveLength(
			2 +
				3 * Object.keys(HYBRID_DELTA_EXTENTS).length +
				Object.keys(HYBRID_ATTENTION_EXTENTS).length,
		)
		const values = new Float32Array(base.slice(header.offset).buffer)
		expect(new Set(values).size).toBe(values.length)
		expect(buildHybridMetadata([['qwen35.block_count', undefined]]).has('qwen35.block_count')).toBe(
			false,
		)
	})
})

describe('setup forward references', () => {
	it('imports the tiny checkpoint into a base of the tiny shape and the fixture vocabulary', () => {
		const header = readGGUFHeader(buildTinyBase())
		expect(readArchitecture(header.metadata)).toStrictEqual(TINY_ARCHITECTURE)
		expect(createTokenizer(header.metadata).encode('hello world')).toStrictEqual([
			259, 112, 262, 109, 101,
		])
		const weights = buildTinyWeights()
		expect(Array.from(weights.keys())).toStrictEqual(TINY_TENSORS.map(([name]) => name))
		expect(weights.get('model.layers.2.mlp.down_proj.weight')).toHaveLength(16 * 24)
	})

	it('gates each value by its sigmoid times the up value beside it', () => {
		const products = gateReference([0, 1, -2], [5, 3, 0.5])
		expect(products).toHaveLength(3)
		expect(products[0]).toBe(0)
		expect(products[1]).toBeCloseTo((3 * Math.E) / (1 + Math.E), 12)
		expect(products[2]).toBeCloseTo(-Math.exp(-2) / (1 + Math.exp(-2)), 12)
		expect(gateReference([1], [])).toStrictEqual([Number.NaN])
	})

	it('multiplies, normalizes, and rotates by the Llama equations', () => {
		expect(multiplyReference(Float32Array.of(1, 2, 3, 4, 5, 6), 2, [1, 0, -1])).toStrictEqual([
			-2, -2,
		])
		const scaled = scaleReference([3, 4], Float32Array.of(1, 2), 0)
		expect(scaled.map((value) => Math.round(value * 1e12) / 1e12)).toStrictEqual(
			[3 / Math.sqrt(12.5), 8 / Math.sqrt(12.5)].map((value) => Math.round(value * 1e12) / 1e12),
		)
		expect(rotateReference([1, 2, 3, 4], 4, 0, 10_000)).toStrictEqual([1, 2, 3, 4])
		const turned = rotateReference([1, 0, 0, 0], 4, 1, 10_000)
		expect(turned.map((value) => Math.round(value * 1e12) / 1e12)).toStrictEqual(
			[Math.cos(1), 0, Math.sin(1), 0].map((value) => Math.round(value * 1e12) / 1e12),
		)
	})

	it('lets the first token attend only itself, and a later token average its causal window', () => {
		const architecture = {
			...TINY_ARCHITECTURE,
			dimension: 2,
			queries: 1,
			groups: 1,
		}
		const outputs = attendReference(
			[
				[0, 0],
				[0, 0],
			],
			[
				[1, 1],
				[1, 1],
			],
			[
				[2, 4],
				[6, 8],
			],
			architecture,
		)
		expect(outputs).toStrictEqual([
			[2, 4],
			[4, 6],
		])
	})

	it('pools a finite feature that moves with the depth', () => {
		const weights = buildTinyWeights()
		const shallow = computeReferenceFeature(weights, TINY_ARCHITECTURE, [1, 2, 3], 1)
		const deep = computeReferenceFeature(weights, TINY_ARCHITECTURE, [1, 2, 3], 3)
		expect(shallow).toHaveLength(16)
		expect(shallow.every(Number.isFinite)).toBe(true)
		expect(computeRelativeError(deep, shallow)).toBeGreaterThan(1e-3)
	})

	it('recovers the last state from two means, and ranks a token among its logits', () => {
		expect(recoverLastState(Float32Array.of(2, 3), Float32Array.of(1, 2), 2)).toStrictEqual([3, 4])
		const logits = computeLogits(Float32Array.of(1, 0, 0, 1, 1, 1), [2, 1])
		expect(Array.from(logits)).toStrictEqual([2, 1, 3])
		expect([0, 1, 2].map((token) => rankToken(logits, token))).toStrictEqual([1, 2, 0])
	})

	it('cuts text to a prefix of an exact token count', () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyBase()).metadata)
		const state = cutState(tokenizer, 'abcdefghijklmnop', 12)
		expect(state).toBe('abcdefghijkl')
		expect(cutState(tokenizer, 'abc', 12)).toBeUndefined()
	})
})

describe('setup judge fixtures', () => {
	it('builds a head whose labels are the question candidate keys and whose distribution sums to 1', async () => {
		const fixture = await buildHeadFixture(JUDGE_QUESTIONS.score, 'a'.repeat(64), 2, 5)
		expect(fixture.record.labels).toStrictEqual(['0', '1', '2'])
		const distribution = computeReferenceDistribution(
			fixture.weights,
			fixture.record.calibration,
			new Float32Array(16).fill(0.5),
		)
		expect(Math.abs(distribution.reduce((sum, value) => sum + value, 0) - 1)).toBeLessThan(1e-12)
	})

	it('records each multiply and each gate and delegates them to the real executor', async () => {
		const counts: number[] = []
		const recording = createRecordingExecutor(new SerialExecutor(), (count) => counts.push(count))
		const context = createContext()
		await recording.executor.start(context)
		const command = {
			...TEST_MULTIPLY,
			rows: 3,
			columns: 4,
			stride: 3,
			count: 2,
		}
		recording.executor.multiply(command)
		recording.executor.multiply(command)
		expect(counts).toStrictEqual([1, 2])
		expect(recording.multiplies.count).toBe(2)
		const activations = computeActivationOffset(TEST_ARCHITECTURE, 48)
		const before = readRegion(context.memory, activations + 4096, 8)
		const gate = { input: 0, output: 4096, width: 4, count: 2 }
		recording.executor.gate(gate)
		expect(recording.gates.calls).toStrictEqual([[gate]])
		expect(readRegion(context.memory, activations + 4096, 8)).not.toStrictEqual(before)
		expect(recording.executor.shared).toBe(false)
		await recording.executor.destroy()
		expect(() => recording.executor.attend({ layer: 0, count: 1, past: 0 })).toThrow(
			expect.objectContaining({ code: 'DESTROYED' }),
		)
	})

	it('records each forward call with the rows its command names as held, and delegates it to the real forward', async () => {
		const base = buildTinyHybridBase()
		const options = await createRoundOptions(base, TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const inner = new KernelForward(pickKernelForwardOptions(options))
		const recording = createRecordingForward(inner)
		await recording.forward.embed({
			tokens: [72, 101],
			depth: 1,
			check: () => undefined,
		})
		const logits = await recording.forward.predict({
			sequence: [72, 101, 108],
			past: 0,
			check: () => undefined,
		})
		const round = await recording.forward.verify?.({
			sequence: [72, 101, 108, 111],
			past: 3,
			count: 1,
			check: () => undefined,
		})
		const state = requireValue(round?.state, 'the delta state')
		await recording.forward.restore?.({ state, count: 0 })
		await recording.forward.destroy()
		expect(recording.commands.calls).toStrictEqual([
			['embed', undefined],
			['predict', 0],
			['verify', 3],
			['restore', undefined],
			['destroy', undefined],
		])
		expect(matchesBits(logits, await predictCold(base, [72, 101, 108], TINY_HYBRID_LIMIT))).toBe(
			true,
		)
		expect(state.past).toBe(3)
		await expect(
			inner.predict({ sequence: [72], past: 0, check: () => undefined }),
		).rejects.toMatchObject({ code: 'DESTROYED' })
	})

	it('passes embed, predict, and destroy to its forward and leaves verify and restore out', async () => {
		const options = await createRoundOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const roundless = createRoundlessForward(recording.forward)
		expect(Object.keys(roundless).toSorted()).toStrictEqual(['destroy', 'embed', 'predict'])
		expect([roundless.verify, roundless.restore]).toStrictEqual([undefined, undefined])
		const { dimension, vocabulary } = options.context.architecture
		const feature = await roundless.embed({
			tokens: [72, 101],
			depth: 1,
			check: () => undefined,
		})
		const logits = await roundless.predict({
			sequence: [72, 101, 108],
			past: 0,
			check: () => undefined,
		})
		await roundless.destroy()
		expect([feature.length, logits.length]).toStrictEqual([dimension, vocabulary])
		expect(recording.commands.calls).toStrictEqual([
			['embed', undefined],
			['predict', 0],
			['destroy', undefined],
		])
	})

	it('decodes P2 heads and rebuilds them as a 7-way head and a two-label correction head', async () => {
		const values = [
			0.5,
			-0.5,
			2,
			4,
			...Array.from({ length: 21 }, (_, index) => index / 10),
			0.25,
			-0.75,
			1.5,
		]
		const bytes = new Uint8Array(16 + 8 * values.length)
		const view = new DataView(bytes.buffer)
		view.setUint32(0, PROBE_HEADS_MAGIC, true)
		view.setUint32(4, 2, true)
		view.setUint32(8, 7, true)
		for (const [index, value] of values.entries()) view.setFloat64(16 + 8 * index, value, true)
		const heads = decodeProbeHeads(bytes)
		expect([heads.columns, heads.classes]).toStrictEqual([2, 7])
		expect(Array.from(heads.scale)).toStrictEqual([2, 4])
		expect(Array.from(heads.binary)).toStrictEqual([0.25, -0.75, 1.5])
		const [category, correction] = await buildProbeHeadFixtures(
			heads,
			'a'.repeat(64),
			18,
			'b'.repeat(64),
		)
		expect(category.record.labels).toStrictEqual(PROBE_CATEGORIES)
		expect(Array.from(category.weights.matrix.subarray(0, 2))).toStrictEqual([
			0, 0.10000000149011612,
		])
		expect(Array.from(category.weights.bias.subarray(0, 2))).toStrictEqual([
			Math.fround(0.2),
			Math.fround(0.5),
		])
		expect(correction.record.labels).toStrictEqual(['true', 'false'])
		expect(Array.from(correction.weights.matrix)).toStrictEqual([0.25, -0.75, 0, 0])
		expect(Array.from(correction.weights.bias)).toStrictEqual([1.5, 0])
		expect(() => decodeProbeHeads(bytes.subarray(0, 24))).toThrow('do not decode')
	})
})

describe('setup parity and yield fixtures', () => {
	it('flips exactly one bit of a named tensor, counted from its first byte', () => {
		const base = buildTinyBase()
		const header = readGGUFHeader(base)
		const tensor = header.tensors.find((entry) => entry.name === 'blk.0.attn_q.weight')
		const flipped = flipTensorBit(base, 'blk.0.attn_q.weight', 22)
		const changed = Array.from(flipped.keys()).filter((index) => flipped[index] !== base[index])
		expect(changed).toStrictEqual([header.offset + (tensor?.offset ?? Number.NaN) + 2])
		expect((flipped[changed[0] ?? 0] ?? 0) ^ (base[changed[0] ?? 0] ?? 0)).toBe(0x40)
		expect(() => flipTensorBit(base, 'blk.9.attn_q.weight', 0)).toThrow('blk.9.attn_q.weight')
	})

	it('flips one bit of each half-precision scale it is given, and leaves every other byte', () => {
		const bytes = Uint8Array.from([0x00, 0x3c, 0x11, 0x22, 0x00, 0xbc])
		expect([...flipScales(bytes, [0, 4], 14)]).toStrictEqual([0x00, 0x7c, 0x11, 0x22, 0x00, 0xfc])
		expect([...flipScales(bytes, [4], 10)]).toStrictEqual([0x00, 0x3c, 0x11, 0x22, 0x00, 0xb8])
		expect([...bytes]).toStrictEqual([0x00, 0x3c, 0x11, 0x22, 0x00, 0xbc])
	})

	it('builds seeded heads of the P2 extents with a positive scale', () => {
		const heads = buildSeededProbeHeads(4, 7)
		expect([heads.columns, heads.classes]).toStrictEqual([4, 7])
		const runs = [heads.mean, heads.scale, heads.multinomial, heads.binary]
		expect(runs.map((run) => run.length)).toStrictEqual([4, 4, 35, 5])
		expect(Array.from(heads.scale).every((value) => value >= 0.5)).toBe(true)
		expect(Array.from(buildSeededProbeHeads(4, 7).multinomial)).toStrictEqual(
			Array.from(heads.multinomial),
		)
	})

	it('counts yields up to the limit, and none once the signal has aborted', async () => {
		const open = new AbortController()
		expect(await countYields(async () => undefined, open.signal, 5)).toBe(5)
		open.abort()
		expect(await countYields(async () => undefined, open.signal, 5)).toBe(0)
	})

	it('counts no setTimeout(0) yield before a setTimeout(0) armed ahead of it', async () => {
		expect(await countYieldsBeforeTimer(() => waitForDelay(0), 100)).toBe(0)
	})

	it('reads a parity digest and one label of the choice head per state', async () => {
		const parity = await computeParity(buildTinyBase())
		expect(parity.digest).toMatch(/^[0-9a-f]{64}$/)
		expect(parity.decisions).toHaveLength(PARITY_STATES.length)
		const labels = ['billing', 'bug', 'other']
		expect(parity.decisions.every((decision) => labels.includes(decision))).toBe(true)
	})

	it('reads the parity on the executor it is given, and destroys that executor', async () => {
		const base = buildTinyBase()
		const executor = createSerialExecutor()
		const parity = await computeParity(base, executor)
		expect(parity).toStrictEqual(await computeParity(base))
		await expect(executor.start(createContext())).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('lists the generation digest cases: every generation case, then longer seeded and greedy runs that fit the chat base', () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
		expect(GENERATION_DIGEST_CASES.slice(0, GENERATION_CASES.length)).toStrictEqual(
			GENERATION_CASES,
		)
		expect(new Set(GENERATION_DIGEST_CASES.map((entry) => entry.name)).size).toBe(
			GENERATION_DIGEST_CASES.length,
		)
		expect(
			GENERATION_DIGEST_CASES.every(
				(entry) => tokenizer.encode(entry.prompt).length + entry.tokens.length <= entry.context,
			),
		).toBe(true)
		expect(
			GENERATION_DIGEST_CASES.every((entry) =>
				entry.tokens.every((token) => !tokenizer.ends.includes(token)),
			),
		).toBe(true)
		const longer = GENERATION_DIGEST_CASES.slice(GENERATION_CASES.length)
		expect(longer.every((entry) => entry.tokens.length > 10)).toBe(true)
		expect(longer.some((entry) => entry.sampler === undefined)).toBe(true)
		expect(
			longer.some((entry) => entry.sampler?.topK !== undefined && entry.sampler.topP !== undefined),
		).toBe(true)
	})

	it('reads each case to the tokens and reason it declares, and digests their JSON text', async () => {
		const chat = buildTinyChatBase()
		const reading = await computeGenerationParity(chat)
		expect(reading.generations).toStrictEqual(GENERATION_DIGEST_OUTPUTS)
		expect(GENERATION_DIGEST_OUTPUTS).toHaveLength(GENERATION_DIGEST_CASES.length)
		expect(reading.digest).toMatch(/^[0-9a-f]{64}$/)
		const last = requireValue(GENERATION_CASES.at(-1), 'the last generation case')
		expect(await computeGenerationParity(chat, [last])).toStrictEqual({
			digest: await digestBytes(UTF8_ENCODER.encode('[[[49],"context"]]')),
			generations: [[[49], 'context']],
		})
	})

	it('reads each case on an executor it creates, which the case destroys', async () => {
		const chat = buildTinyChatBase()
		const cases = GENERATION_CASES.slice(0, 2)
		const executors = cases.map(() => createSerialExecutor())
		const supply = executors.values()
		const reading = await computeGenerationParity(chat, cases, () =>
			requireValue(supply.next().value, 'an executor for each case'),
		)
		expect(reading).toStrictEqual(await computeGenerationParity(chat, cases))
		expect(supply.next().done).toBe(true)
		for (const executor of executors) {
			await expect(executor.start(createContext())).rejects.toMatchObject({ code: 'DESTROYED' })
		}
	})
})

describe('setup prediction and chat-base fixtures', () => {
	it('creates backbone options over a base: its weights in a memory of the layout, a started serial executor, and its digest and tokenizer', async () => {
		const base = buildTinyBase()
		const options = await createBackboneOptions(base, 12)
		try {
			const { context, executor } = options
			expect(options.digest).toBe(await digestBytes(base))
			expect(options.tied).toBe(true)
			expect(options.tokenizer.decode(options.tokenizer.encode('hello world'))).toBe('hello world')
			expect(context.architecture).toStrictEqual(TINY_ARCHITECTURE)
			expect([context.strict, context.limit, context.module, executor.shared]).toStrictEqual([
				true,
				12,
				undefined,
				false,
			])
			expect(context.memory.buffer.byteLength).toBeGreaterThanOrEqual(
				4 * computeMemoryLength(TINY_ARCHITECTURE, 12),
			)
			const embedding = readTinyTensor(buildTinyWeights(), 'model.embed_tokens.weight')
			const layout = computeMemoryLayout(TINY_ARCHITECTURE, 12)
			expect(readRegion(context.memory, layout.weights / 4, embedding.length)).toStrictEqual(
				embedding,
			)
			const gate = {
				input: layout.gated,
				output: layout.product,
				width: TINY_ARCHITECTURE.width,
				count: 1,
			}
			expect(() => executor.gate(gate)).not.toThrow()
			expect(captureError(() => createSerialExecutor().gate(gate))).toMatchObject({
				code: 'ARGUMENT',
				message: 'The executor has not started; call start with a context first.',
			})
		} finally {
			await options.executor.destroy()
		}
	})

	it('lists predict steps whose forward counts follow from the prefix each shares with the step before it', () => {
		const counts = PREDICT_STEPS.map(([tokens], index) => {
			const previous = PREDICT_STEPS[index - 1]?.[0] ?? []
			return tokens.length - Math.min(computeSharedPrefix(previous, tokens), tokens.length - 1)
		})
		expect(counts).toStrictEqual(PREDICT_STEPS.map(([, forwarded]) => forwarded))
		expect(PREDICT_STEPS.every(([tokens]) => tokens.length >= 1 && tokens.length <= 12)).toBe(true)
		expect(
			PREDICT_STEPS.every(([tokens]) =>
				tokens.every((token) => token >= 0 && token < TINY_ARCHITECTURE.vocabulary),
			),
		).toBe(true)
	})

	it('computes single-precision logits over the vocabulary that move with the last token and the order', () => {
		const weights = buildTinyWeights()
		const logits = computeReferenceLogits(weights, TINY_ARCHITECTURE, [72, 101, 108])
		expect(logits).toHaveLength(TINY_ARCHITECTURE.vocabulary)
		expect(Array.from(logits).every((value) => Number.isFinite(value))).toBe(true)
		for (const other of [
			[72, 101, 109],
			[101, 72, 108],
		]) {
			expect(
				computeRelativeError(logits, computeReferenceLogits(weights, TINY_ARCHITECTURE, other)),
			).toBeGreaterThan(1e-3)
		}
	})

	it('builds a tokenizer configuration whose changes replace members and whose undefined members drop', () => {
		expect(parseJSON(buildTokenizerConfigJSON())).toMatchObject({
			bos_token: '<|end|>',
			eos_token: '<|end|>',
			model_max_length: 64,
		})
		const changed = parseJSON(
			buildTokenizerConfigJSON({
				chat_template: 'TEMPLATE',
				bos_token: undefined,
			}),
		)
		expect(changed).toMatchObject({
			chat_template: 'TEMPLATE',
			eos_token: '<|end|>',
		})
		expect(isRecord(changed) && Object.hasOwn(changed, 'bos_token')).toBe(false)
	})

	it('builds the chat vocabulary with <|im_start|> at 264 and <|im_end|> at 265 as special tokens', () => {
		const json = parseJSON(buildChatBaseTokenizerJSON())
		expect(json).toMatchObject({
			added_tokens: [
				{ id: 0, content: '<|end|>' },
				{ id: 264, content: '<|im_start|>', special: true },
				{ id: 265, content: '<|im_end|>', special: true },
			],
			model: { vocab: { '<|im_start|>': 264, '<|im_end|>': 265 } },
		})
	})

	it('names the messages, the start and end tokens, and the generation prompt in the chat template', () => {
		for (const name of ['messages', 'bos_token', 'eos_token', 'add_generation_prompt']) {
			expect(CHAT_BASE_TEMPLATE).toContain(name)
		}
	})

	it('builds the chat checkpoint with a 266-row embedding whose first 264 rows are the tiny one', () => {
		const tensors = readCheckpoint(buildChatBaseCheckpoint())
		expect(tensors.map((tensor) => tensor.name)).toStrictEqual(TINY_TENSORS.map(([name]) => name))
		const embedding = requireValue(tensors[0], 'the embedding')
		const tiny = new Uint8Array(
			buildTinyWeights().get('model.embed_tokens.weight')?.buffer ?? new ArrayBuffer(0),
		)
		expect(embedding.bytes).toHaveLength(266 * TINY_ARCHITECTURE.dimension * 4)
		expect(Array.from(embedding.bytes.subarray(0, tiny.length))).toStrictEqual(Array.from(tiny))
	})

	it('imports the chat base with its template, its start and end ids, and its end-of-generation set', () => {
		const header = readGGUFHeader(buildTinyChatBase())
		expect(readArchitecture(header.metadata)).toStrictEqual({
			...TINY_ARCHITECTURE,
			vocabulary: 266,
		})
		const tokenizer = createTokenizer(header.metadata)
		expect([tokenizer.begin, tokenizer.end, tokenizer.ends, tokenizer.template]).toStrictEqual([
			264,
			265,
			[0, 265],
			CHAT_BASE_TEMPLATE,
		])
		expect(tokenizer.encode('<|im_start|>user\nhi<|im_end|>')).toStrictEqual([
			264, 118, 116, 102, 115, 11, 105, 106, 265,
		])
	})
})

describe('setup completion and generation fixtures', () => {
	it('lists completion cases of 1 to 12 bytes under distinct names, with non-empty stop strings', () => {
		expect(new Set(COMPLETION_CASES.map((entry) => entry.name)).size).toBe(COMPLETION_CASES.length)
		expect(
			COMPLETION_CASES.every((entry) => entry.bytes.length >= 1 && entry.bytes.length <= 12),
		).toBe(true)
		expect(COMPLETION_CASES.every((entry) => entry.stops.every((stop) => stop.length > 0))).toBe(
			true,
		)
		expect(new Set(COMPLETION_CASES.map((entry) => entry.reason))).toStrictEqual(
			new Set(['end', 'stop']),
		)
	})

	it('splits bytes every way into consecutive chunks, the whole run first', () => {
		expect(
			splitCompletionBytes(Uint8Array.of(1, 2, 3)).map((chunks) =>
				chunks.map((chunk) => [...chunk]),
			),
		).toStrictEqual([[[1, 2, 3]], [[1], [2, 3]], [[1, 2], [3]], [[1], [2], [3]]])
		expect(splitCompletionBytes(Uint8Array.of(7)).map((chunks) => chunks.length)).toStrictEqual([1])
	})

	it('streams a completion chunk by chunk, stopping at the first result that carries a reason', () => {
		const chunks = ['Hi', '\nUs', 'er:', ' x'].map((text) => UTF8_ENCODER.encode(text))
		expect(streamCompletion(chunks, ['\nUser:'], 'end')).toStrictEqual([
			{ text: 'Hi' },
			{ text: 'Hi' },
			{ text: 'Hi', reason: 'stop' },
		])
		expect(streamCompletion(chunks, [], 'limit')).toStrictEqual([
			{ text: 'Hi' },
			{ text: 'Hi\nUs' },
			{ text: 'Hi\nUser:' },
			{ text: 'Hi\nUser: x' },
			{ text: 'Hi\nUser: x', reason: 'limit' },
		])
	})

	it('lists generation cases that fit the chat base: distinct names, prompts and tokens within the limit, and no end token among the tokens', () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
		expect(new Set(GENERATION_CASES.map((entry) => entry.name)).size).toBe(GENERATION_CASES.length)
		expect(
			GENERATION_CASES.every(
				(entry) => tokenizer.encode(entry.prompt).length + entry.tokens.length <= entry.context,
			),
		).toBe(true)
		expect(
			GENERATION_CASES.every((entry) =>
				entry.tokens.every((token) => !tokenizer.ends.includes(token)),
			),
		).toBe(true)
		expect(new Set(GENERATION_CASES.map((entry) => entry.reason))).toStrictEqual(
			new Set(['end', 'limit', 'context']),
		)
		const prompt = tokenizer.encode(GENERATION_CHAT_PROMPT)
		expect([prompt.length, prompt[0], prompt.at(-1)]).toStrictEqual([21, 264, 11])
	})

	it('builds generation options from a case: its cap, and a fresh sampler of its seed', () => {
		const [seeded, greedy, capped] = [0, 2, 3].map((index) =>
			requireValue(GENERATION_CASES[index], `generation case ${index}`),
		)
		expect(buildGenerationOptions(requireValue(greedy, 'a greedy case'))).toStrictEqual({})
		expect(buildGenerationOptions(requireValue(capped, 'a capped case'))).toStrictEqual({
			limit: 8,
		})
		const options = buildGenerationOptions(requireValue(seeded, 'a seeded case'))
		expect([options.limit, options.sampler?.seed]).toStrictEqual([undefined, 14])
		expect(buildGenerationOptions(requireValue(seeded, 'a seeded case')).sampler).not.toBe(
			options.sampler,
		)
	})

	it('collects every token a generation yields and the reason it returns', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
		})
		try {
			const generation = backbone.generate(backbone.tokenizer.encode('hello world'), { limit: 3 })
			expect(await collectGeneration(generation)).toStrictEqual([[49, 3, 49], 'limit'])
			expect(await generation.next()).toStrictEqual({
				done: true,
				value: undefined,
			})
		} finally {
			await backbone.destroy()
		}
	})

	it('matches the replacement character and each chat control-token text, and no clean reply', () => {
		const unclean = [
			`Paris${String.fromCodePoint(0xfffd)}`,
			'Paris.<|im_end|>',
			'<|im_start|>assistant',
			'end<|endoftext|>',
		]
		expect(unclean.filter((text) => UNCLEAN_TEXT.test(text))).toStrictEqual(unclean)
		expect(
			['The capital of France is Paris.', 'naïve café 😀', '<|im_end|', 'im_start'].some((text) =>
				UNCLEAN_TEXT.test(text),
			),
		).toBe(false)
	})

	it('holds the text the SmolLM2 chat template renders for the service conversation with the generation prompt', () => {
		expect(
			createChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE }).render(SERVICE_MESSAGES, {
				addGenerationPrompt: true,
			}),
		).toBe(SERVICE_PROMPT)
		expect(
			createChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE }).render(SERVICE_MESSAGES, {
				addGenerationPrompt: false,
			}),
		).toBe(SERVICE_PROMPT.slice(0, -'<|im_start|>assistant\n'.length))
	})

	it('lists the SmolLM2-360M-Instruct generation cases: a greedy reply then a seeded one from the service prompt, each within its cap and context, with no control token among their tokens', () => {
		expect(new Set(INSTRUCT_360M_GENERATION_CASES.map((entry) => entry.name)).size).toBe(2)
		expect(
			INSTRUCT_360M_GENERATION_CASES.map((entry) => [entry.prompt, entry.sampler === undefined]),
		).toStrictEqual([
			[SERVICE_PROMPT, true],
			[SERVICE_PROMPT, false],
		])
		expect(
			INSTRUCT_360M_GENERATION_CASES.every(
				(entry) =>
					entry.limit !== undefined &&
					entry.tokens.length <= entry.limit &&
					(entry.reason === 'limit') === (entry.tokens.length === entry.limit) &&
					entry.reason !== 'context' &&
					entry.limit < entry.context,
			),
		).toBe(true)
		expect(
			INSTRUCT_360M_GENERATION_CASES.every((entry) =>
				entry.tokens.every((token) => Number.isSafeInteger(token) && token > 2 && token < 49_152),
			),
		).toBe(true)
		const seed = INSTRUCT_360M_GENERATION_CASES[1]?.sampler?.seed
		expect(Number.isSafeInteger(seed) && (seed ?? -1) >= 0 && (seed ?? 2 ** 32) < 2 ** 32).toBe(
			true,
		)
	})

	it('reads the nearest-rank median of finite readings, and refuses an empty or non-finite list', () => {
		expect(computeMedian([3, 1, 2])).toBe(2)
		expect(computeMedian([4, 1, 3, 2])).toBe(2)
		expect(computeMedian([7.5])).toBe(7.5)
		expect(computeMedian([30.1, 29.8, 31.4, 12.2, 30.0])).toBe(30.0)
		expect(() => computeMedian([])).toThrow('at least one finite value')
		expect(() => computeMedian([1, Number.NaN, 2])).toThrow('[1, NaN, 2]')
		expect(() => computeMedian([1, Number.POSITIVE_INFINITY])).toThrow('finite')
	})

	it.each(SPEED_FLOOR_CASES)(
		'names the measures past the speed floor for %s',
		(_title, reading, slow) => {
			expect(scanSlowMeasures(reading, SPEED_FLOOR_RECORDED, SPEED_FLOOR_SHARE)).toStrictEqual(slow)
		},
	)

	it('passes a reading equal to the recorded one at a floor of 1, and refuses a floor outside (0, 1]', () => {
		expect(scanSlowMeasures(SPEED_FLOOR_RECORDED, SPEED_FLOOR_RECORDED, 1)).toStrictEqual([])
		expect(
			scanSlowMeasures({ ...SPEED_FLOOR_RECORDED, rate: 31.999 }, SPEED_FLOOR_RECORDED, 1),
		).toStrictEqual(['rate'])
		for (const floor of [0, -0.5, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => scanSlowMeasures(SPEED_FLOOR_RECORDED, SPEED_FLOOR_RECORDED, floor)).toThrow(
				`it was given ${floor}`,
			)
		}
	})

	it("builds the speed shape: the speed text's first 64 tokens, a text's first 1,024, 256 tokens, and 5 runs", () => {
		const tokenizer = createTokenizer(readGGUFHeader(buildTinyChatBase()).metadata)
		const text = SPEED_TEXT.repeat(8)
		const shape = buildSpeedShape(tokenizer, text)
		expect([SPEED_PROMPT, SPEED_PREFILL, SPEED_TOKENS, SPEED_RUNS]).toStrictEqual([
			64, 1024, 256, 5,
		])
		expect(shape).toStrictEqual({
			prompt: tokenizer.encode(SPEED_TEXT).slice(0, 64),
			sequence: tokenizer.encode(text).slice(0, 1024),
			tokens: 256,
			runs: 5,
		})
		expect([shape.prompt.length, shape.sequence.length]).toStrictEqual([64, 1024])
		expect(() => buildSpeedShape(tokenizer, SPEED_TEXT)).toThrow(
			`the texts encode to 64 and ${tokenizer.encode(SPEED_TEXT).length} tokens`,
		)
	})

	it('reads each timed run of a speed reading after a warm-up, each run generating what a fresh backbone generates, with the median of each measure', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => backbone.destroy())
		const fresh = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		onTestFinished(() => fresh.destroy())
		const shape = {
			prompt: backbone.tokenizer.encode('hello world'),
			sequence: backbone.tokenizer.encode('Refund my order'),
			tokens: 3,
			runs: 3,
		}
		const reading = await readGenerationSpeed(backbone, shape)
		const alone = await collectGeneration(fresh.generate(shape.prompt, { limit: 3 }))
		expect(alone).toStrictEqual([[49, 3, 49], 'limit'])
		expect(reading.runs.map((run) => [run.tokens, run.reason])).toStrictEqual([alone, alone, alone])
		expect(
			reading.runs.every(
				(run) =>
					[run.prefill, run.first, run.rate].every(Number.isFinite) &&
					run.prefill > 0 &&
					run.first > 0 &&
					run.rate > 0,
			),
		).toBe(true)
		expect([reading.prefill, reading.first, reading.rate]).toStrictEqual([
			computeMedian(reading.runs.map((run) => run.prefill)),
			computeMedian(reading.runs.map((run) => run.first)),
			computeMedian(reading.runs.map((run) => run.rate)),
		])
		await expect(
			readGenerationSpeed(backbone, {
				...shape,
				sequence: [...shape.prompt, ...shape.sequence],
			}),
		).rejects.toThrow('both open with')
	})

	it('refuses a speed run whose generation ends before its first token', async () => {
		const ending = await createBackbone(
			new MemorySource(
				buildProviderChatBase(new Map([[GGUF_KEYS.turn, { encoding: 'uint32', value: 49 }]])),
			),
			{ executor: createSerialExecutor(), strict: true, limit: 16 },
		)
		onTestFinished(() => ending.destroy())
		const shape = {
			prompt: ending.tokenizer.encode('hello world'),
			sequence: ending.tokenizer.encode('Refund my order'),
			tokens: 3,
			runs: 1,
		}
		expect(ending.tokenizer.ends).toContain(49)
		await expect(readSpeedRun(ending, shape)).rejects.toThrow(
			'The generation ended with end before its first token',
		)
	})

	it('records each generation a recording backbone runs to its end, passing every call to the backbone it records', async () => {
		const inner = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
		})
		onTestFinished(() => inner.destroy())
		const { backbone, generations } = createRecordingBackbone(inner)
		expect([backbone.architecture, backbone.digest, backbone.tokenizer]).toStrictEqual([
			inner.architecture,
			inner.digest,
			inner.tokenizer,
		])
		expect([backbone.strict, backbone.limit]).toStrictEqual([true, 12])
		const prompt = backbone.tokenizer.encode('hello world')
		expect(await collectGeneration(backbone.generate(prompt, { limit: 3 }))).toStrictEqual([
			[49, 3, 49],
			'limit',
		])
		expect(await collectGeneration(backbone.generate(prompt))).toStrictEqual([
			[49, 3, 49, 3, 43, 3, 19],
			'context',
		])
		expect(generations.calls).toStrictEqual([
			[prompt, [49, 3, 49], 'limit'],
			[prompt, [49, 3, 49, 3, 43, 3, 19], 'context'],
		])
		const unfinished = backbone.generate(prompt)
		await unfinished.next()
		await unfinished.return({ reason: 'limit' })
		expect(generations.count).toBe(2)
		expect(matchesBits(await backbone.predict(prompt), await inner.predict(prompt))).toBe(true)
		expect(await backbone.embed(prompt, 1)).toStrictEqual(await inner.embed(prompt, 1))
		await backbone.destroy()
		await expect(inner.predict(prompt)).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it('answers each generation of a replay backbone with its scripted reply, records the prompt and the options it was given, and runs no forward for it', async () => {
		const options = await createBackboneOptions(buildTinyChatBase(), 12)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const inner = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => inner.destroy())
		const { backbone, generations } = createReplayBackbone(inner, 'ok')
		expect([backbone.architecture, backbone.digest, backbone.tokenizer]).toStrictEqual([
			inner.architecture,
			inner.digest,
			inner.tokenizer,
		])
		expect([backbone.strict, backbone.limit]).toStrictEqual([true, 12])
		const prompt = backbone.tokenizer.encode('hello world')
		const named = { limit: 3, prefix: [2, 4] }
		expect(await collectGeneration(backbone.generate(prompt, named))).toStrictEqual([
			inner.tokenizer.encode('ok'),
			'end',
		])
		expect(await collectGeneration(backbone.generate([7, 8]))).toStrictEqual([
			inner.tokenizer.encode('ok'),
			'end',
		])
		expect(inner.tokenizer.encode('ok')).not.toHaveLength(0)
		expect(generations.calls).toStrictEqual([
			[prompt, named],
			[[7, 8], undefined],
		])
		// A generation nobody steps is not recorded, and none of them reached the forward.
		backbone.generate(prompt)
		expect(generations.count).toBe(2)
		expect(recording.commands.calls).toStrictEqual([])
		expect(matchesBits(await backbone.predict(prompt), await inner.predict(prompt))).toBe(true)
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['predict', prompt.length - 1],
		])
	})

	it('`collectHeardGeneration` pairs each yielded token with the count its recorder held at the yield', async () => {
		const heard = createRecorder<[token: number, forced: boolean]>()
		const quiet = createRecorder<[token: number, forced: boolean]>()
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 12,
			on: { token: heard.handler },
		})
		onTestFinished(() => backbone.destroy())
		const prompt = backbone.tokenizer.encode('hello world')
		expect(
			await collectHeardGeneration(backbone.generate(prompt, { limit: 3 }), heard),
		).toStrictEqual([
			[49, 1],
			[3, 2],
			[49, 3],
		])
		expect(
			await collectHeardGeneration(backbone.generate(prompt, { limit: 3 }), quiet),
		).toStrictEqual([
			[49, 0],
			[3, 0],
			[49, 0],
		])
	})
})

describe('setup provider fixtures', () => {
	it('builds the tiny chat base with metadata entries replaced and nothing else changed', () => {
		const chat = buildTinyChatBase()
		expect(buildProviderChatBase(new Map())).toStrictEqual(chat)
		const prepend = buildProviderChatBase(
			new Map([[GGUF_KEYS.prepend, { encoding: 'bool', value: true }]]),
		)
		const [before, after] = [chat, prepend].map((bytes) => readGGUFHeader(bytes))
		expect(after?.metadata.get(GGUF_KEYS.prepend)).toStrictEqual({
			encoding: 'bool',
			value: true,
		})
		expect(before?.metadata.get(GGUF_KEYS.prepend)).toStrictEqual({
			encoding: 'bool',
			value: false,
		})
		expect([...(after?.metadata.keys() ?? [])]).toStrictEqual([...(before?.metadata.keys() ?? [])])
		expect(after?.tensors).toStrictEqual(before?.tensors)
		expect(prepend.subarray(after?.offset)).toStrictEqual(chat.subarray(before?.offset))
	})

	it('renders its messages through the chat base template as the generation chat prompt, and lists one case per reason', () => {
		expect(
			createChatTemplate({
				source: CHAT_BASE_TEMPLATE,
				bosToken: '<|im_start|>',
				eosToken: '<|im_end|>',
			}).render(PROVIDER_MESSAGES, { addGenerationPrompt: true }),
		).toBe(GENERATION_CHAT_PROMPT)
		expect(PROVIDER_CASES.map((entry) => entry.reason)).toStrictEqual([
			'end',
			'limit',
			'context',
			'stop',
		])
		expect(
			PROVIDER_CASES.every(
				(entry) =>
					entry.deltas.join('') === entry.result.content && entry.result.usage?.prompt === 21,
			),
		).toBe(true)
		expect(PROVIDER_STREAMS.map(([name]) => name)).toStrictEqual(['greedily', 'under a seed'])
	})

	it('lists refusals that each name their fields, one for every field together, and admissions that ask for nothing', () => {
		expect(new Set(PROVIDER_REFUSALS.map(([name]) => name)).size).toBe(PROVIDER_REFUSALS.length)
		expect(
			PROVIDER_REFUSALS.slice(0, -1).flatMap(([, , context]) => Object.keys(context)),
		).toStrictEqual(['tools', 'images', 'calls'])
		expect(Object.keys(PROVIDER_REFUSALS.at(-1)?.[2] ?? {}).toSorted()).toStrictEqual([
			'calls',
			'images',
			'tools',
		])
		expect(PROVIDER_ADMISSIONS.map(([name]) => name)).toStrictEqual([
			'an empty tools list',
			'think set to false',
			'empty images and calls',
		])
	})

	it('collects every delta a provider stream yields and the result it returns', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		try {
			const stream = createInferProvider({
				backbone,
				sampler: { temperature: 0 },
				limit: 2,
			}).stream(PROVIDER_MESSAGES, new AbortController().signal)
			expect(await collectProviderStream(stream)).toStrictEqual([
				[
					{ channel: 'content', text: '\n' },
					{ channel: 'content', text: '\n' },
				],
				{
					content: '\n\n',
					usage: { prompt: 21, completion: 2, total: 23 },
					truncated: true,
				},
			])
			expect(await stream.next()).toStrictEqual({
				done: true,
				value: undefined,
			})
		} finally {
			await backbone.destroy()
		}
	})
})

describe('setup tiny hybrid chat base', () => {
	it('builds the tiny hybrid shape over 266 tokens, with the chat markers as control tokens and a chat template learn refuses', () => {
		const base = buildTinyHybridChatBase()
		const header = readGGUFHeader(base)
		expect(buildTinyHybridChatBase()).toStrictEqual(base)
		expect(readArchitecture(header.metadata)).toStrictEqual({
			...TINY_HYBRID_ARCHITECTURE,
			vocabulary: 266,
		})
		const tokenizer = createTokenizer(header.metadata)
		expect(tokenizer.encode('<|im_start|><|im_end|>')).toStrictEqual([264, 265])
		expect([tokenizer.begin, tokenizer.end, tokenizer.ends]).toStrictEqual([
			undefined,
			265,
			[0, 265],
		])
		expect(tokenizer.template).toBe(TINY_HYBRID_CHAT_TEMPLATE)
		expect(
			captureError(() => createChatTemplate({ source: TINY_HYBRID_CHAT_TEMPLATE })),
		).toMatchObject({ code: 'FORMAT' })
	})
})

describe('setup tiny hybrid base and its reference forward', () => {
	const base = buildTinyHybridBase()
	const header = readGGUFHeader(base)

	it("builds a qwen35 file of the tiny hybrid shape, its matrices Q8_0 and its vectors and taps F32, the same from one seed and another from the next, every second value head's rows faint", () => {
		expect(readArchitecture(header.metadata)).toStrictEqual(TINY_HYBRID_ARCHITECTURE)
		expect(
			new Set(
				header.tensors.map((tensor) =>
					tensor.dimensions.length === 2 && !tensor.name.endsWith('conv1d.weight')
						? tensor.format
						: `${tensor.format} vector`,
				),
			),
		).toStrictEqual(new Set(['Q8_0', 'F32 vector']))
		expect(buildTinyHybridBase()).toStrictEqual(base)
		expect(buildTinyHybridBase(14)).not.toStrictEqual(base)
		const qkv = widenTensor(readHybridTensor(base, header, 'blk.0.attn_qkv.weight').bytes, 'Q8_0')
		const [faint = 0, strong = 0, other = 0, last = 0] = [0, 1, 2, 3].map((head) =>
			Math.max(
				...Array.from(qkv.subarray((64 + 16 * head) * 32, (64 + 16 * (head + 1)) * 32), Math.abs),
			),
		)
		expect(faint).toBeLessThan(strong * TINY_HYBRID_FAINT * 4)
		expect(other).toBeLessThan(last * TINY_HYBRID_FAINT * 4)
		expect(
			header.tensors.every(
				(tensor) => tensor.name.replace(/^blk\.\d+\./u, '') in TINY_HYBRID_DRAWS,
			),
		).toBe(true)
	})

	it('draws normal values and spread values from a seeded source, and encodes values as Q8_0 within half a step of each block', () => {
		const spread = drawHybridValues(() => 0.5, 4, ['spread', -2, 2])
		expect(Array.from(spread)).toStrictEqual([0, 0, 0, 0])
		const values = Float32Array.from({ length: 64 }, (_, index) => Math.sin(index) * 3)
		const decoded = widenTensor(encodeQ8_0Values(values), 'Q8_0')
		expect(decoded).toHaveLength(64)
		expect(
			Math.max(...Array.from(decoded, (value, at) => Math.abs(value - (values[at] ?? 0)))),
		).toBeLessThan(3 / 127)
	})

	it('multiplies, normalizes, gates, and exponentiates as the arithmetic it names', () => {
		const tensor = {
			name: 'm',
			dimensions: [2, 2],
			format: 'F32' as const,
			bytes: new Uint8Array(Float32Array.from([1, 2, 3, 4]).buffer),
		}
		expect(Array.from(multiplyHybridRows(tensor, Float32Array.from([1, 1, 2, 0])))).toStrictEqual([
			3, 7, 2, 6,
		])
		expect(
			Array.from(normalizeHybridRows(Float32Array.from([3, 4]), Float32Array.from([1, 2]), 0)),
		).toStrictEqual([Math.fround(3 / Math.sqrt(12.5)), Math.fround(8 / Math.sqrt(12.5))])
		expect(
			Array.from(gateHybridRows(Float32Array.from([0]), Float32Array.from([5]), true)),
		).toStrictEqual([0])
		expect(exponentiateReference(1, true)).toBe(exponentiate(1))
		expect(exponentiateReference(1, false)).toBe(Math.exp(1))
		expect(readHybridVector(base, header, 'output_norm.weight')).toHaveLength(32)
	})

	it('convolves the first row over a window of zeros with its own tap alone, and scales the leading heads to unit length', () => {
		const taps = Float32Array.from([1, 1, 1, 2])
		const [first, second] = convolveHybridColumns(Float32Array.from([3, 5]), taps, 1, false)
		expect(first).toBe(Math.fround(6 / (1 + Math.exp(-6))))
		expect(second).toBe(Math.fround(13 / (1 + Math.exp(-13))))
		expect(Array.from(unitHybridHeads(Float32Array.from([3, 4, 6, 8]), 4, 1, 2, 0))).toStrictEqual([
			Math.fround(0.6),
			Math.fround(0.8),
			6,
			8,
		])
	})

	it('sums a lane dot in four lanes, and runs the delta rule from an empty matrix to the outer product of value and key', () => {
		const vector = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8])
		expect(computeLaneDot(vector, 0, vector)).toBe(204)
		const key = Float32Array.from([1, 0, 0, 0])
		const query = Float32Array.from([0, 0, 0, 2])
		const value = Float32Array.from([1, 2, 3, 4])
		const step = recurHybridHead(new Float32Array(16), { query: key, key, value }, 0.5, 1)
		expect(Array.from(step.matrix)).toStrictEqual([1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0])
		expect(Array.from(step.output)).toStrictEqual([0.5, 1, 1.5, 2])
		const after = recurHybridHead(step.matrix, { query, key, value }, 0.5, 0)
		expect(Array.from(after.output)).toStrictEqual([0, 0, 0, 0])
	})

	it('picks the query and the gate of each head, and rotates only the first rotary lanes, by position', () => {
		const full = Float32Array.from({ length: 2 * 4 * 16 }, (_, index) => index)
		expect(pickHybridHeads(full, 4, 16, 0)[16]).toBe(32)
		expect(pickHybridHeads(full, 4, 16, 16)[0]).toBe(16)
		const rows = Float32Array.from({ length: 2 * 16 }, (_, index) => index + 1)
		const turned = rotateHybridHeads(rows, 1, TINY_HYBRID_ARCHITECTURE)
		expect(Array.from(turned.subarray(0, 16))).toStrictEqual(Array.from(rows.subarray(0, 16)))
		expect(Array.from(turned.subarray(24, 32))).toStrictEqual(Array.from(rows.subarray(24, 32)))
		expect(turned[16]).not.toBe(rows[16])
	})

	it("computes finite logits that differ from a prefix's and from another seed's", () => {
		const tokens = [72, 101, 108, 108, 111]
		const logits = computeHybridLogits(base, tokens, true)
		expect(logits).toHaveLength(264)
		expect(logits.every(Number.isFinite)).toBe(true)
		expect(computeHybridLogits(base, tokens.slice(0, 4), true)).not.toStrictEqual(logits)
		expect(computeHybridLogits(buildTinyHybridBase(14), tokens, true)).not.toStrictEqual(logits)
	})
})

describe('setup decoder helpers', () => {
	it('reads every half-precision word as learn’s widenHalf widens it', () => {
		const word = new DataView(new ArrayBuffer(2))
		const unequal = Array.from({ length: 65536 }, (_, bits) => bits).filter((bits) => {
			word.setUint16(0, bits, true)
			return !Object.is(readDecodeHalf(word, 0), widenHalf(bits))
		})
		expect(unequal).toStrictEqual([])
	})

	it('reads each block format’s steps, shifts, and codes to the values the fixtures’ arithmetic gives', () => {
		const rebuilt = QUANT_FORMATS.map((format) => {
			const { bytes } = buildQuantBlock(format, 11)
			const { steps, shifts, codes } = readDecodeLevels(format, bytes)
			const { span } = DECODE_SHAPES[format]
			return Float32Array.from(codes, (code, index) => {
				const subblock = Math.floor(index / span)
				return (steps[subblock] ?? Number.NaN) * code - (shifts[subblock] ?? Number.NaN)
			})
		})
		expect(rebuilt).toStrictEqual(QUANT_FORMATS.map((format) => buildQuantBlock(format, 11).values))
		expect(() => readDecodeLevels('Q8_0', new Uint8Array(33))).toThrow('Refused')
		expect(() => readDecodeLevels('Q8_0', new Uint8Array(0))).toThrow('Refused')
	})

	it('lists the reference’s spacing under each exponent field, subnormal values included', () => {
		const half = buildDecodeUnits('BF16')
		const single = buildDecodeUnits('F32')
		expect([half.length, half[127], half[128], half[1], half[0]]).toStrictEqual([
			256,
			2 ** -7,
			2 ** -6,
			2 ** -133,
			2 ** -133,
		])
		expect([single[127], single[0]]).toStrictEqual([2 ** -23, 2 ** -149])
	})

	it('refuses a run whose counts disagree or whose step is not finite, and a format the rule skips', () => {
		const levels = readDecodeLevels('Q8_0', buildDecodeBlock('Q8_0', [[0, 0x3c00]]))
		const zeros = new Float32Array(32)
		expect(() => judgeDecodeLevels('Q8_0', levels, zeros, new Float32Array(31), 'F32', 0)).toThrow(
			'references',
		)
		expect(() =>
			judgeDecodeLevels(
				'Q8_0',
				{
					...levels,
					steps: Float64Array.from([Number.POSITIVE_INFINITY]),
				},
				zeros,
				zeros,
				'F32',
				0,
			),
		).toThrow('step or shift')
		expect(judgeDecodeLevels('Q8_0', levels, zeros, zeros, 'F32', 7)).toMatchObject({
			checked: 32,
			failed: 0,
			blocks: [],
		})
		expect(() =>
			readDecodeTensor(
				{
					name: 'plain',
					dimensions: [32, 1],
					format: 'F32',
					offset: 0,
				},
				new Uint8Array(128),
				new Uint8Array(128),
				'F32',
			),
		).toThrow('which the rule does not read')
	})

	it('adds two tallies of one tensor and keeps the larger ratio', () => {
		const one = {
			elements: 32,
			checked: 32,
			zero: 0,
			uneven: 0,
			ends: 1,
			failed: 2,
			blocks: [0],
			ratio: 0.5,
			strays: 3,
		}
		const two = { ...one, zero: 1, ratio: 0.25, blocks: [4] }
		expect(mergeDecodeTallies(one, two)).toStrictEqual({
			elements: 64,
			checked: 64,
			zero: 1,
			uneven: 0,
			ends: 2,
			failed: 4,
			blocks: [0, 4],
			ratio: 0.5,
			strays: 6,
		})
	})

	it('bounds the kernel arm’s gap by its roundings and its underflows', () => {
		expect(computeDecodeBound(1, 32, 0)).toBe(8 * 2 ** -149)
		expect(computeDecodeBound(1, 32, 1)).toBeGreaterThan(6 * 2 ** -24)
		expect(computeDecodeBound(1, 32, 1)).toBeLessThan(6.001 * 2 ** -24)
		expect(computeDecodeBound(9, 288, 1)).toBeGreaterThan(computeDecodeBound(1, 32, 1))
	})

	it('draws the same activations from one seed and others from another', () => {
		const drawn = drawDecodeActivations(64, 5)
		expect(drawn).toHaveLength(64)
		expect(drawn.every(Number.isFinite)).toBe(true)
		expect(drawDecodeActivations(64, 5)).toStrictEqual(drawn)
		expect(drawDecodeActivations(64, 6)).not.toStrictEqual(drawn)
	})

	it('passes the kernel arm on a row and fails a read whose decoded side holds another scale', () => {
		const row = joinBytes([buildQuantBlock('Q8_0', 1).bytes, buildQuantBlock('Q8_0', 2).bytes])
		const input = drawDecodeActivations(64, 5)
		expect(readDecodeProduct(TEST_ARCHITECTURE, 'Q8_0', row, input).passed).toBe(true)
		expect(
			readDecodeProduct(TEST_ARCHITECTURE, 'Q8_0', row, input, flipScales(row, [0], 14)).passed,
		).toBe(false)
		expect(() => readDecodeProduct(TEST_ARCHITECTURE, 'Q8_0', row.subarray(0, 34), input)).toThrow(
			'takes 68 bytes',
		)
	})

	it('reads a compressed fixture clean against its F32 twin and fails a planted scale in its block alone', () => {
		const { compressed, twin } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const reference = readGGUFHeader(twin)
		const entries = readDecodeFile(compressed, header, twin, reference)
		expect(entries.map((entry) => entry.name)).toStrictEqual(
			listDecodeTensors(header).map((tensor) => tensor.name),
		)
		const clean = summarizeDecodeEntries(entries)
		expect(Object.keys(clean.formats).toSorted()).toStrictEqual(['Q4_K', 'Q5_0', 'Q6_K', 'Q8_0'])
		expect(Object.values(clean.formats).map((total) => total.strays)).toStrictEqual([0, 0, 0, 0])
		expect(clean.failures).toStrictEqual([])
		expect(clean.unpassed).toStrictEqual([])
		const fault = buildDecodeFaults(
			{
				nibble: { offset: 16, length: 128 },
				ql: { offset: 0, length: 128 },
			},
			(value) => ((value & 0xf) << 4) | (value >> 4),
		).scale
		const tensor = findDecodeTensor(header, fault.format)
		const { block } = computeDecodeCenter(tensor)
		const copy = plantDecodeFault(
			compressed,
			header.offset + tensor.offset + block * GGUF_BLOCKS.Q8_0.bytes,
			fault,
		)
		const planted = summarizeDecodeEntries(readDecodeFile(copy, header, twin, reference))
		expect(planted.failures).toStrictEqual([[tensor.name, block]])
	})

	it('lists a header’s compressed tensors, picks a fault’s tensor and a reference, and refuses each absence', async () => {
		const { compressed, twin } = buildCompressedBase()
		const header = readGGUFHeader(compressed)
		const reference = readGGUFHeader(twin)
		expect(new Set(listDecodeTensors(header).map((tensor) => tensor.format))).toStrictEqual(
			new Set(['Q4_K', 'Q5_0', 'Q6_K', 'Q8_0']),
		)
		expect(() => listDecodeTensors(reference)).toThrow('no compressed tensor')
		const preferred = findDecodeTensor(header, 'Q4_K')
		expect(preferred.name).toBe('blk.0.attn_q.weight')
		expect(findDecodeTensor(header, 'Q5_0').format).toBe('Q5_0')
		expect(() => findDecodeTensor(reference, 'Q4_K')).toThrow('Q4_K')
		const found = findDecodeReference(reference, preferred)
		expect([found.tensor.name, found.precision]).toStrictEqual(['blk.0.attn_q.weight', 'F32'])
		expect(() => findDecodeReference(header, preferred)).toThrow('no BF16 or F32 reference')
		expect(() => findDecodeReference(reference, { ...preferred, dimensions: [256] })).toThrow(
			'other extents',
		)
		const data = readDecodeData(compressed, header, preferred)
		expect(data).toHaveLength(computeTensorBytes(preferred))
		expect(await readDecodeRange(new MemorySource(compressed), header, preferred)).toStrictEqual(
			new Uint8Array(data),
		)
		expect(isolateDecodeTensor(header, preferred)).toMatchObject({
			offset: 0,
			tensors: [{ name: 'blk.0.attn_q.weight', offset: 0 }],
		})
		expect(isDecodeFormat('Q6_K')).toBe(true)
		expect(isDecodeFormat('F16')).toBe(false)
	})

	it('reads the middle row and block of a tensor, and one row of its data', () => {
		const wide = {
			name: 'wide',
			dimensions: [512, 4],
			format: 'Q4_K',
			offset: 0,
		} as const
		expect(computeDecodeCenter(wide)).toStrictEqual({ row: 2, block: 5 })
		const tensor = {
			name: 'rows',
			dimensions: [64, 3],
			format: 'Q8_0',
			offset: 0,
		} as const
		const data = Uint8Array.from({ length: 204 }, (_, index) => index % 251)
		expect(readDecodeRow(tensor, data, 1)).toStrictEqual(data.subarray(68, 136))
	})

	it('maps a byte rule over one run alone and scans the bytes it changed', () => {
		const bytes = Uint8Array.from([1, 2, 3, 4, 5])
		const copy = mapDecodeRun(bytes, 1, 3, (value) => value + 10)
		expect([...copy]).toStrictEqual([1, 12, 13, 14, 5])
		expect([...bytes]).toStrictEqual([1, 2, 3, 4, 5])
		expect(scanDecodeChange(bytes, copy)).toStrictEqual({
			count: 3,
			first: 1,
			last: 3,
		})
		expect(scanDecodeChange(bytes, bytes)).toStrictEqual({
			count: 0,
			first: -1,
			last: -1,
		})
		expect(() => scanDecodeChange(bytes, copy.subarray(1))).toThrow('another length')
	})

	it.for([
		['nibble', 16, 144],
		['q5', 6, 22],
		['ql', 0, 128],
		['scale', 1, 2],
	] as const)(
		'plants the %s fault inside its region of one block alone, and refuses a block it leaves alike or lacks',
		([name, first, end]) => {
			const fault = buildDecodeFaults(
				{
					nibble: { offset: 16, length: 128 },
					ql: { offset: 0, length: 128 },
				},
				(value) => ((value & 0xf) << 4) | (value >> 4),
			)[name]
			const size = GGUF_BLOCKS[fault.format].bytes
			const bytes = joinBytes([
				buildQuantBlock(fault.format, 3).bytes,
				buildQuantBlock(fault.format, 4).bytes,
			])
			const change = scanDecodeChange(bytes, plantDecodeFault(bytes, size, fault))
			expect(change.count).toBeGreaterThan(0)
			expect(change.first).toBeGreaterThanOrEqual(size + first)
			expect(change.last).toBeLessThan(size + end)
			expect(() => plantDecodeFault(new Uint8Array(size), 0, fault)).toThrow('no value')
			expect(() => plantDecodeFault(bytes, 2 * size, fault)).toThrow('hold no')
		},
	)

	it('reads the kernel arm around a planted row: both sides alike pass, and a mismatched pair fails', () => {
		const tensor = {
			name: 'pair',
			dimensions: [64, 2],
			format: 'Q8_0',
			offset: 0,
		} as const
		const data = joinBytes([1, 2, 3, 4].map((seed) => buildQuantBlock('Q8_0', seed).bytes))
		const control = readDecodeControl(
			TEST_ARCHITECTURE,
			tensor,
			data,
			flipScales(data, [68], 14),
			1,
		)
		expect([
			control.honest.passed,
			control.planted.passed,
			control.mismatched.passed,
		]).toStrictEqual([true, true, false])
		expect(control.planted.decoded).not.toBe(control.honest.decoded)
	})

	it('builds a zeroed block with words joined at their bytes, and a reference of zeros with values set', () => {
		const block = buildDecodeBlock('Q8_0', [
			[0, 0x3c00],
			[2, 0x0001],
			[2, 0x0010],
			[4, 0x7f7f],
		])
		expect(block).toHaveLength(34)
		expect([...block.subarray(0, 7)]).toStrictEqual([0, 0x3c, 0x11, 0, 0x7f, 0x7f, 0])
		const reference = buildDecodeReference(4, [[1, 2.5]])
		expect([...new Float32Array(reference.buffer)]).toStrictEqual([0, 2.5, 0, 0])
	})

	it('sums entries by format and lists each failing block and each unpassed row', () => {
		const tally = {
			elements: 32,
			checked: 32,
			zero: 0,
			uneven: 0,
			ends: 2,
			failed: 0,
			blocks: [],
			ratio: 0.5,
			strays: 0,
		}
		const product = {
			kernel: 1,
			decoded: 1,
			bound: 0.5,
			exact: true,
			passed: true,
		}
		const clean: DecodeEntry = {
			name: 'one',
			format: 'Q8_0',
			tally,
			row: 0,
			product,
		}
		const failing: DecodeEntry = {
			...clean,
			name: 'two',
			tally: { ...tally, failed: 3, blocks: [4, 9] },
			product: { ...product, exact: false, passed: false },
		}
		expect(summarizeDecodeEntries([clean])).toStrictEqual({
			formats: { Q8_0: buildDecodeTotal(1, 32, 2, 1) },
			failures: [],
			unpassed: [],
		})
		expect(summarizeDecodeEntries([clean, failing])).toStrictEqual({
			formats: {
				Q8_0: {
					...buildDecodeTotal(2, 64, 4, 1),
					failed: 3,
					passed: 1,
				},
			},
			failures: [
				['two', 4],
				['two', 9],
			],
			unpassed: ['two'],
		})
	})

	it('parses rows in their positions and refuses an empty list, another value, and a moved row', () => {
		const record = {
			position: 0,
			name: 'one',
			format: 'Q8_0',
			dimensions: [32, 1],
			row: 0,
			tally: {
				elements: 32,
				checked: 32,
				zero: 0,
				uneven: 0,
				ends: 0,
				failed: 0,
				blocks: [],
				ratio: 0.5,
				strays: 0,
			},
			product: {
				kernel: 1,
				decoded: 1,
				bound: 0.5,
				exact: true,
				passed: true,
			},
			share: 0,
			seconds: { read: 0, rule: 0, kernel: 0 },
			ticket: '2026-11-29T00:00:00.000Z',
		}
		const second = { ...record, position: 1, name: 'two' }
		expect(parseDecodeRecords(JSON.stringify([record, second]))).toStrictEqual([record, second])
		expect(parseDecodeRecords('[]')).toBeUndefined()
		expect(parseDecodeRecords('[')).toBeUndefined()
		expect(parseDecodeRecords(JSON.stringify([{ ...record, format: 'F16' }]))).toBeUndefined()
		expect(parseDecodeRecords(JSON.stringify([second]))).toBeUndefined()
	})
})

describe('setup image fixture and segment builders', () => {
	it('moves the segment one code unit later and keeps the length', () => {
		expect(moveSegment('a"x, "b', '"x, ', 1)).toBe('a""x, b')
	})

	it('runs the image chat backbone on the second executor, apart from the encoder on the first', async () => {
		const encoding = createRecordingExecutor(new SerialExecutor())
		const decoding = createRecordingExecutor(new SerialExecutor())
		const { backbone, encoder } = await createImageChat(encoding.executor, decoding.executor)
		onTestFinished(async () => {
			await Promise.all([backbone.destroy(), encoder.destroy()])
		})
		await backbone.predict([0])
		expect(decoding.multiplies.count).toBeGreaterThan(0)
		expect(encoding.multiplies.count).toBe(0)
	})
})

describe('computePassGamma', () => {
	it('bounds n single-precision roundings as n u over one less n u', () => {
		expect(computePassGamma(0)).toBe(0)
		expect(computePassGamma(1)).toBe(2 ** -24 / (1 - 2 ** -24))
		expect(computePassGamma(40)).toBeGreaterThan(40 * 2 ** -24)
	})
})

describe('computeMultiplyDepth', () => {
	it("reads each entry's longest rounding path, the probe's decode and tile depths among them", () => {
		expect([
			computeMultiplyDepth('F32', 96, 3),
			computeMultiplyDepth('Q8_0', 1_024, 1),
			computeMultiplyDepth('Q8_0', 1_024, 8),
		]).toStrictEqual([13, 19, 63])
	})
})

describe('drawPassValues', () => {
	it('draws the same values from one seed, each between its bounds', () => {
		const values = drawPassValues(64, 5, -2, 3)
		expect(values).toStrictEqual(drawPassValues(64, 5, -2, 3))
		expect(values).not.toStrictEqual(drawPassValues(64, 6, -2, 3))
		expect(values.every((value) => value >= -2 && value < 3)).toBe(true)
	})
})

describe('padPassBytes', () => {
	it('pads bytes with zeros to a whole number of words', () => {
		expect(Array.from(padPassBytes(Uint8Array.of(1, 2, 3, 4, 5)))).toStrictEqual([
			1, 2, 3, 4, 5, 0, 0, 0,
		])
		expect(padPassBytes(new Uint8Array(8))).toHaveLength(8)
	})
})

describe('createPassMemory', () => {
	it('holds the state from byte 0 and the weight bytes after it', () => {
		const memory = createPassMemory(Float32Array.of(1.5, -2), Uint8Array.of(7, 9))
		expect(Array.from(new Float32Array(memory.buffer, 0, 2))).toStrictEqual([1.5, -2])
		expect(Array.from(new Uint8Array(memory.buffer, 8, 3))).toStrictEqual([7, 9, 0])
	})
})

describe('checkPassOutput', () => {
	it('reads the largest ratio and every element past its bound, and refuses a mismatched output', () => {
		const kase = buildMultiplyCase('F32', 3, PASS_LIMITS)
		const exact = Float32Array.from(kase.reference)
		const within = checkPassOutput(kase, exact)
		expect(within.refusal).toBeUndefined()
		expect(within.ratio).toBeLessThanOrEqual(1)
		const moved = Float32Array.from(exact, (value, index) =>
			index === 7 ? value + 4 * (kase.bounds[7] ?? 0) : value,
		)
		expect(checkPassOutput(kase, moved).failing).toStrictEqual([7])
		const broken = Float32Array.from(exact, (value, index) => (index === 2 ? Number.NaN : value))
		expect(checkPassOutput(kase, broken).failing).toStrictEqual([2])
		expect(checkPassOutput(kase, exact.subarray(1)).refusal).toBeDefined()
	})
})

describe('PASS_KERNEL_CASES', () => {
	it('builds every case with a finite reference, positive bounds, and bindings inside its buffers', () => {
		const malformed = PASS_KERNEL_CASES.flatMap(([name]) => {
			const kase = buildPassKernelCase(name, PASS_LIMITS)
			const [offset, length] = kase.output
			const bindings = kase.steps.flatMap((step) => step.passes.flatMap((pass) => pass.bindings))
			const sound =
				kase.reference.every(Number.isFinite) &&
				kase.bounds.every((bound) => bound > 0 && Number.isFinite(bound)) &&
				kase.reference.length === length &&
				kase.bounds.length === length &&
				4 * (offset + length) <= (kase.buffers[0]?.length ?? 0) &&
				kase.buffers.every((bytes) => bytes.length % 4 === 0) &&
				bindings.every(
					(binding) =>
						binding.offset + binding.size <=
						Math.ceil((kase.buffers[binding.buffer]?.length ?? 0) / 16) * 16,
				)
			return sound ? [] : [name]
		})
		expect(PASS_KERNEL_CASES.length).toBeGreaterThan(30)
		expect(malformed).toStrictEqual([])
	})
})

describe('buildPassFaultCase', () => {
	it('plants each fault in the device bytes of its row alone, the reference kept clean', () => {
		const readings = (['nibble', 'q5', 'ql', 'scale'] as const).map((fault) => {
			const kase = buildPassFaultCase(fault, PASS_LIMITS)
			const format = requireValue(kase.steps[0]?.passes[0]?.format, 'the case format')
			const clean = buildMultiplyCase(format, 3, PASS_LIMITS)
			const planted = requireValue(kase.buffers[1], 'the planted bytes')
			const original = requireValue(clean.buffers[1], 'the clean bytes')
			const changed = Array.from(planted).flatMap((value, index) =>
				value === original[index] ? [] : [index],
			)
			// A repacked Q8_0 run holds its scales after every row, so its row reads from its scale's offset.
			const pitch = format === 'Q8_0' ? 2 * 3 : planted.length / kase.width
			const start = format === 'Q8_0' ? 40 * 96 : 0
			return [
				fault,
				format,
				kase.reference.every((value, index) => value === clean.reference[index]),
				[...new Set(changed.map((index) => Math.floor((index - start) / pitch)))],
			]
		})
		expect(readings).toStrictEqual([
			['nibble', 'Q4_K', true, [PASS_FAULT_ROW]],
			['q5', 'Q5_0', true, [PASS_FAULT_ROW]],
			['ql', 'Q6_K', true, [PASS_FAULT_ROW]],
			['scale', 'Q8_0', true, [PASS_FAULT_ROW]],
		])
	})
})

describe('plantPassFault', () => {
	it("moves the last normalize pass onto the first one's gain and leaves every other pass", () => {
		const kase = buildPassKernelCase('normalize rows', PASS_LIMITS)
		const pass = requireValue(kase.steps[0]?.passes[0], 'the normalize pass')
		const other = {
			...pass,
			bindings: [...pass.bindings.slice(0, 1), { buffer: 1, offset: 256, size: 384 }],
			parameters: pass.parameters.map((value, index) => (index === 9 ? 64 : value)),
		}
		const planted = plantPassFault([pass, other])
		expect(planted[0]).toBe(pass)
		expect(planted[1]?.bindings).toStrictEqual(pass.bindings)
		expect(planted[1]?.parameters).toStrictEqual(pass.parameters)
		expect(() => plantPassFault([pass])).toThrow('fewer than two normalize passes')
	})
})

describe('setup lease tracing', () => {
	it('records each call and generation start and end under the backbone it runs on, then the destroy, and yields the inner tokens', async () => {
		const events = createRecorder<LeaseEvent>()
		const inner = new Backbone(await createBackboneOptions(buildTinyBase(), 12))
		const traced = createTracedBackbone(inner, events)
		const lone = new Backbone(await createBackboneOptions(buildTinyBase(), 12))
		onTestFinished(() => lone.destroy())
		await traced.embed([72, 101], 1)
		const [tokens] = await collectGeneration(traced.generate([72, 101], { limit: 2 }))
		await traced.destroy()
		expect(events.calls).toStrictEqual([
			['start', inner],
			['end', inner],
			['start', inner],
			['end', inner],
			['destroy', inner],
		])
		expect(tokens).toStrictEqual(
			(await collectGeneration(lone.generate([72, 101], { limit: 2 })))[0],
		)
		const failed = createRecorder<LeaseEvent>()
		await expect(
			traceCall(async () => Promise.reject(new Error('call fault')), lone, failed),
		).rejects.toThrow('call fault')
		expect(failed.calls).toStrictEqual([
			['start', lone],
			['end', lone],
		])
	})

	it('reads a shared lease on one member and concurrent leases on two from the order of their events', async () => {
		const one = new Backbone(await createBackboneOptions(buildTinyBase(), 12))
		const two = new Backbone(await createBackboneOptions(buildTinyBase(), 12))
		onTestFinished(() => one.destroy())
		onTestFinished(() => two.destroy())
		const shared: readonly LeaseEvent[] = [
			['start', one],
			['start', one],
			['end', one],
			['end', one],
		]
		const concurrent: readonly LeaseEvent[] = [
			['start', one],
			['start', two],
			['end', one],
			['end', two],
		]
		const serial: readonly LeaseEvent[] = [
			['start', one],
			['end', one],
			['destroy', one],
			['start', two],
			['end', two],
		]
		expect([shared, concurrent, serial].map(matchesSharedLease)).toStrictEqual([true, false, false])
		expect([shared, concurrent, serial].map(matchesConcurrentMembers)).toStrictEqual([
			false,
			true,
			false,
		])
	})
})

describe('setup context fixtures', () => {
	it('records a shift with the rows it drops, and delegates it to the real forward', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 12)
		onTestFinished(() => options.executor.destroy())
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		await recording.forward.predict({
			sequence: [72, 101, 108, 108, 111, 33],
			past: 0,
			check: () => undefined,
		})
		await recording.forward.shift?.({ keep: 1, discard: 2, rows: 6 })
		const cache = await recording.forward.save?.({ rows: 4 })
		expect(recording.commands.calls).toStrictEqual([
			['predict', 0],
			['shift', 2],
			['save', 4],
		])
		expect(cache?.rows).toBe(4)
	})

	it('reads the whole region computeHybridMemory reads with no chunk, and a caches digest that a flipped delta weight moves', async () => {
		const hybrid = buildTinyHybridBase()
		const regions = await computeHybridRegions(hybrid)
		const flipped = await computeHybridRegions(flipTensorBit(hybrid, 'blk.1.ssm_a', 0))
		expect(regions.memory).toBe(await computeHybridMemory(hybrid))
		expect(regions.memory).toBe(HYBRID_MEMORY_DIGEST)
		expect(regions.cache).toMatch(/^[0-9a-f]{64}$/)
		expect(regions.cache).not.toBe(regions.memory)
		expect(flipped.cache).not.toBe(regions.cache)
	})

	it('counts the activation and quantized bytes of a layout of each row count, rising with the rows', () => {
		// The tiny decoder writes 176 elements a row: 32 projected, 16 attended, 16 residual, 16 normed,
		// 48 gate and up, 24 product, and 24 quantized; and 264 logits; each region end aligned to 16.
		const counts = [1, 5, 12, 24].map((rows) => computeActivationBytes(TINY_ARCHITECTURE, rows))
		const floors = [1, 5, 12, 24].map((rows) => 4 * (176 * rows + 264))
		expect(counts.every((count, index) => count >= (floors[index] ?? 0))).toBe(true)
		expect(
			counts.every((count, index) => count < (floors[index] ?? 0) + 8 * MEMORY_ALIGNMENT),
		).toBe(true)
		expect(counts.toSorted((one, two) => one - two)).toStrictEqual(counts)
		expect(new Set(counts).size).toBe(counts.length)
	})

	it('matches two copies of one cache bit for bit, and refuses one whose single value row lost one bit', async () => {
		const options = await createBackboneOptions(buildTinyHybridBase(), TINY_HYBRID_LIMIT)
		onTestFinished(() => options.executor.destroy())
		const forward = new KernelForward(pickKernelForwardOptions(options))
		await forward.predict({
			sequence: [72, 101, 108],
			past: 0,
			check: () => undefined,
		})
		const one = await forward.save({ rows: 3 })
		const two = await forward.save({ rows: 3 })
		const values = requireValue(two.values[0], "the attention block's value rows")
		const changed = values.slice()
		const bits = new Uint32Array(changed.buffer)
		bits[0] = (bits[0] ?? 0) ^ 1
		const shorter = await forward.save({ rows: 2 })
		expect(matchesCacheBits(one, two)).toBe(true)
		expect(matchesCacheBits(one, { ...two, values: [changed] })).toBe(false)
		expect(matchesCacheBits(one, shorter)).toBe(false)
	})

	it('reads a cold predict, its cache, a continued predict, a prefill, and a round from one forward, and matches a second forward’s reading bit for bit, which a moved token misses', async () => {
		const base = buildTinyHybridBase()
		const sequence = [72, 101, 108, 108, 111]
		const runs = await Promise.all(
			[sequence, sequence, [72, 101, 108, 108, 112]].map(async (tokens) => {
				const options = await createRoundOptions(base, TINY_HYBRID_LIMIT)
				onTestFinished(() => options.executor.destroy())
				return readForwardRun(new KernelForward(pickKernelForwardOptions(options)), tokens)
			}),
		)
		const one = requireValue(runs[0], 'the first reading')
		const two = requireValue(runs[1], 'the second reading')
		const moved = requireValue(runs[2], 'the moved reading')
		const cold = await predictCold(base, [...sequence, ...FORWARD_RUN_TAIL], TINY_HYBRID_LIMIT)
		expect(matchesBits(one.tail, cold)).toBe(true)
		expect([one.opening.states.length, one.round.logits.length, one.cache.rows]).toStrictEqual([
			5, 2, 5,
		])
		expect(matchesForwardRun(one, two)).toBe(true)
		expect(matchesForwardRun(one, moved)).toBe(false)
	})

	it('records a copy of each draw’s logits and draws the highest one', () => {
		const keeping = createKeepingSampler()
		const scores = Float32Array.of(0.5, 2, 1)
		const token = keeping.sampler.sample(scores, [3])
		scores[1] = 0
		expect(token).toBe(1)
		expect(keeping.logits.calls.map(([logits]) => Array.from(logits))).toStrictEqual([[0.5, 2, 1]])
		expect(keeping.histories.calls).toStrictEqual([[[3], [3]]])
	})
})

describe('createFloatBlockContext', () => {
	it.for(BLOCK_MATRICES)(
		'multiplies the F32 twin of the %s shape to the double-precision product within its rounding bound, at 2 tokens',
		async ([format, rows, columns]) => {
			const { context, command } = createFloatBlockContext(format, 2)
			const executor = createSerialExecutor()
			await executor.start(context)
			try {
				executor.multiply(command)
			} finally {
				await executor.destroy()
			}
			const memory = new Float32Array(context.memory.buffer)
			const layout = computeMemoryLayout(BLOCK_ARCHITECTURE, BLOCK_LIMIT)
			const output = computeActivationOffset(BLOCK_ARCHITECTURE, BLOCK_LIMIT) + command.output
			const weights = memory.subarray(layout.weights / 4, layout.weights / 4 + rows * columns)
			const failing = Array.from({ length: 2 * rows }, (_, index) => {
				const token = Math.floor(index / rows)
				const row = index % rows
				const input = memory.subarray(
					layout.activations + token * columns,
					layout.activations + (token + 1) * columns,
				)
				const products = Array.from(
					input,
					(value, column) => value * (weights[row * columns + column] ?? Number.NaN),
				)
				const exact = products.reduce((sum, product) => sum + product, 0)
				const size = products.reduce((sum, product) => sum + Math.abs(product), 0)
				const got = memory[output + token * command.stride + row] ?? Number.NaN
				return [index, Math.abs(got - exact) <= 2 * columns * 2 ** -24 * size + 2 ** -126] as const
			}).filter(([, within]) => !within)
			expect(command.format).toBe('F32')
			expect([command.rows, command.columns]).toStrictEqual([rows, columns])
			expect(weights.some((value) => value !== 0)).toBe(true)
			expect(failing).toStrictEqual([])
		},
	)
})

describe('createRecordingAdapter', () => {
	it('records each weight read and shares the pairs with a scaled view', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 13)
		const { adapter, reads } = createRecordingAdapter({
			digest: 'a'.repeat(64),
			family: 'llama',
			alpha: 4,
			pairs: [pair],
		})
		const scaled = adapter.scaled(0.5)
		expect([adapter.scale, scaled.scale]).toStrictEqual([1, 0.5])
		expect(scaled.pairs).toBe(adapter.pairs)
		expect(reads.count).toBe(0)
		expect(scaled.pairs[0]?.up).toBe(pair.up)
		expect(adapter.pairs[0]?.down).toBe(pair.down)
		expect(reads.calls).toStrictEqual([['attn_q.up'], ['attn_q.down']])
	})
})

describe('buildAdapterPair', () => {
	it('builds deterministic adapter pairs, GGUF bytes, and reference updates', () => {
		const pair = buildAdapterPair(TINY_ARCHITECTURE, 0, 'attn_q', 2, 4, 13)
		expect(pair.name).toBe('blk.0.attn_q.weight')
		expect(pair.columns).toBe(TINY_ARCHITECTURE.dimension)
		expect(pair.down.length).toBe(pair.rank * pair.columns)
		expect(pair.up.length).toBe(pair.rows * pair.rank)
		const raw = buildFixtureAdapterGGUF({
			family: 'llama',
			alpha: 4,
			tensors: [
				{
					name: `${pair.name}.lora_a`,
					dimensions: [pair.columns, pair.rank],
					values: Array.from(pair.down),
				},
				{
					name: `${pair.name}.lora_b`,
					dimensions: [pair.rank, pair.rows],
					values: Array.from(pair.up),
				},
			],
		})
		const tiny = buildTinyAdapterGGUF(TINY_ARCHITECTURE, [[0, 'attn_q']], {
			format: 'BF16',
		})
		expect(raw.byteLength).toBeGreaterThan(0)
		expect(tiny.byteLength).toBeGreaterThan(0)
		const view = new Float32Array(pair.columns + pair.rows)
		view.fill(0.5, 0, pair.columns)
		const updated = computeAdapterReference(view, pair, 0, pair.columns, pair.rows, 1, 1)
		const unchanged = computeAdapterReference(view, pair, 0, pair.columns, pair.rows, 1, 0)
		expect(Array.from(unchanged)).toStrictEqual(Array.from(view))
		expect(updated.length).toBe(view.length)
	})
})

describe('setup batch scheduler fixtures', () => {
	it('exposes frozen matrix catalogs, finds argmax, records batch calls, and detects planted controls', async () => {
		expect(BATCH_SCHEDULER_MATRIX_STATES).toHaveLength(7)
		expect(BATCH_SCHEDULER_MATRIX_MIXERS).toHaveLength(2)
		expect(BATCH_SCHEDULER_MATRIX_PREFIXES).toHaveLength(3)
		expect(BATCH_SCHEDULER_MATRIX_CACHES).toHaveLength(3)
		expect(BATCH_SCHEDULER_MATRIX_PRESSURES).toHaveLength(2)
		expect(BATCH_SCHEDULER_MATRIX_EVENTS).toHaveLength(4)
		expect(BATCH_SCHEDULER_MATRIX_GUARDS).toHaveLength(36)
		expect(BATCH_SCHEDULER_MATRIX_SPOKEN.length).toBeGreaterThan(0)
		expect(findArgmax(Float32Array.of(-2, 3.5, 3.5, 1))).toBe(1)

		const fx = await createBatchSchedulerFixture(buildTinyBase(), {
			slots: 2,
			block: 4,
			chunk: 4,
		})
		onTestFinished(() => fx.destroy())
		const logits = await fx.scheduler.predict([1, 2, 3])
		expect(logits.length).toBe(TINY_ARCHITECTURE.vocabulary)
		expect(fx.calls.count).toBeGreaterThan(0)
		// An attention base writes every span back.
		expect(fx.calls.calls.flatMap(([call]) => call.writebacks)).toStrictEqual(
			fx.calls.calls.flatMap(([call]) => call.pasts.map(() => true)),
		)
		const wrapped = createRecordingBatchForward(fx.forward)
		expect(wrapped.calls.count).toBe(0)
		expect(await runPlantedSharedDeltaControl()).toBe(false)
		expect(await runPlantedSkippedCowControl()).toBe(false)
		const cases = await collectBatchSchedulerMatrixCases()
		expect(cases.length).toBeGreaterThan(0)
	})
})

describe('computeReferenceHash and computeReferenceDither', () => {
	it('computes deterministic unsigned 32-bit Murmur3 fmix32 hashes and counter-seeded dither words', () => {
		expect(computeReferenceHash(0)).toBe(0)
		expect(computeReferenceHash(1)).toBe(computeReferenceHash(1 + 2 ** 32))
		expect(computeReferenceHash(1)).not.toBe(computeReferenceHash(2))
		const word = computeReferenceDither(7, 10, 3, 5)
		expect(Number.isInteger(word) && word >= 0 && word < 2 ** 32).toBe(true)
		expect(computeReferenceDither(7, 10, 3, 5)).toBe(word)
		expect(computeReferenceDither(8, 10, 3, 5)).not.toBe(word)
		expect(computeReferenceDither(7, 11, 3, 5)).not.toBe(word)
	})
})

describe('computeDeltaSequentialReference', () => {
	it('computes closed-form double-precision forward and backward gated delta rule values for a one-step head', () => {
		const q = Float32Array.of(1, 0)
		const k = Float32Array.of(1, 0)
		const v = Float32Array.of(2, 4)
		const beta = Float32Array.of(0.5)
		const logDecay = Float32Array.of(0)
		const initState = new Float32Array(4)
		const dOut = Float32Array.of(1, 1)
		const dStateEnd = new Float64Array(4)
		const result = computeDeltaSequentialReference(
			q,
			k,
			v,
			beta,
			logDecay,
			initState,
			dOut,
			dStateEnd,
			1,
			1,
			1,
			2,
			0.5,
		)
		// S_0 = 0.5 * v * k^T = [[1, 0], [2, 0]], out = 0.5 * S_0 * q = [0.5, 1.0].
		expect(Array.from(result.out)).toStrictEqual([0.5, 1])
		expect(Array.from(result.stateEnd)).toStrictEqual([1, 0, 2, 0])
		expect(Array.from(result.dV)).toStrictEqual([0.25, 0.25])
		expect(Array.from(result.dBeta)).toStrictEqual([3])
		expect(Array.from(result.dQ)).toStrictEqual([1.5, 0])
		expect(Array.from(result.dK)).toStrictEqual([1.5, 0])
		expect(Array.from(result.dLog)).toStrictEqual([0])
	})
})

describe('setup MoE fixtures', () => {
	it('builds synthetic granitemoe GGUF files, computes FP64 reference logits, and records pager calls', () => {
		expect(TINY_MOE_ARCHITECTURE.moe).toStrictEqual({
			experts: 4,
			active: 2,
		})
		expect(QUANT_MOE_ARCHITECTURE.dimension).toBe(256)
		const metadata = buildMoEMetadata(TINY_MOE_ARCHITECTURE)
		expect(readArchitecture(metadata)).toStrictEqual(TINY_MOE_ARCHITECTURE)
		expect(drawMoEWeight(3, 5, 0.25)).toBe(drawMoEWeight(3, 5, 0.25))
		const f32Bytes = buildMoEBase({ format: 'F32', seed: 11 })
		const header = readGGUFHeader(f32Bytes)
		expect(header.tensors.some((tensor) => tensor.name === 'blk.0.ffn_gate_exps.weight')).toBe(true)
		const logits = computeMoEReference(f32Bytes, [1, 2, 3])
		expect(logits).toHaveLength(3)
		expect(logits[2]?.length).toBe(TINY_MOE_ARCHITECTURE.vocabulary)
		const recording = createRecordingExpertPager()
		recording.pager.stage(1, [0, 2])
		const verified = recording.pager.verify?.(1, [0, 3])
		expect(recording.stages).toStrictEqual([{ layer: 1, experts: [0, 2] }])
		expect(verified).toStrictEqual({ hits: 1, misses: 1 })
		expect(recording.verifications).toStrictEqual([
			{ layer: 1, experts: [0, 3], result: { hits: 1, misses: 1 } },
		])
		const sliceBytes = new Uint8Array(256 * 4)
		writeMoEFormatSlice(sliceBytes, 0, 'F32', 256, 7)
		expect(new Float32Array(sliceBytes.buffer)[0]).toBeCloseTo(0.02, 6)
		writeMoEFormatSlice(sliceBytes, 0, 'BF16', 256, 7)
		expect(sliceBytes.some((byte) => byte !== 0)).toBe(true)
		writeMoEFormatSlice(sliceBytes, 0, 'Q8_0', 256, 7)
		expect(sliceBytes.some((byte) => byte !== 0)).toBe(true)
	})

	it('supplies inert pager members and a prototype-carried pager that stage nothing and verify zero tallies', () => {
		const silent = new SilentPager()
		expect(stageNothing()).toBeUndefined()
		expect(verifyNothing()).toStrictEqual({ hits: 0, misses: 0 })
		expect(silent.stage()).toBeUndefined()
		expect(silent.verify()).toStrictEqual({ hits: 0, misses: 0 })
		expect(Object.hasOwn(silent, 'stage') || Object.hasOwn(silent, 'verify')).toBe(false)
		expect(
			[{ stage: stageNothing }, { stage: stageNothing, verify: verifyNothing }, silent].every(
				(value) => isExpertPager(value),
			),
		).toBe(true)
		expect(isExpertPager({ verify: verifyNothing })).toBe(false)
	})
})

describe('waitAbortableDelay', () => {
	it('resolves after the delay and rejects with ABORT when cancelled before or during the wait', async () => {
		await expect(waitAbortableDelay(1)).resolves.toBeUndefined()
		const already = new AbortController()
		already.abort()
		await expect(waitAbortableDelay(50, already.signal)).rejects.toMatchObject({
			name: 'InferError',
			code: 'ABORT',
		})
		const live = new AbortController()
		const pending = waitAbortableDelay(500, live.signal)
		live.abort()
		await expect(pending).rejects.toMatchObject({
			name: 'InferError',
			code: 'ABORT',
		})
	})
})

describe('RecordingExpertPager', () => {
	it('records staged experts and verification counts directly on an instance', () => {
		const pager = new RecordingExpertPager()
		pager.stage(0, [1, 3, 1])
		const first = pager.verify(0, [1, 2])
		expect(first).toStrictEqual({ hits: 1, misses: 1 })
		expect(pager.stages).toStrictEqual([{ layer: 0, experts: [1, 3, 1] }])
		expect(pager.verifications).toStrictEqual([
			{ layer: 0, experts: [1, 2], result: { hits: 1, misses: 1 } },
		])
	})
})

describe('CLIP_FIXTURE_TOKENS', () => {
	it('places exclamation at id 0, ends with special boundary tokens, and backs every merge', () => {
		expect(CLIP_FIXTURE_TOKENS[0]).toBe('!')
		expect(CLIP_FIXTURE_TOKENS[320]).toBe('a</w>')
		expect(CLIP_FIXTURE_TOKENS.at(-2)).toBe('<|startoftext|>')
		expect(CLIP_FIXTURE_TOKENS.at(-1)).toBe('<|endoftext|>')
		const known = new Set(CLIP_FIXTURE_TOKENS)
		expect(known.size).toBe(CLIP_FIXTURE_TOKENS.length)
		for (const merge of CLIP_FIXTURE_MERGES) {
			const [left, right] = merge.split(' ')
			expect(known.has(left ?? '')).toBe(true)
			expect(known.has(right ?? '')).toBe(true)
			expect(known.has(`${left ?? ''}${right ?? ''}`)).toBe(true)
		}
	})
})

describe('computeReferenceErf', () => {
	it('computes exact erf, activations, LayerNorm, GroupNorm, Linear, Conv2d, Upsample2x, GEGLU, attention, timesteps, and RGB conversion', () => {
		expect(computeReferenceErf(0)).toBeCloseTo(0, 6)
		expect(computeReferenceErf(1)).toBeCloseTo(0.84270079, 6)
		expect(computeReferenceErf(-1)).toBeCloseTo(-0.84270079, 6)
		expect(computeReferenceReLU(-2)).toBe(0)
		expect(computeReferenceReLU(3)).toBe(3)
		expect(computeReferenceSiLU(0)).toBe(0)
		expect(computeReferenceQuickGELU(1)).toBeCloseTo(1 / (1 + Math.exp(-1.702)), 10)
		expect(computeReferenceExactGELU(1)).toBeCloseTo(0.8413447, 6)
		expect(computeReferenceCLIPActivation(1, 'quickgelu')).toBe(computeReferenceQuickGELU(1))
		expect(computeReferenceCLIPActivation(1, 'gelu')).toBe(computeReferenceExactGELU(1))

		const ln = computeReferenceLayerNorm(
			Float64Array.of(1, 3),
			1,
			2,
			Float64Array.of(2, 2),
			Float64Array.of(0.5, -0.5),
			0,
		)
		expect(Array.from(ln)).toStrictEqual([-1.5, 1.5])

		const gn = computeReferenceGroupNorm(
			Float64Array.of(1, 3, 2, 4),
			2,
			1,
			2,
			2,
			Float64Array.of(1, 1),
			Float64Array.of(0, 0),
			0,
		)
		expect(Array.from(gn)).toStrictEqual([-1, 1, -1, 1])

		const lin = computeReferenceLinear(
			Float64Array.of(1, 2),
			1,
			2,
			Float64Array.of(3, 4, 5, 6),
			2,
			Float64Array.of(1, -1),
		)
		expect(Array.from(lin)).toStrictEqual([12, 16])

		const conv = computeReferenceConv2d(
			Float64Array.of(1, 2, 3, 4),
			1,
			2,
			2,
			Float64Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1),
			1,
			3,
			3,
			1,
			1,
			Float64Array.of(0.5),
		)
		expect(Array.from(conv)).toStrictEqual([10.5, 10.5, 10.5, 10.5])

		const up = computeReferenceUpsample2x(Float64Array.of(1, 2, 3, 4), 1, 2, 2)
		expect(Array.from(up)).toStrictEqual([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4])

		const geglu = computeReferenceGEGLU(Float64Array.of(2, 0), 1, 1)
		expect(geglu[0]).toBe(0)

		// Causal attention masks position 1 from position 0; identical keys yield exact value mean.
		const q = Float64Array.of(1, 0, 1, 0)
		const k = Float64Array.of(1, 0, 10, 0)
		const v = Float64Array.of(1, 2, 9, 8)
		const causal = computeReferenceAttention(q, k, v, 2, 2, 1, 2, true)
		const full = computeReferenceAttention(q, k, v, 2, 2, 1, 2, false)
		expect(Array.from(causal.slice(0, 2))).toStrictEqual([1, 2])
		expect(full[0]).toBeGreaterThan(8)
		const equalKeys = computeReferenceAttention(
			Float64Array.of(1, 0, 0, 1),
			Float64Array.of(1, 0, 1, 0),
			Float64Array.of(2, 6, 8, 10),
			2,
			2,
			1,
			2,
			false,
		)
		expect(Array.from(equalKeys)).toStrictEqual([5, 8, 5, 8])

		// Sinusoidal timestep flips [cos, sin] while LCM guidance keeps [sin, cos] with shift 1.
		const tEmb = computeReferenceTimestep(1, 4, true, 0)
		expect(tEmb[0]).toBeCloseTo(Math.cos(1), 10)
		expect(tEmb[2]).toBeCloseTo(Math.sin(1), 10)
		const gEmb = computeReferenceTimestep(1, 4, false, 1)
		expect(gEmb[0]).toBeCloseTo(Math.sin(1), 10)
		expect(gEmb[2]).toBeCloseTo(Math.cos(1), 10)

		const nchw = Float64Array.of(1, 2, 3, 4, 5, 6)
		expect(
			Array.from(transposeSequenceToNCHW(transposeNCHWToSequence(nchw, 2, 3), 2, 3)),
		).toStrictEqual(Array.from(nchw))
		expect(
			Array.from(convertNCHWToRGB(Float64Array.of(-2, 0, -1, 1, 2, -0.5), 1, 2, false)),
		).toStrictEqual([0, 0, 255, 128, 255, 64])
		expect(
			Array.from(convertNCHWToRGB(Float64Array.of(-0.5, 0.5, 0, 1, 1.5, 0.25), 1, 2, true)),
		).toStrictEqual([0, 0, 255, 128, 255, 64])
		expect(() => requireReferenceTensor(new Map(), 'missing')).toThrow('Missing reference tensor')
	})
})

describe('computeReferenceUNet', () => {
	it('satisfies exact residual, bias, epsilon, and clamping invariants across every composite oracle', () => {
		const sd1 = buildDiffuserFixture('sd1', 'F32', 23)
		const sd1Tokens = [
			sd1.architecture.clip.begin,
			320,
			513,
			sd1.architecture.clip.end,
			sd1.architecture.clip.end,
			sd1.architecture.clip.end,
			sd1.architecture.clip.end,
			sd1.architecture.clip.end,
		]

		// Zeroing CLIP residual outputs with norm=false yields exact token + position embeddings.
		const clipZero = new Map(sd1.weights.clip)
		for (let layer = 0; layer < sd1.architecture.clip.layers; layer += 1) {
			for (const suffix of [
				'self_attn.out_proj.weight',
				'self_attn.out_proj.bias',
				'mlp.fc2.weight',
				'mlp.fc2.bias',
			]) {
				const key = `encoder.layers.${layer}.${suffix}`
				const orig = requireValue(clipZero.get(key), key)
				clipZero.set(key, {
					shape: orig.shape,
					values: new Float64Array(orig.values.length),
				})
			}
		}
		const clipId = computeReferenceCLIP(
			sd1Tokens,
			{ ...sd1.architecture.clip, norm: false },
			clipZero,
		)
		const tokEmb = requireReferenceTensor(sd1.weights.clip, 'embeddings.token_embedding.weight')
		const posEmb = requireReferenceTensor(sd1.weights.clip, 'embeddings.position_embedding.weight')
		const clipExpected = Float64Array.from(
			{
				length: sd1.architecture.clip.length * sd1.architecture.clip.dimension,
			},
			(_, index) => {
				const pos = Math.floor(index / sd1.architecture.clip.dimension)
				const col = index % sd1.architecture.clip.dimension
				const tok = sd1Tokens[pos] ?? 0
				return (
					(tokEmb[tok * sd1.architecture.clip.dimension + col] ?? 0) +
					(posEmb[pos * sd1.architecture.clip.dimension + col] ?? 0)
				)
			},
		)
		expect(clipId).toStrictEqual(clipExpected)

		// Zeroing conv2 on an equal-channel ResNet returns the input unchanged through the skip path.
		const resInput = Float64Array.from({ length: 16 * 2 * 2 }, (_, i) => (i - 30) * 0.25)
		const vaeResZero = new Map(sd1.weights.vae)
		for (const suffix of ['conv2.weight', 'conv2.bias']) {
			const key = `decoder.mid_block.resnets.0.${suffix}`
			const orig = requireValue(vaeResZero.get(key), key)
			vaeResZero.set(key, {
				shape: orig.shape,
				values: new Float64Array(orig.values.length),
			})
		}
		expect(
			computeReferenceResNet(
				resInput,
				16,
				16,
				2,
				2,
				4,
				1e-6,
				'decoder.mid_block.resnets.0',
				vaeResZero,
			),
		).toStrictEqual(resInput)

		// Zeroing to_out on VAE mid-attention returns the input unchanged through the residual path.
		const vaeMidZero = new Map(sd1.weights.vae)
		for (const suffix of ['to_out.weight', 'to_out.bias']) {
			const key = `decoder.mid_block.attentions.0.${suffix}`
			const orig = requireValue(vaeMidZero.get(key), key)
			vaeMidZero.set(key, {
				shape: orig.shape,
				values: new Float64Array(orig.values.length),
			})
		}
		expect(computeReferenceVAEMidAttention(resInput, 16, 2, 2, 4, 1e-6, vaeMidZero)).toStrictEqual(
			resInput,
		)

		// SpatialTransformer: zero proj_out returns input; identity projections isolate outer GroupNorm eps=1e-6.
		const stPrefix = 'down_blocks.0.attentions.0'
		const stInput = Float64Array.from({ length: 8 * 2 * 2 }, (_, i) => (i % 2) * 2e-3)
		const stZero = new Map(sd1.weights.unet)
		for (const suffix of ['proj_out.weight', 'proj_out.bias']) {
			const key = `${stPrefix}.${suffix}`
			const orig = requireValue(stZero.get(key), key)
			stZero.set(key, {
				shape: orig.shape,
				values: new Float64Array(orig.values.length),
			})
		}
		expect(
			computeReferenceSpatialTransformer(
				stInput,
				8,
				2,
				2,
				clipId,
				sd1.architecture.clip.length,
				sd1.architecture.unet.context,
				4,
				false,
				1,
				2,
				4,
				false,
				stPrefix,
				stZero,
			),
		).toStrictEqual(stInput)

		const eye8 = new Float64Array(64)
		for (let i = 0; i < 8; i += 1) eye8[i * 9] = 1
		const stEps = new Map(sd1.weights.unet)
		stEps.set(`${stPrefix}.norm.weight`, {
			shape: [8],
			values: new Float64Array(8).fill(1),
		})
		stEps.set(`${stPrefix}.norm.bias`, {
			shape: [8],
			values: new Float64Array(8),
		})
		stEps.set(`${stPrefix}.proj_in.weight`, {
			shape: [8, 8, 1, 1],
			values: eye8,
		})
		stEps.set(`${stPrefix}.proj_in.bias`, {
			shape: [8],
			values: new Float64Array(8),
		})
		stEps.set(`${stPrefix}.proj_out.weight`, {
			shape: [8, 8, 1, 1],
			values: eye8,
		})
		stEps.set(`${stPrefix}.proj_out.bias`, {
			shape: [8],
			values: new Float64Array(8),
		})
		for (const suffix of [
			'transformer_blocks.0.attn1.to_out.0.weight',
			'transformer_blocks.0.attn1.to_out.0.bias',
			'transformer_blocks.0.attn2.to_out.0.weight',
			'transformer_blocks.0.attn2.to_out.0.bias',
			'transformer_blocks.0.ff.net.2.weight',
			'transformer_blocks.0.ff.net.2.bias',
		]) {
			const key = `${stPrefix}.${suffix}`
			const orig = requireValue(stEps.get(key), key)
			stEps.set(key, {
				shape: orig.shape,
				values: new Float64Array(orig.values.length),
			})
		}
		const stEpsOut = computeReferenceSpatialTransformer(
			stInput,
			8,
			2,
			2,
			clipId,
			sd1.architecture.clip.length,
			sd1.architecture.unet.context,
			4,
			false,
			1,
			2,
			4,
			false,
			stPrefix,
			stEps,
		)
		// Group variance is 1e-6, so (0 - 1e-3) / sqrt(1e-6 + 1e-6) = -1/sqrt(2) (versus -0.3015 at 1e-5).
		expect((stEpsOut[0] ?? 0) - (stInput[0] ?? 0)).toBeCloseTo(-Math.SQRT1_2, 10)

		// UNet: zero conv_out weight with known bias emits exact constant channel values across all pixels.
		const unetBias = Float64Array.of(0.25, -0.5, 0.75, -1)
		const unetConst = new Map(sd1.weights.unet)
		const unetConvOut = requireValue(unetConst.get('conv_out.weight'), 'conv_out.weight')
		unetConst.set('conv_out.weight', {
			shape: unetConvOut.shape,
			values: new Float64Array(unetConvOut.values.length),
		})
		unetConst.set('conv_out.bias', { shape: [4], values: unetBias })
		const unetOut = computeReferenceUNet(
			new Float64Array(4 * 4 * 4),
			4,
			4,
			500,
			clipId,
			sd1.architecture.clip.length,
			sd1.architecture.unet,
			unetConst,
		)
		expect(
			Array.from(unetOut).every((value, idx) => value === unetBias[Math.floor(idx / 16)]),
		).toBe(true)

		// AutoencoderKL: zero decoder.conv_out weight emits exact channel bias constants.
		const klBias = Float64Array.of(0.1, -0.2, 0.3)
		const klConst = new Map(sd1.weights.vae)
		const klConvOut = requireValue(
			klConst.get('decoder.conv_out.weight'),
			'decoder.conv_out.weight',
		)
		klConst.set('decoder.conv_out.weight', {
			shape: klConvOut.shape,
			values: new Float64Array(klConvOut.values.length),
		})
		klConst.set('decoder.conv_out.bias', { shape: [3], values: klBias })
		const klOut = computeReferenceVAE(
			new Float64Array(4 * 4 * 4),
			4,
			4,
			sd1.architecture.vae,
			klConst,
		)
		expect(Array.from(klOut).every((value, idx) => value === klBias[Math.floor(idx / 1024)])).toBe(
			true,
		)

		// TAESD: zero conv_out weight emits exact bias, and tanh(z / 3) * 3 saturates large latents identically.
		const sdxs = buildDiffuserFixture('sdxs', 'F32', 19)
		const taesdBias = Float64Array.of(0.2, 0.5, 0.8)
		const taesdConst = new Map(sdxs.weights.vae)
		const taesdConvOut = requireValue(
			taesdConst.get('decoder.conv_out.weight'),
			'decoder.conv_out.weight',
		)
		taesdConst.set('decoder.conv_out.weight', {
			shape: taesdConvOut.shape,
			values: new Float64Array(taesdConvOut.values.length),
		})
		taesdConst.set('decoder.conv_out.bias', {
			shape: [3],
			values: taesdBias,
		})
		const taesdBiasOut = computeReferenceVAE(
			new Float64Array(4 * 4 * 4),
			4,
			4,
			sdxs.architecture.vae,
			taesdConst,
		)
		expect(
			Array.from(taesdBiasOut).every((value, idx) => value === taesdBias[Math.floor(idx / 1024)]),
		).toBe(true)
		const sat100 = computeReferenceVAE(
			new Float64Array(4 * 4 * 4).fill(100),
			4,
			4,
			sdxs.architecture.vae,
			sdxs.weights.vae,
		)
		const sat1000 = computeReferenceVAE(
			new Float64Array(4 * 4 * 4).fill(1000),
			4,
			4,
			sdxs.architecture.vae,
			sdxs.weights.vae,
		)
		const zeroLatent = computeReferenceVAE(
			new Float64Array(4 * 4 * 4),
			4,
			4,
			sdxs.architecture.vae,
			sdxs.weights.vae,
		)
		expect(sat1000).toStrictEqual(sat100)
		expect(sat100).not.toStrictEqual(zeroLatent)
	})
})

describe('buildDiffuserFixture', () => {
	it('builds valid HF, sharded, and GGUF tiny checkpoints across all four variants and five formats', () => {
		const variants = ['sd1', 'sd2', 'lcm', 'sdxs'] as const
		for (const variant of variants) {
			const arch = buildDiffuserArchitecture(variant)
			const bundle = buildDiffuserFixture(variant, 'F16', 11)
			expect(bundle.architecture).toStrictEqual(arch)
			expect(isDiffuserSource(bundle.source)).toBe(true)
			expect(isDiffuserSource(bundle.sharded)).toBe(true)

			const header = readGGUFHeader(bundle.gguf)
			expect(header.tensors.length).toBeGreaterThan(20)
			expect(header.metadata.get('tokenizer.ggml.tokens')).toBeDefined()

			const [sfTensors] = readSafetensors(bundle.unetBytes)
			expect(sfTensors.length).toBe(bundle.weights.unet.size)

			const tokens = [
				arch.clip.begin,
				320,
				513,
				arch.clip.end,
				arch.clip.pad,
				arch.clip.pad,
				arch.clip.pad,
				arch.clip.pad,
			]
			const clipOut = computeReferenceCLIP(tokens, arch.clip, bundle.weights.clip)
			expect(clipOut).toHaveLength(arch.clip.length * arch.clip.dimension)

			const latent = new Float64Array(arch.unet.channels * 4 * 4)
			for (let i = 0; i < latent.length; i += 1) latent[i] = ((i % 7) - 3) * 0.1
			const unetOut = computeReferenceUNet(
				latent,
				4,
				4,
				500,
				clipOut,
				arch.clip.length,
				arch.unet,
				bundle.weights.unet,
				arch.schedule.guidance,
			)
			expect(unetOut).toHaveLength(latent.length)
			expect(unetOut.every((v) => Number.isFinite(v))).toBe(true)

			const vaeOut = computeReferenceVAE(unetOut, 4, 4, arch.vae, bundle.weights.vae)
			expect(vaeOut).toHaveLength(3 * 32 * 32)
			const rgb = convertNCHWToRGB(vaeOut, 32, 32, arch.vae.tiny === true)
			expect(rgb).toHaveLength(32 * 32 * 3)
		}

		// Verifies 64x64 (8x8 latent) oracle execution and 0-based HF vs 1-based GGUF TAESD indices.
		const sdxs = buildDiffuserFixture('sdxs', 'F16', 19)
		expect(sdxs.architecture.vae.scale).toBe(1)
		const [taesdHFTensors] = readSafetensors(sdxs.vaeBytes)
		const taesdHFNames = new Set(taesdHFTensors.map((tensor) => tensor.name))
		expect(taesdHFNames.has('decoder.layers.0.weight')).toBe(true)
		expect(taesdHFNames.has('decoder.layers.1.weight')).toBe(false)
		expect(taesdHFNames.has('decoder.layers.2.conv.0.weight')).toBe(true)
		expect(taesdHFNames.has('decoder.layers.12.weight')).toBe(true)
		const taesdGGUFNames = new Set(readGGUFHeader(sdxs.gguf).tensors.map((tensor) => tensor.name))
		expect(taesdGGUFNames.has('taesd_decoder.layers.0.weight')).toBe(false)
		expect(taesdGGUFNames.has('taesd_decoder.layers.1.weight')).toBe(true)
		expect(taesdGGUFNames.has('taesd_decoder.layers.3.conv.0.weight')).toBe(true)
		expect(taesdGGUFNames.has('taesd_decoder.layers.13.weight')).toBe(true)
		const sdxsTokens = [
			sdxs.architecture.clip.begin,
			320,
			sdxs.architecture.clip.end,
			sdxs.architecture.clip.end,
			sdxs.architecture.clip.end,
			sdxs.architecture.clip.end,
			sdxs.architecture.clip.end,
			sdxs.architecture.clip.end,
		]
		const sdxsCtx = computeReferenceCLIP(sdxsTokens, sdxs.architecture.clip, sdxs.weights.clip)
		const latent64 = Float64Array.from({ length: 4 * 8 * 8 }, (_, i) => ((i % 9) - 4) * 0.05)
		const unet64 = computeReferenceUNet(
			latent64,
			8,
			8,
			999,
			sdxsCtx,
			sdxs.architecture.clip.length,
			sdxs.architecture.unet,
			sdxs.weights.unet,
			1,
		)
		const vae64 = computeReferenceVAE(unet64, 8, 8, sdxs.architecture.vae, sdxs.weights.vae)
		expect(convertNCHWToRGB(vae64, 64, 64, true)).toHaveLength(64 * 64 * 3)

		// Verifies CLIP skip=2 differs from skip=1, LCM guidance changes UNet output, and F32/F16/BF16 match exactly.
		const sd1F32 = buildDiffuserFixture('sd1', 'F32', 23)
		const sd1F16 = buildDiffuserFixture('sd1', 'F16', 23)
		const sd1BF16 = buildDiffuserFixture('sd1', 'BF16', 23)
		const sd1Tokens = [
			sd1F32.architecture.clip.begin,
			320,
			sd1F32.architecture.clip.end,
			sd1F32.architecture.clip.end,
			sd1F32.architecture.clip.end,
			sd1F32.architecture.clip.end,
			sd1F32.architecture.clip.end,
			sd1F32.architecture.clip.end,
		]
		const cF32 = computeReferenceCLIP(sd1Tokens, sd1F32.architecture.clip, sd1F32.weights.clip)
		const cF16 = computeReferenceCLIP(sd1Tokens, sd1F16.architecture.clip, sd1F16.weights.clip)
		const cBF16 = computeReferenceCLIP(sd1Tokens, sd1BF16.architecture.clip, sd1BF16.weights.clip)
		expect(cF16).toStrictEqual(cF32)
		expect(cBF16).toStrictEqual(cF32)
		const cSkip2 = computeReferenceCLIP(
			sd1Tokens,
			{ ...sd1F32.architecture.clip, skip: 2 },
			sd1F32.weights.clip,
		)
		expect(cSkip2).not.toStrictEqual(cF32)

		const lcm = buildDiffuserFixture('lcm', 'F16', 29)
		const lcmLatent = Float64Array.from({ length: 4 * 4 * 4 }, (_, i) => (i % 5) * 0.05)
		const lcmCtx = computeReferenceCLIP(sd1Tokens, lcm.architecture.clip, lcm.weights.clip)
		const lcmG1 = computeReferenceUNet(
			lcmLatent,
			4,
			4,
			250,
			lcmCtx,
			lcm.architecture.clip.length,
			lcm.architecture.unet,
			lcm.weights.unet,
			1,
		)
		const lcmG8 = computeReferenceUNet(
			lcmLatent,
			4,
			4,
			250,
			lcmCtx,
			lcm.architecture.clip.length,
			lcm.architecture.unet,
			lcm.weights.unet,
			8,
		)
		expect(lcmG8).not.toStrictEqual(lcmG1)

		// Verifies quantized GGUF formats emit real Q8_0 and Q4_K blocks on aligned 2D linears.
		const q8 = buildDiffuserFixture('sd1', 'Q8_0', 31)
		const q8Header = readGGUFHeader(q8.gguf)
		expect(q8Header.tensors.some((tensor) => tensor.format === 'Q8_0')).toBe(true)

		const q4 = buildDiffuserFixture('sd1', 'Q4_K', 37)
		const q4Header = readGGUFHeader(q4.gguf)
		expect(q4Header.tensors.some((tensor) => tensor.format === 'Q4_K')).toBe(true)

		// Verifies OpenCLIP fused in_proj_weight on sd2 GGUF and direct helper coverage.
		const sd2 = buildDiffuserFixture('sd2', 'F16', 41)
		const sd2Header = readGGUFHeader(sd2.gguf)
		expect(sd2Header.tensors.some((tensor) => tensor.name.endsWith('.attn.in_proj_weight'))).toBe(
			true,
		)
		expect(buildDiffuserTensorData([2, 32], 'weight', 'Q8_0', 5).ggufFormat).toBe('Q8_0')
		expect(listUNetResNetSpecs('p', 'g', 8, 16, 32).length).toBe(12)
		expect(listUNetAttentionSpecs('p', 'g', 8, 16, false, 1, false).length).toBe(26)
		expect(listVAEResNetSpecs('p', 'g', 8, 8).length).toBe(8)
		const klMid = computeReferenceVAEMidAttention(
			new Float64Array(16 * 2 * 2),
			16,
			2,
			2,
			4,
			1e-6,
			sd1F32.weights.vae,
		)
		expect(klMid).toHaveLength(16 * 2 * 2)
		const resBlock = computeReferenceResNet(
			new Float64Array(16 * 2 * 2),
			16,
			16,
			2,
			2,
			4,
			1e-6,
			'decoder.mid_block.resnets.0',
			sd1F32.weights.vae,
		)
		expect(resBlock).toHaveLength(16 * 2 * 2)
		const stBlock = computeReferenceSpatialTransformer(
			new Float64Array(8 * 2 * 2),
			8,
			2,
			2,
			cF32,
			sd1F32.architecture.clip.length,
			sd1F32.architecture.unet.context,
			4,
			false,
			1,
			2,
			4,
			false,
			'down_blocks.0.attentions.0',
			sd1F32.weights.unet,
		)
		expect(stBlock).toHaveLength(8 * 2 * 2)
	})

	it('tracks allocations, queue writes, copies, binds, shader labels, and destroys with createMockGraphicsDevice', async () => {
		const mock = createMockGraphicsDevice({
			maxBufferSize: 4096,
			maxStorageBufferBindingSize: 1024,
		})
		expect(mock.limits.maxBufferSize).toBe(4096)
		expect(mock.limits.maxStorageBufferBindingSize).toBe(1024)

		const src = mock.device.createBuffer({ size: 512, usage: 0 })
		const dst = mock.device.createBuffer({ size: 512, usage: 0 })
		const payload = new Uint8Array([10, 20, 30, 40])
		mock.device.queue.writeBuffer(src, 256, payload)
		const encoder = mock.device.createCommandEncoder()
		encoder.copyBufferToBuffer(src, 256, dst, 0, 4)
		encoder.clearBuffer(src, 256, 4)
		encoder.finish()
		await src.mapAsync()
		expect(new Uint8Array(src.getMappedRange(256, 4))).toStrictEqual(new Uint8Array([0, 0, 0, 0]))
		src.unmap()
		await dst.mapAsync()
		expect(new Uint8Array(dst.getMappedRange(0, 4))).toStrictEqual(payload)
		dst.unmap()
		expect(mock.copies).toStrictEqual([{ srcId: 0, srcOff: 256, dstId: 1, dstOff: 0, size: 4 }])

		expect(mock.device.createBindGroupLayout()).toBeDefined()
		mock.device.createBindGroup({
			entries: [
				{ resource: { buffer: src, offset: 0, size: 256 } },
				{ resource: { buffer: dst, offset: 256, size: 256 } },
			],
		})
		expect(mock.boundIds).toStrictEqual(new Set([0, 1]))
		expect(mock.bindEntries).toHaveLength(2)

		await mock.device.createShaderModule({ label: 'ropeCache.slot' }).getCompilationInfo()
		expect(mock.compiled).toStrictEqual(['ropeCache.slot'])

		src.destroy()
		expect(mock.buffers[0]?.destroyed).toBe(true)
		expect(mock.buffers[1]?.destroyed).toBe(false)
	})

	it('groups queue writes by wait and counts one queued during a wait with recordUploads', async () => {
		const mock = createMockGraphicsDevice({
			maxBufferSize: 4096,
			maxStorageBufferBindingSize: 1024,
		})
		const uploads = recordUploads(mock)
		const buffer = uploads.device.createBuffer({ size: 16, usage: 0 })
		uploads.device.queue.writeBuffer(buffer, 0, Uint8Array.of(1, 2, 3, 4))
		uploads.device.queue.writeBuffer(buffer, 4, Uint8Array.of(5, 6, 7, 8), 0, 4)
		await uploads.device.queue.onSubmittedWorkDone()
		expect(uploads.state.overlaps).toBe(0)
		const wait = uploads.device.queue.onSubmittedWorkDone()
		uploads.device.queue.writeBuffer(buffer, 8, new Uint8Array(8))
		await wait
		expect(uploads.state).toStrictEqual({ waits: 0, overlaps: 1 })
		expect(uploads.segments).toStrictEqual([
			[
				[0, 4],
				[0, 4],
			],
			[],
			[[0, 8]],
		])
		expect(mock.buffers[0]?.bytes.subarray(0, 8)).toStrictEqual(
			Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8),
		)
	})
})

describe('createValidatedMockDevice', () => {
	it('records size, binding, alignment, usage, and read-write aliasing violations in createValidatedMockDevice', () => {
		const mock = createValidatedMockDevice({
			maxBufferSize: 1024,
			maxStorageBufferBindingSize: 512,
			minStorageBufferOffsetAlignment: 256,
		})
		const storageBuf = mock.device.createBuffer({
			size: 2048,
			usage: 0x0080,
		})
		const copyOnlyBuf = mock.device.createBuffer({
			size: 256,
			usage: 0x0008,
		})
		const layout = mock.device.createBindGroupLayout({
			entries: [
				{ binding: 0, buffer: { type: 'storage' } },
				{ binding: 1, buffer: { type: 'read-only-storage' } },
				{ binding: 2, buffer: { type: 'storage' } },
			],
		})
		mock.device.createBindGroup({
			layout,
			entries: [
				{
					binding: 0,
					resource: { buffer: storageBuf, offset: 0, size: 1024 },
				},
				{
					binding: 1,
					resource: { buffer: storageBuf, offset: 128, size: 256 },
				},
				{
					binding: 2,
					resource: { buffer: copyOnlyBuf, offset: 0, size: 512 },
				},
			],
		})
		expect(mock.report.bindingViolations.some((msg) => msg.includes('maxBufferSize'))).toBe(true)
		expect(
			mock.report.bindingViolations.some((msg) => msg.includes('maxStorageBufferBindingSize')),
		).toBe(true)
		expect(mock.report.bindingViolations.some((msg) => msg.includes('unaligned'))).toBe(true)
		expect(mock.report.bindingViolations.some((msg) => msg.includes('lacks STORAGE usage'))).toBe(
			true,
		)
		expect(mock.report.bindingViolations.some((msg) => msg.includes('> buffer.size'))).toBe(true)
		expect(mock.report.aliasViolations).toHaveLength(1)
		storageBuf.destroy()
		expect(mock.report.destroyed.has(storageBuf)).toBe(true)
	})

	it('records adapt inputs and buffered batch page counts while forwarding in createRecordingPort', async () => {
		const { port1, port2 } = new MessageChannel()
		onTestFinished(() => port1.close())
		onTestFinished(() => port2.close())
		const received: unknown[] = []
		port2.addEventListener('message', (event) => received.push(event.data))
		port2.start()
		const spy = createRecordingPort(port1)
		const transferred = new ArrayBuffer(16)
		spy.port.postMessage({ id: 1, command: 'adapt', input: { digest: 'a'.repeat(64), scale: 0.5 } })
		spy.port.postMessage(
			{
				id: 2,
				command: 'batch',
				input: {
					spans: [{ pages: [{ id: 1, buffer: transferred }, { id: 2 }] }, { pages: [{ id: 3 }] }],
				},
			},
			[transferred],
		)
		spy.port.postMessage({ id: 3, command: 'save', input: { rows: 1 } })
		await waitForDelay(20)
		expect(spy.adapt.calls).toStrictEqual([[{ digest: 'a'.repeat(64), scale: 0.5 }]])
		expect(spy.batchWithBuffer.calls).toStrictEqual([[1]])
		expect(received).toHaveLength(3)
	})
})
