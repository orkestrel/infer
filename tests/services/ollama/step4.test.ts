import { requireValue } from '@orkestrel/test'
import { createTokenizer, readGGUF } from '@src/core'
import { createFileSource } from '@src/server'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { computeMedian, cutState, SPEED_RUNS, SPEED_TOKENS } from '../../setup.js'
import {
	callHarnessPage,
	HARNESS_DECODE,
	HARNESS_PROMPTS,
	HARNESS_ROUNDS,
	openHarnessPage,
	parseStep4BackwardReply,
	parseStep4GraphicsReply,
	parseStep4WebGpuBatchReply,
	readStep4BatchThroughput,
	readStep4CpuBackward,
	readStep4PrefixesSpeed,
	readStep4QwenCpuSpeed,
	readStep4SchemaProof,
	readStep4SmolCpuSpeed,
	renderHarnessLabel,
	renderQwenPrompt,
	serveModelFile,
	summarizeRatio,
} from '../../setupOllama.js'
import {
	FIRST_BAND,
	OLLAMA_MODELS,
	QWEN35_DIGEST,
	QWEN35_ROOT,
	readModelFiles,
} from '../../setupServer.js'

const TWO_GIB = 2 * 1024 * 1024 * 1024
const ONE_POINT_SIX_GIB = Math.round(1.6 * 1024 * 1024 * 1024)

describe('Step 4 performance proofs', () => {
	it(
		'measures SmolLM2-135M q8_0 CPU decode rate and 1024-token prefill latency against Step 2 baselines',
		{ timeout: 300_000 },
		async () => {
			const model = requireValue(
				OLLAMA_MODELS.find((entry) => entry.key === 'q8'),
				'the SmolLM2-135M q8_0 model',
			)
			const result = await readStep4SmolCpuSpeed(SPEED_RUNS)
			const rates = result.reading.runs.map((run) => run.rate)
			console.info(
				`step4 SmolLM2-135M q8_0 CPU (${result.workers} workers): decode median ${result.reading.rate.toFixed(2)} tok/s (min ${Math.min(...rates).toFixed(2)}, max ${Math.max(...rates).toFixed(2)}, cal ${result.decodeCalibration.median.toFixed(3)}), 1024-tok prefill ${result.reading.prefill.toFixed(1)} ms (${((1024 * 1000) / result.reading.prefill).toFixed(1)} tok/s), first ${result.reading.first.toFixed(1)} ms; host busy ${result.busy.toFixed(3)}, ${(result.free / 2 ** 30).toFixed(1)} GiB free`,
			)
			expect(result.digest).toBe(model.digest)
			expect(result.decodeCalibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
			expect(result.decodeCalibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
			expect(result.reading.runs.map((run) => [run.tokens.length, run.reason])).toStrictEqual(
				result.reading.runs.map(() => [SPEED_TOKENS, 'limit']),
			)
			expect(result.reading.rate).toBeGreaterThanOrEqual(50.57 * 0.85)
			expect(result.reading.prefill).toBeLessThan(3459.6)
		},
	)

	it(
		'measures Qwen3.5-0.8B q8_0 CPU decode rate and depth-12 128-token judge p50 latency',
		{ timeout: 480_000 },
		async () => {
			const result = await readStep4QwenCpuSpeed(HARNESS_ROUNDS, 41)
			console.info(
				`step4 Qwen3.5-0.8B q8_0 CPU (${result.workers} workers): decode median ${result.decodeMedian.toFixed(2)} tok/s (prompts ${result.decodeRates.map((rate) => rate.toFixed(2)).join(', ')}), calibration ${result.decodeCalibration.median.toFixed(3)} (${result.decodeCalibration.low.toFixed(3)} to ${result.decodeCalibration.high.toFixed(3)}); depth-12 128-tok judge p50 ${result.judgeP50.toFixed(1)} ms, p90 ${result.judgeP90.toFixed(1)} ms, fastest ${result.judgeFastest.toFixed(1)} ms, slowest ${result.judgeSlowest.toFixed(1)} ms; host busy ${result.busy.toFixed(3)}, ${(result.free / 2 ** 30).toFixed(1)} GiB free`,
			)
			expect(result.digest).toBe(QWEN35_DIGEST)
			expect(result.decodeCalibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
			expect(result.decodeCalibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
			expect(result.decodeMedian).toBeGreaterThanOrEqual(20.11 * 0.85)
			expect(result.judgeFastest).toBeLessThanOrEqual(548.5)
			expect(result.judgeP50).toBeLessThanOrEqual(Math.round(548.5 / 0.85))
		},
	)

	it(
		'measures Qwen3.5-0.8B q8_0 Chromium WebGPU decode rate and 512-token prefill latency with zero steady-state buffer allocations',
		{ timeout: 480_000 },
		async () => {
			const card = await readModelFiles()
			const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const prefillText = requireValue(cutState(tokenizer, card.readme, 512), '512-token prefill')
			const prefill = [...tokenizer.encode(prefillText)]
			const prompts = HARNESS_PROMPTS.map((entry) => [
				...tokenizer.encode(renderQwenPrompt(entry.question)),
			])
			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const reading = requireValue(
					parseStep4GraphicsReply(
						await callHarnessPage(
							host,
							'readPageStep4Graphics',
							{
								url: served.url,
								limit: 512,
								rounds: HARNESS_ROUNDS,
								prefill,
								prompts,
								decode: HARNESS_DECODE,
							},
							420_000,
						),
					),
					'the Step 4 WebGPU reading',
				)
				const prefillMedianMs = computeMedian(reading.prefillMs)
				const prefillRate = (512 * 1000) / prefillMedianMs
				const prefillCalibration = summarizeRatio(reading.prefillAgainMs, reading.prefillMs)
				const decodeMedians = reading.decodeRates.map((values) => computeMedian(values))
				const decodeMedian = computeMedian(decodeMedians)
				const decodeCalibration = summarizeRatio(
					reading.decodeAgainRates,
					reading.decodeRates[0] ?? [],
				)
				console.info(
					`step4 Qwen3.5-0.8B q8_0 Chromium WebGPU (${JSON.stringify(reading.adapter)}, features ${JSON.stringify(reading.features)}): 512-tok prefill median ${prefillMedianMs.toFixed(1)} ms (${prefillRate.toFixed(1)} tok/s, cal ${prefillCalibration.median.toFixed(3)}), M=1 decode median ${decodeMedian.toFixed(2)} tok/s (prompts ${decodeMedians.map((rate) => rate.toFixed(2)).join(', ')}, cal ${decodeCalibration.median.toFixed(3)}), steady createBuffer ${reading.decodeCreateBufferCalls}, maxBuffer ${(reading.maxBufferBytes / 2 ** 20).toFixed(1)} MiB`,
				)
				expect(reading.adapter?.fallback).toBe(false)
				expect(reading.decodeCreateBufferCalls).toBe(0)
				expect(reading.maxBufferBytes).toBeLessThanOrEqual(TWO_GIB)
				expect(prefillCalibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
				expect(prefillCalibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
				expect(decodeCalibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
				expect(decodeCalibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
				expect(decodeMedian).toBeGreaterThan(25.2)
				expect(prefillMedianMs).toBeLessThan(750)
			} finally {
				await host.destroy()
				await served.destroy()
			}
		},
	)

	it(
		'measures BatchScheduler B=8 concurrent decode throughput against isolated Backbone on shared 1x weight memory',
		{ timeout: 300_000 },
		async () => {
			const result = await readStep4BatchThroughput(3)
			console.info(
				`step4 BatchScheduler B=${result.slots} CPU (${result.workers} workers, weightMem ${(result.weightMemoryBytes / 2 ** 20).toFixed(1)} MiB): batch ${result.batchMedian.toFixed(2)} tok/s vs isolated ${result.isolatedMedian.toFixed(2)} tok/s, speedup ${result.speedup.median.toFixed(2)}x (${result.speedup.low.toFixed(2)}x to ${result.speedup.high.toFixed(2)}x), prefixHits ${result.prefixHits}, tokensMatch ${String(result.tokensMatch)}, host busy ${result.busy.toFixed(3)}`,
			)
			expect(result.prefixHits).toBeGreaterThan(0)
			expect(result.tokensMatch).toBe(true)
			expect(result.speedup.median).toBeGreaterThanOrEqual(2.5)
		},
	)

	it(
		'measures single-pass Backbone prefixes latency against separate embed calls at 128 tokens',
		{ timeout: 300_000 },
		async () => {
			const result = await readStep4PrefixesSpeed(3)
			console.info(
				`step4 Backbone.prefixes (${result.model}, L=${result.length}, depth=${result.depth}): prefixes ${result.prefixesMs.toFixed(1)} ms vs ${result.length} separate embeds ${result.separateMs.toFixed(1)} ms, speedup ${result.speedup.toFixed(1)}x, maxDiff ${result.maxDiff.toExponential(2)}, host busy ${result.busy.toFixed(3)}`,
			)
			expect(result.maxDiff).toBeLessThanOrEqual(1e-4)
			expect(result.speedup).toBeGreaterThanOrEqual(30)
		},
	)

	it(
		'measures KernelBackward rank-8 LoRA step latency and WASM memory ceiling on Qwen3.5-0.8B',
		{ timeout: 300_000 },
		async () => {
			const cpu = await readStep4CpuBackward(3)
			console.info(
				`step4 KernelBackward Qwen3.5-0.8B q8_0 CPU (${cpu.workers} workers, L=256, K=64, r=8): step median ${cpu.medianMs.toFixed(1)} ms (runs ${cpu.stepMs.map((ms) => ms.toFixed(1)).join(', ')}), losses ${cpu.losses.map((loss) => loss.toFixed(4)).join(', ')}, wasm ${(cpu.wasmMemoryBytes / 2 ** 20).toFixed(1)} MiB, rss delta ${((cpu.peakRssBytes - cpu.rssBeforeBytes) / 2 ** 20).toFixed(1)} MiB, peak rss ${(cpu.peakRssBytes / 2 ** 20).toFixed(1)} MiB`,
			)
			expect(cpu.digest).toBe(QWEN35_DIGEST)
			expect(cpu.losses.every((loss) => Number.isFinite(loss) && loss > 0)).toBe(true)
			expect(cpu.wasmMemoryBytes).toBeLessThan(ONE_POINT_SIX_GIB)
		},
	)

	it(
		'measures GraphicsBackward rank-8 LoRA step latency and GPU buffer ceilings on Qwen3.5-0.8B',
		{ timeout: 300_000 },
		async () => {
			const card = await readModelFiles()
			const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const text = requireValue(cutState(tokenizer, card.readme, 256), '256-token backward span')
			const tokens = [...tokenizer.encode(text)]
			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const gpu = requireValue(
					parseStep4BackwardReply(
						await callHarnessPage(
							host,
							'readPageStep4Backward',
							{
								url: served.url,
								limit: 256,
								tokens,
								prompt: 64,
								segment: 64,
								rank: 8,
								alpha: 16,
								steps: 3,
							},
							240_000,
						),
					),
					'the Step 4 WebGPU backward reading',
				)
				const gpuMedianMs = computeMedian(gpu.stepMs)
				console.info(
					`step4 GraphicsBackward Qwen3.5-0.8B q8_0 Chromium WebGPU (${JSON.stringify(gpu.adapter)}, features ${JSON.stringify(gpu.features)}, L=256, K=64, r=8): step median ${gpuMedianMs.toFixed(1)} ms (runs ${gpu.stepMs.map((ms) => ms.toFixed(1)).join(', ')}), losses ${gpu.losses.map((loss) => loss.toFixed(4)).join(', ')}, maxBuffer ${(gpu.maxBufferBytes / 2 ** 20).toFixed(1)} MiB, peakLiveGPU ${(gpu.peakLiveBufferBytes / 2 ** 20).toFixed(1)} MiB`,
				)
				expect(gpu.adapter?.fallback).toBe(false)
				expect(gpu.losses.every((loss) => Number.isFinite(loss) && loss > 0)).toBe(true)
				expect(gpu.maxBufferBytes).toBeLessThanOrEqual(TWO_GIB)
				expect(gpu.peakLiveBufferBytes).toBeLessThan(ONE_POINT_SIX_GIB)
			} finally {
				await host.destroy()
				await served.destroy()
			}
		},
	)

	it(
		'measures BatchScheduler B=8 concurrent decode throughput on Qwen3.5-0.8B Chromium WebGPU against isolated Backbone',
		{ timeout: 480_000 },
		async () => {
			const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const baseQuestions = [
				'Write a detailed explanation of how ocean currents shape coastal climates around the world.',
				'Describe in detail how the four seasons change plant growth and animal behavior through the year.',
				'Explain step by step why liquid water expands when it freezes and why ice floats on lakes.',
				'Describe the history, landmarks, and river geography of Paris in a full detailed paragraph.',
				'Compare the rocky inner planets and gas giant outer planets of the solar system in detail.',
				'Explain how weather patterns, daylight length, and temperatures shift across the months of spring.',
				'Explain step by step how place value and multiplication tables help people multiply two-digit numbers.',
				'Describe the phases of the moon, ocean tides, and lunar eclipses in a clear detailed explanation.',
			]
			const systemPrefix =
				'<|im_start|>system\nYou are a clear, accurate scientific assistant. Answer every question in complete, well-structured sentences.<|im_end|>\n<|im_start|>user\n'
			const rounds = 2
			const promptsByRound = Array.from({ length: rounds + 1 }, (_, round) =>
				baseQuestions.map((question, slot) => [
					...tokenizer.encode(
						`${systemPrefix}${question} (${renderHarnessLabel(round, slot)})<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
					),
				]),
			)
			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const reading = requireValue(
					parseStep4WebGpuBatchReply(
						await callHarnessPage(
							host,
							'readPageStep4WebGpuBatch',
							{
								url: served.url,
								limit: 160,
								slots: 8,
								tokensPerSlot: 32,
								rounds,
								prompts: promptsByRound,
							},
							360_000,
						),
					),
					'the Step 4 WebGPU BatchScheduler reading',
				)
				const isolatedMedian = computeMedian(reading.isolatedRates)
				const batchMedian = computeMedian(reading.batchRates)
				const speedup = summarizeRatio(reading.batchRates, reading.isolatedRates)
				console.info(
					`step4 BatchScheduler B=${reading.slots} Qwen3.5-0.8B Chromium WebGPU (${JSON.stringify(reading.adapter)}, features ${JSON.stringify(reading.features)}): batch ${batchMedian.toFixed(2)} tok/s vs isolated ${isolatedMedian.toFixed(2)} tok/s, speedup ${speedup.median.toFixed(2)}x (${speedup.low.toFixed(2)}x to ${speedup.high.toFixed(2)}x), prefixHits ${reading.prefixHits}, tokensMatch ${String(reading.tokensMatch)}, maxBuffer ${(reading.maxBufferBytes / 2 ** 20).toFixed(1)} MiB`,
				)
				expect(reading.adapter?.fallback).toBe(false)
				expect(reading.maxBufferBytes).toBeLessThanOrEqual(TWO_GIB)
				expect(reading.prefixHits).toBeGreaterThan(0)
				expect(reading.tokensMatch).toBe(true)
				expect(batchMedian).toBeGreaterThan(isolatedMedian)
			} finally {
				await host.destroy()
				await served.destroy()
			}
		},
	)

	it.for<readonly [name: string, target: 'smollm2' | 'qwen35']>([
		['SmolLM2-135M', 'smollm2'],
		['Qwen3.5-0.8B (248K vocab)', 'qwen35'],
	])(
		'enforces InferProvider options.schema on live %s across nested objects, enums, numbers, escapes, UTF-8, and unmasked invalid-JSON control',
		{ timeout: 300_000 },
		async ([, target]) => {
			const proof = await readStep4SchemaProof(target)
			console.info(
				`step4 InferProvider schema (${proof.model}, vocab ${proof.vocabulary}, utf8Tokens ${proof.utf8TokenCount}): compile ${proof.compileMs.toFixed(1)} ms, structuredValid ${String(proof.maskedStructuredValid)}, escapeUtf8Valid ${String(proof.maskedEscapeUtf8Valid)}, controlMaskedValid ${String(proof.maskedControlValid)}, unmaskedJson ${String(proof.unmaskedControlParsesAsJson)}`,
			)
			expect(proof.utf8TokenCount).toBeGreaterThan(0)
			expect(proof.compileMs).toBeLessThan(15_000)
			expect(proof.maskedStructuredValid).toBe(true)
			expect(proof.maskedEscapeUtf8Valid).toBe(true)
			expect(proof.maskedControlValid).toBe(true)
			expect(proof.unmaskedControlParsesAsJson).toBe(false)
		},
	)
})
