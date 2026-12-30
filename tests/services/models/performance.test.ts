import { requireValue } from '@orkestrel/test'
import {
	createEncoder,
	createThreadExecutor,
	createTokenizer,
	readGGUF,
	readGGUFHeader,
	readProjector,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { join } from 'node:path'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyImage, computeMedian, cutState, SPEED_RUNS, SPEED_TOKENS } from '../../setup.js'
import {
	callHarnessPage,
	HARNESS_DECODE,
	HARNESS_PROMPTS,
	HARNESS_ROUNDS,
	HARNESS_WORKERS,
	openHarnessPage,
	parseBackwardPerformanceReply,
	parseGraphicsPerformanceReply,
	parseVisionPerformanceReply,
	parseWebGpuBatchReply,
	PERFORMANCE_CORPUS,
	readBatchThroughput,
	readCpuBackward,
	readPrefixesSpeed,
	readQwenCpuSpeed,
	readSmolCpuSpeed,
	renderHarnessLabel,
	renderQwenPrompt,
	serveModelFile,
	summarizeRatio,
} from '../../setupModels.js'
import { FIRST_BAND, QWEN35_DIGEST, QWEN35_ROOT, SMOLLM2_Q8_PIN } from '../../setupServer.js'

const TWO_GIB = 2 * 1024 * 1024 * 1024
const ONE_POINT_SIX_GIB = Math.round(1.6 * 1024 * 1024 * 1024)

describe('live runtime performance proofs', () => {
	it(
		'measures SmolLM2-135M q8_0 CPU decode rate and 1024-token prefill latency against solo baselines',
		{ timeout: 300_000 },
		async () => {
			const expectedDigest = requireValue(
				SMOLLM2_Q8_PIN.digests.get('model.gguf'),
				'the SmolLM2-135M q8_0 digest',
			)
			const result = await readSmolCpuSpeed(SPEED_RUNS)
			const rates = result.reading.runs.map((entry) => entry.rate)
			console.info(
				`performance SmolLM2-135M q8_0 CPU (${result.workers} workers): decode median ${result.reading.rate.toFixed(2)} tok/s (min ${Math.min(...rates).toFixed(2)}, max ${Math.max(...rates).toFixed(2)}, cal ${result.decodeCalibration.median.toFixed(3)}), 1024-tok prefill ${result.reading.prefill.toFixed(1)} ms (${((1024 * 1000) / result.reading.prefill).toFixed(1)} tok/s), first ${result.reading.first.toFixed(1)} ms; host busy ${result.busy.toFixed(3)}, ${(result.free / 2 ** 30).toFixed(1)} GiB free`,
			)
			expect(result.digest).toBe(expectedDigest)
			expect(result.decodeCalibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
			expect(result.decodeCalibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
			expect(result.reading.runs.map((entry) => [entry.tokens.length, entry.reason])).toStrictEqual(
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
			const result = await readQwenCpuSpeed(HARNESS_ROUNDS, 41)
			console.info(
				`performance Qwen3.5-0.8B q8_0 CPU (${result.workers} workers): decode median ${result.decodeMedian.toFixed(2)} tok/s (prompts ${result.decodeRates.map((rate) => rate.toFixed(2)).join(', ')}), calibration ${result.decodeCalibration.median.toFixed(3)} (${result.decodeCalibration.low.toFixed(3)} to ${result.decodeCalibration.high.toFixed(3)}); depth-12 128-tok judge p50 ${result.judgeP50.toFixed(1)} ms, p90 ${result.judgeP90.toFixed(1)} ms, fastest ${result.judgeFastest.toFixed(1)} ms, slowest ${result.judgeSlowest.toFixed(1)} ms; host busy ${result.busy.toFixed(3)}, ${(result.free / 2 ** 30).toFixed(1)} GiB free`,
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
			const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const prefillText = requireValue(
				cutState(tokenizer, PERFORMANCE_CORPUS, 512),
				'512-token prefill',
			)
			const prefill = [...tokenizer.encode(prefillText)]
			const prompts = HARNESS_PROMPTS.map((entry) => [
				...tokenizer.encode(renderQwenPrompt(entry.question)),
			])
			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const reading = requireValue(
					parseGraphicsPerformanceReply(
						await callHarnessPage(
							host,
							'readPageGraphicsPerformance',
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
					'the WebGPU performance reading',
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
					`performance Qwen3.5-0.8B q8_0 Chromium WebGPU (${JSON.stringify(reading.adapter)}, features ${JSON.stringify(reading.features)}): 512-tok prefill median ${prefillMedianMs.toFixed(1)} ms (${prefillRate.toFixed(1)} tok/s, cal ${prefillCalibration.median.toFixed(3)}), M=1 decode median ${decodeMedian.toFixed(2)} tok/s (prompts ${decodeMedians.map((rate) => rate.toFixed(2)).join(', ')}, cal ${decodeCalibration.median.toFixed(3)}), steady createBuffer ${reading.decodeCreateBufferCalls}, maxBuffer ${(reading.maxBufferBytes / 2 ** 20).toFixed(1)} MiB`,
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
			const result = await readBatchThroughput(3)
			console.info(
				`performance BatchScheduler B=${result.slots} CPU (${result.workers} workers, weightMem ${(result.weightMemoryBytes / 2 ** 20).toFixed(1)} MiB): batch ${result.batchMedian.toFixed(2)} tok/s vs isolated ${result.isolatedMedian.toFixed(2)} tok/s, speedup ${result.speedup.median.toFixed(2)}x (${result.speedup.low.toFixed(2)}x to ${result.speedup.high.toFixed(2)}x), prefixHits ${result.prefixHits}, tokensMatch ${String(result.tokensMatch)}, host busy ${result.busy.toFixed(3)}`,
			)
			expect(result.prefixHits).toBeGreaterThan(0)
			expect(result.tokensMatch).toBe(true)
			// Q8_0 SIMD decode vectorization (cccdc52, 77e66aa) raised isolated M=1 to ~93 tok/s while batch rose to ~166 tok/s.
			expect(result.batchMedian).toBeGreaterThanOrEqual(150)
			expect(result.speedup.median).toBeGreaterThanOrEqual(1.65)
		},
	)

	it(
		'measures single-pass Backbone prefixes latency against separate embed calls at 128 tokens',
		{ timeout: 300_000 },
		async () => {
			const result = await readPrefixesSpeed(3)
			console.info(
				`performance Backbone.prefixes (${result.model}, L=${result.length}, depth=${result.depth}): prefixes ${result.prefixesMs.toFixed(1)} ms vs ${result.length} separate embeds ${result.separateMs.toFixed(1)} ms, speedup ${result.speedup.toFixed(1)}x, maxDiff ${result.maxDiff.toExponential(2)}, host busy ${result.busy.toFixed(3)}`,
			)
			expect(result.maxDiff).toBeLessThanOrEqual(1e-4)
			expect(result.speedup).toBeGreaterThanOrEqual(30)
		},
	)

	it(
		'measures KernelBackward rank-8 LoRA step latency and WASM memory ceiling on Qwen3.5-0.8B',
		{ timeout: 300_000 },
		async () => {
			const cpu = await readCpuBackward(3)
			console.info(
				`performance KernelBackward Qwen3.5-0.8B q8_0 CPU (${cpu.workers} workers, L=256, K=64, r=8): step median ${cpu.medianMs.toFixed(1)} ms (runs ${cpu.stepMs.map((ms) => ms.toFixed(1)).join(', ')}), losses ${cpu.losses.map((loss) => loss.toFixed(4)).join(', ')}, wasm ${(cpu.wasmMemoryBytes / 2 ** 20).toFixed(1)} MiB, rss delta ${((cpu.peakRssBytes - cpu.rssBeforeBytes) / 2 ** 20).toFixed(1)} MiB, peak rss ${(cpu.peakRssBytes / 2 ** 20).toFixed(1)} MiB`,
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
			const source = await createFileSource(join(QWEN35_ROOT, 'model.gguf'))
			const tokenizer = createTokenizer((await readGGUF(source)).metadata)
			const text = requireValue(
				cutState(tokenizer, PERFORMANCE_CORPUS, 256),
				'256-token backward span',
			)
			const tokens = [...tokenizer.encode(text)]
			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const gpu = requireValue(
					parseBackwardPerformanceReply(
						await callHarnessPage(
							host,
							'readPageBackwardPerformance',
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
					'the WebGPU backward reading',
				)
				const gpuMedianMs = computeMedian(gpu.stepMs)
				console.info(
					`performance GraphicsBackward Qwen3.5-0.8B q8_0 Chromium WebGPU (${JSON.stringify(gpu.adapter)}, features ${JSON.stringify(gpu.features)}, L=256, K=64, r=8): step median ${gpuMedianMs.toFixed(1)} ms (runs ${gpu.stepMs.map((ms) => ms.toFixed(1)).join(', ')}), losses ${gpu.losses.map((loss) => loss.toFixed(4)).join(', ')}, maxBuffer ${(gpu.maxBufferBytes / 2 ** 20).toFixed(1)} MiB, peakLiveGPU ${(gpu.peakLiveBufferBytes / 2 ** 20).toFixed(1)} MiB`,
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
					parseWebGpuBatchReply(
						await callHarnessPage(
							host,
							'readPageWebGpuBatch',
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
					'the WebGPU BatchScheduler reading',
				)
				const isolatedMedian = computeMedian(reading.isolatedRates)
				const batchMedian = computeMedian(reading.batchRates)
				const speedup = summarizeRatio(reading.batchRates, reading.isolatedRates)
				console.info(
					`performance BatchScheduler B=${reading.slots} Qwen3.5-0.8B Chromium WebGPU (${JSON.stringify(reading.adapter)}, features ${JSON.stringify(reading.features)}): batch ${batchMedian.toFixed(2)} tok/s vs isolated ${isolatedMedian.toFixed(2)} tok/s, speedup ${speedup.median.toFixed(2)}x (${speedup.low.toFixed(2)}x to ${speedup.high.toFixed(2)}x), prefixHits ${reading.prefixHits}, tokensMatch ${String(reading.tokensMatch)}, maxBuffer ${(reading.maxBufferBytes / 2 ** 20).toFixed(1)} MiB`,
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

	it(
		'measures GraphicsEncoder 640x480 WebGPU encode latency and parity against CPU Encoder on Qwen3.5-0.8B',
		{ timeout: 300_000 },
		async () => {
			const source = await createFileSource(join(QWEN35_ROOT, 'projector.gguf'))
			const header = readGGUFHeader(
				await source.read(0, Math.min(source.size, 8 * 1024 * 1024)),
				source.size,
			)
			const projector = readProjector(header.metadata)
			const image = buildTinyImage(projector, 20, 15, 7)

			const cpuEncoder = await createEncoder(source, {
				executor: createThreadExecutor(createNodeThreadHost({ size: HARNESS_WORKERS })),
				strict: false,
				limit: 512,
			})
			onTestFinished(() => cpuEncoder.destroy())
			await cpuEncoder.encode(image)
			const cpuStarted = performance.now()
			const cpuEmbedding = await cpuEncoder.encode(image)
			const cpuMs = performance.now() - cpuStarted
			await cpuEncoder.destroy()

			const served = await serveModelFile(source)
			const host = await openHarnessPage({ switched: true, timeout: 120_000 })
			try {
				const gpu = requireValue(
					parseVisionPerformanceReply(
						await callHarnessPage(
							host,
							'readPageVisionPerformance',
							{
								url: served.url,
								limit: 512,
								columns: 20,
								rows: 15,
								seed: 7,
								rounds: 3,
							},
							240_000,
						),
					),
					'the WebGPU vision encoder reading',
				)
				const gpuMedianMs = computeMedian(gpu.encodeMs)
				const calibration = summarizeRatio(gpu.encodeAgainMs, gpu.encodeMs)
				const sampleExpected = gpu.sampleValues.map(
					(_, idx) => cpuEmbedding.values[idx * gpu.sampleStride] ?? 0,
				)
				const maxAbsDiff = gpu.sampleValues.reduce(
					(best, val, idx) => Math.max(best, Math.abs(val - (sampleExpected[idx] ?? 0))),
					0,
				)
				const dot = gpu.sampleValues.reduce(
					(sum, val, idx) => sum + val * (sampleExpected[idx] ?? 0),
					0,
				)
				const gpuSq = gpu.sampleValues.reduce((sum, val) => sum + val * val, 0)
				const cpuSq = sampleExpected.reduce((sum, val) => sum + val * val, 0)
				const cosine = dot / Math.max(1e-12, Math.sqrt(gpuSq * cpuSq))
				const speedup = cpuMs / gpuMedianMs
				console.info(
					`performance GraphicsEncoder Qwen3.5-0.8B 640x480 (1200 patches, 300 tokens, Chromium WebGPU ${JSON.stringify(gpu.adapter)}, features ${JSON.stringify(gpu.features)}): gpu median ${gpuMedianMs.toFixed(1)} ms (runs ${gpu.encodeMs.map((m) => m.toFixed(1)).join(', ')}, cal ${calibration.median.toFixed(3)}) vs CPU (${HARNESS_WORKERS} workers) ${cpuMs.toFixed(1)} ms, speedup ${speedup.toFixed(2)}x, maxAbsDiff ${maxAbsDiff.toExponential(2)}, cos ${cosine.toFixed(6)}, steady createBuffer ${gpu.steadyCreateBufferCalls}, maxBuffer ${(gpu.maxBufferBytes / 2 ** 20).toFixed(1)} MiB`,
				)
				expect(gpu.adapter?.fallback).toBe(false)
				expect(gpu.totalValues).toBe(cpuEmbedding.values.length)
				expect(gpu.steadyCreateBufferCalls).toBe(0)
				expect(gpu.maxBufferBytes).toBeLessThanOrEqual(TWO_GIB)
				expect(calibration.median).toBeGreaterThanOrEqual(FIRST_BAND.low)
				expect(calibration.median).toBeLessThanOrEqual(FIRST_BAND.high)
				// fp32/WebGPU reduction-order drift after 8a892c4/31bae76 (cos = 0.999995).
				expect(maxAbsDiff).toBeLessThanOrEqual(1.5e-2)
				expect(cosine).toBeGreaterThanOrEqual(0.999_99)
				expect(gpuMedianMs).toBeLessThan(cpuMs)
			} finally {
				await host.destroy()
				await served.destroy()
			}
		},
	)
})
