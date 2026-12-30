import { MemorySource } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildHarnessLaunch,
	buildPageCall,
	computeTokenRate,
	HARNESS_DOCUMENT,
	HARNESS_MODULE,
	HARNESS_PAGE_ARMS,
	HARNESS_SANDBOX,
	HARNESS_SWITCH,
	parseBackwardPerformanceReply,
	parseGraphicsPerformanceReply,
	parsePageAdapter,
	parsePageGeneration,
	parseShaderFeatures,
	parseVisionPerformanceReply,
	parseWebGpuBatchReply,
	PERFORMANCE_CORPUS,
	readPageReply,
	renderHarnessLabel,
	renderQwenPrompt,
	serveModelFile,
	summarizeRatio,
	summarizeSpread,
} from './setupModels.js'

describe('setupModels helpers', () => {
	it('pins the slimmed harness document and permitted page arm list', () => {
		expect(HARNESS_DOCUMENT).toBe('/tests/services/models/fixtures/harness.html')
		expect(HARNESS_MODULE).toBe('/tests/setupBrowser.ts')
		expect(HARNESS_PAGE_ARMS).toStrictEqual([
			'readPageHost',
			'readPageGeneration',
			'readPageGraphicsPerformance',
			'readPageBackwardPerformance',
			'readPageWebGpuBatch',
			'readPageVisionPerformance',
		])
		expect(PERFORMANCE_CORPUS.length).toBeGreaterThan(5_000)
	})

	it('builds Chromium launch options without duplicating arguments', () => {
		const launch = buildHarnessLaunch(
			{ launchOptions: { executablePath: '/chrome', args: [HARNESS_SWITCH] } },
			{ switched: true, root: true },
		)
		expect(launch).toStrictEqual({
			executable: '/chrome',
			args: [HARNESS_SWITCH, HARNESS_SANDBOX],
		})
		expect(() => buildHarnessLaunch({}, { switched: false, root: false })).toThrow(
			/channel or an endpoint/,
		)
	})

	it('builds and parses page calls while refusing unlisted arms', () => {
		expect(buildPageCall('readPageHost', { workers: 2 })).toContain('readPageHost')
		expect(() => buildPageCall('readPageAgreement', {})).toThrow(/calls only/)
		expect(readPageReply({ result: { value: 42 } })).toBe(42)
		expect(() => readPageReply({})).toThrow(/evaluation reply/)
		expect(() =>
			readPageReply({ exceptionDetails: { exception: { description: 'boom' } } }),
		).toThrow(/boom/)
	})

	it('renders prompts, labels, spreads, ratios, and token rates', () => {
		expect(renderQwenPrompt('Hello?')).toBe(
			'<|im_start|>user\nHello?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		)
		expect(renderQwenPrompt('Hello?', 'Amber 00')).toContain('Amber 00. Hello?')
		expect(renderHarnessLabel(0, 2)).toBe('Cobalt 02')
		expect(summarizeSpread([3, 1, 2])).toStrictEqual({ count: 3, median: 2, low: 1, high: 3 })
		expect(summarizeRatio([2, 6, 8], [1, 2, 2]).median).toBe(3)
		expect(() => summarizeSpread([])).toThrow(/finite positive/)
		expect(() => summarizeRatio([1], [1, 2])).toThrow(/equal counts/)
		expect(computeTokenRate([100, 350, 600])).toBe(4)
		expect(Number.isNaN(computeTokenRate([100]))).toBe(true)
	})

	it('parses adapter, generation, shader, and performance replies', () => {
		const adapter = { vendor: 'nvidia', architecture: 'turing', fallback: false }
		const features = { subgroups: true, f16: true }
		expect(parsePageAdapter(adapter)).toStrictEqual(adapter)
		expect(parsePageAdapter({ vendor: 'x' })).toBeUndefined()
		expect(parseShaderFeatures(features)).toStrictEqual(features)
		expect(parseShaderFeatures({ subgroups: true })).toBeUndefined()
		expect(
			parsePageGeneration({ tokens: [1, 2], load: 10, first: 5, rate: 20, adapter }),
		).toStrictEqual({ tokens: [1, 2], load: 10, first: 5, rate: 20, adapter })
		expect(parsePageGeneration({ tokens: ['bad'], load: 1, first: 1, rate: 1 })).toBeUndefined()
		expect(
			parseGraphicsPerformanceReply({
				adapter,
				features,
				prefillMs: [10],
				prefillAgainMs: [11],
				decodeRates: [[25]],
				decodeAgainRates: [24],
				firstTokenMs: [[5]],
				decodeCreateBufferCalls: 0,
				maxBufferBytes: 1024,
				limitsBuffer: 2048,
			}),
		).toMatchObject({ adapter, features, decodeCreateBufferCalls: 0 })
		expect(parseGraphicsPerformanceReply({})).toBeUndefined()
		expect(
			parseBackwardPerformanceReply({
				adapter,
				features,
				stepMs: [100],
				losses: [1.5],
				norms: [0.2],
				maxBufferBytes: 1024,
				peakLiveBufferBytes: 512,
				limitsBuffer: 2048,
			}),
		).toMatchObject({ adapter, features, peakLiveBufferBytes: 512 })
		expect(parseBackwardPerformanceReply({})).toBeUndefined()
		expect(
			parseWebGpuBatchReply({
				adapter,
				features,
				slots: 8,
				tokensPerSlot: 32,
				isolatedRates: [10],
				batchRates: [20],
				prefixHits: 4,
				tokensMatch: true,
				maxBufferBytes: 1024,
				limitsBuffer: 2048,
			}),
		).toMatchObject({ adapter, features, tokensMatch: true })
		expect(parseWebGpuBatchReply({})).toBeUndefined()
		expect(
			parseVisionPerformanceReply({
				adapter,
				features,
				encodeMs: [50],
				encodeAgainMs: [51],
				steadyCreateBufferCalls: 0,
				maxBufferBytes: 1024,
				limitsBuffer: 2048,
				totalValues: 4,
				sampleStride: 1,
				sampleValues: [0.1, 0.2, 0.3, 0.4],
			}),
		).toMatchObject({ adapter, features, totalValues: 4 })
		expect(parseVisionPerformanceReply({})).toBeUndefined()
	})

	it('serves byte ranges over loopback with cross-origin isolation headers', async () => {
		const served = await serveModelFile(new MemorySource(Uint8Array.of(10, 20, 30, 40)))
		try {
			const response = await fetch(served.url, { headers: { range: 'bytes=1-2' } })
			expect(response.status).toBe(206)
			expect(response.headers.get('cross-origin-resource-policy')).toBe('cross-origin')
			expect(Array.from(new Uint8Array(await response.arrayBuffer()))).toStrictEqual([20, 30])
		} finally {
			await served.destroy()
		}
	})
})
