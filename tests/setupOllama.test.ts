import { captureError } from '@orkestrel/test'
import { isRunning } from '@orkestrel/test/server'
import {
	createBackbone,
	createBatchScheduler,
	createKernelForward,
	createSerialExecutor,
	MemorySource,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildTinyBase,
	buildTinyChatBase,
	createBackboneOptions,
	pickKernelForwardOptions,
} from './setup.js'
import { createStudyGenerationFixture } from './setupStudy.js'
import {
	buildHarnessLaunch,
	buildOllamaRequest,
	buildPageCall,
	callHarnessPage,
	checkDedicatedOrigin,
	computeTokenRate,
	findUndecided,
	HARNESS_CONTEXT,
	HARNESS_DOCUMENT,
	HARNESS_SANDBOX,
	HARNESS_SMOKE_VARIABLE,
	HARNESS_SWITCH,
	HARNESS_WORKERS,
	openHarnessPage,
	readAgreementReplay,
	readArrivedLines,
	readHarnessSmoke,
	readOllamaGeneration,
	readPageReply,
	renderHarnessLabel,
	runIsolatedBatchRound,
	runPrefixesRound,
	runScheduledBatchRound,
	runSeparateEmbedsRound,
	selectAgreementPart,
	summarizeRatio,
	summarizeSpread,
} from './setupOllama.js'

// The page host's own proof, which closes the isolated-page harness row: the page it serves is
// cross-origin isolated, offers a hardware adapter, and starts 15 Web Workers. Its budget covers a
// Vite start, a Chromium launch, and the pre-bundle on a contended host.
describe('openHarnessPage', { timeout: 180_000 }, () => {
	it('serves a cross-origin isolated page with a hardware adapter and 15 Web Workers started', async () => {
		const host = await openHarnessPage({ switched: true, timeout: 120_000 })
		try {
			const reading = await callHarnessPage(
				host,
				'readPageHost',
				{ workers: HARNESS_WORKERS },
				120_000,
			)
			expect(host.origin).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/u)
			expect(reading).toMatchObject({
				isolated: true,
				adapter: { fallback: false },
				workers: HARNESS_WORKERS,
			})
		} finally {
			await host.destroy()
		}
	})

	it('serves the loaded, isolated document with no switch and leaves no browser process after destroy', async () => {
		const host = await openHarnessPage({ switched: false, timeout: 120_000 })
		try {
			const reply = await host.page.send('Runtime.evaluate', {
				expression:
					'({ url: location.href, title: document.title, state: document.readyState, isolated: crossOriginIsolated })',
				returnByValue: true,
			})
			expect(readPageReply(reply)).toStrictEqual({
				url: `${host.origin}${HARNESS_DOCUMENT}`,
				title: 'infer harness',
				state: 'complete',
				isolated: true,
			})
			expect(isRunning(host.pid)).toBe(true)
		} finally {
			await host.destroy()
		}
		expect(isRunning(host.pid)).toBe(false)
	})
})

describe('buildHarnessLaunch', () => {
	const resolved = {
		launchOptions: { executablePath: '/browsers/chrome', args: ['--lang=en-GB', '--mute-audio'] },
	}

	it('keeps the executable and the resolver’s arguments with no switch', () => {
		expect(buildHarnessLaunch(resolved, { switched: false, root: false })).toStrictEqual({
			executable: '/browsers/chrome',
			args: ['--lang=en-GB', '--mute-audio'],
		})
	})

	it('appends the graphics switch after the resolver’s arguments only when switched', () => {
		expect(buildHarnessLaunch(resolved, { switched: true, root: false }).args).toStrictEqual([
			'--lang=en-GB',
			'--mute-audio',
			HARNESS_SWITCH,
		])
		expect(
			buildHarnessLaunch(
				{ launchOptions: { executablePath: '/browsers/chrome' } },
				{ switched: false, root: false },
			).args,
		).toStrictEqual([])
	})

	it('adds the sandbox argument for root, and only when the resolver names none', () => {
		expect(buildHarnessLaunch(resolved, { switched: true, root: true }).args).toStrictEqual([
			'--lang=en-GB',
			'--mute-audio',
			HARNESS_SANDBOX,
			HARNESS_SWITCH,
		])
		expect(
			buildHarnessLaunch(
				{ launchOptions: { executablePath: '/browsers/chrome', args: [HARNESS_SANDBOX] } },
				{ switched: false, root: true },
			).args,
		).toStrictEqual([HARNESS_SANDBOX])
	})

	it.for([
		['a channel', { launchOptions: { channel: 'chrome' } }],
		['an endpoint', { connectOptions: { wsEndpoint: 'ws://127.0.0.1:9222/' } }],
	] as const)('refuses %s, which the switch cannot reach', ([, options]) => {
		expect(
			captureError(() => buildHarnessLaunch(options, { switched: true, root: false })),
		).toMatchObject({ message: expect.stringContaining('named a channel or an endpoint') })
	})
})

describe('buildPageCall', () => {
	it('imports the harness module and calls the named arm with its input as JSON', () => {
		expect(buildPageCall('readPageHost', { workers: 15 })).toBe(
			'import("/tests/setupBrowser.ts").then((module) => module["readPageHost"]({"workers":15}))',
		)
	})

	it('refuses an arm outside the harness list', () => {
		expect(captureError(() => buildPageCall('alert', {}))).toMatchObject({
			message: expect.stringContaining('"alert"'),
		})
	})
})

describe('readPageReply', () => {
	it('returns the value of a reply, and throws the page’s exception and on a missing reply', () => {
		expect(readPageReply({ result: { type: 'number', value: 2 } })).toBe(2)
		expect(
			captureError(() =>
				readPageReply({
					result: {},
					exceptionDetails: { exception: { description: 'Error: no adapter' } },
				}),
			),
		).toMatchObject({ message: 'The page arm threw: Error: no adapter' })
		expect(captureError(() => readPageReply(undefined))).toBeInstanceOf(Error)
	})
})

describe('readArrivedLines', () => {
	it('gives each complete line the time of the piece that completed it, across both terminators', () => {
		expect(
			readArrivedLines([
				['{"a":1}\r\n{"b"', 5],
				[':2}\n', 9],
				['{"c"', 12],
			]),
		).toStrictEqual([
			['{"a":1}', 5],
			['{"b":2}', 9],
		])
	})

	it('reads a terminator split across two pieces at the later piece', () => {
		expect(
			readArrivedLines([
				['x\r', 1],
				['\ny\n', 2],
			]),
		).toStrictEqual([
			['x', 2],
			['y', 2],
		])
	})
})

describe('readHarnessSmoke', () => {
	it('reads 1 when LEARN_HARNESS_SMOKE is unset and its count when set, and refuses any other value', () => {
		const value = process.env[HARNESS_SMOKE_VARIABLE]
		const inherited = value === undefined ? {} : { [HARNESS_SMOKE_VARIABLE]: value }
		try {
			Reflect.deleteProperty(process.env, HARNESS_SMOKE_VARIABLE)
			expect(readHarnessSmoke()).toBe(1)
			process.env[HARNESS_SMOKE_VARIABLE] = '3'
			expect(readHarnessSmoke()).toBe(3)
			for (const refused of ['0', '-1', '1.5', 'x', '', '03', '9007199254740993']) {
				process.env[HARNESS_SMOKE_VARIABLE] = refused
				expect(() => readHarnessSmoke()).toThrow(
					`${HARNESS_SMOKE_VARIABLE} holds a positive integer`,
				)
			}
		} finally {
			Reflect.deleteProperty(process.env, HARNESS_SMOKE_VARIABLE)
			Object.assign(process.env, inherited)
		}
	})
})

describe('summarizeSpread', () => {
	it('reads the count, the median, the lowest, and the highest', () => {
		expect(summarizeSpread([3, 1, 2])).toStrictEqual({ count: 3, median: 2, low: 1, high: 3 })
	})

	it.for([[[]], [[1, Number.NaN]], [[1, 0]], [[1, -2]]] as const)(
		'refuses the readings %s',
		([values]) => {
			expect(captureError(() => summarizeSpread(values))).toBeInstanceOf(Error)
		},
	)
})

describe('summarizeRatio', () => {
	it('reads paired ratios round by round and refuses unequal sides', () => {
		expect(summarizeRatio([2, 6, 3], [1, 2, 3]).median).toBe(2)
		expect(captureError(() => summarizeRatio([1], [1, 2]))).toBeInstanceOf(Error)
	})
})

describe('computeTokenRate', () => {
	it('reads the tokens a second after the first, and NaN for fewer than two', () => {
		expect(computeTokenRate([0, 50, 100])).toBe(20)
		expect(computeTokenRate([7])).toBeNaN()
	})
})

describe('findUndecided', () => {
	it('returns the first position under the margin, and the length when every position clears it', () => {
		expect(findUndecided([2, 1.5, 0.4, 3], 1)).toBe(2)
		expect(findUndecided([2, 1], 1)).toBe(2)
		expect(findUndecided([2, Number.NaN], 1)).toBe(1)
	})
})

describe('checkDedicatedOrigin', () => {
	it.for(['http://127.0.0.1:11434', 'http://localhost:11449', 'http://127.0.0.1'])(
		'refuses %s',
		(url) => {
			expect(captureError(() => checkDedicatedOrigin(url))).toBeInstanceOf(Error)
		},
	)

	it('returns a dedicated loopback origin unchanged', () => {
		expect(checkDedicatedOrigin('http://127.0.0.1:11449')).toBe('http://127.0.0.1:11449')
	})
})

describe('renderHarnessLabel', () => {
	it('names the slot by a word and the round and slot digits', () => {
		expect([renderHarnessLabel(0, 2), renderHarnessLabel(1, 0)]).toStrictEqual([
			'Cobalt 02',
			'Dune 10',
		])
	})
})

describe('readOllamaGeneration', () => {
	it('times the protocol fixture’s reply line from the send and reads its counts', async () => {
		const backbone = await createBackbone(new MemorySource(buildTinyChatBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		const daemon = await createStudyGenerationFixture(backbone)
		try {
			const reading = await readOllamaGeneration(
				daemon.url,
				buildOllamaRequest('s2-read:smol', 'abc', 3),
			)
			expect(reading.prompt).toBe(backbone.tokenizer.encode('abc').length)
			expect(reading.tokens).toBeGreaterThan(0)
			expect(reading.times).toHaveLength(1)
			expect(reading.times.every((time) => time >= reading.started)).toBe(true)
			expect(buildOllamaRequest('s2-read:smol', 'abc', 3, 2).options).toStrictEqual({
				temperature: 0,
				repeat_penalty: 1,
				presence_penalty: 0,
				num_ctx: HARNESS_CONTEXT,
				num_predict: 3,
				draft_num_predict: 2,
			})
		} finally {
			await daemon.destroy()
			await backbone.destroy()
		}
	})
})

describe('selectAgreementPart', () => {
	it('splits the full set into two disjoint halves and reads the control subset apart', async () => {
		const { criteria, continuations } = (await readAgreementReplay()).recording
		const first = selectAgreementPart(criteria, continuations, 'first')
		const second = selectAgreementPart(criteria, continuations, 'second')
		const subset = selectAgreementPart(criteria, continuations, 'subset')
		expect(first.filter((id) => second.includes(id))).toStrictEqual([])
		expect(first.length - second.length).toBeGreaterThanOrEqual(0)
		expect(first.length - second.length).toBeLessThanOrEqual(1)
		expect([...first, ...second]).toHaveLength(197)
		expect(subset).toHaveLength(25)
	})
})

describe('batch and prefix benchmark round helpers', () => {
	it('runs isolated batch, scheduled batch, prefixes, and separate embed rounds on an in-memory backbone', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 32)
		const forward = createKernelForward(pickKernelForwardOptions(options))
		const scheduler = createBatchScheduler({
			forward,
			tokenizer: options.tokenizer,
			architecture: options.context.architecture,
			digest: options.digest,
			limit: 32,
			slots: 2,
			block: 4,
			chunk: 8,
			cache: 'F32',
			prefixes: 2,
		})
		const backbone = await createBackbone(new MemorySource(buildTinyBase()), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 32,
		})
		try {
			const prompts = [
				[1, 2],
				[1, 3],
			]
			const isolated = await runIsolatedBatchRound(backbone, prompts, 2)
			const scheduled = await runScheduledBatchRound(scheduler, prompts, 2)
			expect(isolated.outputs).toStrictEqual(scheduled.outputs)
			expect(isolated.rate).toBeGreaterThan(0)
			expect(scheduled.rate).toBeGreaterThan(0)
			const prefixes = await runPrefixesRound(backbone, Uint32Array.of(1, 2, 3), 1)
			const separate = await runSeparateEmbedsRound(backbone, [1, 2, 3], 1)
			expect(prefixes.elapsed).toBeGreaterThanOrEqual(0)
			expect(separate.elapsed).toBeGreaterThanOrEqual(0)
			expect(separate.rows).toHaveLength(3)
			expect(prefixes.packed.length).toBe(3 * options.context.architecture.dimension)
		} finally {
			await scheduler.destroy()
			await backbone.destroy()
		}
	})
})
