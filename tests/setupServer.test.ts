import { requireValue, waitForCondition } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { once } from 'node:events'
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'
import {
	Adapter,
	Backbone,
	createKernelForward,
	createSerialExecutor,
	digestBytes,
	KernelForward,
	PortForward,
	Qwen35Parser,
	readArchitecture,
	readGGUFHeader,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { afterAll, describe, expect, it, onTestFinished } from 'vitest'
import {
	renderBottlenecks,
	replaceBottleneckRegion,
	resolveOutputPath,
} from '../studies/renderBottlenecks.js'
import {
	buildAdapterPair,
	buildTinyBase,
	buildTinyChatBase,
	createBackboneOptions,
	createRecordingForward,
	matchesBits,
	pickKernelForwardOptions,
	TINY_HYBRID_LIMIT,
} from './setup.js'
import {
	BACKBONE_MATRIX_EVENTS,
	BACKBONE_MATRIX_SPOKEN,
	BACKBONE_MATRIX_STATES,
	bindThreadForward,
	buildForwardBases,
	buildModuleAddress,
	collectBackboneMatrixCases,
	collectProviderMatrixCases,
	collectQwen35ParserMatrixCases,
	countRetainedTargets,
	computeFirstFloor,
	createRecordedThreadForward,
	createSlotRecordingBackbone,
	FIRST_BAND,
	FIRST_FLOOR,
	FORWARD_DRIVERS,
	loadRecordedBackbone,
	loadThreadBackbone,
	MATRIX_TOOLS,
	observeAdaptCache,
	openForwardChannel,
	passCheck,
	probeQwen35ParserState,
	PROVIDER_MATRIX_MODES,
	PROVIDER_MATRIX_REQUESTS,
	PROVIDER_MATRIX_SPOKEN,
	QWEN35_PARSER_MATRIX_EVENTS,
	QWEN35_PARSER_MATRIX_SPOKEN,
	TLA_CASES,
	TLA_FIXTURES_DIRECTORY,
	QWEN35_PARSER_MATRIX_STATES,
	readBackboneMatrix,
	readInstalledForward,
	readProviderMatrix,
	readQwen35ParserMatrix,
	readWrittenWhileBlocked,
	runBackboneMatrixCell,
	runProviderMatrixCell,
	runQwen35ParserMatrixCell,
	summarizeParserChannels,
	decodeLabelledRow,
	digestFile,
	E1_ROOT,
	findMissingModelFiles,
	INSTRUCT_360M_BASE_DIGEST,
	INSTRUCT_360M_DIGEST,
	INSTRUCT_360M_PIN,
	INSTRUCT_360M_ROOT,
	INSTRUCT_360M_SPEED_READINGS,
	INSTRUCT_BASE_DIGEST,
	INSTRUCT_DIGEST,
	INSTRUCT_FILES,
	INSTRUCT_MODELS,
	INSTRUCT_PIN,
	INSTRUCT_ROOT,
	INSTRUCT_SETTINGS_DIGEST,
	MODEL_DIGEST,
	MODEL_FILES,
	MODEL_PIN,
	MODEL_ROOT,
	PROBE_FEATURES_PATH,
	PROBE_HEADS_PATH,
	PROBE_INDEX_PATH,
	PROBE_RESULT_PATH,
	readCheckpointFiles,
	readLabelledRows,
	readModelFiles,
	requireModel,
	SERVICE_EXECUTORS,
	serveLoopback,
	SPEED_FLOOR,
	SPEED_READINGS,
	WORKSPACE_ROOT,
} from './setupServer.js'

describe('computeFirstFloor', () => {
	it('sets the floor just outside the spread of ratios inside the band, rounded down to its step', () => {
		expect(computeFirstFloor([0.92, 1.04, 1.11])).toBe(0.9)
		expect(computeFirstFloor([0.97, 1, 1.02])).toBe(0.95)
		expect(computeFirstFloor([1])).toBe(1)
	})

	it('returns undefined for ratios that leave the band, at either end', () => {
		expect(computeFirstFloor([FIRST_BAND.low - 0.01, 1])).toBeUndefined()
		expect(computeFirstFloor([1, FIRST_BAND.high + 0.01])).toBeUndefined()
		expect(computeFirstFloor([FIRST_BAND.low, FIRST_BAND.high])).toBe(0.8)
	})

	it.for([[[]], [[1, Number.NaN]], [[1, 0]], [[1, -1]]] as const)(
		'refuses the ratios %s',
		([ratios]) => {
			expect(() => computeFirstFloor(ratios)).toThrow('finite positive ratios')
		},
	)
})

describe('countRetainedTargets', () => {
	it('counts 0 for memories nothing holds, and counts each one a variable still holds', async () => {
		const held = new WebAssembly.Memory({ initial: 1, maximum: 1 })
		const dropped = [1, 2].map(
			(pages) => new WeakRef(new WebAssembly.Memory({ initial: pages, maximum: pages })),
		)
		expect(await countRetainedTargets(dropped)).toBe(0)
		expect(await countRetainedTargets([new WeakRef(held)], 3)).toBe(1)
		expect(held.buffer.byteLength).toBe(65_536)
	})
})

describe('setupServer helpers', () => {
	const scratch = createScratch()

	afterAll(() => {
		scratch.destroy()
	})

	it('digests a file as lowercase SHA-256 hexadecimal', async () => {
		const path = join(scratch.path, 'abc.txt')
		writeFileSync(path, 'abc')
		expect(await digestFile(path)).toBe(
			'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
		)
	})

	it('names the missing model files and refuses a directory that lacks them', async () => {
		const pin = { ...MODEL_PIN, root: join(scratch.path, 'base') }
		mkdirSync(pin.root)
		expect(findMissingModelFiles(pin)).toStrictEqual(MODEL_FILES)
		await expect(requireModel(pin)).rejects.toThrow('93efa2f')
	})

	it('refuses model files whose weights digest differs', async () => {
		const pin = { ...MODEL_PIN, root: join(scratch.path, 'changed') }
		mkdirSync(pin.root)
		for (const name of MODEL_FILES) writeFileSync(join(pin.root, name), 'x')
		expect(findMissingModelFiles(pin)).toStrictEqual([])
		await expect(requireModel(pin)).rejects.toThrow(MODEL_DIGEST)
	})

	it('names the Instruct checkpoint, which holds no model card, and refuses a directory that lacks its files', async () => {
		const pin = { ...INSTRUCT_PIN, root: join(scratch.path, 'instruct') }
		mkdirSync(pin.root)
		expect(INSTRUCT_FILES).not.toContain('README.md')
		expect(findMissingModelFiles(pin)).toStrictEqual(INSTRUCT_FILES)
		await expect(requireModel(pin)).rejects.toThrow(
			'HuggingFaceTB/SmolLM2-135M-Instruct at Hugging Face commit 12fd25f',
		)
	})

	it('refuses the Instruct files naming each pinned digest that differs, the weights and the tokenizer settings', async () => {
		const pin = { ...INSTRUCT_PIN, root: join(scratch.path, 'instruct-changed') }
		mkdirSync(pin.root)
		for (const name of INSTRUCT_FILES) writeFileSync(join(pin.root, name), 'x')
		expect(findMissingModelFiles(pin)).toStrictEqual([])
		const refusal = requireModel(pin)
		await expect(refusal).rejects.toThrow(`pins ${INSTRUCT_DIGEST}`)
		await expect(refusal).rejects.toThrow(`pins ${INSTRUCT_SETTINGS_DIGEST}`)
	})

	it('names the 360M Instruct checkpoint, refusing a directory that lacks its files and then each pinned digest that differs', async () => {
		const pin = { ...INSTRUCT_360M_PIN, root: join(scratch.path, 'instruct-360m') }
		mkdirSync(pin.root)
		expect(pin.files).toStrictEqual(INSTRUCT_FILES)
		expect(findMissingModelFiles(pin)).toStrictEqual(INSTRUCT_FILES)
		await expect(requireModel(pin)).rejects.toThrow(
			'HuggingFaceTB/SmolLM2-360M-Instruct at Hugging Face commit a10cc15',
		)
		for (const name of INSTRUCT_FILES) writeFileSync(join(pin.root, name), 'x')
		expect(findMissingModelFiles(pin)).toStrictEqual([])
		const refusal = requireModel(pin)
		await expect(refusal).rejects.toThrow(`pins ${INSTRUCT_360M_DIGEST}`)
		await expect(refusal).rejects.toThrow(`pins ${INSTRUCT_SETTINGS_DIGEST}`)
		expect(INSTRUCT_360M_DIGEST).not.toBe(INSTRUCT_DIGEST)
	})

	it('admits a directory whose pinned files carry their pinned digests, and refuses one changed file', async () => {
		const root = join(scratch.path, 'pinned')
		mkdirSync(root)
		for (const name of INSTRUCT_FILES) writeFileSync(join(root, name), name)
		const digests = new Map(
			await Promise.all(
				['model.safetensors', 'tokenizer_config.json'].map(
					async (name) => [name, await digestFile(join(root, name))] as const,
				),
			),
		)
		const pin = { ...INSTRUCT_PIN, root, digests }
		await expect(requireModel(pin)).resolves.toBeUndefined()
		writeFileSync(join(root, 'tokenizer_config.json'), '{}')
		await expect(requireModel(pin)).rejects.toThrow('The tokenizer_config.json in')
	})

	it('reads a checkpoint without a model card, and the base with its model card', async () => {
		const root = join(scratch.path, 'read')
		mkdirSync(root)
		writeFileSync(join(root, 'model.safetensors'), Uint8Array.of(1, 2, 3))
		writeFileSync(join(root, 'tokenizer.json'), 'tokens')
		writeFileSync(join(root, 'config.json'), 'settings of the model')
		writeFileSync(join(root, 'tokenizer_config.json'), 'settings of the tokenizer')
		expect(await readCheckpointFiles(root)).toStrictEqual({
			weights: Uint8Array.of(1, 2, 3),
			tokenizer: 'tokens',
			config: 'settings of the model',
			settings: 'settings of the tokenizer',
		})
		await expect(readModelFiles(root)).rejects.toThrow('README.md')
		writeFileSync(join(root, 'README.md'), 'card')
		expect(await readModelFiles(root)).toMatchObject({
			settings: 'settings of the tokenizer',
			readme: 'card',
		})
	})

	it('anchors the model directories under the workspace', () => {
		expect(MODEL_ROOT.startsWith(WORKSPACE_ROOT)).toBe(true)
		expect(MODEL_ROOT.endsWith(join('tmp', 'ref', 'smollm2-135m'))).toBe(true)
		expect(INSTRUCT_ROOT.startsWith(WORKSPACE_ROOT)).toBe(true)
		expect(INSTRUCT_ROOT.endsWith(join('tmp', 'ref', 'smollm2-135m-instruct'))).toBe(true)
		expect(INSTRUCT_360M_ROOT.startsWith(WORKSPACE_ROOT)).toBe(true)
		expect(INSTRUCT_360M_ROOT.endsWith(join('tmp', 'ref', 'smollm2-360m-instruct'))).toBe(true)
		expect([MODEL_PIN.root, INSTRUCT_PIN.root, INSTRUCT_360M_PIN.root]).toStrictEqual([
			MODEL_ROOT,
			INSTRUCT_ROOT,
			INSTRUCT_360M_ROOT,
		])
	})

	it('lists the Instruct models, 135M then 360M, each with its directory, its base digest, and one speed per kernel mode, each finite and positive', () => {
		expect(
			INSTRUCT_MODELS.map((model) => [model.name, model.root, model.digest, model.speeds]),
		).toStrictEqual([
			['SmolLM2-135M-Instruct', INSTRUCT_ROOT, INSTRUCT_BASE_DIGEST, SPEED_READINGS],
			[
				'SmolLM2-360M-Instruct',
				INSTRUCT_360M_ROOT,
				INSTRUCT_360M_BASE_DIGEST,
				INSTRUCT_360M_SPEED_READINGS,
			],
		])
		expect(INSTRUCT_360M_BASE_DIGEST).toMatch(/^[0-9a-f]{64}$/u)
		expect(INSTRUCT_360M_BASE_DIGEST).not.toBe(INSTRUCT_BASE_DIGEST)
		expect(
			INSTRUCT_MODELS.map((model) => model.speeds.map((reading) => reading.strict)),
		).toStrictEqual([
			[true, false],
			[true, false],
		])
		expect(
			INSTRUCT_360M_SPEED_READINGS.every((reading) =>
				[reading.rate, reading.prefill, reading.first].every(
					(value) => Number.isFinite(value) && value > 0,
				),
			),
		).toBe(true)
	})

	it('lists the service executors, 15 Node workers then the serial executor, each factory making a fresh one', async () => {
		expect(SERVICE_EXECUTORS.map(([label]) => label)).toStrictEqual([
			'on 15 Node workers',
			'serially',
		])
		const executors = SERVICE_EXECUTORS.map(([, create]) => create())
		expect(executors[0]).toBeInstanceOf(ThreadExecutor)
		expect(executors[1]).toBeInstanceOf(SerialExecutor)
		expect(SERVICE_EXECUTORS.map(([, create]) => create())).not.toContain(executors[0])
		await Promise.all(executors.map(async (executor) => executor.destroy()))
	})

	it('records one speed for each kernel mode, each finite and positive, under a floor of 0.8 and a first-token floor of 0.85', () => {
		expect(SPEED_READINGS.map((reading) => reading.strict)).toStrictEqual([true, false])
		expect(
			SPEED_READINGS.every((reading) =>
				[reading.rate, reading.prefill, reading.first].every(
					(value) => Number.isFinite(value) && value > 0,
				),
			),
		).toBe(true)
		expect(SPEED_FLOOR).toBe(0.8)
		expect(FIRST_FLOOR).toBe(0.85)
		expect(INSTRUCT_BASE_DIGEST).toMatch(/^[0-9a-f]{64}$/u)
	})

	it('decodes an E1 row into the state the probes embedded', () => {
		expect(
			decodeLabelledRow('{"id":"a1","speaker":"agent","message":"Done.","label":"fact"}'),
		).toStrictEqual({ id: 'a1', state: 'assistant: Done.', label: 'fact' })
		expect(
			decodeLabelledRow('{"id":"b2","speaker":"customer","message":"Hi","label":"chatter"}'),
		).toStrictEqual({ id: 'b2', state: 'user: Hi', label: 'chatter' })
		expect(() => decodeLabelledRow('{"id":"c3","speaker":"customer"}')).toThrow('lacks')
		expect(() => decodeLabelledRow('[1]')).toThrow('not a JSON record')
	})

	it('reads the labelled rows of an E1 folder in file order', async () => {
		writeFileSync(
			join(scratch.path, 'train-labeled.jsonl'),
			'{"id":"a","speaker":"customer","message":"one","label":"fact"}\r\n\n',
		)
		writeFileSync(
			join(scratch.path, 'calibration-labeled.jsonl'),
			'{"id":"b","speaker":"agent","message":"two","label":"rule"}\n',
		)
		expect((await readLabelledRows(scratch.path)).map((row) => row.id)).toStrictEqual(['a', 'b'])
	})

	it('anchors the probe outputs under the workspace and the E1 rows in the agent checkout beside it', () => {
		for (const path of [
			PROBE_HEADS_PATH,
			PROBE_RESULT_PATH,
			PROBE_FEATURES_PATH,
			PROBE_INDEX_PATH,
		]) {
			expect(path.startsWith(join(WORKSPACE_ROOT, 'tmp', 'probes'))).toBe(true)
		}
		expect(E1_ROOT.endsWith(join('agent', 'tmp', 'thresholds', 'e1'))).toBe(true)
	})

	it('serves a handler on loopback with the request and the response carried across', async () => {
		const loopback = await serveLoopback(async (request) => {
			const echoed = `${request.method} ${new URL(request.url).pathname} ${request.headers.get('range')}`
			return new Response(echoed, { status: 206, headers: { 'x-probe': 'yes' } })
		})
		try {
			const response = await fetch(`${loopback.url}/model`, { headers: { range: 'bytes=0-1' } })
			expect(response.status).toBe(206)
			expect(response.headers.get('x-probe')).toBe('yes')
			expect(await response.text()).toBe('GET /model bytes=0-1')
		} finally {
			await loopback.destroy()
		}
	})

	it('carries a POST request’s whole body to the handler, and a GET request with none', async () => {
		const loopback = await serveLoopback(
			async (request) => new Response(`${request.method} ${await request.text()}`),
		)
		try {
			const posted = await fetch(`${loopback.url}/relay`, {
				method: 'POST',
				body: JSON.stringify({ messages: ['hi'] }),
			})
			expect(await posted.text()).toBe('POST {"messages":["hi"]}')
			expect(await (await fetch(`${loopback.url}/model`)).text()).toBe('GET ')
		} finally {
			await loopback.destroy()
		}
	})

	it('drops the connection when the handler fails', async () => {
		const loopback = await serveLoopback(async () => {
			throw new Error('The handler failed.')
		})
		try {
			await expect(fetch(loopback.url)).rejects.toThrow(TypeError)
		} finally {
			await loopback.destroy()
		}
	})
})

describe('setupServer thread forward helpers', () => {
	const scratch = createScratch()

	afterAll(() => {
		scratch.destroy()
	})

	it('builds a data address a worker imports as the module its source declares', async () => {
		const worker = new Worker(
			"const threads = require('node:worker_threads'); import(threads.workerData.address).then((module) => threads.parentPort.postMessage(module.answer))",
			{
				eval: true,
				workerData: {
					address: buildModuleAddress('export const answer = 6 * 7 // a #, a %, and a space'),
				},
			},
		)
		onTestFinished(async () => {
			await worker.terminate()
		})
		const [answer] = await once(worker, 'message')
		expect(answer).toBe(42)
	})

	it('builds the Llama and the Qwen3.5 tiny bases with their limits and block counts', () => {
		expect(
			buildForwardBases().map(([name, , limit, layers]) => [name, limit, layers]),
		).toStrictEqual([
			['the tiny Llama base', 16, 3],
			['the tiny Qwen3.5 base', TINY_HYBRID_LIMIT, 4],
		])
	})

	it(
		'loads a backbone on the forward its function created, and a thread backbone on a thread forward',
		{ timeout: 60_000 },
		async () => {
			const [, base, limit] = requireValue(buildForwardBases()[0], 'the Llama base')
			const executor = createSerialExecutor()
			const recorded = await loadRecordedBackbone(base, {
				limit,
				executor,
				forward: async (options) => createKernelForward({ ...options, executor }),
			})
			onTestFinished(() => recorded.backbone.destroy())
			const thread = await loadThreadBackbone(base, limit)
			onTestFinished(() => thread.backbone.destroy())
			expect(recorded.forward).toBeInstanceOf(KernelForward)
			expect(recorded.options.context.limit).toBe(limit)
			expect(thread.forward).toBeInstanceOf(PortForward)
			const check = passCheck
			expect(passCheck()).toBeUndefined()
			expect(
				matchesBits(
					await thread.forward.predict({ sequence: [263, 0, 5], past: 0, check }),
					await recorded.backbone.predict([263, 0, 5]),
				),
			).toBe(true)
			const bound = await bindThreadForward({ host: { size: 2 } })(thread.options)
			onTestFinished(() => bound.destroy())
			expect(bound).toBeInstanceOf(PortForward)
			const recordedForward = await createRecordedThreadForward(thread.options)
			onTestFinished(() => recordedForward.forward.destroy())
			expect(recordedForward.forward).toBeInstanceOf(PortForward)
			expect(recordedForward.posted.count).toBe(1)
		},
	)

	it('serves a forward worker on a channel whose replies it records', async () => {
		const channel = openForwardChannel()
		onTestFinished(() => channel.close())
		channel.port.postMessage({ context: {} })
		await waitForCondition('the worker refuses its setup', () => channel.replies.count === 1)
		expect(channel.replies.calls).toStrictEqual([
			[{ error: { code: 'ARGUMENT', message: expect.stringContaining('outside its protocol') } }],
		])
		expect(Atomics.load(channel.stop, 0)).toBe(0)
	})

	it('reads a write another thread makes while it blocks, and no write when none comes', async () => {
		const buffer = new SharedArrayBuffer(8 * Float32Array.BYTES_PER_ELEMENT)
		const view = new Float32Array(buffer)
		const worker = new Worker(
			"const { workerData } = require('node:worker_threads'); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 20); new Float32Array(workerData.buffer)[5] = 1",
			{ eval: true, workerData: { buffer } },
		)
		onTestFinished(async () => {
			await worker.terminate()
		})
		expect(readWrittenWhileBlocked(view, 4, 4, 2_000)).toBe(true)
		expect(readWrittenWhileBlocked(view, 0, 4, 50)).toBe(false)
	})

	it("reads a driver's exit, the bits it prints, and its standard error when it fails", () => {
		const base = Uint8Array.of(1, 2, 3)
		expect(
			readInstalledForward(
				scratch.path,
				[
					'print.mjs',
					"import { readFileSync } from 'node:fs'\nprocess.stdout.write(JSON.stringify([...readFileSync(process.argv[2]), ...JSON.parse(process.argv[3])]))\n",
				],
				base,
				[9],
			),
		).toStrictEqual({ exit: 0, bits: [1, 2, 3, 9], error: '' })
		const failed = readInstalledForward(
			scratch.path,
			['fail.mjs', "throw new Error('The driver failed.')\n"],
			base,
			[9],
		)
		expect(failed).toMatchObject({
			exit: 1,
			bits: undefined,
			error: expect.stringContaining('The driver failed.'),
		})
		expect(FORWARD_DRIVERS.map(([name]) => name)).toStrictEqual(['forward.mjs', 'forward.cjs'])
	})
})

describe('readBackboneMatrix', () => {
	it('reads the backbone matrix fixture and collects live cases across declared states and events', async () => {
		const matrix = readBackboneMatrix()
		expect(matrix.scope).toBe('backbone')
		expect(BACKBONE_MATRIX_STATES.length).toBe(5)
		expect(BACKBONE_MATRIX_EVENTS.length).toBe(11)
		expect(BACKBONE_MATRIX_SPOKEN.length).toBeGreaterThan(0)
		const cases = await collectBackboneMatrixCases()
		expect(cases.length).toBe(BACKBONE_MATRIX_STATES.length * BACKBONE_MATRIX_EVENTS.length)
	})
})

describe('readProviderMatrix and readQwen35ParserMatrix', () => {
	it(
		'reads the provider and qwen35Parser matrix fixtures and collects live cases',
		{ timeout: 15_000 },
		async () => {
			const provider = readProviderMatrix()
			expect(provider.scope).toBe('provider')
			expect(PROVIDER_MATRIX_SPOKEN.length).toBeGreaterThan(0)
			expect((await collectProviderMatrixCases()).length).toBe(
				PROVIDER_MATRIX_MODES.length * PROVIDER_MATRIX_REQUESTS.length,
			)
			const parser = readQwen35ParserMatrix()
			expect(parser.scope).toBe('qwen35Parser')
			expect(QWEN35_PARSER_MATRIX_SPOKEN.length).toBeGreaterThan(0)
			expect(collectQwen35ParserMatrixCases().length).toBe(
				QWEN35_PARSER_MATRIX_STATES.length * QWEN35_PARSER_MATRIX_EVENTS.length,
			)
		},
	)
})

describe('bottleneck snapshots', () => {
	const directory = join(WORKSPACE_ROOT, 'studies', 'bottlenecks')

	it('lists the 0.0.1 snapshot among the release snapshots', () => {
		expect(readdirSync(directory)).toContain('0.0.1.json')
	})

	it.for(readdirSync(directory).filter((name) => name.endsWith('.json')))(
		'reads %s with the FIRST_BAND calibration and five runs per seam',
		async (name) => {
			const snapshot = JSON.parse(await readFile(join(directory, name), 'utf8'))
			expect(snapshot.schema).toBe(1)
			expect(`${snapshot.version}.json`).toBe(name)
			expect(snapshot.commit).toMatch(/^[0-9a-f]{40}$/)
			expect(snapshot.band).toStrictEqual(FIRST_BAND)
			expect(snapshot.calibration.ratios).toHaveLength(5)
			expect(
				snapshot.calibration.ratios.every((ratio: number) => Number.isFinite(ratio) && ratio > 0),
			).toBe(true)
			expect(snapshot.calibration.inside).toBe(
				snapshot.calibration.ratios.every(
					(ratio: number) => ratio >= FIRST_BAND.low && ratio <= FIRST_BAND.high,
				),
			)
			expect(
				snapshot.seams.map((seam: { runs: readonly number[] }) => seam.runs.length),
			).toStrictEqual(snapshot.seams.map(() => 5))
		},
	)
})

describe('MATRIX_TOOLS and parser channel helpers', () => {
	it('exposes the lookup schema and probes and summarizes parser channels', () => {
		expect(MATRIX_TOOLS.map((tool) => tool.name)).toStrictEqual(['lookup'])
		expect(summarizeParserChannels([])).toBe('silent')
		expect(summarizeParserChannels([{ channel: 'thinking', text: 'a' }])).toBe('thinking')
		expect(summarizeParserChannels([{ channel: 'content', text: 'b' }])).toBe('content')
		expect(
			summarizeParserChannels([
				{ channel: 'thinking', text: 'a' },
				{ channel: 'content', text: 'b' },
			]),
		).toBe('both')
		expect(probeQwen35ParserState(new Qwen35Parser({ think: false }))).toBe('content')
		expect(probeQwen35ParserState(new Qwen35Parser({ think: true }))).toBe('thinking')
		const cell = runQwen35ParserMatrixCell('thinking', 'think')
		expect(cell.subject).toStrictEqual({ from: 'thinking', event: 'think' })
	})
})

describe('createSlotRecordingBackbone, observeAdaptCache, runBackboneMatrixCell, and runProviderMatrixCell', () => {
	it('records slot requests, observes cold adapt cache behavior, and executes single matrix cells', async () => {
		const base = buildTinyBase()
		const architecture = readArchitecture(readGGUFHeader(base).metadata)
		const digest = await digestBytes(base)
		const pair = buildAdapterPair(architecture, 0, 'attn_q', 2, 4, 41)
		const adapter = new Adapter({
			digest: 'a'.repeat(64),
			family: architecture.family,
			alpha: 4,
			base: digest,
			pairs: [pair],
		})
		const options = await createBackboneOptions(base, 12)
		const recording = createRecordingForward(new KernelForward(pickKernelForwardOptions(options)))
		const backbone = new Backbone({ ...options, forward: recording.forward })
		onTestFinished(() => backbone.destroy())
		const slots: Array<string | undefined> = []
		const wrapped = createSlotRecordingBackbone(backbone, slots)
		expect(wrapped.architecture).toStrictEqual(backbone.architecture)
		expect(wrapped.digest).toBe(backbone.digest)
		expect(wrapped.strict).toBe(backbone.strict)
		expect(wrapped.limit).toBe(backbone.limit)
		const collected: number[] = []
		for await (const token of wrapped.generate([1, 2], { limit: 1, slot: 's0' }))
			collected.push(token)
		expect(slots).toStrictEqual(['s0'])
		expect(await observeAdaptCache(backbone, recording.commands, 'cold', 'adapt', 0)).toBe(
			'cleared',
		)
		const backboneCell = await runBackboneMatrixCell(
			'cold',
			'destroy',
			base,
			adapter,
			adapter,
			adapter,
		)
		expect(backboneCell.subject).toStrictEqual({ from: 'cold', event: 'destroy' })
		const chatBase = buildTinyChatBase()
		const providerCell = await runProviderMatrixCell(
			'template',
			'plain',
			chatBase,
			chatBase,
			chatBase,
			new Uint8Array(0),
			'',
		)
		expect(providerCell.subject).toStrictEqual({ mode: 'template', request: 'plain' })
	})

	it('renders bottleneck snapshots and updates only the marked ledger region', () => {
		const region = renderBottlenecks()
		expect(region).toContain('<!-- bottlenecks:begin -->')
		expect(region).toContain('<!-- bottlenecks:end -->')
		expect(region).toContain('0.0.32 median (spread)')
		expect(region).toContain('`calibration.first`')
		expect(resolveOutputPath([])).toBeUndefined()
		expect(resolveOutputPath(['--out', 'out.md'])).toBe('out.md')
		expect(resolveOutputPath(['--out=out.md'])).toBe('out.md')
		expect(() => resolveOutputPath(['--out'])).toThrow(/--out/)
		expect(() => resolveOutputPath(['--bad'])).toThrow(/Unsupported argument/)
		const updated = replaceBottleneckRegion(
			'before\n<!-- bottlenecks:begin -->\nstale\n<!-- bottlenecks:end -->\nafter\n',
			region,
		)
		expect(updated).toBe(`before\n${region}\nafter\n`)
		expect(() => replaceBottleneckRegion('missing markers', region)).toThrow(/markers/)
	})

	it('declares all 15 sorted TLA-ts cases matching the fixtures directory', () => {
		const names = TLA_CASES.map((entry) => entry.name)
		expect(names).toHaveLength(15)
		expect(names).toStrictEqual(
			[...names].toSorted((left, right) => left.localeCompare(right, 'en')),
		)
		expect(new Set(names).size).toBe(15)
		expect(
			readdirSync(TLA_FIXTURES_DIRECTORY).filter((file) => file.endsWith('.tla.ts')),
		).toHaveLength(15)
		for (const entry of TLA_CASES) {
			expect(entry.subjects.length).toBeGreaterThan(0)
			expect(entry.controls.length).toBeGreaterThan(0)
		}
	})
})
