import {
	// These exports remain available to proofs emitted by earlier scaffold releases.
	buildDistributionCases,
	checkDistributionBrowser,
	createDistributionSuite,
} from './setupDistribution.js'
import { createBackbone, createSerialExecutor, MemorySource } from '@src/core'
import { createScratch } from '@orkestrel/test/server'
import { spawnSync } from 'node:child_process'
import { readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { afterAll, beforeAll, describe, expect, it, onTestFinished } from 'vitest'
import { DISTRIBUTION_ROOT } from './setupDistribution.js'
import { buildTinyBase, buildTinyChatBase } from './setup.js'
import { FORWARD_DRIVERS, readInstalledForward } from './setupServer.js'

const DISTRIBUTION_SUITE = createDistributionSuite()

describe('built entry under the module compile cache', () => {
	// Proves `BatchScheduler` and `Backbone` (a static private method on either fails a filled cache); only runs `SchemaMask` and `InferProvider` (71 and 72 private names, under the failing size (73 private names)); `GraphicsForward` needs a GPU, undriven.
	it('answers the same from a cold cache and from a filled one', { timeout: 120_000 }, () => {
		const scratch = createScratch({ prefix: 'infer-compiled-' })
		onTestFinished(() => scratch.destroy())
		const root = scratch.path
		const cache = join(root, 'cache')
		const driver = join(root, 'drive.mjs')
		const base = join(root, 'chat.gguf')
		const entry = pathToFileURL(join(DISTRIBUTION_ROOT, 'dist/src/core/index.js')).href
		// The dependencies load before the cache is on, so only this package's entry is cached:
		// the installed contract fails to load from the cache on its own classes.
		const dependencies = [
			'agent',
			'codec',
			'contract',
			'emitter',
			'image',
			'pdf',
			'pool',
			'template',
			'timeout',
			'wgsl',
		].map(
			(name) =>
				pathToFileURL(
					join(DISTRIBUTION_ROOT, 'node_modules/@orkestrel', name, 'dist/src/core/index.js'),
				).href,
		)
		writeFileSync(base, buildTinyChatBase())
		writeFileSync(
			driver,
			`import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { enableCompileCache } from 'node:module'
await Promise.all(${JSON.stringify(dependencies)}.map((url) => import(url)))
enableCompileCache(process.argv[2])
const infer = await import(${JSON.stringify(entry)})
const executor = infer.createSerialExecutor()
let forward
const backbone = await infer.createBackbone(new infer.MemorySource(readFileSync(process.argv[3])), {
	executor,
	strict: true,
	limit: 128,
	forward: (setup) => {
		forward = infer.createKernelForward({ ...setup, executor })
		return forward
	},
})
const { tokenizer, architecture, digest } = backbone
const mask = infer.createSchemaMask({
	grammar: infer.compileSchemaGrammar({
		type: 'object',
		properties: {
			label: { type: 'string', minLength: 1, maxLength: 12 },
			score: { type: 'number' },
			verdict: { enum: ['met', 'unmet'] },
		},
		required: ['label', 'score', 'verdict'],
		additionalProperties: false,
	}),
	tokenizer,
})
let state = mask.clear()
assert.equal(mask.accepts(state), false, 'the mask accepts an empty document')
const trace = []
const observe = () => {
	const logits = new Float32Array(architecture.vocabulary)
	mask.mask(state, logits)
	trace.push([Array.from(logits, (logit) => logit === 0), mask.force(state), mask.accepts(state)])
}
observe()
const text = '{ "label" : "a\\\\u00e9 é€" , "score" : 12.5 , "verdict" : "met" }'
for (const token of tokenizer.encode(text, { special: false })) {
	state = mask.advance(state, token)
	observe()
}
const scheduler = infer.createBatchScheduler({
	forward,
	tokenizer,
	architecture,
	digest,
	limit: 128,
})
// A penalty keeps the draw on full logits, so the scheduler applies the mask to them itself.
const provider = infer.createInferProvider({
	backbone: scheduler,
	sampler: { temperature: 0, repeat: 1.1 },
	limit: 96,
	stop: ['zzzz'],
})
const messages = [{ id: 'question', role: 'user', content: 'hi' }]
const signal = new AbortController().signal
const free = await provider.generate(messages, signal)
const bound = await provider.generate(messages, signal, undefined, {
	schema: {
		type: 'object',
		properties: { verdict: { enum: ['met', 'unmet'] } },
		required: ['verdict'],
		additionalProperties: false,
	},
})
await scheduler.destroy()
await backbone.destroy()
await executor.destroy()
assert.equal(state.accepted, true, 'the mask refuses the complete document')
assert.ok(
	['met', 'unmet'].includes(JSON.parse(bound.content).verdict),
	'the schema-bound generation names no verdict',
)
const answers = [state.accepted, trace, free, bound]
process.stdout.write(createHash('sha256').update(JSON.stringify(answers)).digest('hex'))
`,
		)
		// An inherited cache setting would cache the dependencies too.
		const options = {
			cwd: root,
			encoding: 'utf8',
			// A caller that disables the cache would leave the directory unfilled.
			env: { ...process.env, NODE_COMPILE_CACHE: undefined, NODE_DISABLE_COMPILE_CACHE: undefined },
			windowsHide: true,
			// `spawnSync` blocks the worker, so only this stops a hung child.
			timeout: 30_000,
		} as const
		const first = spawnSync(process.execPath, [driver, cache, base], options)
		const filled = readdirSync(cache, { recursive: true, withFileTypes: true }).filter((dirent) =>
			dirent.isFile(),
		).length
		const runs = [
			first,
			spawnSync(process.execPath, [driver, cache, base], options),
			spawnSync(process.execPath, [driver, cache, base], options),
		]
		expect(
			runs.map((child) => ({ status: child.status, signal: child.signal, error: child.stderr })),
		).toStrictEqual(runs.map(() => ({ status: 0, signal: null, error: '' })))
		expect(filled).toBeGreaterThan(0)
		expect(runs.map((child) => child.stdout)).toStrictEqual(runs.map(() => first.stdout))
		expect(first.stdout).toMatch(/^[0-9a-f]{64}$/u)
	})
})

describe('installed package consumer', () => {
	const cases = buildDistributionCases(DISTRIBUTION_SUITE).map((row) => [row.label, row] as const)

	beforeAll(() => DISTRIBUTION_SUITE.start())

	afterAll(() => DISTRIBUTION_SUITE.destroy())

	it.for(cases)('proves the package %s', async ([, row], context) => {
		const observation = await row.observe(context)
		expect(observation.actual).toStrictEqual(observation.expected)
	})
	it('publishes what it declares to a real browser [requires a browser]', async (context) => {
		expect(await checkDistributionBrowser(DISTRIBUTION_SUITE.read(context), context)).toStrictEqual(
			[],
		)
	})
	it("runs a thread forward at its default address from the installed import and require entries to a serial backbone's bits", async (context) => {
		const stage = DISTRIBUTION_SUITE.read(context)
		const base = buildTinyBase()
		const state = [263, 0, 5]
		const serial = await createBackbone(new MemorySource(base), {
			executor: createSerialExecutor(),
			strict: true,
			limit: 16,
		})
		const logits = await serial.predict(state)
		await serial.destroy()
		const bits = Array.from(new Uint32Array(logits.buffer))
		expect(
			FORWARD_DRIVERS.map((driver) => readInstalledForward(stage.consumer, driver, base, state)),
		).toStrictEqual(FORWARD_DRIVERS.map(() => ({ exit: 0, bits, error: '' })))
	})
})
