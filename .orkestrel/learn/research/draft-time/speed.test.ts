// Claim 6's timing probe (unit s1-draft-time): greedy generation on Qwen3.5-0.8B in the fast mode,
// with the draft block at 2 and without it, over the three prompts of unit s1-draft's observation.
// Round 0 is the warm run of each arm; rounds 1 to `PROBE_ROUNDS` (3 unless set) are timed. Each
// round runs every prompt, the run without the draft and then the run with it, so another prompt sits
// between two drafted runs of one prompt and the drafter's cache cannot hand a run its own prompt rows.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, statSync, writeFileSync } from 'node:fs'
import { cpus, freemem, totalmem } from 'node:os'
import { createBackbone, createDrafter, createThreadExecutor } from '@src/core'
import { FileSource, NodeThreadHost } from '@src/server'
import { expect, it } from 'vitest'
import { collectDrafterGeneration } from '../../../tests/setup.js'

const FOLDER = 'tmp/probes/s1-draft-time'
const MODEL = 'tmp/ref/qwen35/model.gguf'
const DRAFT = 'tmp/ref/qwen35/draft.gguf'
const WORKERS = 15
const LIMIT = 256
const COUNT = 2
const CAP = 48
const ROUNDS = Number(process.env.PROBE_ROUNDS ?? 3)
const PROMPTS = [
	{
		name: 'three facts about the moon',
		text: '<|im_start|>user\nWrite three facts about the moon.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: 'days of the week',
		text: '<|im_start|>user\nList the days of the week in order.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
	{
		name: '12 times 12',
		text: '<|im_start|>user\nWhat is 12 times 12? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	},
]

interface Run {
	readonly prompt: string
	readonly round: number
	readonly drafting: boolean
	readonly ms: number
	readonly tokens: readonly number[]
	readonly reason: string
	readonly accepted?: number
	readonly generated?: number
}

function matchesTokens(left: readonly number[], right: readonly number[]): boolean {
	return left.length === right.length && left.every((token, index) => token === right[index])
}

function computeMedian(values: readonly number[]): number {
	const sorted = values.toSorted((left, right) => left - right)
	const middle = Math.floor(sorted.length / 2)
	const upper = sorted[middle] ?? Number.NaN
	return sorted.length % 2 === 1 ? upper : ((sorted[middle - 1] ?? Number.NaN) + upper) / 2
}

// Reads the host's load beside the timed runs: free memory and the node and console processes.
function readHost() {
	const rows = execFileSync('tasklist', ['/FO', 'CSV', '/NH'], { encoding: 'utf8' }).split('\n')
	return {
		freeBytes: freemem(),
		totalBytes: totalmem(),
		processors: cpus().length,
		processes: rows.filter((row) => row.startsWith('"')).length,
		node: rows.filter((row) => row.startsWith('"node.exe"')).length,
		conhost: rows.filter((row) => row.startsWith('"conhost.exe"')).length,
	}
}

it('reads the draft speed on Qwen3.5-0.8B in the fast mode', { timeout: 170_000 }, async () => {
	expect(Number.isInteger(ROUNDS) && ROUNDS > 0).toBe(true)
	const started = performance.now()
	const before = readHost()
	const backbone = await createBackbone(new FileSource(MODEL, { size: statSync(MODEL).size }), {
		executor: createThreadExecutor(new NodeThreadHost({ size: WORKERS })),
		strict: false,
		limit: LIMIT,
	})
	const runs: Run[] = []
	const lengths: number[] = []
	let loaded = 0
	try {
		const drafter = await createDrafter(new FileSource(DRAFT, { size: statSync(DRAFT).size }), {
			backbone,
			executor: createThreadExecutor(new NodeThreadHost({ size: WORKERS })),
			count: COUNT,
		})
		loaded = performance.now() - started
		try {
			const encoded = PROMPTS.map((entry) => ({
				name: entry.name,
				tokens: backbone.tokenizer.encode(entry.text),
			}))
			lengths.push(...encoded.map((entry) => entry.tokens.length))
			for (let round = 0; round <= ROUNDS; round += 1) {
				for (const prompt of encoded) {
					for (const drafting of [false, true]) {
						const options = drafting ? { limit: CAP, drafter } : { limit: CAP }
						const start = performance.now()
						const [tokens, result] = await collectDrafterGeneration(
							backbone.generate(prompt.tokens, options),
						)
						const ms = performance.now() - start
						runs.push({
							prompt: prompt.name,
							round,
							drafting,
							ms,
							tokens,
							reason: result.reason,
							...result.drafter,
						})
					}
				}
			}
		} finally {
			await drafter.destroy()
		}
	} finally {
		await backbone.destroy()
	}
	const readings = PROMPTS.map((entry, index) => {
		const own = runs.filter((run) => run.prompt === entry.name)
		const reference = own.find((run) => !run.drafting && run.round === 0)
		const timed = own.filter((run) => run.round > 0)
		const plain = timed.filter((run) => !run.drafting)
		const drafted = timed.filter((run) => run.drafting)
		const tokens = reference?.tokens ?? []
		const plainMs = computeMedian(plain.map((run) => run.ms))
		const draftMs = computeMedian(drafted.map((run) => run.ms))
		return {
			prompt: entry.name,
			promptTokens: lengths[index],
			tokens: tokens.length,
			reason: reference?.reason,
			equal: own.every(
				(run) => matchesTokens(run.tokens, tokens) && run.reason === reference?.reason,
			),
			compared: own.length,
			plain: { ms: plain.map((run) => run.ms), medianMs: plainMs, rate: (1000 * tokens.length) / plainMs },
			draft: { ms: drafted.map((run) => run.ms), medianMs: draftMs, rate: (1000 * tokens.length) / draftMs },
			acceptance: own
				.filter((run) => run.drafting)
				.map((run) => ({ round: run.round, accepted: run.accepted, generated: run.generated })),
			timeRatio: draftMs / plainMs,
			rateRatio: plainMs / draftMs,
		}
	})
	// The controls for the equality check: one changed token, and another prompt's tokens.
	const [first, second] = readings.map(
		(reading) =>
			runs.find((run) => run.prompt === reading.prompt && run.drafting && run.round === 0)?.tokens ??
			[],
	)
	const controls = {
		changed: matchesTokens(first ?? [], (first ?? []).with(-1, (first?.at(-1) ?? 0) + 1)),
		other: matchesTokens(first ?? [], second ?? []),
	}
	const report = {
		rounds: ROUNDS,
		settings: { workers: WORKERS, limit: LIMIT, count: COUNT, cap: CAP, strict: false },
		probe: createHash('sha256').update(readFileSync(`${FOLDER}/speed.test.ts`)).digest('hex'),
		host: { before, after: readHost() },
		loadMs: loaded,
		totalMs: performance.now() - started,
		controls,
		readings,
		runs,
	}
	writeFileSync(`${FOLDER}/speed-${ROUNDS}.json`, `${JSON.stringify(report, null, '\t')}\n`)
	console.info(
		JSON.stringify({ rounds: ROUNDS, loadMs: loaded, totalMs: report.totalMs, controls, host: report.host }),
	)
	for (const reading of readings) console.info(JSON.stringify(reading))
	expect(controls).toEqual({ changed: false, other: false })
	expect(runs).toHaveLength(2 * PROMPTS.length * (ROUNDS + 1))
	expect(readings.map((reading) => reading.tokens > 0)).toEqual(PROMPTS.map(() => true))
	expect(runs.filter((run) => run.drafting !== ((run.generated ?? 0) > 0))).toEqual([])
	expect(readings.map((reading) => [reading.prompt, reading.equal])).toEqual(
		PROMPTS.map((entry) => [entry.name, true]),
	)
})
