// Rehearses ROADMAP.md item 31 (Doeblin-Thorisson Maximal Coupling in Drafter / Backbone.#walk
// at T > 0) over 50,000 synthetic draws plus a broken-residual control, and verifies real
// Qwen3.5-0.8B T = 0.8 latency against undrafted generation when invoked with --live --solo.
// Run offline micro-probe: node studies/generators/rehearseCoupling.ts
// Run live solo check:     node studies/generators/rehearseCoupling.ts --live --out tmp/units/s6b-coupling-rehearsal.json
import { seededRandom } from '@orkestrel/contract'
import { computeHostBusy, readHostLoad } from '@orkestrel/test/server'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const SYNTHETIC_DRAWS = 50_000
const TV_BOUND = 0.01
const ACCEPTANCE_TOLERANCE = 0.015
const FIRST_BAND = Object.freeze({ low: 0.8, high: 1.25 })
const LIVE_WORKERS = 15
const LIVE_LIMIT = 512
const LIVE_DECODE = 48
const LIVE_ROUNDS = 5
const LIVE_COUNT = 2
const LIVE_TEMPERATURE = 0.8
const LIVE_TOP_K = 40
const LIVE_TOP_P = 0.9
const LIVE_PROMPTS: ReadonlyArray<{ readonly name: string; readonly question: string }> =
	Object.freeze([
		Object.freeze({ name: 'moon', question: 'Write three facts about the moon.' }),
		Object.freeze({ name: 'week', question: 'List the days of the week in order.' }),
		Object.freeze({ name: 'product', question: 'What is 12 times 12? Answer in one sentence.' }),
	])

interface RegimeSummary {
	readonly name: string
	readonly tvExact: number
	readonly tvEmpirical: number
	readonly tvControl: number
	readonly theoreticalAcceptance: number
	readonly empiricalAcceptance: number
	readonly uncoupledAcceptance: number
	readonly ok: boolean
}

function normalizeDistribution(weights: readonly number[]): Float64Array {
	const total = weights.reduce((sum, item) => sum + item, 0)
	return Float64Array.from(weights, (item) => item / total)
}

function drawFromDistribution(probabilities: Float64Array, value: number): number {
	const target = value * probabilities.reduce((sum, item) => sum + item, 0)
	let running = 0
	for (let index = 0; index < probabilities.length; index += 1) {
		running += probabilities[index] ?? 0
		if (running > target) return index
	}
	return probabilities.length - 1
}

function computeTvDistance(left: Float64Array, right: Float64Array): number {
	let sum = 0
	for (let index = 0; index < left.length; index += 1) {
		sum += Math.abs((left[index] ?? 0) - (right[index] ?? 0))
	}
	return 0.5 * sum
}

function computeMedian(values: readonly number[]): number {
	const sorted = values.toSorted((left, right) => left - right)
	const middle = sorted.length >> 1
	const low = sorted[middle - 1] ?? Number.NaN
	const high = sorted[middle] ?? Number.NaN
	return sorted.length % 2 === 1 ? high : (low + high) / 2
}

function runSyntheticRegime(
	name: string,
	target: Float64Array,
	proposal: Float64Array,
	seed: number,
): RegimeSummary {
	const rand = seededRandom(seed)
	const residualWeights = Float64Array.from(target, (p, index) =>
		Math.max(0, p - (proposal[index] ?? 0)),
	)
	const residualTotal = residualWeights.reduce((sum, item) => sum + item, 0)
	const residual = Float64Array.from(residualWeights, (item) =>
		residualTotal > 0 ? item / residualTotal : 0,
	)

	const counts = new Float64Array(target.length)
	const controlCounts = new Float64Array(target.length)
	let accepted = 0
	let uncoupledMatches = 0

	for (let draw = 0; draw < SYNTHETIC_DRAWS; draw += 1) {
		const drafted = drawFromDistribution(proposal, rand())
		const p = target[drafted] ?? 0
		const q = proposal[drafted] ?? 0
		const u = rand()
		if (q > 0 && u * q < p) {
			counts[drafted] = (counts[drafted] ?? 0) + 1
			controlCounts[drafted] = (controlCounts[drafted] ?? 0) + 1
			accepted += 1
		} else {
			const uRes = rand()
			const fixed = drawFromDistribution(residual, uRes)
			counts[fixed] = (counts[fixed] ?? 0) + 1
			// Negative control: resample raw target `p` instead of normalized excess `max(0, p - q)`.
			const broken = drawFromDistribution(target, uRes)
			controlCounts[broken] = (controlCounts[broken] ?? 0) + 1
		}
		const independent = drawFromDistribution(target, rand())
		if (independent === drafted) uncoupledMatches += 1
	}

	const empirical = Float64Array.from(counts, (c) => c / SYNTHETIC_DRAWS)
	const controlEmpirical = Float64Array.from(controlCounts, (c) => c / SYNTHETIC_DRAWS)
	const tvExact = computeTvDistance(target, proposal)
	const tvEmpirical = computeTvDistance(empirical, target)
	const tvControl = computeTvDistance(controlEmpirical, target)
	const theoreticalAcceptance = 1 - tvExact
	const empiricalAcceptance = accepted / SYNTHETIC_DRAWS
	const uncoupledAcceptance = uncoupledMatches / SYNTHETIC_DRAWS

	const ok =
		tvEmpirical <= TV_BOUND &&
		Math.abs(empiricalAcceptance - theoreticalAcceptance) <= ACCEPTANCE_TOLERANCE &&
		empiricalAcceptance > uncoupledAcceptance * 1.25 &&
		tvControl > TV_BOUND

	return {
		name,
		tvExact: Number(tvExact.toFixed(4)),
		tvEmpirical: Number(tvEmpirical.toFixed(5)),
		tvControl: Number(tvControl.toFixed(5)),
		theoreticalAcceptance: Number(theoreticalAcceptance.toFixed(4)),
		empiricalAcceptance: Number(empiricalAcceptance.toFixed(4)),
		uncoupledAcceptance: Number(uncoupledAcceptance.toFixed(4)),
		ok,
	}
}

function runSyntheticProbe(): { readonly regimes: readonly RegimeSummary[]; readonly ok: boolean } {
	const peaked = runSyntheticRegime(
		'peaked',
		normalizeDistribution([0.45, 0.3, 0.15, 0.06, 0.04]),
		normalizeDistribution([0.5, 0.25, 0.12, 0.08, 0.05]),
		2026_06_31,
	)
	const disjoint = runSyntheticRegime(
		'shifted',
		normalizeDistribution([0.32, 0.28, 0.2, 0.12, 0.08]),
		normalizeDistribution([0.14, 0.34, 0.26, 0.18, 0.08]),
		2026_06_32,
	)
	const regimes = [peaked, disjoint]
	return { regimes, ok: regimes.every((regime) => regime.ok) }
}

async function collectDraftGeneration(
	generator: AsyncGenerator<
		number,
		{ readonly drafter?: { readonly accepted: number; readonly generated: number } }
	>,
): Promise<{
	readonly tokens: readonly number[]
	readonly accepted: number
	readonly generated: number
}> {
	const tokens: number[] = []
	for (;;) {
		const step = await generator.next()
		if (step.done) {
			return {
				tokens,
				accepted: step.value.drafter?.accepted ?? 0,
				generated: step.value.drafter?.generated ?? 0,
			}
		}
		tokens.push(step.value)
	}
}

async function runLiveCheck(): Promise<{
	readonly busy: number
	readonly free: number
	readonly prompts: ReadonlyArray<{
		readonly name: string
		readonly plainMedianMs: number
		readonly againMedianMs: number
		readonly coupledMedianMs: number
		readonly identicalRatioMedian: number
		readonly coupledOverPlainMedian: number
		readonly acceptanceRate: number
		readonly tokensEqualZeroTempCheck: boolean
	}>
	readonly overallRatioMedian: number
	readonly calibrationInBand: boolean
	readonly passesLatencyGate: boolean
	readonly ok: boolean
}> {
	const modelPath = resolve('tmp', 'ref', 'qwen35', 'model.gguf')
	const draftPath = resolve('tmp', 'ref', 'qwen35', 'draft.gguf')
	if (!existsSync(modelPath) || !existsSync(draftPath)) {
		throw new Error(`Missing Qwen3.5 reference files at ${modelPath} or ${draftPath}`)
	}
	const infer = await import('@orkestrel/infer')
	const server = await import('@orkestrel/infer/server')
	const format = infer.createQwen35Format()
	const before = readHostLoad()
	const backbone = await infer.createBackbone(await server.createFileSource(modelPath), {
		executor: infer.createThreadExecutor(server.createNodeThreadHost({ size: LIVE_WORKERS })),
		strict: false,
		limit: LIVE_LIMIT,
	})
	try {
		const drafter = await infer.createDrafter(await server.createFileSource(draftPath), {
			backbone,
			executor: infer.createThreadExecutor(server.createNodeThreadHost({ size: LIVE_WORKERS })),
			count: LIVE_COUNT,
		})
		try {
			const arms = [
				{ arm: 'plain', draft: false },
				{ arm: 'again', draft: false },
				{ arm: 'coupled', draft: true },
			] as const
			const rows: Array<{
				readonly prompt: string
				readonly arm: string
				readonly round: number
				readonly totalMs: number
				readonly accepted: number
				readonly generated: number
				readonly tokens: readonly number[]
			}> = []

			for (let round = 0; round <= LIVE_ROUNDS; round += 1) {
				const order = round % 2 === 0 ? arms : arms.toReversed()
				for (const entry of LIVE_PROMPTS) {
					const rendered = format.render([{ id: 'u1', role: 'user', content: entry.question }], {})
					const prompt = Array.from(backbone.tokenizer.encode(rendered))
					const seed = 700 + round
					for (const { arm, draft } of order) {
						// Clear delta cache cleanly before every timed arm with an unrelated 1-token forward.
						await backbone.predict([prompt[0] === 1 ? 2 : 1])
						const sampler = infer.createSampler({
							temperature: LIVE_TEMPERATURE,
							topK: LIVE_TOP_K,
							topP: LIVE_TOP_P,
							seed,
						})
						const started = performance.now()
						const summary = await collectDraftGeneration(
							backbone.generate(prompt, {
								limit: LIVE_DECODE,
								sampler,
								...(draft ? { drafter } : {}),
							}),
						)
						const elapsed = performance.now() - started
						rows.push({
							prompt: entry.name,
							arm,
							round,
							totalMs: elapsed,
							accepted: summary.accepted,
							generated: summary.generated,
							tokens: summary.tokens,
						})
					}
				}
			}

			// Verify greedy T=0 drafted matches greedy plain bit-for-bit on prompt 0.
			const checkPrompt = Array.from(
				backbone.tokenizer.encode(
					format.render([{ id: 'u0', role: 'user', content: LIVE_PROMPTS[0]?.question ?? '' }], {}),
				),
			)
			const plainZero: number[] = []
			for await (const token of backbone.generate(checkPrompt, { limit: 16 })) {
				plainZero.push(token)
			}
			const draftedZero: number[] = []
			for await (const token of backbone.generate(checkPrompt, { limit: 16, drafter })) {
				draftedZero.push(token)
			}
			const tokensEqualZeroTempCheck =
				plainZero.length === draftedZero.length &&
				plainZero.every((token, index) => token === draftedZero[index])

			const after = readHostLoad()
			const promptSummaries = LIVE_PROMPTS.map(({ name }) => {
				const own = rows.filter((row) => row.prompt === name && row.round > 0)
				const plainMs = own.filter((r) => r.arm === 'plain').map((r) => r.totalMs)
				const againMs = own.filter((r) => r.arm === 'again').map((r) => r.totalMs)
				const coupledRows = own.filter((r) => r.arm === 'coupled')
				const coupledMs = coupledRows.map((r) => r.totalMs)
				const identicalRatios = plainMs.map((ms, idx) => (againMs[idx] ?? ms) / ms)
				const coupledRatios = plainMs.map((ms, idx) => (coupledMs[idx] ?? ms) / ms)
				const acceptedSum = coupledRows.reduce((s, r) => s + r.accepted, 0)
				const generatedSum = coupledRows.reduce((s, r) => s + r.generated, 0)
				return {
					name,
					plainMedianMs: Number(computeMedian(plainMs).toFixed(2)),
					againMedianMs: Number(computeMedian(againMs).toFixed(2)),
					coupledMedianMs: Number(computeMedian(coupledMs).toFixed(2)),
					identicalRatioMedian: Number(computeMedian(identicalRatios).toFixed(4)),
					coupledOverPlainMedian: Number(computeMedian(coupledRatios).toFixed(4)),
					acceptanceRate: Number((acceptedSum / Math.max(1, generatedSum)).toFixed(4)),
					tokensEqualZeroTempCheck,
				}
			})
			const overallRatioMedian = Number(
				computeMedian(promptSummaries.map((p) => p.coupledOverPlainMedian)).toFixed(4),
			)
			const calibrationInBand = promptSummaries.every(
				(p) =>
					p.identicalRatioMedian >= FIRST_BAND.low && p.identicalRatioMedian <= FIRST_BAND.high,
			)
			const passesLatencyGate = overallRatioMedian <= FIRST_BAND.high
			return {
				busy: Number(computeHostBusy(before, after).toFixed(4)),
				free: after.free,
				prompts: promptSummaries,
				overallRatioMedian,
				calibrationInBand,
				passesLatencyGate,
				ok: tokensEqualZeroTempCheck && calibrationInBand && passesLatencyGate,
			}
		} finally {
			await drafter.destroy()
		}
	} finally {
		await backbone.destroy()
	}
}

async function main(): Promise<void> {
	const { values } = parseArgs({
		options: {
			live: { type: 'boolean', default: false },
			out: { type: 'string' },
		},
	})
	const synthetic = runSyntheticProbe()
	const live = values.live ? await runLiveCheck() : undefined
	const report = {
		synthetic,
		...(live === undefined ? {} : { live }),
		ok: synthetic.ok && (live === undefined || live.ok),
	}
	if (values.out !== undefined) {
		const target = resolve(values.out)
		mkdirSync(dirname(target), { recursive: true })
		writeFileSync(target, `${JSON.stringify(report, null, '\t')}\n`)
	}
	console.info(JSON.stringify(report, null, '\t'))
	if (!report.ok) {
		process.exitCode = 1
	}
}

void main()
