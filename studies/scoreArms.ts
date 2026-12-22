// Scores every row of an evaluation manifest under each of its arms in one pinned Chromium page, a
// slice at a time, and appends one NDJSON record per step so the next slice resumes.
// `--reuse shared` lets each step keep the cache rows the step before it left; `--reuse cold` drops
// them first; `--reuse both` runs every shared step, then every cold one in a fresh page, and
// `--verdict` writes the comparison once both sides are complete.
// Run it under the device lane, once per slice, until it prints `"remaining":0`:
//   node studies/scoreArms.ts --manifest tmp/eval/manifest.json --out tmp/eval/run --reuse both \
//     --chunk 16 --budget 540 --verdict
import type {
	EvaluationManifest,
	EvaluationOpening,
	EvaluationPrompt,
	EvaluationReading,
	EvaluationRecord,
	EvaluationReuse,
	EvaluationStep,
	PageInput,
	SessionFile,
} from './evaluation/types.ts'
import { createTokenizer, computeMixers, readArchitecture, readGGUF } from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { EVALUATION_PROFILE, EVALUATION_SCHEMAS } from './evaluation/constants.ts'
import {
	buildVerdict,
	collectChunks,
	computeContextClass,
	computeRate,
	computeStepCost,
	planSteps,
	scanHeader,
	scanManifest,
} from './evaluation/helpers.ts'
import { EvaluationJournal } from './evaluation/journals/EvaluationJournal.ts'
import { parseManifest, parseRows } from './evaluation/parsers.ts'
import {
	digestFile,
	readOptions,
	readVerifiedFile,
	resolveEvaluationPath,
} from './evaluation/server/helpers.ts'
import { BrowserSession } from './evaluation/sessions/BrowserSession.ts'
import {
	isEvaluationOpening,
	isEvaluationReading,
	isEvaluationRecord,
} from './evaluation/validators.ts'

const WORKSPACE = resolve(import.meta.dirname, '..')

/** Encodes each row's prompt and refuses a row its context cannot hold. */
function readPrompts(
	manifest: EvaluationManifest,
	directory: string,
	encode: (text: string) => readonly number[],
): ReadonlyArray<{ readonly suite: string; readonly prompt: EvaluationPrompt }> {
	const entries = manifest.suites.flatMap((suite) =>
		parseRows(
			readVerifiedFile(resolveEvaluationPath(directory, suite), suite.sha256).toString('utf8'),
			suite.name,
		),
	)
	return entries.map(({ suite, row }) => {
		const tokens = row.tokens ?? encode(row.prompt ?? '')
		const limit = row.limit ?? manifest.limit
		if (tokens.length === 0 || tokens.length + limit > manifest.model.context) {
			throw new Error(
				`The row ${row.id} of ${suite} holds ${tokens.length} tokens and ${limit} to generate, past the ${manifest.model.context}-row context.`,
			)
		}
		return {
			suite,
			prompt: {
				suite,
				id: row.id,
				tokens,
				limit,
				...(row.schema === undefined ? {} : { schema: row.schema }),
			},
		}
	})
}

/** Plans one side's steps, chunk by chunk, so neighbors share their openings. */
function planSide(
	manifest: EvaluationManifest,
	prompts: ReadonlyArray<{ readonly suite: string; readonly prompt: EvaluationPrompt }>,
	size: number,
	reuse: EvaluationReuse,
): readonly EvaluationStep[] {
	const byName = new Map(
		prompts.map(({ prompt }) => [JSON.stringify([prompt.suite, prompt.id]), prompt]),
	)
	return collectChunks(
		prompts.map(({ suite, prompt }) => ({ suite, row: { id: prompt.id, tokens: prompt.tokens } })),
		size,
	).flatMap((chunk) =>
		planSteps(
			chunk.flatMap((entry) => {
				const prompt = byName.get(JSON.stringify([entry.suite, entry.row.id]))
				return prompt === undefined ? [] : [prompt]
			}),
			manifest.arms,
			reuse,
		),
	)
}

/** Joins a step's identity to its reading. */
function buildRecord(step: EvaluationStep, reading: EvaluationReading): EvaluationRecord {
	return {
		schema: EVALUATION_SCHEMAS.record,
		key: step.key,
		suite: step.prompt.suite,
		id: step.prompt.id,
		arm: step.arm.name,
		reuse: step.reuse,
		rows: step.prompt.tokens.length,
		context: computeContextClass(step.prompt.tokens.length + step.prompt.limit) ?? 0,
		...reading,
	}
}

const options = readOptions(process.argv.slice(2))
const manifestPath = resolve(options.get('manifest') ?? '')
const out = resolve(options.get('out') ?? '')
const reuse = options.get('reuse') ?? 'both'
const size = Number(options.get('chunk') ?? '16')
const deadline = Date.now() + 1000 * Number(options.get('budget') ?? '540')
if (options.get('manifest') === undefined || options.get('out') === undefined) {
	throw new Error('Pass --manifest and --out.')
}
if (reuse !== 'shared' && reuse !== 'cold' && reuse !== 'both') {
	throw new Error(`The reuse ${reuse} is not shared, cold, or both.`)
}
if (!Number.isInteger(size) || size < 1)
	throw new Error(`The chunk ${String(size)} is not a count.`)

const digest = await digestFile(manifestPath)
const manifest = parseManifest(readFileSync(manifestPath, 'utf8'))
const directory = dirname(manifestPath)
const refusals = scanManifest(manifest)
if (refusals.length > 0) throw new Error(refusals.join('\n'))
const modelPath = resolveEvaluationPath(directory, manifest.model)
const header = await readGGUF(await createFileSource(modelPath))
const mismatches = scanHeader(header, manifest.model)
if (mismatches.length > 0) throw new Error(mismatches.join('\n'))
const tokenizer = createTokenizer(header.metadata)
const hybrid = computeMixers(readArchitecture(header.metadata)).includes('delta')
const prompts = readPrompts(manifest, directory, (value) => tokenizer.encode(value))
const sides: readonly EvaluationReuse[] = reuse === 'both' ? ['shared', 'cold'] : [reuse]
const steps = sides.flatMap((side) => planSide(manifest, prompts, size, side))

const journal = new EvaluationJournal(join(out, 'records.ndjson'))
const kept = journal.read()
const opening: EvaluationOpening = {
	schema: EVALUATION_SCHEMAS.opening,
	manifest: digest,
	steps: steps.length,
	model: manifest.model.sha256,
	profile: EVALUATION_PROFILE,
}
const [first, ...rest] = kept
if (first === undefined) {
	journal.append(opening)
} else if (
	!isEvaluationOpening(first) ||
	first.manifest !== digest ||
	first.steps !== steps.length ||
	first.model !== opening.model
) {
	throw new Error(`The journal under ${out} belongs to another manifest, model, or reuse.`)
}
const records = rest.filter(isEvaluationRecord)
const done = new Set(records.map((record) => record.key))
const pending = steps.filter((step) => !done.has(step.key))
const files: readonly SessionFile[] = [
	{ name: 'model.gguf', path: modelPath, sha256: manifest.model.sha256 },
	...manifest.packs.map((pack) => ({
		name: `pack-${manifest.packs.indexOf(pack)}.gguf`,
		path: resolveEvaluationPath(directory, pack),
		sha256: pack.sha256,
	})),
]
const ran: EvaluationRecord[] = []
for (const side of sides) {
	const queue = pending.filter((step) => step.reuse === side)
	const [next] = queue
	// An earlier side that ran out of budget leaves its steps pending, so this side waits for a slice.
	if (next === undefined || ran.length < pending.indexOf(next)) continue
	const session = new BrowserSession(WORKSPACE)
	try {
		const { origin, browser } = await session.start(files)
		const input: PageInput = {
			url: `${origin}/model.gguf`,
			sha256: manifest.model.sha256,
			context: manifest.model.context,
			prefixes: hybrid && side === 'shared' ? 1 : 0,
			packs: manifest.packs.map((pack, index) => ({
				label: pack.label,
				url: `${origin}/pack-${index}.gguf`,
				sha256: pack.sha256,
			})),
		}
		console.log(JSON.stringify({ side, browser, loaded: await session.call('load', input) }))
		for (const [index, step] of queue.entries()) {
			const rate = computeRate([...records, ...ran])
			if (Date.now() + computeStepCost(step, rate, index > 0) > deadline) break
			const reading = await session.call('step', step)
			if (!isEvaluationReading(reading)) throw new Error(`The step ${step.key} read no reading.`)
			const record = buildRecord(step, reading)
			journal.append(record)
			ran.push(record)
		}
	} finally {
		await session.destroy()
	}
}

const all = [...records, ...ran]
const remaining = steps.length - all.length
const shared = steps.filter((step) => step.reuse === 'shared').length
if (options.get('verdict') === 'true' && remaining === 0 && reuse === 'both') {
	writeFileSync(
		join(out, 'verdict.json'),
		`${JSON.stringify(buildVerdict(digest, all, shared), null, '\t')}\n`,
	)
}
console.log(JSON.stringify({ manifest: digest, steps: steps.length, ran: ran.length, remaining }))
