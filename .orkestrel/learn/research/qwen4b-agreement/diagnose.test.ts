// The A2 diagnostic on the one decisive miss: `qwen4b-012` at positions 0 to 3 of Ollama's
// continuation, on Ollama's `qwen3.5:4b-q4_K_M` file, in the strict and the fast kernel modes on 15
// Node workers. At each position it writes learn's own log-probabilities (log-softmax over the whole
// vocabulary) for Ollama's listed tokens and learn's top five, and learn's top-two separation. The
// outcomes it classifies by are fixed in tmp/units/s1-agree4b-report-3.md before the first run:
//   control  each load reads the blob in its mode; learn's pick equals Ollama's token at positions 0,
//            1, and 3 in both modes; the strict picks at positions 0 to 3 equal the pinned clean rows
//   near     the control holds, and the modes' picks at position 2 differ, or each mode's top two sit
//            under STUDY_AGREEMENT_MARGIN
//   wrong    the control holds, and both modes pick one token other than Ollama's, each with its top
//            two at least STUDY_AGREEMENT_MARGIN apart
//   neither  anything else
// It imports no tests/ module, so a writer editing tests/setupStudy.ts beside it changes nothing it
// reads. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-agree4b/diagnose.test.ts
import type { StudyAgreementReading } from '../../../studies/generation/index.ts'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { parseStudyProfile } from '@orkestrel/study'
import { expect, it } from 'vitest'
import { computeTopK, createBackbone, createThreadExecutor } from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import {
	STUDY_AGREEMENT_MARGIN,
	buildStudyAgreementVocabulary,
	computeStudyAgreementMargin,
	isStudyAgreementReading,
	mapStudyAgreementTokens,
	parseStudyAgreementReplay,
	readStudyAgreementClean,
	readStudyGenerationSettings,
	renderStudyAgreementKey,
} from '../../../studies/generation/index.ts'

const ROOT = process.cwd()
const HOME = join(ROOT, 'tmp', 'probes', 's1-agree4b')
const MODEL = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
const REPLAY = join(ROOT, 'tests', 'service', 'fixtures', 'qwen4b.json')
const ROWS = join(ROOT, 'tests', 'service', 'fixtures', 'qwen4bRows.json')
const PROFILE = join(ROOT, 'studies', 'generation', 'profiles', 'qwen4b.json')
const REPLAY_DIGEST = '08af09a5db4eb28725fa380a4b90691b83369340abe16ee22b222d28b4bab326'
const BLOB = 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50'
const SCENARIO = 'qwen4b-012'
const POSITIONS = [0, 1, 2, 3]
const MISS = 2
const MODES = [true, false]

function readHeldRow(): StudyAgreementReading {
	const value = parseJSON(readFileSync(ROWS, 'utf8'))
	if (!isRecord(value) || !isRecord(value.clean) || !isArray(value.clean.readings))
		throw new Error('The rows file holds no clean readings')
	const pair = value.clean.readings.find((entry) => isArray(entry) && entry[0] === SCENARIO)
	if (!isArray(pair) || !isStudyAgreementReading(pair[1]))
		throw new Error(`The rows file holds no read of ${SCENARIO}`)
	return pair[1]
}

// The natural log of the sum of the exponentials of every logit, so a logit less it is that token's
// log-probability over the whole vocabulary.
function computeLogTotal(logits: Float32Array): number {
	const peak = logits.reduce((most, logit) => Math.max(most, logit), Number.NEGATIVE_INFINITY)
	return peak + Math.log(logits.reduce((sum, logit) => sum + Math.exp(logit - peak), 0))
}

it('reads learn’s log-probabilities at the missed position in both modes', { timeout: 290_000 }, async () => {
	const began = performance.now()
	const text = readFileSync(REPLAY, 'utf8')
	expect(createHash('sha256').update(text).digest('hex')).toBe(REPLAY_DIGEST)
	const replay = parseStudyAgreementReplay(text)
	const continuation = replay?.recording.continuations.get(SCENARIO)
	const prompt = replay?.recording.prompts.get(SCENARIO)
	if (continuation === undefined || prompt === undefined) throw new Error(`${SCENARIO} is not in the replay`)
	const entries = readStudyAgreementClean(continuation)
	const held = readHeldRow()
	const profile = parseStudyProfile(parseJSON(readFileSync(PROFILE, 'utf8')))
	const settings = readStudyGenerationSettings(profile)
	console.log(JSON.stringify({ scenario: SCENARIO, margin: STUDY_AGREEMENT_MARGIN, limit: settings.limit, freeGiB: Math.round(freemem() / 2 ** 30) }))

	const arms = []
	for (const strict of MODES) {
		const loading = performance.now()
		const source = await createFileSource(MODEL)
		const backbone = await createBackbone(source, {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			strict,
			limit: settings.limit,
		})
		try {
			const loaded = performance.now()
			expect(backbone.digest).toBe(BLOB)
			expect(backbone.strict).toBe(strict)
			const tokens = backbone.tokenizer.encode(prompt)
			expect(tokens).toHaveLength(continuation.prompt)
			const vocabulary = buildStudyAgreementVocabulary(backbone.tokenizer, backbone.architecture.vocabulary)
			const ids = mapStudyAgreementTokens(entries, vocabulary)
			const positions = []
			for (const position of POSITIONS) {
				const started = performance.now()
				const logits = await backbone.predict([...tokens, ...ids.slice(0, position)])
				const milliseconds = performance.now() - started
				expect(logits.every((logit) => Number.isFinite(logit))).toBe(true)
				const total = computeLogTotal(logits)
				const describeToken = (id: number) => ({
					id,
					text: backbone.tokenizer.decode([id]),
					bytes: renderStudyAgreementKey(backbone.tokenizer.bytes(id)),
					logit: logits[id] ?? Number.NaN,
					logprob: (logits[id] ?? Number.NaN) - total,
					rank: 1 + logits.reduce((count, logit) => count + (logit > (logits[id] ?? Number.NaN) ? 1 : 0), 0),
				})
				const top = [...computeTopK(logits, 5)].map(describeToken)
				const entry = entries[position]
				const token = ids[position]
				if (entry === undefined || token === undefined) throw new Error(`No entry at ${position}`)
				const listed = entry.top.map((choice) => ({
					bytes: renderStudyAgreementKey(choice.bytes),
					ollama: choice.logprob,
					learn: (vocabulary.get(renderStudyAgreementKey(choice.bytes)) ?? []).map(describeToken),
				}))
				const [first, second] = top
				if (first === undefined || second === undefined) throw new Error('Learn ranked fewer than two tokens')
				positions.push({
					position,
					milliseconds,
					ollama: { token, margin: computeStudyAgreementMargin(entry) },
					pick: first.id,
					agreed: first.id === token,
					gap: first.logprob - second.logprob,
					held: held.picks[position],
					mass: logits.reduce((sum, logit) => sum + Math.exp(logit - total), 0),
					listed,
					top,
				})
			}
			arms.push({ strict, loadSeconds: (loaded - loading) / 1000, positions })
		} finally {
			await backbone.destroy()
		}
		console.log(JSON.stringify(arms.at(-1)))
	}

	const read = arms.map((arm) => {
		const missed = arm.positions.find((entry) => entry.position === MISS)
		if (missed === undefined) throw new Error('The missed position was not read')
		return {
			strict: arm.strict,
			missed,
			controls: arm.positions.filter((entry) => entry.position !== MISS).every((entry) => entry.agreed),
			reproduced: arm.positions.every((entry) => entry.pick === entry.held),
		}
	})
	const control = read.every((arm) => arm.controls && (!arm.strict || arm.reproduced))
	const picks = new Set(read.map((arm) => arm.missed.pick))
	const near = picks.size > 1 || read.every((arm) => arm.missed.gap < STUDY_AGREEMENT_MARGIN)
	const wrong =
		picks.size === 1 &&
		read.every((arm) => !arm.missed.agreed && arm.missed.gap >= STUDY_AGREEMENT_MARGIN)
	const outcome = !control ? 'neither' : near ? 'near' : wrong ? 'wrong' : 'neither'
	const verdict = {
		outcome,
		control,
		modes: read.map((arm) => ({
			strict: arm.strict,
			pick: arm.missed.pick,
			agreed: arm.missed.agreed,
			gap: arm.missed.gap,
			controls: arm.controls,
			reproduced: arm.reproduced,
		})),
		seconds: (performance.now() - began) / 1000,
		freeGiB: Math.round(freemem() / 2 ** 30),
	}
	writeFileSync(join(HOME, 'diagnosis.json'), `${JSON.stringify({ verdict, arms }, undefined, '\t')}\n`)
	console.log(JSON.stringify(verdict))
	expect(read).toHaveLength(MODES.length)
})
