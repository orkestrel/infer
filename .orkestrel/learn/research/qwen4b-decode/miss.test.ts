// The miss read on Ollama's side: `qwen4b-012` of the committed `qwen4b` replay at positions 0 to 3,
// counted from 0. Each request sends the sealed prompt with the recorded tokens before the position
// appended as raw text, for one token with its log-probabilities, with the options the `qwen4b`
// profile gives a generation request at `num_predict` 1. MISS_ARM selects the file:
//   q4    the `q4_K_M` file, on the profile's dedicated CPU-only daemon on port 11451
//   bf16  the reference, on its dedicated CPU-only daemon on port 11455 over the store
//         `store.test.ts` built; it runs only after `gate.json` passed and `q4.json` passed its
//         method gate with a failed control
// Conditions, committed in learn at 54cfa6a before any reading, and read here as follows:
//   method gate  at every position: the pick's bytes equal the recorded pick's, its log-probability
//                is within 0.072 nat of the recorded one, `prompt_eval_count` equals the recorded
//                prompt count plus the position, and one token was generated
//   control      the same requests with the forced tokens shifted by one (position p appends the
//                recorded tokens 1 to p in place of 0 to p - 1; position 0 appends none), held to
//                the same recorded picks and counts; it must fail the method gate
//   turns        at position 2 the reference picks another token, or its top two sit under 1.0 nat
//                apart, or its newline lies at least 1.0 nat from the `q4_K_M` reading
//   holds        the same pick at least 1.0 nat clear, within 1.0 nat of the `q4_K_M` reading
// The `q4_K_M` reading is this unit's own at position 2; the recorded value is read beside it, and a
// class that differs between the two, or a reading with a missing or non-finite number, is neither.
// Each request text is also encoded with learn's tokenizer from the arm's file, as an observation
// that changes no condition. It writes `tmp/studies/s1-decode-ref/<arm>.json`. STUDY_OLLAMA names
// the Ollama binary. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-ref/miss.test.ts
import type { StudyAgreementChoice, StudyAgreementEntry } from '../../../studies/generation/index.ts'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { parseStudyProfile } from '@orkestrel/study'
import { buildStudyOllamaModels } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import { createTokenizer, readGGUF } from '@src/core'
import { createFileSource } from '@src/server'
import {
	STUDY_AGREEMENT_MARGIN,
	buildStudyGenerationRequest,
	buildStudyGenerationRoles,
	buildStudyAgreementVocabulary,
	computeStudyAgreementMargin,
	mapStudyAgreementTokens,
	matchesStudyGenerationPlacement,
	extractStudyGenerationPlacement,
	parseStudyAgreementReplay,
	readStudyAgreementContinuation,
	readStudyAgreementClean,
	readStudyGenerationSettings,
} from '../../../studies/generation/index.ts'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'
import { checkPort } from './ports.ts'

const ROOT = process.cwd()
const OUTPUT = join(ROOT, 'tmp', 'studies', 's1-decode-ref')
const PROFILE = join(ROOT, 'studies', 'generation', 'profiles', 'qwen4b.json')
const REPLAY = join(ROOT, 'tests', 'service', 'fixtures', 'qwen4b.json')
const REPLAY_DIGEST = '08af09a5db4eb28725fa380a4b90691b83369340abe16ee22b222d28b4bab326'
const REFERENCE_PORT = 11455
const SCENARIO = 'qwen4b-012'
const POSITIONS = [0, 1, 2, 3]
const MISS = 2
const TOLERANCE = 0.072
const NEWLINE = '10'

type Outcome = 'turns' | 'holds' | 'neither'

interface Arm {
	readonly url: string
	readonly store: string
	readonly file: string
	readonly name: string
	readonly digest: string
}

function renderBytes(bytes: readonly number[]): string {
	return new TextDecoder('utf-8').decode(Uint8Array.from(bytes))
}

function describeChoice(choice: StudyAgreementChoice) {
	return { bytes: choice.bytes.join(','), text: renderBytes(choice.bytes), logprob: choice.logprob }
}

function readForced(entries: readonly StudyAgreementEntry[]): string {
	return new TextDecoder('utf-8', { fatal: true }).decode(
		Uint8Array.from(entries.flatMap((entry) => entry.bytes)),
	)
}

function resolveArm(arm: string): Arm {
	const profile = parseStudyProfile(parseJSON(readFileSync(PROFILE, 'utf8')))
	const provider = profile.provider
	if (provider === undefined) throw new Error('The profile names no provider')
	if (arm === 'q4') {
		const { model } = buildStudyOllamaModels(provider)
		return {
			url: provider.url,
			store: join(ROOT, readStudyGenerationSettings(profile).store),
			file: join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf'),
			name: model.name,
			digest: model.digest,
		}
	}
	const store = parseJSON(readFileSync(join(OUTPUT, 'store.json'), 'utf8'))
	if (!isRecord(store) || !isString(store.name) || !isString(store.digest))
		throw new Error('store.json names no model')
	return {
		url: `http://127.0.0.1:${REFERENCE_PORT}`,
		store: join(ROOT, 'tmp', 'studies', 's1-decode-store'),
		file: join(ROOT, 'tmp', 'ref', 'qwen35-4b-bf16', 'model.gguf'),
		name: store.name,
		digest: store.digest,
	}
}

async function readJSON(url: string, path: string): Promise<unknown> {
	const response = await fetch(new URL(path, url), { signal: AbortSignal.timeout(30_000) })
	if (!response.ok) throw new Error(`${path} answered ${response.status}`)
	return parseJSON(await response.text())
}

// The prerequisites of the reference's reading: the gate and the method gate with its control.
function readQ4Newline(): number {
	const gate = parseJSON(readFileSync(join(OUTPUT, 'gate.json'), 'utf8'))
	const q4 = parseJSON(readFileSync(join(OUTPUT, 'q4.json'), 'utf8'))
	if (!isRecord(gate) || gate.passed !== true) throw new Error('The gate has not passed')
	if (!isRecord(q4) || q4.gate !== true || q4.controlFailed !== true || !isArray(q4.method))
		throw new Error('The method gate has not passed with a failed control')
	const missed = q4.method.find((entry) => isRecord(entry) && entry.position === MISS)
	if (!isRecord(missed) || !isNumber(missed.newline))
		throw new Error('q4.json holds no newline reading at the missed position')
	return missed.newline
}

function classifyReading(
	same: boolean,
	margin: number | undefined,
	newline: number | undefined,
	baseline: number,
): Outcome {
	if (margin === undefined || !Number.isFinite(margin) || !Number.isFinite(baseline))
		return 'neither'
	if (!same || margin < STUDY_AGREEMENT_MARGIN) return 'turns'
	if (newline === undefined || !Number.isFinite(newline)) return 'neither'
	return Math.abs(newline - baseline) >= STUDY_AGREEMENT_MARGIN ? 'turns' : 'holds'
}

it('reads the missed position on Ollama’s side', { timeout: 285_000 }, async () => {
	const arm = process.env.MISS_ARM ?? ''
	expect(['q4', 'bf16']).toContain(arm)
	const executable = process.env.STUDY_OLLAMA ?? ''
	expect(existsSync(executable)).toBe(true)
	const baseline = arm === 'bf16' ? readQ4Newline() : undefined
	const began = performance.now()

	const text = readFileSync(REPLAY, 'utf8')
	expect(createHash('sha256').update(text).digest('hex')).toBe(REPLAY_DIGEST)
	const replay = parseStudyAgreementReplay(text)
	const recorded = replay?.recording.continuations.get(SCENARIO)
	const prompt = replay?.recording.prompts.get(SCENARIO)
	if (recorded === undefined || prompt === undefined)
		throw new Error(`${SCENARIO} is not in the replay`)
	const entries = readStudyAgreementClean(recorded)
	expect(entries.length).toBeGreaterThan(POSITIONS.length)

	const profile = parseStudyProfile(parseJSON(readFileSync(PROFILE, 'utf8')))
	const policy = buildStudyGenerationRoles(profile, 1).judge
	if (policy === undefined) throw new Error('The profile builds no request policy')
	const options = policy.options
	const target = resolveArm(arm)

	const source = await createFileSource(target.file)
	const header = await readGGUF(source)
	const tokenizer = createTokenizer(header.metadata)
	const listed = header.metadata.get('tokenizer.ggml.tokens')
	if (listed?.encoding !== 'array') throw new Error('The file lists no vocabulary')
	const vocabulary = buildStudyAgreementVocabulary(tokenizer, listed.value.length)
	const ids = mapStudyAgreementTokens(entries.slice(0, POSITIONS.length + 1), vocabulary)
	const tokens = tokenizer.encode(prompt)
	const encodeRequest = (position: number, first: number) => {
		const encoded = tokenizer.encode(prompt + readForced(entries.slice(first, first + position)))
		const appended = [...tokens, ...ids.slice(first, first + position)]
		return {
			position,
			count: encoded.length,
			appended: appended.length,
			same: JSON.stringify(encoded) === JSON.stringify(appended),
			tail: encoded.slice(-5).map((id) => [id, tokenizer.decode([id])]),
		}
	}
	const encodings = {
		prompt: tokens.length,
		method: POSITIONS.map((position) => encodeRequest(position, 0)),
		control: POSITIONS.map((position) => encodeRequest(position, 1)),
	}
	console.log(JSON.stringify({ arm, encodings }))

	const sendForced = async (position: number, first: number) => {
		const forced = readForced(entries.slice(first, first + position))
		const started = performance.now()
		const response = await fetch(new URL('/api/generate', target.url), {
			method: 'POST',
			headers: { 'content-type': 'application/json' },
			body: buildStudyGenerationRequest(target.name, prompt + forced, options),
			signal: AbortSignal.timeout(200_000),
		})
		const body = await response.text()
		if (!response.ok) throw new Error(`generate answered ${response.status}: ${body.slice(0, 400)}`)
		const continuation = readStudyAgreementContinuation(parseJSON(body))
		const entry = continuation.entries[0]
		const held = entries[position]
		if (entry === undefined || held === undefined)
			throw new Error(`Position ${position} read no entry`)
		const same = entry.bytes.join(',') === held.bytes.join(',')
		const difference = entry.logprob - held.logprob
		const expected = recorded.prompt + position
		const newline = [entry, ...entry.top].find((choice) => choice.bytes.join(',') === NEWLINE)
		return {
			position,
			forced,
			prompt: continuation.prompt,
			expected,
			completion: continuation.completion,
			reason: continuation.reason,
			generated: continuation.entries.length,
			pick: describeChoice(entry),
			top: entry.top.map(describeChoice),
			ranked: entry.top[0]?.bytes.join(',') === entry.bytes.join(','),
			margin: computeStudyAgreementMargin(entry),
			newline: newline?.logprob,
			recorded: { ...describeChoice(held), margin: computeStudyAgreementMargin(held) },
			same,
			difference,
			passed:
				same &&
				Math.abs(difference) <= TOLERANCE &&
				continuation.prompt === expected &&
				continuation.completion === 1 &&
				continuation.entries.length === 1,
			milliseconds: performance.now() - started,
		}
	}

	expect(await checkPort(Number(new URL(target.url).port))).toBe(true)
	const daemon = new StudyGenerationDaemon({
		executable,
		url: target.url,
		store: target.store,
		workspace: ROOT,
	})
	const free = freemem()
	const starting = performance.now()
	const identity = await daemon.start([{ name: target.name, digest: target.digest }])
	const startSeconds = (performance.now() - starting) / 1000
	try {
		const version = await readJSON(target.url, '/api/version')
		const method = []
		for (const position of POSITIONS) method.push(await sendForced(position, 0))
		console.log(JSON.stringify({ arm, method }))
		const control = []
		if (arm === 'q4') {
			for (const position of POSITIONS) control.push(await sendForced(position, 1))
			console.log(JSON.stringify({ arm, control }))
		}
		const loaded = await readJSON(target.url, '/api/ps')
		const placements = extractStudyGenerationPlacement(loaded)
		const missed = method.find((entry) => entry.position === MISS)
		const held = entries[MISS]
		if (missed === undefined || held === undefined) throw new Error('The miss was not read')
		const recordedNewline = held.logprob
		const classes =
			baseline === undefined
				? undefined
				: {
						measured: {
							baseline,
							outcome: classifyReading(missed.same, missed.margin, missed.newline, baseline),
						},
						recorded: {
							baseline: recordedNewline,
							outcome: classifyReading(
								missed.same,
								missed.margin,
								missed.newline,
								recordedNewline,
							),
						},
					}
		const outcome: Outcome | undefined =
			classes === undefined
				? undefined
				: classes.measured.outcome === classes.recorded.outcome
					? classes.measured.outcome
					: 'neither'
		const report = {
			arm,
			model: { name: target.name, digest: target.digest },
			url: target.url,
			options,
			version,
			daemon: identity,
			startSeconds,
			freeGiB: { before: free / 2 ** 30, after: freemem() / 2 ** 30 },
			loaded,
			placements,
			encodings,
			method,
			gate: arm === 'q4' ? method.every((entry) => entry.passed) : undefined,
			control: arm === 'q4' ? control : undefined,
			controlFailed: arm === 'q4' ? control.some((entry) => !entry.passed) : undefined,
			classes,
			outcome,
			seconds: (performance.now() - began) / 1000,
		}
		mkdirSync(OUTPUT, { recursive: true })
		writeFileSync(join(OUTPUT, `${arm}.json`), `${JSON.stringify(report, undefined, '\t')}\n`)
		console.log(
			JSON.stringify({
				arm,
				startSeconds,
				loaded,
				gate: report.gate,
				controlFailed: report.controlFailed,
				classes,
				outcome,
				seconds: report.seconds,
			}),
		)
		expect(matchesStudyGenerationPlacement(placements, target.name)).toBe(true)
		if (arm === 'q4') expect([report.gate, report.controlFailed]).toEqual([true, true])
		else expect(['turns', 'holds']).toContain(outcome)
	} finally {
		expect(await daemon.stop()).toBe(true)
	}
	expect(await checkPort(Number(new URL(target.url).port))).toBe(true)
})
