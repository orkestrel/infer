import type {
	AdapterTarget,
	Architecture,
	GGUFFormat,
	GGUFHeader,
	GGUFTensor,
	GGUFValue,
	QuantizationRecipe,
} from '@orkestrel/infer'
import type {
	EvaluationArm,
	EvaluationEntry,
	EvaluationManifest,
	EvaluationModel,
	EvaluationPair,
	EvaluationPrompt,
	EvaluationRate,
	EvaluationRecord,
	EvaluationReuse,
	EvaluationSpeed,
	EvaluationStep,
	EvaluationTotal,
	EvaluationVerdict,
	ParityCandidate,
	ParityJudgment,
	ParityLine,
	ParityLoss,
	ParityMetrics,
	ParityPoint,
	ParityReference,
	ParityReport,
	ParityRound,
} from './types.ts'
import {
	ADAPTER_KEYS,
	buildByteTable,
	buildGGUF,
	computeSharedPrefix,
	computeTensorBytes,
	computeTensorDimensions,
	encodeGGUFNumbers,
	GGUF_ALIGNMENT,
	GGUF_KEYS,
	isAdapterTarget,
	isQuantizationFormat,
	QUANTIZATION_RECIPES,
	quantizeTensor,
	readArchitecture,
	renderArchitectureKey,
	resolveQuantizedFormat,
	TOKEN_TYPES,
} from '@orkestrel/infer'
import {
	EVALUATION_CONTEXTS,
	EVALUATION_PROFILE,
	EVALUATION_RATE,
	EVALUATION_SCHEMAS,
	EVALUATION_SEALED,
	FIXTURE_DEVIATION,
	FIXTURE_SHAPE,
	FIXTURE_TARGETS,
	PARITY_CEILINGS,
	PARITY_HEADS,
	PARITY_NOTES,
} from './constants.ts'

/** Checks whether a path names sealed material in any of its segments.
 * @example matchesSealedPath('OrkestrelData/seals/v3/rows.jsonl') // true
 */
export function matchesSealedPath(path: string): boolean {
	return path.split(/[\\/]/u).some((segment) => EVALUATION_SEALED.test(segment))
}

/** Renders a step's key: its suite, row, arm, and reuse.
 * @example renderStepKey('g2-dev', 'r1', 'raw', 'shared') // '["g2-dev","r1","raw","shared"]'
 */
export function renderStepKey(
	suite: string,
	id: string,
	arm: string,
	reuse: EvaluationReuse,
): string {
	return JSON.stringify([suite, id, arm, reuse])
}

/** Finds the smallest context class that holds a number of rows, or undefined past the largest.
 * @example computeContextClass(4097) // 8192
 */
export function computeContextClass(rows: number): number | undefined {
	return EVALUATION_CONTEXTS.find((context) => rows <= context)
}

/** Lists the values a list holds more than once.
 * @example collectRepeats(['a', 'b', 'a']) // ['a']
 */
export function collectRepeats(values: readonly string[]): readonly string[] {
	return Array.from(new Set(values.filter((value, index) => values.indexOf(value) !== index)))
}

/** Lists what a manifest names that a run must refuse: sealed paths, repeats, and wrong bindings.
 * @example scanManifest(manifest) // []
 */
export function scanManifest(manifest: EvaluationManifest): readonly string[] {
	const { model, packs, arms, suites } = manifest
	const labels = packs.map((pack) => pack.label)
	return [
		...[model, ...packs, ...suites].flatMap((file) =>
			matchesSealedPath(file.path) ? [`The path ${file.path} names sealed material.`] : [],
		),
		...collectRepeats(labels).map((label) => `The pack label ${label} repeats.`),
		...collectRepeats(arms.map((arm) => arm.name)).map((name) => `The arm ${name} repeats.`),
		...collectRepeats(suites.map((suite) => suite.name)).map(
			(name) => `The suite ${name} repeats.`,
		),
		...(arms.length === 0 ? ['The manifest names no arm.'] : []),
		...(suites.length === 0 ? ['The manifest names no suite.'] : []),
		...arms.flatMap((arm) =>
			arm.pack === undefined || labels.includes(arm.pack)
				? []
				: [`The arm ${arm.name} binds the pack ${arm.pack}, which the manifest leaves out.`],
		),
		...packs.flatMap((pack) =>
			pack.base === model.sha256
				? []
				: [`The pack ${pack.label} binds the base ${pack.base}; the model is ${model.sha256}.`],
		),
		...(model.context > EVALUATION_PROFILE.context
			? [`The model's context ${model.context} is past the locked ${EVALUATION_PROFILE.context}.`]
			: []),
	]
}

/** Reads the format a GGUF header stores the output projection in, the embedding's when it is tied.
 * @example readHeadFormat(header) // 'Q6_K'
 */
export function readHeadFormat(header: GGUFHeader): GGUFFormat | undefined {
	const untied = header.tensors.find((tensor) => tensor.name === 'output.weight')
	const head = untied ?? header.tensors.find((tensor) => tensor.name === 'token_embd.weight')
	return head?.format
}

/** Lists where a GGUF header differs from the recipe and head format a document declares.
 * @example scanHeader(header, { format: 'Q4_K_M', head: 'Q6_K' }) // []
 */
export function scanHeader(
	header: GGUFHeader,
	declared: Pick<EvaluationModel, 'format' | 'head'>,
): readonly string[] {
	const stored = header.metadata.get(GGUF_KEYS.fileType)?.value
	const head = readHeadFormat(header)
	const tied = !header.tensors.some((tensor) => tensor.name === 'output.weight')
	return [
		...(stored === QUANTIZATION_RECIPES[declared.format]
			? []
			: [
					`The header's file type is ${String(stored)}; ${declared.format} is ${QUANTIZATION_RECIPES[declared.format]}.`,
				]),
		...(head === declared.head
			? []
			: [`The header stores the output projection as ${String(head)}, not ${declared.head}.`]),
		...(tied && declared.head !== PARITY_HEADS[declared.format]
			? [
					`A tied ${declared.format} base stores its head as ${PARITY_HEADS[declared.format]}, not ${declared.head}.`,
				]
			: []),
	]
}

/**
 * Splits entries into chunks whose neighbors share the longest openings, in one order for any run.
 *
 * @remarks
 * Prompts sort by their text or token ids, so entries that share an opening sit side by side, and
 * ties sort by suite and id.
 *
 * @example
 * ```ts
 * collectChunks(entries, 16).length // 518 over 8,280 entries
 * ```
 */
export function collectChunks(
	entries: readonly EvaluationEntry[],
	size: number,
): ReadonlyArray<readonly EvaluationEntry[]> {
	const ordered = entries
		.map((entry) => ({
			entry,
			opening: entry.row.prompt ?? (entry.row.tokens ?? []).join(' '),
			name: JSON.stringify([entry.suite, entry.row.id]),
		}))
		.toSorted((left, right) =>
			left.opening === right.opening
				? Number(left.name > right.name) - Number(left.name < right.name)
				: Number(left.opening > right.opening) - Number(left.opening < right.opening),
		)
		.map(({ entry }) => entry)
	return Array.from({ length: Math.ceil(ordered.length / size) }, (_, index) =>
		ordered.slice(index * size, (index + 1) * size),
	)
}

/**
 * Orders every generation of a chunk so each prompt follows the one it shares the most with.
 *
 * @remarks
 * A cached row's key and value depend on the bound adapter, so no row crosses from the base to a
 * pack or back. The plan therefore runs every arm of one binding before it switches, and inside a
 * binding runs each prompt's arms side by side: the raw and masked arms share the whole prompt, and
 * neighboring prompts share their opening.
 *
 * @example
 * ```ts
 * planSteps(prompts, arms, 'shared').map((step) => step.arm.name) // ['raw', 'masked', 'pack-raw', …]
 * ```
 */
export function planSteps(
	prompts: readonly EvaluationPrompt[],
	arms: readonly EvaluationArm[],
	reuse: EvaluationReuse,
): readonly EvaluationStep[] {
	const bindings = Array.from(new Set(arms.map((arm) => arm.pack)))
	const runs = bindings.flatMap((pack) =>
		prompts.flatMap((prompt) =>
			arms.filter((arm) => arm.pack === pack).map((arm) => ({ prompt, arm })),
		),
	)
	return runs.map(({ prompt, arm }, index) => {
		const before = runs[index - 1]
		const after = runs[index + 1]
		return {
			key: renderStepKey(prompt.suite, prompt.id, arm.name, reuse),
			prompt,
			arm,
			reuse,
			shared:
				reuse === 'cold' || before === undefined || before.arm.pack !== arm.pack
					? 0
					: Math.min(
							computeSharedPrefix(before.prompt.tokens, prompt.tokens),
							prompt.tokens.length - 1,
						),
			repeated: reuse === 'shared' && after?.prompt === prompt && after.arm.pack === arm.pack,
		}
	})
}

/** Finds the rates a run has measured, the slowest of each, or the starting rates before it has any.
 * @example computeRate([]) // EVALUATION_RATE
 */
export function computeRate(records: readonly EvaluationRecord[]): EvaluationRate {
	const prompts = records.filter((record) => record.computed >= 256)
	const decodes = records.filter((record) => record.tokens.length >= 8)
	const binds = records.filter((record) => record.bind > 0)
	return {
		prefill: prompts.reduce(
			(most, record) => Math.max(most, record.prefill / record.computed),
			prompts.length === 0 ? EVALUATION_RATE.prefill : 0,
		),
		decode: decodes.reduce(
			(most, record) => Math.max(most, record.decode / record.tokens.length),
			decodes.length === 0 ? EVALUATION_RATE.decode : 0,
		),
		bind: binds.reduce(
			(most, record) => Math.max(most, record.bind),
			binds.length === 0 ? EVALUATION_RATE.bind : 0,
		),
	}
}

/** Bounds the milliseconds a step takes; `held` says whether the step before it ran on this page.
 * @example computeStepCost(step, rate, false) // 91_000
 */
export function computeStepCost(step: EvaluationStep, rate: EvaluationRate, held: boolean): number {
	const rows = step.prompt.tokens.length - (held ? step.shared : 0)
	return rate.bind + rows * rate.prefill + step.prompt.limit * rate.decode
}

/** Compares a step's shared record with its cold one.
 * @example compareRecords(shared, cold).equal // true
 */
export function compareRecords(shared: EvaluationRecord, cold: EvaluationRecord): EvaluationPair {
	const length = Math.max(shared.tokens.length, cold.tokens.length)
	const divergence = Array.from({ length }).findIndex(
		(_, index) => shared.tokens[index] !== cold.tokens[index],
	)
	const pair = {
		key: JSON.stringify([shared.suite, shared.id, shared.arm]),
		context: shared.context,
		equal: divergence < 0 && shared.reason === cold.reason,
		...(divergence < 0 ? {} : { divergence }),
	}
	const left = shared.logits
	const right = cold.logits
	if (left === undefined || right === undefined) return pair
	const kept = new Map(right.ids.map((id, index) => [id, right.values[index] ?? Number.NaN]))
	return {
		...pair,
		match: left.ids[0] === right.ids[0],
		identical: left.sha256 === right.sha256,
		logit: left.ids.reduce((most, id, index) => {
			const other = kept.get(id)
			return other === undefined
				? most
				: Math.max(most, Math.abs((left.values[index] ?? Number.NaN) - other))
		}, 0),
	}
}

/** Sums the times and computed rows of a side's records.
 * @example computeTotal([]).total // 0
 */
export function computeTotal(records: readonly EvaluationRecord[]): EvaluationTotal {
	const bind = records.reduce((sum, record) => sum + record.bind, 0)
	const prefill = records.reduce((sum, record) => sum + record.prefill, 0)
	const decode = records.reduce((sum, record) => sum + record.decode, 0)
	return {
		computed: records.reduce((sum, record) => sum + record.computed, 0),
		bind,
		prefill,
		decode,
		total: bind + prefill + decode,
	}
}

/** Compares the two sides' sums, over one context class when it is named.
 * @example computeSpeed(pairs, 8192).prefill // 2.1
 */
export function computeSpeed(
	pairs: ReadonlyArray<readonly [shared: EvaluationRecord, cold: EvaluationRecord]>,
	context?: number,
): EvaluationSpeed {
	const chosen = pairs.filter(([shared]) => context === undefined || shared.context === context)
	const shared = computeTotal(chosen.map(([record]) => record))
	const cold = computeTotal(chosen.map(([, record]) => record))
	return {
		...(context === undefined ? {} : { context }),
		pairs: chosen.length,
		shared,
		cold,
		prefill: cold.prefill / shared.prefill,
		total: cold.total / shared.total,
	}
}

/**
 * Builds the verdict of a comparison run from its records.
 *
 * @remarks
 * `expected` is the number of pairs the whole run holds, so a run cut short reads as incomplete and
 * never as equal.
 *
 * @example
 * ```ts
 * buildVerdict(digest, records, 80).equal // true
 * ```
 */
export function buildVerdict(
	manifest: string,
	records: readonly EvaluationRecord[],
	expected: number,
): EvaluationVerdict {
	const colds = new Map(
		records.flatMap((record) => (record.reuse === 'cold' ? [[record.key, record]] : [])),
	)
	const sides = records.flatMap((shared) => {
		if (shared.reuse !== 'shared') return []
		const cold = colds.get(renderStepKey(shared.suite, shared.id, shared.arm, 'cold'))
		return cold === undefined ? [] : [[shared, cold] satisfies [EvaluationRecord, EvaluationRecord]]
	})
	const pairs = sides.map(([shared, cold]) => compareRecords(shared, cold))
	const read = pairs.filter((pair) => pair.logit !== undefined)
	const complete = expected > 0 && pairs.length === expected
	return {
		schema: EVALUATION_SCHEMAS.verdict,
		manifest,
		complete,
		equal: complete && pairs.every((pair) => pair.equal),
		...(read.length === 0
			? {}
			: {
					match: read.filter((pair) => pair.match === true).length / read.length,
					logit: Math.max(...read.map((pair) => pair.logit ?? Number.NaN)),
				}),
		mismatches: pairs.filter((pair) => !pair.equal),
		speeds: [
			computeSpeed(sides),
			...EVALUATION_CONTEXTS.filter((context) =>
				sides.some(([shared]) => shared.context === context),
			).map((context) => computeSpeed(sides, context)),
		],
	}
}

/**
 * Computes each token's natural log-probability from a row of logits in double precision.
 *
 * @remarks
 * Subtracting the highest logit before the exponential keeps every term in [0, 1], so no logit
 * overflows. Thrown when a logit is not finite.
 *
 * @example
 * ```ts
 * computeLogProbabilities(Float32Array.of(0, 0)) // Float64Array [-0.693…, -0.693…]
 * ```
 */
export function computeLogProbabilities(logits: Float32Array): Float64Array {
	if (logits.length === 0 || !logits.every((value) => Number.isFinite(value))) {
		throw new Error('A row of logits holds no value, or one that is not finite.')
	}
	const highest = logits.reduce((most, value) => Math.max(most, value), Number.NEGATIVE_INFINITY)
	let sum = 0
	for (let index = 0; index < logits.length; index += 1) {
		sum += Math.exp((logits[index] ?? 0) - highest)
	}
	const scale = Math.log(sum)
	return Float64Array.from(logits, (value) => value - highest - scale)
}

/** Finds the index of a row's highest value, the first on a tie.
 * @example findHighest(Float32Array.of(1, 3, 3)) // 1
 */
export function findHighest(values: Float32Array): number {
	return values.reduce(
		(best, value, index) => (value > (values[best] ?? Number.NEGATIVE_INFINITY) ? index : best),
		0,
	)
}

/**
 * Compares a reference row of logits with the shipped file's row for the same position.
 *
 * @remarks
 * The divergence is the forward one, `KL(reference || shipped)`, in nats. Thrown when the rows
 * differ in length, when a logit is not finite, or when `next` is outside them.
 *
 * @param reference - The reference logits
 * @param shipped - The shipped file's logits
 * @param next - The token that follows the position
 * @param bearing - If `true`, that token bears loss; if `false`, the metrics leave the point out
 * @returns The compared position
 *
 * @example
 * ```ts
 * computePoint(row, row, 5, true).divergence // 0
 * ```
 */
export function computePoint(
	reference: Float32Array,
	shipped: Float32Array,
	next: number,
	bearing: boolean,
): ParityPoint {
	if (reference.length !== shipped.length) {
		throw new Error(
			`The reference row holds ${reference.length} logits; the shipped row holds ${shipped.length}.`,
		)
	}
	const wanted = computeLogProbabilities(reference)
	const given = computeLogProbabilities(shipped)
	const target = wanted[next]
	const answer = given[next]
	if (target === undefined || answer === undefined) {
		throw new Error(`The token ${next} is outside the ${reference.length}-token vocabulary.`)
	}
	let divergence = 0
	for (let index = 0; index < wanted.length; index += 1) {
		const log = wanted[index] ?? 0
		divergence += Math.exp(log) * (log - (given[index] ?? 0))
	}
	return {
		bearing,
		divergence,
		reference: -target,
		shipped: -answer,
		match: findHighest(reference) === findHighest(shipped),
		logit: reference.reduce(
			(most, value, index) => Math.max(most, Math.abs(value - (shipped[index] ?? 0))),
			0,
		),
	}
}

/** Averages the loss-bearing points. Thrown when none bears loss.
 * @example computeMetrics(points).match // 1
 */
export function computeMetrics(points: readonly ParityPoint[]): ParityMetrics {
	const bearing = points.filter((point) => point.bearing)
	const positions = bearing.length
	if (positions === 0) throw new Error('No compared position bears loss.')
	const reference = bearing.reduce((sum, point) => sum + point.reference, 0) / positions
	const shipped = bearing.reduce((sum, point) => sum + point.shipped, 0) / positions
	return {
		positions,
		divergence: bearing.reduce((sum, point) => sum + point.divergence, 0) / positions,
		reference,
		shipped,
		loss: Math.abs(shipped - reference),
		match: bearing.filter((point) => point.match).length / positions,
		logit: bearing.reduce((most, point) => Math.max(most, point.logit), 0),
	}
}

/** Computes the loss ceiling at a reference loss: the scaled loss, held between its bounds.
 * @example computeLossCeiling({ floor: 0.005, scale: 0.005, cap: 0.025 }, 2) // 0.01
 */
export function computeLossCeiling(loss: ParityLoss, reference: number): number {
	return Math.min(loss.cap, Math.max(loss.floor, loss.scale * reference))
}

/**
 * Judges one context class's metrics by the ceilings of one recipe.
 *
 * @param context - The context class
 * @param metrics - The metrics over its loss-bearing positions
 * @param format - The shipped recipe, which alone picks the ceilings
 * @param logit - A logit ceiling controls set, in place of the starting one
 * @returns The judgment; a metric that is not a number is a breach
 *
 * @example
 * ```ts
 * judgeParity(8192, metrics, 'Q4_K_M').breaches // []
 * ```
 */
export function judgeParity(
	context: number,
	metrics: ParityMetrics,
	format: QuantizationRecipe,
	logit: number | undefined = PARITY_CEILINGS[format].logit,
): ParityJudgment {
	const { divergence, loss, match } = PARITY_CEILINGS[format]
	const ceilings = {
		divergence,
		loss: computeLossCeiling(loss, metrics.reference),
		match,
		...(logit === undefined ? {} : { logit }),
	}
	const breaches = [
		...(metrics.divergence <= ceilings.divergence ? [] : ['divergence' as const]),
		...(metrics.loss <= ceilings.loss ? [] : ['loss' as const]),
		...(metrics.match >= ceilings.match ? [] : ['match' as const]),
		...(logit === undefined || metrics.logit <= logit ? [] : ['logit' as const]),
	]
	return { context, metrics, ceilings, breaches, passed: breaches.length === 0 }
}

/** Lists what a reference document holds that its logits cannot be read by.
 * @example scanReference(reference, reference.vocabulary * 4 * positions) // []
 */
export function scanReference(reference: ParityReference, bytes: number): readonly string[] {
	const { vocabulary, windows, candidates, logits } = reference
	const rows = windows.reduce((sum, window) => sum + window.positions.length, 0)
	return [
		...(matchesSealedPath(logits.path) ? [`The path ${logits.path} names sealed material.`] : []),
		...collectRepeats(windows.map((window) => window.id)).map((id) => `The window ${id} repeats.`),
		...(candidates.length === 0 ? ['The reference names no candidate.'] : []),
		...candidates.flatMap((candidate) =>
			candidate.head === PARITY_HEADS[candidate.format]
				? []
				: [
						`The ${candidate.format} candidate declares the head ${candidate.head}; the recipe stores a tied head as ${PARITY_HEADS[candidate.format]}.`,
					],
		),
		...windows.flatMap((window) => [
			...(EVALUATION_CONTEXTS.includes(window.context) &&
			computeContextClass(window.tokens.length) === window.context
				? []
				: [
						`The window ${window.id} holds ${window.tokens.length} tokens, which is not the ${window.context} class.`,
					]),
			...(window.tokens.every((token) => token < vocabulary)
				? []
				: [`The window ${window.id} holds a token outside the ${vocabulary}-token vocabulary.`]),
			...(window.positions.every(
				(position, index) =>
					position < window.tokens.length - 1 && position > (window.positions[index - 1] ?? -1),
			)
				? []
				: [`The window ${window.id} holds positions out of order or past its last target.`]),
			...(window.bearing.length === window.positions.length
				? []
				: [
						`The window ${window.id} marks ${window.bearing.length} of ${window.positions.length} positions.`,
					]),
			...(window.bearing.includes(true)
				? []
				: [`The window ${window.id} holds no loss-bearing position.`]),
		]),
		...(bytes === rows * vocabulary * 4
			? []
			: [`The logits file holds ${bytes} bytes; ${rows} rows need ${rows * vocabulary * 4}.`]),
	]
}

/** Groups ascending positions into rounds of at most `most` consecutive rows.
 * @example planRounds([4, 5, 20], 9) // [{ end: 6, count: 2, offsets: [0, 1] }, { end: 21, count: 1, offsets: [0] }]
 */
export function planRounds(positions: readonly number[], most: number): readonly ParityRound[] {
	const [first] = positions
	if (first === undefined) return []
	const held = positions.filter((position) => position < first + most)
	const last = held.at(-1) ?? first
	return [
		{
			end: last + 1,
			count: last - first + 1,
			offsets: held.map((position) => position - first),
		},
		...planRounds(positions.slice(held.length), most),
	]
}

/**
 * Builds the report of one shipped file from its windows' compared positions.
 *
 * @remarks
 * The verdict passes only when both context classes were judged and neither crossed a ceiling.
 * Thrown when a window has no line, or a line holds another number of points than its window.
 *
 * @param reference - The reference document
 * @param digest - The document's SHA-256 digest
 * @param candidate - The shipped file
 * @param lines - One line per window
 * @param logit - A logit ceiling controls set, in place of the starting one
 * @returns The report
 *
 * @example
 * ```ts
 * buildParityReport(reference, digest, candidate, lines).passed // true
 * ```
 */
export function buildParityReport(
	reference: ParityReference,
	digest: string,
	candidate: ParityCandidate,
	lines: readonly ParityLine[],
	logit?: number,
): ParityReport {
	const points = new Map(lines.map((line) => [line.window, line.points]))
	const windows = reference.windows.map((window) => {
		const held = points.get(window.id)
		if (held === undefined || held.length !== window.positions.length) {
			throw new Error(`The window ${window.id} has no complete line.`)
		}
		return { window, points: held }
	})
	const judgments = EVALUATION_CONTEXTS.flatMap((context) => {
		const chosen = windows.filter(({ window }) => window.context === context)
		return chosen.length === 0
			? []
			: [
					judgeParity(
						context,
						computeMetrics(chosen.flatMap((entry) => entry.points)),
						candidate.format,
						logit,
					),
				]
	})
	return {
		schema: EVALUATION_SCHEMAS.parity,
		origin: reference.origin,
		reference: digest,
		candidate,
		judgments,
		windows: windows.map(({ window, points: held }) => ({
			id: window.id,
			stratum: window.stratum,
			context: window.context,
			metrics: computeMetrics(held),
		})),
		passed:
			judgments.length === EVALUATION_CONTEXTS.length &&
			judgments.every((judgment) => judgment.passed),
		notes: PARITY_NOTES,
	}
}

/**
 * Builds seeded normal values in single precision, with the mulberry32 generator.
 *
 * @example
 * ```ts
 * buildNormalValues(7, 2, 0.1) // two values, the same on every call
 * ```
 */
export function buildNormalValues(
	seed: number,
	count: number,
	deviation: number,
): Float32Array<ArrayBuffer> {
	const uniform = new Float64Array(2 * count)
	for (let index = 0; index < uniform.length; index += 1) {
		const state = (seed + Math.imul(index + 1, 0x6d2b79f5)) >>> 0
		const first = Math.imul(state ^ (state >>> 15), state | 1)
		const second = first ^ (first + Math.imul(first ^ (first >>> 7), first | 61))
		uniform[index] = ((second ^ (second >>> 14)) >>> 0) / 2 ** 32
	}
	return Float32Array.from(
		{ length: count },
		(_, index) =>
			deviation *
			Math.sqrt(-2 * Math.log(1 - (uniform[2 * index] ?? 0))) *
			Math.cos(2 * Math.PI * (uniform[2 * index + 1] ?? 0)),
	)
}

/** Builds seeded token ids past a vocabulary's control tokens.
 * @example buildTokenRun(7, 3, 256, 32_768).length // 3
 */
export function buildTokenRun(
	seed: number,
	count: number,
	controls: number,
	vocabulary: number,
): readonly number[] {
	return Array.from(buildNormalValues(seed, count, 1), (value, index) => {
		const drawn = Math.floor(Math.abs(value) * 1e6) + index * 7919
		return controls + (drawn % (vocabulary - controls))
	})
}

/** Places tensors one after another at the file alignment, and computes the length they fill.
 * @example placeTensors([]) // { tensors: [], length: 0 }
 */
export function placeTensors(entries: ReadonlyArray<Omit<GGUFTensor, 'offset'>>): {
	readonly tensors: readonly GGUFTensor[]
	readonly length: number
} {
	const sizes = entries.map(
		(entry) =>
			Math.ceil(computeTensorBytes({ ...entry, offset: 0 }) / GGUF_ALIGNMENT) * GGUF_ALIGNMENT,
	)
	return {
		tensors: entries.map((entry, index) => ({
			...entry,
			offset: sizes.slice(0, index).reduce((sum, size) => sum + size, 0),
		})),
		length: sizes.reduce((sum, size) => sum + size, 0),
	}
}

/** Builds the scaled fixture's metadata: its shape, a byte-level vocabulary, and a chat template.
 * @example buildFixtureMetadata('F32').get('general.architecture') // { encoding: 'string', value: 'llama' }
 */
export function buildFixtureMetadata(
	format: QuantizationRecipe | 'F32',
): ReadonlyMap<string, GGUFValue> {
	const { controls, vocabulary } = FIXTURE_SHAPE
	const letters = Array.from('abcdefghijklmnopqrstuvwxyz')
	const table = buildByteTable()
	const space = table[0x20] ?? ''
	const merged = [
		...letters.map((letter): readonly [string, string] => [space, letter]),
		...letters.flatMap((left) => letters.map((right): readonly [string, string] => [left, right])),
	].slice(0, vocabulary - controls - table.length)
	const tokens = [
		'<|endoftext|>',
		'<|im_start|>',
		'<|im_end|>',
		...table,
		...merged.map((pair) => pair.join('')),
	]
	const integers: ReadonlyArray<readonly [string, number]> = [
		[GGUF_KEYS.alignment, GGUF_ALIGNMENT],
		[GGUF_KEYS.quantizationVersion, 2],
		[GGUF_KEYS.fileType, format === 'F32' ? 0 : QUANTIZATION_RECIPES[format]],
		[renderArchitectureKey('llama', 'context'), FIXTURE_SHAPE.context],
		[renderArchitectureKey('llama', 'dimension'), FIXTURE_SHAPE.dimension],
		[renderArchitectureKey('llama', 'layers'), FIXTURE_SHAPE.layers],
		[renderArchitectureKey('llama', 'width'), FIXTURE_SHAPE.width],
		[renderArchitectureKey('llama', 'queries'), FIXTURE_SHAPE.queries],
		[renderArchitectureKey('llama', 'groups'), FIXTURE_SHAPE.groups],
		[renderArchitectureKey('llama', 'rotary'), FIXTURE_SHAPE.dimension / FIXTURE_SHAPE.queries],
		[renderArchitectureKey('llama', 'vocabulary'), vocabulary],
		[GGUF_KEYS.begin, 1],
		[GGUF_KEYS.end, 2],
	]
	return new Map<string, GGUFValue>([
		[GGUF_KEYS.architecture, { encoding: 'string', value: 'llama' }],
		...integers.map(([key, value]): [string, GGUFValue] => [key, { encoding: 'uint32', value }]),
		[renderArchitectureKey('llama', 'theta'), { encoding: 'float32', value: 500_000 }],
		[
			renderArchitectureKey('llama', 'epsilon'),
			{ encoding: 'float32', value: Math.fround(6.25e-6) },
		],
		[GGUF_KEYS.model, { encoding: 'string', value: 'gpt2' }],
		[GGUF_KEYS.pre, { encoding: 'string', value: 'smollm' }],
		[GGUF_KEYS.tokens, { encoding: 'array', element: 'string', value: tokens }],
		[
			GGUF_KEYS.types,
			{
				encoding: 'array',
				element: 'int32',
				value: tokens.map((_, id) => (id < controls ? TOKEN_TYPES.control : TOKEN_TYPES.normal)),
			},
		],
		[
			GGUF_KEYS.merges,
			{ encoding: 'array', element: 'string', value: merged.map((pair) => pair.join(' ')) },
		],
		[GGUF_KEYS.prepend, { encoding: 'bool', value: false }],
	])
}

/**
 * Builds the scaled fixture's base file from one set of F32 weights, stored as they are or quantized.
 *
 * @remarks
 * Every call draws the same weights, so the `Q8_0` and `Q4_K_M` files quantize the F32 file's values.
 *
 * @example
 * ```ts
 * readHeadFormat(readGGUFHeader(buildFixtureBase('Q4_K_M'))) // 'Q6_K'
 * ```
 */
export function buildFixtureBase(format: QuantizationRecipe | 'F32'): Uint8Array<ArrayBuffer> {
	const metadata = buildFixtureMetadata(format)
	const architecture = readArchitecture(metadata)
	const names = [
		'token_embd.weight',
		'output_norm.weight',
		...Array.from({ length: architecture.layers }, (_, layer) =>
			['attn_norm', 'ffn_norm', ...FIXTURE_TARGETS].map((stem) => `blk.${layer}.${stem}.weight`),
		).flat(),
	]
	const { tensors, length } = placeTensors(
		names.map((name) => {
			const stem = name.replace(/^blk\.\d+\./u, '')
			const dimensions = stem.endsWith('norm.weight')
				? [architecture.dimension]
				: computeTensorDimensions(stem, architecture)
			return {
				name,
				dimensions,
				format:
					format === 'F32'
						? 'F32'
						: resolveQuantizedFormat(architecture, name, dimensions, 'F32', true, format),
			}
		}),
	)
	const data = new Uint8Array(length)
	for (const [index, tensor] of tensors.entries()) {
		const count = tensor.dimensions.reduce((product, extent) => product * extent, 1)
		const values =
			tensor.dimensions.length === 1
				? new Float32Array(count).fill(1)
				: buildNormalValues(1000 + index, count, FIXTURE_DEVIATION)
		data.set(
			isQuantizationFormat(tensor.format)
				? quantizeTensor(values, tensor.format)
				: new Uint8Array(values.buffer),
			tensor.offset,
		)
	}
	return buildGGUF(metadata, tensors, data)
}

/**
 * Builds a seeded LoRA pack over every projection of a base, bound to the base's digest.
 *
 * @example
 * ```ts
 * buildFixturePack(architecture, digest, 8, 404) // the bytes of a rank-8 F32 pack
 * ```
 */
export function buildFixturePack(
	architecture: Architecture,
	base: string,
	rank: number,
	seed: number,
): Uint8Array<ArrayBuffer> {
	const targets: readonly AdapterTarget[] = FIXTURE_TARGETS.filter(isAdapterTarget)
	const { tensors, length } = placeTensors(
		Array.from({ length: architecture.layers }, (_, layer) =>
			targets.flatMap((target) => {
				const [columns = 0, rows = 0] = computeTensorDimensions(`${target}.weight`, architecture)
				const name = `blk.${layer}.${target}.weight`
				return [
					{ name: `${name}.lora_a`, dimensions: [columns, rank], format: 'F32' as const },
					{ name: `${name}.lora_b`, dimensions: [rank, rows], format: 'F32' as const },
				]
			}),
		).flat(),
	)
	const data = new Uint8Array(length)
	for (const [index, tensor] of tensors.entries()) {
		const count = tensor.dimensions.reduce((product, extent) => product * extent, 1)
		data.set(
			encodeGGUFNumbers('float32', Array.from(buildNormalValues(seed + index, count, 0.05))),
			tensor.offset,
		)
	}
	return buildGGUF(
		new Map<string, GGUFValue>([
			[GGUF_KEYS.alignment, { encoding: 'uint32', value: GGUF_ALIGNMENT }],
			[ADAPTER_KEYS.role, { encoding: 'string', value: 'adapter' }],
			[ADAPTER_KEYS.format, { encoding: 'string', value: 'lora' }],
			[GGUF_KEYS.architecture, { encoding: 'string', value: 'llama' }],
			[ADAPTER_KEYS.alpha, { encoding: 'float32', value: rank * 2 }],
			[ADAPTER_KEYS.base, { encoding: 'string', value: base }],
		]),
		tensors,
		data,
	)
}

/**
 * Builds benchmark rows of token ids that fill each context class, less the tokens a row generates.
 *
 * @remarks
 * Half the rows fill the 4K class and half the 8K class. Each class's rows come in groups of `group`
 * that share all but their last `tail` tokens, as questions over one long document do; a `group` of 1
 * shares nothing between rows.
 *
 * @example
 * ```ts
 * buildBenchRows({ rows: 20, group: 5, tail: 256, limit: 32, controls: 256, vocabulary: 32_768 })
 * ```
 */
export function buildBenchRows(input: {
	readonly rows: number
	readonly group: number
	readonly tail: number
	readonly limit: number
	readonly controls: number
	readonly vocabulary: number
}): ReadonlyArray<{
	readonly id: string
	readonly tokens: readonly number[]
	readonly limit: number
}> {
	const { rows, group, tail, limit, controls, vocabulary } = input
	return Array.from({ length: rows }, (_, index) => {
		const long = index >= Math.ceil(rows / 2)
		const context = EVALUATION_CONTEXTS[long ? 1 : 0] ?? 0
		const place = long ? index - Math.ceil(rows / 2) : index
		const document = Math.floor(place / group) + (long ? 1000 : 0)
		const head = context - limit - tail
		return {
			id: `bench-${context}-${String(place).padStart(2, '0')}`,
			tokens: [
				...buildTokenRun(5000 + document, head, controls, vocabulary),
				...buildTokenRun(9000 + index, tail, controls, vocabulary),
			],
			limit,
		}
	})
}
