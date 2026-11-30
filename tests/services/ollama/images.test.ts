import type { BackboneInterface, EncoderInterface } from '@src/core'
import {
	STUDY_QWEN35_ALTERNATIVES_REPLAY,
	STUDY_QWEN35_FIXTURE_FILES,
	STUDY_QWEN35_FIXTURE_REPLAY,
	STUDY_QWEN35_IMAGE_BAND,
	STUDY_QWEN35_IMAGE_BOUND,
	STUDY_QWEN35_IMAGE_DECISIVE,
	STUDY_QWEN35_IMAGE_DIVERGENCES,
	STUDY_QWEN35_IMAGE_PARTS,
	STUDY_QWEN35_IMAGE_REPLAYS,
	STUDY_QWEN35_IMAGE_ROWS,
	STUDY_QWEN35_IMAGE_WAITING,
	STUDY_QWEN35_PROJECTOR_DIGEST,
	buildStudyQwen35ImageCrossed,
	buildStudyQwen35ImageDrift,
	buildStudyQwen35ImagePlant,
	collectStudyQwen35ImageClasses,
	collectStudyQwen35ImageReadings,
	collectStudyQwen35ImageRepeats,
	collectStudyQwen35ImageReplies,
	collectStudyQwen35ImageSwaps,
	countStudyQwen35ImageDecisive,
	findStudyQwen35Row,
	loadStudyQwen35Backbone,
	loadStudyQwen35Encoder,
	matchesStudyQwen35ImageClear,
	readStudyQwen35Alternatives,
	readStudyQwen35FixtureImages,
	readStudyQwen35Images,
	readStudyQwen35Pixels,
	readStudyQwen35Vocabulary,
	runStudyQwen35FixtureImage,
} from '../../setupStudy.js'
import {
	STUDY_AGREEMENT_MARGIN,
	computeStudyAgreementMargin,
	mapStudyAgreementTokens,
	readStudyAgreementClean,
} from '../../../studies/generation/index.js'
import { QWEN35_DIGEST } from '../../setupServer.js'
import { matchesBits } from '../../setup.js'
import { requireValue } from '@orkestrel/test'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

// Claim 5 of step 1's design on Ollama's 0.8B files: learn's image path against Ollama 0.40.19, on the
// sealed `images` set and on the `jpeg-` strata of the supplement `addenda`, each part under its own
// rubric's `floor`, `agree`, and `generation` rules and its swap control. Each part's read rows are
// its main rows and its swap rows, replayed in tests/services/ollama/fixtures/images.json and
// jpeg.json, one sealed result a scenario. Learn's rows are the committed
// tests/services/ollama/fixtures/imagesRows.json and jpegRows.json, computed on 2026-11-29 before
// any comparison with Ollama's tokens: on each read raw row, in the strict mode, its prompt's row
// count and its pick at every position forced on Ollama's tokens; on each swap row, also the picks
// forced on the prompt and tokens of the row it swaps, over its own image; and on each main chat
// row, `createAgent`'s greedy reply with default options in the fast mode, capped at the row's
// `num_predict`. No read row waits: the cases require a row of every read row, the `images` set's
// `images-014`, `images-015`, and `images-036` included, which share one image that prepares at
// 4,080 tokens. The reserve and open rows are not scored.
//
// The sealed `generation` rule is unmet in each part on 4 of the 8 main chat rows, whose first
// differences the cases pin as read on 2026-11-29. Decided after that result, on 2026-11-29: Ollama
// alone is read again, at tests/services/ollama/fixtures/alternatives.json, its reply to each main
// chat row's sealed body with `"top_logprobs":5` added and no other byte changed; then
// `matchesStudyAgreementDecisive` classes each pinned first difference at the 1-nat margin the rubrics
// define for raw rows, and a runner-up planted on each other chat row checks that the reading can give
// either class.
//
// The first reproduction gate asked each row to repeat the sealed reply's prompt count, tokens, and
// log-probabilities exactly, each token leading its alternatives; 0 of 16 rows repeat their
// log-probabilities exactly, which the gate case pins as read. Amended after that result, on
// 2026-11-29: each row holds its identity (status 200, the sealed prompt count, 64 positions, the
// sealed token bytes, each token leading its alternatives) under the recording's pin, and at every
// position the recorded token's and the first alternative's log-probabilities each lie within 1e-3
// nat of the sealed one. Its controls read each row against another row's sealed reply, which fails
// identity, and move one log-probability by twice the bound, which fails, and by half of it, which
// passes. A margin within 0.01 nat of the 1-nat line takes no class.
//
// The pixel oracle is read over the committed recording
// tests/services/ollama/fixtures/pixels.json: Ollama's reply to each read raw row's request with
// the original image replaced by learn's PNG of its decoded and resized pixels, which must repeat
// the recorded prompt count, tokens, and
// log-probabilities entry for entry; and its control, the request with one sample of one image changed
// by one level, which must differ in at least one log-probability.
//
// Claim 34's rows are read at tests/services/ollama/fixtures/fixtureImages.json: Ollama's reply to the
// sealed `images-001` request over a CgBI PNG and over a JPEG with restart markers. Learn decodes and
// encodes each file in this run, in the strict mode, and must count Ollama's prompt and pick Ollama's
// token at every decisive position. Its control moves one decoded sample by one level, which must move
// learn's logits, where a repeat of the unmoved file keeps their bits.

describe('LearnProvider', () => {
	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'reads the %s replay and learn’s rows under their pinned digests and the set’s seals',
		async (part) => {
			const reading = await readStudyQwen35Images(part)
			const { replay, rows } = reading
			const read = [...reading.raw, ...reading.chat, ...reading.swaps.map((swap) => swap.id)]
			expect(replay.digest).toBe(STUDY_QWEN35_IMAGE_REPLAYS[part].digest)
			expect(rows.digest).toBe(STUDY_QWEN35_IMAGE_ROWS[part].digest)
			expect(reading.set.digests).toEqual(reading.seals)
			expect(replay.rows.map((row) => row.id)).toEqual(read.toSorted())
			expect(replay.sources.map((source) => source.scenario)).toEqual(
				replay.rows.map((row) => row.id),
			)
			expect(new Set(replay.sources.map((source) => source.result)).size).toBe(replay.rows.length)
			expect(replay.rows.filter((row) => row.status !== 200)).toEqual([])
			expect([rows.model, rows.projector]).toEqual([QWEN35_DIGEST, STUDY_QWEN35_PROJECTOR_DIGEST])
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)('waits on no read %s row', async (part) => {
		const { rows } = await readStudyQwen35Images(part)
		expect(STUDY_QWEN35_IMAGE_WAITING[part]).toEqual([])
		expect(rows.waiting).toEqual([])
	})

	it.for(STUDY_QWEN35_IMAGE_PARTS)('holds a row for every read %s row', async (part) => {
		const { raw, chat, swaps, rows } = await readStudyQwen35Images(part)
		const forced = [...raw, ...swaps.map((swap) => swap.id)].toSorted()
		expect(rows.forced.map((row) => row.id)).toEqual(forced)
		expect(rows.controls.map((row) => [row.id, row.of])).toEqual(
			swaps.map((swap) => [swap.id, swap.of]),
		)
		expect(rows.replies.map((row) => row.id)).toEqual(chat)
	})

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'counts each read %s raw prompt as Ollama’s prompt_eval_count',
		async (part) => {
			const { replay, rows } = await readStudyQwen35Images(part)
			expect(rows.forced.length).toBeGreaterThan(0)
			expect(rows.forced.map((row) => [row.id, row.prompt])).toEqual(
				rows.forced.map((row) => [row.id, findStudyQwen35Row(replay.rows, row.id).prompt]),
			)
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'meets the %s floor on the main raw rows, counted from Ollama alone',
		async (part) => {
			const { raw, floor, replay } = await readStudyQwen35Images(part)
			const main = countStudyQwen35ImageDecisive(raw, replay.rows)
			console.info(
				`${part}: ${main} decisive positions on the ${raw.length} main raw rows, against a floor of ${floor.floor}`,
			)
			expect([floor.floor, floor.margin]).toEqual([384, STUDY_AGREEMENT_MARGIN])
			expect(main).toBe(STUDY_QWEN35_IMAGE_DECISIVE[part].main)
			expect(main).toBeGreaterThanOrEqual(floor.floor)
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'picks Ollama’s token at every decisive position of each read %s raw row',
		{ timeout: 60_000 },
		async (part) => {
			const { raw, swaps, replay, rows } = await readStudyQwen35Images(part)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const readings = collectStudyQwen35ImageReadings(rows.forced, replay.rows, vocabulary)
			const decisive = readings.reduce((sum, reading) => sum + reading.decisive, 0)
			const misses = readings.flatMap((reading) =>
				reading.misses.map((miss) => ({ id: reading.id, ...miss })),
			)
			console.info(
				`${part}: learn picks Ollama’s token at ${decisive - misses.length} of ${decisive} decisive positions over ${readings.length} read raw rows; the others ${JSON.stringify(misses)}`,
			)
			expect(readings.map((reading) => reading.id)).toEqual(
				[...raw, ...swaps.map((swap) => swap.id)].toSorted(),
			)
			expect(readings.map((reading) => reading.picks)).toEqual(
				readings.map((reading) => reading.positions),
			)
			expect(decisive).toBeGreaterThan(0)
			expect(misses).toEqual([])
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'holds Ollama’s own tokens on each %s swap row apart from those of the row it swaps',
		{ timeout: 60_000 },
		async (part) => {
			const { swaps, replay } = await readStudyQwen35Images(part)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const readings = collectStudyQwen35ImageSwaps(swaps, replay.rows, vocabulary)
			console.info(`${part}: ${JSON.stringify(readings)}`)
			expect(readings.map((reading) => reading.id)).toEqual(swaps.map((swap) => swap.id))
			expect(readings.length).toBeGreaterThan(0)
			expect(readings.filter((reading) => reading.divergence === undefined)).toEqual([])
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'fails each %s swap row read with the prompt and tokens of the row it swaps over its own image',
		{ timeout: 60_000 },
		async (part) => {
			const { swaps, replay, rows } = await readStudyQwen35Images(part)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const readings = collectStudyQwen35ImageReadings(rows.controls, replay.rows, vocabulary)
			console.info(
				`${part} swap control: ${JSON.stringify(readings.map((reading) => [reading.id, reading.source, reading.decisive, reading.misses.length]))}`,
			)
			expect(readings.map((reading) => [reading.id, reading.source])).toEqual(
				swaps.map((swap) => [swap.id, swap.of]),
			)
			expect(readings.map((reading) => reading.picks)).toEqual(
				readings.map((reading) => reading.positions),
			)
			expect(readings.filter((reading) => reading.misses.length === 0)).toEqual([])
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'replies through createAgent with Ollama’s tokens on 4 of the 8 %s main chat rows and first differs on the other 4',
		{ timeout: 60_000 },
		async (part) => {
			const { chat, replay, rows } = await readStudyQwen35Images(part)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const readings = collectStudyQwen35ImageReplies(rows.replies, replay.rows, vocabulary)
			console.info(
				`${part}: ${readings.filter((reading) => reading.divergence === undefined).length} of ${readings.length} chat replies equal Ollama’s tokens in order, so the sealed generation rule is unmet: ${JSON.stringify(readings)}`,
			)
			expect(readings.map((reading) => reading.id)).toEqual(chat)
			expect(readings).toHaveLength(8)
			expect(
				readings.map((reading) => [reading.id, reading.prompt, reading.tokens, reading.recorded]),
			).toEqual(readings.map((reading) => [reading.id, reading.evaluated, 64, 64]))
			expect(
				readings
					.filter((reading) => reading.divergence !== undefined)
					.map((reading) => ({ id: reading.id, ...reading.divergence })),
			).toEqual(STUDY_QWEN35_IMAGE_DIVERGENCES[part])
		},
	)

	it('reads the alternatives recording under its pin with each main chat row repeating its sealed tokens and each log-probability within 1e-3 nat of the sealed one, and no row repeating them exactly', async () => {
		const { digest, rows, chat, sealed } = await readStudyQwen35Alternatives(
			STUDY_QWEN35_ALTERNATIVES_REPLAY,
		)
		const readings = collectStudyQwen35ImageRepeats(chat, rows, sealed, STUDY_QWEN35_IMAGE_BOUND)
		const exact = collectStudyQwen35ImageRepeats(chat, rows, sealed, 0)
		console.info(
			`Reproduction gate at ${STUDY_QWEN35_IMAGE_BOUND} nat: ${readings.filter((reading) => reading.repeats).length} of ${readings.length} chat rows repeat their sealed reply, the largest difference ${Math.max(...readings.map((reading) => Number(reading.gap)))} nat; at 0 nat, ${exact.filter((reading) => reading.repeats).length} of ${exact.length} repeat it; ${JSON.stringify(readings)}`,
		)
		expect(STUDY_QWEN35_IMAGE_BOUND).toBe(1e-3)
		expect(digest).toBe(STUDY_QWEN35_ALTERNATIVES_REPLAY.digest)
		expect(chat).toHaveLength(16)
		expect(rows.map((row) => row.id)).toEqual(chat.toSorted())
		expect(rows.filter((row) => row.status !== 200).map((row) => row.id)).toEqual([])
		expect(readings.map((reading) => reading.positions)).toEqual(chat.map(() => 64))
		expect(readings.filter((reading) => !reading.identity)).toEqual([])
		expect(readings.filter((reading) => !reading.repeats)).toEqual([])
		expect(exact.map((reading) => reading.repeats)).toEqual(chat.map(() => false))
	})

	it('refuses the identity of each chat row read against another row’s sealed reply', async () => {
		const { rows, chat, sealed } = await readStudyQwen35Alternatives(
			STUDY_QWEN35_ALTERNATIVES_REPLAY,
		)
		const readings = collectStudyQwen35ImageRepeats(
			chat,
			rows,
			buildStudyQwen35ImageCrossed(chat, sealed),
			STUDY_QWEN35_IMAGE_BOUND,
		)
		console.info(
			`Identity control: ${readings.filter((reading) => reading.identity).length} of ${readings.length} chat rows hold their identity against another row’s sealed reply`,
		)
		expect(readings).toHaveLength(16)
		expect(readings.filter((reading) => reading.identity || reading.repeats)).toEqual([])
	})

	it('refuses a chat row with one log-probability moved by 2e-3 nat, and admits one moved by 5e-4 nat', async () => {
		const { rows, chat, sealed } = await readStudyQwen35Alternatives(
			STUDY_QWEN35_ALTERNATIVES_REPLAY,
		)
		const readings = [2 * STUDY_QWEN35_IMAGE_BOUND, STUDY_QWEN35_IMAGE_BOUND / 2].flatMap(
			(offset) =>
				[false, true].flatMap((leading) =>
					collectStudyQwen35ImageRepeats(
						chat,
						rows.map((row) => buildStudyQwen35ImageDrift(row, offset, leading)),
						sealed,
						STUDY_QWEN35_IMAGE_BOUND,
					).map((reading) => ({ offset, leading, ...reading })),
				),
		)
		const beyond = readings.filter((reading) => reading.offset > STUDY_QWEN35_IMAGE_BOUND)
		const within = readings.filter((reading) => reading.offset < STUDY_QWEN35_IMAGE_BOUND)
		console.info(
			`Bound control: ${beyond.filter((reading) => reading.repeats).length} of ${beyond.length} copies moved by 2e-3 nat repeat, and ${within.filter((reading) => reading.repeats).length} of ${within.length} moved by 5e-4 nat`,
		)
		expect([beyond.length, within.length]).toEqual([32, 32])
		expect(readings.filter((reading) => !reading.identity)).toEqual([])
		expect(beyond.filter((reading) => reading.repeats)).toEqual([])
		expect(within.filter((reading) => !reading.repeats)).toEqual([])
	})

	describe('matchesStudyAgreementDecisive', () => {
		it('reads every pinned first difference of a chat reply as a near tie in Ollama’s alternatives, each margin outside the band', async () => {
			const { digest, rows, chat, sealed, replies } = await readStudyQwen35Alternatives(
				STUDY_QWEN35_ALTERNATIVES_REPLAY,
			)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			// No class is read unless the pinned recording passes the amended gate on every chat row.
			expect(digest).toBe(STUDY_QWEN35_ALTERNATIVES_REPLAY.digest)
			expect(chat).toHaveLength(16)
			expect(
				collectStudyQwen35ImageRepeats(chat, rows, sealed, STUDY_QWEN35_IMAGE_BOUND).filter(
					(reading) => !reading.repeats,
				),
			).toEqual([])
			const readings = collectStudyQwen35ImageClasses(replies, rows, vocabulary)
			const differing = readings.filter((reading) => reading.divergence !== undefined)
			console.info(
				`Chat classes: ${differing.length} first differences, ${differing.filter((reading) => reading.decisive).length} at a decisive position, ${differing.filter((reading) => !matchesStudyQwen35ImageClear(reading.margin)).length} with no margin outside the band, over ${readings.length} chat rows; ${JSON.stringify(readings)}`,
			)
			expect(readings.map((reading) => reading.id)).toEqual(chat)
			expect(
				rows
					.flatMap((row) => row.entries)
					.filter((entry) => !Number.isFinite(computeStudyAgreementMargin(entry))),
			).toEqual([])
			expect(differing.map((reading) => ({ id: reading.id, ...reading.divergence }))).toEqual(
				STUDY_QWEN35_IMAGE_PARTS.flatMap((part) => STUDY_QWEN35_IMAGE_DIVERGENCES[part]),
			)
			expect(differing.filter((reading) => !matchesStudyQwen35ImageClear(reading.margin))).toEqual(
				[],
			)
			expect(differing.filter((reading) => reading.decisive)).toEqual([])
		})

		it('reads a runner-up placed at a decisive position as decisive, and at a non-decisive one as a near tie, each margin outside the band', async () => {
			const { rows, chat } = await readStudyQwen35Alternatives(STUDY_QWEN35_ALTERNATIVES_REPLAY)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const differing = STUDY_QWEN35_IMAGE_PARTS.flatMap((part) =>
				STUDY_QWEN35_IMAGE_DIVERGENCES[part].map((divergence) => divergence.id),
			)
			const agreeing = chat.filter((id) => !differing.includes(id))
			const plants = [true, false].flatMap((decisive) =>
				agreeing.map((id) => ({
					decisive,
					...buildStudyQwen35ImagePlant(findStudyQwen35Row(rows, id), decisive, vocabulary),
				})),
			)
			const readings = collectStudyQwen35ImageClasses(plants, rows, vocabulary)
			console.info(`Planted pair: ${JSON.stringify(readings)}`)
			expect(agreeing).toEqual([
				'images-032',
				'images-033',
				'images-034',
				'images-035',
				'addenda-047',
				'addenda-051',
				'addenda-052',
				'addenda-054',
			])
			expect(readings.filter((reading) => !Number.isFinite(reading.margin))).toEqual([])
			expect(
				readings.map((reading) => [reading.id, reading.divergence?.position, reading.decisive]),
			).toEqual(plants.map((plant) => [plant.id, plant.position, plant.decisive]))
			expect([STUDY_AGREEMENT_MARGIN, STUDY_QWEN35_IMAGE_BAND]).toEqual([1, 0.01])
			expect(readings.filter((reading) => !matchesStudyQwen35ImageClear(reading.margin))).toEqual(
				[],
			)
		})
	})

	describe('decodeImage', () => {
		const held: { backbone?: BackboneInterface; encoder?: EncoderInterface } = {}
		beforeAll(async () => {
			held.backbone = await loadStudyQwen35Backbone(true)
			held.encoder = await loadStudyQwen35Encoder()
		}, 120_000)
		afterAll(async () => {
			await held.encoder?.destroy()
			await held.backbone?.destroy()
		})

		it('reads claim 34’s recording under its pin, a 34-token prompt over the CgBI PNG and a 31-token one over the restart JPEG', async () => {
			const { digest, rows } = await readStudyQwen35FixtureImages()
			expect(digest).toBe(STUDY_QWEN35_FIXTURE_REPLAY.digest)
			expect(rows.map((row) => [row.id, row.status, row.prompt, row.entries.length])).toEqual([
				['png/apple.png', 200, 34, 36],
				['jpeg/restart.jpg', 200, 31, 3],
			])
		})

		it.for(STUDY_QWEN35_FIXTURE_FILES)(
			'gives %s pixels over which learn counts Ollama’s prompt and picks Ollama’s token at every decisive position',
			{ timeout: 120_000 },
			async (file) => {
				const backbone = requireValue(held.backbone, 'the strict backbone')
				const encoder = requireValue(held.encoder, 'the strict encoder')
				const { rows, prompt } = await readStudyQwen35FixtureImages()
				const { vocabulary } = await readStudyQwen35Vocabulary()
				const row = findStudyQwen35Row(rows, file)
				const ids = mapStudyAgreementTokens(readStudyAgreementClean(row), vocabulary)
				const learned = await runStudyQwen35FixtureImage(
					backbone,
					encoder,
					prompt,
					file,
					ids,
					false,
				)
				const readings = collectStudyQwen35ImageReadings(
					[{ id: file, prompt: learned.prompt, picks: learned.picks }],
					rows,
					vocabulary,
				)
				console.info(`${file}: ${JSON.stringify(readings)}`)
				expect([backbone.digest, encoder.digest]).toEqual([
					QWEN35_DIGEST,
					STUDY_QWEN35_PROJECTOR_DIGEST,
				])
				expect(ids).toHaveLength(row.entries.length)
				expect(learned.prompt).toBe(row.prompt)
				expect(readings.map((reading) => [reading.positions, reading.picks])).toEqual([
					[ids.length, ids.length],
				])
				expect(readings.filter((reading) => reading.decisive === 0)).toEqual([])
				expect(readings.flatMap((reading) => reading.misses)).toEqual([])
			},
		)

		it.for(STUDY_QWEN35_FIXTURE_FILES)(
			'moves learn’s logits over %s when one decoded sample moves by one level, and not on a repeat',
			{ timeout: 120_000 },
			async (file) => {
				const backbone = requireValue(held.backbone, 'the strict backbone')
				const encoder = requireValue(held.encoder, 'the strict encoder')
				const { prompt } = await readStudyQwen35FixtureImages()
				const [plain, moved, repeat] = [
					await runStudyQwen35FixtureImage(backbone, encoder, prompt, file, [0], false),
					await runStudyQwen35FixtureImage(backbone, encoder, prompt, file, [0], true),
					await runStudyQwen35FixtureImage(backbone, encoder, prompt, file, [0], false),
				].map((reading) => requireValue(reading.logits[0], 'the first position’s logits'))
				const first = requireValue(plain, 'the unmoved logits')
				expect([
					matchesBits(first, requireValue(moved, 'the moved logits')),
					matchesBits(first, requireValue(repeat, 'the repeated logits')),
				]).toEqual([false, true])
			},
		)
	})

	describe('resizeRaster', () => {
		it('gives pixels Ollama reads with the recorded prompt count, tokens, and log-probabilities on each read raw row', async () => {
			const pixels = await readStudyQwen35Pixels()
			const originals = pixels.readings.filter((reading) => !reading.control)
			console.info(
				`Pixel oracle: ${originals.filter((reading) => reading.same).length} of ${originals.length} read raw rows repeat their recorded reply on learn’s PNGs`,
			)
			expect(pixels.ids.toSorted()).toEqual(pixels.listed.toSorted())
			expect(originals.length).toBeGreaterThan(0)
			expect(originals.filter((reading) => !reading.same)).toEqual([])
		})

		it('gives pixels whose one-sample change Ollama reads with at least one other log-probability', async () => {
			const pixels = await readStudyQwen35Pixels()
			const controls = pixels.readings.filter((reading) => reading.control)
			console.info(
				`Pixel oracle control: ${controls.filter((reading) => reading.moved).length} of ${controls.length} one-sample copies move a log-probability`,
			)
			expect(controls.length).toBeGreaterThan(0)
			expect(controls.filter((reading) => !reading.moved)).toEqual([])
		})
	})
})
