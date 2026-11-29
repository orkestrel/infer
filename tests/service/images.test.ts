import {
	STUDY_QWEN35_IMAGE_DECISIVE,
	STUDY_QWEN35_IMAGE_PARTS,
	STUDY_QWEN35_IMAGE_REPLAYS,
	STUDY_QWEN35_IMAGE_ROWS,
	STUDY_QWEN35_IMAGE_WAITING,
	STUDY_QWEN35_PROJECTOR_DIGEST,
	collectStudyQwen35ImageReadings,
	collectStudyQwen35ImageReplies,
	collectStudyQwen35ImageSwaps,
	countStudyQwen35ImageDecisive,
	findStudyQwen35Row,
	readStudyQwen35Images,
	readStudyQwen35Pixels,
	readStudyQwen35Vocabulary,
} from '../setupStudy.js'
import { STUDY_AGREEMENT_MARGIN } from '../../studies/generation/index.js'
import { QWEN35_DIGEST } from '../setupServer.js'
import { describe, expect, it } from 'vitest'

// Claim 5 of step 1's design on Ollama's 0.8B files: learn's image path against Ollama 0.40.19, on the
// sealed `images` set and on the `jpeg-` strata of the supplement `addenda`, each part under its own
// rubric's `floor`, `agree`, and `generation` rules and its swap control. Each part's read rows are
// its main rows and its swap rows, replayed in tests/service/fixtures/images.json and jpeg.json, one
// sealed result a scenario. Learn's rows are the committed tests/service/fixtures/imagesRows.json and
// jpegRows.json, computed on 2026-11-29 before any comparison with Ollama's tokens: on each read raw
// row, in the strict mode, its prompt's row count and its pick at every position forced on Ollama's
// tokens; on each swap row, also the picks forced on the prompt and tokens of the row it swaps, over
// its own image; and on each main chat row, `createAgent`'s greedy reply with default options in the
// fast mode, capped at the row's `num_predict`. The `images` set's rows `images-014`, `images-015`,
// and `images-036` share one image that prepares at 4,080 tokens and wait unread, so claim 5 cannot
// close on this reading. The reserve and open rows are not scored.
//
// The pixel oracle is read over a recording a later run writes at tests/service/fixtures/pixels.json:
// Ollama's reply to each read raw row's request with the original image replaced by learn's PNG of its
// decoded and resized pixels, which must repeat the recorded prompt count, tokens, and
// log-probabilities entry for entry; and its control, the request with one sample of one image changed
// by one level, which must differ in at least one log-probability. Its cases fail until that recording
// exists.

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

	it('waits on images-014, images-015, and images-036 alone, each with its reason', async () => {
		const images = await readStudyQwen35Images('images')
		const jpeg = await readStudyQwen35Images('jpeg')
		expect(STUDY_QWEN35_IMAGE_WAITING).toEqual({
			images: ['images-014', 'images-015', 'images-036'],
			jpeg: [],
		})
		expect(images.rows.waiting.map((row) => row.id)).toEqual(STUDY_QWEN35_IMAGE_WAITING.images)
		expect(jpeg.rows.waiting).toEqual(STUDY_QWEN35_IMAGE_WAITING.jpeg)
		expect(images.rows.waiting.filter((row) => !row.reason.includes('4,080 tokens'))).toEqual([])
	})

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'holds a row for every read %s row it does not wait on',
		async (part) => {
			const { raw, chat, swaps, rows } = await readStudyQwen35Images(part)
			const waiting = STUDY_QWEN35_IMAGE_WAITING[part]
			const forced = [...raw, ...swaps.map((swap) => swap.id)]
				.filter((id) => !waiting.includes(id))
				.toSorted()
			expect(rows.forced.map((row) => row.id)).toEqual(forced)
			expect(rows.controls.map((row) => [row.id, row.of])).toEqual(
				swaps.map((swap) => [swap.id, swap.of]),
			)
			expect(rows.replies.map((row) => row.id)).toEqual(chat.filter((id) => !waiting.includes(id)))
		},
	)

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
		'meets the %s floor on the main raw rows it reads, counted from Ollama alone',
		async (part) => {
			const { raw, floor, replay } = await readStudyQwen35Images(part)
			const waiting = STUDY_QWEN35_IMAGE_WAITING[part]
			const main = countStudyQwen35ImageDecisive(raw, replay.rows)
			const answered = countStudyQwen35ImageDecisive(
				raw.filter((id) => !waiting.includes(id)),
				replay.rows,
			)
			console.info(
				`${part}: ${main} decisive positions on the ${raw.length} main raw rows, ${answered} on those learn does not wait on, against a floor of ${floor.floor}`,
			)
			expect([floor.floor, floor.margin]).toEqual([384, STUDY_AGREEMENT_MARGIN])
			expect({ main, answered }).toEqual(STUDY_QWEN35_IMAGE_DECISIVE[part])
			expect(answered).toBeGreaterThanOrEqual(floor.floor)
		},
	)

	it.for(STUDY_QWEN35_IMAGE_PARTS)(
		'picks Ollama’s token at every decisive position of each %s raw row it does not wait on',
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
				[...raw, ...swaps.map((swap) => swap.id)]
					.filter((id) => !STUDY_QWEN35_IMAGE_WAITING[part].includes(id))
					.toSorted(),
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
		'replies through createAgent with the tokens of Ollama’s chat reply on each %s main chat row it does not wait on',
		{ timeout: 60_000 },
		async (part) => {
			const { chat, replay, rows } = await readStudyQwen35Images(part)
			const { vocabulary } = await readStudyQwen35Vocabulary()
			const readings = collectStudyQwen35ImageReplies(rows.replies, replay.rows, vocabulary)
			console.info(
				`${part}: ${readings.filter((reading) => reading.divergence === undefined).length} of ${readings.length} chat replies equal Ollama’s tokens in order: ${JSON.stringify(readings)}`,
			)
			expect(readings.map((reading) => reading.id)).toEqual(
				chat.filter((id) => !STUDY_QWEN35_IMAGE_WAITING[part].includes(id)),
			)
			expect(readings.length).toBeGreaterThan(0)
			expect(readings.map((reading) => [reading.id, reading.prompt])).toEqual(
				readings.map((reading) => [reading.id, reading.evaluated]),
			)
			expect(readings.map((reading) => [reading.id, reading.tokens, reading.divergence])).toEqual(
				readings.map((reading) => [reading.id, reading.recorded, undefined]),
			)
		},
	)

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
