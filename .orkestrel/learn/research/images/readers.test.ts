// Checks claim 5's readers in tests/setupStudy.ts before the cases run, and scores nothing: it reads
// no comparison of learn's picks or replies with Ollama's tokens. It reads both parts through
// readStudyQwen35Images, checks the pins, the seals, and the rows each rows file holds; counts the
// decisive positions and reads the swap rows from Ollama's replay alone; matches the pixel rows the
// readers list against the oracle's request files; and drives each collector over planted inputs built
// from Ollama's replay alone, once where it must read agreement and once where it must read a miss.
// Run from learn's root, through the execution lane, after the block is inserted:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/readers.test.ts
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import {
	mapStudyAgreementTokens,
	readStudyAgreementClean,
} from '../../../studies/generation/index.js'
import {
	STUDY_QWEN35_IMAGE_DECISIVE,
	STUDY_QWEN35_IMAGE_PARTS,
	STUDY_QWEN35_IMAGE_REPLAYS,
	STUDY_QWEN35_IMAGE_ROWS,
	STUDY_QWEN35_IMAGE_WAITING,
	collectStudyQwen35ImageReadings,
	collectStudyQwen35ImageReplies,
	collectStudyQwen35ImageSwaps,
	collectStudyQwen35PixelReadings,
	collectStudyQwen35PixelRows,
	countStudyQwen35ImageDecisive,
	findStudyQwen35Row,
	parseStudyQwen35ImageRows,
	readStudyQwen35Images,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()

it('reads each part, its pins and rows, and drives each collector on planted inputs', { timeout: 200_000 }, async () => {
	const { vocabulary } = await readStudyQwen35Vocabulary()
	const manifest = parseJSON(
		await readFile(join(ROOT, 'tmp', 'studies', 's1-image-read', 'oracle', 'manifest.json'), 'utf8'),
	)
	const written = (isRecord(manifest) && isArray(manifest.requests) ? manifest.requests : [])
		.filter(isRecord)
		.map((request) => String(request.row))
	const listed: string[] = []
	for (const part of STUDY_QWEN35_IMAGE_PARTS) {
		const reading = await readStudyQwen35Images(part)
		const { replay, rows, raw, chat, swaps } = reading
		const waiting = STUDY_QWEN35_IMAGE_WAITING[part]
		const read = [...raw, ...chat, ...swaps.map((swap) => swap.id)].toSorted()
		expect(replay.digest).toBe(STUDY_QWEN35_IMAGE_REPLAYS[part].digest)
		expect(rows.digest).toBe(STUDY_QWEN35_IMAGE_ROWS[part].digest)
		expect(reading.set.digests).toEqual(reading.seals)
		expect(replay.rows.map((row) => row.id)).toEqual(read)
		expect(rows.waiting.map((row) => row.id)).toEqual(waiting)
		expect(rows.forced.map((row) => row.id)).toEqual(
			[...raw, ...swaps.map((swap) => swap.id)].filter((id) => !waiting.includes(id)).toSorted(),
		)
		expect(rows.controls.map((row) => [row.id, row.of])).toEqual(swaps.map((swap) => [swap.id, swap.of]))
		expect(rows.replies.map((row) => row.id)).toEqual(chat.filter((id) => !waiting.includes(id)))
		const main = countStudyQwen35ImageDecisive(raw, replay.rows)
		const answered = countStudyQwen35ImageDecisive(
			raw.filter((id) => !waiting.includes(id)),
			replay.rows,
		)
		expect({ main, answered }).toEqual(STUDY_QWEN35_IMAGE_DECISIVE[part])
		const apart = collectStudyQwen35ImageSwaps(swaps, replay.rows, vocabulary)
		expect(apart.filter((entry) => entry.divergence === undefined)).toEqual([])
		// A refused text: one member renamed, and one undeclared member added.
		const text = await readFile(STUDY_QWEN35_IMAGE_ROWS[part].path, 'utf8')
		expect(parseStudyQwen35ImageRows(text)).toBeDefined()
		expect(parseStudyQwen35ImageRows(text.replace('"picks"', '"pick"'))).toBeUndefined()
		expect(parseStudyQwen35ImageRows(text.replace('"version"', '"extra": 1, "version"'))).toBeUndefined()
		// Planted forced rows from Ollama's own ids: agreement, and a miss where each pick moves by one.
		const planted = [...raw, ...swaps.map((swap) => swap.id)].map((id) => {
			const recorded = findStudyQwen35Row(replay.rows, id)
			return {
				id,
				prompt: recorded.prompt,
				picks: mapStudyAgreementTokens(readStudyAgreementClean(recorded), vocabulary),
			}
		})
		const agreed = collectStudyQwen35ImageReadings(planted, replay.rows, vocabulary)
		expect(agreed.flatMap((entry) => entry.misses)).toEqual([])
		expect(agreed.filter((entry) => entry.picks !== entry.positions)).toEqual([])
		const moved = collectStudyQwen35ImageReadings(
			planted.map((row) => ({ ...row, picks: row.picks.map((pick) => pick + 1) })),
			replay.rows,
			vocabulary,
		)
		expect(moved.filter((entry) => entry.misses.length !== entry.decisive)).toEqual([])
		expect(moved.reduce((sum, entry) => sum + entry.misses.length, 0)).toBeGreaterThan(0)
		// A swap read of the `of` row's own picks agrees, and one of the swap row's picks misses.
		const crossed = swaps.map((swap) => ({
			id: swap.id,
			of: swap.of,
			prompt: 0,
			picks: findStudyPicks(planted, swap.of),
		}))
		expect(
			collectStudyQwen35ImageReadings(crossed, replay.rows, vocabulary).flatMap((entry) => entry.misses),
		).toEqual([])
		const own = swaps.map((swap) => ({
			id: swap.id,
			of: swap.of,
			prompt: 0,
			picks: findStudyPicks(planted, swap.id),
		}))
		expect(
			collectStudyQwen35ImageReadings(own, replay.rows, vocabulary).filter((entry) => entry.misses.length === 0),
		).toEqual([])
		// Planted replies from Ollama's own ids: equal, and apart with one token dropped.
		const replies = chat.map((id) => {
			const recorded = findStudyQwen35Row(replay.rows, id)
			return {
				id,
				prompt: recorded.prompt,
				tokens: mapStudyAgreementTokens(recorded.entries, vocabulary),
				reason: 'limit',
			}
		})
		expect(
			collectStudyQwen35ImageReplies(replies, replay.rows, vocabulary).filter((entry) => entry.divergence !== undefined),
		).toEqual([])
		expect(
			collectStudyQwen35ImageReplies(
				replies.map((reply) => ({ ...reply, tokens: reply.tokens.slice(0, -1) })),
				replay.rows,
				vocabulary,
			).filter((entry) => entry.divergence === undefined),
		).toEqual([])
		// The pixel readings over the originals themselves read the same and unmoved; over a copy with
		// one log-probability changed, apart and moved.
		const pixels = collectStudyQwen35PixelRows(
			reading.requests,
			[...raw, ...swaps.map((swap) => swap.id)].toSorted(),
		)
		listed.push(...pixels.map((row) => row.id))
		const echoed = pixels.map((row) => ({ ...findStudyQwen35Row(replay.rows, row.source), id: row.id }))
		const same = collectStudyQwen35PixelReadings(pixels, echoed, replay.rows)
		expect(same.filter((entry) => !entry.same || entry.moved)).toEqual([])
		const nudged = echoed.map((row) => ({
			...row,
			entries: row.entries.map((entry, index) =>
				index === 0 ? { ...entry, logprob: entry.logprob - 1e-9 } : entry,
			),
		}))
		expect(
			collectStudyQwen35PixelReadings(pixels, nudged, replay.rows).filter((entry) => entry.same || !entry.moved),
		).toEqual([])
		console.log(
			JSON.stringify({
				part,
				read: read.length,
				raw: raw.length,
				chat: chat.length,
				swaps: swaps.map((swap) => [swap.id, swap.of]),
				forced: rows.forced.length,
				replies: rows.replies.length,
				main,
				answered,
				apart: apart.map((entry) => [entry.id, entry.divergence?.position]),
				decisive: agreed.reduce((sum, entry) => sum + entry.decisive, 0),
				pixels: pixels.length,
			}),
		)
	}
	expect(listed.toSorted()).toEqual(written.toSorted())
	console.log(JSON.stringify({ listed: listed.length, written: written.length }))
})

function findStudyPicks(
	rows: ReadonlyArray<Readonly<{ id: string; picks: readonly number[] }>>,
	id: string,
): readonly number[] {
	return findStudyQwen35Row(rows, id).picks
}
