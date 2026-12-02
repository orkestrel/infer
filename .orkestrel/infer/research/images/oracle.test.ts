// Writes the pixel oracle's files for claim 5: for each image of the read raw rows of the `images` set
// and the supplement's `jpeg-` strata, the waiting rows' images included, learn's decoded and resized
// pixels as a PNG, and a control copy with one sample of one pixel changed by one level; and for each
// read raw row, the sealed request with its images replaced by those PNGs, and one control request per
// image with that image replaced by its control copy. It reads each PNG back through learn's decoder,
// reads no reply, and runs no model. It writes under tmp/studies/s1-image-read/oracle/ only.
// Separately, from Ollama's replay alone, it counts the entries of each chat row whose bytes map to
// one of learn's ids, which a reply comparison needs.
// Run from learn's root, through the execution lane, after the replays are written:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/oracle.test.ts
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { crc32, deflateSync } from 'node:zlib'
import { decodeBase64 } from '@orkestrel/codec'
import { isArray, isString } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import * as learn from '../../../src/core/index.js'
import { createFileSource } from '../../../src/server/index.js'
import { renderStudyAgreementKey } from '../../../studies/generation/index.js'
import { QWEN35_ROOT } from '../../../tests/setupServer.js'
import {
	findStudyQwen35Body,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyQwen35Set,
	readStudyQwen35SetRequests,
	readStudyQwen35Strata,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const ORACLE = join(ROOT, 'tmp', 'studies', 's1-image-read', 'oracle')
const FIXTURES = join(ROOT, 'tests', 'service', 'fixtures')
const PARTS = [
	{ part: 'images', set: 'images' },
	{ part: 'jpeg', set: 'addenda' },
] as const

function computeDigest(bytes: Uint8Array | string): string {
	return createHash('sha256').update(bytes).digest('hex')
}

function buildChunk(type: string, data: Uint8Array): Buffer {
	const body = Buffer.concat([Buffer.from(type, 'latin1'), data])
	const frame = Buffer.alloc(8)
	frame.writeUInt32BE(data.length, 0)
	frame.writeUInt32BE(crc32(body), 4)
	return Buffer.concat([frame.subarray(0, 4), body, frame.subarray(4)])
}

// An 8-bit RGB PNG, no interlace, every row unfiltered.
function writePNG(raster: learn.Raster): Uint8Array {
	const header = Buffer.alloc(13)
	header.writeUInt32BE(raster.width, 0)
	header.writeUInt32BE(raster.height, 4)
	header.set([8, 2, 0, 0, 0], 8)
	const stride = raster.width * 3
	const rows = Buffer.alloc((stride + 1) * raster.height)
	for (let row = 0; row < raster.height; row += 1) {
		rows.set(raster.samples.subarray(row * stride, (row + 1) * stride), row * (stride + 1) + 1)
	}
	return Buffer.concat([
		Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10]),
		buildChunk('IHDR', header),
		buildChunk('IDAT', deflateSync(rows)),
		buildChunk('IEND', new Uint8Array(0)),
	])
}

function countDifferences(one: Uint8Array, two: Uint8Array): ReadonlyArray<readonly [number, number]> {
	const found: Array<readonly [number, number]> = []
	for (let index = 0; index < Math.max(one.length, two.length); index += 1) {
		const left = one[index] ?? -1
		const right = two[index] ?? -1
		if (left !== right) found.push([index, right - left])
	}
	return found
}

async function writeImage(image: string, projector: learn.Projector) {
	const bytes = decodeBase64(image)
	if (bytes === undefined) throw new Error('An image is no Base64')
	const key = computeDigest(bytes)
	const source = learn.decodeImage(bytes)
	const grid = learn.computeImageGrid(source.width, source.height, projector)
	const resized = learn.resizeRaster(source, grid.width, grid.height)
	const png = writePNG(resized)
	const read = learn.decodePNG(png)
	expect([read.width, read.height]).toStrictEqual([grid.width, grid.height])
	expect(countDifferences(resized.samples, read.samples)).toStrictEqual([])
	expect(learn.computeImageGrid(read.width, read.height, projector)).toStrictEqual(grid)
	expect(countDifferences(read.samples, learn.resizeRaster(read, grid.width, grid.height).samples)).toStrictEqual([])
	// The control: the red sample of the middle pixel, moved by one level.
	const x = Math.floor(grid.width / 2)
	const y = Math.floor(grid.height / 2)
	const index = (y * grid.width + x) * 3
	const from = resized.samples[index] ?? 0
	const to = from === 255 ? 254 : from + 1
	const samples = resized.samples.slice()
	samples[index] = to
	const planted = writePNG({ width: grid.width, height: grid.height, samples })
	expect(countDifferences(resized.samples, learn.decodePNG(planted).samples)).toStrictEqual([
		[index, to - from],
	])
	const name = key.slice(0, 12)
	await writeFile(join(ORACLE, 'images', `${name}.png`), png)
	await writeFile(join(ORACLE, 'images', `${name}-control.png`), planted)
	return {
		key,
		source: `${source.width}x${source.height}`,
		prepared: `${grid.width}x${grid.height}`,
		png: { file: `images/${name}.png`, bytes: png.length, sha256: computeDigest(png) },
		control: {
			file: `images/${name}-control.png`,
			bytes: planted.length,
			sha256: computeDigest(planted),
			x,
			y,
			channel: 0,
			from,
			to,
		},
		texts: {
			png: Buffer.from(png).toString('base64'),
			control: Buffer.from(planted).toString('base64'),
		},
	}
}

it('writes each read raw row’s oracle images and requests', { timeout: 280_000 }, async () => {
	const header = await learn.readGGUF(await createFileSource(join(QWEN35_ROOT, 'projector.gguf')))
	const projector = learn.readProjector(header.metadata)
	await mkdir(join(ORACLE, 'images'), { recursive: true })
	await mkdir(join(ORACLE, 'requests'), { recursive: true })
	const images = new Map<string, Awaited<ReturnType<typeof writeImage>>>()
	const requests: Array<Readonly<Record<string, unknown>>> = []
	for (const { part, set } of PARTS) {
		const { declaration } = await readStudyQwen35Set(set)
		const read = readStudyQwen35Strata(declaration.rubric.criteria)
			.filter((stratum) => part === 'images' || stratum.stratum.startsWith('jpeg-'))
			.flatMap((stratum) => [...stratum.main, ...stratum.control])
			.toSorted()
		const sealed = await readStudyQwen35SetRequests(set)
		for (const id of read) {
			const route = sealed.find((entry) => entry.scenario === id)?.route
			if (route !== '/api/generate') continue
			const body = findStudyQwen35Body(sealed, id)
			const sent = isArray(body.images) ? body.images.filter(isString) : []
			expect(sent.length).toBeGreaterThan(0)
			const written = []
			for (const image of sent) {
				const bytes = decodeBase64(image)
				if (bytes === undefined) throw new Error(`${id} holds an image that is no Base64`)
				const key = computeDigest(bytes)
				const held = images.get(key) ?? (await writeImage(image, projector))
				images.set(key, held)
				written.push(held)
			}
			const replaced = written.map((entry) => entry.texts.png)
			const cases = [
				{ row: id, images: replaced },
				...written.map((entry, index) => ({
					row: `${id}-control-${index}`,
					images: replaced.toSpliced(index, 1, entry.texts.control),
				})),
			]
			for (const entry of cases) {
				const text = `${JSON.stringify({ route, body: { ...body, images: entry.images } })}\n`
				await writeFile(join(ORACLE, 'requests', `${entry.row}.json`), text)
				requests.push({
					row: entry.row,
					scenario: id,
					route,
					file: `requests/${entry.row}.json`,
					bytes: Buffer.byteLength(text),
					sha256: computeDigest(text),
					images: written.map((image) => image.key.slice(0, 12)),
				})
			}
		}
	}
	const listed = [...images.values()].map(({ texts: _, ...entry }) => entry)
	const manifest = `${JSON.stringify({ images: listed, requests }, null, '\t')}\n`
	await writeFile(join(ORACLE, 'manifest.json'), manifest)
	for (const entry of listed) console.log(JSON.stringify(entry))
	for (const entry of requests) console.log(JSON.stringify([entry.row, entry.sha256, entry.bytes, entry.images]))
	console.log(
		JSON.stringify({
			images: listed.length,
			requests: requests.length,
			rows: new Set(requests.map((entry) => entry.scenario)).size,
			manifest: computeDigest(manifest),
			bytes: Buffer.byteLength(manifest),
		}),
	)
	expect(listed.length).toBeGreaterThan(0)
})

it('counts the chat rows’ entries that map to one id, from Ollama alone', { timeout: 120_000 }, async () => {
	const { vocabulary } = await readStudyQwen35Vocabulary()
	for (const { part, set } of PARTS) {
		const replay = parseStudyQwen35Replay(
			await readFile(join(FIXTURES, `${part}.json`), 'utf8'),
			parseStudyQwen35Greedy,
		)
		if (replay === undefined) throw new Error(`${part}.json holds no replay`)
		const sealed = await readStudyQwen35SetRequests(set)
		const chat = replay.rows.filter(
			(row) => sealed.find((entry) => entry.scenario === row.id)?.route === '/api/chat',
		)
		console.log(
			JSON.stringify({
				part,
				chat: chat.map((row) => [
					row.id,
					row.completion,
					row.entries.length,
					row.entries.filter(
						(entry) => vocabulary.get(renderStudyAgreementKey(entry.bytes))?.length === 1,
					).length,
					row.reason,
				]),
			}),
		)
		expect(chat.length).toBeGreaterThan(0)
	}
})
