// Prices claim 5's encodes before any reply is read: for each read row's request of the `images`
// set and the supplement's `jpeg-` strata, each image's decoded size, its prepared grid, and the
// prompt's row count learn builds, and then the first read raw row's first image encoded and timed in
// the strict mode. It opens no result and no replay.
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/price.test.ts
import { createHash } from 'node:crypto'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isArray, isRecord, isString } from '@orkestrel/contract'
import { decodeBase64 } from '@orkestrel/codec'
import { expect, it } from 'vitest'
import * as learn from '../../../src/core/index.js'
import { createFileSource, createNodeThreadHost } from '../../../src/server/index.js'
import {
	findStudyQwen35Body,
	readStudyQwen35Set,
	readStudyQwen35SetRequests,
	readStudyQwen35Strata,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const FOLDER = join(ROOT, 'tmp', 'probes', 's1-image-read')

it('prices the read rows from their images and times the first encode', { timeout: 280_000 }, async () => {
	const header = await learn.readGGUF(await createFileSource(join(ROOT, 'tmp', 'ref', 'qwen35', 'projector.gguf')))
	const projector = learn.readProjector(header.metadata)
	const { tokenizer } = await readStudyQwen35Vocabulary()
	const rows = []
	for (const [part, set] of [['images', 'images'], ['jpeg', 'addenda']] as const) {
		const { declaration } = await readStudyQwen35Set(set)
		const strata = readStudyQwen35Strata(declaration.rubric.criteria).filter(
			(stratum) => part === 'images' || stratum.stratum.startsWith('jpeg-'),
		)
		const read = strata.flatMap((stratum) => [...stratum.main, ...stratum.control]).toSorted()
		const requests = await readStudyQwen35SetRequests(set)
		for (const id of read) {
			const body = findStudyQwen35Body(requests, id)
			const messages = isArray(body.messages) ? body.messages.filter(isRecord) : []
			const texts = [
				...(isArray(body.images) ? body.images : []),
				...messages.flatMap((message) => (isArray(message.images) ? message.images : [])),
			].filter(isString)
			const images = texts.map((text) => {
				const bytes = decodeBase64(text)
				if (bytes === undefined) throw new Error(`${id} holds an image that is no Base64`)
				const raster = learn.decodeImage(bytes)
				const grid = learn.computeImageGrid(raster.width, raster.height, projector)
				const again = learn.computeImageGrid(grid.width, grid.height, projector)
				return {
					digest: createHash('sha256').update(bytes).digest('hex').slice(0, 12),
					source: `${raster.width}x${raster.height}`,
					grid,
					tokens: grid.columns * grid.rows,
					stable: again.width === grid.width && again.height === grid.height,
				}
			})
			const prompt =
				body.prompt === undefined
					? learn.createQwen35Format().render(
							messages.map((message, index) => ({
								id: `m${index}`,
								role: message.role === 'assistant' ? 'assistant' : 'user',
								content: String(message.content),
								...(isArray(message.images) ? { images: message.images.filter(isString) } : {}),
							})),
						)
					: String(body.prompt)
			const sequence = learn.buildImageSequence(
				tokenizer,
				prompt,
				images.map((image) => ({ grid: image.grid, values: new Float32Array(0), digest: image.digest })),
			)
			const options = isRecord(body.options) ? body.options : {}
			rows.push({
				part,
				id,
				form: body.prompt === undefined ? 'chat' : 'raw',
				prompt: learn.countSequenceRows(sequence),
				cap: Number(options.num_predict),
				images,
			})
		}
	}
	for (const row of rows) console.log(JSON.stringify(row))
	const first = rows.find((row) => row.form === 'raw')
	if (first === undefined) throw new Error('No read raw row')
	const request = findStudyQwen35Body(await readStudyQwen35SetRequests('images'), first.id)
	const bytes = decodeBase64(String(isArray(request.images) ? request.images[0] : ''))
	if (bytes === undefined) throw new Error('The first image is no Base64')
	const loaded = performance.now()
	const encoder = await learn.createEncoder(
		await createFileSource(join(ROOT, 'tmp', 'ref', 'qwen35', 'projector.gguf')),
		{
			executor: learn.createThreadExecutor(createNodeThreadHost({ size: 15 })),
			strict: true,
			limit: Math.max(...rows.flatMap((row) => row.images.map((image) => image.tokens))),
		},
	)
	const load = performance.now() - loaded
	try {
		const tensor = learn.prepareImage(learn.decodeImage(bytes), encoder.projector)
		const began = performance.now()
		const embedding = await encoder.encode(tensor)
		const encode = performance.now() - began
		console.log(
			JSON.stringify({
				first: first.id,
				projector: encoder.digest,
				limit: encoder.limit,
				tokens: tensor.grid.columns * tensor.grid.rows,
				load: Math.round(load),
				encode: Math.round(encode),
				rows: embedding.values.length / encoder.projector.projection,
				memory: process.memoryUsage().rss,
			}),
		)
		await writeFile(
			join(FOLDER, 'price.json'),
			`${JSON.stringify({ rows, first: { id: first.id, tokens: tensor.grid.columns * tensor.grid.rows, load, encode, projector: encoder.digest } }, null, '\t')}\n`,
		)
		expect(embedding.values.length).toBe(tensor.grid.columns * tensor.grid.rows * encoder.projector.projection)
	} finally {
		await encoder.destroy()
	}
})
