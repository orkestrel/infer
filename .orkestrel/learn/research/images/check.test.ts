// The checks before claim 5's long tickets, each in an ordinary ticket. It constructs the backbone at
// the large rows' limit, runs one cold forward of images-015's prompt (the longest, 4,103 rows) over a
// placeholder embedding of the large image's grid, and then a few one-row extensions of it, which price
// a forced read's and a reply's later steps. It constructs the encoder at the large image's token limit
// too, so a long ticket does not meet its memory first. It reads no reply, no recorded token, and no
// encode.
//   S1_CHECK=strict|fast
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/check.test.ts
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { freemem } from 'node:os'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import * as learn from '../../../src/core/index.js'
import { createFileSource, createNodeThreadHost } from '../../../src/server/index.js'
import { QWEN35_DIGEST, QWEN35_ROOT } from '../../../tests/setupServer.js'
import {
	STUDY_QWEN35_RUN,
	findStudyQwen35Body,
	readStudyQwen35SetRequests,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const CHECK = process.env.S1_CHECK ?? ''
const FOLDER = join(ROOT, 'tmp', 'probes', 's1-image-read')
// The longest large prompt, 4,103 rows, plus the longest large cap, 64 tokens.
const LIMIT = 4_103 + 64
// The large image's tokens at the prepared size.
const TOKENS = 4_080
const STEPS = 4

function countConsoles(): number {
	return execFileSync('tasklist', ['/FI', 'IMAGENAME eq conhost.exe', '/NH'], { encoding: 'utf8' })
		.split(/\r\n|\n/)
		.filter((line) => line.startsWith('conhost.exe')).length
}

function readLoad() {
	return {
		rss: process.memoryUsage().rss,
		free: freemem(),
		consoles: countConsoles(),
	}
}

async function readLarge() {
	const priced = parseJSON(await readFile(join(FOLDER, 'price.json'), 'utf8'))
	const rows = (isRecord(priced) && isArray(priced.rows) ? priced.rows : []).filter(isRecord)
	const large = rows.filter((row) => ['images-014', 'images-015', 'images-036'].includes(String(row.id)))
	const longest = large.find((row) => row.id === 'images-015')
	const image = isArray(longest?.images) ? longest.images[0] : undefined
	if (longest === undefined || !isRecord(image) || !isRecord(image.grid) || !isNumber(longest.prompt))
		throw new Error('The price record holds no images-015 grid')
	return {
		need: Math.max(...large.map((row) => Number(row.prompt) + Number(row.cap))),
		prompt: longest.prompt,
		grid: {
			width: Number(image.grid.width),
			height: Number(image.grid.height),
			columns: Number(image.grid.columns),
			rows: Number(image.grid.rows),
		},
	}
}

it(
	'constructs the backbone at the large rows’ limit and forwards their longest prompt',
	{ timeout: 285_000, skip: CHECK !== 'strict' && CHECK !== 'fast' },
	async () => {
		const strict = CHECK === 'strict'
		const large = await readLarge()
		expect(large.need).toBeLessThanOrEqual(LIMIT)
		expect(large.grid.columns * large.grid.rows).toBe(TOKENS)
		const before = readLoad()
		const encoding = performance.now()
		const encoder = await learn.createEncoder(await createFileSource(join(QWEN35_ROOT, 'projector.gguf')), {
			executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
			strict,
			limit: TOKENS,
		})
		const encoderMs = Math.round(performance.now() - encoding)
		const encoderLoad = readLoad()
		await encoder.destroy()
		const began = performance.now()
		const backbone = await learn.createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
			executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
			strict,
			limit: LIMIT,
		})
		const constructed = Math.round(performance.now() - began)
		const loaded = readLoad()
		try {
			expect([backbone.digest, backbone.strict, backbone.limit]).toStrictEqual([QWEN35_DIGEST, strict, LIMIT])
			const requests = await readStudyQwen35SetRequests('images')
			const body = findStudyQwen35Body(requests, 'images-015')
			if (!isString(body.prompt)) throw new Error('images-015 holds no prompt')
			// Deterministic placeholder rows: no encode is run or read.
			const values = Float32Array.from(
				{ length: TOKENS * backbone.architecture.dimension },
				(_, index) => Math.sin(0.7 * index) / 2,
			)
			const embedding: learn.ImageEmbedding = {
				grid: large.grid,
				values,
				digest: createHash('sha256').update(new Uint8Array(values.buffer)).digest('hex'),
			}
			const prompt = learn.buildImageSequence(backbone.tokenizer, body.prompt, [embedding])
			expect(learn.countSequenceRows(prompt)).toBe(large.prompt)
			const sequence: learn.SequenceEntry[] = [...prompt]
			const steps: number[] = []
			let finite = true
			for (let step = 0; step <= STEPS; step += 1) {
				const started = performance.now()
				const logits = await backbone.predict(sequence)
				steps.push(Math.round(performance.now() - started))
				finite = finite && logits.every((value) => Number.isFinite(value))
				const [pick] = learn.computeTopK(logits, 1)
				if (pick === undefined) throw new Error('Learn predicted no token')
				sequence.push(pick)
			}
			const [cold, ...extensions] = steps
			const mean = extensions.reduce((sum, value) => sum + value, 0) / extensions.length
			const record = {
				mode: CHECK,
				workers: STUDY_QWEN35_RUN.workers,
				limit: LIMIT,
				rows: large.prompt,
				encoderMs,
				constructedMs: constructed,
				coldMs: cold,
				extensionMs: extensions,
				forcedReadMs: Math.round((cold ?? 0) + 47 * mean),
				replyMs: Math.round((cold ?? 0) + 63 * mean),
				finite,
				before,
				encoderLoad,
				loaded,
				after: readLoad(),
			}
			await writeFile(join(FOLDER, `check-${CHECK}.json`), `${JSON.stringify(record, null, '\t')}\n`)
			console.log(JSON.stringify(record))
			expect(finite).toBe(true)
		} finally {
			await backbone.destroy()
		}
	},
)
