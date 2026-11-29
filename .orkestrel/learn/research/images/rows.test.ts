// Computes learn's rows for claim 5's read rows, the `images` set's and the supplement's `jpeg-`
// strata, and writes them to tests/service/fixtures/imagesRows.json and jpegRows.json. It scores
// nothing and prints no pick, token, or reply of learn's or Ollama's: a forced read takes Ollama's
// ids from the committed replay as its prefix, and nothing compares them with learn's picks. Every
// step caches under tmp/studies/s1-image-read/routed/, so a run resumes where the last one stopped,
// and a run stops starting work before its ticket's cap. The cache is keyed by image bytes and row
// id, not by source, so a change to the encoder or the backbone needs an empty cache folder.
//   S1_ROWS=large    reads the three large rows alone, images-014, -015, and -036; unset reads every
//                    other row
//   S1_MODE=price    encodes the first read raw row's image in the strict mode, timed, and prices the
//                    other encodes from each image's tokens; it reads no large row
//   S1_MODE=encode   encodes the read raw rows' images in the strict mode into the cache
//   S1_MODE=forced   reads each raw row forced in the strict mode over the cached rows, and each swap
//                    row against its `of` row's prompt and ids
//   S1_MODE=replies  answers each main chat row through createAgent with default options, in the fast
//                    mode, greedily, capped at the row's num_predict
//   S1_MODE=merge    writes both rows files from the cache, a large row the cache lacks as waiting;
//                    format them with oxfmt afterwards
// S1_MODE takes a comma list, and its steps run in the preceding order. The long tickets are
// `S1_ROWS=large S1_MODE=encode,forced` (strict) and `S1_ROWS=large S1_MODE=replies` (fast). Both
// need the first ordinary encode in the cache, so the ordinary rows run first. A forced read left
// over resumes with `S1_ROWS=large S1_MODE=forced` in an ordinary ticket.
// Run from learn's root, through the execution lane, after the replays are written:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-image-read/rows.test.ts
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createAgent } from '@orkestrel/agent'
import { decodeBase64 } from '@orkestrel/codec'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import * as learn from '../../../src/core/index.js'
import { createFileSource, createNodeThreadHost } from '../../../src/server/index.js'
import {
	mapStudyAgreementTokens,
	readStudyAgreementClean,
} from '../../../studies/generation/index.js'
import { createRecordingBackbone } from '../../../tests/setup.js'
import { QWEN35_DIGEST, QWEN35_ROOT } from '../../../tests/setupServer.js'
import {
	STUDY_QWEN35_RUN,
	findStudyQwen35Body,
	findStudyQwen35Row,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyQwen35Option,
	readStudyQwen35Set,
	readStudyQwen35SetRequests,
	readStudyQwen35Strata,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODES = (process.env.S1_MODE ?? '').split(',')
const CACHE = join(ROOT, 'tmp', 'studies', 's1-image-read', 'routed')
const FIXTURES = join(ROOT, 'tests', 'service', 'fixtures')
// The rows whose one image prepares at 4,080 tokens.
const LARGE: readonly string[] = ['images-014', 'images-015', 'images-036']
const LARGE_ROWS = process.env.S1_ROWS === 'large'
// The reason a rows file gives for a large row the cache holds no answer of.
const WAITING =
	'its image prepares at 4,080 tokens, and one encode of it runs past a lane ticket; it waits on a ruling'
// A ticket that encodes the large image or answers its chat row runs long.
const LONG = LARGE_ROWS && (MODES.includes('encode') || MODES.includes('replies'))
// The long tickets' caps, in seconds, each its price times 1.25: strict, the 1,640 s encode and two
// forced reads of 109 s; fast, the 1,590 s encode and a 94 s reply past it. Unit s1-attend priced
// the encodes, and check.test.ts the text forwards.
const CAPS = { strict: 2_325, fast: 2_110 }
// A test's timeout: an ordinary ticket's, or the long ticket's whole cap.
const TIMEOUT = LONG ? 1_000 * (MODES.includes('replies') ? CAPS.fast : CAPS.strict) : 285_000
// A run starts no step it prices past this many milliseconds, inside its ticket's cap.
const BUDGET = TIMEOUT - 50_000
// The most cache rows a read row's prompt and reply need: an ordinary row's are under 512, and the
// large rows' longest prompt, 4,103, plus their longest cap, 64, are 4,167.
const LIMIT = LARGE_ROWS ? 4_167 : 512
// The most image tokens one encode admits: the encoder's default, or the large image's 4,080.
const TOKENS = LARGE_ROWS ? 4_080 : learn.ENCODER_LIMIT
// The encode of the routed 640 × 480 tensor, 300 tokens, measured by unit s1-attend
// (tmp/probes/s1-attend/arms/candidate/).
const MEASURED = { tokens: 300, strict: 27_169, fast: 25_471 }
const PARTS = [
	{ part: 'images', set: 'images' },
	{ part: 'jpeg', set: 'addenda' },
] as const

type Part = (typeof PARTS)[number]

async function readPart(part: Part) {
	const { declaration } = await readStudyQwen35Set(part.set)
	const strata = readStudyQwen35Strata(declaration.rubric.criteria).filter(
		(stratum) => part.part === 'images' || stratum.stratum.startsWith('jpeg-'),
	)
	const control = strata.flatMap((stratum) => stratum.control).toSorted()
	const read = [...strata.flatMap((stratum) => stratum.main), ...control].toSorted()
	const requests = await readStudyQwen35SetRequests(part.set)
	const raw = read.filter(
		(id) => requests.find((entry) => entry.scenario === id)?.route === '/api/generate',
	)
	const chat = read.filter((id) => !raw.includes(id))
	const swaps = control.map((id) => {
		const assertion: unknown = declaration.rubric.criteria.find(
			(criterion) => criterion.id === `${id}-recorded`,
		)?.assertion
		if (!isRecord(assertion) || (!isString(assertion.of) && !isNumber(assertion.of)))
			throw new Error(`${id} names no row it swaps`)
		return {
			id,
			of: isString(assertion.of) ? assertion.of : `images-${String(assertion.of).padStart(3, '0')}`,
		}
	})
	const replay = parseStudyQwen35Replay(
		await readFile(join(FIXTURES, `${part.part}.json`), 'utf8'),
		parseStudyQwen35Greedy,
	)
	if (replay === undefined) throw new Error(`${part.part}.json holds no replay`)
	return { ...part, requests, read, raw, chat, swaps, replay }
}

function readImages(body: Readonly<Record<string, unknown>>): readonly string[] {
	const messages = isArray(body.messages) ? body.messages.filter(isRecord) : []
	return [
		...(isArray(body.images) ? body.images : []),
		...messages.flatMap((message) => (isArray(message.images) ? message.images : [])),
	].filter(isString)
}

function readKey(image: string): string {
	const bytes = decodeBase64(image)
	if (bytes === undefined) throw new Error('An image is no Base64')
	return createHash('sha256').update(bytes).digest('hex')
}

function readTensor(image: string, projector: learn.Projector) {
	const bytes = decodeBase64(image)
	if (bytes === undefined) throw new Error('An image is no Base64')
	return learn.prepareImage(learn.decodeImage(bytes), projector)
}

async function readProjectorHeader() {
	const header = await learn.readGGUF(await createFileSource(join(QWEN35_ROOT, 'projector.gguf')))
	return learn.readProjector(header.metadata)
}

// The cost of one encode of `tokens` tokens, `a·t + b·t²` through the first reading and the 300-token one.
function estimate(tokens: number, first: { tokens: number; ms: number }, mode: 'strict' | 'fast') {
	const second = (first.ms / first.tokens - MEASURED.strict / MEASURED.tokens) /
		(first.tokens - MEASURED.tokens)
	const linear = first.ms / first.tokens - second * first.tokens
	const strict = linear * tokens + second * tokens * tokens
	return mode === 'strict' ? strict : (strict * MEASURED.fast) / MEASURED.strict
}

async function readCached(path: string): Promise<Readonly<Record<string, unknown>> | undefined> {
	if (!existsSync(path)) return undefined
	const value = parseJSON(await readFile(path, 'utf8'))
	if (!isRecord(value)) throw new Error(`${path} holds no record`)
	return value
}

async function createStrictEncoder() {
	return learn.createEncoder(await createFileSource(join(QWEN35_ROOT, 'projector.gguf')), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		strict: true,
		limit: TOKENS,
	})
}

async function writeEncode(encoder: learn.EncoderInterface, image: string) {
	const began = performance.now()
	const [embedding] = await learn.encodeImages(
		[{ id: 'm1', role: 'user', content: '', images: [image] }],
		encoder,
	)
	const ms = performance.now() - began
	if (embedding === undefined) throw new Error('The encode returned no rows')
	const key = readKey(image)
	const folder = join(CACHE, 'encodes')
	await mkdir(folder, { recursive: true })
	await writeFile(
		join(folder, `${key}.bin`),
		new Uint8Array(embedding.values.buffer, embedding.values.byteOffset, embedding.values.byteLength),
	)
	await writeFile(
		join(folder, `${key}.json`),
		`${JSON.stringify({ grid: embedding.grid, digest: embedding.digest, projector: encoder.digest, strict: encoder.strict, ms })}\n`,
	)
	return { key, tokens: embedding.grid.columns * embedding.grid.rows, ms }
}

async function readEncode(image: string) {
	const key = readKey(image)
	const meta = await readCached(join(CACHE, 'encodes', `${key}.json`))
	if (meta === undefined || !isRecord(meta.grid) || !isString(meta.digest))
		throw new Error(`The cache holds no encode of ${key}`)
	const bytes = Uint8Array.from(await readFile(join(CACHE, 'encodes', `${key}.bin`)))
	if (createHash('sha256').update(bytes).digest('hex') !== meta.digest)
		throw new Error(`The cached rows of ${key} differ from their digest`)
	return {
		projector: String(meta.projector),
		embedding: {
			grid: {
				width: Number(meta.grid.width),
				height: Number(meta.grid.height),
				columns: Number(meta.grid.columns),
				rows: Number(meta.grid.rows),
			},
			values: new Float32Array(bytes.buffer),
			digest: meta.digest,
		},
	}
}

// Every distinct image the read raw rows send, in row order: the large rows' or the other rows'.
async function listRawImages(large: boolean) {
	const parts = await Promise.all(PARTS.map((part) => readPart(part)))
	const projector = await readProjectorHeader()
	const sent = parts.flatMap((part) =>
		part.raw
			.filter((id) => LARGE.includes(id) === large)
			.flatMap((id) =>
				readImages(findStudyQwen35Body(part.requests, id)).map((image) => ({ id, image })),
			),
	)
	return [...new Map(sent.map((entry) => [readKey(entry.image), entry])).entries()].map(
		([key, entry]) => {
			const { grid } = readTensor(entry.image, projector)
			return { key, ...entry, tokens: grid.columns * grid.rows }
		},
	)
}

it('prices the encodes from the first read raw row', { timeout: TIMEOUT, skip: !MODES.includes('price') }, async () => {
	const images = await listRawImages(false)
	const first = images[0]
	if (first === undefined) throw new Error('No read raw image')
	const encoder = await createStrictEncoder()
	try {
		const reading = await writeEncode(encoder, first.image)
		const measured = { tokens: reading.tokens, ms: reading.ms }
		const parts = await Promise.all(PARTS.map((part) => readPart(part)))
		const projector = await readProjectorHeader()
		const strict = images.map((image) => [image.id, image.tokens, Math.round(estimate(image.tokens, measured, 'strict'))] as const)
		const fast = parts.flatMap((part) =>
			part.chat
				.filter((id) => !LARGE.includes(id))
				.map((id) => {
					const tokens = readImages(findStudyQwen35Body(part.requests, id)).map((image) => {
						const { grid } = readTensor(image, projector)
						return grid.columns * grid.rows
					})
					return [id, tokens, Math.round(tokens.reduce((sum, count) => sum + estimate(count, measured, 'fast'), 0))] as const
				}),
		)
		console.log(
			JSON.stringify({
				first: first.id,
				tokens: reading.tokens,
				strict: Math.round(reading.ms),
				projector: encoder.digest,
				rawImages: strict,
				rawSeconds: Math.round(strict.reduce((sum, entry) => sum + entry[2], 0) / 1000),
				chatRows: fast,
				chatSeconds: Math.round(fast.reduce((sum, entry) => sum + entry[2], 0) / 1000),
			}),
		)
		expect(reading.tokens).toBe(first.tokens)
	} finally {
		await encoder.destroy()
	}
})

it('encodes the read raw rows’ images in the strict mode', { timeout: TIMEOUT, skip: !MODES.includes('encode') }, async () => {
	const began = performance.now()
	const images = await listRawImages(LARGE_ROWS)
	const missing = images.filter((image) => !existsSync(join(CACHE, 'encodes', `${image.key}.json`)))
	const first = (await listRawImages(false))[0]
	if (first === undefined) throw new Error('No read raw image')
	const priced = await readCached(join(CACHE, 'encodes', `${first.key}.json`))
	if (priced === undefined || !isNumber(priced.ms)) throw new Error('Price the first encode first')
	const encoder = await createStrictEncoder()
	const done: Array<readonly [string, number, number]> = []
	try {
		for (const image of missing) {
			const predicted = estimate(image.tokens, { tokens: first.tokens, ms: priced.ms }, 'strict')
			if (done.length > 0 && performance.now() - began + predicted * 1.25 > BUDGET) break
			const reading = await writeEncode(encoder, image.image)
			done.push([image.id, reading.tokens, Math.round(reading.ms)])
			console.log(JSON.stringify({ encoded: image.id, tokens: reading.tokens, ms: Math.round(reading.ms), predicted: Math.round(predicted) }))
		}
	} finally {
		await encoder.destroy()
	}
	console.log(JSON.stringify({ images: images.length, done: done.length, left: missing.length - done.length, elapsed: Math.round(performance.now() - began) }))
	expect(done.length > 0 || missing.length === 0).toBe(true)
})

it('reads the raw rows forced in the strict mode', { timeout: TIMEOUT, skip: !MODES.includes('forced') }, async () => {
	const began = performance.now()
	const parts = await Promise.all(PARTS.map((part) => readPart(part)))
	const { vocabulary } = await readStudyQwen35Vocabulary()
	const work = parts.flatMap((part) => [
		...part.raw
			.filter((id) => LARGE.includes(id) === LARGE_ROWS)
			.map((id) => ({ part, id, source: id, folder: 'forced' })),
		...part.swaps
			.filter((swap) => LARGE.includes(swap.id) === LARGE_ROWS)
			.map((swap) => ({ part, id: swap.id, source: swap.of, folder: 'controls' })),
	])
	const missing = work.filter((item) => !existsSync(join(CACHE, item.folder, `${item.id}.json`)))
	const backbone = await learn.createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		strict: true,
		limit: LIMIT,
	})
	const spent: number[] = []
	try {
		expect([backbone.digest, backbone.strict]).toStrictEqual([QWEN35_DIGEST, true])
		for (const item of missing) {
			if (spent.length > 0 && performance.now() - began + Math.max(...spent) * 1.25 > BUDGET) break
			const started = performance.now()
			// The row's own image, and the prompt and ids of `source`: the row itself, or a swap row's `of` row.
			const encodes = await Promise.all(
				readImages(findStudyQwen35Body(item.part.requests, item.id)).map((image) => readEncode(image)),
			)
			const body = findStudyQwen35Body(item.part.requests, item.source)
			if (!isString(body.prompt)) throw new Error(`${item.source} holds no prompt`)
			const ids = mapStudyAgreementTokens(
				readStudyAgreementClean(findStudyQwen35Row(item.part.replay.rows, item.source)),
				vocabulary,
			)
			const prompt = learn.buildImageSequence(
				backbone.tokenizer,
				body.prompt,
				encodes.map((encode) => encode.embedding),
			)
			const picks: number[] = []
			for (const position of ids.keys()) {
				const logits = await backbone.predict([...prompt, ...ids.slice(0, position)])
				const [pick] = learn.computeTopK(logits, 1)
				if (pick === undefined) throw new Error('Learn predicted no token')
				picks.push(pick)
			}
			const ms = performance.now() - started
			spent.push(ms)
			const row = {
				id: item.id,
				...(item.folder === 'controls' ? { of: item.source } : {}),
				prompt: learn.countSequenceRows(prompt),
				picks,
			}
			await mkdir(join(CACHE, item.folder), { recursive: true })
			await writeFile(
				join(CACHE, item.folder, `${item.id}.json`),
				`${JSON.stringify({ row, model: backbone.digest, projector: encodes[0]?.projector, ms })}\n`,
			)
			console.log(JSON.stringify({ forced: item.id, source: item.source, prompt: row.prompt, positions: picks.length, ms: Math.round(ms) }))
		}
	} finally {
		await backbone.destroy()
	}
	console.log(JSON.stringify({ reads: work.length, done: spent.length, left: missing.length - spent.length, elapsed: Math.round(performance.now() - began) }))
})

it('answers the main chat rows through createAgent with default options', { timeout: TIMEOUT, skip: !MODES.includes('replies') }, async () => {
	const began = performance.now()
	const parts = await Promise.all(PARTS.map((part) => readPart(part)))
	const projector = await readProjectorHeader()
	const work = parts.flatMap((part) =>
		part.chat.filter((id) => LARGE.includes(id) === LARGE_ROWS).map((id) => ({ part, id })),
	)
	const missing = work.filter((item) => !existsSync(join(CACHE, 'chat', `${item.id}.json`)))
	const first = (await listRawImages(false))[0]
	if (first === undefined) throw new Error('No read raw image')
	const priced = await readCached(join(CACHE, 'encodes', `${first.key}.json`))
	if (priced === undefined || !isNumber(priced.ms)) throw new Error('Price the first encode first')
	const measured = { tokens: first.tokens, ms: priced.ms }
	const backbone = await learn.createBackbone(await createFileSource(join(QWEN35_ROOT, 'model.gguf')), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		limit: LIMIT,
	})
	const encoder = await learn.createEncoder(await createFileSource(join(QWEN35_ROOT, 'projector.gguf')), {
		executor: learn.createThreadExecutor(createNodeThreadHost({ size: STUDY_QWEN35_RUN.workers })),
		limit: TOKENS,
	})
	const spent: number[] = []
	// The longest reply's time past its priced encodes, as the text forwards cost.
	const rests: number[] = []
	try {
		expect([backbone.digest, backbone.strict, encoder.strict]).toStrictEqual([QWEN35_DIGEST, false, false])
		for (const item of missing) {
			const body = findStudyQwen35Body(item.part.requests, item.id)
			const encodes = readImages(body).reduce((sum, image) => {
				const { grid } = readTensor(image, projector)
				return sum + estimate(grid.columns * grid.rows, measured, 'fast')
			}, 0)
			const predicted = encodes + Math.max(12_000, ...rests)
			if (spent.length > 0 && performance.now() - began + predicted * 1.25 > BUDGET) break
			const messages = (isArray(body.messages) ? body.messages : []).map((message) => {
				if (!isRecord(message) || (message.role !== 'user' && message.role !== 'assistant') || !isString(message.content))
					throw new Error(`${item.id} holds a message this run does not read`)
				return {
					role: message.role,
					content: message.content,
					...(isArray(message.images) ? { images: message.images.filter(isString) } : {}),
				}
			})
			const last = messages.at(-1)
			if (last === undefined || last.role !== 'user') throw new Error(`${item.id} ends on no user turn`)
			const recording = createRecordingBackbone(backbone)
			const agent = createAgent(
				learn.createLearnProvider({
					backbone: recording.backbone,
					encoder,
					format: learn.createQwen35Format(),
					sampler: { temperature: 0 },
					limit: readStudyQwen35Option(body, 'num_predict'),
				}),
			)
			agent.context.messages.add(messages.slice(0, -1))
			const started = performance.now()
			const result = await agent.stream({
				prompt: { content: last.content, ...(last.images === undefined ? {} : { images: last.images }) },
			}).result
			const ms = performance.now() - started
			spent.push(ms)
			rests.push(ms - encodes)
			expect(recording.generations.count).toBe(1)
			const call = recording.generations.calls.at(-1)
			if (call === undefined || result.usage === undefined) throw new Error(`${item.id} ran no generation`)
			// The recorder keeps the prompt's token ids alone, without its image rows, so the prompt's row
			// count is the one the provider reports in the run's usage.
			const [, tokens, reason] = call
			expect(result.usage.completion).toBe(reason === 'end' ? tokens.length + 1 : tokens.length)
			const row = { id: item.id, prompt: result.usage.prompt, tokens, reason }
			await mkdir(join(CACHE, 'chat'), { recursive: true })
			await writeFile(
				join(CACHE, 'chat', `${item.id}.json`),
				`${JSON.stringify({ row, model: backbone.digest, projector: encoder.digest, ms })}\n`,
			)
			console.log(JSON.stringify({ replied: item.id, prompt: row.prompt, tokens: tokens.length, reason, ms: Math.round(ms), predicted: Math.round(predicted) }))
		}
	} finally {
		await Promise.all([backbone.destroy(), encoder.destroy()])
	}
	console.log(JSON.stringify({ rows: work.length, done: spent.length, left: missing.length - spent.length, elapsed: Math.round(performance.now() - began) }))
})

it('writes both rows files from the cache', { timeout: TIMEOUT, skip: !MODES.includes('merge') }, async () => {
	const priced = parseJSON(await readFile(join(ROOT, 'tmp', 'probes', 's1-image-read', 'price.json'), 'utf8'))
	const counts = new Map(
		(isRecord(priced) && isArray(priced.rows) ? priced.rows : [])
			.filter(isRecord)
			.map((row) => [row.id, row.prompt]),
	)
	for (const name of PARTS) {
		const part = await readPart(name)
		const held = async (folder: string, ids: readonly string[]) =>
			Promise.all(
				ids.map(async (id) => {
					const record = await readCached(join(CACHE, folder, `${id}.json`))
					if (record === undefined || !isRecord(record.row)) throw new Error(`The cache holds no ${folder} row of ${id}`)
					return { row: record.row, model: record.model, projector: record.projector }
				}),
			)
		// Every other row must be cached; a large row is read where the cache holds it.
		const answered = (folder: string, ids: readonly string[]) =>
			ids.filter((id) => !LARGE.includes(id) || existsSync(join(CACHE, folder, `${id}.json`)))
		const forced = await held('forced', answered('forced', part.raw))
		const controls = await held('controls', answered('controls', part.swaps.map((swap) => swap.id)))
		const replies = await held('chat', answered('chat', part.chat))
		const all = [...forced, ...controls, ...replies]
		const done = new Set(all.map((entry) => entry.row.id))
		const models = [...new Set(all.map((entry) => entry.model))]
		const projectors = [...new Set(all.map((entry) => entry.projector))]
		expect([models, projectors.length]).toStrictEqual([[QWEN35_DIGEST], 1])
		const file = {
			version: '1',
			model: QWEN35_DIGEST,
			projector: projectors[0],
			waiting: part.read
				.filter((id) => LARGE.includes(id) && !done.has(id))
				.map((id) => ({ id, reason: WAITING })),
			forced: forced.map((entry) => entry.row),
			controls: controls.map((entry) => entry.row),
			replies: replies.map((entry) => entry.row),
		}
		const text = `${JSON.stringify(file, null, '\t')}\n`
		await writeFile(join(FIXTURES, `${part.part}Rows.json`), text)
		// Learn's counts against the counts learn gave in the price run, which read no reply.
		const miscounts = [...forced, ...replies].filter((entry) => counts.get(entry.row.id) !== entry.row.prompt)
		console.log(
			JSON.stringify({
				part: part.part,
				waiting: file.waiting.map((entry) => entry.id),
				forced: file.forced.length,
				controls: file.controls.length,
				replies: file.replies.length,
				bytes: Buffer.byteLength(text),
				projector: projectors[0],
				miscounts: miscounts.length,
			}),
		)
		expect(miscounts).toStrictEqual([])
	}
})
