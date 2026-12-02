// Writes the requests of claim 5's alternatives recording: for each main chat row of the `images` set
// and of the supplement `addenda`'s `jpeg-` strata, the sealed body, the `body` string of the
// scenario's `ollama` goal, with `,"top_logprobs":5` after `"logprobs":true` and no other byte changed.
// It reads each set under its seal, checks each written file against its sealed body byte for byte,
// with planted controls, and writes a manifest naming each request and its sealed body by SHA-256. It
// reads no reply and runs no model. It writes under tmp/studies/s1-gen-read/ only.
// Run from learn's root through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-gen-read/generate.test.ts
import { createHash } from 'node:crypto'
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { isDeepStrictEqual } from 'node:util'
import { isRecord, isString, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN35_ADDENDA,
	STUDY_QWEN35_ADDENDA_SEALS,
	STUDY_QWEN35_SEALS,
	readStudyQwen35Set,
	readStudyQwen35Strata,
} from '../../../tests/setupStudy.ts'

const OUTPUT = join(process.cwd(), 'tmp', 'studies', 's1-gen-read')
const REQUESTS = join(OUTPUT, 'requests')
const ANCHOR = '"logprobs":true'
const FIELD = ',"top_logprobs":5'
const PARTS = [
	{ part: 'images', set: 'images', seals: STUDY_QWEN35_SEALS.images },
	{ part: 'jpeg', set: STUDY_QWEN35_ADDENDA, seals: STUDY_QWEN35_ADDENDA_SEALS },
] as const
// The rows the brief names, which the strata must list.
const ROWS = [
	'images-031',
	'images-032',
	'images-033',
	'images-034',
	'images-035',
	'images-036',
	'images-037',
	'images-038',
	'addenda-047',
	'addenda-048',
	'addenda-049',
	'addenda-050',
	'addenda-051',
	'addenda-052',
	'addenda-053',
	'addenda-054',
]

function computeDigest(bytes: Uint8Array | string): string {
	return createHash('sha256').update(bytes).digest('hex')
}

// Reads each part's main chat rows and their sealed bodies, from a set that reads its seal.
async function readSealed(part: (typeof PARTS)[number]) {
	const set = await readStudyQwen35Set(part.set)
	expect(set.digests).toStrictEqual(part.seals)
	const main = readStudyQwen35Strata(set.declaration.rubric.criteria)
		.filter((stratum) => part.part === 'images' || stratum.stratum.startsWith('jpeg-'))
		.flatMap((stratum) => stratum.main)
		.toSorted()
	return main.flatMap((row) => {
		const input = set.declaration.scenarios.find((scenario) => scenario.id === row)?.goals[0]?.input
		if (!isRecord(input) || !isString(input.route) || !isString(input.body))
			throw new Error(`${row} sends no request`)
		return input.route === '/api/chat' ? [{ row, body: input.body }] : []
	})
}

function buildRequest(row: string, body: string): string {
	const parts = body.split(ANCHOR)
	if (parts.length !== 2 || body.includes('top_logprobs'))
		throw new Error(`${row} holds ${parts.length - 1} anchors, or already asks for alternatives`)
	return parts.join(`${ANCHOR}${FIELD}`)
}

// True only where removing one run of the field's bytes gives the sealed bytes, and the parsed request
// is the parsed sealed body with `top_logprobs` 5 and nothing else changed.
function matchesAddedField(sealed: Buffer, request: Buffer): boolean {
	const field = Buffer.from(FIELD)
	const at = request.indexOf(field)
	if (at < 0 || request.length !== sealed.length + field.length) return false
	if (!Buffer.concat([request.subarray(0, at), request.subarray(at + field.length)]).equals(sealed))
		return false
	const held = parseJSON(sealed.toString('utf8'))
	const sent = parseJSON(request.toString('utf8'))
	if (!isRecord(held) || !isRecord(sent)) return false
	const { top_logprobs: alternatives, ...rest } = sent
	return alternatives === 5 && isDeepStrictEqual(rest, held)
}

it('writes each main chat row’s request, its sealed body with the one field added', async () => {
	const sealed = (await Promise.all(PARTS.map((part) => readSealed(part)))).flat()
	expect(sealed.map((entry) => entry.row)).toStrictEqual(ROWS)
	await mkdir(REQUESTS, { recursive: true })
	const requests = []
	for (const { row, body } of sealed) {
		const path = join(REQUESTS, `${row}.json`)
		await writeFile(path, buildRequest(row, body))
		const written = await readFile(path)
		const original = Buffer.from(body)
		expect(matchesAddedField(original, written)).toBe(true)
		// The controls: the sealed bytes alone, one other byte changed, another count of alternatives,
		// and one byte added each fail the check.
		const changed = Buffer.from(written)
		changed[changed.indexOf('sealed-')] = 'S'.charCodeAt(0)
		const planted = [
			original,
			changed,
			Buffer.from(written.toString('utf8').replace(FIELD, ',"top_logprobs":4')),
			Buffer.concat([written, Buffer.from(' ')]),
		]
		expect(planted.map((bytes) => matchesAddedField(original, bytes))).toStrictEqual(
			planted.map(() => false),
		)
		requests.push({
			row,
			route: '/api/chat',
			sealed: computeDigest(original),
			sealedBytes: original.length,
			request: computeDigest(written),
			bytes: written.length,
		})
	}
	expect((await readdir(REQUESTS)).toSorted()).toStrictEqual(
		ROWS.map((row) => `${row}.json`).toSorted(),
	)
	const manifest = `${JSON.stringify({ version: '1', field: FIELD, requests }, null, '\t')}\n`
	await writeFile(join(OUTPUT, 'manifest.json'), manifest)
	console.log(JSON.stringify({ manifest: computeDigest(manifest), requests }))
})
