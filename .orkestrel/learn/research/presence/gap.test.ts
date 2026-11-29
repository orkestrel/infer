// Locates, in each sealed `presence` reply, any emitted text the listed log-probability entries do
// not cover: Ollama reports a completion count, one entry a token, and the response text. For each row
// whose entries' bytes differ from the response's bytes, or whose completion count differs from its
// entry count, it prints both counts, the first differing byte, the entry position there, and the text
// around it. It reads the sealed results alone and writes nothing. The control: a reply with one
// middle entry removed must read as differing. Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/gap.test.ts
import { readdir } from 'node:fs/promises'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString } from '@orkestrel/contract'
import { collectStudyEvidence, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'

const RESULTS = join(process.cwd(), 'tmp', 'studies', 'presence')

function compareBytes(response: string, entries: ReadonlyArray<readonly number[]>) {
	const expected = Buffer.from(response, 'utf8')
	const held = Buffer.from(entries.flat())
	if (expected.equals(held)) return undefined
	let offset = 0
	while (offset < expected.length && offset < held.length && expected[offset] === held[offset])
		offset += 1
	let position = 0
	let covered = 0
	while (position < entries.length && covered + (entries[position]?.length ?? 0) <= offset) {
		covered += entries[position]?.length ?? 0
		position += 1
	}
	return {
		responseBytes: expected.length,
		entryBytes: held.length,
		offset,
		position,
		response: expected.subarray(Math.max(0, offset - 20), offset + 30).toString('utf8'),
		held: held.subarray(Math.max(0, offset - 20), offset + 30).toString('utf8'),
	}
}

it('locates text the presence entries do not cover', async () => {
	let read = 0
	let controlled = 0
	for (const name of await readdir(RESULTS, { withFileTypes: true })) {
		if (!name.isDirectory()) continue
		let result
		try {
			result = await readStudyResult(join(RESULTS, name.name))
		} catch (error) {
			console.log(JSON.stringify({ unread: name.name, error: String(error) }))
			continue
		}
		if (result.status !== 'sealed') {
			console.log(JSON.stringify({ unread: name.name, status: result.status }))
			continue
		}
		const evidence = Object.values(await collectStudyEvidence(result)).flat()
		const reply = evidence.find((row) => row.event === 'reply')?.value
		const body = isRecord(reply) && isRecord(reply.body) ? reply.body : undefined
		if (body === undefined || !isString(body.response) || !isArray(body.logprobs))
			throw new Error(`${name.name} holds no response and entries`)
		const entries = body.logprobs.map((entry) => {
			if (!isRecord(entry) || !isArray(entry.bytes)) throw new Error(`${name.name} holds no bytes`)
			return entry.bytes.filter(isNumber)
		})
		read += 1
		const difference = compareBytes(body.response, entries)
		if (difference !== undefined || body.eval_count !== entries.length)
			console.log(
				JSON.stringify({
					trial: name.name,
					completion: body.eval_count,
					entries: entries.length,
					reason: body.done_reason,
					difference: difference ?? null,
				}),
			)
		if (difference === undefined && entries.length > 2) {
			const middle = Math.floor(entries.length / 2)
			if (compareBytes(body.response, entries.toSpliced(middle, 1)) !== undefined) controlled += 1
			else throw new Error(`${name.name} reads equal with an entry removed`)
		}
	}
	console.log(JSON.stringify({ read, controlled }))
	expect(read).toBe(38)
	expect(controlled).toBeGreaterThan(0)
})
