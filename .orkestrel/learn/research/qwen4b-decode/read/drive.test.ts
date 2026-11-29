// The 4B read's resumable driver: each compressed tensor of Ollama's `qwen3.5:4b-q4_K_M` file, in
// header order, read by range from the file and from the `4b-bf16` reference, judged by the committed
// nearest-level rule (`readDecodeTensor`) and by the committed kernel arm (`readDecodeProduct`) on its
// middle row, with the activations `readDecodeFile` seeds by position. Each tensor's row is appended to
// rows-4b.jsonl as it is read, and a ticket starts no tensor after its budget, so a later ticket
// resumes after the last row. Run identity.test.ts first, then this file until the rows file holds
// every compressed tensor, from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-decode-read/drive.test.ts
import type { DecodeRowRecord } from './book.js'
import { appendFileSync } from 'node:fs'
import { computeElements, readArchitecture } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	DECODE_ROWS,
	DECODE_TICKETS,
	checkDecodeIdentity,
	openDecodePair,
	pickDecodeTruth,
	readDecodeHost,
	readDecodeRange,
	readDecodeRows,
} from './book.js'
import { buildDecodeActivations, readDecodeRow } from './files.js'
import { isDecodeFormat, readDecodeProduct, readDecodeTensor } from './rule.js'

/** Holds the seconds after which a ticket starts no further tensor. */
const BUDGET = 190

describe('readDecodeTensor', () => {
	it('reads the next compressed tensors of the 4B file', { timeout: 280_000 }, async () => {
		const began = performance.now()
		const ticket = new Date().toISOString()
		const before = readDecodeHost()
		checkDecodeIdentity()
		const { source, header, base, reference, tensors } = await openDecodePair()
		const architecture = readArchitecture(header.metadata)
		const done = readDecodeRows(DECODE_ROWS)
		expect(done.filter((row, position) => tensors[position]?.name !== row.name)).toStrictEqual([])
		for (const [position, tensor] of tensors.entries()) {
			if (position < done.length) continue
			if ((performance.now() - began) / 1000 > BUDGET) break
			const { name, format, dimensions } = tensor
			if (!isDecodeFormat(format)) throw new Error(`Refused: ${name} holds ${format}`)
			const truth = pickDecodeTruth(reference, tensor)
			const started = performance.now()
			const data = await readDecodeRange(source, header, tensor)
			const target = await readDecodeRange(base, reference, truth.tensor)
			const loaded = performance.now()
			const tally = readDecodeTensor(tensor, data, target, truth.precision)
			const judged = performance.now()
			const columns = dimensions[0] ?? 0
			const middle = Math.floor(computeElements(dimensions) / columns / 2)
			const product = readDecodeProduct(
				architecture,
				format,
				readDecodeRow(tensor, data, middle),
				buildDecodeActivations(columns, 0xdec0 + position),
			)
			const multiplied = performance.now()
			const record: DecodeRowRecord = {
				position,
				name,
				format,
				dimensions,
				row: middle,
				tally,
				product,
				share: Math.abs(product.kernel - product.decoded) / product.bound,
				seconds: {
					read: (loaded - started) / 1000,
					rule: (judged - loaded) / 1000,
					kernel: (multiplied - judged) / 1000,
				},
				ticket,
			}
			appendFileSync(DECODE_ROWS, `${JSON.stringify(record)}\n`)
			console.log(
				`${position} ${name} ${format} elements ${tally.elements} ends ${tally.ends} failed ${tally.failed} zero ${tally.zero} ratio ${tally.ratio} share ${record.share} passed ${product.passed}`,
			)
		}
		const rows = readDecodeRows(DECODE_ROWS)
		const summary = {
			ticket,
			first: done.length,
			end: rows.length,
			compressed: tensors.length,
			seconds: (performance.now() - began) / 1000,
			before,
			after: readDecodeHost(),
		}
		appendFileSync(DECODE_TICKETS, `${JSON.stringify(summary)}\n`)
		console.log(JSON.stringify(summary))
		expect(rows.length).toBeGreaterThanOrEqual(Math.min(tensors.length, done.length + 1))
	})
})
