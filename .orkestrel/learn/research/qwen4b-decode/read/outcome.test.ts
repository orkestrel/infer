// Names the outcome row of the committed table from the 4B read's records: the identity record, every
// compressed tensor's row, and the four controls. It sums the rows by format through
// `summarizeDecodeEntries`, lists each tensor that fails or whose largest gap comes within 1% of its
// bound in either arm, and refuses a verdict on a missing, extra, or malformed row or control. `Clean`
// takes the gate, every control flagged in its place, no failing element, and every kernel row within
// its bound; `No reading` takes a gate or control that does not hold; any other reading is `Failing`,
// which needs the element-level read that separates `Fault` from `Neither`. Writes
// tmp/probes/s1-decode-read/outcome-4b.json before it asserts. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-decode-read/outcome.test.ts
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { STUDY_QWEN4B_TENSOR } from '../../../tests/setupStudy.js'
import {
	DECODE_FOLDER,
	DECODE_ROWS,
	checkDecodeIdentity,
	computeDecodeDigest,
	openDecodePair,
	readDecodeRows,
} from './book.js'
import { summarizeDecodeEntries } from './files.js'
import { readDecodeControl } from './verdict.js'

const CONTROLS = ['nibble', 'ql', 'scale', 'flip']

describe('summarizeDecodeEntries', () => {
	it('names the outcome row over every compressed tensor of the 4B file', async () => {
		checkDecodeIdentity()
		const { tensors } = await openDecodePair()
		const rows = readDecodeRows(DECODE_ROWS)
		expect(rows.map((row) => [row.name, row.format])).toStrictEqual(
			tensors.map((tensor) => [tensor.name, tensor.format]),
		)
		const controls = CONTROLS.map((fault) =>
			readDecodeControl(
				fault,
				readFileSync(join(DECODE_FOLDER, `control-${fault}.json`), 'utf8'),
				rows,
			),
		)
		const summary = summarizeDecodeEntries(
			rows.map((row) => ({
				name: row.name,
				format: row.format,
				tally: row.tally,
				row: row.row,
				product: row.product,
				rule: row.seconds.rule,
				kernel: row.seconds.kernel,
			})),
		)
		const near = rows
			.filter((row) => row.tally.ratio >= 0.99 || row.share >= 0.99)
			.map((row) => ({
				position: row.position,
				name: row.name,
				format: row.format,
				ratio: row.tally.ratio,
				share: row.share,
			}))
		const held = controls.every((control) => control.held)
		const clean = summary.failing.length === 0 && summary.unequal.length === 0
		const record = {
			outcome: held ? (clean ? 'Clean' : 'Failing') : 'No reading',
			rows: {
				count: rows.length,
				digest: await computeDecodeDigest(DECODE_ROWS),
				elements: rows.reduce((sum, row) => sum + row.tally.elements, 0),
				checked: rows.reduce((sum, row) => sum + row.tally.checked, 0),
				read: rows.reduce((sum, row) => sum + row.seconds.read, 0),
				rule: rows.reduce((sum, row) => sum + row.seconds.rule, 0),
				kernel: rows.reduce((sum, row) => sum + row.seconds.kernel, 0),
			},
			flip: STUDY_QWEN4B_TENSOR,
			controls,
			summary,
			near,
		}
		writeFileSync(
			join(DECODE_FOLDER, 'outcome-4b.json'),
			`${JSON.stringify(record, undefined, '\t')}\n`,
		)
		console.log(JSON.stringify({ ...record, near: near.length }))
		expect(controls.map((control) => control.fault)).toStrictEqual(CONTROLS)
		expect(record.outcome).toBe('Clean')
	})
})
