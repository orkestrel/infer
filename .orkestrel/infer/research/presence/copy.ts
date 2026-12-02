// Writes the presence recorder: the s1-sets recorder with the `presence` set's seal added to its
// `SEALS` map. Every replacement must match exactly one place. Run from learn's root:
//   node tmp/probes/s1-pen/copy.ts
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'

const SOURCE = 'tmp/probes/s1-sets/record.test.ts'
const TARGET = 'tmp/probes/s1-sets/recordPresence.test.ts'

const EDITS: ReadonlyArray<readonly [string, string]> = [
	[
		'\tSTUDY_QWEN35_ADDENDA_SEALS,\n',
		'\tSTUDY_QWEN35_ADDENDA_SEALS,\n\tSTUDY_QWEN35_PRESENCE,\n\tSTUDY_QWEN35_PRESENCE_SEALS,\n',
	],
	[
		'\t[STUDY_QWEN35_ADDENDA]: STUDY_QWEN35_ADDENDA_SEALS,\n',
		'\t[STUDY_QWEN35_ADDENDA]: STUDY_QWEN35_ADDENDA_SEALS,\n\t[STUDY_QWEN35_PRESENCE]: STUDY_QWEN35_PRESENCE_SEALS,\n',
	],
]

const original = readFileSync(SOURCE, 'utf8')
let text = original
for (const [from, to] of EDITS) {
	const parts = text.split(from)
	if (parts.length !== 2) throw new Error(`${parts.length - 1} places match ${from.trim()}`)
	text = parts.join(to)
}
writeFileSync(TARGET, text, { flag: 'wx' })

for (const [path, value] of [
	[SOURCE, original],
	[TARGET, text],
])
	console.log(`${createHash('sha256').update(String(value)).digest('hex')} ${path}`)
