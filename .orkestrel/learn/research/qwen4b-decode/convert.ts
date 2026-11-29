// Writes tests/service/fixtures/decodeRows.json from brief 2's committed rows file, each record's text
// unchanged, as a JSON array; then, with `--check`, reads both again, proves every record equal in
// order, and prints the fixture's SHA-256. Run from learn's root:
//   node tmp/probes/s1-decode-read/convert.ts [--check]
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { isDeepStrictEqual } from 'node:util'

const SOURCE = '.orkestrel/learn/research/qwen4b-decode/read/rows-4b.jsonl'
const TARGET = 'tests/service/fixtures/decodeRows.json'

const bytes = readFileSync(SOURCE)
const lines = bytes
	.toString('utf8')
	.split(/\r\n|\n/)
	.filter((line) => line.length > 0)
if (lines.length === 0) throw new Error(`${SOURCE} holds no row`)
if (!process.argv.includes('--check')) writeFileSync(TARGET, `[\n${lines.join(',\n')}\n]\n`)
const written = readFileSync(TARGET)
const records: unknown = JSON.parse(written.toString('utf8'))
const rows: readonly unknown[] = lines.map((line): unknown => JSON.parse(line))
if (!isDeepStrictEqual(records, rows)) throw new Error(`${TARGET} differs from ${SOURCE}`)
console.log(
	JSON.stringify({
		rows: rows.length,
		source: createHash('sha256').update(bytes).digest('hex'),
		fixture: createHash('sha256').update(written).digest('hex'),
		bytes: written.length,
	}),
)
