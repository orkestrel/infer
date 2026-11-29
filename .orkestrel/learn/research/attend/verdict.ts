// Reads compare-arms.json and compare-control.json, the readings compare.test.ts writes, against
// B_real. It requires, for every image images.json lists within 300 tokens, in the strict and the
// fast mode, a finite candidate reading at most B_real and a finite control reading past it, and
// refuses a missing, repeated, or extra row. It prints one table row per image, the digest of every
// reading file, and one digest over each arm folder's image files in name order, and exits 1 on any
// failed requirement. Run from the worktree's root, through the execution lane:
//   node tmp/probes/s1-attend/verdict.ts
import { createHash } from 'node:crypto'
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const BOUND = 4e-3
const folder = 'tmp/probes/s1-attend'
const modes = ['strict', 'fast']

function digest(parts: readonly (string | Uint8Array)[]): string {
	return parts.reduce((hash, part) => hash.update(part), createHash('sha256')).digest('hex')
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
	return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function readList(value: unknown): readonly Readonly<Record<string, unknown>>[] {
	if (!Array.isArray(value) || !value.every(isRecord)) throw new Error('no list of records')
	return value
}

function readReadings(name: string): ReadonlyMap<string, number> {
	const parsed: unknown = JSON.parse(readFileSync(join(folder, name), 'utf8'))
	if (!isRecord(parsed)) throw new Error(`${name} holds no readings`)
	const rows = readList(parsed.readings)
	const readings = new Map(
		rows.map((row) => [`${String(row.image)} ${String(row.mode)}`, Number(row.error)] as const),
	)
	if (readings.size !== rows.length) throw new Error(`${name} repeats a row`)
	return readings
}

const images = readList(JSON.parse(readFileSync(join(folder, 'images.json'), 'utf8')))
	.filter((entry) => Number(entry.tokens) <= 300)
	.map((entry) => ({ image: String(entry.image), tokens: Number(entry.tokens) }))
	.toSorted((a, b) => b.tokens - a.tokens || a.image.localeCompare(b.image))
const arms = readReadings('compare-arms.json')
const control = readReadings('compare-control.json')
const expected = images.length * modes.length
const failures: string[] = []
if (images.length === 0) failures.push('no image')
if (arms.size !== expected) failures.push(`compare-arms.json holds ${arms.size} of ${expected} rows`)
if (control.size !== expected) {
	failures.push(`compare-control.json holds ${control.size} of ${expected} rows`)
}
const table = images.map((entry) => {
	const cells = modes.flatMap((mode) => {
		const key = `${entry.image} ${mode}`
		const candidate = arms.get(key) ?? Number.NaN
		const fault = control.get(key) ?? Number.NaN
		if (!(Number.isFinite(candidate) && candidate <= BOUND)) {
			failures.push(`${key}: the candidate reads ${candidate}`)
		}
		if (!(Number.isFinite(fault) && fault > BOUND)) {
			failures.push(`${key}: the control reads ${fault}`)
		}
		return [candidate.toExponential(3), fault.toExponential(3)]
	})
	return `| \`${entry.image}\` | ${entry.tokens} | ${cells.join(' | ')} |`
})
const summary = modes.map((mode) => {
	const candidate = images.map((entry) => arms.get(`${entry.image} ${mode}`) ?? Number.NaN)
	const fault = images.map((entry) => control.get(`${entry.image} ${mode}`) ?? Number.NaN)
	return {
		mode,
		candidate: [Math.min(...candidate), Math.max(...candidate)],
		control: [Math.min(...fault), Math.max(...fault)],
	}
})
const files = ['compare-arms.json', 'compare-control.json', 'images.json'].map(
	(name) => `${digest([readFileSync(join(folder, name))])} ${name}`,
)
const folders = ['base', 'candidate', 'control'].map((arm) => {
	const names = readdirSync(join(folder, 'arms', arm)).toSorted()
	const parts = names.flatMap((name) => [name, readFileSync(join(folder, 'arms', arm, name))])
	return `${digest(parts)} arms/${arm} (${names.length} files)`
})
// The files set aside were written by a second process on the same code, so a rewritten file must
// hold the same embedding digest.
const repeats = readdirSync(join(folder, 'arms', 'aside')).map((name) => {
	const [first, second] = ['aside', 'candidate'].map((arm) => {
		const parsed: unknown = JSON.parse(readFileSync(join(folder, 'arms', arm, name), 'utf8'))
		if (!isRecord(parsed) || typeof parsed.digest !== 'string') {
			throw new Error(`${arm}/${name} holds no digest`)
		}
		return parsed.digest
	})
	if (first !== second) failures.push(`${name}: two encodes of the candidate differ`)
	return first === second
})
console.log(JSON.stringify({ repeated: repeats.length, equal: repeats.filter(Boolean).length }))
writeFileSync(join(folder, 'verdict.md'), `${table.join('\n')}\n`)
console.log(table.join('\n'))
console.log(JSON.stringify({ bound: BOUND, images: images.length, summary }))
console.log([...files, ...folders].join('\n'))
console.log(JSON.stringify({ failures }))
process.exitCode = failures.length === 0 ? 0 : 1
