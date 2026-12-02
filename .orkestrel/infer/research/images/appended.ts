// Compares both merged rows files with HEAD's: the ids each section gains or loses, the held rows whose
// bytes change, the other members that change, the waiting entries, and each gained row's prompt count
// beside the price run's. It prints ids and counts alone, never a pick or a token. Its control: a copy
// with one held row's prompt count raised by one must read that row as changed.
// Run from learn's root: node tmp/probes/s1-image-read/appended.ts
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const SECTIONS = ['forced', 'controls', 'replies'] as const

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
	return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function readFile(text: string) {
	const value: unknown = JSON.parse(text)
	if (!isRecord(value)) throw new Error('A rows file holds no record')
	return value
}

function readRows(file: Readonly<Record<string, unknown>>, section: string) {
	const rows = file[section]
	if (!Array.isArray(rows) || rows.length === 0 || !rows.every(isRecord))
		throw new Error(`The ${section} section holds no rows`)
	return new Map(rows.map((row) => [String(row.id), row]))
}

function compare(held: Readonly<Record<string, unknown>>, next: Readonly<Record<string, unknown>>) {
	return SECTIONS.map((section) => {
		const before = readRows(held, section)
		const after = readRows(next, section)
		return {
			section,
			before: before.size,
			after: after.size,
			gained: [...after.keys()].filter((id) => !before.has(id)),
			lost: [...before.keys()].filter((id) => !after.has(id)),
			changed: [...before.entries()]
				.filter(([id, row]) => after.has(id) && JSON.stringify(row) !== JSON.stringify(after.get(id)))
				.map(([id]) => id),
		}
	})
}

const priced = readFile(readFileSync(join('tmp', 'probes', 's1-image-read', 'price.json'), 'utf8'))
const counts = new Map(
	(Array.isArray(priced.rows) ? priced.rows.filter(isRecord) : []).map((row) => [String(row.id), row.prompt]),
)

for (const name of ['imagesRows.json', 'jpegRows.json']) {
	const held = readFile(
		execFileSync('git', ['show', `HEAD:tests/service/fixtures/${name}`], { encoding: 'utf8' }),
	)
	const next = readFile(readFileSync(join('tests', 'service', 'fixtures', name), 'utf8'))
	const sections = compare(held, next)
	const prompts = sections.flatMap((entry) =>
		entry.gained.map((id) => ({
			id,
			prompt: readRows(next, entry.section).get(id)?.prompt,
			priced: counts.get(id),
		})),
	)
	const members = ['version', 'model', 'projector'].filter((key) => held[key] !== next[key])
	const [first] = readRows(held, 'forced').values()
	if (first === undefined) throw new Error('No held row')
	const planted = {
		...held,
		forced: [...readRows(held, 'forced').values()].map((row) =>
			row.id === first.id ? { ...row, prompt: Number(row.prompt) + 1 } : row,
		),
	}
	const control = compare(held, planted).flatMap((entry) => entry.changed)
	console.log(
		JSON.stringify({
			file: name,
			sections,
			members,
			waiting: { before: held.waiting, after: next.waiting },
			prompts,
			control,
		}),
	)
	if (control.length !== 1 || control[0] !== first.id) process.exitCode = 1
}
