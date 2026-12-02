// Compares the regenerated rows files with brief 2's, learn against learn: each file's SHA-256 against
// the pin tests/setupStudy.ts holds, and, row by row and position by position, against the file the
// HEAD commit holds, read with `git show`. It reads no replay and no token of Ollama's. It also counts
// the routed cache's encode digests that equal brief 2's cache, which shows whether the regeneration
// encoded afresh. Its control: a copy of each regenerated file with one pick changed must read one
// moved position.
// Run from learn's root: node tmp/probes/s1-image-read/moved.ts
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const PARTS = ['images', 'jpeg']
const SECTIONS = ['forced', 'controls', 'replies']
const CACHE = join('tmp', 'studies', 's1-image-read')

function hash(bytes: string | Uint8Array): string {
	return createHash('sha256').update(bytes).digest('hex')
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
	return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function readList(value: unknown): readonly unknown[] {
	if (!Array.isArray(value)) throw new Error('A rows member is no list')
	return value
}

function readRows(text: string): Readonly<Record<string, unknown>> {
	const value: unknown = JSON.parse(text)
	if (!isRecord(value)) throw new Error('A rows file holds no record')
	return value
}

// Every difference between two rows files: header members, waiting entries, row membership and order,
// and each row's positions.
function compare(before: string, after: string): readonly unknown[] {
	const one = readRows(before)
	const two = readRows(after)
	const header = ['version', 'model', 'projector', 'waiting'].flatMap((member) =>
		JSON.stringify(one[member]) === JSON.stringify(two[member]) ? [] : [{ member }],
	)
	const rows = SECTIONS.flatMap((section) => {
		const old = readList(one[section]).filter(isRecord)
		const made = readList(two[section]).filter(isRecord)
		const ids = (list: ReadonlyArray<Readonly<Record<string, unknown>>>) =>
			list.map((row) => String(row.id))
		const membership =
			JSON.stringify(ids(old)) === JSON.stringify(ids(made))
				? []
				: [{ section, before: ids(old), after: ids(made) }]
		const moved = old.flatMap((row) => {
			const next = made.find((entry) => entry.id === row.id)
			if (next === undefined) return []
			const scalars = ['of', 'prompt', 'reason'].flatMap((member) =>
				row[member] === next[member]
					? []
					: [{ section, id: row.id, member, before: row[member], after: next[member] }],
			)
			const member = section === 'replies' ? 'tokens' : 'picks'
			const left = readList(row[member])
			const right = readList(next[member])
			const length = Math.max(left.length, right.length)
			const positions = Array.from({ length }, (_, position) => position).filter(
				(position) => left[position] !== right[position],
			)
			return [
				...scalars,
				...(positions.length === 0
					? []
					: [{ section, id: row.id, member, lengths: [left.length, right.length], positions }]),
			]
		})
		return [...membership, ...moved]
	})
	return [...header, ...rows]
}

function countPositions(text: string): number {
	const value = readRows(text)
	return SECTIONS.flatMap((section) => readList(value[section]).filter(isRecord)).reduce(
		(sum, row) => sum + readList(row.picks ?? row.tokens).length,
		0,
	)
}

const study = readFileSync(join('tests', 'setupStudy.ts'), 'utf8')

const files = PARTS.map((part) => {
	const path = `tests/service/fixtures/${part}Rows.json`
	const before = execFileSync('git', ['show', `HEAD:${path}`], { encoding: 'utf8' })
	const after = readFileSync(path, 'utf8')
	const pin = new RegExp(`'${part}Rows\\.json'\\),\\s*digest: '([0-9a-f]{64})'`).exec(study)?.[1]
	if (pin === undefined) throw new Error(`No pin of ${part}Rows.json`)
	const value = readRows(after)
	const forced = readList(value.forced).filter(isRecord)
	const [first] = forced
	if (first === undefined) throw new Error(`${path} holds no forced row`)
	const planted = {
		...value,
		forced: [
			{ ...first, picks: readList(first.picks).map((pick, index) => (index === 3 ? -1 : pick)) },
			...forced.slice(1),
		],
	}
	return {
		part,
		pin,
		digest: hash(after),
		committed: hash(before),
		equal: hash(after) === pin,
		bytes: Buffer.byteLength(after),
		rows: Object.fromEntries(SECTIONS.map((section) => [section, readList(value[section]).length])),
		waiting: readList(value.waiting).length,
		positions: countPositions(after),
		moved: compare(before, after),
		control: compare(after, JSON.stringify(planted)),
	}
})

const routed = join(CACHE, 'routed', 'encodes')
const encodes = readdirSync(routed)
	.filter((name) => name.endsWith('.json'))
	.map((name) => {
		const old = join(CACHE, 'encodes', name)
		const bytes = readFileSync(join(routed, name.replace(/\.json$/, '.bin')))
		return {
			name,
			held: existsSync(old),
			same:
				existsSync(old) &&
				hash(readFileSync(join(CACHE, 'encodes', name.replace(/\.json$/, '.bin')))) === hash(bytes),
		}
	})

const record = {
	files,
	encodes: {
		routed: encodes.length,
		held: encodes.filter((entry) => entry.held).length,
		same: encodes.filter((entry) => entry.same).length,
	},
}
writeFileSync(
	join('tmp', 'probes', 's1-image-read', 'moved.json'),
	`${JSON.stringify(record, null, '\t')}\n`,
)
console.log(JSON.stringify(record, null, 2))
