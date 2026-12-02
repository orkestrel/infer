// Renders every `studies/bottlenecks/*.json` snapshot into the table between the
// `<!-- bottlenecks:begin -->` and `<!-- bottlenecks:end -->` markers of
// `.orkestrel/infer/research/bottlenecks.md`. The output depends on the snapshots alone.
// Usage: node studies/renderBottlenecks.ts
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** Holds the workspace root, which this script sits one directory below. */
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')

/** Holds the directory of the release snapshots. */
const SNAPSHOTS = join(ROOT, 'studies', 'bottlenecks')

/** Holds the ledger the table renders into. */
const LEDGER = join(ROOT, '.orkestrel', 'infer', 'research', 'bottlenecks.md')

/** Holds the line that opens the rendered region. */
const BEGIN = '<!-- bottlenecks:begin -->'

/** Holds the line that closes the rendered region. */
const END = '<!-- bottlenecks:end -->'

/** Holds the sentence that leads the rendered table. */
const LEAD = 'Each cell is the median of five runs on the host its snapshot names.'

/** Holds the marker of a missing cell. */
const MISSING = '–'

/** Holds the name of the calibration row, whose values are first-token ratios. */
const CALIBRATION = 'calibration.first'

/** Describes one seam row of a snapshot. */
interface Row {
	readonly seam: string
	readonly unit: string
	readonly median: number
	readonly spread: number
	readonly busy: number
}

/** Describes one parsed snapshot. */
interface Snapshot {
	readonly version: string
	readonly commit: string
	readonly date: string
	readonly host: string
	readonly inside: boolean
	readonly rows: readonly Row[]
}

function isObject(value: unknown): value is Readonly<Record<string, unknown>> {
	return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function readText(source: Readonly<Record<string, unknown>>, key: string): string {
	const value = source[key]
	if (typeof value !== 'string') throw new Error(`A snapshot member ${key} is not a string.`)
	return value
}

function readNumber(source: Readonly<Record<string, unknown>>, key: string): number {
	const value = source[key]
	if (typeof value !== 'number') throw new Error(`A snapshot member ${key} is not a number.`)
	return value
}

function readRecord(
	source: Readonly<Record<string, unknown>>,
	key: string,
): Readonly<Record<string, unknown>> {
	const value = source[key]
	if (!isObject(value)) throw new Error(`A snapshot member ${key} is not an object.`)
	return value
}

function readList(source: Readonly<Record<string, unknown>>, key: string): readonly unknown[] {
	const value = source[key]
	if (!Array.isArray(value)) throw new Error(`A snapshot member ${key} is not an array.`)
	return value
}

function parseRow(value: unknown): Row {
	if (!isObject(value)) throw new Error('A snapshot seam is not an object.')
	return {
		seam: readText(value, 'seam'),
		unit: readText(value, 'unit'),
		median: readNumber(value, 'median'),
		spread: readNumber(value, 'spread'),
		busy: readNumber(value, 'busy'),
	}
}

function parseSnapshot(text: string): Snapshot {
	const root: unknown = JSON.parse(text)
	if (!isObject(root)) throw new Error('A snapshot is not an object.')
	if (root.schema !== 1) throw new Error('A snapshot schema is not 1.')
	const calibration = readRecord(root, 'calibration')
	const ratios = readList(calibration, 'ratios').filter((ratio) => typeof ratio === 'number')
	const low = Math.min(...ratios)
	const high = Math.max(...ratios)
	const median = readNumber(calibration, 'median')
	const row: Row = {
		seam: CALIBRATION,
		unit: 'ratio',
		median,
		spread: median === 0 ? Number.NaN : (high - low) / median,
		busy: Number.NaN,
	}
	return {
		version: readText(root, 'version'),
		commit: readText(root, 'commit'),
		date: readText(root, 'date'),
		host: readText(readRecord(root, 'host'), 'key'),
		inside: calibration.inside === true,
		rows: [...readList(root, 'seams').map(parseRow), row],
	}
}

function compareVersions(left: Snapshot, right: Snapshot): number {
	const sides = [left, right].map((snapshot) => snapshot.version.split('.').map(Number))
	const [a = [], b = []] = sides
	const length = Math.max(a.length, b.length)
	for (const index of Array.from({ length }, (_, position) => position)) {
		const difference = (a[index] ?? 0) - (b[index] ?? 0)
		if (difference !== 0) return difference
	}
	return 0
}

function formatNumber(value: number, unit: string): string {
	if (!Number.isFinite(value)) return MISSING
	if (unit === 'ms' || unit === 'tok/s') return value.toFixed(1)
	if (unit === 'count' || unit === 'bytes') return value.toFixed(0)
	return value.toFixed(3)
}

function formatShare(value: number): string {
	return Number.isFinite(value) ? value.toFixed(3) : MISSING
}

function formatCell(row: Row | undefined): string {
	if (row === undefined) return MISSING
	return `${formatNumber(row.median, row.unit)} (${formatShare(row.spread)})`
}

function formatDelta(latest: Row | undefined, earlier: Row | undefined): string {
	if (latest === undefined || earlier === undefined || earlier.median === 0) return MISSING
	const change = latest.median / earlier.median - 1
	if (!Number.isFinite(change)) return MISSING
	return `${change >= 0 ? '+' : ''}${change.toFixed(3)}`
}

function renderTable(snapshots: readonly Snapshot[]): string {
	const latest = snapshots.at(-1)
	const earlier = snapshots.at(-2)
	const seams = [...new Set(snapshots.flatMap((snapshot) => snapshot.rows.map((row) => row.seam)))]
	const heads = snapshots.map((snapshot) => `${snapshot.version} median (spread)`)
	const lines = [
		`| ${['Seam', 'Unit', ...heads, 'Busy median', 'Delta'].join(' | ')} |`,
		`| ${['---', '---', ...heads.map(() => '---'), '---', '---'].join(' | ')} |`,
	]
	for (const seam of seams) {
		const rows = snapshots.map((snapshot) => snapshot.rows.find((row) => row.seam === seam))
		const last = latest?.rows.find((row) => row.seam === seam)
		const unit = rows.find((row) => row !== undefined)?.unit ?? MISSING
		const before = earlier?.rows.find((row) => row.seam === seam)
		const delta = earlier === undefined ? MISSING : formatDelta(last, before)
		lines.push(
			`| ${[`\`${seam}\``, unit, ...rows.map(formatCell), formatShare(last?.busy ?? Number.NaN), delta].join(' | ')} |`,
		)
	}
	return lines.join('\n')
}

function renderHosts(snapshots: readonly Snapshot[]): string {
	return snapshots
		.map(
			(snapshot) =>
				`- \`${snapshot.version}\` on \`${snapshot.host}\` at commit \`${snapshot.commit.slice(0, 8)}\` (${snapshot.date}); calibration ${snapshot.inside ? 'inside' : 'outside'} \`FIRST_BAND\`.`,
		)
		.join('\n')
}

function renderRegion(snapshots: readonly Snapshot[]): string {
	return [BEGIN, '', LEAD, '', renderTable(snapshots), '', renderHosts(snapshots), '', END].join(
		'\n',
	)
}

const snapshots = readdirSync(SNAPSHOTS)
	.filter((name) => name.endsWith('.json'))
	.toSorted()
	.map((name) => parseSnapshot(readFileSync(join(SNAPSHOTS, name), 'utf8')))
	.toSorted(compareVersions)
if (snapshots.length === 0) throw new Error(`No snapshot sits in ${SNAPSHOTS}.`)
const ledger = readFileSync(LEDGER, 'utf8')
const begin = ledger.indexOf(BEGIN)
const end = ledger.indexOf(END)
if (begin === -1 || end === -1 || end < begin) {
	throw new Error(`The ledger lacks the ${BEGIN} and ${END} markers in order.`)
}
writeFileSync(
	LEDGER,
	`${ledger.slice(0, begin)}${renderRegion(snapshots)}${ledger.slice(end + END.length)}`,
)
console.log(`Rendered ${snapshots.length} snapshot(s) into ${LEDGER}.`)
