// Adds claim 7's `presence` declarations to tests/setupStudy.ts, lines added only. It reads the file
// when it runs, so another writer's lines stay as they stand.
//   helpers  the replay's pin after STUDY_QWEN35_PRESENCE_SEALS, and the row types, parser, readers,
//            and counters before computeStudyPenaltyLeads; the pin must equal the replay's digest
//   rows     the rows file's pin after the replay's pin, taking the SHA-256 of
//            tests/service/fixtures/presenceRows.json as it stands, and the rows reader and the miss
//            collector before countStudyQwen35PresenceMatches
// A second argument `preview` writes the result to tmp/probes/s1-read/preview/setupStudy.ts instead of
// the target. It refuses when an anchor does not occur once, when a name is already declared, when
// the file changes during the edit, or when the result is not the old file with the blocks inserted.
// Run from learn's root, through the execution lane:
//   node tmp/probes/s1-read/declare.ts helpers|rows [preview]
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const ROOT = process.cwd()
const TARGET = join(ROOT, 'tests', 'setupStudy.ts')
const SCRATCH = join(ROOT, 'tmp', 'probes', 's1-read')
const FIXTURES = join(ROOT, 'tests', 'service', 'fixtures')

function hashBytes(path: string): string {
	return createHash('sha256').update(readFileSync(path)).digest('hex')
}

function readBlock(name: string): string {
	return readFileSync(join(SCRATCH, 'blocks', name), 'utf8')
}

const [phase, mode] = process.argv.slice(2)
const REPLAY_PIN = `\tdigest: '${hashBytes(join(FIXTURES, 'presence.json'))}',\n})\n`

// Each insertion names the text that occurs once, and whether the block goes after it or before it.
function listInsertions(): ReadonlyArray<
	Readonly<{ anchor: string; after: boolean; block: string }>
> {
	if (phase === 'helpers') {
		const replay = readBlock('replay.txt')
		if (!replay.includes(REPLAY_PIN))
			throw new Error('The replay block does not pin the replay as it stands')
		return [
			{
				anchor:
					"\tfiles: '2523b855d9ca1d3156c2194845c83481f3185ce9b5924fc0424472a15440fd13',\n})\n",
				after: true,
				block: replay,
			},
			{
				anchor: "/**\n * Computes Ollama's lead at each position of a penalized recording",
				after: false,
				block: readBlock('helpers.txt'),
			},
		]
	}
	if (phase === 'rows') {
		const pin = readBlock('rows.txt')
		if (pin.split("'DIGEST'").length !== 2) throw new Error('rows.txt holds no single placeholder')
		return [
			{
				anchor: REPLAY_PIN,
				after: true,
				block: pin.replace("'DIGEST'", `'${hashBytes(join(FIXTURES, 'presenceRows.json'))}'`),
			},
			{
				anchor: "/**\n * Counts, over the readings' decisive positions",
				after: false,
				block: readBlock('reader.txt'),
			},
		]
	}
	throw new Error('Name the phase: helpers or rows')
}

const NAMES: Readonly<Record<string, readonly string[]>> = {
	helpers: [
		'STUDY_QWEN35_PRESENCE_REPLAY',
		'StudyQwen35PresenceRow',
		'StudyQwen35PresenceReading',
		'parseStudyQwen35PresenceRow',
		'collectStudyQwen35PresenceIds',
		'loadStudyQwen35StrictBackbone',
		'runStudyQwen35PresenceRow',
		'collectStudyQwen35PresenceReadings',
		'readStudyQwen35Presence',
		'countStudyQwen35PresenceMatches',
	],
	rows: [
		'STUDY_QWEN35_PRESENCE_ROWS',
		'readStudyQwen35PresenceRows',
		'collectStudyQwen35PresenceMisses',
	],
}

const source = readFileSync(TARGET, 'utf8')
const before = hashBytes(TARGET)
const insertions = listInsertions()
const declared = (NAMES[phase ?? ''] ?? []).filter((name) =>
	new RegExp(`(?:function|const|interface) ${name}\\b`, 'u').test(source),
)
if (declared.length > 0) throw new Error(`Already declared: ${declared.join(', ')}`)
if (source.includes('\r')) throw new Error('tests/setupStudy.ts holds a carriage return')

const offsets = insertions.map((entry) => {
	const count = source.split(entry.anchor).length - 1
	if (count !== 1) throw new Error(`An anchor occurs ${count} times: ${entry.anchor}`)
	if (entry.block.includes('\r')) throw new Error('A block holds a carriage return')
	return {
		offset: source.indexOf(entry.anchor) + (entry.after ? entry.anchor.length : 0),
		block: entry.block,
	}
})
const ordered = offsets.toSorted((a, b) => a.offset - b.offset)
const parts = ordered.flatMap((entry, index) => [
	source.slice(index === 0 ? 0 : ordered[index - 1]?.offset, entry.offset),
	entry.block,
])
const result = [...parts, source.slice(ordered.at(-1)?.offset)].join('')
const added = ordered.reduce((sum, entry) => sum + entry.block.length, 0)
if (result.length !== source.length + added)
	throw new Error('The result is not the old file with the blocks inserted')
if (hashBytes(TARGET) !== before) throw new Error('tests/setupStudy.ts changed during the edit')
const preview = join(SCRATCH, 'preview')
if (mode === 'preview') {
	mkdirSync(preview, { recursive: true })
	writeFileSync(join(preview, 'setupStudy.ts'), result)
} else writeFileSync(TARGET, result)
console.log(
	JSON.stringify({
		phase,
		preview: mode === 'preview',
		before,
		after: hashBytes(mode === 'preview' ? join(preview, 'setupStudy.ts') : TARGET),
		offsets: ordered.map((entry) => entry.offset),
		added,
	}),
)
