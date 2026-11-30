// Draws `tests/services/ollama/fixtures/guides.json.gz`, the guides item 2's sealed redraw reads:
// every Markdown file of the `guides/` folder at `@orkestrel/scaffold`'s 0.0.145 release commit, read
// from the sibling checkout through `git ls-tree` and `git show`, as `{ name, text }` rows sorted by
// name, in gzipped JSON. It prints the fixture's SHA-256, the row count, and the byte totals.
// Run from learn's root:
//   node .orkestrel/learn/research/guides/draw.ts
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { gzipSync } from 'node:zlib'

const SCAFFOLD = resolve('..', 'scaffold')
const RELEASE = '4fc341671'
const FOLDER = 'guides/'
const TARGET = resolve('tests', 'services', 'ollama', 'fixtures', 'guides.json.gz')
const LIMIT = 64 * 1024 * 1024

function readGit(parameters: readonly string[]): Buffer {
	return execFileSync('git', ['-C', SCAFFOLD, ...parameters], { maxBuffer: LIMIT })
}

const names = readGit(['ls-tree', '--name-only', '-z', RELEASE, '--', FOLDER])
	.toString('utf8')
	.split('\0')
	.filter((path) => path.endsWith('.md'))
	.map((path) => path.slice(FOLDER.length))
	.toSorted()
if (names.length === 0) throw new Error(`${RELEASE}:${FOLDER} lists no Markdown file`)

const files = names.map((name) => ({
	name,
	bytes: readGit(['show', `${RELEASE}:${FOLDER}${name}`]),
}))
const json = Buffer.from(
	JSON.stringify(files.map((file) => ({ name: file.name, text: file.bytes.toString('utf8') }))),
)
const fixture = gzipSync(json, { level: 9 })
writeFileSync(TARGET, fixture)
console.log(
	JSON.stringify({
		sha256: createHash('sha256').update(fixture).digest('hex'),
		rows: files.length,
		source: files.reduce((total, file) => total + file.bytes.length, 0),
		json: json.length,
		compressed: fixture.length,
	}),
)
