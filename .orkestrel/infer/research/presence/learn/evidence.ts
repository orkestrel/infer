// Writes brief 3's review evidence and removes its preview copies: the diff of tests/setupStudy.ts
// against HEAD and of the untracked tests/service/penalty.test.ts against an empty file, under
// tmp/units/, then the SHA-256 and size of each owned file, fixture, diff, and script to track. It
// reads git without writing it, and removes only tmp/probes/s1-read/preview/.
// Run from learn's root, through the execution lane:
//   node tmp/probes/s1-read/evidence.ts
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, rmSync, writeFileSync } from 'node:fs'

const SCRATCH = 'tmp/probes/s1-read'
const SETUP = 'tmp/units/s1-read-3-setupStudy.diff'
const CASES = 'tmp/units/s1-read-3-penalty.diff'

function runGit(args: readonly string[]): string {
	const outcome = spawnSync('git', args, { encoding: 'utf8', maxBuffer: 16_777_216 })
	console.log(`$ git ${args.join(' ')} -> exit ${outcome.status}`)
	if (outcome.status === null || outcome.status > 1) throw new Error(outcome.stderr)
	return outcome.stdout
}

writeFileSync(SETUP, runGit(['diff', '--', 'tests/setupStudy.ts']))
writeFileSync(
	CASES,
	runGit(['diff', '--no-index', '--', '/dev/null', 'tests/service/penalty.test.ts']),
)
console.log(runGit(['diff', '--numstat', '--', 'tests/setupStudy.ts']))
console.log(runGit(['status', '--porcelain']))
console.log(runGit(['log', '--oneline', '-1']))
rmSync(`${SCRATCH}/preview`, { recursive: true, force: true })
for (const path of [
	'tests/service/fixtures/presenceRows.json',
	'tests/service/fixtures/presence.json',
	'tests/service/penalty.test.ts',
	'tests/setupStudy.ts',
	SETUP,
	CASES,
	`${SCRATCH}/presence.test.ts`,
	`${SCRATCH}/declare.ts`,
	`${SCRATCH}/check.ts`,
	`${SCRATCH}/evidence.ts`,
	`${SCRATCH}/blocks/replay.txt`,
	`${SCRATCH}/blocks/helpers.txt`,
	`${SCRATCH}/blocks/rows.txt`,
	`${SCRATCH}/blocks/reader.txt`,
]) {
	const bytes = readFileSync(path)
	console.log(
		JSON.stringify({
			path,
			bytes: bytes.length,
			digest: createHash('sha256').update(bytes).digest('hex'),
		}),
	)
}
