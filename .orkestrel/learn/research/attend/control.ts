// Builds the window-fault control tree of s1-attend's real-image comparison: every tracked file of
// the worktree, as its working bytes, copied into tmp/probes/s1-attend/control/, then the vision
// window shortened by one row in that tree's src/core/helpers.ts alone, and arms.test.ts copied into
// its tmp/probes/s1-attend/. It writes no tracked file of the worktree, and refuses an existing
// control tree and an edit that does not occur exactly one time. Run from the worktree's root,
// through the execution lane:
//   node tmp/probes/s1-attend/control.ts
// The control tree resolves its packages from the worktree's node_modules, an ancestor folder.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

const folder = resolve('tmp/probes/s1-attend')
const control = join(folder, 'control')
const target = 'src/core/helpers.ts'
const before = '\t\tpatches - 1,'
const after = '\t\tpatches - 2,'

function digest(path: string): string {
	return createHash('sha256').update(readFileSync(path)).digest('hex')
}

if (existsSync(control)) throw new Error(`${control} exists`)
const names = execFileSync('git', ['ls-files', '-z'], { maxBuffer: 64 * 1024 * 1024 })
	.toString('utf8')
	.split('\0')
	.filter((name) => name !== '')
for (const name of names) {
	mkdirSync(dirname(join(control, name)), { recursive: true })
	copyFileSync(name, join(control, name))
}
const text = readFileSync(join(control, target), 'utf8')
const parts = text.split(before)
if (parts.length !== 2) throw new Error(`the edit occurs ${parts.length - 1} times in ${target}`)
writeFileSync(join(control, target), parts.join(after))
mkdirSync(join(control, 'tmp', 'probes', 's1-attend'), { recursive: true })
copyFileSync(join(folder, 'arms.test.ts'), join(control, 'tmp', 'probes', 's1-attend', 'arms.test.ts'))
const differing = names.filter((name) => digest(name) !== digest(join(control, name)))
console.log(
	JSON.stringify({
		files: names.length,
		differing,
		worktree: digest(target),
		control: digest(join(control, target)),
		probe: digest(join(control, 'tmp', 'probes', 's1-attend', 'arms.test.ts')),
	}),
)
