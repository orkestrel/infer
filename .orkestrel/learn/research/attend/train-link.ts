// Links the worktree's tmp/ref to the main checkout's tmp/ref for the service tickets, which read
// their model files from the workspace root, and removes that link afterwards.
// Usage: node tmp/probes/s1-train/link.ts link|unlink
import { existsSync, lstatSync, readdirSync, rmdirSync, symlinkSync } from 'node:fs'
import { join } from 'node:path'

const path = join(import.meta.dirname, '..', '..', 'ref')
const target = '<home>/WebstormProjects/learn/tmp/ref'
const mode = process.argv[2]

if (mode === 'link') {
	if (existsSync(path)) throw new Error(`${path} already exists`)
	symlinkSync(target, path, 'junction')
	console.log(`linked ${path} to ${target}: ${readdirSync(path).length} entries`)
} else if (mode === 'unlink') {
	if (!lstatSync(path).isSymbolicLink()) throw new Error(`${path} is not a link`)
	rmdirSync(path)
	console.log(
		`removed ${path}: link present ${existsSync(path)}, target entries ${readdirSync(target).length}`,
	)
} else {
	throw new Error('Usage: node tmp/probes/s1-train/link.ts link|unlink')
}
