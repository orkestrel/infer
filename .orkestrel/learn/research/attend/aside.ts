// Moves the candidate files the base tree's probe copy wrote in ticket 9 out of arms/candidate into
// arms/aside, so the worktree's own probe encodes those images again. The files are the ones named
// on ticket 9's journal line `"pending"`, which the worktree's probe printed before the nested copy
// ran. It writes nothing outside tmp/probes/s1-attend/arms, and refuses an existing arms/aside.
// Run from the worktree's root, through the execution lane:
//   node tmp/probes/s1-attend/aside.ts
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync } from 'node:fs'
import { join } from 'node:path'

const JOURNAL = '<home>/WebstormProjects/learn/tmp/units/s1-attend-2-9.jsonl'
const arms = 'tmp/probes/s1-attend/arms'
const aside = join(arms, 'aside')

const first = readFileSync(JOURNAL, 'utf8')
	.split(/\r\n|\n/)
	.find((line) => line.includes('"pending"'))
if (first === undefined) throw new Error('ticket 9 printed no pending line')
const parsed: unknown = JSON.parse(first)
if (typeof parsed !== 'object' || parsed === null || !('pending' in parsed)) {
	throw new Error('the pending line holds no list')
}
if (!Array.isArray(parsed.pending)) throw new Error('the pending line holds no list')
if (existsSync(aside)) throw new Error(`${aside} exists`)
mkdirSync(aside, { recursive: true })
const present = new Set(readdirSync(join(arms, 'candidate')))
const moved = parsed.pending.map((name) => `${String(name)}.json`).filter((name) => present.has(name))
for (const name of moved) renameSync(join(arms, 'candidate', name), join(aside, name))
console.log(JSON.stringify({ pending: parsed.pending.length, moved, remaining: present.size - moved.length }))
