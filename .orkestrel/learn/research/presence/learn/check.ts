// Runs the steps of one s1-read ticket in order, printing each command and its exit code, and exits 1
// when a step fails. `git diff --no-index` exits 1 on a difference, which is reported and not failed.
//   preview helpers|rows  declares into the preview copy, formats a second copy, and diffs the two
//   apply helpers|rows    previews, and declares into the target only where the preview is formatted,
//                         then runs the static steps
//   static                the format check, the lint, and the root type check over the owned files
//   rows                  merges the probe's rows into the rows fixture, formats it, and prints its
//                         SHA-256 and size
// Run from learn's root, through the execution lane:
//   node tmp/probes/s1-read/check.ts <mode> [phase]
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, readFileSync } from 'node:fs'

const SCRATCH = 'tmp/probes/s1-read'
const OXFMT = ['node_modules/oxfmt/bin/oxfmt', '--config', '.oxfmtrc.json']
const OWNED = ['tests/setupStudy.ts', 'tests/service/penalty.test.ts']
const ROWS = 'tests/service/fixtures/presenceRows.json'

function runStep(args: readonly string[], program = process.execPath): number {
	console.log(`$ ${program === process.execPath ? 'node' : program} ${args.join(' ')}`)
	const outcome = spawnSync(program, args, { stdio: 'inherit' })
	console.log(`exit ${outcome.status}`)
	return outcome.status ?? 1
}

function checkOwned(): readonly number[] {
	return [
		runStep([...OXFMT, '--check', ...OWNED, ROWS]),
		runStep([
			'node_modules/oxlint/bin/oxlint',
			'--config',
			'.oxlintrc.json',
			'--deny-warnings',
			...OWNED,
		]),
		runStep(['node_modules/typescript/bin/tsc', '--noEmit', '--project', 'tsconfig.json']),
	]
}

const [mode, phase = ''] = process.argv.slice(2)

function runMode(): readonly number[] {
	if (mode === 'preview') {
		const declared = runStep([`${SCRATCH}/declare.ts`, phase, 'preview'])
		if (declared !== 0) return [declared]
		const preview = `${SCRATCH}/preview/setupStudy.ts`
		const formatted = `${SCRATCH}/preview/formatted.ts`
		copyFileSync(preview, formatted)
		const written = runStep([...OXFMT, '--write', formatted])
		const difference = runStep(['diff', '--no-index', '--', preview, formatted], 'git')
		return [written, difference > 1 ? difference : 0]
	}
	if (mode === 'apply') {
		const declared = runStep([`${SCRATCH}/declare.ts`, phase, 'preview'])
		if (declared !== 0) return [declared]
		const preview = `${SCRATCH}/preview/setupStudy.ts`
		const formatted = `${SCRATCH}/preview/formatted.ts`
		copyFileSync(preview, formatted)
		const written = runStep([...OXFMT, '--write', formatted])
		const difference = runStep(['diff', '--no-index', '--', preview, formatted], 'git')
		if (written !== 0 || difference !== 0) return [1]
		const applied = runStep([`${SCRATCH}/declare.ts`, phase])
		if (applied !== 0) return [applied]
		return checkOwned()
	}
	if (mode === 'static') return checkOwned()
	if (mode === 'rows') {
		process.env.S1_MODE = 'merge'
		const merged = runStep([
			'node_modules/vitest/vitest.mjs',
			'run',
			'--config',
			'vite.config.ts',
			'--no-cache',
			'--reporter=verbose',
			'--project',
			'probe',
			`${SCRATCH}/presence.test.ts`,
		])
		if (merged !== 0) return [merged]
		const written = runStep([...OXFMT, '--write', ROWS])
		const checked = runStep([...OXFMT, '--check', ROWS])
		const bytes = readFileSync(ROWS)
		console.log(
			JSON.stringify({
				path: ROWS,
				bytes: bytes.length,
				digest: createHash('sha256').update(bytes).digest('hex'),
			}),
		)
		return [written, checked]
	}
	throw new Error('Name the mode: preview, static, or rows')
}

process.exitCode = runMode().every((status) => status === 0) ? 0 : 1
