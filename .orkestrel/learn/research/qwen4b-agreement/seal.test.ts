// Reads the `qwen4b` set's three digests from its formatted files, and runs `study check` for the
// whole set and for one selected trial with the recording's goal range, as each ticket runs it. It
// reads the preceding sets' seals as the control, and reads that no result of this set exists. Learn
// answers nothing and Ollama receives nothing. It writes nothing. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-seal/seal.test.ts
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN4B_NAMING,
	STUDY_QWEN_NAMING,
	STUDY_QWEN_SEALS,
	STUDY_SEALED_SEALS,
	readStudySealedDigests,
} from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')

function runStudy(
	args: readonly string[],
): Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }> {
	return new Promise((done) =>
		execFile(
			process.execPath,
			[STUDY, ...args],
			{ cwd: ROOT, windowsHide: true, maxBuffer: 64 * 1024 * 1024 },
			(error, stdout, stderr) =>
				done({
					code: error === null ? 0 : typeof error.code === 'number' ? error.code : 1,
					stdout,
					stderr,
				}),
		),
	)
}

it('reads the set’s digests, with the preceding sets’ unchanged', { timeout: 120_000 }, async () => {
	console.log(JSON.stringify(await readStudySealedDigests(STUDY_QWEN4B_NAMING)))
	console.log(
		JSON.stringify(
			Object.fromEntries(
				['studies/qwen4b/study.json', 'studies/qwen4b/rubric.json', 'studies/generation/profiles/qwen4b.json'].map(
					(path) => [path, createHash('sha256').update(readFileSync(join(ROOT, path))).digest('hex')],
				),
			),
		),
	)
	// The control: the same reader still reads both preceding fresh sets' seals.
	expect(await readStudySealedDigests()).toEqual(STUDY_SEALED_SEALS)
	expect(await readStudySealedDigests(STUDY_QWEN_NAMING)).toEqual(STUDY_QWEN_SEALS)
	expect(existsSync(join(ROOT, 'tmp', 'studies', 'qwen4b'))).toBe(false)
})

it('checks the declaration, and one trial over the ollama goal alone', { timeout: 240_000 }, async () => {
	for (const selection of [[], ['--trial', 'r1-s1-a1', '--goals', 'ollama..ollama']]) {
		const began = performance.now()
		const run = await runStudy(['check', 'qwen4b', '--profile', 'qwen4b', ...selection])
		console.log(
			JSON.stringify({
				selection,
				code: run.code,
				seconds: Math.round(performance.now() - began) / 1000,
				stdout: run.stdout.slice(0, 3000),
				stderr: run.code === 0 ? undefined : run.stderr.slice(-3000),
			}),
		)
		expect(run.code).toBe(0)
	}
})
