// Reads the Qwen3.5 set's three digests from its formatted files, and runs `study check` for the whole
// set and for one selected trial with the recording's goal range, as each ticket runs it. Learn answers
// nothing. It prints and writes nothing. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-seal/seal.test.ts
import { execFile } from 'node:child_process'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { STUDY_QWEN_NAMING, STUDY_SEALED_SEALS, readStudySealedDigests } from '../../../tests/setupStudy.ts'

const ROOT = process.cwd()
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')

function runStudy(args: readonly string[]): Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }> {
	return new Promise((done) =>
		execFile(process.execPath, [STUDY, ...args], { cwd: ROOT, windowsHide: true, maxBuffer: 64 * 1024 * 1024 }, (error, stdout, stderr) =>
			done({ code: error === null ? 0 : typeof error.code === 'number' ? error.code : 1, stdout, stderr }),
		),
	)
}

it('reads the Qwen3.5 set’s digests, with the preceding fresh set’s unchanged', { timeout: 120_000 }, async () => {
	console.log(JSON.stringify(await readStudySealedDigests(STUDY_QWEN_NAMING)))
	// The control: the changed reader, at its default, still reads the preceding fresh set's seal.
	expect(await readStudySealedDigests()).toEqual(STUDY_SEALED_SEALS)
})

it('checks the declaration, and one trial over the ollama goal alone', { timeout: 240_000 }, async () => {
	for (const selection of [[], ['--trial', 'r1-s1-a1', '--goals', 'ollama..ollama']]) {
		const began = performance.now()
		const run = await runStudy(['check', 'qwen', '--profile', 'qwen', ...selection])
		console.log(JSON.stringify({ selection, code: run.code, seconds: (performance.now() - began) / 1000, stdout: run.stdout.slice(0, 3000), stderr: run.code === 0 ? undefined : run.stderr.slice(-3000) }))
		expect(run.code).toBe(0)
	}
})
