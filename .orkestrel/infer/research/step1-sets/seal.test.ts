// Reads each set's three digests from its formatted files, with every preceding set's seal as the
// control, reads that no result of any set exists, runs `study check` over each set, and rehearses
// the recording through `study execute` against a protocol server on the recorder's port, with
// Ollama taken out. The rehearsal writes only under tmp/studies/s1-sets-rehearsal/, which it removes
// first. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/seal.test.ts
//   S1_MODE=digests reads the digests and the checks; S1_MODE=rehearse runs the rehearsal trials
//   S1_TRIALS=<set:trial,...> names.
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { isRecord } from '@orkestrel/contract'
import { collectStudyEvidence, readStudyResult } from '@orkestrel/study/server'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN4B_NAMING,
	STUDY_QWEN4B_SEALS,
	STUDY_QWEN35_SETS,
	STUDY_SEALED_SEALS,
	createStudyQwen35Server,
	readStudyQwen35Profile,
	readStudyQwen35Set,
	readStudySealedDigests,
} from '../../../tests/setupStudy.ts'
import { LOG, PORT } from './serve.ts'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? 'digests'
const STUDY = join(ROOT, 'node_modules', '@orkestrel', 'study', 'dist', 'bin', 'main.js')
const OUT = join(ROOT, 'tmp', 'studies', 's1-sets-rehearsal')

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

it('reads the digests and checks each set', { timeout: 280_000, skip: MODE !== 'digests' }, async () => {
	expect(await readStudySealedDigests()).toEqual(STUDY_SEALED_SEALS)
	expect(await readStudySealedDigests(STUDY_QWEN4B_NAMING)).toEqual(STUDY_QWEN4B_SEALS)
	for (const name of STUDY_QWEN35_SETS) {
		const set = await readStudyQwen35Set(name)
		console.log(JSON.stringify({ name, digests: set.digests, scenarios: set.files.length - 1 }))
		expect(existsSync(join(ROOT, 'tmp', 'studies', name))).toBe(false)
		const began = performance.now()
		const run = await runStudy(['check', name, '--profile', 'qwen35'])
		console.log(
			JSON.stringify({
				name,
				code: run.code,
				seconds: Math.round(performance.now() - began) / 1000,
				stdout: run.stdout.slice(0, 600),
				stderr: run.code === 0 ? undefined : run.stderr.slice(-3000),
			}),
		)
		expect(run.code).toBe(0)
	}
})

it('rehearses trials against a protocol server', { timeout: 280_000, skip: MODE !== 'rehearse' }, async () => {
	const profile = await readStudyQwen35Profile()
	const provider = profile.provider
	if (provider === undefined) throw new Error('No provider')
	const wanted = (process.env.S1_TRIALS ?? 'renders:r1-s1-a1,replies:r1-s1-a1,images:r1-s14-a1,draft:r1-s1-a1,penalty:r1-s1-a1').split(',')
	const kept = existsSync(LOG) ? readFileSync(LOG) : undefined
	mkdirSync(dirname(LOG), { recursive: true })
	writeFileSync(LOG, '')
	rmSync(OUT, { recursive: true, force: true })
	mkdirSync(OUT, { recursive: true })
	const server = createStudyQwen35Server({
		model: provider.model,
		digest: provider.digest.model ?? '',
		vram: 0,
		log: LOG,
	})
	await new Promise<void>((done) => server.listen(PORT, '127.0.0.1', done))
	try {
		for (const entry of wanted) {
			// An entry with no trial rehearses the set's whole schedule in one execution.
			const [name = '', trial = ''] = entry.split(':')
			const out = join(OUT, trial === '' ? name : `${name}-${trial}`)
			const began = performance.now()
			const run = await runStudy([
				'execute',
				name,
				'--profile',
				'qwen35',
				...(trial === '' ? [] : ['--trial', trial]),
				'--out',
				out,
			])
			const seconds = Math.round(performance.now() - began) / 1000
			console.log(
				JSON.stringify({ name, trial, code: run.code, seconds, stderr: run.stderr.slice(-2000), stdout: run.code === 0 ? undefined : run.stdout.slice(0, 3000) }),
			)
			expect(run.code).toBe(0)
			const result = await readStudyResult(out)
			if (result.status !== 'sealed') throw new Error(`${entry} did not seal`)
			const evidence = Object.values(await collectStudyEvidence(result)).flat()
			const failures = result.attempts.flatMap((attempt) =>
				attempt.failure === undefined ? [] : [attempt.failure],
			)
			console.log(
				JSON.stringify({
					attempts: result.attempts.length,
					replies: evidence.filter((row) => row.event === 'reply').length,
					statuses: [
						...new Set(
							evidence
								.filter((row) => row.event === 'reply')
								.map((row) => (isRecord(row.value) ? row.value.status : null)),
						),
					],
					drafts: evidence.filter((row) => row.event === 'draft').length,
					failures: failures.slice(0, 3),
				}),
			)
			expect(failures).toEqual([])
		}
	} finally {
		await new Promise<void>((done) => server.close(() => done()))
		if (kept === undefined) rmSync(LOG, { force: true })
		else writeFileSync(LOG, kept)
	}
})
