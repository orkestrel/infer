// Reads the sealed set `presence`: its three digests, with the `penalty` set's seal still holding; its
// strata, rows, and options; that no result of it exists; that the driver admits its declaration; and
// that `study check` passes it. Neither Ollama nor learn is asked anything. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/seal.test.ts
import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { scanStudyQwen35Declaration } from '../../../studies/qwen35/index.ts'
import {
	STUDY_QWEN35_SEALS,
	readStudyQwen35Profile,
	readStudyQwen35Set,
	readStudyQwen35Strata,
} from '../../../tests/setupStudy.ts'
import { ROOT } from './serve.ts'
import { NAME, buildBody, numberRows, planRows, planRules } from './sets.ts'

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

it('reads the sealed set’s digests, rows, and check', { timeout: 200_000 }, async () => {
	expect((await readStudyQwen35Set('penalty')).digests).toEqual(STUDY_QWEN35_SEALS.penalty)
	const { declaration, digests, files } = await readStudyQwen35Set(NAME)
	console.log(JSON.stringify({ name: NAME, digests, scenarios: files.length - 1 }))
	const [stratum, ...others] = readStudyQwen35Strata(declaration.rubric.criteria)
	console.log(JSON.stringify(stratum))
	expect(others).toEqual([])
	expect(
		[
			...(stratum?.main ?? []),
			...(stratum?.reserve ?? []),
			...(stratum?.open ?? []),
			...(stratum?.control ?? []),
		].toSorted(),
	).toEqual([...declaration.definition.scenarios].toSorted())
	expect(stratum?.open).toEqual(
		declaration.definition.scenarios.filter((id) => id.startsWith(`${NAME}-open-`)),
	)
	// Each scenario file holds the request the authored rows build, in the authored order.
	const rows = numberRows(planRows())
	expect(
		declaration.scenarios.map((scenario) => {
			const input = scenario.goals[0]?.input
			return [
				scenario.id,
				isRecord(input) ? input.route : undefined,
				isRecord(input) ? parseJSON(String(input.body)) : undefined,
			]
		}),
	).toEqual(rows.map((row) => [row.id, '/api/generate', buildBody(row.prompt)]))
	expect(
		declaration.rubric.criteria
			.filter((criterion) => criterion.id.startsWith('rule-'))
			.map((criterion): unknown => criterion.assertion),
	).toEqual(planRules(ROOT))
	expect(
		scanStudyQwen35Declaration({ ...declaration, profile: await readStudyQwen35Profile() }),
	).toEqual([])
	expect(existsSync(join(ROOT, 'tmp', 'studies', NAME))).toBe(false)
	const began = performance.now()
	const run = await runStudy(['check', NAME, '--profile', 'qwen35'])
	console.log(
		JSON.stringify({
			check: run.code,
			seconds: Math.round(performance.now() - began) / 1000,
			stdout: run.stdout.slice(0, 800),
			stderr: run.code === 0 ? undefined : run.stderr.slice(-3000),
		}),
	)
	expect(run.code).toBe(0)
})
