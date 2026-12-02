// Writes the sealed set `presence` from `sets.ts`: studies/presence/{study,rubric}.json and one
// scenario file per row under studies/qwen35/scenarios/. Open rows take ids `presence-open-NNN`, which
// writers may read; every other row takes `presence-NNN`. Every check runs before the first write, and
// neither Ollama nor learn is asked anything. It then formats the files it wrote with oxfmt. Run from
// learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/generate.test.ts
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { ROOT } from './serve.ts'
import { NAME, ROLES, buildBody, numberRows, planRows, planRules, scanRows } from './sets.ts'

const STRATUM = 'penalized'

function write(path: string, value: unknown): string {
	const file = join(ROOT, ...path.split('/'))
	mkdirSync(dirname(file), { recursive: true })
	writeFileSync(file, `${JSON.stringify(value, null, '\t')}\n`)
	return path
}

function buildCriterion(id: string, scenario: string, assertion: unknown, critical: boolean) {
	return { id, scenario, goal: 'ollama', method: 'state', critical, assertion }
}

it('writes the sealed set', { timeout: 200_000 }, () => {
	expect(scanRows(ROOT)).toEqual([])
	// A redraw overwrites this unit's own uncommitted files; no trial of the set has recorded.
	expect(existsSync(join(ROOT, 'tmp', 'studies', NAME))).toBe(false)
	const rows = numberRows(planRows())
	const first = rows.find((row) => row.role === 'main')?.id ?? ''
	const members = (role: string) => rows.filter((row) => row.role === role).map((row) => row.id)
	const scenarios = rows.map((row) =>
		write(`studies/qwen35/scenarios/${row.id}.json`, {
			id: row.id,
			goals: [
				{
					id: 'ollama',
					input: { route: '/api/generate', body: JSON.stringify(buildBody(row.prompt)) },
				},
			],
		}),
	)
	const rubric = write(`studies/${NAME}/rubric.json`, {
		version: '1',
		criteria: [
			...planRules(ROOT).map((rule) =>
				buildCriterion(`rule-${String(rule.rule)}`, first, rule, true),
			),
			buildCriterion(
				`stratum-${STRATUM}`,
				first,
				{
					rule: 'stratum',
					stratum: STRATUM,
					main: members('main'),
					reserve: members('reserve'),
					open: members('open'),
					control: [],
				},
				false,
			),
			...rows.map((row) =>
				buildCriterion(
					`${row.id}-recorded`,
					row.id,
					{ rule: 'recorded', stratum: STRATUM, role: row.role },
					false,
				),
			),
		],
	})
	const study = write(`studies/${NAME}/study.json`, {
		name: NAME,
		version: '1',
		question:
			'What does Ollama 0.40.19 emit on qwen3.5:0.8b at presence_penalty 1.5 on the sealed prompts, with what log-probabilities, for learn’s sampler to agree with at every decisive position while forced on Ollama’s tokens?',
		purpose: 'mechanism',
		driver: 'qwen35',
		arms: ['ollama'],
		order: [['ollama']],
		scenarios: rows.map((row) => row.id),
		retries: 0,
		rubric: 'rubric.json',
	})
	console.log(
		JSON.stringify({
			set: NAME,
			rows: rows.length,
			roles: Object.fromEntries(ROLES.map((role) => [role, members(role).length])),
			files: scenarios.length + 2,
		}),
	)
	execFileSync(process.execPath, [
		join(ROOT, 'node_modules', 'oxfmt', 'bin', 'oxfmt'),
		'--config',
		'.oxfmtrc.json',
		'--write',
		...scenarios,
		rubric,
		study,
	])
})
