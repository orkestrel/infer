// Writes step 1's sealed sets from `sets.ts`: studies/<set>/{study,rubric}.json and one scenario file
// per row under studies/qwen35/scenarios/. Open rows take ids `<set>-open-NNN`, which writers may
// read; every other row takes `<set>-NNN`. Every check runs before the first write. Neither Ollama nor
// learn is asked anything. It then formats the files it wrote with oxfmt. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/generate.test.ts
//   S1_SETS=<set,...> writes only the sets it names, the supplement `addenda` of `addenda.ts` among
//   them; unset, it writes the sets of `sets.ts`.
import type { Row, SetPlan } from './sets.ts'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { planAddenda } from './addenda.ts'
import { numberRows } from './number.ts'
import { planSets } from './sets.ts'

const ROOT = process.cwd()
const NAMED = (process.env.S1_SETS ?? '').split(',').filter(Boolean)

function write(path: string, value: unknown): string {
	const file = join(ROOT, ...path.split('/'))
	mkdirSync(dirname(file), { recursive: true })
	writeFileSync(file, `${JSON.stringify(value, null, '\t')}\n`)
	return path
}

function buildCriteria(
	plan: SetPlan,
	numbered: ReadonlyArray<{ readonly id: string; readonly row: Row }>,
) {
	const first = numbered.find((entry) => entry.row.role === 'main')?.id ?? ''
	const strata = [...new Set(numbered.map((entry) => entry.row.stratum))]
	const members = (stratum: string, role: Row['role']) =>
		numbered
			.filter((entry) => entry.row.stratum === stratum && entry.row.role === role)
			.map((entry) => entry.id)
	const criterion = (id: string, scenario: string, assertion: unknown, critical: boolean) => ({
		id,
		scenario,
		goal: 'ollama',
		method: 'state',
		critical,
		assertion,
	})
	return [
		...plan.rules.map((rule) => criterion(`rule-${rule.rule}`, first, rule, true)),
		...strata.map((stratum) =>
			criterion(
				`stratum-${stratum.replaceAll('.', '-')}`,
				first,
				{
					rule: 'stratum',
					stratum,
					main: members(stratum, 'main'),
					reserve: members(stratum, 'reserve'),
					open: members(stratum, 'open'),
					control: members(stratum, 'control'),
				},
				false,
			),
		),
		...numbered.map((entry) =>
			criterion(
				`${entry.id}-recorded`,
				entry.id,
				{
					rule: 'recorded',
					stratum: entry.row.stratum,
					role: entry.row.role,
					...entry.row.note,
				},
				false,
			),
		),
	]
}

it('writes the sealed sets', { timeout: 200_000 }, () => {
	const plans =
		NAMED.length === 0
			? planSets()
			: [...planSets(), planAddenda()].filter((plan) => NAMED.includes(plan.name))
	// A name no plan carries would write nothing and pass.
	expect(NAMED.filter((name) => !plans.some((plan) => plan.name === name))).toEqual([])
	// A redraw overwrites this unit's own uncommitted files; no trial of any set has recorded.
	for (const plan of plans) expect(existsSync(join(ROOT, 'tmp', 'studies', plan.name))).toBe(false)
	const written = plans.flatMap((plan) => {
		const numbered = numberRows(plan)
		const bodies = numbered.map((entry) => JSON.stringify(entry.row.body))
		// No two rows of a set send one request, so no row's answer stands for another's.
		expect(new Set(bodies).size).toBe(bodies.length)
		const scenarios = numbered.map((entry) =>
			write(`studies/qwen35/scenarios/${entry.id}.json`, {
				id: entry.id,
				goals: [
					{
						id: 'ollama',
						input: { route: entry.row.route, body: JSON.stringify(entry.row.body) },
					},
				],
			}),
		)
		const rubric = write(`studies/${plan.name}/rubric.json`, {
			version: '1',
			criteria: buildCriteria(plan, numbered),
		})
		const study = write(`studies/${plan.name}/study.json`, {
			name: plan.name,
			version: '1',
			question: plan.question,
			purpose: 'mechanism',
			driver: 'qwen35',
			arms: ['ollama'],
			order: [['ollama']],
			scenarios: numbered.map((entry) => entry.id),
			retries: 0,
			rubric: 'rubric.json',
		})
		const roles = Object.groupBy(numbered, (entry) => entry.row.role)
		console.log(
			JSON.stringify({
				set: plan.name,
				rows: numbered.length,
				roles: Object.fromEntries(
					Object.entries(roles).map(([role, list]) => [role, list?.length]),
				),
				strata: [...new Set(numbered.map((entry) => entry.row.stratum))],
				bytes: bodies.reduce((sum, body) => sum + body.length, 0),
				largest: Math.max(...bodies.map((body) => body.length)),
			}),
		)
		return [...scenarios, rubric, study]
	})
	execFileSync(process.execPath, [
		join(ROOT, 'node_modules', 'oxfmt', 'bin', 'oxfmt'),
		'--config',
		'.oxfmtrc.json',
		'--write',
		...written,
	])
})
