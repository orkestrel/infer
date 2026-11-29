// Writes step 1's sealed sets from `sets.ts`: studies/<set>/{study,rubric}.json and one scenario file
// per row under studies/qwen35/scenarios/. Open rows take ids `<set>-open-NNN`, which writers may
// read; every other row takes `<set>-NNN`. Every check runs before the first write. Neither Ollama nor
// learn is asked anything. Run from learn's root, then format the written files with oxfmt:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/generate.test.ts
import type { Row, SetPlan } from './sets.ts'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { planSets } from './sets.ts'

const ROOT = process.cwd()

function write(path: string, value: unknown): void {
	const file = join(ROOT, ...path.split('/'))
	mkdirSync(dirname(file), { recursive: true })
	writeFileSync(file, `${JSON.stringify(value, null, '\t')}\n`)
}

function number(plan: SetPlan) {
	let sealed = 0
	let open = 0
	return plan.rows.map((row) => ({
		row,
		id:
			row.role === 'open'
				? `${plan.name}-open-${String(++open).padStart(3, '0')}`
				: `${plan.name}-${String(++sealed).padStart(3, '0')}`,
	}))
}

function buildCriteria(plan: SetPlan, numbered: ReadonlyArray<{ readonly id: string; readonly row: Row }>) {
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

it('writes the sealed sets', () => {
	const plans = planSets()
	// A redraw overwrites this unit's own uncommitted files; no trial of any set has recorded.
	for (const plan of plans) expect(existsSync(join(ROOT, 'tmp', 'studies', plan.name))).toBe(false)
	for (const plan of plans) {
		const numbered = number(plan)
		const bodies = numbered.map((entry) => JSON.stringify(entry.row.body))
		// No two rows of a set send one request, so no row's answer stands for another's.
		expect(new Set(bodies).size).toBe(bodies.length)
		for (const entry of numbered)
			write(`studies/qwen35/scenarios/${entry.id}.json`, {
				id: entry.id,
				goals: [
					{
						id: 'ollama',
						input: { route: entry.row.route, body: JSON.stringify(entry.row.body) },
					},
				],
			})
		write(`studies/${plan.name}/rubric.json`, { version: '1', criteria: buildCriteria(plan, numbered) })
		write(`studies/${plan.name}/study.json`, {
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
	}
})
