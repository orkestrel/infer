// Counts, from Ollama's output in the committed penalty replay alone, the decisive positions of each
// row under the sealed `decisive` rule, and the positions where the presence penalty changed
// Ollama's choice: the unpenalized top token (the highest listed log-probability, which carries no
// penalty) differs from the emitted token. Learn runs nothing. The control is the unpenalized rows,
// read at penalty 0, where no position may change. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/yield.test.ts
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import { WORKSPACE_ROOT } from '../../../tests/setupServer.ts'
import {
	STUDY_QWEN35_REPLAYS,
	computeStudyPenaltyLeads,
	findStudyQwen35Body,
	findStudyQwen35Row,
	findStudyQwen35Rule,
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyQwen35Fixture,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	readStudyQwen35Strata,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.ts'

it('counts the decisive and changed positions of the committed penalty replay', async () => {
	const fixture = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.penalty)
	const replay = requireValue(
		parseStudyQwen35Replay(fixture.text, parseStudyQwen35Greedy),
		'the replay',
	)
	const { criteria } = (await readStudyQwen35Set('penalty')).declaration.rubric
	const rule = findStudyQwen35Rule(criteria, 'decisive')
	const margin = Number(rule.margin)
	const window = Number(rule.window)
	const penalty = Number(rule.penalty)
	const requests = await readStudyQwen35Requests()
	const { tokenizer, vocabulary } = await readStudyQwen35Vocabulary()
	const rows = readStudyQwen35Strata(criteria).flatMap(({ stratum, ...roles }) =>
		(['main', 'reserve', 'open', 'control'] as const).flatMap((role) =>
			roles[role].map((id) => {
				const row = findStudyQwen35Row(replay.rows, id)
				const prompt = tokenizer.encode(String(findStudyQwen35Body(requests, id).prompt))
				const leads = computeStudyPenaltyLeads(row, prompt, vocabulary, {
					penalty: stratum === 'penalized' ? penalty : 0,
					window,
				})
				const positions = row.entries.map((entry, position) => {
					const lead = leads[position]
					const top = entry.top.toSorted((left, right) => right.logprob - left.logprob)[0]
					return {
						position,
						lead,
						decisive: lead !== undefined && lead >= margin,
						changed: top !== undefined && top.bytes.join(',') !== entry.bytes.join(','),
						unsorted: top?.logprob !== entry.top[0]?.logprob,
					}
				})
				return {
					id,
					stratum,
					role,
					prompt: prompt.length,
					ollamaPrompt: row.prompt,
					positions: positions.length,
					completion: row.completion,
					decisive: positions.filter((entry) => entry.decisive).length,
					changed: positions.filter((entry) => entry.changed).length,
					both: positions.filter((entry) => entry.decisive && entry.changed).length,
					negative: positions.filter((entry) => entry.lead !== undefined && entry.lead < 0).length,
					unread: positions.filter((entry) => entry.lead === undefined).length,
					unsorted: positions.filter((entry) => entry.unsorted).length,
					where: positions
						.filter((entry) => entry.decisive && entry.changed)
						.map((entry) => [entry.position, Number(entry.lead?.toFixed(3))]),
					distinct: new Set(row.entries.map((entry) => entry.bytes.join(','))).size,
				}
			}),
		),
	)
	const totals = [...Map.groupBy(rows, (row) => `${row.stratum} ${row.role}`)].map(
		([group, held]) => ({
			group,
			rows: held.length,
			positions: held.reduce((sum, row) => sum + row.positions, 0),
			decisive: held.reduce((sum, row) => sum + row.decisive, 0),
			changed: held.reduce((sum, row) => sum + row.changed, 0),
			both: held.reduce((sum, row) => sum + row.both, 0),
			negative: held.reduce((sum, row) => sum + row.negative, 0),
		}),
	)
	const report = { digest: fixture.digest, penalty, window, margin, totals, rows }
	mkdirSync(join(WORKSPACE_ROOT, 'tmp', 'studies', 's1-pen'), { recursive: true })
	writeFileSync(
		join(WORKSPACE_ROOT, 'tmp', 'studies', 's1-pen', 'yield.json'),
		`${JSON.stringify(report, null, '\t')}\n`,
	)
	console.info(JSON.stringify(report))
	expect(fixture.digest).toBe(STUDY_QWEN35_REPLAYS.penalty.digest)
	expect(rows).toHaveLength(replay.rows.length)
	expect(rows.filter((row) => row.prompt !== row.ollamaPrompt)).toEqual([])
	// The control: at penalty 0 the greedy pick is the unpenalized top token at every position.
	expect(
		rows.filter((row) => row.stratum === 'unpenalized' && row.changed > 0).map((row) => row.id),
	).toEqual([])
})
