// Lists, in the `presence` replay, every entry and listed candidate whose bytes map to no single
// vocabulary id, which `computeStudyPenaltyLeads` refuses or reads apart, and for each such emitted
// entry the ids learn's tokenizer encodes its text to. Learn answers no row. The control: the
// entries of a row that `computeStudyPenaltyLeads` accepts all map to one id. Run from learn's root,
// through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/unmapped.test.ts
import { join } from 'node:path'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import { WORKSPACE_ROOT } from '../../../tests/setupServer.ts'
import {
	parseStudyQwen35Greedy,
	parseStudyQwen35Replay,
	readStudyQwen35Fixture,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.ts'

it('lists the entries that map to no single id', async () => {
	const fixture = await readStudyQwen35Fixture({
		path: join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'presence.json'),
		digest: '',
	})
	const replay = requireValue(
		parseStudyQwen35Replay(fixture.text, parseStudyQwen35Greedy),
		'the presence replay',
	)
	const { tokenizer, vocabulary } = await readStudyQwen35Vocabulary()
	const found = replay.rows.flatMap((row) =>
		row.entries.flatMap((entry, position) => {
			const ids = vocabulary.get(entry.bytes.join(',')) ?? []
			if (ids.length === 1) return []
			const text = Buffer.from(entry.bytes).toString('utf8')
			const encoded = tokenizer.encode(text)
			return [
				{
					id: row.id,
					position,
					entries: row.entries.length,
					completion: row.completion,
					ids: ids.length,
					text,
					bytes: entry.bytes,
					logprob: entry.logprob,
					encoded,
					pieces: encoded.map((id) => [...tokenizer.bytes(id)]),
					top: entry.top.slice(0, 3).map((candidate) => [candidate.bytes, candidate.logprob]),
				},
			]
		}),
	)
	console.log(JSON.stringify({ digest: fixture.digest, found }))
	const [first] = replay.rows
	expect(
		requireValue(first, 'a row').entries.every(
			(entry) => (vocabulary.get(entry.bytes.join(',')) ?? []).length === 1,
		),
	).toBe(true)
})
