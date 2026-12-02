// Reads the `presence` rubric's `decisive`, `floor`, and `unpenalized` rules from Ollama's output in
// tests/service/fixtures/presence.json alone. Learn answers no row: its tokenizer only encodes each
// sealed prompt, whose ids the penalty window reads. A moved position is one where the unpenalized
// top token, the listed alternative with the highest log-probability, differs by bytes from the token
// Ollama emitted. The main rows are read, and the next reserve row in scenario order joins while the
// read rows hold fewer than the floor of decisive positions, or the share is not under the bar. The
// instrument's control is the committed `penalty` replay, whose counts brief 1 read: its unpenalized
// rows hold no moved position, and its penalized main rows hold some. Writes
// tmp/studies/presence/counts.json. Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/count.test.ts
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isRecord, isString, parseJSON } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import { WORKSPACE_ROOT } from '../../../tests/setupServer.ts'
import {
	STUDY_QWEN35_PRESENCE,
	STUDY_QWEN35_PRESENCE_SEALS,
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
import type { StudyQwen35Greedy } from '../../../tests/setupStudy.ts'

const REPLAY = join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'presence.json')

type Vocabulary = Awaited<ReturnType<typeof readStudyQwen35Vocabulary>>

// How a row with an entry whose bytes map to no single id (Ollama merged several tokens into it) is
// read. The sealed rubric states none, so each is counted:
// `prefix` reads the positions before the first such entry, as learn's agreement readings read those
// before the first merged entry; `whole` drops the row; `split` reads every other position, taking
// the ids learn's tokenizer encodes the entry's text to into the penalty window.
const TREATMENTS = ['prefix', 'whole', 'split'] as const

type Treatment = (typeof TREATMENTS)[number]

function readLeads(
	row: StudyQwen35Greedy,
	prompt: readonly number[],
	{ tokenizer, vocabulary }: Vocabulary,
	rule: Readonly<{ penalty: number; window: number }>,
	treatment: Treatment,
): ReadonlyMap<number, number | undefined> {
	const single = (position: number) =>
		(vocabulary.get(row.entries[position]?.bytes.join(',') ?? '') ?? []).length === 1
	const leads = new Map<number, number | undefined>()
	const unmapped = row.entries.findIndex((_, position) => !single(position))
	if (unmapped >= 0 && treatment === 'whole') return leads
	let context = [...prompt]
	let start = 0
	for (let position = 0; position <= row.entries.length; position += 1) {
		if (position < row.entries.length && single(position)) continue
		const entries = row.entries.slice(start, position)
		computeStudyPenaltyLeads({ entries }, context, vocabulary, rule).forEach((lead, index) =>
			leads.set(start + index, lead),
		)
		const merged = row.entries[position]
		if (merged === undefined || treatment === 'prefix') break
		const encoded = tokenizer.encode(Buffer.from(merged.bytes).toString('utf8'))
		const rebuilt = encoded.flatMap((id) => [...tokenizer.bytes(id)])
		if (rebuilt.join(',') !== merged.bytes.join(','))
			throw new Error(`${row.id} position ${position} does not split into its bytes`)
		context = [
			...context,
			...entries.flatMap((entry) => vocabulary.get(entry.bytes.join(',')) ?? []),
			...encoded,
		]
		start = position + 1
	}
	return leads
}

function countRow(
	row: StudyQwen35Greedy,
	text: string,
	held: Vocabulary,
	rule: Readonly<{ penalty: number; window: number; margin: number }>,
	treatment: Treatment,
) {
	const prompt = held.tokenizer.encode(text)
	const leads = readLeads(row, prompt, held, rule, treatment)
	const positions = row.entries.flatMap((entry, position) => {
		if (!leads.has(position)) return []
		const lead = leads.get(position)
		const ranked = entry.top.toSorted((left, right) => right.logprob - left.logprob)
		const top = ranked[0]
		return [
			{
				position,
				lead,
				decisive: lead !== undefined && lead >= rule.margin,
				moved: top !== undefined && top.bytes.join(',') !== entry.bytes.join(','),
				tied: top !== undefined && ranked[1]?.logprob === top.logprob,
				unread: lead === undefined || !Number.isFinite(lead) || !Number.isFinite(entry.logprob),
			},
		]
	})
	return {
		id: row.id,
		status: row.status,
		prompt: prompt.length,
		ollamaPrompt: row.prompt,
		completion: row.completion,
		reason: row.reason,
		entries: row.entries.length,
		positions: positions.length,
		decisive: positions.filter((entry) => entry.decisive).length,
		moved: positions.filter((entry) => entry.moved).length,
		both: positions.filter((entry) => entry.decisive && entry.moved).length,
		negative: positions.filter((entry) => entry.lead !== undefined && entry.lead < 0).length,
		unread: positions.filter((entry) => entry.unread).length,
		tied: positions.filter((entry) => entry.decisive && entry.tied).length,
		where: positions
			.filter((entry) => entry.decisive && entry.moved)
			.map((entry) => [entry.position, Number(entry.lead?.toFixed(3))]),
	}
}

type Counted = ReturnType<typeof countRow>

function sumRows(rows: readonly Counted[]) {
	const decisive = rows.reduce((sum, row) => sum + row.decisive, 0)
	const both = rows.reduce((sum, row) => sum + row.both, 0)
	return {
		rows: rows.length,
		positions: rows.reduce((sum, row) => sum + row.positions, 0),
		decisive,
		moved: rows.reduce((sum, row) => sum + row.moved, 0),
		both,
		equal: decisive - both,
		share: decisive > 0 ? (decisive - both) / decisive : undefined,
		negative: rows.reduce((sum, row) => sum + row.negative, 0),
		unread: rows.reduce((sum, row) => sum + row.unread, 0),
		tied: rows.reduce((sum, row) => sum + row.tied, 0),
	}
}

it('reads the floor and unpenalized rules from the presence replay', async () => {
	const vocabulary = await readStudyQwen35Vocabulary()

	// The control: the same counter over the committed penalty replay.
	const pinned = await readStudyQwen35Fixture(STUDY_QWEN35_REPLAYS.penalty)
	expect(pinned.digest).toBe(STUDY_QWEN35_REPLAYS.penalty.digest)
	const held = requireValue(
		parseStudyQwen35Replay(pinned.text, parseStudyQwen35Greedy),
		'the penalty replay',
	)
	const penalty = (await readStudyQwen35Set('penalty')).declaration.rubric.criteria
	const earlier = findStudyQwen35Rule(penalty, 'decisive')
	const requests = await readStudyQwen35Requests()
	// The penalized main rows, and every unpenalized row of any role, read at penalty 0.
	const control = readStudyQwen35Strata(penalty).map(
		({ stratum, main, reserve, open, control }) => ({
			stratum,
			...sumRows(
				(stratum === 'penalized' ? main : [...main, ...reserve, ...open, ...control]).map((id) =>
					countRow(
						findStudyQwen35Row(held.rows, id),
						String(findStudyQwen35Body(requests, id).prompt),
						vocabulary,
						{
							penalty: stratum === 'penalized' ? Number(earlier.penalty) : 0,
							window: Number(earlier.window),
							margin: Number(earlier.margin),
						},
						'prefix',
					),
				),
			),
		}),
	)
	console.info(JSON.stringify({ control }))
	expect(control.find((entry) => entry.stratum === 'penalized')).toMatchObject({
		decisive: 573,
		both: 7,
	})
	expect(control.find((entry) => entry.stratum === 'unpenalized')).toMatchObject({
		decisive: 1041,
		moved: 0,
	})

	const set = await readStudyQwen35Set(STUDY_QWEN35_PRESENCE)
	expect(set.digests).toStrictEqual(STUDY_QWEN35_PRESENCE_SEALS)
	const { criteria } = set.declaration.rubric
	const decisive = findStudyQwen35Rule(criteria, 'decisive')
	const floor = findStudyQwen35Rule(criteria, 'floor')
	const unpenalized = findStudyQwen35Rule(criteria, 'unpenalized')
	const rule = {
		penalty: Number(decisive.penalty),
		window: Number(decisive.window),
		margin: Number(decisive.margin),
	}
	const minimum = Number(floor.floor)
	const bar = Number(floor.bar)
	expect(Object.values(rule).every((value) => Number.isFinite(value) && value > 0)).toBe(true)
	expect(minimum).toBeGreaterThan(0)
	expect(bar).toBe(Number(unpenalized.bar))
	const fixture = await readStudyQwen35Fixture({ path: REPLAY, digest: '' })
	const replay = requireValue(
		parseStudyQwen35Replay(fixture.text, parseStudyQwen35Greedy),
		'the presence replay',
	)
	const [stratum, ...others] = readStudyQwen35Strata(criteria)
	if (stratum === undefined || others.length > 0) throw new Error('The rubric holds one stratum')
	const readings = TREATMENTS.map((treatment) => {
		const rows = (['main', 'reserve', 'open'] as const).flatMap((role) =>
			stratum[role].map((id) => {
				const scenario = set.declaration.scenarios.find((entry) => entry.id === id)
				const input = scenario?.goals[0]?.input
				const body = isRecord(input) && isString(input.body) ? parseJSON(input.body) : undefined
				if (!isRecord(body) || !isString(body.prompt)) throw new Error(`${id} sends no prompt`)
				const row = findStudyQwen35Row(replay.rows, id)
				return { role, ...countRow(row, body.prompt, vocabulary, rule, treatment) }
			}),
		)
		const reserve = rows
			.filter((row) => row.role === 'reserve')
			.toSorted((left, right) => left.id.localeCompare(right.id))
		const read = rows.filter((row) => row.role === 'main')
		const steps = []
		const joined: string[] = []
		for (;;) {
			const total = sumRows(read)
			if (total.share === undefined) throw new Error('The read rows hold no decisive position')
			const floored = total.decisive >= minimum
			const under = total.share < bar
			const { decisive, both, share } = total
			steps.push({ joined: [...joined], decisive, both, share, floored, under })
			if (floored && under) break
			const next = reserve[joined.length]
			if (next === undefined) break
			joined.push(next.id)
			read.push(next)
		}
		const last = steps.at(-1)
		return {
			treatment,
			verdict: last?.floored === true && last.under ? 'holds' : 'refused',
			joined,
			steps,
			read: sumRows(read),
			totals: {
				main: sumRows(rows.filter((row) => row.role === 'main')),
				reserve: sumRows(reserve),
				open: sumRows(rows.filter((row) => row.role === 'open')),
				all: sumRows(rows),
			},
			rows,
		}
	})
	const report = { digest: fixture.digest, rule: { ...rule, floor: minimum, bar }, readings }
	writeFileSync(
		join(WORKSPACE_ROOT, 'tmp', 'studies', 'presence', 'counts.json'),
		`${JSON.stringify(report, null, '\t')}\n`,
	)
	console.info(
		JSON.stringify({
			...report,
			readings: readings.map(({ rows, ...reading }) => ({
				...reading,
				affected: rows.filter((row) => row.positions !== row.entries),
			})),
		}),
	)
	const [primary] = readings
	if (primary === undefined) throw new Error('No reading')
	console.info(
		primary.rows
			.map((row) =>
				[
					row.id,
					row.role,
					row.positions,
					row.decisive,
					row.moved,
					row.both,
					row.negative,
					row.tied,
					row.reason,
					JSON.stringify(row.where),
				].join(' | '),
			)
			.join('\n'),
	)
	for (const { rows } of readings) {
		expect(rows).toHaveLength(replay.rows.length)
		expect(rows.filter((row) => row.status !== 200).map((row) => row.id)).toEqual([])
		expect(rows.filter((row) => row.prompt !== row.ollamaPrompt).map((row) => row.id)).toEqual([])
		expect(rows.filter((row) => row.unread > 0).map((row) => row.id)).toEqual([])
	}
	expect(primary.rows.filter((row) => row.positions === 0).map((row) => row.id)).toEqual([])
})
