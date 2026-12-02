// Runs learn greedily on Ollama's 0.8B files in the fast mode over the main rows of the sealed draft
// and penalty sets, one item a file under tmp/probes/s1-read/rows/ so a ticket resumes where the last
// stopped, then merges them into the committed rows fixtures. It reads each sealed request and no
// answer of Ollama's.
//   S1_MODE=rows   runs the items that hold no file yet, starting none after the ticket's budget
//   S1_MODE=merge  writes tests/service/fixtures/draftRows.json and penaltyRows.json; format them with
//                  oxfmt afterwards
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-read/rows.test.ts
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import {
	STUDY_QWEN35_ROWS,
	findStudyQwen35Body,
	loadStudyQwen35Backbone,
	loadStudyQwen35Drafters,
	readStudyQwen35Option,
	readStudyQwen35Pairs,
	readStudyQwen35Requests,
	readStudyQwen35Set,
	runStudyQwen35DraftPair,
	runStudyQwen35PenaltyRow,
} from '../../../tests/setupStudy.js'

const ROOT = process.cwd()
const MODE = process.env.S1_MODE ?? ''
const FOLDER = join(ROOT, 'tmp', 'probes', 's1-read', 'rows')
const BUDGET = 200_000

async function listItems() {
	const requests = await readStudyQwen35Requests()
	const draftSet = await readStudyQwen35Set('draft')
	const draft = [...readStudyQwen35Pairs(draftSet.declaration.rubric.criteria, ['main'])].map(
		([pair, strata]) => {
			const drafting = findStudyQwen35Body(requests, strata.get('draft-2') ?? '')
			const plain = findStudyQwen35Body(requests, strata.get('draft-0') ?? '')
			if (
				drafting.prompt !== plain.prompt ||
				readStudyQwen35Option(drafting, 'draft_num_predict') !== 2 ||
				readStudyQwen35Option(plain, 'draft_num_predict') !== 0
			)
				throw new Error(`${pair} pairs no drafting and plain request of one prompt`)
			return { kind: 'draft', name: pair, body: drafting }
		},
	)
	const penaltySet = await readStudyQwen35Set('penalty')
	const penalty = [
		...readStudyQwen35Pairs(penaltySet.declaration.rubric.criteria, ['main']).values(),
	].map((strata) => {
		const id = strata.get('penalized') ?? ''
		return { kind: 'penalty', name: id, body: findStudyQwen35Body(requests, id) }
	})
	return [...draft, ...penalty]
}

it('runs the items that hold no file yet', { timeout: 280_000, skip: MODE !== 'rows' }, async () => {
	await mkdir(FOLDER, { recursive: true })
	const began = performance.now()
	const items = await listItems()
	const left = items.filter((item) => !existsSync(join(FOLDER, `${item.kind}-${item.name}.json`)))
	if (left.length === 0) {
		console.log(JSON.stringify({ items: items.length, left: 0 }))
		return
	}
	const backbone = await loadStudyQwen35Backbone()
	const drafters = await loadStudyQwen35Drafters(backbone, 2)
	console.log(
		JSON.stringify({
			model: backbone.digest,
			strict: backbone.strict,
			draft: drafters.drafter.digest,
			faulted: drafters.faulted.digest,
			exact: drafters.exact,
			load: Math.round(performance.now() - began),
		}),
	)
	expect(drafters.exact).toBe(true)
	let done = 0
	try {
		for (const item of left) {
			if (performance.now() - began > BUDGET) break
			const started = performance.now()
			const row =
				item.kind === 'draft'
					? await runStudyQwen35DraftPair(backbone, drafters, item.name, item.body)
					: await runStudyQwen35PenaltyRow(backbone, item.name, item.body)
			await writeFile(
				join(FOLDER, `${item.kind}-${item.name}.json`),
				JSON.stringify({
					model: backbone.digest,
					draft: drafters.drafter.digest,
					faulted: drafters.faulted.digest,
					row,
				}),
			)
			console.log(
				JSON.stringify({ item: `${item.kind}-${item.name}`, ms: Math.round(performance.now() - started) }),
			)
			done += 1
		}
	} finally {
		await drafters.drafter.destroy()
		await drafters.faulted.destroy()
		await backbone.destroy()
	}
	console.log(JSON.stringify({ items: items.length, done, left: left.length - done }))
})

it('merges the items into the rows fixtures', { timeout: 280_000, skip: MODE !== 'merge' }, async () => {
	const items = await listItems()
	for (const kind of ['draft', 'penalty'] as const) {
		const read = await Promise.all(
			items
				.filter((item) => item.kind === kind)
				.map(async (item) => JSON.parse(await readFile(join(FOLDER, `${kind}-${item.name}.json`), 'utf8'))),
		)
		const identities = new Set(read.map((entry) => `${entry.model} ${entry.draft} ${entry.faulted}`))
		expect(identities.size).toBe(1)
		const [first] = read
		const text = `${JSON.stringify(
			{
				version: '1',
				model: first.model,
				...(kind === 'draft' ? { draft: first.draft, faulted: first.faulted } : {}),
				rows: read.map((entry) => entry.row),
			},
			null,
			'\t',
		)}\n`
		await writeFile(STUDY_QWEN35_ROWS[kind].path, text)
		console.log(
			JSON.stringify({
				kind,
				rows: read.length,
				digest: createHash('sha256').update(text).digest('hex'),
			}),
		)
	}
})
