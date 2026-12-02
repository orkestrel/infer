// Computes learn's forced picks on the main rows of the sealed `presence` set: in the strict mode on
// Ollama's 0.8B file, forced on each sealed prompt and on Ollama's ids up to the row's cut, one file a
// row under tmp/probes/s1-read/presence/, so a ticket resumes where the last stopped, then merged into
// tests/service/fixtures/presenceRows.json. It compares no pick with Ollama's tokens and prints no
// pick. Before any row runs it refuses a replay or a set off its pin, a prompt count that differs from
// Ollama's, and a cut other than `presence-012` at position 65.
//   S1_MODE=price  runs the first main row, writes it, and prints the load and run times
//   S1_MODE=rows   runs the rows that hold no file, starting none the ticket's budget cannot hold
//   S1_MODE=merge  writes the rows fixture; format it with oxfmt, then pin its digest
// Run from learn's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-read/presence.test.ts
import { createHash } from 'node:crypto'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { PRESENCE_WINDOW } from '@src/core'
import { parseJSON } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import { QWEN35_DIGEST, WORKSPACE_ROOT } from '../../../tests/setupServer.js'
import {
	STUDY_QWEN35_PRESENCE_REPLAY,
	STUDY_QWEN35_PRESENCE_SEALS,
	findStudyQwen35Body,
	findStudyQwen35Row,
	loadStudyQwen35StrictBackbone,
	parseStudyQwen35PresenceRow,
	parseStudyQwen35Rows,
	readStudyQwen35Presence,
	runStudyQwen35PresenceRow,
} from '../../../tests/setupStudy.js'

const MODE = process.env.S1_MODE ?? ''
const FOLDER = join(WORKSPACE_ROOT, 'tmp', 'probes', 's1-read', 'presence')
const FIXTURE = join(WORKSPACE_ROOT, 'tests', 'service', 'fixtures', 'presenceRows.json')
const BUDGET = 230_000

function resolveFile(id: string): string {
	return join(FOLDER, `${id}.json`)
}

async function readItems() {
	const presence = await readStudyQwen35Presence()
	expect(presence.digest).toBe(STUDY_QWEN35_PRESENCE_REPLAY.digest)
	expect(presence.set.digests).toEqual(STUDY_QWEN35_PRESENCE_SEALS)
	expect(presence.rule).toEqual({ penalty: 1.5, window: PRESENCE_WINDOW, margin: 1 })
	expect(presence.main).toHaveLength(24)
	const items = presence.readings.map((reading) => {
		const recorded = findStudyQwen35Row(presence.replay.rows, reading.id)
		const cut = reading.id === 'presence-012' ? 65 : recorded.entries.length
		if (reading.prompt !== recorded.prompt)
			throw new Error(
				`${reading.id} reads ${reading.prompt} prompt tokens, Ollama ${recorded.prompt}`,
			)
		if (reading.tokens.length !== cut)
			throw new Error(`${reading.id} cuts at ${reading.tokens.length}, not ${cut}`)
		return {
			id: reading.id,
			positions: reading.tokens.length,
			recorded,
			body: findStudyQwen35Body(presence.requests, reading.id),
		}
	})
	console.log(
		JSON.stringify({
			rows: items.length,
			positions: items.reduce((sum, item) => sum + item.positions, 0),
			cut: items
				.filter((item) => item.positions !== item.recorded.entries.length)
				.map((item) => [item.id, item.positions, item.recorded.entries.length]),
		}),
	)
	return { presence, items }
}

async function runItems(limit: number) {
	await mkdir(FOLDER, { recursive: true })
	const began = performance.now()
	const { presence, items } = await readItems()
	const left = items.filter((item) => !existsSync(resolveFile(item.id))).slice(0, limit)
	if (left.length === 0) {
		console.log(JSON.stringify({ items: items.length, left: 0 }))
		return
	}
	const read = performance.now()
	const backbone = await loadStudyQwen35StrictBackbone()
	const log: number[] = []
	try {
		expect([backbone.digest, backbone.strict]).toEqual([QWEN35_DIGEST, true])
		console.log(
			JSON.stringify({
				model: backbone.digest,
				strict: backbone.strict,
				limit: backbone.limit,
				read: Math.round(read - began),
				load: Math.round(performance.now() - read),
			}),
		)
		for (const item of left) {
			const longest = Math.max(0, ...log)
			if (performance.now() - began + longest * 1.2 > BUDGET) break
			const started = performance.now()
			const row = await runStudyQwen35PresenceRow(
				backbone,
				item.recorded,
				item.body,
				presence.held.vocabulary,
				presence.rule.penalty,
			)
			expect(row.prompt).toBe(item.recorded.prompt)
			expect([row.penalized.length, row.plain.length]).toEqual([item.positions, item.positions])
			await writeFile(resolveFile(item.id), JSON.stringify({ model: backbone.digest, row }))
			const duration = Math.round(performance.now() - started)
			log.push(duration)
			console.log(
				JSON.stringify({
					item: item.id,
					prompt: row.prompt,
					positions: item.positions,
					ms: duration,
				}),
			)
		}
	} finally {
		await backbone.destroy()
	}
	console.log(
		JSON.stringify({
			items: items.length,
			done: log.length,
			left: items.filter((item) => !existsSync(resolveFile(item.id))).length,
			ms: Math.round(performance.now() - began),
		}),
	)
}

it('prices the first row', { timeout: 280_000, skip: MODE !== 'price' }, async () => {
	await runItems(1)
})

it('runs the rows that hold no file yet', { timeout: 280_000, skip: MODE !== 'rows' }, async () => {
	await runItems(Number.POSITIVE_INFINITY)
})

it('merges the rows into the fixture', { timeout: 280_000, skip: MODE !== 'merge' }, async () => {
	const { items } = await readItems()
	const read = await Promise.all(
		items.map(async (item) => {
			const value = parseJSON(await readFile(resolveFile(item.id), 'utf8'))
			const parsed = requireValue(
				parseStudyQwen35Rows(
					JSON.stringify({
						version: '1',
						model: Reflect.get(Object(value), 'model'),
						rows: [Reflect.get(Object(value), 'row')],
					}),
					parseStudyQwen35PresenceRow,
				),
				`the file of ${item.id}`,
			)
			const row = requireValue(parsed.rows[0], `the row of ${item.id}`)
			expect([row.id, row.penalized.length, row.plain.length]).toEqual([
				item.id,
				item.positions,
				item.positions,
			])
			return { model: parsed.model, row }
		}),
	)
	expect([...new Set(read.map((entry) => entry.model))]).toEqual([QWEN35_DIGEST])
	const text = `${JSON.stringify(
		{ version: '1', model: QWEN35_DIGEST, rows: read.map((entry) => entry.row) },
		null,
		'\t',
	)}\n`
	await writeFile(FIXTURE, text)
	console.log(
		JSON.stringify({
			rows: read.length,
			unformatted: createHash('sha256').update(text).digest('hex'),
		}),
	)
})
