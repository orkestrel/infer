// Generates the rows and seals them by digest before any feature exists; a rerun must reproduce the
// sealed digest.
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { DOMAINS, generateRows, HELD_DOMAIN } from './rows.js'

const FOLDER = join('tmp', 'probes', 'qwn-train')

it('generates and seals the rows', () => {
	const rows = generateRows()
	const text = rows.map((row) => JSON.stringify(row)).join('\n') + '\n'
	const digest = createHash('sha256').update(text).digest('hex')
	const protocol = createHash('sha256')
		.update(readFileSync(join(FOLDER, 'protocol.md')))
		.digest('hex')
	const counts = Object.fromEntries(
		DOMAINS.map((domain) => [
			domain.id,
			Object.fromEntries(
				(['met', 'unmet'] as const).map((label) => [
					label,
					rows.filter((row) => row.domain === domain.id && row.label === label).length,
				]),
			),
		]),
	)
	const seal = {
		rows: digest,
		protocol,
		count: rows.length,
		counts,
		held: HELD_DOMAIN,
		disagreements: rows.filter((row) => row.label !== row.aim).length,
		distinct: new Set(rows.map((row) => row.text)).size,
		generator: {
			probe: 'train tmp/probes/qwn-train/rows.ts',
			reason: '@orkestrel/reason 0.0.22 at 4d70ea8, dist',
			interpret: '@orkestrel/interpret 0.0.28 at 4803f4f, dist, DEFAULT_LEXICON',
			random: '@orkestrel/contract seededRandom',
			licence: 'MIT (reason, interpret); rows generated, no outside text',
			hosted: 'none',
		},
		date: '2026-11-25',
	}
	expect(rows.length).toBe(600)
	const sealPath = join(FOLDER, 'seal.json')
	if (existsSync(sealPath)) {
		const prior: unknown = JSON.parse(readFileSync(sealPath, 'utf8'))
		expect(prior).toMatchObject({ rows: digest, protocol })
	} else {
		writeFileSync(join(FOLDER, 'rows.jsonl'), text)
		writeFileSync(sealPath, JSON.stringify(seal, undefined, '\t') + '\n')
	}
	console.log(JSON.stringify(seal))
	console.log(rows.slice(0, 4).map((row) => `${row.label}: ${row.text}`).join('\n'))
	console.log(rows.filter((row) => row.domain === HELD_DOMAIN).slice(0, 4).map((row) => `${row.label}: ${row.text}`).join('\n'))
	expect(rows.length).toBe(600)
})
