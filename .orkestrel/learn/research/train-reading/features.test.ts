// Embeds the sealed rows on the real 0.8B file at the protocol's depth, resumably: each row's feature
// is one file, rows already embedded are skipped, and a ticket stops after its time budget.
import { createBackbone, createThreadExecutor, digestBytes, MemorySource } from '@orkestrel/learn'
import { createNodeThreadHost } from '@orkestrel/learn/server'
import { createHash } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import type { Row } from './rows.js'

const FOLDER = join('tmp', 'probes', 'qwn-train')
const MODEL = 'C:/Users/mikes/WebstormProjects/learn/tmp/ref/qwen35/model.gguf'
const MODEL_DIGEST = '889ea3b9143cdc32146c7d530ce5f3d452ec18069086f6f4167ce9ae72a9691f'
const DEPTH = Number(process.env['QWN_DEPTH'] ?? 12)
const BUDGET = 200_000

it('embeds the sealed rows', { timeout: 290_000 }, async () => {
	const began = performance.now()
	const seal: unknown = JSON.parse(readFileSync(join(FOLDER, 'seal.json'), 'utf8'))
	const text = readFileSync(join(FOLDER, 'rows.jsonl'), 'utf8')
	expect(seal).toMatchObject({ rows: createHash('sha256').update(text).digest('hex') })
	const rows: readonly Row[] = text.trim().split('\n').map((line) => JSON.parse(line))
	const folder = join(FOLDER, `features-${DEPTH}`)
	mkdirSync(folder, { recursive: true })
	const pending = rows.filter((row) => !existsSync(join(folder, `${row.index}.f32`)))
	if (pending.length === 0) {
		console.log(JSON.stringify({ depth: DEPTH, pending: 0 }))
		return
	}
	const bytes = new Uint8Array(await readFile(MODEL))
	expect(await digestBytes(bytes)).toBe(MODEL_DIGEST)
	const backbone = await createBackbone(new MemorySource(bytes), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit: 128,
	})
	const loaded = performance.now() - began
	const done = []
	try {
		for (const row of pending) {
			if (performance.now() - began > BUDGET) break
			const tokens = backbone.tokenizer.encode(row.text)
			const start = performance.now()
			const feature = await backbone.embed(tokens, DEPTH)
			const elapsed = performance.now() - start
			expect(feature.every((value) => Number.isFinite(value))).toBe(true)
			writeFileSync(join(folder, `${row.index}.f32`), new Uint8Array(feature.buffer, feature.byteOffset, feature.byteLength))
			const entry = { index: row.index, tokens: tokens.length, ms: elapsed, base: backbone.digest, loaded }
			appendFileSync(join(folder, 'cost.jsonl'), JSON.stringify(entry) + '\n')
			done.push(entry)
		}
	} finally {
		await backbone.destroy()
	}
	const line = { depth: DEPTH, base: backbone.digest, loaded, rows: done.length, tokens: done.reduce((sum, entry) => sum + entry.tokens, 0), ms: done.reduce((sum, entry) => sum + entry.ms, 0), left: pending.length - done.length }
	console.log(JSON.stringify(line))
	expect(done.length).toBeGreaterThan(0)
})
