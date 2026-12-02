// Prices fresh penalized rows on prompts no declaration under studies/ holds, and none the sealed set
// `presence` asks: Ollama's answer alone, on the dedicated CPU-only daemon on port 11454, with each
// row's seconds, decisive positions, and positions the penalty changed, read as yield.test.ts reads
// them. Learn runs nothing. Run from learn's root, STUDY_OLLAMA naming the binary:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-pen/price.test.ts
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import { readStudyAgreementContinuation } from '../../../studies/generation/index.ts'
import {
	computeStudyPenaltyLeads,
	readStudyPort,
	readStudyQwen35Profile,
	readStudyQwen35Vocabulary,
} from '../../../tests/setupStudy.ts'
import { findHeld } from './held.ts'
import { OPTIONS, PRICED } from './rows.ts'
import { MODEL, ORIGIN, PORT, ROOT, STORE, prepareStore, serveStore, stopStore } from './serve.ts'

async function post(path: string, body: unknown): Promise<unknown> {
	const response = await fetch(new URL(path, ORIGIN), {
		method: 'POST',
		body: JSON.stringify(body),
		signal: AbortSignal.timeout(150_000),
	})
	return parseJSON(await response.text())
}

it('prices fresh penalized rows from Ollama’s output alone', { timeout: 270_000 }, async () => {
	expect(findHeld(ROOT, PRICED, 'presence')).toEqual([])
	expect(await readStudyPort(PORT)).toBe(true)
	const profile = await readStudyQwen35Profile()
	const began = performance.now()
	if (!existsSync(join(STORE, 'manifests-v2', 'ollama.com', 'library', ...MODEL.split(':')))) {
		const [model] = await prepareStore()
		expect(model).toMatchObject({ name: MODEL, digest: profile.provider?.digest.model })
	}
	const prepared = (performance.now() - began) / 1000
	const { tokenizer, vocabulary } = await readStudyQwen35Vocabulary()
	const daemon = await serveStore()
	const rows = []
	try {
		const tags = await (await fetch(new URL('/api/tags', ORIGIN))).json()
		const listed = isRecord(tags) && isArray(tags.models) ? tags.models.filter(isRecord) : []
		expect(listed.find((model) => model.name === MODEL)?.digest).toBe(
			profile.provider?.digest.model,
		)
		for (const prompt of PRICED) {
			const started = performance.now()
			const reply = await post('/api/generate', {
				model: MODEL,
				prompt,
				raw: true,
				stream: false,
				logprobs: true,
				top_logprobs: 20,
				options: { ...OPTIONS, num_predict: 96 },
			})
			const seconds = (performance.now() - started) / 1000
			const held = await (await fetch(new URL('/api/ps', ORIGIN))).json()
			const vram =
				isRecord(held) && isArray(held.models)
					? held.models.filter(isRecord).map((model) => model.size_vram)
					: []
			const record = requireValue(isRecord(reply) ? reply : undefined, 'the reply')
			const { entries, prompt: count, reason } = readStudyAgreementContinuation(record)
			const ids = tokenizer.encode(prompt)
			const leads = computeStudyPenaltyLeads({ entries }, ids, vocabulary, {
				penalty: OPTIONS.presence_penalty,
				window: OPTIONS.repeat_last_n,
			})
			const positions = entries.map((entry, position) => {
				const lead = leads[position]
				const top = entry.top.toSorted((left, right) => right.logprob - left.logprob)[0]
				return {
					position,
					lead,
					decisive: lead !== undefined && lead >= 1,
					changed: top !== undefined && top.bytes.join(',') !== entry.bytes.join(','),
				}
			})
			rows.push({
				prompt,
				seconds: Number(seconds.toFixed(1)),
				vram,
				count,
				learned: ids.length,
				reason,
				positions: positions.length,
				decisive: positions.filter((entry) => entry.decisive).length,
				changed: positions.filter((entry) => entry.changed).length,
				both: positions.filter((entry) => entry.decisive && entry.changed).length,
				negative: positions.filter((entry) => entry.lead !== undefined && entry.lead < 0).length,
				text: record.response,
			})
			expect(vram.length).toBeGreaterThan(0)
			expect(vram.every((value) => value === 0)).toBe(true)
		}
	} finally {
		await stopStore(daemon)
		const report = {
			prepared: Number(prepared.toFixed(1)),
			ticket: Number(((performance.now() - began) / 1000).toFixed(1)),
			free: await readStudyPort(PORT),
			rows,
		}
		mkdirSync(join(ROOT, 'tmp', 'studies', 's1-pen'), { recursive: true })
		writeFileSync(
			join(ROOT, 'tmp', 'studies', 's1-pen', 'price.json'),
			`${JSON.stringify(report, null, '\t')}\n`,
		)
		console.info(JSON.stringify(report))
	}
	expect(rows).toHaveLength(PRICED.length)
	expect(rows.filter((row) => row.count !== row.learned)).toEqual([])
})
