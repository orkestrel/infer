// Evidence for sizing and for the planted fault, read before the seal. It reads the oracle probe's
// recorded Ollama replies with the study's own readers (each row's clean prefix and decisive
// positions, and Ollama's own timings), and the real file's header and scales. Learn answers nothing.
// It writes no file. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-seal/evidence.test.ts
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { GGUF_BLOCKS, readGGUFHeader, widenHalf, widenTensor } from '@src/core'
import {
	matchesStudyAgreementDecisive,
	readStudyAgreementClean,
	readStudyAgreementContinuation,
} from '../../../studies/generation/index.ts'
import { flipScales } from '../../../tests/setup.ts'

const ROOT = process.cwd()

it('reads the probe’s decisive yield through the clean prefix', () => {
	const value = parseJSON(
		readFileSync(join(ROOT, 'tmp', 'probes', 'qwn-oracle', 'records', 'real.json'), 'utf8'),
	)
	const rows = isRecord(value) && isArray(value.rows) ? value.rows : []
	const read = rows.flatMap((row) => {
		const reply = isRecord(row) && isRecord(row.reply) ? row.reply : undefined
		if (reply === undefined) return []
		const continuation = readStudyAgreementContinuation(reply)
		const clean = readStudyAgreementClean(continuation)
		return [
			{
				prompt: continuation.prompt,
				entries: continuation.entries.length,
				clean: clean.length,
				decisive: clean.filter(matchesStudyAgreementDecisive).length,
				all: continuation.entries.filter(matchesStudyAgreementDecisive).length,
				total: reply.total_duration,
				load: reply.load_duration,
				prompting: reply.prompt_eval_duration,
				evaluating: reply.eval_duration,
				cached: reply.prompt_eval_cached_count,
			},
		]
	})
	console.log(JSON.stringify(read))
	expect(read).toHaveLength(8)
})

it('reads the candidate fault tensors of the real file', () => {
	const bytes = new Uint8Array(readFileSync(join(ROOT, 'tmp', 'ref', 'qwen35', 'model.gguf')))
	const header = readGGUFHeader(bytes)
	console.log(
		JSON.stringify(
			header.tensors
				.filter((tensor) => /^(blk\.(0|3)\.|token_embd|output)/.test(tensor.name))
				.map((tensor) => `${tensor.name} ${tensor.format} ${tensor.dimensions.join('x')}`),
		),
	)
	for (const name of [
		'blk.0.ffn_down.weight',
		'blk.0.ssm_out.weight',
		'blk.3.attn_q.weight',
		'blk.3.attn_output.weight',
	]) {
		const tensor = header.tensors.find((entry) => entry.name === name)
		if (tensor === undefined || tensor.format !== 'Q8_0') {
			console.log(JSON.stringify({ name, absent: tensor?.format ?? true }))
			continue
		}
		const geometry = GGUF_BLOCKS.Q8_0
		const blocks =
			tensor.dimensions.reduce((product, extent) => product * extent, 1) / geometry.elements
		const starts = Array.from(
			{ length: blocks },
			(_, block) => header.offset + tensor.offset + block * geometry.bytes,
		)
		const copy = flipScales(bytes, starts, 14)
		const scale = (source: Uint8Array, start: number): number =>
			widenHalf((source[start] ?? 0) | ((source[start + 1] ?? 0) << 8))
		const before = starts.map((start) => scale(bytes, start))
		const after = starts.map((start) => scale(copy, start))
		const unchanged = starts.filter((start) => {
			const old = widenTensor(bytes.subarray(start, start + geometry.bytes), 'Q8_0')
			const flipped = widenTensor(copy.subarray(start, start + geometry.bytes), 'Q8_0')
			return old.every((entry, index) => entry === flipped[index])
		}).length
		console.log(
			JSON.stringify({
				name,
				blocks,
				least: before.reduce((low, value) => Math.min(low, value), Infinity),
				greatest: before.reduce((high, value) => Math.max(high, value), -Infinity),
				finite: after.every((value) => Number.isFinite(value)),
				raised: after.filter((value, index) => value > (before[index] ?? 0)).length,
				ratios: [...new Set(after.map((value, index) => value / (before[index] ?? 1)))].slice(0, 5),
				unchanged,
			}),
		)
	}
	expect(header.tensors.length).toBeGreaterThan(0)
})
