// Computes the identity of the replacement control, item 3's nibble swap on Ollama's
// `qwen3.5:4b-q4_K_M` file: the 128 `qs` bytes at offset 16 of every 144-byte block of every `Q4_K`
// tensor. It reads the file in ranges, one tensor at a time, applies the swap to the range in hand to
// hash it, and keeps none of it: it builds no faulted copy of the file, loads no model, and learn
// reads nothing. The digest covers the planted file's bytes from the first named byte up to, and not
// including, the byte after the last one. The walk is written apart from `swapStudyNibbles`, so the
// test's digest of that helper's copy agrees only when both mechanisms do. Writes
// tmp/probes/s1-agree4b/identity.json. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-agree4b/identity.test.ts
import { createHash } from 'node:crypto'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { GGUF_BLOCKS, computePieces, computeTensorBytes, readGGUF } from '@src/core'
import { createFileSource } from '@src/server'

const ROOT = process.cwd()
const MODEL = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
const BLOB = 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50'
const OFFSET = 16
const LENGTH = 128
const PIECE = 2 ** 28

it('computes the planted range’s identity without a faulted copy', { timeout: 280_000 }, async () => {
	const began = performance.now()
	const source = await createFileSource(MODEL)
	const whole = createHash('sha256')
	for (const [start, size] of computePieces(0, source.size, PIECE))
		whole.update(await source.read(start, size))
	expect(whole.digest('hex')).toBe(BLOB)
	const header = await readGGUF(source)
	const tensors = header.tensors
		.filter((tensor) => tensor.format === 'Q4_K')
		.toSorted((left, right) => left.offset - right.offset)
	expect(tensors.length).toBeGreaterThan(0)
	const spans = tensors.map((tensor) => {
		const bytes = computeTensorBytes(tensor)
		const elements = tensor.dimensions.reduce((product, extent) => product * extent, 1)
		expect(bytes).toBe((elements / GGUF_BLOCKS.Q4_K.elements) * GGUF_BLOCKS.Q4_K.bytes)
		return { name: tensor.name, start: header.offset + tensor.offset, bytes }
	})
	const opening = spans[0]
	const closing = spans.at(-1)
	if (opening === undefined || closing === undefined) throw new Error('The file holds no Q4_K tensor')
	const first = opening.start + OFFSET
	const end = closing.start + closing.bytes
	const planted = createHash('sha256')
	const clean = createHash('sha256')
	let cursor = first
	let blocks = 0
	let changed = 0
	for (const span of spans) {
		// The bytes between two Q4_K tensors belong to other formats and padding, unplanted.
		for (const [start, size] of computePieces(cursor, Math.max(0, span.start - cursor), PIECE)) {
			const gap = await source.read(start, size)
			planted.update(gap)
			clean.update(gap)
		}
		const bytes = await source.read(span.start, span.bytes)
		const skip = Math.max(0, cursor - span.start)
		clean.update(bytes.subarray(skip))
		for (let base = 0; base < bytes.length; base += GGUF_BLOCKS.Q4_K.bytes) {
			blocks += 1
			for (let at = base + OFFSET; at < base + OFFSET + LENGTH; at += 1) {
				const value = bytes[at] ?? 0
				const swapped = (value % 16) * 16 + Math.floor(value / 16)
				if (swapped !== value) changed += 1
				bytes[at] = swapped
			}
		}
		planted.update(bytes.subarray(skip))
		cursor = span.start + span.bytes
	}
	expect(cursor).toBe(end)
	const identity = {
		size: source.size,
		tensors: spans.length,
		blocks,
		named: blocks * LENGTH,
		changed,
		first,
		end,
		digest: planted.digest('hex'),
		source: clean.digest('hex'),
		others: header.tensors
			.filter((tensor) => tensor.format !== 'Q4_K')
			.reduce<Record<string, number>>(
				(counts, tensor) => ({ ...counts, [tensor.format]: (counts[tensor.format] ?? 0) + 1 }),
				{},
			),
		names: spans.map((span) => span.name),
		seconds: (performance.now() - began) / 1000,
	}
	writeFileSync(
		join(ROOT, 'tmp', 'probes', 's1-agree4b', 'identity.json'),
		`${JSON.stringify(identity, undefined, '\t')}\n`,
	)
	console.log(JSON.stringify({ ...identity, names: undefined }))
	expect(identity.changed).toBeGreaterThan(0)
	expect(identity.digest).not.toBe(identity.source)
})
