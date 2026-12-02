// The rehearsal of the decoder check: both arms over every compressed tensor of SmolLM2-135M-Instruct's
// three files against that model's unquantized weights, read through learn's safetensors reader and
// name map (`importBase`), then each fault planted in memory, which must fail the nearest-level arm in
// its planted block alone, and each planted row as the kernel arm's control, which must fail the kernel
// arm. Writes tmp/probes/s1-decode-read/rehearsal-<file>.json before it asserts. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-read/rehearse.test.ts
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { GGUF_BLOCKS, importBase, readArchitecture, readGGUFHeader } from '@src/core'
import { createFileSource } from '@src/server'
import type { DecodeFault } from './faults.js'
import { DECODE_FAULT_FORMATS, plantDecodeFault } from './faults.js'
import {
	buildDecodeActivations,
	findDecodeTensor,
	readDecodeData,
	readDecodeFile,
	readDecodeRow,
	summarizeDecodeEntries,
} from './files.js'
import { readDecodeProduct } from './rule.js'

const ROOT = process.cwd()
const SOURCE = join(ROOT, 'tmp', 'ref', 'smollm2-135m-instruct')
const FILES = join(ROOT, 'tmp', 'ref', 'ollama-smollm2')
const OUT = join(ROOT, 'tmp', 'probes', 's1-decode-read')
const CASES: ReadonlyArray<readonly [file: string, faults: readonly DecodeFault[]]> = [
	['135m-instruct-q4_K_M', ['nibble', 'q5']],
	['135m-instruct-q6_K', ['ql']],
	['135m-instruct-q8_0', ['scale']],
]

describe('readDecodeFile', () => {
	it.for(CASES)(
		'reads %s clean and fails each planted fault in one block',
		{ timeout: 280_000 },
		async ([file, faults]) => {
			const began = performance.now()
			const weights = await createFileSource(join(SOURCE, 'model.safetensors'))
			const base = importBase(
				await weights.read(0, weights.size),
				readFileSync(join(SOURCE, 'tokenizer.json'), 'utf8'),
				readFileSync(join(SOURCE, 'config.json'), 'utf8'),
				readFileSync(join(SOURCE, 'tokenizer_config.json'), 'utf8'),
			)
			const reference = readGGUFHeader(base)
			const source = await createFileSource(join(FILES, file, 'model.gguf'))
			const bytes = await source.read(0, source.size)
			const header = readGGUFHeader(bytes)
			const architecture = readArchitecture(header.metadata)
			const loaded = performance.now()
			const clean = readDecodeFile(bytes, header, base, reference)
			const read = performance.now()
			const planted = faults.map((fault) => {
				const format = DECODE_FAULT_FORMATS[fault]
				const tensor = findDecodeTensor(header, format)
				const columns = tensor.dimensions[0] ?? 0
				const per = columns / GGUF_BLOCKS[format].elements
				const row = Math.floor((tensor.dimensions[1] ?? 0) / 2)
				const block = row * per + Math.floor(per / 2)
				const copy = plantDecodeFault(bytes, header, tensor.name, block, fault)
				const entries = readDecodeFile(copy, header, base, reference)
				const input = buildDecodeActivations(columns, 0xc0)
				const original = readDecodeRow(tensor, readDecodeData(bytes, header, tensor), row)
				const changed = readDecodeRow(tensor, readDecodeData(copy, header, tensor), row)
				return {
					fault,
					tensor: tensor.name,
					block,
					row,
					failures: entries.flatMap((entry) =>
						entry.tally.blocks.map((at) => [entry.name, at] as const),
					),
					reading: summarizeDecodeEntries(entries),
					honest: readDecodeProduct(architecture, format, original, input),
					control: readDecodeProduct(architecture, format, original, input, changed),
				}
			})
			const ended = performance.now()
			const record = {
				node: process.version,
				file,
				size: source.size,
				digest: createHash('sha256').update(bytes).digest('hex'),
				unquantized: header.tensors.length - clean.length,
				seconds: {
					load: (loaded - began) / 1000,
					clean: (read - loaded) / 1000,
					faults: (ended - read) / 1000,
				},
				clean: summarizeDecodeEntries(clean),
				planted,
			}
			writeFileSync(
				join(OUT, `rehearsal-${file}.json`),
				`${JSON.stringify({ ...record, entries: clean }, undefined, '\t')}\n`,
			)
			console.log(JSON.stringify(record))

			expect(record.clean.failing).toStrictEqual([])
			expect(record.clean.unequal).toStrictEqual([])
			for (const { tensor, block, failures, reading, honest, control } of planted) {
				expect(failures).toStrictEqual([[tensor, block]])
				expect(reading.unequal).toStrictEqual([])
				expect(honest.passed).toBe(true)
				expect(control.passed).toBe(false)
			}
		},
	)
})
