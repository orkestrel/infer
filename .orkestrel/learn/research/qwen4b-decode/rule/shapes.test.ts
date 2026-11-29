// Runs the kernel arm at every format and row width the 4B file's compressed tensors have, under that
// file's shape, over random blocks, so a refusal or a bound too tight at those widths shows before
// the 4B read. Each row's control decodes other random blocks and must fail. It reads the 4B file's
// header alone and none of its blocks. Writes tmp/probes/s1-decode-read/shapes.json. Run from learn's
// root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=default --project probe tmp/probes/s1-decode-read/shapes.test.ts
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import { GGUF_BLOCKS, readArchitecture, readGGUF } from '@src/core'
import { createFileSource } from '@src/server'
import { writeRandomBlocks } from '../../../tests/setup.js'
import { buildDecodeActivations, listDecodeTensors } from './files.js'
import { isDecodeFormat, readDecodeProduct } from './rule.js'

const ROOT = process.cwd()
const OUT = join(ROOT, 'tmp', 'probes', 's1-decode-read')
const LARGE = join(ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf')

it('passes the kernel arm at each 4B row width and fails its control', async () => {
	const header = await readGGUF(await createFileSource(LARGE))
	const architecture = readArchitecture(header.metadata)
	const shapes = new Map(
		listDecodeTensors(header).map((tensor) => [
			`${tensor.format} ${tensor.dimensions[0]}`,
			{ format: tensor.format, columns: tensor.dimensions[0] ?? 0 },
		]),
	)
	const readings = [...shapes.values()].map(({ format, columns }, position) => {
		if (!isDecodeFormat(format)) throw new Error(`Refused: ${format}`)
		const { elements, bytes } = GGUF_BLOCKS[format]
		const blocks = columns / elements
		const row = new Uint8Array(blocks * bytes)
		writeRandomBlocks(format, row, 0, blocks, 0x4b + position)
		const other = new Uint8Array(blocks * bytes)
		writeRandomBlocks(format, other, 0, blocks, 0x4bff + position)
		const input = buildDecodeActivations(columns, 0x4b00 + position)
		const honest = readDecodeProduct(architecture, format, row, input)
		const control = readDecodeProduct(architecture, format, row, input, other)
		return {
			format,
			columns,
			share: Math.abs(honest.kernel - honest.decoded) / honest.bound,
			passed: honest.passed,
			control: control.passed,
		}
	})
	writeFileSync(join(OUT, 'shapes.json'), `${JSON.stringify(readings, undefined, '\t')}\n`)
	console.log(JSON.stringify(readings))
	expect(readings.length).toBeGreaterThan(0)
	expect(readings.filter((reading) => !reading.passed || reading.control)).toStrictEqual([])
})
