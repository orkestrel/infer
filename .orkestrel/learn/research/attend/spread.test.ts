// The tiny compiled case's spread, read in the base tree before the bound: over both tiny
// projectors, every grid, and several image seeds, (1) the base encoder's compiled strict forward
// against the independent reference forward, and (2) the unchanged `attend` export, run one patch at
// a time over the fused rows the encode left in memory (its last block's), against the attention
// output the base's `attendVisionRows` wrote over those rows. Control: the export attending one
// position short must read past every spread reading.
// Environment: S1_ROOT (the folder the reading is written under).
// Run from the base tree's root, through the execution lane:
//   node <node_modules>/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-attend/spread.test.ts
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import {
	compileKernel,
	computeProjectorLayout,
	computeVisionLayout,
	createSerialExecutor,
	digestBytes,
	Encoder,
	MEMORY_PAGE,
	readExport,
	readGGUFHeader,
	readProjector,
	writeProjectorWeights,
} from '@src/core'
import {
	buildTinyImage,
	buildTinyProjector,
	computeEncoderReference,
	computeRelativeError,
	TINY_PROJECTORS,
} from '../../../tests/setup.js'

it("reads the compiled forward's and the attend export's spread on the tiny projectors", { timeout: 120_000 }, async () => {
	const readings = []
	for (const { name, projector, grids, limit } of TINY_PROJECTORS) {
		const bytes = buildTinyProjector(projector)
		const header = readGGUFHeader(bytes)
		const shape = readProjector(header.metadata)
		const weights = computeProjectorLayout(shape, limit, header.tensors)
		const pages = Math.ceil(weights.length / MEMORY_PAGE)
		const memory = new WebAssembly.Memory({ initial: pages, maximum: pages })
		writeProjectorWeights(memory, bytes, header, weights)
		const module = requireValue(compileKernel(true, false), 'the strict module')
		const context = { memory, module, strict: true, projector: shape, limit }
		const executor = createSerialExecutor()
		await executor.start(context)
		const encoder = new Encoder({ context, weights, executor, digest: await digestBytes(bytes) })
		const layout = computeVisionLayout(shape, limit)
		const attend = readExport(new WebAssembly.Instance(module, { env: { memory, exp: Math.exp } }), 'attend')
		const { dimension, heads, merge } = shape
		for (const [columns, rows] of grids) {
			for (const seed of [undefined, 1, 2, 3, 5, 7, 11, 13]) {
				const image = buildTinyImage(shape, columns, rows, seed)
				const embedding = await encoder.encode(image)
				const forward = computeRelativeError(computeEncoderReference(bytes, image, true), embedding.values)
				const patches = columns * rows * merge * merge
				const view = new Float32Array(memory.buffer)
				const expected = view.slice(layout.attended, layout.attended + patches * dimension)
				const errors = [patches - 1, patches - 2].map((past) => {
					for (let patch = 0; patch < patches; patch += 1) {
						attend(
							4 * (layout.projected + patch * 3 * dimension),
							4 * (layout.projected + dimension),
							4 * (layout.projected + 2 * dimension),
							4 * (layout.attended + patch * dimension),
							past,
							heads,
							1,
							dimension / heads,
							3 * dimension,
							3 * dimension,
							dimension,
							0,
							heads,
						)
					}
					const actual = new Float32Array(memory.buffer).slice(
						layout.attended,
						layout.attended + patches * dimension,
					)
					return computeRelativeError(expected, actual)
				})
				const [attention = Number.NaN, control = Number.NaN] = errors
				readings.push({ name, columns, rows, seed: seed ?? null, forward, attention, control })
			}
		}
		await encoder.destroy()
	}
	const largest = {
		forward: Math.max(...readings.map((reading) => reading.forward)),
		attention: Math.max(...readings.map((reading) => reading.attention)),
		control: Math.min(...readings.map((reading) => reading.control)),
	}
	writeFileSync(
		join(process.env.S1_ROOT ?? '', 'spread-tiny.json'),
		`${JSON.stringify({ largest, readings }, null, '\t')}\n`,
	)
	console.log(JSON.stringify({ count: readings.length, largest }))
	expect(readings.every((reading) => Number.isFinite(reading.forward + reading.attention + reading.control))).toBe(true)
})
