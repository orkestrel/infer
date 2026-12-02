// The four 4B controls, each planted in memory on one tensor's bytes of the 4B file: the committed
// planters' nibble swap in one `Q4_K` block, `ql` swap in one `Q6_K` block, and bit 14 of one `Q8_0`
// block's scale, each in the middle block of the middle row of the tensor `findDecodeTensor` picks, and
// the exponent flip in every block's scale of `STUDY_QWEN4B_TENSOR`. The other tensors' bytes are the
// clean read's. Writes tmp/probes/s1-decode-read/control-<fault>.json before it asserts. Run from
// learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-decode-read/plant.test.ts
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { GGUF_BLOCKS, computeElements, readArchitecture } from '@src/core'
import { describe, expect, it } from 'vitest'
import { STUDY_QWEN4B_TENSOR } from '../../../tests/setupStudy.js'
import {
	DECODE_FOLDER,
	checkDecodeIdentity,
	openDecodePair,
	pickDecodeTruth,
	readDecodeHost,
	readDecodeRange,
} from './book.js'
import { DECODE_FAULT_FORMATS, plantDecodeFault, plantDecodeFlip } from './faults.js'
import { findDecodeTensor } from './files.js'
import { readDecodePlanting } from './plant.js'
import { isDecodeFormat } from './rule.js'

const FAULTS = ['nibble', 'ql', 'scale'] as const

describe('readDecodeTensor', () => {
	it.for(FAULTS)(
		'fails the planted %s fault in its planted block alone',
		{ timeout: 280_000 },
		async (fault) => {
			const began = performance.now()
			checkDecodeIdentity()
			const { source, header, base, reference } = await openDecodePair()
			const format = DECODE_FAULT_FORMATS[fault]
			const tensor = findDecodeTensor(header, format)
			const truth = pickDecodeTruth(reference, tensor)
			const data = await readDecodeRange(source, header, tensor)
			const columns = tensor.dimensions[0] ?? 0
			const per = columns / GGUF_BLOCKS[format].elements
			const row = Math.floor(computeElements(tensor.dimensions) / columns / 2)
			const block = row * per + Math.floor(per / 2)
			const local = { ...header, offset: 0, tensors: [{ ...tensor, offset: 0 }] }
			const copy = plantDecodeFault(data, local, tensor.name, block, fault)
			const reading = readDecodePlanting({
				architecture: readArchitecture(header.metadata),
				tensor,
				format,
				data,
				copy,
				reference: await readDecodeRange(base, reference, truth.tensor),
				precision: truth.precision,
				row,
			})
			const record = {
				fault,
				block,
				...reading,
				seconds: (performance.now() - began) / 1000,
				host: readDecodeHost(),
			}
			writeFileSync(
				join(DECODE_FOLDER, `control-${fault}.json`),
				`${JSON.stringify(record, undefined, '\t')}\n`,
			)
			console.log(JSON.stringify(record))
			const size = GGUF_BLOCKS[format].bytes
			expect(record.change.count).toBeGreaterThan(0)
			expect(record.change.first).toBeGreaterThanOrEqual(block * size)
			expect(record.change.last).toBeLessThan((block + 1) * size)
			expect(record.clean.failed).toBe(0)
			expect(record.planted.blocks).toStrictEqual([block])
			expect(record.kernel.honest.passed).toBe(true)
			expect(record.kernel.control.passed).toBe(false)
		},
	)

	it('fails the planted exponent flip in its planted tensor', { timeout: 280_000 }, async () => {
		const began = performance.now()
		checkDecodeIdentity()
		const { source, header, base, reference, tensors } = await openDecodePair()
		const tensor = tensors.find((entry) => entry.name === STUDY_QWEN4B_TENSOR)
		if (tensor === undefined || !isDecodeFormat(tensor.format))
			throw new Error(`Refused: the file holds no compressed ${STUDY_QWEN4B_TENSOR}`)
		const truth = pickDecodeTruth(reference, tensor)
		const data = await readDecodeRange(source, header, tensor)
		const columns = tensor.dimensions[0] ?? 0
		const reading = readDecodePlanting({
			architecture: readArchitecture(header.metadata),
			tensor,
			format: tensor.format,
			data,
			copy: plantDecodeFlip(data, header),
			reference: await readDecodeRange(base, reference, truth.tensor),
			precision: truth.precision,
			row: Math.floor(computeElements(tensor.dimensions) / columns / 2),
		})
		const record = {
			fault: 'flip',
			...reading,
			seconds: (performance.now() - began) / 1000,
			host: readDecodeHost(),
		}
		writeFileSync(
			join(DECODE_FOLDER, 'control-flip.json'),
			`${JSON.stringify(record, undefined, '\t')}\n`,
		)
		console.log(
			JSON.stringify({
				...record,
				planted: { ...record.planted, blocks: record.planted.blocks.length },
			}),
		)
		expect(record.change.count).toBe(record.blocks)
		expect(record.clean.failed).toBe(0)
		expect(record.planted.failed).toBeGreaterThan(0)
		expect(record.kernel.honest.passed).toBe(true)
		expect(record.kernel.control.passed).toBe(false)
	})
})
