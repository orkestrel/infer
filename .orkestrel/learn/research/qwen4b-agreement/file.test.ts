// Reads the 4B file before the seal: its SHA-256, whether Node reads it whole in one call, its header
// and tokenizer from a prefix, and the planted faults on its own bytes (the exponent flip in one
// tensor's scales and the profile's unused F32 flip), each over that tensor's bytes alone. Learn
// answers nothing and the probe writes no file. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/s1-seal/file.test.ts
import type { GGUFHeader } from '@src/core'
import { createHash } from 'node:crypto'
import { createReadStream, readFileSync } from 'node:fs'
import { open, readFile, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { finished } from 'node:stream/promises'
import { expect, it } from 'vitest'
import { GGUF_BLOCKS, createTokenizer, readGGUFHeader, widenHalf } from '@src/core'
import { flipStudyAgreementBit } from '../../../studies/generation/index.ts'
import { flipStudyByte, flipStudyScales, scanStudyFault } from '../../../tests/setupStudy.ts'

const PATH = join(process.cwd(), 'tmp', 'ref', 'qwen35-4b', 'model.gguf')
const DIGEST = 'a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50'
// The header ends near 10.5 MiB; the prefix holds it whole.
const PREFIX = 16 * 1024 * 1024

async function readHeader(): Promise<GGUFHeader> {
	return readGGUFHeader(await readRange(0, PREFIX), (await stat(PATH)).size)
}

async function readRange(offset: number, length: number): Promise<Uint8Array<ArrayBuffer>> {
	const bytes = new Uint8Array(length)
	const handle = await open(PATH)
	try {
		const read = await handle.read(bytes, 0, length, offset)
		expect(read.bytesRead).toBe(length)
	} finally {
		await handle.close()
	}
	return bytes
}

it('holds the digest the brief names', { timeout: 280_000 }, async () => {
	const hash = createHash('sha256')
	const stream = createReadStream(PATH, { highWaterMark: 8 * 1024 * 1024 })
	stream.on('data', (chunk) => hash.update(chunk))
	await finished(stream)
	const digest = hash.digest('hex')
	console.log(JSON.stringify({ size: (await stat(PATH)).size, digest }))
	expect(digest).toBe(DIGEST)
})

it('reports whether Node reads the file whole in one call', { timeout: 120_000 }, async () => {
	const outcome = await readFile(PATH).then(
		(bytes) => ({ read: bytes.length }),
		(error: unknown) => ({ error: String(error) }),
	)
	console.log(JSON.stringify({ node: process.version, ...outcome }))
	// The call the driver's base reader makes.
	expect(() => readFileSync(PATH)).toThrow('is greater than 2 GiB')
})

it('reads the header, tokenizer, and fault candidates from the file', async () => {
	const header = await readHeader()
	const tokenizer = createTokenizer(header.metadata)
	console.log(
		JSON.stringify({
			offset: header.offset,
			tensors: header.tensors.length,
			encoded: tokenizer.encode('Hi').length,
			formats: Object.fromEntries(
				[...new Set(header.tensors.map((tensor) => tensor.format))].map((format) => [
					format,
					header.tensors.filter((tensor) => tensor.format === format).length,
				]),
			),
			scales: [...new Set(
				header.tensors
					.filter((tensor) => tensor.format === 'Q8_0')
					.map((tensor) => tensor.name.replace(/^blk\.\d+\./, '')),
			)],
			first: header.tensors
				.filter((tensor) => tensor.name.startsWith('blk.0.') || tensor.name.startsWith('output'))
				.map((tensor) => `${tensor.name} ${tensor.format} ${tensor.dimensions.join('x')}`),
		}),
	)
})

it.each(['blk.0.ssm_beta.weight', 'blk.0.ssm_alpha.weight'])(
	'plants the exponent flip in %s over its own bytes',
	async (name) => {
		const header = await readHeader()
		const tensor = header.tensors.find((entry) => entry.name === name)
		if (tensor === undefined || tensor.format !== 'Q8_0') throw new Error(`${name} is no Q8_0 tensor`)
		const geometry = GGUF_BLOCKS.Q8_0
		const blocks =
			tensor.dimensions.reduce((product, extent) => product * extent, 1) / geometry.elements
		const bytes = await readRange(header.offset + tensor.offset, blocks * geometry.bytes)
		const own = { ...header, offset: 0, tensors: [{ ...tensor, offset: 0 }] }
		const fault = flipStudyScales(bytes, own, name)
		const scan = scanStudyFault(bytes, fault, flipStudyByte)
		const scales = Array.from({ length: blocks }, (_, block) => {
			const at = block * geometry.bytes
			return {
				before: widenHalf((bytes[at] ?? 0) | ((bytes[at + 1] ?? 0) << 8)),
				after: widenHalf((fault.bytes[at] ?? 0) | ((fault.bytes[at + 1] ?? 0) << 8)),
			}
		})
		console.log(
			JSON.stringify({
				name,
				blocks,
				named: fault.named,
				...scan,
				least: Math.min(...scales.map((scale) => scale.before)),
				greatest: Math.max(...scales.map((scale) => scale.before)),
				raised: scales.filter((scale) => scale.after > scale.before).length,
				lowered: scales.filter((scale) => scale.after < scale.before).length,
				flippedLeast: Math.min(...scales.map((scale) => scale.after)),
				flippedGreatest: Math.max(...scales.map((scale) => scale.after)),
			}),
		)
		expect(scan).toEqual({ exact: true, changed: fault.named })
		expect(fault.named).toBe(blocks)
	},
)

it('plants the profile’s F32 flip over its own bytes', async () => {
	const header = await readHeader()
	const tensor = header.tensors.find((entry) => entry.name === 'output_norm.weight')
	if (tensor === undefined || tensor.format !== 'F32') throw new Error('No F32 output norm')
	const bytes = await readRange(header.offset + tensor.offset, (tensor.dimensions[0] ?? 0) * 4)
	const own = { ...header, offset: 0, tensors: [{ ...tensor, offset: 0 }] }
	const planted = flipStudyAgreementBit(bytes, own, {
		tensor: 'output_norm.weight',
		element: 25,
		bit: 26,
	})
	console.log(JSON.stringify(planted.fault))
	expect(Number.isFinite(planted.fault.after)).toBe(true)
})
