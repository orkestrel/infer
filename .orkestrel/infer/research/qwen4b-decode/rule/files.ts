// Reads one compressed file by both arms of the decoder check against a reference's tensors.
import type { GGUFHeader, GGUFTensor } from '@src/core'
import { GGUF_BLOCKS, computeElements, computeTensorBytes, readArchitecture } from '@src/core'
import { seededRandom } from '@orkestrel/contract'
import type { DecodeFormat, DecodeProduct, DecodeTally } from './rule.js'
import { isDecodeFormat, readDecodeProduct, readDecodeTensor } from './rule.js'

/** Holds one tensor's readings: the rule's tally and the kernel arm's product on its middle row. */
export interface DecodeEntry {
	/** Holds the tensor's name. */
	readonly name: string
	/** Holds the tensor's format. */
	readonly format: string
	/** Holds the nearest-level rule's tally. */
	readonly tally: DecodeTally
	/** Holds the row the kernel arm read. */
	readonly row: number
	/** Holds the kernel arm's reading. */
	readonly product: DecodeProduct
	/** Holds the seconds the rule took. */
	readonly rule: number
	/** Holds the seconds the kernel arm took. */
	readonly kernel: number
}

/** Draws a row of standard-normal activation values from a seed. */
export function buildDecodeActivations(columns: number, seed: number): Float32Array<ArrayBuffer> {
	const random = seededRandom(seed)
	return Float32Array.from({ length: columns }, () => {
		const radius = Math.sqrt(-2 * Math.log(1 - random()))
		return radius * Math.cos(2 * Math.PI * random())
	})
}

/** Reads the bytes of one tensor out of its file's bytes. */
export function readDecodeData(
	bytes: Uint8Array,
	header: GGUFHeader,
	tensor: GGUFTensor,
): Uint8Array {
	const start = header.offset + tensor.offset
	return bytes.subarray(start, start + computeTensorBytes(tensor))
}

/** Reads the bytes of one weight row of a tensor out of its data. */
export function readDecodeRow(tensor: GGUFTensor, data: Uint8Array, row: number): Uint8Array {
	const pitch = computeTensorBytes({ ...tensor, dimensions: [tensor.dimensions[0] ?? 0] })
	return data.subarray(row * pitch, (row + 1) * pitch)
}

/** Lists a header's tensors in a format the rule reads, and refuses any other compressed format. */
export function listDecodeTensors(header: GGUFHeader): readonly GGUFTensor[] {
	const other = header.tensors.find(
		(tensor) => GGUF_BLOCKS[tensor.format].elements > 1 && !isDecodeFormat(tensor.format),
	)
	if (other !== undefined) throw new Error(`Refused: ${other.name} holds ${other.format}`)
	const tensors = header.tensors.filter((tensor) => isDecodeFormat(tensor.format))
	if (tensors.length === 0) throw new Error('Refused: the file holds no compressed tensor')
	return tensors
}

/**
 * Picks the tensor a fault of one format plants in: `blk.0.attn_q.weight` where it holds the format,
 * and otherwise the file's first block tensor that does.
 *
 * @throws Thrown when no block tensor holds the format.
 */
export function findDecodeTensor(header: GGUFHeader, format: DecodeFormat): GGUFTensor {
	const held = header.tensors.filter(
		(tensor) => tensor.format === format && tensor.name.startsWith('blk.'),
	)
	const found = held.find((tensor) => tensor.name === 'blk.0.attn_q.weight') ?? held[0]
	if (found === undefined) throw new Error(`The file holds no ${format} block tensor`)
	return found
}

/**
 * Reads every compressed tensor of a file by both arms against the reference tensor of its name.
 *
 * @param bytes - The compressed file's bytes.
 * @param header - Its header.
 * @param base - The reference file's bytes.
 * @param reference - The reference file's header.
 * @throws Thrown, refusing a verdict, when a tensor has no reference of its extents in BF16 or F32,
 * or either arm refuses.
 */
export function readDecodeFile(
	bytes: Uint8Array,
	header: GGUFHeader,
	base: Uint8Array,
	reference: GGUFHeader,
): readonly DecodeEntry[] {
	const architecture = readArchitecture(header.metadata)
	const named = new Map(reference.tensors.map((tensor) => [tensor.name, tensor]))
	return listDecodeTensors(header).map((tensor, position) => {
		const { name, format, dimensions } = tensor
		const truth = named.get(name)
		if (truth === undefined || (truth.format !== 'BF16' && truth.format !== 'F32'))
			throw new Error(`Refused: ${name} has no BF16 or F32 reference`)
		if (!isDecodeFormat(format) || truth.dimensions.join() !== dimensions.join())
			throw new Error(`Refused: ${name} and its reference hold other extents`)
		const data = readDecodeData(bytes, header, tensor)
		const target = readDecodeData(base, reference, truth)
		const began = performance.now()
		const tally = readDecodeTensor(tensor, data, target, truth.format)
		const between = performance.now()
		const columns = dimensions[0] ?? 0
		const row = Math.floor(computeElements(dimensions) / columns / 2)
		const product = readDecodeProduct(
			architecture,
			format,
			readDecodeRow(tensor, data, row),
			buildDecodeActivations(columns, 0xdec0 + position),
		)
		const ended = performance.now()
		return {
			name,
			format,
			tally,
			row,
			product,
			rule: (between - began) / 1000,
			kernel: (ended - between) / 1000,
		}
	})
}

/** Sums a file's entries by format and lists the tensors either arm fails. */
export function summarizeDecodeEntries(entries: readonly DecodeEntry[]) {
	return {
		tensors: entries.length,
		formats: Object.fromEntries(
			[...new Set(entries.map((entry) => entry.format))].map((format) => {
				const group = entries.filter((entry) => entry.format === format)
				const tallies = group.map((entry) => entry.tally)
				return [
					format,
					{
						tensors: group.length,
						elements: tallies.reduce((sum, tally) => sum + tally.elements, 0),
						checked: tallies.reduce((sum, tally) => sum + tally.checked, 0),
						zero: tallies.reduce((sum, tally) => sum + tally.zero, 0),
						uneven: tallies.reduce((sum, tally) => sum + tally.uneven, 0),
						ends: tallies.reduce((sum, tally) => sum + tally.ends, 0),
						failed: tallies.reduce((sum, tally) => sum + tally.failed, 0),
						blocks: tallies.reduce((sum, tally) => sum + tally.blocks.length, 0),
						strays: tallies.reduce((sum, tally) => sum + tally.strays, 0),
						ratio: Math.max(...tallies.map((tally) => tally.ratio)),
						passed: group.filter((entry) => entry.product.passed).length,
						exact: group.filter((entry) => entry.product.exact).length,
						share: Math.max(
							...group.map(
								({ product }) => Math.abs(product.kernel - product.decoded) / product.bound,
							),
						),
						rule: group.reduce((sum, entry) => sum + entry.rule, 0),
						kernel: group.reduce((sum, entry) => sum + entry.kernel, 0),
					},
				]
			}),
		),
		failing: entries
			.filter((entry) => entry.tally.failed > 0)
			.map(({ name, format, tally }) => ({
				name,
				format,
				failed: tally.failed,
				count: tally.blocks.length,
				blocks: tally.blocks.slice(0, 20),
				ratio: tally.ratio,
			})),
		unequal: entries.filter((entry) => !entry.product.passed).map((entry) => entry.name),
	}
}
