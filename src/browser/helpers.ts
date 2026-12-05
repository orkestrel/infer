import type {
	AdapterInterface,
	AdapterOptions,
	BatchPage,
	DeviceReading,
	Digest,
	SectionInterface,
	SectionOptions,
} from '@src/core'
import type { GraphicsWorkerValue } from './types.js'
import { isArray, isArrayBuffer, isRecord, isString, isUint8Array } from '@orkestrel/contract'
import { inferDeviceTier, readDeviceLimits, recordThreadFault, SHA256_PATTERN } from '@src/core'

/**
 * Records the first failure among a host's Web Workers in the host's status buffer, listening to one
 * worker for its life.
 *
 * @remarks
 * An `error` event, which the worker fires when it raises, records the worker and is cancelled, so
 * the page reports no uncaught error of its own. A `messageerror` event, which the worker fires when
 * the calling thread cannot read a message it sent, records the worker too. Each records through
 * `recordThreadFault`, so the first failure wins. A host calls it on each worker it creates, before
 * the worker can fail.
 *
 * @param worker - The worker to listen to
 * @param status - The host's status buffer
 * @param index - The worker's index in its host
 *
 * @example
 * ```ts
 * watchThreadWorker(new Worker(url), status, 0)
 * ```
 */
export function watchThreadWorker(worker: Worker, status: Int32Array, index: number): void {
	worker.addEventListener('error', (event: ErrorEvent) => {
		event.preventDefault()
		recordThreadFault(status, index)
	})
	worker.addEventListener('messageerror', () => recordThreadFault(status, index))
}

/**
 * Reads what the device chooser judges from a page's WebGPU adapter: who made it, whether it is a
 * fallback adapter, its limits, its features, and the page's WGSL language features.
 *
 * @remarks
 * It reads `navigator.gpu.wgslLanguageFeatures` at the call, and each list of names it returns is a
 * sorted, frozen copy.
 *
 * @param adapter - The page's adapter
 * @returns The reading, its limits as `readDeviceLimits` reads them
 *
 * @example
 * ```ts
 * readDevice(adapter).fallback === adapter.info.isFallbackAdapter // true
 * ```
 */
export function readDevice(adapter: GPUAdapter): DeviceReading {
	const { vendor, architecture, description, isFallbackAdapter } = adapter.info
	const features = Object.freeze(Array.from(adapter.features).toSorted())
	return {
		vendor,
		architecture,
		tier: inferDeviceTier(vendor, architecture, isFallbackAdapter, description),
		fallback: isFallbackAdapter,
		subgroups: features.includes('subgroups'),
		f16: features.includes('shader-f16'),
		limits: readDeviceLimits(adapter.limits),
		features,
		language: Object.freeze(Array.from(navigator.gpu.wgslLanguageFeatures).toSorted()),
	}
}

/**
 * Projects a live `AdapterInterface` into plain `AdapterOptions` suitable for structured cloning
 * across a WebGPU worker boundary.
 *
 * @param adapter - The adapter to project
 * @returns Plain `AdapterOptions` with cloned arrays
 *
 * @example
 * ```ts
 * projectAdapterOptions(adapter).digest === adapter.digest // true
 * ```
 */
export function projectAdapterOptions(adapter: AdapterInterface): AdapterOptions {
	return {
		digest: adapter.digest,
		family: adapter.family,
		alpha: adapter.alpha,
		scale: adapter.scale,
		...(adapter.base === undefined ? {} : { base: adapter.base }),
		pairs: adapter.pairs.map((pair) => ({
			name: pair.name,
			layer: pair.layer,
			group: pair.group,
			slot: pair.slot,
			target: pair.target,
			columns: pair.columns,
			rows: pair.rows,
			rank: pair.rank,
			alpha: pair.alpha,
			down: pair.down.slice(),
			up: pair.up.slice(),
		})),
	}
}

/**
 * Projects a live `SectionInterface` into plain `SectionOptions` suitable for structured cloning
 * across a WebGPU worker boundary.
 *
 * @param patch - The section patch to project
 * @returns Plain `SectionOptions` with cloned arrays
 *
 * @example
 * ```ts
 * projectSectionOptions(patch).digest === patch.digest // true
 * ```
 */
export function projectSectionOptions(patch: SectionInterface): SectionOptions {
	return {
		digest: patch.digest,
		family: patch.family,
		...(patch.base === undefined ? {} : { base: patch.base }),
		entries: patch.entries.map((entry) => ({
			name: entry.name,
			...(entry.layer === undefined ? {} : { layer: entry.layer }),
			target: entry.target,
			rows: entry.rows,
			columns: entry.columns,
			values: entry.values.slice(),
		})),
	}
}

/**
 * Collects unique `ArrayBuffer` instances backing a `GraphicsWorkerValue` reply so `postMessage`
 * transfers them zero-copy across the worker boundary.
 *
 * @param value - The reply value, or undefined for void commands
 * @returns Unique transferable `ArrayBuffer` instances
 *
 * @example
 * ```ts
 * collectGraphicsBuffers(Float32Array.of(1, 2)).length // 1
 * ```
 */
export function collectGraphicsBuffers(
	value: GraphicsWorkerValue | undefined,
): readonly ArrayBuffer[] {
	if (value === undefined) return []
	if (value instanceof Float32Array) {
		return isArrayBuffer(value.buffer) ? [value.buffer] : []
	}
	const views: readonly ArrayBufferView[] =
		'ids' in value
			? [value.ids, value.logits]
			: 'logprobs' in value
				? [value.logprobs]
				: 'keys' in value
					? [
							...value.keys,
							...value.values,
							...(value.delta === undefined
								? []
								: [...value.delta.windows, ...value.delta.matrices]),
						]
					: 'states' in value
						? [
								...value.states,
								...(value.logits instanceof Float32Array ? [value.logits] : value.logits),
								...('state' in value && value.state !== undefined
									? [...value.state.windows, ...value.state.matrices]
									: []),
								...('selections' in value && value.selections !== undefined
									? value.selections.flatMap((entry) => [entry.ids, entry.logits])
									: []),
							]
						: 'pages' in value
							? [
									...value.logits,
									...value.pages,
									...value.deltas.flatMap((delta) =>
										delta === undefined ? [] : [...delta.windows, ...delta.matrices],
									),
									...(value.selections === undefined
										? []
										: value.selections.flatMap((entry) =>
												entry === undefined ? [] : [entry.ids, entry.logits],
											)),
								]
							: []
	const unique = new Set<ArrayBuffer>()
	for (const view of views) {
		if (isArrayBuffer(view.buffer)) {
			unique.add(view.buffer)
		}
	}
	return Array.from(unique)
}

/**
 * Splits a byte range of a file stored in pieces into the part of each piece the range covers, in
 * order.
 *
 * @param offset - The range's first byte, a non-negative integer
 * @param length - The range's length in bytes, a non-negative integer
 * @param piece - The length of every piece but the last, a positive integer
 * @returns Each covered piece's index, then the first byte and the end of the covered part, counted
 * from the piece's first byte; none for an empty range
 *
 * @example
 * ```ts
 * computeCachedSpans(6, 6, 4) // [[1, 2, 4], [2, 0, 4]]
 * ```
 */
export function computeCachedSpans(
	offset: number,
	length: number,
	piece: number,
): ReadonlyArray<readonly [index: number, start: number, end: number]> {
	if (length === 0) return []
	const first = Math.floor(offset / piece)
	const last = Math.floor((offset + length - 1) / piece)
	return Array.from({ length: last - first + 1 }, (_, step) => {
		const base = (first + step) * piece
		return [
			first + step,
			Math.max(offset, base) - base,
			Math.min(offset + length, base + piece) - base,
		] as const
	})
}

/**
 * Extracts the piece digests from a cached source's entry record, when the record describes a whole
 * file of `size` bytes stored in `piece`-byte pieces.
 *
 * @remarks
 * The record is what the `entries` store of `CACHE_STORES` returned, read as untrusted data. It
 * describes the file when its `size` and `piece` equal the arguments and its `digests` holds one
 * SHA-256 digest, 64 lowercase hexadecimal characters, per piece: `Math.ceil(size / piece)` of them.
 *
 * @param record - The stored record, or `undefined` for a missing entry
 * @param size - The file's length in bytes
 * @param piece - The piece length the cached source stores the file in
 * @returns The digests, in piece order; `undefined` when the record describes no such file
 *
 * @example
 * ```ts
 * extractCachedDigests({ key: 'a.gguf', size: 4, piece: 4, digests: [digest] }, 4, 4) // [digest]
 * extractCachedDigests({ key: 'a.gguf', size: 4, piece: 2, digests: [digest] }, 4, 4) // undefined
 * ```
 */
export function extractCachedDigests(
	record: unknown,
	size: number,
	piece: number,
): readonly Digest[] | undefined {
	if (!isRecord(record) || record.size !== size || record.piece !== piece) return undefined
	const { digests } = record
	if (!isArray(digests) || digests.length !== Math.ceil(size / piece)) return undefined
	const valid = digests.filter(
		(digest): digest is Digest => isString(digest) && SHA256_PATTERN.test(digest),
	)
	return valid.length === digests.length ? valid : undefined
}

/**
 * Extracts the bytes from a cached source's piece record, when they are an array of `length` bytes.
 *
 * @remarks
 * The record is what the `pieces` store of `CACHE_STORES` returned, read as untrusted data. The
 * returned array views the record's own buffer.
 *
 * @param record - The stored record, or `undefined` for a missing piece
 * @param length - The piece's length in bytes
 * @returns The piece's bytes; `undefined` when the record holds no array of that length
 *
 * @example
 * ```ts
 * extractPieceBytes({ key: 'a.gguf', index: 0, bytes: Uint8Array.of(1, 2) }, 2) // Uint8Array [1, 2]
 * extractPieceBytes({ key: 'a.gguf', index: 0, bytes: Uint8Array.of(1, 2) }, 3) // undefined
 * ```
 */
export function extractPieceBytes(
	record: unknown,
	length: number,
): Uint8Array<ArrayBuffer> | undefined {
	const bytes = isRecord(record) ? record.bytes : undefined
	if (!isUint8Array(bytes) || bytes.length !== length) return undefined
	const { buffer } = bytes
	return buffer instanceof ArrayBuffer
		? new Uint8Array(buffer, bytes.byteOffset, bytes.length)
		: undefined
}

/**
 * Builds the key range over every piece a cached source stores of one file.
 *
 * @param key - The file's key
 * @returns The range from piece 0 of the file to its last piece, over the `pieces` store's
 * `[key, index]` keys
 *
 * @example
 * ```ts
 * buildPieceRange('a.gguf').includes(['a.gguf', 3]) // true
 * ```
 */
export function buildPieceRange(key: string): IDBKeyRange {
	return IDBKeyRange.bound([key, 0], [key, Number.POSITIVE_INFINITY])
}

/**
 * Extracts raw key and value row bytes for positions `[past, past + count)` across all attention
 * layers of `pages` into one contiguous transferable byte buffer.
 *
 * @param pages - Physical KV pages covering `[0, past + count)`
 * @param layers - Number of attention layers stored in each page
 * @param past - Starting row index
 * @param count - Number of newly appended rows to pack
 * @returns Packed row bytes (`layers * 2 * count * stride`), or an empty buffer when `layers` or `count` is zero
 *
 * @example
 * ```ts
 * extractBatchPageRows([], 0, 0, 1).byteLength // 0
 * ```
 */
export function extractBatchPageRows(
	pages: readonly BatchPage[],
	layers: number,
	past: number,
	count: number,
): Uint8Array<ArrayBuffer> {
	const first = pages[0]
	if (first === undefined || layers <= 0 || count <= 0) return new Uint8Array(0)
	const { block, stride } = first
	const out = new Uint8Array(layers * 2 * count * stride)
	let cursor = 0
	for (let layer = 0; layer < layers; layer += 1) {
		for (let side = 0; side < 2; side += 1) {
			for (let step = 0; step < count; step += 1) {
				const slot = past + step
				const pageIndex = Math.floor(slot / block)
				const page = pages[pageIndex]
				const inPage = slot - pageIndex * block
				if (page !== undefined) {
					const baseByte = ((layer * 2 + side) * page.block + inPage) * page.stride
					out.set(new Uint8Array(page.buffer, baseByte, stride), cursor)
				}
				cursor += stride
			}
		}
	}
	return out
}

/**
 * Applies packed raw key and value row bytes produced by `extractBatchPageRows` back into physical
 * KV `pages` at positions `[past, past + count)`.
 *
 * @param pages - Destination physical KV pages covering `[0, past + count)`
 * @param layers - Number of attention layers stored in each page
 * @param past - Starting row index
 * @param count - Number of newly appended rows to write
 * @param bytes - Packed row bytes returned across the worker boundary
 *
 * @example
 * ```ts
 * applyBatchPageRows([], 0, 0, 0, new Uint8Array(0))
 * ```
 */
export function applyBatchPageRows(
	pages: readonly BatchPage[],
	layers: number,
	past: number,
	count: number,
	bytes: Uint8Array,
): void {
	const first = pages[0]
	if (first === undefined || layers <= 0 || count <= 0 || bytes.byteLength === 0) return
	const { block, stride } = first
	let cursor = 0
	for (let layer = 0; layer < layers; layer += 1) {
		for (let side = 0; side < 2; side += 1) {
			for (let step = 0; step < count; step += 1) {
				const slot = past + step
				const pageIndex = Math.floor(slot / block)
				const page = pages[pageIndex]
				const inPage = slot - pageIndex * block
				if (page !== undefined) {
					const baseByte = ((layer * 2 + side) * page.block + inPage) * page.stride
					new Uint8Array(page.buffer, baseByte, stride).set(bytes.subarray(cursor, cursor + stride))
				}
				cursor += stride
			}
		}
	}
}
