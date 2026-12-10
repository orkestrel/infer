import type { Raster } from '@orkestrel/image'
import type { DeviceReading, GraphicsDeviceOptions, HostReading } from '@src/core'
import { isFiniteNumber } from '@orkestrel/contract'
import { createRasterDecoder, detectImageFormat, isImageError } from '@orkestrel/image'
import { decodeBrowserImage } from '@orkestrel/image/browser'
import {
	checkSignal,
	inferDeviceTier,
	InferError,
	readDeviceLimits,
	readHostSimd,
	recordThreadFault,
	resolveThreadSize,
} from '@src/core'

/**
 * Decodes a PNG, JPEG, WebP, or GIF file's bytes into an 8-bit RGB raster for an infer provider's
 * `decoder` option.
 *
 * @remarks
 * PNG and JPEG files decode through `@orkestrel/image`'s `createRasterDecoder` with the
 * `stb_image`-compatible PNG options `encodeImages` uses, so their rasters match the provider's
 * default path byte for byte. WebP and GIF files decode through the browser's native codecs by
 * `@orkestrel/image/browser`'s `decodeBrowserImage`, which drops the alpha channel and reads the
 * default frame of an animated file, as `createImageBitmap` does. Thrown with the `ARGUMENT` code
 * when `bytes` is not a `Uint8Array`, with the `ABORT` code when `signal` has aborted or aborts
 * during the decode, and with the `FORMAT` code for a file of another format or a malformed file.
 * A thrown `ImageError` keeps its `context` and becomes the `cause`.
 *
 * @param bytes - The image file's bytes
 * @param signal - Cancels the decode; it then rejects with the `ABORT` code
 * @returns The decoded raster
 *
 * @example
 * ```ts
 * const provider = new InferProvider({ backbone, format, encoder, decoder: decodeWebImage })
 * const raster = await decodeWebImage(webpBytes)
 * raster.samples.length // raster.width * raster.height * 3
 * ```
 */
export async function decodeWebImage(
	bytes: Uint8Array,
	signal?: AbortSignal,
): Promise<Raster<ArrayBuffer>> {
	if (!(bytes instanceof Uint8Array)) {
		throw new InferError('The image decode reads a Uint8Array of image file bytes.', {
			code: 'ARGUMENT',
			context: { field: 'bytes' },
		})
	}
	checkSignal(signal, 'The image decode')
	const format = detectImageFormat(bytes)
	try {
		if (format === 'png' || format === 'jpeg') {
			return createRasterDecoder(bytes, { png: { checksum: false, strict: false } }).decode()
		}
		if (format === 'webp' || format === 'gif') {
			return await decodeBrowserImage(bytes, signal === undefined ? undefined : { signal })
		}
	} catch (error) {
		if (!isImageError(error)) throw error
		throw new InferError(error.message, {
			code: error.code === 'ABORT' ? 'ABORT' : error.code === 'ARGUMENT' ? 'ARGUMENT' : 'FORMAT',
			...(error.context === undefined ? {} : { context: error.context }),
			cause: error,
		})
	}
	throw new InferError(
		'The image decode reads PNG, JPEG, WebP, and GIF files; these bytes open no such file.',
		{ code: 'FORMAT', context: { length: bytes.length } },
	)
}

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
 * Reads what a page offers a generation: its threads, isolation, WebAssembly SIMD, memory, and
 * WebGPU device.
 *
 * @remarks
 * `threads` is `resolveThreadSize` over `navigator.hardwareConcurrency`, and `isolated` is whether
 * `crossOriginIsolated` holds. `simd` is `'relaxed'` where the relaxed kernel validates, `'fixed'`
 * where only the fixed-width kernel does, and `'none'` otherwise. `memory` reads
 * `navigator.deviceMemory` in bytes and is absent where the page withholds it. `device` is absent
 * where the page has no adapter or the adapter request fails.
 *
 * @param options - The adapter request to read the device with
 * @returns The page's reading
 *
 * @example
 * ```ts
 * const reading = await readWebHost()
 * reading.threads >= 1 // true
 * ```
 */
export async function readWebHost(options?: GraphicsDeviceOptions): Promise<HostReading> {
	const simd = readHostSimd()
	const present = typeof navigator === 'object'
	const threads = resolveThreadSize(undefined, present ? navigator.hardwareConcurrency : 1)
	const gigabytes: unknown = present ? Reflect.get(navigator, 'deviceMemory') : undefined
	const memory =
		isFiniteNumber(gigabytes) && gigabytes > 0 ? gigabytes * 1024 * 1024 * 1024 : undefined
	const adapter =
		present && navigator.gpu !== undefined
			? await navigator.gpu.requestAdapter(options?.request).catch(() => null)
			: null
	const device = adapter === null ? undefined : readDevice(adapter)
	return {
		...(device === undefined ? {} : { device }),
		threads,
		isolated: globalThis.crossOriginIsolated === true,
		simd,
		...(memory === undefined ? {} : { memory }),
	}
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
