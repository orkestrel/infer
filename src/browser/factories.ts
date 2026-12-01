import type {
	ByteSourceInterface,
	ForwardInterface,
	ThreadHostInterface,
	ThreadHostOptions,
} from '@src/core'
import type { CachedSourceOptions, GraphicsForwardOptions } from './types.js'
import { checkSignal, LearnError } from '@src/core'
import { GraphicsForward } from './forwards/GraphicsForward.js'
import { readDeviceLimits, resolveRequiredLimits } from './helpers.js'
import { WebThreadHost } from './hosts/WebThreadHost.js'
import { CachedSource } from './sources/CachedSource.js'

/**
 * Creates a byte source that reads a model file through an upstream source once and from the
 * page's IndexedDB after that.
 *
 * @remarks
 * The source opens its database at its first read and stores each piece the first time a read
 * covers it, as `CachedSource` states; a later source over the same `key` reads the file without
 * the upstream source once every piece is stored. Pass it to `createBackbone` in place of the
 * upstream source. Throws with the `ARGUMENT` code for an empty `key` and a `piece` that is not an
 * integer from 1 to `PIECE_LIMIT`, and with the `HOST` code on a page with no IndexedDB.
 *
 * @param source - The upstream source, such as an HTTP source, read on a miss
 * @param options - The file's key, the database's name, and the piece length
 * @returns The cached source
 *
 * @example
 * ```ts
 * const source = createCachedSource(await createHTTPSource(url), { key: url })
 * const backbone = await createBackbone(source, { executor: createSerialExecutor() })
 * ```
 */
export function createCachedSource(
	source: ByteSourceInterface,
	options: CachedSourceOptions,
): ByteSourceInterface {
	return new CachedSource(source, options)
}

/**
 * Creates a thread host over Web Workers, which starts only on a cross-origin isolated page.
 *
 * @param options - The host's size, default one fewer than `navigator.hardwareConcurrency` and at
 * least 1, and its start bound, default `THREAD_TIMEOUT`
 *
 * @example
 * ```ts
 * const executor = createThreadExecutor(createWebThreadHost({ size: 7 }))
 * ```
 */
export function createWebThreadHost(options?: ThreadHostOptions): ThreadHostInterface {
	return new WebThreadHost(options)
}

/**
 * Creates the graphics half of the forward seam: requests the page's WebGPU adapter and a device
 * with the requested limits, then writes the base's weights to the device and awaits the write.
 *
 * @remarks
 * A fallback adapter is admitted, since it proves correctness, though not speed. Rejects with the
 * `HOST` code on a page with no WebGPU; with the `ARGUMENT` code for a `chunk` or a `taper` that is
 * no positive integer, as the forward's constructor refuses it; with the `DEVICE` code when the page
 * offers no adapter for the request, the adapter refuses the device, the device's limits cannot hold
 * the plan, or the weights' write reports a validation or an out-of-memory error; and with the
 * `ABORT` code when the signal aborts. On every rejection after the device is created, it destroys
 * that device first. Pass it to `createBackbone` through `BackboneInput.forward`, with the adapter,
 * the limits, the chunk, and the taper bound.
 *
 * @param options - The context and weights the forward runs over, the adapter request, the device
 * limits, the most rows one pass of a `predict` runs, and the row at which such a pass runs half of
 * them. Default chunk: `FORWARD_CHUNK`; default taper: `FORWARD_TAPER`
 * @param signal - Cancels the creation
 * @returns The forward, which owns its device
 *
 * @example
 * ```ts
 * const backbone = await createBackbone(source, {
 * 	executor: createSerialExecutor(),
 * 	forward: (options, signal) => createGraphicsForward({ ...options, request: { powerPreference: 'high-performance' } }, signal),
 * })
 * ```
 */
export async function createGraphicsForward(
	options: GraphicsForwardOptions,
	signal?: AbortSignal,
): Promise<ForwardInterface> {
	checkSignal(signal, 'The graphics forward')
	if (!('gpu' in navigator)) {
		throw new LearnError('The page offers no WebGPU, which the graphics forward runs on.', {
			code: 'HOST',
			context: { capability: 'navigator.gpu' },
		})
	}
	const adapter = await navigator.gpu.requestAdapter(options.request ?? {})
	if (adapter === null) {
		throw new LearnError('The page offers no WebGPU adapter for the request.', {
			code: 'DEVICE',
			context: { request: options.request ?? {} },
		})
	}
	checkSignal(signal, 'The graphics forward')
	const device = await adapter
		.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), options.limits),
		})
		.catch((cause: unknown) => {
			throw new LearnError('The WebGPU adapter refused a device with the requested limits.', {
				code: 'DEVICE',
				context: { limits: options.limits ?? {} },
				cause,
			})
		})
	try {
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		const forward = new GraphicsForward(device, options)
		await device.queue.onSubmittedWorkDone()
		const invalid = await device.popErrorScope()
		const exhausted = await device.popErrorScope()
		const error = invalid ?? exhausted
		if (error !== null) {
			throw new LearnError(`The graphics device refused the base's weights: ${error.message}`, {
				code: 'DEVICE',
				cause: error,
			})
		}
		checkSignal(signal, 'The graphics forward')
		return forward
	} catch (cause) {
		device.destroy()
		throw cause
	}
}
