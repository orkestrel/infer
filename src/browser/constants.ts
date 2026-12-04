import type { IndexedDBSchema } from '@orkestrel/indexeddb'
import { THREAD_FAULT_RECORDER } from '@src/core'

/**
 * Holds the bootstrap line a `WebThreadHost` appends to a program's source before a Web Worker runs
 * it.
 *
 * @remarks
 * The host starts each classic worker from a `Blob` of `program.source`, a line break, and this
 * line, because a consumer's bundler places a worker file beside its bundle under a name the package
 * cannot know, and a `Blob` needs no route. The line takes the worker's first message, which carries
 * the setup and the host's status buffer, and hands the setup to the program's `serveThread`. When
 * the worker raises after that, it records the worker and the raised value's name and message
 * through `THREAD_FAULT_RECORDER`, reading the value from the error event, unless an earlier failure
 * is recorded; the host's spinning `wait` reads the record. The line declares no binding. A page
 * whose content security policy refuses `blob:` workers cannot start them; the host's `start` then
 * rejects with the `THREAD` code.
 *
 * @example
 * ```ts
 * new Blob([program.source, '\n', WEB_THREAD_BOOTSTRAP, '\n'], { type: 'text/javascript' })
 * ```
 */
export const WEB_THREAD_BOOTSTRAP: string = `self.addEventListener('message', ({ data: { setup, status } }) => { const report = ${THREAD_FAULT_RECORDER}; self.addEventListener('error', (event) => report(status, setup.control, setup.index, { error: event.error })); serveThread(setup, (message) => self.postMessage(message)) }, { once: true })`

/**
 * Holds the WebGPU buffer usage flags and the read map mode a graphics forward's buffers take.
 *
 * @remarks
 * Each member mirrors the value the WebGPU specification fixes: `read` mirrors
 * `GPUBufferUsage.MAP_READ`, `source` `COPY_SRC`, `destination` `COPY_DST`, `uniform` `UNIFORM`,
 * `storage` `STORAGE`, and `map` `GPUMapMode.READ`. The installed `lib.dom.d.ts` types these flags
 * as numbers and declares no value for them.
 *
 * @example
 * ```ts
 * device.createBuffer({ size: 4096, usage: PASS_USAGE.storage | PASS_USAGE.destination })
 * ```
 */
export const PASS_USAGE = Object.freeze({
	read: 0x0001,
	source: 0x0004,
	destination: 0x0008,
	uniform: 0x0040,
	storage: 0x0080,
	map: 0x0001,
})

/**
 * Holds the most rows one pass of a graphics forward's `predict` runs, and the most row-blocks one
 * of its submissions holds, when its options name no `chunk`: 320.
 *
 * @remarks
 * A pass from row 0 runs up to 320 rows and submits one block at a time, later passes run fewer as
 * `FORWARD_TAPER` shortens them, and a one-row step submits up to 320 blocks at once. The value is
 * fitted on Qwen3.5-0.8B's `Q8_0` file and a GeForce GTX 1660 SUPER (2026-11-30): a pass long enough
 * that the wait between passes costs under 5% of a prompt, and short enough that a pass on that card
 * stays under 1 s.
 *
 * @example
 * ```ts
 * FORWARD_CHUNK // 320
 * ```
 */
export const FORWARD_CHUNK: number = 320

/**
 * Holds the row at which a pass of a graphics forward's `predict` runs half of its `chunk` rows,
 * when its options name no `taper`: 1280.
 *
 * @remarks
 * A pass from row `start` runs `max(1, round(chunk × taper / (taper + start)))` rows, as
 * `computeRowPasses` splits them, so each pass does about the same work as the rows before it grow.
 * The value is fitted on the same file and card as `FORWARD_CHUNK` (2026-11-30): the ratio of a
 * row's fixed cost to its cost per cached row.
 *
 * @example
 * ```ts
 * FORWARD_TAPER // 1280
 * ```
 */
export const FORWARD_TAPER: number = 1280

/**
 * Holds the name of the IndexedDB database a cached source keeps its entries in when its options
 * name none.
 *
 * @example
 * ```ts
 * CACHE_NAME // 'infer'
 * ```
 */
export const CACHE_NAME: string = 'infer'

/**
 * Holds the most bytes one record of a cached source holds and one of its upstream reads asks for,
 * when its options name no piece length: 64 MiB.
 *
 * @remarks
 * A power of two, so each piece `createBackbone` reads starts on a piece boundary.
 *
 * @example
 * ```ts
 * CACHE_PIECE // 67108864
 * ```
 */
export const CACHE_PIECE = 2 ** 26

/**
 * Holds the object stores of a cached source's database, each by its name and key path.
 *
 * @remarks
 * `entries` holds one record per file, keyed by its `key`: the file's `size`, the `piece` length
 * its bytes were stored in, and `digests`, each piece's SHA-256 digest in order. A cached source
 * writes it only once every piece of the file is stored, so an entry names a whole file. `pieces`
 * holds one record per stored piece, keyed by the file's `key` and the piece's `index`, with its
 * `bytes`.
 *
 * @example
 * ```ts
 * createIndexedDBDatabase({ name: CACHE_NAME, stores: CACHE_STORES })
 * ```
 */
export const CACHE_STORES: IndexedDBSchema = Object.freeze({
	entries: Object.freeze({ path: 'key' }),
	pieces: Object.freeze({ path: Object.freeze(['key', 'index']) }),
})

/**
 * Holds the module bootstrap source that `createWorkerForward` spawns inside a dedicated WebGPU
 * Module Worker: it imports the address passed in the first message and hands `self` to
 * `createGraphicsWorker`.
 *
 * @example
 * ```ts
 * new Blob([GRAPHICS_WORKER_BOOTSTRAP], { type: 'text/javascript' })
 * ```
 */
export const GRAPHICS_WORKER_BOOTSTRAP: string =
	"self.addEventListener('message', (event) => { const { address, setup } = event.data; import(address).then((module) => { const create = typeof module.createGraphicsWorker === 'function' ? module.createGraphicsWorker : undefined; if (create === undefined) throw new TypeError('it exports no createGraphicsWorker function'); const worker = create(self); worker.initialize(setup) }).catch((error) => self.postMessage({ error: 'The graphics worker cannot load ' + address + ': ' + (error instanceof Error ? error.message : String(error)) })) }, { once: true })"

/**
 * Holds buffer sizing and uniform slab limits used by `GraphicsBackward`.
 *
 * @example
 * ```ts
 * BACKWARD_LIMITS.scalarBytes // 12
 * ```
 */
export const BACKWARD_LIMITS = Object.freeze({
	uniformStride: 256,
	uniformWords: 64,
	uniformCapacity: 16_384,
	scalarWords: 260,
	scalarBytes: 12,
	bufferLimit: 2 * 1024 * 1024 * 1024,
})
