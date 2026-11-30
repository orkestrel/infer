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
 * Holds the name of the IndexedDB database a cached source keeps its entries in when its options
 * name none.
 *
 * @example
 * ```ts
 * CACHE_NAME // 'learn'
 * ```
 */
export const CACHE_NAME: string = 'learn'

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
