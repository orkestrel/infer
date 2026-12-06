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
 * Holds the module bootstrap source that `createWorkerForward` runs inside a dedicated Module
 * Worker: it imports the module the first message names and hands `self` to that module's
 * `createForwardWorker`.
 *
 * @remarks
 * The first message carries `address`, the module the worker imports, `core`, the address of the
 * core entry, and `setup`, the `ForwardSetup`. The line takes `createWebThreadHost` from the
 * imported module where it exports one, and `createForwardWorker` from that module, or from the
 * core entry when the module exports none and `core` is a string. It calls `createForwardWorker`
 * with `self` as the port and the thread host factory, then dispatches `setup` on `self` as a
 * message, so the forward worker reads it as the port's first message. A module that exports no
 * `createForwardWorker`, and an import that fails, post a `THREAD` fault the page's startup
 * handshake rejects with.
 *
 * @example
 * ```ts
 * new Blob([WORKER_BOOTSTRAP], { type: 'text/javascript' })
 * ```
 */
export const WORKER_BOOTSTRAP: string =
	"self.addEventListener('message', async (event) => { const { address, core, setup } = event.data; try { const entry = await import(address); const host = typeof entry.createWebThreadHost === 'function' ? entry.createWebThreadHost : undefined; const base = typeof entry.createForwardWorker !== 'function' && typeof core === 'string' ? await import(core) : undefined; const create = typeof entry.createForwardWorker === 'function' ? entry.createForwardWorker : base !== undefined && typeof base.createForwardWorker === 'function' ? base.createForwardWorker : undefined; if (typeof create !== 'function') throw new TypeError('it exports no createForwardWorker function'); create({ port: self, ...(host === undefined ? {} : { host }) }); self.dispatchEvent(new MessageEvent('message', { data: setup })) } catch (error) { self.postMessage({ error: { code: 'THREAD', message: 'The forward worker cannot load ' + address + ': ' + (error instanceof Error ? error.message : String(error)) } }) } }, { once: true })"
