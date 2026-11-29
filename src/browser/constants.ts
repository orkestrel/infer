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
