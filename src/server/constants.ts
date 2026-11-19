/**
 * Holds the bootstrap line a `NodeThreadHost` appends to a program's source before a worker
 * evaluates it.
 *
 * @remarks
 * The host starts each worker from `program.source`, a line break, and this line, with the `eval`
 * option, because the package ships one bundle per face and a worker file beside it would differ
 * between the `.ts` source tree and the built `.js` output. The line reads the parent port from
 * `node:worker_threads` and hands its first message, the setup, to the program's `serveThread`. It
 * declares no binding, so a program may declare any name but `serveThread` freely.
 *
 * @example
 * ```ts
 * new Worker(`${program.source}\n${NODE_THREAD_BOOTSTRAP}\n`, { eval: true })
 * ```
 */
export const NODE_THREAD_BOOTSTRAP: string =
	"((port) => port.once('message', (setup) => serveThread(setup, (message) => port.postMessage(message))))(require('node:worker_threads').parentPort)"
