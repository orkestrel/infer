import { THREAD_FAULT_RECORDER } from '@src/core'

/**
 * Holds the bootstrap line a `NodeThreadHost` appends to a program's source before a worker
 * evaluates it.
 *
 * @remarks
 * The host starts each worker from `program.source`, a line break, and this line, with the `eval`
 * option, because the package ships one bundle per face and a worker file beside it would differ
 * between the `.ts` source tree and the built `.js` output. The line reads the parent port from
 * `node:worker_threads` and takes its first message, which carries the setup and the host's status
 * buffer. It hands the setup to the program's `serveThread`. When `serveThread` throws, it records
 * the worker and the thrown value's name and message through `THREAD_FAULT_RECORDER`, and when the
 * worker exits with a nonzero code, it records the worker alone; the recorder keeps the first
 * failure, and wakes the host's `wait` through the control slot that wait records in `watch`. A
 * throw still ends the worker. The line declares no binding, so a program may declare any name but
 * `serveThread` freely.
 *
 * @example
 * ```ts
 * new Worker(`${program.source}\n${NODE_THREAD_BOOTSTRAP}\n`, { eval: true })
 * ```
 */
export const NODE_THREAD_BOOTSTRAP: string = `((port) => port.once('message', ({ setup, status }) => { const report = ${THREAD_FAULT_RECORDER}; process.once('exit', (code) => { if (code !== 0) report(status, setup.control, setup.index) }); try { serveThread(setup, (message) => port.postMessage(message)) } catch (error) { report(status, setup.control, setup.index, { error }); throw error } }))(require('node:worker_threads').parentPort)`
