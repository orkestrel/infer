import { THREAD_STATUS_SLOTS } from '@src/core'

/**
 * Holds the bootstrap line a `NodeThreadHost` appends to a program's source before a worker
 * evaluates it.
 *
 * @remarks
 * The host starts each worker from `program.source`, a line break, and this line, with the `eval`
 * option, because the package ships one bundle per face and a worker file beside it would differ
 * between the `.ts` source tree and the built `.js` output. The line reads the parent port from
 * `node:worker_threads` and takes its first message, which carries the setup and the host's status
 * buffer. It hands the setup to the program's `serveThread`. When `serveThread` throws, or the
 * worker exits with a nonzero code, it records the worker in the `fault` slot of
 * `THREAD_STATUS_SLOTS` unless an earlier failure is recorded, and changes the control slot the
 * host's `wait` records in `watch` away from the value it waits on, then notifies that slot, so the
 * wait wakes. A throw still ends the worker. The line declares no binding, so a program may declare
 * any name but `serveThread` freely.
 *
 * @example
 * ```ts
 * new Worker(`${program.source}\n${NODE_THREAD_BOOTSTRAP}\n`, { eval: true })
 * ```
 */
export const NODE_THREAD_BOOTSTRAP: string = `((port) => port.once('message', ({ setup, status }) => { const report = () => { const cell = new Int32Array(status); if (Atomics.compareExchange(cell, ${THREAD_STATUS_SLOTS.fault}, 0, setup.index + 1) !== 0) return; const watch = Atomics.load(cell, ${THREAD_STATUS_SLOTS.watch}); if (watch === 0) return; const control = new Int32Array(setup.control); const value = Atomics.load(cell, ${THREAD_STATUS_SLOTS.value}); Atomics.compareExchange(control, watch - 1, value, ~value); Atomics.notify(control, watch - 1) }; process.once('exit', (code) => { if (code !== 0) report() }); try { serveThread(setup, (message) => port.postMessage(message)) } catch (error) { report(); throw error } }))(require('node:worker_threads').parentPort)`
