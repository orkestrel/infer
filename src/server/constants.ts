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

/**
 * Holds the source a thread forward's worker evaluates: it imports the module at the worker's
 * `workerData.address` and hands its parent port to that module's `createForwardWorker`.
 *
 * @remarks
 * `createThreadForward` starts each forward worker from this source with the `eval` option and the
 * address in `workerData`, so one bundle per face serves as the worker's module: the default
 * address is the built `@orkestrel/infer/server` entry itself. The source reads
 * `createForwardWorker` from the module's named exports, or from its `default` export where a
 * CommonJS entry carries them there. When the import fails or the module exports no such function,
 * it posts `{ error }` as the worker's first message, naming the address and the `address` option,
 * which the forward's start refuses with the `THREAD` code. The source declares no binding outside
 * its own callbacks.
 *
 * @example
 * ```ts
 * new Worker(FORWARD_BOOTSTRAP, { eval: true, workerData: { address } })
 * ```
 */
export const FORWARD_BOOTSTRAP: string =
	"((threads) => import(threads.workerData.address).then((module) => { const create = typeof module.createForwardWorker === 'function' ? module.createForwardWorker : module.default?.createForwardWorker; if (typeof create !== 'function') throw new TypeError('it exports no createForwardWorker function'); create(threads.parentPort) }).catch((error) => threads.parentPort.postMessage({ error: 'The forward worker cannot load ' + threads.workerData.address + ': ' + (error instanceof Error ? error.message : String(error)) + '. Pass the address option a module that exports createForwardWorker, such as the built @orkestrel/infer/server entry.' })))(require('node:worker_threads'))"

/**
 * Holds the source a thread backward's worker evaluates: it imports the module at the worker's
 * `workerData.address` and hands its parent port to that module's `createBackwardWorker`.
 *
 * @remarks
 * `createThreadBackward` starts each backward worker from this source with the `eval` option and
 * the address in `workerData`, mirroring `FORWARD_BOOTSTRAP`.
 *
 * @example
 * ```ts
 * new Worker(BACKWARD_BOOTSTRAP, { eval: true, workerData: { address } })
 * ```
 */
export const BACKWARD_BOOTSTRAP: string =
	"((threads) => import(threads.workerData.address).then((module) => { const create = typeof module.createBackwardWorker === 'function' ? module.createBackwardWorker : module.default?.createBackwardWorker; if (typeof create !== 'function') throw new TypeError('it exports no createBackwardWorker function'); create(threads.parentPort) }).catch((error) => threads.parentPort.postMessage({ error: 'The backward worker cannot load ' + threads.workerData.address + ': ' + (error instanceof Error ? error.message : String(error)) + '. Pass the address option a module that exports createBackwardWorker, such as the built @orkestrel/infer/server entry.' })))(require('node:worker_threads'))"
