import { THREAD_PROGRAM } from '@src/core'

/**
 * Holds the JavaScript source every `node:worker_threads` worker of a `NodeThreadHost` evaluates.
 *
 * @remarks
 * The host starts each worker from this text with the `eval` option, because the package ships one
 * bundle per face and a worker file beside it would differ between the `.ts` source tree and the
 * built `.js` output. The text is `THREAD_PROGRAM` between two lines: the first reads
 * `node:worker_threads`, the only module the worker needs, and the last hands the parent port's
 * first message, the setup, to `serveThread`.
 *
 * @example
 * ```ts
 * new Worker(NODE_THREAD_SOURCE, { eval: true })
 * ```
 */
export const NODE_THREAD_SOURCE = `const { parentPort } = require('node:worker_threads')
${THREAD_PROGRAM}
parentPort.once('message', (setup) => serveThread(setup, (message) => parentPort.postMessage(message)))
`
