import { THREAD_PROGRAM } from '@src/core'

/**
 * Holds the JavaScript source every Web Worker of a `WebThreadHost` runs.
 *
 * @remarks
 * The host starts each classic worker from a `Blob` of this text, because a consumer's bundler
 * places a worker file beside its bundle under a name the package cannot know, and a `Blob` needs
 * no route. The text is `THREAD_PROGRAM` followed by one line that hands the worker's first message,
 * the setup, to `serveThread`. A page whose content security policy refuses `blob:` workers cannot
 * start them; the host's `start` then rejects with the `THREAD` code.
 *
 * @example
 * ```ts
 * new Worker(URL.createObjectURL(new Blob([WEB_THREAD_SOURCE], { type: 'text/javascript' })))
 * ```
 */
export const WEB_THREAD_SOURCE = `${THREAD_PROGRAM}
self.addEventListener('message', (event) => serveThread(event.data, (message) => self.postMessage(message)), { once: true })
`
