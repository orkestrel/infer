import { THREAD_PROGRAM } from '@src/core'

/**
 * Holds the pattern a satisfied byte-range response's `Content-Range` header matches: the first and
 * last byte sent and the file's full length.
 *
 * @remarks
 * Mirrors the `bytes first-last/length` form of RFC 9110 § 14.4. The range unit matches without
 * regard to case, as the RFC reads it; a `*` length, which names no length, does not match.
 *
 * @example
 * ```ts
 * CONTENT_RANGE_PATTERN.test('bytes 0-0/269060552') // true
 * ```
 */
export const CONTENT_RANGE_PATTERN = /^bytes (\d+)-(\d+)\/(\d+)$/i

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
