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
 * Holds the bootstrap line a `WebThreadHost` appends to a program's source before a Web Worker runs
 * it.
 *
 * @remarks
 * The host starts each classic worker from a `Blob` of `program.source`, a line break, and this
 * line, because a consumer's bundler places a worker file beside its bundle under a name the package
 * cannot know, and a `Blob` needs no route. The line hands the worker's first message, the setup, to
 * the program's `serveThread`, and declares no binding. A page whose content security policy refuses
 * `blob:` workers cannot start them; the host's `start` then rejects with the `THREAD` code.
 *
 * @example
 * ```ts
 * new Blob([program.source, '\n', WEB_THREAD_BOOTSTRAP, '\n'], { type: 'text/javascript' })
 * ```
 */
export const WEB_THREAD_BOOTSTRAP: string =
	"self.addEventListener('message', (event) => serveThread(event.data, (message) => self.postMessage(message)), { once: true })"
