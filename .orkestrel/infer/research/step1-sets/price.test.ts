// Prices the sealed supplement's thinking rows on two prompts no set holds: each is asked once with
// thinking on, no tools, and a cap far past the earlier rows' caps, and the probe reads where the
// thinking closed, why the reply ended, and what it cost. It first checks that no declaration under
// studies/ holds either prompt. Run from learn's root, STUDY_OLLAMA naming the binary:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/price.test.ts
import { join } from 'node:path'
import { isArray, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { PRICED } from './addenda.ts'
import { findHeld } from './held.ts'
import { MODEL, ORIGIN, ROOT, serveStore, stopStore } from './serve.ts'
import { OPTIONS, user } from './sets.ts'

// The priced trial's cap, past the cap it set for the supplement's rows.
const CAP = 3072

const LOG = join(ROOT, 'tmp', 'studies', 's1-sets', 'price.log')

async function read(path: string): Promise<unknown> {
	const response = await fetch(new URL(path, ORIGIN), { signal: AbortSignal.timeout(30_000) })
	return parseJSON(await response.text())
}

it('prices two thinking replies', { timeout: 290_000 }, async () => {
	expect(findHeld(ROOT, PRICED)).toEqual([])
	const began = performance.now()
	const daemon = await serveStore(LOG)
	try {
		console.log(JSON.stringify({ tags: await read('/api/tags'), cap: CAP }))
		for (const prompt of PRICED) {
			const started = performance.now()
			const response = await fetch(new URL('/api/chat', ORIGIN), {
				method: 'POST',
				body: JSON.stringify({
					model: MODEL,
					messages: [user(prompt)],
					think: true,
					stream: false,
					logprobs: true,
					options: { ...OPTIONS, num_predict: CAP },
				}),
				signal: AbortSignal.timeout(240_000),
			})
			const reply = parseJSON(await response.text())
			if (!isRecord(reply)) throw new Error(`No reply to ${prompt}`)
			const message = isRecord(reply.message) ? reply.message : {}
			const tokens = (isArray(reply.logprobs) ? reply.logprobs : [])
				.filter(isRecord)
				.map((entry) => (isString(entry.token) ? entry.token : ''))
			console.log(
				JSON.stringify({
					prompt,
					status: response.status,
					seconds: Math.round((performance.now() - started) / 100) / 10,
					load: reply.load_duration,
					read: reply.prompt_eval_count,
					readNanos: reply.prompt_eval_duration,
					eval: reply.eval_count,
					evalNanos: reply.eval_duration,
					reason: reply.done_reason,
					close: tokens.indexOf('</think>'),
					entries: tokens.length,
					thinking: isString(message.thinking) ? message.thinking.length : 0,
					head: isString(message.thinking) ? message.thinking.slice(0, 200) : null,
					tail: isString(message.thinking) ? message.thinking.slice(-300) : null,
					content: message.content,
					calls: message.tool_calls ?? null,
					error: reply.error,
				}),
			)
		}
		console.log(JSON.stringify({ placement: await read('/api/ps') }))
	} finally {
		await stopStore(daemon)
		console.log(
			JSON.stringify({ ticketSeconds: Math.round((performance.now() - began) / 100) / 10 }),
		)
	}
})
