// Checks, on a prompt no set holds, the premise the penalty set's decisive rule rests on: that
// Ollama's reported log-probabilities carry no presence penalty, while its pick does. The first
// position of two runs of one prompt, at presence_penalty 0 and 1.5, has the same candidates and
// prefix, so any difference in a listed log-probability would come from the penalty. Run from
// learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/penalty.test.ts
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { OPTIONS } from './sets.ts'
import { MODEL, ORIGIN, serveStore, stopStore } from './serve.ts'

async function read(penalty: number): Promise<readonly unknown[]> {
	const response = await fetch(new URL('/api/generate', ORIGIN), {
		method: 'POST',
		body: JSON.stringify({
			model: MODEL,
			prompt: 'red, blue, red, blue, red, blue,',
			raw: true,
			stream: false,
			logprobs: true,
			top_logprobs: 20,
			options: { ...OPTIONS, presence_penalty: penalty, num_predict: 8 },
		}),
		signal: AbortSignal.timeout(120_000),
	})
	const reply = parseJSON(await response.text())
	return isRecord(reply) && isArray(reply.logprobs) ? reply.logprobs : []
}

it('reads the first position’s log-probabilities with and without the penalty', { timeout: 200_000 }, async () => {
	const daemon = await serveStore()
	try {
		const plain = await read(0)
		const penalized = await read(1.5)
		console.log(
			JSON.stringify({
				plain: plain.map((entry) => (isRecord(entry) ? entry.token : undefined)),
				penalized: penalized.map((entry) => (isRecord(entry) ? entry.token : undefined)),
				firstPlain: isRecord(plain[0]) ? plain[0].top_logprobs : undefined,
				firstPenalized: isRecord(penalized[0]) ? penalized[0].top_logprobs : undefined,
			}),
		)
		expect(plain.length).toBeGreaterThan(0)
		expect(isRecord(penalized[0]) ? penalized[0].top_logprobs : undefined).toEqual(
			isRecord(plain[0]) ? plain[0].top_logprobs : null,
		)
	} finally {
		await stopStore(daemon)
	}
})
