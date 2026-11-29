// Reads, before any set is authored, the one request the brief names (a chat request with tools and
// `logprobs`, for the tag tokens among its token texts) and prices the recording on inputs that no
// set holds. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-sets/read.test.ts
import { readFileSync } from 'node:fs'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { LOG, MODEL, ORIGIN, prepareStore, serveStore, stopStore } from './serve.ts'
import { encodePNG } from './png.ts'

const OPTIONS = {
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 64,
	presence_penalty: 0,
	seed: 0,
	num_batch: 512,
	num_ctx: 8192,
}

const TOOLS = [
	{
		type: 'function',
		function: {
			name: 'get_weather',
			description: 'Get the current weather in a city.',
			parameters: {
				type: 'object',
				required: ['city'],
				properties: { city: { type: 'string', description: 'The city name.' } },
			},
		},
	},
]

async function post(path: string, body: unknown): Promise<Record<string, unknown>> {
	const began = performance.now()
	const response = await fetch(new URL(path, ORIGIN), {
		method: 'POST',
		body: JSON.stringify(body),
		signal: AbortSignal.timeout(240_000),
	})
	const text = await response.text()
	const value = parseJSON(text)
	console.log(
		JSON.stringify({
			path,
			status: response.status,
			seconds: Math.round(performance.now() - began) / 1000,
		}),
	)
	if (!isRecord(value)) throw new Error(text.slice(0, 400))
	return value
}

function describeReply(reply: Record<string, unknown>) {
	const logprobs = isArray(reply.logprobs) ? reply.logprobs : []
	return JSON.stringify({
		prompt: reply.prompt_eval_count,
		eval: reply.eval_count,
		reason: reply.done_reason,
		message: reply.message,
		error: reply.error,
		entries: logprobs.length,
		tokens: logprobs.map((entry) => (isRecord(entry) ? entry.token : undefined)),
		bytes: logprobs.slice(0, 3),
	})
}

it('reads one chat request with tools and logprobs, and prices the recording', { timeout: 295_000 }, async () => {
	const began = performance.now()
	const models = await prepareStore()
	console.log(JSON.stringify({ models, flash: process.env.OLLAMA_FLASH_ATTENTION ?? null }))
	console.log(JSON.stringify({ preparedSeconds: Math.round(performance.now() - began) / 1000 }))
	const daemon = await serveStore()
	try {
		const question = [{ role: 'user', content: 'What is the weather in Paris? Use the tool.' }]
		const first = await post('/api/chat', {
			model: MODEL,
			messages: question,
			tools: TOOLS,
			stream: false,
			logprobs: true,
			options: { ...OPTIONS, num_predict: 200 },
		})
		console.log(describeReply(first))
		const second = await post('/api/chat', {
			model: MODEL,
			messages: question,
			tools: TOOLS,
			think: false,
			stream: false,
			logprobs: true,
			options: { ...OPTIONS, num_predict: 96 },
		})
		console.log(describeReply(second))
		const rendered = await post('/api/chat', {
			model: MODEL,
			messages: question,
			think: false,
			_debug_render_only: true,
			stream: false,
		})
		console.log(JSON.stringify(rendered))
		const placement = await fetch(new URL('/api/ps', ORIGIN))
		console.log(await placement.text())
		for (const [width, height, predict] of [
			[320, 224, 48],
			[1024, 768, 48],
			[2208, 1952, 48],
		] as const) {
			const image = encodePNG('field', width, height, 'rgb')
			const reply = await post('/api/generate', {
				model: MODEL,
				prompt: '<|im_start|>user\n[img-0]Name what you see.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
				images: [image.toString('base64')],
				raw: true,
				stream: false,
				logprobs: true,
				top_logprobs: 5,
				options: { ...OPTIONS, num_predict: predict },
			})
			const logprobs = isArray(reply.logprobs) ? reply.logprobs : []
			console.log(
				JSON.stringify({
					width,
					height,
					bytes: image.length,
					prompt: reply.prompt_eval_count,
					entries: logprobs.length,
					decisive: logprobs.filter((entry) => {
						const top = isRecord(entry) && isArray(entry.top_logprobs) ? entry.top_logprobs : []
						const [a, b] = top
						return (
							isRecord(a) &&
							isRecord(b) &&
							typeof a.logprob === 'number' &&
							typeof b.logprob === 'number' &&
							a.logprob - b.logprob >= 1
						)
					}).length,
					response: reply.response,
					error: reply.error,
				}),
			)
		}
		for (const draft of [2, 0]) {
			const reply = await post('/api/generate', {
				model: MODEL,
				prompt: 'The first ten counting numbers are 1, 2, 3,',
				raw: true,
				stream: false,
				logprobs: true,
				top_logprobs: 5,
				options: { ...OPTIONS, draft_num_predict: draft, num_predict: 64 },
			})
			console.log(describeReply(reply))
		}
	} finally {
		await stopStore(daemon)
	}
	const lines = readFileSync(LOG, 'utf8')
		.split(/\r?\n/)
		.filter((line) => /draft acceptance|flash.attn|flash_attn|n_batch|image decoded|encod/i.test(line))
	console.log(lines.slice(-60).join('\n'))
	console.log(JSON.stringify({ seconds: Math.round(performance.now() - began) / 1000 }))
	expect(lines.length).toBeGreaterThan(0)
})
