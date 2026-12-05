import { isRecord } from '@orkestrel/contract'
import { MemorySource, readArchitecture, readGGUFHeader } from '@src/core'
import { createServer } from 'node:http'
import { describe, expect, it, onTestFinished } from 'vitest'
import { buildTinyBase } from './setup.js'
import {
	applyLlamaTemplate,
	buildLiveLoraGGUF,
	computeLogprobGap,
	computeLogSoftmax,
	readServerCompletion,
	reserveLoopbackPort,
	setLoraScale,
} from './setupLlamacpp.js'

describe('reserveLoopbackPort', () => {
	it('returns an ephemeral loopback port number', async () => {
		const port = await reserveLoopbackPort()
		expect(Number.isInteger(port)).toBe(true)
		expect(port).toBeGreaterThan(0)
	})
})

describe('computeLogSoftmax and computeLogprobGap', () => {
	it('computes normalized log-probabilities and measures discrepancies against logits', () => {
		const logits = Float32Array.of(0, Math.log(3))
		const map = computeLogSoftmax(logits)
		expect(map.get(0)).toBeCloseTo(-Math.log(4), 5)
		expect(map.get(1)).toBeCloseTo(Math.log(3 / 4), 5)
		const exact = computeLogprobGap(map, logits)
		expect(exact.compared).toBe(2)
		expect(exact.maxGap).toBeLessThan(1e-6)
		const shifted = computeLogprobGap(new Map([[1, 0]]), logits)
		expect(shifted.compared).toBe(1)
		expect(shifted.maxGap).toBeCloseTo(Math.log(4 / 3), 5)
	})
})

describe('buildLiveLoraGGUF', () => {
	it('serializes a deterministic rank-4 LoRA GGUF payload matching the target architecture', () => {
		const base = buildTinyBase()
		const architecture = readArchitecture(readGGUFHeader(base).metadata)
		const first = buildLiveLoraGGUF(architecture, [[0, 'attn_q']], 7, 0.05)
		const second = buildLiveLoraGGUF(architecture, [[0, 'attn_q']], 7, 0.05)
		expect(first).toStrictEqual(second)
		expect(new MemorySource(first).size).toBeGreaterThan(0)
	})
})

describe('llama-server HTTP client helpers', () => {
	it('posts /apply-template, /lora-adapters, and /completion payloads to a loopback fixture server', async () => {
		const seenPaths: string[] = []
		const server = createServer((request, response) => {
			const chunks: Buffer[] = []
			request.on('data', (chunk: Buffer) => chunks.push(chunk))
			request.on('end', () => {
				const raw = Buffer.concat(chunks).toString('utf8')
				const parsed: unknown = raw.length > 0 ? JSON.parse(raw) : {}
				seenPaths.push(request.url ?? '')
				response.setHeader('content-type', 'application/json')
				if (request.url === '/apply-template' && isRecord(parsed)) {
					response.end(JSON.stringify({ prompt: 'rendered-prompt' }))
					return
				}
				if (request.url === '/lora-adapters') {
					response.end(JSON.stringify({ ok: true }))
					return
				}
				if (request.url === '/completion') {
					response.end(
						JSON.stringify({
							completion_probabilities: [{ id: 3, top_logprobs: [{ id: 3, logprob: -0.25 }] }],
						}),
					)
					return
				}
				response.statusCode = 404
				response.end('{}')
			})
		})
		await new Promise<void>((resolve, reject) => {
			server.once('error', reject)
			server.listen(0, '127.0.0.1', () => resolve())
		})
		onTestFinished(
			() =>
				new Promise<void>((resolve, reject) => {
					server.close((error) => (error === undefined ? resolve() : reject(error)))
				}),
		)
		const address = server.address()
		if (!isRecord(address) || typeof address['port'] !== 'number') {
			throw new Error('Missing bound HTTP server port')
		}
		const url = `http://127.0.0.1:${address['port']}`
		const prompt = await applyLlamaTemplate(url, [{ id: 'm1', role: 'user', content: 'hi' }], {
			addGenerationPrompt: true,
		})
		expect(prompt).toBe('rendered-prompt')
		await setLoraScale(url, 0.5)
		const completion = await readServerCompletion(url, [1, 2])
		expect(completion.token).toBe(3)
		expect(completion.logprobs.get(3)).toBe(-0.25)
		expect(seenPaths).toStrictEqual(['/apply-template', '/lora-adapters', '/completion'])
	})
})
