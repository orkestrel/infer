// Records Ollama's raw greedy replies with their log-probabilities for the tiny files or the real file,
// on one dedicated CPU daemon started and stopped by `StudyGenerationDaemon`, its log kept through
// serve.ts. Writes records/<file>.json and logs/<set>.log in this folder. Run from learn's root:
//   ORACLE_SET=tiny STUDY_OLLAMA=<ollama.exe> node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-oracle/record.test.ts
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isArray, isNumber, isRecord } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { StudyGenerationDaemon } from '../../../studies/generation/daemons/StudyGenerationDaemon.ts'
import { REAL_PROMPTS, TINY_PROMPTS, TOKENIZER_TEXTS } from './prompts.ts'
import { TINY_FILES } from './tiny.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = join(HERE, '..', '..', '..')
const SET = process.env.ORACLE_SET ?? ''
const ONLY = process.env.ORACLE_ONLY ?? ''
const PORT = 11447
const ORIGIN = `http://127.0.0.1:${PORT}`
const OPTIONS = {
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 0,
	seed: 0,
	num_ctx: 1024,
}
const SOURCES =
	SET === 'real' || SET === 'texts'
		? [{ name: SET, file: join(ROOT, 'tmp', 'ref', 'qwen35', 'model.gguf') }]
		: TINY_FILES.map((options) => ({
				name: options.name,
				file: join(HERE, 'files', `${options.name}.gguf`),
			})).filter((source) => ONLY === '' || ONLY.split(',').includes(source.name))
const PROMPTS = { real: REAL_PROMPTS, tiny: TINY_PROMPTS, texts: [] }[SET] ?? []
const TEXTS = SET === 'texts' ? TOKENIZER_TEXTS : []
const PREDICT = SET === 'real' ? 32 : 64

function readFree(): Promise<boolean> {
	return new Promise((done) => {
		const server = createServer()
		server.once('error', () => done(false))
		server.listen(PORT, '127.0.0.1', () => server.close(() => done(true)))
	})
}

async function request(path: string, body: unknown, origin = ORIGIN): Promise<unknown> {
	const response = await fetch(new URL(path, origin), {
		method: 'POST',
		headers: { 'content-type': 'application/json' },
		body: JSON.stringify(body),
		signal: AbortSignal.timeout(600_000),
	})
	const text = await response.text()
	if (!response.ok) return { status: response.status, text: text.slice(0, 400) }
	return JSON.parse(text)
}

// Asks the runner Ollama started for a text's ids, through the port its log names.
async function tokenize(text: string, log: string): Promise<unknown> {
	const port = [...log.matchAll(/--port[ "=]+(\d+)/g)].at(-1)?.[1]
	if (port === undefined) return 'no runner port in the log'
	try {
		return await request(
			'/tokenize',
			{ content: text, add_special: true, parse_special: true },
			`http://127.0.0.1:${port}`,
		)
	} catch (error) {
		return String(error)
	}
}

it('records the replies', { timeout: 3_000_000 }, async () => {
	expect(['tiny', 'real', 'texts']).toContain(SET)
	const executable = process.env.STUDY_OLLAMA ?? ''
	expect(existsSync(executable)).toBe(true)
	expect(await readFree()).toBe(true)
	for (const folder of ['records', 'logs']) mkdirSync(join(HERE, folder), { recursive: true })
	const path = join(HERE, 'logs', `${[SET, ...ONLY.split(',')].filter(Boolean).join('-')}.log`)
	rmSync(path, { force: true })
	const daemon = new StudyGenerationDaemon({
		executable: process.execPath,
		arguments: [join(HERE, 'serve.ts'), executable, path],
		url: ORIGIN,
		store: join(HERE, 'store', SET),
		workspace: ROOT,
	})
	const failures: string[] = []
	for (const source of SOURCES) {
		const model = `oracle-${source.name}:latest`
		try {
			const [prepared] = await daemon.prepare([{ name: model, file: source.file }])
			if (prepared === undefined) throw new Error('nothing was prepared')
			await daemon.start([{ name: model, digest: prepared.digest }])
			const rows: unknown[] = []
			for (const prompt of PROMPTS) {
				const reply = await request('/api/generate', {
					model,
					prompt,
					raw: true,
					stream: false,
					logprobs: true,
					top_logprobs: 20,
					options: { ...OPTIONS, num_predict: PREDICT },
				})
				const contextual = await request('/api/generate', {
					model,
					prompt,
					stream: false,
					options: { ...OPTIONS, num_predict: 1 },
				})
				const context = isRecord(contextual) ? contextual.context : undefined
				rows.push({
					prompt,
					reply,
					context: isArray(context) ? context.filter(isNumber) : undefined,
					tokenized: await tokenize(prompt, readFileSync(path, 'utf8')),
				})
			}
			for (const prompt of TEXTS)
				rows.push({ prompt, tokenized: await tokenize(prompt, readFileSync(path, 'utf8')) })
			writeFileSync(
				join(HERE, 'records', `${source.name}.json`),
				JSON.stringify({ blob: prepared.blob, model, rows }),
			)
		} catch (error) {
			failures.push(`${source.name}: ${String(error)}`)
		} finally {
			await daemon.stop()
		}
	}
	expect(await readFree()).toBe(true)
	expect(failures).toEqual([])
})
