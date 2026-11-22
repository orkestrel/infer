// An Ollama protocol fixture the dedicated-daemon proofs start as their daemon's executable entry.
// Node runs it on its own as a child process, so it imports only installed packages and `node:`
// modules. Usage: node ollama.ts <port> <mode> <model> <digest>. It listens on 127.0.0.1:<port>,
// announces that listener on stderr as `ollama serve` does, and answers through the installed
// `buildOllamaAnswer`, except where the mode plants a fault: `vram` reports the model in video
// memory on /api/ps, `warm` refuses /api/generate, and `create` refuses /api/create. Any other mode
// answers every request as a daemon that holds the model on the CPU alone.
import { buildOllamaAnswer } from '@orkestrel/ollama/server'
import { createServer } from 'node:http'

const [port = '0', mode = 'ok', name = 'model', digest = 'a'.repeat(64)] = process.argv.slice(2)

createServer((request, response) => {
	const chunks: Buffer[] = []
	request.on('data', (chunk: Buffer) => chunks.push(chunk))
	request.on('end', () => {
		const path = new URL(request.url ?? '/', 'http://127.0.0.1').pathname
		const answer =
			path === '/api/ps'
				? Response.json({ models: [{ name, size_vram: mode === 'vram' ? 512 : 0 }] })
				: (path === '/api/generate' && mode === 'warm') ||
					  (path === '/api/create' && mode === 'create')
					? new Response('planted refusal', { status: 500 })
					: path === '/api/generate'
						? Response.json({
								model: name,
								response: '',
								done: true,
								done_reason: 'length',
								prompt_eval_count: 1,
								eval_count: 1,
							})
						: path.startsWith('/api/blobs/')
							? new Response(null, { status: 201 })
							: path === '/api/create'
								? Response.json({ status: 'success' })
								: buildOllamaAnswer(
										{
											method: request.method ?? 'GET',
											path,
											headers: {},
											body: Buffer.concat(chunks).toString('utf8'),
										},
										{ models: [{ name, digest }], version: '0.40.16', context: 2048 },
									)
		void answer.arrayBuffer().then((body) => {
			response.writeHead(answer.status, { 'content-type': 'application/json' })
			response.end(Buffer.from(body))
		})
	})
}).listen(Number(port), '127.0.0.1', () =>
	process.stderr.write(`Listening on 127.0.0.1:${port} (version 0.40.16)\n`),
)
