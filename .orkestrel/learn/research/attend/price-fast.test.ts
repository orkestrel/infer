// s1-attend's pricing reading of one block's attention in the fast mode, the twin of price.test.ts:
// a ThreadExecutor with the fast compiled kernel over a vision memory laid out for the 0.8B
// projector at 4,080 tokens, its fused rows filled from the same deterministic sequence, timing one
// `attend` pass at 1,200 patches (the 640 x 480 grid) and then at 16,320 patches (the large image).
// Each reading is written to price-fast.json as it lands, with the host's free memory, the
// process's CPU time, and the count of console hosts, so a capped ticket keeps the first.
// Run from the worktree's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-attend/price-fast.test.ts
import { execFileSync } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import { availableParallelism, freemem, totalmem } from 'node:os'
import { requireValue } from '@orkestrel/test'
import { expect, it } from 'vitest'
import {
	compileKernel,
	computeVisionLayout,
	createThreadExecutor,
	MEMORY_PAGE,
	readGGUF,
	readProjector,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'

const PROJECTOR = '<home>/WebstormProjects/learn/tmp/ref/qwen35/projector.gguf'

function countConsoles(): number {
	return execFileSync('tasklist', ['/FI', 'IMAGENAME eq conhost.exe', '/FO', 'CSV', '/NH'])
		.toString('utf8')
		.split(/\r\n|\n/)
		.filter((line) => line.startsWith('"conhost.exe"')).length
}

it("times one block's fast attention pass at 1,200 and 16,320 patches", { timeout: 290_000 }, async () => {
	const header = await readGGUF(await createFileSource(PROJECTOR))
	const projector = readProjector(header.metadata)
	const limit = 4080
	const layout = computeVisionLayout(projector, limit)
	const pages = Math.ceil(layout.weights / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
	const module = requireValue(compileKernel(false, true), 'the fast shared module')
	const host = createNodeThreadHost()
	const executor = createThreadExecutor(host)
	await executor.start({ memory, module, strict: false, projector, limit })
	const readings: Record<string, unknown> = {
		mode: 'fast',
		node: process.version,
		workers: host.size,
		parallelism: availableParallelism(),
		pages,
		dimension: projector.dimension,
		heads: projector.heads,
		total: totalmem(),
	}
	try {
		for (const patches of [1200, 16_320]) {
			const view = new Float32Array(memory.buffer)
			for (let index = 0; index < patches * 3 * projector.dimension; index += 1) {
				view[layout.projected + index] = Math.sin(index * 0.7) / 2
			}
			const consoles = countConsoles()
			const free = freemem()
			const usage = process.cpuUsage()
			const began = performance.now()
			executor.attend({ patches })
			const ms = performance.now() - began
			const spent = process.cpuUsage(usage)
			const output = new Float32Array(memory.buffer, layout.attended * 4, patches * projector.dimension)
			readings[`attend-${patches}`] = {
				ms,
				finite: output.every(Number.isFinite),
				cpu: (spent.user + spent.system) / 1000,
				free: [free, freemem()],
				consoles: [consoles, countConsoles()],
				resident: process.memoryUsage().rss,
			}
			writeFileSync('tmp/probes/s1-attend/price-fast.json', `${JSON.stringify(readings, null, '\t')}\n`)
			console.log(JSON.stringify({ patches, ...Object(readings[`attend-${patches}`]) }))
		}
	} finally {
		await executor.destroy()
	}
	expect(readings['attend-16320']).toBeDefined()
})
