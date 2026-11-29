// s1-attend's pricing reading of one block's attention in the strict mode: a ThreadExecutor with the
// compiled kernel over a vision memory laid out for the 0.8B projector at 4,080 tokens, its fused
// rows filled from a deterministic sequence, timing one `attend` pass at 1,200 patches (the 640 x 480
// grid) and then at 16,320 patches (the large image). Each reading is written as it lands, so a
// capped ticket keeps the first.
// Run from the worktree's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-attend/price.test.ts
import { availableParallelism } from 'node:os'
import { writeFileSync } from 'node:fs'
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

it("times one block's strict attention pass at 1,200 and 16,320 patches", { timeout: 290_000 }, async () => {
	const header = await readGGUF(await createFileSource(PROJECTOR))
	const projector = readProjector(header.metadata)
	const limit = 4080
	const layout = computeVisionLayout(projector, limit)
	const pages = Math.ceil(layout.weights / MEMORY_PAGE)
	const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true })
	const module = requireValue(compileKernel(true, true), 'the strict shared module')
	const host = createNodeThreadHost()
	const executor = createThreadExecutor(host)
	await executor.start({ memory, module, strict: true, projector, limit })
	const readings: Record<string, unknown> = {
		workers: host.size,
		parallelism: availableParallelism(),
		pages,
		dimension: projector.dimension,
		heads: projector.heads,
	}
	try {
		for (const patches of [1200, 16_320]) {
			const view = new Float32Array(memory.buffer)
			for (let index = 0; index < patches * 3 * projector.dimension; index += 1) {
				view[layout.projected + index] = Math.sin(index * 0.7) / 2
			}
			const began = performance.now()
			executor.attend({ patches })
			const ms = performance.now() - began
			const output = new Float32Array(memory.buffer, layout.attended * 4, patches * projector.dimension)
			readings[`attend-${patches}`] = { ms, finite: output.every(Number.isFinite) }
			readings.memory = process.memoryUsage().rss
			writeFileSync('tmp/probes/s1-attend/price.json', `${JSON.stringify(readings, null, '\t')}\n`)
			console.log(JSON.stringify({ patches, ms: Math.round(ms), workers: host.size }))
		}
	} finally {
		await executor.destroy()
	}
	expect(readings['attend-16320']).toBeDefined()
})
