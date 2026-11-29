// One arm of s1-attend's comparison: the tree it runs in encodes the images images.json holds on the
// real 0.8B projector, in each named mode, and writes one JSON file per image and mode: its tensor's
// digest, its time, its embedding's digest, and the embedding's bytes. It skips an image whose file
// exists, and starts no encode its predicted time would carry past the budget, so a run of several
// tickets resumes. The `tensor640` image is the 640 x 480 synthetic tensor of s1-encoder's probe.
// Environment: S1_ARM (the output folder name), S1_ROOT (the folder holding images.json and the
// arms), S1_MODES (strict,fast), S1_ONLY (image digests, comma separated; all when absent),
// S1_LIMIT (the encoder's token limit), S1_COST_STRICT and S1_COST_FAST (predicted ms at 300
// tokens), S1_BUDGET (ms).
// Run from the tree's root, through the execution lane:
//   node <node_modules>/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-attend/arms.test.ts
import type { ImageTensor } from '@src/core'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord, isString } from '@orkestrel/contract'
import { decodeBase64 } from '@orkestrel/codec'
import { expect, it } from 'vitest'
import { createEncoder, createThreadExecutor, decodeImage, prepareImage } from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'

const PROJECTOR = '<home>/WebstormProjects/learn/tmp/ref/qwen35/projector.gguf'

it('encodes the images of one arm', { timeout: 290_000 }, async () => {
	const started = performance.now()
	const arm = process.env.S1_ARM ?? ''
	const root = process.env.S1_ROOT ?? ''
	const modes = (process.env.S1_MODES ?? 'strict,fast').split(',')
	const only = process.env.S1_ONLY?.split(',')
	const limit = Number(process.env.S1_LIMIT ?? '300')
	const budget = Number(process.env.S1_BUDGET ?? '255000')
	const costs: Record<string, number> = {
		strict: Number(process.env.S1_COST_STRICT ?? '165000'),
		fast: Number(process.env.S1_COST_FAST ?? '100000'),
	}
	expect(arm).not.toBe('')
	const folder = join(root, 'arms', arm)
	mkdirSync(folder, { recursive: true })
	const parsed: unknown = JSON.parse(readFileSync(join(root, 'images.json'), 'utf8'))
	const listed = (isArray(parsed) ? parsed : []).filter(isRecord)
	const images = [
		...listed.map((entry) => ({
			image: String(entry.image),
			tokens: Number(entry.tokens),
			bytes: isString(entry.bytes) ? entry.bytes : '',
		})),
		{ image: 'tensor640', tokens: 300, bytes: '' },
	]
		.filter((entry) => (only === undefined ? entry.image !== 'tensor640' : only.includes(entry.image)))
		.filter((entry) => entry.tokens <= limit)
		.toSorted((a, b) => b.tokens - a.tokens)
	expect(images.length).toBeGreaterThan(0)
	const pending: string[] = []
	let done = 0
	for (const mode of modes) {
		const missing = images.filter((entry) => !existsSync(join(folder, `${entry.image}-${mode}.json`)))
		if (missing.length === 0) continue
		const encoder = await createEncoder(await createFileSource(PROJECTOR), {
			executor: createThreadExecutor(createNodeThreadHost()),
			strict: mode === 'strict',
			limit,
		})
		try {
			for (const entry of missing) {
				const predicted = (costs[mode] ?? 0) * (entry.tokens / 300) ** 1.6 + 500
				if (performance.now() - started + predicted > budget) {
					pending.push(`${entry.image}-${mode}`)
					continue
				}
				const bytes = decodeBase64(entry.bytes)
				const tensor: ImageTensor =
					entry.image === 'tensor640'
						? {
								grid: { width: 640, height: 480, columns: 20, rows: 15 },
								values: Float32Array.from(
									{ length: 3 * 640 * 480 },
									(_, at) => ((at * 37) % 255) / 127.5 - 1,
								),
							}
						: prepareImage(decodeImage(bytes ?? new Uint8Array(0)), encoder.projector)
				const began = performance.now()
				const embedding = await encoder.encode(tensor)
				const ms = performance.now() - began
				const target = join(folder, `${entry.image}-${mode}.json`)
				writeFileSync(
					`${target}.stage`,
					`${JSON.stringify({
						arm,
						image: entry.image,
						mode,
						tokens: tensor.grid.columns * tensor.grid.rows,
						input: createHash('sha256').update(new Uint8Array(tensor.values.slice().buffer)).digest('hex'),
						ms,
						finite: embedding.values.every(Number.isFinite),
						rows: embedding.values.length / encoder.projector.projection,
						digest: embedding.digest,
						values: Buffer.from(embedding.values.slice().buffer).toString('base64'),
					})}\n`,
				)
				renameSync(`${target}.stage`, target)
				done += 1
				console.log(
					JSON.stringify({ arm, image: entry.image, mode, tokens: entry.tokens, ms: Math.round(ms), digest: embedding.digest }),
				)
			}
		} finally {
			await encoder.destroy()
		}
	}
	console.log(JSON.stringify({ arm, done, pending, memory: process.memoryUsage().rss }))
})
