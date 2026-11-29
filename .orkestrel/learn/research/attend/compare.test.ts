// Reads two arms of s1-attend's comparison and writes each image's relative L2 distance, per mode,
// and whether the bits match. `spread` reads the base arm's strict embeddings against its fast ones;
// `arms` reads the candidate against the base, mode for mode; `control` reads the window-fault arm
// against the base. Every image images.json lists within the limit must have both files, every
// reading must be finite, and both arms must have read one input tensor.
// Environment: S1_ROOT, S1_COMPARE (spread, arms, or control), S1_MODES, S1_LIMIT.
// Run from the worktree's root, through the execution lane:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-attend/compare.test.ts
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord } from '@orkestrel/contract'
import { expect, it } from 'vitest'
import { computeRelativeError, matchesBits } from '../../../tests/setup.js'

function readArm(path: string): { readonly input: string; readonly values: Float32Array } {
	const parsed: unknown = JSON.parse(readFileSync(path, 'utf8'))
	if (!isRecord(parsed) || typeof parsed.values !== 'string' || typeof parsed.input !== 'string') {
		throw new Error(`${path} holds no arm reading`)
	}
	const bytes = Uint8Array.from(Buffer.from(parsed.values, 'base64'))
	return { input: parsed.input, values: new Float32Array(bytes.buffer) }
}

it('compares two arms', { timeout: 120_000 }, () => {
	const root = process.env.S1_ROOT ?? ''
	const compare = process.env.S1_COMPARE ?? ''
	const modes = (process.env.S1_MODES ?? 'strict,fast').split(',')
	const limit = Number(process.env.S1_LIMIT ?? '300')
	const listed: unknown = JSON.parse(readFileSync(join(root, 'images.json'), 'utf8'))
	const only = process.env.S1_ONLY
	const images =
		only === undefined
			? (isArray(listed) ? listed : [])
					.filter(isRecord)
					.filter((entry) => Number(entry.tokens) <= limit)
					.map((entry) => ({ image: String(entry.image), tokens: Number(entry.tokens) }))
			: only.split(',').map((image) => ({ image, tokens: 300 }))
	expect(images.length).toBeGreaterThan(0)
	const pairs =
		compare === 'spread'
			? images.map((entry) => ({ ...entry, mode: 'strict-fast', left: `base/${entry.image}-strict`, right: `base/${entry.image}-fast` }))
			: images.flatMap((entry) =>
					modes.map((mode) => ({
						...entry,
						mode,
						left: `base/${entry.image}-${mode}`,
						right: `${compare === 'control' ? 'control' : 'candidate'}/${entry.image}-${mode}`,
					})),
				)
	const readings = pairs.map(({ image, tokens, mode, left, right }) => {
		const first = readArm(join(root, 'arms', `${left}.json`))
		const second = readArm(join(root, 'arms', `${right}.json`))
		if (first.input !== second.input) throw new Error(`${image} ${mode} read two inputs`)
		if (first.values.length === 0 || first.values.length !== second.values.length) {
			throw new Error(`${image} ${mode} holds ${first.values.length} and ${second.values.length} values`)
		}
		return {
			image,
			tokens,
			mode,
			error: computeRelativeError(first.values, second.values),
			bits: matchesBits(first.values, second.values),
		}
	})
	const errors = readings.map((reading) => reading.error)
	const summary = {
		compare,
		count: readings.length,
		least: Math.min(...errors),
		largest: Math.max(...errors),
		identical: readings.filter((reading) => reading.bits).length,
	}
	writeFileSync(
		join(root, `compare-${compare}${only === undefined ? '' : `-${only}`}.json`),
		`${JSON.stringify({ summary, readings }, null, '\t')}\n`,
	)
	for (const reading of readings) console.log(JSON.stringify(reading))
	console.log(JSON.stringify(summary))
	expect(errors.every(Number.isFinite)).toBe(true)
})
