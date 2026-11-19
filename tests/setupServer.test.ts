import { createScratch } from '@orkestrel/test/server'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import {
	digestFile,
	findMissingModelFiles,
	MODEL_DIGEST,
	MODEL_FILES,
	MODEL_ROOT,
	requireModel,
	WORKSPACE_ROOT,
} from './setupServer.js'

describe('setup server helpers', () => {
	const scratch = createScratch()

	afterAll(() => {
		scratch.destroy()
	})

	it('digests a file as lowercase SHA-256 hexadecimal', async () => {
		const path = join(scratch.path, 'abc.txt')
		writeFileSync(path, 'abc')
		expect(await digestFile(path)).toBe(
			'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
		)
	})

	it('names the missing model files and refuses a directory that lacks them', async () => {
		expect(findMissingModelFiles(scratch.path)).toStrictEqual(MODEL_FILES)
		await expect(requireModel(scratch.path)).rejects.toThrow('93efa2f')
	})

	it('refuses model files whose weights digest differs', async () => {
		for (const name of MODEL_FILES) writeFileSync(join(scratch.path, name), 'x')
		expect(findMissingModelFiles(scratch.path)).toStrictEqual([])
		await expect(requireModel(scratch.path)).rejects.toThrow(MODEL_DIGEST)
	})

	it('anchors the model directory under the workspace', () => {
		expect(MODEL_ROOT.startsWith(WORKSPACE_ROOT)).toBe(true)
		expect(MODEL_ROOT.endsWith(join('tmp', 'ref', 'smollm2-135m'))).toBe(true)
	})
})
