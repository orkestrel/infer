import { createScratch } from '@orkestrel/test/server'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import {
	decodeLabelledRow,
	digestFile,
	E1_ROOT,
	findMissingModelFiles,
	MODEL_DIGEST,
	MODEL_FILES,
	MODEL_ROOT,
	PROBE_FEATURES_PATH,
	PROBE_HEADS_PATH,
	PROBE_INDEX_PATH,
	PROBE_RESULT_PATH,
	readLabelledRows,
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

	it('decodes an E1 row into the state the probes embedded', () => {
		expect(
			decodeLabelledRow('{"id":"a1","speaker":"agent","message":"Done.","label":"fact"}'),
		).toStrictEqual({ id: 'a1', state: 'assistant: Done.', label: 'fact' })
		expect(
			decodeLabelledRow('{"id":"b2","speaker":"customer","message":"Hi","label":"chatter"}'),
		).toStrictEqual({ id: 'b2', state: 'user: Hi', label: 'chatter' })
		expect(() => decodeLabelledRow('{"id":"c3","speaker":"customer"}')).toThrow('lacks')
		expect(() => decodeLabelledRow('[1]')).toThrow('not a JSON record')
	})

	it('reads the labelled rows of an E1 folder in file order', async () => {
		writeFileSync(
			join(scratch.path, 'train-labeled.jsonl'),
			'{"id":"a","speaker":"customer","message":"one","label":"fact"}\r\n\n',
		)
		writeFileSync(
			join(scratch.path, 'calibration-labeled.jsonl'),
			'{"id":"b","speaker":"agent","message":"two","label":"rule"}\n',
		)
		expect((await readLabelledRows(scratch.path)).map((row) => row.id)).toStrictEqual(['a', 'b'])
	})

	it('anchors the probe outputs under the workspace and the E1 rows in the agent checkout beside it', () => {
		for (const path of [
			PROBE_HEADS_PATH,
			PROBE_RESULT_PATH,
			PROBE_FEATURES_PATH,
			PROBE_INDEX_PATH,
		]) {
			expect(path.startsWith(join(WORKSPACE_ROOT, 'tmp', 'probes'))).toBe(true)
		}
		expect(E1_ROOT.endsWith(join('agent', 'tmp', 'thresholds', 'e1'))).toBe(true)
	})
})
