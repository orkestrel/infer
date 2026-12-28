import type { BackboneInterface, GGUFHeader } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	computePieces,
	computeTopK,
	createBackbone,
	createThreadExecutor,
	digestBytes,
	readGGUF,
	SHA256_LIMIT,
	SHA256_PIECE,
} from '@src/core'
import { createFileSource, createNodeThreadHost } from '@src/server'
import { WORKSPACE_ROOT } from '../../setupServer.js'
import { STUDY_QWEN4B_FILE } from '../../setupStudy.js'

// These proofs read Ollama's `qwen3.5:4b-q4_K_M` blob, 2,648,593,216 bytes, saved git-ignored as
// tmp/ref/qwen35-4b/model.gguf and named by its SHA-256 in `STUDY_QWEN4B_FILE.blob`. The load is the
// readiness check: a missing or changed file fails `beforeAll` loudly. The file passes 2^31 bytes,
// so the load reads it through `FileSource` piece by piece and writes and digests each piece as
// `streamWeights` does. Each step's duration goes to standard output as one JSON line.
describe('createBackbone over a file past 2 GiB', () => {
	const read: {
		backbone?: BackboneInterface
		header?: GGUFHeader
		digests?: readonly [learn: string, node: string]
		size?: number
		seconds?: number
	} = {}

	beforeAll(async () => {
		const source = await createFileSource(
			join(WORKSPACE_ROOT, 'tmp', 'ref', 'qwen35-4b', 'model.gguf'),
		)
		read.header = await readGGUF(source)
		const bytes = await source.read(0, source.size)
		const learned = performance.now()
		const learn = await digestBytes(bytes)
		const hashed = performance.now()
		const node = computePieces(0, bytes.length, SHA256_PIECE)
			.reduce(
				(hash, [start, length]) => hash.update(bytes.subarray(start, start + length)),
				createHash('sha256'),
			)
			.digest('hex')
		console.log(
			JSON.stringify({
				step: 'digest',
				size: bytes.length,
				learn: (hashed - learned) / 1000,
				node: (performance.now() - hashed) / 1000,
			}),
		)
		read.digests = [learn, node]
		read.size = bytes.length
		const started = performance.now()
		read.backbone = await createBackbone(source, {
			executor: createThreadExecutor(createNodeThreadHost({ size: 15 })),
			strict: true,
			limit: 256,
		})
		read.seconds = (performance.now() - started) / 1000
		console.log(JSON.stringify({ step: 'load', size: source.size, seconds: read.seconds }))
	}, 240_000)

	afterAll(async () => {
		await read.backbone?.destroy()
	})

	it('reports the blob digest Ollama names the file by', () => {
		expect(requireValue(read.backbone, 'the backbone').digest).toBe(STUDY_QWEN4B_FILE.blob)
	})

	it('digests the file past SHA256_LIMIT bytes as node:crypto does', () => {
		expect(requireValue(read.size, 'the size')).toBeGreaterThan(SHA256_LIMIT)
		expect(read.digests).toStrictEqual([STUDY_QWEN4B_FILE.blob, STUDY_QWEN4B_FILE.blob])
	})

	it('reads the qwen35 architecture from the header', () => {
		const header = requireValue(read.header, 'the header')
		expect(header.metadata.get('general.architecture')).toStrictEqual({
			encoding: 'string',
			value: 'qwen35',
		})
		expect(requireValue(read.backbone, 'the backbone').architecture.family).toBe('qwen35')
	})

	it('predicts the next token of a short prompt', async () => {
		const backbone = requireValue(read.backbone, 'the backbone')
		const tokens = backbone.tokenizer.encode('The capital of France is')
		const started = performance.now()
		const [top] = computeTopK(await backbone.predict(tokens), 1)
		console.log(JSON.stringify({ step: 'predict', seconds: (performance.now() - started) / 1000 }))
		expect(backbone.tokenizer.decode([requireValue(top, 'the top pick')])).toContain('Paris')
	})
})
