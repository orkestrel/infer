// Writes the inputs `scoreArms.ts` and `measureParity.ts` read, for runs that need no sealed or
// private material.
// `--shape scaled` writes a small llama base three ways (F32, Q8_0, Q4_K_M with a Q6_K tied head)
// from one set of seeded weights, a LoRA pack over the Q8_0 file, a four-row smoke suite that fills
// the 4K and 8K classes, a scoring manifest, and a reference export whose logits the F32 file gives
// on the Node kernel forward. That reference proves the harness end to end; it is no Colab export.
// `--shape bench` writes the 20-row shared-prefix benchmark suite and its manifest over a given base
// and packs, such as the Browser-1B synthetic files `tmp/step0-1b/synthesize.ts` writes.
//   node studies/prepareEvaluation.ts --shape scaled --out tmp/eval/scaled
//   node studies/prepareEvaluation.ts --shape bench --out tmp/eval/bench --model tmp/step0-1b/base.gguf \
//     --format Q4_K_M --pack agent=tmp/step0-1b/agent.gguf
import type {
	EvaluationArm,
	EvaluationManifest,
	EvaluationPack,
	ParityReference,
	ParityWindow,
} from './evaluation/types.ts'
import {
	ADAPTER_KEYS,
	createBackbone,
	createSerialExecutor,
	createTokenizer,
	digestBytes,
	MemorySource,
	readArchitecture,
	readGGUF,
	readGGUFHeader,
} from '@orkestrel/infer'
import { createFileSource } from '@orkestrel/infer/server'
import { mkdirSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { EVALUATION_SCHEMAS, FIXTURE_SCHEMA, FIXTURE_SHAPE } from './evaluation/constants.ts'
import {
	buildBenchRows,
	buildFixtureBase,
	buildFixturePack,
	buildTokenRun,
	readHeadFormat,
} from './evaluation/helpers.ts'
import { ParityReader } from './evaluation/readers/ParityReader.ts'
import { digestFile, readOptions } from './evaluation/server/helpers.ts'

/** Lists the four arms: the base and each pack, each raw and masked. */
function buildArms(labels: readonly string[]): readonly EvaluationArm[] {
	return [undefined, ...labels].flatMap((pack) =>
		[false, true].map((masked) => ({
			name: `${pack ?? 'base'}-${masked ? 'masked' : 'raw'}`,
			...(pack === undefined ? {} : { pack }),
			masked,
		})),
	)
}

/** Picks a window's exported positions: a run of 24 at its end and 24 spread before it. */
function buildPositions(length: number): readonly number[] {
	const spread = Array.from({ length: 24 }, (_, index) =>
		Math.floor(((index + 1) * (length - 32)) / 25),
	)
	const run = Array.from({ length: 24 }, (_, index) => length - 25 + index)
	return Array.from(new Set([...spread, ...run])).toSorted((left, right) => left - right)
}

/** Writes one JSONL suite and returns its digest. */
async function writeSuite(path: string, rows: readonly unknown[]): Promise<string> {
	writeFileSync(path, rows.map((row) => `${JSON.stringify(row)}\n`).join(''))
	return digestFile(path)
}

/** Writes the scaled fixture's files. */
async function writeScaled(out: string): Promise<unknown> {
	const { controls, vocabulary, context } = FIXTURE_SHAPE
	const f32 = buildFixtureBase('F32')
	const q8 = buildFixtureBase('Q8_0')
	const q4 = buildFixtureBase('Q4_K_M')
	const header = readGGUFHeader(q8)
	const architecture = readArchitecture(header.metadata)
	const digests = {
		f32: await digestBytes(f32),
		q8: await digestBytes(q8),
		q4: await digestBytes(q4),
	}
	const pack = buildFixturePack(architecture, digests.q8, 8, 404)
	writeFileSync(join(out, 'f32.gguf'), f32)
	writeFileSync(join(out, 'q8_0.gguf'), q8)
	writeFileSync(join(out, 'q4_k_m.gguf'), q4)
	writeFileSync(join(out, 'pack.gguf'), pack)
	const rows = buildBenchRows({ rows: 4, group: 2, tail: 64, limit: 16, controls, vocabulary }).map(
		(row) => ({ ...row, schema: FIXTURE_SCHEMA }),
	)
	const packs: readonly EvaluationPack[] = [
		{ label: 'pack', path: 'pack.gguf', sha256: await digestBytes(pack), base: digests.q8 },
	]
	const manifest: EvaluationManifest = {
		schema: EVALUATION_SCHEMAS.manifest,
		model: {
			name: 'scaled-q8_0',
			path: 'q8_0.gguf',
			sha256: digests.q8,
			context,
			format: 'Q8_0',
			head: readHeadFormat(header) ?? '',
		},
		packs,
		arms: buildArms(['pack']),
		suites: [
			{
				name: 'scaled-smoke',
				role: 'smoke',
				path: 'smoke.jsonl',
				sha256: await writeSuite(join(out, 'smoke.jsonl'), rows),
			},
		],
		limit: 16,
	}
	writeFileSync(join(out, 'manifest.json'), `${JSON.stringify(manifest, null, '\t')}\n`)
	const windows: readonly ParityWindow[] = [
		['target-4k', 'target', 4096, 4096],
		['general-4k', 'general', 4096, 3072],
		['target-8k', 'target', 8192, 8192],
		['general-8k', 'general', 8192, 6144],
	].flatMap(([id, stratum, window, length], index) =>
		typeof id === 'string' &&
		(stratum === 'target' || stratum === 'general') &&
		typeof window === 'number' &&
		typeof length === 'number'
			? [
					{
						id,
						stratum,
						context: window,
						tokens: buildTokenRun(7000 + index, length, controls, vocabulary),
						positions: buildPositions(length),
						bearing: buildPositions(length).map((_, place) => place % 4 !== 3),
					},
				]
			: [],
	)
	const backbone = await createBackbone(new MemorySource(f32), {
		executor: createSerialExecutor(),
		strict: true,
		limit: context,
	})
	const reader = new ParityReader(backbone)
	const pieces: Uint8Array[] = []
	const started = performance.now()
	for (const window of windows) {
		for (const row of await reader.read(window))
			pieces.push(new Uint8Array(Float32Array.from(row).buffer))
	}
	await backbone.destroy()
	const logits = new Uint8Array(pieces.reduce((sum, piece) => sum + piece.byteLength, 0))
	pieces.reduce((offset, piece) => {
		logits.set(piece, offset)
		return offset + piece.byteLength
	}, 0)
	writeFileSync(join(out, 'reference.f32'), logits)
	const reference: ParityReference = {
		schema: EVALUATION_SCHEMAS.reference,
		origin: 'scaled-fixture-node-kernel-f32',
		precision: 'F32',
		weights: digests.f32,
		vocabulary,
		candidates: [
			{ format: 'Q8_0', head: 'Q8_0', sha256: digests.q8 },
			{ format: 'Q4_K_M', head: 'Q6_K', sha256: digests.q4 },
		],
		windows,
		logits: { path: 'reference.f32', sha256: await digestBytes(logits) },
	}
	writeFileSync(join(out, 'reference.json'), `${JSON.stringify(reference)}\n`)
	return {
		out,
		digests,
		rows: rows.length,
		windows: windows.length,
		referenceMs: performance.now() - started,
	}
}

/** Writes the 20-row benchmark suite and its manifest over a given base and packs. */
async function writeBench(
	out: string,
	modelPath: string,
	format: 'Q8_0' | 'Q4_K_M',
	packPaths: ReadonlyArray<readonly [string, string]>,
): Promise<unknown> {
	const header = await readGGUF(await createFileSource(modelPath))
	const architecture = readArchitecture(header.metadata)
	const tokenizer = createTokenizer(header.metadata)
	const specials = tokenizer.specials
	const controls = Array.from({ length: architecture.vocabulary + 1 }, (_, id) => id).find(
		(id) => !specials.has(id),
	)
	const rows = buildBenchRows({
		rows: 20,
		group: 5,
		tail: 256,
		limit: 32,
		controls: controls ?? 0,
		vocabulary: architecture.vocabulary,
	}).map((row) => ({ ...row, schema: FIXTURE_SCHEMA }))
	const sha256 = await digestFile(modelPath)
	const packs: EvaluationPack[] = []
	for (const [label, path] of packPaths) {
		const base = (await readGGUF(await createFileSource(path))).metadata.get(
			ADAPTER_KEYS.base,
		)?.value
		packs.push({
			label,
			path,
			sha256: await digestFile(path),
			base: typeof base === 'string' ? base : '',
		})
	}
	const manifest: EvaluationManifest = {
		schema: EVALUATION_SCHEMAS.manifest,
		model: {
			name: 'browser-1b-synthetic',
			path: modelPath,
			sha256,
			context: 8192,
			format,
			head: readHeadFormat(header) ?? '',
		},
		packs,
		arms: buildArms(packs.map((pack) => pack.label)),
		suites: [
			{
				name: 'bench-20',
				role: 'smoke',
				path: 'bench.jsonl',
				sha256: await writeSuite(join(out, 'bench.jsonl'), rows),
			},
		],
		limit: 32,
	}
	writeFileSync(join(out, 'manifest.json'), `${JSON.stringify(manifest, null, '\t')}\n`)
	return { out, model: sha256, packs: packs.length, rows: rows.length }
}

const options = readOptions(process.argv.slice(2))
const shape = options.get('shape')
const out = resolve(options.get('out') ?? '')
if (options.get('out') === undefined) throw new Error('Pass --out.')
mkdirSync(out, { recursive: true })
if (shape === 'scaled') {
	console.log(JSON.stringify(await writeScaled(out)))
} else if (shape === 'bench') {
	const model = options.get('model')
	const format = options.get('format')
	if (model === undefined || (format !== 'Q8_0' && format !== 'Q4_K_M')) {
		throw new Error('Pass --model and --format Q8_0 or Q4_K_M.')
	}
	const packs = process.argv
		.slice(2)
		.flatMap((value, index, all) => (all[index - 1] === '--pack' ? [value] : []))
		.map((value): readonly [string, string] => {
			const [label = '', path = ''] = value.split('=')
			return [label, resolve(path)]
		})
	console.log(JSON.stringify(await writeBench(out, resolve(model), format, packs)))
} else {
	throw new Error(`The shape ${String(shape)} is not scaled or bench.`)
}
