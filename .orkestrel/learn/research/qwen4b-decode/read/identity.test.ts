// The identity run before any block is read: both files' SHA-256 against the brief's, the probes that
// carry the committed rule against their committed copies, and the gate `s1-decode-ref` recorded.
// Writes tmp/probes/s1-decode-read/identity-4b.json before it asserts. Run from learn's root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --reporter=verbose --project probe tmp/probes/s1-decode-read/identity.test.ts
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { describe, expect, it } from 'vitest'
import {
	DECODE_COMMITTED,
	DECODE_FILES,
	DECODE_FOLDER,
	DECODE_IDENTITY,
	computeDecodeDigest,
	readDecodeStamp,
} from './book.js'

const PROBES = ['rule.ts', 'faults.ts', 'files.ts', 'blocks.ts']

describe('computeDecodeDigest', () => {
	it(
		'reads the digests the brief states and the committed probes',
		{ timeout: 280_000 },
		async () => {
			const file = {
				digest: await computeDecodeDigest(DECODE_FILES.file.path),
				stamp: readDecodeStamp(DECODE_FILES.file.path),
			}
			const reference = {
				digest: await computeDecodeDigest(DECODE_FILES.reference.path),
				stamp: readDecodeStamp(DECODE_FILES.reference.path),
			}
			const probes = await Promise.all(
				PROBES.map(async (name) => ({
					name,
					probe: await computeDecodeDigest(join(DECODE_FOLDER, name)),
					committed: await computeDecodeDigest(join(DECODE_COMMITTED, 'rule', name)),
				})),
			)
			const gate = parseJSON(readFileSync(join(DECODE_COMMITTED, 'gate.json'), 'utf8'))
			const record = { file, reference, probes, gate: isRecord(gate) && gate.passed === true }
			writeFileSync(DECODE_IDENTITY, `${JSON.stringify(record, undefined, '\t')}\n`)
			console.log(JSON.stringify(record))
			expect([file.digest, reference.digest]).toStrictEqual([
				DECODE_FILES.file.digest,
				DECODE_FILES.reference.digest,
			])
			expect(probes.filter((entry) => entry.probe !== entry.committed)).toStrictEqual([])
			expect(record.gate).toBe(true)
		},
	)
})
