// Reads each encode in the routed cache: whether every element is finite, and whether the bytes'
// SHA-256 equals the digest beside them. The strict long ticket's encode is read by it. Its control: a
// copy of the first encode with one NaN planted must read non-finite and differ from the digest. It
// exits 1 when an encode fails either reading, when the cache holds none, or when the control passes.
// Run from learn's root: node tmp/probes/s1-image-read/finite.ts
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import { join } from 'node:path'

const FOLDER = join('tmp', 'studies', 's1-image-read', 'routed', 'encodes')

function read(values: Float32Array, digest: string) {
	return {
		elements: values.length,
		finite: values.every((value) => Number.isFinite(value)),
		held: createHash('sha256').update(new Uint8Array(values.buffer)).digest('hex') === digest,
	}
}

const encodes = readdirSync(FOLDER)
	.filter((name) => name.endsWith('.json'))
	.toSorted()
	.map((name) => {
		const meta: unknown = JSON.parse(readFileSync(join(FOLDER, name), 'utf8'))
		if (typeof meta !== 'object' || meta === null || !('digest' in meta))
			throw new Error(`${name} holds no digest`)
		const bytes = Uint8Array.from(readFileSync(join(FOLDER, name.replace(/\.json$/, '.bin'))))
		return { key: name.slice(0, 12), digest: String(meta.digest), values: new Float32Array(bytes.buffer) }
	})
const readings = encodes.map((encode) => ({ key: encode.key, ...read(encode.values, encode.digest) }))
const [first] = encodes
if (first === undefined) throw new Error('The routed cache holds no encode')
const planted = Float32Array.from(first.values)
planted[7] = Number.NaN
const control = read(planted, first.digest)
const failed = readings.filter((reading) => !reading.finite || !reading.held)
console.log(
	JSON.stringify({
		encodes: readings.length,
		failed,
		large: readings.filter((reading) => reading.key === '8aa573632d3f'),
		control,
	}),
)
if (failed.length > 0 || control.finite || control.held) process.exitCode = 1
