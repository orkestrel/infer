// Pins both merged and formatted rows files in tests/setupStudy.ts, by exact digest: each pin of brief 3
// becomes the file's SHA-256, and a file whose digest equals its pin keeps it. It refuses a setup file
// that does not hold a pin exactly once, and writes nothing then. It reads no pick, token, or reply.
// Run from learn's root: node tmp/probes/s1-image-read/pins.ts
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const PATH = join('tests', 'setupStudy.ts')

const PINS = [
	{
		file: 'imagesRows.json',
		before: 'e73cce6cbbc220fedef1b35b12c2de11d99042c2f32c76953587cc040c2702e4',
	},
	{
		file: 'jpegRows.json',
		before: 'd4ee5d36a5150d6750fc8b145761cd4170437a7ecc304dd9abea5889be341b9c',
	},
]

function hash(bytes: string | Uint8Array): string {
	return createHash('sha256').update(bytes).digest('hex')
}

const readings = PINS.map((pin) => ({
	...pin,
	after: hash(readFileSync(join('tests', 'service', 'fixtures', pin.file))),
}))
const text = readFileSync(PATH, 'utf8')
const next = readings.reduce((held, reading) => {
	const pieces = held.split(reading.before)
	if (pieces.length !== 2)
		throw new Error(`The pin of ${reading.file} occurs ${pieces.length - 1} times`)
	return pieces.join(reading.after)
}, text)
if (next !== text) writeFileSync(PATH, next)
console.log(
	JSON.stringify({
		rows: readings.map((reading) => ({ ...reading, moved: reading.after !== reading.before })),
		setup: { before: hash(text), after: hash(next) },
	}),
)
