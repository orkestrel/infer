// Fetches the public JPEG test images into tests/fixtures/jpeg/ and writes their manifest, or, with
// --verify, rereads the fixtures and checks each against the manifest's SHA-256 without a request.
// Usage: node tmp/probes/s1-jpeg/fetch.ts [--verify]
// Exit codes: 0 every file fetched or verified; 1 a request failed or a digest differs.
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const GO = 'https://raw.githubusercontent.com/golang/go/go1.23.0/src/image/testdata/'
const TURBO = 'https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/3.0.4/testimages/'
const GO_LICENCE = 'BSD-3-Clause, the Go project licence: https://github.com/golang/go/blob/go1.23.0/LICENSE'
const TURBO_LICENCE =
	'IJG License and BSD-3-Clause, the libjpeg-turbo licences: https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.0.4/LICENSE.md'

const RS = 'https://raw.githubusercontent.com/image-rs/jpeg-decoder/v0.3.1/tests/reftest/images/'
const RS_LICENCE =
	'MIT OR Apache-2.0, the jpeg-decoder licences: https://github.com/image-rs/jpeg-decoder/blob/v0.3.1/LICENSE-MIT'

const FIXTURES = [
	['baseline.jpg', GO + 'video-001.jpeg', GO_LICENCE, 'baseline, three components, 4:4:4'],
	['baseline444.jpg', GO + 'video-001.q50.444.jpeg', GO_LICENCE, 'baseline, three components, 4:4:4, quality 50'],
	['baseline422.jpg', GO + 'video-001.q50.422.jpeg', GO_LICENCE, 'baseline, three components, 4:2:2'],
	['baseline420.jpg', GO + 'video-001.q50.420.jpeg', GO_LICENCE, 'baseline, three components, 4:2:0'],
	['baseline440.jpg', GO + 'video-001.q50.440.jpeg', GO_LICENCE, 'baseline, three components, 4:4:0'],
	['baseline411.jpg', GO + 'video-001.q50.411.jpeg', GO_LICENCE, 'baseline, three components, 4:1:1'],
	['baseline410.jpg', GO + 'video-001.q50.410.jpeg', GO_LICENCE, 'baseline, three components, 4:1:0'],
	['baseline221212.jpg', GO + 'video-001.221212.jpeg', GO_LICENCE, 'baseline, factors 2x2, 1x2, and 1x2'],
	['progressive.jpg', GO + 'video-001.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline.jpg'],
	['progressive444.jpg', GO + 'video-001.q50.444.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline444.jpg'],
	['progressive422.jpg', GO + 'video-001.q50.422.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline422.jpg'],
	['progressive420.jpg', GO + 'video-001.q50.420.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline420.jpg'],
	['progressive440.jpg', GO + 'video-001.q50.440.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline440.jpg'],
	['progressive411.jpg', GO + 'video-001.q50.411.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline411.jpg'],
	['progressive410.jpg', GO + 'video-001.q50.410.progressive.jpeg', GO_LICENCE, 'progressive twin of baseline410.jpg'],
	['interleaved.jpg', GO + 'video-001.separate.dc.progression.jpeg', GO_LICENCE, 'progressive, 4:2:0, interleaved DC scans'],
	['separate.jpg', GO + 'video-001.separate.dc.progression.progressive.jpeg', GO_LICENCE, 'progressive twin of interleaved.jpg, one DC scan per component'],
	['gray.jpg', GO + 'video-005.gray.jpeg', GO_LICENCE, 'baseline, one component'],
	['grayQuality.jpg', GO + 'video-005.gray.q50.jpeg', GO_LICENCE, 'baseline, one component, quality 50'],
	['grayProgressive.jpg', GO + 'video-005.gray.q50.progressive.jpeg', GO_LICENCE, 'progressive twin of grayQuality.jpg'],
	['grayBlocks.jpg', GO + 'video-005.gray.q50.2x2.jpeg', GO_LICENCE, 'baseline, one component with factors 2x2'],
	['grayBlocksProgressive.jpg', GO + 'video-005.gray.q50.2x2.progressive.jpeg', GO_LICENCE, 'progressive twin of grayBlocks.jpg'],
	['restart.jpg', RS + 'restarts.jpg', RS_LICENCE, 'restart markers'],
	['rgb.jpg', RS + 'rgb.jpg', RS_LICENCE, 'three components stored as red, green, and blue'],
	['original.jpg', TURBO + 'testorig.jpg', TURBO_LICENCE, "baseline, three components, 4:2:0, 227 by 149, from libjpeg's test set"],
	['cmyk.jpg', GO + 'video-001.cmyk.jpeg', GO_LICENCE, 'four components, CMYK under an Adobe transform of 0'],
	['precision.jpg', TURBO + 'testorig12.jpg', TURBO_LICENCE, '12-bit samples, refused'],
	['arithmetic.jpg', TURBO + 'testimgari.jpg', TURBO_LICENCE, 'arithmetic coding, refused'],
	['cmykFirst.jpg', RS + 'mozilla/jpg-cmyk-1.jpg', RS_LICENCE, 'four components, CMYK under an Adobe transform of 0'],
	['cmykSecond.jpg', RS + 'mozilla/jpg-cmyk-2.jpg', RS_LICENCE, 'four components, CMYK under an Adobe transform of 0'],
] as const

// The reference decodes stay under tmp/ for the observation alone.
const REFERENCES = [
	['video001.png', GO + 'video-001.png'],
	['video005.png', GO + 'video-005.gray.png'],
	['restarts.png', RS + 'restarts.png'],
	['rgb.png', RS + 'rgb.png'],
] as const

// Brief 2's four-component candidates, at paths the same sources may hold; --add keeps those that
// arrive and reports the rest, and appends rows to the manifest without touching its other rows.
// Its run on 2026-11-29 (ticket s1-jpeg-24) brought jpg-cmyk-1 and jpg-cmyk-2, now in FIXTURES;
// jpg-ycck.jpg and jpg-ycck.png answered 404.
const CANDIDATES = [
	['ycck.jpg', RS + 'mozilla/jpg-ycck.jpg', RS_LICENCE, 'four components, Mozilla YCCK test'],
] as const
const CANDIDATE_REFERENCES = [
	['cmyk.png', GO + 'video-001.cmyk.png'],
	['cmykFirst.png', RS + 'mozilla/jpg-cmyk-1.png'],
	['cmykSecond.png', RS + 'mozilla/jpg-cmyk-2.png'],
	['ycck.png', RS + 'mozilla/jpg-ycck.png'],
] as const

const root = 'tests/fixtures/jpeg'
const verify = process.argv.includes('--verify')
const add = process.argv.includes('--add')

if (add) {
	mkdirSync('tmp/probes/s1-jpeg/reference', { recursive: true })
	const path = join(root, 'manifest.json')
	const manifest = JSON.parse(readFileSync(path, 'utf8')) as { files: Record<string, unknown>[] }
	const results = await Promise.all(
		CANDIDATES.map(async ([file, url, licence, variant]) => {
			const response = await fetch(url)
			if (!response.ok) return { file, url, failed: response.status }
			const bytes = new Uint8Array(await response.arrayBuffer())
			writeFileSync(join(root, file), bytes)
			const sha256 = createHash('sha256').update(bytes).digest('hex')
			return { file, url, licence, variant, bytes: bytes.length, sha256 }
		}),
	)
	const references = await Promise.all(
		CANDIDATE_REFERENCES.map(async ([file, url]) => {
			const response = await fetch(url)
			if (!response.ok) return { file, url, failed: response.status }
			const bytes = new Uint8Array(await response.arrayBuffer())
			writeFileSync(join('tmp/probes/s1-jpeg/reference', file), bytes)
			return { file, url, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }
		}),
	)
	for (const result of [...results, ...references]) console.log(JSON.stringify(result))
	const arrived = results.filter((result) => !('failed' in result))
	writeFileSync(path, JSON.stringify({ ...manifest, files: [...manifest.files, ...arrived] }, null, '\t') + '\n')
	console.log(`added ${arrived.length} of ${results.length} candidates`)
	process.exitCode = 0
} else if (verify) {
	const manifest: unknown = JSON.parse(readFileSync(join(root, 'manifest.json'), 'utf8'))
	const files = typeof manifest === 'object' && manifest !== null && 'files' in manifest ? manifest.files : []
	const refusals = typeof manifest === 'object' && manifest !== null && 'refusals' in manifest ? manifest.refusals : []
	const entries = [...(Array.isArray(files) ? files : []), ...(Array.isArray(refusals) ? refusals : [])]
	const failures = entries.filter((entry: unknown) => {
		if (typeof entry !== 'object' || entry === null || !('file' in entry) || !('sha256' in entry)) return true
		const bytes = readFileSync(join(root, String(entry.file)))
		const digest = createHash('sha256').update(bytes).digest('hex')
		console.log(`${String(entry.file)} ${digest === entry.sha256 ? 'ok' : 'DIFFERS'} ${bytes.length}`)
		return digest !== entry.sha256
	})
	console.log(`verified ${entries.length - failures.length} of ${entries.length}`)
	process.exitCode = failures.length === 0 && entries.length === FIXTURES.length ? 0 : 1
} else {
	mkdirSync(root, { recursive: true })
	mkdirSync('tmp/probes/s1-jpeg/reference', { recursive: true })
	const results = await Promise.all(
		FIXTURES.map(async ([file, url, licence, variant]) => {
			const response = await fetch(url)
			if (!response.ok) return { file, url, failed: response.status }
			const bytes = new Uint8Array(await response.arrayBuffer())
			writeFileSync(join(root, file), bytes)
			const sha256 = createHash('sha256').update(bytes).digest('hex')
			return { file, url, licence, variant, bytes: bytes.length, sha256 }
		}),
	)
	const references = await Promise.all(
		REFERENCES.map(async ([file, url]) => {
			const response = await fetch(url)
			if (!response.ok) return { file, url, failed: response.status }
			const bytes = new Uint8Array(await response.arrayBuffer())
			writeFileSync(join('tmp/probes/s1-jpeg/reference', file), bytes)
			return { file, url, bytes: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') }
		}),
	)
	const failed = [...results, ...references].filter((result) => 'failed' in result)
	for (const result of [...results, ...references]) console.log(JSON.stringify(result))
	if (failed.length === 0) {
		const manifest = {
			fetched: '2026-11-28',
			files: results,
		}
		writeFileSync(join(root, 'manifest.json'), JSON.stringify(manifest, null, '\t') + '\n')
	}
	console.log(`fetched ${results.length - failed.length} fixtures; ${failed.length} failed`)
	process.exitCode = failed.length === 0 ? 0 : 1
}
