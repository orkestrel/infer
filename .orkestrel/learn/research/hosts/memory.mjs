// Run: node --expose-gc tmp/probes/memory.mjs
import { gzipSync, brotliCompressSync } from 'node:zlib'
import { RegressionTrainer, Regressor, cloneRegression, isRegression } from '../../dist/src/core/index.js'

const settle = () => {
	gc()
	gc()
	return process.memoryUsage()
}
const samples = [8, 32, 128].flatMap((count) =>
	[4, 12, 24].flatMap((factors) => {
		const s = Math.log1p(count)
		const c = Math.log1p(factors)
		return [
			{ input: [s, c, 0, 0, 0], output: Math.log(0.02 * count * factors + 0.3) },
			{ input: [s, c, 1, s, c], output: Math.log(0.012 * count * factors + 4) },
		]
	}),
)

const rssBefore = process.memoryUsage().rss
const heapBefore = settle().heapUsed
let peak = 0
let final
let epoch = 0
for await (const step of new RegressionTrainer().fit(samples)) {
	final = step.artifact
	epoch += 1
	if (epoch % 50 === 0) peak = Math.max(peak, process.memoryUsage().heapUsed)
}
const after = settle()
console.log(`fit: heap peak over settled start ${((peak - heapBefore) / 1048576).toFixed(2)} MB, settled after ${((after.heapUsed - heapBefore) / 1024).toFixed(1)} KB, rss growth ${((process.memoryUsage().rss - rssBefore) / 1048576).toFixed(1)} MB, maxRSS ${(process.resourceUsage().maxRSS / 1024).toFixed(1)} MB`)

const json = JSON.stringify(final)
console.log(`artifact 57 params: json ${json.length} B, gzip ${gzipSync(json).length} B, brotli ${brotliCompressSync(json).length} B`)

const count = 2000
const start = settle().heapUsed
const held = Array.from({ length: count }, () => new Regressor(final))
const heldUsed = settle().heapUsed
console.log(`retained per Regressor: ${((heldUsed - start) / count).toFixed(0)} B over ${count} (${held.length})`)

// Validate and clone cost by parameter count, on the largest shape the limits admit.
for (const [features, hidden] of [[5, 8], [16, 16], [64, 16], [64, 64]]) {
	const big = {
		version: 1,
		features: Array.from({ length: features }, () => ({ mean: 0.25, deviation: 1.5 })),
		target: { mean: 0.5, deviation: 2 },
		hidden: Array.from({ length: hidden }, (_, row) => ({
			weights: Array.from({ length: features }, (_, column) => Math.sin(row * 31 + column * 7) / 3),
			bias: 0.125,
		})),
		output: { weights: Array.from({ length: hidden }, (_, index) => Math.cos(index) / 3), bias: 0.5 },
	}
	const params = features * hidden + hidden + hidden + 1
	const runs = Math.max(20, Math.round(40000 / params))
	for (let index = 0; index < runs; index += 1) {
		isRegression(big)
		cloneRegression(big)
	}
	let t = performance.now()
	for (let index = 0; index < runs; index += 1) isRegression(big)
	const valid = (performance.now() - t) / runs
	t = performance.now()
	for (let index = 0; index < runs; index += 1) cloneRegression(big)
	const clone = (performance.now() - t) / runs
	const text = JSON.stringify(big)
	console.log(`params ${String(params).padStart(5)}: validate ${(valid * 1000).toFixed(0).padStart(7)} us, clone ${(clone * 1000).toFixed(0).padStart(7)} us, ${(((valid + clone) * 1000) / params).toFixed(2)} us per param, json ${text.length} B`)
}

// What a hashed softmax's weights weigh, by shape and encoding. Values are stand-ins of realistic spread.
function wobble(index) {
	const mixed = Math.imul(index ^ 0x5bd1e995, 0x9e3779b1) >>> 0
	return (mixed / 0xffffffff - 0.5) * 4
}
for (const [classes, slots] of [[4, 4096], [7, 4096], [2, 4096], [2, 1024], [4, 65536]]) {
	const size = classes * slots
	const before = settle()
	const typed = new Float64Array(size)
	const plain = Array.from({ length: size }, (_, index) => wobble(index))
	const mid = settle()
	const full = JSON.stringify(plain)
	const rounded = JSON.stringify(plain.map((value) => Math.round(value * 1e4) / 1e4))
	const pruned = plain.flatMap((value, index) => (index % 10 === 0 ? [index, Math.round(value * 1e4) / 1e4] : []))
	const sparse = JSON.stringify(pruned)
	console.log(`${classes}x${slots} = ${size} weights: Float64Array ${(typed.byteLength / 1024).toFixed(0)} KB, heap for plain array ${((mid.heapUsed - before.heapUsed) / 1024).toFixed(0)} KB; JSON full ${(full.length / 1024).toFixed(0)} KB (gz ${(gzipSync(full).length / 1024).toFixed(0)}), 4 decimals ${(rounded.length / 1024).toFixed(0)} KB (gz ${(gzipSync(rounded).length / 1024).toFixed(0)}), 10 percent kept as index and weight ${(sparse.length / 1024).toFixed(0)} KB (gz ${(gzipSync(sparse).length / 1024).toFixed(0)})`)
}

// Exact one-sided and two-sided bounds for the recall counts in the designer's readings.
function binomialTail(n, k, p) {
	let sum = 0
	let term = (1 - p) ** n
	for (let i = 0; i <= n; i += 1) {
		if (i >= k) sum += term
		term *= ((n - i) / (i + 1)) * (p / (1 - p))
	}
	return sum
}
function lowerBound(k, n, alpha) {
	if (k === 0) return 0
	let low = 0
	let high = 1
	for (let i = 0; i < 60; i += 1) {
		const mid = (low + high) / 2
		if (binomialTail(n, k, mid) < alpha) low = mid
		else high = mid
	}
	return low
}
for (const [k, n] of [[4, 12], [10, 12], [11, 12], [12, 12]]) {
	console.log(`recall ${k} of ${n}: one-sided 95% lower bound ${(lowerBound(k, n, 0.05) * 100).toFixed(1)}%`)
}
for (const miss of [0.2, 0.1, 0.05, 0.01]) {
	console.log(`to claim at most ${miss * 100}% missed at 95% with no miss seen: ${Math.ceil(Math.log(0.05) / Math.log(1 - miss))} true corrections`)
}
