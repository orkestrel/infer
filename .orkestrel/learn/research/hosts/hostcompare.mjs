import { readFileSync } from 'node:fs'

const node = JSON.parse(readFileSync('tmp/study/host-node-1.json', 'utf8'))
const again = readFileSync('tmp/study/host-node-2.json', 'utf8')
const chromium = JSON.parse(readFileSync('tmp/study/host-chromium.json', 'utf8'))

const buffer = new DataView(new ArrayBuffer(8))
function bits(value) {
	buffer.setFloat64(0, value)
	return buffer.getBigInt64(0)
}
function ulps(left, right) {
	const distance = bits(left) - bits(right)
	return Number(distance < 0n ? -distance : distance)
}
function compare(left, right) {
	const count = left.filter((value, index) => value !== right[index]).length
	const worst = left.reduce((most, value, index) => Math.max(most, ulps(value, right[index])), 0)
	const absolute = left.reduce((most, value, index) => Math.max(most, Math.abs(value - right[index])), 0)
	return { total: left.length, different: count, worstUlps: worst, worstAbsolute: absolute }
}
function flips(left, right) {
	let count = 0
	let total = 0
	let closest = Infinity
	for (let index = 0; index < left.length; index += 2) {
		total += 1
		if (left[index] <= left[index + 1] !== right[index] <= right[index + 1]) count += 1
		closest = Math.min(closest, Math.abs(left[index] - left[index + 1]))
	}
	return { workloads: total, flipped: count, smallestMargin: closest }
}
function flatten(artifact) {
	return [...artifact.hidden.flatMap((unit) => [...unit.weights, unit.bias]), ...artifact.output.weights, artifact.output.bias]
}

console.log('node run 1 and run 2 bytes equal:', readFileSync('tmp/study/host-node-1.json', 'utf8') === again)
for (const name of Object.keys(node.math)) console.log('math', name, JSON.stringify(compare(node.math[name], chromium.math[name])))
console.log('linear artifact bytes equal:', JSON.stringify(node.linear) === JSON.stringify(chromium.linear))
console.log('dense artifact bytes equal:', JSON.stringify(node.dense) === JSON.stringify(chromium.dense))
console.log('dense coefficients', JSON.stringify(compare(flatten(node.dense), flatten(chromium.dense))))
console.log('frozen artifact, predictions', JSON.stringify(compare(node.own, chromium.frozen)))
console.log('frozen artifact, choices', JSON.stringify(flips(node.own, chromium.frozen)))
console.log('own fit, predictions', JSON.stringify(compare(node.own, chromium.own)))
console.log('own fit, choices', JSON.stringify(flips(node.own, chromium.own)))
console.log('linear own, predictions', JSON.stringify(compare(node.linearOwn, chromium.linearOwn)))
console.log('linear own, choices', JSON.stringify(flips(node.linearOwn, chromium.linearOwn)))
