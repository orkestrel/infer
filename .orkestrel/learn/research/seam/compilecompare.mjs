import { readFileSync } from 'node:fs'

const node = JSON.parse(readFileSync('tmp/study/compile-node.json', 'utf8'))
const chromium = JSON.parse(readFileSync('tmp/study/compile-chromium.json', 'utf8'))
const differ = (left, right) => left.filter((value, index) => !Object.is(value, right[index])).length
for (const name of ['t16x8', 't32x16', 't200x8']) {
	const n = node[name]
	const c = chromium[name]
	console.log(name, `bytes ${n.bytes}, parsedEqual ${n.parsedEqual}/${c.parsedEqual}, valid ${n.valid}, warnings ${n.warnings}, parse ${n.parseMs.toFixed(2)}/${c.parseMs.toFixed(2)} ms`)
	console.log(`  reason ${n.reasonUs.toFixed(1)}/${c.reasonUs.toFixed(1)} us, direct ${n.directUs.toFixed(2)}/${c.directUs.toFixed(2)} us, trace ${n.traceLines} lines ${n.traceChars} chars`)
	console.log(`  group: node vs chromium differ ${differ(n.groupValues, c.groupValues)} of ${n.groupValues.length}; reason vs direct differ node ${differ(n.groupValues, n.direct)}, chromium ${differ(c.groupValues, c.direct)}`)
	console.log(`  rounded value: node vs chromium differ ${differ(n.roundedValues, c.roundedValues)}; rounded differs from group on ${differ(n.roundedValues, n.groupValues)} of ${n.groupValues.length}`)
}
console.log('offgrid', JSON.stringify(node.offgrid, null, 0).replace(/},/g, '},\n  '))
console.log('offgrid same across hosts', JSON.stringify(node.offgrid) === JSON.stringify(chromium.offgrid))
console.log('looseMissing', JSON.stringify(node.looseMissing))
console.log('rounding', JSON.stringify(node.rounding).replace(/},/g, '},\n  '))
console.log('rounding same across hosts', JSON.stringify(node.rounding) === JSON.stringify(chromium.rounding))
console.log('pow', JSON.stringify(node.pow), 'same', JSON.stringify(node.pow) === JSON.stringify(chromium.pow))
