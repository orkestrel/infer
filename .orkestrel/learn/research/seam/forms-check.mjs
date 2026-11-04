// Checks the scorer's form reader on invented phrases, none from any corpus.
import { readForms } from '../r1/forms.mjs'

const CASES = [
	['$50k a year', 50000, 'shorthand'],
	['50K', 50000, 'shorthand'],
	['$1.2M', 1200000, 'shorthand'],
	['1.2M views', 1200000, 'shorthand'],
	['2.5 million', 2500000, 'shorthand'],
	['$2.5 mil', 2500000, 'shorthand'],
	['500 grand', 500000, 'shorthand'],
	['75k', 75000, 'shorthand'],
	['half a million', 500000, 'word'],
	['a half million', 500000, 'word'],
	['a quarter million', 250000, 'word'],
	['a dozen', 12, 'word'],
	['two dozen', 24, 'word'],
	['twenty', 20, 'word'],
	['twenty-five', 25, 'word'],
	['two thousand', 2000, 'word'],
	['a thousand', 1000, 'word'],
	['a million', 1000000, 'word'],
	['five hundred', 500, 'word'],
	['two hundred fifty', 250, 'word'],
	['a couple hundred', 200, 'word'],
	['once a week', 1, 'word'],
	['half a dozen batteries', 6, 'word'],
	['a pair of panels', 2, 'word'],
	['a dollar a copy', 1, 'word'],
	['three quarters of a million copies', 750000, 'word'],
	['a million and a half copies', 1500000, 'word'],
	['one and a half million set aside', 1500000, 'word'],
	['two hundred and fifty', 250, 'word'],
	['two dollars per thousand, and a two thousand cap', 2000, 'word'],
	['a hundred thousand showings', 100000, 'word'],
	['twenty-five hundred', 2500, 'word'],
]
let failed = 0
for (const [text, value, form] of CASES) {
	const hit = readForms(text).some((one) => one.value === value && one.form === form)
	if (!hit) {
		failed += 1
		console.log('MISS', JSON.stringify(text), JSON.stringify(readForms(text)))
	}
}
for (const [text, value] of [['per thousand', 1000], ['two dollars per thousand, six channels', 1006]]) {
	if (readForms(text).some((one) => one.value === value)) {
		failed += 1
		console.log('MERGED', JSON.stringify(text), JSON.stringify(readForms(text)))
	}
}
for (const text of ['apartment 6B', '10m of hose', 'the 5 panels', 'at 12 percent']) {
	const shorthand = readForms(text).filter((one) => one.form === 'shorthand')
	if (shorthand.length > 0) {
		failed += 1
		console.log('FALSE', JSON.stringify(text), JSON.stringify(shorthand))
	}
}
console.log(`forms-check: ${CASES.length + 6} checks, ${failed} failed`)
process.exitCode = failed > 0 ? 1 : 0
