// The scorer's own reader of the forms a person writes, used only to name a cause, never to decide.
// Its first version was frozen before any instructed text existed. This second version was changed after reading
// the cells' unfound rows, and it can move a row between cause columns but never between right, asked, and silent.
const UNITS = { zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19 }
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 }
const SCALES = { hundred: 100, thousand: 1000, grand: 1000, million: 1000000, mil: 1000000 }
const COUNTS = { once: 1, twice: 2, thrice: 3, pair: 2 }
const SCALE_SUFFIX = { k: 1e3, grand: 1e3, thousand: 1e3, m: 1e6, mm: 1e6, mil: 1e6, million: 1e6, b: 1e9, bn: 1e9, billion: 1e9 }
const NUMBER = '\\d+(?:,\\d{3})*(?:\\.\\d+)?'

// Returns each number the text states with the form it was written in, and the raw digits a parser would read.
export function readForms(text) {
	const forms = []
	const push = (match, digits, suffix) => {
		const base = Number(digits.replace(/,/g, ''))
		forms.push({ value: Math.round(base * SCALE_SUFFIX[suffix.toLowerCase()] * 1e6) / 1e6, form: 'shorthand', raw: base, at: match.index })
	}
	// A word or k suffix reads anywhere. A bare m or b reads after a dollar sign or as a capital M with a number
	// before it, or apartment 6B and 10m of hose would read as money.
	for (const match of text.matchAll(new RegExp(`(${NUMBER})\\s*-?\\s*(k|grand|thousand|mil|million|billion)\\b`, 'gi'))) push(match, match[1], match[2])
	for (const match of text.matchAll(new RegExp(`\\$\\s*(${NUMBER})\\s*(m|mm|bn|b)\\b`, 'gi'))) push(match, match[1], match[2])
	for (const match of text.matchAll(new RegExp(`(?<!\\$\\s*)(?<![\\d.,])(${NUMBER})(M|MM|BN)\\b`, 'g'))) push(match, match[1], match[2])

	// Punctuation ends a spoken number, so it stays in the token stream.
	const words = text.toLowerCase().match(/[a-z]+|[,.;:!?()]/g) ?? []
	let current = 0
	let total = 0
	let live = false
	let afterHundred = false
	const reset = () => {
		current = 0
		total = 0
		live = false
		afterHundred = false
	}
	const flush = () => {
		if (live) forms.push({ value: total + current, form: 'word' })
		reset()
	}
	for (let index = 0; index < words.length; index += 1) {
		const word = words[index]
		const before = words[index - 1]
		const next = words[index + 1]
		const after = words[index + 2]
		const fourth = words[index + 3]
		// a million and a half, one and a half million
		if (word === 'and' && next === 'a' && after === 'half') {
			if (live && total + current >= 1000) {
				const whole = total + current
				const unit = whole >= 1000000 ? 1000000 : 1000
				forms.push({ value: whole + unit / 2, form: 'word' })
				reset()
				index += 2
				continue
			}
			if (live && fourth !== undefined && Object.hasOwn(SCALES, fourth)) {
				forms.push({ value: (total + current + 0.5) * SCALES[fourth], form: 'word' })
				reset()
				index += 3
				continue
			}
		}
		if (word === 'half' || word === 'quarter' || word === 'quarters') {
			const portion = word === 'half' ? 0.5 : word === 'quarters' && before === 'three' ? 0.75 : 0.25
			const scale = next === 'a' || next === 'of' ? (after === 'a' ? fourth : after) : next
			if (scale === 'dozen') forms.push({ value: portion * 12, form: 'word' })
			else if (scale !== undefined && Object.hasOwn(SCALES, scale)) forms.push({ value: portion * SCALES[scale], form: 'word' })
			reset()
			index += scale === next ? 1 : scale === after ? 2 : 3
			continue
		}
		if (word === 'dollar' || word === 'buck') {
			if (before === 'a') forms.push({ value: 1, form: 'word' })
			flush()
		} else if (word === 'dozen') {
			forms.push({ value: (live ? total + current : 1) * 12, form: 'word' })
			reset()
		} else if (word === 'couple') {
			if (next === 'of' && after !== undefined && Object.hasOwn(SCALES, after)) continue
			if (next !== undefined && Object.hasOwn(SCALES, next)) {
				current = 2
				live = true
			} else {
				flush()
				forms.push({ value: 2, form: 'word' })
			}
		} else if (Object.hasOwn(COUNTS, word)) {
			flush()
			forms.push({ value: COUNTS[word], form: 'word' })
		} else if (Object.hasOwn(UNITS, word)) {
			current += UNITS[word]
			live = true
			afterHundred = false
		} else if (Object.hasOwn(TENS, word)) {
			current += TENS[word]
			live = true
			afterHundred = false
		} else if (Object.hasOwn(SCALES, word)) {
			// A scale with no number before it counts only after "a", so "per thousand" is not a thousand.
			if (!live && before !== 'a') continue
			if (!live) {
				current = 1
				live = true
			}
			if (SCALES[word] === 100) current *= 100
			else {
				total += current * SCALES[word]
				current = 0
			}
			afterHundred = true
		} else if (word === 'and' && live && afterHundred) {
			// two hundred and fifty stays one number
		} else flush()
	}
	flush()
	return forms
}
