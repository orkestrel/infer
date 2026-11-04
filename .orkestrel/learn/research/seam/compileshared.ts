import type { Factor, QuantitativeDefinition } from '@orkestrel/reason'
import {
	createFactorGroup,
	createLookupFactor,
	createQuantitativeDefinition,
	createQuantitativeReasoner,
	createRangeFactor,
	createReason,
	parseDefinition,
} from '@orkestrel/reason'

// Hand-set awkward doubles from exact integer arithmetic, so both hosts hold the same bytes. Not a fit.
function awkward(index: number): number {
	const mixed = Math.imul(index ^ 0x5bd1e995, 0x9e3779b1) >>> 0
	return (mixed / 4294967296 - 0.5) * 6.283185307179586
}

const KINDS = ['entity', 'alias', 'fuzzy', 'none']

export function buildTables(features: number, bins: number): QuantitativeDefinition {
	const factors: Factor[] = Array.from({ length: features }, (_, feature) =>
		feature % 4 === 3
			? createLookupFactor(
					`f${feature}`,
					`f${feature}`,
					Object.fromEntries(KINDS.map((kind, row) => [kind, awkward(feature * 97 + row)])),
					{ required: true },
				)
			: createRangeFactor(
					`f${feature}`,
					`f${feature}`,
					Array.from({ length: bins }, (_, row) => ({
						bounds: { minimum: row, maximum: row + 0.999 },
						value: awkward(feature * 97 + row),
					})),
					{ required: true },
				),
	)
	return createQuantitativeDefinition('tables', 'Tables', [
		createFactorGroup('head', 'sum', factors),
	])
}

export function buildSubject(features: number, bins: number, seed: number): Record<string, unknown> {
	return Object.fromEntries(
		Array.from({ length: features }, (_, feature) => {
			const pick = Math.imul(seed + 1, feature * 2 + 2654435761) >>> 0
			return [
				`f${feature}`,
				feature % 4 === 3 ? (KINDS[pick % 4] ?? 'none') : (pick % (bins * 10)) / 10,
			]
		}),
	)
}

// The same sum with no engine, in the engine's declared order, for the equality reading.
export function directSum(definition: QuantitativeDefinition, subject: Record<string, unknown>): number {
	let total = 0
	for (const factor of definition.groups[0]?.factors ?? []) {
		const source = factor.source
		if (source.origin === 'lookup') {
			const value = source.table[String(subject[String(source.field)])]
			if (value === undefined) return Number.NaN
			total = total + value * 1
		} else if (source.origin === 'range') {
			const value = Number(subject[String(source.field)])
			const hit = source.ranges.find(
				(range) => value >= (range.bounds?.minimum ?? -Infinity) && value <= (range.bounds?.maximum ?? Infinity),
			)
			if (hit === undefined) return Number.NaN
			total = total + hit.value * 1
		}
	}
	return total
}

export function readAll(): Record<string, unknown> {
	const reason = createReason({ reasoners: [createQuantitativeReasoner()] })
	const report: Record<string, unknown> = {}
	for (const [name, features, bins] of [
		['t16x8', 16, 8],
		['t32x16', 32, 16],
		['t200x8', 200, 8],
	] as const) {
		const definition = buildTables(features, bins)
		const text = JSON.stringify(definition)
		const started = performance.now()
		const parsed = parseDefinition(text)
		const parseMs = performance.now() - started
		const validated = reason.validate(definition)
		const subjects = Array.from({ length: 4000 }, (_, seed) => buildSubject(features, bins, seed))
		const groupValues: number[] = []
		const roundedValues: number[] = []
		const direct: number[] = []
		for (const subject of subjects) {
			const result = reason.reason(subject, definition)
			if (result.reasoning !== 'quantitative' || !result.success) throw new Error('failed')
			groupValues.push(result.groups[0]?.value ?? Number.NaN)
			roundedValues.push(result.value)
			direct.push(directSum(definition, subject))
		}
		// Timing after the first pass warmed the path.
		const timed = performance.now()
		for (const subject of subjects) reason.reason(subject, definition)
		const reasonUs = ((performance.now() - timed) * 1000) / subjects.length
		const timedDirect = performance.now()
		for (const subject of subjects) directSum(definition, subject)
		const directUs = ((performance.now() - timedDirect) * 1000) / subjects.length
		const sample = reason.reason(subjects[0] ?? {}, definition)
		report[name] = {
			bytes: text.length,
			parseMs,
			parsedEqual: JSON.stringify(parsed) === text,
			valid: validated.valid,
			warnings: validated.warnings?.length ?? 0,
			reasonUs,
			directUs,
			traceLines: sample.trace.length,
			traceChars: sample.trace.join('\n').length,
			groupValues,
			roundedValues,
			direct,
		}
	}
	// What each kind of off-grid input does to one head.
	const small = buildTables(4, 4)
	const base = buildSubject(4, 4, 1)
	const cases: Record<string, Record<string, unknown>> = {
		base,
		missingRange: { ...base, f0: undefined },
		missingLookup: { ...base, f3: undefined },
		pastLastBin: { ...base, f0: 99 },
		inGapBetweenBins: { ...base, f0: 0.9995 },
		unknownCategory: { ...base, f3: 'other' },
		stringNumber: { ...base, f0: '1.5' },
		hexString: { ...base, f0: '0x2' },
		exponentString: { ...base, f0: '2e0' },
		boolean: { ...base, f0: true },
		nullValue: { ...base, f0: null },
		nanValue: { ...base, f0: Number.NaN },
		constructorKey: { ...base, f3: 'constructor' },
	}
	report.offgrid = Object.fromEntries(
		Object.entries(cases).map(([name, subject]) => {
			const result = reason.reason(subject, small)
			if (result.reasoning !== 'quantitative') throw new Error('kind')
			return [
				name,
				{
					success: result.success,
					value: result.value,
					group: result.groups[0]?.value,
					applied: result.groups[0]?.factors.filter((factor) => factor.applied).length,
					errors: result.errors.length,
				},
			]
		}),
	)
	// The same head with no `required`, which is the draft's plain form.
	const loose = createQuantitativeDefinition('loose', 'Loose', [
		createFactorGroup(
			'head',
			'sum',
			(small.groups[0]?.factors ?? []).map(({ required: _required, ...factor }) => factor),
		),
	])
	const missing = reason.reason({ ...base, f0: undefined, f3: 'other' }, loose)
	report.looseMissing = {
		success: missing.success,
		value: missing.reasoning === 'quantitative' ? missing.value : undefined,
		errors: missing.errors.length,
	}
	const rounding: Record<string, unknown> = {}
	for (const precision of [4, 12, 15, 17, 400]) {
		const definition = { ...small, precision }
		const result = reason.reason(base, definition)
		if (result.reasoning !== 'quantitative') throw new Error('kind')
		rounding[String(precision)] = { value: result.value, group: result.groups[0]?.value, same: result.value === result.groups[0]?.value }
	}
	report.rounding = rounding
	report.pow = [1, 2, 3, 4, 8, 12, 15, 17, 22, 23, 100].map((power) => Math.pow(10, power))
	return report
}
