// Generates the reading's rows: reason's own verdict over seeded subjects in three definitions, each
// stated by interpret's renderSubject over its shipped general words and one glossary per domain.
// No hosted model writes or labels anything. Protocol: tmp/probes/qwn-train/protocol.md.
import type { Glossary } from '../../../../interpret/dist/src/core/index.js'
import { seededRandom } from '@orkestrel/contract'
import { createNarrator, renderSubject } from '../../../../interpret/dist/src/core/index.js'
import {
	createAtom,
	createLogicalDefinition,
	createLogicalReasoner,
	createRule,
} from '../../../../reason/dist/src/core/index.js'

export interface Domain {
	readonly id: string
	readonly name: string
	readonly seed: number
	readonly flags: readonly [string, string, string]
	readonly count: string
	readonly measure: string
	readonly range: readonly [number, number]
	readonly glossary: Glossary
}

export interface Row {
	readonly index: number
	readonly domain: string
	readonly label: 'met' | 'unmet'
	readonly aim: 'met' | 'unmet'
	readonly text: string
	readonly subject: Readonly<Record<string, boolean | number>>
}

export const ROWS_PER_AIM = 100
export const HELD_DOMAIN = 'shipment'

export const DOMAINS: readonly Domain[] = [
	{
		id: 'berth',
		name: 'Berth request',
		seed: 4101,
		flags: ['insured', 'paid', 'registered'],
		count: 'crew',
		measure: 'fee',
		range: [20, 180],
		glossary: {
			labels: {
				insured: 'insurance on file',
				paid: 'deposit paid',
				registered: 'boat registered',
				crew: 'crew count',
				fee: 'nightly fee',
			},
			units: { crew: 'count', fee: 'money' },
			formats: { money: { style: 'currency', currency: 'USD' } },
		},
	},
	{
		id: 'loan',
		name: 'Loan application',
		seed: 4102,
		flags: ['employed', 'verified', 'signed'],
		count: 'guarantors',
		measure: 'amount',
		range: [500, 40000],
		glossary: {
			labels: {
				employed: 'employment confirmed',
				verified: 'identity verified',
				signed: 'agreement signed',
				guarantors: 'guarantor count',
				amount: 'loan amount',
			},
			units: { guarantors: 'count', amount: 'money' },
			formats: { money: { style: 'currency', currency: 'USD' } },
		},
	},
	{
		id: 'shipment',
		name: 'Shipment release',
		seed: 4103,
		flags: ['declared', 'inspected', 'labelled'],
		count: 'permits',
		measure: 'weight',
		range: [5, 2400],
		glossary: {
			labels: {
				declared: 'customs declaration filed',
				inspected: 'inspection passed',
				labelled: 'hazard label attached',
				permits: 'permit count',
				weight: 'gross weight',
			},
			units: { permits: 'count', weight: 'kilogram' },
			formats: { kilogram: { style: 'unit', unit: 'kilogram' } },
		},
	},
]

export function buildDefinition(domain: Domain) {
	const [first, second, third] = domain.flags
	return createLogicalDefinition(domain.id, domain.name, [
		createRule(
			'ready',
			[createAtom(first, 'equals', true), createAtom(second, 'equals', true)],
			createAtom('ready', 'equals', true),
			{ name: 'Ready' },
		),
		createRule(
			'grant',
			[
				createAtom('ready', 'equals', true),
				createAtom(third, 'equals', true),
				createAtom(domain.count, 'from', 1),
			],
			createAtom('granted', 'equals', true),
			{ name: 'Grant' },
		),
	])
}

// Draws one subject aimed at a verdict: every condition holds for `met`; for `unmet`, a uniformly
// drawn non-empty set of the four conditions breaks.
export function drawSubject(
	domain: Domain,
	aim: 'met' | 'unmet',
	random: () => number,
): Readonly<Record<string, boolean | number>> {
	const mask = aim === 'met' ? 0 : 1 + Math.min(14, Math.floor(random() * 15))
	const count = 1 + Math.min(5, Math.floor(random() * 6))
	const [low, high] = domain.range
	const measure = low + Math.floor(random() * (high - low + 1))
	return {
		...Object.fromEntries(domain.flags.map((flag, bit) => [flag, (mask & (1 << bit)) === 0])),
		[domain.count]: (mask & 8) === 0 ? count : 0,
		[domain.measure]: measure,
	}
}

export function generateRows(): readonly Row[] {
	const reasoner = createLogicalReasoner()
	const drawn = DOMAINS.flatMap((domain) => {
		const random = seededRandom(domain.seed)
		const definition = buildDefinition(domain)
		const narrator = createNarrator({ glossary: domain.glossary })
		const aims = Array.from({ length: 2 * ROWS_PER_AIM }, (_, at) =>
			at % 2 === 0 ? ('met' as const) : ('unmet' as const),
		)
		return aims.map((aim) => {
			const subject = drawSubject(domain, aim, random)
			const result = reasoner.reason(subject, definition)
			if (!result.success || result.reasoning !== 'logical') {
				throw new Error(`reason refused a ${domain.id} subject: ${JSON.stringify(subject)}`)
			}
			const label = result.conclusion
			if (label !== 'met' && label !== 'unmet') {
				throw new Error(`reason concluded ${String(label)} on ${JSON.stringify(subject)}`)
			}
			const text = `${domain.name} ${renderSubject(subject, narrator)}`
			return { domain: domain.id, label, aim, text, subject }
		})
	})
	return drawn.map((row, index) => ({ index, ...row }))
}
