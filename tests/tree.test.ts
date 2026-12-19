import { describeTLAFinding } from '@orkestrel/test'
import { listTLASpecs, readTLASpec, scanTLA, scanTLACitations } from '@orkestrel/test/server'
import * as tla from 'tla'
import { describe, expect, it } from 'vitest'
import { TLA_CASES, TLA_FIXTURES_DIRECTORY, WORKSPACE_ROOT } from './setupServer.js'

describe('tla specifications', () => {
	it('matches tracked fixture filenames one to one with TLA_CASES', () => {
		expect(listTLASpecs(TLA_FIXTURES_DIRECTORY)).toStrictEqual(TLA_CASES.map((entry) => entry.name))
	})

	it.for(TLA_CASES)(
		'verifies %s citations, invariants, and red controls',
		{ timeout: 60_000 },
		async (entry) => {
			const source = readTLASpec(TLA_FIXTURES_DIRECTORY, entry.name)
			expect(scanTLACitations(WORKSPACE_ROOT, entry, source).map(describeTLAFinding)).toStrictEqual(
				[],
			)
			const result = await scanTLA(tla, entry, source)
			expect(result.findings.map(describeTLAFinding)).toStrictEqual([])
			expect(result.distinct).toBeLessThanOrEqual(entry.states)
		},
	)
})
