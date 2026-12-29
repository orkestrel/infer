import type { TLACase } from '@orkestrel/test'
import {
	appendMatrixConflict,
	filterMatrixDistinct,
	renderMatrixFindings,
	renderTLAFindings,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { listTLASpecs, readTLASpec, scanTLA, scanTLACitations } from '@orkestrel/test/server'
import * as tla from 'tla'
import { describe, expect, it } from 'vitest'
import {
	collectProseMaskMatrixCases,
	PROSE_MASK_MATRIX_SPOKEN,
	PROSE_MASK_MATRIX_STATES,
	PROSE_MASK_MATRIX_TOKENS,
	readProseMaskMatrix,
	TLA_CASES,
	TLA_FIXTURES_DIRECTORY,
	WORKSPACE_ROOT,
} from './setupServer.js'

describe('TLA-ts concurrency models', () => {
	it('lists every tracked TLA-ts specification 1:1 with TLA_CASES', () => {
		const names = TLA_CASES.map((entry: TLACase) => entry.name)
		expect(listTLASpecs(TLA_FIXTURES_DIRECTORY)).toStrictEqual(
			names.toSorted((left, right) => left.localeCompare(right, 'en')),
		)
	})

	// The step model takes about 40 s without a stored result, so it alone has a longer limit.
	describe.for([
		{ timeout: 60_000, entries: TLA_CASES.filter((entry) => entry.name !== 'batchSchedulerStep') },
		{ timeout: 240_000, entries: TLA_CASES.filter((entry) => entry.name === 'batchSchedulerStep') },
	])('within $timeout ms', ({ timeout, entries }) => {
		it.for(entries)(
			'verifies $name TLA-ts model and negative controls',
			{ timeout },
			async (entry) => {
				const source = readTLASpec(TLA_FIXTURES_DIRECTORY, entry.name)
				expect(renderTLAFindings(scanTLACitations(WORKSPACE_ROOT, entry, source))).toBe('')
				const result = await scanTLA(tla, entry, source)
				expect(renderTLAFindings(result.findings)).toBe('')
				expect(result.distinct).toBeGreaterThan(0)
			},
		)
	})
})

describe('ProseMask decision matrix', () => {
	it('verifies all 5 states, END refusal/admission, spoken grounding, and planted controls', () => {
		const matrix = readProseMaskMatrix()
		const cases = filterMatrixDistinct(collectProseMaskMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'from', PROSE_MASK_MATRIX_STATES))).toBe(
			'',
		)
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'tokenClass', PROSE_MASK_MATRIX_TOKENS)),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'ruled'))).toBe('')
		expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'to', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'tokenBlocked', 'today'))).toBe(
			'',
		)
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'endStatus', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSpoken(matrix, PROSE_MASK_MATRIX_SPOKEN))).toBe('')

		const conflicted = appendMatrixConflict(matrix, 'proseMask-1', 'endStatus', 'allowed')
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		expect(
			scanMatrixCases({ ...matrix, rows: matrix.rows.slice(1) }, cases).length,
		).toBeGreaterThan(0)
	})
})
