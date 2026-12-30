import type { TLACase } from '@orkestrel/test'
import { createLogicalReasoner, createReason } from '@orkestrel/reason'
import {
	appendMatrixConflict,
	buildMatrixDefinition,
	filterMatrixDistinct,
	renderMatrixFindings,
	renderTLAFindings,
	replaceMatrixWhy,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { listTLASpecs, readTLASpec, scanTLA, scanTLACitations } from '@orkestrel/test/server'
import * as tla from 'tla'
import { describe, expect, it } from 'vitest'
import {
	collectProseMaskMatrixCases,
	collectSchemaMaskStringMatrixCases,
	collectThreadExecutorMatrixCases,
	PROSE_MASK_MATRIX_SPOKEN,
	PROSE_MASK_MATRIX_STATES,
	PROSE_MASK_MATRIX_TOKENS,
	readProseMaskMatrix,
	readSchemaMaskStringMatrix,
	readThreadExecutorMatrix,
	SCHEMA_MASK_STRING_ESCAPES,
	SCHEMA_MASK_STRING_MATRIX_SPOKEN,
	SCHEMA_MASK_STRING_NEEDEDS,
	SCHEMA_MASK_STRING_PENDINGS,
	SCHEMA_MASK_STRING_PHASES,
	SCHEMA_MASK_STRING_PREFIX_CHARS,
	SCHEMA_MASK_STRING_REMAININGS,
	SCHEMA_MASK_STRING_UNITS,
	THREAD_EXECUTOR_MATRIX_CALLERS,
	THREAD_EXECUTOR_MATRIX_DISPATCHES,
	THREAD_EXECUTOR_MATRIX_SPOKEN,
	THREAD_EXECUTOR_MATRIX_WORKERS,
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
	it('verifies all 8 phases, 16 token classes, depth/quoted/repetition rules, @orkestrel/reason parity, and planted controls', () => {
		const matrix = readProseMaskMatrix()
		const cases = filterMatrixDistinct(collectProseMaskMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(matrix.rows).toHaveLength(50)
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'from', PROSE_MASK_MATRIX_STATES))).toBe(
			'',
		)
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'tokenClass', PROSE_MASK_MATRIX_TOKENS)),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'depth', ['zero', 'positive']))).toBe('')
		expect(renderMatrixFindings(scanMatrixUnlisted(matrix, 'quoted', ['no', 'yes']))).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'repetition', ['clean', 'repeated'])),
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
		const reasonEngine = createReason({ reasoners: [createLogicalReasoner()] })
		expect(buildMatrixDefinition(matrix, 'today').rules).toHaveLength(50)
		expect(renderMatrixFindings(scanMatrixReason(matrix, subjects, reasonEngine, 'today'))).toBe('')

		const conflicted = appendMatrixConflict(matrix, 'proseMask-1', 'endStatus', 'allowed')
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		expect(
			scanMatrixUnlisted(matrix, 'tokenClass', [...PROSE_MASK_MATRIX_TOKENS, 'unknown']).length,
		).toBeGreaterThan(0)
		expect(scanMatrixIdle(matrix, subjects.slice(0, 5), 'today').length).toBeGreaterThan(0)
		expect(
			scanMatrixCases({ ...matrix, rows: matrix.rows.slice(1) }, cases).length,
		).toBeGreaterThan(0)
		expect(
			scanMatrixSpoken(
				replaceMatrixWhy(matrix, 'proseMask-1', 'Mentions quoted without checking it.'),
				PROSE_MASK_MATRIX_SPOKEN,
			).length,
		).toBeGreaterThan(0)
	})
})

describe('SchemaMask bounded string decision matrix', () => {
	it('verifies all 22 routing rows, catalog bounds, spoken grounding, @orkestrel/reason parity, and planted controls', () => {
		const matrix = readSchemaMaskStringMatrix()
		const cases = filterMatrixDistinct(collectSchemaMaskStringMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(matrix.rows.length).toBe(22)
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'phase', SCHEMA_MASK_STRING_PHASES)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'escape', SCHEMA_MASK_STRING_ESCAPES)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'pending', SCHEMA_MASK_STRING_PENDINGS)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'needed', SCHEMA_MASK_STRING_NEEDEDS)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'remaining', SCHEMA_MASK_STRING_REMAININGS)),
		).toBe('')
		expect(
			renderMatrixFindings(
				scanMatrixUnlisted(matrix, 'prefixChars', SCHEMA_MASK_STRING_PREFIX_CHARS),
			),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'units', SCHEMA_MASK_STRING_UNITS)),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'ruled'))).toBe('')
		expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'route', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'interior', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'closing', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSpoken(matrix, SCHEMA_MASK_STRING_MATRIX_SPOKEN))).toBe(
			'',
		)

		const definition = buildMatrixDefinition(matrix, 'today')
		expect(definition.rules.length).toBe(matrix.rows.length)
		const reasonEngine = createReason({ reasoners: [createLogicalReasoner()] })
		expect(renderMatrixFindings(scanMatrixReason(matrix, subjects, reasonEngine, 'today'))).toBe('')

		const conflicted = appendMatrixConflict(matrix, 'schemaMaskString-14', 'interior', 'blocked')
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		expect(
			scanMatrixUnlisted(matrix, 'remaining', [...SCHEMA_MASK_STRING_REMAININGS, 'unseen']).length,
		).toBeGreaterThan(0)
		expect(scanMatrixIdle(matrix, subjects.slice(1), 'today').length).toBeGreaterThan(0)
		expect(
			scanMatrixSpoken(
				replaceMatrixWhy(matrix, 'schemaMaskString-1', 'For needed positive, fall through.'),
				SCHEMA_MASK_STRING_MATRIX_SPOKEN,
			).length,
		).toBeGreaterThan(0)
		expect(
			scanMatrixCases({ ...matrix, rows: matrix.rows.slice(1) }, cases).length,
		).toBeGreaterThan(0)
	})
})

describe('ThreadExecutor decision matrix', () => {
	it('verifies all 11 dispatch and fault rows, catalogs, spoken grounding, @orkestrel/reason parity, and planted controls', async () => {
		const matrix = readThreadExecutorMatrix()
		const cases = filterMatrixDistinct(await collectThreadExecutorMatrixCases())
		const subjects = cases.map((entry) => entry.subject)
		expect(matrix.rows).toHaveLength(11)
		expect(renderMatrixFindings(scanMatrix(matrix))).toBe('')
		expect(
			renderMatrixFindings(
				scanMatrixUnlisted(matrix, 'dispatch', THREAD_EXECUTOR_MATRIX_DISPATCHES),
			),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'caller', THREAD_EXECUTOR_MATRIX_CALLERS)),
		).toBe('')
		expect(
			renderMatrixFindings(scanMatrixUnlisted(matrix, 'workers', THREAD_EXECUTOR_MATRIX_WORKERS)),
		).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixCases(matrix, cases, 'ruled'))).toBe('')
		expect(renderMatrixFindings(scanMatrixIdle(matrix, subjects, 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'result', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'drained', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSilent(matrix, subjects, 'poisoned', 'today'))).toBe('')
		expect(renderMatrixFindings(scanMatrixSpoken(matrix, THREAD_EXECUTOR_MATRIX_SPOKEN))).toBe('')
		const reasonEngine = createReason({ reasoners: [createLogicalReasoner()] })
		expect(buildMatrixDefinition(matrix, 'today').rules).toHaveLength(11)
		expect(renderMatrixFindings(scanMatrixReason(matrix, subjects, reasonEngine, 'today'))).toBe('')

		const conflicted = appendMatrixConflict(matrix, 'threadExecutor-1', 'poisoned', 'yes')
		expect(scanMatrix(conflicted).length).toBeGreaterThan(0)
		expect(
			scanMatrixUnlisted(matrix, 'workers', [...THREAD_EXECUTOR_MATRIX_WORKERS, 'unseen']).length,
		).toBeGreaterThan(0)
		expect(scanMatrixIdle(matrix, subjects.slice(0, 2), 'today').length).toBeGreaterThan(0)
		expect(
			scanMatrixCases({ ...matrix, rows: matrix.rows.slice(1) }, cases).length,
		).toBeGreaterThan(0)
		expect(
			scanMatrixSpoken(
				replaceMatrixWhy(
					matrix,
					'threadExecutor-4',
					'Mentions caller tail trap without checking it.',
				),
				THREAD_EXECUTOR_MATRIX_SPOKEN,
			).length,
		).toBeGreaterThan(0)
	})
})
