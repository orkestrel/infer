import { describe, expect, it } from 'vitest'
import { parseCostCommand } from '@app/server'

describe('parseCostCommand', () => {
	it('accepts a bounded output option and a standalone help request', () => {
		expect(parseCostCommand([])).toEqual({ help: false })
		expect(parseCostCommand(['--help'])).toEqual({ help: true })
		expect(parseCostCommand(['--output', 'results/study.json'])).toEqual({
			help: false,
			output: 'results/study.json',
		})
		expect(parseCostCommand(['--output'])).toBeUndefined()
		expect(parseCostCommand(['--output', ' '])).toBeUndefined()
		expect(parseCostCommand(['--output', 'result.json', '--extra'])).toBeUndefined()
	})
})
