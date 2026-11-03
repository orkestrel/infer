import * as entry from '@app/server'
import { describe, expect, it } from 'vitest'

describe('app server entry', () => {
	it('exposes the real Node executor and command boundary', () => {
		expect(typeof entry.CostNodeExecutor).toBe('function')
		expect(typeof entry.CostNodeWorker).toBe('function')
		expect(typeof entry.CostCommand).toBe('function')
		expect(entry.parseCostCommand(['--help'])).toEqual({ help: true })
	})
})
