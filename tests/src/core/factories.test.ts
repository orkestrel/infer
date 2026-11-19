import {
	createSerialExecutor,
	createThreadExecutor,
	SerialExecutor,
	ThreadExecutor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { createInertHost } from '../../setup.js'

describe('executor factories', () => {
	it('creates a one-thread executor', () => {
		const executor = createSerialExecutor()
		expect(executor).toBeInstanceOf(SerialExecutor)
		expect(executor.shared).toBe(false)
	})

	it('creates a threaded executor over a host', () => {
		const executor = createThreadExecutor(createInertHost(2).host)
		expect(executor).toBeInstanceOf(ThreadExecutor)
		expect(executor.shared).toBe(true)
	})
})
