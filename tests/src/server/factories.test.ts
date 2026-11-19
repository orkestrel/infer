import { createNodeThreadHost, NodeThreadHost } from '@src/server'
import { describe, expect, it } from 'vitest'

describe('server factories', () => {
	it('creates a worker_threads host of the size asked for', () => {
		const host = createNodeThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(NodeThreadHost)
		expect(host.size).toBe(3)
	})
})
