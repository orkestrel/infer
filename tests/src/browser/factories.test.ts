import { createWebThreadHost, WebThreadHost } from '@src/browser'
import { describe, expect, it } from 'vitest'

describe('browser factories', () => {
	it('creates a Web Worker host of the size asked for', () => {
		const host = createWebThreadHost({ size: 3 })
		expect(host).toBeInstanceOf(WebThreadHost)
		expect(host.size).toBe(3)
	})
})
