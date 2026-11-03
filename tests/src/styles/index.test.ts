import sheet from '../../../dist/src/styles/index.css?raw'
import { adoptSheet, readLayerNames } from '@orkestrel/test/browser'
import { describe, expect, it } from 'vitest'

describe('styles entry', () => {
	it('opens with the declared cascade order', () => {
		const adopted = adoptSheet(sheet)
		try {
			expect(adopted.sheet.cssRules[0]?.cssText).toBe(
				'@layer theme, reset, base, elements, components, utilities;',
			)
			expect(readLayerNames(adopted.sheet).slice(0, 6)).toEqual([
				'theme',
				'reset',
				'base',
				'elements',
				'components',
				'utilities',
			])
		} finally {
			adopted.release()
		}
	})
})
