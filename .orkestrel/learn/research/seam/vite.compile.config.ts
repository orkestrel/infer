import { defineConfig } from 'vitest/config'
import { setupBrowser } from '../../vite.config.js'

export default defineConfig({
	test: {
		projects: [
			setupBrowser({
				test: {
					name: { label: 'compile', color: 'blue' },
					include: ['tmp/probes/compilechromium.test.ts'],
					exclude: ['tests/**'],
				},
			}),
		],
	},
})
