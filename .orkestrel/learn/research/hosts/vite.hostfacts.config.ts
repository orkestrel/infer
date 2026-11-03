import { defineConfig } from 'vitest/config'
import { setupBrowser } from '../../vite.config.js'

export default defineConfig({
	test: {
		projects: [
			setupBrowser({
				test: {
					name: { label: 'hostfacts', color: 'blue' },
					include: ['tmp/probes/hostchromium.test.ts'],
					exclude: ['tests/**'],
				},
			}),
		],
	},
})
