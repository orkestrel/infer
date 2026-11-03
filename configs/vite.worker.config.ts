import { defineConfig } from 'vite'
import { resolve } from 'node:path'
import { appServer } from '../vite.config.ts'

export default defineConfig(
	appServer({
		build: {
			emptyOutDir: false,
			lib: {
				entry: resolve('app/server/workers/main.ts'),
				fileName: () => 'worker.cjs',
			},
		},
	}),
)
