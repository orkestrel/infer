// The backward worker's module for source tests: mirrors tests/fixtures/forward.ts.
import { fileURLToPath } from 'node:url'
import { runnerImport } from 'vite'

const { module } = await runnerImport<unknown>(
	fileURLToPath(new URL('../../src/server/index.ts', import.meta.url)),
	{
		root: fileURLToPath(new URL('../../', import.meta.url)),
		logLevel: 'error',
		clearScreen: false,
		resolve: {
			alias: {
				'@src/core': fileURLToPath(new URL('../../src/core/index.ts', import.meta.url)),
				'@src/server': fileURLToPath(new URL('../../src/server/index.ts', import.meta.url)),
			},
		},
	},
)

export const createBackwardWorker: unknown =
	typeof module === 'object' && module !== null && 'createBackwardWorker' in module
		? module.createBackwardWorker
		: undefined
