// The forward worker's module for the source tests: a thread forward's worker imports this entry by
// address and calls its `createForwardWorker`. Node runs it by type stripping, outside Vite, so it
// imports installed packages and `node:` modules only, and loads the server face from its
// TypeScript source through Vite's `runnerImport`, which resolves the source tree's `@src` aliases
// and its `.js` specifiers of `.ts` files. `runnerImport` closes its environment once the import
// resolves, so nothing after it imports lazily; learn's sources hold no dynamic import.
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

// A module namespace is no plain record, so the read narrows by `in` rather than through `isRecord`.
export const createForwardWorker: unknown =
	typeof module === 'object' && module !== null && 'createForwardWorker' in module
		? module.createForwardWorker
		: undefined
