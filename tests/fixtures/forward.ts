// The forward worker's module for the source tests: a thread forward's worker imports this entry by
// address and calls its `createForwardWorker` with the port and its `createNodeThreadHost`. Node
// runs it by type stripping, outside Vite, so it imports installed packages and `node:` modules
// only, and loads the core and server faces from their TypeScript source through Vite's
// `runnerImport`, which resolves the source tree's `@src` aliases and its `.js` specifiers of `.ts`
// files. `runnerImport` closes its environment when the import resolves, so nothing after it
// imports lazily; learn's sources hold no dynamic import.
import { fileURLToPath } from 'node:url'
import { runnerImport } from 'vite'

/**
 * Reads one named export of a module namespace, which is no plain record, so the read narrows by
 * `in` rather than through `isRecord`.
 *
 * @param module - The module namespace
 * @param name - The export's name
 * @returns The export, or undefined where the module holds none
 */
function readExport(module: unknown, name: string): unknown {
	return typeof module === 'object' && module !== null && name in module
		? Reflect.get(module, name)
		: undefined
}

const options = {
	root: fileURLToPath(new URL('../../', import.meta.url)),
	logLevel: 'error',
	clearScreen: false,
	resolve: {
		alias: {
			'@src/core': fileURLToPath(new URL('../../src/core/index.ts', import.meta.url)),
			'@src/server': fileURLToPath(new URL('../../src/server/index.ts', import.meta.url)),
		},
	},
} as const

const core = await runnerImport<unknown>(
	fileURLToPath(new URL('../../src/core/index.ts', import.meta.url)),
	options,
)
const server = await runnerImport<unknown>(
	fileURLToPath(new URL('../../src/server/index.ts', import.meta.url)),
	options,
)

export const createForwardWorker: unknown = readExport(core.module, 'createForwardWorker')

export const createNodeThreadHost: unknown = readExport(server.module, 'createNodeThreadHost')
