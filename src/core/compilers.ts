import { buildKernel } from './helpers.js'

/**
 * Compiles the kernel module for one mode and one memory sharing, or returns undefined where the
 * host refuses its bytes.
 *
 * @remarks
 * The host refuses the bytes when `WebAssembly.validate` returns false: a host without fixed-width
 * SIMD refuses both modes, and a host without relaxed SIMD refuses the fast mode. An executor whose
 * context carries no module then runs the TypeScript reference kernels.
 *
 * @param strict - If `true`, compiles the strict mode; if `false`, the fast mode
 * @param shared - If `true`, the module imports a shared memory, for a thread executor; if `false`,
 * an unshared one, for a serial executor
 * @returns The compiled module, or undefined when the host refuses it
 *
 * @example
 * ```ts
 * const module = compileKernel(false, true)
 * await executor.start({ memory, module, strict: false, architecture, limit: 128 })
 * ```
 */
export function compileKernel(strict: boolean, shared: boolean): WebAssembly.Module | undefined {
	const bytes = buildKernel(strict, shared)
	if (WebAssembly.validate(bytes)) return new WebAssembly.Module(bytes)
	if (!strict) {
		const fallback = buildKernel(false, shared, false)
		if (WebAssembly.validate(fallback)) return new WebAssembly.Module(fallback)
	}
	return undefined
}
