import type {
	PassBindCacheInterface,
	PassBindCacheOptions,
	PassBindInput,
	PassBindTarget,
} from '../types.js'

/**
 * Caches WebGPU group-0 storage and group-1 uniform `GPUBindGroup` instances keyed by pipeline,
 * invalidation epoch, and byte slices for `GraphicsForward` and `GraphicsBackward`.
 *
 * @example
 * ```ts
 * const cache = new PassBindCache({ limit: 32_768 })
 * cache.clear('storage')
 * ```
 */
export class PassBindCache implements PassBindCacheInterface {
	readonly #storage = new Map<string, GPUBindGroup>()
	readonly #uniform = new Map<string, GPUBindGroup>()
	readonly #limit: number | undefined

	/**
	 * Creates a bind-group cache with an optional maximum uniform-entry cap.
	 *
	 * @param options - Optional bind-group cache configuration (`limit`)
	 */
	constructor(options?: PassBindCacheOptions) {
		this.#limit = options?.limit
	}

	/**
	 * Encodes one compute dispatch into an open pass using cached group-0 storage and group-1
	 * uniform bind groups.
	 *
	 * @param device - The live WebGPU device used to create uncached bind groups
	 * @param pass - The open compute pass encoder to dispatch into
	 * @param input - Pipeline, cache key, storage bindings, uniform slice, and workgroup counts
	 */
	encode(device: GPUDevice, pass: GPUComputePassEncoder, input: PassBindInput): void {
		const { pipeline, key, storage, uniform, groups } = input
		const storageKey = `${key}|${storage.epoch}|${storage.bindings
			.map((binding) => `${binding.buffer}:${binding.offset}:${binding.size}`)
			.join(',')}`
		const cachedStorage = this.#storage.get(storageKey)
		const storageGroup =
			cachedStorage ??
			device.createBindGroup({
				layout: pipeline.getBindGroupLayout(0),
				entries: storage.bindings.map((binding, index) => ({
					binding: index,
					resource: {
						buffer: storage.resolve(binding.buffer),
						offset: binding.offset,
						size: binding.size,
					},
				})),
			})
		if (cachedStorage === undefined) {
			this.#storage.set(storageKey, storageGroup)
		}
		const uniformKey = `${key}|${uniform.epoch}|${uniform.offset}:${uniform.size}`
		const cachedUniform = this.#uniform.get(uniformKey)
		const uniformGroup =
			cachedUniform ??
			device.createBindGroup({
				layout: pipeline.getBindGroupLayout(1),
				entries: [
					{
						binding: 0,
						resource: { buffer: uniform.buffer, offset: uniform.offset, size: uniform.size },
					},
				],
			})
		if (cachedUniform === undefined) {
			if (this.#limit !== undefined && this.#uniform.size >= this.#limit) {
				this.#uniform.clear()
			}
			this.#uniform.set(uniformKey, uniformGroup)
		}
		pass.setPipeline(pipeline)
		pass.setBindGroup(0, storageGroup)
		pass.setBindGroup(1, uniformGroup)
		const [x, y, z] = groups
		pass.dispatchWorkgroups(x, y, z)
	}

	/**
	 * Clears cached storage bind groups, uniform bind groups, or both when `target` is omitted.
	 *
	 * @param target - Optional bind-group table to invalidate; clears both when omitted
	 */
	clear(target?: PassBindTarget): void {
		if (target !== 'uniform') {
			this.#storage.clear()
		}
		if (target !== 'storage') {
			this.#uniform.clear()
		}
	}
}
