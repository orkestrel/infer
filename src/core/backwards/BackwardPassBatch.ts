import type { BackwardPassBatchInterface, BackwardPassBatchOptions } from '../types.js'
import { BACKWARD_LIMITS, FRAME_SLICE_MS } from '../constants.js'
import { checkSignal, yieldFrame } from '../helpers.js'

/**
 * Holds per-call WebGPU command-encoding state for one `GraphicsBackward` `accumulate` or `step`
 * invocation so in-progress encoders, coalesced compute passes, uniform slab cursors, and
 * cooperative frame slice timers stay scoped to the active call.
 *
 * @example
 * ```ts
 * const batch = new BackwardPassBatch(device, { slab: uniformSlab, host: uniformHost })
 * batch.flush()
 * ```
 */
export class BackwardPassBatch implements BackwardPassBatchInterface {
	readonly #device: GPUDevice
	readonly #slab: GPUBuffer
	readonly #host: Uint32Array
	#encoder: GPUCommandEncoder | undefined
	#pass: GPUComputePassEncoder | undefined
	#slot = 0
	#slice = performance.now()

	/**
	 * Creates a fresh per-call batch encoder over a device and preallocated uniform staging slab.
	 *
	 * @param device - The live WebGPU device receiving encoded commands
	 * @param options - The GPU uniform slab and host-side `Uint32Array` staging buffer
	 */
	constructor(device: GPUDevice, options: BackwardPassBatchOptions) {
		this.#device = device
		this.#slab = options.slab
		this.#host = options.host
	}

	/** Ends the active coalesced compute pass before non-compute encoder commands or submission. */
	end(): void {
		if (this.#pass === undefined) return
		this.#pass.end()
		this.#pass = undefined
	}

	/** Opens or returns the active command encoder with no open compute pass, flushing if the uniform slab is full. */
	prepare(): GPUCommandEncoder {
		this.end()
		if (this.#slot >= BACKWARD_LIMITS.uniformCapacity) {
			this.flush()
		}
		if (this.#encoder === undefined) {
			this.#encoder = this.#device.createCommandEncoder()
		}
		return this.#encoder
	}

	/** Opens or returns the active coalesced compute pass, flushing first if the uniform slab is full. */
	open(): GPUComputePassEncoder {
		if (this.#slot >= BACKWARD_LIMITS.uniformCapacity) {
			this.flush()
		}
		if (this.#encoder === undefined) {
			this.#encoder = this.#device.createCommandEncoder()
		}
		if (this.#pass === undefined) {
			this.#pass = this.#encoder.beginComputePass()
		}
		return this.#pass
	}

	/**
	 * Stages uniform parameters into the next 256-byte slot and returns its dynamic byte offset.
	 *
	 * @param parameters - Unsigned 32-bit uniform words for one compute dispatch
	 * @returns The byte offset of the staged uniform slot in the uniform slab
	 */
	stage(parameters: readonly number[]): number {
		if (this.#slot >= BACKWARD_LIMITS.uniformCapacity) {
			this.flush()
		}
		const slot = this.#slot
		this.#slot += 1
		const base = slot * BACKWARD_LIMITS.uniformWords
		for (let i = 0; i < parameters.length; i += 1) {
			this.#host[base + i] = parameters[i] ?? 0
		}
		return slot * BACKWARD_LIMITS.uniformStride
	}

	/** Uploads staged uniforms and submits the active command encoder batch. */
	flush(): void {
		this.end()
		if (this.#encoder === undefined) {
			this.#slot = 0
			return
		}
		if (this.#slot > 0) {
			this.#device.queue.writeBuffer(
				this.#slab,
				0,
				this.#host.buffer,
				0,
				this.#slot * BACKWARD_LIMITS.uniformStride,
			)
		}
		this.#device.queue.submit([this.#encoder.finish()])
		this.#encoder = undefined
		this.#slot = 0
	}

	/**
	 * Yields cooperatively when the current main-thread slice exceeds `FRAME_SLICE_MS` and checks
	 * `signal` for cancellation.
	 *
	 * @param signal - Cancels the pass; rejects with `ABORT` when aborted
	 */
	async pause(signal?: AbortSignal): Promise<void> {
		if (performance.now() - this.#slice > FRAME_SLICE_MS) {
			await yieldFrame()
			this.#slice = performance.now()
		}
		checkSignal(signal, 'The backward pass')
	}
}
