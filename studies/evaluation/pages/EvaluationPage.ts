import type { AdapterInterface, BackboneInterface } from '@orkestrel/infer'
import type { EvaluationReading, EvaluationStep, PageInput, ParityWindow } from '../types.ts'
import { encodeBase64 } from '@orkestrel/codec'
import {
	createAdapter,
	createBackbone,
	createGraphicsForward,
	createHTTPSource,
	createSerialExecutor,
	readDeviceLimits,
	resolveRequiredFeatures,
	resolveRequiredLimits,
} from '@orkestrel/infer'
import { EVALUATION_PROFILE } from '../constants.ts'
import { ForwardMeter } from '../meters/ForwardMeter.ts'
import { ParityReader } from '../readers/ParityReader.ts'
import { StepRunner } from '../runners/StepRunner.ts'

/**
 * Runs the browser half of an evaluation: one WebGPU device, one backbone under the locked profile,
 * and the packs its arms bind.
 *
 * @remarks
 * `load` creates the backbone over a graphics forward with a `Q8_0` cache, the profile's adapter
 * pool, and one binding, and refuses a base or a pack whose digest differs from the one the session
 * declared, or a pack bound to another base. `step` runs one evaluation step; `read` returns a
 * window's logits as base64 F32 rows, so they cross to the host unchanged.
 *
 * @example
 * ```ts
 * const page = new EvaluationPage()
 * await page.load(input)
 * const reading = await page.step(step)
 * ```
 */
export class EvaluationPage {
	#device: GPUDevice | undefined
	#backbone: BackboneInterface | undefined
	#runner: StepRunner | undefined

	/** Loads the base and every pack, and returns what the device and the backbone report. */
	async load(input: PageInput): Promise<unknown> {
		if (this.#backbone !== undefined) throw new Error('The page already holds a backbone.')
		const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
		if (adapter === null) throw new Error('The page has no WebGPU adapter.')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
			requiredFeatures: [...resolveRequiredFeatures(adapter)],
		})
		this.#device = device
		const meter = new ForwardMeter()
		const started = performance.now()
		const backbone = await createBackbone(await createHTTPSource(input.url), {
			executor: createSerialExecutor(),
			strict: false,
			limit: input.context,
			bindings: EVALUATION_PROFILE.bindings,
			prefixes: input.prefixes,
			forward: async (options, signal) =>
				meter.watch(
					await createGraphicsForward(
						{
							...options,
							device,
							cache: EVALUATION_PROFILE.cache,
							adapters: EVALUATION_PROFILE.adapters,
							budget: EVALUATION_PROFILE.budget,
						},
						signal,
					),
				),
		})
		this.#backbone = backbone
		if (backbone.digest !== input.sha256) {
			throw new Error(
				`The base digests to ${backbone.digest}; the session declared ${input.sha256}.`,
			)
		}
		const packs: Array<readonly [string, AdapterInterface]> = []
		for (const pack of input.packs) {
			const loaded = await createAdapter(await createHTTPSource(pack.url), { backbone })
			if (loaded.digest !== pack.sha256 || loaded.base !== backbone.digest) {
				throw new Error(
					`The pack ${pack.label} digests to ${loaded.digest} over the base ${String(loaded.base)}; the session declared ${pack.sha256} over ${backbone.digest}.`,
				)
			}
			packs.push([pack.label, loaded])
		}
		this.#runner = new StepRunner({ backbone, meter, packs: new Map(packs) })
		const { vendor, architecture, device: name, description } = adapter.info
		return {
			loadMs: performance.now() - started,
			digest: backbone.digest,
			architecture: backbone.architecture,
			limit: backbone.limit,
			profile: EVALUATION_PROFILE,
			adapter: { vendor, architecture, device: name, description },
			isolated: crossOriginIsolated,
			userAgent: navigator.userAgent,
		}
	}

	/** Runs one step. */
	async step(step: EvaluationStep): Promise<EvaluationReading> {
		if (this.#runner === undefined) throw new Error('The page holds no backbone.')
		return this.#runner.execute(step)
	}

	/** Returns a window's logits at its positions, each row as base64 little-endian F32. */
	async read(window: Pick<ParityWindow, 'tokens' | 'positions'>): Promise<readonly string[]> {
		if (this.#backbone === undefined) throw new Error('The page holds no backbone.')
		const rows = await new ParityReader(this.#backbone).read(window)
		return rows.map((row) =>
			encodeBase64(new Uint8Array(row.buffer, row.byteOffset, row.byteLength)),
		)
	}

	/** Destroys the backbone, then the device. */
	async destroy(): Promise<void> {
		await this.#backbone?.destroy()
		this.#device?.destroy()
		this.#backbone = undefined
		this.#runner = undefined
		this.#device = undefined
	}
}
