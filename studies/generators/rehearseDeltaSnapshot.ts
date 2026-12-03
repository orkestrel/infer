// Rehearses ROADMAP.md item 32 (resting-only F16 DeltaState prefix snapshots with F32 overflow
// fallback and Widrow-Hoff error contraction) and verifies real Qwen3.5-0.8B prefix-hit parity
// when invoked with --live after Step 6b Unit 1 builds.
// Run offline micro-probe: node studies/generators/rehearseDeltaSnapshot.ts
// Run live real-model check: node studies/generators/rehearseDeltaSnapshot.ts --live --out tmp/units/s6b-delta-snapshot.json
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const DELTA_MAX_F16 = 65_504
const ABS_MASK = 0x7fff_ffff
const F16_MAX_BITS = 0x477f_e000
const CONTRACTION_STEPS = 32
const READ_ERROR_LIMIT = 5e-4
const BYTE_RATIO_LIMIT = 0.52

function readF32Bits(value: number): number {
	return new Uint32Array(Float32Array.of(value).buffer)[0] ?? 0
}

function narrowF16Bits(bits: number): number {
	const sign = (bits >>> 16) & 0x8000
	const exponent = (bits >>> 23) & 0xff
	const fraction = bits & 0x7f_ffff
	if (exponent === 0xff) return sign | (fraction === 0 ? 0x7c00 : 0x7e00)
	if (exponent > 142) return sign | 0x7c00
	const normal = exponent > 112
	const shift = normal ? 13 : 126 - exponent
	if (shift > 24) return sign
	const significand = normal ? ((exponent - 112) << 23) | fraction : fraction | 0x80_0000
	const quotient = significand >>> shift
	const rest = significand & ((1 << shift) - 1)
	const halfway = 1 << (shift - 1)
	const round = rest > halfway || (rest === halfway && (quotient & 1) === 1) ? 1 : 0
	return sign | (quotient + round)
}

function widenF16Bits(bits: number): number {
	const sign = (bits & 0x8000) << 16
	const exponent = (bits >>> 10) & 0x1f
	const fraction = bits & 0x03ff
	if (exponent === 0) {
		if (fraction === 0) return sign
		const shift = Math.clz32(fraction) - 21
		return sign | ((113 - shift) << 23) | (((fraction << shift) & 0x03ff) << 13)
	}
	if (exponent === 31) {
		return sign | 0x7f80_0000 | (fraction === 0 ? 0 : 0x0040_0000 | (fraction << 13))
	}
	return sign | ((exponent + 112) << 23) | (fraction << 13)
}

function encodeProbeF16(values: Float32Array): Uint16Array | Float32Array {
	const view = new Uint32Array(values.buffer, values.byteOffset, values.length)
	for (let index = 0; index < view.length; index += 1) {
		if (((view[index] ?? 0) & ABS_MASK) > F16_MAX_BITS) {
			return Float32Array.from(values)
		}
	}
	const out = new Uint16Array(values.length)
	for (let index = 0; index < view.length; index += 1) {
		out[index] = narrowF16Bits(view[index] ?? 0)
	}
	return out
}

function decodeProbeF16(encoded: Uint16Array | Float32Array): Float32Array {
	if (encoded instanceof Float32Array) return Float32Array.from(encoded)
	const out = new Float32Array(encoded.length)
	const view = new Uint32Array(out.buffer, out.byteOffset, out.length)
	for (let index = 0; index < encoded.length; index += 1) {
		view[index] = widenF16Bits(encoded[index] ?? 0)
	}
	return out
}

function createNextPrng(seed: number): () => number {
	const state = Uint32Array.of(seed >>> 0)
	return () => {
		const next = (Math.imul(state[0] ?? 0, 1_664_525) + 1_013_904_223) >>> 0
		state[0] = next
		return next / 4_294_967_296
	}
}

function computeFrobeniusNorm(values: Float32Array): number {
	let sum = 0
	for (let index = 0; index < values.length; index += 1) {
		const item = values[index] ?? 0
		sum += item * item
	}
	return Math.sqrt(sum)
}

function stepDeltaMatrix(
	matrix: Float32Array,
	size: number,
	nextRand: () => number,
	gamma: number,
	beta: number,
): void {
	const key = new Float32Array(size)
	let normSq = 0
	for (let index = 0; index < size; index += 1) {
		const v = nextRand() * 2 - 1
		key[index] = v
		normSq += v * v
	}
	const inv = 1 / Math.sqrt(normSq)
	for (let index = 0; index < size; index += 1) {
		key[index] = (key[index] ?? 0) * inv
	}
	for (let row = 0; row < size; row += 1) {
		let dot = 0
		for (let col = 0; col < size; col += 1) {
			dot += (matrix[row * size + col] ?? 0) * (key[col] ?? 0)
		}
		for (let col = 0; col < size; col += 1) {
			matrix[row * size + col] = Math.fround(
				gamma * ((matrix[row * size + col] ?? 0) - beta * dot * (key[col] ?? 0)),
			)
		}
	}
}

function runSyntheticProbe(): {
	readonly resting: {
		readonly byteRatio: number
		readonly maxRelReadError: number
		readonly frobeniusRelError: number
		readonly contractionRatio: number
		readonly overflowFallbackPreserved: boolean
	}
	readonly controls: {
		readonly everyStepNarrowRatio: number
		readonly unstableBetaRatio: number
	}
	readonly ok: boolean
} {
	const size = 64
	const rand = createNextPrng(2026_06_32)
	const state = new Float32Array(size * size)
	for (let index = 0; index < state.length; index += 1) {
		state[index] = Math.fround((rand() * 2 - 1) * 1.5)
	}
	const f32Bytes = state.byteLength
	const snapshot = encodeProbeF16(state)
	const restored = decodeProbeF16(snapshot)
	const byteRatio = snapshot.byteLength / f32Bytes
	let maxDiff = 0
	let maxAbs = 0
	let errSq = 0
	for (let index = 0; index < state.length; index += 1) {
		const target = state[index] ?? 0
		const diff = Math.abs((restored[index] ?? 0) - target)
		if (diff > maxDiff) maxDiff = diff
		if (Math.abs(target) > maxAbs) maxAbs = Math.abs(target)
		errSq += diff * diff
	}
	const baseNorm = computeFrobeniusNorm(state)
	const maxRelReadError = maxDiff / Math.max(1e-12, maxAbs)
	const frobeniusRelError = Math.sqrt(errSq) / Math.max(1e-12, baseNorm)

	// Check Widrow-Hoff contraction: active F32 steps shrink snapshot error E_t.
	const exact = Float32Array.from(state)
	const shadowed = Float32Array.from(restored)
	let initialSq = 0
	for (let index = 0; index < exact.length; index += 1) {
		const d = (shadowed[index] ?? 0) - (exact[index] ?? 0)
		initialSq += d * d
	}
	const initialError = Math.sqrt(initialSq)
	for (let step = 0; step < CONTRACTION_STEPS; step += 1) {
		const r2 = createNextPrng(9911 + step)
		const r3 = createNextPrng(9911 + step)
		stepDeltaMatrix(exact, size, r2, 0.97, 0.5)
		stepDeltaMatrix(shadowed, size, r3, 0.97, 0.5)
	}
	let finalSq = 0
	for (let index = 0; index < exact.length; index += 1) {
		const d = (shadowed[index] ?? 0) - (exact[index] ?? 0)
		finalSq += d * d
	}
	const finalError = Math.sqrt(finalSq)
	const contractionRatio = finalError / Math.max(1e-12, initialError)

	// Overflow / NaN fallback check: any |v| > 65504 or non-finite keeps exact F32 copy.
	const overflowInput = Float32Array.of(1.5, -70_000, Number.POSITIVE_INFINITY, DELTA_MAX_F16)
	const fallback = encodeProbeF16(overflowInput)
	const decodedFallback = decodeProbeF16(fallback)
	const overflowFallbackPreserved =
		fallback instanceof Float32Array &&
		readF32Bits(decodedFallback[1] ?? 0) === readF32Bits(overflowInput[1] ?? 0) &&
		decodedFallback[3] === DELTA_MAX_F16

	// Negative control 1: narrowing every step grows error past contraction bound.
	const controlExact = Float32Array.from(state)
	const controlShadow = Float32Array.from(restored)
	for (let step = 0; step < CONTRACTION_STEPS; step += 1) {
		stepDeltaMatrix(controlExact, size, createNextPrng(7711 + step), 0.999, 0.5)
		stepDeltaMatrix(controlShadow, size, createNextPrng(7711 + step), 0.999, 0.5)
		controlShadow.set(decodeProbeF16(encodeProbeF16(controlShadow)))
	}
	let everyStepError = 0
	for (let index = 0; index < controlExact.length; index += 1) {
		const d = (controlShadow[index] ?? 0) - (controlExact[index] ?? 0)
		everyStepError += d * d
	}
	const everyStepNarrowRatio = Math.sqrt(everyStepError) / Math.max(1e-12, initialError)

	// Negative control 2: unstable beta = 2.5 outside (0, 2) blows up contraction.
	const unstableExact = Float32Array.from(state)
	const unstableShadow = Float32Array.from(restored)
	for (let step = 0; step < CONTRACTION_STEPS; step += 1) {
		stepDeltaMatrix(unstableExact, size, createNextPrng(5511 + step), 1.0, 2.5)
		stepDeltaMatrix(unstableShadow, size, createNextPrng(5511 + step), 1.0, 2.5)
	}
	let unstableError = 0
	for (let index = 0; index < unstableExact.length; index += 1) {
		const d = (unstableShadow[index] ?? 0) - (unstableExact[index] ?? 0)
		unstableError += d * d
	}
	const unstableBetaRatio = Math.sqrt(unstableError) / Math.max(1e-12, initialError)

	const ok =
		byteRatio <= BYTE_RATIO_LIMIT &&
		maxRelReadError <= READ_ERROR_LIMIT &&
		contractionRatio <= 1 &&
		overflowFallbackPreserved &&
		everyStepNarrowRatio > 1 &&
		unstableBetaRatio > 1

	return {
		resting: {
			byteRatio: Number(byteRatio.toFixed(4)),
			maxRelReadError: Number(maxRelReadError.toExponential(3)),
			frobeniusRelError: Number(frobeniusRelError.toExponential(3)),
			contractionRatio: Number(contractionRatio.toFixed(4)),
			overflowFallbackPreserved,
		},
		controls: {
			everyStepNarrowRatio: Number(everyStepNarrowRatio.toFixed(4)),
			unstableBetaRatio: Number(unstableBetaRatio.toFixed(4)),
		},
		ok,
	}
}

async function runLiveCheck(): Promise<{
	readonly f32Bytes: number
	readonly f16SnapshotBytes: number
	readonly snapshotRatio: number
	readonly f32SchedulerBytes: number
	readonly f16SchedulerBytes: number
	readonly maxRelReadError: number
	readonly tokensMatched: boolean
	readonly exactTokens: readonly number[]
	readonly f16Tokens: readonly number[]
	readonly hitsF32: number
	readonly hitsF16: number
	readonly ok: boolean
}> {
	const modelPath = resolve('tmp', 'ref', 'qwen35', 'model.gguf')
	if (!existsSync(modelPath)) {
		throw new Error(`Missing real reference model at ${modelPath}`)
	}
	const infer = await import('@orkestrel/infer')
	const server = await import('@orkestrel/infer/server')
	const source = await server.createFileSource(modelPath)
	const [bytes, digest, header] = await infer.readGGUFFile(source, 'Snapshot rehearsal')
	const architecture = infer.readArchitecture(header.metadata)
	const tokenizer = infer.createTokenizer(header.metadata)
	const limit = 96
	const weights = infer.computeWeightLayout(architecture, limit, header.tensors)
	const prefix = Array.from(
		tokenizer.encode(
			'The history of the printing press begins in the fifteenth century when Johannes Gutenberg built movable metal type.',
		),
	)
	const extension = Array.from(
		tokenizer.encode(' Within fifty years presses operated across Europe.'),
	)
	const fullPrompt = [...prefix, ...extension]

	const runArm = async (cache: 'F32' | 'F16') => {
		const host = server.createNodeThreadHost({ size: 8 })
		const executor = infer.createThreadExecutor(host)
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(weights.length / infer.MEMORY_PAGE),
			maximum: Math.ceil(weights.length / infer.MEMORY_PAGE),
			shared: executor.shared,
		})
		infer.writeWeights(memory, bytes, header, weights)
		const module = infer.compileKernel(false, executor.shared)
		const context = {
			memory,
			strict: false,
			architecture,
			limit,
			...(module === undefined ? {} : { module }),
		}
		await executor.start(context)
		const forward = infer.createKernelForward({ context, weights, executor })
		const scheduler = infer.createBatchScheduler({
			forward,
			tokenizer,
			architecture,
			digest,
			limit,
			slots: 2,
			block: 16,
			chunk: 64,
			cache,
			prefixes: 4,
		})
		try {
			await scheduler.predict(prefix)
			const tokens: number[] = []
			for await (const token of scheduler.generate(fullPrompt, { limit: 8 })) {
				tokens.push(token)
			}
			const stats = scheduler.stats()
			return { tokens, stats }
		} finally {
			await scheduler.destroy()
			await forward.destroy()
			await executor.destroy()
		}
	}

	const f32Arm = await runArm('F32')
	const f16Arm = await runArm('F16')
	const deltaCount = infer.computeMixers(architecture).filter((mixer) => mixer === 'delta').length
	const [windowSize, matrixSize] = infer.computeDeltaStateSizes(architecture)
	const oneStateBytes = deltaCount * (windowSize + matrixSize) * Float32Array.BYTES_PER_ELEMENT
	const sampleState = {
		past: prefix.length,
		windows: Array.from({ length: deltaCount }, (_, idx) =>
			Float32Array.from({ length: windowSize }, (__, at) => ((idx + at) % 17) * 0.01 - 0.08),
		),
		matrices: Array.from({ length: deltaCount }, (_, idx) =>
			Float32Array.from({ length: matrixSize }, (__, at) => ((idx + at) % 29) * 0.005 - 0.07),
		),
	}
	const snap = infer.encodeDeltaSnapshot(sampleState)
	const restored = {
		past: 0,
		windows: Array.from({ length: deltaCount }, () => new Float32Array(windowSize)),
		matrices: Array.from({ length: deltaCount }, () => new Float32Array(matrixSize)),
	}
	infer.decodeDeltaSnapshot(snap, restored)
	const f16SnapshotBytes = infer.computeDeltaSnapshotBytes(snap)
	let maxDiff = 0
	let maxAbs = 0
	for (let layer = 0; layer < deltaCount; layer += 1) {
		const srcM = sampleState.matrices[layer]
		const dstM = restored.matrices[layer]
		if (srcM === undefined || dstM === undefined) continue
		for (let at = 0; at < srcM.length; at += 1) {
			const v = srcM[at] ?? 0
			if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v)
			const diff = Math.abs((dstM[at] ?? 0) - v)
			if (diff > maxDiff) maxDiff = diff
		}
	}
	const maxRelReadError = maxDiff / Math.max(1e-12, maxAbs)
	const snapshotRatio = f16SnapshotBytes / oneStateBytes
	const tokensMatched =
		f32Arm.tokens.length === f16Arm.tokens.length &&
		f32Arm.tokens.every((token, index) => token === f16Arm.tokens[index])
	const ok =
		snapshotRatio <= BYTE_RATIO_LIMIT &&
		maxRelReadError <= READ_ERROR_LIMIT &&
		tokensMatched &&
		f16Arm.stats.hits > 0 &&
		f16Arm.stats.bytes < f32Arm.stats.bytes

	return {
		f32Bytes: oneStateBytes,
		f16SnapshotBytes,
		snapshotRatio: Number(snapshotRatio.toFixed(4)),
		f32SchedulerBytes: f32Arm.stats.bytes,
		f16SchedulerBytes: f16Arm.stats.bytes,
		maxRelReadError: Number(maxRelReadError.toExponential(3)),
		tokensMatched,
		exactTokens: f32Arm.tokens,
		f16Tokens: f16Arm.tokens,
		hitsF32: f32Arm.stats.hits,
		hitsF16: f16Arm.stats.hits,
		ok,
	}
}

async function main(): Promise<void> {
	const { values } = parseArgs({
		options: {
			live: { type: 'boolean', default: false },
			out: { type: 'string' },
		},
	})
	const synthetic = runSyntheticProbe()
	const live = values.live ? await runLiveCheck() : undefined
	const report = {
		synthetic,
		...(live === undefined ? {} : { live }),
		ok: synthetic.ok && (live === undefined || live.ok),
	}
	if (values.out !== undefined) {
		const target = resolve(values.out)
		mkdirSync(dirname(target), { recursive: true })
		writeFileSync(target, `${JSON.stringify(report, null, '\t')}\n`)
	}
	console.info(JSON.stringify(report, null, '\t'))
	if (!report.ok) {
		process.exitCode = 1
	}
}

void main()
