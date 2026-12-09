import { createPNGEncoder } from '@orkestrel/image'
import { captureError, requireValue } from '@orkestrel/test'
import {
	computeWGSLErf,
	computeWGSLPhilox,
	createWGSLSession,
	narrowWGSLBFloat,
	narrowWGSLHalf,
	renderWGSLProgram,
	widenWGSLBFloat,
} from '@orkestrel/wgsl'
import type { WGSLProgram } from '@orkestrel/wgsl'
import type { DiffuserArchitecture, DiffuserProgress, GGUFFormat } from '@src/core'
import {
	CLIPTokenizer,
	computeDiffuserLayout,
	createDiffuser,
	createDiffuserAdapter,
	createGraphicsDiffuser,
	createPassBuffer,
	decodeQ4K,
	decodeQ50,
	decodeQ6K,
	decodeQ80,
	Diffuser,
	DIFFUSER_HEAD_LIMIT,
	DIFFUSER_NOISE_KEY,
	DIFFUSER_NOISE_STREAM,
	DIFFUSER_SHADERS,
	DIFFUSER_STEP_STREAM,
	digestBytes,
	GGUF_FORMATS,
	GraphicsDiffuser,
	isInferError,
	loadDiffuserSource,
	MemorySource,
	packDiffuserWeights,
	readDeviceLimits,
	readDiffuserComponent,
	readDiffuserSafetensors,
	readShaderFeatures,
	resolveDiffuserSchedule,
	resolveRequiredFeatures,
	resolveRequiredLimits,
	sampleDiffuserNoise,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildDiffuserEncoderBundle,
	buildDiffuserFixture,
	buildDiffuserLoRASafetensors,
	buildDiffuserTensorData,
	buildFixtureSafetensors,
	buildSyntheticMask,
	buildSyntheticRaster,
	CLIP_FIXTURE_MERGES,
	CLIP_FIXTURE_TOKENS,
	computeReferenceCLIP,
	computeReferenceUNet,
	computeReferenceVAE,
	convertNCHWToRGB,
	listUNetResNetSpecs,
	listVAEResNetSpecs,
	transposeSequenceToNCHW,
} from '../../../setup.js'
import { openPassDevice, recordDevice } from '../../../setupBrowser.js'

describe('DIFFUSER_SHADERS WebGPU', () => {
	it('compiles and prepares all 21 diffusion shaders with zero compilation errors across every extension combination the adapter grants', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const features = readShaderFeatures(adapter, false)
		const device = await adapter.requestDevice({
			requiredFeatures: [...resolveRequiredFeatures(adapter)],
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())

		const shaders: readonly WGSLProgram[] = Object.values(DIFFUSER_SHADERS).flatMap(
			(entry): readonly WGSLProgram[] => ('entry' in entry ? [entry] : Object.values(entry)),
		)
		expect(shaders).toHaveLength(21)

		const combinations = [
			{ f16: false, subgroups: false },
			...(features.f16 ? [{ f16: true, subgroups: false }] : []),
			...(features.subgroups ? [{ f16: false, subgroups: true }] : []),
			...(features.f16 && features.subgroups ? [{ f16: true, subgroups: true }] : []),
		]

		for (const extensions of combinations) {
			const session = createWGSLSession(device, { extensions })
			onTestFinished(() => session.destroy())

			for (const program of shaders) {
				const code = renderWGSLProgram(program, { extensions })
				const module = device.createShaderModule({ label: program.name, code })
				const info = await module.getCompilationInfo()
				const errors = info.messages.filter((message) => message.type === 'error')
				expect(errors, `${program.name} compilation errors`).toStrictEqual([])
				const pipeline = await device.createComputePipelineAsync({
					layout: 'auto',
					compute: { module, entryPoint: program.entry.name },
				})
				expect(pipeline.getBindGroupLayout(0)).toBeInstanceOf(GPUBindGroupLayout)
				const statement = await session.prepare(program)
				expect(statement.program.name).toBe(program.name)
			}
		}
	})

	it('generates uncorrelated CPU-matched Philox normal streams for noise and step and applies TAESD tanh clamping', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		const length = 16
		const seed = 42
		const step = 3
		const scale = 1.5
		const noiseBuffer = createPassBuffer(device, length * 4)
		const stepBuffer = createPassBuffer(device, length * 4)
		const predBuffer = createPassBuffer(device, length * 4)
		onTestFinished(() => {
			noiseBuffer.destroy()
			stepBuffer.destroy()
			predBuffer.destroy()
		})

		const noiseStmt = await session.prepare(DIFFUSER_SHADERS.noise)
		const stepStmt = await session.prepare(DIFFUSER_SHADERS.step)
		const batch = session.batch()
		batch.encode(
			noiseStmt.bind({ destination: { buffer: noiseBuffer } }),
			{ destination: 0, length, seed, step, scale },
			[1, 1, 1],
		)
		batch.encode(
			stepStmt.bind({ latent: { buffer: stepBuffer }, prediction: { buffer: predBuffer } }),
			{
				latent: 0,
				prediction: 0,
				length,
				seed,
				step,
				clamp: 0,
				state: 0,
				output: 0,
				noise: scale,
				shift: 0,
			},
			[1, 1, 1],
		)
		const readNoise = batch.read(noiseBuffer, 0, length * 4)
		const readStep = batch.read(stepBuffer, 0, length * 4)
		await batch.execute()

		const noiseActual = new Float32Array(await readNoise)
		const stepActual = new Float32Array(await readStep)
		const noiseExpected = new Float32Array(length)
		const stepExpected = new Float32Array(length)
		for (let block = 0; block < length / 4; block += 1) {
			const wNoise = computeWGSLPhilox(
				[block, step, DIFFUSER_NOISE_STREAM, 0],
				[seed, DIFFUSER_NOISE_KEY],
			)
			const wStep = computeWGSLPhilox(
				[block, step, DIFFUSER_STEP_STREAM, 0],
				[seed, DIFFUSER_NOISE_KEY],
			)
			for (const [words, target] of [
				[wNoise, noiseExpected],
				[wStep, stepExpected],
			] as const) {
				const r0 = Math.sqrt(-2 * Math.log(((words[0] >>> 9) + 0.5) * 1.1920928955078125e-7))
				const a0 = 6.283185307179586 * ((words[1] >>> 8) * 5.960464477539063e-8)
				const r1 = Math.sqrt(-2 * Math.log(((words[2] >>> 9) + 0.5) * 1.1920928955078125e-7))
				const a1 = 6.283185307179586 * ((words[3] >>> 8) * 5.960464477539063e-8)
				target[block * 4] = r0 * Math.cos(a0) * scale
				target[block * 4 + 1] = r0 * Math.sin(a0) * scale
				target[block * 4 + 2] = r1 * Math.cos(a1) * scale
				target[block * 4 + 3] = r1 * Math.sin(a1) * scale
			}
		}

		for (let i = 0; i < length; i += 1) {
			expect(Math.abs((noiseActual[i] ?? 0) - (noiseExpected[i] ?? 0))).toBeLessThanOrEqual(1e-4)
			expect(Math.abs((stepActual[i] ?? 0) - (stepExpected[i] ?? 0))).toBeLessThanOrEqual(1e-4)
		}
		const maxStreamDiff = noiseActual.reduce(
			(best, value, index) => Math.max(best, Math.abs(value - (stepActual[index] ?? 0))),
			0,
		)
		expect(maxStreamDiff).toBeGreaterThan(0.1)

		const clampBatch = session.batch()
		clampBatch.write({ buffer: stepBuffer }, new Float32Array([-6, -3, 0, 3, 6, 9, -9, 1.5]))
		clampBatch.encode(
			stepStmt.bind({ latent: { buffer: stepBuffer }, prediction: { buffer: predBuffer } }),
			{
				latent: 0,
				prediction: 0,
				length: 8,
				seed: 0,
				step: 0,
				clamp: 1,
				state: 1,
				output: 0,
				noise: 0,
				shift: 0.5,
			},
			[1, 1, 1],
		)
		const readClamp = clampBatch.read(stepBuffer, 0, 32)
		await clampBatch.execute()
		const clamped = new Float32Array(await readClamp)
		const clampInputs = [-6, -3, 0, 3, 6, 9, -9, 1.5]
		for (let i = 0; i < clampInputs.length; i += 1) {
			const expected = Math.tanh(((clampInputs[i] ?? 0) + 0.5) / 3) * 3
			expect(Math.abs((clamped[i] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
		}
	})

	it('executes attend at DIFFUSER_HEAD_LIMIT (512) for both bidirectional and causal attention to FP64 parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		const head = DIFFUSER_HEAD_LIMIT
		const count = 4
		const total = count * head
		const qData = new Float32Array(total)
		const kData = new Float32Array(total)
		const vData = new Float32Array(total)
		for (let i = 0; i < total; i += 1) {
			qData[i] = Math.sin(i * 0.13 + 1) * 0.25
			kData[i] = Math.cos(i * 0.17 + 2) * 0.25
			vData[i] = Math.sin(i * 0.23 - 0.5)
		}

		const qBuf = createPassBuffer(device, total * 4)
		const kBuf = createPassBuffer(device, total * 4)
		const vBuf = createPassBuffer(device, total * 4)
		const outBuf = createPassBuffer(device, total * 4)
		onTestFinished(() => {
			qBuf.destroy()
			kBuf.destroy()
			vBuf.destroy()
			outBuf.destroy()
		})

		const attendStmt = await session.prepare(DIFFUSER_SHADERS.attend)
		const binding = attendStmt.bind({
			queries: { buffer: qBuf },
			keys: { buffer: kBuf },
			values: { buffer: vBuf },
			destination: { buffer: outBuf },
		})
		const scale = 1 / Math.sqrt(head)

		for (const causal of [0, 1] as const) {
			const batch = session.batch()
			batch.write({ buffer: qBuf }, qData)
			batch.write({ buffer: kBuf }, kData)
			batch.write({ buffer: vBuf }, vData)
			batch.encode(
				binding,
				{
					queries: 0,
					keys: 0,
					values: 0,
					destination: 0,
					queriesStride: head,
					keysStride: head,
					valuesStride: head,
					destinationStride: head,
					queryCount: count,
					keyCount: count,
					heads: 1,
					head,
					causal,
					scale,
				},
				[count, 1, 1],
			)
			const readOut = batch.read(outBuf, 0, total * 4)
			await batch.execute()
			const actual = new Float32Array(await readOut)

			for (let q = 0; q < count; q += 1) {
				const kLimit = causal === 1 ? q + 1 : count
				const scores = Array.from({ length: kLimit }, (_, k) => {
					let dot = 0
					for (let d = 0; d < head; d += 1) {
						dot += (qData[q * head + d] ?? 0) * (kData[k * head + d] ?? 0)
					}
					return dot * scale
				})
				const peak = Math.max(...scores)
				const weights = scores.map((score) => Math.exp(score - peak))
				const sum = weights.reduce((acc, w) => acc + w, 0)
				for (let d = 0; d < head; d += 1) {
					let expected = 0
					for (let k = 0; k < kLimit; k += 1) {
						expected += ((weights[k] ?? 0) / sum) * (vData[k * head + d] ?? 0)
					}
					expect(Math.abs((actual[q * head + d] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
				}
			}
		}
	})

	it('executes multi-tile multi-head attend across 130 tokens and 2 heads of width 40 for both bidirectional and causal modes to FP64 parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		const count = 130
		const heads = 2
		const head = 40
		const stride = heads * head
		const total = count * stride
		const qData = new Float32Array(total)
		const kData = new Float32Array(total)
		const vData = new Float32Array(total)
		for (let t = 0; t < count; t += 1) {
			const ramp = (t / count) * 2.5
			for (let h = 0; h < heads; h += 1) {
				for (let d = 0; d < head; d += 1) {
					const idx = t * stride + h * head + d
					qData[idx] = Math.sin((t * 7 + h * 19 + d) * 0.11) * 0.4 + (h === 0 ? 0.35 : -0.35)
					kData[idx] =
						Math.cos((t * 5 + h * 13 + d) * 0.13) * 0.4 + (h === 0 ? ramp * 0.3 : -ramp * 0.3)
					vData[idx] = Math.sin((t * 3 + h * 29 + d) * 0.17) + h * 0.5
				}
			}
		}

		const qBuf = createPassBuffer(device, total * 4)
		const kBuf = createPassBuffer(device, total * 4)
		const vBuf = createPassBuffer(device, total * 4)
		const outBuf = createPassBuffer(device, total * 4)
		onTestFinished(() => {
			qBuf.destroy()
			kBuf.destroy()
			vBuf.destroy()
			outBuf.destroy()
		})

		const attendStmt = await session.prepare(DIFFUSER_SHADERS.attend)
		const binding = attendStmt.bind({
			queries: { buffer: qBuf },
			keys: { buffer: kBuf },
			values: { buffer: vBuf },
			destination: { buffer: outBuf },
		})
		const scale = 1 / Math.sqrt(head)

		for (const causal of [0, 1] as const) {
			const batch = session.batch()
			batch.write({ buffer: qBuf }, qData)
			batch.write({ buffer: kBuf }, kData)
			batch.write({ buffer: vBuf }, vData)
			batch.encode(
				binding,
				{
					queries: 0,
					keys: 0,
					values: 0,
					destination: 0,
					queriesStride: stride,
					keysStride: stride,
					valuesStride: stride,
					destinationStride: stride,
					queryCount: count,
					keyCount: count,
					heads,
					head,
					causal,
					scale,
				},
				[count * heads, 1, 1],
			)
			const readOut = batch.read(outBuf, 0, total * 4)
			await batch.execute()
			const actual = new Float32Array(await readOut)

			for (let q = 0; q < count; q += 1) {
				const kLimit = causal === 1 ? q + 1 : count
				for (let h = 0; h < heads; h += 1) {
					const scores = Array.from({ length: kLimit }, (_, k) => {
						let dot = 0
						for (let d = 0; d < head; d += 1) {
							dot +=
								(qData[q * stride + h * head + d] ?? 0) * (kData[k * stride + h * head + d] ?? 0)
						}
						return dot * scale
					})
					const peak = Math.max(...scores)
					const weights = scores.map((score) => Math.exp(score - peak))
					const sum = weights.reduce((acc, w) => acc + w, 0)
					for (let d = 0; d < head; d += 1) {
						let expected = 0
						for (let k = 0; k < kLimit; k += 1) {
							expected += ((weights[k] ?? 0) / sum) * (vData[k * stride + h * head + d] ?? 0)
						}
						const got = actual[q * stride + h * head + d] ?? 0
						expect(Math.abs(got - expected)).toBeLessThanOrEqual(1e-5)
					}
				}
			}
		}
	})

	it('executes channel-split 3x3 conv.F16, raw 34-byte conv.Q8_0, and mixed-format groupnorm to exact reference parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		// 1. Channel-split 3x3 conv.F16: 2x2x4 input split into lo (0..1) and hi (2..3), C_out = 2
		const fullIn = 4
		const halfIn = 2
		const cOut = 2
		const h = 2
		const w = 2
		const columns = 9 * fullIn
		const xFull = new Float32Array(h * w * fullIn)
		const xLo = new Float32Array(h * w * halfIn)
		const xHi = new Float32Array(h * w * halfIn)
		for (let pos = 0; pos < h * w; pos += 1) {
			for (let c = 0; c < fullIn; c += 1) {
				const value = ((pos * fullIn + c + 1) % 7) * 0.25 - 0.5
				xFull[pos * fullIn + c] = value
			}
			xLo[pos * halfIn] = xFull[pos * fullIn] ?? 0
			xLo[pos * halfIn + 1] = xFull[pos * fullIn + 1] ?? 0
			xHi[pos * halfIn] = xFull[pos * fullIn + 2] ?? 0
			xHi[pos * halfIn + 1] = xFull[pos * fullIn + 3] ?? 0
		}
		const wF32 = new Float32Array(cOut * columns)
		const wF16 = new Uint16Array(cOut * columns)
		for (let i = 0; i < wF32.length; i += 1) {
			const val = ((i % 9) - 4) * 0.125
			wF16[i] = narrowWGSLHalf(val)
			wF32[i] = val
		}

		const loBuf = createPassBuffer(device, xLo.byteLength)
		const hiBuf = createPassBuffer(device, xHi.byteLength)
		const outBuf = createPassBuffer(device, h * w * cOut * 4)
		const wF16Buf = createPassBuffer(device, wF16.byteLength)
		onTestFinished(() => {
			loBuf.destroy()
			hiBuf.destroy()
			outBuf.destroy()
			wF16Buf.destroy()
		})

		const convF16Stmt = await session.prepare(DIFFUSER_SHADERS.conv.F16)
		const convBatch = session.batch()
		convBatch.write({ buffer: loBuf }, xLo)
		convBatch.write({ buffer: hiBuf }, xHi)
		convBatch.write({ buffer: wF16Buf }, wF16)
		convBatch.encode(
			convF16Stmt.bind({
				source: { buffer: loBuf },
				destination: { buffer: outBuf },
				weights: { buffer: wF16Buf },
			}),
			{
				weights: 0,
				columns,
				rows: cOut,
				rowOffset: 0,
				source: 0,
				destination: 0,
				inHeight: h,
				inWidth: w,
				inChannels: halfIn,
				inChannelOffset: 0,
				fullInChannels: fullIn,
				outHeight: h,
				outWidth: w,
				outStride: cOut,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			},
			[1, 1, 1],
		)
		convBatch.encode(
			convF16Stmt.bind({
				source: { buffer: hiBuf },
				destination: { buffer: outBuf },
				weights: { buffer: wF16Buf },
			}),
			{
				weights: 0,
				columns,
				rows: cOut,
				rowOffset: 0,
				source: 0,
				destination: 0,
				inHeight: h,
				inWidth: w,
				inChannels: halfIn,
				inChannelOffset: halfIn,
				fullInChannels: fullIn,
				outHeight: h,
				outWidth: w,
				outStride: cOut,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 1,
			},
			[1, 1, 1],
		)
		const readConv = convBatch.read(outBuf, 0, h * w * cOut * 4)
		await convBatch.execute()
		const convActual = new Float32Array(await readConv)

		for (let oy = 0; oy < h; oy += 1) {
			for (let ox = 0; ox < w; ox += 1) {
				for (let r = 0; r < cOut; r += 1) {
					let sum = 0
					for (let kh = 0; kh < 3; kh += 1) {
						for (let kw = 0; kw < 3; kw += 1) {
							const iy = oy + kh - 1
							const ix = ox + kw - 1
							const inBounds = iy >= 0 && iy < h && ix >= 0 && ix < w
							const tap = kh * 3 + kw
							for (let c = 0; c < fullIn; c += 1) {
								const a = inBounds ? (xFull[(iy * w + ix) * fullIn + c] ?? 0) : 0
								sum += a * (wF32[r * columns + tap * fullIn + c] ?? 0)
							}
						}
					}
					expect(Math.abs((convActual[(oy * w + ox) * cOut + r] ?? 0) - sum)).toBeLessThanOrEqual(
						1e-5,
					)
				}
			}
		}

		// 2. Raw 34-byte ggml Q8_0 1x1 conv (rows = 2, columns = 32)
		const q8Rows = 2
		const q8Cols = 32
		const q8Bytes = new Uint8Array(q8Rows * 34)
		const q8View = new DataView(q8Bytes.buffer)
		for (let r = 0; r < q8Rows; r += 1) {
			const start = r * 34
			q8View.setUint16(start, narrowWGSLHalf(0.25 * (r + 1)), true)
			for (let c = 0; c < q8Cols; c += 1) {
				q8View.setInt8(start + 2 + c, (c % 11) - 5)
			}
		}
		const q8Decoded = decodeQ80(q8Bytes)
		const q8Input = new Float32Array(q8Cols)
		for (let c = 0; c < q8Cols; c += 1) {
			q8Input[c] = (c - 15) * 0.1
		}
		const q8SrcBuf = createPassBuffer(device, q8Input.byteLength)
		const q8DstBuf = createPassBuffer(device, q8Rows * 4)
		const q8WeightBuf = createPassBuffer(device, q8Bytes.byteLength)
		onTestFinished(() => {
			q8SrcBuf.destroy()
			q8DstBuf.destroy()
			q8WeightBuf.destroy()
		})
		const q8Padded = new Uint8Array(Math.ceil(q8Bytes.byteLength / 4) * 4)
		q8Padded.set(q8Bytes)
		const convQ8Stmt = await session.prepare(DIFFUSER_SHADERS.conv.Q8_0)
		const q8Batch = session.batch()
		q8Batch.write({ buffer: q8SrcBuf }, q8Input)
		q8Batch.write({ buffer: q8WeightBuf }, q8Padded)
		q8Batch.encode(
			convQ8Stmt.bind({
				source: { buffer: q8SrcBuf },
				destination: { buffer: q8DstBuf },
				weights: { buffer: q8WeightBuf },
			}),
			{
				weights: 0,
				columns: q8Cols,
				rows: q8Rows,
				rowOffset: 0,
				source: 0,
				destination: 0,
				inHeight: 1,
				inWidth: 1,
				inChannels: q8Cols,
				inChannelOffset: 0,
				fullInChannels: q8Cols,
				outHeight: 1,
				outWidth: 1,
				outStride: q8Rows,
				kernelHeight: 1,
				kernelWidth: 1,
				strideY: 1,
				strideX: 1,
				padY: 0,
				padX: 0,
				accumulate: 0,
			},
			[1, 1, 1],
		)
		const readQ8 = q8Batch.read(q8DstBuf, 0, q8Rows * 4)
		await q8Batch.execute()
		const q8Actual = new Float32Array(await readQ8)
		for (let r = 0; r < q8Rows; r += 1) {
			let expected = 0
			for (let c = 0; c < q8Cols; c += 1) {
				expected += (q8Input[c] ?? 0) * (q8Decoded[r * q8Cols + c] ?? 0)
			}
			expect(Math.abs((q8Actual[r] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
		}

		// 3. Channel-split GroupNorm with F16 gain and BF16 bias at paramOffset = 4
		const spatial = 8
		const channels = 4
		const groups = 2
		const paramOffset = 4
		const gnInput = new Float32Array(spatial * channels)
		for (let i = 0; i < gnInput.length; i += 1) {
			gnInput[i] = Math.sin(i * 0.4 + 0.3) * 2
		}
		const gainF16 = new Uint16Array(8)
		const biasBF16 = new Uint16Array(8)
		const gainVals = [1, 1, 1, 1, 1.5, 0.5, -1.25, 2]
		const biasVals = [0, 0, 0, 0, 0.25, -0.5, 0.75, -0.125]
		for (let i = 0; i < 8; i += 1) {
			gainF16[i] = narrowWGSLHalf(gainVals[i] ?? 0)
			biasBF16[i] = narrowWGSLBFloat(biasVals[i] ?? 0)
		}
		const gnSrcBuf = createPassBuffer(device, gnInput.byteLength)
		const gnDstBuf = createPassBuffer(device, gnInput.byteLength)
		const gnGainBuf = createPassBuffer(device, gainF16.byteLength)
		const gnBiasBuf = createPassBuffer(device, biasBF16.byteLength)
		onTestFinished(() => {
			gnSrcBuf.destroy()
			gnDstBuf.destroy()
			gnGainBuf.destroy()
			gnBiasBuf.destroy()
		})
		const gnStmt = await session.prepare(DIFFUSER_SHADERS.groupnorm)
		const gnBatch = session.batch()
		gnBatch.write({ buffer: gnSrcBuf }, gnInput)
		gnBatch.write({ buffer: gnGainBuf }, gainF16)
		gnBatch.write({ buffer: gnBiasBuf }, biasBF16)
		gnBatch.encode(
			gnStmt.bind({
				source: { buffer: gnSrcBuf },
				destination: { buffer: gnDstBuf },
				gain: { buffer: gnGainBuf },
				bias: { buffer: gnBiasBuf },
			}),
			{
				source: 0,
				destination: 0,
				gain: 0,
				bias: 0,
				spatial,
				channels,
				groups,
				paramOffset,
				gainFormat: GGUF_FORMATS.F16,
				biasFormat: GGUF_FORMATS.BF16,
				affine: 1,
				epsilon: 1e-5,
			},
			[groups, 1, 1],
		)
		const readGn = gnBatch.read(gnDstBuf, 0, gnInput.byteLength)
		await gnBatch.execute()
		const gnActual = new Float32Array(await readGn)
		const groupSize = channels / groups
		for (let g = 0; g < groups; g += 1) {
			const c0 = g * groupSize
			let sum = 0
			for (let p = 0; p < spatial; p += 1) {
				for (let c = 0; c < groupSize; c += 1) {
					sum += gnInput[p * channels + c0 + c] ?? 0
				}
			}
			const mean = sum / (spatial * groupSize)
			let sq = 0
			for (let p = 0; p < spatial; p += 1) {
				for (let c = 0; c < groupSize; c += 1) {
					const d = (gnInput[p * channels + c0 + c] ?? 0) - mean
					sq += d * d
				}
			}
			const invStd = 1 / Math.sqrt(sq / (spatial * groupSize) + 1e-5)
			for (let p = 0; p < spatial; p += 1) {
				for (let c = 0; c < groupSize; c += 1) {
					const ch = c0 + c
					const expected =
						((gnInput[p * channels + ch] ?? 0) - mean) *
							invStd *
							(gainVals[paramOffset + ch] ?? 0) +
						(biasVals[paramOffset + ch] ?? 0)
					expect(Math.abs((gnActual[p * channels + ch] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
				}
			}
		}
	})

	it('executes multi-workgroup [2, 2, 1] conv.F32 across tile edges and odd-sized stride-2 3x3 conv.F16 to FP64 parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		// 1. Multi-workgroup [2, 2, 1] conv.F32: 7x7 (49 positions > 32) x 3 inChannels -> 40 rows (> 32)
		const inH = 7
		const inW = 7
		const inC = 3
		const outC = 40
		const cols = 9 * inC
		const x32 = new Float32Array(inH * inW * inC)
		for (let i = 0; i < x32.length; i += 1) {
			x32[i] = Math.sin(i * 0.19 + 0.2)
		}
		const w32 = new Float32Array(outC * cols)
		for (let i = 0; i < w32.length; i += 1) {
			w32[i] = Math.cos(i * 0.23 - 0.1) * 0.25
		}
		const x32Buf = createPassBuffer(device, x32.byteLength)
		const w32Buf = createPassBuffer(device, w32.byteLength)
		const y32Buf = createPassBuffer(device, inH * inW * outC * 4)
		onTestFinished(() => {
			x32Buf.destroy()
			w32Buf.destroy()
			y32Buf.destroy()
		})

		const convF32Stmt = await session.prepare(DIFFUSER_SHADERS.conv.F32)
		const batch32 = session.batch()
		batch32.write({ buffer: x32Buf }, x32)
		batch32.write({ buffer: w32Buf }, w32)
		batch32.encode(
			convF32Stmt.bind({
				source: { buffer: x32Buf },
				destination: { buffer: y32Buf },
				weights: { buffer: w32Buf },
			}),
			{
				weights: 0,
				columns: cols,
				rows: outC,
				rowOffset: 0,
				source: 0,
				destination: 0,
				inHeight: inH,
				inWidth: inW,
				inChannels: inC,
				inChannelOffset: 0,
				fullInChannels: inC,
				outHeight: inH,
				outWidth: inW,
				outStride: outC,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 1,
				strideX: 1,
				padY: 1,
				padX: 1,
				accumulate: 0,
			},
			[Math.ceil(outC / 32), Math.ceil((inH * inW) / 32), 1],
		)
		const read32 = batch32.read(y32Buf, 0, inH * inW * outC * 4)
		await batch32.execute()
		const actual32 = new Float32Array(await read32)
		for (let oy = 0; oy < inH; oy += 1) {
			for (let ox = 0; ox < inW; ox += 1) {
				for (let r = 0; r < outC; r += 1) {
					let expected = 0
					for (let kh = 0; kh < 3; kh += 1) {
						for (let kw = 0; kw < 3; kw += 1) {
							const iy = oy + kh - 1
							const ix = ox + kw - 1
							const inside = iy >= 0 && iy < inH && ix >= 0 && ix < inW
							const tap = kh * 3 + kw
							for (let c = 0; c < inC; c += 1) {
								const a = inside ? (x32[(iy * inW + ix) * inC + c] ?? 0) : 0
								expected += a * (w32[r * cols + tap * inC + c] ?? 0)
							}
						}
					}
					expect(
						Math.abs((actual32[(oy * inW + ox) * outC + r] ?? 0) - expected),
					).toBeLessThanOrEqual(1e-5)
				}
			}
		}

		// 2. Odd-sized 7x7 stride-2 pad-1 3x3 conv.F16 -> 4x4 x 40 rows on [2, 1, 1] grid
		const dsH = 4
		const dsW = 4
		const dsC = 4
		const dsCols = 9 * dsC
		const xDs = new Float32Array(inH * inW * dsC)
		for (let i = 0; i < xDs.length; i += 1) {
			xDs[i] = ((i % 13) - 6) * 0.125
		}
		const wDsRef = new Float32Array(outC * dsCols)
		const wDsF16 = new Uint16Array(outC * dsCols)
		for (let i = 0; i < wDsRef.length; i += 1) {
			const val = ((i % 11) - 5) * 0.0625
			wDsF16[i] = narrowWGSLHalf(val)
			wDsRef[i] = val
		}
		const xDsBuf = createPassBuffer(device, xDs.byteLength)
		const wDsBuf = createPassBuffer(device, wDsF16.byteLength)
		const yDsBuf = createPassBuffer(device, dsH * dsW * outC * 4)
		onTestFinished(() => {
			xDsBuf.destroy()
			wDsBuf.destroy()
			yDsBuf.destroy()
		})

		const convF16Stmt = await session.prepare(DIFFUSER_SHADERS.conv.F16)
		const batchDs = session.batch()
		batchDs.write({ buffer: xDsBuf }, xDs)
		batchDs.write({ buffer: wDsBuf }, wDsF16)
		batchDs.encode(
			convF16Stmt.bind({
				source: { buffer: xDsBuf },
				destination: { buffer: yDsBuf },
				weights: { buffer: wDsBuf },
			}),
			{
				weights: 0,
				columns: dsCols,
				rows: outC,
				rowOffset: 0,
				source: 0,
				destination: 0,
				inHeight: inH,
				inWidth: inW,
				inChannels: dsC,
				inChannelOffset: 0,
				fullInChannels: dsC,
				outHeight: dsH,
				outWidth: dsW,
				outStride: outC,
				kernelHeight: 3,
				kernelWidth: 3,
				strideY: 2,
				strideX: 2,
				padY: 1,
				padX: 1,
				accumulate: 0,
			},
			[Math.ceil(outC / 32), Math.ceil((dsH * dsW) / 32), 1],
		)
		const readDs = batchDs.read(yDsBuf, 0, dsH * dsW * outC * 4)
		await batchDs.execute()
		const actualDs = new Float32Array(await readDs)
		for (let oy = 0; oy < dsH; oy += 1) {
			for (let ox = 0; ox < dsW; ox += 1) {
				for (let r = 0; r < outC; r += 1) {
					let expected = 0
					for (let kh = 0; kh < 3; kh += 1) {
						for (let kw = 0; kw < 3; kw += 1) {
							const iy = oy * 2 + kh - 1
							const ix = ox * 2 + kw - 1
							const inside = iy >= 0 && iy < inH && ix >= 0 && ix < inW
							const tap = kh * 3 + kw
							for (let c = 0; c < dsC; c += 1) {
								const a = inside ? (xDs[(iy * inW + ix) * dsC + c] ?? 0) : 0
								expected += a * (wDsRef[r * dsCols + tap * dsC + c] ?? 0)
							}
						}
					}
					expect(
						Math.abs((actualDs[(oy * dsW + ox) * outC + r] ?? 0) - expected),
					).toBeLessThanOrEqual(1e-5)
				}
			}
		}
	})

	it('executes layernorm, bias across F16/BF16/F32, strided add/concat/residual/CFG, and strided 2x upsample to FP64 parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		// 1. LayerNorm (count = 3, width = 12) with F16 gain + BF16 bias (affine = 1) and affine = 0
		const lnCount = 3
		const lnWidth = 12
		const lnSrc = new Float32Array(lnCount * lnWidth)
		for (let i = 0; i < lnSrc.length; i += 1) {
			lnSrc[i] = Math.sin(i * 0.37 - 0.5) * 3
		}
		const lnGainVals = Array.from({ length: lnWidth }, (_, c) => 0.5 + (c % 5) * 0.25)
		const lnBiasVals = Array.from({ length: lnWidth }, (_, c) => (c - 6) * 0.125)
		const lnGainF16 = new Uint16Array(lnGainVals.map((v) => narrowWGSLHalf(v)))
		const lnBiasBF16 = new Uint16Array(lnBiasVals.map((v) => narrowWGSLBFloat(v)))
		const lnSrcBuf = createPassBuffer(device, lnSrc.byteLength)
		const lnDstBuf = createPassBuffer(device, lnSrc.byteLength)
		const lnGainBuf = createPassBuffer(device, lnGainF16.byteLength)
		const lnBiasBuf = createPassBuffer(device, lnBiasBF16.byteLength)
		onTestFinished(() => {
			lnSrcBuf.destroy()
			lnDstBuf.destroy()
			lnGainBuf.destroy()
			lnBiasBuf.destroy()
		})
		const lnStmt = await session.prepare(DIFFUSER_SHADERS.layernorm)
		const lnBind = lnStmt.bind({
			source: { buffer: lnSrcBuf },
			destination: { buffer: lnDstBuf },
			gain: { buffer: lnGainBuf },
			bias: { buffer: lnBiasBuf },
		})
		for (const affine of [1, 0] as const) {
			const batch = session.batch()
			batch.write({ buffer: lnSrcBuf }, lnSrc)
			batch.write({ buffer: lnGainBuf }, lnGainF16)
			batch.write({ buffer: lnBiasBuf }, lnBiasBF16)
			batch.encode(
				lnBind,
				{
					source: 0,
					destination: 0,
					gain: 0,
					bias: 0,
					count: lnCount,
					width: lnWidth,
					gainFormat: GGUF_FORMATS.F16,
					biasFormat: GGUF_FORMATS.BF16,
					affine,
					epsilon: 1e-5,
				},
				[lnCount, 1, 1],
			)
			const readLn = batch.read(lnDstBuf, 0, lnSrc.byteLength)
			await batch.execute()
			const actual = new Float32Array(await readLn)
			for (let r = 0; r < lnCount; r += 1) {
				let sum = 0
				for (let c = 0; c < lnWidth; c += 1) {
					sum += lnSrc[r * lnWidth + c] ?? 0
				}
				const mean = sum / lnWidth
				let sq = 0
				for (let c = 0; c < lnWidth; c += 1) {
					const d = (lnSrc[r * lnWidth + c] ?? 0) - mean
					sq += d * d
				}
				const invStd = 1 / Math.sqrt(sq / lnWidth + 1e-5)
				for (let c = 0; c < lnWidth; c += 1) {
					const normed = ((lnSrc[r * lnWidth + c] ?? 0) - mean) * invStd
					const expected =
						affine === 1 ? normed * (lnGainVals[c] ?? 0) + (lnBiasVals[c] ?? 0) : normed
					expect(Math.abs((actual[r * lnWidth + c] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
				}
			}
		}

		// 2. Bias broadcast across F16 (with biasOffset), BF16, and F32 temb
		const bCount = 4
		const bWidth = 4
		const bBase = new Float32Array(bCount * bWidth)
		for (let i = 0; i < bBase.length; i += 1) {
			bBase[i] = i * 0.25 - 1.5
		}
		const bF16Vals = [0, 0, 0, 0, 0.5, -0.25, 1.25, -0.75]
		const bBF16Vals = [0.25, -0.5, 0.75, -1.0]
		const bF32Vals = new Float32Array([0.1, -0.2, 0.3, -0.4])
		const bF16Bytes = new Uint16Array(bF16Vals.map((v) => narrowWGSLHalf(v)))
		const bBF16Bytes = new Uint16Array(bBF16Vals.map((v) => narrowWGSLBFloat(v)))
		const bStateBuf = createPassBuffer(device, bBase.byteLength)
		const bF16Buf = createPassBuffer(device, bF16Bytes.byteLength)
		const bBF16Buf = createPassBuffer(device, bBF16Bytes.byteLength)
		const bF32Buf = createPassBuffer(device, bF32Vals.byteLength)
		onTestFinished(() => {
			bStateBuf.destroy()
			bF16Buf.destroy()
			bBF16Buf.destroy()
			bF32Buf.destroy()
		})
		const biasStmt = await session.prepare(DIFFUSER_SHADERS.bias)
		const biasBatch = session.batch()
		biasBatch.write({ buffer: bStateBuf }, bBase)
		biasBatch.write({ buffer: bF16Buf }, bF16Bytes)
		biasBatch.write({ buffer: bBF16Buf }, bBF16Bytes)
		biasBatch.write({ buffer: bF32Buf }, bF32Vals)
		biasBatch.encode(
			biasStmt.bind({ state: { buffer: bStateBuf }, bias: { buffer: bF16Buf } }),
			{
				destination: 0,
				bias: 0,
				biasOffset: 4,
				width: bWidth,
				count: bCount,
				format: GGUF_FORMATS.F16,
			},
			[1, 1, 1],
		)
		biasBatch.encode(
			biasStmt.bind({ state: { buffer: bStateBuf }, bias: { buffer: bBF16Buf } }),
			{
				destination: 0,
				bias: 0,
				biasOffset: 0,
				width: bWidth,
				count: bCount,
				format: GGUF_FORMATS.BF16,
			},
			[1, 1, 1],
		)
		biasBatch.encode(
			biasStmt.bind({ state: { buffer: bStateBuf }, bias: { buffer: bF32Buf } }),
			{
				destination: 0,
				bias: 0,
				biasOffset: 0,
				width: bWidth,
				count: bCount,
				format: GGUF_FORMATS.F32,
			},
			[1, 1, 1],
		)
		const readBias = biasBatch.read(bStateBuf, 0, bBase.byteLength)
		await biasBatch.execute()
		const actualBias = new Float32Array(await readBias)
		for (let p = 0; p < bCount; p += 1) {
			for (let c = 0; c < bWidth; c += 1) {
				const expected =
					(bBase[p * bWidth + c] ?? 0) +
					(bF16Vals[4 + c] ?? 0) +
					(bBF16Vals[c] ?? 0) +
					(bF32Vals[c] ?? 0)
				expect(Math.abs((actualBias[p * bWidth + c] ?? 0) - expected)).toBeLessThanOrEqual(1e-5)
			}
		}

		// 3. Strided add: NHWC concat (NaN-guard destinationScale=0), residual add, and CFG
		const aCount = 3
		const aLeft = new Float32Array([1, 2, 3, 4, 5, 6])
		const aRight = new Float32Array([10, 20, 30, 40, 50, 60, 70, 80, 90])
		const aDirty = new Float32Array(aCount * 5).fill(Number.NaN)
		const aLeftBuf = createPassBuffer(device, aLeft.byteLength)
		const aRightBuf = createPassBuffer(device, aRight.byteLength)
		const aDstBuf = createPassBuffer(device, aDirty.byteLength)
		onTestFinished(() => {
			aLeftBuf.destroy()
			aRightBuf.destroy()
			aDstBuf.destroy()
		})
		const addStmt = await session.prepare(DIFFUSER_SHADERS.add)
		const addBatch = session.batch()
		addBatch.write({ buffer: aLeftBuf }, aLeft)
		addBatch.write({ buffer: aRightBuf }, aRight)
		addBatch.write({ buffer: aDstBuf }, aDirty)
		addBatch.encode(
			addStmt.bind({ source: { buffer: aLeftBuf }, destination: { buffer: aDstBuf } }),
			{
				source: 0,
				destination: 0,
				sourceStride: 2,
				destinationStride: 5,
				sourceOffset: 0,
				destinationOffset: 0,
				width: 2,
				count: aCount,
				sourceScale: 1,
				destinationScale: 0,
			},
			[1, 1, 1],
		)
		addBatch.encode(
			addStmt.bind({ source: { buffer: aRightBuf }, destination: { buffer: aDstBuf } }),
			{
				source: 0,
				destination: 0,
				sourceStride: 3,
				destinationStride: 5,
				sourceOffset: 0,
				destinationOffset: 2,
				width: 3,
				count: aCount,
				sourceScale: 1,
				destinationScale: 0,
			},
			[1, 1, 1],
		)
		// Residual add onto channels 2..3 from aLeft: dst[2..3] += aLeft[0..1]
		addBatch.encode(
			addStmt.bind({ source: { buffer: aLeftBuf }, destination: { buffer: aDstBuf } }),
			{
				source: 0,
				destination: 0,
				sourceStride: 2,
				destinationStride: 5,
				sourceOffset: 0,
				destinationOffset: 2,
				width: 2,
				count: aCount,
				sourceScale: 1,
				destinationScale: 1,
			},
			[1, 1, 1],
		)
		// CFG over channels 0..1: (1 - 7.5) * left + 7.5 * right[1..2]
		addBatch.encode(
			addStmt.bind({ source: { buffer: aRightBuf }, destination: { buffer: aDstBuf } }),
			{
				source: 0,
				destination: 0,
				sourceStride: 3,
				destinationStride: 5,
				sourceOffset: 1,
				destinationOffset: 0,
				width: 2,
				count: aCount,
				sourceScale: 7.5,
				destinationScale: -6.5,
			},
			[1, 1, 1],
		)
		const readAdd = addBatch.read(aDstBuf, 0, aDirty.byteLength)
		await addBatch.execute()
		const actualAdd = new Float32Array(await readAdd)
		for (let p = 0; p < aCount; p += 1) {
			const expectedRow = [
				-6.5 * (aLeft[p * 2] ?? 0) + 7.5 * (aRight[p * 3 + 1] ?? 0),
				-6.5 * (aLeft[p * 2 + 1] ?? 0) + 7.5 * (aRight[p * 3 + 2] ?? 0),
				(aRight[p * 3] ?? 0) + (aLeft[p * 2] ?? 0),
				(aRight[p * 3 + 1] ?? 0) + (aLeft[p * 2 + 1] ?? 0),
				aRight[p * 3 + 2] ?? 0,
			]
			for (let c = 0; c < 5; c += 1) {
				expect(Math.abs((actualAdd[p * 5 + c] ?? 0) - (expectedRow[c] ?? 0))).toBeLessThanOrEqual(
					1e-5,
				)
			}
		}

		// 4. Strided 2x nearest upsample (2x3 sourceStride=6 sourceOffset=2 -> 4x6 destinationStride=4 destinationOffset=1 channels=2)
		const upInH = 2
		const upInW = 3
		const upSrc = new Float32Array(upInH * upInW * 6)
		for (let i = 0; i < upSrc.length; i += 1) {
			upSrc[i] = i + 1
		}
		const upOutBytes = upInH * 2 * upInW * 2 * 4 * 4
		const upSrcBuf = createPassBuffer(device, upSrc.byteLength)
		const upDstBuf = createPassBuffer(device, upOutBytes)
		onTestFinished(() => {
			upSrcBuf.destroy()
			upDstBuf.destroy()
		})
		const upStmt = await session.prepare(DIFFUSER_SHADERS.upsample)
		const upBatch = session.batch()
		upBatch.write({ buffer: upSrcBuf }, upSrc)
		upBatch.encode(
			upStmt.bind({ source: { buffer: upSrcBuf }, destination: { buffer: upDstBuf } }),
			{
				source: 0,
				destination: 0,
				inHeight: upInH,
				inWidth: upInW,
				sourceStride: 6,
				sourceOffset: 2,
				destinationStride: 4,
				destinationOffset: 1,
				channels: 2,
			},
			[1, 1, 1],
		)
		const readUp = upBatch.read(upDstBuf, 0, upOutBytes)
		await upBatch.execute()
		const actualUp = new Float32Array(await readUp)
		for (let oy = 0; oy < upInH * 2; oy += 1) {
			for (let ox = 0; ox < upInW * 2; ox += 1) {
				const inPos = (oy >> 1) * upInW + (ox >> 1)
				const outPos = oy * (upInW * 2) + ox
				expect(actualUp[outPos * 4 + 1]).toBe(upSrc[inPos * 6 + 2])
				expect(actualUp[outPos * 4 + 2]).toBe(upSrc[inPos * 6 + 3])
			}
		}
	})

	it('executes silu, relu, quickgelu, gelu, and geglu activations to FP64 reference parity', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		const inputs = new Float32Array([-12, -3.5, -1, -0.25, 0, 0.25, 1, 3.5, 12, -2, 0.5, 2])
		const stateBuf = createPassBuffer(device, inputs.byteLength)
		onTestFinished(() => stateBuf.destroy())

		const unaryCases = [
			{
				program: DIFFUSER_SHADERS.silu,
				expected: Array.from(inputs, (x) => x / (1 + Math.exp(-x))),
			},
			{
				program: DIFFUSER_SHADERS.relu,
				expected: Array.from(inputs, (x) => Math.max(x, 0)),
			},
			{
				program: DIFFUSER_SHADERS.quickgelu,
				expected: Array.from(inputs, (x) => x / (1 + Math.exp(-1.702 * x))),
			},
			{
				program: DIFFUSER_SHADERS.gelu,
				expected: Array.from(inputs, (x) => 0.5 * x * (1 + computeWGSLErf(x * Math.SQRT1_2))),
			},
		] as const

		for (const { program, expected } of unaryCases) {
			const stmt = await session.prepare(program)
			const batch = session.batch()
			batch.write({ buffer: stateBuf }, inputs)
			batch.encode(
				stmt.bind({ state: { buffer: stateBuf } }),
				{ offset: 0, length: inputs.length },
				[1, 1, 1],
			)
			const readOut = batch.read(stateBuf, 0, inputs.byteLength)
			await batch.execute()
			const actual = new Float32Array(await readOut)
			for (let i = 0; i < inputs.length; i += 1) {
				expect(Math.abs((actual[i] ?? 0) - (expected[i] ?? 0))).toBeLessThanOrEqual(1e-5)
			}
		}

		// GEGLU: count = 2, width = 3 -> source holds [2, 6]
		const gegluCount = 2
		const gegluWidth = 3
		const gegluSrc = new Float32Array([
			-1.5, 0.5, 2.0, -2.0, 0.0, 1.5, 3.0, -0.75, 1.25, 4.0, -0.5, 0.25,
		])
		const gegluSrcBuf = createPassBuffer(device, gegluSrc.byteLength)
		const gegluDstBuf = createPassBuffer(device, gegluCount * gegluWidth * 4)
		onTestFinished(() => {
			gegluSrcBuf.destroy()
			gegluDstBuf.destroy()
		})
		const gegluStmt = await session.prepare(DIFFUSER_SHADERS.geglu)
		const gegluBatch = session.batch()
		gegluBatch.write({ buffer: gegluSrcBuf }, gegluSrc)
		gegluBatch.encode(
			gegluStmt.bind({ source: { buffer: gegluSrcBuf }, destination: { buffer: gegluDstBuf } }),
			{ source: 0, destination: 0, count: gegluCount, width: gegluWidth },
			[1, 1, 1],
		)
		const readGeglu = gegluBatch.read(gegluDstBuf, 0, gegluCount * gegluWidth * 4)
		await gegluBatch.execute()
		const actualGeglu = new Float32Array(await readGeglu)
		for (let r = 0; r < gegluCount; r += 1) {
			for (let c = 0; c < gegluWidth; c += 1) {
				const value = gegluSrc[r * gegluWidth * 2 + c] ?? 0
				const gate = gegluSrc[r * gegluWidth * 2 + gegluWidth + c] ?? 0
				const expected = value * 0.5 * gate * (1 + computeWGSLErf(gate * Math.SQRT1_2))
				expect(Math.abs((actualGeglu[r * gegluWidth + c] ?? 0) - expected)).toBeLessThanOrEqual(
					1e-5,
				)
			}
		}
	})

	it('executes conv.BF16, conv.Q5_0, conv.Q4_K, and conv.Q6_K readers against exact CPU block decoders', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		const device = await adapter.requestDevice({
			requiredLimits: resolveRequiredLimits(readDeviceLimits(adapter.limits), undefined),
		})
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())

		const rows = 2
		// 1. BF16 (rows = 2, cols = 16)
		const bfCols = 16
		const bfWords = new Uint16Array(rows * bfCols)
		const bfDecoded = new Float32Array(rows * bfCols)
		for (let i = 0; i < bfWords.length; i += 1) {
			const bits = narrowWGSLBFloat(((i % 13) - 6) * 0.17)
			bfWords[i] = bits
			bfDecoded[i] = widenWGSLBFloat(bits)
		}

		// 2. Q5_0 (rows = 2, cols = 32, 22 bytes/block)
		const q5Bytes = new Uint8Array(rows * 22)
		const q5View = new DataView(q5Bytes.buffer)
		for (let r = 0; r < rows; r += 1) {
			const start = r * 22
			q5View.setUint16(start, narrowWGSLHalf(0.125 * (r + 1)), true)
			q5View.setUint32(start + 2, 0xa55a_3c91 ^ (r * 0x1111_1111), true)
			for (let b = 0; b < 16; b += 1) {
				q5View.setUint8(start + 6 + b, (b * 17 + r * 31) & 0xff)
			}
		}
		const q5Decoded = decodeQ50(q5Bytes)

		// 3. Q4_K (rows = 2, cols = 256, 144 bytes/block)
		const q4kBytes = new Uint8Array(rows * 144)
		const q4kView = new DataView(q4kBytes.buffer)
		for (let r = 0; r < rows; r += 1) {
			const start = r * 144
			q4kView.setUint16(start, narrowWGSLHalf(0.0625 * (r + 1)), true)
			q4kView.setUint16(start + 2, narrowWGSLHalf(0.03125 * (r + 1)), true)
			for (let b = 4; b < 144; b += 1) {
				q4kView.setUint8(start + b, (b * 29 + r * 53) & 0xff)
			}
		}
		const q4kDecoded = decodeQ4K(q4kBytes)

		// 4. Q6_K (rows = 2, cols = 256, 210 bytes/block)
		const q6kBytes = new Uint8Array(rows * 210)
		const q6kView = new DataView(q6kBytes.buffer)
		for (let r = 0; r < rows; r += 1) {
			const start = r * 210
			for (let b = 0; b < 208; b += 1) {
				q6kView.setUint8(start + b, (b * 37 + r * 71) & 0xff)
			}
			q6kView.setUint16(start + 208, narrowWGSLHalf(0.015625 * (r + 1)), true)
		}
		const q6kDecoded = decodeQ6K(q6kBytes)

		const cases = [
			{
				program: DIFFUSER_SHADERS.conv.BF16,
				cols: bfCols,
				bytes: new Uint8Array(bfWords.buffer),
				decoded: bfDecoded,
			},
			{ program: DIFFUSER_SHADERS.conv.Q5_0, cols: 32, bytes: q5Bytes, decoded: q5Decoded },
			{ program: DIFFUSER_SHADERS.conv.Q4_K, cols: 256, bytes: q4kBytes, decoded: q4kDecoded },
			{ program: DIFFUSER_SHADERS.conv.Q6_K, cols: 256, bytes: q6kBytes, decoded: q6kDecoded },
		] as const

		for (const { program, cols, bytes, decoded } of cases) {
			const input = new Float32Array(cols)
			for (let c = 0; c < cols; c += 1) {
				input[c] = Math.sin(c * 0.11 + 0.4) * 0.5
			}
			const padded = new Uint8Array(Math.ceil(bytes.byteLength / 4) * 4)
			padded.set(bytes)
			const srcBuf = createPassBuffer(device, input.byteLength)
			const dstBuf = createPassBuffer(device, rows * 4)
			const wBuf = createPassBuffer(device, padded.byteLength)
			onTestFinished(() => {
				srcBuf.destroy()
				dstBuf.destroy()
				wBuf.destroy()
			})

			const stmt = await session.prepare(program)
			const batch = session.batch()
			batch.write({ buffer: srcBuf }, input)
			batch.write({ buffer: wBuf }, padded)
			batch.encode(
				stmt.bind({
					source: { buffer: srcBuf },
					destination: { buffer: dstBuf },
					weights: { buffer: wBuf },
				}),
				{
					weights: 0,
					columns: cols,
					rows,
					rowOffset: 0,
					source: 0,
					destination: 0,
					inHeight: 1,
					inWidth: 1,
					inChannels: cols,
					inChannelOffset: 0,
					fullInChannels: cols,
					outHeight: 1,
					outWidth: 1,
					outStride: rows,
					kernelHeight: 1,
					kernelWidth: 1,
					strideY: 1,
					strideX: 1,
					padY: 0,
					padX: 0,
					accumulate: 0,
				},
				[1, 1, 1],
			)
			const readOut = batch.read(dstBuf, 0, rows * 4)
			await batch.execute()
			const actual = new Float32Array(await readOut)
			for (let r = 0; r < rows; r += 1) {
				let expected = 0
				for (let c = 0; c < cols; c += 1) {
					expected += (input[c] ?? 0) * (decoded[r * cols + c] ?? 0)
				}
				expect(Math.abs((actual[r] ?? 0) - expected)).toBeLessThanOrEqual(1e-4)
			}
		}
	})
})

describe('GraphicsDiffuser WebGPU', () => {
	it.for([
		{ variant: 'sd1' as const, format: 'F32' as const, sourceKind: 'hf' as const, seed: 42 },
		{ variant: 'sd1' as const, format: 'F16' as const, sourceKind: 'sharded' as const, seed: 101 },
		{ variant: 'sd2' as const, format: 'BF16' as const, sourceKind: 'gguf' as const, seed: 7 },
		{ variant: 'lcm' as const, format: 'Q8_0' as const, sourceKind: 'gguf' as const, seed: 19 },
		{ variant: 'sdxs' as const, format: 'Q4_K' as const, sourceKind: 'gguf' as const, seed: 31 },
	])(
		'generates $variant ($format, $sourceKind) to <= 1 LSB RGB parity against the FP64 NCHW reference oracle and round-trips through encodePNG',
		async ({ variant, format, sourceKind, seed }) => {
			const fixture = buildDiffuserFixture(variant, format, 17)
			const inputSource =
				sourceKind === 'gguf'
					? new MemorySource(fixture.gguf)
					: sourceKind === 'sharded'
						? fixture.sharded
						: fixture.source
			const width = 64
			const height = 64
			const [context, weights, digest, tokenizerOptions] = await loadDiffuserSource(
				inputSource,
				width,
				true,
			)
			const tokenizer = new CLIPTokenizer(requireValue(tokenizerOptions, 'tokenizer options'))
			const opened = await openPassDevice()
			onTestFinished(() => opened.device.destroy())
			const diffuser = new GraphicsDiffuser(opened.device, {
				context,
				weights,
				tokenizer,
				digest,
			})
			onTestFinished(() => diffuser.destroy())
			await diffuser.warmup()

			const prompt = 'a red apple'
			const negative = 'blurry'
			const { clip, unet, vae } = context.architecture
			const steps = fixture.architecture.schedule.steps
			const guidance = fixture.architecture.schedule.guidance
			const result = await diffuser.generate({
				prompt,
				negative,
				width,
				height,
				steps,
				guidance,
				seed,
			})

			const vaeFactor = 2 ** Math.max(0, vae.stages.length - 1)
			const latH = height / vaeFactor
			const latW = width / vaeFactor
			const latPlane = latH * latW
			const latC = unet.channels
			const useCFG = unet.guidance === undefined && guidance > 1
			const schedule = resolveDiffuserSchedule(context.architecture, {
				prompt,
				width,
				height,
				steps,
			})
			const condRef = computeReferenceCLIP(tokenizer.encode(prompt), clip, fixture.weights.clip)
			const uncondRef = useCFG
				? computeReferenceCLIP(tokenizer.encode(negative), clip, fixture.weights.clip)
				: condRef
			const initNHWC = sampleDiffuserNoise(latPlane * latC, seed, 0, DIFFUSER_NOISE_STREAM)
			const initLatent = Float64Array.from(
				{ length: latPlane * latC },
				(_unused, idx) =>
					(initNHWC[(idx % latPlane) * latC + Math.floor(idx / latPlane)] ?? 0) * schedule.scale,
			)
			const finalLatent = schedule.steps.reduce<Float64Array>((latent, step, stepIndex) => {
				const scaled = Float64Array.from(latent, (value) => value * step.input)
				const condPred = computeReferenceUNet(
					scaled,
					latH,
					latW,
					step.timestep,
					condRef,
					clip.length,
					unet,
					fixture.weights.unet,
					guidance,
				)
				const pred = useCFG
					? Float64Array.from(
							computeReferenceUNet(
								scaled,
								latH,
								latW,
								step.timestep,
								uncondRef,
								clip.length,
								unet,
								fixture.weights.unet,
								guidance,
							),
							(uncondVal, idx) => uncondVal + guidance * ((condPred[idx] ?? 0) - uncondVal),
						)
					: condPred
				const stepNoise =
					step.noise === 0
						? undefined
						: sampleDiffuserNoise(latPlane * latC, seed, stepIndex + 1, DIFFUSER_STEP_STREAM)
				return Float64Array.from(
					latent,
					(value, idx) =>
						step.state * value +
						step.output * (pred[idx] ?? 0) +
						(stepNoise === undefined
							? 0
							: step.noise *
								(stepNoise[(idx % latPlane) * latC + Math.floor(idx / latPlane)] ?? 0)),
				)
			}, initLatent)
			const decodedRef = computeReferenceVAE(finalLatent, latH, latW, vae, fixture.weights.vae)
			const expectedRGB = convertNCHWToRGB(decodedRef, height, width, vae.tiny === true)

			expect(result.seed).toBe(seed)
			expect(result.steps).toBe(schedule.steps.length)
			expect(result.raster.width).toBe(width)
			expect(result.raster.height).toBe(height)
			expect(result.raster.samples).toHaveLength(expectedRGB.length)
			const maxAbsDiff = expectedRGB.reduce(
				(best, expectedVal, idx) =>
					Math.max(best, Math.abs((result.raster.samples[idx] ?? 0) - expectedVal)),
				0,
			)
			expect(maxAbsDiff).toBeLessThanOrEqual(1)

			// Verify PNG encode + browser createImageBitmap decode round-trip.
			const png = createPNGEncoder(result.raster).encode()
			const bitmap = await createImageBitmap(new Blob([png], { type: 'image/png' }))
			onTestFinished(() => bitmap.close())
			expect(bitmap.width).toBe(width)
			expect(bitmap.height).toBe(height)
		},
	)

	it('matches CPU Diffuser to <= 1 LSB RGB on multi-step ancestral LCM (1-based Philox step stream)', async () => {
		const fixture = buildDiffuserFixture('lcm', 'Q8_0', 17)
		const width = 64
		const height = 64
		const [context, weights, digest, tokenizerOptions] = await loadDiffuserSource(
			new MemorySource(fixture.gguf),
			width,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokenizerOptions, 'tokenizer options'))
		const cpu = new Diffuser({ context, weights, tokenizer, digest })
		onTestFinished(() => cpu.destroy())
		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const gpu = new GraphicsDiffuser(opened.device, { context, weights, tokenizer, digest })
		onTestFinished(() => gpu.destroy())

		const request = { prompt: 'a red apple', width, height, steps: 4, guidance: 8, seed: 19 }
		const [expected, actual] = await Promise.all([cpu.generate(request), gpu.generate(request)])
		expect(actual.seed).toBe(expected.seed)
		expect(actual.steps).toBe(expected.steps)
		expect(actual.raster.samples).toHaveLength(expected.raster.samples.length)
		const maxCrossDiff = expected.raster.samples.reduce(
			(best, cpuVal, idx) => Math.max(best, Math.abs((actual.raster.samples[idx] ?? 0) - cpuVal)),
			0,
		)
		expect(maxCrossDiff).toBeLessThanOrEqual(1)
	})

	it('splits a 512x512 VAE stage exceeding default 128 MiB maxStorageBufferBindingSize and matches full-limit unsplit output', async () => {
		const adapter = requireValue(await navigator.gpu.requestAdapter(), 'a WebGPU adapter')
		// Request default WebGPU limits (maxStorageBufferBindingSize = 128 MiB) to exercise real channel splitting.
		const splitDevice = await adapter.requestDevice()
		onTestFinished(() => splitDevice.destroy())
		const fullOpened = await openPassDevice()
		onTestFinished(() => fullOpened.device.destroy())

		const limit = 512
		const splitC = 160
		expect(limit * limit * splitC * 4).toBeGreaterThan(
			splitDevice.limits.maxStorageBufferBindingSize,
		)

		const begin = CLIP_FIXTURE_TOKENS.length - 2
		const end = CLIP_FIXTURE_TOKENS.length - 1
		const architecture: DiffuserArchitecture = {
			clip: {
				vocabulary: CLIP_FIXTURE_TOKENS.length,
				length: 4,
				dimension: 8,
				heads: 2,
				layers: 1,
				feedforward: 16,
				activation: 'quickgelu',
				skip: 1,
				norm: true,
				epsilon: 1e-5,
				begin,
				end,
				pad: end,
			},
			unet: {
				channels: 4,
				model: 4,
				time: 8,
				context: 8,
				groups: 2,
				epsilon: 1e-5,
				linear: false,
				stages: [{ channels: 4, layers: 1, transformers: 0, heads: 1, head: 4, downsample: false }],
			},
			vae: {
				channels: 4,
				out: 3,
				scale: 0.18215,
				shift: 0,
				groups: 4,
				epsilon: 1e-6,
				stages: [8, 8, splitC, 8],
				layers: [1, 1, 1, 1],
				attention: false,
				post: false,
			},
			schedule: {
				prediction: 'epsilon',
				timesteps: 1000,
				start: 0.00085,
				end: 0.012,
				spacing: 'trailing',
				rescale: false,
				steps: 1,
				guidance: 1,
			},
		}
		const clipSpecs: ReadonlyArray<
			readonly [name: string, shape: readonly number[], role: 'weight' | 'bias' | 'norm']
		> = [
			['embeddings.token_embedding.weight', [architecture.clip.vocabulary, 8], 'weight'],
			['embeddings.position_embedding.weight', [4, 8], 'weight'],
			['encoder.layers.0.layer_norm1.weight', [8], 'norm'],
			['encoder.layers.0.layer_norm1.bias', [8], 'bias'],
			['encoder.layers.0.self_attn.q_proj.weight', [8, 8], 'weight'],
			['encoder.layers.0.self_attn.q_proj.bias', [8], 'bias'],
			['encoder.layers.0.self_attn.k_proj.weight', [8, 8], 'weight'],
			['encoder.layers.0.self_attn.k_proj.bias', [8], 'bias'],
			['encoder.layers.0.self_attn.v_proj.weight', [8, 8], 'weight'],
			['encoder.layers.0.self_attn.v_proj.bias', [8], 'bias'],
			['encoder.layers.0.self_attn.out_proj.weight', [8, 8], 'weight'],
			['encoder.layers.0.self_attn.out_proj.bias', [8], 'bias'],
			['encoder.layers.0.layer_norm2.weight', [8], 'norm'],
			['encoder.layers.0.layer_norm2.bias', [8], 'bias'],
			['encoder.layers.0.mlp.fc1.weight', [16, 8], 'weight'],
			['encoder.layers.0.mlp.fc1.bias', [16], 'bias'],
			['encoder.layers.0.mlp.fc2.weight', [8, 16], 'weight'],
			['encoder.layers.0.mlp.fc2.bias', [8], 'bias'],
			['final_layer_norm.weight', [8], 'norm'],
			['final_layer_norm.bias', [8], 'bias'],
		]
		const unetSpecs: ReadonlyArray<
			readonly [name: string, shape: readonly number[], role: 'weight' | 'bias' | 'norm']
		> = [
			['time_embedding.linear_1.weight', [8, 4], 'weight'],
			['time_embedding.linear_1.bias', [8], 'bias'],
			['time_embedding.linear_2.weight', [8, 8], 'weight'],
			['time_embedding.linear_2.bias', [8], 'bias'],
			['conv_in.weight', [4, 4, 3, 3], 'weight'],
			['conv_in.bias', [4], 'bias'],
			...listUNetResNetSpecs('down_blocks.0.resnets.0', 'down_blocks.0.resnets.0', 4, 4, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			...listUNetResNetSpecs('up_blocks.0.resnets.0', 'up_blocks.0.resnets.0', 8, 4, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			...listUNetResNetSpecs('up_blocks.0.resnets.1', 'up_blocks.0.resnets.1', 8, 4, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			['conv_norm_out.weight', [4], 'norm'],
			['conv_norm_out.bias', [4], 'bias'],
			['conv_out.weight', [4, 4, 3, 3], 'weight'],
			['conv_out.bias', [4], 'bias'],
		]
		const vaeSpecs: ReadonlyArray<
			readonly [name: string, shape: readonly number[], role: 'weight' | 'bias' | 'norm']
		> = [
			['decoder.conv_in.weight', [8, 4, 3, 3], 'weight'],
			['decoder.conv_in.bias', [8], 'bias'],
			...listVAEResNetSpecs('decoder.mid_block.resnets.0', 'm0', 8, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			...listVAEResNetSpecs('decoder.mid_block.resnets.1', 'm1', 8, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			...listVAEResNetSpecs('decoder.up_blocks.0.resnets.0', 'u0', 8, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			['decoder.up_blocks.0.upsamplers.0.conv.weight', [8, 8, 3, 3], 'weight'],
			['decoder.up_blocks.0.upsamplers.0.conv.bias', [8], 'bias'],
			...listVAEResNetSpecs('decoder.up_blocks.1.resnets.0', 'u1', 8, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			['decoder.up_blocks.1.upsamplers.0.conv.weight', [8, 8, 3, 3], 'weight'],
			['decoder.up_blocks.1.upsamplers.0.conv.bias', [8], 'bias'],
			...listVAEResNetSpecs('decoder.up_blocks.2.resnets.0', 'u2', 8, splitC).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			['decoder.up_blocks.2.upsamplers.0.conv.weight', [splitC, splitC, 3, 3], 'weight'],
			['decoder.up_blocks.2.upsamplers.0.conv.bias', [splitC], 'bias'],
			...listVAEResNetSpecs('decoder.up_blocks.3.resnets.0', 'u3', splitC, 8).map(
				([canonical, , , shape, role]) => [canonical, shape, role] as const,
			),
			['decoder.conv_norm_out.weight', [8], 'norm'],
			['decoder.conv_norm_out.bias', [8], 'bias'],
			['decoder.conv_out.weight', [3, 8, 3, 3], 'weight'],
			['decoder.conv_out.bias', [3], 'bias'],
		]
		const rawClip = clipSpecs.map(([name, shape, role], index) => {
			const built = buildDiffuserTensorData(shape, role, 'F16', 501 + index)
			return {
				name,
				dimensions: shape.toReversed(),
				format: built.safetensorsFormat satisfies GGUFFormat,
				bytes: built.safetensorsBytes,
			}
		})
		const rawUNet = unetSpecs.map(([name, shape, role], index) => {
			const built = buildDiffuserTensorData(shape, role, 'F16', 1501 + index)
			return {
				name,
				dimensions: shape.toReversed(),
				format: built.safetensorsFormat satisfies GGUFFormat,
				bytes: built.safetensorsBytes,
			}
		})
		const rawVAE = vaeSpecs.map(([name, shape, role], index) => {
			const built = buildDiffuserTensorData(shape, role, 'F16', 2501 + index)
			return {
				name,
				dimensions: shape.toReversed(),
				format: built.safetensorsFormat satisfies GGUFFormat,
				bytes: built.safetensorsBytes,
			}
		})
		const [context, weights] = packDiffuserWeights(
			architecture,
			rawClip,
			rawUNet,
			rawVAE,
			limit,
			true,
		)
		const digest = await digestBytes(new Uint8Array(context.memory.buffer, 0, weights.length))
		const tokenizer = new CLIPTokenizer({
			tokens: CLIP_FIXTURE_TOKENS,
			merges: CLIP_FIXTURE_MERGES,
			begin,
			end,
			pad: end,
			length: 4,
		})

		const splitDiffuser = new GraphicsDiffuser(splitDevice, {
			context,
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => splitDiffuser.destroy())
		const fullDiffuser = new GraphicsDiffuser(fullOpened.device, {
			context,
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => fullDiffuser.destroy())

		const splitResult = await splitDiffuser.generate({
			prompt: 'a red apple',
			width: 512,
			height: 512,
			seed: 23,
		})
		const fullResult = await fullDiffuser.generate({
			prompt: 'a red apple',
			width: 512,
			height: 512,
			seed: 23,
		})

		expect(splitResult.raster.width).toBe(512)
		expect(splitResult.raster.height).toBe(512)
		expect(splitResult.raster.samples).toHaveLength(512 * 512 * 3)
		expect(new Set(splitResult.raster.samples).size).toBeGreaterThan(4)
		const maxSplitDiff = fullResult.raster.samples.reduce(
			(best, fullVal, idx) =>
				Math.max(best, Math.abs((splitResult.raster.samples[idx] ?? 0) - fullVal)),
			0,
		)
		expect(maxSplitDiff).toBeLessThanOrEqual(1)
	})

	it('maintains zero steady-state allocations after warmup, seeded determinism, prompt sensitivity, progress sequence, and serialized concurrency', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 17)
		const [context, weights, digest, tokenizerOptions] = await loadDiffuserSource(
			fixture.source,
			64,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokenizerOptions, 'tokenizer options'))
		const opened = await openPassDevice()
		onTestFinished(() => opened.device.destroy())
		const record = recordDevice(opened.device)
		const diffuser = new GraphicsDiffuser(opened.device, {
			context,
			weights,
			tokenizer,
			digest,
		})
		onTestFinished(() => diffuser.destroy())
		expect(diffuser.architecture).toStrictEqual(context.architecture)
		expect(diffuser.digest).toBe(digest)
		expect(diffuser.strict).toBe(true)
		expect(diffuser.limit).toBe(64)

		await diffuser.warmup()
		expect(record.pipelines.count).toBeGreaterThan(0)

		const expectedSchedule = resolveDiffuserSchedule(context.architecture, {
			prompt: 'a red apple',
			steps: 4,
		})
		const events: DiffuserProgress[] = []
		const first = await diffuser.generate({
			prompt: 'a red apple',
			width: 64,
			height: 64,
			steps: 4,
			seed: 42,
			progress: (entry) => {
				events.push(entry)
			},
		})
		expect(events).toStrictEqual(
			expectedSchedule.steps.map((step, index) => ({
				step: index + 1,
				steps: expectedSchedule.steps.length,
				timestep: step.timestep,
			})),
		)

		const steady = [record.buffers.count, record.groups.count, record.pipelines.count]
		const repeat = await diffuser.generate({
			prompt: 'a red apple',
			width: 64,
			height: 64,
			steps: 4,
			seed: 42,
		})
		expect([record.buffers.count, record.groups.count, record.pipelines.count]).toStrictEqual(
			steady,
		)
		expect(repeat.raster.samples).toStrictEqual(first.raster.samples)

		const otherSeed = await diffuser.generate({
			prompt: 'a red apple',
			width: 64,
			height: 64,
			steps: 4,
			seed: 99,
		})
		expect(otherSeed.raster.samples).not.toStrictEqual(first.raster.samples)

		const otherPrompt = await diffuser.generate({
			prompt: 'blue sky',
			width: 64,
			height: 64,
			steps: 4,
			seed: 42,
		})
		expect(otherPrompt.raster.samples).not.toStrictEqual(first.raster.samples)

		const autoSeed = await diffuser.generate({
			prompt: 'a red apple',
			width: 64,
			height: 64,
			steps: 2,
		})
		expect(Number.isInteger(autoSeed.seed)).toBe(true)
		expect(autoSeed.seed).toBeGreaterThanOrEqual(0)
		expect(autoSeed.seed).toBeLessThanOrEqual(0xffff_ffff)

		// Concurrent requests serialize cleanly and preserve deterministic output.
		const [concurrentA, concurrentB] = await Promise.all([
			diffuser.generate({ prompt: 'a red apple', width: 64, height: 64, steps: 4, seed: 42 }),
			diffuser.generate({ prompt: 'a red apple', width: 64, height: 64, steps: 4, seed: 99 }),
		])
		expect(concurrentA.raster.samples).toStrictEqual(first.raster.samples)
		expect(concurrentB.raster.samples).toStrictEqual(otherSeed.raster.samples)
	})

	it('enforces mid-step ABORT, post-destroy DESTROYED, borrowed vs owned device teardown, and ARGUMENT refusals', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 17)
		const [context, weights, digest, tokenizerOptions] = await loadDiffuserSource(
			fixture.source,
			64,
			true,
		)
		const tokenizer = new CLIPTokenizer(requireValue(tokenizerOptions, 'tokenizer options'))
		const borrowed = await openPassDevice()
		onTestFinished(() => borrowed.device.destroy())

		// Constructor refusals: bad digest and head > DIFFUSER_HEAD_LIMIT across CLIP, UNet, VAE.
		const badDigest = captureError(
			() => new GraphicsDiffuser(borrowed.device, { context, weights, tokenizer, digest: 'abc' }),
		)
		expect(isInferError(badDigest) && badDigest.code).toBe('ARGUMENT')

		const badClipArch: DiffuserArchitecture = {
			...context.architecture,
			clip: {
				...context.architecture.clip,
				dimension: DIFFUSER_HEAD_LIMIT + 64,
				heads: 1,
			},
			unet: {
				...context.architecture.unet,
				context: DIFFUSER_HEAD_LIMIT + 64,
			},
		}
		const badClipMemory = new WebAssembly.Memory({
			initial: Math.ceil(
				computeDiffuserLayout(badClipArch, weights.length, context.limit).length / 65_536,
			),
		})
		const badClipHead = captureError(
			() =>
				new GraphicsDiffuser(borrowed.device, {
					context: { ...context, memory: badClipMemory, architecture: badClipArch },
					weights,
					tokenizer,
					digest,
				}),
		)
		expect(isInferError(badClipHead) && badClipHead.code).toBe('ARGUMENT')
		expect(isInferError(badClipHead) && badClipHead.context?.['component']).toBe('clip')

		const badUNetArch: DiffuserArchitecture = {
			...context.architecture,
			unet: {
				...context.architecture.unet,
				stages: context.architecture.unet.stages.map((stage, idx) =>
					idx === 0 ? { ...stage, head: DIFFUSER_HEAD_LIMIT + 1 } : stage,
				),
			},
		}
		const badUNetMemory = new WebAssembly.Memory({
			initial: Math.ceil(
				computeDiffuserLayout(badUNetArch, weights.length, context.limit).length / 65_536,
			),
		})
		const badUNetHead = captureError(
			() =>
				new GraphicsDiffuser(borrowed.device, {
					context: { ...context, memory: badUNetMemory, architecture: badUNetArch },
					weights,
					tokenizer,
					digest,
				}),
		)
		expect(isInferError(badUNetHead) && badUNetHead.code).toBe('ARGUMENT')
		expect(isInferError(badUNetHead) && badUNetHead.context?.['component']).toBe('unet')

		const badMidArch: DiffuserArchitecture = {
			...context.architecture,
			unet: {
				...context.architecture.unet,
				middle: { transformers: 1, heads: 1, head: DIFFUSER_HEAD_LIMIT + 1 },
			},
		}
		const badMidMemory = new WebAssembly.Memory({
			initial: Math.ceil(
				computeDiffuserLayout(badMidArch, weights.length, context.limit).length / 65_536,
			),
		})
		const badMidHead = captureError(
			() =>
				new GraphicsDiffuser(borrowed.device, {
					context: { ...context, memory: badMidMemory, architecture: badMidArch },
					weights,
					tokenizer,
					digest,
				}),
		)
		expect(isInferError(badMidHead) && badMidHead.code).toBe('ARGUMENT')
		expect(isInferError(badMidHead) && badMidHead.context?.['stage']).toBe('middle')

		const badVAEArch: DiffuserArchitecture = {
			...context.architecture,
			vae: {
				...context.architecture.vae,
				stages: [DIFFUSER_HEAD_LIMIT + 1, ...context.architecture.vae.stages.slice(1)],
			},
		}
		const badVAEMemory = new WebAssembly.Memory({
			initial: Math.ceil(
				computeDiffuserLayout(badVAEArch, weights.length, context.limit).length / 65_536,
			),
		})
		const badVAEHead = captureError(
			() =>
				new GraphicsDiffuser(borrowed.device, {
					context: { ...context, memory: badVAEMemory, architecture: badVAEArch },
					weights,
					tokenizer,
					digest,
				}),
		)
		expect(isInferError(badVAEHead) && badVAEHead.code).toBe('ARGUMENT')
		expect(isInferError(badVAEHead) && badVAEHead.context?.['component']).toBe('vae')

		// Request refusals, pre-abort, mid-step abort, recovery, and borrowed destroy.
		const diffuser = new GraphicsDiffuser(borrowed.device, {
			context,
			weights,
			tokenizer,
			digest,
			owned: false,
		})
		await expect(
			diffuser.generate({ prompt: 'a red apple', width: 17, height: 64 }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			diffuser.generate({ prompt: 'a red apple', width: 128, height: 64 }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(diffuser.generate({ prompt: 'a red apple', steps: 0 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(diffuser.generate({ prompt: 'a red apple', guidance: -1 })).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		await expect(
			diffuser.generate({ prompt: 'a red apple', signal: AbortSignal.abort() }),
		).rejects.toMatchObject({ code: 'ABORT' })

		const controller = new AbortController()
		const midSteps: number[] = []
		await expect(
			diffuser.generate({
				prompt: 'a red apple',
				width: 64,
				height: 64,
				steps: 4,
				seed: 5,
				signal: controller.signal,
				progress: (entry) => {
					midSteps.push(entry.step)
					controller.abort()
				},
			}),
		).rejects.toMatchObject({ code: 'ABORT' })
		expect(midSteps).toStrictEqual([1])

		// Diffuser remains usable after an aborted generation.
		const recovered = await diffuser.generate({
			prompt: 'a red apple',
			width: 64,
			height: 64,
			steps: 1,
			seed: 5,
		})
		expect(recovered.raster.width).toBe(64)

		await diffuser.destroy()
		await diffuser.destroy()
		await expect(diffuser.warmup()).rejects.toMatchObject({ code: 'DESTROYED' })
		await expect(diffuser.generate({ prompt: 'a red apple' })).rejects.toMatchObject({
			code: 'DESTROYED',
		})

		// Borrowed device stays usable after owned:false destroy.
		const probe = createPassBuffer(borrowed.device, 16)
		probe.destroy()

		// Out-of-range CLIP token id rejects with ARGUMENT instead of RangeError.
		const badTokenizerDiffuser = new GraphicsDiffuser(borrowed.device, {
			context,
			weights,
			tokenizer: {
				vocabulary: tokenizer.vocabulary,
				length: tokenizer.length,
				begin: tokenizer.begin,
				end: tokenizer.end,
				pad: tokenizer.pad,
				encode: () => Array.from({ length: tokenizer.length }, () => tokenizer.vocabulary + 5),
				decode: () => '',
			},
			digest,
		})
		onTestFinished(() => badTokenizerDiffuser.destroy())
		await expect(
			badTokenizerDiffuser.generate({ prompt: 'a red apple', width: 64, height: 64, steps: 1 }),
		).rejects.toMatchObject({ code: 'ARGUMENT', context: { token: tokenizer.vocabulary + 5 } })

		// Misaligned optional tensor byte length rejects immediately at construction with FORMAT,
		// and destroys an owned real WebGPU device on constructor failure.
		const upBiasKey = 'decoder.up_blocks.0.upsamplers.0.conv.bias'
		const origUpBias = requireValue(weights.vae.get(upBiasKey), 'upsampler bias tensor')
		const badBiasWeights = {
			...weights,
			vae: new Map(weights.vae).set(upBiasKey, {
				...origUpBias,
				bytes: origUpBias.bytes - 1,
			}),
		}
		expect(
			captureError(
				() =>
					new GraphicsDiffuser(borrowed.device, {
						context,
						weights: badBiasWeights,
						tokenizer,
						digest,
					}),
			),
		).toMatchObject({ code: 'FORMAT', context: { name: upBiasKey } })
		const ownedFailOpened = await openPassDevice()
		expect(
			captureError(
				() =>
					new GraphicsDiffuser(ownedFailOpened.device, {
						context,
						weights: badBiasWeights,
						tokenizer,
						digest,
						owned: true,
					}),
			),
		).toMatchObject({ code: 'FORMAT', context: { name: upBiasKey } })
		expect((await ownedFailOpened.device.lost).reason).toBe('destroyed')

		// Owned device is destroyed on owned:true destroy.
		const ownedOpened = await openPassDevice()
		const ownedDiffuser = new GraphicsDiffuser(ownedOpened.device, {
			context,
			weights,
			tokenizer,
			digest,
			owned: true,
		})
		await ownedDiffuser.destroy()
		const lost = await ownedOpened.device.lost
		expect(lost.reason).toBe('destroyed')
	})

	it('creates GraphicsDiffuser through createGraphicsDiffuser with owned and borrowed devices, matches createDiffuser CPU output, and cleans up on load or startup failure', async () => {
		const fixture = buildDiffuserFixture('sd1', 'F16', 17)
		const cpu = await createDiffuser(fixture.source, { limit: 64, strict: true })
		onTestFinished(() => cpu.destroy())
		const gpuOwned = await createGraphicsDiffuser(fixture.source, { limit: 64, strict: true })
		onTestFinished(() => gpuOwned.destroy())

		const request = { prompt: 'a red apple', width: 64, height: 64, steps: 2, seed: 42 }
		const [expected, actual] = await Promise.all([
			cpu.generate(request),
			gpuOwned.generate(request),
		])
		expect(actual.seed).toBe(expected.seed)
		expect(actual.steps).toBe(expected.steps)
		expect(actual.raster.width).toBe(64)
		expect(actual.raster.height).toBe(64)
		const maxFactoryDiff = expected.raster.samples.reduce(
			(best, cpuVal, idx) => Math.max(best, Math.abs((actual.raster.samples[idx] ?? 0) - cpuVal)),
			0,
		)
		expect(maxFactoryDiff).toBeLessThanOrEqual(1)

		await gpuOwned.destroy()
		await expect(gpuOwned.generate(request)).rejects.toMatchObject({ code: 'DESTROYED' })

		// Borrowed device remains open after createGraphicsDiffuser destroy.
		const borrowed = await openPassDevice()
		onTestFinished(() => borrowed.device.destroy())
		const gpuBorrowed = await createGraphicsDiffuser(new MemorySource(fixture.gguf), {
			limit: 64,
			strict: true,
			device: borrowed.device,
		})
		const ggufOut = await gpuBorrowed.generate(request)
		expect(ggufOut.raster.samples).toStrictEqual(actual.raster.samples)
		await gpuBorrowed.destroy()
		const probeAfterBorrowed = createPassBuffer(borrowed.device, 16)
		probeAfterBorrowed.destroy()

		// Load failure rejects cleanly with FORMAT without opening or leaking a device.
		await expect(
			createGraphicsDiffuser(new MemorySource(Uint8Array.of(1, 2, 3, 4)), { limit: 64 }),
		).rejects.toMatchObject({ code: 'FORMAT' })

		// Startup failure rejects cleanly and leaves a borrowed device open.
		const wrongTokenizer = new CLIPTokenizer({
			tokens: ['<|startoftext|>', '<|endoftext|>', 'x</w>'],
			merges: [],
			begin: 0,
			end: 1,
			pad: 1,
			length: fixture.architecture.clip.length,
		})
		await expect(
			createGraphicsDiffuser(fixture.source, { limit: 64, tokenizer: wrongTokenizer }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			createGraphicsDiffuser(fixture.source, {
				limit: 64,
				tokenizer: wrongTokenizer,
				device: borrowed.device,
			}),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		const probeAfterStartupFailure = createPassBuffer(borrowed.device, 16)
		probeAfterStartupFailure.destroy()
	})

	it('applies exact 1e-6 epsilon on SpatialTransformer outer GroupNorm under low-variance activations on WebGPU', async () => {
		const bundle = buildDiffuserFixture('sdxs', 'F32', 41)
		const [rawUnet] = readDiffuserSafetensors(bundle.unetBytes)
		const attenuated = new Set([
			'conv_in.weight',
			'conv_in.bias',
			'down_blocks.0.resnets.0.conv2.weight',
			'down_blocks.0.resnets.0.conv2.bias',
		])
		const scaledUnetWeights = new Map(bundle.weights.unet)
		const scaledEntries = rawUnet.map((tensor) => {
			const shape = tensor.dimensions.toReversed()
			const sourceF32 = new Float32Array(tensor.bytes.slice().buffer)
			const f32 = attenuated.has(tensor.name)
				? Float32Array.from(sourceF32, (value) => Math.fround(value * 1e-3))
				: tensor.name === 'down_blocks.0.attentions.0.norm.bias'
					? Float32Array.from(sourceF32, (_value, index) => (index % 2 === 0 ? 1 : -1))
					: tensor.name === 'down_blocks.0.attentions.0.proj_out.weight'
						? Float32Array.from(sourceF32, (value) => Math.fround(value * 6))
						: sourceF32
			if (f32 !== sourceF32) {
				scaledUnetWeights.set(tensor.name, { shape, values: Float64Array.from(f32) })
			}
			return {
				name: tensor.name,
				dtype: 'F32',
				shape,
				bytes: new Uint8Array(f32.buffer),
			}
		})
		const scaledSource = {
			...bundle.source,
			unet: {
				...bundle.source.unet,
				weights: new MemorySource(buildFixtureSafetensors(scaledEntries)),
			},
		}
		const [context, weights, digest, tokOptions] = await loadDiffuserSource(scaledSource, 64, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sdxs tokenizer options'))
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const gpuDiffuser = new GraphicsDiffuser(device, { context, weights, tokenizer, digest })
		onTestFinished(() => gpuDiffuser.destroy())
		await gpuDiffuser.warmup()

		const prompt = 'a red apple'
		const seed = 42
		const result = await gpuDiffuser.generate({ prompt, width: 32, height: 32, steps: 1, seed })
		const schedule = resolveDiffuserSchedule(bundle.architecture, { prompt, steps: 1 })
		const step0 = requireValue(schedule.steps[0], 'first sdxs step')
		const condRef = computeReferenceCLIP(
			tokenizer.encode(prompt),
			bundle.architecture.clip,
			bundle.weights.clip,
		)
		const initNCHW = transposeSequenceToNCHW(
			Float64Array.from(
				sampleDiffuserNoise(4 * 4 * 4, seed, 0, DIFFUSER_NOISE_STREAM),
				(v) => v * schedule.scale,
			),
			4,
			16,
		)
		const scaledIn = Float64Array.from(initNCHW, (v) => v * step0.input)
		const predRef = computeReferenceUNet(
			scaledIn,
			4,
			4,
			step0.timestep,
			condRef,
			bundle.architecture.clip.length,
			bundle.architecture.unet,
			scaledUnetWeights,
			1,
		)
		const nextLatent = Float64Array.from(
			initNCHW,
			(v, i) => step0.state * v + step0.output * (predRef[i] ?? 0),
		)
		const refRGB = convertNCHWToRGB(
			computeReferenceVAE(nextLatent, 4, 4, bundle.architecture.vae, bundle.weights.vae),
			32,
			32,
			true,
		)
		const maxDiff = Array.from(result.raster.samples, (v, i) =>
			Math.abs(v - (refRGB[i] ?? 0)),
		).reduce((a, b) => Math.max(a, b), 0)
		expect(maxDiff).toBeLessThanOrEqual(1)
	})

	it('matches CPU Diffuser to <= 1 LSB when SpatialTransformer has heads * head !== channels and wide GEGLU proj rows', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F32', 53)
		const stage0 = requireValue(bundle.architecture.unet.stages[0], 'sd1 stage 0')
		const inner = 4
		const ffWidth = 320
		const ffProjRows = ffWidth * 2
		const arch: DiffuserArchitecture = {
			...bundle.architecture,
			unet: {
				...bundle.architecture.unet,
				stages: [{ ...stage0, heads: 1, head: inner }, ...bundle.architecture.unet.stages.slice(1)],
			},
		}
		const [rawClip] = await readDiffuserComponent(bundle.source.clip)
		const [rawUnet] = readDiffuserSafetensors(bundle.unetBytes)
		const [rawVae] = readDiffuserSafetensors(bundle.vaeBytes)
		const prefixes = [
			'down_blocks.0.attentions.0.',
			'up_blocks.1.attentions.0.',
			'up_blocks.1.attentions.1.',
		]
		const customUnet = rawUnet.map((tensor) => {
			const matched = prefixes.find((prefix) => tensor.name.startsWith(prefix))
			if (matched === undefined) return tensor
			const suffix = tensor.name.slice(matched.length)
			if (suffix === 'norm.weight' || suffix === 'norm.bias' || suffix === 'proj_out.bias') {
				return tensor
			}
			const dims =
				suffix === 'proj_in.weight'
					? tensor.dimensions.length === 4
						? [1, 1, stage0.channels, inner]
						: [stage0.channels, inner]
					: suffix === 'proj_out.weight'
						? tensor.dimensions.length === 4
							? [1, 1, inner, stage0.channels]
							: [inner, stage0.channels]
						: suffix === 'transformer_blocks.0.attn2.to_k.weight' ||
							  suffix === 'transformer_blocks.0.attn2.to_v.weight'
							? [arch.unet.context, inner]
							: suffix === 'transformer_blocks.0.ff.net.0.proj.weight'
								? [inner, ffProjRows]
								: suffix === 'transformer_blocks.0.ff.net.0.proj.bias'
									? [ffProjRows]
									: suffix === 'transformer_blocks.0.ff.net.2.weight'
										? [ffWidth, inner]
										: suffix.endsWith('.weight') && tensor.dimensions.length === 2
											? [inner, inner]
											: [inner]
			const count = dims.reduce((acc, dim) => acc * dim, 1)
			const values = Float32Array.from({ length: count }, (_unused, index) =>
				suffix.endsWith('norm1.weight') ||
				suffix.endsWith('norm2.weight') ||
				suffix.endsWith('norm3.weight')
					? 1
					: ((index % 13) - 6) * 0.04,
			)
			return {
				name: tensor.name,
				dimensions: dims,
				format: 'F32' as const,
				bytes: new Uint8Array(values.buffer),
			}
		})
		const [context, weights] = packDiffuserWeights(arch, rawClip, customUnet, rawVae, 32, true)
		const [, , digest, tokOptions] = await loadDiffuserSource(bundle.source, 32, true)
		const tokenizer = new CLIPTokenizer(requireValue(tokOptions, 'sd1 tokenizer options'))
		const cpuDiffuser = new Diffuser({ context, weights, tokenizer, digest })
		onTestFinished(() => cpuDiffuser.destroy())
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const gpuDiffuser = new GraphicsDiffuser(device, { context, weights, tokenizer, digest })
		onTestFinished(() => gpuDiffuser.destroy())
		await gpuDiffuser.warmup()

		const cpuResult = await cpuDiffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 1,
			seed: 19,
		})
		const gpuResult = await gpuDiffuser.generate({
			prompt: 'a red apple',
			width: 32,
			height: 32,
			steps: 1,
			seed: 19,
		})
		const maxDiff = Array.from(gpuResult.raster.samples, (v, i) =>
			Math.abs(v - (cpuResult.raster.samples[i] ?? 0)),
		).reduce((a, b) => Math.max(a, b), 0)
		expect(maxDiff).toBeLessThanOrEqual(1)
	})

	it('executes DIFFUSER_SHADERS.blend matching CPU Philox RePaint formula with and without noise', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const session = createWGSLSession(device, { extensions: { f16: false, subgroups: false } })
		onTestFinished(() => session.destroy())
		const blend = await session.prepare(DIFFUSER_SHADERS.blend)

		const spatial = 16
		const channels = 4
		const total = spatial * channels
		const seed = 91
		const step = 3
		const state = 0.85
		const noise = 0.52

		const latentInit = Float32Array.from({ length: total }, (_, i) => ((i % 7) - 3) * 0.25)
		const reference = Float32Array.from({ length: total }, (_, i) => ((i % 5) - 2) * 0.3)
		const mask = Float32Array.from({ length: spatial }, (_, p) => (p % 2 === 0 ? 0 : 1))

		const latentBuf = createPassBuffer(device, total * 4)
		const refBuf = createPassBuffer(device, total * 4)
		const maskBuf = createPassBuffer(device, spatial * 4)
		onTestFinished(() => {
			latentBuf.destroy()
			refBuf.destroy()
			maskBuf.destroy()
		})
		device.queue.writeBuffer(latentBuf, 0, latentInit)
		device.queue.writeBuffer(refBuf, 0, reference)
		device.queue.writeBuffer(maskBuf, 0, mask)

		const batch = session.batch()
		batch.encode(
			blend.bind({
				latent: { buffer: latentBuf },
				reference: { buffer: refBuf },
				mask: { buffer: maskBuf },
			}),
			{ latent: 0, reference: 0, mask: 0, spatial, channels, seed, step, state, noise },
			[1, 1, 1],
		)
		const read = batch.read(latentBuf, 0, total * 4)
		await batch.execute()
		const actual = new Float32Array(await read)
		const cpuNoise = sampleDiffuserNoise(total, seed, step, DIFFUSER_NOISE_STREAM)
		for (let i = 0; i < total; i += 1) {
			const w = mask[Math.floor(i / channels)] ?? 0
			const refVal = state * (reference[i] ?? 0) + noise * (cpuNoise[i] ?? 0)
			const expected = w * (latentInit[i] ?? 0) + (1 - w) * refVal
			expect(Math.abs((actual[i] ?? 0) - expected)).toBeLessThanOrEqual(1e-4)
		}

		// Zero-noise blend (exact linear interpolation without Philox noise).
		device.queue.writeBuffer(latentBuf, 0, latentInit)
		const zeroBatch = session.batch()
		zeroBatch.encode(
			blend.bind({
				latent: { buffer: latentBuf },
				reference: { buffer: refBuf },
				mask: { buffer: maskBuf },
			}),
			{ latent: 0, reference: 0, mask: 0, spatial, channels, seed, step, state: 1, noise: 0 },
			[1, 1, 1],
		)
		const readZero = zeroBatch.read(latentBuf, 0, total * 4)
		await zeroBatch.execute()
		const zeroActual = new Float32Array(await readZero)
		for (let i = 0; i < total; i += 1) {
			const w = mask[Math.floor(i / channels)] ?? 0
			const expected = w * (latentInit[i] ?? 0) + (1 - w) * (reference[i] ?? 0)
			expect(zeroActual[i]).toBeCloseTo(expected, 6)
		}
	})

	it.for([
		{ label: 'AutoencoderKL', variant: 'sd1' as const },
		{ label: 'AutoencoderTiny (TAESD)', variant: 'sdxs' as const },
	])(
		'matches CPU Diffuser.encode and decode on WebGPU GraphicsDiffuser for $label',
		async ({ variant }) => {
			const bundle = buildDiffuserEncoderBundle(variant, 'F16', 97)
			const { device } = await openPassDevice()
			onTestFinished(() => device.destroy())
			const [cpu, gpu] = await Promise.all([
				createDiffuser(bundle.source, { limit: 64, strict: true }),
				createGraphicsDiffuser(bundle.source, { device, limit: 64, strict: true }),
			])
			onTestFinished(() => {
				cpu.destroy()
				gpu.destroy()
			})
			await gpu.warmup()

			const raster = buildSyntheticRaster(32, 32, 33)
			const [cpuLatent, gpuLatent] = await Promise.all([cpu.encode(raster), gpu.encode(raster)])
			expect([gpuLatent.width, gpuLatent.height, gpuLatent.channels]).toStrictEqual([4, 4, 4])
			let maxLatentDiff = 0
			for (let i = 0; i < cpuLatent.samples.length; i += 1) {
				maxLatentDiff = Math.max(
					maxLatentDiff,
					Math.abs((gpuLatent.samples[i] ?? 0) - (cpuLatent.samples[i] ?? 0)),
				)
			}
			expect(maxLatentDiff).toBeLessThan(1e-3)

			const [cpuDecoded, gpuDecoded] = await Promise.all([
				cpu.decode(cpuLatent),
				gpu.decode(gpuLatent),
			])
			const maxByteDiff = Array.from(gpuDecoded.samples, (v, i) =>
				Math.abs(v - (cpuDecoded.samples[i] ?? 0)),
			).reduce((a, b) => Math.max(a, b), 0)
			expect(maxByteDiff).toBeLessThanOrEqual(1)
		},
	)

	it('matches CPU Diffuser on WebGPU for img2img, 4-channel RePaint, 9-channel native inpainting, and Diffusion LoRA', async () => {
		const { device } = await openPassDevice()
		onTestFinished(() => device.destroy())
		const image = buildSyntheticRaster(32, 32, 41)
		const halfMask = buildSyntheticMask(32, 32, { x0: 16, y0: 0, x1: 32, y1: 32 })

		// 1. img2img (strength = 0 & 0.5) + 4-channel RePaint on sd1 encoder bundle.
		const encBundle = buildDiffuserEncoderBundle('sd1', 'F16', 101)
		const [cpuEnc, gpuEnc] = await Promise.all([
			createDiffuser(encBundle.source, { limit: 64, strict: true }),
			createGraphicsDiffuser(encBundle.source, { device, limit: 64, strict: true }),
		])
		onTestFinished(() => {
			cpuEnc.destroy()
			gpuEnc.destroy()
		})
		await gpuEnc.warmup()

		for (const req of [
			{ prompt: 'a red apple', image, strength: 0, width: 32, height: 32, steps: 2, seed: 5 },
			{ prompt: 'a red apple', image, strength: 0.5, width: 32, height: 32, steps: 2, seed: 5 },
			{
				prompt: 'a red apple',
				image,
				mask: halfMask,
				strength: 0.75,
				width: 32,
				height: 32,
				steps: 2,
				seed: 5,
			},
		]) {
			const [cpuOut, gpuOut] = await Promise.all([cpuEnc.generate(req), gpuEnc.generate(req)])
			expect(gpuOut.steps).toBe(cpuOut.steps)
			const diff = Array.from(gpuOut.raster.samples, (v, i) =>
				Math.abs(v - (cpuOut.raster.samples[i] ?? 0)),
			).reduce((a, b) => Math.max(a, b), 0)
			expect(diff).toBeLessThanOrEqual(1)
		}

		// 2. 9-channel native inpainting UNet parity.
		const inpaintBundle = buildDiffuserEncoderBundle('sd1', 'F16', 103, { inpaint: true })
		const [cpuInp, gpuInp] = await Promise.all([
			createDiffuser(inpaintBundle.source, { limit: 64, strict: true }),
			createGraphicsDiffuser(inpaintBundle.source, { device, limit: 64, strict: true }),
		])
		onTestFinished(() => {
			cpuInp.destroy()
			gpuInp.destroy()
		})
		await gpuInp.warmup()
		const inpaintReq = {
			prompt: 'a red apple',
			image,
			mask: halfMask,
			strength: 0.75,
			width: 32,
			height: 32,
			steps: 2,
			seed: 11,
		}
		const [cpuInpOut, gpuInpOut] = await Promise.all([
			cpuInp.generate(inpaintReq),
			gpuInp.generate(inpaintReq),
		])
		const inpDiff = Array.from(gpuInpOut.raster.samples, (v, i) =>
			Math.abs(v - (cpuInpOut.raster.samples[i] ?? 0)),
		).reduce((a, b) => Math.max(a, b), 0)
		expect(inpDiff).toBeLessThanOrEqual(1)

		// 3. Diffusion LoRA parity + scale=0 0-LSB & identical digest guarantee.
		const loraBytes = buildDiffuserLoRASafetensors([
			{
				prefix: 'lora_te_text_model_encoder_layers_0_self_attn_q_proj',
				style: 'kohya',
				shapeDown: [2, 16],
				shapeUp: [16, 2],
				down: Array.from({ length: 32 }, (_, i) => ((i % 5) - 2) / 4),
				up: Array.from({ length: 32 }, (_, i) => ((i % 7) - 3) / 4),
				alpha: 4,
			},
			{
				prefix: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q',
				style: 'kohya',
				shapeDown: [2, 8],
				shapeUp: [8, 2],
				down: Array.from({ length: 16 }, (_, i) => ((i % 3) - 1) / 2),
				up: Array.from({ length: 16 }, (_, i) => ((i % 5) - 2) / 2),
				alpha: 4,
			},
		])
		const adapter = await createDiffuserAdapter(new MemorySource(loraBytes))
		const [cpuLora, gpuBase, gpuZero, gpuLora] = await Promise.all([
			createDiffuser(encBundle.source, { limit: 64, strict: true, adapters: [adapter] }),
			createGraphicsDiffuser(encBundle.source, { device, limit: 64, strict: true }),
			createGraphicsDiffuser(encBundle.source, {
				device,
				limit: 64,
				strict: true,
				adapters: [adapter.scaled(0)],
			}),
			createGraphicsDiffuser(encBundle.source, {
				device,
				limit: 64,
				strict: true,
				adapters: [adapter],
			}),
		])
		onTestFinished(() => {
			cpuLora.destroy()
			gpuBase.destroy()
			gpuZero.destroy()
			gpuLora.destroy()
		})
		await Promise.all([gpuBase.warmup(), gpuZero.warmup(), gpuLora.warmup()])

		expect(gpuZero.digest).toBe(gpuBase.digest)
		expect(gpuLora.digest).not.toBe(gpuBase.digest)

		const loraReq = { prompt: 'a red apple', width: 32, height: 32, steps: 2, seed: 23 }
		const [cpuLoraOut, gpuBaseOut, gpuZeroOut, gpuLoraOut] = await Promise.all([
			cpuLora.generate(loraReq),
			gpuBase.generate(loraReq),
			gpuZero.generate(loraReq),
			gpuLora.generate(loraReq),
		])
		// scale=0 is 0-LSB bit-identical to base on WebGPU.
		expect(Array.from(gpuZeroOut.raster.samples)).toStrictEqual(
			Array.from(gpuBaseOut.raster.samples),
		)
		expect(Array.from(gpuLoraOut.raster.samples)).not.toStrictEqual(
			Array.from(gpuBaseOut.raster.samples),
		)
		const loraDiff = Array.from(gpuLoraOut.raster.samples, (v, i) =>
			Math.abs(v - (cpuLoraOut.raster.samples[i] ?? 0)),
		).reduce((a, b) => Math.max(a, b), 0)
		expect(loraDiff).toBeLessThanOrEqual(1)
	})
})
