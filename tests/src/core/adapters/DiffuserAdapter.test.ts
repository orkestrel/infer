import type { DiffuserAdapterOptions, DiffuserAdapterPair, GGUFFormat } from '@src/core'
import { captureError, requireValue } from '@orkestrel/test'
import {
	createDiffuserAdapter,
	DiffuserAdapter,
	isDiffuserAdapter,
	isInferError,
	loadDiffuserSource,
	MemorySource,
	mergeDiffuserAdapters,
	normalizeDiffuserAdapterKey,
	readDiffuserAdapter,
	widenTensor,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildDiffuserFixture,
	buildDiffuserLoRASafetensors,
	buildFixtureSafetensors,
	encodeFixtureValues,
	packDiffuserTensorForTest,
} from '../../../setup.js'

const DIGEST = 'a'.repeat(64)

const LINEAR_PAIR: DiffuserAdapterPair = {
	target: 'unet',
	name: 'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight',
	rows: 8,
	columns: 8,
	rank: 2,
	alpha: 4,
	down: new Float32Array(2 * 8).fill(0.25),
	up: new Float32Array(8 * 2).fill(0.5),
}

describe('DiffuserAdapter', () => {
	it('constructs an immutable adapter with default scale 1, frozen pairs, and -0 normalization', () => {
		const adapter = new DiffuserAdapter({ digest: DIGEST, pairs: [LINEAR_PAIR] })
		expect(isDiffuserAdapter(adapter)).toBe(true)
		expect(adapter.digest).toBe(DIGEST)
		expect(adapter.scale).toBe(1)
		expect(adapter.pairs).toHaveLength(1)
		expect(Object.isFrozen(adapter.pairs)).toBe(true)
		expect(Object.isFrozen(adapter.pairs[0])).toBe(true)
		const zero = new DiffuserAdapter({ digest: DIGEST, pairs: [LINEAR_PAIR], scale: -0 })
		expect(Object.is(zero.scale, 0)).toBe(true)
	})

	it('returns a zero-copy scaled view sharing exact down and up arrays', () => {
		const adapter = new DiffuserAdapter({ digest: DIGEST, pairs: [LINEAR_PAIR] })
		const scaled = adapter.scaled(0.5)
		expect(scaled).not.toBe(adapter)
		expect(scaled.scale).toBe(0.5)
		expect(adapter.scale).toBe(1)
		expect(scaled.digest).toBe(adapter.digest)
		expect(scaled.pairs).toBe(adapter.pairs)
		expect(scaled.pairs[0]?.down).toBe(adapter.pairs[0]?.down)
		expect(scaled.pairs[0]?.up).toBe(adapter.pairs[0]?.up)
		expect(Object.is(adapter.scaled(-0).scale, 0)).toBe(true)
	})

	it('refuses invalid constructor options and non-finite scales with ARGUMENT', () => {
		const invalidOptions: readonly DiffuserAdapterOptions[] = [
			{ digest: 'short', pairs: [LINEAR_PAIR] },
			{ digest: DIGEST, pairs: [] },
			{ digest: DIGEST, pairs: [LINEAR_PAIR, LINEAR_PAIR] },
			{
				digest: DIGEST,
				pairs: [LINEAR_PAIR],
				scale: Number.POSITIVE_INFINITY,
			},
			{
				digest: DIGEST,
				pairs: [{ ...LINEAR_PAIR, down: new Float32Array(4) }],
			},
			{
				digest: DIGEST,
				pairs: [{ ...LINEAR_PAIR, alpha: 0 }],
			},
		]
		for (const options of invalidOptions) {
			const error = captureError(() => new DiffuserAdapter(options))
			expect(isInferError(error) ? error.code : undefined).toBe('ARGUMENT')
		}
		const adapter = new DiffuserAdapter({ digest: DIGEST, pairs: [LINEAR_PAIR] })
		for (const badScale of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
			const error = captureError(() => adapter.scaled(badScale))
			expect(isInferError(error) ? error.code : undefined).toBe('ARGUMENT')
		}
	})
})

describe('normalizeDiffuserAdapterKey', () => {
	it.for([
		{
			input: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q',
			expected: [
				'unet',
				'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight',
			] as const,
		},
		{
			input: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_out_0',
			expected: [
				'unet',
				'down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_out.0.weight',
			] as const,
		},
		{
			input: 'lora_unet_up_blocks_1_attentions_2_transformer_blocks_0_ff_net_0_proj',
			expected: [
				'unet',
				'up_blocks.1.attentions.2.transformer_blocks.0.ff.net.0.proj.weight',
			] as const,
		},
		{
			input: 'lora_unet_mid_block_resnets_0_conv1',
			expected: ['unet', 'mid_block.resnets.0.conv1.weight'] as const,
		},
		{
			input: 'lora_unet_down_blocks_0_resnets_0_time_emb_proj',
			expected: ['unet', 'down_blocks.0.resnets.0.time_emb_proj.weight'] as const,
		},
		{
			input: 'lora_unet_down_blocks_0_resnets_0_conv_shortcut',
			expected: ['unet', 'down_blocks.0.resnets.0.conv_shortcut.weight'] as const,
		},
		{
			input: 'lora_unet_time_embedding_linear_1',
			expected: ['unet', 'time_embedding.linear_1.weight'] as const,
		},
		{
			input: 'lora_te_text_model_encoder_layers_0_self_attn_q_proj',
			expected: ['clip', 'encoder.layers.0.self_attn.q_proj.weight'] as const,
		},
		{
			input: 'lora_te1_text_model_encoder_layers_1_mlp_fc2',
			expected: ['clip', 'encoder.layers.1.mlp.fc2.weight'] as const,
		},
		{
			input: 'unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.processor.to_k_lora',
			expected: [
				'unet',
				'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_k.weight',
			] as const,
		},
		{
			input: 'unet.mid_block.attentions.0.transformer_blocks.0.attn2.processor.to_out_lora',
			expected: [
				'unet',
				'mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0.weight',
			] as const,
		},
		{
			input: 'base_model.model.text_encoder.text_model.encoder.layers.0.self_attn.v_proj',
			expected: ['clip', 'encoder.layers.0.self_attn.v_proj.weight'] as const,
		},
		{
			input: 'base_model.model.down_blocks.0.attentions.0.proj_in',
			expected: ['unet', 'down_blocks.0.attentions.0.proj_in.weight'] as const,
		},
		{
			input: 'lora_te2_text_model_encoder_layers_0_self_attn_q_proj',
			expected: undefined,
		},
		{
			input: 'unrelated_prefix_weight',
			expected: undefined,
		},
	])('normalizes $input', ({ input, expected }) => {
		expect(normalizeDiffuserAdapterKey(input)).toStrictEqual(expected)
	})
})

describe('readDiffuserAdapter & createDiffuserAdapter', () => {
	it.for(['F32', 'F16', 'BF16', 'F64', 'I32', 'I64'] as const)(
		'reads Kohya LoRA with 0D scalar .alpha stored as %s',
		async (alphaDtype) => {
			const bytes = buildDiffuserLoRASafetensors([
				{
					prefix: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q',
					style: 'kohya',
					shapeDown: [2, 8],
					shapeUp: [8, 2],
					down: Array.from({ length: 16 }, (_, i) => (i + 1) / 32),
					up: Array.from({ length: 16 }, (_, i) => (16 - i) / 32),
					dtype: 'F16',
					alpha: 6,
					alphaDtype,
					alphaShape: [],
				},
			])
			const adapter = await createDiffuserAdapter(new MemorySource(bytes), { scale: 0.75 })
			expect(isDiffuserAdapter(adapter)).toBe(true)
			expect(adapter.scale).toBe(0.75)
			expect(adapter.pairs).toHaveLength(1)
			const pair = requireValue(adapter.pairs[0], 'parsed pair')
			expect(pair.target).toBe('unet')
			expect(pair.name).toBe('down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight')
			expect([pair.rows, pair.columns, pair.rank, pair.alpha]).toStrictEqual([8, 8, 2, 6])
		},
	)

	it('reads Diffusers/PEFT LoRA (2D linear + 4D 3x3 conv + CLIP + UNet) and respects input.alpha fallback', async () => {
		const bytes = buildDiffuserLoRASafetensors([
			{
				prefix: 'text_encoder.text_model.encoder.layers.0.self_attn.q_proj',
				style: 'diffusers',
				shapeDown: [2, 16],
				shapeUp: [16, 2],
				down: Array.from({ length: 32 }, (_, i) => ((i % 5) - 2) / 16),
				up: Array.from({ length: 32 }, (_, i) => ((i % 7) - 3) / 16),
				dtype: 'BF16',
			},
			{
				prefix: 'lora_unet_down_blocks_0_resnets_0_conv1',
				style: 'kohya',
				shapeDown: [2, 8, 3, 3],
				shapeUp: [8, 2, 1, 1],
				down: Array.from({ length: 2 * 8 * 9 }, (_, i) => ((i % 9) - 4) / 32),
				up: Array.from({ length: 8 * 2 }, (_, i) => ((i % 3) - 1) / 16),
				dtype: 'F32',
				alpha: 4,
				alphaShape: [1],
			},
		])
		const options = await readDiffuserAdapter(new MemorySource(bytes), { alpha: 10 })
		expect(options.pairs).toHaveLength(2)
		const clipPair = requireValue(
			options.pairs.find((entry) => entry.target === 'clip'),
			'clip pair',
		)
		const convPair = requireValue(
			options.pairs.find((entry) => entry.target === 'unet'),
			'conv pair',
		)
		expect(clipPair.name).toBe('encoder.layers.0.self_attn.q_proj.weight')
		expect([clipPair.rows, clipPair.columns, clipPair.rank, clipPair.alpha]).toStrictEqual([
			16, 16, 2, 10,
		])
		expect(convPair.name).toBe('down_blocks.0.resnets.0.conv1.weight')
		expect([convPair.rows, convPair.columns, convPair.rank, convPair.alpha]).toStrictEqual([
			8, 72, 2, 4,
		])
	})

	it('rejects asynchronously on invalid source, signal, input, or malformed safetensors', async () => {
		const validBytes = buildDiffuserLoRASafetensors([
			{
				prefix: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q',
				style: 'kohya',
				shapeDown: [2, 8],
				shapeUp: [8, 2],
				down: Array.from({ length: 16 }, () => 0.125),
				up: Array.from({ length: 16 }, () => 0.25),
				alpha: 2,
			},
		])
		const controller = new AbortController()
		controller.abort()
		await expect(
			readDiffuserAdapter(new MemorySource(validBytes), { signal: controller.signal }),
		).rejects.toMatchObject({ code: 'ABORT' })
		await expect(
			readDiffuserAdapter(new MemorySource(validBytes), { scale: Number.NaN }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(
			readDiffuserAdapter(new MemorySource(validBytes), { alpha: -1 }),
		).rejects.toMatchObject({ code: 'ARGUMENT' })

		// Unpaired down tensor without up partner.
		const unpaired = buildFixtureSafetensors([
			{
				name: 'lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight',
				dtype: 'F32',
				shape: [2, 8],
				bytes: encodeFixtureValues(
					Array.from({ length: 16 }, () => 0.25),
					'F32',
				),
			},
		])
		await expect(readDiffuserAdapter(new MemorySource(unpaired))).rejects.toMatchObject({
			code: 'FORMAT',
		})

		// Empty / unrecognized keys only.
		const unknownOnly = buildDiffuserLoRASafetensors([
			{
				prefix: 'lora_te2_text_model_encoder_layers_0_self_attn_q_proj',
				style: 'kohya',
				shapeDown: [2, 8],
				shapeUp: [8, 2],
				down: Array.from({ length: 16 }, () => 0.25),
				up: Array.from({ length: 16 }, () => 0.25),
				alpha: 2,
			},
		])
		await expect(createDiffuserAdapter(new MemorySource(unknownOnly))).rejects.toMatchObject({
			code: 'FORMAT',
		})
	})
})

describe('mergeDiffuserAdapters', () => {
	it.for(['F32', 'F16', 'BF16', 'Q8_0', 'Q5_0', 'Q4_K', 'Q6_K'] as const)(
		'merges stacked adapters in FP64 and re-quantizes once into %s matching FP64 reference',
		(format: GGUFFormat) => {
			const rows = 4
			const columns = 256
			const rank = 2
			const packed = packDiffuserTensorForTest(
				'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight',
				[rows, columns],
				format,
				31,
			)
			const baseWidened = widenTensor(
				new Uint8Array(packed.context.memory.buffer, packed.tensor.offset, packed.tensor.bytes),
				packed.tensor.format,
			)
			const down1 = Float32Array.from({ length: rank * columns }, (_, i) => ((i % 7) - 3) / 64)
			const up1 = Float32Array.from({ length: rows * rank }, (_, i) => ((i % 5) - 2) / 16)
			const down2 = Float32Array.from({ length: rank * columns }, (_, i) => ((i % 11) - 5) / 64)
			const up2 = Float32Array.from({ length: rows * rank }, (_, i) => ((i % 3) - 1) / 16)
			const a1 = new DiffuserAdapter({
				digest: '1'.repeat(64),
				scale: 0.8,
				pairs: [
					{
						target: 'unet',
						name: packed.name,
						rows,
						columns,
						rank,
						alpha: 4,
						down: down1,
						up: up1,
					},
				],
			})
			const a2 = new DiffuserAdapter({
				digest: '2'.repeat(64),
				scale: -0.5,
				pairs: [
					{
						target: 'unet',
						name: packed.name,
						rows,
						columns,
						rank,
						alpha: 2,
						down: down2,
						up: up2,
					},
				],
			})

			const [mergedContext, mergedWeights] = mergeDiffuserAdapters(packed.context, packed.weights, [
				a1,
				a2,
			])
			const mergedTensor = requireValue(mergedWeights.unet.get(packed.name), 'merged tensor')
			expect(mergedTensor.format).toBe(format)
			expect(mergedTensor.bytes).toBe(packed.tensor.bytes)
			const actual = widenTensor(
				new Uint8Array(mergedContext.memory.buffer, mergedTensor.offset, mergedTensor.bytes),
				mergedTensor.format,
			)

			// Independent FP64 reference sum.
			const expected = new Float64Array(rows * columns)
			for (let r = 0; r < rows; r += 1) {
				for (let c = 0; c < columns; c += 1) {
					let acc = baseWidened[r * columns + c] ?? 0
					for (let k = 0; k < rank; k += 1) {
						acc += 0.8 * (4 / rank) * (up1[r * rank + k] ?? 0) * (down1[k * columns + c] ?? 0)
						acc += -0.5 * (2 / rank) * (up2[r * rank + k] ?? 0) * (down2[k * columns + c] ?? 0)
					}
					expected[r * columns + c] = acc
				}
			}
			let maxErr = 0
			for (let i = 0; i < expected.length; i += 1) {
				maxErr = Math.max(maxErr, Math.abs((actual[i] ?? 0) - (expected[i] ?? 0)))
			}
			const tolerance =
				format === 'F32'
					? 1e-6
					: format === 'F16'
						? 1e-3
						: format === 'BF16'
							? 5e-3
							: format === 'Q8_0' || format === 'Q6_K'
								? 1e-2
								: 6e-2
			expect(maxErr).toBeLessThanOrEqual(tolerance)
		},
	)

	it('maps 4D 3x3 Conv2D OIHW LoRA down weights onto OHWI packed weights exactly and preserves 0-LSB at scale 0', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F32', 23)
		const [context, weights] = await loadDiffuserSource(bundle.source, 64, true)
		const convName = 'down_blocks.0.resnets.0.conv1.weight'
		const baseTensor = requireValue(weights.unet.get(convName), 'conv1 tensor')
		const [oc, kh, kw, ic] = baseTensor.shape
		const rows = requireValue(oc, 'oc')
		const kH = requireValue(kh, 'kh')
		const kW = requireValue(kw, 'kw')
		const inC = requireValue(ic, 'ic')
		const columns = inC * kH * kW
		const rank = 2
		const downOIHW = Float32Array.from({ length: rank * columns }, (_, i) => ((i % 13) - 6) / 32)
		const up = Float32Array.from({ length: rows * rank }, (_, i) => ((i % 7) - 3) / 16)
		const adapter = new DiffuserAdapter({
			digest: '3'.repeat(64),
			scale: 1,
			pairs: [
				{
					target: 'unet',
					name: convName,
					rows,
					columns,
					rank,
					alpha: 2,
					down: downOIHW,
					up,
				},
			],
		})

		// scale === 0 must return exact original memory and weights with 0-LSB diff.
		const [zeroContext, zeroWeights] = mergeDiffuserAdapters(context, weights, [adapter.scaled(0)])
		expect(zeroContext).toBe(context)
		expect(zeroWeights).toBe(weights)

		// Active scale === 1 must match OIHW -> OHWI reference exactly.
		const [mergedContext, mergedWeights] = mergeDiffuserAdapters(context, weights, [adapter])
		const baseWide = widenTensor(
			new Uint8Array(context.memory.buffer, baseTensor.offset, baseTensor.bytes),
			baseTensor.format,
		)
		const mergedTensor = requireValue(mergedWeights.unet.get(convName), 'merged conv1')
		const mergedWide = widenTensor(
			new Uint8Array(mergedContext.memory.buffer, mergedTensor.offset, mergedTensor.bytes),
			mergedTensor.format,
		)
		for (let r = 0; r < rows; r += 1) {
			for (let ky = 0; ky < kH; ky += 1) {
				for (let kx = 0; kx < kW; kx += 1) {
					for (let c = 0; c < inC; c += 1) {
						const ohwiCol = (ky * kW + kx) * inC + c
						const oihwCol = (c * kH + ky) * kW + kx
						let expected = baseWide[r * columns + ohwiCol] ?? 0
						for (let k = 0; k < rank; k += 1) {
							expected += (up[r * rank + k] ?? 0) * (downOIHW[k * columns + oihwCol] ?? 0)
						}
						expect(mergedWide[r * columns + ohwiCol]).toBeCloseTo(expected, 5)
					}
				}
			}
		}
	})

	it('throws BINDING for missing target tensors or mismatched shapes even when scale is 0', async () => {
		const bundle = buildDiffuserFixture('sd1', 'F16', 29)
		const [context, weights] = await loadDiffuserSource(bundle.source, 64, true)
		const missing = new DiffuserAdapter({
			digest: '4'.repeat(64),
			scale: 0,
			pairs: [
				{
					target: 'unet',
					name: 'nonexistent.layer.weight',
					rows: 8,
					columns: 8,
					rank: 2,
					alpha: 2,
					down: new Float32Array(16),
					up: new Float32Array(16),
				},
			],
		})
		const errMissing = captureError(() => mergeDiffuserAdapters(context, weights, [missing]))
		expect(isInferError(errMissing) ? errMissing.code : undefined).toBe('BINDING')

		const wrongShape = new DiffuserAdapter({
			digest: '5'.repeat(64),
			scale: 0,
			pairs: [
				{
					target: 'unet',
					name: 'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight',
					rows: 99,
					columns: 8,
					rank: 2,
					alpha: 2,
					down: new Float32Array(16),
					up: new Float32Array(99 * 2),
				},
			],
		})
		const errShape = captureError(() => mergeDiffuserAdapters(context, weights, [wrongShape]))
		expect(isInferError(errShape) ? errShape.code : undefined).toBe('BINDING')
	})
})
