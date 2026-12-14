import type { GGUFTensor, ProjectorLayout } from '@src/core'
import { createRecorder, requireValue } from '@orkestrel/test'
import { WGSL_USAGE } from '@orkestrel/wgsl'
import {
	computeProjectorLayout,
	digestBytes,
	GraphicsEncoder,
	readGGUFHeader,
	readProjector,
	writeProjectorWeights,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { buildTinyProjector, stageNothing, TINY_PROJECTORS } from '../../../setup.js'

describe('GraphicsEncoder', () => {
	it.for([
		{
			label: 'single-format BF16 projector',
			mode: 'bf16',
			expected: [
				'layernorm',
				'bias',
				'gelu',
				'attend',
				'add',
				'rotate',
				'decodeBF16',
				'tile32BF16',
				'tileBF16',
			],
		},
		{
			label: 'single-format F32 projector',
			mode: 'f32',
			expected: [
				'layernorm',
				'bias',
				'gelu',
				'attend',
				'add',
				'rotate',
				'decode',
				'tile32',
				'tile',
			],
		},
		{
			label: 'mixed F32/BF16 projector',
			mode: 'mixed',
			expected: [
				'layernorm',
				'bias',
				'gelu',
				'attend',
				'add',
				'rotate',
				'decode',
				'tile32',
				'tile',
				'decodeBF16',
				'tile32BF16',
				'tileBF16',
			],
		},
	])(
		'compiles only the multiply format variants present in a $label during warmup',
		async ({ mode, expected }) => {
			const { projector, limit } = requireValue(TINY_PROJECTORS[0], 'the narrow projector')
			const bytes = buildTinyProjector(projector)
			const digest = await digestBytes(bytes)
			const header = readGGUFHeader(bytes)
			const shape = readProjector(header.metadata)
			const tensors: readonly GGUFTensor[] =
				mode === 'f32'
					? header.tensors.map((tensor) => ({ ...tensor, format: 'F32' }))
					: header.tensors
			const baseWeights = computeProjectorLayout(shape, limit, tensors)
			const weights: ProjectorLayout =
				mode === 'bf16'
					? {
							...baseWeights,
							patch: baseWeights.patch.map((matrix) => ({ ...matrix, format: 'BF16' })),
							output: {
								...baseWeights.output,
								matrix: { ...baseWeights.output.matrix, format: 'BF16' },
							},
						}
					: mode === 'mixed'
						? {
								...baseWeights,
								patch: baseWeights.patch.map((matrix) => ({ ...matrix, format: 'F32' })),
							}
						: baseWeights
			const memory = new WebAssembly.Memory({
				initial: Math.ceil(weights.length / 65_536),
				maximum: Math.ceil(weights.length / 65_536),
			})
			writeProjectorWeights(memory, bytes, header, weights)

			const compiled: string[] = []
			const bufferEnds = createRecorder()
			const writes = createRecorder()
			const submits = createRecorder()
			const pushes = createRecorder()
			const deviceEnds = createRecorder()
			const buffer = {
				size: 2 ** 32,
				usage: WGSL_USAGE.uniform | WGSL_USAGE.destination | WGSL_USAGE.storage | WGSL_USAGE.source,
				destroy: bufferEnds.handler,
			}
			const device = Object.assign(
				{
					limits: {
						maxBufferSize: 2 ** 32,
						maxStorageBufferBindingSize: 2 ** 32,
						maxStorageBuffersPerShaderStage: 10,
						minStorageBufferOffsetAlignment: 256,
						minUniformBufferOffsetAlignment: 256,
						maxComputeWorkgroupsPerDimension: 65_535,
						maxComputeInvocationsPerWorkgroup: 256,
						maxComputeWorkgroupStorageSize: 16_384,
					},
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: { writeBuffer: writes.handler, submit: submits.handler },
					pushErrorScope: pushes.handler,
					destroy: deviceEnds.handler,
				},
				{
					createBuffer: () => buffer,
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: (descriptor: { readonly label?: string }) => {
						if (descriptor.label !== undefined) compiled.push(descriptor.label)
						return { getCompilationInfo: async () => ({ messages: [] }) }
					},
					createComputePipelineAsync: async () => ({}),
					popErrorScope: async () => null,
				},
			)
			const encoder: GraphicsEncoder = Reflect.construct(GraphicsEncoder, [
				device,
				{
					context: { memory, strict: false, projector: shape, limit },
					weights,
					digest,
				},
			])
			await encoder.warmup()
			await encoder.destroy()
			expect(compiled).toStrictEqual(expected)
		},
	)
})
