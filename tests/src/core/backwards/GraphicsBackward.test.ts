import type {
	AttentionLayout,
	DeltaLayout,
	ExecutorContext,
	OptimizerStep,
	PassDispatch,
	WeightLayout,
} from '@src/core'
import { captureError, createRecorder } from '@orkestrel/test'
import { renderWGSLProgram, WGSL_USAGE } from '@orkestrel/wgsl'
import {
	BACKWARD_LIMITS,
	BACKWARD_PROGRAMS,
	BACKWARD_SHAPES,
	computeMemoryLayout,
	computeTensorDimensions,
	DELTA_WY_CHUNK,
	FORWARD_CHUNK,
	GraphicsBackward,
	importBase,
	isInferError,
	PASS_GEMM_MIN,
	PASS_SKINNY_RANK,
	PASS_SKINNY_SPAN,
	quantizeBase,
	resolveSkinnyPass,
	SECTION_TARGET_SUFFIXES,
} from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
	buildConfigJSON,
	buildFixtureSafetensors,
	buildFixtureValues,
	buildMoEBase,
	buildTinyBase,
	buildFixtureTokenizerJSON,
	createBackboneOptions,
	createValidatedMockDevice,
	stageNothing,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

describe('GraphicsBackward', () => {
	it('refuses a mismatched options.device before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const mismatch = captureError(() =>
			Reflect.construct(GraphicsBackward, [
				{},
				{
					context: options.context,
					weights: options.weights,
					device: {},
				},
			]),
		)
		expect(mismatch).toMatchObject({
			code: 'ARGUMENT',
			context: { field: 'device' },
		})
	})

	it('refuses head widths past BACKWARD_LIMITS.headLimit with UNSUPPORTED and admits a granitemoe architecture to the device limits', async () => {
		const denseOptions = await createBackboneOptions(buildTinyBase(), 16)
		await denseOptions.executor.destroy()
		const wideHeadContext = {
			...denseOptions.context,
			architecture: {
				...denseOptions.context.architecture,
				head: BACKWARD_LIMITS.headLimit + 64,
			},
		}
		expect(
			captureError(() =>
				Reflect.construct(GraphicsBackward, [
					undefined,
					{ context: wideHeadContext, weights: denseOptions.weights },
				]),
			),
		).toMatchObject({
			code: 'UNSUPPORTED',
			context: {
				head: BACKWARD_LIMITS.headLimit + 64,
				limit: BACKWARD_LIMITS.headLimit,
			},
		})

		const moeOptions = await createBackboneOptions(
			buildMoEBase({
				architecture: TINY_MOE_ARCHITECTURE,
				format: 'F32',
				seed: 11,
			}),
			16,
		)
		await moeOptions.executor.destroy()
		const admitted = captureError(() =>
			Reflect.construct(GraphicsBackward, [
				undefined,
				{ context: moeOptions.context, weights: moeOptions.weights },
			]),
		)
		expect(admitted).toBeInstanceOf(TypeError)
		expect(isInferError(admitted)).toBe(false)
	})

	it('routes no skinny program in strict mode and routes only qualifying F32 low-rank shapes in fast mode', () => {
		const limit = 65_535
		const bindings = [
			{ buffer: 0, offset: 0, size: 4_194_304 },
			{ buffer: 2, offset: 0, size: 65_536 },
		]
		const multiply = [1, 3, 4, PASS_SKINNY_RANK].flatMap((rows) =>
			[PASS_SKINNY_SPAN, 1000].flatMap((columns) =>
				[PASS_GEMM_MIN, 5, 63, 64].map((count): PassDispatch => ({
					program: 'multiply',
					format: 'F32',
					bindings,
					groups: [1, Math.ceil(count / 32), 1],
					parameters: [0, 0, rows, columns, 0, count * columns, rows, count],
				})),
			),
		)
		const transpose = [1, 3, 4, PASS_SKINNY_RANK].flatMap((columns) =>
			[PASS_SKINNY_SPAN, 1000].flatMap((rows) =>
				[PASS_GEMM_MIN, 5, 63].flatMap((count) =>
					[0, 1].map((accumulate): PassDispatch => ({
						program: 'transpose',
						format: 'F32',
						bindings,
						groups: [1, Math.ceil(count / 32), 1],
						parameters: [0, 0, rows, columns, 0, rows, count * rows, columns, count, accumulate],
					})),
				),
			),
		)
		expect(multiply).toHaveLength(32)
		expect(transpose).toHaveLength(48)
		expect(
			[...multiply, ...transpose].map((dispatch) => resolveSkinnyPass(dispatch, limit, true)),
		).toStrictEqual([...multiply, ...transpose].map(() => undefined))
		expect(multiply.map((dispatch) => resolveSkinnyPass(dispatch, limit, false))).toStrictEqual(
			multiply.map((dispatch) => ({
				program: 'skinnyMultiply',
				groups: [dispatch.parameters[7], 1, 1],
			})),
		)
		expect(transpose.map((dispatch) => resolveSkinnyPass(dispatch, limit, false))).toStrictEqual(
			transpose.map((dispatch) => ({
				program: 'skinnyTranspose',
				groups: [dispatch.parameters[8], 1, 1],
			})),
		)

		const product = {
			program: 'multiply',
			format: 'F32',
			bindings,
			groups: [1, 1, 1],
		} as const
		const gradient = {
			program: 'transpose',
			format: 'F32',
			bindings,
			groups: [1, 1, 1],
		} as const
		const skipped: ReadonlyArray<readonly [label: string, dispatch: PassDispatch]> = [
			[
				'a multiply past PASS_SKINNY_RANK rows',
				{
					...product,
					parameters: [0, 0, PASS_SKINNY_RANK + 1, 1000, 0, 0, 17, 5],
				},
			],
			['a multiply of no rows', { ...product, parameters: [0, 0, 0, 1000, 0, 0, 1, 5] }],
			[
				'a multiply short of PASS_SKINNY_SPAN columns',
				{
					...product,
					parameters: [0, 0, 3, PASS_SKINNY_SPAN - 1, 0, 0, 3, 5],
				},
			],
			[
				'a multiply short of PASS_GEMM_MIN rows',
				{
					...product,
					parameters: [0, 0, 3, 1000, 0, 0, 3, PASS_GEMM_MIN - 1],
				},
			],
			[
				'a multiply past the workgroup limit',
				{ ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, limit + 1] },
			],
			['a fused multiply mode', { ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, 5, 1] }],
			[
				'a Q8_0 multiply',
				{
					...product,
					format: 'Q8_0',
					parameters: [0, 0, 3, 1024, 0, 0, 3, 5],
				},
			],
			[
				'a transpose past PASS_SKINNY_RANK columns',
				{
					...gradient,
					parameters: [0, 0, 1000, PASS_SKINNY_RANK + 1, 0, 1000, 0, 17, 5, 0],
				},
			],
			[
				'a transpose of no columns',
				{
					...gradient,
					parameters: [0, 0, 1000, 0, 0, 1000, 0, 1, 5, 0],
				},
			],
			[
				'a transpose short of PASS_SKINNY_SPAN rows',
				{
					...gradient,
					parameters: [0, 0, PASS_SKINNY_SPAN - 1, 3, 0, 255, 0, 3, 5, 0],
				},
			],
			[
				'a transpose short of PASS_GEMM_MIN rows',
				{
					...gradient,
					parameters: [0, 0, 1000, 3, 0, 1000, 0, 3, PASS_GEMM_MIN - 1, 1],
				},
			],
			[
				'a transpose past the workgroup limit',
				{
					...gradient,
					parameters: [0, 0, 1000, 3, 0, 1000, 0, 3, limit + 1, 1],
				},
			],
			[
				'a Q8_0 transpose',
				{
					...gradient,
					format: 'Q8_0',
					parameters: [0, 0, 1024, 3, 0, 1024, 0, 3, 5, 0],
				},
			],
			[
				'an outer pass',
				{
					program: 'outer',
					bindings,
					groups: [1, 1, 1],
					parameters: [0, 3, 0, 1000, 0, 3, 1000, 5, 0, 1],
				},
			],
		]
		expect(
			skipped
				.filter(([, dispatch]) => resolveSkinnyPass(dispatch, limit, false) !== undefined)
				.map(([label]) => label),
		).toStrictEqual([])
		expect(
			resolveSkinnyPass({ ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, 63] }, 62, false),
		).toBeUndefined()
	})

	it('caps readout cache at BACKWARD_LIMITS.readoutCacheCap and sizes deltaRecurBwd WY scratch slots for per-(b, c) reuse and fallback', () => {
		expect(BACKWARD_LIMITS.readoutCacheCap).toBe(128 * 1024 * 1024)
		expect(2 * 248_320 * 4).toBeLessThanOrEqual(BACKWARD_LIMITS.readoutCacheCap)
		const rowBytes = 248_320 * 4
		const rawCacheBatch = Math.floor(BACKWARD_LIMITS.readoutCacheCap / rowBytes)
		const alignedCacheBatch =
			rawCacheBatch >= 64 ? Math.floor(rawCacheBatch / 64) * 64 : rawCacheBatch
		expect(alignedCacheBatch).toBe(128)
		expect(alignedCacheBatch * rowBytes).toBeLessThanOrEqual(BACKWARD_LIMITS.readoutCacheCap)
		expect(1024 * rowBytes).toBeGreaterThan(BACKWARD_LIMITS.readoutCacheCap)

		expect(
			BACKWARD_SHAPES.deltaRecurBwd.members.slice(-6).map((member) => member.name),
		).toStrictEqual(['batch', 'rowStride', 'stateStride', 'scratchStride', 'chunks', 'slotChunks'])
		const rendered = Object.values(BACKWARD_PROGRAMS.deltaRecurBwd).map((program) =>
			renderWGSLProgram(program, {
				extensions: { f16: false, subgroups: false },
			}),
		)
		expect(rendered).toHaveLength(15)
		expect(rendered.every((source) => source.includes('shape.batch'))).toBe(true)

		// Verify per-(b, c) WY scratch slot sizing across non-multiple-of-64 lengths and > 96 MiB fallback
		const cases = [
			{
				batches: 2,
				perSeqSeg: 96,
				values: 4,
				head: 16,
				expectReuse: true,
			},
			{
				batches: 2,
				perSeqSeg: 512,
				values: 16,
				head: 128,
				expectReuse: true,
			},
			{
				batches: 4,
				perSeqSeg: 2048,
				values: 16,
				head: 128,
				expectReuse: false,
			},
		]
		for (const item of cases) {
			const wyChunks = Math.max(1, Math.ceil(item.perSeqSeg / DELTA_WY_CHUNK))
			const wyWidth = Math.min(DELTA_WY_CHUNK, item.perSeqSeg)
			const deltaInner = item.values * item.head
			const floats =
				3 * item.values * wyWidth + 6 * item.values * wyWidth * wyWidth + 7 * wyWidth * deltaInner
			const totalBytes = item.batches * wyChunks * floats * 4
			const slots = totalBytes <= 96 * 1024 * 1024 ? item.batches * wyChunks : item.batches
			expect(totalBytes <= 96 * 1024 * 1024).toBe(item.expectReuse)
			expect(slots).toBe(item.expectReuse ? item.batches * wyChunks : item.batches)
		}
	})

	it.for([
		{ format: 'F32' as const, strict: false, expectQ8: false },
		{ format: 'Q8_0' as const, strict: false, expectQ8: true },
		{ format: 'Q8_0' as const, strict: true, expectQ8: false },
	])(
		'prepares wideMultiplyQ8_0 and tallTransposeQ8_0 for $format strict=$strict only when Q8_0 and non-strict',
		async ({ format, strict, expectQ8 }) => {
			const hidden = 256
			const kv = 128
			const ffn = 512
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				['model.layers.0.input_layernorm.weight', [hidden]],
				['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
				['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
				['model.layers.0.post_attention_layernorm.weight', [hidden]],
				['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
				['model.norm.weight', [hidden]],
			]
			const f32Base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const count = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, count), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
						)
						return {
							name,
							dtype: 'F32' as const,
							shape,
							bytes: new Uint8Array(vals.buffer),
						}
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 4,
					num_key_value_heads: 2,
					num_hidden_layers: 1,
				}),
			)
			const baseBytes = format === 'Q8_0' ? quantizeBase(f32Base, 'Q8_0') : f32Base
			const options = await createBackboneOptions(baseBytes, 64)
			onTestFinished(() => options.executor.destroy())
			const compiled: string[] = []
			const bufferEnds = createRecorder()
			const writes = createRecorder()
			const submits = createRecorder()
			const pushes = createRecorder()
			const deviceEnds = createRecorder()
			const limits = {
				maxBufferSize: 2 ** 32,
				maxStorageBufferBindingSize: 2 ** 32,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: 256,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			}
			const device = Object.assign(
				{
					limits,
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: writes.handler,
						submit: submits.handler,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: pushes.handler,
					destroy: deviceEnds.handler,
				},
				{
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
						size: descriptor.size,
						usage: descriptor.usage,
						destroy: bufferEnds.handler,
						mapAsync: async () => undefined,
						getMappedRange: () => new ArrayBuffer(descriptor.size),
						unmap: () => undefined,
					}),
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: (descriptor: { readonly label?: string }) => {
						if (descriptor.label !== undefined) compiled.push(descriptor.label)
						return {
							getCompilationInfo: async () => ({ messages: [] }),
						}
					},
					createComputePipelineAsync: async () => ({}),
					createCommandEncoder: () => ({
						clearBuffer: () => undefined,
						copyBufferToBuffer: () => undefined,
						beginComputePass: () => ({
							setPipeline: () => undefined,
							setBindGroup: () => undefined,
							dispatchWorkgroups: () => undefined,
							end: () => undefined,
						}),
						finish: () => ({}),
					}),
					popErrorScope: async () => null,
				},
			)
			const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				device,
				{
					context: { ...options.context, strict },
					weights: options.weights,
				},
			])
			await backward.configure({
				mode: 'section',
				segment: 64,
				section: { targets: ['attn_q'] },
			})
			await backward.zero()
			await backward.accumulate({
				tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 8),
				prompt: 2,
			})
			await backward.destroy()
			expect(compiled.includes('wideMultiplyQ8_0.main')).toBe(expectQ8)
			expect(compiled.includes('tallTransposeQ8_0.main')).toBe(expectQ8)
			expect(compiled.includes('attendBwd.fwdStatsFast64')).toBe(!strict)
			expect(compiled.includes('attendBwd.bwdQFast64')).toBe(!strict)
			expect(compiled.includes('attendBwd.bwdKVFast64')).toBe(!strict)
			expect(compiled.includes('attendBwd.fwdStatsFast')).toBe(false)
		},
	)

	it.for([
		{
			head: 16,
			strict: false,
			expected: ['attendBwd.fwdStatsFast', 'attendBwd.bwdQ', 'attendBwd.bwdKVFast'],
		},
		{
			head: 18,
			strict: false,
			expected: ['attendBwd.fwdStats', 'attendBwd.bwdQ', 'attendBwd.bwdKV'],
		},
		{
			head: 20,
			strict: false,
			expected: ['attendBwd.fwdStatsFast64', 'attendBwd.bwdQFast64', 'attendBwd.bwdKVFast64'],
		},
		{
			head: 32,
			strict: false,
			expected: ['attendBwd.fwdStatsFast64', 'attendBwd.bwdQFast64', 'attendBwd.bwdKVFast64'],
		},
		{
			head: 48,
			strict: false,
			expected: ['attendBwd.fwdStatsFast64', 'attendBwd.bwdQFast64', 'attendBwd.bwdKVFast64'],
		},
		{
			head: 64,
			strict: false,
			expected: ['attendBwd.fwdStatsFast64', 'attendBwd.bwdQFast64', 'attendBwd.bwdKVFast64'],
		},
		{
			head: 128,
			strict: false,
			expected: ['attendBwd.fwdStats', 'attendBwd.bwdQ', 'attendBwd.bwdKV'],
		},
		{
			head: 32,
			strict: true,
			expected: ['attendBwd.fwdStats', 'attendBwd.bwdQ', 'attendBwd.bwdKV'],
		},
		{
			head: 48,
			strict: true,
			expected: ['attendBwd.fwdStats', 'attendBwd.bwdQ', 'attendBwd.bwdKV'],
		},
		{
			head: 64,
			strict: true,
			expected: ['attendBwd.fwdStats', 'attendBwd.bwdQ', 'attendBwd.bwdKV'],
		},
	])(
		'routes attendBwd for head=$head strict=$strict to the gated entries',
		async ({ head, strict, expected }) => {
			const hidden = head * 2
			const kv = head
			const ffn = hidden * 2
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				['model.layers.0.input_layernorm.weight', [hidden]],
				['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
				['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
				['model.layers.0.post_attention_layernorm.weight', [hidden]],
				['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
				['model.norm.weight', [hidden]],
			]
			const f32Base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const count = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, count), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
						)
						return {
							name,
							dtype: 'F32' as const,
							shape,
							bytes: new Uint8Array(vals.buffer),
						}
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 2,
					num_key_value_heads: 1,
					num_hidden_layers: 1,
				}),
			)
			const options = await createBackboneOptions(f32Base, 64)
			onTestFinished(() => options.executor.destroy())
			const dispatched: string[] = []
			const bufferEnds = createRecorder()
			const writes = createRecorder()
			const submits = createRecorder()
			const pushes = createRecorder()
			const deviceEnds = createRecorder()
			const limits = {
				maxBufferSize: 2 ** 32,
				maxStorageBufferBindingSize: 2 ** 32,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: 256,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			}
			const device = Object.assign(
				{
					limits,
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: writes.handler,
						submit: submits.handler,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: pushes.handler,
					destroy: deviceEnds.handler,
				},
				{
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
						size: descriptor.size,
						usage: descriptor.usage,
						destroy: bufferEnds.handler,
						mapAsync: async () => undefined,
						getMappedRange: () => new ArrayBuffer(descriptor.size),
						unmap: () => undefined,
					}),
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: (descriptor: { readonly label?: string }) => ({
						label: descriptor.label ?? '',
						getCompilationInfo: async () => ({ messages: [] }),
					}),
					createComputePipelineAsync: async (descriptor: {
						readonly compute: {
							readonly module: { readonly label?: string }
						}
					}) => ({ label: descriptor.compute.module.label ?? '' }),
					createCommandEncoder: () => ({
						clearBuffer: () => undefined,
						copyBufferToBuffer: () => undefined,
						beginComputePass: () => ({
							setPipeline: (pipe: { readonly label?: string }) => {
								if (pipe.label !== undefined && pipe.label.length > 0) {
									dispatched.push(pipe.label)
								}
							},
							setBindGroup: () => undefined,
							dispatchWorkgroups: () => undefined,
							end: () => undefined,
						}),
						finish: () => ({}),
					}),
					popErrorScope: async () => null,
				},
			)
			const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				device,
				{
					context: { ...options.context, strict },
					weights: options.weights,
				},
			])
			await backward.configure({
				mode: 'section',
				segment: 64,
				section: { targets: ['attn_q'] },
			})
			await backward.zero()
			await backward.accumulate({
				tokens: Uint32Array.from({ length: 64 }, (_, i) => i % 16),
				prompt: 8,
			})
			await backward.destroy()
			const attendDispatches = Array.from(
				new Set(dispatched.filter((label) => label.startsWith('attendBwd.'))),
			)
			expect(expected.every((name) => attendDispatches.includes(name))).toBe(true)
			expect(
				attendDispatches.some(
					(name) =>
						(name === 'attendBwd.fwdStatsFast64' ||
							name === 'attendBwd.bwdQFast64' ||
							name === 'attendBwd.bwdKVFast64') &&
						!expected.includes(name),
				),
			).toBe(false)
		},
	)

	it.for([
		{ strict: false, count: 1024, expectWideQ8: true, expectTallQ8: true },
		{ strict: true, count: 1024, expectWideQ8: false, expectTallQ8: false },
		{ strict: false, count: 64, expectWideQ8: false, expectTallQ8: false },
	])(
		'gates wideMultiplyQ8_0 and tallTransposeQ8_0 on strict=$strict and count=$count',
		async ({ strict, count, expectWideQ8, expectTallQ8 }) => {
			const hidden = 256
			const kv = 128
			const ffn = 512
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				['model.layers.0.input_layernorm.weight', [hidden]],
				['model.layers.0.self_attn.q_proj.weight', [hidden, hidden]],
				['model.layers.0.self_attn.k_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.v_proj.weight', [kv, hidden]],
				['model.layers.0.self_attn.o_proj.weight', [hidden, hidden]],
				['model.layers.0.post_attention_layernorm.weight', [hidden]],
				['model.layers.0.mlp.gate_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.up_proj.weight', [ffn, hidden]],
				['model.layers.0.mlp.down_proj.weight', [hidden, ffn]],
				['model.norm.weight', [hidden]],
			]
			const f32Base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const size = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, size), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
						)
						return {
							name,
							dtype: 'F32' as const,
							shape,
							bytes: new Uint8Array(vals.buffer),
						}
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 4,
					num_key_value_heads: 2,
					num_hidden_layers: 1,
					max_position_embeddings: 512,
				}),
			)
			const q8Base = quantizeBase(f32Base, 'Q8_0')
			const options = await createBackboneOptions(q8Base, 256)
			onTestFinished(() => options.executor.destroy())
			const dispatched: string[] = []
			const bufferEnds = createRecorder()
			const writes = createRecorder()
			const submits = createRecorder()
			const pushes = createRecorder()
			const deviceEnds = createRecorder()
			const limits = {
				maxBufferSize: 2 ** 32,
				maxStorageBufferBindingSize: 2 ** 32,
				maxStorageBuffersPerShaderStage: 10,
				minStorageBufferOffsetAlignment: 256,
				minUniformBufferOffsetAlignment: 256,
				maxComputeWorkgroupsPerDimension: 65_535,
				maxComputeInvocationsPerWorkgroup: 256,
				maxComputeWorkgroupStorageSize: 16_384,
			}
			const device = Object.assign(
				{
					limits,
					features: new Set<string>(),
					lost: new Promise<never>(stageNothing),
					queue: {
						writeBuffer: writes.handler,
						submit: submits.handler,
						onSubmittedWorkDone: async () => undefined,
					},
					pushErrorScope: pushes.handler,
					destroy: deviceEnds.handler,
				},
				{
					createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => ({
						size: descriptor.size,
						usage: descriptor.usage,
						destroy: bufferEnds.handler,
						mapAsync: async () => undefined,
						getMappedRange: () => new ArrayBuffer(descriptor.size),
						unmap: () => undefined,
					}),
					createBindGroupLayout: () => ({}),
					createBindGroup: () => ({}),
					createPipelineLayout: () => ({}),
					createShaderModule: (descriptor: { readonly label?: string }) => ({
						label: descriptor.label ?? '',
						getCompilationInfo: async () => ({ messages: [] }),
					}),
					createComputePipelineAsync: async (descriptor: {
						readonly compute: {
							readonly module: { readonly label?: string }
						}
					}) => ({ label: descriptor.compute.module.label ?? '' }),
					createCommandEncoder: () => ({
						clearBuffer: () => undefined,
						copyBufferToBuffer: () => undefined,
						beginComputePass: () => ({
							setPipeline: (pipe: { readonly label?: string }) => {
								if (pipe.label !== undefined && pipe.label.length > 0) {
									dispatched.push(pipe.label)
								}
							},
							setBindGroup: () => undefined,
							dispatchWorkgroups: () => undefined,
							end: () => undefined,
						}),
						finish: () => ({}),
					}),
					popErrorScope: async () => null,
				},
			)
			const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				device,
				{
					context: { ...options.context, strict },
					weights: options.weights,
				},
			])
			await backward.configure({
				mode: 'adapter',
				segment: 256,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
			})
			await backward.zero()
			const batchSize = count / 256
			const spans = Array.from({ length: Math.max(1, batchSize) }, () => ({
				tokens: Uint32Array.from({ length: Math.min(256, count) }, (_, i) => i % 16),
				prompt: 8,
			}))
			await backward.batch(spans)
			await backward.destroy()
			expect(dispatched.includes('wideMultiplyQ8_0.main')).toBe(expectWideQ8)
			expect(dispatched.includes('tallTransposeQ8_0.main')).toBe(expectTallQ8)
		},
	)

	it(
		'ignores unused layout.weights vs limits.binding in ctor, accepts Q4_K_M tied-Q6_K, and distinguishes whole-buffer vs sliced storage limits.binding',
		{ timeout: 20_000 },
		async () => {
			const hidden = 256
			const kv = 128
			const ffn = 512
			const layers = 6
			const specs: ReadonlyArray<readonly [string, readonly number[]]> = [
				['model.embed_tokens.weight', [264, hidden]],
				...Array.from({ length: layers }, (_, layer) => layer).flatMap(
					(layer): ReadonlyArray<readonly [string, readonly number[]]> => [
						[`model.layers.${layer}.input_layernorm.weight`, [hidden]],
						[`model.layers.${layer}.self_attn.q_proj.weight`, [hidden, hidden]],
						[`model.layers.${layer}.self_attn.k_proj.weight`, [kv, hidden]],
						[`model.layers.${layer}.self_attn.v_proj.weight`, [kv, hidden]],
						[`model.layers.${layer}.self_attn.o_proj.weight`, [hidden, hidden]],
						[`model.layers.${layer}.post_attention_layernorm.weight`, [hidden]],
						[`model.layers.${layer}.mlp.gate_proj.weight`, [ffn, hidden]],
						[`model.layers.${layer}.mlp.up_proj.weight`, [ffn, hidden]],
						[`model.layers.${layer}.mlp.down_proj.weight`, [hidden, ffn]],
					],
				),
				['model.norm.weight', [hidden]],
			]
			const f32Base = importBase(
				buildFixtureSafetensors(
					specs.map(([name, shape], index) => {
						const size = shape.reduce((acc, dim) => acc * dim, 1)
						const vals = Float32Array.from(buildFixtureValues(index, size), (v) =>
							name.endsWith('norm.weight') ? 1 + v / 120 : v / 64,
						)
						return {
							name,
							dtype: 'F32' as const,
							shape,
							bytes: new Uint8Array(vals.buffer),
						}
					}),
				),
				buildFixtureTokenizerJSON(),
				buildConfigJSON({
					hidden_size: hidden,
					intermediate_size: ffn,
					num_attention_heads: 4,
					num_key_value_heads: 2,
					num_hidden_layers: layers,
					max_position_embeddings: 4096,
				}),
			)
			const q4kmBase = quantizeBase(f32Base, 'Q4_K_M')
			const options = await createBackboneOptions(q4kmBase, 4096)
			onTestFinished(() => options.executor.destroy())
			const unusedForwardLayout = computeMemoryLayout(options.context.architecture, 4096)
			const rotaryBytes = 4 * 4096 * options.context.architecture.rotary
			const tightBindingLimit = Math.max(
				rotaryBytes + 1024,
				Math.floor(unusedForwardLayout.weights * 0.75),
			)
			expect(unusedForwardLayout.weights).toBeGreaterThan(tightBindingLimit)

			const storageDescriptors: Array<{
				readonly size: number
				readonly usage: number
			}> = []
			const seqLen = 1024
			const blockEntryBytes = (options.weights.blocks.length + 1) * seqLen * hidden * 4
			const midBindingLimit = Math.floor(blockEntryBytes * 0.75)
			const [tightDevice, midDevice, tinyStorageDevice, lisaDevice, recoverableDevice] = [
				tightBindingLimit,
				midBindingLimit,
				rotaryBytes + 1024,
				midBindingLimit,
				Math.max(rotaryBytes + 1024, Math.floor(4096 * hidden * 4 * 0.75)),
			].map((maxBinding) =>
				Object.assign(
					{
						limits: {
							maxBufferSize: 2 ** 30,
							maxStorageBufferBindingSize: maxBinding,
							maxStorageBuffersPerShaderStage: 10,
							minStorageBufferOffsetAlignment: 256,
							minUniformBufferOffsetAlignment: 256,
							maxComputeWorkgroupsPerDimension: 65_535,
							maxComputeInvocationsPerWorkgroup: 256,
							maxComputeWorkgroupStorageSize: 16_384,
						},
						features: new Set<string>(),
						lost: new Promise<never>(stageNothing),
						queue: {
							writeBuffer: () => undefined,
							submit: () => undefined,
							onSubmittedWorkDone: async () => undefined,
						},
						pushErrorScope: () => undefined,
						destroy: () => undefined,
					},
					{
						createBuffer: (descriptor: { readonly size: number; readonly usage: number }) => {
							storageDescriptors.push(descriptor)
							return {
								size: descriptor.size,
								usage: descriptor.usage,
								destroy: () => undefined,
								mapAsync: async () => undefined,
								getMappedRange: () => new ArrayBuffer(descriptor.size),
								unmap: () => undefined,
							}
						},
						createBindGroupLayout: () => ({}),
						createBindGroup: () => ({}),
						createPipelineLayout: () => ({}),
						createShaderModule: () => ({
							getCompilationInfo: async () => ({ messages: [] }),
						}),
						createComputePipelineAsync: async () => ({}),
						createCommandEncoder: () => ({
							clearBuffer: () => undefined,
							copyBufferToBuffer: () => undefined,
							beginComputePass: () => ({
								setPipeline: () => undefined,
								setBindGroup: () => undefined,
								dispatchWorkgroups: () => undefined,
								end: () => undefined,
							}),
							finish: () => ({}),
						}),
						popErrorScope: async () => null,
					},
				),
			)

			// 1. Constructor succeeds even when unused layout.weights > limits.binding, and runs Q4_K_M batch.
			const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				tightDevice,
				{ context: options.context, weights: options.weights },
			])
			onTestFinished(() => backward.destroy())
			await backward.configure({
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
			})
			await backward.zero()
			await backward.batch([
				{
					tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 16),
					prompt: 2,
				},
			])

			// 2. Sliced storage #blockEntryBuf may exceed limits.binding (bounded by limits.buffer while its per-layer slice and #workBuf stay below).
			storageDescriptors.length = 0
			const copyAllowedBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				midDevice,
				{ context: options.context, weights: options.weights },
			])
			onTestFinished(() => copyAllowedBackward.destroy())
			await copyAllowedBackward.configure({
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
			})
			await copyAllowedBackward.zero()
			await copyAllowedBackward.batch([
				{
					tokens: Uint32Array.from({ length: seqLen }, (_, i) => i % 16),
					prompt: 2,
				},
			])
			const entryAlloc = storageDescriptors.find((d) => d.size >= blockEntryBytes)
			expect(entryAlloc).toBeDefined()
			expect((entryAlloc?.usage ?? 0) & WGSL_USAGE.storage).toBe(WGSL_USAGE.storage)

			// 3. Whole-bound workspace exceeding limits.binding rejects cleanly with DEVICE.
			const narrowBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				tinyStorageDevice,
				{ context: options.context, weights: options.weights },
			])
			onTestFinished(() => narrowBackward.destroy())
			await narrowBackward.configure({
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
			})
			await narrowBackward.zero()
			await expect(
				narrowBackward.batch([
					{
						tokens: Uint32Array.from({ length: FORWARD_CHUNK }, (_, i) => i % 16),
						prompt: 2,
					},
				]),
			).rejects.toMatchObject({ code: 'DEVICE' })

			// 4. Sliced LISA inactive #overlayBuf > limits.binding (<= limits.buffer) succeeds cleanly.
			const lisaBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				lisaDevice,
				{ context: options.context, weights: options.weights },
			])
			onTestFinished(() => lisaBackward.destroy())
			await lisaBackward.configure({
				mode: 'section',
				segment: 64,
				section: {
					targets: ['ffn_gate', 'ffn_up', 'ffn_down'],
					blocks: 1,
					interval: 1,
				},
			})
			await lisaBackward.zero()
			await lisaBackward.batch([
				{
					tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 16),
					prompt: 2,
				},
			])

			// 5. Refusing an oversized batch does not destroy an existing smaller workspace.
			const recoverableBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				recoverableDevice,
				{ context: options.context, weights: options.weights },
			])
			onTestFinished(() => recoverableBackward.destroy())
			await recoverableBackward.configure({
				mode: 'adapter',
				segment: 64,
				adapter: { rank: 2, alpha: 4, targets: ['attn_q', 'ffn_down'] },
			})
			await recoverableBackward.zero()
			await recoverableBackward.batch([
				{
					tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 16),
					prompt: 2,
				},
			])
			await expect(
				recoverableBackward.batch([
					{
						tokens: Uint32Array.from({ length: 4096 }, (_, i) => i % 16),
						prompt: 2,
					},
				]),
			).rejects.toMatchObject({ code: 'DEVICE' })
			await recoverableBackward.batch([
				{
					tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 16),
					prompt: 2,
				},
			])
		},
	)

	it('separates attendBwd layerKV and layerGrad slots cleanly with zero subgroupAdd and keeps prepDelta 1-slot', () => {
		const prepNames = ['prepDelta', 'prepDeltaFast'] as const
		const readOnlyLayerNames = [
			'fwdStats',
			'fwdStatsFast',
			'fwdStatsFast64',
			'bwdQ',
			'bwdQFast',
			'bwdQFast64',
		] as const
		const gradLayerNames = ['bwdKV', 'bwdKVFast', 'bwdKVFast64'] as const
		for (const name of prepNames) {
			const program = BACKWARD_PROGRAMS.attendBwd[name]
			expect(Object.keys(program.slots)).toStrictEqual(['state'])
			const wgsl = renderWGSLProgram(program, {
				extensions: { f16: false, subgroups: false },
			})
			expect(wgsl).not.toContain('layerKV')
			expect(wgsl).not.toContain('layerGrad')
			expect(wgsl).not.toContain('subgroupAdd')
		}
		for (const name of readOnlyLayerNames) {
			const program = BACKWARD_PROGRAMS.attendBwd[name]
			expect(Object.keys(program.slots)).toStrictEqual(['state', 'layerKV'])
			expect(program.slots.layerKV?.access).toBe('read')
			const wgsl = renderWGSLProgram(program, {
				extensions: { f16: false, subgroups: false },
			})
			expect(wgsl).toContain('layerKV')
			expect(wgsl).not.toContain('layerGrad')
			expect(wgsl).not.toContain('subgroupAdd')
		}
		for (const name of gradLayerNames) {
			const program = BACKWARD_PROGRAMS.attendBwd[name]
			expect(Object.keys(program.slots)).toStrictEqual(['state', 'layerKV', 'layerGrad'])
			expect(program.slots.layerKV?.access).toBe('read')
			expect(program.slots.layerGrad?.access).toBe('read_write')
			const wgsl = renderWGSLProgram(program, {
				extensions: { f16: false, subgroups: false },
			})
			expect(wgsl).toContain('layerKV')
			expect(wgsl).toContain('layerGrad')
			expect(wgsl).not.toContain('subgroupAdd')
		}
	})

	it(
		'runs Option 2 T=8192 LoRA and tied full-param (> 128 MiB) under 128 MiB binding / 256 MiB buffer with banked entries, zero aliasing, and clean destroy',
		{ timeout: 30_000 },
		async () => {
			const bindingLimit = 128 * 1024 * 1024
			const bufferLimit = 256 * 1024 * 1024
			const dimension = 768
			const queries = 12
			const groups = 4
			const head = 64
			const kvSpan = groups * head
			const width = 1536
			const layers = 11
			const vocabulary = 4096
			const seqLen = 8192
			const backingBytes = vocabulary * dimension * 4
			const memory = new WebAssembly.Memory({
				initial: Math.ceil(backingBytes / 65_536),
			})
			const context: ExecutorContext = {
				memory,
				strict: false,
				limit: seqLen,
				architecture: {
					family: 'llama',
					dimension,
					layers,
					queries,
					groups,
					head,
					rotary: head,
					width,
					vocabulary,
					epsilon: 1e-5,
					theta: 10_000,
				},
			}
			const attnBlock: AttentionLayout = {
				mixer: 'attention',
				attention: 0,
				projection: [
					{ offset: 0, format: 'F32', rows: dimension },
					{ offset: 0, format: 'F32', rows: kvSpan },
					{ offset: 0, format: 'F32', rows: kvSpan },
				],
				output: { offset: 0, format: 'F32', rows: dimension },
				feedforward: 0,
				gate: [
					{ offset: 0, format: 'F32', rows: width },
					{ offset: 0, format: 'F32', rows: width },
				],
				down: { offset: 0, format: 'F32', rows: dimension },
			}
			const weights: WeightLayout = {
				embedding: { offset: 0, format: 'F32', rows: vocabulary },
				blocks: Array.from({ length: layers }, () => attnBlock),
				norm: 0,
				length: backingBytes,
			}

			// 1. Option 2 T=8192 LoRA: multi-bank #blockEntryBanks (240 MiB copy + 48 MiB storage), #layerBuf/#layerGradBuf 16 MiB, #workBuf decoupled from totalLen growth.
			const loraMock = createValidatedMockDevice({
				maxBufferSize: bufferLimit,
				maxStorageBufferBindingSize: bindingLimit,
			})
			const loraBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				loraMock.device,
				{ context, weights },
			])
			onTestFinished(() => loraBackward.destroy())
			await loraBackward.configure({
				mode: 'adapter',
				segment: 64,
				adapter: {
					rank: 4,
					alpha: 8,
					targets: ['attn_q', 'attn_k', 'attn_v', 'ffn_down'],
				},
			})
			await loraBackward.zero()
			await loraBackward.batch([
				{
					tokens: Uint32Array.from({ length: 64 }, (_, i) => i % vocabulary),
					prompt: 4,
				},
			])
			const afterSmallCount = loraMock.report.created.length
			await loraBackward.batch([
				{
					tokens: Uint32Array.from({ length: seqLen }, (_, i) => i % vocabulary),
					prompt: 4,
				},
			])
			const growthAllocs = loraMock.report.created.slice(afterSmallCount)
			const layerSizeBytes = 2 * seqLen * kvSpan * 4
			expect(growthAllocs.filter((entry) => entry.size === layerSizeBytes)).toHaveLength(2)
			const bank0Bytes = 10 * seqLen * dimension * 4
			const bank1Bytes = 2 * seqLen * dimension * 4
			const bank0 = growthAllocs.find((entry) => entry.size === bank0Bytes)
			const bank1 = growthAllocs.find((entry) => entry.size === bank1Bytes)
			expect(bank0).toBeDefined()
			expect((bank0?.usage ?? 0) & WGSL_USAGE.storage).toBe(0)
			expect(bank1).toBeDefined()
			expect((bank1?.usage ?? 0) & WGSL_USAGE.storage).toBe(WGSL_USAGE.storage)
			expect(loraMock.report.bindingViolations).toStrictEqual([])
			expect(loraMock.report.aliasViolations).toStrictEqual([])
			await loraBackward.destroy()
			expect(loraMock.report.destroyed.size).toBe(loraMock.report.created.length)

			// 2. Option 2 tied full-param (> 128 MiB slabs, <= 256 MiB buffer) at T=128 + windowed AdamW across standard, cautious, and compensated modes.
			const fullMock = createValidatedMockDevice({
				maxBufferSize: bufferLimit,
				maxStorageBufferBindingSize: bindingLimit,
			})
			const fullBackward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				fullMock.device,
				{ context, weights },
			])
			onTestFinished(() => fullBackward.destroy())
			await fullBackward.configure({
				mode: 'section',
				segment: 64,
				section: {
					targets: [
						'token_embd',
						'attn_norm',
						'attn_q',
						'attn_k',
						'attn_v',
						'attn_output',
						'ffn_norm',
						'ffn_gate',
						'ffn_up',
						'ffn_down',
						'output_norm',
					],
				},
			})
			const oversizedSlabs = fullMock.report.created.filter(
				(entry) => entry.size > bindingLimit && entry.size <= bufferLimit,
			)
			expect(oversizedSlabs.length).toBeGreaterThanOrEqual(4)
			await fullBackward.zero()
			await fullBackward.batch([
				{
					tokens: Uint32Array.from({ length: 128 }, (_, i) => i % vocabulary),
					prompt: 4,
				},
			])
			const stepBase: OptimizerStep = {
				step: 1,
				rate: 1e-4,
				decay: 1e-2,
				first: 0.9,
				second: 0.999,
				epsilon: 1e-8,
				clip: 1,
			}
			await fullBackward.step(stepBase)
			await fullBackward.step({ ...stepBase, step: 2, cautious: true })
			await fullBackward.step({
				...stepBase,
				step: 3,
				compensated: true,
			})
			await fullBackward.step({
				...stepBase,
				step: 4,
				cautious: true,
				compensated: true,
			})
			expect(fullMock.report.bindingViolations).toStrictEqual([])
			expect(fullMock.report.aliasViolations).toStrictEqual([])
			await fullBackward.destroy()
			expect(fullMock.report.destroyed.size).toBe(fullMock.report.created.length)
		},
	)

	it(
		'allocates Qwen3.5-4B T=4096 banked #blockEntryBanks under 1 GiB and 32 MiB #layerBuf/#layerGradBuf with zero binding or alias violations',
		{ timeout: 30_000 },
		async () => {
			const bindingLimit = 512 * 1024 * 1024
			const bufferLimit = 1024 * 1024 * 1024
			const dimension = 2560
			const layers = 32
			const queries = 16
			const groups = 4
			const head = 256
			const kvSpan = groups * head
			const width = 9216
			const vocabulary = 1024
			const seqLen = 4096
			const delta = {
				keys: 16,
				values: 32,
				head: 128,
				interval: 4,
				taps: 4,
			}
			const deltaChannels = 2 * delta.keys * delta.head + delta.values * delta.head
			const deltaInner = delta.values * delta.head
			const backingBytes = Math.max(width * dimension * 4, deltaChannels * dimension * 4)
			const memory = new WebAssembly.Memory({
				initial: Math.ceil(backingBytes / 65_536),
			})
			const context: ExecutorContext = {
				memory,
				strict: false,
				limit: seqLen,
				architecture: {
					family: 'qwen35',
					dimension,
					layers,
					queries,
					groups,
					head,
					rotary: 64,
					width,
					vocabulary,
					epsilon: 1e-6,
					theta: 10_000_000,
					delta,
				},
			}
			const attnBlock: AttentionLayout = {
				mixer: 'attention',
				attention: 0,
				projection: [
					{ offset: 0, format: 'F32', rows: 2 * queries * head },
					{ offset: 0, format: 'F32', rows: kvSpan },
					{ offset: 0, format: 'F32', rows: kvSpan },
				],
				query: 0,
				key: 0,
				output: { offset: 0, format: 'F32', rows: dimension },
				feedforward: 0,
				gate: [
					{ offset: 0, format: 'F32', rows: width },
					{ offset: 0, format: 'F32', rows: width },
				],
				down: { offset: 0, format: 'F32', rows: dimension },
			}
			const deltaBlock: DeltaLayout = {
				mixer: 'delta',
				delta: 0,
				projection: [
					{ offset: 0, format: 'F32', rows: deltaChannels },
					{ offset: 0, format: 'F32', rows: deltaInner },
					{ offset: 0, format: 'F32', rows: delta.values },
					{ offset: 0, format: 'F32', rows: delta.values },
				],
				taps: 0,
				bias: 0,
				decay: 0,
				norm: 0,
				output: { offset: 0, format: 'F32', rows: dimension },
				feedforward: 0,
				gate: [
					{ offset: 0, format: 'F32', rows: width },
					{ offset: 0, format: 'F32', rows: width },
				],
				down: { offset: 0, format: 'F32', rows: dimension },
			}
			const weights: WeightLayout = {
				embedding: { offset: 0, format: 'F32', rows: vocabulary },
				blocks: Array.from({ length: layers }, (_, layer) =>
					(layer + 1) % 4 === 0 ? attnBlock : deltaBlock,
				),
				norm: 0,
				length: backingBytes,
			}

			const qwenMock = createValidatedMockDevice({
				maxBufferSize: bufferLimit,
				maxStorageBufferBindingSize: bindingLimit,
			})
			const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
				qwenMock.device,
				{ context, weights },
			])
			onTestFinished(() => backward.destroy())
			await backward.configure({
				mode: 'adapter',
				segment: 256,
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'ffn_down'] },
			})
			await backward.zero()
			await backward.batch([
				{
					tokens: Uint32Array.from({ length: seqLen }, (_, i) => i % vocabulary),
					prompt: 4,
				},
			])
			const expectedLayerBytes = 32 * 1024 * 1024
			expect(
				qwenMock.report.created.filter((entry) => entry.size === expectedLayerBytes),
			).toHaveLength(2)
			const bank0Bytes = 25 * seqLen * dimension * 4
			const bank1Bytes = 8 * seqLen * dimension * 4
			const bank0 = qwenMock.report.created.find((entry) => entry.size === bank0Bytes)
			const bank1 = qwenMock.report.created.find((entry) => entry.size === bank1Bytes)
			expect(bank0).toBeDefined()
			expect((bank0?.usage ?? 0) & WGSL_USAGE.storage).toBe(0)
			expect(bank1).toBeDefined()
			expect((bank1?.usage ?? 0) & WGSL_USAGE.storage).toBe(WGSL_USAGE.storage)
			expect(qwenMock.report.bindingViolations).toStrictEqual([])
			expect(qwenMock.report.aliasViolations).toStrictEqual([])
			await backward.destroy()
			expect(qwenMock.report.destroyed.size).toBe(qwenMock.report.created.length)
		},
	)

	it('reallocates workspace buffers cleanly when configure increases LoRA rank alongside growing sequence length', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 64)
		onTestFinished(() => options.executor.destroy())
		const mock = createValidatedMockDevice({
			maxBufferSize: 134_217_728,
			maxStorageBufferBindingSize: 67_108_864,
		})
		const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
			mock.device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'adapter',
			segment: 32,
			adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'ffn_down'] },
		})
		await backward.zero()
		await backward.batch([
			{
				tokens: Uint32Array.from({ length: 16 }, (_, i) => i % 64),
				prompt: 2,
			},
		])
		const workSizesRank4 = mock.report.created.map((entry) => entry.size)
		const beforeCount = mock.report.created.length

		await backward.configure({
			mode: 'adapter',
			segment: 32,
			adapter: { rank: 32, alpha: 32, targets: ['attn_q', 'ffn_down'] },
		})
		await backward.zero()
		await backward.batch([
			{
				tokens: Uint32Array.from({ length: 32 }, (_, i) => i % 64),
				prompt: 2,
			},
		])
		const addedSizesRank32 = mock.report.created.slice(beforeCount).map((entry) => entry.size)
		expect(addedSizesRank32.some((size) => size > (workSizesRank4[0] ?? 0))).toBe(true)
		expect(mock.report.bindingViolations).toStrictEqual([])
		expect(mock.report.aliasViolations).toStrictEqual([])
		await backward.destroy()
		expect(mock.report.destroyed.size).toBe(mock.report.created.length)
	})

	it('chunks scatterEmb gradients cleanly when token_embd exceeds maxStorageBufferBindingSize', async () => {
		const bindingLimit = 65_536
		const bufferLimit = 262_144
		const dimension = 32
		const queries = 4
		const groups = 2
		const head = 8
		const kvSpan = groups * head
		const width = 64
		const vocabulary = 1024
		const seqLen = 8
		const backingBytes = vocabulary * dimension * 4
		const memory = new WebAssembly.Memory({
			initial: Math.ceil(backingBytes / 65_536),
		})
		const context: ExecutorContext = {
			memory,
			strict: false,
			limit: seqLen,
			architecture: {
				family: 'llama',
				dimension,
				layers: 1,
				queries,
				groups,
				head,
				rotary: head,
				width,
				vocabulary,
				epsilon: 1e-5,
				theta: 10_000,
			},
		}
		const attnBlock: AttentionLayout = {
			mixer: 'attention',
			attention: 0,
			projection: [
				{ offset: 0, format: 'F32', rows: dimension },
				{ offset: 0, format: 'F32', rows: kvSpan },
				{ offset: 0, format: 'F32', rows: kvSpan },
			],
			output: { offset: 0, format: 'F32', rows: dimension },
			feedforward: 0,
			gate: [
				{ offset: 0, format: 'F32', rows: width },
				{ offset: 0, format: 'F32', rows: width },
			],
			down: { offset: 0, format: 'F32', rows: dimension },
		}
		const weights: WeightLayout = {
			embedding: { offset: 0, format: 'F32', rows: vocabulary },
			blocks: [attnBlock],
			norm: 0,
			length: backingBytes,
		}
		const mock = createValidatedMockDevice({
			maxBufferSize: bufferLimit,
			maxStorageBufferBindingSize: bindingLimit,
		})
		const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
			mock.device,
			{ context, weights },
		])
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['token_embd'] },
		})
		await backward.zero()
		const reading = await backward.accumulate({
			tokens: Uint32Array.of(1, 300, 700, 1000),
			prompt: 1,
		})
		expect(reading.count).toBe(3)
		expect(Number.isFinite(reading.loss)).toBe(true)
		const gradNorm = await backward.step({
			step: 1,
			rate: 1e-3,
			clip: 1,
			decay: 0,
			first: 0.9,
			second: 0.999,
			epsilon: 1e-8,
		})
		expect(Number.isFinite(gradNorm)).toBe(true)
		expect(mock.report.bindingViolations).toStrictEqual([])
		expect(mock.report.aliasViolations).toStrictEqual([])
		await backward.destroy()
		expect(mock.report.destroyed.size).toBe(mock.report.created.length)
	})

	it('refuses oversized stacked MoE targets up front in configure() while preserving prior configuration', async () => {
		const options = await createBackboneOptions(
			buildMoEBase({
				format: 'Q8_0',
				architecture: {
					...TINY_MOE_ARCHITECTURE,
					layers: 1,
					width: 64,
					moe: { experts: 32, active: 2 },
				},
			}),
			8,
		)
		onTestFinished(() => options.executor.destroy())
		const mock = createValidatedMockDevice({
			maxBufferSize: 524_288,
			maxStorageBufferBindingSize: 131_072,
		})
		const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
			mock.device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['ffn_norm'] },
		})
		const refused = await backward
			.configure({
				mode: 'section',
				segment: 4,
				section: { layers: [0], targets: ['ffn_gate_exps'] },
			})
			.catch((error: unknown) => error)
		expect(isInferError(refused)).toBe(true)
		expect(refused).toMatchObject({ code: 'DEVICE' })
		await backward.zero()
		const reading = await backward.accumulate({
			tokens: Uint32Array.of(1, 2, 3, 4),
			prompt: 1,
		})
		expect(reading.count).toBe(3)
		await backward.destroy()
		expect(mock.report.destroyed.size).toBe(mock.report.created.length)
	})

	it('rolls back partial workspace allocations and keeps live workspace intact when growth throws', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		onTestFinished(() => options.executor.destroy())
		const baseMock = createValidatedMockDevice({
			maxBufferSize: 134_217_728,
			maxStorageBufferBindingSize: 67_108_864,
		})
		const faultState = { throwAfter: Number.POSITIVE_INFINITY }
		const guardedDevice = Object.assign({}, baseMock.device, {
			createBuffer: (descriptor: GPUBufferDescriptor) => {
				if (baseMock.report.created.length >= faultState.throwAfter) {
					throw new Error('simulated workspace allocation failure')
				}
				return baseMock.device.createBuffer(descriptor)
			},
		})
		const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
			guardedDevice,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'adapter',
			segment: 4,
			adapter: { rank: 4, alpha: 8, targets: ['attn_q'] },
		})
		await backward.zero()
		await backward.accumulate({
			tokens: Uint32Array.of(1, 2, 3, 4),
			prompt: 1,
		})
		const baselineCount = baseMock.report.created.length
		faultState.throwAfter = baselineCount + 1
		await expect(
			backward.accumulate({
				tokens: Uint32Array.of(1, 2, 3, 4, 5, 6, 7, 8),
				prompt: 1,
			}),
		).rejects.toThrow('simulated workspace allocation failure')
		expect(
			baseMock.report.created
				.slice(baselineCount)
				.every((entry) => baseMock.report.destroyed.has(entry.buffer)),
		).toBe(true)
		faultState.throwAfter = Number.POSITIVE_INFINITY
		const recovered = await backward.accumulate({
			tokens: Uint32Array.of(1, 2, 3, 4),
			prompt: 1,
		})
		expect(recovered.count).toBe(3)
		await backward.destroy()
		expect(baseMock.report.destroyed.size).toBe(baseMock.report.created.length)
	})

	it('refuses an oversized active restore target up front and keeps the live section state intact', async () => {
		const architecture = {
			...TINY_MOE_ARCHITECTURE,
			layers: 1,
			width: 64,
			moe: { experts: 32, active: 2 },
		}
		const options = await createBackboneOptions(buildMoEBase({ format: 'Q8_0', architecture }), 8)
		onTestFinished(() => options.executor.destroy())
		const mock = createValidatedMockDevice({
			maxBufferSize: 524_288,
			maxStorageBufferBindingSize: 131_072,
		})
		const backward: GraphicsBackward = Reflect.construct(GraphicsBackward, [
			mock.device,
			{ context: options.context, weights: options.weights },
		])
		onTestFinished(() => backward.destroy())
		await backward.configure({
			mode: 'section',
			segment: 4,
			section: { layers: [0], targets: ['ffn_norm'] },
		})
		const before = await backward.snapshot()
		const oversizedName = `blk.0.${SECTION_TARGET_SUFFIXES.ffn_gate_exps}`
		const oversizedShape = computeTensorDimensions(
			SECTION_TARGET_SUFFIXES.ffn_gate_exps,
			options.context.architecture,
		)
		const oversizedLength = oversizedShape.reduce((product, size) => product * size, 1)
		const createdBefore = mock.report.created.length
		const refused = await backward
			.restore([
				...before,
				{
					name: oversizedName,
					shape: oversizedShape,
					values: new Float32Array(oversizedLength),
					first: new Float32Array(oversizedLength),
					second: new Float32Array(oversizedLength),
				},
			])
			.catch((error: unknown) => error)
		expect(isInferError(refused)).toBe(true)
		expect(refused).toMatchObject({
			code: 'DEVICE',
			context: { label: oversizedName },
		})
		expect(mock.report.created.length).toBe(createdBefore)
		expect(await backward.snapshot()).toStrictEqual(before)
		await backward.destroy()
		expect(mock.report.destroyed.size).toBe(mock.report.created.length)
	})
})
