import type { PassDispatch } from '@src/core'
import { captureError } from '@orkestrel/test'
import {
	BACKWARD_LIMITS,
	GraphicsBackward,
	isInferError,
	PASS_GEMM_MIN,
	PASS_SKINNY_RANK,
	PASS_SKINNY_SPAN,
	resolveSkinnyPass,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildMoEBase,
	buildTinyBase,
	createBackboneOptions,
	TINY_MOE_ARCHITECTURE,
} from '../../../setup.js'

describe('GraphicsBackward', () => {
	it('refuses a mismatched options.device before inspecting device limits with ARGUMENT', async () => {
		const options = await createBackboneOptions(buildTinyBase(), 16)
		await options.executor.destroy()
		const mismatch = captureError(() =>
			Reflect.construct(GraphicsBackward, [
				{},
				{ context: options.context, weights: options.weights, device: {} },
			]),
		)
		expect(mismatch).toMatchObject({ code: 'ARGUMENT', context: { field: 'device' } })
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
			context: { head: BACKWARD_LIMITS.headLimit + 64, limit: BACKWARD_LIMITS.headLimit },
		})

		const moeOptions = await createBackboneOptions(
			buildMoEBase({ architecture: TINY_MOE_ARCHITECTURE, format: 'F32', seed: 11 }),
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

		const product = { program: 'multiply', format: 'F32', bindings, groups: [1, 1, 1] } as const
		const gradient = { program: 'transpose', format: 'F32', bindings, groups: [1, 1, 1] } as const
		const skipped: ReadonlyArray<readonly [label: string, dispatch: PassDispatch]> = [
			[
				'a multiply past PASS_SKINNY_RANK rows',
				{ ...product, parameters: [0, 0, PASS_SKINNY_RANK + 1, 1000, 0, 0, 17, 5] },
			],
			['a multiply of no rows', { ...product, parameters: [0, 0, 0, 1000, 0, 0, 1, 5] }],
			[
				'a multiply short of PASS_SKINNY_SPAN columns',
				{ ...product, parameters: [0, 0, 3, PASS_SKINNY_SPAN - 1, 0, 0, 3, 5] },
			],
			[
				'a multiply short of PASS_GEMM_MIN rows',
				{ ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, PASS_GEMM_MIN - 1] },
			],
			[
				'a multiply past the workgroup limit',
				{ ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, limit + 1] },
			],
			['a fused multiply mode', { ...product, parameters: [0, 0, 3, 1000, 0, 0, 3, 5, 1] }],
			['a Q8_0 multiply', { ...product, format: 'Q8_0', parameters: [0, 0, 3, 1024, 0, 0, 3, 5] }],
			[
				'a transpose past PASS_SKINNY_RANK columns',
				{ ...gradient, parameters: [0, 0, 1000, PASS_SKINNY_RANK + 1, 0, 1000, 0, 17, 5, 0] },
			],
			[
				'a transpose of no columns',
				{ ...gradient, parameters: [0, 0, 1000, 0, 0, 1000, 0, 1, 5, 0] },
			],
			[
				'a transpose short of PASS_SKINNY_SPAN rows',
				{ ...gradient, parameters: [0, 0, PASS_SKINNY_SPAN - 1, 3, 0, 255, 0, 3, 5, 0] },
			],
			[
				'a transpose short of PASS_GEMM_MIN rows',
				{ ...gradient, parameters: [0, 0, 1000, 3, 0, 1000, 0, 3, PASS_GEMM_MIN - 1, 1] },
			],
			[
				'a transpose past the workgroup limit',
				{ ...gradient, parameters: [0, 0, 1000, 3, 0, 1000, 0, 3, limit + 1, 1] },
			],
			[
				'a Q8_0 transpose',
				{ ...gradient, format: 'Q8_0', parameters: [0, 0, 1024, 3, 0, 1024, 0, 3, 5, 0] },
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
})
