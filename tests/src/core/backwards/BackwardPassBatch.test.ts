import { BACKWARD_LIMITS, BackwardPassBatch, createBackwardPassBatch } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('BackwardPassBatch', () => {
	it('stages 256-byte aligned uniform slots into the host buffer and honors ABORT on pause', async () => {
		const host = new Uint32Array(BACKWARD_LIMITS.uniformWords * 4)
		const direct = Reflect.construct(BackwardPassBatch, [undefined, { slab: undefined, host }])
		expect(direct).toBeInstanceOf(BackwardPassBatch)
		const created = Reflect.apply(createBackwardPassBatch, undefined, [
			undefined,
			{ slab: undefined, host },
		])
		expect(created).toBeInstanceOf(BackwardPassBatch)
		expect(Reflect.apply(BackwardPassBatch.prototype.stage, created, [[11, 22, 33]])).toBe(0)
		expect(Reflect.apply(BackwardPassBatch.prototype.stage, created, [[44, 55]])).toBe(
			BACKWARD_LIMITS.uniformStride,
		)
		expect(Array.from(host.subarray(0, 3))).toStrictEqual([11, 22, 33])
		expect(
			Array.from(host.subarray(BACKWARD_LIMITS.uniformWords, BACKWARD_LIMITS.uniformWords + 2)),
		).toStrictEqual([44, 55])
		Reflect.apply(BackwardPassBatch.prototype.end, created, [])
		Reflect.apply(BackwardPassBatch.prototype.flush, created, [])
		expect(Reflect.apply(BackwardPassBatch.prototype.stage, created, [[77]])).toBe(0)
		expect(host[0]).toBe(77)
		Reflect.apply(BackwardPassBatch.prototype.flush, created, [])
		await expect(
			Reflect.apply(BackwardPassBatch.prototype.pause, created, [AbortSignal.abort()]),
		).rejects.toMatchObject({ code: 'ABORT' })
	})
})
