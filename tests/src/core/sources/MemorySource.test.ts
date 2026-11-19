import { MemorySource } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('MemorySource', () => {
	const bytes = Uint8Array.of(0, 1, 2, 3, 4, 5, 6, 7)

	it('reports the length of the bytes it reads', () => {
		expect(new MemorySource(bytes).size).toBe(8)
		expect(new MemorySource(new Uint8Array(0)).size).toBe(0)
	})

	it('reads a range into a fresh array the caller owns', async () => {
		const source = new MemorySource(bytes)
		const read = await source.read(2, 3)
		expect(Array.from(read)).toStrictEqual([2, 3, 4])
		read[0] = 99
		expect(Array.from(await source.read(2, 1))).toStrictEqual([2])
		expect(read.buffer).not.toBe(bytes.buffer)
		expect(read.byteOffset).toBe(0)
	})

	it('reads a view that starts inside its buffer from the view start', async () => {
		const source = new MemorySource(bytes.subarray(4))
		expect(source.size).toBe(4)
		expect(Array.from(await source.read(0, 2))).toStrictEqual([4, 5])
	})

	it('reads an empty range at the end', async () => {
		expect((await new MemorySource(bytes).read(8, 0)).length).toBe(0)
	})

	it('rejects a range past the end with SOURCE and a malformed range with ARGUMENT', async () => {
		const source = new MemorySource(bytes)
		await expect(source.read(6, 4)).rejects.toMatchObject({ code: 'SOURCE' })
		await expect(source.read(-1, 1)).rejects.toMatchObject({ code: 'ARGUMENT' })
		await expect(source.read(0, 0.5)).rejects.toMatchObject({ code: 'ARGUMENT' })
	})

	it('rejects with ABORT for an aborted signal', async () => {
		const reason = new Error('stop')
		await expect(
			new MemorySource(bytes).read(0, 1, AbortSignal.abort(reason)),
		).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
	})
})
