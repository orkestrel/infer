import { createIndexedDBDatabase } from '@orkestrel/indexeddb'
import { requireValue } from '@orkestrel/test'
import { CACHE_PIECE, CACHE_STORES, CachedSource } from '@src/browser'
import { digestBytes, extractPieceBytes, HTTPSource, PIECE_LIMIT } from '@src/core'
import { describe, expect, it, onTestFinished } from 'vitest'
import { createRangeFetch } from '../../../setup.js'

// A 70-byte file read in 8-byte pieces: nine pieces, the last of 6 bytes, one range request each.
const FILE = Uint8Array.from({ length: 70 }, (_, index) => (index * 37 + 11) % 256)
const KEY = 'https://example.com/cache.gguf'
const PIECE = 8
const PIECES = 9

// The constructor's refusal of a page with no IndexedDB is not driven here: every page this
// project's browser runs offers it, and replacing the platform's `indexedDB` would test a fake.
describe('CachedSource', () => {
	it('reads a second load from the cache with no range request, its bytes digesting equal', async () => {
		const name = 'cache-second-load'
		onTestFinished(() => createIndexedDBDatabase({ name, stores: CACHE_STORES }).drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		const first = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		const loaded = await first.read(0, first.size)
		expect(fixture.recorder.count).toBe(PIECES)
		const second = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		const reloaded = await second.read(0, second.size)
		expect(fixture.recorder.count).toBe(PIECES)
		expect(second.size).toBe(FILE.length)
		expect(await digestBytes(reloaded)).toBe(await digestBytes(loaded))
		expect(await digestBytes(reloaded)).toBe(await digestBytes(FILE))
	})

	it('publishes no entry for a store aborted partway, so a later load fetches every piece again and digests equal', async () => {
		const name = 'cache-aborted-store'
		const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
		onTestFinished(() => database.drop())
		const fixture = createRangeFetch(FILE)
		const controller = new AbortController()
		const reason = new Error('planted abort after three pieces')
		const aborting = new HTTPSource(KEY, {
			size: FILE.length,
			fetch: async (input, init) => {
				if (fixture.recorder.count === 3) controller.abort(reason)
				return fixture.fetch(input, init)
			},
		})
		const first = new CachedSource(aborting, { key: KEY, name, piece: PIECE })
		await expect(first.read(0, first.size, controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
		})
		expect(await database.store('pieces').count()).toBe(3)
		expect(await database.store('entries').get(KEY)).toBeUndefined()
		const retry = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: retry.fetch })
		const later = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		const loaded = await later.read(0, later.size)
		expect(retry.recorder.count).toBe(PIECES)
		expect(await digestBytes(loaded)).toBe(await digestBytes(FILE))
		expect(await database.store('pieces').count()).toBe(PIECES)
		expect(await database.store('entries').get(KEY)).toMatchObject({
			key: KEY,
			size: FILE.length,
			piece: PIECE,
		})
	})

	it('refuses a stored byte corrupted after the entry is written with SOURCE, reading nothing upstream', async () => {
		const name = 'cache-corrupt-byte'
		const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
		onTestFinished(() => database.drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		await new CachedSource(upstream, { key: KEY, name, piece: PIECE }).read(0, FILE.length)
		const pieces = database.store('pieces')
		const stored = requireValue(
			extractPieceBytes((await pieces.get([[KEY, 4]]))[0], PIECE),
			'the stored piece',
		)
		const bytes = stored.map((byte, index) => (index === 3 ? byte ^ 1 : byte))
		await pieces.set({ key: KEY, index: 4, bytes })
		const corrupt = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await expect(corrupt.read(0, FILE.length)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { key: KEY, index: 4 },
		})
		await expect(corrupt.read(0, 4 * PIECE)).resolves.toStrictEqual(FILE.slice(0, 4 * PIECE))
		await expect(corrupt.read(4 * PIECE + 3, 1)).rejects.toMatchObject({ code: 'SOURCE' })
		expect(fixture.recorder.count).toBe(PIECES)
	})

	it('refuses a stored piece removed after the entry is written with SOURCE', async () => {
		const name = 'cache-missing-piece'
		const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
		onTestFinished(() => database.drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		await new CachedSource(upstream, { key: KEY, name, piece: PIECE }).read(0, FILE.length)
		await database.store('pieces').remove([[KEY, 8]])
		expect(await database.store('pieces').count()).toBe(PIECES - 1)
		const missing = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await expect(missing.read(FILE.length - 1, 1)).rejects.toMatchObject({
			code: 'SOURCE',
			context: { key: KEY, index: 8, length: 6 },
		})
		expect(fixture.recorder.count).toBe(PIECES)
	})

	it('fetches every piece again once both stores are cleared, digesting equal', async () => {
		const name = 'cache-cleared'
		const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
		onTestFinished(() => database.drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		await new CachedSource(upstream, { key: KEY, name, piece: PIECE }).read(0, FILE.length)
		await database.store('entries').clear()
		await database.store('pieces').clear()
		const cleared = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		const loaded = await cleared.read(0, FILE.length)
		expect(fixture.recorder.count).toBe(2 * PIECES)
		expect(await digestBytes(loaded)).toBe(await digestBytes(FILE))
		const again = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await again.read(0, FILE.length)
		expect(fixture.recorder.count).toBe(2 * PIECES)
	})

	it('reads ranges across piece boundaries as the upstream bytes, storing each covered piece once', async () => {
		const name = 'cache-ranges'
		onTestFinished(() => createIndexedDBDatabase({ name, stores: CACHE_STORES }).drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		const source = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await expect(source.read(5, 20)).resolves.toStrictEqual(FILE.slice(5, 25))
		expect(fixture.recorder.count).toBe(4)
		await expect(source.read(0, 0)).resolves.toStrictEqual(new Uint8Array(0))
		await expect(source.read(0, FILE.length)).resolves.toStrictEqual(FILE)
		expect(fixture.recorder.count).toBe(PIECES)
		const reader = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await expect(reader.read(5, 20)).resolves.toStrictEqual(FILE.slice(5, 25))
		await expect(reader.read(FILE.length - 7, 7)).resolves.toStrictEqual(FILE.slice(-7))
		await expect(reader.read(16, 8)).resolves.toStrictEqual(FILE.slice(16, 24))
		expect(fixture.recorder.count).toBe(PIECES)
	})

	it('stores the file again for an entry written at another piece length', async () => {
		const name = 'cache-other-piece'
		onTestFinished(() => createIndexedDBDatabase({ name, stores: CACHE_STORES }).drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		await new CachedSource(upstream, { key: KEY, name, piece: PIECE }).read(0, FILE.length)
		const wider = new CachedSource(upstream, { key: KEY, name, piece: 16 })
		await expect(wider.read(0, FILE.length)).resolves.toStrictEqual(FILE)
		expect(fixture.recorder.count).toBe(PIECES + 5)
		await new CachedSource(upstream, { key: KEY, name, piece: 16 }).read(0, FILE.length)
		expect(fixture.recorder.count).toBe(PIECES + 5)
	})

	it('stores the file in CACHE_PIECE-byte pieces, one request for a smaller file, when the options name no piece', async () => {
		const name = 'cache-default-piece'
		const database = createIndexedDBDatabase({ name, stores: CACHE_STORES })
		onTestFinished(() => database.drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		await expect(
			new CachedSource(upstream, { key: KEY, name }).read(0, FILE.length),
		).resolves.toStrictEqual(FILE)
		expect(fixture.recorder.count).toBe(1)
		expect(CACHE_PIECE).toBe(2 ** 26)
		expect(await database.store('entries').get(KEY)).toMatchObject({ piece: CACHE_PIECE })
		expect(await database.store('pieces').count()).toBe(1)
	})

	it('refuses a read past size with SOURCE, a fractional range with ARGUMENT, and an aborted signal with ABORT', async () => {
		const name = 'cache-refusals'
		onTestFinished(() => createIndexedDBDatabase({ name, stores: CACHE_STORES }).drop())
		const fixture = createRangeFetch(FILE)
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: fixture.fetch })
		const source = new CachedSource(upstream, { key: KEY, name, piece: PIECE })
		await expect(source.read(FILE.length - 1, 2)).rejects.toMatchObject({ code: 'SOURCE' })
		await expect(source.read(0.5, 2)).rejects.toMatchObject({ code: 'ARGUMENT' })
		const reason = new Error('stop')
		await expect(source.read(0, 4, AbortSignal.abort(reason))).rejects.toMatchObject({
			code: 'ABORT',
			cause: reason,
		})
		expect(fixture.recorder.count).toBe(0)
	})

	it('refuses an empty key and a piece outside 1 to PIECE_LIMIT with ARGUMENT', () => {
		const upstream = new HTTPSource(KEY, { size: FILE.length, fetch: createRangeFetch(FILE).fetch })
		expect(() => new CachedSource(upstream, { key: '' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		for (const piece of [0, -1, 1.5, PIECE_LIMIT + 1, Number.NaN]) {
			expect(() => new CachedSource(upstream, { key: KEY, piece })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { piece } }),
			)
		}
		expect(new CachedSource(upstream, { key: KEY, piece: PIECE_LIMIT }).size).toBe(FILE.length)
	})
})
