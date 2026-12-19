// Model: PortForward <-> ForwardWorker page cache LRU eviction desync
// Traces:
// - src/core/forwards/PortForward.ts (PortForward.batch)
// - src/core/forwards/ForwardWorker.ts (ForwardWorker.#batch)
//
// Bounds:
// - Scaled from 1024 -> 512 to PAGE_LIMIT = 2 -> EVICT_TO = 1
// - 3 pages (p0, p1, p2), up to 4 sequential batches

const PAGE_LIMIT = 2
const EVICT_TO = 1
const MAX_BATCHES = 4

interface PortForwardEvictionState {
	clientPages: boolean[]
	workerPages: boolean[]
	clientOrder: number[]
	workerOrder: number[]
	batches: number
	silentZeroPageRead: boolean
	subsetViolated: boolean
}

const state: PortForwardEvictionState = {
	clientPages: [false, false, false],
	workerPages: [false, false, false],
	clientOrder: [-1, -1, -1],
	workerOrder: [-1, -1, -1],
	batches: 0,
	silentZeroPageRead: false,
	subsetViolated: false,
}

function orderTouch(order: number[], page: number): void {
	const kept = order.filter((v) => v !== -1 && v !== page)
	const next = [...kept, page]
	order[0] = next[0] ?? -1
	order[1] = next[1] ?? -1
	order[2] = next[2] ?? -1
}

function orderSize(order: number[]): number {
	return (
		((order[0] ?? -1) !== -1 ? 1 : 0) +
		((order[1] ?? -1) !== -1 ? 1 : 0) +
		((order[2] ?? -1) !== -1 ? 1 : 0)
	)
}

function orderEvict(order: number[], presence: boolean[], target: number): void {
	for (const step of [0, 1, 2]) {
		if (step < 0 || orderSize(order) <= target) break
		const oldest = order[0] ?? -1
		if (oldest === -1) break
		presence[oldest] = false
		order[0] = order[1] ?? -1
		order[1] = order[2] ?? -1
		order[2] = -1
	}
}

function checkSubset(): void {
	for (const p of [0, 1, 2]) {
		if (state.clientPages[p] && !state.workerPages[p]) {
			state.subsetViolated = true
		}
	}
}

export function runBatch(page: 'p0' | 'p1' | 'p2', pastPos: boolean, ok: boolean): void {
	if (state.batches >= MAX_BATCHES) return
	state.batches += 1
	const p = page === 'p0' ? 0 : page === 'p1' ? 1 : 2
	orderTouch(state.clientOrder, p)
	const sendBuf = pastPos && !state.clientPages[p]
	if (pastPos && !sendBuf && !state.workerPages[p]) {
		state.silentZeroPageRead = true
	}
	state.workerPages[p] = true
	orderTouch(state.workerOrder, p)
	if (!ok) {
		checkSubset()
		return
	}
	if (orderSize(state.workerOrder) > PAGE_LIMIT) {
		orderEvict(state.workerOrder, state.workerPages, EVICT_TO)
	}
	state.clientPages[p] = true
	if (orderSize(state.clientOrder) > PAGE_LIMIT) {
		orderEvict(state.clientOrder, state.clientPages, EVICT_TO)
	}
	checkSubset()
}

export function noSilentZeroPageRead(): boolean {
	return !state.silentZeroPageRead
}

export function clientPagesSubsetOfWorkerPages(): boolean {
	return !state.subsetViolated
}
