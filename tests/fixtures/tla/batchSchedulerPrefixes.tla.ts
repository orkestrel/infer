// Model: BatchScheduler hybrid delta-snapshot eviction and orphan pruning
// Traces:
// - src/core/schedulers/BatchScheduler.ts (BatchScheduler.#insertPrefixNode, #evictHybridSnapshots, #pruneHybridOrphans, #clearPrefixes)
//
// Bounds:
// - 3-node radix tree: n0 (root, page 0), n1 (child of n0, page 1), n2 (root, page 2)
// - prefixCap = 1
// - MAX_OPS = 8

const MAX_OPS = 8

interface BatchSchedulerPrefixesState {
	pageAllocated: boolean[]
	pageRefs: number[]
	nodePresent: boolean[]
	nodeHasDelta: boolean[]
	nodeOrder: number[]
	orderSeq: number
	opsDone: number
	doubleFree: boolean
}

const state: BatchSchedulerPrefixesState = {
	pageAllocated: [false, false, false],
	pageRefs: [0, 0, 0],
	nodePresent: [false, false, false],
	nodeHasDelta: [false, false, false],
	nodeOrder: [0, 0, 0],
	orderSeq: 0,
	opsDone: 0,
	doubleFree: false,
}

function retain(p: 0 | 1 | 2): void {
	if (!state.pageAllocated[p]) {
		state.pageAllocated[p] = true
		state.pageRefs[p] = 1
	} else {
		state.pageRefs[p] = (state.pageRefs[p] ?? 0) + 1
	}
}

function release(p: 0 | 1 | 2): void {
	if (!state.pageAllocated[p] || (state.pageRefs[p] ?? 0) <= 0) {
		state.doubleFree = true
		return
	}
	const next = (state.pageRefs[p] ?? 0) - 1
	state.pageRefs[p] = next
	if (next === 0) state.pageAllocated[p] = false
}

function hasChild(idx: number): boolean {
	return idx === 0 && Boolean(state.nodePresent[1])
}

function countDeltas(): number {
	return (
		(state.nodePresent[0] && state.nodeHasDelta[0] ? 1 : 0) +
		(state.nodePresent[1] && state.nodeHasDelta[1] ? 1 : 0) +
		(state.nodePresent[2] && state.nodeHasDelta[2] ? 1 : 0)
	)
}

function findOldestVictim(protectedIdx: 0 | 1 | 2): number {
	const candidates = [0, 1, 2].filter(
		(i) => i !== protectedIdx && state.nodePresent[i] && state.nodeHasDelta[i],
	)
	if (candidates.length === 0) return -1
	return candidates.reduce((best, curr) =>
		(state.nodeOrder[curr] ?? 0) < (state.nodeOrder[best] ?? 0) ? curr : best,
	)
}

function evictHybrid(protectedIdx: 0 | 1 | 2): void {
	for (const step of [0, 1, 2, 3]) {
		if (step < 0 || countDeltas() <= 1) break
		const victim = findOldestVictim(protectedIdx)
		if (victim === -1) break
		if (hasChild(victim)) {
			state.nodeHasDelta[victim] = false
		} else {
			state.nodePresent[victim] = false
			state.nodeHasDelta[victim] = false
			state.nodeOrder[victim] = 0
			release(victim === 0 ? 0 : victim === 1 ? 1 : 2)
		}
	}
	for (const step of [0, 1, 2, 3]) {
		if (step < 0) break
		const orphan = [0, 1, 2].find(
			(i) => i !== protectedIdx && state.nodePresent[i] && !state.nodeHasDelta[i] && !hasChild(i),
		)
		if (orphan === undefined) break
		state.nodePresent[orphan] = false
		state.nodeHasDelta[orphan] = false
		state.nodeOrder[orphan] = 0
		release(orphan === 0 ? 0 : orphan === 1 ? 1 : 2)
	}
}

export function insertN0(): void {
	if (state.nodePresent[0] || state.opsDone >= MAX_OPS) return
	state.opsDone += 1
	retain(0)
	state.orderSeq += 1
	state.nodePresent[0] = true
	state.nodeHasDelta[0] = true
	state.nodeOrder[0] = state.orderSeq
	evictHybrid(0)
}

export function insertN1(): void {
	if (!state.nodePresent[0] || state.nodePresent[1] || state.opsDone >= MAX_OPS) return
	state.opsDone += 1
	retain(1)
	state.orderSeq += 1
	state.nodePresent[1] = true
	state.nodeHasDelta[1] = true
	state.nodeOrder[1] = state.orderSeq
	evictHybrid(1)
}

export function insertN2(): void {
	if (state.nodePresent[2] || state.opsDone >= MAX_OPS) return
	state.opsDone += 1
	retain(2)
	state.orderSeq += 1
	state.nodePresent[2] = true
	state.nodeHasDelta[2] = true
	state.nodeOrder[2] = state.orderSeq
	evictHybrid(2)
}

export function touchNode(which: 'n0' | 'n1' | 'n2'): void {
	const idx = which === 'n0' ? 0 : which === 'n1' ? 1 : 2
	if (!state.nodePresent[idx] || state.opsDone >= MAX_OPS) return
	state.opsDone += 1
	state.orderSeq += 1
	state.nodeOrder[idx] = state.orderSeq
}

export function clearAll(): void {
	if (state.opsDone >= MAX_OPS) return
	state.opsDone += 1
	for (const i of [0, 1, 2]) {
		if (!state.nodePresent[i]) continue
		state.nodePresent[i] = false
		state.nodeHasDelta[i] = false
		state.nodeOrder[i] = 0
		release(i === 0 ? 0 : i === 1 ? 1 : 2)
	}
	state.orderSeq = 0
}

export function refcountMatchesPrefixNodes(): boolean {
	if (state.doubleFree) return false
	for (const i of [0, 1, 2]) {
		const expected = state.nodePresent[i] ? 1 : 0
		if ((state.pageRefs[i] ?? 0) !== expected) return false
		if (Boolean(state.pageAllocated[i]) !== Boolean(state.nodePresent[i])) return false
	}
	return true
}

export function deltaCountWithinCap(): boolean {
	return countDeltas() <= 1
}

export function noOrphanNonDeltaLeaf(): boolean {
	for (const i of [0, 1, 2]) {
		if (state.nodePresent[i] && !state.nodeHasDelta[i] && !hasChild(i)) return false
	}
	return true
}

export function noPageLeakWhenCleared(): boolean {
	if (!state.nodePresent[0] && !state.nodePresent[1] && !state.nodePresent[2]) {
		return !state.pageAllocated[0] && !state.pageAllocated[1] && !state.pageAllocated[2]
	}
	return true
}
