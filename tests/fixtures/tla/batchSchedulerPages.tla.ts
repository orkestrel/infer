// Model: BatchScheduler paged KV refcounts, CoW cloning, prefix cache, and slot release
// Traces:
// - src/core/schedulers/BatchScheduler.ts (BatchScheduler.#runStep, #purgeAborted, #admitWaiting, #matchPrefix, #cachePrefixBlocks, #insertPrefixNode, #evictAttentionNodes, #clearPrefixes, #preparePages, #allocatePage, #retainPage, #releasePage, #clonePageForCow, #releaseSlot)
//
// Bounds:
// - NUM_PAGES = 4
// - prefixCap = 1
// - 2 active slots (s0, s1), 2 prompt tags (A = 1, B = 2)

const NUM_PAGES = 4

interface BatchSchedulerPagesState {
	pageAllocated: boolean[]
	pageRefs: number[]
	slotPage: number[]
	slotTag: number[]
	slotAborted: boolean[]
	slotInBatch: boolean[]
	slotNeedsWrite: boolean[]
	prefPage: number
	prefTag: number
	inBatch: boolean
	cowViolation: boolean
	useAfterFree: boolean
	doubleFree: boolean
	outOfPages: boolean
}

const state: BatchSchedulerPagesState = {
	pageAllocated: [false, false, false, false],
	pageRefs: [0, 0, 0, 0],
	slotPage: [-1, -1],
	slotTag: [0, 0],
	slotAborted: [false, false],
	slotInBatch: [false, false],
	slotNeedsWrite: [false, false],
	prefPage: -1,
	prefTag: 0,
	inBatch: false,
	cowViolation: false,
	useAfterFree: false,
	doubleFree: false,
	outOfPages: false,
}

function findFreePage(): number {
	for (const p of [0, 1, 2, 3]) {
		if (!state.pageAllocated[p]) return p
	}
	return -1
}

function allocPage(): number {
	const p = findFreePage()
	if (p < 0) {
		state.outOfPages = true
		return -1
	}
	state.pageAllocated[p] = true
	state.pageRefs[p] = 1
	return p
}

function retainPage(p: number): void {
	if (p < 0 || p >= NUM_PAGES) return
	if (!state.pageAllocated[p]) {
		state.useAfterFree = true
		return
	}
	state.pageRefs[p] = (state.pageRefs[p] ?? 0) + 1
}

function releasePage(p: number): void {
	if (p < 0 || p >= NUM_PAGES) return
	if (!state.pageAllocated[p] || (state.pageRefs[p] ?? 0) <= 0) {
		state.doubleFree = true
		return
	}
	const next = (state.pageRefs[p] ?? 0) - 1
	state.pageRefs[p] = next
	if (next === 0) state.pageAllocated[p] = false
}

function countLiveRefs(p: number): number {
	return (
		(state.slotPage[0] === p ? 1 : 0) +
		(state.slotPage[1] === p ? 1 : 0) +
		(state.prefPage === p ? 1 : 0)
	)
}

export function admitJob(slot: 's0' | 's1', tag: 'A' | 'B'): void {
	if (state.inBatch || state.outOfPages) return
	const s = slot === 's0' ? 0 : 1
	if (state.slotPage[s] !== -1) return
	const t = tag === 'A' ? 1 : 2
	if (state.prefPage !== -1 && state.prefTag === t) {
		retainPage(state.prefPage)
		state.slotPage[s] = state.prefPage
	} else {
		const p = allocPage()
		if (p < 0) return
		state.slotPage[s] = p
	}
	state.slotTag[s] = t
	state.slotAborted[s] = false
	state.slotNeedsWrite[s] = true
}

export function startBatchStep(): void {
	if (state.inBatch || state.outOfPages) return
	const has0 = state.slotPage[0] !== -1 && !state.slotAborted[0]
	const has1 = state.slotPage[1] !== -1 && !state.slotAborted[1]
	if (!has0 && !has1) return
	for (const s of [0, 1]) {
		const p = state.slotPage[s] ?? -1
		if (p === -1 || state.slotAborted[s]) continue
		if (!state.pageAllocated[p]) {
			state.useAfterFree = true
			return
		}
		if (state.slotNeedsWrite[s] && (state.pageRefs[p] ?? 0) > 1) {
			const fresh = allocPage()
			if (fresh < 0) return
			releasePage(p)
			state.slotPage[s] = fresh
		}
		const target = state.slotPage[s] ?? -1
		if (target !== -1 && (state.pageRefs[target] ?? 0) > 1) {
			state.cowViolation = true
		}
		state.slotNeedsWrite[s] = false
		state.slotInBatch[s] = true
	}
	state.inBatch = true
}

export function finishBatchStep(finish0: boolean, finish1: boolean): void {
	if (!state.inBatch) return
	state.inBatch = false
	for (const s of [0, 1]) {
		if (!state.slotInBatch[s]) continue
		state.slotInBatch[s] = false
		const p = state.slotPage[s] ?? -1
		const t = state.slotTag[s] ?? 0
		if (state.slotAborted[s]) {
			state.slotPage[s] = -1
			state.slotTag[s] = 0
			state.slotAborted[s] = false
			state.slotNeedsWrite[s] = false
			releasePage(p)
			continue
		}
		if (p !== -1 && t !== 0 && state.prefTag !== t) {
			retainPage(p)
			if (state.prefPage !== -1) {
				releasePage(state.prefPage)
			}
			state.prefPage = p
			state.prefTag = t
		}
		const finishThis = s === 0 ? finish0 : finish1
		if (finishThis) {
			state.slotPage[s] = -1
			state.slotTag[s] = 0
			state.slotNeedsWrite[s] = false
			releasePage(p)
		} else {
			state.slotNeedsWrite[s] = true
		}
	}
}

export function cancelSlot(slot: 's0' | 's1'): void {
	const s = slot === 's0' ? 0 : 1
	const p = state.slotPage[s] ?? -1
	if (p === -1) return
	state.slotAborted[s] = true
	if (!state.inBatch) {
		state.slotPage[s] = -1
		state.slotTag[s] = 0
		state.slotAborted[s] = false
		state.slotNeedsWrite[s] = false
		releasePage(p)
	}
}

export function clearPrefixes(): void {
	if (state.inBatch || state.prefPage === -1) return
	const p = state.prefPage
	state.prefPage = -1
	state.prefTag = 0
	releasePage(p)
}

export function refcountMatchesLiveRefs(): boolean {
	for (const p of [0, 1, 2, 3]) {
		const live = countLiveRefs(p)
		if ((state.pageRefs[p] ?? 0) !== live) return false
		if (Boolean(state.pageAllocated[p]) !== live > 0) return false
	}
	return true
}

export function noCowViolation(): boolean {
	return !state.cowViolation
}

export function noUseAfterFreeOrDoubleFree(): boolean {
	return !state.useAfterFree && !state.doubleFree
}

export function noPageLeakWhenIdle(): boolean {
	if (state.slotPage[0] === -1 && state.slotPage[1] === -1 && state.prefPage === -1) {
		for (const p of [0, 1, 2, 3]) {
			if (state.pageAllocated[p]) return false
		}
	}
	return true
}
