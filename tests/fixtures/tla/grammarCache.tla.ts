// Model: Bounded LRU cache for compileSchemaGrammar and ChatTemplate.#treeCache
// Traces:
// - src/core/compilers.ts (compileSchemaGrammar)
// - src/core/chats/ChatTemplate.ts (ChatTemplate.#treeCache)
//
// Bounds:
// - LRU_CAP = 2, 3 distinct keys (kA, kB, kC), MAX_OPS = 6

const LRU_CAP = 2
const MAX_OPS = 6

interface GrammarCacheState {
	lruKeys: number[]
	lruVals: number[]
	lruOrd: number[]
	lruSize: number
	lruClock: number
	ops: number
	lruMismatch: boolean
}

const state: GrammarCacheState = {
	lruKeys: [0, 0],
	lruVals: [0, 0],
	lruOrd: [0, 0],
	lruSize: 0,
	lruClock: 0,
	ops: 0,
	lruMismatch: false,
}

export function lruAccess(key: 'kA' | 'kB' | 'kC'): void {
	if (state.ops >= MAX_OPS) return
	state.ops += 1
	const k = key === 'kA' ? 1 : key === 'kB' ? 2 : 3
	for (const i of [0, 1]) {
		if (state.lruKeys[i] === k) {
			if (state.lruVals[i] !== k) state.lruMismatch = true
			state.lruClock += 1
			state.lruOrd[i] = state.lruClock
			return
		}
	}
	const target =
		state.lruKeys[0] === 0
			? 0
			: state.lruKeys[1] === 0
				? 1
				: (state.lruOrd[0] ?? 0) <= (state.lruOrd[1] ?? 0)
					? 0
					: 1
	if (state.lruKeys[target] !== 0) {
		state.lruSize -= 1
	}
	state.lruClock += 1
	state.lruKeys[target] = k
	state.lruVals[target] = k
	state.lruOrd[target] = state.lruClock
	state.lruSize += 1
}

export function lruBoundsRespected(): boolean {
	if (state.lruMismatch || state.lruSize < 0 || state.lruSize > LRU_CAP) return false
	for (const i of [0, 1]) {
		if (state.lruKeys[i] !== 0 && state.lruKeys[i] !== state.lruVals[i]) return false
	}
	return true
}
