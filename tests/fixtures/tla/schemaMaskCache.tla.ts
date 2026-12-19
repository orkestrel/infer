// Model: SchemaMask shared WeakMap forced cache across vocab=0 -> vocab=32 rebind and forcedEnabled guard
// Traces:
// - src/core/masks/SchemaMask.ts (SchemaMask.force, #bindSharedCaches, #indexVocabulary, bitset)
//
// Bounds:
// - 2 SchemaMask instances sharing (tokenizer, grammar): forced=true and forced=false
// - Vocabulary transitions from unindexed (0) to indexed (32)

const UNFORCED_ENABLED = false

interface SchemaMaskCacheState {
	mForcedVocab: 0 | 32
	boundSlot: 0 | 32
	slot0Val: 'empty' | 'stale'
	slot32Val: 'empty' | 'v32' | 'stale'
	unforcedReturnedTokens: boolean
	forcedServedStaleUnindexed: boolean
}

const state: SchemaMaskCacheState = {
	mForcedVocab: 0,
	boundSlot: 0,
	slot0Val: 'empty',
	slot32Val: 'empty',
	unforcedReturnedTokens: false,
	forcedServedStaleUnindexed: false,
}

export function forceBeforeIndex(): void {
	if (state.mForcedVocab !== 0) return
	if (state.slot0Val === 'empty') {
		state.slot0Val = 'stale'
	}
}

export function indexForcedAt32(): void {
	if (state.mForcedVocab === 32) return
	state.mForcedVocab = 32
	state.boundSlot = 32
}

export function forceAt32(): void {
	if (state.mForcedVocab !== 32) return
	const cached = state.boundSlot === 0 ? state.slot0Val : state.slot32Val
	if (cached === 'stale') {
		state.forcedServedStaleUnindexed = true
		return
	}
	if (cached === 'empty') {
		if (state.boundSlot === 0) state.slot0Val = 'stale'
		else state.slot32Val = 'v32'
	}
}

export function forceOnUnforced(): void {
	if (!UNFORCED_ENABLED) return
	if (state.slot32Val === 'v32' || state.slot0Val === 'stale') {
		state.unforcedReturnedTokens = true
	}
}

export function schemaMaskCacheCoherent(): boolean {
	return !state.unforcedReturnedTokens && !state.forcedServedStaleUnindexed
}
