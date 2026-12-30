// Traces: src/core/masks/SchemaMask.ts:440-475
// Traces: src/core/masks/SchemaMask.ts:477-503
// Traces: src/core/masks/SchemaMask.ts:505-589

interface SchemaMaskCacheState {
	mForcedVocab: 0 | 32
	mForcedCompact: 'c0' | 'c1'
	mForcedEnabled: boolean
	mUnforcedEnabled: boolean
	boundSlot: 'v0c0' | 'v32c0' | 'v32c1'
	slotV0C0: 'empty' | 'stale'
	slotV32C0: 'empty' | 'v32c0' | 'stale'
	slotV32C1: 'empty' | 'v32c1' | 'stale'
	unforcedReturnedTokens: boolean
	forcedServedStaleUnindexed: boolean
	compactSlotMismatch: boolean
}

const state: SchemaMaskCacheState = {
	mForcedVocab: 0,
	mForcedCompact: 'c0',
	mForcedEnabled: true,
	mUnforcedEnabled: false,
	boundSlot: 'v0c0',
	slotV0C0: 'empty',
	slotV32C0: 'empty',
	slotV32C1: 'empty',
	unforcedReturnedTokens: false,
	forcedServedStaleUnindexed: false,
	compactSlotMismatch: false,
}

export function forceBeforeIndex(): void {
	if (!state.mForcedEnabled || state.mForcedVocab !== 0) return
	if (state.slotV0C0 === 'empty') {
		state.slotV0C0 = 'stale'
	}
}

export function indexForcedAt32(compact: 'c0' | 'c1'): void {
	if (state.mForcedVocab === 32) return
	state.mForcedVocab = 32
	state.mForcedCompact = compact
	state.boundSlot = compact === 'c1' ? 'v32c1' : 'v32c0'
}

export function forceAt32(): void {
	if (!state.mForcedEnabled || state.mForcedVocab !== 32) return
	const cached =
		state.boundSlot === 'v0c0'
			? state.slotV0C0
			: state.boundSlot === 'v32c0'
				? state.slotV32C0
				: state.slotV32C1
	if (cached === 'stale') {
		state.forcedServedStaleUnindexed = true
		return
	}
	if (state.mForcedCompact === 'c0' && state.boundSlot !== 'v32c0') {
		state.compactSlotMismatch = true
		return
	}
	if (state.mForcedCompact === 'c1' && state.boundSlot !== 'v32c1') {
		state.compactSlotMismatch = true
		return
	}
	if (cached === 'empty') {
		if (state.boundSlot === 'v32c0') state.slotV32C0 = 'v32c0'
		else if (state.boundSlot === 'v32c1') state.slotV32C1 = 'v32c1'
	}
}

export function forceOnUnforced(): void {
	if (!state.mUnforcedEnabled) return
	if (state.slotV32C0 === 'v32c0' || state.slotV32C1 === 'v32c1' || state.slotV0C0 === 'stale') {
		state.unforcedReturnedTokens = true
	}
}

export function disableForcedFlag(): void {
	if (!state.mForcedEnabled) return
	state.mForcedEnabled = false
}

export function enableUnforcedCheck(): void {
	if (state.mUnforcedEnabled) return
	state.mUnforcedEnabled = false
}

export function schemaMaskCacheCoherent(): boolean {
	return !state.unforcedReturnedTokens && !state.forcedServedStaleUnindexed
}

export function compactCacheIsolated(): boolean {
	return !state.compactSlotMismatch
}
