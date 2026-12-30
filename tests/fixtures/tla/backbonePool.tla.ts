// Traces: src/core/pools/BackbonePool.ts:266-296
// Traces: src/core/pools/BackbonePool.ts:317-385

interface BackbonePoolState {
	firstHeld: boolean
	slot0Free: boolean
	slot1Free: boolean
	m0State:
		| 'none'
		| 'creating'
		| 'idle'
		| 'leased'
		| 'destroying'
		| 'mismatchDestroying'
		| 'destroyed'
	m0Slot: -1 | 0 | 1
	m0FromFirst: boolean
	m1State:
		| 'none'
		| 'creating'
		| 'idle'
		| 'leased'
		| 'destroying'
		| 'mismatchDestroying'
		| 'destroyed'
	m1Slot: -1 | 0 | 1
	m1FromFirst: boolean
	poolDestroyed: boolean
	duplicateSlot: boolean
	slotFallbackBug: boolean
	slotReturnedAfterDestroy: boolean
}

const state: BackbonePoolState = {
	firstHeld: true,
	slot0Free: false,
	slot1Free: true,
	m0State: 'none',
	m0Slot: -1,
	m0FromFirst: false,
	m1State: 'none',
	m1Slot: -1,
	m1FromFirst: false,
	poolDestroyed: false,
	duplicateSlot: false,
	slotFallbackBug: false,
	slotReturnedAfterDestroy: false,
}

function claimSlot(member: 'm0' | 'm1'): void {
	if (state.firstHeld) {
		state.firstHeld = false
		if (member === 'm0') {
			state.m0Slot = 0
			state.m0FromFirst = true
		} else {
			state.m1Slot = 0
			state.m1FromFirst = true
		}
		return
	}
	const chosen: 0 | 1 = state.slot0Free ? 0 : state.slot1Free ? 1 : 0
	if (state.slot0Free) {
		state.slot0Free = false
	} else if (state.slot1Free) {
		state.slot1Free = false
	} else {
		state.slotFallbackBug = true
		state.duplicateSlot = true
	}
	if (member === 'm0') {
		if (state.m1State !== 'none' && state.m1State !== 'destroyed' && state.m1Slot === chosen) {
			state.duplicateSlot = true
		}
		state.m0Slot = chosen
		state.m0FromFirst = false
	} else {
		if (state.m0State !== 'none' && state.m0State !== 'destroyed' && state.m0Slot === chosen) {
			state.duplicateSlot = true
		}
		state.m1Slot = chosen
		state.m1FromFirst = false
	}
}

function returnSlot(slot: -1 | 0 | 1): void {
	const destroyedBefore = state.poolDestroyed
	if (state.poolDestroyed) return
	if (slot === -1) return
	if (destroyedBefore) state.slotReturnedAfterDestroy = true
	if (slot === 0) {
		if (state.slot0Free) state.duplicateSlot = true
		state.slot0Free = true
	} else {
		if (state.slot1Free) state.duplicateSlot = true
		state.slot1Free = true
	}
}

export function startCreate(member: 'm0' | 'm1'): void {
	if (state.poolDestroyed) return
	if (member === 'm0') {
		if (state.m0State !== 'none') return
		claimSlot('m0')
		state.m0State = 'creating'
	} else {
		if (state.m1State !== 'none') return
		claimSlot('m1')
		state.m1State = 'creating'
	}
}

export function finishCreateOk(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'creating') return
		state.m0State = 'leased'
	} else {
		if (state.m1State !== 'creating') return
		state.m1State = 'leased'
	}
}

export function finishCreateBindingMismatch(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'creating' || state.m0FromFirst) return
		state.m0State = 'mismatchDestroying'
	} else {
		if (state.m1State !== 'creating' || state.m1FromFirst) return
		state.m1State = 'mismatchDestroying'
	}
}

export function finishMismatchDestroy(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'mismatchDestroying') return
		returnSlot(state.m0Slot)
		state.m0Slot = -1
		state.m0FromFirst = false
		state.m0State = 'none'
	} else {
		if (state.m1State !== 'mismatchDestroying') return
		returnSlot(state.m1Slot)
		state.m1Slot = -1
		state.m1FromFirst = false
		state.m1State = 'none'
	}
}

export function finishCreateFail(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'creating' || state.m0FromFirst) return
		returnSlot(state.m0Slot)
		state.m0Slot = -1
		state.m0FromFirst = false
		state.m0State = 'none'
	} else {
		if (state.m1State !== 'creating' || state.m1FromFirst) return
		returnSlot(state.m1Slot)
		state.m1Slot = -1
		state.m1FromFirst = false
		state.m1State = 'none'
	}
}

export function acquireIdle(member: 'm0' | 'm1'): void {
	if (state.poolDestroyed) return
	if (member === 'm0') {
		if (state.m0State !== 'idle') return
		state.m0State = 'leased'
	} else {
		if (state.m1State !== 'idle') return
		state.m1State = 'leased'
	}
}

export function releaseMember(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'leased') return
		state.m0State = 'idle'
	} else {
		if (state.m1State !== 'leased') return
		state.m1State = 'idle'
	}
}

export function threadFaultDestroy(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'leased') return
		state.m0State = 'destroying'
	} else {
		if (state.m1State !== 'leased') return
		state.m1State = 'destroying'
	}
}

export function finishMemberDestroy(member: 'm0' | 'm1'): void {
	if (member === 'm0') {
		if (state.m0State !== 'destroying') return
		returnSlot(state.m0Slot)
		state.m0Slot = -1
		state.m0FromFirst = false
		state.m0State = 'destroyed'
	} else {
		if (state.m1State !== 'destroying') return
		returnSlot(state.m1Slot)
		state.m1Slot = -1
		state.m1FromFirst = false
		state.m1State = 'destroyed'
	}
}

export function poolDestroy(): void {
	if (state.poolDestroyed) return
	state.poolDestroyed = true
	state.firstHeld = false
	if (state.m0State === 'idle' || state.m0State === 'leased') {
		state.m0State = 'destroying'
	}
	if (state.m1State === 'idle' || state.m1State === 'leased') {
		state.m1State = 'destroying'
	}
}

export function noDuplicateSlot(): boolean {
	return !state.duplicateSlot && !state.slotFallbackBug
}

export function slotConservation(): boolean {
	if (state.poolDestroyed) return true
	const held =
		(state.firstHeld ? 1 : 0) +
		(state.slot0Free ? 1 : 0) +
		(state.slot1Free ? 1 : 0) +
		(state.m0State !== 'none' && state.m0State !== 'destroyed' && state.m0Slot !== -1 ? 1 : 0) +
		(state.m1State !== 'none' && state.m1State !== 'destroyed' && state.m1Slot !== -1 ? 1 : 0)
	return held === 2
}

export function noSlotReturnAfterDestroy(): boolean {
	return !state.slotReturnedAfterDestroy
}
