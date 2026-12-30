// Traces: src/core/schedulers/BatchScheduler.ts:650-710
// Traces: src/core/schedulers/BatchScheduler.ts:768-803
// Traces: src/core/schedulers/BatchScheduler.ts:922-940
// Traces: src/core/schedulers/BatchScheduler.ts:1008-1043
// Traces: src/core/schedulers/BatchScheduler.ts:1468-1518
// Bounds: 2 adapt callers (a1, a2), 2 jobs (j1, j2), 1 destroy call

interface BatchSchedulerFenceState {
	a1: 'idle' | 'draining' | 'waitingSerialize' | 'switching' | 'done' | 'aborted'
	a2: 'idle' | 'draining' | 'waitingSerialize' | 'switching' | 'done' | 'aborted'
	j1: 'idle' | 'waiting' | 'active' | 'done' | 'cancelled'
	j2: 'idle' | 'waiting' | 'active' | 'done' | 'cancelled'
	fenceCount: number
	inBatch: boolean
	serialOwner: 'none' | 'step' | 'a1' | 'a2'
	destroyed: boolean
	destroyPhase: 'idle' | 'waitingBusy' | 'done'
	activeDuringSwitch: boolean
}

const state: BatchSchedulerFenceState = {
	a1: 'idle',
	a2: 'idle',
	j1: 'idle',
	j2: 'idle',
	fenceCount: 0,
	inBatch: false,
	serialOwner: 'none',
	destroyed: false,
	destroyPhase: 'idle',
	activeDuringSwitch: false,
}

function anyActive(): boolean {
	return state.j1 === 'active' || state.j2 === 'active'
}

export function enqueueJob(which: 'j1' | 'j2'): void {
	if (state.destroyed) return
	if (which === 'j1') {
		if (state.j1 !== 'idle') return
		state.j1 = 'waiting'
	} else {
		if (state.j2 !== 'idle') return
		state.j2 = 'waiting'
	}
}

export function adaptStart(which: 'a1' | 'a2'): void {
	if (state.destroyed) return
	if (which === 'a1') {
		if (state.a1 !== 'idle') return
		state.fenceCount += 1
		state.a1 = anyActive() ? 'draining' : 'waitingSerialize'
	} else {
		if (state.a2 !== 'idle') return
		state.fenceCount += 1
		state.a2 = anyActive() ? 'draining' : 'waitingSerialize'
	}
}

export function adaptFinishDrain(which: 'a1' | 'a2'): void {
	if (anyActive()) return
	if (which === 'a1') {
		if (state.a1 !== 'draining') return
		state.a1 = 'waitingSerialize'
	} else {
		if (state.a2 !== 'draining') return
		state.a2 = 'waitingSerialize'
	}
}

export function adaptAbortInDrain(which: 'a1' | 'a2'): void {
	if (which === 'a1') {
		if (state.a1 !== 'draining') return
		state.a1 = 'aborted'
		state.fenceCount -= 1
	} else {
		if (state.a2 !== 'draining') return
		state.a2 = 'aborted'
		state.fenceCount -= 1
	}
}

export function adaptEnterSwitch(which: 'a1' | 'a2'): void {
	if (state.serialOwner !== 'none') return
	if (which === 'a1') {
		if (state.a1 !== 'waitingSerialize') return
		if (state.destroyed) {
			state.a1 = 'aborted'
			state.fenceCount -= 1
			return
		}
		state.serialOwner = 'a1'
		state.a1 = 'switching'
		if (anyActive()) state.activeDuringSwitch = true
	} else {
		if (state.a2 !== 'waitingSerialize') return
		if (state.destroyed) {
			state.a2 = 'aborted'
			state.fenceCount -= 1
			return
		}
		state.serialOwner = 'a2'
		state.a2 = 'switching'
		if (anyActive()) state.activeDuringSwitch = true
	}
}

export function adaptFinishSwitch(which: 'a1' | 'a2'): void {
	if (which === 'a1') {
		if (state.a1 !== 'switching' || state.serialOwner !== 'a1') return
		state.serialOwner = 'none'
		state.a1 = 'done'
		state.fenceCount -= 1
	} else {
		if (state.a2 !== 'switching' || state.serialOwner !== 'a2') return
		state.serialOwner = 'none'
		state.a2 = 'done'
		state.fenceCount -= 1
	}
}

export function stepStart(): void {
	if (state.destroyed || state.serialOwner !== 'none') return
	if (state.fenceCount === 0) {
		if (state.j1 === 'waiting') state.j1 = 'active'
		if (state.j2 === 'waiting') state.j2 = 'active'
	}
	if (!anyActive()) return
	state.serialOwner = 'step'
	state.inBatch = true
	if (state.a1 === 'switching' || state.a2 === 'switching') state.activeDuringSwitch = true
}

export function stepFinish(finishJ1: boolean, finishJ2: boolean): void {
	if (state.serialOwner !== 'step' || !state.inBatch) return
	state.inBatch = false
	if (state.destroyed) {
		if (state.j1 === 'active') state.j1 = 'cancelled'
		if (state.j2 === 'active') state.j2 = 'cancelled'
	} else {
		if (state.j1 === 'active' && finishJ1) state.j1 = 'done'
		if (state.j2 === 'active' && finishJ2) state.j2 = 'done'
	}
	state.serialOwner = 'none'
}

export function cancelJob(which: 'j1' | 'j2'): void {
	if (which === 'j1') {
		if (state.j1 === 'waiting' || (state.j1 === 'active' && !state.inBatch)) {
			state.j1 = 'cancelled'
		}
	} else {
		if (state.j2 === 'waiting' || (state.j2 === 'active' && !state.inBatch)) {
			state.j2 = 'cancelled'
		}
	}
}

export function destroyStart(): void {
	if (state.destroyPhase !== 'idle') return
	state.destroyed = true
	if (state.j1 === 'waiting') state.j1 = 'cancelled'
	if (state.j2 === 'waiting') state.j2 = 'cancelled'
	if (state.a1 === 'draining') {
		state.a1 = 'aborted'
		state.fenceCount -= 1
	}
	if (state.a2 === 'draining') {
		state.a2 = 'aborted'
		state.fenceCount -= 1
	}
	state.destroyPhase = 'waitingBusy'
}

export function destroyFinish(): void {
	if (
		state.destroyPhase !== 'waitingBusy' ||
		state.serialOwner !== 'none' ||
		state.a1 === 'waitingSerialize' ||
		state.a2 === 'waitingSerialize'
	) {
		return
	}
	if (state.j1 === 'active') state.j1 = 'cancelled'
	if (state.j2 === 'active') state.j2 = 'cancelled'
	state.fenceCount = 0
	state.destroyPhase = 'done'
}

export function noActiveDuringAdapterSwitch(): boolean {
	if (state.activeDuringSwitch) return false
	if (state.a1 === 'switching' || state.a2 === 'switching') {
		return state.j1 !== 'active' && state.j2 !== 'active'
	}
	return true
}

export function fencedWhileAdaptPending(): boolean {
	const a1Pending =
		state.a1 === 'draining' || state.a1 === 'waitingSerialize' || state.a1 === 'switching'
	const a2Pending =
		state.a2 === 'draining' || state.a2 === 'waitingSerialize' || state.a2 === 'switching'
	return !(a1Pending || a2Pending) || state.fenceCount > 0
}

export function cleanAfterDestroy(): boolean {
	if (state.destroyPhase !== 'done') return true
	return (
		state.j1 !== 'waiting' &&
		state.j1 !== 'active' &&
		state.j2 !== 'waiting' &&
		state.j2 !== 'active' &&
		!state.inBatch
	)
}
