// Model: ThreadExecutor #send/#settle and KERNEL_PROGRAM Dekker wakeSlot/sleepersSlot protocol
// Traces:
// - src/core/executors/ThreadExecutor.ts (ThreadExecutor.#dispatch, #runTail, #send, #settle)
// - src/core/constants.ts (KERNEL_PROGRAM)
//
// Bounds:
// - 2 workers (w0, w1) + 1 main thread
// - 2 consecutive dispatches with workerCount in {1, 2}

interface ThreadExecutorWakeState {
	wake0: number
	wake1: number
	sleepers: number
	done: number
	opcode: 'none' | 'work' | 'stop'
	dispatchNum: number
	mainPhase:
		| 'idle'
		| 'writingWake0'
		| 'writingWake1'
		| 'checkingSleepers'
		| 'settling'
		| 'done'
		| 'stopping'
	activeTarget: 0 | 1 | 2
	w0Seen: number
	w0Phase: 'loopCheck' | 'publishedBit' | 'recheck' | 'sleeping' | 'running' | 'stopped'
	w0Woken: boolean
	w1Seen: number
	w1Phase: 'loopCheck' | 'publishedBit' | 'recheck' | 'sleeping' | 'running' | 'stopped'
	w1Woken: boolean
	uninvitedExecution: boolean
	prematureDone: boolean
	idleFlip: boolean
}

const state: ThreadExecutorWakeState = {
	wake0: 0,
	wake1: 0,
	sleepers: 0,
	done: 0,
	opcode: 'none',
	dispatchNum: 0,
	mainPhase: 'idle',
	activeTarget: 0,
	w0Seen: 0,
	w0Phase: 'loopCheck',
	w0Woken: false,
	w1Seen: 0,
	w1Phase: 'loopCheck',
	w1Woken: false,
	uninvitedExecution: false,
	prematureDone: false,
	idleFlip: false,
}

export function mainStartDispatch(count: 'one' | 'two'): void {
	if (state.mainPhase !== 'idle' || state.dispatchNum >= 2) return
	state.dispatchNum += 1
	state.activeTarget = count === 'one' ? 1 : 2
	state.done = 0
	state.opcode = 'work'
	state.mainPhase = 'writingWake0'
}

export function mainBumpWake0(): void {
	if (state.mainPhase !== 'writingWake0') return
	state.wake0 += 1
	state.mainPhase = state.activeTarget === 2 ? 'writingWake1' : 'checkingSleepers'
}

export function mainBumpWake1(): void {
	if (state.mainPhase !== 'writingWake1') return
	state.wake1 += 1
	state.mainPhase = 'checkingSleepers'
}

export function mainNotify(): void {
	if (state.mainPhase !== 'checkingSleepers') return
	if ((state.sleepers & 1) !== 0 && state.w0Phase === 'sleeping') {
		state.w0Woken = true
	}
	if (state.activeTarget === 2 && (state.sleepers & 2) !== 0 && state.w1Phase === 'sleeping') {
		state.w1Woken = true
	}
	state.mainPhase = 'settling'
}

export function mainFinishSettle(): void {
	if (state.mainPhase !== 'settling' || state.done < state.activeTarget) return
	if (state.w0Phase === 'running' || (state.activeTarget === 2 && state.w1Phase === 'running')) {
		state.prematureDone = true
	}
	state.mainPhase = 'idle'
}

export function workerCheck(w: 'w0' | 'w1'): void {
	if (w === 'w0') {
		if (state.w0Phase !== 'loopCheck') return
		if (state.wake0 !== state.w0Seen) {
			state.w0Seen = state.wake0
			if (state.opcode === 'stop') {
				state.w0Phase = 'stopped'
			} else {
				if (state.activeTarget < 1) state.uninvitedExecution = true
				state.w0Phase = 'running'
			}
		} else {
			state.w0Phase = 'publishedBit'
		}
	} else {
		if (state.w1Phase !== 'loopCheck') return
		if (state.wake1 !== state.w1Seen) {
			state.w1Seen = state.wake1
			if (state.opcode === 'stop') {
				state.w1Phase = 'stopped'
			} else {
				if (state.activeTarget < 2) state.uninvitedExecution = true
				state.w1Phase = 'running'
			}
		} else {
			state.w1Phase = 'publishedBit'
		}
	}
}

export function workerPublishBit(w: 'w0' | 'w1'): void {
	if (w === 'w0') {
		if (state.w0Phase !== 'publishedBit') return
		state.sleepers = state.sleepers | 1
		state.w0Phase = 'recheck'
	} else {
		if (state.w1Phase !== 'publishedBit') return
		state.sleepers = state.sleepers | 2
		state.w1Phase = 'recheck'
	}
}

export function workerRecheck(w: 'w0' | 'w1'): void {
	if (w === 'w0') {
		if (state.w0Phase !== 'recheck') return
		if (state.wake0 !== state.w0Seen) {
			state.sleepers = state.sleepers & ~1
			state.w0Seen = state.wake0
			if (state.opcode === 'stop') state.w0Phase = 'stopped'
			else {
				if (state.activeTarget < 1) state.uninvitedExecution = true
				state.w0Phase = 'running'
			}
		} else {
			state.w0Phase = 'sleeping'
		}
	} else {
		if (state.w1Phase !== 'recheck') return
		if (state.wake1 !== state.w1Seen) {
			state.sleepers = state.sleepers & ~2
			state.w1Seen = state.wake1
			if (state.opcode === 'stop') state.w1Phase = 'stopped'
			else {
				if (state.activeTarget < 2) state.uninvitedExecution = true
				state.w1Phase = 'running'
			}
		} else {
			state.w1Phase = 'sleeping'
		}
	}
}

export function workerWake(w: 'w0' | 'w1'): void {
	if (w === 'w0') {
		if (state.w0Phase !== 'sleeping' || !state.w0Woken) return
		state.w0Woken = false
		state.sleepers = state.sleepers & ~1
		state.w0Phase = 'loopCheck'
	} else {
		if (state.w1Phase !== 'sleeping' || !state.w1Woken) return
		state.w1Woken = false
		state.sleepers = state.sleepers & ~2
		state.w1Phase = 'loopCheck'
	}
}

export function workerDone(w: 'w0' | 'w1'): void {
	if (w === 'w0') {
		if (state.w0Phase !== 'running') return
		state.done += 1
		state.w0Phase = 'loopCheck'
	} else {
		if (state.w1Phase !== 'running') return
		state.done += 1
		state.w1Phase = 'loopCheck'
	}
}

export function mainStop(): void {
	if (state.mainPhase !== 'idle' || state.dispatchNum < 2) return
	state.opcode = 'stop'
	state.wake0 += 1
	state.wake1 += 1
	if ((state.sleepers & 1) !== 0 && state.w0Phase === 'sleeping') state.w0Woken = true
	if ((state.sleepers & 2) !== 0 && state.w1Phase === 'sleeping') state.w1Woken = true
	state.mainPhase = 'stopping'
}

export function finishAll(): void {
	if (
		state.mainPhase === 'stopping' &&
		state.w0Phase === 'stopped' &&
		state.w1Phase === 'stopped'
	) {
		state.mainPhase = 'done'
	}
}

export function idleAfterStop(): void {
	if (state.mainPhase !== 'done') return
	state.idleFlip = !state.idleFlip
}

export function noUninvitedWorkerExecution(): boolean {
	return !state.uninvitedExecution
}

export function noPrematureDone(): boolean {
	return !state.prematureDone
}

export function doneBounded(): boolean {
	if (state.mainPhase === 'settling') return state.done <= state.activeTarget
	return true
}
