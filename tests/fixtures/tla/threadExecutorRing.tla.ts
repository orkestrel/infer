// Model: ThreadExecutor #executeRing and KERNEL_PROGRAM ring barrier/abort/cross-dispatch protocol
// Traces:
// - src/core/executors/ThreadExecutor.ts (ThreadExecutor.#executeRing, #settleRing, #abortRing, #waitProgress, #dispatch)
// - src/core/constants.ts (KERNEL_PROGRAM)
//
// Bounds:
// - Ring 1 has 2 commands: k=0 (main, w0, w1), k=1 (main, w0)
// - Dispatch 2 is a 1-worker single dispatch launched after Ring 1 returns

interface ThreadExecutorRingState {
	progress: number
	arrived: number
	abortFlag: number
	done: number
	dispatchId: 1 | 2
	mainPhase:
		| 'ringWait0'
		| 'ringRun0'
		| 'ringArrive0'
		| 'ringWait1'
		| 'ringRun1'
		| 'ringArrive1'
		| 'ringWait2'
		| 'ringReturned'
		| 'aborted'
		| 'd2Started'
		| 'd2Done'
	w0Phase: 'wait0' | 'run0' | 'arrive0' | 'wait1' | 'run1' | 'incDone1' | 'arrive1' | 'done'
	w1Phase: 'wait0' | 'run0' | 'incDone0' | 'arrive0' | 'done'
	crossDispatchInterference: boolean
	arrivedOutOfBounds: boolean
	doneExceedsActive: boolean
	workerExecutedAfterAbort: boolean
	idleFlip: boolean
}

const state: ThreadExecutorRingState = {
	progress: 0,
	arrived: 0,
	abortFlag: 0,
	done: 0,
	dispatchId: 1,
	mainPhase: 'ringWait0',
	w0Phase: 'wait0',
	w1Phase: 'wait0',
	crossDispatchInterference: false,
	arrivedOutOfBounds: false,
	doneExceedsActive: false,
	workerExecutedAfterAbort: false,
	idleFlip: false,
}

function recordProgress(expected: number, next: number): void {
	if (state.abortFlag !== 0 || state.progress !== expected) return
	state.progress = next
}

function checkBounds(): void {
	if (state.arrived < 0 || state.arrived > 3) state.arrivedOutOfBounds = true
	if (state.dispatchId === 2 && state.done > 1) state.doneExceedsActive = true
}

export function mainEnter0(): void {
	if (state.mainPhase !== 'ringWait0') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.mainPhase = 'aborted'
		return
	}
	if (state.progress === 0) state.mainPhase = 'ringRun0'
}

export function mainRun0(): void {
	if (state.mainPhase !== 'ringRun0') return
	state.mainPhase = 'ringArrive0'
}

export function mainAbort(): void {
	if (state.mainPhase !== 'ringRun0' && state.mainPhase !== 'ringRun1') return
	state.abortFlag = 1
	state.progress = -1
	state.mainPhase = 'aborted'
}

export function mainTimeout(): void {
	if (state.mainPhase !== 'ringWait1' && state.mainPhase !== 'ringWait2') return
	state.abortFlag = 1
	state.progress = -1
	state.mainPhase = 'aborted'
}

export function mainArrive0(): void {
	if (state.mainPhase !== 'ringArrive0') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.arrived += 1
	if (state.arrived === 3) {
		state.arrived = 0
		recordProgress(0, 1)
	}
	state.mainPhase = 'ringWait1'
	checkBounds()
}

export function w0Enter0(): void {
	if (state.w0Phase !== 'wait0') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.w0Phase = 'done'
		return
	}
	if (state.progress === 0) {
		if (state.abortFlag !== 0) state.workerExecutedAfterAbort = true
		state.w0Phase = 'run0'
	}
}

export function w0Run0(): void {
	if (state.w0Phase !== 'run0') return
	state.w0Phase = 'arrive0'
}

export function w0Arrive0(): void {
	if (state.w0Phase !== 'arrive0') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.arrived += 1
	if (state.arrived === 3) {
		state.arrived = 0
		recordProgress(0, 1)
	}
	state.w0Phase = 'wait1'
	checkBounds()
}

export function w1Enter0(): void {
	if (state.w1Phase !== 'wait0') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.w1Phase = 'done'
		return
	}
	if (state.progress === 0) {
		if (state.abortFlag !== 0) state.workerExecutedAfterAbort = true
		state.w1Phase = 'run0'
	}
}

export function w1Run0(): void {
	if (state.w1Phase !== 'run0') return
	state.w1Phase = 'incDone0'
}

export function w1IncDone0(): void {
	if (state.w1Phase !== 'incDone0') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.done += 1
	state.w1Phase = 'arrive0'
	checkBounds()
}

export function w1Arrive0(): void {
	if (state.w1Phase !== 'arrive0') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.arrived += 1
	if (state.arrived === 3) {
		state.arrived = 0
		recordProgress(0, 1)
	}
	state.w1Phase = 'done'
	checkBounds()
}

export function mainEnter1(): void {
	if (state.mainPhase !== 'ringWait1') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.mainPhase = 'aborted'
		return
	}
	if (state.progress === 1) state.mainPhase = 'ringRun1'
}

export function mainRun1(): void {
	if (state.mainPhase !== 'ringRun1') return
	state.mainPhase = 'ringArrive1'
}

export function mainArrive1(): void {
	if (state.mainPhase !== 'ringArrive1') return
	state.arrived += 1
	if (state.arrived === 2) {
		state.arrived = 0
		recordProgress(1, 2)
	}
	state.mainPhase = 'ringWait2'
	checkBounds()
}

export function w0Enter1(): void {
	if (state.w0Phase !== 'wait1') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.w0Phase = 'done'
		return
	}
	if (state.progress === 1) {
		if (state.abortFlag !== 0) state.workerExecutedAfterAbort = true
		state.w0Phase = 'run1'
	}
}

export function w0Run1(): void {
	if (state.w0Phase !== 'run1') return
	state.w0Phase = 'incDone1'
}

export function w0IncDone1(): void {
	if (state.w0Phase !== 'incDone1') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.done += 1
	state.w0Phase = 'arrive1'
	checkBounds()
}

export function w0Arrive1(): void {
	if (state.w0Phase !== 'arrive1') return
	if (state.dispatchId !== 1) state.crossDispatchInterference = true
	state.arrived += 1
	if (state.arrived === 2) {
		state.arrived = 0
		recordProgress(1, 2)
	}
	state.w0Phase = 'done'
	checkBounds()
}

export function mainReturnRing(): void {
	if (state.mainPhase !== 'ringWait2') return
	if (state.progress < 0 || state.abortFlag !== 0) {
		state.mainPhase = 'aborted'
		return
	}
	if (state.progress === 2) state.mainPhase = 'ringReturned'
}

export function mainStartDispatch2(): void {
	if (state.mainPhase !== 'ringReturned') return
	state.dispatchId = 2
	state.done = 0
	state.mainPhase = 'd2Started'
}

export function mainFinishDispatch2(): void {
	if (state.mainPhase !== 'd2Started') return
	state.mainPhase = 'd2Done'
}

export function settled(): void {
	if (
		(state.mainPhase === 'd2Done' || state.mainPhase === 'aborted') &&
		state.w0Phase === 'done' &&
		state.w1Phase === 'done'
	) {
		state.idleFlip = !state.idleFlip
	}
}

export function noProgressOverwriteAfterAbort(): boolean {
	return !(state.abortFlag !== 0 && state.progress >= 0)
}

export function noCrossDispatchInterference(): boolean {
	return !state.crossDispatchInterference
}

export function arrivedBounded(): boolean {
	return !state.arrivedOutOfBounds
}

export function doneBounded(): boolean {
	return !state.doneExceedsActive && (state.dispatchId !== 2 || state.done <= 1)
}

export function noWorkerExecutesAfterAbort(): boolean {
	return !state.workerExecutedAfterAbort
}
