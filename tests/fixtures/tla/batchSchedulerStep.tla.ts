// Model: BatchScheduler step, drive loop, and adapter fence while caller code runs inside a step
// Traces:
// - src/core/schedulers/BatchScheduler.ts:443-538 (predict, generate)
// - src/core/schedulers/BatchScheduler.ts:634-694 (adapt)
// - src/core/schedulers/BatchScheduler.ts:788-798 (#serialize)
// - src/core/schedulers/BatchScheduler.ts:801-829 (#pull)
// - src/core/schedulers/BatchScheduler.ts:832-856 (#deliver)
// - src/core/schedulers/BatchScheduler.ts:859-881 (#rejectPending)
// - src/core/schedulers/BatchScheduler.ts:884-902 (#bindAbort)
// - src/core/schedulers/BatchScheduler.ts:906-923 (#cancelJob)
// - src/core/schedulers/BatchScheduler.ts:926-955 (#scheduleDrive, #drive)
// - src/core/schedulers/BatchScheduler.ts:959-964 (#yieldConsumers)
// - src/core/schedulers/BatchScheduler.ts:977-989 (#hasDemand)
// - src/core/schedulers/BatchScheduler.ts:992-1024 (#drainActive, #notifyDrained)
// - src/core/schedulers/BatchScheduler.ts:1029-1320 (#runStep, #purgeAborted)
// - src/core/schedulers/BatchScheduler.ts:1324-1346 (#releaseHeld)
// - src/core/schedulers/BatchScheduler.ts:1349-1355 (#holds)
// - src/core/schedulers/BatchScheduler.ts:1359-1447 (#drainForced)
// - src/core/schedulers/BatchScheduler.ts:1451-1502 (#admitWaiting)
// - src/core/schedulers/BatchScheduler.ts:1628-1744 (#cachePrefixBlocks, #insertPrefixNode)
// - src/core/schedulers/BatchScheduler.ts:1747-1779 (#evictBindings, #evictPrefixes)
// - src/core/schedulers/BatchScheduler.ts:1972-1979 (#releaseSlot)
// - src/core/schedulers/BatchScheduler.ts:2065-2184 (caller code guards)
//
// Bounds:
// - 2 jobs (0, 1), 2 pages and 2 prefix nodes per job
// - 1 or 2 slots
// - 1 adapter switch
// - `destroy`, an aborted switch, a direct `step()`, and the drain notification stay with batchSchedulerFence and the tests
// - No transition: a pull of a paused sibling from caller code inside a step, a forced token delivered while its job runs on,
//   a prefill chunk with no readout, and another holder of the `#serialize` gate
//
// Caller code runs in the steps 'clearing', 'forcing', 'packed', 'caching', and 'drawing', where
// `abort`, `start`, and `adaptStart` interleave. In 'drawing', a throw ends its job as `last` does.

interface BatchSchedulerStepState {
	slots: 1 | 2
	jobs: Array<'idle' | 'waiting' | 'clearing' | 'active' | 'aborted' | 'ended'>
	consumers: Array<'idle' | 'pulling' | 'paused' | 'settled'>
	refs: number[]
	nodes: number[]
	packed: boolean[]
	step: 'idle' | 'clearing' | 'forcing' | 'packed' | 'batch' | 'caching' | 'drawing'
	cursor: number
	drive: 'parked' | 'scheduled' | 'rescheduled' | 'running'
	progressAt: boolean
	outcome: 'none' | 'progress' | 'nothing' | 'failure'
	adapter: 'idle' | 'draining' | 'queued' | 'switching' | 'done'
	admittedAt: 'idle' | 'draining' | 'queued' | 'switching' | 'done'
}

const state: BatchSchedulerStepState = {
	slots: 2,
	jobs: ['idle', 'idle'],
	consumers: ['idle', 'idle'],
	refs: [0, 0],
	nodes: [0, 0],
	packed: [false, false],
	step: 'idle',
	cursor: 0,
	drive: 'parked',
	progressAt: false,
	outcome: 'none',
	adapter: 'idle',
	admittedAt: 'idle',
}

function holds(job: number): boolean {
	const phase = state.jobs[job]
	return phase === 'clearing' || phase === 'active' || phase === 'aborted'
}

function countHeld(): number {
	return (holds(0) ? 1 : 0) + (holds(1) ? 1 : 0)
}

function isPulling(job: number): boolean {
	return state.jobs[job] === 'active' && state.consumers[job] === 'pulling'
}

function isFenced(): boolean {
	return state.adapter !== 'idle' && state.adapter !== 'done'
}

function hasDemand(): boolean {
	if (!isFenced() && countHeld() < state.slots && state.jobs.includes('waiting')) return true
	return isPulling(0) || isPulling(1)
}

function canProgress(): boolean {
	for (const job of [0, 1]) {
		if (isPulling(job)) return true
		if (state.jobs[job] !== 'waiting') continue
		const other = state.jobs[1 - job]
		const taken = other === 'clearing' || other === 'active' || other === 'aborted' ? 1 : 0
		if (taken < state.slots && (state.adapter === 'idle' || state.adapter === 'done')) return true
	}
	return false
}

function wake(): void {
	if (state.drive === 'parked' && hasDemand()) state.drive = 'scheduled'
}

function end(job: number): void {
	if (state.jobs[job] === 'active' || state.jobs[job] === 'aborted') {
		state.refs[job] = (state.refs[job] ?? 0) - 2
	}
	state.jobs[job] = 'ended'
	state.consumers[job] = 'settled'
	wake()
}

function insertNode(job: number): void {
	state.nodes[job] = (state.nodes[job] ?? 0) + 1
	if (holds(job)) state.refs[job] = (state.refs[job] ?? 0) + 1
}

function finishStep(outcome: 'progress' | 'nothing' | 'failure'): void {
	const unserved =
		outcome === 'progress' && [0, 1].some((job) => state.packed[job] && isPulling(job))
	const unadmitted = outcome === 'nothing' && (state.step === 'idle' || state.step === 'clearing')
	for (const job of [0, 1]) {
		if (state.jobs[job] === 'aborted') end(job)
		if (outcome !== 'failure') state.packed[job] = false
	}
	const stalled =
		unserved ||
		(unadmitted && canProgress()) ||
		(outcome === 'nothing' && (isPulling(0) || isPulling(1)))
	state.step = 'idle'
	state.cursor = 0
	state.admittedAt = 'idle'
	state.outcome = outcome
	state.drive = 'parked'
	if (hasDemand()) {
		state.drive = 'rescheduled'
		state.progressAt = canProgress() && !stalled
	}
}

function failStep(): void {
	for (const job of [0, 1]) if (state.packed[job] && holds(job)) end(job)
	finishStep('failure')
}

function forceNext(from: number): void {
	const job = [0, 1].find((each) => each >= from && isPulling(each))
	if (job !== undefined) {
		state.cursor = job
		state.step = 'forcing'
		return
	}
	for (const each of [0, 1]) state.packed[each] = isPulling(each)
	if (state.packed.includes(true)) state.step = 'packed'
	else finishStep('nothing')
}

function admitNext(): void {
	const job = state.jobs.indexOf('waiting')
	if (job >= 0 && countHeld() < state.slots && !isFenced()) {
		state.jobs[job] = 'clearing'
		state.admittedAt = state.adapter
		state.cursor = job
		state.step = 'clearing'
		return
	}
	forceNext(0)
}

function settleNext(from: number): void {
	const job = [0, 1].find((each) => each >= from && state.packed[each])
	if (job === undefined) {
		finishStep('progress')
		return
	}
	state.cursor = job
	state.step = 'caching'
}

export function useOneSlot(): void {
	if (state.jobs[0] === 'idle' && state.jobs[1] === 'idle') state.slots = 1
}

export function start(job: 0 | 1): void {
	if (state.jobs[job] !== 'idle') return
	state.jobs[job] = 'waiting'
	state.consumers[job] = 'pulling'
	wake()
}

export function pull(job: 0 | 1): void {
	if (state.jobs[job] !== 'active' || state.consumers[job] !== 'paused') return
	if (state.step !== 'idle' && state.step !== 'batch') return
	state.consumers[job] = 'pulling'
	wake()
}

export function abort(job: 0 | 1): void {
	const phase = state.jobs[job]
	if (phase !== 'waiting' && phase !== 'clearing' && phase !== 'active') return
	if (state.step === 'batch' && phase === 'active') {
		state.jobs[job] = 'aborted'
		state.consumers[job] = 'settled'
		return
	}
	end(job)
}

export function driveStart(): void {
	if (state.drive !== 'scheduled' && state.drive !== 'rescheduled') return
	if (state.adapter === 'switching') return
	state.progressAt = false
	state.outcome = 'none'
	for (const job of [0, 1]) state.packed[job] = false
	if (!hasDemand()) {
		state.drive = 'parked'
		return
	}
	state.drive = 'running'
	admitNext()
}

export function clearMask(result: 'state' | 'throws'): void {
	if (state.step !== 'clearing') return
	const job = state.cursor
	if (state.jobs[job] === 'clearing') {
		if (result === 'throws') {
			end(job)
		} else {
			state.jobs[job] = 'active'
			state.refs[job] = 2
		}
	}
	admitNext()
}

export function forceMask(result: 'none' | 'ended' | 'throws'): void {
	if (state.step !== 'forcing') return
	const job = state.cursor
	if (result !== 'none' && state.jobs[job] === 'active') end(job)
	forceNext(job + 1)
}

export function buildSpans(result: 'spans' | 'refused' | 'throws', job: 0 | 1): void {
	if (state.step !== 'packed') return
	if (result === 'throws') {
		failStep()
		return
	}
	if (result === 'refused') {
		if (state.packed[job] && state.jobs[job] === 'active') end(job)
		return
	}
	for (const each of [0, 1]) if (state.jobs[each] !== 'active') state.packed[each] = false
	if (state.packed.includes(true)) state.step = 'batch'
	else finishStep('nothing')
}

export function finishBatch(result: 'logits' | 'throws'): void {
	if (state.step !== 'batch') return
	if (result === 'throws') failStep()
	else settleNext(0)
}

export function cachePrefix(result: 'cached' | 'throws'): void {
	if (state.step !== 'caching') return
	const job = state.cursor
	if (result === 'throws') {
		failStep()
		return
	}
	if (state.nodes[job] === 0) {
		if (state.jobs[job] === 'active') insertNode(job)
		else settleNext(job + 1)
		return
	}
	if (state.jobs[job] !== 'active') {
		settleNext(job + 1)
		return
	}
	if (state.nodes[job] === 1) insertNode(job)
	state.step = 'drawing'
}

export function deliver(result: 'token' | 'last'): void {
	if (state.step !== 'drawing') return
	const job = state.cursor
	if (state.jobs[job] !== 'active') {
		settleNext(job + 1)
		return
	}
	state.jobs[job] = 'active'
	state.consumers[job] = 'paused'
	if (result === 'last') end(job)
	settleNext(job + 1)
}

export function adaptStart(): void {
	if (state.adapter !== 'idle') return
	state.adapter = countHeld() > 0 ? 'draining' : 'queued'
}

export function adaptDrain(): void {
	if (state.adapter === 'draining' && countHeld() === 0) state.adapter = 'queued'
}

export function adaptSwitch(): void {
	if (state.adapter === 'queued' && state.step === 'idle') state.adapter = 'switching'
}

export function adaptFinish(): void {
	if (state.adapter !== 'switching') return
	state.adapter = 'done'
	wake()
}

export function failureEndsPackedJobs(): boolean {
	if (state.step !== 'idle' || state.outcome !== 'failure') return true
	return [0, 1].every((job) => !state.packed[job] || state.jobs[job] === 'ended')
}

export function driveReschedulesOnProgress(): boolean {
	return state.drive !== 'rescheduled' || state.progressAt
}

export function parkedDriveHasNoWork(): boolean {
	return state.drive !== 'parked' || !canProgress()
}

export function endedJobHoldsNothing(): boolean {
	return [0, 1].every((job) => {
		const phase = state.jobs[job]
		const settled = state.consumers[job] === 'settled'
		if (phase === 'ended' && !settled) return false
		if (settled && (phase === 'clearing' || phase === 'active')) return false
		const held = phase === 'active' || phase === 'aborted' ? 2 : 0
		return state.refs[job] === held + (state.nodes[job] ?? 0)
	})
}

export function adapterSwitchesAlone(): boolean {
	return (
		state.adapter !== 'switching' ||
		state.jobs.every((phase) => phase !== 'clearing' && phase !== 'active' && phase !== 'aborted')
	)
}

export function admissionFindsNoFence(): boolean {
	return state.admittedAt === 'idle' || state.admittedAt === 'done'
}
