// Model: PortForward.destroy Promise.race vs in-flight batch reply
// Traces:
// - src/core/forwards/PortForward.ts (PortForward.batch, destroy, #send, #receive)
//
// Bounds:
// - 1 in-flight batch call + 1 destroy call

interface PortForwardDestroyState {
	callPhase:
		| 'idle'
		| 'sent'
		| 'workerRepliedValue'
		| 'workerRepliedFault'
		| 'settledValue'
		| 'settledFault'
		| 'rejectedDestroyed'
	destroyPhase: 'idle' | 'waitingRace' | 'closed'
	clientDestroyed: boolean
	valueAfterDestroy: boolean
	cacheMutatedAfterDestroy: boolean
}

const state: PortForwardDestroyState = {
	callPhase: 'idle',
	destroyPhase: 'idle',
	clientDestroyed: false,
	valueAfterDestroy: false,
	cacheMutatedAfterDestroy: false,
}

export function sendBatch(): void {
	if (state.clientDestroyed || state.callPhase !== 'idle') return
	state.callPhase = 'sent'
}

export function workerReply(outcome: 'value' | 'fault'): void {
	if (state.callPhase !== 'sent') return
	state.callPhase = outcome === 'value' ? 'workerRepliedValue' : 'workerRepliedFault'
}

export function startDestroy(): void {
	if (state.destroyPhase !== 'idle') return
	state.clientDestroyed = true
	state.destroyPhase = 'waitingRace'
	if (
		state.callPhase === 'sent' ||
		state.callPhase === 'workerRepliedValue' ||
		state.callPhase === 'workerRepliedFault'
	) {
		state.callPhase = 'rejectedDestroyed'
	}
}

export function clientDeliverReply(): void {
	if (state.destroyPhase === 'closed') return
	if (state.callPhase === 'workerRepliedValue') {
		if (!state.clientDestroyed) {
			state.callPhase = 'settledValue'
		} else {
			state.valueAfterDestroy = true
			state.cacheMutatedAfterDestroy = true
			state.callPhase = 'rejectedDestroyed'
		}
	} else if (state.callPhase === 'workerRepliedFault') {
		state.callPhase = 'settledFault'
	}
}

export function finishDestroy(): void {
	if (state.destroyPhase !== 'waitingRace') return
	state.destroyPhase = 'closed'
	if (
		state.callPhase === 'sent' ||
		state.callPhase === 'workerRepliedValue' ||
		state.callPhase === 'workerRepliedFault'
	) {
		state.callPhase = 'rejectedDestroyed'
	}
}

export function noValueAfterDestroy(): boolean {
	return !state.valueAfterDestroy
}

export function noCacheMutationAfterDestroy(): boolean {
	return !state.cacheMutatedAfterDestroy
}
