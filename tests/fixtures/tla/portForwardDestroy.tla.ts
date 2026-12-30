// Traces: src/core/forwards/PortForward.ts:819-858
// Traces: src/core/forwards/PortForward.ts:865-905
// Traces: src/core/forwards/PortForward.ts:954-988
// Contract note: PortForward.ts:830 removes #listener synchronously before await Promise.race, attaches #destroyListener solely for the destroy ack, and #receive (:955) checks #destroyed before #fail().

interface PortForwardDestroyState {
	callPhase:
		| 'idle'
		| 'sent'
		| 'workerRepliedValue'
		| 'workerRepliedFault'
		| 'settledValue'
		| 'settledFault'
		| 'rejectedDestroyed'
	destroyPhase: 'idle' | 'waitingRace' | 'terminating' | 'closed'
	clientDestroyed: boolean
	listenerAttached: boolean
	valueAfterDestroy: boolean
	cacheMutatedAfterDestroy: boolean
	receiveFailedAfterDestroy: boolean
}

const state: PortForwardDestroyState = {
	callPhase: 'idle',
	destroyPhase: 'idle',
	clientDestroyed: false,
	listenerAttached: true,
	valueAfterDestroy: false,
	cacheMutatedAfterDestroy: false,
	receiveFailedAfterDestroy: false,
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

export function finishRace(): void {
	if (state.destroyPhase !== 'waitingRace') return
	state.listenerAttached = false
	state.destroyPhase = 'terminating'
}

export function malformedReplyArrive(): void {
	if (!state.listenerAttached) return
	const destroyedBefore = state.clientDestroyed
	if (state.clientDestroyed) return
	if (destroyedBefore) state.receiveFailedAfterDestroy = true
}

export function clientDeliverReply(): void {
	if (state.destroyPhase === 'closed' || !state.listenerAttached) return
	const destroyedBefore = state.clientDestroyed
	if (state.callPhase === 'workerRepliedValue') {
		if (state.clientDestroyed) {
			state.callPhase = 'rejectedDestroyed'
			return
		}
		if (destroyedBefore) {
			state.valueAfterDestroy = true
		}
		state.callPhase = 'settledValue'
	} else if (state.callPhase === 'workerRepliedFault') {
		state.callPhase = 'settledFault'
	}
}

export function clientRecordImages(): void {
	if (state.destroyPhase === 'closed' || !state.listenerAttached) return
	const destroyedBefore = state.clientDestroyed
	if (state.clientDestroyed) return
	if (destroyedBefore) {
		state.cacheMutatedAfterDestroy = true
	}
}

export function finishDestroy(): void {
	if (state.destroyPhase !== 'terminating') return
	state.destroyPhase = 'closed'
}

export function noValueAfterDestroy(): boolean {
	return !state.valueAfterDestroy
}

export function noCacheMutationAfterDestroy(): boolean {
	return !state.cacheMutatedAfterDestroy
}

export function noReceiveFailAfterDestroy(): boolean {
	return !state.receiveFailedAfterDestroy
}
