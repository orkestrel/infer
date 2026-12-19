// Model: InferProvider.stream generator lease cleanup
// Traces:
// - src/core/providers/InferProvider.ts (InferProvider.stream)
// - src/core/pools/BackbonePool.ts (BackbonePool.generate)
// - src/core/schedulers/BatchScheduler.ts (BatchScheduler.generate)
//
// Bounds:
// - POOL_SLOTS = 2
// - MAX_REQUESTS = 2
// - MAX_TOKENS = 2

const POOL_SLOTS = 2
const MAX_REQUESTS = 2
const MAX_TOKENS = 2

interface InferProviderStreamState {
	leasedSlots: number
	requestsStarted: number
	streamPhase: 'idle' | 'created' | 'awaitingNext' | 'yielded' | 'done' | 'failed'
	genState: 'none' | 'created' | 'suspended' | 'closed'
	tokensEmitted: number
}

const state: InferProviderStreamState = {
	leasedSlots: 0,
	requestsStarted: 0,
	streamPhase: 'idle',
	genState: 'none',
	tokensEmitted: 0,
}

export function startStream(): void {
	if (state.streamPhase !== 'idle' || state.requestsStarted >= MAX_REQUESTS) return
	state.streamPhase = 'created'
	state.genState = 'created'
	state.requestsStarted += 1
}

export function beginNext(): void {
	if (state.streamPhase !== 'created' && state.streamPhase !== 'yielded') return
	if (state.genState === 'created') {
		if (state.leasedSlots >= POOL_SLOTS) return
		state.leasedSlots += 1
		state.genState = 'suspended'
	}
	state.streamPhase = 'awaitingNext'
}

export function genYieldsToken(): void {
	if (state.streamPhase !== 'awaitingNext' || state.tokensEmitted >= MAX_TOKENS) return
	state.tokensEmitted += 1
	state.genState = 'suspended'
	state.streamPhase = 'yielded'
}

export function genEndsNormally(): void {
	if (state.streamPhase !== 'awaitingNext') return
	state.genState = 'closed'
	state.leasedSlots -= 1
	state.streamPhase = 'done'
}

export function genThrowsAbortOrFault(): void {
	if (state.streamPhase !== 'awaitingNext') return
	state.genState = 'closed'
	state.leasedSlots -= 1
	state.streamPhase = 'failed'
}

function closeInFinally(outcome: 'done' | 'failed'): void {
	state.genState = 'closed'
	state.leasedSlots -= 1
	state.streamPhase = outcome
}

export function stopStringEarlyReturn(): void {
	if (state.streamPhase !== 'yielded') return
	closeInFinally('done')
}

export function callerBreaksOut(): void {
	if (state.streamPhase !== 'yielded') return
	closeInFinally('done')
}

export function decodeOrParseThrows(): void {
	if (state.streamPhase !== 'yielded') return
	closeInFinally('failed')
}

export function startNextRequest(): void {
	if (state.streamPhase !== 'done' && state.streamPhase !== 'failed') return
	if (state.requestsStarted >= MAX_REQUESTS) return
	state.streamPhase = 'idle'
	state.genState = 'none'
	state.tokensEmitted = 0
}

export function leaseReleasedWhenStreamSettled(): boolean {
	if (state.streamPhase === 'done' || state.streamPhase === 'failed') {
		return state.genState === 'closed' && state.leasedSlots === 0
	}
	return true
}

export function poolCapacityRespected(): boolean {
	return state.leasedSlots >= 0 && state.leasedSlots <= POOL_SLOTS
}
