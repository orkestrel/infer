// Model: PortForward <-> ForwardWorker multi-binding (bindingLimit = 2) adapt (A->B->A) & evict(A)
// Traces:
// - src/core/forwards/PortForward.ts (PortForward.batch, adapt, evict)
// - src/core/forwards/ForwardWorker.ts (ForwardWorker.#adapt, #evict, #dispatch)
//
// Bounds:
// - 1 batch call (b0), 2 adapt calls (A->B, B->A), 1 evict (adapter A), bindingLimit = 2

interface PortForwardEvictState {
	clientPage: boolean
	clientEpoch: number
	clientPoolA: boolean
	workerPage: boolean
	workerPoolA: boolean
	nextSeq: number
	workerNext: number
	replyNext: number
	b0Phase: 'idle' | 'sent' | 'workerOk' | 'done'
	b0Seq: number
	b0Epoch: number
	b0SentBuf: boolean
	ad0Phase: 'idle' | 'sent' | 'workerOk' | 'done'
	ad0Seq: number
	ad1Phase: 'idle' | 'sent' | 'workerOk' | 'done'
	ad1Seq: number
	ad1Uploaded: boolean
	evPhase: 'idle' | 'sent' | 'workerOk' | 'done'
	evSeq: number
	silentZeroPageRead: boolean
	staleEvictHit: boolean
	staleEpochCache: boolean
}

const state: PortForwardEvictState = {
	clientPage: false,
	clientEpoch: 0,
	clientPoolA: true,
	workerPage: false,
	workerPoolA: true,
	nextSeq: 1,
	workerNext: 1,
	replyNext: 1,
	b0Phase: 'idle',
	b0Seq: 0,
	b0Epoch: 0,
	b0SentBuf: false,
	ad0Phase: 'idle',
	ad0Seq: 0,
	ad1Phase: 'idle',
	ad1Seq: 0,
	ad1Uploaded: false,
	evPhase: 'idle',
	evSeq: 0,
	silentZeroPageRead: false,
	staleEvictHit: false,
	staleEpochCache: false,
}

export function clientSendBatch(): void {
	if (state.b0Phase !== 'idle') return
	state.b0SentBuf = !state.clientPage
	state.b0Seq = state.nextSeq
	state.b0Epoch = state.clientEpoch
	state.nextSeq += 1
	state.b0Phase = 'sent'
}

export function workerRunBatch(): void {
	if (state.b0Phase !== 'sent' || state.b0Seq !== state.workerNext) return
	state.workerNext += 1
	if (!state.b0SentBuf && !state.workerPage) state.silentZeroPageRead = true
	state.workerPage = true
	state.b0Phase = 'workerOk'
}

export function clientFinishBatch(): void {
	if (state.b0Phase !== 'workerOk' || state.b0Seq !== state.replyNext) return
	state.replyNext += 1
	if (state.clientEpoch === state.b0Epoch) {
		state.clientPage = true
	}
	state.b0Phase = 'done'
}

export function clientSendAdapt(target: 'B' | 'A'): void {
	if (target === 'B') {
		if (state.ad0Phase !== 'idle') return
		// bindingLimit = 2: adapt increments clientEpoch without clearing surviving cache bindings.
		state.clientEpoch += 1
		state.ad0Seq = state.nextSeq
		state.nextSeq += 1
		state.ad0Phase = 'sent'
		return
	}
	if (state.ad0Phase !== 'done' || state.ad1Phase !== 'idle') return
	state.clientEpoch += 1
	state.ad1Uploaded = !state.clientPoolA
	state.ad1Seq = state.nextSeq
	state.nextSeq += 1
	state.ad1Phase = 'sent'
}

export function workerRunAdapt(target: 'B' | 'A'): void {
	const phase = target === 'B' ? state.ad0Phase : state.ad1Phase
	const seq = target === 'B' ? state.ad0Seq : state.ad1Seq
	if (phase !== 'sent' || seq !== state.workerNext) return
	state.workerNext += 1
	if (target === 'A' && !state.ad1Uploaded && !state.workerPoolA) state.staleEvictHit = true
	if (target === 'B') {
		state.ad0Phase = 'workerOk'
	} else {
		state.workerPoolA = true
		state.ad1Phase = 'workerOk'
	}
}

export function clientFinishAdapt(target: 'B' | 'A'): void {
	const phase = target === 'B' ? state.ad0Phase : state.ad1Phase
	const seq = target === 'B' ? state.ad0Seq : state.ad1Seq
	if (phase !== 'workerOk' || seq !== state.replyNext) return
	state.replyNext += 1
	if (target === 'B') {
		state.ad0Phase = 'done'
	} else {
		state.clientPoolA = true
		state.ad1Phase = 'done'
	}
	if (state.b0Phase === 'done' && state.b0Epoch !== state.clientEpoch && !state.workerPage) {
		state.staleEpochCache = true
	}
}

export function clientSendEvict(): void {
	if (state.evPhase !== 'idle' || state.ad0Phase !== 'done') return
	state.clientPoolA = false
	state.evSeq = state.nextSeq
	state.nextSeq += 1
	state.evPhase = 'sent'
}

export function workerRunEvict(): void {
	if (state.evPhase !== 'sent' || state.evSeq !== state.workerNext) return
	state.workerNext += 1
	state.workerPoolA = false
	state.evPhase = 'workerOk'
}

export function clientFinishEvict(): void {
	if (state.evPhase !== 'workerOk' || state.evSeq !== state.replyNext) return
	state.replyNext += 1
	state.evPhase = 'done'
}

export function noSilentZeroPageRead(): boolean {
	return !state.silentZeroPageRead
}

export function noStaleEvictHit(): boolean {
	return !state.staleEvictHit
}

export function noStaleEpochCache(): boolean {
	return !state.staleEpochCache
}
