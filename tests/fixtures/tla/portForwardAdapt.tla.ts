// Traces: src/core/forwards/PortForward.ts:519-603
// Traces: src/core/forwards/PortForward.ts:605-663
// Traces: src/core/forwards/PortForward.ts:667-750
// Traces: src/core/forwards/PortForward.ts:1023-1036
// Traces: src/core/forwards/ForwardWorker.ts:734-790
// Bounds: 2 batch calls (b0, b1), 1 adapt call, FIFO MessagePort ordering

interface PortForwardAdaptState {
	clientPage: boolean
	clientDelta: 'none' | 'pending' | 'known'
	clientDeltaState: boolean
	clientEpoch: number
	workerPage: boolean
	workerDelta: boolean
	nextSeq: number
	workerNext: number
	replyNext: number
	b0Phase: 'idle' | 'sent' | 'workerOk' | 'done'
	b0Seq: number
	b0Epoch: number
	b0PastPos: boolean
	b0SentBuf: boolean
	b0SentDelta: boolean
	b1Phase: 'idle' | 'sent' | 'workerOk' | 'done'
	b1Seq: number
	b1Epoch: number
	b1PastPos: boolean
	b1SentBuf: boolean
	b1SentDelta: boolean
	adaptPhase: 'idle' | 'sent' | 'workerOk' | 'workerFail' | 'done'
	adaptSeq: number
	silentZeroPageRead: boolean
	silentZeroDeltaRead: boolean
	deltaDesyncSeen: boolean
}

const state: PortForwardAdaptState = {
	clientPage: false,
	clientDelta: 'none',
	clientDeltaState: false,
	clientEpoch: 0,
	workerPage: false,
	workerDelta: false,
	nextSeq: 1,
	workerNext: 1,
	replyNext: 1,
	b0Phase: 'idle',
	b0Seq: 0,
	b0Epoch: 0,
	b0PastPos: false,
	b0SentBuf: false,
	b0SentDelta: false,
	b1Phase: 'idle',
	b1Seq: 0,
	b1Epoch: 0,
	b1PastPos: false,
	b1SentBuf: false,
	b1SentDelta: false,
	adaptPhase: 'idle',
	adaptSeq: 0,
	silentZeroPageRead: false,
	silentZeroDeltaRead: false,
	deltaDesyncSeen: false,
}

function checkDesync(): void {
	if ((state.clientDelta !== 'none') !== state.clientDeltaState) state.deltaDesyncSeen = true
}

export function clientSendBatch(call: 'b0' | 'b1', pastPos: boolean): void {
	if (call === 'b0' && state.b0Phase !== 'idle') return
	if (call === 'b1' && state.b1Phase !== 'idle') return
	const sendBuf = pastPos && !state.clientPage
	const sendDelta = pastPos && state.clientDelta !== 'known'
	if (state.clientDelta === 'none') {
		state.clientDelta = 'pending'
		state.clientDeltaState = true
	}
	const seq = state.nextSeq
	state.nextSeq += 1
	if (call === 'b0') {
		state.b0Phase = 'sent'
		state.b0Seq = seq
		state.b0Epoch = state.clientEpoch
		state.b0PastPos = pastPos
		state.b0SentBuf = sendBuf
		state.b0SentDelta = sendDelta
	} else {
		state.b1Phase = 'sent'
		state.b1Seq = seq
		state.b1Epoch = state.clientEpoch
		state.b1PastPos = pastPos
		state.b1SentBuf = sendBuf
		state.b1SentDelta = sendDelta
	}
	checkDesync()
}

export function workerRunBatch(call: 'b0' | 'b1'): void {
	const phase = call === 'b0' ? state.b0Phase : state.b1Phase
	const seq = call === 'b0' ? state.b0Seq : state.b1Seq
	if (phase !== 'sent' || seq !== state.workerNext) return
	state.workerNext += 1
	const pastPos = call === 'b0' ? state.b0PastPos : state.b1PastPos
	const sentBuf = call === 'b0' ? state.b0SentBuf : state.b1SentBuf
	const sentDelta = call === 'b0' ? state.b0SentDelta : state.b1SentDelta
	if (pastPos && !sentBuf && !state.workerPage) state.silentZeroPageRead = true
	if (pastPos && !sentDelta && !state.workerDelta) state.silentZeroDeltaRead = true
	state.workerPage = true
	state.workerDelta = true
	if (call === 'b0') state.b0Phase = 'workerOk'
	else state.b1Phase = 'workerOk'
}

export function clientFinishBatch(call: 'b0' | 'b1'): void {
	const phase = call === 'b0' ? state.b0Phase : state.b1Phase
	const seq = call === 'b0' ? state.b0Seq : state.b1Seq
	const epoch = call === 'b0' ? state.b0Epoch : state.b1Epoch
	if (phase !== 'workerOk' || seq !== state.replyNext) return
	state.replyNext += 1
	if (state.clientEpoch === epoch) {
		state.clientPage = true
		state.clientDelta = 'known'
		state.clientDeltaState = true
	}
	if (call === 'b0') state.b0Phase = 'done'
	else state.b1Phase = 'done'
	checkDesync()
}

export function clientSendAdapt(): void {
	if (state.adaptPhase !== 'idle') return
	state.clientEpoch += 1
	state.clientPage = false
	state.clientDelta = 'none'
	state.clientDeltaState = false
	state.adaptSeq = state.nextSeq
	state.nextSeq += 1
	state.adaptPhase = 'sent'
	checkDesync()
}

export function workerRunAdapt(ok: boolean): void {
	if (state.adaptPhase !== 'sent' || state.adaptSeq !== state.workerNext) return
	state.workerNext += 1
	if (ok) {
		state.workerPage = false
		state.workerDelta = false
		state.adaptPhase = 'workerOk'
	} else {
		state.adaptPhase = 'workerFail'
	}
}

export function clientFinishAdapt(): void {
	if (
		(state.adaptPhase !== 'workerOk' && state.adaptPhase !== 'workerFail') ||
		state.adaptSeq !== state.replyNext
	) {
		return
	}
	state.replyNext += 1
	state.adaptPhase = 'done'
	checkDesync()
}

export function noSilentZeroPageRead(): boolean {
	return !state.silentZeroPageRead
}

export function noSilentZeroDeltaRead(): boolean {
	return !state.silentZeroDeltaRead
}

export function deltaBijection(): boolean {
	return !state.deltaDesyncSeen
}
