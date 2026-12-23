// Model: InferProvider tokenizer swap invalidates cached masks, think-close markers, and line breaks
// Traces:
// - src/core/providers/InferProvider.ts (InferProvider.#invalidateTokenizer, #resolveThinkCloseOpen, #resolveMask, #resolveLineBreak)
//
// Bounds:
// - 2 tokenizers (t0, t1)

interface InferProviderTokenizerState {
	activeTokenizer: 't0' | 't1'
	cachedTokenizer: 't0' | 't1'
	maskCacheTok: 'none' | 't0' | 't1'
	breakCacheTok: 'none' | 't0' | 't1'
	thinkResolved: boolean
	thinkCacheTok: 'none' | 't0' | 't1'
	staleTokenizerServed: boolean
}

const state: InferProviderTokenizerState = {
	activeTokenizer: 't0',
	cachedTokenizer: 't0',
	maskCacheTok: 'none',
	breakCacheTok: 'none',
	thinkResolved: false,
	thinkCacheTok: 'none',
	staleTokenizerServed: false,
}

export function swapTokenizer(next: 't0' | 't1'): void {
	if (next === state.activeTokenizer) return
	state.activeTokenizer = next
}

export function providerResolveAll(): void {
	if (state.cachedTokenizer !== state.activeTokenizer) {
		state.cachedTokenizer = state.activeTokenizer
		state.maskCacheTok = 'none'
		state.breakCacheTok = 'none'
		state.thinkResolved = false
		state.thinkCacheTok = 'none'
	}
	if (state.maskCacheTok === 'none') state.maskCacheTok = state.activeTokenizer
	else if (state.maskCacheTok !== state.activeTokenizer) state.staleTokenizerServed = true
	if (state.breakCacheTok === 'none') state.breakCacheTok = state.activeTokenizer
	else if (state.breakCacheTok !== state.activeTokenizer) state.staleTokenizerServed = true
	if (!state.thinkResolved) {
		state.thinkResolved = true
		state.thinkCacheTok = state.activeTokenizer
	} else if (state.thinkCacheTok !== state.activeTokenizer) {
		state.staleTokenizerServed = true
	}
}

export function noStaleTokenizerCache(): boolean {
	return !state.staleTokenizerServed
}
