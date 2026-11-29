// The options every penalized row sends, and the prompts the pricing probe asks. No set holds a priced
// prompt, because Ollama's answer to it is read before the set is sealed.

// Greedy decoding at the sealed presence penalty over the sealed window, on a fixed batch and context,
// with the draft off: the options of the `penalty` set's penalized rows.
export const OPTIONS = Object.freeze({
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 64,
	presence_penalty: 1.5,
	seed: 0,
	num_batch: 512,
	num_ctx: 8192,
	draft_num_predict: 0,
})

export const PRICED: readonly string[] = Object.freeze([
	'<|im_start|>user\nDescribe a walk through a quiet forest.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	'Shopping list:\n- two loaves of bread\n- one jar of honey\n-',
])
