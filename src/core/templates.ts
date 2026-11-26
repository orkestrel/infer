/**
 * Holds the chat template learn ships for Qwen3.5's text model, with thinking off: each message as
 * its role and trimmed content between the start and end markers, then, for a generation prompt,
 * the assistant's turn opening with an empty think block.
 *
 * @remarks
 * Each message is `<|im_start|>`, its role, a line break, its trimmed content, `<|im_end|>`, and a
 * line break. Pass it as a `LearnProvider`'s `template` option: the Qwen3.5 file's own template uses
 * features learn's Jinja subset refuses. For one user turn after at most one leading system turn,
 * its generation prompt holds the lines Ollama's `qwen3.5` renderer writes when a request sets
 * `think` to `false`. Content is trimmed as Jinja's `trim` filter trims it. It writes any other
 * conversation's messages the same way, and learn claims no match for it: Ollama's rendering of an
 * earlier assistant turn, a later system turn, or a tool turn is not covered.
 *
 * @example
 * ```ts
 * createChatTemplate({ source: QWEN35_CHAT_TEMPLATE }).render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true })
 * // '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 * ```
 */
export const QWEN35_CHAT_TEMPLATE: string =
	"{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content|trim + '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
