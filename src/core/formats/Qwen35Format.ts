import type { Message } from '@orkestrel/agent'
import type {
	ChatFormatInterface,
	ChatFormatOptions,
	ChatFormatResult,
	ChatParserInterface,
} from '../types.js'
import { buildGoTool, buildQwen35Prompt, renderQwen35Prompt } from '../helpers.js'
import { Qwen35Parser } from './Qwen35Parser.js'

/**
 * Renders a conversation as Ollama 0.40.19's built-in `qwen3.5` renderer writes its prompt, and
 * parses the reply as its `qwen3.5` parser reads it.
 *
 * @remarks
 * `render` builds each tool as `buildGoTool` builds it, takes thinking on when `think` is absent, as
 * Ollama resolves a request's `think` for this renderer, and writes the prompt as
 * `renderQwen35Prompt` writes it. With the options' `closed` set, `render` and `frame` end the
 * text after the last message's end marker, as `renderQwen35Prompt` and `buildQwen35Prompt` state.
 * A tool definition Ollama's request decoder refuses, and a tool
 * argument that is not a JSON value, refuse with the `ARGUMENT` code. `parse` returns a
 * `Qwen35Parser` over the same tools that opens in reasoning when thinking is on and the
 * conversation does not end with an assistant message that holds content, as Ollama's parser
 * starts.
 *
 * @example
 * ```ts
 * const format = new Qwen35Format()
 * format.render([{ id: 'm1', role: 'user', content: 'Hi' }], { think: false })
 * // '<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 * ```
 */
export class Qwen35Format implements ChatFormatInterface {
	/**
	 * Renders a conversation into prompt text, which opens the assistant's reply unless the options
	 * close it.
	 *
	 * @param messages - The conversation, in order
	 * @param options - The reasoning switch, the advertised tools, and whether the render ends closed
	 * @returns The prompt text
	 */
	render(messages: readonly Message[], options: ChatFormatOptions = {}): string {
		return renderQwen35Prompt(
			messages,
			(options.tools ?? []).map((tool) => buildGoTool(tool)),
			options.think ?? true,
			options.closed ?? false,
		)
	}

	/**
	 * Frames a conversation into prompt text and the UTF-16 ranges of its untrusted literal content.
	 *
	 * @param messages - The conversation, in order
	 * @param options - The reasoning switch, the advertised tools, and whether the render ends closed
	 * @returns The prompt text and its literal ranges
	 */
	frame(messages: readonly Message[], options: ChatFormatOptions = {}): ChatFormatResult {
		return buildQwen35Prompt(
			messages,
			(options.tools ?? []).map((tool) => buildGoTool(tool)),
			options.think ?? true,
			false,
			options.closed ?? false,
		)
	}

	/**
	 * Returns a fresh parser for the reply that follows a render.
	 *
	 * @param messages - The conversation the render wrote
	 * @param options - The reasoning switch and the advertised tools the render read
	 * @returns The parser of one reply
	 */
	parse(messages: readonly Message[], options: ChatFormatOptions = {}): ChatParserInterface {
		const last = messages.at(-1)
		const prefill = last?.role === 'assistant' && last.content !== ''
		return new Qwen35Parser({
			think: (options.think ?? true) && !prefill,
			...(options.tools === undefined ? {} : { tools: options.tools }),
		})
	}
}
