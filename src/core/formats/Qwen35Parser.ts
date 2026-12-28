import type { OptionFieldsFor } from '@orkestrel/contract'
import type { ProviderDelta } from '@orkestrel/agent'
import type {
	ChatParserInterface,
	ChatParserReadOptions,
	ChatParserResult,
	GoObject,
	Qwen35ParserOptions,
	Qwen35ParserState,
} from '../types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	optionalOption,
	optionFaultToError,
	resolveOptions,
} from '@orkestrel/contract'
import { THINK_CLOSE, THINK_OPEN } from '@orkestrel/agent'
import { QWEN35_TOOL_CLOSE, QWEN35_TOOL_OPEN } from '../constants.js'
import { InferError } from '../errors.js'
import {
	buildGoTool,
	computeHeldSuffix,
	generateToolCallId,
	readToolCall,
	splitGoTag,
	trimGoSpaceEnd,
	trimGoSpaceStart,
} from '../helpers.js'

/**
 * Splits one Qwen3.5 reply's text into reasoning, content, and tool calls as Ollama 0.40.19's
 * `qwen3.5` parser does, as the text streams.
 *
 * @remarks
 * A reply that opens in reasoning drops one leading `<think>` and the white space around it. At
 * `</think>` the text before it, without its trailing white space, is reasoning, and the content
 * starts after the white space that follows it. A `<tool_call>` that arrives before any `</think>`
 * closes the reasoning. In the content, the text before a `<tool_call>` is content without its
 * trailing white space, the text up to `</tool_call>` is one call as `readToolCall` reads it with a
 * fresh id from `generateToolCallId`, and the white space after it is dropped. A `</think>` that
 * arrives in the content as a special token id is dropped, and the text on each side of it stays;
 * Ollama reads no token ids, and passes that tag as content. Each `read` holds back
 * trailing white space and a tail that could begin `</think>` or `<tool_call>`, as
 * `computeHeldSuffix` computes it, and a call until its closing tag. `stop` ends the reply as
 * Ollama ends it, with a last empty piece, so it settles nothing the reasoning still holds: a reply
 * cut inside a tag or a call keeps that text out of the result, as Ollama's does. A call the XML
 * decoder refuses throws with the `FORMAT` code, a tool definition Ollama's request decoder refuses
 * refuses construction with the `ARGUMENT` code, and a `read` or `stop` after `stop` throws with the
 * `ARGUMENT` code.
 *
 * @example
 * ```ts
 * const parser = new Qwen35Parser({ think: true })
 * parser.read('The order is late.\n</think>\n\nIt ships today.') // the reasoning, then 'It ships today.'
 * parser.stop()
 * parser.result.content // 'It ships today.'
 * ```
 */
export class Qwen35Parser implements ChatParserInterface {
	readonly #tools: readonly GoObject[]
	readonly #deltas: ProviderDelta[] = []
	readonly #calls: Array<ChatParserResult['calls'][number]> = []
	#state: Qwen35ParserState
	#buffer = ''
	#leading: boolean
	#trimming = false
	#trimmingContent = false
	#collecting = false
	#pending = ''
	#idMode = false
	#stopped = false

	/**
	 * Creates a parser for one reply.
	 *
	 * @param options - Whether the reply opens with reasoning, and the tools its calls are typed by
	 */
	constructor(options: Qwen35ParserOptions = {}) {
		const resolved = resolveOptions(
			options,
			{
				think: defaultOption(isBoolean, true),
				tools: optionalOption((value): value is NonNullable<Qwen35ParserOptions['tools']> =>
					isArray(value),
				),
			} satisfies OptionFieldsFor<Qwen35ParserOptions>,
			{
				door: 'Qwen35Parser',
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'Qwen35Parser')
					return new InferError(cause.message, {
						code: 'ARGUMENT',
						...(fault.key === undefined ? {} : { context: { field: fault.key } }),
						cause,
					})
				},
			},
		)
		this.#tools = (resolved.tools ?? []).map((tool) => buildGoTool(tool))
		this.#state = resolved.think ? 'thinking' : 'content'
		this.#leading = resolved.think
	}

	get result(): ChatParserResult {
		return {
			thinking: this.#join('thinking'),
			content: this.#join('content'),
			calls: [...this.#calls],
		}
	}

	/**
	 * Reads one piece of the reply's text and returns the deltas it settles.
	 *
	 * @param text - The next piece of decoded text
	 * @param options - Optional provenance flag stating whether the piece arrived as a special token id
	 * @returns The `thinking` delta, then the `content` delta, each where the piece settles one
	 */
	read(text: string, options?: ChatParserReadOptions): readonly ProviderDelta[] {
		this.#check()
		if (options?.special === undefined) return this.#add(text, false)
		this.#idMode = true
		return this.#addToken(text, options.special)
	}

	/**
	 * Ends the reply and returns the deltas the held text settles.
	 *
	 * @returns The deltas a last empty piece settles, as Ollama's parser reads its final piece
	 */
	stop(): readonly ProviderDelta[] {
		this.#check()
		this.#stopped = true
		if (!this.#idMode) return this.#add('', true)
		if (this.#state !== 'content') return []
		const tail = this.#collecting ? `${QWEN35_TOOL_OPEN}${this.#pending}` : this.#pending
		this.#pending = ''
		this.#collecting = false
		if (tail.length === 0) return []
		const deltas: readonly ProviderDelta[] = [{ channel: 'content', text: tail }]
		this.#deltas.push(...deltas)
		return deltas
	}

	// Refuses a read after the reply ended.
	#check(): void {
		if (!this.#stopped) return
		throw new InferError('A Qwen3.5 reply parser reads one reply; this one has stopped.', {
			code: 'ARGUMENT',
			context: { stopped: true },
		})
	}

	// Joins every delta of one channel, in order.
	#join(channel: ProviderDelta['channel']): string {
		return this.#deltas
			.filter((delta) => delta.channel === channel)
			.map((delta) => delta.text)
			.join('')
	}

	// Processes one token-provenance piece without allowing non-special text to trigger structural tags.
	#addToken(text: string, special: boolean): readonly ProviderDelta[] {
		if (text.length === 0) return []
		if (this.#state === 'thinking') {
			return this.#readTokenThinking(text, special)
		}
		if (this.#state === 'eating') {
			if (special && text === QWEN35_TOOL_OPEN) {
				this.#buffer = ''
				this.#state = 'content'
				this.#collecting = true
				this.#pending = ''
				return []
			}
			const trimmed = trimGoSpaceStart(`${this.#buffer}${text}`)
			this.#buffer = ''
			if (trimmed === '') return []
			this.#state = 'content'
			return this.#readTokenContent(trimmed, special)
		}
		return this.#readTokenContent(text, special)
	}

	// Handles one token-provenance piece while in the thinking state.
	#readTokenThinking(text: string, special: boolean): readonly ProviderDelta[] {
		if (special && text === THINK_OPEN && this.#leading) {
			this.#buffer = ''
			this.#leading = false
			this.#trimming = true
			return []
		}
		if (special && text === THINK_CLOSE) {
			this.#leading = false
			this.#trimming = false
			const thinking = trimGoSpaceEnd(this.#buffer)
			this.#buffer = ''
			this.#state = 'eating'
			return this.#recordDelta('thinking', thinking)
		}
		if (special && text === QWEN35_TOOL_OPEN) {
			this.#leading = false
			this.#trimming = false
			const thinking = trimGoSpaceEnd(this.#buffer)
			this.#buffer = ''
			this.#state = 'content'
			this.#collecting = true
			this.#pending = ''
			return this.#recordDelta('thinking', thinking)
		}
		const combined = `${this.#buffer}${text}`
		if (this.#leading) {
			const trimmed = trimGoSpaceStart(combined)
			if (trimmed === '') {
				this.#buffer = combined
				return []
			}
			this.#leading = false
		}
		const current = this.#trimming ? trimGoSpaceStart(combined) : combined
		if (this.#trimming) {
			if (current === '') {
				this.#buffer = ''
				return []
			}
			this.#trimming = false
		}
		const settled = trimGoSpaceEnd(current)
		this.#buffer = current.slice(settled.length)
		return this.#recordDelta('thinking', settled)
	}

	// Handles one token-provenance piece while in the content state.
	#readTokenContent(text: string, special: boolean): readonly ProviderDelta[] {
		if (this.#collecting) {
			if (special && text === QWEN35_TOOL_CLOSE) {
				const call = readToolCall(this.#pending, this.#tools)
				this.#calls.push({ id: generateToolCallId(), ...call })
				this.#pending = ''
				this.#collecting = false
				this.#trimmingContent = true
				return []
			}
			this.#pending = `${this.#pending}${text}`
			return []
		}
		if (special && text === QWEN35_TOOL_OPEN) {
			this.#pending = ''
			this.#collecting = true
			this.#trimmingContent = false
			return []
		}
		if (special && text === THINK_CLOSE) {
			// The breaks around the tag stay, so the words on each side of it do not run together.
			if (!this.#deltas.some((delta) => delta.channel === 'content')) this.#trimmingContent = true
			return []
		}
		const raw = `${this.#pending}${text}`
		const current = this.#trimmingContent ? trimGoSpaceStart(raw) : raw
		if (this.#trimmingContent) {
			if (current === '') {
				this.#pending = ''
				return []
			}
			this.#trimmingContent = false
		}
		const settled = trimGoSpaceEnd(current)
		this.#pending = current.slice(settled.length)
		return this.#recordDelta('content', settled)
	}

	// Records and returns one non-empty channel delta.
	#recordDelta(channel: ProviderDelta['channel'], text: string): readonly ProviderDelta[] {
		if (text.length === 0) return []
		const deltas: readonly ProviderDelta[] = [{ channel, text }]
		this.#deltas.push(...deltas)
		return deltas
	}

	// Mirrors Qwen35Parser.Add: settles the buffer's events, then passes content to the call reader.
	#add(text: string, done: boolean): readonly ProviderDelta[] {
		this.#buffer = `${this.#buffer}${text}`
		const events: ProviderDelta[] = []
		for (;;) {
			const [found, more] = this.#eat()
			events.push(...found)
			if (!more) break
		}
		const thinking = events
			.filter((event) => event.channel === 'thinking')
			.map((event) => event.text)
			.join('')
		const content = events
			.filter((event) => event.channel === 'content')
			.map((event) => this.#feed(event.text, done))
			.join('')
		const deltas: readonly ProviderDelta[] = [
			...(thinking.length > 0 ? [{ channel: 'thinking', text: thinking } as const] : []),
			...(content.length > 0 ? [{ channel: 'content', text: content } as const] : []),
		]
		this.#deltas.push(...deltas)
		return deltas
	}

	// Mirrors Qwen35Parser.eat: one step of the reasoning state machine.
	#eat(): readonly [events: readonly ProviderDelta[], more: boolean] {
		if (this.#state === 'eating') {
			const trimmed = trimGoSpaceStart(this.#buffer)
			this.#buffer = trimmed
			if (trimmed === '') return [[], false]
			this.#state = 'content'
			return [[], true]
		}
		if (this.#state === 'content') {
			const content = this.#buffer
			this.#buffer = ''
			return [content === '' ? [] : [{ channel: 'content', text: content }], false]
		}
		return this.#think()
	}

	// Mirrors the thinking branch of Qwen35Parser.eat.
	#think(): readonly [events: readonly ProviderDelta[], more: boolean] {
		const text = this.#buffer
		if (this.#leading) {
			const trimmed = trimGoSpaceStart(text)
			if (trimmed.startsWith(THINK_OPEN)) {
				const after = trimGoSpaceStart(trimmed.slice(THINK_OPEN.length))
				this.#buffer = after
				this.#leading = false
				this.#trimming = after === ''
				return [[], after !== '']
			}
			if (THINK_OPEN.startsWith(trimmed)) return [[], false]
			this.#leading = false
		}
		const current = this.#trimming ? trimGoSpaceStart(text) : text
		if (this.#trimming) {
			this.#buffer = current
			if (current === '') return [[], false]
			this.#trimming = false
		}
		if (current.includes(THINK_CLOSE)) {
			const [thinking, remaining] = splitGoTag(current, THINK_CLOSE)
			this.#buffer = remaining
			this.#state = remaining === '' ? 'eating' : 'content'
			return [thinking === '' ? [] : [{ channel: 'thinking', text: thinking }], true]
		}
		const [start, overlap] = computeHeldSuffix(current, [THINK_CLOSE, QWEN35_TOOL_OPEN])
		if (overlap === 0 && current.includes(QWEN35_TOOL_OPEN)) {
			const [thinking, tooling] = splitGoTag(current, QWEN35_TOOL_OPEN)
			this.#buffer = `${thinking}${THINK_CLOSE}${QWEN35_TOOL_OPEN}${tooling}`
			return [[], true]
		}
		this.#buffer = current.slice(start)
		const settled = current.slice(0, start)
		return [settled === '' ? [] : [{ channel: 'thinking', text: settled }], false]
	}

	// Mirrors Qwen3CoderParser.Add: reads calls out of content and returns the content it settles.
	#feed(text: string, done: boolean): string {
		this.#pending = `${this.#pending}${text}`
		const pieces: string[] = []
		for (;;) {
			const [piece, more] = this.#scan()
			pieces.push(piece)
			if (!more) break
		}
		if (done) {
			pieces.push(this.#collecting ? `${QWEN35_TOOL_OPEN}${this.#pending}` : this.#pending)
			this.#pending = ''
			this.#collecting = false
		}
		return pieces.join('')
	}

	// Mirrors Qwen3CoderParser's eat: one step of the call reader, returning the content it settles.
	#scan(): readonly [content: string, more: boolean] {
		const text = this.#pending
		if (this.#collecting) {
			const index = text.indexOf(QWEN35_TOOL_CLOSE)
			if (index === -1) return ['', false]
			const call = readToolCall(text.slice(0, index), this.#tools)
			this.#calls.push({ id: generateToolCallId(), ...call })
			this.#pending = trimGoSpaceStart(text.slice(index + QWEN35_TOOL_CLOSE.length))
			this.#collecting = false
			return ['', true]
		}
		const index = text.indexOf(QWEN35_TOOL_OPEN)
		if (index !== -1) {
			this.#pending = text.slice(index + QWEN35_TOOL_OPEN.length)
			this.#collecting = true
			return [trimGoSpaceEnd(text.slice(0, index)), true]
		}
		const [start] = computeHeldSuffix(text, [QWEN35_TOOL_OPEN])
		this.#pending = text.slice(start)
		return [text.slice(0, start), false]
	}
}
