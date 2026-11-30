import type { Message } from '@orkestrel/agent'
import { isObject } from '@orkestrel/contract'
import type {
	ChatTemplateExpression,
	ChatTemplateInterface,
	ChatTemplateOptions,
	ChatTemplateRenderOptions,
	ChatTemplateScope,
	ChatTemplateStatement,
	ChatTemplateValue,
} from '../types.js'
import { compileChatTemplate } from '../compilers.js'
import { LearnError } from '../errors.js'
import {
	addJinjaValues,
	applyJinjaFilter,
	applyJinjaTest,
	bindJinjaName,
	buildJinjaMessages,
	buildJinjaRefusal,
	collectJinjaItems,
	compareJinjaValues,
	findJinjaName,
	matchesJinjaEqual,
	matchesJinjaMember,
	matchesJinjaTruth,
	readJinjaMember,
	renderJinjaType,
	renderJinjaValue,
	quoteFaultText,
} from '../helpers.js'

/**
 * Renders a conversation into prompt text with the chat template a base file carries, through
 * learn's Jinja subset.
 *
 * @remarks
 * The constructor reads its options once and compiles the source with `compileChatTemplate`, which
 * throws as it states. It refuses options that are not an object, a `source` that is not a string,
 * and a `bosToken` or `eosToken` that is not a string, with the `ARGUMENT` code. A render reads
 * `messages` (each message a mapping of its `role` and `content`), `add_generation_prompt`,
 * `bos_token`, and `eos_token`, plus `tools` and `documents` as none, as Hugging Face renders them
 * when a call passes neither. It throws with the `ARGUMENT` code when the template refuses the
 * conversation through `raise_exception`, whose message `context.message` holds, when it calls any
 * other value, and when a value meets an operation Jinja or the subset refuses, as the template
 * helpers state.
 *
 * @example
 * ```ts
 * const template = new ChatTemplate({ source: '{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}' })
 * template.render([{ id: 'm1', role: 'user', content: 'Hi' }]) // 'user: Hi\n'
 * ```
 */
export class ChatTemplate implements ChatTemplateInterface {
	readonly #source: string
	readonly #statements: readonly ChatTemplateStatement[]
	readonly #bos: string | undefined
	readonly #eos: string | undefined

	/**
	 * Creates one chat template by compiling its source.
	 *
	 * @param options - The template's Jinja source and the texts of the base file's
	 * beginning-of-sequence and end-of-sequence tokens
	 */
	constructor(options: ChatTemplateOptions) {
		const given: unknown = options
		if (!isObject(given)) {
			throw new LearnError('A chat template takes an options object holding its source.', {
				code: 'ARGUMENT',
			})
		}
		const source: unknown = Reflect.get(given, 'source')
		const bos: unknown = Reflect.get(given, 'bosToken')
		const eos: unknown = Reflect.get(given, 'eosToken')
		if (
			typeof source !== 'string' ||
			(bos !== undefined && typeof bos !== 'string') ||
			(eos !== undefined && typeof eos !== 'string')
		) {
			throw new LearnError('A chat template takes its source, bosToken, and eosToken as strings.', {
				code: 'ARGUMENT',
			})
		}
		this.#statements = compileChatTemplate(source)
		this.#source = source
		this.#bos = bos
		this.#eos = eos
	}

	get source(): string {
		return this.#source
	}

	/**
	 * Renders a conversation into prompt text.
	 *
	 * @param messages - The conversation, in order
	 * @param options - Whether the text opens an assistant turn
	 * @returns The prompt text
	 *
	 * @example
	 * ```ts
	 * template.render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true })
	 * ```
	 */
	render(messages: readonly Message[], options?: ChatTemplateRenderOptions): string {
		const prompt: unknown = options?.addGenerationPrompt ?? false
		if (typeof prompt !== 'boolean') {
			throw new LearnError('A chat template render takes addGenerationPrompt as a boolean.', {
				code: 'ARGUMENT',
			})
		}
		const frame = new Map<string, ChatTemplateValue>([
			['messages', buildJinjaMessages(messages)],
			['add_generation_prompt', prompt],
			['bos_token', this.#bos],
			['eos_token', this.#eos],
			['tools', null],
			['documents', null],
		])
		const [parts] = this.#execute(this.#statements, [frame])
		return parts.join('')
	}

	// Runs statements in order, threading each `set` into the next, until one ends a loop's turn.
	#execute(
		statements: readonly ChatTemplateStatement[],
		frames: ChatTemplateScope,
	): readonly [
		parts: readonly string[],
		frames: ChatTemplateScope,
		control: 'break' | 'continue' | undefined,
	] {
		const steps: Array<
			readonly [readonly string[], ChatTemplateScope, 'break' | 'continue' | undefined]
		> = []
		for (const statement of statements) {
			const previous = steps.at(-1)
			if (previous?.[2] !== undefined) break
			steps.push(this.#run(statement, previous?.[1] ?? frames))
		}
		const last = steps.at(-1)
		return [steps.flatMap(([parts]) => parts), last?.[1] ?? frames, last?.[2]]
	}

	// Runs one statement; a `for` keeps its own frame, and an `if` shares its caller's.
	#run(
		statement: ChatTemplateStatement,
		frames: ChatTemplateScope,
	): readonly [
		parts: readonly string[],
		frames: ChatTemplateScope,
		control: 'break' | 'continue' | undefined,
	] {
		switch (statement.statement) {
			case 'text':
				return [[statement.text], frames, undefined]
			case 'output':
				return [[renderJinjaValue(this.#evaluate(statement.value, frames))], frames, undefined]
			case 'if':
				return matchesJinjaTruth(this.#evaluate(statement.condition, frames))
					? this.#execute(statement.body, frames)
					: this.#execute(statement.alternate ?? [], frames)
			case 'for': {
				const items = collectJinjaItems(this.#evaluate(statement.sequence, frames))
				const turns: Array<readonly [readonly string[], 'break' | 'continue' | undefined]> = []
				for (const [index0, item] of items.entries()) {
					if (turns.at(-1)?.[1] === 'break') break
					const [parts, , control] = this.#execute(statement.body, [
						...frames,
						new Map<string, ChatTemplateValue>([
							[statement.target, item],
							['loop', { index0, length: items.length }],
						]),
					])
					turns.push([parts, control])
				}
				return [turns.flatMap(([parts]) => parts), frames, undefined]
			}
			case 'set':
				return [
					[],
					bindJinjaName(frames, statement.target, this.#evaluate(statement.value, frames)),
					undefined,
				]
			case 'break':
			case 'continue':
				return [[], frames, statement.statement]
		}
	}

	// Evaluates one expression, left operand first, as Python does.
	#evaluate(expression: ChatTemplateExpression, frames: ChatTemplateScope): ChatTemplateValue {
		switch (expression.expression) {
			case 'literal':
				return expression.value
			case 'name':
				return findJinjaName(frames, expression.name)
			case 'member':
				return readJinjaMember(
					this.#evaluate(expression.object, frames),
					this.#evaluate(expression.key, frames),
				)
			case 'call':
				return this.#call(expression.callee, expression.arguments, frames)
			case 'filter':
				return applyJinjaFilter(expression.name, this.#evaluate(expression.value, frames))
			case 'test':
				return applyJinjaTest(expression.name, this.#evaluate(expression.value, frames))
			case 'not':
				return !matchesJinjaTruth(this.#evaluate(expression.value, frames))
			case 'conditional':
				return matchesJinjaTruth(this.#evaluate(expression.condition, frames))
					? this.#evaluate(expression.consequent, frames)
					: this.#evaluate(expression.alternate, frames)
			case 'binary': {
				const left = this.#evaluate(expression.left, frames)
				if (expression.operator === 'and') {
					return matchesJinjaTruth(left) ? this.#evaluate(expression.right, frames) : left
				}
				if (expression.operator === 'or') {
					return matchesJinjaTruth(left) ? left : this.#evaluate(expression.right, frames)
				}
				const right = this.#evaluate(expression.right, frames)
				switch (expression.operator) {
					case '+':
						return addJinjaValues(left, right)
					case '~':
						return renderJinjaValue(left) + renderJinjaValue(right)
					case '==':
						return matchesJinjaEqual(left, right)
					case '!=':
						return !matchesJinjaEqual(left, right)
					case '<':
						return compareJinjaValues(left, right) < 0
					case '>':
						return compareJinjaValues(left, right) > 0
					case '<=':
						return compareJinjaValues(left, right) <= 0
					case '>=':
						return compareJinjaValues(left, right) >= 0
					case 'in':
						return matchesJinjaMember(left, right)
					case 'not in':
						return !matchesJinjaMember(left, right)
				}
			}
		}
	}

	// Calls `raise_exception`, the one function the subset admits, after its arguments, as Python does.
	#call(
		callee: ChatTemplateExpression,
		values: readonly ChatTemplateExpression[],
		frames: ChatTemplateScope,
	): never {
		const passed = values.map((value) => this.#evaluate(value, frames))
		if (callee.expression === 'name' && callee.name === 'raise_exception') {
			const [message] = passed
			if (passed.length !== 1) {
				throw buildJinjaRefusal(
					`calls raise_exception with ${passed.length} arguments; it takes one message`,
				)
			}
			const text = renderJinjaValue(message)
			throw buildJinjaRefusal(`raised an exception: ${quoteFaultText(text)}`, { message: text })
		}
		const value = this.#evaluate(callee, frames)
		throw buildJinjaRefusal(`calls ${renderJinjaType(value)}, which is not a function`, {
			feature: 'call',
		})
	}
}
