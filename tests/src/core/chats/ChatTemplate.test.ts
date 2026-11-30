import type { Message } from '@orkestrel/agent'
import { ChatTemplate, isLearnError } from '@src/core'
import { captureError } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	CHAT_TEMPLATE_CASES,
	CHAT_TEMPLATE_MESSAGES,
	CHAT_TEMPLATE_REFUSALS,
	CHAT_TEMPLATE_RENDER_REFUSALS,
	HYBRID_OPTION_TEMPLATE,
	QWEN35_CHAT_RENDERS,
	SMOLLM2_CHAT_TEMPLATE,
	SMOLLM2_RENDERS,
} from '../../../setup.js'

describe('ChatTemplate', () => {
	describe('admitted features (C11)', () => {
		const rows = CHAT_TEMPLATE_CASES.map((entry) => [entry.feature, entry.reason, entry] as const)

		it.for(rows)('renders %s: %s', ([, , entry]) => {
			const template = new ChatTemplate({ source: entry.source, ...entry.options })
			expect(
				template.render(CHAT_TEMPLATE_MESSAGES, { addGenerationPrompt: entry.prompt ?? false }),
			).toBe(entry.expected)
		})
	})

	describe('the SmolLM2 template (C13)', () => {
		const template = new ChatTemplate({
			source: SMOLLM2_CHAT_TEMPLATE,
			bosToken: '<|im_start|>',
			eosToken: '<|im_end|>',
		})

		const rows = SMOLLM2_RENDERS.map((fixture) => [fixture.name, fixture] as const)

		it.for(rows)('renders %s byte for byte', ([, fixture]) => {
			expect(template.render(fixture.messages, { addGenerationPrompt: fixture.prompt })).toBe(
				fixture.expected,
			)
		})

		it('renders each fixture again on the same instance, carrying nothing between renders', () => {
			const first = SMOLLM2_RENDERS.map((fixture) =>
				template.render(fixture.messages, { addGenerationPrompt: fixture.prompt }),
			)
			const second = SMOLLM2_RENDERS.map((fixture) =>
				template.render(fixture.messages, { addGenerationPrompt: fixture.prompt }),
			)
			expect(second).toStrictEqual(first)
			expect(first).toStrictEqual(SMOLLM2_RENDERS.map((fixture) => fixture.expected))
		})

		it('keeps its source', () => {
			expect(template.source).toBe(SMOLLM2_CHAT_TEMPLATE)
		})
	})

	describe('the hybrid option template', () => {
		const template = new ChatTemplate({ source: HYBRID_OPTION_TEMPLATE })

		const rows = QWEN35_CHAT_RENDERS.map((fixture) => [fixture.name, fixture] as const)

		it.for(rows)('renders %s byte for byte, with thinking off', ([, fixture]) => {
			expect(template.render(fixture.messages, { addGenerationPrompt: fixture.prompt })).toBe(
				fixture.expected,
			)
		})
	})

	describe('construction', () => {
		it('refuses a source the subset does not admit with FORMAT, naming the feature', () => {
			for (const [feature, source] of CHAT_TEMPLATE_REFUSALS) {
				const error = captureError(() => new ChatTemplate({ source }))
				expect(isLearnError(error) && error.code).toBe('FORMAT')
				expect(isLearnError(error) && error.context?.feature).toBe(feature)
			}
		})

		it('refuses options that are not an object of strings with ARGUMENT', () => {
			const given: unknown[] = [
				undefined,
				'{{ x }}',
				{},
				{ source: 7 },
				{ source: '', bosToken: 1 },
				{ source: '', eosToken: null },
			]
			for (const options of given) {
				const error = captureError(() => Reflect.construct(ChatTemplate, [options]))
				expect(isLearnError(error) && error.code).toBe('ARGUMENT')
			}
		})
	})

	describe('render refusals', () => {
		const rows = CHAT_TEMPLATE_RENDER_REFUSALS.map(
			([feature, source], index) => [feature, index, source] as const,
		)

		it.for(rows)('refuses %s at render with ARGUMENT (%s)', ([feature, , source]) => {
			const template = new ChatTemplate({ source })
			const error = captureError(() => template.render(CHAT_TEMPLATE_MESSAGES))
			expect(isLearnError(error) && error.code).toBe('ARGUMENT')
			expect(isLearnError(error) && error.context?.feature).toBe(feature)
		})

		it("throws raise_exception's message with ARGUMENT, in context.message", () => {
			const template = new ChatTemplate({
				source:
					"{% for m in messages %}{% if m.role == 'assistant' %}{{ raise_exception('Roles must alternate user and assistant, with a user turn last: ' ~ m.content) }}{% endif %}{% endfor %}",
			})
			const error = captureError(() => template.render(CHAT_TEMPLATE_MESSAGES))
			expect(isLearnError(error) && error.code).toBe('ARGUMENT')
			expect(isLearnError(error) && error.context?.message).toBe(
				'Roles must alternate user and assistant, with a user turn last: Hello!',
			)
			expect(
				template.render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true }),
			).toBe('')
		})

		it('refuses raise_exception without exactly one message', () => {
			for (const source of ['{{ raise_exception() }}', "{{ raise_exception('a', 'b') }}"]) {
				const error = captureError(() => new ChatTemplate({ source }).render([]))
				expect(isLearnError(error) && error.code).toBe('ARGUMENT')
				expect(isLearnError(error) && error.context?.message).toBeUndefined()
			}
		})

		it('evaluates arguments before refusing a call, as Python does', () => {
			const error = captureError(() =>
				new ChatTemplate({ source: "{{ shout(raise_exception('first')) }}" }).render([]),
			)
			expect(isLearnError(error) && error.context?.message).toBe('first')
		})

		it('refuses a conversation whose message lacks a string role or content, by index', () => {
			const template = new ChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE })
			const given: unknown = [CHAT_TEMPLATE_MESSAGES[0], { id: 'm2', role: 'user' }]
			const error = captureError(() => Reflect.apply(template.render, template, [given]))
			expect(isLearnError(error) && error.code).toBe('ARGUMENT')
			expect(isLearnError(error) && error.context?.index).toBe(1)
			const list = captureError(() => Reflect.apply(template.render, template, ['Hi']))
			expect(isLearnError(list) && list.code).toBe('ARGUMENT')
		})

		it('refuses an addGenerationPrompt that is not a boolean', () => {
			const template = new ChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE })
			const error = captureError(() =>
				Reflect.apply(template.render, template, [
					CHAT_TEMPLATE_MESSAGES,
					{ addGenerationPrompt: 1 },
				]),
			)
			expect(isLearnError(error) && error.code).toBe('ARGUMENT')
		})

		it('reads only role and content, and leaves the conversation unchanged', () => {
			const messages: readonly Message[] = [
				{ id: 'm1', role: 'assistant', content: 'Done.', thinking: 'The user is gone.' },
			]
			const before = structuredClone(messages)
			const template = new ChatTemplate({
				source: '{% for key in messages[0] %}{{ key }};{% endfor %}{{ messages[0].thinking }}',
			})
			expect(template.render(messages)).toBe('role;content;')
			expect(messages).toStrictEqual(before)
		})
	})
})
