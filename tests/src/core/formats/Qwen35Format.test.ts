import { captureError } from '@orkestrel/test'
import {
	ChatTemplate,
	createQwen35Format,
	isLearnError,
	Qwen35Format,
	Qwen35Parser,
	QWEN35_CHAT_TEMPLATE,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	QWEN35_CHAT_RENDERS,
	QWEN35_EXPECTED_POSTAMBLE,
	QWEN35_REFUND_JSON,
	QWEN35_REFUND_MISORDERED,
	QWEN35_REFUND_TOOL,
	QWEN35_RENDERS,
	QWEN35_SEPARATORS,
} from '../../../setup.js'

describe('Qwen35Format', () => {
	describe('render()', () => {
		it.each(QWEN35_RENDERS)('writes $name byte for byte', (fixture) => {
			const format = new Qwen35Format()
			expect(
				format.render(fixture.messages, {
					...(fixture.tools === undefined ? {} : { tools: fixture.tools }),
					...(fixture.think === undefined ? {} : { think: fixture.think }),
				}),
			).toBe(fixture.expected)
		})

		it("writes a tool in Go's key order, never in the request's order", () => {
			const prompt = new Qwen35Format().render(
				[{ id: 'm1', role: 'user', content: 'Refund it.' }],
				{
					tools: [QWEN35_REFUND_TOOL],
				},
			)
			expect(prompt).toContain(`\n${QWEN35_REFUND_JSON}${QWEN35_EXPECTED_POSTAMBLE}`)
			expect(prompt).not.toContain(QWEN35_REFUND_MISORDERED)
		})

		it('equals QWEN35_CHAT_TEMPLATE with thinking off on the first chunk turns that Go and Jinja trim alike', () => {
			const template = new ChatTemplate({ source: QWEN35_CHAT_TEMPLATE })
			const format = createQwen35Format()
			const shared = QWEN35_CHAT_RENDERS.filter(
				(fixture) =>
					fixture.prompt &&
					!fixture.messages.some((message) =>
						QWEN35_SEPARATORS.some((separator) => message.content.includes(separator)),
					),
			)
			expect(shared.length).toBeGreaterThan(3)
			for (const fixture of shared) {
				expect(format.render(fixture.messages, { think: false })).toBe(
					template.render(fixture.messages, { addGenerationPrompt: true }),
				)
			}
		})

		it('differs from QWEN35_CHAT_TEMPLATE on contents edged with U+001C to U+001F, which Go keeps', () => {
			const template = new ChatTemplate({ source: QWEN35_CHAT_TEMPLATE })
			const edged = QWEN35_CHAT_RENDERS.filter((fixture) =>
				fixture.messages.some((message) =>
					QWEN35_SEPARATORS.some((separator) => message.content.includes(separator)),
				),
			)
			expect(edged.length).toBe(2)
			for (const fixture of edged) {
				const prompt = new Qwen35Format().render(fixture.messages, { think: false })
				expect(prompt).not.toBe(template.render(fixture.messages, { addGenerationPrompt: true }))
				expect(QWEN35_SEPARATORS.some((separator) => prompt.includes(separator))).toBe(true)
			}
		})

		it('refuses a tool member Go cannot decode and a call argument that is no JSON value with ARGUMENT', () => {
			const format = new Qwen35Format()
			const member = captureError(() =>
				format.render([{ id: 'm1', role: 'user', content: 'Hi' }], {
					tools: [{ name: 'refund', parameters: { properties: { order: { type: 7 } } } }],
				}),
			)
			const argument = captureError(() =>
				format.render([
					{ id: 'm1', role: 'user', content: 'Hi' },
					{
						id: 'm2',
						role: 'assistant',
						content: '',
						calls: [{ id: 'c1', name: 'refund', arguments: { order: Number.NaN } }],
					},
				]),
			)
			expect(isLearnError(member) && [member.code, member.context]).toStrictEqual([
				'ARGUMENT',
				{ path: 'refund.parameters.properties.order.type' },
			])
			expect(isLearnError(argument) && [argument.code, argument.context]).toStrictEqual([
				'ARGUMENT',
				{ call: 'c1', argument: 'order' },
			])
		})
	})

	describe('parse()', () => {
		it('opens the parser in reasoning by default and in content after a prefill or with thinking off', () => {
			const format = new Qwen35Format()
			const user = [{ id: 'm1', role: 'user' as const, content: 'Hi' }]
			const prefilled = [...user, { id: 'm2', role: 'assistant' as const, content: 'Hel' }]
			const opened = format.parse(user)
			const off = format.parse(user, { think: false })
			const continued = format.parse(prefilled)
			expect(opened).toBeInstanceOf(Qwen35Parser)
			expect(opened.read('Plan.</think>Hi.')).toStrictEqual([
				{ channel: 'thinking', text: 'Plan.' },
				{ channel: 'content', text: 'Hi.' },
			])
			expect(off.read('Plan.</think>Hi.')).toStrictEqual([
				{ channel: 'content', text: 'Plan.</think>Hi.' },
			])
			expect(continued.read('lo.')).toStrictEqual([{ channel: 'content', text: 'lo.' }])
		})
	})
})
