import { seededRandom } from '@orkestrel/contract'
import {
	buildChunkSequences,
	captureError,
	feedChunks,
	partitionChunks,
	sliceChunks,
} from '@orkestrel/test'
import { isInferError, Qwen35Parser, TOOL_ID_ALPHABET } from '@src/core'
import { describe, expect, it } from 'vitest'
import { QWEN35_PARSER_TOOLS, QWEN35_PARSES } from '../../../setup.js'

describe('Qwen35Parser', () => {
	it.each(QWEN35_PARSES)('reads $name, piece by piece', (fixture) => {
		const parser = new Qwen35Parser({
			think: fixture.think,
			...(fixture.tools === undefined ? {} : { tools: fixture.tools }),
		})
		const read = fixture.steps.map((step) => {
			const before = parser.result.calls.length
			const deltas = parser.read(step.text)
			return {
				thinking: deltas
					.flatMap((delta) => (delta.channel === 'thinking' ? [delta.text] : []))
					.join(''),
				content: deltas
					.flatMap((delta) => (delta.channel === 'content' ? [delta.text] : []))
					.join(''),
				calls: parser.result.calls.slice(before).map((call) => [call.name, call.arguments]),
			}
		})
		expect(read).toStrictEqual(
			fixture.steps.map((step) => ({
				thinking: step.thinking,
				content: step.content,
				calls: step.calls,
			})),
		)
		expect(parser.stop()).toStrictEqual([])
		expect(parser.result.thinking).toBe(fixture.steps.map((step) => step.thinking).join(''))
		expect(parser.result.content).toBe(fixture.steps.map((step) => step.content).join(''))
	})

	it('reads the same deltas and calls across arbitrary chunk boundaries', () => {
		const text =
			'<think>\nThe order is late. </think>\n\nIt ships <today>.<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>Done.'
		const whole = new Qwen35Parser({ tools: QWEN35_PARSER_TOOLS })
		const wholeDeltas = feedChunks({ parse: (chunk) => whole.read(chunk) }, [text])
		whole.stop()
		expect(whole.result).toMatchObject({
			thinking: 'The order is late.',
			content: 'It ships <today>.Done.',
		})
		expect(whole.result.calls.map((call) => call.arguments)).toStrictEqual([{ days: 2 }])
		expect(
			wholeDeltas
				.filter((delta) => delta.channel === 'content')
				.map((delta) => delta.text)
				.join(''),
		).toBe('It ships <today>.Done.')
		const sequences = [
			sliceChunks(text, 1),
			...buildChunkSequences(text, [2, 3, 5, 11]),
			partitionChunks(text, seededRandom(42)),
			partitionChunks(text, seededRandom(99)),
		]
		for (const chunks of sequences) {
			const split = new Qwen35Parser({ tools: QWEN35_PARSER_TOOLS })
			const deltas = feedChunks({ parse: (chunk) => split.read(chunk) }, chunks)
			const tail = split.stop()
			const all = [...deltas, ...tail]
			expect(split.result.thinking).toBe(whole.result.thinking)
			expect(split.result.content).toBe(whole.result.content)
			expect(split.result.calls.map((call) => [call.name, call.arguments])).toStrictEqual(
				whole.result.calls.map((call) => [call.name, call.arguments]),
			)
			expect(
				all
					.filter((delta) => delta.channel === 'thinking')
					.map((delta) => delta.text)
					.join(''),
			).toBe(whole.result.thinking)
			expect(
				all
					.filter((delta) => delta.channel === 'content')
					.map((delta) => delta.text)
					.join(''),
			).toBe(whole.result.content)
		}
	})

	it('reads a call only once its closing tag arrives, so a reply without it parses no call', () => {
		const call =
			'<tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>'
		const closed = new Qwen35Parser({ think: false, tools: QWEN35_PARSER_TOOLS })
		const open = new Qwen35Parser({ think: false, tools: QWEN35_PARSER_TOOLS })
		closed.read(`${call}\n</tool_call>`)
		open.read(call)
		closed.stop()
		open.stop()
		expect(closed.result.calls.map((entry) => entry.name)).toStrictEqual(['get_weather'])
		expect(open.result.calls).toStrictEqual([])
	})

	it("gives each call Ollama's id form, call_ and 8 lowercase letters or digits", () => {
		const parser = new Qwen35Parser({ think: false })
		parser.read(
			'<tool_call><function=a></function></tool_call><tool_call><function=b></function></tool_call>',
		)
		const ids = parser.result.calls.map((call) => call.id)
		expect(ids).toHaveLength(2)
		for (const id of ids) {
			expect(id).toMatch(/^call_.{8}$/)
			expect([...id.slice(5)].every((character) => TOOL_ID_ALPHABET.includes(character))).toBe(true)
		}
	})

	it('refuses a call Go cannot decode with FORMAT, and a read after stop with ARGUMENT', () => {
		const parser = new Qwen35Parser({ think: false })
		const decoded = captureError(() =>
			parser.read('<tool_call><parameter=order>7</parameter></tool_call>'),
		)
		const stopped = new Qwen35Parser()
		stopped.stop()
		const again = captureError(() => stopped.read('more'))
		expect(isInferError(decoded) && [decoded.code, decoded.context]).toStrictEqual([
			'FORMAT',
			{ reason: 'expected element type <function> but have <parameter>' },
		])
		expect(isInferError(again) && again.code).toBe('ARGUMENT')
	})

	it('refuses a tool definition Go cannot decode with ARGUMENT at construction', () => {
		const error = captureError(
			() => new Qwen35Parser({ tools: [{ name: 'refund', parameters: { required: 'order' } }] }),
		)
		expect(isInferError(error) && [error.code, error.context]).toStrictEqual([
			'ARGUMENT',
			{ path: 'refund.parameters.required' },
		])
	})

	it('treats tags as structural only when special is true in token-provenance mode', () => {
		const parser = new Qwen35Parser({ think: true, tools: QWEN35_PARSER_TOOLS })
		expect(parser.read('<think>', { special: true })).toStrictEqual([])
		expect(parser.read('Check ', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: 'Check' },
		])
		expect(parser.read('</think>', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: ' </think>' },
		])
		expect(parser.read('<tool_call>', { special: false })).toStrictEqual([
			{ channel: 'thinking', text: '<tool_call>' },
		])
		expect(parser.read('\n', { special: false })).toStrictEqual([])
		expect(parser.read('</think>', { special: true })).toStrictEqual([])
		expect(parser.read('\n\n', { special: false })).toStrictEqual([])
		expect(parser.read('Literal <tool_call> text', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'Literal <tool_call> text' },
		])
		expect(parser.read('<tool_call>', { special: true })).toStrictEqual([])
		expect(
			parser.read('<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>', {
				special: false,
			}),
		).toStrictEqual([])
		expect(parser.read('</tool_call>', { special: false })).toStrictEqual([])
		expect(parser.result.calls).toStrictEqual([])
		expect(parser.read('</tool_call>', { special: true })).toStrictEqual([])
		expect(parser.result.calls).toHaveLength(1)
		expect(parser.result.thinking).toBe('Check </think><tool_call>')
		expect(parser.result.content).toBe('Literal <tool_call> text')

		const validCall = new Qwen35Parser({ think: false, tools: QWEN35_PARSER_TOOLS })
		validCall.read('<tool_call>', { special: true })
		validCall.read('<function=get_weather>\n<parameter=days>\n2\n</parameter>\n</function>', {
			special: false,
		})
		validCall.read('</tool_call>', { special: true })
		validCall.read('\nDone.', { special: false })
		validCall.stop()
		expect(validCall.result.content).toBe('Done.')
		expect(validCall.result.calls.map((call) => [call.name, call.arguments])).toStrictEqual([
			['get_weather', { days: 2 }],
		])

		const unclosed = new Qwen35Parser({ think: false, tools: QWEN35_PARSER_TOOLS })
		unclosed.read('<tool_call>', { special: true })
		unclosed.read('<function=get_weather></function></tool_call>', { special: false })
		unclosed.stop()
		expect(unclosed.result.calls).toStrictEqual([])
		expect(unclosed.result.content).toBe('<tool_call><function=get_weather></function></tool_call>')
	})

	it('drops a stray special closing tag from the content, and keeps the words and the breaks around it', () => {
		const parser = new Qwen35Parser({ think: false })
		parser.read('Open tasks: none.\n', { special: false })
		expect(parser.read('</think>', { special: true })).toStrictEqual([])
		parser.read('\n', { special: false })
		parser.read('Two are late.', { special: false })
		parser.stop()
		expect(parser.result.content).toBe('Open tasks: none.\n\nTwo are late.')
		expect(parser.result.thinking).toBe('')

		const opening = new Qwen35Parser({ think: false })
		opening.read('</think>', { special: true })
		opening.read('\n\n', { special: false })
		expect(opening.read('Two are late.', { special: false })).toStrictEqual([
			{ channel: 'content', text: 'Two are late.' },
		])

		const twice = new Qwen35Parser({ think: true })
		twice.read('Check.', { special: false })
		twice.read('</think>', { special: true })
		twice.read('</think>', { special: true })
		twice.read('\nDone.', { special: false })
		twice.stop()
		expect(twice.result).toStrictEqual({ thinking: 'Check.', content: 'Done.', calls: [] })

		const quoted = new Qwen35Parser({ think: false })
		quoted.read('The </think> tag', { special: false })
		quoted.stop()
		expect(quoted.result.content).toBe('The </think> tag')
	})
})
