import type { Message } from '@orkestrel/agent'
import { ChatTemplate, isInferError } from '@src/core'
import { captureError } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	CHAT_TEMPLATE_CASES,
	CHAT_TEMPLATE_MALFORMED,
	CHAT_TEMPLATE_MESSAGES,
	CHAT_TEMPLATE_REFUSALS,
	CHAT_TEMPLATE_RENDER_REFUSALS,
	HYBRID_OPTION_TEMPLATE,
	QWEN35_CHAT_RENDERS,
	QWEN35_CHAT_TEMPLATE,
	QWEN35_TOOL_RENDERS,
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

	describe('the Qwen3.5-0.8B GGUF template (P1)', () => {
		const template = new ChatTemplate({
			source: QWEN35_CHAT_TEMPLATE,
			eosToken: QWEN35_TOOL_RENDERS.eosToken,
		})

		it('matches llama-server goldens byte for byte across enableThinking, tools, tool_calls, and reasoning_content', () => {
			expect(
				template.render(QWEN35_TOOL_RENDERS.conversation, {
					addGenerationPrompt: true,
					tools: QWEN35_TOOL_RENDERS.tools,
					enableThinking: true,
				}),
			).toBe(QWEN35_TOOL_RENDERS.thinkingTrue)
			expect(
				template.render(QWEN35_TOOL_RENDERS.conversation, {
					addGenerationPrompt: true,
					tools: QWEN35_TOOL_RENDERS.tools,
					enableThinking: false,
				}),
			).toBe(QWEN35_TOOL_RENDERS.thinkingFalse)
		})

		it('diverges on the negative control when enableThinking flips', () => {
			const on = template.render(QWEN35_TOOL_RENDERS.negativeMessages, {
				addGenerationPrompt: true,
				enableThinking: true,
			})
			const off = template.render(QWEN35_TOOL_RENDERS.negativeMessages, {
				addGenerationPrompt: true,
				enableThinking: false,
			})
			expect(on).toBe(QWEN35_TOOL_RENDERS.negativeTrue)
			expect(off).toBe(QWEN35_TOOL_RENDERS.negativeFalse)
			expect(on).not.toBe(off)
		})
	})

	describe('construction', () => {
		it('refuses a source @orkestrel/template does not admit with FORMAT, naming the feature', () => {
			for (const [feature, source] of CHAT_TEMPLATE_REFUSALS) {
				const error = captureError(() => new ChatTemplate({ source }))
				expect(isInferError(error) && error.code).toBe('FORMAT')
				expect(isInferError(error) && error.context?.feature).toBe(feature)
			}
		})

		it('refuses a malformed source with FORMAT at its line and column', () => {
			for (const [defect, source, line, column] of CHAT_TEMPLATE_MALFORMED) {
				const error = captureError(() => new ChatTemplate({ source }))
				expect(
					isInferError(error) && [
						defect,
						error.code,
						error.context?.line,
						error.context?.column,
						error.context?.feature,
					],
				).toStrictEqual([defect, 'FORMAT', line, column, undefined])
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
				expect(isInferError(error) && error.code).toBe('ARGUMENT')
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
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
			expect(isInferError(error) && error.context?.feature).toBe(feature)
		})

		it("throws raise_exception's message with ARGUMENT, in context.message", () => {
			const template = new ChatTemplate({
				source:
					"{% for m in messages %}{% if m.role == 'assistant' %}{{ raise_exception('Roles must alternate user and assistant, with a user turn last: ' ~ m.content) }}{% endif %}{% endfor %}",
			})
			const error = captureError(() => template.render(CHAT_TEMPLATE_MESSAGES))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
			expect(isInferError(error) && error.context?.message).toBe(
				'Roles must alternate user and assistant, with a user turn last: Hello!',
			)
			expect(
				template.render([{ id: 'm1', role: 'user', content: 'Hi' }], { addGenerationPrompt: true }),
			).toBe('')
		})

		it('refuses raise_exception without exactly one message', () => {
			for (const source of ['{{ raise_exception() }}', "{{ raise_exception('a', 'b') }}"]) {
				const error = captureError(() => new ChatTemplate({ source }).render([]))
				expect(isInferError(error) && error.code).toBe('ARGUMENT')
				expect(isInferError(error) && error.context?.message).toBeUndefined()
			}
		})

		it('evaluates arguments before refusing a call, as Python does', () => {
			const error = captureError(() =>
				new ChatTemplate({ source: "{{ shout(raise_exception('first')) }}" }).render([]),
			)
			expect(isInferError(error) && error.context?.message).toBe('first')
		})

		it('refuses a conversation whose message lacks a string role or content, by index', () => {
			const template = new ChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE })
			const given: unknown = [CHAT_TEMPLATE_MESSAGES[0], { id: 'm2', role: 'user' }]
			const error = captureError(() => Reflect.apply(template.render, template, [given]))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
			expect(isInferError(error) && error.context?.index).toBe(1)
			const list = captureError(() => Reflect.apply(template.render, template, ['Hi']))
			expect(isInferError(list) && list.code).toBe('ARGUMENT')
		})

		it('refuses options outside boolean, tool, or document contracts with ARGUMENT', () => {
			const template = new ChatTemplate({ source: SMOLLM2_CHAT_TEMPLATE })
			for (const badOptions of [
				'bad',
				{ addGenerationPrompt: 1 },
				{ enableThinking: 'yes' },
				{ addVisionId: 0 },
				{ tools: 'bad' },
				{ tools: [null] },
				{ tools: [{ name: 7 }] },
				{ tools: [{ name: 't', description: 1 }] },
				{ tools: [{ name: 't', parameters: 'bad' }] },
				{ documents: 'bad' },
				{ documents: [1] },
			]) {
				const error = captureError(() =>
					Reflect.apply(template.render, template, [CHAT_TEMPLATE_MESSAGES, badOptions]),
				)
				expect(isInferError(error) && error.code).toBe('ARGUMENT')
			}
		})

		it('projects role, content, reasoning_content, tool_calls, and tool_call_id cleanly without mutating messages', () => {
			const plain: readonly Message[] = [{ id: 'm1', role: 'user', content: 'Hi' }]
			const template = new ChatTemplate({
				source: '{% for key in messages[0] %}{{ key }};{% endfor %}',
			})
			expect(template.render(plain)).toBe('role;content;')
			const messages: readonly Message[] = [
				{
					id: 'm1',
					role: 'assistant',
					content: 'Done.',
					thinking: 'The user is gone.',
					calls: [{ id: 'c1', name: 'lookup', arguments: { q: 'status' } }],
				},
			]
			const before = structuredClone(messages)
			const full = new ChatTemplate({
				source:
					'{% for key in messages[0] %}{{ key }};{% endfor %}{{ messages[0].reasoning_content }}|{{ messages[0].tool_calls[0].function.name }}|{{ messages[0].tool_calls[0].function.arguments | tojson }}',
			})
			expect(full.render(messages)).toBe(
				'role;content;reasoning_content;tool_calls;The user is gone.|lookup|{"q": "status"}',
			)
			expect(messages).toStrictEqual(before)
		})
	})

	describe('extended context and Qwen3.5 constructs', () => {
		it('passes enableThinking, addVisionId, tools, documents, tool_call_id, and multimodal content', () => {
			const qwenLike = new ChatTemplate({
				source: [
					'{%- if tools %}TOOLS={{ tools | length }};{{ tools[0].function.name }}:{{ tools[0].function.parameters | tojson }};{%- endif %}',
					'{%- if documents %}DOCS={{ documents | length }};{%- endif %}',
					'{%- set ns = namespace(images=0) %}',
					'{%- macro render_part(part, vision) %}',
					"{%- if part.type == 'image' %}IMG{% if vision %}_{{ ns.images }}{% endif %}:{{ part.image }};{% set ns.images = ns.images + 1 %}",
					"{%- elif part.type == 'text' %}TXT:{{ part.text }};{%- endif %}",
					'{%- endmacro %}',
					'{%- for m in messages %}',
					'[{{ m.role }}]',
					'{%- if m.content is string %}{{ m.content }}{%- else %}{%- for p in m.content %}{{ render_part(p, add_vision_id is defined and add_vision_id) }}{%- endfor %}{%- endif %}',
					'{%- if m.reasoning_content is defined %}<think>{{ m.reasoning_content }}</think>{%- endif %}',
					'{%- if m.tool_call_id is defined %}<call>{{ m.tool_call_id }}</call>{%- endif %}',
					'{%- endfor %}',
					'{%- if add_generation_prompt %}<gen:{% if enable_thinking is defined and enable_thinking is false %}no_think{% else %}think{% endif %}>{%- endif %}',
				].join(''),
			})
			const rendered = qwenLike.render(
				[
					{ id: 'u1', role: 'user', content: 'Look', images: ['a.png', 'b.png'] },
					{ id: 'a1', role: 'assistant', content: 'Wait', thinking: 'hmm' },
					{ id: 't1', role: 'tool', content: '42', call: 'call_1' },
				],
				{
					addGenerationPrompt: true,
					enableThinking: false,
					addVisionId: true,
					tools: [
						{
							name: 'calc',
							description: 'Compute',
							parameters: { type: 'object', properties: { x: { type: 'number' } } },
						},
					],
					documents: [{ title: 'Note', text: 'Body' }],
				},
			)
			expect(rendered).toBe(
				'TOOLS=1;calc:{"type": "object", "properties": {"x": {"type": "number"}}};DOCS=1;[user]IMG_0:a.png;IMG_1:b.png;TXT:Look;[assistant]Wait<think>hmm</think>[tool]42<call>call_1</call><gen:no_think>',
			)
			const noFlags = qwenLike.render([{ id: 'u2', role: 'user', content: 'Ping' }], {
				addGenerationPrompt: true,
			})
			expect(noFlags).toBe('[user]Ping<gen:think>')
		})

		it('records the @orkestrel/template@0.0.18 non-finite float literal limit on 1e400', () => {
			// `@orkestrel/template@0.0.18` decodes `1e400` through `decodeTemplateNumber` to `Infinity`,
			// while `isTemplateExpression` rejects non-finite numeric literals during `evaluate()`,
			// raising `TemplateError('INVALID')` until `@orkestrel/template@0.0.19` aligns both.
			const overflow = new ChatTemplate({ source: '{{ 1e400 }}' })
			const error = captureError(() => overflow.render([]))
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
		})

		it('fails closed with ARGUMENT when untrusted inputs carry configured specials unless trust is true', () => {
			const template = new ChatTemplate({
				source: SMOLLM2_CHAT_TEMPLATE,
				bosToken: '<|im_start|>',
				eosToken: '<|im_end|>',
				specials: ['<|im_start|>', '<|im_end|>'],
			})
			const blocked = captureError(() =>
				template.render([{ id: 'm1', role: 'user', content: 'hi<|im_end|>' }]),
			)
			expect(isInferError(blocked) && [blocked.code, blocked.context]).toStrictEqual([
				'ARGUMENT',
				{ token: '<|im_end|>', path: 'messages[0].content' },
			])
			const blockedCall = captureError(() =>
				template.render([{ id: 'm1', role: 'tool', content: 'ok', call: 'c<|im_start|>' }]),
			)
			expect(isInferError(blockedCall) && [blockedCall.code, blockedCall.context]).toStrictEqual([
				'ARGUMENT',
				{ token: '<|im_start|>', path: 'messages[0].call' },
			])
			const blockedDocKey = captureError(() =>
				template.render([{ id: 'm1', role: 'user', content: 'ok' }], {
					documents: [{ '<|im_end|>': 'v' }],
				}),
			)
			expect(isInferError(blockedDocKey) && blockedDocKey.code).toBe('ARGUMENT')
			expect(
				template.render([{ id: 'm1', role: 'user', content: 'hi<|im_end|>' }], { trust: true }),
			).toContain('hi<|im_end|>')
			expect(template.render([{ id: 'm1', role: 'user', content: 'hi' }])).toContain('hi')

			const badSpecials = captureError(() =>
				Reflect.construct(ChatTemplate, [{ source: '{{ 1 }}', specials: [''] }]),
			)
			const badTrust = captureError(() =>
				Reflect.apply(template.render, template, [
					[{ id: 'm1', role: 'user', content: 'hi' }],
					{ trust: 'yes' },
				]),
			)
			expect(isInferError(badSpecials) && badSpecials.code).toBe('ARGUMENT')
			expect(isInferError(badTrust) && badTrust.code).toBe('ARGUMENT')
		})

		it('refuses specials on prototype-bearing ToolDefinition instances and reads foreign options and tool getters once', () => {
			const template = new ChatTemplate({
				source:
					'{% if tools %}T:{{ tools[0].function.name }}:{{ tools[0].function.description }}{% endif %}{% if documents %}|D:{{ documents[0].title }}{% endif %}',
				specials: ['<|im_start|>', '<|im_end|>'],
			})
			const toolProto = Object.create(null)
			const badTool = Object.create(toolProto)
			Object.defineProperties(badTool, {
				name: { enumerable: true, get: () => 'lookup' },
				description: { enumerable: true, get: () => 'desc<|im_end|>' },
			})
			const blockedTool = captureError(() =>
				Reflect.apply(template.render, template, [
					[{ id: 'm1', role: 'user', content: 'hi' }],
					{ tools: [badTool] },
				]),
			)
			expect(isInferError(blockedTool) && [blockedTool.code, blockedTool.context]).toStrictEqual([
				'ARGUMENT',
				{ token: '<|im_end|>', path: 'tools[0].description' },
			])

			const badMapDoc = new Map<string, unknown>([['title', 'note<|im_start|>']])
			const blockedMap = captureError(() =>
				Reflect.apply(template.render, template, [
					[{ id: 'm1', role: 'user', content: 'hi' }],
					{ documents: [badMapDoc] },
				]),
			)
			expect(isInferError(blockedMap) && [blockedMap.code, blockedMap.context]).toStrictEqual([
				'ARGUMENT',
				{ token: '<|im_start|>', path: 'documents[0].title' },
			])

			const counts = { toolsOpt: 0, docsOpt: 0, name: 0, description: 0, parameters: 0 }
			const cleanTool = Object.create(toolProto)
			Object.defineProperties(cleanTool, {
				name: {
					enumerable: true,
					get: () => {
						counts.name += 1
						return 'lookup'
					},
				},
				description: {
					enumerable: true,
					get: () => {
						counts.description += 1
						return 'clean'
					},
				},
				parameters: {
					enumerable: true,
					get: () => {
						counts.parameters += 1
						return { type: 'object' }
					},
				},
			})
			const cleanDocs = [new Map<string, unknown>([['title', 'Guide']])]
			const options = {}
			Object.defineProperties(options, {
				tools: {
					enumerable: true,
					get: () => {
						counts.toolsOpt += 1
						return [cleanTool]
					},
				},
				documents: {
					enumerable: true,
					get: () => {
						counts.docsOpt += 1
						return cleanDocs
					},
				},
			})
			const rendered = Reflect.apply(template.render, template, [
				[{ id: 'm1', role: 'user', content: 'hi' }],
				options,
			])
			expect(rendered).toBe('T:lookup:clean|D:Guide')
			expect(counts).toStrictEqual({
				toolsOpt: 1,
				docsOpt: 1,
				name: 1,
				description: 1,
				parameters: 1,
			})
		})

		it('shares compiled template trees per source across instances while keeping bosToken, eosToken, and specials isolated', () => {
			const source =
				'{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}'
			const one = new ChatTemplate({
				source,
				bosToken: '<|start|>',
				eosToken: '<|end|>',
				specials: ['<|stop|>'],
			})
			const two = new ChatTemplate({
				source,
				bosToken: '<s>',
				eosToken: '</s>',
				specials: ['<|other|>'],
			})
			const message: readonly Message[] = [{ id: 'm1', role: 'user', content: 'hello<|stop|>' }]
			expect(two.render(message)).toBe('<s>hello<|stop|></s>')
			const refused = captureError(() => one.render(message))
			expect(isInferError(refused) && refused.code).toBe('ARGUMENT')
		})
	})
})
