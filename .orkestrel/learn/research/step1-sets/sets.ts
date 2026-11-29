// The authored content of step 1's sealed sets (claims 3 to 7 of
// `.orkestrel/learn/designs/qwen35-finish.md`): each scenario's request, its stratum and role, and
// the rules each set is read by, committed before Ollama or learn answers any of them. `generate.test.ts`
// writes the files; this module holds what they hold. Every request sends the options of `OPTIONS`.
import type { Scene, PNGLayout } from './png.ts'
import { encodePNG } from './png.ts'
import { MODEL } from './serve.ts'

export type Role = 'main' | 'reserve' | 'open' | 'control'

export interface Row {
	readonly stratum: string
	readonly role: Role
	readonly route: '/api/chat' | '/api/generate'
	readonly body: Readonly<Record<string, unknown>>
	readonly note?: Readonly<Record<string, unknown>>
}

export interface SetPlan {
	readonly name: string
	readonly question: string
	readonly rows: readonly Row[]
	// The set's reading rules, each a rubric criterion judged by learn's later reading.
	readonly rules: ReadonlyArray<Readonly<Record<string, unknown>> & { readonly rule: string }>
}

// Greedy decoding with no penalty on a fixed batch and context. `draft_num_predict` is 0 outside the
// draft set, because the assembly carries no parameters layer and Ollama's default is 4.
export const OPTIONS = Object.freeze({
	temperature: 0,
	top_k: 1,
	repeat_penalty: 1,
	repeat_last_n: 64,
	presence_penalty: 0,
	seed: 0,
	num_batch: 512,
	num_ctx: 8192,
	draft_num_predict: 0,
})

export const MARGIN = 1
export const FLOOR = 384

// A tool definition's keys are written out of Go's order, so a render that keeps the client's order
// differs from Ollama's.
export const TOOLS = Object.freeze({
	weather: {
		type: 'function',
		function: {
			name: 'get_weather',
			description: 'Get the current weather in a city.',
			parameters: {
				type: 'object',
				required: ['city'],
				properties: { city: { type: 'string', description: 'The city name.' } },
			},
		},
	},
	add: {
		function: {
			parameters: {
				required: ['a', 'b'],
				properties: {
					b: { description: 'The second whole number.', type: 'integer' },
					a: { description: 'The first whole number.', type: 'integer' },
				},
				type: 'object',
			},
			description: 'Add two whole numbers.',
			name: 'add_numbers',
		},
		type: 'function',
	},
	search: {
		type: 'function',
		function: {
			name: 'search_items',
			description: 'Search the shop for items matching <query> & filters.',
			parameters: {
				type: 'object',
				properties: {
					query: { type: 'string' },
					colours: { type: 'array', items: { type: 'string' } },
					sold: { type: 'boolean', description: 'Include sold items (true) or not (false).' },
				},
				required: ['query'],
			},
		},
	},
	book: {
		type: 'function',
		function: {
			name: 'book_table',
			description: 'Book a restaurant table.',
			parameters: {
				type: 'object',
				properties: {
					restaurant: { type: 'string' },
					party: { type: 'integer' },
					deposit: { type: 'number' },
					guest: {
						type: 'object',
						properties: { name: { type: 'string' }, phone: { type: 'string' } },
						required: ['name'],
					},
				},
				required: ['restaurant', 'party'],
			},
		},
	},
	convert: {
		type: 'function',
		function: {
			name: 'convert_amount',
			parameters: {
				type: 'object',
				properties: {
					amount: { anyOf: [{ type: 'number' }, { type: 'string' }] },
					note: { type: ['string', 'null'] },
				},
				required: ['amount'],
			},
		},
	},
})

export const SCHEMA_TOOLS = Object.freeze({
	nested: {
		type: 'function',
		function: {
			name: 'plan_route',
			description: 'Plan a route where distance < 100 & time > 5 minutes, "quickly".',
			parameters: {
				additionalProperties: false,
				title: 'Route <request> & options',
				type: 'object',
				$defs: { stop: { type: 'object', properties: { id: { type: 'string' } } } },
				required: ['stops'],
				properties: {
					stops: {
						type: 'array',
						description: 'Stops in order; each > 0 & < 10.',
						items: { type: 'object', properties: { z: { type: 'string' }, a: { type: 'string' } } },
					},
					options: {
						type: 'object',
						properties: {
							mode: { type: 'string', enum: ['walk', 'bike', 'a<b', 'c&d'] },
							limit: { minimum: 0, maximum: 1000000, type: 'number', default: 1e21 },
							avoid: { anyOf: [{ type: 'string' }, { type: 'array', items: { type: 'string' } }] },
						},
						required: ['mode'],
					},
					label: { type: ['string'] },
					when: { format: 'date-time', type: 'string', 'x-note': 'line separator end' },
				},
			},
		},
	},
	bare: {
		type: 'function',
		function: { name: 'ping', parameters: { type: 'object' } },
	},
	plain: {
		type: 'function',
		items: { type: 'string' },
		function: {
			name: 'echo',
			description: '',
			parameters: { type: 'object', properties: {} },
		},
	},
	many: {
		type: 'function',
		function: {
			name: 'record',
			description: 'Save a record.\n\nKeep <tags> & "quotes" as given.',
			parameters: {
				type: 'object',
				items: null,
				zeta: [1, 2.5, true, null],
				alpha: { b: 2, a: 1 },
				required: [],
				properties: {
					second: { type: 'integer', exclusiveMaximum: 100, description: 'A > B' },
					first: { type: ['integer', 'null'] },
					'a.b': { type: 'string', pattern: '^<[a-z]&[0-9]>$' },
				},
			},
		},
	},
})

export const ARGUMENTS = Object.freeze({
	thresholds: {
		whole: 100000,
		below: 999999,
		million: 1000000,
		seven: 1234567,
		ratio: 12345678.9,
		small: 0.0001,
		tiny: 0.00001,
		negative: -1000000,
		huge: 1e21,
		micro: 1e-7,
		zero: 0,
		half: 1.5,
	},
	nested: {
		options: { zulu: 1, alpha: { yankee: 1000000, bravo: 1e-7 }, mike: [1e21, 'x<y&z', null] },
		items: [{ b: 2, a: 1 }, [3, 2, 1]],
		empty: {},
		list: [],
	},
	mixed: {
		on: true,
		off: false,
		nothing: null,
		text: 'line one\nline two\n',
		markup: '<a href="x">&amp;</a>',
		blank: '',
		spaced: '  padded  ',
		accents: 'café ☕ 😀',
	},
})

export function call(name: string, args: Readonly<Record<string, unknown>>) {
	return { function: { name, arguments: args } }
}

export function user(content: string) {
	return { role: 'user', content }
}

export function assistant(content: string, extra: Readonly<Record<string, unknown>> = {}) {
	return { role: 'assistant', content, ...extra }
}

export function result(content: string, name: string = 'tool') {
	return { role: 'tool', content, tool_name: name }
}

export function system(content: string) {
	return { role: 'system', content }
}

export interface Conversation {
	readonly messages: ReadonlyArray<Readonly<Record<string, unknown>>>
	readonly tools?: readonly unknown[]
}

// Each feature's four conversations: the first two are read, the third is the reserve, the fourth is
// open. The U+0085 and U+FEFF characters sit where Go's trim and JavaScript's trim differ.
export const RENDERS: Readonly<Record<string, readonly Conversation[]>> = Object.freeze({
	'field-before': [
		{
			messages: [
				system('Answer in one line.'),
				user('What is 7 times 8?'),
				assistant('56', { thinking: '  7 times 8 is 56.\n' }),
				user('And 9 times 9?'),
			],
		},
		{
			messages: [
				user('Name a river.'),
				assistant('The Nile.', { thinking: 'Rivers: <Nile> & Amazon.' }),
				user('Another?'),
				assistant('The Amazon.', { thinking: 'The Amazon.' }),
				user('A third?'),
			],
		},
		{
			messages: [
				user('Spell cat.'),
				assistant('', { thinking: 'c a t' }),
				user('Spell dog.'),
				assistant('d o g', { thinking: '\n\n' }),
				user('Spell owl.'),
			],
		},
		{
			messages: [
				user('Pick a colour.'),
				assistant('Blue.', { thinking: 'Blue is calm.' }),
				user('Why that one?'),
			],
		},
	],
	'field-after': [
		{
			messages: [
				user('What is the weather in Oslo?'),
				assistant('', {
					thinking: 'Call the weather tool.',
					tool_calls: [call('get_weather', { city: 'Oslo' })],
				}),
				result('Rain, 6 degrees.', 'get_weather'),
			],
			tools: [TOOLS.weather],
		},
		{
			messages: [user('Continue the list: one, two,'), assistant('three,', { thinking: 'Next is three.' })],
		},
		{
			messages: [
				user('Add 2 and 3.'),
				assistant('Calling the tool.', {
					thinking: 'Use add_numbers with a 2 and b 3.',
					tool_calls: [call('add_numbers', { a: 2, b: 3 })],
				}),
				result('5', 'add_numbers'),
				assistant('The sum is 5.', { thinking: 'Report the sum.' }),
				user('<tool_response>\nlate note\n</tool_response>'),
			],
			tools: [TOOLS.add],
		},
		{
			messages: [
				user('Find a bike.'),
				assistant('', {
					thinking: 'Search for bikes.',
					tool_calls: [call('search_items', { query: 'bike' })],
				}),
				result('Two bikes found.', 'search_items'),
			],
			tools: [TOOLS.search],
		},
	],
	'tags-before': [
		{
			messages: [
				user('What is 6 plus 6?'),
				assistant('<think>\nSix and six.\n</think>\n\nTwelve.'),
				user('And double that?'),
			],
		},
		{
			messages: [
				user('Name a planet.'),
				assistant('Reasoning without an opening tag.</think>\n\n\nMars.'),
				user('Another?'),
				assistant('<think>first</think> <think>second</think>Venus.'),
				user('One more?'),
			],
		},
		{
			messages: [
				user('Say hi.'),
				assistant('<think></think>Hi.'),
				user('Say bye.'),
				assistant('Plain content with <think> and no close.'),
				user('Again.'),
			],
		},
		{
			messages: [
				user('Pick a number.'),
				assistant('<think>Any number.</think>\n\n7'),
				user('Why?'),
			],
		},
	],
	'tags-after': [
		{
			messages: [
				user('What is the weather in Rome?'),
				assistant('<think>\nUse the tool.\n</think>\n\n', {
					tool_calls: [call('get_weather', { city: 'Rome' })],
				}),
				result('Sunny, 24 degrees.', 'get_weather'),
			],
			tools: [TOOLS.weather],
		},
		{
			messages: [
				user('Finish: the sun rises in the'),
				assistant('<think>East.</think>\n\neast'),
			],
		},
		{
			messages: [
				user('Add 4 and 5.'),
				assistant('Reasoning that has no opening tag.\n</think>\n\nI will add.', {
					tool_calls: [call('add_numbers', { a: 4, b: 5 })],
				}),
				result('9', 'add_numbers'),
				assistant('<think>\nx\n</think>'),
				result('extra', 'add_numbers'),
			],
			tools: [TOOLS.add],
		},
		{
			messages: [user('Greet me.'), assistant('<think>Say hello.</think>Hello')],
		},
	],
	tools: [
		{
			messages: [system('Be brief.'), user('Plan a route.')],
			tools: [SCHEMA_TOOLS.nested],
		},
		{
			messages: [user('Ping then record.')],
			tools: [SCHEMA_TOOLS.bare, SCHEMA_TOOLS.many, SCHEMA_TOOLS.plain, TOOLS.convert],
		},
		{
			messages: [system(''), user('Book a table.')],
			tools: [TOOLS.book, SCHEMA_TOOLS.nested, TOOLS.add],
		},
		{
			messages: [system('Use <tags> & "quotes".'), user('Echo something.')],
			tools: [SCHEMA_TOOLS.plain, TOOLS.search],
		},
	],
	arguments: [
		{
			messages: [
				user('Record the numbers.'),
				assistant('', { tool_calls: [call('record', ARGUMENTS.thresholds)] }),
				result('saved', 'record'),
			],
			tools: [SCHEMA_TOOLS.many],
		},
		{
			messages: [
				user('Record the nested values.'),
				assistant('Saving.\n\n', {
					tool_calls: [call('record', ARGUMENTS.nested), call('record', ARGUMENTS.mixed)],
				}),
				result('saved', 'record'),
				result('saved again', 'record'),
				assistant('Done.'),
				user('Thanks.'),
			],
			tools: [SCHEMA_TOOLS.many],
		},
		{
			messages: [
				user('Record everything.'),
				assistant('   ', {
					tool_calls: [
						call('record', { ...ARGUMENTS.mixed, ...ARGUMENTS.thresholds }),
						call('ping', {}),
					],
				}),
				result('ok', 'record'),
			],
			tools: [SCHEMA_TOOLS.many, SCHEMA_TOOLS.bare],
		},
		{
			messages: [
				user('Convert.'),
				assistant('', { tool_calls: [call('convert_amount', { amount: 2500000.25, note: null })] }),
				result('2.5', 'convert_amount'),
			],
			tools: [TOOLS.convert],
		},
	],
	results: [
		{
			messages: [
				user('Weather in Oslo and Rome?'),
				assistant('', {
					tool_calls: [
						call('get_weather', { city: 'Oslo' }),
						call('get_weather', { city: 'Rome' }),
					],
				}),
				result('\nRain.\n', 'get_weather'),
				result('  Sun.  ', 'get_weather'),
				result('', 'get_weather'),
			],
			tools: [TOOLS.weather],
		},
		{
			messages: [
				user('Add 1 and 1, then 2 and 2.'),
				assistant('', { tool_calls: [call('add_numbers', { a: 1, b: 1 })] }),
				result('2', 'add_numbers'),
				assistant('', { tool_calls: [call('add_numbers', { a: 2, b: 2 })] }),
				result('4', 'add_numbers'),
				result('<result>four</result> & done', 'add_numbers'),
				assistant('2 and 4.'),
				user('Again?'),
			],
			tools: [TOOLS.add],
		},
		{
			messages: [
				user('Look up two things.'),
				assistant('<think>Search twice.</think>', {
					tool_calls: [call('search_items', { query: 'one' })],
				}),
				result('first', 'search_items'),
				user('<tool_response>\nfrom the user\n</tool_response>'),
				assistant('', { thinking: 'The user wrapped a result.' }),
				result('second', 'search_items'),
			],
			tools: [TOOLS.search],
		},
		{
			messages: [
				user('Ping twice.'),
				assistant('', { tool_calls: [call('ping', {}), call('ping', {})] }),
				result('pong', 'ping'),
				result('pong', 'ping'),
			],
			tools: [SCHEMA_TOOLS.bare],
		},
	],
	whitespace: [
		{
			messages: [
				system('\u0085  Keep the edges.  \u0085'),
				user('﻿Begin﻿'),
				assistant('\u0085reply\u0085', { thinking: '﻿\u0085 thought \u0085﻿' }),
				user('\u0085 \t next \r\n\u0085'),
			],
		},
		{
			messages: [
				user('﻿\n  padded question  \n﻿'),
				assistant('﻿<think>\u0085trim me\u0085</think>\n\n﻿answer\u0085', {
					tool_calls: [call('record', { 'a.b': ' \u0085x\u0085 ' })],
				}),
				result('﻿ result ﻿', 'record'),
				result('\u0085 other \u0085', 'record'),
				user('\u0085<tool_response>wrapped</tool_response>\u0085'),
			],
			tools: [SCHEMA_TOOLS.many],
		},
		{
			messages: [
				system('﻿'),
				user(' 　edge　 '),
				assistant(' line ', { thinking: '  ' }),
				user('﻿<tool_response>x</tool_response>﻿'),
			],
		},
		{
			messages: [system('\u0085Trim\u0085'), user('﻿Keep\u0085')],
		},
	],
})

export const THINK = Object.freeze([
	{ name: 'on', field: { think: true } },
	{ name: 'off', field: { think: false } },
	{ name: 'absent', field: {} },
])

export function planRenders(): SetPlan {
	const rows = Object.entries(RENDERS).flatMap(([feature, conversations]) => {
		const sealed = THINK.flatMap(({ name, field }) =>
			conversations.slice(0, 3).map((conversation, index): Row => ({
				stratum: `${feature}-${name}`,
				role: index < 2 ? 'main' : 'reserve',
				route: '/api/chat',
				body: {
					model: MODEL,
					...conversation,
					...field,
					stream: false,
					_debug_render_only: true,
					options: { ...OPTIONS, num_predict: 1 },
				},
			})),
		)
		const open: Row = {
			stratum: `${feature}-absent`,
			role: 'open',
			route: '/api/chat',
			body: {
				model: MODEL,
				...conversations[3],
				stream: false,
				_debug_render_only: true,
				options: { ...OPTIONS, num_predict: 1 },
			},
		}
		return [...sealed, open]
	})
	return {
		name: 'renders',
		question:
			'What prompt text does Ollama 0.40.19 render for the sealed qwen3.5 conversations, by thinking switch, reasoning, tool definitions, calls, grouped results, and edge whitespace, for learn’s renderer to equal byte for byte?',
		rows,
		rules: [
			{
				rule: 'bytes',
				reading:
					'On every main row, learn’s prompt for the body’s messages, tools, and think equals the retained reply’s _debug_info.rendered_template byte for byte. A reserve row of a stratum is read only after a repair round on that stratum.',
				control:
					'A render with one tool key out of Go’s order differs from the retained prompt on a tools row.',
			},
		],
	}
}

export const PROMPTS = Object.freeze({
	weather: { messages: [user('What is the weather in Madrid? Use the tool.')], tools: [TOOLS.weather] },
	add: { messages: [user('Use the tool to add 1234567 and 42.')], tools: [TOOLS.add] },
	search: {
		messages: [user('Search for red and blue bikes, and include sold items.')],
		tools: [TOOLS.search],
	},
	cities: {
		messages: [user('What is the weather in Oslo and in Cairo? Check both with the tool.')],
		tools: [TOOLS.weather],
	},
	loop: {
		messages: [
			user('What is the weather in Lima?'),
			assistant('', { tool_calls: [call('get_weather', { city: 'Lima' })] }),
			result('Cloudy, 19 degrees.', 'get_weather'),
		],
		tools: [TOOLS.weather],
	},
	capital: { messages: [user('What is the capital of France? Answer in one word.')] },
	colours: { messages: [user('List three colours, one per line.')] },
	sky: { messages: [user('Why is the sky blue? Answer in one sentence.')] },
	prefill: { messages: [user('Name the largest ocean.'), assistant('The largest ocean is')] },
	book: {
		messages: [
			user('Book a table for 4 at Trattoria Verde under the name Ana, phone 555-0100, deposit 25.5.'),
		],
		tools: [TOOLS.book],
	},
	markup: {
		messages: [user('Search the shop for the exact text a < b && c > d.')],
		tools: [TOOLS.search],
	},
	convert: {
		messages: [user('Convert the amount 19.99 and note that it is urgent.')],
		tools: [TOOLS.convert],
	},
	planets: { messages: [user('Name the planets nearest the sun.')] },
	rain: { messages: [user('Do you need a tool to say what rain is?')], tools: [TOOLS.weather] },
	hello: { messages: [user('Write the word hello.')] },
})

// Caps in tokens: the full reply, then small caps that end it inside a tag, a call, or the thinking.
export const REPLIES: ReadonlyArray<{
	readonly prompt: keyof typeof PROMPTS
	readonly role: 'main' | 'reserve' | 'open'
	readonly think: 'on' | 'off' | 'absent'
	readonly caps: readonly number[]
}> = Object.freeze([
	{ prompt: 'weather', role: 'main', think: 'off', caps: [96, 1, 3, 4, 7, 12, 17, 24] },
	{ prompt: 'weather', role: 'main', think: 'absent', caps: [192, 12, 40, 49, 50, 53, 62] },
	{ prompt: 'weather', role: 'main', think: 'on', caps: [192] },
	{ prompt: 'add', role: 'main', think: 'off', caps: [96, 2, 5, 10, 18] },
	{ prompt: 'add', role: 'main', think: 'absent', caps: [256] },
	{ prompt: 'search', role: 'main', think: 'off', caps: [128, 9, 20, 30] },
	{ prompt: 'search', role: 'main', think: 'absent', caps: [256] },
	{ prompt: 'cities', role: 'main', think: 'off', caps: [128, 27, 33] },
	{ prompt: 'cities', role: 'main', think: 'absent', caps: [256] },
	{ prompt: 'loop', role: 'main', think: 'off', caps: [96] },
	{ prompt: 'loop', role: 'main', think: 'absent', caps: [192, 5] },
	{ prompt: 'capital', role: 'main', think: 'off', caps: [32, 1] },
	{ prompt: 'capital', role: 'main', think: 'absent', caps: [192, 6, 20] },
	{ prompt: 'colours', role: 'main', think: 'off', caps: [48] },
	{ prompt: 'colours', role: 'main', think: 'absent', caps: [192] },
	{ prompt: 'sky', role: 'main', think: 'off', caps: [64] },
	{ prompt: 'sky', role: 'main', think: 'on', caps: [192, 15] },
	{ prompt: 'prefill', role: 'main', think: 'off', caps: [32] },
	{ prompt: 'prefill', role: 'main', think: 'absent', caps: [32] },
	{ prompt: 'book', role: 'reserve', think: 'off', caps: [192, 3, 22, 41] },
	{ prompt: 'book', role: 'reserve', think: 'absent', caps: [256] },
	{ prompt: 'markup', role: 'reserve', think: 'off', caps: [128, 6, 19] },
	{ prompt: 'markup', role: 'reserve', think: 'absent', caps: [256] },
	{ prompt: 'convert', role: 'reserve', think: 'off', caps: [96, 15] },
	{ prompt: 'convert', role: 'reserve', think: 'absent', caps: [256, 10] },
	{ prompt: 'planets', role: 'reserve', think: 'off', caps: [64] },
	{ prompt: 'planets', role: 'reserve', think: 'absent', caps: [192] },
	{ prompt: 'rain', role: 'open', think: 'off', caps: [96, 8] },
	{ prompt: 'hello', role: 'open', think: 'absent', caps: [64] },
])

export const REPLY_CLASSES = Object.freeze([
	'refused',
	'cut-tag',
	'cut-call',
	'call',
	'cut-thinking',
	'cut',
	'thinking',
	'content',
])

export function planReplies(): SetPlan {
	const rows = REPLIES.flatMap((reply) =>
		reply.caps.map((cap): Row => ({
			stratum: 'output',
			role: reply.role,
			route: '/api/chat',
			body: {
				model: MODEL,
				...PROMPTS[reply.prompt],
				...THINK.find((think) => think.name === reply.think)?.field,
				stream: false,
				logprobs: true,
				options: { ...OPTIONS, num_predict: cap },
			},
			note: { prompt: reply.prompt, think: reply.think, cap },
		})),
	)
	return {
		name: 'replies',
		question:
			'What thinking, content, and tool calls does Ollama 0.40.19 parse from greedy qwen3.5 chat replies, token by token, for learn’s streaming parser to give the same?',
		rows,
		rules: [
			{
				rule: 'classify',
				order: REPLY_CLASSES,
				reading:
					'Each recorded reply takes the first class of `order` it fits, read from Ollama’s output alone; `raw` is the retained token texts joined in order. refused: status is not 200. cut-tag: done_reason is length and raw ends with a non-empty proper prefix of one of <think>, </think>, <tool_call>, </tool_call>, <function=, <parameter=, </parameter>, or </function>, or inside an open <function=…> or <parameter=…> name before its >. cut-call: done_reason is length and raw holds more <tool_call> than </tool_call>. call: done_reason is stop and message.tool_calls is non-empty. cut-thinking: done_reason is length, the body’s think is not false, and raw holds no </think>. cut: done_reason is length. thinking: message.thinking is non-empty. content: every other reply.',
			},
			{
				rule: 'floors',
				floors: { call: 6, 'cut-call': 3, 'cut-tag': 3, 'cut-thinking': 2, thinking: 6, content: 4 },
				reading:
					'A class’s main rows are the main rows that take it. When a class holds fewer than its floor, the reserve rows that take it join in scenario order; a class still short is reported and stops the reading.',
			},
			{
				rule: 'parse',
				reading:
					'On every main row and every joined reserve row, learn’s parser fed the retained token texts one at a time gives message.thinking, message.content, and message.tool_calls, call ids aside. A refused row passes when learn’s parser refuses it.',
				control:
					'The same tokens with the </think> or </tool_call> token removed parse differently on a row that holds it.',
			},
		],
	}
}

export const PICTURES: Readonly<
	Record<string, readonly [scene: Scene, width: number, height: number, layout: PNGLayout]>
> = Object.freeze({
	square: ['disc', 320, 224, 'rgb'],
	shrunk: ['bars', 650, 490, 'rgba'],
	deep: ['rings', 450, 330, 'deep'],
	grown: ['checker', 40, 50, 'palette'],
	wide: ['field', 100, 70, 'rgb'],
	portrait: ['tower', 301, 609, 'gray'],
	landscape: ['field', 757, 255, 'interlaced'],
	large: ['tower', 2208, 1952, 'rgb'],
	first: ['disc', 256, 256, 'palette'],
	second: ['bars', 352, 256, 'rgb'],
	earlier: ['tower', 330, 340, 'rgba'],
	spare: ['rings', 288, 192, 'rgb'],
	spareShrunk: ['checker', 520, 420, 'gray'],
	spareGrown: ['rings', 72, 60, 'interlaced'],
	sparePortrait: ['bars', 180, 500, 'deep'],
	spareLandscape: ['tower', 610, 200, 'palette'],
	spareLarge: ['rings', 2400, 1800, 'rgb'],
	openSmall: ['disc', 192, 128, 'rgb'],
	openGrown: ['bars', 100, 30, 'rgba'],
	// Each swap picture has the size and layout of the picture it replaces, so only the content moves.
	swapSquare: ['tower', 320, 224, 'rgb'],
	swapShrunk: ['checker', 650, 490, 'rgba'],
})

export const QUESTIONS = Object.freeze({
	name: 'Name what you see in the picture.',
	colours: 'List the colours and shapes in the picture.',
	layout: 'Describe the picture from top to bottom.',
	compare: 'How do the two pictures differ?',
	follow: 'Which colour covers the most area?',
})

export function encodePicture(name: string): string {
	const picture = PICTURES[name]
	if (picture === undefined) throw new Error(`No picture ${name}`)
	return encodePNG(...picture).toString('base64')
}

// The raw prompt as Ollama's `qwen3.5` renderer writes the same turns with thinking off: the image
// tags, one space, then the text, with the empty think block before the reply.
export function renderRaw(
	turns: ReadonlyArray<{ readonly text: string; readonly images: number; readonly reply?: string }>,
): string {
	let offset = 0
	const parts = turns.map((turn) => {
		const tags = Array.from({ length: turn.images }, (_, index) => `[img-${offset + index}]`).join('')
		offset += turn.images
		const content = tags === '' ? turn.text : `${tags} ${turn.text}`
		const answer = turn.reply === undefined ? '' : `<|im_start|>assistant\n${turn.reply}<|im_end|>\n`
		return `<|im_start|>user\n${content}<|im_end|>\n${answer}`
	})
	return `${parts.join('')}<|im_start|>assistant\n<think>\n\n</think>\n\n`
}

export interface Look {
	readonly stratum: string
	readonly role: Role
	readonly turns: ReadonlyArray<{
		readonly question: keyof typeof QUESTIONS
		readonly pictures: readonly string[]
		readonly reply?: string
	}>
	readonly of?: number
}

export const LOOKS: readonly Look[] = Object.freeze([
	{ stratum: 'unresized', role: 'main', turns: [{ question: 'name', pictures: ['square'] }] },
	{ stratum: 'unresized', role: 'main', turns: [{ question: 'colours', pictures: ['square'] }] },
	{ stratum: 'unresized', role: 'main', turns: [{ question: 'layout', pictures: ['square'] }] },
	{ stratum: 'downscaled', role: 'main', turns: [{ question: 'name', pictures: ['shrunk'] }] },
	{ stratum: 'downscaled', role: 'main', turns: [{ question: 'colours', pictures: ['shrunk'] }] },
	{ stratum: 'downscaled', role: 'main', turns: [{ question: 'layout', pictures: ['deep'] }] },
	{ stratum: 'upscaled', role: 'main', turns: [{ question: 'name', pictures: ['grown'] }] },
	{ stratum: 'upscaled', role: 'main', turns: [{ question: 'colours', pictures: ['grown'] }] },
	{ stratum: 'upscaled', role: 'main', turns: [{ question: 'layout', pictures: ['wide'] }] },
	{ stratum: 'portrait', role: 'main', turns: [{ question: 'name', pictures: ['portrait'] }] },
	{ stratum: 'portrait', role: 'main', turns: [{ question: 'layout', pictures: ['portrait'] }] },
	{ stratum: 'landscape', role: 'main', turns: [{ question: 'name', pictures: ['landscape'] }] },
	{ stratum: 'landscape', role: 'main', turns: [{ question: 'layout', pictures: ['landscape'] }] },
	{ stratum: 'large', role: 'main', turns: [{ question: 'name', pictures: ['large'] }] },
	{ stratum: 'large', role: 'main', turns: [{ question: 'colours', pictures: ['large'] }] },
	{ stratum: 'pair', role: 'main', turns: [{ question: 'compare', pictures: ['first', 'second'] }] },
	{ stratum: 'pair', role: 'main', turns: [{ question: 'colours', pictures: ['first', 'second'] }] },
	{ stratum: 'pair', role: 'main', turns: [{ question: 'compare', pictures: ['second', 'first'] }] },
	{
		stratum: 'history',
		role: 'main',
		turns: [
			{ question: 'name', pictures: ['earlier'], reply: 'A tall grey tower with a red roof.' },
			{ question: 'follow', pictures: [] },
		],
	},
	{
		stratum: 'history',
		role: 'main',
		turns: [
			{ question: 'colours', pictures: ['earlier'], reply: 'Grey, red, yellow, green, and blue.' },
			{ question: 'layout', pictures: [] },
		],
	},
	{ stratum: 'unresized', role: 'reserve', turns: [{ question: 'name', pictures: ['spare'] }] },
	{ stratum: 'downscaled', role: 'reserve', turns: [{ question: 'name', pictures: ['spareShrunk'] }] },
	{ stratum: 'upscaled', role: 'reserve', turns: [{ question: 'name', pictures: ['spareGrown'] }] },
	{ stratum: 'portrait', role: 'reserve', turns: [{ question: 'colours', pictures: ['sparePortrait'] }] },
	{ stratum: 'landscape', role: 'reserve', turns: [{ question: 'colours', pictures: ['spareLandscape'] }] },
	{ stratum: 'large', role: 'reserve', turns: [{ question: 'layout', pictures: ['spareLarge'] }] },
	{ stratum: 'pair', role: 'reserve', turns: [{ question: 'compare', pictures: ['spare', 'square'] }] },
	{
		stratum: 'history',
		role: 'reserve',
		turns: [
			{ question: 'name', pictures: ['spare'], reply: 'Rings of purple, white, and blue.' },
			{ question: 'follow', pictures: [] },
		],
	},
	{ stratum: 'swap', role: 'control', of: 1, turns: [{ question: 'name', pictures: ['swapSquare'] }] },
	{ stratum: 'swap', role: 'control', of: 4, turns: [{ question: 'name', pictures: ['swapShrunk'] }] },
	{ stratum: 'unresized', role: 'open', turns: [{ question: 'name', pictures: ['openSmall'] }] },
	{ stratum: 'upscaled', role: 'open', turns: [{ question: 'colours', pictures: ['openGrown'] }] },
])

// The looks whose same turns are also asked on the chat endpoint, by position in LOOKS from 1:
// the replies learn's generation after an image is read against.
export const CHATS: readonly number[] = Object.freeze([
	1, 4, 7, 10, 12, 14, 16, 19, 21, 22, 23, 31,
])

export function planImages(): SetPlan {
	const raw = LOOKS.map((look): Row => ({
		stratum: look.stratum,
		role: look.role,
		route: '/api/generate',
		body: {
			model: MODEL,
			prompt: renderRaw(
				look.turns.map((turn) => ({
					text: QUESTIONS[turn.question],
					images: turn.pictures.length,
					...(turn.reply === undefined ? {} : { reply: turn.reply }),
				})),
			),
			images: look.turns.flatMap((turn) => turn.pictures).map(encodePicture),
			raw: true,
			stream: false,
			logprobs: true,
			top_logprobs: 5,
			options: { ...OPTIONS, num_predict: 48 },
		},
		note: {
			form: 'raw',
			pictures: look.turns.flatMap((turn) => turn.pictures),
			...(look.of === undefined ? {} : { of: look.of }),
		},
	}))
	const chat = CHATS.map((position): Row => {
		const look = LOOKS[position - 1]
		if (look === undefined) throw new Error(`No look ${position}`)
		return {
			stratum: look.stratum,
			role: look.role,
			route: '/api/chat',
			body: {
				model: MODEL,
				messages: look.turns.flatMap((turn) => [
					{
						role: 'user',
						content: QUESTIONS[turn.question],
						...(turn.pictures.length === 0 ? {} : { images: turn.pictures.map(encodePicture) }),
					},
					...(turn.reply === undefined ? [] : [assistant(turn.reply)]),
				]),
				stream: false,
				logprobs: true,
				options: { ...OPTIONS, num_predict: 64 },
			},
			note: { form: 'chat', of: position },
		}
	})
	return {
		name: 'images',
		question:
			'What does Ollama 0.40.19 emit, with what margins and prompt token count, for the sealed PNG images on qwen3.5:0.8b, raw and through the chat endpoint, for learn’s decoder, resize, encoder, and generation to agree with?',
		rows: [...raw, ...chat],
		rules: [
			{
				rule: 'floor',
				floor: FLOOR,
				margin: MARGIN,
				reading:
					'A position of a raw row is decisive when Ollama’s top log-probability leads its second by at least `margin`. The main raw rows are read whole; reserve raw rows join in scenario order while the main raw rows hold fewer than `floor` decisive positions. The reading refuses a set whose read rows hold fewer.',
			},
			{
				rule: 'agree',
				reading:
					'On every read raw row, learn’s prompt token count equals prompt_eval_count, and learn’s forced next token equals Ollama’s at every decisive position.',
				control:
					'A swap row is read with its `of` row’s prompt and tokens against the swap row’s image, and fails; Ollama’s own tokens on the swap row differ from the `of` row’s.',
			},
			{
				rule: 'generation',
				reading:
					'On every main chat row, a greedy reply from createAgent with default options, capped at the row’s num_predict, equals the tokens of the retained chat reply in order.',
			},
			{
				rule: 'jpeg',
				reading:
					'No JPEG image is in this set. JPEG rows are a later supplement set with its own seal, over the public test images the JPEG unit records; this set’s floor holds on its PNG rows alone.',
			},
		],
	}
}

export const DRAFTS = Object.freeze({
	main: [
		'Counting upward by twos: 2, 4, 6, 8,',
		'export function add(a: number, b: number): number {\n\treturn a + b\n}\n\nexport function subtract(',
		'Monday, Tuesday, Wednesday, Thursday,',
		'The water cycle begins when the sun warms the oceans and',
		'<|im_start|>user\nList the planets in order from the sun.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		'{"users": [{"name": "Ada", "role": "admin"}, {"name": "Grace", "role":',
		'Le café ouvre à huit heures et ferme à',
		'3.14159265358979323846',
		'<|im_start|>user\nWrite a TypeScript loop that sums an array.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		'To make a simple tomato sauce, first heat the olive oil in a pan. Then add the garlic and cook it until it smells sweet. Next,',
	],
	reserve: [
		'January, February, March, April,',
		'| Planet | Moons |\n| --- | --- |\n| Earth | 1 |\n| Mars |',
		'<|im_start|>user\nExplain what a hash map is.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	],
	open: [
		'A B C D E F G H',
		'The quick brown fox jumps over the lazy dog. The quick brown',
	],
})

export function planDraft(): SetPlan {
	const rows = [2, 0].flatMap((draft) =>
		(['main', 'reserve', 'open'] as const).flatMap((role) =>
			DRAFTS[role].map((prompt, index): Row => ({
				stratum: `draft-${draft}`,
				role,
				route: '/api/generate',
				body: {
					model: MODEL,
					prompt,
					raw: true,
					stream: false,
					logprobs: true,
					top_logprobs: 5,
					options: { ...OPTIONS, draft_num_predict: draft, num_predict: 64 },
				},
				note: { pair: `${role}-${index + 1}` },
			})),
		),
	)
	return {
		name: 'draft',
		question:
			'What does Ollama 0.40.19 emit on qwen3.5:0.8b with its draft block at draft_num_predict 2 and 0, and how many draft tokens does its log count accepted and generated, for learn’s accept loop to match?',
		rows,
		rules: [
			{
				rule: 'tokens',
				reading:
					'On every main pair, learn’s greedy tokens with the draft equal learn’s without it, and equal Ollama’s tokens on both rows of the pair, at every position. Ollama’s own two rows of a pair are compared the same way, and a difference between them is reported.',
			},
			{
				rule: 'counts',
				tolerance: { share: 0.02 },
				reading:
					'Over the main draft-2 rows together, learn’s accepted draft tokens differ from the daemon log’s accepted total by at most `tolerance.share` of that total, and its generated draft tokens from the log’s generated total by at most the same share of that total. Per-row differences are reported beside the totals.',
				control:
					'A draft block given a wrong eh_proj row keeps the tokens and its accepted total falls outside the tolerance.',
			},
		],
	}
}

export const PENALTIES = Object.freeze({
	main: [
		'apple apple apple apple apple',
		'Roses are red, roses are red, roses are',
		'List ten fruits:\n1. Apple\n2. Banana\n3.',
		'The cat sat on the mat. The cat sat on the',
		'<|im_start|>user\nSay the word yes ten times.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
		'for (let i = 0; i < 10; i++) {\n\tconsole.log(i)\n}\nfor (let j = 0; j < 10; j++) {\n',
		'one two three one two three one two',
		'<|im_start|>user\nName some animals that live in the sea.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	],
	reserve: [
		'ha ha ha ha ha',
		'The weather today is sunny. The weather tomorrow is',
		'1, 2, 3, 1, 2, 3, 1, 2,',
	],
	open: [
		'Row, row, row your boat,',
		'<|im_start|>user\nRepeat the alphabet twice.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
	],
})

export function planPenalty(): SetPlan {
	const rows = [1.5, 0].flatMap((penalty) =>
		(['main', 'reserve', 'open'] as const).flatMap((role) =>
			PENALTIES[role].map((prompt, index): Row => ({
				stratum: penalty === 0 ? 'unpenalized' : 'penalized',
				role: penalty === 0 && role === 'main' ? 'control' : role,
				route: '/api/generate',
				body: {
					model: MODEL,
					prompt,
					raw: true,
					stream: false,
					logprobs: true,
					top_logprobs: 20,
					options: { ...OPTIONS, presence_penalty: penalty, num_predict: 96 },
				},
				note: { pair: `${role}-${index + 1}` },
			})),
		),
	)
	return {
		name: 'penalty',
		question:
			'What does Ollama 0.40.19 emit on qwen3.5:0.8b at presence_penalty 1.5, for learn’s sampler to agree with up to the first non-decisive position?',
		rows,
		rules: [
			{
				rule: 'decisive',
				margin: MARGIN,
				penalty: 1.5,
				window: 64,
				reading:
					'Ollama’s log-probabilities carry no penalty. At each position of a penalized row, a listed candidate’s score is its log-probability less `penalty` when its token is among the last `window` tokens of the prompt and the emitted tokens before the position. The position is decisive when Ollama’s emitted token has the highest score and leads both the next listed score and the last listed log-probability by at least `margin`.',
			},
			{
				rule: 'agree',
				reading:
					'On every main penalized row, learn’s greedy token equals Ollama’s at each position up to the first position that is not decisive.',
				control:
					'The same reading with no penalty differs on a main row: the unpenalized recording of the same prompt leaves the penalized one on at least one main pair.',
			},
		],
	}
}

export function planSets(): readonly SetPlan[] {
	return [planRenders(), planReplies(), planImages(), planDraft(), planPenalty()]
}
