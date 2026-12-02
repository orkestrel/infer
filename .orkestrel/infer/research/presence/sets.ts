// The authored content of the sealed set `presence`, claim 7's forced reading of the presence penalty:
// each row's prompt and role, and the rules the set is read by, committed before Ollama or learn answers
// any row. `generate.test.ts` writes the files; this module holds what they hold. Every row is a raw
// penalized request with the options of `rows.ts`.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isRecord, parseJSON } from '@orkestrel/contract'
import {
	STUDY_AGREEMENT_BAR,
	STUDY_AGREEMENT_FLOOR,
} from '../../../studies/generation/constants.ts'
import { findHeld } from './held.ts'
import { OPTIONS, PRICED } from './rows.ts'
import { MODEL } from './serve.ts'

export const NAME = 'presence'

export type Role = 'main' | 'reserve' | 'open'

export const ROLES: readonly Role[] = Object.freeze(['main', 'reserve', 'open'])

// A chat turn as Ollama's `qwen3.5` renderer writes it with thinking off.
export function renderTurn(question: string): string {
	return `<|im_start|>user\n${question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
}

// The penalty moves Ollama's pick where a varied continuation meets words it wrote shortly before:
// answers to open questions, lists, parallel sentences, and code and tables. No prompt repeats one
// word: the `penalty` set's replay read no position the penalty moved on the row that does.
export const QUESTIONS: Readonly<Record<Role, readonly string[]>> = Object.freeze({
	main: [
		'Explain how a bicycle gear works.',
		'Describe a busy market in the morning.',
		'Give some advice for learning a language.',
		'What should I pack for a camping trip?',
		'Explain why the leaves change colour in autumn.',
		'Tell a short story about a lighthouse keeper.',
		'How do you make a pot of porridge?',
		'Compare a train journey with a flight.',
	],
	reserve: [
		'How can I keep a small garden healthy?',
		'Describe the sounds of a city at night.',
		'Explain what a budget is to a child.',
		'What makes a stone bridge strong?',
	],
	open: ['How does a sailing boat move against the wind?'],
})

export const TEXTS: Readonly<Record<Role, readonly string[]>> = Object.freeze({
	main: [
		'Chores for Saturday:\n1. Sweep the porch\n2. Water the plants\n3.',
		'Ingredients for vegetable soup:\n- carrots\n- onions\n-',
		'Cities along our route: Lisbon, Porto, Vigo,',
		'Meeting agenda:\n1. Budget review\n2. Hiring plan\n3.',
		'Things in my desk drawer: a ruler, two pencils, a stapler,',
		'Names for the puppy:\n- Biscuit\n- Pepper\n-',
		'In spring the fields turn green. In summer the fields turn gold. In autumn',
		'My brother works at a bakery. My sister works at a library. My cousin',
		'She packed a map for the hills, a coat for the rain, and',
		'The first witness saw a red car. The second witness saw',
		'He opened the window, then he opened the door, then',
		'A good teacher listens carefully. A good doctor listens carefully. A good',
		'function area(width: number, height: number): number {\n\treturn width * height\n}\n\nfunction perimeter(',
		'{"inventory": [{"item": "lamp", "count": 4}, {"item": "chair", "count":',
		'| Month | Rainfall |\n| --- | --- |\n| January | 80 mm |\n| February |',
		'CREATE TABLE books (\n  id INTEGER PRIMARY KEY,\n  title TEXT NOT NULL,\n',
	],
	reserve: [
		'Books to return:\n1. The Hobbit\n2. Emma\n3.',
		'Colours in the paint set: crimson, ochre, teal,',
		'Packing for the beach:\n- sunscreen\n- a towel\n-',
		'On Monday we cleaned the kitchen. On Tuesday we cleaned the hallway. On Wednesday',
		'The baker rose early to knead the dough. The fisher rose early to',
		'Some students walk to school, some students ride the bus, and',
		"const settings = {\n\ttheme: 'dark',\n\tfontSize: 14,\n\t",
		'## Release checklist\n\n- [ ] Run the tests\n- [ ] Update the changelog\n- [ ]',
	],
	open: ['To plant a tree, dig a hole twice as wide as the roots. To plant a shrub,'],
})

export interface Row {
	readonly role: Role
	readonly prompt: string
}

// Each role's chat rows, then its raw-text rows, in the order the ids number them.
export function planRows(): readonly Row[] {
	return ROLES.flatMap((role) => [
		...QUESTIONS[role].map((question) => ({ role, prompt: renderTurn(question) })),
		...TEXTS[role].map((prompt) => ({ role, prompt })),
	])
}

export function numberRows(rows: readonly Row[]) {
	const sealed = rows.filter((row) => row.role !== 'open')
	const open = rows.filter((row) => row.role === 'open')
	return rows.map((row) => ({
		...row,
		id:
			row.role === 'open'
				? `${NAME}-open-${String(open.indexOf(row) + 1).padStart(3, '0')}`
				: `${NAME}-${String(sealed.indexOf(row) + 1).padStart(3, '0')}`,
	}))
}

export function buildBody(prompt: string) {
	return {
		model: MODEL,
		prompt,
		raw: true,
		stream: false,
		logprobs: true,
		top_logprobs: 20,
		options: { ...OPTIONS, num_predict: 96 },
	}
}

// The `decisive` rule exactly as the `penalty` set's rubric seals it.
export function readDecisive(root: string): Readonly<Record<string, unknown>> {
	const rubric = parseJSON(readFileSync(join(root, 'studies', 'penalty', 'rubric.json'), 'utf8'))
	const criteria = isRecord(rubric) && isArray(rubric.criteria) ? rubric.criteria : []
	const found = criteria
		.filter(isRecord)
		.map((criterion) => criterion.assertion)
		.filter(isRecord)
		.filter((assertion) => assertion.rule === 'decisive')
	const [rule] = found
	if (rule === undefined || found.length !== 1)
		throw new Error('The penalty rubric holds no one decisive rule')
	if (rule.penalty !== OPTIONS.presence_penalty || rule.window !== OPTIONS.repeat_last_n)
		throw new Error('The sealed decisive rule reads another penalty or window than the rows send')
	return rule
}

export function planRules(root: string) {
	return [
		readDecisive(root),
		{
			rule: 'floor',
			floor: STUDY_AGREEMENT_FLOOR,
			bar: STUDY_AGREEMENT_BAR,
			reading:
				'The main rows are read. While the read rows hold fewer than `floor` decisive positions, or the share the `unpenalized` rule reads over them is not under `bar`, the next reserve row in scenario order joins them. Both are counted from Ollama’s output alone, before learn answers a row of this set. The reading refuses a set that still fails either one with every reserve row joined.',
		},
		{
			rule: 'unpenalized',
			bar: STUDY_AGREEMENT_BAR,
			reading:
				'Over the decisive positions of the read rows, pooled, Ollama’s unpenalized top token, the listed alternative with the highest log-probability, equals the token Ollama emitted, by bytes, at a share under `bar`. It is read from Ollama’s output alone and committed before learn answers a row of this set. A share at or over `bar` leaves the forced reading unable to fail, and stops it.',
		},
		{
			rule: 'agree',
			bar: STUDY_AGREEMENT_BAR,
			floor: STUDY_AGREEMENT_FLOOR,
			reading:
				'On every read row, learn’s prompt token count equals prompt_eval_count. Learn is forced on the prompt and on Ollama’s emitted tokens: at each position, a sampler at temperature 0 and the presence penalty of the `decisive` rule picks from learn’s next-token logits after the prompt and Ollama’s tokens before the position, and reads those same tokens for its penalty. Over the decisive positions of the read rows, pooled, learn’s pick equals Ollama’s emitted token at a share of at least `bar`, over at least `floor` positions.',
		},
		{
			rule: 'plain',
			bar: STUDY_AGREEMENT_BAR,
			reading:
				'The forced reading of the `agree` rule with a sampler at no presence penalty, over the same rows, prefixes, and decisive positions: learn’s pick equals Ollama’s emitted token at a share under `bar`.',
		},
	]
}

// Refuses content that would repeat a reading, reuse a priced prompt, or reuse words an earlier
// declaration holds.
export function scanRows(root: string): readonly string[] {
	const prompts = planRows().map((row) => row.prompt)
	const words = ROLES.flatMap((role) => [...QUESTIONS[role], ...TEXTS[role]])
	return [
		...prompts
			.filter((prompt, index) => prompts.indexOf(prompt) !== index)
			.map((prompt) => `two rows ask ${prompt}`),
		...words
			.filter((text) => PRICED.some((priced) => priced.includes(text)))
			.map((text) => `a priced row asked ${text}`),
		...findHeld(root, words, NAME).map((held) => `${held.file} already holds ${held.prompt}`),
	]
}
