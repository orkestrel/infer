// The authored content of the supplement `addenda`, the one repair round of the step 1 sets' agreement
// stop: `thinking` reply rows, so the replies' `thinking` class can meet its floor, and the JPEG
// image rows the images rubric names, over learn's JPEG fixtures. Sealed before learn reads any reply.
// `generate.test.ts` writes it with S1_SETS=addenda. Every check here runs before the first write, and
// neither Ollama nor learn is asked anything.
import type { Role, Row, SetPlan } from './sets.ts'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { isArray, isNumber, isRecord, isString, parseJSON } from '@orkestrel/contract'
import { findHeld } from './held.ts'
import { numberRows } from './number.ts'
import { MODEL, ROOT } from './serve.ts'
import { FLOOR, MARGIN, OPTIONS, planReplies, renderRaw, user } from './sets.ts'

export const NAME = 'addenda'

// The floor of the replies rubric's `thinking` class.
export const THINKING_FLOOR = 6

// The cap of every thinking row, about 4 times the priced reply that stopped. Of the priced trial's
// two replies at a cap of 3072, one closed its thinking at token 521 and stopped at 549, and the
// other ran to the cap with its thinking open.
export const CAP = 2048

// The prompts the priced trial asked. No set holds them, because Ollama's answers to them were read.
export const PRICED: readonly string[] = Object.freeze([
	'A farmer has 17 sheep and buys 8 more. How many sheep does the farmer have?',
	'Which month comes right after August?',
])

// With the replies rows that took the class, 4 more rows must take it. The main rows are sized so
// that they hold them when half the replies stop with their thinking closed, the priced trial's share,
// and the reserve covers a lower share. No prompt asks for a list or a sequence, because the priced
// reply that ran to its cap was reciting one where its text ends.
export const THINKING: Readonly<Record<'main' | 'reserve' | 'open', readonly string[]>> =
	Object.freeze({
		main: [
			'Maria had 12 apples and gave away 5. How many apples are left?',
			'What is 9 times 4?',
			'How many days are there in two weeks?',
			'Which is heavier, one kilogram or one gram?',
			'A box holds 6 eggs. How many eggs are in 3 boxes?',
			'What do bees make?',
			'How many wheels does a tricycle have?',
			'What is half of 90?',
			'Which number is bigger, 45 or 54?',
			'What is the opposite of ancient?',
			'A film starts at 7 and lasts 2 hours. At what hour does it end?',
			'Which planet do people call the red planet?',
		],
		reserve: [
			'How many minutes are in three hours?',
			'Is 31 a prime number?',
			'A pen costs 3 dollars. How much do 7 pens cost?',
			'What is 100 minus 37?',
			'Which animal is larger, an elephant or a mouse?',
			'What gas do plants take in from the air?',
		],
		open: ['What colour do blue and yellow paint make together?'],
	})

export const ASKS = Object.freeze({
	shown: 'What is shown in this image?',
	account: 'Give a short account of everything visible here.',
	objects: 'Which objects can you pick out?',
	place: 'Where was this most likely taken?',
	tones: 'Which tones dominate this image?',
})

// A picture is a fixture file, or the four-component fixture with the Adobe transform byte the
// manifest's variants name.
export const JPEG_PICTURES: Readonly<
	Record<string, { readonly file: string; readonly value?: number }>
> = Object.freeze({
	baseline: { file: 'baseline.jpg' },
	baseline444: { file: 'baseline444.jpg' },
	baseline422: { file: 'baseline422.jpg' },
	baseline420: { file: 'baseline420.jpg' },
	baseline440: { file: 'baseline440.jpg' },
	baseline411: { file: 'baseline411.jpg' },
	baseline410: { file: 'baseline410.jpg' },
	baseline221212: { file: 'baseline221212.jpg' },
	original: { file: 'original.jpg' },
	restart: { file: 'restart.jpg' },
	rgb: { file: 'rgb.jpg' },
	progressive: { file: 'progressive.jpg' },
	progressive444: { file: 'progressive444.jpg' },
	progressive422: { file: 'progressive422.jpg' },
	progressive420: { file: 'progressive420.jpg' },
	progressive440: { file: 'progressive440.jpg' },
	progressive411: { file: 'progressive411.jpg' },
	progressive410: { file: 'progressive410.jpg' },
	interleaved: { file: 'interleaved.jpg' },
	separate: { file: 'separate.jpg' },
	gray: { file: 'gray.jpg' },
	grayQuality: { file: 'grayQuality.jpg' },
	grayProgressive: { file: 'grayProgressive.jpg' },
	grayBlocks: { file: 'grayBlocks.jpg' },
	grayBlocksProgressive: { file: 'grayBlocksProgressive.jpg' },
	cmyk: { file: 'cmyk.jpg' },
	ycck: { file: 'cmyk.jpg', value: 2 },
	ignored: { file: 'cmyk.jpg', value: 1 },
})

export interface JPEGLook {
	readonly stratum: 'sequential' | 'progressive' | 'gray' | 'four' | 'swap'
	readonly role: Role
	readonly picture: string
	readonly ask: keyof typeof ASKS
	// A swap look names the picture of the main look whose prompt and tokens it is read against.
	readonly of?: string
}

export const JPEG_LOOKS: readonly JPEGLook[] = Object.freeze([
	{ stratum: 'sequential', role: 'main', picture: 'baseline', ask: 'shown' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline422', ask: 'account' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline420', ask: 'objects' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline440', ask: 'place' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline411', ask: 'tones' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline410', ask: 'shown' },
	{ stratum: 'sequential', role: 'main', picture: 'baseline221212', ask: 'account' },
	{ stratum: 'sequential', role: 'main', picture: 'rgb', ask: 'account' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive444', ask: 'objects' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive422', ask: 'place' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive420', ask: 'shown' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive440', ask: 'tones' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive411', ask: 'account' },
	{ stratum: 'progressive', role: 'main', picture: 'progressive410', ask: 'objects' },
	{ stratum: 'progressive', role: 'main', picture: 'separate', ask: 'place' },
	{ stratum: 'gray', role: 'main', picture: 'gray', ask: 'shown' },
	{ stratum: 'gray', role: 'main', picture: 'grayProgressive', ask: 'account' },
	{ stratum: 'gray', role: 'main', picture: 'grayBlocks', ask: 'objects' },
	{ stratum: 'four', role: 'main', picture: 'cmyk', ask: 'account' },
	{ stratum: 'four', role: 'main', picture: 'ycck', ask: 'tones' },
	{ stratum: 'sequential', role: 'reserve', picture: 'baseline444', ask: 'objects' },
	{ stratum: 'sequential', role: 'reserve', picture: 'original', ask: 'account' },
	{ stratum: 'progressive', role: 'reserve', picture: 'progressive', ask: 'account' },
	{ stratum: 'gray', role: 'reserve', picture: 'grayQuality', ask: 'place' },
	{ stratum: 'gray', role: 'reserve', picture: 'grayBlocksProgressive', ask: 'tones' },
	{ stratum: 'four', role: 'reserve', picture: 'ignored', ask: 'shown' },
	// Each swap picture has the size of the picture it replaces, so only the content moves.
	{ stratum: 'swap', role: 'control', picture: 'gray', ask: 'objects', of: 'baseline420' },
	{
		stratum: 'swap',
		role: 'control',
		picture: 'baseline444',
		ask: 'account',
		of: 'grayProgressive',
	},
	{ stratum: 'sequential', role: 'open', picture: 'restart', ask: 'tones' },
	{ stratum: 'progressive', role: 'open', picture: 'interleaved', ask: 'shown' },
])

// The looks whose same turn is also asked on the chat endpoint, by picture: the replies learn's
// generation after a JPEG image is read against.
export const JPEG_CHATS: readonly string[] = Object.freeze([
	'baseline',
	'baseline420',
	'rgb',
	'progressive420',
	'separate',
	'gray',
	'grayProgressive',
	'cmyk',
	'original',
	'progressive',
	'grayQuality',
	'restart',
])

// The frames the main raw rows must hold between them: the coding, then each component's sampling
// factors.
export const JPEG_CLASSES: readonly string[] = Object.freeze([
	'baseline 1x1',
	'baseline 2x2',
	'progressive 1x1',
	'baseline 1x1,1x1,1x1',
	'baseline 2x1,1x1,1x1',
	'baseline 2x2,1x1,1x1',
	'baseline 1x2,1x1,1x1',
	'baseline 4x1,1x1,1x1',
	'baseline 4x2,1x1,1x1',
	'baseline 2x2,1x2,1x2',
	'progressive 1x1,1x1,1x1',
	'progressive 2x1,1x1,1x1',
	'progressive 2x2,1x1,1x1',
	'progressive 1x2,1x1,1x1',
	'progressive 4x1,1x1,1x1',
	'progressive 4x2,1x1,1x1',
	'baseline 1x1,1x1,1x1,1x1',
])

// Reads one picture's bytes, size, frame class, and decoded digest from the fixture manifest, refusing
// a file whose digest the manifest does not name.
export function readPicture(name: string) {
	const picture = JPEG_PICTURES[name]
	if (picture === undefined) throw new Error(`No picture ${name}`)
	const folder = join(ROOT, 'tests', 'fixtures', 'jpeg')
	const manifest = parseJSON(readFileSync(join(folder, 'manifest.json'), 'utf8'))
	if (!isRecord(manifest) || !isArray(manifest.files) || !isArray(manifest.variants))
		throw new Error('The JPEG manifest holds no files and variants')
	const entry = manifest.files.filter(isRecord).find((file) => file.file === picture.file)
	const bytes = readFileSync(join(folder, picture.file))
	if (entry === undefined || createHash('sha256').update(bytes).digest('hex') !== entry.sha256)
		throw new Error(`${picture.file} is not the file the manifest names`)
	const variant = manifest.variants
		.filter(isRecord)
		.find((listed) => listed.file === picture.file && listed.value === picture.value)
	if (picture.value !== undefined) {
		if (variant === undefined || !isNumber(variant.offset))
			throw new Error(`The manifest names no variant ${name}`)
		bytes.writeUInt8(picture.value, variant.offset)
	}
	const frame = entry.frame
	if (
		!isRecord(frame) ||
		!isArray(frame.components) ||
		(frame.marker !== 192 && frame.marker !== 194)
	)
		throw new Error(`${picture.file} holds no baseline or progressive frame`)
	const coding = frame.marker === 192 ? 'baseline' : 'progressive'
	const factors = frame.components
		.filter(isRecord)
		.map((component) => `${String(component.horizontal)}x${String(component.vertical)}`)
	const decoded = picture.value === undefined ? entry.decoded : variant?.decoded
	if (!isString(decoded)) throw new Error(`The manifest names no decoded digest for ${name}`)
	return {
		file: picture.file,
		data: bytes.toString('base64'),
		size: `${String(frame.width)}x${String(frame.height)}`,
		components: factors.length,
		coding,
		frame: `${coding} ${factors.join(',')}`,
		decoded,
	}
}

export function planThinking(): readonly Row[] {
	return (['main', 'reserve', 'open'] as const).flatMap((role) =>
		THINKING[role].map((prompt): Row => ({
			stratum: 'thinking',
			role,
			route: '/api/chat',
			body: {
				model: MODEL,
				messages: [user(prompt)],
				think: true,
				stream: false,
				logprobs: true,
				options: { ...OPTIONS, num_predict: CAP },
			},
			note: { think: 'on', cap: CAP },
		})),
	)
}

export function planRaw(): readonly Row[] {
	return JPEG_LOOKS.map((look): Row => {
		const picture = readPicture(look.picture)
		return {
			stratum: `jpeg-${look.stratum}`,
			role: look.role,
			route: '/api/generate',
			body: {
				model: MODEL,
				prompt: renderRaw([{ text: ASKS[look.ask], images: 1 }]),
				images: [picture.data],
				raw: true,
				stream: false,
				logprobs: true,
				top_logprobs: 5,
				options: { ...OPTIONS, num_predict: 48 },
			},
			note: {
				form: 'raw',
				picture: look.picture,
				file: picture.file,
				frame: picture.frame,
				size: picture.size,
			},
		}
	})
}

// Refuses content that would leave a class unread, repeat a reading, move more than the content of a
// swap, or reuse words an earlier declaration holds.
export function scanAddenda(): readonly string[] {
	const sealed = JPEG_LOOKS.filter((look) => look.role !== 'control')
	const main = JPEG_LOOKS.filter((look) => look.role === 'main')
	const frames = main.map((look) => readPicture(look.picture).frame)
	const readings = JPEG_LOOKS.map((look) => `${readPicture(look.picture).decoded} ${look.ask}`)
	const prompts = [...THINKING.main, ...THINKING.reserve, ...THINKING.open]
	const strata = [...new Set(main.map((look) => look.stratum))]
	return [
		...JPEG_CLASSES.filter((frame) => !frames.includes(frame)).map(
			(frame) => `no main raw row holds ${frame}`,
		),
		...readings
			.filter((reading, index) => readings.indexOf(reading) !== index)
			.map((reading) => `two raw rows ask one question of one image: ${reading}`),
		...sealed
			.filter((look) => {
				const { components, coding } = readPicture(look.picture)
				const stratum =
					components === 1
						? 'gray'
						: components === 4
							? 'four'
							: coding === 'baseline'
								? 'sequential'
								: 'progressive'
				return stratum !== look.stratum
			})
			.map((look) => `${look.picture} sits in the stratum ${look.stratum}`),
		...JPEG_LOOKS.filter((look) => look.role === 'control')
			.filter((look) => {
				const target = main.find((entry) => entry.picture === look.of)
				if (target === undefined || target.ask !== look.ask) return true
				const replaced = readPicture(target.picture)
				const swapped = readPicture(look.picture)
				return replaced.size !== swapped.size || replaced.decoded === swapped.decoded
			})
			.map((look) => `the swap of ${String(look.of)} moves more or less than the content`),
		...JPEG_CHATS.filter((name) => sealed.filter((look) => look.picture === name).length !== 1).map(
			(name) => `the chat row of ${name} names no one look`,
		),
		...[...strata.map(String), 'thinking']
			.filter((stratum) =>
				stratum === 'thinking'
					? THINKING.reserve.length === 0
					: !JPEG_LOOKS.some((look) => look.stratum === stratum && look.role === 'reserve'),
			)
			.map((stratum) => `the stratum ${stratum} has no reserve`),
		...[...prompts, ...PRICED]
			.filter((prompt, index, all) => all.indexOf(prompt) !== index)
			.map((prompt) => `two rows, or a row and the priced trial, ask ${prompt}`),
		...findHeld(ROOT, [...prompts, ...PRICED, ...Object.values(ASKS)], NAME).map(
			(held) => `${held.file} already holds ${held.prompt}`,
		),
	]
}

export function planAddenda(): SetPlan {
	const findings = scanAddenda()
	if (findings.length > 0) throw new Error(findings.join('; '))
	const thinking = planThinking()
	const raw = planRaw()
	// A swap row and a chat row name the scenario of the raw row they are read against.
	const numbered = numberRows({ name: NAME, rows: [...thinking, ...raw] }).slice(thinking.length)
	const identify = (picture: string): string => {
		const index = JPEG_LOOKS.findIndex(
			(look) => look.picture === picture && look.role !== 'control',
		)
		const id = numbered[index]?.id
		if (id === undefined) throw new Error(`No raw row shows ${picture}`)
		return id
	}
	const looks = raw.map((row, index): Row => {
		const of = JPEG_LOOKS[index]?.of
		return of === undefined ? row : { ...row, note: { ...row.note, of: identify(of) } }
	})
	const chat = JPEG_CHATS.map((name): Row => {
		const look = JPEG_LOOKS.find((entry) => entry.picture === name && entry.role !== 'control')
		if (look === undefined) throw new Error(`No look shows ${name}`)
		return {
			stratum: `jpeg-${look.stratum}`,
			role: look.role,
			route: '/api/chat',
			body: {
				model: MODEL,
				messages: [
					{ role: 'user', content: ASKS[look.ask], images: [readPicture(look.picture).data] },
				],
				stream: false,
				logprobs: true,
				options: { ...OPTIONS, num_predict: 64 },
			},
			note: { form: 'chat', picture: look.picture, of: identify(name) },
		}
	})
	const classify = planReplies().rules.find((rule) => rule.rule === 'classify')
	if (classify === undefined) throw new Error('The replies plan holds no classify rule')
	return {
		name: NAME,
		question:
			'What does Ollama 0.40.19 emit on qwen3.5:0.8b for the sealed supplement: thinking, content, and token texts of the thinking-on prompts with no tools, and tokens, margins, and prompt token counts of the sealed JPEG images, raw and through the chat endpoint, for learn’s parser, decoder, resize, encoder, and generation to agree with?',
		rows: [...thinking, ...looks, ...chat],
		rules: [
			classify,
			{
				rule: 'floors',
				floors: { thinking: THINKING_FLOOR },
				reading:
					'The thinking class is read by the `classify` rule. Its rows are the replies set’s main rows that took it and the main rows of the stratum `thinking` that take it. While it holds fewer than its floor, the reserve rows of the stratum that take it join in scenario order; a class still short is reported and stops the reading. No other class has a floor in this set.',
			},
			{
				rule: 'parse',
				reading:
					'On every main row and every joined reserve row of the stratum `thinking`, whatever class it takes, learn’s parser fed the retained token texts one at a time gives message.thinking, message.content, and message.tool_calls, call ids aside. A refused row passes when learn’s parser refuses it.',
				control:
					'The same tokens with the </think> token removed parse differently on a row that holds it.',
			},
			{
				rule: 'floor',
				floor: FLOOR,
				margin: MARGIN,
				reading:
					'A position of a raw row is decisive when Ollama’s top log-probability leads its second by at least `margin`. The main raw rows of the `jpeg-` strata are read whole; their reserve raw rows join in scenario order while the main raw rows hold fewer than `floor` decisive positions. The reading refuses a JPEG part whose read rows hold fewer. No position of the images set counts toward this floor.',
			},
			{
				rule: 'agree',
				reading:
					'On every read raw row of the `jpeg-` strata, learn’s prompt token count equals prompt_eval_count, and learn’s forced next token equals Ollama’s at every decisive position.',
				control:
					'A swap row is read with its `of` row’s prompt and tokens against the swap row’s image, and fails; Ollama’s own tokens on the swap row differ from the `of` row’s.',
			},
			{
				rule: 'generation',
				reading:
					'On every main chat row of the `jpeg-` strata, a greedy reply from createAgent with default options, capped at the row’s num_predict, equals the tokens of the retained chat reply in order.',
			},
		],
	}
}
