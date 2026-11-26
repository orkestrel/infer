// Draws the Qwen3.5 set and writes its files through the tracked renderer. Every check runs before the
// first write: the real file's digest, the template against the forward probe's recorded chat prompt,
// disjointness from the 490 prompts of the preceding sets and from the probe's own prompts, the planted
// fault on the real file, and the profile's unused F32 flip. Learn answers no prompt. Run from learn's
// root:
//   node node_modules/vitest/vitest.mjs run --config vite.config.ts --no-cache --project probe tmp/probes/qwn-seal/draw.test.ts
// It writes studies/generation/scenarios/qwen-*.json and studies/qwen/{rubric,study}.json, and prints
// each stratum's token counts.
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { expect, it } from 'vitest'
import { createChatTemplate, readGGUFHeader } from '@src/core'
import {
	STUDY_QWEN_TEMPLATE,
	STUDY_QWEN_UNICODE,
	buildStudyAgreementDeclaration,
	buildStudyAgreementSet,
	collectStudyAgreementPools,
	flipStudyAgreementBit,
	isStudyAgreementAssertion,
	renderStudySetFile,
} from '../../../studies/generation/index.ts'
import {
	STUDY_QWEN_FILE,
	STUDY_QWEN_TENSOR,
	buildStudyQwenDraw,
	flipStudyByte,
	flipStudyScales,
	readStudyGuides,
	readStudyPrompts,
	scanStudyFault,
} from '../../../tests/setupStudy.ts'
import { REAL_PROMPTS, TINY_PROMPTS } from '../qwn-oracle/prompts.ts'

const ROOT = process.cwd()
const QUESTION =
	'On qwen3.5:0.8b-q8_0, what does Ollama emit, with what margins, for the fresh sealed set that learn reads against item 4’s agreement bar?'

it('draws the Qwen3.5 set', { timeout: 280_000 }, async () => {
	const base = new Uint8Array(readFileSync(join(ROOT, 'tmp', 'ref', 'qwen35', 'model.gguf')))
	expect(createHash('sha256').update(base).digest('hex')).toBe(STUDY_QWEN_FILE.blob)

	const rendered = createChatTemplate({ source: STUDY_QWEN_TEMPLATE }).render(
		[
			{ id: 's', role: 'system', content: 'You are a helpful assistant.' },
			{ id: 'u', role: 'user', content: 'Name three rivers in France.' },
		],
		{ addGenerationPrompt: true },
	)
	expect(rendered).toBe(REAL_PROMPTS[6])

	const held = [
		...(await readStudyPrompts('agreement')),
		...(await readStudyPrompts('sealed')),
	].map((row) => row.prompt)
	expect(held).toHaveLength(490)
	// A redraw overwrites this unit's own uncommitted files, whose names the same seed repeats; no
	// trial has recorded any of them.
	expect(existsSync(join(ROOT, 'tmp', 'studies', 'qwen'))).toBe(false)
	expect(
		[...STUDY_QWEN_UNICODE].filter((prompt) =>
			Array.from(prompt).every((character) => (character.codePointAt(0) ?? 0) <= 127),
		),
	).toEqual([])

	const draw = buildStudyQwenDraw(base, await readStudyGuides(), held)
	const pools = collectStudyAgreementPools(draw)
	console.log(
		JSON.stringify({
			pools: Object.fromEntries(Object.entries(pools).map(([name, pool]) => [name, pool.length])),
		}),
	)
	const set = buildStudyAgreementSet(pools, draw)
	const scenarios = set.filter((file) => file.path.startsWith('studies/generation/scenarios/'))
	const ids = scenarios
		.map((file) => file.path.slice('studies/generation/scenarios/'.length, -'.json'.length))
		.toSorted()
	const files = [
		...set,
		buildStudyAgreementDeclaration({ name: 'qwen', question: QUESTION, scenarios: ids }),
	]
	expect(scenarios).toHaveLength(310)
	expect(files).toHaveLength(310 + 2)

	const prompts = new Map(
		scenarios.map((file) => {
			const value = JSON.parse(renderStudySetFile(file)) as {
				id: string
				goals: ReadonlyArray<{ input: { prompt?: string } }>
			}
			return [value.id, value.goals[0]?.input.prompt ?? '']
		}),
	)
	expect(new Set(prompts.values()).size).toBe(310)
	const probed = new Set([...REAL_PROMPTS, ...TINY_PROMPTS])
	expect([...prompts.values()].filter((prompt) => probed.has(prompt) || held.includes(prompt))).toEqual([])
	expect([...prompts.values()].filter((prompt) => REAL_PROMPTS.some((real) => prompt.includes(real)))).toEqual([])

	const rubric = set.find((file) => file.path === 'studies/qwen/rubric.json')?.value as {
		criteria: ReadonlyArray<{ id: string; assertion: unknown }>
	}
	const counts = rubric.criteria.flatMap((criterion) => {
		const assertion = criterion.assertion
		if (!criterion.id.endsWith('-bar') || !isStudyAgreementAssertion(assertion)) return []
		const measure = (members: readonly string[]) => {
			const lengths = members.map((id) => draw.tokenizer.encode(prompts.get(id) ?? '').length)
			return {
				members: lengths.length,
				tokens: lengths.reduce((sum, length) => sum + length, 0),
				least: Math.min(...lengths),
				greatest: Math.max(...lengths),
			}
		}
		return [
			{
				stratum: assertion.stratum,
				main: measure(assertion.main),
				reserve: measure(assertion.reserve),
				subset: measure(assertion.main.slice(0, 4)),
			},
		]
	})
	for (const row of counts) console.log(JSON.stringify(row))

	const header = readGGUFHeader(base)
	const fault = flipStudyScales(base, header, STUDY_QWEN_TENSOR)
	const scan = scanStudyFault(base, fault, flipStudyByte)
	console.log(JSON.stringify({ tensor: STUDY_QWEN_TENSOR, named: fault.named, ...scan }))
	expect(scan).toEqual({ exact: true, changed: fault.named })
	const flip = flipStudyAgreementBit(base, header, { tensor: 'output_norm.weight', element: 25, bit: 26 })
	console.log(JSON.stringify(flip.fault))

	for (const file of files) {
		const path = join(ROOT, ...file.path.split('/'))
		mkdirSync(dirname(path), { recursive: true })
		writeFileSync(path, renderStudySetFile(file))
	}
	console.log(JSON.stringify({ wrote: files.length, first: ids[0], last: ids.at(-1) }))
})
