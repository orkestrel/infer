// Fits the head and its shuffled-label control on the sealed rows' real-file features, outside the
// held domain, and scores both on the held domain with a paired bootstrap. Protocol: protocol.md.
import type { JudgeQuestion } from '@orkestrel/agent'
import { seededRandom } from '@orkestrel/contract'
import { computeAUC, computeDistributions, computeHeadLogits, Trainer } from '@src/core'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'
import type { Row } from './rows.js'
import { createTableBackbone } from '../../../tests/setup.js'
import { HELD_DOMAIN } from './rows.js'

const FOLDER = join('tmp', 'probes', 'qwn-train')
const DEPTH = Number(process.env['QWN_DEPTH'] ?? 12)
const QUESTION: JudgeQuestion = { form: 'noul', instructions: 'Does the request meet its definition?' }
const RESAMPLES = 2000

it('reads the head against its shuffled control on the held domain', { timeout: 280_000 }, async () => {
	const seal: unknown = JSON.parse(readFileSync(join(FOLDER, 'seal.json'), 'utf8'))
	const text = readFileSync(join(FOLDER, 'rows.jsonl'), 'utf8')
	const protocol = readFileSync(join(FOLDER, 'protocol.md'))
	expect(seal).toMatchObject({
		rows: createHash('sha256').update(text).digest('hex'),
		protocol: createHash('sha256').update(protocol).digest('hex'),
	})
	const rows: readonly Row[] = text.trim().split('\n').map((line) => JSON.parse(line))
	const folder = join(FOLDER, `features-${DEPTH}`)
	const missing = rows.filter((row) => !existsSync(join(folder, `${row.index}.f32`)))
	expect(missing.length).toBe(0)
	const features = rows.map((row) => {
		const bytes = readFileSync(join(folder, `${row.index}.f32`))
		return new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength))
	})
	const fit = rows.filter((row) => row.domain !== HELD_DOMAIN)
	const held = rows.filter((row) => row.domain === HELD_DOMAIN)
	const backbone = createTableBackbone(
		rows.map((row) => [row.text, features[row.index] ?? new Float32Array(0)] as const),
		{ layers: 24, limit: 4096 },
	)
	const random = seededRandom(4201)
	const shuffled = fit.map((row) => row.label)
	for (let at = shuffled.length - 1; at > 0; at -= 1) {
		const pick = Math.floor(random() * (at + 1))
		const kept = shuffled[at] ?? 'met'
		shuffled[at] = shuffled[pick] ?? 'met'
		shuffled[pick] = kept
	}
	const settings = { backbone, depth: DEPTH, question: QUESTION, target: 'met', folds: 5, repeats: 1, penalties: [0.01, 0.1, 1, 10] }
	const head = await new Trainer(settings).execute(fit.map((row) => ({ state: row.text, label: row.label })))
	const control = await new Trainer(settings).execute(fit.map((row, at) => ({ state: row.text, label: shuffled[at] ?? 'met' })))
	const heldFeatures = held.map((row) => features[row.index] ?? new Float32Array(0))
	const positive = held.map((row) => row.label === 'met')
	const score = (result: typeof head): readonly number[] => {
		const place = result.record.labels.indexOf('true')
		const logits = computeHeadLogits(result.weights, heldFeatures)
		const distributions = computeDistributions(logits, 2, result.record.calibration, true)
		return held.map((_, row) => distributions[row * 2 + place] ?? Number.NaN)
	}
	const scores = { head: score(head), control: score(control) }
	const auc = { head: computeAUC(scores.head, positive), control: computeAUC(scores.control, positive) }
	const accuracy = {
		head: scores.head.filter((value, row) => value >= 0.5 === positive[row]).length / held.length,
		control: scores.control.filter((value, row) => value >= 0.5 === positive[row]).length / held.length,
	}
	const draw = seededRandom(4301)
	const differences = Array.from({ length: RESAMPLES }, () => {
		const picks = held.map(() => Math.floor(draw() * held.length))
		const marks = picks.map((pick) => positive[pick] ?? false)
		return computeAUC(picks.map((pick) => scores.head[pick] ?? 0), marks) - computeAUC(picks.map((pick) => scores.control[pick] ?? 0), marks)
	}).sort((left, right) => left - right)
	const interval = [differences[Math.floor(0.025 * RESAMPLES)], differences[Math.ceil(0.975 * RESAMPLES) - 1]]
	const costs = readFileSync(join(folder, 'cost.jsonl'), 'utf8').trim().split('\n').map((line) => JSON.parse(line))
	const reading = {
		seal: { rows: createHash('sha256').update(text).digest('hex') },
		depth: DEPTH,
		fit: { rows: fit.length, domains: [...new Set(fit.map((row) => row.domain))], held: HELD_DOMAIN, heldRows: held.length },
		head: { auc: auc.head, accuracy: accuracy.head, penalty: head.record.metrics.penalty, cv: head.record.metrics.auc, calibration: head.record.calibration, labels: head.record.labels },
		control: { auc: auc.control, accuracy: accuracy.control, penalty: control.record.metrics.penalty, cv: control.record.metrics.auc, flipped: shuffled.filter((label, at) => label !== fit[at]?.label).length },
		difference: auc.head - auc.control,
		interval,
		pass: (interval[0] ?? 0) > 0,
		cost: {
			base: costs[0]?.base,
			bases: new Set(costs.map((entry) => entry.base)).size,
			rows: costs.length,
			tokens: costs.reduce((sum, entry) => sum + entry.tokens, 0),
			ms: costs.reduce((sum, entry) => sum + entry.ms, 0),
		},
	}
	writeFileSync(join(FOLDER, `reading-${DEPTH}.json`), JSON.stringify(reading, undefined, '\t') + '\n')
	console.log(JSON.stringify(reading))
	expect(Number.isFinite(reading.difference)).toBe(true)
})
