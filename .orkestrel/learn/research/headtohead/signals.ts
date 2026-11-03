// Usage: node tmp/probes/signals.ts
// Post-hoc reading, outside the committed rulings: the refusal signals per population, and the worst runs.
import { readFileSync } from 'node:fs'

const runs = readFileSync('tmp/studies/policies/round2b.ndjson', 'utf8')
	.split(/\r\n|\n/)
	.filter(Boolean)
	.map((line) => JSON.parse(line))
const populations = ['membership', 'sorting', 'topk', 'counting']
for (const signal of ['disagreement', 'distance']) {
	for (const name of populations) {
		for (const split of ['interpolate', 'extrapolate']) {
			const group = runs.filter((run) => run.name === name && run.split === split)
			const pooled = (part: string) => {
				const usable = group.filter((run) => run.signals[signal][part].count > 0)
				const count = usable.reduce((sum, run) => sum + run.signals[signal][part].count, 0)
				const accuracy = usable.reduce((sum, run) => sum + run.signals[signal][part].accuracy * run.signals[signal][part].count, 0) / Math.max(count, 1)
				return { count, accuracy }
			}
			const kept = pooled('kept')
			const flagged = pooled('flagged')
			console.log(`${signal.padEnd(13)} ${name.padEnd(11)} ${split.slice(0, 6)}: flags ${((flagged.count / (kept.count + flagged.count)) * 100).toFixed(1).padStart(5)}%  kept ${kept.accuracy.toFixed(1).padStart(5)}  flagged ${flagged.count === 0 ? '  n/a' : flagged.accuracy.toFixed(1).padStart(5)}`)
		}
	}
}
const worst = runs.toSorted((left, right) => right.scores['dense*'].regret - left.scores['dense*'].regret).slice(0, 6)
for (const run of worst) {
	console.log(`dense* worst: ${run.name} ${run.split.slice(0, 6)} rows ${run.rows} seed ${run.seed}: dense* ${run.scores['dense*'].regret.toFixed(1)}; threshold ${run.scores.threshold.regret.toFixed(1)}; linear* ${run.scores['linear*'].regret.toFixed(1)}; disagree flags ${run.signals.disagreement.flagged.count}, dense* accuracy there ${run.signals.disagreement.flagged.accuracy?.toFixed(1)}`)
}
const beyond = runs.filter((run) => run.split === 'extrapolate')
for (const [name, cut] of [['dense*', 100], ['threshold', 100], ['linear*', 100], ['residual', 100]] as const) {
	console.log(`${name}: ${beyond.filter((run) => run.scores[name].regret > cut).length} of ${beyond.length} past-range runs above regret ${cut}`)
}
