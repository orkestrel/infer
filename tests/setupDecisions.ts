import type { CostRow } from '../app/core/types.js'
import { buildCostRow } from '../app/core/helpers.js'

/** Supplies artificial paired costs for helper proofs, not hardware performance evidence. */
export function buildDecisionRows(): readonly CostRow[] {
	return Object.freeze(
		[8, 32, 64, 128, 256].map((count) =>
			buildCostRow(
				{
					id: `case-${count}`,
					family: `size-${count}`,
					split: count === 64 || count === 256 ? 'test' : 'train',
					count,
					factors: 4,
				},
				[{ inline: count * 4, worker: 200 + count, order: ['inline', 'worker'] }],
			),
		),
	)
}
