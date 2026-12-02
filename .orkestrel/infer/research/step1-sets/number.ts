// The scenario id each row of a set plan takes: open rows `<set>-open-NNN`, which writers may read,
// and every other row `<set>-NNN`, each numbered in row order.
import type { SetPlan } from './sets.ts'

export function numberRows(plan: Pick<SetPlan, 'name' | 'rows'>) {
	let sealed = 0
	let open = 0
	return plan.rows.map((row) => ({
		row,
		id:
			row.role === 'open'
				? `${plan.name}-open-${String(++open).padStart(3, '0')}`
				: `${plan.name}-${String(++sealed).padStart(3, '0')}`,
	}))
}
