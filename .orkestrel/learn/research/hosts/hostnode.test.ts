import { writeFile } from 'node:fs/promises'
import { it } from 'vitest'
import { fit, predictGrid, sampleMath } from './hostshared.js'

it('writes the Node reading', { timeout: 120000 }, async () => {
	const dense = await fit(8)
	const linear = await fit(0)
	await writeFile(
		`tmp/study/host-node-${process.env.HOSTRUN ?? '1'}.json`,
		JSON.stringify({
			dense,
			linear,
			own: predictGrid(dense),
			linearOwn: predictGrid(linear),
			math: sampleMath(),
		}),
	)
})
