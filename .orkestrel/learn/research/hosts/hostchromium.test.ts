import { isRegression } from '@src/core'
import { it } from 'vitest'
import { commands } from 'vitest/browser'
import { fit, predictGrid, sampleMath } from './hostshared.js'

it('writes the Chromium reading', { timeout: 120000 }, async () => {
	const dense = await fit(8)
	const linear = await fit(0)
	const read: unknown = JSON.parse(await commands.readFile('tmp/study/host-node-1.json'))
	if (typeof read !== 'object' || read === null) throw new Error('no reading')
	const frozen: unknown = Reflect.get(read, 'dense')
	if (!isRegression(frozen)) throw new Error('no frozen artifact')
	await commands.writeFile(
		'tmp/study/host-chromium.json',
		JSON.stringify({
			dense,
			linear,
			own: predictGrid(dense),
			linearOwn: predictGrid(linear),
			frozen: predictGrid(frozen),
			math: sampleMath(),
		}),
	)
})
