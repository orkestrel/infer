import { it } from 'vitest'
import { commands } from 'vitest/browser'
import { readAll } from './compileshared.js'

it('writes the Chromium compile reading', { timeout: 120000 }, async () => {
	await commands.writeFile('tmp/study/compile-chromium.json', JSON.stringify(readAll()))
})
