import { writeFile } from 'node:fs/promises'
import { it } from 'vitest'
import { readAll } from './compileshared.js'

it('writes the Node compile reading', { timeout: 120000 }, async () => {
	await writeFile('tmp/study/compile-node.json', JSON.stringify(readAll()))
})
